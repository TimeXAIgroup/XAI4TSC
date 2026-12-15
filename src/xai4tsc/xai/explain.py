"""``generate_explanation()`` entry point, ``EXPLAINERS`` registry, plot helpers."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from .._random import DEFAULT_SEED, resolve_rng
from ..data.base import class_names
from ..models.base import ModelBase, predict_probs
from ..utils.fourier_transforms import _check_fs
from ..utils.plot import (
    RelType,
    plot_relevance,
    plot_relevance_f,
    plot_relevance_tf,
)
from ..utils.utils import _check_option, _filename_slug
from . import (
    explanation_domains,
    feature_attribution,
    freqrise,
    random_baseline,
    wrappers,
)
from ._types import Domain, Explanation, is_multi_target
from .base import ExplainerBase

Targets = Literal["predicted", "label", "all"]
"""Which class or classes of each sample an explanation explains, besides a fixed
class index."""

logger = logging.getLogger(__name__)


class NotExplainableError(ValueError):
    """
    An explainer cannot consume data in this domain, whatever its settings.

    Raised by :func:`check_explainable` and so by :func:`generate_explanation`. It is
    an unmet requirement rather than a defect: a caller pairing many explainers with
    many datasets can catch it and leave the pairing out.

    Parameters
    ----------
    explainer : str
        The explainer's name, for the message.
    accepted : set of Domain
        The data domains the explainer can consume.
    data_domain : Domain
        The domain the data is in.

    Attributes
    ----------
    accepted : set of Domain
        As passed.
    data_domain : Domain
        As passed.
    """

    def __init__(
        self, explainer: str, accepted: set[Domain], data_domain: Domain
    ) -> None:
        """Store the domains and build the message."""
        super().__init__(
            f"Explainer '{explainer}' consumes "
            f"{sorted(d.value for d in accepted)} data, but the data is "
            f"{data_domain.value}."
        )
        self.accepted = accepted
        self.data_domain = data_domain


def check_explainable(
    explainer: ExplainerBase | type[ExplainerBase], data_domain: str | Domain
) -> None:
    """
    Raise if *explainer* cannot consume *data_domain* data; return ``None`` if it can.

    A domain-changing explainer transforms its input, so it can only start from a
    domain it knows how to transform; anything else would transform data that is
    already in the target domain. It reads
    :attr:`~xai4tsc.xai.ExplainerBase.accepts_data_domains`, where an empty set
    means any domain.

    Parameters
    ----------
    explainer : ExplainerBase or ExplainerBase subclass
        The explainer, or its class to check before building it. A class answers
        with its class-level declaration; a generic wrapper takes its base's domains
        only when built, so its class accepts any domain and the instance is checked
        again when it explains.
    data_domain : str or Domain
        The domain the data is in, i.e. the domain the model consumes.

    Raises
    ------
    NotExplainableError
        If *data_domain* is not among the accepted domains.
    """
    data_domain = Domain(data_domain)
    accepted = explainer.accepts_data_domains
    if accepted and data_domain not in accepted:
        name = getattr(explainer, "__name__", type(explainer).__name__)
        raise NotExplainableError(name, set(accepted), data_domain)


def generate_explanation(
    explainer: ExplainerBase,
    model: ModelBase,
    data: np.ndarray,
    labels: np.ndarray | None = None,
    targets: Targets | int = "predicted",
    call_params: dict | None = None,
    encoder: object | None = None,
    indices: list | None = None,
    n_samples: int = 5,
    prng: np.random.Generator | None = None,
    device: str = "cpu",
    save_path: Path | str | None = None,
    visualization_type: Sequence[str] | str = ("points",),
    data_domain: str | Domain = Domain.TIME,
    threshold: float = 0.5,
    batch_size: int | None = None,
    metadata: Sequence | None = None,
    sampling_rate: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Explanation:
    """
    Generate an explanation for the given indices or for random samples.

    Set *indices* to an empty list or ``None`` to choose random samples.

    Parameters
    ----------
    explainer : ExplainerBase
        The configured explainer to run, e.g.
        ``IntegratedGradientsExplainer(n_steps=20)``. It is stored on the
        returned :attr:`~xai4tsc.xai.Explanation.explainer`.
    model : ModelBase
        Model to explain.
    data : np.ndarray
        Dataset to generate an explanation for.
    labels : np.ndarray, optional
        Labels of the dataset, by default None. Required for
        ``targets="label"``. Without them a per-output (multi-label) model is
        recognised by its ``output_activation="sigmoid"``.
    targets : str or int, optional
        Which class to explain: ``"predicted"`` (default), ``"label"``
        (ground truth), ``"all"`` (one explanation per class), or a class index
        *k*, which explains output *k* for every sample, whatever the model
        predicts or the sample is labelled. Under a per-output (2-D) label
        encoding the three modes stack one attribution per output;
        ``"label"`` and ``"predicted"`` then set ``Explanation.target_mask`` to
        say which of them apply per sample. An index gives a single-target
        explanation in every encoding, the same as
        ``Explanation.for_target(k)`` of ``"all"`` without its *K - 1* other
        passes.
    threshold : float, optional
        Decision threshold on a per-output probability, 0.5 by default. Only
        read for a per-output (multi-label) encoding with
        ``targets="predicted"``, where it decides which outputs each sample is
        explained for.
    batch_size : int, optional
        Samples per forward pass when the model is queried for its predictions
        (``targets="predicted"``), see
        :func:`~xai4tsc.models.base.predict_probs`. ``None`` (default) runs all
        explained samples at once. The explainer's own forward passes are set on
        the explainer.
    call_params : dict, optional
        Per-call options given into the explainer's ``explain()`` as keyword
        arguments, by default None. Construction options go to the explainer's
        constructor; use this for options an explainer takes per call. Recorded
        on the returned explanation so the re-explaining metrics replay the same
        call.
    encoder : object, optional
        Fitted label encoder, used to name the explained classes. ``None`` by
        default, in which case classes are named by index and the class count
        is the model's output width.
    indices : list, optional
        Indices of samples to explain, by default None
    n_samples : int, optional
        Number of random samples to explain if no indices supplied, by default 5
    prng : np.random.Generator, optional
        Generator used to pick random sample indices. When ``None`` a generator
        seeded with :data:`~xai4tsc.DEFAULT_SEED` is used, so the selection is
        reproducible. Pass one generator to several explainers to have them
        all explain the same samples.
    device : str, optional
        Device to calculate on, by default ``"cpu"``.
    save_path : Path | str, optional
        Path to save the explanation visualisation to, by default None
    visualization_type : Sequence[str] or str, optional
        Plot styles to render when saving, by default ``("points",)``. A single
        style may be given as a string.
    data_domain : str or Domain, optional
        Signal domain *data* is expressed in, i.e. the domain the model consumes
        (``"time"`` by default; see :attr:`xai4tsc.data.DatasetBase.data_domain`).
        A plain attributor explains in this domain; a domain-changing explainer is
        refused on data it cannot transform from.
    metadata : sequence or pandas.DataFrame, optional
        Per-sample metadata rows aligned to *data*. The rows of the explained
        samples become :attr:`Explanation.metadata`, which the ground-truth
        metrics score against and the plots take each sample's sampling rate from.
    sampling_rate : float, optional
        Sampling rate in Hz of *data*, for the plot axes when neither the metadata
        nor the explainer's transform records one (see :func:`plot_exp`).
    vmin, vmax : float, optional
        Fixed colour limits for the plots, given together (see :func:`plot_exp`).

    Returns
    -------
    Explanation
        An object of the Explanation dataclass.

    Raises
    ------
    TypeError
        If *explainer* is not an :class:`~xai4tsc.xai.ExplainerBase` instance.
    ValueError
        If there is nothing to explain (no *indices* and no positive
        *n_samples*), an index is out of range, or *targets* is a class index
        outside ``[0, n_outputs)``.
    """
    if not isinstance(explainer, ExplainerBase):
        raise TypeError(
            "explainer must be an ExplainerBase instance, e.g. "
            f"IntegratedGradientsExplainer(), got {explainer!r}."
        )
    if isinstance(targets, int | np.integer) and not isinstance(targets, bool):
        targets = int(targets)
    else:
        _check_option("targets", targets, Targets)
    if (vmin is None) != (vmax is None):
        # Checked here too, so a typo fails before the attribution is computed.
        raise ValueError("vmin and vmax must be given together.")
    if isinstance(visualization_type, str):
        visualization_type = [visualization_type]
    if hasattr(metadata, "to_dict"):
        # load_saved_splits() hands metadata over as a DataFrame, where [i] would
        # look up a column.
        metadata = metadata.to_dict("records")
    for vtype in visualization_type:
        _check_option("visualization_type", vtype, RelType)
    prng = resolve_rng(DEFAULT_SEED, prng)
    if labels is None and targets == "label":
        raise ValueError(
            "targets='label' explains each sample's true class, so it needs "
            "'labels'; pass them, or use targets='predicted' or 'all'."
        )

    model.eval()
    # Samples to explain are in list form
    if indices is None and n_samples > 0:
        indices = np.arange(len(data))
        prng.shuffle(indices)
        indices = indices[:n_samples]
    elif indices is None or len(indices) == 0:
        if n_samples <= 0:
            raise ValueError(
                "Nothing to explain: pass 'indices', or a positive 'n_samples' "
                f"for random samples (got n_samples={n_samples})."
            )
        indices = np.arange(len(data))
        prng.shuffle(indices)
        indices = indices[:n_samples]
    else:
        # Explicitly requested indices are the one path numpy would fail on, and
        # it fails with a bare IndexError naming an axis rather than the setting
        # that produced it.  Both data[indices] below and the metadata lookup in
        # _get_explanation index by these, so one check covers both.
        out_of_range = [int(i) for i in indices if not 0 <= int(i) < len(data)]
        if out_of_range:
            raise ValueError(
                f"indices {out_of_range} are out of range for {len(data)} "
                f"samples (valid: 0-{len(data) - 1})."
            )

    explanation = _get_explanation(
        explainer=explainer,
        model=model,
        data=data[indices],
        labels=None if labels is None else labels[indices],
        encoder=encoder,
        call_params=call_params,
        targets=targets,
        device=device,
        orig_indices=indices,
        save_path=save_path,
        visualization_type=visualization_type,
        data_domain=data_domain,
        threshold=threshold,
        batch_size=batch_size,
        metadata=None if metadata is None else [metadata[int(i)] for i in indices],
        sampling_rate=sampling_rate,
        vmin=vmin,
        vmax=vmax,
    )
    return explanation


def _per_output_mask(
    model: ModelBase,
    exp: Explanation,
    labels: np.ndarray,
    targets: str,
    threshold: float,
    batch_size: int | None = None,
) -> np.ndarray:
    """
    Build the ``(n_outputs, n_samples)`` mask of attributions that apply.

    Parameters
    ----------
    model : ModelBase
        The model, queried for ``"predicted"``.
    exp : Explanation
        The explanation under construction, for its ``data``.
    labels : np.ndarray
        Multi-hot labels, shape ``(n_samples, n_outputs)``.
    targets : str
        ``"label"`` for the outputs a sample truly carries, anything else for
        those the model puts over *threshold*.
    threshold : float
        Decision threshold on the per-output probability.
    batch_size : int, optional
        Samples per forward pass, ``None`` for one pass.

    Returns
    -------
    np.ndarray
        Boolean mask, transposed so the target axis leads like the stack's.
    """
    if targets == "label":
        return np.asarray(labels).astype(bool).T
    # predict_probs applies the model's own output activation, which for a
    # per-output model is a sigmoid - so this is a per-label probability and
    # not a share of a competitive softmax.
    return (predict_probs(model, exp.data, batch_size) >= threshold).T


def _get_explanation(
    explainer: ExplainerBase,
    model: ModelBase,
    data: np.ndarray,
    labels: np.ndarray,
    encoder: object,
    call_params: dict | None = None,
    targets: Targets | int = "predicted",
    device: str = "cpu",
    orig_indices: np.ndarray | None = None,
    save_path: Path | None = None,
    visualization_type: Sequence[str] = ("points",),
    data_domain: str | Domain = Domain.TIME,
    threshold: float = 0.5,
    batch_size: int | None = None,
    metadata: list | None = None,
    sampling_rate: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Explanation:
    """
    Use the supplied parameters to explain the given samples.

    Parameters
    ----------
    explainer : ExplainerBase
        The explainer to run.
    model : ModelBase
        Model to use.
    data : np.ndarray
        Samples to use.
    labels : np.ndarray
        Target labels.
    encoder : object
        Fitted label encoder for the labels
    call_params : dict, optional
        Per-call options given into the explainer's ``explain()`` as keyword
        arguments, by default None. Recorded on the returned explanation so the
        re-explaining metrics replay the same call.
    targets : str or int, optional
        Which class each attribution explains: ``"predicted"`` (default) the
        model's own top class, ``"label"`` the sample's true class, ``"all"``
        one attribution per class stacked on a leading axis, or a class index
        explained for every sample. Under a per-output
        (2-D) label encoding all three stack one attribution per output;
        ``"label"`` and ``"predicted"`` then set
        :attr:`~xai4tsc.xai.Explanation.target_mask` to say which of them apply
        per sample.
    device : str, optional
        Device to calculate on, by default "cpu"
    orig_indices : np.ndarray, optional
        Original indices of the supplied samples, by default None
    save_path : Path, optional
        Path to save visualisation to, by default None
    visualization_type : Sequence[str], optional
        Plot styles to render when saving, by default ``("points",)``.
    data_domain : str or Domain, optional
        Signal domain *data* is expressed in, i.e. the domain the model consumes
        (``"time"`` by default; see :attr:`xai4tsc.data.DatasetBase.data_domain`).
        A plain attributor explains in this domain, so it is what the resulting
        ``explanation_domain`` becomes; a domain-changing explainer declares which
        domains it can consume and is refused on the others.
    threshold : float, optional
        Decision threshold on a per-output probability, 0.5 by default. Only
        read for a per-output (multi-label) encoding with
        ``targets="predicted"``, where it decides which outputs a sample is
        explained for, i.e. what
        :attr:`~xai4tsc.xai.Explanation.target_mask` records.
    batch_size : int, optional
        Samples per forward pass when the model is queried for its predictions,
        ``None`` for one pass.
    metadata : list, optional
        Metadata rows aligned to *data*, set as :attr:`Explanation.metadata`
        before plotting.
    sampling_rate : float, optional
        Fallback sampling rate in Hz for the plot axes (see :func:`plot_exp`).
    vmin, vmax : float, optional
        Fixed colour limits for the plots (see :func:`plot_exp`).

    Returns
    -------
    Explanation
        A dataclass containing the explanation and other relevant information.

    Raises
    ------
    NotExplainableError
        If the explainer cannot consume data in *data_domain*.
    ValueError
        If *targets* is a class index outside ``[0, n_outputs)``.
    """
    data_domain = Domain(data_domain)
    check_explainable(explainer, data_domain)

    # Derive the realized explanation domain. A plain attributor assigns relevance
    # to the features it was given, so its explanation is in the data's own domain.
    # For a domain-changing explainer it is the sole declared member; multi-capability
    # ones (e.g. FreqRISE) must set exp.explanation_domain themselves inside
    # explain() and are validated below.
    domains = explainer.explanation_domains
    if explainer.explains_in_data_domain:
        realized_domain = data_domain
    else:
        realized_domain = next(iter(domains)) if len(domains) == 1 else Domain.TIME

    # Create explanation data structure
    exp = Explanation(
        explainer=explainer,
        explainer_call_params=dict(call_params or {}),
        explanation_type=explainer.explanation_type,
        exp_values=None,
        data=data,
        labels=labels,
        encoder=encoder,
        indices=orig_indices,
        meta=None,
        data_domain=data_domain,
        explanation_domain=realized_domain,
        transform=getattr(explainer, "transform", None),
    )

    # A 2-D target is one column per model output, per the contract the data
    # layer fixes (1-D encodes class indices, 2-D one column per output). There
    # a prediction is a *set* of labels, so no mode can name one class per
    # sample: all three stack one attribution per output and differ only in the
    # mask saying which of them apply. The alternative is what used to happen
    # and was silently wrong - "label" argmaxed the multi-hot row and explained
    # only its first active output, and "predicted" argmaxed a softmax over
    # outputs that do not compete.
    # Without labels, a sigmoid head is what says the outputs are per-label.
    per_output = (
        np.ndim(labels) > 1
        if labels is not None
        else getattr(model, "output_activation", "softmax") == "sigmoid"
    )

    # Without an encoder the model's output width is the class count, and plots
    # name the classes by index.
    def n_outputs() -> int:
        """Return the class count: the encoder's, else the model's output width."""
        if encoder is not None:
            return len(encoder.classes_)
        return predict_probs(model, exp.data[:1]).shape[1]

    if not isinstance(targets, str):
        # A fixed class: one pass, a single target in every encoding, since one
        # output per sample is exactly what a per-output stack row holds too.
        n = n_outputs()
        if not 0 <= targets < n:
            raise ValueError(
                f"targets={targets} is not a class index of this model; it has "
                f"{n} outputs (valid: 0-{n - 1})."
            )
        method_targets = [targets] * len(data)
        exp.exp_values = explainer.explain(
            model, exp, device, method_targets, **exp.explainer_call_params
        )
        exp.explained_targets = np.asarray(method_targets, dtype=int)
    elif targets == "all" or per_output:
        # One attribution per class, stacked on a leading axis. The container is
        # derived from what the explainer actually returns, not from `data`:
        # frequency is (n, C, F), time-frequency is (n, C, n_freq, n_time), and
        # freq/TF outputs may be complex.
        n_classes = n_outputs()
        exp_values = None
        for ind in range(n_classes):
            relevance = explainer.explain(
                model, exp, device, [ind] * len(data), **exp.explainer_call_params
            )
            if exp_values is None:
                exp_values = np.empty(
                    (n_classes, *relevance.shape), dtype=relevance.dtype
                )
            exp_values[ind] = relevance
        exp.exp_values = exp_values
        if per_output and targets != "all":
            exp.target_mask = _per_output_mask(
                model, exp, labels, targets, threshold, batch_size
            )
        # `explained_targets` names one class per sample, which a stack does
        # not have: it stays unset here and is set by whoever reduces the stack
        # to a single target.
        exp.validate_target_mask()
    elif targets == "label":
        # Captum targets must be per-sample integer class indices, which a 1-D
        # label column already is.
        method_targets = np.asarray(labels).astype(int).tolist()
        exp.exp_values = explainer.explain(
            model, exp, device, method_targets, **exp.explainer_call_params
        )
        exp.explained_targets = np.asarray(method_targets, dtype=int)
    else:
        # Explain the model's predicted class for each sample.
        method_targets = (
            predict_probs(model, exp.data, batch_size).argmax(axis=1).tolist()
        )
        exp.exp_values = explainer.explain(
            model, exp, device, method_targets, **exp.explainer_call_params
        )
        exp.explained_targets = np.asarray(method_targets, dtype=int)

    exp.metadata = metadata

    # Save results as specified
    if save_path is not None:
        plot_exp(
            exp,
            save_path=save_path,
            visualization_type=visualization_type,
            sampling_rate=sampling_rate,
            vmin=vmin,
            vmax=vmax,
        )
    return exp


def _class_label(names: list[str], index: int) -> str:
    """
    Return the display name of class *index*, or the index itself when unnamed.

    An encoder exposing no classes gives an empty name list, in which case the
    index is the only identifier available.
    """
    return names[index] if 0 <= index < len(names) else str(index)


def _grid_labels(exp: Explanation, signal_length: int, fs: float | None) -> dict:
    """
    Return the tick values and axis labels for one sample's plot.

    Parameters
    ----------
    exp : Explanation
        The explanation; a frequency or time-frequency one needs its transform.
    signal_length : int
        Length ``T`` of the time-domain series.
    fs : float or None
        The sample's sampling rate in Hz, or ``None`` when unknown.

    Returns
    -------
    dict
        Keyword arguments for :func:`~xai4tsc.utils.plot.plot_relevance`,
        :func:`~xai4tsc.utils.plot.plot_relevance_f` or
        :func:`~xai4tsc.utils.plot.plot_relevance_tf`; empty when the transform
        does not describe its grid, which leaves the axes in bin indices.
    """
    if exp.explanation_domain == Domain.TIME:
        if fs is None:
            return {"xlabel": "Time [samples]"}
        return {"x_values": np.arange(signal_length) / fs, "xlabel": "Time [s]"}
    try:
        freqs = exp.transform.freqs(signal_length, fs)
    except NotImplementedError:
        return {}
    unit = "Hz" if fs is not None else "cycles per series"
    if exp.explanation_domain == Domain.FREQUENCY:
        return {"freqs": freqs, "xlabel": f"Frequency [{unit}]"}
    labels = {"freqs": freqs, "ylabel": f"Frequency [{unit}]"}
    times = getattr(exp.transform, "times", None)
    if times is not None:
        labels["times"] = times(signal_length, fs)
        labels["xlabel"] = "Time [s]" if fs is not None else "Time [samples]"
    return labels


def plot_exp(
    exp: Explanation,
    norm: bool = True,
    save_path: Path | str | None = None,
    visualization_type: Sequence[str] = ("points",),
    sampling_rate: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """
    Render and save relevance plots for every sample in *exp*.

    Plots are written flat under *save_path*, one file per sample (and, for
    ``targets="all"`` explanations, per class), named
    ``relevance_index_<idx>_class_<name>...`` so samples sharing a directory do
    not overwrite one another. ``<name>`` is the class the attribution explains
    (``exp.explained_targets``, falling back to ``exp.labels``), spelled as
    :func:`~xai4tsc.data.base.class_names` spells it - so a multi-hot class reads
    ``0-0-1`` rather than ``[0 0 1]``, which is not a usable filename - and then
    reduced to filesystem-safe characters.

    The renderer is chosen by ``exp.explanation_domain``:
    time-domain explanations use the 1-D
    :func:`~xai4tsc.utils.plot.plot_relevance` overlay styles; frequency and
    time-frequency explanations use :func:`~xai4tsc.utils.plot.plot_relevance_f`
    and :func:`~xai4tsc.utils.plot.plot_relevance_tf` respectively. Frequency and
    time-frequency explanations plot against the transformed signal, derived on
    demand via ``exp.transform``. Axes are in seconds and Hz when a sampling rate
    is known: the one the sample's metadata records, else the transform's ``fs``,
    else *sampling_rate* (see
    :func:`~xai4tsc.evaluation._ground_truth.sampling_rates`); otherwise in samples
    and cycles per series.

    Parameters
    ----------
    exp : Explanation
        The explanation to render. Multi-target ("all") explanations are detected
        via :func:`~xai4tsc.xai.is_multi_target` (domain-aware), so a single-target
        time-frequency explanation is not mistaken for a multi-target one.
    norm : bool, optional
        Whether to normalize explanation values, by default True.
    save_path : Path | str | None, optional
        Directory to save the plots to, by default None.
    visualization_type : Sequence[str], optional
        Overlay styles for time / frequency plots: any of ``"points"`` (default),
        ``"background"``, ``"intensity"``, ``"graph"``, or ``"bar"``. Ignored for
        time-frequency, which renders a single fixed heatmap view.
    sampling_rate : float, optional
        Sampling rate in Hz of the data, used when neither the metadata nor the
        transform records one. Without any rate the time axis is in samples.
    vmin, vmax : float, optional
        Fixed colour limits, given together, passed to every plot so samples,
        classes and explanations drawn with the same limits share one colour
        scale (e.g. ``-m, m`` with ``m`` the largest absolute relevance of all of
        them). Without them each plot scales on its own.

    Raises
    ------
    ValueError
        If *exp* is a frequency / time-frequency explanation but carries no
        ``exp.transform`` to derive the transformed signal from, or
        *sampling_rate* is not positive, or only one of *vmin* and *vmax* is
        given.
    """
    save_path = Path(save_path) if isinstance(save_path, str) else save_path
    save_path.mkdir(parents=True, exist_ok=True)

    is_transformed = exp.explanation_domain in (Domain.FREQUENCY, Domain.TIME_FREQUENCY)
    if is_transformed and exp.transform is None:
        raise ValueError(
            f"Cannot plot a {exp.explanation_domain.value} explanation without "
            "exp.transform (the domain transform); none is set."
        )

    # Frequency / time-frequency explanations plot against the transformed signal,
    # derived on demand; time-domain explanations plot against the raw series.
    if is_transformed:
        signal = (
            exp.transform.forward(torch.as_tensor(exp.data, dtype=torch.float32))
            .cpu()
            .numpy()
        )
    else:
        signal = exp.data

    signal_length = exp.data.shape[-1]
    # Imported here: the evaluation package imports this one.
    from ..evaluation._ground_truth import sampling_rates

    _check_fs(sampling_rate, "sampling_rate")
    limits = {"vmin": vmin, "vmax": vmax}
    fs = exp.transform.fs if exp.transform is not None else None
    rates = sampling_rates(
        exp.metadata, exp.data.shape[0], fs if fs is not None else sampling_rate
    )

    multi_target = is_multi_target(exp)
    names = class_names(exp.encoder)
    if multi_target:
        explained = None
    else:
        explained = (
            exp.explained_targets if exp.explained_targets is not None else exp.labels
        )

    for sample_ind in range(exp.data.shape[0]):
        signal_i = signal[sample_ind : sample_ind + 1]
        idx = exp.indices[sample_ind]
        # Normalise both target modes to a list of (label, relevance) pairs so the
        # per-domain dispatch below is written once. Multi-target stacks a class
        # axis first: exp_values[class, sample]; single-target is exp_values[sample].
        if multi_target:
            # A target_mask means this sample is explained for only some of the
            # stacked targets - plotting the rest would draw an attribution for
            # a label the sample does not carry, which reads as a real finding.
            items = [
                (
                    _class_label(names, class_ind),
                    exp.exp_values[class_ind, sample_ind : sample_ind + 1],
                )
                for class_ind in range(exp.exp_values.shape[0])
                if exp.rows_for_target(class_ind)[sample_ind]
            ]
        else:
            items = [
                (
                    _class_label(names, int(explained[sample_ind])),
                    exp.exp_values[sample_ind : sample_ind + 1],
                )
            ]

        axes = _grid_labels(exp, signal_length, rates[sample_ind])
        for label, relevance_i in items:
            # The label reaches the filesystem, and a class name may come from
            # an encoder's `classes` argument, so a '/' in it would write into
            # a subdirectory. A generated name - an index, or a dash-joined
            # multi-hot row - slugs to itself.
            base = (
                save_path / f"relevance_index_{idx}_class_{_filename_slug(label, '?')}"
            )
            if exp.explanation_domain == Domain.TIME_FREQUENCY:
                # Time-frequency renders a single fixed heatmap view (no rel_type).
                fig_path = Path(f"{base}_timefrequency.png")
                plot_relevance_tf(
                    signal_i, relevance_i, save_path=fig_path, **limits, **axes
                )
            else:
                plotter = (
                    plot_relevance
                    if exp.explanation_domain == Domain.TIME
                    else plot_relevance_f
                )
                infix = "" if exp.explanation_domain == Domain.TIME else "_frequency"
                for vtype in visualization_type:
                    fig_path = Path(f"{base}{infix}_{vtype}.png")
                    plotter(
                        signal_i,
                        relevance_i,
                        rel_type=vtype,
                        save_path=fig_path,
                        **limits,
                        **axes,
                    )

            logger.info(
                "Saved %s explanation for sample with index %s to:\n%s",
                exp.explanation_domain.value,
                idx,
                fig_path,
            )


EXPLAINERS = {
    "integrated_gradients": feature_attribution.IntegratedGradientsExplainer,
    "guided_backpropagation": feature_attribution.GuidedBackpropagationExplainer,
    "deconvolution": feature_attribution.DeconvolutionExplainer,
    "deeplift": feature_attribution.DeepLiftExplainer,
    "occlusion": feature_attribution.OcclusionExplainer,
    "tshap": feature_attribution.TSHAPExplainer,
    "sign": wrappers.SignExplainer,
    "freqrise": freqrise.FreqRISEExplainer,
    "frequency": explanation_domains.FrequencyExplainer,
    "timefrequency": explanation_domains.TimeFrequencyExplainer,
    "random_frequency": random_baseline.RandomFrequencyExplainer,
    "random_timefrequency": random_baseline.RandomTimeFreqExplainer,
}
