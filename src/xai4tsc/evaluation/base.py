"""Evaluator base classes: ``EvaluatorBase`` ABC and ``QuantusEvaluator``."""

from __future__ import annotations

import copy
import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import quantus as q
import torch

from .._random import resolve_rng
from ..models.base import predict_probs
from ..utils.utils import _accepts_named, dict_to_args
from ..xai._types import DataType, Domain
from .quantus_groups import (
    quantus_requires_explain_func,
    quantus_requires_native_domain,
    quantus_requires_s_batch,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn

    from ..xai._types import Explanation

logger = logging.getLogger(__name__)

# Params whose values (float in 0.0-1.0) represent a fraction of series length T
# and are converted to integers at runtime: max(1, int(fraction * T)).
# Keys = Quantus class; values = set of param names that accept T-fractions.
# Named _T to distinguish from future _fraction_params_C (channel-relative params).
_fraction_params_T: dict[type[q.Metric], set[str]] = {  # noqa: N816 — _T denotes time axis
    q.FaithfulnessCorrelation: {"subset_size"},
    q.TopKIntersection: {"k"},
}

# Per-metric constructor defaults for QuantusEvaluator, filling in values whose
# Quantus defaults are sized for images rather than series.
# Keys are Quantus classes; values map param names to scalars or callables.
# Callables receive the x_batch array (shape B, C, T) and return a scalar, so a
# default that depends on the *model* has no home here.
# Float values for params listed in _fraction_params_T are treated as fractions
# of series length T and converted to integers at runtime.
eval_metric_defaults: dict[type[q.Metric], dict] = {
    q.FaithfulnessCorrelation: {
        # 5 % of series length; Quantus default (224) is ImageNet-sized
        "subset_size": 0.05,
    },
    q.TopKIntersection: {
        # 10 % of series length; Quantus default (1000) exceeds most TSC series
        "k": 0.1,
    },
    q.MPRT: {
        # One score per randomised layer. With return_aggregate (the framework
        # default) Quantus asserts that one of the two correlation reductions is
        # on; without it the result is a dict rather than a score.
        "return_last_correlation": True,
    },
    q.SmoothMPRT: {
        "return_last_correlation": True,
    },
}


def _apply_fraction_params(
    quantus_class: type[q.Metric], params: dict, data: np.ndarray
) -> dict:
    """
    Convert fraction params (float in 0.0-1.0) to integers using series length T.

    Parameters
    ----------
    quantus_class : type[quantus.Metric]
        Quantus metric class, used to look up which params are fraction params.
    params : dict
        Param dict to process (not mutated).
    data : np.ndarray
        Input batch of shape ``(B, C, T)``.

    Returns
    -------
    dict
        Copy of *params* with fraction values replaced by integers.
    """
    fraction_keys = _fraction_params_T.get(quantus_class, set())
    if not fraction_keys:
        return params
    t = data.shape[-1]
    result = {}
    for k, v in params.items():
        if k in fraction_keys and isinstance(v, float) and 0.0 < v <= 1.0:
            result[k] = max(1, int(v * t))
        else:
            result[k] = v
    return result


class EvaluatorBase(ABC):
    """
    Base class for all XAI evaluation metrics.

    Subclass this and implement :meth:`evaluate`, then pass an instance to
    :func:`~xai4tsc.evaluation.evaluate`. A ``METRICS`` value is a *callable
    producing an evaluator*, so a subclass (instantiated with its constructor
    params) fits that catalog directly.

    Example::

        class MyEvaluator(EvaluatorBase):
            metric_name = "my_metric"

            def evaluate(self, model, explanation, data, labels, device="cpu", **kw):
                return float(np.mean(np.abs(explanation.exp_values)))

    Domain applicability
    --------------------
    Like explainers, evaluators declare where they apply via Quantus-style class
    attributes: :attr:`data_applicability` (a set of ``DataType`` members) and, on two
    axes, which explanation domains they can score.

    - :attr:`required_domains` names the domains outright (an empty set means any),
      which is what a metric defined *for* a domain uses, e.g. a frequency
      perturbation curve.
    - :attr:`requires_native_domain` instead ties the metric to the **model-native
      domain**: the domain the model's inputs live in
      (:attr:`xai4tsc.Explanation.data_domain`). A metric that perturbs the input and
      re-queries the model needs this, because that is the space it can predict in -
      the time domain for a model trained on raw series, the frequency domain for one
      trained on spectra.

    Read the two together via
    :func:`~xai4tsc.evaluation.evaluate.required_domains_for`, which resolves the
    native rule against a given data domain. A metric whose result does not
    contain the explanation's domain cannot score it.

    Contract — attributions are real-valued
    ---------------------------------------
    Metric backends operate on **real** attributions: Quantus preprocessing and the
    perturbation metrics' ``np.argsort`` are undefined on complex arrays. Frequency /
    time-frequency explanations may be **complex** (the explanation-space wrappers
    transform the relevance itself), while others in the same domain are real
    (FreqRISE, random baselines). Backend evaluators must therefore pass attributions
    through :meth:`real_attribution` before handing them to the underlying metric.
    """

    metric_name: str = ""
    """Human-readable name of the metric."""

    data_applicability: ClassVar[set[DataType]] = {DataType.AGNOSTIC}
    """Data domains this evaluator applies to (Quantus-style; defaults to agnostic)."""

    required_domains: ClassVar[set[Domain]] = set()
    """Explanation domains this evaluator requires; empty means any domain."""

    requires_native_domain: ClassVar[bool] = False
    """Whether the explanation must be in the model-native domain (see above)."""

    requires_ground_truth: ClassVar[bool] = False
    """Whether the metric scores against the dataset's ground-truth regions, so an
    explanation whose samples have none for their explained class cannot be scored
    (see :func:`~xai4tsc.evaluation.evaluate.check_scorable`)."""

    @staticmethod
    def real_attribution(a_batch: np.ndarray | None) -> np.ndarray | None:
        """
        Reduce a complex attribution to its magnitude; pass real arrays through.

        Frequency / time-frequency explanations may be complex; metric backends
        operate on real values, so complex attributions are reduced to magnitude
        (``np.abs``). Real attributions are returned unchanged so the metric's own
        ``abs`` handling still governs them.

        Parameters
        ----------
        a_batch : np.ndarray or None
            The attribution array (possibly complex), or ``None``.

        Returns
        -------
        np.ndarray or None
            A real-valued attribution, or ``None`` if *a_batch* was ``None``.
        """
        if a_batch is not None and np.iscomplexobj(a_batch):
            return np.abs(a_batch)
        return a_batch

    @abstractmethod
    def evaluate(
        self,
        model: nn.Module,
        explanation: Explanation,
        data: np.ndarray,
        labels: np.ndarray,
        device: str = "cpu",
        **kwargs: object,
    ) -> float | np.ndarray:
        """
        Run the evaluation metric.

        Parameters
        ----------
        model :
            The PyTorch model being explained (an :class:`~torch.nn.Module`).
        explanation :
            :class:`~xai4tsc.xai.Explanation` dataclass containing
            ``exp_values``, ``data``, ``labels``, and ``encoder``.
        data : np.ndarray
            Input samples to evaluate on.
        labels : np.ndarray
            The class each sample is scored on; through
            :func:`~xai4tsc.evaluate` the class its attribution explains.
        device : str
            Compute device.
        **kwargs :
            Additional metric-specific options.

        Returns
        -------
        float or np.ndarray
            Metric score(s).
        """


class QuantusEvaluator(EvaluatorBase):
    """
    The single adapter for every `Quantus`_ metric.

    .. _Quantus: https://github.com/understandingai/Quantus

    Initialized with the Quantus metric **class** and its constructor parameters;
    the Quantus instance itself is built at evaluation time, because some of its
    defaults depend on the data and the model.

    Example::

        evaluator = QuantusEvaluator(
            quantus.FaithfulnessCorrelation,
            normalise=True,
            abs=True,
            disable_warnings=True,
        )
        score = xai4tsc.evaluate(evaluator, model, explanation, data, labels)

    Domain applicability
    --------------------
    Which explanation domains a Quantus metric can score depends on what the metric
    reads: one that reads only the attribution applies in any
    domain, while one that perturbs the input and re-queries the model needs the
    model-native domain. :attr:`requires_native_domain` is therefore set per metric
    class from :data:`~xai4tsc.evaluation.quantus_groups.QUANTUS_GROUPS`; the class
    attribute is the conservative ``True`` default.
    """

    requires_native_domain: ClassVar[bool] = True
    """Conservative default; the instance relaxes it per metric class."""

    def __init__(
        self, quantus_class: type[q.Metric], **metric_class_params: object
    ) -> None:
        """
        Instantiate the evaluator for a Quantus metric class.

        Parameters
        ----------
        quantus_class : type[quantus.Metric]
            The Quantus metric class, e.g. ``quantus.PixelFlipping``. A class
            missing from :data:`~xai4tsc.evaluation.quantus_groups.QUANTUS_GROUPS`
            is treated as needing the model-native domain.
        **metric_class_params
            Keyword arguments forwarded to the Quantus class ``__init__``.
            Float values between 0.0 and 1.0 for params listed in
            ``_fraction_params_T`` are treated as fractions of series
            length T and converted to integers at evaluation time.
            A ``perturb_func`` is a callable, as Quantus expects; without one the
            metric keeps Quantus' own default function. One that names ``shape``
            or ``rng``, such as
            :func:`~xai4tsc.utils.perturbation.baseline_replacement`, gets them
            bound into ``perturb_func_kwargs`` (see :meth:`evaluate`).

        Raises
        ------
        TypeError
            If *quantus_class* is not a ``quantus.Metric`` subclass, e.g. a
            metric's display name.
        """
        is_class = isinstance(quantus_class, type)
        if not (is_class and issubclass(quantus_class, q.Metric)):
            raise TypeError(
                "QuantusEvaluator takes a quantus.Metric subclass, e.g. "
                f"quantus.PixelFlipping, got {quantus_class!r}."
            )
        self.quantus_class = quantus_class
        self._metric_class_params = metric_class_params
        self.metric_name = quantus_class.__name__
        self.requires_native_domain = quantus_requires_native_domain(quantus_class)
        self._requires_explain_func = quantus_requires_explain_func(quantus_class)
        self.requires_ground_truth = quantus_requires_s_batch(quantus_class)

    def evaluate(
        self,
        model: nn.Module,
        explanation: Explanation,
        data: np.ndarray,
        labels: np.ndarray,
        device: str = "cpu",
        channel_first: bool = True,
        seed: int | None = None,
        **call_params: object,
    ) -> float | np.ndarray:
        """
        Instantiate the Quantus metric and run it.

        The metric is reinstantiated on each call to avoid state leakage
        between evaluations.

        Parameters
        ----------
        model :
            The model being explained.
        explanation : Explanation
            The explanation to score; supplies the attribution and its domain.
        data : np.ndarray
            Input samples in the framework's canonical ``(B, C, T)`` order.
        labels : np.ndarray
            The class each sample is scored on; through
            :func:`~xai4tsc.evaluate` the class its attribution explains.
        device : str
            Compute device.
        channel_first : bool
            Axis order of *data*, passed straight to the Quantus metric. The default
            matches the framework's canonical ``(B, C, T)``; set it to ``False`` for
            channel-last inputs. Left to Quantus it is guessed from the shape, and
            the guess is wrong for an input with more channels than timesteps.
        seed : int or None
            Makes a random metric's score repeat. Most Quantus metrics draw from
            numpy's global stream and take no seed (the noise of Avg-Sensitivity,
            Faithfulness Correlation's subsets), so the call runs with numpy's and
            torch's global streams seeded with it (modulo ``2**32``, numpy's
            limit), and both are restored afterwards, torch's on every device:
            the caller's streams are where they were before. ``None``
            leaves the global streams alone, so the metric draws from them as they
            are. It is also offered to the metrics that declare a ``seed`` (the
            MPRT family, Random Logit), since the others raise on an argument they
            do not name; a seed in ``metric_class_params`` wins there.
            It also seeds the ``rng`` bound into a configured ``perturb_func`` that
            names one; ``None`` then draws from OS entropy, as
            :func:`~xai4tsc.resolve_rng` does. With ``shape`` (the per-sample shape
            of the scored inputs) it goes into ``perturb_func_kwargs`` under the
            user's own entries, so a value given there wins.
            Named explicitly rather than left to ``**call_params`` so it reaches
            the metric's constructor instead of its ``__call__``.
        **call_params
            Further keyword arguments for the Quantus metric's ``__call__``,
            filtered to its signature. ``softmax`` defaults to whether
            ``model.output_activation`` is ``"softmax"`` (``True`` for a module
            without the attribute, as in :func:`~xai4tsc.models.base.predict_probs`);
            a value given here wins.

        Returns
        -------
        float or np.ndarray
            The metric's score(s).
        """
        quantus_class = self.quantus_class

        # 1. Fill in framework defaults for params the user didn't specify.
        raw_defaults = eval_metric_defaults.get(quantus_class, {})
        auto_params = {
            k: v(data) if callable(v) else v
            for k, v in raw_defaults.items()
            if k not in self._metric_class_params
        }
        auto_params = _apply_fraction_params(quantus_class, auto_params, data)

        # 2. Process user-supplied params: convert fractions.
        user_params = _apply_fraction_params(
            quantus_class, dict(self._metric_class_params), data
        )

        # Quantus aggregates with np.mean when return_aggregate is on, so a single
        # NaN sample poisons the whole score.
        # Only the metrics that declare a seed may be given one; the rest reject
        # unknown keyword arguments outright.
        seed_param = (
            {"seed": seed}
            if seed is not None and _accepts_named(quantus_class.__init__, "seed")
            else {}
        )
        merged = {
            "aggregate_func": np.nanmean,
            **seed_param,
            **auto_params,
            **user_params,
        }

        # A configured function that names shape / rng gets them; Quantus' own
        # default is never touched, since perturb_func is then unset.
        x_batch = self._domain_inputs(explanation, data)
        perturb_func = merged.get("perturb_func")
        if perturb_func is not None and _accepts_named(
            quantus_class.__init__, "perturb_func_kwargs"
        ):
            bound: dict[str, object] = {}
            if _accepts_named(perturb_func, "shape"):
                bound["shape"] = x_batch.shape[1:]
            if _accepts_named(perturb_func, "rng"):
                bound["rng"] = resolve_rng(seed)
            if bound:
                merged["perturb_func_kwargs"] = {
                    **bound,
                    **(merged.get("perturb_func_kwargs") or {}),
                }

        # 3. Metrics that re-explain need a callable, and one needs the class count.
        extra_call: dict[str, object] = {}
        if self._requires_explain_func:
            merged = {
                **self._model_dependent_params(quantus_class, model, data),
                **merged,
            }
            extra_call["explain_func"] = self._make_explain_func(explanation, device)

        # 4. Localisation metrics score against the dataset's ground truth, and
        #    only samples that have one can be scored at all.
        keep: np.ndarray | None = None
        if self.requires_ground_truth:
            s_batch, keep = self._ground_truth_batch(explanation, data)
            extra_call["s_batch"] = s_batch

        init_params = dict_to_args(merged, quantus_class.__init__)
        metric = quantus_class(**(init_params or {}))

        # Quantus keeps a non-empty explain_func_kwargs by reference and writes
        # `device` into it, and only the outer call_params dict was copied on the
        # way in - so a nested one is still the caller's own dict. Copy it so the
        # call does not mutate what the caller passed.
        if isinstance(call_params.get("explain_func_kwargs"), dict):
            call_params = {
                **call_params,
                "explain_func_kwargs": dict(call_params["explain_func_kwargs"]),
            }

        # The axis order is stated rather than left to Quantus, which infers it from
        # the shape and gets it wrong for an input with more channels than timesteps.
        # Quantus' softmax default differs per metric; the model's own activation
        # decides instead, so independent sigmoid outputs are never renormalised.
        softmax = getattr(model, "output_activation", "softmax") == "softmax"
        filtered_call = (
            dict_to_args(
                {
                    "channel_first": channel_first,
                    "softmax": softmax,
                    **extra_call,
                    **call_params,
                },
                metric.__call__,
            )
            or {}
        )

        # Metric backends operate on real attributions; reduce complex (freq/TF)
        # explanations to magnitude, leaving real ones untouched.
        a_batch = self.real_attribution(explanation.exp_values)
        y_batch = np.asarray(labels)

        if keep is not None:
            # Samples without a ground-truth region cannot be localised against
            # anything, so they are dropped rather than scored. An all-False mask
            # would not be caught by Quantus — its own guard counts dimensions, not
            # elements — and would score 0, pulling the mean down like a result.
            x_batch, y_batch, a_batch = x_batch[keep], y_batch[keep], a_batch[keep]

        def run() -> float | np.ndarray:
            return metric(
                model=model,
                x_batch=x_batch,
                y_batch=y_batch,
                a_batch=a_batch,
                device=device,
                **filtered_call,
            )

        if seed is None:
            return run()
        # Quantus draws from numpy's global stream and takes no seed for most
        # metrics, so seed the globals for the call and give the caller theirs back.
        # numpy takes only 32-bit seeds; a seed already in range is unchanged.
        seed = seed % 2**32
        np_state = np.random.get_state()
        try:
            # torch.manual_seed seeds every device, so every device is restored;
            # naming them keeps torch from warning on a multi-GPU machine.
            devices = range(torch.accelerator.device_count())
            with torch.random.fork_rng(devices=devices):
                np.random.seed(seed)
                torch.manual_seed(seed)
                return run()
        finally:
            np.random.set_state(np_state)

    def _ground_truth_batch(
        self, explanation: Explanation, data: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Build the ground-truth masks a localisation metric scores against.

        The masks come from the per-sample regions a dataset declares in its
        metadata (see :mod:`~xai4tsc.evaluation._ground_truth`). Quantus requires
        ``s_batch`` to have a single channel, so a region scoped to particular
        channels is unioned across them on the way out and the metric cannot tell
        which channel carried the signal. That is a lossy step, so it warns when it
        actually discards something.

        Parameters
        ----------
        explanation : Explanation
            Supplies ``metadata``, the per-sample regions for the explained samples.
        data : np.ndarray
            Input samples in ``(B, C, T)`` order; sets the mask grid.

        Returns
        -------
        tuple of np.ndarray
            ``(s_batch, keep)`` — masks of shape ``(n_keep, 1, T)`` and the boolean
            index of samples that have a region, in batch order.

        Raises
        ------
        NotScorableError
            If the explanation carries no metadata, or no sample has a region for
            the class its attribution explains. Either way there is nothing to
            localise against, and scoring the attribution anyway would produce a
            number with no meaning.
        ValueError
            If a sample's metadata is malformed.
        """
        from ._ground_truth import (
            regions_for_class,
            regions_for_sample,
            time_mask,
        )
        from .evaluate import NotScorableError

        arr = np.asarray(data)
        n_samples, n_channels, signal_length = arr.shape
        metadata = explanation.metadata

        if not metadata:
            raise NotScorableError(
                "ground_truth",
                "it scores the attribution against the dataset's ground-truth "
                "regions, and the explanation carries no metadata",
                self.metric_name,
            )

        targets = explanation.explained_targets
        masks = []
        collapsed_channels = False
        for index in range(n_samples):
            sample_meta = metadata[index] if index < len(metadata) else None
            regions = regions_for_sample(sample_meta)
            # An attribution explains one class; score it against that class's
            # evidence, not against every region the sample happens to carry.
            target = None if targets is None else targets[index]
            regions = regions_for_class(regions, target)
            # Quantus metrics support only one channel of ground truth:
            # Build the real channel count and then collapse.
            mask = time_mask(regions, n_channels, signal_length)
            flat = mask.any(axis=0)
            collapsed_channels |= n_channels > 1 and not bool((mask == flat).all())
            masks.append(flat)

        if collapsed_channels:
            logger.warning(
                "Metric %s scores one mask per sample, so the ground truth was "
                "unioned across the %d channels and the per-channel distinction "
                "is lost: a region on one channel now counts as ground truth on "
                "all of them. The score is still comparable across explainers, "
                "but it does not test whether an attribution found the right "
                "channel.",
                self.metric_name,
                n_channels,
            )

        stacked = np.asarray(masks, dtype=bool)
        keep = stacked.any(axis=1)
        if not keep.any():
            raise NotScorableError(
                "ground_truth",
                f"none of the {n_samples} explained sample(s) has a ground-truth "
                "region for its explained class",
                self.metric_name,
            )
        return stacked[keep][:, np.newaxis, :], keep

    @staticmethod
    def _make_explain_func(
        explanation: Explanation, device: str
    ) -> Callable[..., np.ndarray]:
        """
        Build the re-explain callable a ``RE_EXPLAIN`` metric needs.

        Robustness and randomisation metrics re-explain perturbed or randomised
        inputs, so they need to run the same explainer again on a model that is not
        the one the explanation was made with. They run a deep copy of the
        explanation's explainer rather than the instance itself, so each evaluation
        starts from the same state and the stored explainer is left untouched.

        The explanation's record is authoritative for *how* the explainer is
        called: its ``explainer_call_params`` are replayed, so a re-explanation is
        produced the same way as the attribution being scored. Quantus stamps
        ``device`` into its own ``explain_func_kwargs`` and forwards it, which
        this consumes from the enclosing scope instead; any other key there is
        ignored with a warning, because letting it override the record is exactly
        the divergence the record exists to prevent.

        Parameters
        ----------
        explanation : Explanation
            Supplies the explainer and the per-call parameters to replay.
        device : str
            Compute device for the re-explanations.

        Returns
        -------
        callable
            ``explain_func(model, inputs, targets, **kwargs) -> np.ndarray``.
        """
        explainer = copy.deepcopy(explanation.explainer)

        def explain_func(
            model: nn.Module,
            inputs: np.ndarray,
            targets: np.ndarray | list | None = None,
            **kwargs: object,
        ) -> np.ndarray:
            """Re-run the explainer on *inputs*; see :meth:`_make_explain_func`."""
            class_targets = (
                None
                if targets is None
                else [int(t) for t in np.asarray(targets).ravel()]
            )
            # `device` is Quantus' own injection and is already bound above; the
            # explanation's record is what decides the rest of the call.
            ignored = sorted(set(kwargs) - {"device"})
            if ignored:
                logger.warning(
                    "Ignoring explain_func_kwargs %s: explainer call options are "
                    "taken from the explanation's record (call_params), so that a "
                    "re-explanation matches the attribution being scored.",
                    ignored,
                )
            values = explainer.explain(
                model,
                np.asarray(inputs),
                device,
                class_targets,
                **explanation.explainer_call_params,
            )
            return QuantusEvaluator.real_attribution(values)

        return explain_func

    @staticmethod
    def _model_dependent_params(
        quantus_class: type[q.Metric], model: nn.Module, data: np.ndarray
    ) -> dict:
        """
        Return init params that can only be derived from the model.

        ``eval_metric_defaults`` entries are resolved from the data alone, so a
        value that depends on the model's output width has no home there.

        Parameters
        ----------
        quantus_class : type[quantus.Metric]
            The Quantus metric class.
        model : torch.nn.Module
            The model being explained.
        data : np.ndarray
            Input samples, used to infer the class count if needed.

        Returns
        -------
        dict
            Params to merge *under* the user's own, so an explicit value wins.
        """
        if quantus_class is not q.RandomLogit:
            return {}
        # Quantus defaults num_classes to 1000 (ImageNet) and samples an off-class
        # index from it, derive from the model instead.
        return {"num_classes": int(predict_probs(model, data[:1]).shape[1])}

    @staticmethod
    def _domain_inputs(explanation: Explanation, data: np.ndarray) -> np.ndarray:
        """
        Return the inputs expressed in the explanation's own domain.

        Quantus asserts that the attribution and the input correspond, so an
        attribution on a coefficient grid needs inputs on that same grid. The values
        are never read by the metrics this path serves (they are the attribution-only
        group, see :mod:`~xai4tsc.evaluation.quantus_groups`); the grid is.

        *data* is already in the right domain whenever the explanation is in the
        model-native one (``explanation_domain == data_domain``), which covers both a
        time-domain explanation of a time-domain model and a frequency explanation of
        a model trained on spectra. Only an explanation lifted *out* of the data's
        domain needs transforming.

        Parameters
        ----------
        explanation : Explanation
            The explanation being scored; supplies both domains and the transform.
        data : np.ndarray
            Inputs in the model-native domain, shape ``(B, C, T)`` in the time domain.

        Returns
        -------
        np.ndarray
            *data* unchanged when the explanation is in the data's own domain, else
            the magnitude of its coefficients in the explanation's domain.

        Raises
        ------
        ValueError
            If the explanation is in another domain and carries no transform, or if
            its domain is not reachable from the data's by a forward transform.
        """
        import torch

        if explanation.explanation_domain is explanation.data_domain:
            return data
        transform = explanation.transform
        if transform is None:
            raise ValueError(
                "Scoring a "
                f"{explanation.explanation_domain.value} explanation requires a "
                "domain transform; none was available on the explanation."
            )
        if explanation.data_domain is not Domain.TIME:
            raise ValueError(
                "Inputs can only be lifted from the time domain, but the data is "
                f"{explanation.data_domain.value} and the explanation is "
                f"{explanation.explanation_domain.value}."
            )
        coefficients = transform.forward(torch.as_tensor(np.asarray(data)))
        return np.abs(coefficients.detach().cpu().numpy()).astype(np.float32)
