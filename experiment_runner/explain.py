"""
Runner adapter for :mod:`xai4tsc.xai`.

Handles sample selection and optional saving of raw explanation values,
then delegates to the package :func:`~xai4tsc.xai.generate_explanation`
function.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from xai4tsc.data.base import class_names, decode_labels
from xai4tsc.utils.utils import _filename_slug, dict_to_args
from xai4tsc.xai.explain import _class_label, generate_explanation

from .lookups import EXPLAINERS, build_perturb_func, build_transform

if TYPE_CHECKING:
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

    from xai4tsc.models.base import ModelBase
    from xai4tsc.xai._types import Domain, Explanation
    from xai4tsc.xai.base import ExplainerBase

logger = logging.getLogger("xai4tsc.runner.explain")


def _explainer_display_name(explainer_config: dict) -> str:
    """
    Return ``"WRAPPER-BASE"`` for wrapper explainers, else the explainer name.

    Wrapper entries carry a nested ``base`` entry in their ``init_params``;
    surfacing the base explainer distinguishes e.g. ``SIGN-Integrated_Gradients``
    from ``SIGN-DeepLift`` in logs and result folders (and avoids same-name folders
    colliding).

    Parameters
    ----------
    explainer_config : dict
        A single explainer entry from ``explanation_config.explainers``.

    Returns
    -------
    str
        ``"<explainer>-<base explainer>"`` when a nested ``base`` names one,
        otherwise ``"<explainer>"``.
    """
    name = explainer_config["explainer"]
    base = (explainer_config.get("init_params") or {}).get("base")
    if isinstance(base, dict) and base.get("explainer"):
        return f"{str(name).upper()}-{base['explainer']}"
    return name


def _resolve_background_data(
    selector: str | None, splits: dict[str, np.ndarray | None] | None
) -> np.ndarray | None:
    """
    Resolve a YAML ``background_data`` selector to a split array.

    Selectors are a runner-only concept (an ndarray cannot live in YAML): the
    table maps ``"train_set"`` / ``"test_set"`` / ``"val_set"`` to the arrays in
    scope at the call site.  Unknown selectors warn and resolve to ``None``, so
    a baseline that needs background data raises in the package.

    Parameters
    ----------
    selector : str or None
        The selector string from the explainer config.
    splits : dict or None
        Mapping of selector name to the corresponding data array.

    Returns
    -------
    np.ndarray or None
        The selected array, or ``None`` when unset or unresolvable.
    """
    if selector is None:
        return None
    if not isinstance(selector, str):
        # Already an array (library-style use) — pass through unchanged.
        return selector
    table = splits or {}
    if selector in table:
        return table[selector]
    logger.warning(
        "Unknown background_data selector '%s'; using no background.", selector
    )
    return None


def _inject_seed(params: dict, seed: int | None) -> dict:
    """
    Fill in a derived seed wherever the config did not state one.

    Applied to the explainer's ``init_params`` and, recursively, to those of a
    wrapper's ``base`` entry, which is built from its own ``init_params`` alone - a
    seed left at the top level would never reach a stochastic base. A bare string
    base is promoted to an entry so it can carry one.

    The test is key *presence*, not truthiness: ``seed: null`` is the documented way
    to opt a component out of seeding, so it has to survive. An explicitly
    configured seed always wins over the derived one.

    Parameters
    ----------
    params : dict
        The explainer's ``init_params`` to fill in; mutated and returned.
    seed : int or None
        The derived seed, or ``None`` under ``reproducible: false``.

    Returns
    -------
    dict
        *params*, with a ``seed`` at every level that lacked one.
    """
    if "seed" not in params:
        params["seed"] = seed
    base = params.get("base")
    if isinstance(base, str):
        base = {"explainer": base}
    if isinstance(base, dict):
        init = base.get("init_params")
        base = {**base, "init_params": _inject_seed(dict(init or {}), seed)}
        params["base"] = base
    return params


def build_explainer(method: str, params: dict | None) -> ExplainerBase:
    """
    Instantiate a registered explainer, filtering *params* to its ``__init__``.

    Parameters
    ----------
    method : str
        Explainer name; looked up case-insensitively in
        :data:`~experiment_runner.lookups.EXPLAINERS`.
    params : dict or None
        Parameters to pass to the explainer's ``__init__``. Keys not matching
        the constructor signature are dropped via
        :func:`~xai4tsc.utils.dict_to_args`. If the class defines no
        ``__init__``, no parameters are passed.

    Returns
    -------
    ExplainerBase
        A ready-to-use explainer instance.

    Raises
    ------
    NotImplementedError
        If *method* is not in :data:`~experiment_runner.lookups.EXPLAINERS`.
    """
    explainer_key = method.lower()
    if explainer_key not in EXPLAINERS:
        raise NotImplementedError(f"Explainer '{explainer_key}' not supported.")
    # Only pass config params if the class defines its own __init__ - otherwise
    # object.__init__ is used, which would receive the full config dict and fail.
    explainer_class = EXPLAINERS[explainer_key]
    if "__init__" in explainer_class.__dict__:
        init_params = dict_to_args(params, explainer_class.__init__)
        return explainer_class(**(init_params or {}))
    return explainer_class()


def _build_from_entry(
    name: str,
    init_params: dict,
    splits: dict[str, np.ndarray | None] | None = None,
) -> ExplainerBase:
    """
    Build an explainer from its name and ``init_params``, resolving runner specs.

    YAML cannot hold the objects some constructors take, so four values are
    built first: a ``transform`` spec into a transform, a wrapper's ``base`` entry
    into the explainer it names (in the same way, recursively), a
    ``background_data`` selector into the split it names, and a ``perturb_func``
    name or ``{source: ...}`` into its function.

    Parameters
    ----------
    name : str
        Explainer name, as in :data:`~experiment_runner.lookups.EXPLAINERS`.
    init_params : dict
        The entry's ``init_params``; not mutated.
    splits : dict, optional
        Selector name to split array, for ``background_data``.

    Returns
    -------
    ExplainerBase
        The explainer instance.
    """
    params = dict(init_params)
    if "transform" in params:
        params["transform"] = build_transform(params["transform"])
    base = params.get("base")
    if isinstance(base, dict):
        params["base"] = _build_from_entry(
            base["explainer"], base.get("init_params") or {}, splits
        )
    if "background_data" in params:
        params["background_data"] = _resolve_background_data(
            params["background_data"], splits
        )
    if isinstance(params.get("perturb_func"), str | dict):
        params["perturb_func"] = build_perturb_func(params["perturb_func"])
    return build_explainer(name, params)


def _fill_sampling_rate(explainer: ExplainerBase, rate: float | None) -> None:
    """
    Set the dataset's sampling rate on every transform the config gave none.

    The explainer is built per dataset iteration, so its transforms are its own
    and a rate set here cannot reach the next dataset.

    Parameters
    ----------
    explainer : ExplainerBase
        The explainer; a wrapper's ``base`` chain is walked as well.
    rate : float or None
        The dataset's sampling rate in Hz; ``None`` leaves everything as is.
    """
    while explainer is not None and rate is not None:
        transform = getattr(explainer, "transform", None)
        if transform is not None and transform.fs is None:
            transform.fs = rate
        explainer = getattr(explainer, "base", None)


def _generate_explanation(
    model: ModelBase,
    data: np.ndarray,
    labels: np.ndarray,
    encoder: OneHotEncoder | LabelEncoder | OrdinalEncoder,
    prng: np.random.Generator | None = None,
    device: str = "cpu",
    config: dict | None = None,
    explainer_config: dict | None = None,
    data_config: dict | None = None,
    save_path: Path | None = None,
    splits: dict[str, np.ndarray | None] | None = None,
    metadata: list | None = None,
    explanation_dir: Path | None = None,
    data_domain: str | Domain = "time",
    seed: int | None = None,
    batch_size: int | None = None,
    sampling_rate: float | None = None,
) -> list[tuple[int | None, Explanation]]:
    """
    Runner wrapper: unpacks config dicts and delegates to generate_explanation().

    Parameters
    ----------
    model : ModelBase
        Model to use
    data : np.ndarray
        Whole dataset
    labels : np.ndarray, optional
        All labels
    encoder : OneHotEncoder | LabelEncoder | OrdinalEncoder
        Encoder used to decode labels when saving explanation values.
    prng : np.random.Generator, optional
        Random number generator to use, by default None
    device : str, optional
        Compute device, by default ``"cpu"``.
    config : dict, optional
        General configuration, by default None
    explainer_config : dict, optional
        Explainer configuration, by default None
    data_config : dict, optional
        Dataset configuration, by default None
    data_domain : str or Domain, optional
        Signal domain the data is expressed in, taken from the loaded dataset
        (``"time"`` for every dataset shipped here).
    save_path : Path, optional
        Base directory for saved artifacts; falls back to the configured
        results path when ``None``.
    splits : dict, optional
        Mapping of selector name (``train_set`` / ``test_set`` / ``val_set``) to
        data array, used to resolve a ``background_data`` selector for explainers
        that need a background set (e.g. TSHAP).
    metadata : list, optional
        Per-sample test-split metadata (ground-truth localization), passed to
        :func:`~xai4tsc.xai.generate_explanation`, which attaches the explained
        samples' rows to ``explanation.metadata``.
    explanation_dir : Path, optional
        Directory to write this explainer's artifacts into. The caller supplies it
        so that repeated entries for one method can be kept apart (see
        :func:`~experiment_runner.config.result_identities`); when ``None`` it falls
        back to ``<save_path>/explanations/explanations_<display name>``, which
        keeps direct callers working but cannot disambiguate duplicates.
    seed : int or None
        Seed derived for this explainer, filled into the explainer's params (and
        its wrapped base's) when the config did not state one. The explainer
        built with it is stored on ``Explanation.explainer``, which the
        re-explaining metrics copy.
    batch_size : int, optional
        Samples per forward pass when the model is queried for its predictions;
        the model entry's ``hyperparams.batch_size``.
    sampling_rate : float, optional
        The dataset's sampling rate in Hz, set as ``fs`` on the explainer's
        transforms (and its wrapped base's) that the config gave none, and passed
        to :func:`~xai4tsc.xai.generate_explanation` for the time axis of
        explainers without a transform.

    Returns
    -------
    list of (int or None, Explanation)
        Each explanation the package returned with the class it explains: the
        class index for one explained class at a time (a ``target`` list, in the
        configured order and over the same samples; ``"all"``; ``"predicted"`` /
        ``"label"`` on per-output labels), ``None`` for ``"predicted"`` /
        ``"label"`` on single-label data, where the class varies per sample.

    Raises
    ------
    RuntimeError
        If a named, non-empty explanation explains another class than its
        position says, i.e. the package broke its order contract.

    Notes
    -----
    An entry's ``init_params`` are the explainer's construction parameters; its
    ``call_params`` hold per-call options, which are passed to ``explain()`` and
    recorded on ``Explanation.explainer_call_params`` so the re-explaining metrics
    replay the same call. The runner's own keys sit beside them at the entry's
    top level and never reach the explainer.
    """
    # Non-mappings are reported by the config check; coerce rather than hand them
    # to `dict()`, which would raise an error naming neither the key nor the entry.
    init = explainer_config.get("init_params")
    call_params = explainer_config.get("call_params")
    call_params = call_params if isinstance(call_params, dict) else {}
    # Resolve runtime-only params into a copy; never mutate explainer_config.
    params = _inject_seed(dict(init) if isinstance(init, dict) else {}, seed)
    explainer = _build_from_entry(explainer_config["explainer"], params, splits)
    _fill_sampling_rate(explainer, sampling_rate)

    if explanation_dir is None:
        base = save_path if save_path is not None else Path(config["results_rel_path"])
        explanation_dir = (
            base
            / "explanations"
            / f"explanations_{_explainer_display_name(explainer_config)}"
        )
    visualization_type = explainer_config["visualization_type"]

    samples = explainer_config["samples"]
    if samples["type"] == "index":
        selection = {"indices": samples["indices"]}
    elif samples["type"] == "random":
        selection = {"indices": None, "n_samples": samples["count"]}
    else:  # "all"
        selection = {"indices": list(range(len(data)))}
    common = {
        "explainer": explainer,
        "model": model,
        "data": data,
        "labels": labels,
        "call_params": call_params,
        "encoder": encoder,
        "prng": prng,
        "device": device,
        "save_path": explanation_dir,
        "visualization_type": visualization_type,
        "data_domain": data_domain,
        "threshold": explainer_config["threshold"],
        "batch_size": batch_size,
        "metadata": metadata,
        "sampling_rate": sampling_rate,
    }
    target = explainer_config["target"]
    if isinstance(target, str):
        explanations = generate_explanation(targets=target, **common, **selection)
        # The class of position i follows from the request and the label rank
        # (1-D: class indices, 2-D: one column per output).
        named = target == "all" or np.ndim(labels) > 1
        classes = list(range(len(explanations))) if named else [None]
    else:
        classes = _resolve_targets(target, encoder)
        explanations = []
        for k in classes:
            (explanation,) = generate_explanation(targets=k, **common, **selection)
            explanations.append(explanation)
            # Every class explains the samples the first one drew.
            selection = {"indices": explanations[0].indices}
    explained = list(zip(classes, explanations, strict=True))
    for k, explanation in explained:
        if k is not None and not np.all(explanation.explained_targets == k):
            raise RuntimeError(
                f"The explanation at the place of class {k} explains "
                f"{sorted(set(explanation.explained_targets.tolist()))}."
            )

    if explainer_config["save_exp_values"]:
        for k, explanation in explained:
            # A class no explained sample carries has nothing to save.
            if len(explanation.exp_values):
                folder = (
                    explanation_dir
                    if k is None
                    else explanation_dir
                    / f"{k}_{_filename_slug(_class_name(encoder, k), '?')}"
                )
                _save_explanation(folder, explanation)
        logger.info("Explanation values saved to %s", explanation_dir)

    return explained


def _save_explanation(folder: Path, explanation: Explanation) -> None:
    """
    Write an explanation's attributions, indices and labels into *folder*.

    Parameters
    ----------
    folder : Path
        Target folder, created if missing.
    explanation : Explanation
        A non-empty explanation.
    """
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "exp_values.npy", explanation.exp_values)
    np.save(folder / "indices.npy", explanation.indices)
    if np.ndim(explanation.labels) > 1:
        # A multi-hot row already is the stored label, as in save_splits().
        decoded_labels = np.asarray(explanation.labels)
    else:
        try:
            decoded_labels = decode_labels(explanation.encoder, explanation.labels)
        except Exception:
            decoded_labels = explanation.labels
    with open(folder / "labels.json", "w") as f:
        json.dump(decoded_labels.tolist(), f)


def _class_name(encoder: object, index: int) -> str:
    """
    Return the name of class *index* as the results name it, or the index.

    Parameters
    ----------
    encoder : object
        The fitted label encoder.
    index : int
        Class index.

    Returns
    -------
    str
        The class name, or ``str(index)`` for a class the encoder does not name.
    """
    return _class_label(class_names(encoder), index)


def _resolve_targets(targets: list, encoder: object) -> list[int]:
    """
    Turn a config's list of fixed classes into class indices.

    An int is an output index as it stands; a str is a class name as the
    ``target`` column of the results shows it. For a dataset whose classes are
    named ``"1"``, ``"2"``, ... the two differ: ``1`` is the second class,
    ``"1"`` the first.

    Parameters
    ----------
    targets : list of int or str
        The ``target`` list of an explainer entry.
    encoder : object
        The fitted label encoder, which names the classes.

    Returns
    -------
    list of int
        One class index per entry, in the configured order.

    Raises
    ------
    ValueError
        If a name is not a class of this dataset, or two entries are the same
        class.
    """
    names = class_names(encoder)
    resolved = []
    for target in targets:
        if isinstance(target, str):
            if target not in names:
                raise ValueError(
                    f"target class {target!r} is not a class of this dataset; its "
                    f"classes are {names}."
                )
            target = names.index(target)
        resolved.append(target)
    if len(set(resolved)) != len(resolved):
        raise ValueError(
            f"target {targets} names the same class twice (as {resolved} by "
            "index); each class is explained and scored once."
        )
    return resolved
