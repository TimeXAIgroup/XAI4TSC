"""
Config loading and validation for the experiment runner.

Resolves user YAML against ``master.yaml``, applies per-method defaults,
and validates model and explainer names against the runner's lookup tables.
"""

import difflib
import inspect
import logging
from pathlib import Path
from typing import get_args

import yaml
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from xai4tsc.utils.plot import RelType
from xai4tsc.xai.base import GradientExplainer
from xai4tsc.xai.explain import Targets
from xai4tsc.xai.wrappers import SignExplainer

from .defaults import _RUNNER_OWNED, apply_package_defaults, hyperparam_names
from .lookups import (
    EXPLAINERS,
    METRICS,
    MODELS,
    QUANTUS_METRICS,
    SYNTHETIC_DATASETS,
    build_encoder,
    build_loss,
    build_monitor,
    build_optimizer,
    build_perturb_func,
    build_scheduler,
    load_external_components,
    perturb_func_specs,
)
from .utils import merge_dicts

logger = logging.getLogger("xai4tsc.runner.config")


def result_identities(names: list[str]) -> tuple[list[str], list[int]]:
    """
    Derive the display identity and the occurrence number of every entry.

    One pass over the names serves both, because both answer the same question -
    which config entry is this - for two consumers that need different trade-offs:

    * the **display identity** names output paths and ``metrics.csv`` rows, so two
      entries sharing a name would otherwise overwrite each other's artifacts and
      produce indistinguishable rows. Only the repeated names are suffixed
      ``_1.._N``, which keeps every unique name - the overwhelmingly common case -
      byte-identical to what earlier versions wrote.
    * the **occurrence number** keys a result's derived seed
      (:func:`~experiment_runner.seeding.boundary_seed`), and is always present for
      exactly that reason. The identity is not usable there: it suffixes only
      duplicates, so ``["A"]`` yields ``["A"]`` while ``["A", "A"]`` yields
      ``["A_1", "A_2"]``, and adding a second copy of an entry would silently change
      the first copy's seed. A running count leaves the first entry's number alone
      while still separating the copies, so duplicating an entry to observe variance
      still shows variance.

    A name's total count is its highest occurrence number, which is what decides
    whether it needs a suffix - so the identity is derived from the occurrences
    rather than counted separately.

    Parameters
    ----------
    names : list of str
        Display names in config order, one per entry at a single level
        (datasets, models, explainers or metrics).

    Returns
    -------
    tuple[list[str], list[int]]
        ``(identities, occurrences)``, both positionally aligned with *names*.

    Examples
    --------
    >>> result_identities(["TSHAP", "TSHAP", "SIGN"])
    (['TSHAP_1', 'TSHAP_2', 'SIGN'], [1, 2, 1])
    >>> result_identities(["TSHAP"])[1] == result_identities(["TSHAP", "TSHAP"])[1][:1]
    True
    """
    occurrences: list[int] = []
    seen: dict[str, int] = {}
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        occurrences.append(seen[name])

    # The last occurrence number recorded for a name is its total count, so no
    # second counting pass is needed to tell a duplicate from a unique name.
    identities = [
        name if seen[name] == 1 else f"{name}_{occurrence}"
        for name, occurrence in zip(names, occurrences, strict=True)
    ]

    # A generated suffix can collide with a name that was already spelled that
    # way (e.g. entries "X", "X" and a literal "X_1"). Warn rather than raise:
    # the run is still usable, the user just cannot tell those two apart.
    duplicates = {i for i in identities if identities.count(i) > 1}
    if duplicates:
        logger.warning(
            "Result identities are not unique after disambiguation: %s. Rename "
            "or remove the conflicting entries to keep their outputs separate.",
            ", ".join(sorted(duplicates)),
        )
    return identities, occurrences


def _free_form_mapping(context: str, key: str) -> bool:
    """
    Return whether ``context.key`` names a runner-owned free-form mapping.

    Such a mapping is one whose keys ``master.yaml`` cannot enumerate: the
    Quantus parameter blocks fan out to ~37 metric classes, and ``loss_params``
    takes whatever its loss constructor does, including a third-party one. They
    are listed in :data:`~experiment_runner.defaults._RUNNER_OWNED`, and
    :func:`~experiment_runner.defaults.default_settings_leaves` already stops its
    descent at exactly these keys; this is the same rule for the merge, which
    otherwise filters each level against master and drops what it does not find.

    Parameters
    ----------
    context : str
        The dotted merge context, e.g. ``"root.train_config.default_settings"``.
    key : str
        The key being merged inside *context*.

    Returns
    -------
    bool
        ``True`` when the user's mapping should be taken whole.
    """
    parts = context.split(".")
    if len(parts) < 3 or parts[0] != "root" or parts[2] != "default_settings":
        return False
    path = ".".join([*parts[3:], key])
    return (parts[1], path) in _RUNNER_OWNED


def _merge_warn_drop(
    user: dict, master: dict, context: str, issues: "ConfigIssues | None" = None
) -> dict:
    """
    Merge user config into master config, warning and dropping unknown keys.

    Unknown keys (present in user but not in master) are logged as warnings
    and excluded from the result. Known keys from user take priority over master.

    Parameters
    ----------
    user : dict
        User-supplied config section.
    master : dict
        Master config section defining known keys.
    context : str
        Human-readable path for warning messages (e.g. ``"general"``).
    issues : ConfigIssues, optional
        Collector for the unknown keys found.  When omitted, one is created and
        reported immediately, which keeps standalone calls self-contained.

    Returns
    -------
    dict
        Merged dict starting from master, overlaid with valid user keys.
    """
    own_report = issues is None
    issues = ConfigIssues() if issues is None else issues

    result = dict(master)
    for key, value in user.items():
        if key not in master:
            issues.warn(
                context,
                f"'{key}' is not a known setting and was dropped."
                f"{_suggest(key, set(master))}",
            )
            continue
        if isinstance(value, dict) and isinstance(master[key], dict):
            if _free_form_mapping(context, key):
                # Master cannot enumerate these keys, so filtering against it
                # would silently drop every parameter it does not happen to list.
                # Its own entries still apply as defaults underneath.
                result[key] = merge_dicts(value, master[key])
            else:
                result[key] = _merge_warn_drop(
                    value, master[key], f"{context}.{key}", issues
                )
        else:
            result[key] = value
    if own_report:
        issues.report()
    return result


_REQUIRED_SETTINGS = ("experiment_name", "results_rel_path")
"""Top-level settings every user config must supply."""

_REQUIRED_LISTS = (
    ("data_config", "datasets"),
    ("train_config", "models"),
    ("explanation_config", "explainers"),
    ("evaluation_config", "metrics"),
)
"""The four component lists: what the experiment runs, which cannot be defaulted."""


def validate_user_config(
    user_config: dict, issues: "ConfigIssues | None" = None
) -> None:
    """
    Check that a user config supplies everything that cannot be defaulted.

    Operates on the **raw** config, before :func:`config_resolve` merges master in.
    That ordering is essential: master declares the four component lists as a
    catalogue, so after resolution an omitted list is indistinguishable from an
    inherited one.  Settings describe *how* an experiment runs and are defaulted
    from master; the four lists describe *what* it runs and must be stated.

    Parameters
    ----------
    user_config : dict
        Raw config dict as loaded from the user YAML.
    issues : ConfigIssues, optional
        Collector for the empty-list warnings.  This check must run before the
        results directory exists, hence before file logging is attached, so
        deferring its warnings is what gets them into ``experiment.log``.

    Raises
    ------
    ValueError
        If any required setting or component list is missing, naming all of them.
    """
    missing = [key for key in _REQUIRED_SETTINGS if not user_config.get(key)]
    empty = []
    for section, key in _REQUIRED_LISTS:
        block = user_config.get(section)
        if not isinstance(block, dict) or key not in block:
            missing.append(f"{section}.{key}")
        elif not block[key]:
            empty.append(f"{section}.{key}")

    if missing:
        why = ""
        if any("." in name for name in missing):
            why = (
                " The component lists describe what the experiment runs and so have "
                "no sensible default; set one to [] to skip that level deliberately."
            )
        err_msg = (
            f"Config is missing required setting(s): {', '.join(missing)}.{why} See "
            "experiment_runner/configs/master.yaml for every available option and "
            "configs/example.yaml for a working starting point."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)

    for name in empty:
        message = "this list is empty, so that level of the pipeline will do nothing."
        if issues is None:
            logger.warning("'%s': %s", name, message)
        else:
            issues.warn(name, message)


def config_resolve(
    user_config: dict, master_path: Path, issues: "ConfigIssues | None" = None
) -> dict:
    """
    Resolve a user config into the form the rest of the run reads.

    Steps performed:

    1. Load master.yaml (annotated reference with all known keys and the default
       values of the ``general`` and ``default_settings`` blocks).
    2. Warn + drop any unknown top-level or nested keys found in user_config.
    3. Replace every package-backed ``default_settings`` value the user did not
       state with the one read off the package parameter that consumes it
       (:func:`~experiment_runner.defaults.apply_package_defaults`).
    4. Overlay each section's ``default_settings`` onto every one of its list
       entries (:func:`_resolve_entries`).

    After this returns, **every list entry carries its effective settings**, so
    nothing downstream has to merge again or know which layer a value came from.
    Validation, the cache key and the pipeline all read final values.

    Master's four component lists (``datasets``, ``models``, ``explainers``,
    ``metrics``) are a **catalogue**, not a source of values: parameter defaults
    belong to the classes that consume them, so an omitted parameter falls
    through to its constructor default via
    :func:`~xai4tsc.utils.utils.dict_to_args` rather than being filled in here.
    That keeps the package and the runner in agreement about what a given
    method is.  Because :func:`validate_user_config` requires all four lists,
    master's own entries are always overlaid and never leak into a run.

    Parameters
    ----------
    user_config : dict
        Raw config dict as loaded from the user YAML.
    master_path : Path
        Path to master.yaml.
    issues : ConfigIssues, optional
        Collector for the unknown keys dropped here, so they are reported with
        every other config problem instead of on their own.

    Returns
    -------
    dict
        Resolved config: defaults applied, unknown keys removed, entries merged.
    """
    with open(master_path) as f:
        master = yaml.safe_load(f)

    # Warn + drop at the top level and recursively inside known sections
    resolved = _merge_warn_drop(user_config, master, "root", issues)
    apply_package_defaults(user_config, resolved)
    _resolve_entries(resolved)
    return resolved


def _resolve_entries(config: dict) -> None:
    """
    Overlay each section's ``default_settings`` onto every one of its entries.

    Modifies *config* in place. This is the one place the per-entry merge
    happens; the four component lists are walked here because the merge cannot be
    expressed as a single top-level one. :func:`~experiment_runner.utils.merge_dicts`
    descends into dict values and treats a list as an opaque leaf - the same
    reason a user's list replaces master's catalogue wholesale - so nothing can
    push ``<section>.default_settings`` into the elements of its sibling list
    without walking that list. The four blocks also have disjoint key spaces, so
    there is no single block to merge from: ``train_split`` has no business in a
    model entry.

    :func:`~experiment_runner.utils.merge_dicts` returns a fresh copy, so no entry
    shares an inherited ``samples`` or ``hyperparams`` dict with the defaults
    block or its siblings, and the raw config is not mutated.

    Parameters
    ----------
    config : dict
        The config after master has been merged in, modified in place.
    """
    for section, list_key in _ENTRY_SECTIONS.values():
        block = config.get(section) or {}
        defaults = block.get("default_settings") or {}
        entries = block.get(list_key)
        if not isinstance(entries, list):
            continue

        resolved_entries = []
        for entry in entries:
            if not isinstance(entry, dict):
                # Left as-is for _validate_entries to report by position.
                resolved_entries.append(entry)
                continue
            resolved = merge_dicts(entry, defaults)
            # Set correct train values for checkpoints without training:
            # Presence of `train` on the raw entry decides whether a checkpoint
            # retrains, and the merge is about to make every entry carry it.
            if (
                section == "train_config"
                and "model_ckpt_path" in resolved
                and "train" not in entry
            ):
                resolved["train"] = None
            resolved_entries.append(resolved)
        # A new list rather than an in-place replacement: _merge_warn_drop copies
        # each section shallowly, so this list is still the user's own object.
        block[list_key] = resolved_entries


def _validate_train_switch(train_config: dict) -> None:
    """
    Check that every ``train`` value in *train_config* is a bool or ``None``.

    ``train`` is a switch: ``true`` trains, ``false`` or absent does not.

    Parameters
    ----------
    train_config : dict
        The ``train_config`` section.

    Raises
    ------
    ValueError
        If a ``train`` value is neither a bool nor ``None``.
    """
    targets = [("train_config.default_settings", train_config.get("default_settings"))]
    targets += [
        (f"train_config.models[{i}] ('{entry.get('model')}')", entry)
        for i, entry in enumerate(train_config.get("models", []))
    ]

    for where, block in targets:
        if not isinstance(block, dict) or "train" not in block:
            continue
        value = block["train"]
        if value is None or isinstance(value, bool):
            continue
        err_msg = (
            f"Invalid 'train' value {value!r} in {where}. "
            "'train' is a switch: true trains, false (or omitting it) does not."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)


class ConfigIssues:
    """
    Collector for config problems, so one run reports all of them in one place.

    Split by consequence: an **error** means the experiment cannot run as
    configured, a **warning** means the run proceeds but not as the user wrote it.
    Every config check appends here rather than logging as it goes - unknown keys
    in the settings blocks, deprecated values, unknown entry keys, unregistered
    component names - so the report is a single block with an honest count, rather
    than warnings scattered through the setup output.

    Warnings are logged even when errors follow, so a config with several mistakes
    takes one run to fix rather than one run per mistake.
    """

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, where: str, message: str) -> None:
        """Record a problem that prevents the run."""
        self.errors.append(f"{where}: {message}")

    def warn(self, where: str, message: str) -> None:
        """Record something the run will proceed without honouring."""
        self.warnings.append(f"{where}: {message}")

    def report(self, repeat: bool = False) -> None:
        """
        Log everything collected as one block, then raise if anything was fatal.

        Parameters
        ----------
        repeat : bool
            ``True`` when re-printing at the end of a finished run, which only
            re-states the warnings and never raises.  A long run scrolls its
            configuration report out of view, so the warnings are shown again
            where the user will actually be looking.

        Raises
        ------
        ValueError
            If any error was recorded and *repeat* is false; the message carries
            every one of them.
        """
        if not self.errors and not self.warnings:
            return
        headline = (
            "--- Configuration warnings, repeated (%d) ---"
            if repeat
            else "--- Configuration check: %d error(s), %d warning(s) ---"
        )
        logger.info(
            headline % (len(self.warnings),)
            if repeat
            else headline % (len(self.errors), len(self.warnings))
        )
        if self.warnings:
            logger.warning(
                "The run proceeds, but these settings were not honoured:\n  %s",
                "\n  ".join(self.warnings),
            )
        if self.errors and not repeat:
            err_msg = "The run cannot proceed:\n  " + "\n  ".join(self.errors)
            logger.error(err_msg)
            raise ValueError(err_msg)


# Per-entry keys that no `default_settings` block declares: structural, or read by
# the runner rather than passed to the component.
_ENTRY_EXTRAS = {
    "dataset": frozenset({"init_params", "overrides"}),
    "model": frozenset({"init_params", "model_ckpt_path", "source"}),
    "explainer": frozenset({"init_params", "call_params", "source"}),
    "metric": frozenset(
        {
            "init_params",
            "call_params",
            "animate",
            "animate_sample",
            "animate_fps",
            "source",
        }
    ),
}

# identity key -> (config section, list key)
_ENTRY_SECTIONS = {
    "dataset": ("data_config", "datasets"),
    "model": ("train_config", "models"),
    "explainer": ("explanation_config", "explainers"),
    "metric": ("evaluation_config", "metrics"),
}

# Where a component's parameters belong.
_PARAM_HOME = {
    "model": "'init_params'",
    "explainer": "'init_params'",
    "metric": "'init_params' (constructor) or 'call_params' (call time)",
}

# Entry keys of the 1.x shape, each with the key that replaced it.
_RENAMED_ENTRY_KEYS = {
    "explainer": {"method": "explainer"},
    "metric": {
        "metric_class_params": "init_params",
        "metric_call_params": "call_params",
    },
}

# 1.x keys of an external component, merged into the one `source` key.
_SOURCE_KEYS_1X = frozenset({"class_name", "class_path"})

_ENTRY_LABEL = {
    "dataset": "dataset setting",
    "model": "model entry key",
    "explainer": "explainer entry key",
    "metric": "metric entry key",
}


def _suggest(key: str, candidates: set[str]) -> str:
    """Return a ' Did you mean ...?' hint for *key*, or an empty string."""
    close = difflib.get_close_matches(key, sorted(candidates), n=1, cutoff=0.7)
    return f" Did you mean '{close[0]}'?" if close else ""


def _check_component_name(
    kind: str, name: str, registry: dict, where: str, issues: ConfigIssues
) -> type | None:
    """
    Resolve an entry's component name against its registry, recording an error.

    Models and explainers are looked up case-insensitively; metric keys are
    user-facing display names and are matched exactly, so a case-only mismatch is
    reported with the registered spelling.

    Returns
    -------
    type or None
        The registered class, or ``None`` when the name does not resolve.
    """
    exact = name if kind == "metric" else name.lower()
    if exact in registry:
        return registry[exact]

    case_match = [key for key in registry if key.lower() == name.lower()]
    if case_match:
        # Only metrics can reach this: model and explainer lookups are already
        # case-insensitive, so a case-only mismatch there would have resolved.
        hint = (
            " Metric names are case-sensitive display names; the registered "
            f"spelling is '{case_match[0]}'."
        )
    else:
        hint = (
            f"{_suggest(name, set(registry))} Load an external one with "
            "source: ./file.py:ClassName (behind general.allow_external_code), or "
            "check the available names."
        )
    issues.error(where, f"{kind} '{name}' is not registered.{hint}")
    return None


# Parameter names the framework supplies positionally at an explainer's call site,
# so a `call_params` block must never set them (the splat would raise).
_EXPLAIN_OWNED = frozenset({"model", "exp", "device", "targets"})


def _has_catch_all(func: object) -> bool:
    """
    Report whether *func* declares ``**kwargs``.

    Parameters
    ----------
    func : callable
        The signature to inspect.

    Returns
    -------
    bool
        ``True`` when a ``VAR_KEYWORD`` parameter is declared.
    """
    return any(
        param.kind == param.VAR_KEYWORD
        for param in inspect.signature(func).parameters.values()
    )


def _classify_params(
    block: dict, func: object, owned: frozenset[str] = frozenset()
) -> tuple[list[str], list[str], list[str]]:
    """
    Split a config parameter block's keys by what the target's signature says.

    The oracle is the set of **named** parameters, never the presence of
    ``**kwargs``. A catch-all sits beside named parameters often enough that
    conflating the two would reject keys that plainly work: every Quantus metric
    declares ``**kwargs`` *and* names between ten and nineteen parameters, so
    ``disable_warnings`` is verifiable even though the signature ends in a
    catch-all.

    Parameters
    ----------
    block : dict
        The parameter block as configured.
    func : callable
        The signature the block is handed to.
    owned : frozenset of str, optional
        Names the framework supplies itself, which a user must not set.

    Returns
    -------
    tuple of (list, list, list)
        ``(unverifiable, unknown, reserved)``. *unverifiable* keys match no named
        parameter but the target declares ``**kwargs``, so nothing can say whether
        they are read; *unknown* keys match nothing and there is no catch-all to
        absorb them; *reserved* keys collide with *owned*.
    """
    sig = inspect.signature(func)
    named = {
        param.name
        for param in sig.parameters.values()
        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
    } - {"self"}
    catch_all = _has_catch_all(func)

    reserved = [key for key in block if key in owned]
    unmatched = [key for key in block if key not in named and key not in owned]
    if catch_all:
        return unmatched, [], reserved
    return [], unmatched, reserved


def _report_param_block(
    block: object,
    func: object,
    where: str,
    label: str,
    allow_kwargs: bool,
    issues: ConfigIssues,
    owned: frozenset[str] = frozenset(),
    dropped: bool = True,
    inherited: frozenset[str] = frozenset(),
) -> None:
    """
    Report the keys in one parameter block that the target will not read.

    Three outcomes, split by what the key would actually do:

    * **reserved** - the framework passes this itself, so setting it raises at the
      call site. Always an error.
    * **unverifiable** - the target's signature ends in ``**kwargs``, so no
      inspection can tell whether the key is read. An error naming
      ``general.allow_kwargs`` while that flag is false, and passed through in
      silence once it is true: a config that wants to reach a catch-all has to say
      so, because nothing can be promised about it afterwards.
    * **unknown** - nothing named matches and there is no catch-all. An error when
      the block is splatted straight in (it would raise), a warning when the value
      is filtered out first and the component falls back to its own default.

    Parameters
    ----------
    block : object
        The configured block, which need not be a mapping.
    func : callable
        The signature the block is handed to.
    where : str
        Config location, for the message.
    label : str
        How to name the target in a message, e.g. ``"this explainer's explain()"``.
    allow_kwargs : bool
        ``general.allow_kwargs``.
    issues : ConfigIssues
        Collector to append to.
    owned : frozenset of str, optional
        Names the framework supplies itself.
    dropped : bool, optional
        ``True`` when an unreadable key is filtered out before the call, which
        decides whether *unknown* is a warning or an error.
    inherited : frozenset of str, optional
        Keys this entry inherited from its section's ``default_settings``, which
        are not this entry's to answer for.
    """
    if block is None:
        # A documented-but-empty block, as master writes it. Nothing to check.
        return
    if not isinstance(block, dict):
        issues.error(
            where,
            f"expected a mapping of parameters, got "
            f"{type(block).__name__}; remove it or give it key/value pairs.",
        )
        return
    # Only what this entry itself declares. A key inherited from the section's
    # `default_settings` is a global choice, already checked against master's key
    # whitelist, and is deliberately absorbed by the entries it does not apply to:
    # `softmax` reaches every metric although only the perturbation ones read it.
    own = {key: value for key, value in block.items() if key not in inherited}
    if not own:
        return

    unverifiable, unknown, reserved = _classify_params(own, func, owned)
    accepted = set(inspect.signature(func).parameters) - {"self"} - owned

    for key in reserved:
        issues.error(
            where,
            f"'{key}' is supplied by the framework and must not be set here.",
        )
    for key in unknown:
        message = f"'{key}' is not a parameter of {label}.{_suggest(key, accepted)}"
        (issues.error if not dropped else issues.warn)(where, message)
    if allow_kwargs:
        return
    for key in unverifiable:
        issues.error(
            where,
            f"'{key}' cannot be verified: {label} declares **kwargs, so no "
            f"signature says whether it is read.{_suggest(key, accepted)} Set "
            "general.allow_kwargs: true to pass unchecked parameters through, or "
            "declare it as a named argument.",
        )


def _takes_nothing(self: object) -> None:
    """Stand-in signature for a class that is built without any parameters."""


def _param_blocks(
    kind: str, name: str, cls: type | None, entry: dict
) -> list[tuple[str, object, str, frozenset[str], bool]]:
    """
    Return the parameter blocks of one entry, each with the signature it reaches.

    One table so every component type is checked the same way. Each row is
    ``(block key, callable, label, owned names, dropped)``; see
    :func:`_report_param_block` for what the last two decide. A block whose
    oracle cannot be resolved is left out rather than guessed at.

    The oracle is the signature the value actually arrives at, which for a Quantus
    metric is the library class rather than the adapter: ``QuantusEvaluator``
    declares ``**kwargs`` and re-filters per metric, so checking the adapter would
    verify nothing.

    Parameters
    ----------
    kind : str
        Entry identity key: ``"dataset"``, ``"model"``, ``"explainer"`` or
        ``"metric"``.
    name : str
        The component's configured name.
    cls : type or None
        The registry class, where the registry has one.
    entry : dict
        The resolved entry.

    Returns
    -------
    list of tuple
        One row per parameter block present on *entry*.
    """
    blocks: list[tuple[str, object, str, frozenset[str], bool]] = []
    if kind == "explainer" and cls is not None:
        if "init_params" in entry:
            # `build_explainer` passes parameters only to a class that defines its
            # own __init__; for any other class every key would be dropped.
            blocks.append(
                (
                    "init_params",
                    cls.__init__ if "__init__" in cls.__dict__ else _takes_nothing,
                    "this explainer's constructor",
                    frozenset(),
                    False,
                )
            )
        if "call_params" in entry:
            blocks.append(
                (
                    "call_params",
                    cls.explain,
                    "this explainer's explain()",
                    _EXPLAIN_OWNED,
                    False,
                )
            )
    elif kind == "model" and cls is not None and "init_params" in entry:
        blocks.append(
            (
                "init_params",
                cls.__init__,
                "this model's constructor",
                frozenset(),
                False,
            )
        )
    elif kind == "dataset":
        synthetic = SYNTHETIC_DATASETS.get(name)
        if synthetic is not None and "init_params" in entry:
            blocks.append(
                (
                    "init_params",
                    synthetic.__init__,
                    "this dataset's constructor",
                    frozenset(),
                    False,
                )
            )
    elif kind == "metric":
        quantus = QUANTUS_METRICS.get(name)
        target = quantus if quantus is not None else METRICS.get(name)
        if isinstance(target, type):
            if "init_params" in entry:
                blocks.append(
                    (
                        "init_params",
                        target.__init__,
                        "this metric's constructor",
                        frozenset(),
                        True,
                    )
                )
            if "call_params" in entry:
                call = target.__call__ if quantus is not None else target.evaluate
                blocks.append(
                    (
                        "call_params",
                        call,
                        "this metric at call time",
                        frozenset(),
                        True,
                    )
                )
    return blocks


def _validate_entry(
    entry: dict,
    kind: str,
    where: str,
    defaults: dict,
    registry: dict | None,
    issues: ConfigIssues,
    allow_kwargs: bool = False,
) -> None:
    """Check one list entry's name and keys; see :func:`config_sanity_check`."""
    name = entry.get(kind)
    where = f"{where} ({name})"
    cls = None
    if registry is not None and isinstance(name, str):
        cls = _check_component_name(kind, name, registry, where, issues)

    # Constructor parameters, to say where a misplaced one belongs; a
    # partial-wrapped metric has no introspectable signature.
    params: set[str] = set()
    if cls is not None and kind in ("explainer", "model"):
        params = set(inspect.signature(cls.__init__).parameters) - {"self"}

    accepted = {kind} | set(defaults) | _ENTRY_EXTRAS[kind]
    renamed = _RENAMED_ENTRY_KEYS.get(kind, {})
    for key in entry:
        if key in accepted:
            continue
        if key in renamed:
            issues.error(where, f"'{key}' was renamed to '{renamed[key]}'.")
        elif key in _SOURCE_KEYS_1X and kind != "dataset":
            issues.error(
                where,
                f"'{key}' was replaced: class_name and class_path are one key, "
                "'source: ./file.py:ClassName'.",
            )
        elif kind in _PARAM_HOME and (key in params or kind == "metric"):
            # On an explainer the run would use the default and move the scores.
            report = issues.error if kind == "explainer" else issues.warn
            report(
                where,
                f"'{key}' is not read at an entry's top level; "
                f"parameters of this {kind} go under {_PARAM_HOME[kind]}.",
            )
        elif kind != "explainer" or cls is not None:
            # On an explainer the key is almost always a misspelled or renamed
            # method parameter, so it stops the run. An unresolved explainer has
            # no signature to judge by; its name error already stops the run.
            report = issues.error if kind == "explainer" else issues.warn
            label = _ENTRY_LABEL[kind]
            report(where, f"'{key}' is not a known {label}.{_suggest(key, accepted)}")

    for block_key, func, label, owned, dropped in _param_blocks(
        kind, name if isinstance(name, str) else "", cls, entry
    ):
        _report_param_block(
            entry[block_key],
            func,
            f"{where}.{block_key}",
            label,
            allow_kwargs,
            issues,
            owned,
            dropped,
            frozenset(defaults.get(block_key) or ()),
        )

    # A wrapper explainer nests the explainer it wraps, in the same entry shape.
    init = entry.get("init_params")
    base = init.get("base") if isinstance(init, dict) else None
    if kind == "explainer" and isinstance(base, dict):
        _validate_entry(
            base, kind, f"{where}.init_params.base", {}, registry, issues, allow_kwargs
        )
        # SIGN raises on a non-gradient base only when built, after training.
        base_cls = EXPLAINERS.get(str(base.get("explainer", "")).lower())
        if (
            isinstance(cls, type)
            and issubclass(cls, SignExplainer)
            and isinstance(base_cls, type)
            and not issubclass(base_cls, GradientExplainer)
        ):
            issues.error(
                f"{where}.init_params.base",
                f"SIGN needs a gradient-based base; '{base['explainer']}' "
                "is not a GradientExplainer.",
            )


def _validate_entries(config: dict, issues: ConfigIssues) -> None:
    """Validate every component list entry's name and keys."""
    registries = {"model": MODELS, "explainer": EXPLAINERS, "metric": METRICS}
    allow_kwargs = bool((config.get("general") or {}).get("allow_kwargs", False))
    for kind, (section, list_key) in _ENTRY_SECTIONS.items():
        block = config.get(section) or {}
        # The resolved default_settings is exactly the set of keys an entry may
        # override: _merge_warn_drop has already dropped anything master
        # does not declare.
        defaults = block.get("default_settings") or {}
        for index, entry in enumerate(block.get(list_key) or []):
            if not isinstance(entry, dict):
                issues.error(
                    f"{section}.{list_key}[{index}]",
                    f"expected a mapping, got {entry!r}",
                )
                continue
            _validate_entry(
                entry,
                kind,
                f"{section}.{list_key}[{index}]",
                defaults,
                registries.get(kind),
                issues,
                allow_kwargs,
            )


def _configured_data_domains(config: dict) -> set:
    """
    Return the signal domains the configured datasets' arrays are expressed in.

    UCR/UEA and local data are always raw series; a synthetic dataset declares its
    own domain on the class.

    Parameters
    ----------
    config : dict
        A resolved configuration.

    Returns
    -------
    set of Domain
        One entry per distinct domain, defaulting to the time domain.
    """
    from xai4tsc.xai._types import Domain

    domains = set()
    for entry in config.get("data_config", {}).get("datasets") or []:
        name = entry.get("dataset")
        synthetic = SYNTHETIC_DATASETS.get(name)
        domains.add(synthetic.data_domain if synthetic is not None else Domain.TIME)
    return domains or {Domain.TIME}


def _validate_framework_version(config: dict, issues: ConfigIssues) -> None:
    """
    Check that the installed xai4tsc fits the config's ``xai4tsc_version``.

    The value is a PEP 440 specifier; a bare version means exactly that version.
    Pre-releases are compared by their order, so ``>=2.0.0.dev0`` admits the
    ``2.0.0.dev`` development build, which ``>=2.0.0`` does not.

    Parameters
    ----------
    config : dict
        The resolved config.
    issues : ConfigIssues
        Collector to append to.
    """
    import xai4tsc

    spec = config.get("xai4tsc_version")
    if spec is None:
        issues.warn(
            "xai4tsc_version",
            "not set, so the config is not checked against the installed "
            f"xai4tsc {xai4tsc.__version__}.",
        )
        return
    # YAML reads an unquoted 2.10 as the float 2.1, a different version.
    if not isinstance(spec, str):
        issues.error(
            "xai4tsc_version",
            f"must be a quoted string, got {type(spec).__name__} ({spec!r}).",
        )
        return
    try:
        specifier = SpecifierSet(f"=={Version(spec)}")
    except InvalidVersion:
        try:
            specifier = SpecifierSet(spec)
        except InvalidSpecifier:
            issues.error(
                "xai4tsc_version",
                f"{spec!r} is neither a version nor a PEP 440 specifier "
                '(e.g. ">=2.0,<3").',
            )
            return
    # The fallback version of an uninstalled package says nothing about the code.
    if xai4tsc.__version__ == "0.0.0+unknown":
        issues.warn(
            "xai4tsc_version",
            "xai4tsc is not installed, so its version cannot be checked.",
        )
        return
    if not specifier.contains(xai4tsc.__version__, prereleases=True):
        issues.error(
            "xai4tsc_version",
            f"the config requires xai4tsc {spec}, but {xai4tsc.__version__} is "
            "installed.",
        )


def _validate_general_seeding(general: dict, issues: ConfigIssues) -> None:
    """
    Check that ``general.seed`` and ``general.reproducible`` have usable types.

    Both reach the RNG unchecked otherwise: a quoted ``seed: "2025"`` raises deep
    inside numpy rather than at config time, and ``reproducible: "false"`` is a
    non-empty string, so it is read as true and silently turns seeding back on.

    Parameters
    ----------
    general : dict
        The resolved ``general`` section.
    issues : ConfigIssues
        Collector to append to.
    """
    seed = general.get("seed")
    # bool is an int subclass, and `seed: true` is a mistake rather than seed 1.
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        issues.error(
            "general.seed",
            f"must be an integer or null, got {type(seed).__name__} ({seed!r}). "
            "Every result's seed is derived from this value.",
        )

    reproducible = general.get("reproducible")
    if reproducible is not None and not isinstance(reproducible, bool):
        issues.error(
            "general.reproducible",
            f"must be true or false, got {type(reproducible).__name__} "
            f'({reproducible!r}). A quoted "false" is a non-empty string and '
            "would be read as true.",
        )


_SAMPLE_TYPES = ("index", "random", "all")
"""Accepted ``samples.type`` values, in the order ``master.yaml`` documents them."""


def _validate_data_splits(config: dict, issues: ConfigIssues) -> None:
    """
    Check that each dataset's split fractions can produce three splits.

    It is pure arithmetic on config values, so it is caught here instead before a
    dataset is even downloaded. Entries using the archive partition or an already-split
    directory never reach the splitter, so their fractions are not checked here; they
    are reported as ignored when the split runs.

    Parameters
    ----------
    config : dict
        The resolved config.
    issues : ConfigIssues
        Collector to append to.
    """
    section = config.get("data_config") or {}
    for index, entry in enumerate(section.get("datasets") or []):
        if not isinstance(entry, dict):
            continue
        if entry.get("use_predefined_splits") or entry.get("is_presplit"):
            continue

        name = entry.get("dataset", "?")
        where = f"data_config.datasets[{index}] ('{name}')"
        train_split = entry.get("train_split")
        val_split = entry.get("val_split")
        if not isinstance(train_split, (int, float)) or isinstance(train_split, bool):
            continue
        if not isinstance(val_split, (int, float)) or isinstance(val_split, bool):
            continue

        if not 0 < train_split < 1:
            issues.error(
                where,
                f"train_split must be between 0 and 1, got {train_split!r}.",
            )
        elif train_split + val_split >= 1:
            issues.error(
                where,
                f"train_split ({train_split:.4g}) + val_split ({val_split:.4g}) "
                f"= {train_split + val_split:.4g} leaves nothing for the test "
                "split; together they must stay below 1.",
            )
        elif val_split < 0:
            issues.error(where, f"val_split cannot be negative, got {val_split!r}.")


def _validate_encoders(config: dict, issues: ConfigIssues) -> None:
    """
    Check that each dataset's ``encode`` names an encoder that can be built.

    Resolving it here means a retired or misspelled name fails before anything is
    downloaded. It used to fall back to ``LabelEncoder`` in silence, which for
    ``encode: "multhot"`` trained a different problem and reported plausible
    numbers for it.

    Parameters
    ----------
    config : dict
        The resolved config.
    issues : ConfigIssues
        Collector to append to.
    """
    section = config.get("data_config") or {}
    for index, entry in enumerate(section.get("datasets") or []):
        if not isinstance(entry, dict):
            continue
        name = entry.get("encode")
        try:
            build_encoder(name, entry.get("encode_params"))
        except ValueError as exc:
            issues.error(
                f"data_config.datasets[{index}] ('{entry.get('dataset', '?')}')",
                str(exc),
            )


def _validate_training_lookups(config: dict, issues: ConfigIssues) -> None:
    """
    Check that each model entry's loss, optimizer, scheduler and monitor build.

    The counterpart to :func:`_validate_encoders`: resolving the names here means
    a misspelling, a retired name or a bad constructor argument fails before a
    dataset is downloaded or a model is instantiated, instead of part-way into a
    training run.

    Parameters
    ----------
    config : dict
        The resolved config, whose model entries already carry their merged
        ``hyperparams``.
    issues : ConfigIssues
        Collector to append to.
    """
    for index, entry in enumerate(
        (config.get("train_config") or {}).get("models") or []
    ):
        if not isinstance(entry, dict):
            continue
        hyperparams = entry.get("hyperparams")
        if not isinstance(hyperparams, dict):
            continue
        where = f"train_config.models[{index}] ('{entry.get('model', '?')}')"
        for build, name_key, params_key in (
            (build_loss, "loss_func", "loss_params"),
            (build_optimizer, "optimizer", "optimizer_params"),
            (build_scheduler, "scheduler", "scheduler_params"),
        ):
            try:
                build(hyperparams.get(name_key), hyperparams.get(params_key))
            except ValueError as exc:
                issues.error(where, str(exc))
        try:
            build_monitor(hyperparams.get("monitor"))
        except ValueError as exc:
            issues.error(where, str(exc))


def _validate_perturb_funcs(config: dict, issues: ConfigIssues) -> None:
    """
    Check that each explainer's and metric's ``perturb_func`` resolves.

    A wrapper's nested ``base`` is included, as in the entry check.

    Only the name (or the loaded ``source``) is checked, as for component names;
    ``perturb_baseline`` and ``perturb_func_kwargs`` values fail when the
    function runs, as an error row.

    Parameters
    ----------
    config : dict
        The resolved config, after :func:`load_external_components`.
    issues : ConfigIssues
        Collector to append to.
    """
    for where, spec in perturb_func_specs(config):
        try:
            build_perturb_func(spec)
        except ValueError as exc:
            issues.error(where, str(exc))


def _validate_visualization_types(config: dict, issues: ConfigIssues) -> None:
    """
    Check each explainer's ``visualization_type`` against the plot styles.

    The package raises on an unknown style too, but only when it plots, which is
    after the model has trained.

    Parameters
    ----------
    config : dict
        The resolved config.
    issues : ConfigIssues
        Collector to append to.
    """
    styles = get_args(RelType)
    section = config.get("explanation_config") or {}
    for index, entry in enumerate(section.get("explainers") or []):
        if not isinstance(entry, dict):
            continue
        vtypes = entry.get("visualization_type") or []
        for vtype in [vtypes] if isinstance(vtypes, str) else vtypes:
            if vtype not in styles:
                issues.error(
                    f"explanation_config.explainers[{index}] "
                    f"('{entry.get('explainer', '?')}').visualization_type",
                    f"must list values from {list(styles)}, got {vtype!r}.",
                )


def _validate_explanation_samples(config: dict, issues: ConfigIssues) -> None:
    """
    Check each explainer's ``samples`` block as far as the data allows.

    Only the data-independent part of ``indices`` is checked here, because
    ``config_sanity_check`` runs before any dataset is loaded and so cannot know
    how many test samples there will be. The bound itself is checked once the
    split exists.

    Parameters
    ----------
    config : dict
        The resolved config.
    issues : ConfigIssues
        Collector to append to.
    """
    section = config.get("explanation_config") or {}
    for index, entry in enumerate(section.get("explainers") or []):
        if not isinstance(entry, dict):
            continue
        name = entry.get("explainer", "?")
        where = f"explanation_config.explainers[{index}] ('{name}')"
        samples = entry.get("samples")
        if not isinstance(samples, dict):
            continue

        sample_type = samples.get("type")
        if sample_type not in _SAMPLE_TYPES:
            issues.error(
                f"{where}.samples.type",
                f"must be one of {list(_SAMPLE_TYPES)}, got {sample_type!r}."
                f"{_suggest(str(sample_type), _SAMPLE_TYPES)} An unrecognised "
                "value would explain the whole test split, which is also the "
                "subset every metric would then score.",
            )
            continue

        if sample_type == "index":
            indices = samples.get("indices")
            if not isinstance(indices, list) or not indices:
                issues.error(
                    f"{where}.samples.indices",
                    "must be a non-empty list of sample indices when "
                    f"samples.type is 'index', got {indices!r}.",
                )
                continue
            bad = [
                i
                for i in indices
                if isinstance(i, bool) or not isinstance(i, int) or i < 0
            ]
            if bad:
                issues.error(
                    f"{where}.samples.indices",
                    f"must contain non-negative integers; {bad} is not usable.",
                )
        elif sample_type == "random":
            count = samples.get("count")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                issues.error(
                    f"{where}.samples.count",
                    "must be a positive integer when samples.type is "
                    f"'random', got {count!r}.",
                )


def _validate_explanation_targets(config: dict, issues: ConfigIssues) -> None:
    """
    Check each explainer's ``target``: a mode, or a list of fixed classes.

    A list holds class indices (int) or class names (str, as the ``target``
    column of the results names them). Names are resolved against the fitted
    encoder, which exists only once the data is split, so an unknown name fails
    there; everything else is checked here, before any model trains.

    Parameters
    ----------
    config : dict
        The resolved config.
    issues : ConfigIssues
        Collector to append to.
    """
    modes = get_args(Targets)
    section = config.get("explanation_config") or {}
    for index, entry in enumerate(section.get("explainers") or []):
        # Resolution fills `target` from master, so only an unresolved config,
        # checked on its own, lacks it.
        if not isinstance(entry, dict) or "target" not in entry:
            continue
        where = (
            f"explanation_config.explainers[{index}] "
            f"('{entry.get('explainer', '?')}').target"
        )
        target = entry.get("target")
        if isinstance(target, str):
            if target not in modes:
                issues.error(
                    where,
                    f"must be one of {list(modes)} or a list of classes, got "
                    f"{target!r}.{_suggest(target, set(modes))}",
                )
            continue
        if not isinstance(target, list) or not target:
            hint = (
                f" Write [{target}] for one class." if isinstance(target, int) else ""
            )
            issues.error(
                where,
                f"must be one of {list(modes)} or a non-empty list of class "
                f"indices or names, got {target!r}.{hint}",
            )
            continue
        bad = [
            t
            for t in target
            if isinstance(t, bool)
            or not isinstance(t, int | str)
            or (isinstance(t, int) and t < 0)
        ]
        if bad:
            issues.error(
                where,
                f"must list non-negative class indices or class names; {bad} is "
                "not usable.",
            )
        elif len(set(target)) != len(target):
            # Each class is one result row with its own seed; a repeat would
            # explain and score it twice under the same name.
            issues.error(where, f"lists a class twice: {target}.")


def _validate_hyperparams(config: dict, issues: ConfigIssues) -> None:
    """
    Check every model entry's ``hyperparams`` block against what training takes.

    The block is handed to
    :meth:`~xai4tsc.models.base.ModelBase.train_model` as keyword arguments - all
    but ``loss_params``, ``optimizer_params`` and ``scheduler_params``, which the
    runner consumes when it builds those objects - so an unrecognised key raises
    there. Reporting it here instead names the entry and offers the near-miss,
    and does so before a dataset is downloaded. It is an error rather than a
    warning because the keys decide how the model trains: a silently dropped
    ``epochs`` moves every number the run produces.

    The accepted names come from :func:`~experiment_runner.defaults.hyperparam_names`,
    which derives them from the pointer table, so they cannot drift from the
    signature.

    Parameters
    ----------
    config : dict
        The resolved config.
    issues : ConfigIssues
        Collector to append to.
    """
    accepted = hyperparam_names()
    for index, entry in enumerate(
        (config.get("train_config") or {}).get("models") or []
    ):
        if not isinstance(entry, dict):
            continue
        hyperparams = entry.get("hyperparams")
        if not isinstance(hyperparams, dict):
            continue
        where = (
            f"train_config.models[{index}] ('{entry.get('model', '?')}').hyperparams"
        )
        for key in hyperparams:
            if key not in accepted:
                issues.error(
                    where,
                    f"'{key}' is not a training parameter.{_suggest(key, accepted)}",
                )


def config_sanity_check(config: dict, issues: "ConfigIssues | None" = None) -> bool:
    """
    Check whether the supplied config contains errors.

    First adds any external components declared via ``source`` to the runner's
    tables (see
    :func:`~experiment_runner.lookups.load_external_components`), then validates
    every component list entry against those tables, so external classes loaded
    from source are accepted.

    Problems are **split by consequence** and collected into one report:

    * an unregistered component name is an **error** - the entry cannot run;
    * a key the runner will never read is a **warning** - the entry runs, but not
      as the user wrote it. This is where most real typos land, because a parameter
      name that does not match is dropped by
      :func:`~xai4tsc.utils.utils.dict_to_args` and the component silently uses its
      own default.

    Keys in the *mapping* sections are handled separately, by
    :func:`_merge_warn_drop` during resolution; this function owns the *list*
    entries, which that merge cannot see into.

    Parameters
    ----------
    config : dict
        Configuration to check.
    issues : ConfigIssues, optional
        Collector to append to, so these problems are reported alongside those
        found during resolution.  When omitted, one is created and reported here.

    Returns
    -------
    bool
        ``True`` if the configuration contains no errors.

    Raises
    ------
    ValueError
        If any error was recorded, listing all of them: an unregistered component,
        an explainer that can read none of the configured data domains, or a
        domain-restricted metric no explainer can satisfy. Only when *issues* is
        omitted; otherwise the caller's report raises.
    """
    # Load external classes into the runner's tables before validating, so a
    # configured `source` component resolves like a built-in.
    load_external_components(config)

    own_report = issues is None
    issues = ConfigIssues() if issues is None else issues

    _validate_framework_version(config, issues)
    _validate_train_switch(config["train_config"])
    _validate_general_seeding(config.get("general", {}), issues)
    _validate_data_splits(config, issues)
    _validate_encoders(config, issues)
    _validate_explanation_samples(config, issues)
    _validate_explanation_targets(config, issues)
    _validate_visualization_types(config, issues)
    _validate_hyperparams(config, issues)
    _validate_training_lookups(config, issues)
    _validate_perturb_funcs(config, issues)

    # Component names and entry keys, collected so one run reports all of them.
    _validate_entries(config, issues)

    # Domain compatibility. Every configured dataset declares the domain its arrays
    # are in, which is the domain the model consumes, so it decides two things:
    # which explainers can read it, and what a plain attributor's explanation ends up
    # in. Both are static, so both are checked here rather than failing per dataset.
    from xai4tsc.evaluation.evaluate import required_domains_for
    from xai4tsc.xai.explain import NotExplainableError, check_explainable

    data_domains = _configured_data_domains(config)

    explainer_domains: set = set()
    for index, exp_conf in enumerate(config["explanation_config"]["explainers"]):
        # A missing or renamed identity key is already in the report.
        cls = EXPLAINERS.get(str(exp_conf.get("explainer", "")).lower())
        if cls is None:
            continue
        where = f"explanation_config.explainers[{index}] ('{exp_conf['explainer']}')"
        readable: set = set()
        refusals = []
        for data_domain in sorted(data_domains, key=lambda d: d.value):
            try:
                check_explainable(cls, data_domain)
                readable.add(data_domain)
            except NotExplainableError as err:
                refusals.append(str(err))
        for refusal in refusals:
            if readable:
                issues.warn(where, f"{refusal} Those datasets will fail.")
            else:
                issues.error(where, refusal)
        # A plain attributor explains in whichever domain the data is, so its
        # capability is the set of configured data domains, not its declared default.
        if getattr(cls, "explains_in_data_domain", False):
            explainer_domains |= readable
        else:
            explainer_domains |= getattr(cls, "explanation_domains", set())
    for index, metric_conf in enumerate(
        config.get("evaluation_config", {}).get("metrics", [])
    ):
        # A metric tied to the model-native domain is satisfiable by any configured
        # data domain; the per-pair runtime check uses the explanation's own.
        required: set = set()
        for data_domain in data_domains:
            # An unregistered or missing name is already in the report.
            required |= required_domains_for(
                METRICS.get(metric_conf.get("metric")), data_domain
            )
        if required and not (required & explainer_domains):
            issues.error(
                f"evaluation_config.metrics[{index}] ('{metric_conf['metric']}')",
                f"requires an explanation in domain(s) "
                f"{{{', '.join(d.value for d in required)}}}, but no configured "
                "explainer produces one.",
            )

    if own_report:
        issues.report()
    return not issues.errors
