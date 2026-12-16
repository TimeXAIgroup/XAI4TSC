"""
Every config-string-to-object table of the runner.

The package takes objects - a :class:`torch.nn.Module` loss, a
:class:`torch.optim.Optimizer` subclass, an sklearn-style target encoder, a
:class:`~xai4tsc.utils.DomainTransform`, an explainer, an evaluator - so the only
gap is that YAML cannot hold a Python object. This module closes it in one place.

Two kinds of table live here:

- Component tables (:data:`MODELS`, :data:`EXPLAINERS`, :data:`METRICS`,
  :data:`SYNTHETIC_DATASETS`), copied from the package catalogs and extended with
  the ``source`` components of a config by :func:`load_external_components`,
  which is gated by ``general.allow_external_code``.
- :class:`Lookup` families (encoder, loss, optimizer, scheduler, transform): a
  table plus a dotted-path escape hatch, so a loss that has no table entry still
  works. A dotted path must resolve to a class of the family's kind before
  anything is constructed, so a config cannot name an arbitrary callable such as
  ``os.system``.

Each family then constructs in the way that suits it: an encoder and a transform
are built with their parameters, a loss with its list parameters as tensors, and
an optimizer and a scheduler are deferred into a :func:`functools.partial`
because they need ``model.parameters()`` or the optimizer, which only exist inside
``train_model``.
"""

import hashlib
import importlib.machinery
import importlib.util
import inspect
import logging
import pkgutil
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import quantus
import torch
from quantus.functions import perturb_func as _quantus_perturb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder
from torch import nn, optim
from torch.optim import lr_scheduler

import xai4tsc
from xai4tsc.data import MultiHotLabelEncoder, PowersetLabelEncoder
from xai4tsc.evaluation import EvaluatorBase
from xai4tsc.models.base import ModelBase
from xai4tsc.utils.fourier_transforms import (
    DomainTransform,
    FourierTransform,
    RFFTransform,
    STFTransform,
)
from xai4tsc.utils.perturbation import BASELINES, baseline_replacement
from xai4tsc.xai.base import ExplainerBase

logger = logging.getLogger("xai4tsc.runner.lookups")


# ── component tables ──────────────────────────────────────────────────────────

MODELS: dict[str, type] = dict(xai4tsc.MODELS)
"""Config ``model`` (lower case) -> model class."""

EXPLAINERS: dict[str, type] = dict(xai4tsc.EXPLAINERS)
"""Config ``method`` (lower case) -> explainer class."""

METRICS: dict[str, Callable] = dict(xai4tsc.METRICS)
"""Config ``metric`` (exact display name) -> callable building an evaluator."""

QUANTUS_METRICS: dict[str, type[quantus.Metric]] = dict(xai4tsc.QUANTUS_METRICS)
"""Config ``metric`` -> Quantus class, for the metrics :data:`METRICS` adapts."""

SYNTHETIC_DATASETS: dict[str, type] = dict(xai4tsc.SYNTHETIC_DATASETS)
"""Config ``dataset`` -> synthetic dataset class."""


def _split_source(source: str) -> tuple[Path, str]:
    """
    Split a ``source`` value into its file and its symbol.

    Parameters
    ----------
    source : str
        ``"path/to/file.py:Symbol"``. It is split at the last colon, so a Windows
        drive letter stays part of the path.

    Returns
    -------
    tuple of (Path, str)
        The file and the name of the symbol in it.

    Raises
    ------
    ValueError
        If *source* is not a string of that form.
    """
    path, sep, symbol = source.rpartition(":") if isinstance(source, str) else ("",) * 3
    if not (sep and path and symbol):
        raise ValueError(
            f"source must name a file and a symbol in it, as "
            f"'./my_model.py:MyModel', got {source!r}."
        )
    return Path(path), symbol


def load_from_path(source: str) -> object:
    """
    Import the symbol a ``source`` value names from a Python file.

    Executes the file (running arbitrary Python) and returns the attribute named
    after the colon, a class or a function. The module is registered under a name
    suffixed with a hash of its path, so two different files never collide in
    ``sys.modules``. Call it only behind ``general.allow_external_code``.

    Parameters
    ----------
    source : str
        ``"path/to/file.py:Symbol"``.

    Returns
    -------
    object
        The symbol.

    Raises
    ------
    ValueError
        If *source* is not of that form.
    FileNotFoundError
        If the file does not exist.
    ImportError
        If the file cannot be imported or does not define the symbol.
    """
    path, symbol = _split_source(source)
    if not path.is_file():
        raise FileNotFoundError(f"External source file not found: {path}")

    logger.warning(
        "Loading external source from %s - this executes arbitrary Python code.",
        path,
    )

    # Unique module name so two external files never clash in sys.modules.
    name_suffix = hashlib.sha1(str(path).encode()).hexdigest()[:10]
    src_name = f"{path.stem}_{name_suffix}"
    loader = importlib.machinery.SourceFileLoader(src_name, str(path))
    spec = importlib.util.spec_from_loader(src_name, loader)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[src_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(src_name, None)  # as importlib does for a failed import
        raise

    try:
        return getattr(module, symbol)
    except AttributeError as exc:
        raise ImportError(f"'{symbol}' not found in external source {path}") from exc


def _check_name_collision(kind: str, entry: dict, existing: object) -> None:
    """
    Refuse a ``source`` entry whose name already denotes a different class.

    The same file and class name again (a second config in one process) is fine,
    and is compared without importing the file a second time.

    Parameters
    ----------
    kind : str
        The entry's id key (``"model"``, ``"explainer"``, ``"metric"``).
    entry : dict
        The config entry.
    existing : object
        What the table already holds under the entry's name.

    Raises
    ------
    ValueError
        If the entry's class is not the one the table holds, or its ``source`` is
        malformed.
    """
    if not entry.get("source"):
        return
    path, class_name = _split_source(entry["source"])
    try:
        held_file = Path(inspect.getfile(existing)).resolve()
    except TypeError:  # a partial or other non-class entry
        held_file = None
    if getattr(existing, "__name__", None) == class_name and held_file == (
        path.resolve()
    ):
        return
    held = (
        f"{existing.__module__}.{existing.__qualname__}"
        if isinstance(existing, type)
        else repr(existing)
    )
    raise ValueError(
        f"{kind} '{entry[kind]}' is already {held}, "
        f"so class '{class_name}' from {path} would be ignored; give it another "
        "name."
    )


def load_external_components(config: dict) -> None:
    """
    Add the config's ``source`` components to the tables.

    A configured model, explainer or metric whose name is absent from its table but
    whose entry supplies ``source: path/to/file.py:ClassName`` is imported from that
    file and added, so the rest of the pipeline treats it like a built-in.

    Gated by ``general.allow_external_code`` (default ``False``), because importing
    the file executes it. If a path is supplied while the flag is off, a warning is
    logged and the component is left out, so the config check then reports the
    unknown name.

    Parameters
    ----------
    config : dict
        Resolved configuration dict.

    Raises
    ------
    TypeError
        If a loaded class is not a subclass of its family's base class
        (:class:`~xai4tsc.models.base.ModelBase`,
        :class:`~xai4tsc.xai.ExplainerBase`,
        :class:`~xai4tsc.evaluation.EvaluatorBase`).
    ValueError
        If a ``source`` entry names a component the table already holds as a
        different class, which would otherwise be used instead without notice, or
        its ``source`` is not ``path:Symbol``.
    """
    allow = config.get("general", {}).get("allow_external_code", False)

    def _load(kind: str, base: type, name: str, item: dict) -> type | None:
        source = item.get("source")
        if not source:
            return None
        if not allow:
            logger.warning(
                "External source '%s' specified for %s '%s' but "
                "general.allow_external_code is false; not loading.",
                source,
                kind,
                name,
            )
            return None
        cls = load_from_path(source)
        if not (isinstance(cls, type) and issubclass(cls, base)):
            raise TypeError(
                f"External {kind} '{name}' must be a {base.__name__} subclass, "
                f"got {cls!r}."
            )
        logger.info("Loaded external %s '%s' from %s", kind, name, source)
        return cls

    # Models and explainers are looked up case-insensitively, metrics by their
    # exact display name.
    families = (
        ("train_config", "models", "model", ModelBase, MODELS, str.lower),
        (
            "explanation_config",
            "explainers",
            "explainer",
            ExplainerBase,
            EXPLAINERS,
            str.lower,
        ),
        ("evaluation_config", "metrics", "metric", EvaluatorBase, METRICS, str),
    )
    for section, list_key, id_key, base, table, fold in families:
        for entry in config.get(section, {}).get(list_key, []):
            # A missing or 1.x identity key is reported by the entry check.
            if not isinstance(entry.get(id_key), str):
                continue
            key = fold(entry[id_key])
            if key in table:
                _check_name_collision(id_key, entry, table[key])
                continue
            if (cls := _load(id_key, base, entry[id_key], entry)) is not None:
                table[key] = cls

    # Custom perturbation functions, named `perturb_func: {source: ...}`.
    for _, spec in perturb_func_specs(config):
        if not isinstance(spec, dict) or not isinstance(spec.get("source"), str):
            continue  # a name, or a malformed value the config check reports
        source = spec["source"]
        if source in _EXTERNAL_PERTURB_FUNCS:
            continue
        if not allow:
            logger.warning(
                "External perturb_func '%s' specified but "
                "general.allow_external_code is false; not loading.",
                source,
            )
            continue
        func = load_from_path(source)
        if not callable(func):
            raise TypeError(
                f"External perturb_func {source!r} must be a function, got {func!r}."
            )
        _EXTERNAL_PERTURB_FUNCS[source] = func


def perturb_func_specs(config: dict) -> Iterator[tuple[str, object]]:
    """
    Yield every configured ``perturb_func`` with where it was set.

    Covers explainer and metric entries and, through ``init_params.base``, the
    explainer a wrapper nests, since a wrapped TSHAP takes one too.

    Parameters
    ----------
    config : dict
        Resolved configuration dict.

    Yields
    ------
    tuple of (str, object)
        The config location, e.g.
        ``"explanation_config.explainers[0] ('Frequency').init_params.base"``, and
        the ``perturb_func`` value set there.
    """
    for section, list_key, id_key in (
        ("explanation_config", "explainers", "explainer"),
        ("evaluation_config", "metrics", "metric"),
    ):
        for index, entry in enumerate(config.get(section, {}).get(list_key) or []):
            where = f"{section}.{list_key}[{index}]"
            if isinstance(entry, dict):
                where += f" ('{entry.get(id_key, '?')}')"
            while isinstance(entry, dict) and isinstance(
                entry.get("init_params"), dict
            ):
                init = entry["init_params"]
                if init.get("perturb_func") is not None:
                    yield where, init["perturb_func"]
                entry = init.get("base")
                where += ".init_params.base"


# ── Lookup families ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Lookup:
    """
    One config-string-to-object family.

    Parameters
    ----------
    table : dict
        Config name (lower case) -> the class it denotes.
    key : str
        The config key this family is configured by, used in every message so an
        error names the YAML key the user wrote (``"encode"``, ``"loss_func"``).
    label : str
        The thing being named, article included (``"an encoder"``, ``"a loss"``),
        so the sentences read correctly.
    example : str
        A dotted path to show in the "available" line.
    kind : type, optional
        Base class a dotted path must resolve to a subclass of.
    requires : tuple of str, optional
        Methods a dotted-path class must have, for a family without a base class
        (sklearn-style encoders).
    params_key : str, optional
        The config key holding the constructor arguments, for the "parameters
        without a name" message.
    retired : dict, optional
        Names that used to work, mapped to the reason they no longer do. A retired
        name must say what to use instead: a config carrying one stops running.
    """

    table: dict[str, type]
    key: str
    label: str
    example: str
    kind: type | None = None
    requires: tuple[str, ...] = ()
    params_key: str = ""
    retired: dict[str, str] = field(default_factory=dict)

    def given(self, name: str | None, params: dict | None) -> bool:
        """
        Return whether *name* is set, refusing parameters without one.

        Parameters
        ----------
        name : str or None
            The configured name; ``None`` or a blank string means unset.
        params : dict or None
            The configured constructor arguments.

        Returns
        -------
        bool
            ``False`` when the family's default applies.

        Raises
        ------
        ValueError
            If *params* were given without a *name*; they would be discarded.
        """
        if name is not None and not (isinstance(name, str) and not name.strip()):
            return True
        if params:
            article = "an" if self.key[0] in "aeiou" else "a"
            raise ValueError(
                f"{self.params_key} {params!r} were given without {article} "
                f"{self.key} to apply them to. Name {self.label} as well, or drop "
                "the parameters."
            )
        return False

    def resolve(self, name: str) -> type:
        """
        Return the class that *name* denotes.

        Table lookups are case-folded, because configs in the wild spell a loss
        ``"CrossEntropy"``; a dotted path is left alone, since
        ``torch.nn.BCEWithLogitsLoss`` cannot resolve lower-cased.

        Parameters
        ----------
        name : str
            A key of :attr:`table`, or a dotted import path to a class.

        Returns
        -------
        type
            The class. Constructing it is the caller's business.

        Raises
        ------
        ValueError
            If *name* is not a string, is retired, resolves to nothing, or a dotted
            path resolves to something other than a class of the family's kind.
            Falling back to a default instead would run a different experiment
            and report plausible numbers for it.
        """
        if not isinstance(name, str):
            raise ValueError(
                f"{self.key} must be a string naming {self.label}, got "
                f"{type(name).__name__} ({name!r}). {self._available()}"
            )
        folded = name.lower()
        if folded in self.table:
            return self.table[folded]
        if folded in self.retired:
            raise ValueError(
                f"{self.key}: '{name}' is no longer available because "
                f"{self.retired[folded]}. {self._available()}"
            )
        if "." in name:
            return self._from_dotted_path(name)
        raise ValueError(f"Unknown {self.key}: '{name}'. {self._available()}")

    def construct(self, name: str, params: dict | None = None) -> object:
        """
        Resolve *name* and build it with *params*.

        Parameters
        ----------
        name : str
            As :meth:`resolve`.
        params : dict, optional
            Constructor keyword arguments.

        Returns
        -------
        object
            The constructed instance.

        Raises
        ------
        ValueError
            If construction fails. The parameters come from YAML, so a wrong name
            or a wrong shape is a config error and is reported as one.
        """
        factory = self.resolve(name)
        params = params or {}
        try:
            return factory(**params)
        except (TypeError, ValueError) as exc:
            if params:
                raise ValueError(
                    f"{self.key}: '{name}' could not be constructed from {params!r} "
                    f"({exc}). Check the parameter names and values against "
                    f"{getattr(factory, '__name__', factory)}."
                ) from exc
            raise ValueError(
                f"{self.key}: '{name}' could not be constructed without arguments "
                f"({exc}). Supply one that takes none, or pass the object directly "
                "from Python instead of via YAML."
            ) from exc

    def _available(self) -> str:
        """Return the sentence listing what this family accepts."""
        return (
            f"Available: {sorted(self.table)}, or a dotted path to {self.label} "
            f"class, e.g. '{self.example}'."
        )

    def _from_dotted_path(self, path: str) -> type:
        """
        Import the class named by a dotted *path* and check its kind.

        Parameters
        ----------
        path : str
            Dotted path, e.g. ``"torch.optim.NAdam"``.

        Returns
        -------
        type
            The imported class.

        Raises
        ------
        ValueError
            If the module or the attribute does not exist, or it is not a class of
            the family's kind. Nothing is called before this check passes.
        """
        try:
            candidate = pkgutil.resolve_name(path)
        except (ImportError, AttributeError, ValueError) as exc:
            raise ValueError(
                f"Unknown {self.key}: '{path}' could not be imported ({exc}). "
                f"{self._available()}"
            ) from exc
        if self.kind is not None:
            ok = isinstance(candidate, type) and issubclass(candidate, self.kind)
            wanted = f"a subclass of {self.kind.__name__}"
        else:
            ok = isinstance(candidate, type) and all(
                callable(getattr(candidate, method, None)) for method in self.requires
            )
            wanted = f"a class with {' and '.join(self.requires)}"
        if not ok:
            raise ValueError(
                f"{self.key}: '{path}' is not {wanted}, so it cannot be "
                f"{self.label}. {self._available()}"
            )
        logger.info("Resolved %s '%s' to %s.", self.key, path, candidate.__name__)
        return candidate


# ── encoders ──────────────────────────────────────────────────────────────────

ENCODERS: dict[str, type] = {
    "label": LabelEncoder,
    "multihot": MultiHotLabelEncoder,
    "powerset": PowersetLabelEncoder,
}
"""Config name -> an sklearn-style target encoder class, constructed per dataset."""

_RETIRED_ENCODERS: dict[str, str] = {
    "onehot": (
        "it used a scikit-learn feature encoder in the label slot; use 'label', "
        "which produced identical class indices on scalar labels"
    ),
    "ordinal": (
        "it used a scikit-learn feature encoder in the label slot; use 'label', "
        "since a class index is nominal and its order changes no result"
    ),
}
"""Names that used to work, with the reason they no longer do.

``"multihot"`` is deliberately absent. It used to select the label-powerset
reduction and now keeps the multi-hot rows, so it is *reused* rather than
retired, and a name cannot be both (a table hit is resolved before this map is
consulted). A stale config does not silently switch formulation: the rows are a
2-D target, and ``ModelBase._check_loss`` refuses an index-target loss such as
``CrossEntropy`` against one before the first epoch, naming the fix. A config
that only evaluates a checkpoint fails as loudly, on the output-width mismatch
when the state dict is loaded.
"""

_ENCODER_LOOKUP = Lookup(
    table=ENCODERS,
    key="encode",
    label="an encoder",
    example="sklearn.preprocessing.LabelBinarizer",
    requires=("fit", "transform"),
    params_key="encode_params",
    retired=_RETIRED_ENCODERS,
)


def build_encoder(name: str | None, params: dict | None = None) -> object:
    """
    Return a fresh encoder for the config value *name*.

    The runner keeps the string as well as the object, because the split-cache
    key is hashed from it (:func:`~experiment_runner.cache.split_cache_params`).

    Parameters
    ----------
    name : str or None
        A key of :data:`ENCODERS`, or a dotted import path to an encoder class
        with ``fit`` and ``transform`` (e.g.
        ``"sklearn.preprocessing.MultiLabelBinarizer"``). ``None`` or an empty
        string gives the default :class:`~sklearn.preprocessing.LabelEncoder`.
    params : dict, optional
        Constructor arguments, e.g. ``{"classes": ["7Hz", "19Hz", "37Hz"]}`` for
        :class:`~xai4tsc.data.MultiHotLabelEncoder`. Most encoders take none.

    Returns
    -------
    object
        An unfitted encoder, ready to hand to
        :meth:`~xai4tsc.data.base.DatasetBase.split`.

    Raises
    ------
    ValueError
        If *name* is not a string, is a retired name, or resolves to nothing;
        falling back to the default instead would train a different problem and
        report plausible numbers for it. Also if *params* were given without a
        *name* to apply them to.
    """
    if not _ENCODER_LOOKUP.given(name, params):
        return LabelEncoder()
    return _ENCODER_LOOKUP.construct(name, params)


# ── losses ────────────────────────────────────────────────────────────────────

LOSSES: dict[str, type[nn.Module]] = {
    "crossentropy": nn.CrossEntropyLoss,
    "bcewithlogits": nn.BCEWithLogitsLoss,
    "nll": nn.NLLLoss,
}
"""Config name -> loss class. Anything else resolves by dotted path."""

_LOSS_LOOKUP = Lookup(
    table=LOSSES,
    key="loss_func",
    label="a loss",
    example="torch.nn.BCEWithLogitsLoss",
    kind=nn.Module,
    params_key="loss_params",
)


def build_loss(name: str | None, params: dict | None = None) -> nn.Module | None:
    """
    Return the loss object for the config value *name*.

    The package takes the loss object itself (see
    :meth:`~xai4tsc.models.base.ModelBase.train_model`), so every ``nn.*Loss`` and
    every custom :class:`~torch.nn.Module` with a ``(logits, targets) -> scalar``
    call works without a table entry.

    Parameters
    ----------
    name : str or None
        A key of :data:`LOSSES` (matched case-insensitively, since configs spell
        it ``"CrossEntropy"``), or a dotted import path to a
        :class:`~torch.nn.Module` subclass. ``None`` returns ``None``, which
        leaves :meth:`~xai4tsc.models.base.ModelBase.train_model` on its own
        default so the default lives in one place.
    params : dict, optional
        Constructor arguments, e.g. ``{"weight": [1.0, 3.0, 1.0]}``. List values
        become ``float32`` tensors - see :func:`as_tensors`.

    Returns
    -------
    torch.nn.Module or None
        The constructed loss, or ``None`` when no name was given.

    Raises
    ------
    ValueError
        If *name* resolves to nothing, if construction fails, or if *params* were
        given without a *name* to apply them to.
    """
    if not _LOSS_LOOKUP.given(name, params):
        return None
    return _LOSS_LOOKUP.construct(name, as_tensors(params or {}))


def as_tensors(params: dict) -> dict:
    """
    Return *params* with every list value converted to a ``float32`` tensor.

    The tensor-valued arguments of the torch loss family - ``weight`` for
    :class:`~torch.nn.CrossEntropyLoss` and :class:`~torch.nn.NLLLoss`,
    ``weight`` and ``pos_weight`` for :class:`~torch.nn.BCEWithLogitsLoss` - are
    registered buffers, and a list cannot be assigned to one: the constructor
    raises ``cannot assign 'list' object to buffer 'weight'``. YAML has no tensor,
    so the conversion happens here. ``float32`` specifically, because a
    ``float64`` weight makes the loss raise ``expected scalar type Float but
    found Double`` at the first call.

    Parameters
    ----------
    params : dict
        Constructor arguments as they came from YAML.

    Returns
    -------
    dict
        The same mapping with list and tuple values as tensors.
    """
    converted = {}
    for key, value in params.items():
        if isinstance(value, (list, tuple)):
            converted[key] = torch.tensor(value, dtype=torch.float32)
            logger.debug("Converted loss param '%s' to a float32 tensor.", key)
        else:
            converted[key] = value
    return converted


# ── optimizers ────────────────────────────────────────────────────────────────

OPTIMIZERS: dict[str, type[optim.Optimizer]] = {
    "adam": optim.Adam,
    "adamw": optim.AdamW,
    "sgd": optim.SGD,
    "rmsprop": optim.RMSprop,
}
"""Config name -> optimizer class. Anything else resolves by dotted path."""

_OPTIMIZER_LOOKUP = Lookup(
    table=OPTIMIZERS,
    key="optimizer",
    label="an optimizer",
    example="torch.optim.NAdam",
    kind=optim.Optimizer,
    params_key="optimizer_params",
)


def build_optimizer(name: str | None, params: dict | None = None) -> Callable | None:
    """
    Return the optimizer factory for the config value *name*.

    An optimizer cannot be fully constructed here: it needs
    ``model.parameters()``, which only exists inside
    :meth:`~xai4tsc.models.base.ModelBase.train_model`. So this returns the class,
    or a :func:`functools.partial` carrying the configured arguments, and the
    package calls it with ``(self.parameters(), lr=learn_rate)``.

    Parameters
    ----------
    name : str or None
        A key of :data:`OPTIMIZERS` (matched case-insensitively), or a dotted
        import path to a :class:`torch.optim.Optimizer` subclass. ``None``
        returns ``None``, which leaves
        :meth:`~xai4tsc.models.base.ModelBase.train_model` on its own default so
        the default lives in one place.
    params : dict, optional
        Constructor arguments beyond the parameters and the learning rate, e.g.
        ``{"momentum": 0.9, "nesterov": true}``. They are bound into a
        :func:`functools.partial`; ``learn_rate`` stays a ``train_model``
        parameter and is applied there.

    Returns
    -------
    Callable or None
        The class, a partial of it, or ``None`` when no name was given.

    Raises
    ------
    ValueError
        If *name* resolves to nothing, or if *params* were given without a *name*
        to apply them to.
    """
    if not _OPTIMIZER_LOOKUP.given(name, params):
        return None
    factory = _OPTIMIZER_LOOKUP.resolve(name)
    # Returning the bare class when there is nothing to bind keeps the run log
    # and any repr readable.
    return partial(factory, **params) if params else factory


# ── learning-rate schedulers ──────────────────────────────────────────────────

SCHEDULERS: dict[str, type[lr_scheduler.LRScheduler]] = {
    "step": lr_scheduler.StepLR,
    "multistep": lr_scheduler.MultiStepLR,
    "exponential": lr_scheduler.ExponentialLR,
    "cosine": lr_scheduler.CosineAnnealingLR,
    "plateau": lr_scheduler.ReduceLROnPlateau,
}
"""Config name -> scheduler class. Anything else resolves by dotted path."""

_SCHEDULER_LOOKUP = Lookup(
    table=SCHEDULERS,
    key="scheduler",
    label="a scheduler",
    example="torch.optim.lr_scheduler.OneCycleLR",
    kind=lr_scheduler.LRScheduler,
    params_key="scheduler_params",
)


def build_scheduler(
    name: str | None, params: dict | None = None, mode: str = "min"
) -> Callable | None:
    """
    Return the learning-rate scheduler factory for the config value *name*.

    A scheduler needs the optimizer, which only exists inside
    :meth:`~xai4tsc.models.base.ModelBase.train_model`, so this returns the class
    or a :func:`functools.partial` carrying the configured arguments, and the
    package calls it with the optimizer, as :func:`build_optimizer` does with
    the parameters.

    A :class:`~torch.optim.lr_scheduler.ReduceLROnPlateau` steps on the
    monitored value, so it gets *mode* unless *params* set one; ``train_model``
    raises on a mode set by hand that disagrees.

    Parameters
    ----------
    name : str or None
        A key of :data:`SCHEDULERS` (matched case-insensitively), or a dotted
        import path to a :class:`torch.optim.lr_scheduler.LRScheduler` subclass.
        ``None`` returns ``None``: the learning rate stays fixed.
    params : dict, optional
        Constructor arguments beyond the optimizer, e.g. ``{"step_size": 5}`` for
        ``"step"`` or ``{"T_max": 20}`` for ``"cosine"``.
    mode : {"min", "max"}
        The direction training monitors: the monitor's, or ``"min"`` for a loss,
        which includes the training loss a monitor falls back to without
        validation data.

    Returns
    -------
    Callable or None
        The class, a partial of it, or ``None`` when no name was given.

    Raises
    ------
    ValueError
        If *name* resolves to nothing, or if *params* were given without a *name*
        to apply them to.
    """
    if not _SCHEDULER_LOOKUP.given(name, params):
        return None
    factory = _SCHEDULER_LOOKUP.resolve(name)
    params = dict(params or {})
    if issubclass(factory, lr_scheduler.ReduceLROnPlateau):
        params.setdefault("mode", mode)
    return partial(factory, **params) if params else factory


# ── early-stopping monitors ───────────────────────────────────────────────────


def _scored_columns(
    y_true: np.ndarray, y_score: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return one column per output, keeping only those with both classes present.

    Class indices become one-hot rows, so binary, multiclass and multi-label
    labels are all scored one column per output. A column that is all one value
    has nothing to rank: scikit-learn would make the whole macro average NaN, and
    a NaN never counts as an improvement, so it is left out, as
    :meth:`~xai4tsc.models.base.ModelBase.evaluate_model` does.

    Parameters
    ----------
    y_true : np.ndarray
        Class indices ``(n,)`` or multi-hot rows ``(n, n_outputs)``.
    y_score : np.ndarray
        Probabilities ``(n, n_outputs)``.

    Returns
    -------
    tuple of np.ndarray
        The truth and the probabilities of the scorable columns.
    """
    if y_true.ndim == 1:
        y_true = y_true[:, None] == np.arange(y_score.shape[1])
    keep = [j for j in range(y_true.shape[1]) if np.unique(y_true[:, j]).size == 2]
    return y_true[:, keep], y_score[:, keep]


def _macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Return the macro one-vs-rest AUROC over the scorable columns."""
    truth, score = _scored_columns(y_true, y_score)
    return roc_auc_score(truth, score, average="macro") if truth.size else np.nan


def _macro_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Return the macro average precision over the scorable columns."""
    truth, score = _scored_columns(y_true, y_score)
    return (
        average_precision_score(truth, score, average="macro") if truth.size else np.nan
    )


def _predicted(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    """
    Return hard predictions: the argmax for class indices, 0.5 for multi-hot.

    shortcut: a fixed 0.5 threshold for multi-hot labels, until the model
    carries its own prediction threshold.
    """
    return (y_score >= 0.5).astype(int) if y_true.ndim == 2 else y_score.argmax(1)


MONITORS: dict[str, tuple[Callable[[np.ndarray, np.ndarray], float], str]] = {
    "auroc": (_macro_auroc, "max"),
    "average_precision": (_macro_average_precision, "max"),
    "accuracy": (lambda y, p: accuracy_score(y, _predicted(y, p)), "max"),
    "f1_macro": (
        lambda y, p: f1_score(y, _predicted(y, p), average="macro", zero_division=0),
        "max",
    ),
}
"""Config name -> ``(monitor(y_true, y_score), mode)`` for ``train_model``."""


def build_monitor(
    name: str | None,
) -> tuple[Callable[[np.ndarray, np.ndarray], float] | None, str]:
    """
    Return the monitor and its direction for the config value *name*.

    The direction belongs to the score, so the config names only the score
    and the runner passes both to
    :meth:`~xai4tsc.models.base.ModelBase.train_model`.

    Parameters
    ----------
    name : str or None
        A key of :data:`MONITORS`, matched case-insensitively. ``None`` keeps
        the validation loss.

    Returns
    -------
    tuple
        ``(monitor, mode)``; ``(None, "min")`` when no name was given.

    Raises
    ------
    ValueError
        If *name* is not a key of :data:`MONITORS`.
    """
    if name is None:
        return None, "min"
    if not isinstance(name, str) or name.lower() not in MONITORS:
        raise ValueError(
            f"Unknown monitor: {name!r}. Available: {sorted(MONITORS)}, or null "
            "for the validation loss."
        )
    return MONITORS[name.lower()]


# ── transforms ────────────────────────────────────────────────────────────────

TRANSFORMS: dict[str, type[DomainTransform]] = {
    "fft": FourierTransform,
    "rfft": RFFTransform,
    "stft": STFTransform,
}
"""Config ``transform.name`` -> transform class. Anything else resolves by path."""

_TRANSFORM_LOOKUP = Lookup(
    table=TRANSFORMS,
    key="transform",
    label="a transform",
    example="xai4tsc.utils.STFTransform",
    kind=DomainTransform,
)


def build_transform(entry: dict | None) -> DomainTransform | None:
    """
    Build the transform object an explainer entry's ``transform`` block names.

    Parameters
    ----------
    entry : dict or None
        ``{"name": ..., "params": {...}}`` from the config, or ``None`` to leave
        the explainer on its default.

    Returns
    -------
    DomainTransform or None
        The constructed transform, or ``None`` when *entry* is ``None``.

    Raises
    ------
    ValueError
        If *entry* is not a mapping, or its name or parameters do not build a
        transform.
    """
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise ValueError(
            f"transform must be a mapping with 'name' and 'params', got {entry!r}."
        )
    return _TRANSFORM_LOOKUP.construct(entry.get("name"), entry.get("params"))


# ── Perturbation functions ────────────────────────────────────────────────────

PERTURB_FUNCS: dict[str, Callable] = {
    **{
        name: func
        for name, func in inspect.getmembers(_quantus_perturb, inspect.isfunction)
        if func.__module__ == _quantus_perturb.__name__ and name.startswith("batch_")
    },
    "baseline_replacement": baseline_replacement,
}
"""
Config ``perturb_func`` name -> contract function, for Quantus metrics, TSHAP and
the native evaluators.

Only functions of the batched contract (:mod:`xai4tsc.utils.perturbation`): Quantus'
``batch_*`` functions and our own. Quantus' other functions take other arguments
and serve only the metric that defaults to them.
"""

_EXTERNAL_PERTURB_FUNCS: dict[str, Callable] = {}
"""``source`` -> function, filled by :func:`load_external_components`."""

# Baseline names Quantus' own functions understand; the others need ours.
_QUANTUS_BASELINES = frozenset({"mean", "black", "white", "uniform"})


def build_perturb_func(spec: str | dict) -> Callable:
    """
    Return the perturbation function a config ``perturb_func`` value names.

    Parameters
    ----------
    spec : str or dict
        A key of :data:`PERTURB_FUNCS`, or ``{"source": "./file.py:function"}``
        for a function loaded from a file by :func:`load_external_components`.

    Returns
    -------
    Callable
        The function.

    Raises
    ------
    ValueError
        If *spec* is a baseline name, an unknown name, a mapping other than
        ``{source: ...}``, or a source that was not loaded because
        ``general.allow_external_code`` is false.
    """
    if isinstance(spec, dict):
        if set(spec) != {"source"}:
            raise ValueError(
                "perturb_func must be a name or {source: ./file.py:function}, "
                f"got {spec!r}."
            )
        func = _EXTERNAL_PERTURB_FUNCS.get(spec["source"])
        if func is None:
            raise ValueError(
                f"perturb_func source {spec['source']!r} was not loaded; loading a "
                "function from a file needs general.allow_external_code: true."
            )
        return func
    if isinstance(spec, str) and spec in BASELINES:
        hint = (
            ""
            if spec in _QUANTUS_BASELINES
            else " together with perturb_func: baseline_replacement"
        )
        raise ValueError(
            f"perturb_func {spec!r} is a baseline, not a perturbation function. "
            f"Set perturb_baseline: {spec}{hint}."
        )
    if not isinstance(spec, str) or spec not in PERTURB_FUNCS:
        raise ValueError(
            f"Unknown perturb_func {spec!r}. Available: {sorted(PERTURB_FUNCS)}, "
            "or {source: ./file.py:function}."
        )
    return PERTURB_FUNCS[spec]
