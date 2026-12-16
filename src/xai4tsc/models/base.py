"""``ModelBase`` ABC: training, prediction, evaluation, checkpoint persistence."""

import inspect
import json
import logging
import math
import warnings
from abc import ABCMeta, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F  # noqa: N812 — PyTorch ecosystem convention
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    multilabel_confusion_matrix,
    roc_auc_score,
)
from torch import nn, optim
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset

from .._random import DEFAULT_SEED, resolve_rng
from ..utils.utils import _check_option, _filename_slug

logger = logging.getLogger(__name__)

DataOnDevice = Literal[True, False, "auto"]
"""Values ``train_model`` accepts for ``data_on_device``."""

MonitorMode = Literal["min", "max"]
"""Values ``train_model`` accepts for ``mode``."""


def _target_tensor(labels: np.ndarray) -> torch.Tensor:
    """
    Return *labels* as the tensor their loss expects, decided by their rank.

    The rank is the formulation, which the label encoder already settled (see
    :func:`~xai4tsc.data.base._encoded_targets`): 1-D is one class index per
    sample, 2-D is one column per model output. The dtype follows from it, and
    torch is strict about both - :class:`~torch.nn.CrossEntropyLoss` takes
    ``int64`` indices and rejects ``int32`` and ``float32``, while
    :class:`~torch.nn.BCEWithLogitsLoss` needs float targets and rejects
    ``int64``.

    Parameters
    ----------
    labels : np.ndarray
        Encoded labels, 1-D class indices or a 2-D indicator array.

    Returns
    -------
    torch.Tensor
        ``int64`` for 1-D labels, ``float32`` for 2-D.
    """
    arr = np.asarray(labels)
    dtype = np.float32 if arr.ndim > 1 else np.int64
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=dtype))


def _loader(
    tensors: tuple[torch.Tensor, ...],
    batch_size: int,
    device: torch.device,
    rng: np.random.Generator | None = None,
) -> DataLoader:
    """
    Return a loader of batches of *tensors*, in stored order or shuffled.

    The sampler hands :class:`~torch.utils.data.TensorDataset` a slice, or a
    list of indices when shuffling, rather than one index per sample, so a batch
    is a single index operation and no per-sample collation runs
    (``batch_size=None`` disables it). CPU data bound
    for a CUDA device is pinned batch by batch, so its copy can run without
    blocking; the whole dataset is never pinned. There are no worker processes:
    they need shared memory, which containers often limit to 64 MB. The loader
    has its own generator, so iterating it draws nothing from the global torch
    stream that dropout and weight initialisation use.

    Parameters
    ----------
    tensors : tuple of torch.Tensor
        Tensors of equal length, all on the same device.
    batch_size : int
        Samples per batch; the last batch holds the remainder.
    device : torch.device
        Where the batches are used.
    rng : np.random.Generator, optional
        When given, each pass draws a new sample order from it; ``None`` keeps
        the stored order.

    Returns
    -------
    DataLoader
        Yields one tuple of batch tensors per step, still on the tensors' device.
    """
    n = len(tensors[0])
    if rng is None:
        sampler = [slice(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]
    else:
        # A new permutation each time the loader is iterated, i.e. each epoch.
        order = torch.Generator().manual_seed(int(rng.integers(2**63)))
        sampler = BatchSampler(
            RandomSampler(range(n), generator=order), batch_size, False
        )
    return DataLoader(
        TensorDataset(*tensors),
        sampler=sampler,
        batch_size=None,
        pin_memory=tensors[0].device.type == "cpu" and device.type == "cuda",
        generator=torch.Generator(),
    )


Batches = DataLoader | tuple[np.ndarray, np.ndarray]
"""What ``train_model`` and ``evaluate_model`` take: a loader or ``(data, labels)``."""


def _check_batches(name: str, value: object) -> None:
    """
    Raise unless *value* is a :class:`~torch.utils.data.DataLoader` or a pair.

    Parameters
    ----------
    name : str
        The parameter's name, for the message.
    value : object
        What was passed.

    Raises
    ------
    TypeError
        If *value* is neither a loader nor a ``(data, labels)`` tuple.
    """
    if not isinstance(value, DataLoader) and not (
        isinstance(value, tuple) and len(value) == 2
    ):
        raise TypeError(
            f"{name} must be a DataLoader or a (data, labels) tuple, "
            f"got {type(value).__name__}."
        )


def _tensors(data: np.ndarray, labels: np.ndarray) -> tuple[torch.Tensor, ...]:
    """Return ``(data, labels)`` as CPU tensors: float32 data, targets per rank."""
    return (
        torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)),
        _target_tensor(labels),
    )


def _warn_unused_options(method: Callable, **given: object) -> None:
    """
    Warn about options that only shape tuple input but were set with a loader.

    A value equal to the default cannot be told apart from one left unset, so
    only values that differ from *method*'s defaults are reported.

    Parameters
    ----------
    method : callable
        The method whose signature holds the defaults.
    **given : object
        The options as passed, by name.
    """
    params = inspect.signature(method).parameters
    unused = [name for name, value in given.items() if value != params[name].default]
    if unused:
        warnings.warn(
            f"{', '.join(unused)} only appl{'ies' if len(unused) == 1 else 'y'} to "
            "(data, labels) input and has no effect here: a DataLoader's batches "
            "are used as they come. Set them on the loader instead.",
            UserWarning,
            stacklevel=3,
        )


def _sum_dtype(device: torch.device) -> torch.dtype:
    """Return the dtype to sum losses in: float64, except on MPS, which lacks it."""
    return torch.float32 if device.type == "mps" else torch.float64


def _batch_accuracy_counts(
    outputs: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """
    Return ``(correct, total)`` for one batch, by the rank of *targets*.

    1-D targets are class indices, so this is argmax accuracy. For 2-D targets
    argmax is meaningless, and comparing it against the rows is worse than
    useless: it raises when the batch size differs from the column count and
    silently reports above 100% when they happen to match. Those are scored per
    output instead, which for a multi-label head is ``1 - Hamming loss``.

    Parameters
    ----------
    outputs : torch.Tensor
        Raw logits of shape ``(batch, n_outputs)``.
    targets : torch.Tensor
        The batch's targets, 1-D indices or a 2-D indicator array.

    Returns
    -------
    tuple[torch.Tensor, int]
        Correct predictions, as a tensor on the outputs' device so reading it
        does not wait for the device every batch, and the number compared.
    """
    if targets.ndim > 1:
        preds = (outputs > 0).to(targets.dtype)
        return (preds == targets).sum(), targets.numel()
    preds = torch.max(outputs.data, 1)[1]
    return (preds == targets).sum(), targets.size(0)


def _json_safe(value: object) -> bool:
    """
    Return whether *value* can be stored in a checkpoint config file.

    Parameters
    ----------
    value : object
        A single constructor argument.

    Returns
    -------
    bool
        ``True`` when :mod:`json` can encode it.
    """
    try:
        json.dumps(value)
    except TypeError:
        return False
    return True


OutputActivation = Literal["softmax", "sigmoid"]
"""
The ``output_activation`` values a model accepts, which :func:`predict_probs` applies.

``"softmax"`` is the single-label default: the outputs compete and a row sums to
1. ``"sigmoid"`` is the multi-label one: each output is an independent
probability and a row does not sum to anything in particular.
"""

_OUTPUT_ACTIVATION_HINT = (
    "'softmax' is for one-of-K outputs, 'sigmoid' for independent per-label "
    "outputs trained with BCEWithLogitsLoss."
)


def predict_probs(
    model: nn.Module,
    data: np.ndarray | torch.Tensor,
    batch_size: int | None = None,
) -> np.ndarray:
    """
    Return class probabilities for *data* from any :class:`~torch.nn.Module`.

    Models here emit raw logits from ``forward()`` by contract, so the activation
    is applied on the way out. Which one comes from the model itself -
    ``model.output_activation``, defaulting to ``"softmax"`` when a module does
    not declare one, which keeps the "any ``nn.Module``" contract intact.

    That default is why the attribute belongs on the model's constructor: it is
    persisted in the checkpoint's ``init_params``, so a reloaded multi-label
    model still reports independent per-label probabilities. Were it a training
    argument instead, nothing in the checkpoint would record it and a softmax
    would be applied to sigmoid outputs with no sign that anything was wrong.

    The model's train/eval mode is left untouched and belongs to the caller.

    Parameters
    ----------
    model : torch.nn.Module
        Model to run. Must return logits of shape ``(n_samples, n_outputs)``.
    data : np.ndarray or torch.Tensor
        Input samples, shape ``(n_samples, n_channels, n_timesteps)``.
    batch_size : int, optional
        Samples per forward pass. ``None`` (default) runs all of *data* at once,
        which needs memory for the whole array's activations on the model's
        device; a batch size bounds that, and the probabilities stay on the
        device until the last batch is done.

    Returns
    -------
    np.ndarray
        Probabilities of shape ``(n_samples, n_outputs)``. Rows sum to 1 under
        ``"softmax"``; under ``"sigmoid"`` each column is independent.
    """
    if isinstance(data, np.ndarray):
        # torch cannot wrap negative strides, e.g. a time-reversed view.
        data = np.ascontiguousarray(data, dtype=np.float32)
    tensor = torch.as_tensor(data, dtype=torch.float32)
    param = next(model.parameters(), None)
    device = param.device if param is not None else tensor.device
    activation = _check_option(
        "output_activation",
        getattr(model, "output_activation", "softmax"),
        OutputActivation,
        _OUTPUT_ACTIVATION_HINT,
    )
    batches = (
        [(tensor,)]
        if batch_size is None or len(tensor) == 0
        else _loader((tensor,), batch_size, device)
    )
    probs = []
    with torch.no_grad():
        for (x,) in batches:
            # Only a copy to CUDA may skip waiting; one back to the CPU could be
            # read before it lands.
            logits = model(x.to(device, non_blocking=device.type == "cuda"))
            probs.append(_activate(logits, activation))
    return torch.cat(probs).cpu().numpy()


def _activate(logits: torch.Tensor, activation: OutputActivation) -> torch.Tensor:
    """
    Turn logits into probabilities by the model's ``output_activation``.

    Parameters
    ----------
    logits : torch.Tensor
        Raw model output, shape ``(n_samples, n_outputs)``.
    activation : {"softmax", "sigmoid"}
        The model's output activation.

    Returns
    -------
    torch.Tensor
        Probabilities of the same shape.
    """
    return torch.sigmoid(logits) if activation == "sigmoid" else F.softmax(logits, 1)


def _rates(tp: int, tn: int, fp: int, fn: int) -> dict[str, float]:
    """
    Derive the usual rates from one set of confusion counts.

    The rates are fractions in ``[0, 1]`` (``mcc`` in ``[-1, 1]``); one whose
    denominator is zero - a class with no true samples, or none predicted - is
    ``nan`` rather than an error, so a degenerate class does not abort the
    evaluation.

    ``accuracy`` is the one-vs-rest accuracy of this class alone, which is the
    only reading available per class: a class is either right or wrong for every
    sample, including the ones that belong to another class. For a binary
    problem class 1's is the overall accuracy, and for a multi-label output it is
    that output's own, which a subset accuracy hides.

    Parameters
    ----------
    tp, tn, fp, fn : int
        True positives, true negatives, false positives and false negatives.

    Returns
    -------
    dict
        ``accuracy``, ``sensitivity``, ``specificity``, ``ppv``, ``npv``, ``f1``
        and ``mcc``.
    """
    nan = float("nan")
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else nan
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else nan
    # The geometric form of Matthews' correlation coefficient, which stays
    # computable from the rates alone (no large intermediate products).
    mcc = math.sqrt(sensitivity * specificity * ppv * npv) - math.sqrt(
        (1 - sensitivity) * (1 - specificity) * (1 - npv) * (1 - ppv)
    )
    return {
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "mcc": mcc,
    }


def _macro(rates: list[dict[str, float]], key: str) -> float:
    """
    Average one rate over the classes that define it.

    Parameters
    ----------
    rates : list of dict
        Per-class rates as returned by :func:`_rates`.
    key : str
        The rate to average.

    Returns
    -------
    float
        The unweighted mean over the classes where the rate is defined, or
        ``nan`` when it is defined for none - a class with no samples and no
        predictions must not drag the average to ``nan`` on its own.
    """
    values = [r[key] for r in rates if not math.isnan(r[key])]
    return sum(values) / len(values) if values else float("nan")


def _display_names(names: Sequence[str] | None, n_classes: int) -> list[str]:
    """
    Resolve the display name of every class, falling back to the class index.

    Parameters
    ----------
    names : sequence of str or None
        One name per class index, e.g. from
        :func:`~xai4tsc.data.base.class_names`. ``None`` names classes by index.
    n_classes : int
        How many classes the model distinguishes.

    Returns
    -------
    list of str
        Exactly *n_classes* names. A list of the wrong length is a sign the
        names came from a different dataset, so it is reported and ignored
        rather than silently mislabelling the results.
    """
    if names is None:
        return [str(k) for k in range(n_classes)]
    resolved = [str(name) for name in names]
    if len(resolved) != n_classes:
        logger.warning(
            "Ignoring %d class names for a %d-class model; naming classes by "
            "index instead.",
            len(resolved),
            n_classes,
        )
        return [str(k) for k in range(n_classes)]
    return resolved


def _check_output_activation(
    cls: type,
    model: "ModelBase",
    signature: inspect.Signature,
    bound: inspect.BoundArguments,
) -> None:
    """
    Check that a model's constructor declares ``output_activation`` and passes it on.

    Parameters
    ----------
    cls : type
        The model class, named in the message.
    model : ModelBase
        The constructed model.
    signature : inspect.Signature
        Signature of the outermost constructor.
    bound : inspect.BoundArguments
        The constructor arguments, defaults applied.

    Raises
    ------
    TypeError
        If the constructor has neither an ``output_activation`` parameter nor
        ``**kwargs``, or the built model's ``output_activation`` differs from the
        value it was given.
    """
    var_keyword = next(
        (
            name
            for name, param in signature.parameters.items()
            if param.kind is inspect.Parameter.VAR_KEYWORD
        ),
        None,
    )
    if "output_activation" in signature.parameters:
        expected = bound.arguments["output_activation"]
    elif var_keyword is not None:
        expected = bound.arguments[var_keyword].get("output_activation")
    else:
        raise TypeError(
            f"{cls.__name__}.__init__ takes no output_activation parameter, so "
            'the model is stuck on "softmax" and its checkpoints cannot record '
            'the value. Add output_activation="softmax" '
            "and pass it on with super().__init__(output_activation=...)."
        )
    if expected is not None and model.output_activation != expected:
        raise TypeError(
            f"{cls.__name__} was given output_activation={expected!r} but built "
            f"with {model.output_activation!r}. Pass it on with "
            "super().__init__(output_activation=output_activation)."
        )


class _RecordsInitParams(ABCMeta):
    """
    Metaclass of :class:`ModelBase`: record the constructor arguments of every model.

    Recording happens in ``__call__``, after the outermost ``__init__`` returns, so
    a subclass of a built-in records its own arguments rather than its parent's,
    and no subclass has to call anything.  ``deepcopy`` and pickle build objects
    without ``__call__`` and copy the record along with the other attributes.
    """

    def __call__(cls, *args: object, **kwargs: object) -> "ModelBase":
        """
        Build the model, then store its bound constructor arguments.

        Parameters
        ----------
        *args : object
            Positional constructor arguments.
        **kwargs : object
            Keyword constructor arguments.

        Returns
        -------
        ModelBase
            The constructed model, with ``_init_params`` set.

        Raises
        ------
        TypeError
            If the constructor takes neither ``output_activation`` nor
            ``**kwargs``, or does not pass the value on to
            :class:`ModelBase`: the model would keep ``"softmax"`` whatever its
            caller asked for, and its checkpoints could not record the value.
        """
        model = super().__call__(*args, **kwargs)
        signature = inspect.signature(model.__init__)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        _check_output_activation(cls, model, signature, bound)
        params = {}
        for name, value in bound.arguments.items():
            kind = signature.parameters[name].kind
            if kind is inspect.Parameter.VAR_KEYWORD:
                params.update(value)
            elif kind is inspect.Parameter.VAR_POSITIONAL:
                if value:
                    warnings.warn(
                        f"{cls.__name__} was given extra positional arguments "
                        f"(*{name}), which cannot be rebuilt by keyword, so its "
                        "checkpoints will not record how to rebuild the model. "
                        "Load them by passing an instance to load_model.",
                        UserWarning,
                        stacklevel=2,
                    )
                    return model
            else:
                params[name] = value
        model._init_params = params
        return model


class ModelBase(nn.Module, metaclass=_RecordsInitParams):
    """
    Base class for all time series classification models.

    Subclass this to add a custom model to xai4tsc, and pass an instance
    wherever a model is taken.

    Subclasses must implement :meth:`forward`.  All training, prediction,
    evaluation, and persistence logic is provided here and inherited.

    :attr:`name` defaults to the subclass name, so a model constructed directly
    still names its own files.  :attr:`device` and :attr:`save_path` describe
    the machine and the run rather than the model, so they are not constructor
    arguments; set them with :meth:`configure`, which
    :func:`~xai4tsc.models.models.load_model` calls on the caller's behalf.
    Until then :attr:`save_path` is ``None`` and the methods that write refuse
    to guess a destination.

    The constructor arguments a model is built with, defaults included, are
    recorded automatically, which is what lets a checkpoint describe how to
    rebuild the model.  Keep them JSON-encodable (numbers, strings, lists); a
    constructor taking ``*args`` can be trained and saved, but its checkpoints
    can only be reloaded into an instance.

    Recording is done by the metaclass of ``ModelBase``, which every subclass
    inherits.  A subclass that also inherits from a class with an unrelated
    metaclass of its own fails with ``TypeError: metaclass conflict``; define a
    metaclass deriving from both and pass it explicitly::

        class Meta(type(ModelBase), type(OtherBase)):
            pass

        class MyModel(ModelBase, OtherBase, metaclass=Meta): ...

    Example::

        class MyCNN(ModelBase):
            def __init__(
                self,
                in_channels: int,
                num_classes: int,
                output_activation: OutputActivation = "softmax",
            ):
                super().__init__(output_activation=output_activation)
                self.conv = nn.Conv1d(in_channels, 32, kernel_size=3, padding=1)
                self.fc = nn.Linear(32, num_classes)

            def forward(self, x):
                return self.fc(self.conv(x).mean(-1))
    """

    name: str
    """Identifier used in file names and logs.  Defaults to the class name."""
    output_activation: OutputActivation
    """``"softmax"`` or ``"sigmoid"``, applied by :func:`predict_probs`."""
    device: torch.device | None = None
    """Compute device the model lives on."""
    save_path: Path | None = None
    """Directory for checkpoints and diagnostic plots.  Always absolute: it is
    resolved when set, so it does not move with the working directory."""
    model_path: Path | None = None
    """Path to the best saved checkpoint (set after training)."""
    best_epoch: int | None = None
    """Total epochs of training the best checkpoint represents (``None`` if unknown)."""
    _init_params: dict | None = None
    """Constructor arguments recorded at construction, for checkpoint reloading."""
    _loaded_from: Path | None = None
    """Checkpoint this model's weights were loaded from, if any."""

    def __init__(self, output_activation: OutputActivation = "softmax") -> None:
        """
        Set the name and check the output activation.

        Parameters
        ----------
        output_activation : OutputActivation
            How :func:`predict_probs` turns this model's logits into
            probabilities.
        """
        super().__init__()
        self.name = type(self).__name__
        self.output_activation = _check_option(
            "output_activation",
            output_activation,
            OutputActivation,
            _OUTPUT_ACTIVATION_HINT,
        )

    def configure(
        self,
        device: str | torch.device | None = None,
        save_path: Path | str | None = None,
        name: str | None = None,
    ) -> "ModelBase":
        """
        Set where this model runs and where it writes, and return it.

        These are properties of the machine and the run, not of the
        architecture, which is why they are set here rather than passed to the
        constructor.  :func:`~xai4tsc.models.models.load_model` calls this after
        building a model; call it yourself when constructing one directly::

            model = FCN(in_channels=1, num_classes=2).configure(
                device="cpu", save_path="results/run_1"
            )

        Parameters
        ----------
        device : str or torch.device, optional
            Compute device.  The model is moved onto it.
        save_path : Path or str, optional
            Directory for checkpoints and diagnostic plots.  Resolved to an
            absolute path.
        name : str, optional
            Identifier used in file names and logs.  Overrides the default
            class name, which is how one class registered under two keys writes
            distinguishable files.

        Returns
        -------
        ModelBase
            ``self``, so the call can be chained onto the constructor.

        Notes
        -----
        An omitted argument leaves the current value alone, so a later call
        that sets only one attribute does not clear the others.
        """
        if name is not None:
            self.name = name
        if device is not None:
            self.device = torch.device(device) if isinstance(device, str) else device
            self.to(self.device)
        if save_path is not None:
            self.save_path = Path(save_path).resolve()
        return self

    def _resolve_save_path(self, save_path: Path | str | None) -> Path:
        """
        Resolve the supplied path, if none return self.save_path resolved.

        The result is run through :meth:`pathlib.Path.resolve`, so a relative
        destination does not move with the working directory and every path this
        class logs is absolute and pasteable.

        Parameters
        ----------
        save_path : str or Path or None
            The destination passed to this call, if any.  Falls back to
            :attr:`save_path`.

        Returns
        -------
        Path
            The absolute directory. :attr:`save_path` is left alone.

        Raises
        ------
        ValueError
            If neither *save_path* nor :attr:`save_path` is set.  Defaulting to
            the working directory instead would scatter checkpoints and plots
            wherever the caller happened to be.
        """
        if save_path is None and self.save_path is None:
            raise ValueError(
                "No save_path set, so there is nowhere to write: pass "
                "save_path=... to this call, or set one with "
                "load_model(..., save_path=...) or configure(save_path=...)."
            )
        return Path(save_path if save_path is not None else self.save_path).resolve()

    # ── Abstract ────────────────────────────────────────────────────────────

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(B, C, T)``. During training it can be a view
            of the training data, so it must not be modified in place.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(B, num_classes)``.
        """

    # ── Inference ───────────────────────────────────────────────────────────

    def predict(
        self,
        data: np.ndarray,
        labels: np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> tuple:
        """
        Run inference on a numpy array.

        Parameters
        ----------
        data : np.ndarray
            Shape ``(n_samples, n_channels, n_timesteps)``.
        labels : np.ndarray, optional
            Ground-truth class indices for accuracy logging. 2-D (multi-hot)
            labels are not logged: one argmax per sample has no accuracy
            against several true classes.
        batch_size : int, optional
            Samples per forward pass, see
            :func:`~xai4tsc.models.base.predict_probs`. ``None`` runs all of
            *data* at once.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(out_classes, out_probs)`` — both numpy arrays.
        """
        self.eval()
        # Models emit raw logits; predict_probs softmaxes them so the returned array
        # is a true probability distribution (argmax is unchanged by softmax).
        out_probs = predict_probs(self, data, batch_size)
        out_classes = np.argmax(out_probs, axis=1)
        if labels is not None and np.ndim(labels) == 1:
            accuracy = sum(out_classes == labels) / len(labels)
            logger.info("Prediction accuracy: %s", accuracy)
        return out_classes, out_probs

    # ── Training ─────────────────────────────────────────────────────────────

    def train_model(
        self,
        train: Batches,
        val: Batches | None = None,
        epochs: int = 20,
        batch_size: int = 8,
        learn_rate: float = 1e-3,
        patience: int = 3,
        min_delta: float = 5e-3,
        save_best: bool = True,
        loss_func: nn.Module | None = None,
        optimizer: Callable[..., Optimizer] | Optimizer | None = None,
        save_path: Path | str | None = None,
        start_epoch: int | None = None,
        data_on_device: DataOnDevice = "auto",
        device_memory_fraction: float = 0.5,
        shuffle: bool = True,
        prng: np.random.Generator | None = None,
        monitor: Callable[[np.ndarray, np.ndarray], float] | None = None,
        mode: MonitorMode = "min",
        scheduler: Callable[[Optimizer], LRScheduler] | None = None,
    ) -> "ModelBase":
        """
        Run the full training loop with early stopping.

        Early stopping and best-checkpoint selection monitor **validation** loss
        when *val* is supplied, and fall back to **training** loss otherwise.
        Monitoring validation loss is the correct way to avoid selecting an
        overfit model. A *monitor* replaces the validation loss with a score
        computed from the validation predictions.

        Parameters
        ----------
        train : DataLoader or tuple of np.ndarray
            The training data, as ``(data, labels)`` - data of shape
            ``(n_samples, n_channels, n_timesteps)``, labels as 1-D class indices
            or a 2-D multi-hot array - or as a
            :class:`~torch.utils.data.DataLoader` yielding ``(x, y)`` batches.
            A tuple is batched by *batch_size*, in the order *shuffle* sets, and
            placed by *data_on_device*. A loader is used as it is, so its own
            batch size, sampler, workers and pinning apply; its targets must
            already have the loss's dtype (``int64`` class indices, ``float32``
            multi-hot), and a shuffling loader without its own ``generator``
            draws from the global torch stream.
        val : DataLoader or tuple of np.ndarray, optional
            Validation data, in either form. When given, validation loss drives
            early stopping and checkpointing; when omitted, both monitor
            **training** loss instead.
        epochs : int
            Number of epochs to run in this call, 20 by default.  A run resuming
            from a checkpoint continues its epoch count.
        batch_size : int
            Samples per batch of tuple input, 8 by default.
        learn_rate : float
            Optimizer learning rate, ``1e-3`` by default.
        patience : int
            Epochs without improvement before early stopping, 3 by default.
        min_delta : float
            How far the monitored value has to move past its best value, in the
            direction *mode* sets, to count as an improvement, ``5e-3`` by
            default. An absolute difference on the monitored value's own scale,
            not a fraction of it; the sign is ignored, so ``-5e-3`` means the
            same.
        save_best : bool
            Whether to write a checkpoint whenever the monitored value improves,
            ``True`` by default.
        loss_func : torch.nn.Module, optional
            The loss, as an object: any module whose call is
            ``(logits, targets) -> scalar tensor``, with its own arguments
            already applied (``nn.CrossEntropyLoss(weight=w)``,
            ``nn.BCEWithLogitsLoss(pos_weight=w)``, or a custom module). It is
            moved to this model's device, so a weight built on the CPU travels
            with it. ``None`` (default) uses
            :class:`~torch.nn.CrossEntropyLoss`. Losses needing more than the
            final logits - contrastive, triplet, distillation - are out of scope:
            the contract is the two-argument call above.
        optimizer : callable or torch.optim.Optimizer, optional
            The optimizer, in one of three forms. A **class**
            (``torch.optim.AdamW``) or any **callable** returning an optimizer (a
            :func:`functools.partial` carrying constructor arguments) is called
            as ``optimizer(self.parameters(), lr=learn_rate)``. An **instance**
            built over specific parameter groups is used as given, and
            *learn_rate* then does not apply, which is reported rather than
            silently ignored. ``None`` (default) uses
            :class:`~torch.optim.Adam`.
        save_path : str or Path, optional
            Directory for the best checkpoint and training plots.  Takes priority
            over the destination given to
            :func:`~xai4tsc.models.models.load_model`, and falls back to it.
            Raises if neither is set.
        start_epoch : int, optional
            Epochs of training the weights have already had, used to continue
            epoch numbering when resuming from a checkpoint.  Defaults to
            :attr:`best_epoch` (set by
            :func:`~xai4tsc.models.models.load_model`) and otherwise to ``0``.
            ``epochs`` is always the number of epochs to run **in this call**.
        data_on_device : bool or "auto"
            Whether tuple training and validation data are copied to the model's
            device once, before the first epoch, instead of batch by batch.
            ``"auto"`` (default) does so only on a CUDA or MPS device, and only
            when the data takes less than *device_memory_fraction* of its free
            memory (on MPS: the memory Metal recommends for the GPU, less what it
            already holds);
            otherwise the data stays on the CPU, which always works. ``True``
            copies it to any device, and fails with torch's out-of-memory error
            if it does not fit; ``False`` keeps it on the CPU.
        device_memory_fraction : float
            Share of the free CUDA or MPS memory, in ``(0, 1]``, that
            ``data_on_device="auto"`` may fill with data, ``0.5`` by default.
            The model's activations and the optimizer state need room as well,
            so lower it when training runs out of memory after the copy.
        shuffle : bool
            Whether tuple training data is drawn in a new random order each
            epoch, ``True`` by default; ``False`` keeps the stored order.
            Validation data is never shuffled.
        prng : np.random.Generator, optional
            Where the orders are drawn from; ``None`` seeds one with
            :data:`~xai4tsc.DEFAULT_SEED`, so two calls train on the same
            orders. Nothing is drawn from the global torch stream.
        monitor : callable, optional
            Called as ``monitor(y_true, y_score)`` once per epoch and returning
            a float that replaces the validation loss for early stopping and
            best-checkpoint choice. *y_true* are the validation labels as
            given (class indices or multi-hot rows), *y_score* the validation
            probabilities of shape ``(n_samples, n_outputs)``, through the
            model's ``output_activation``, from the same pass that computes the
            validation loss. A scikit-learn score metric fits as it is for
            multi-hot labels; for class indices adapt it, e.g.
            ``partial(roc_auc_score, multi_class="ovr")``, or
            ``lambda y, p: roc_auc_score(y, p[:, 1])`` for two classes, and
            take the argmax for a label metric such as F1. To score other data,
            ignore the arguments and close over this model. The value is logged
            with each epoch; the training-curve plot stays the loss. Without
            *val* there is nothing to score: training falls back to the
            training loss, minimised whatever *mode* says, with a warning.
            ``None`` (default) monitors the loss.
        mode : {"min", "max"}
            Whether a lower (``"min"``, default) or a higher (``"max"``)
            monitored value is better. The loss is always minimised, so
            ``"max"`` needs a *monitor*.
        scheduler : callable, optional
            A learning-rate scheduler factory, called as
            ``scheduler(optimizer)`` right after the optimizer is built: a
            scheduler class taking only the optimizer, or a
            :func:`functools.partial` of one
            (``partial(StepLR, step_size=5)``). It is stepped once per epoch;
            :class:`~torch.optim.lr_scheduler.ReduceLROnPlateau` is stepped with
            the monitored value and must be built with the direction that is
            monitored: *mode*, or ``"min"`` when the loss stands in for a
            monitor. A
            checkpoint holds only the weights, so a run resumed from one starts
            its schedule again. ``None`` (default) keeps the learning rate
            fixed.

        *batch_size*, *data_on_device*, *device_memory_fraction*, *shuffle* and
        *prng* shape tuple input only; when every input is a loader, one set
        away from its default warns that it has no effect.

        Returns
        -------
        ModelBase
            ``self`` after training (best checkpoint restored).

        Raises
        ------
        ValueError
            If *mode* is not ``"min"`` or ``"max"``, is ``"max"`` without a
            *monitor*, or a ``ReduceLROnPlateau`` scheduler's mode disagrees
            with the monitored direction; or if there are no training samples.

        Notes
        -----
        The reported epoch loss is the mean loss per sample, each batch's loss
        weighted by its size, and it is read from the device once per epoch.
        """
        _check_option("mode", mode, MonitorMode)
        if mode == "max" and monitor is None:
            raise ValueError(
                'mode="max" needs a monitor: the loss is always minimised, so it '
                "would keep the worst epoch."
            )
        _check_batches("train", train)
        if val is not None:
            _check_batches("val", val)
        if monitor is not None and val is None:
            logger.warning(
                "A monitor was given but there is no validation data to score: "
                "early stopping and the best checkpoint use the training loss "
                "instead, minimised whatever mode=%r says, and min_delta applies "
                "to the loss.",
                mode,
            )
            monitor, mode = None, "min"
        monitored = (
            "training loss"
            if val is None
            else "validation loss"
            if monitor is None
            else "monitor"
        )
        if not any(isinstance(b, tuple) for b in (train, val)):
            _warn_unused_options(
                ModelBase.train_model,
                batch_size=batch_size,
                data_on_device=data_on_device,
                device_memory_fraction=device_memory_fraction,
                shuffle=shuffle,
                prng=prng,
            )
        self.save_path = self._resolve_save_path(save_path)
        self.save_path.mkdir(parents=True, exist_ok=True)

        start_epoch = start_epoch if start_epoch is not None else (self.best_epoch or 0)
        final_epoch = start_epoch + epochs

        loss_function = (nn.CrossEntropyLoss() if loss_func is None else loss_func).to(
            self.device
        )
        optimizer_instance = self._resolve_optimizer(optimizer, learn_rate)
        scheduler_instance = scheduler and scheduler(optimizer_instance)
        if isinstance(scheduler_instance, ReduceLROnPlateau) and (
            scheduler_instance.mode != mode
        ):
            direction = "minimises" if mode == "min" else "maximises"
            raise ValueError(
                f"The ReduceLROnPlateau scheduler has mode={scheduler_instance.mode!r} "
                f"but training {direction} the {monitored}, so it would cut the "
                "learning rate while the monitored value improves. Build it with "
                f"mode={mode!r}."
            )

        val_data = self._validation_data(val, epochs)
        device = torch.device(self.device or "cpu")
        train_data, val_data = self._place_data(
            train if isinstance(train, DataLoader) else _tensors(*train),
            val_data,
            device,
            data_on_device,
            device_memory_fraction,
        )
        # Built once, before the first epoch, so mismatched lengths fail here.
        order = resolve_rng(DEFAULT_SEED, prng) if shuffle else None
        train_loader, val_loader = (
            b
            if b is None or isinstance(b, DataLoader)
            else _loader(b, batch_size, device, rng)
            for b, rng in ((train_data, order), (val_data, None))
        )

        acc_name = "acc"
        # Infinite, so the first epoch counts whatever scale the monitor has.
        sign = 1.0 if mode == "min" else -1.0
        best_value = sign * math.inf
        best_path = None
        cur_patience = 0
        warned_nan = False
        epoch_losses = []
        epoch_accs = []
        epoch = start_epoch - 1

        for offset in range(epochs):
            epoch = start_epoch + offset  # 0-based global epoch index
            self.train()
            # Summed on the device and read once per epoch: an .item() per batch
            # would make the CPU wait for the device every step.
            loss_sum = torch.zeros((), dtype=_sum_dtype(device), device=device)
            correct = torch.zeros((), dtype=torch.int64, device=device)
            total = 0
            n_samples = 0

            for x_batch, y_batch in train_loader:
                # A loader may bring float64, which numpy makes by default.
                x_batch = x_batch.to(
                    device, torch.float32, non_blocking=device.type == "cuda"
                )
                y_batch = y_batch.to(device, non_blocking=device.type == "cuda")
                if offset == 0 and n_samples == 0:
                    self._check_loss(loss_function, x_batch, y_batch)
                    acc_name = "bit_acc" if y_batch.ndim > 1 else "acc"
                optimizer_instance.zero_grad()
                outputs = self(x_batch)
                loss = loss_function(outputs, y_batch)
                loss.backward()
                optimizer_instance.step()

                loss_sum += loss.detach() * len(x_batch)
                batch_correct, batch_total = _batch_accuracy_counts(outputs, y_batch)
                correct += batch_correct
                total += batch_total
                n_samples += len(x_batch)

            if n_samples == 0:
                raise ValueError("train_model got no training samples.")
            epoch_loss = loss_sum.item() / n_samples
            epoch_acc = correct.item() / total
            epoch_losses.append(epoch_loss)
            epoch_accs.append(epoch_acc)

            # Monitor validation loss when available, else training loss.
            val_loss, y_true, y_score = self._validation_loss(
                val_loader, loss_function, device, collect=monitor is not None
            )
            value = val_loss if val_loss is not None else epoch_loss
            message = f"Epoch {epoch + 1:2d}/{final_epoch}  loss: {epoch_loss:.4f}  "
            message += f"{acc_name}: {epoch_acc:.4f}"
            if val_loss is not None:
                message += f"  val_loss: {val_loss:.4f}"
            if monitor is not None:
                value = float(monitor(y_true, y_score))
                message += f"  monitor: {value:.4f}"
                if math.isnan(value) and not warned_nan:
                    warned_nan = True
                    logger.warning(
                        "The monitor returned NaN, which never counts as an "
                        "improvement; an epoch it scores so is not kept."
                    )
            if scheduler_instance is not None:
                message += f"  lr: {optimizer_instance.param_groups[0]['lr']:.4g}"
                if isinstance(scheduler_instance, ReduceLROnPlateau):
                    scheduler_instance.step(value)
                else:
                    scheduler_instance.step()
            logger.info(message)

            # abs(): a negative value would count a worse value as an improvement.
            if sign * value < sign * best_value - abs(min_delta):
                cur_patience = 0
                # Tracked whatever save_best says: patience counts from it.
                best_value = value
                if save_best:
                    if best_path is not None:
                        best_path.unlink()
                        # The superseded checkpoint's config goes with it,
                        # otherwise stale configs accumulate in the directory.
                        self.config_path_for(best_path).unlink(missing_ok=True)
                    best_path = self.save_path / f"{self.name}_epoch_{epoch + 1}.pt"
                    self.best_epoch = epoch + 1
                    self.save_model(best_path)
            else:
                cur_patience += 1
                if cur_patience == patience:
                    logger.info(
                        "Early stopping at epoch %d on %s (patience=%d, "
                        "min_delta=%.4g)",
                        epoch + 1,
                        monitored,
                        patience,
                        min_delta,
                    )
                    break

        self._plot_training_curve(self.save_path, epoch_losses, epoch_accs, start_epoch)

        if best_path is None:
            # No epoch improved on the initial loss, so nothing was checkpointed
            # along the way; persist the final weights under the last epoch run.
            self.best_epoch = epoch + 1
            best_path = self.save_path / f"{self.name}_epoch_{self.best_epoch}.pt"
            self.save_model(best_path)
        else:
            # Restore best checkpoint in-place
            self.load_state_dict(
                torch.load(best_path, weights_only=True, map_location=self.device)
            )
            self.eval()

        self.model_path = best_path
        return self

    _INDEX_TARGET_LOSSES = (nn.CrossEntropyLoss, nn.NLLLoss)
    """Losses that read the target as class indices rather than per-output rows."""

    def _resolve_optimizer(
        self,
        optimizer: Callable[..., Optimizer] | Optimizer | None,
        learn_rate: float,
    ) -> Optimizer:
        """
        Return the optimizer to train with, from whichever form was supplied.

        An optimizer cannot be built before the model exists, so unlike the loss
        it is accepted as a class or factory and constructed here over
        ``self.parameters()``. An already-built instance is honoured as well, for
        a caller who set up parameter groups.

        Parameters
        ----------
        optimizer : callable or Optimizer or None
            A class, a factory, an instance, or ``None`` for
            :class:`~torch.optim.Adam`.
        learn_rate : float
            Learning rate, applied only when this method does the constructing.

        Returns
        -------
        Optimizer
            The optimizer to step.
        """
        if optimizer is None:
            return optim.Adam(self.parameters(), lr=learn_rate)
        if isinstance(optimizer, Optimizer):
            found = sorted({group["lr"] for group in optimizer.param_groups})
            logger.warning(
                "Using the %s instance that was passed in, so learn_rate=%g does "
                "not apply; its parameter groups carry lr=%s.",
                type(optimizer).__name__,
                learn_rate,
                found,
            )
            return optimizer
        return optimizer(self.parameters(), lr=learn_rate)

    def _check_loss(
        self, loss_function: nn.Module, data: torch.Tensor, targets: torch.Tensor
    ) -> None:
        """
        Check the loss against one real batch before the first epoch runs.

        Two layers, because torch will not do this for us. The specific one:
        :class:`~torch.nn.CrossEntropyLoss` **accepts** a 2-D float target
        without complaint, reading each row as soft class probabilities over a
        competitive softmax - so two co-occurring labels can each reach at most
        0.5, the curve looks healthy and the objective is wrong. The universal one:
        everything else: a shape mismatch, a dtype mismatch, a ``weight`` of the
        wrong length - surfaces as a startup error naming both sides instead of a
        traceback from inside the epoch loop.

        What neither layer catches: a custom loss that silently misreads its
        targets. The contract is ``(logits, targets) -> scalar tensor``.

        The check runs in eval mode under :func:`torch.no_grad` on the first
        batch of the first epoch, so the loader is not iterated an extra time:
        a loader that seeds itself from the global torch generator would
        otherwise shift every later draw. It moves no batch-norm statistics and
        draws no randomness, so a trained model is bit-identical with and
        without it.

        Parameters
        ----------
        loss_function : torch.nn.Module
            The loss about to be used, already on this model's device.
        data : torch.Tensor
            One batch of inputs.
        targets : torch.Tensor
            That batch's targets.

        Raises
        ------
        ValueError
            If the loss cannot score this model's output, reads the targets as
            something other than what they are, or ``output_activation`` does not
            fit them (multi-hot rows need ``"sigmoid"``, class indices
            ``"softmax"``).
        """
        if len(data) == 0:
            return
        x_batch, y_batch = data, targets
        if y_batch.ndim > 1 and isinstance(loss_function, self._INDEX_TARGET_LOSSES):
            raise ValueError(
                f"{type(loss_function).__name__} reads the target as class "
                f"indices, but the targets are {tuple(y_batch.shape)} - one column "
                "per model output. It would not raise: it reads each row as soft "
                "class probabilities over a competitive softmax and optimises a "
                "different objective. Use nn.BCEWithLogitsLoss (loss_func: "
                '"bcewithlogits") for per-output targets, or encode the labels to '
                "class indices."
            )
        wanted = "sigmoid" if y_batch.ndim > 1 else "softmax"
        if self.output_activation != wanted:
            kind = "multi-hot rows" if y_batch.ndim > 1 else "class indices"
            raise ValueError(
                f"The targets are {kind} {tuple(y_batch.shape)}, but "
                f"{type(self).__name__} has output_activation="
                f"{self.output_activation!r}, so its probabilities and Quantus "
                f"scores would be wrong. Build it with output_activation={wanted!r}."
            )
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                outputs = self(x_batch.to(self.device))
                try:
                    loss_function(outputs, y_batch.to(self.device))
                except Exception as exc:
                    raise ValueError(
                        f"{type(loss_function).__name__} cannot score this model's "
                        f"output: logits {tuple(outputs.shape)} {outputs.dtype} "
                        f"against targets {tuple(y_batch.shape)} {y_batch.dtype} "
                        f"({exc}). Check the loss against the label encoding and "
                        "the model's output width."
                    ) from exc
        finally:
            self.train(was_training)

    def _validation_data(
        self, val: Batches | None, epochs: int
    ) -> DataLoader | tuple[torch.Tensor, torch.Tensor] | None:
        """
        Build the validation tensors, or report why there will not be any.

        Early stopping and best-checkpoint selection monitor whatever this
        returns a loss for, so a validation set that goes missing here silently
        changes which checkpoint is kept. Half of a pair, or an empty one, is a
        mistake with nothing sensible to fall back to and raises; supplying
        none is a documented choice and is logged, so the fallback leaves a
        trace in the log rather than only an absence.

        Parameters
        ----------
        val : DataLoader or tuple of np.ndarray or None
            Validation data, if any.
        epochs : int
            Epochs this call will run, named in the no-validation message.

        Returns
        -------
        DataLoader or tuple of torch.Tensor or None
            The loader as given, ``(data, targets)`` on the CPU, or ``None``
            when no validation data was supplied.

        Raises
        ------
        ValueError
            If half of the pair is ``None``, or either half is empty.
        """
        if val is None:
            logger.info(
                "No validation data: early stopping and best-checkpoint "
                "selection monitor TRAINING loss over %d epoch(s). Pass "
                "val to select on validation loss instead.",
                epochs,
            )
            return None
        if isinstance(val, DataLoader):
            return val
        data_val, labels_val = val
        if data_val is None or labels_val is None:
            raise ValueError(
                "train_model got val with a None half. Validation needs data and "
                "labels; with only one, early stopping would silently fall back "
                "to training loss. Pass both, or val=None."
            )
        if len(data_val) == 0 or len(labels_val) == 0:
            raise ValueError(
                f"train_model got an empty validation set "
                f"(data: {len(data_val)}, labels: {len(labels_val)}). "
                "There is nothing to validate on; pass val=None to monitor "
                "training loss deliberately."
            )
        return _tensors(data_val, labels_val)

    def _place_data(
        self,
        train_data: DataLoader | tuple[torch.Tensor, torch.Tensor],
        val_data: DataLoader | tuple[torch.Tensor, torch.Tensor] | None,
        device: torch.device,
        data_on_device: DataOnDevice,
        device_memory_fraction: float,
    ) -> tuple[tuple, tuple | None]:
        """
        Copy the training and validation data to *device* when asked or when it fits.

        Only tensor pairs are placed; a loader is returned as it is.

        Parameters
        ----------
        train_data : DataLoader or tuple of torch.Tensor
            Training ``(data, targets)`` on the CPU, or a loader.
        val_data : DataLoader or tuple of torch.Tensor or None
            Validation ``(data, targets)`` on the CPU, a loader, or ``None``.
        device : torch.device
            The model's device.
        data_on_device : bool or "auto"
            See :meth:`train_model`.
        device_memory_fraction : float
            See :meth:`train_model`.

        Returns
        -------
        tuple
            *train_data* and *val_data*, each on *device* or left on the CPU.

        Raises
        ------
        ValueError
            If *data_on_device* or *device_memory_fraction* is out of range.
        """
        _check_option("data_on_device", data_on_device, DataOnDevice)
        if not 0 < device_memory_fraction <= 1:
            raise ValueError(
                "device_memory_fraction must be in (0, 1], "
                f"got {device_memory_fraction!r}."
            )
        groups = [g for g in (train_data, val_data) if isinstance(g, tuple)]
        if not groups:
            return train_data, val_data
        nbytes = sum(t.nbytes for group in groups for t in group)
        if data_on_device != "auto":
            on_device = bool(data_on_device)
        elif device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            on_device = nbytes < device_memory_fraction * free
        elif device.type == "mps":
            # MPS shares RAM with the CPU, so the copy adds to the CPU's: measure
            # against the share of RAM Metal recommends for the GPU, minus its use.
            free = (
                torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
            )
            on_device = nbytes < device_memory_fraction * free
        else:
            on_device = False
        logger.info(
            "Training data (%.1f MB) %s (data_on_device=%r).",
            nbytes / 1e6,
            f"on {device}" if on_device else "kept on the CPU",
            data_on_device,
        )
        if not on_device:
            return train_data, val_data
        return tuple(
            tuple(t.to(device) for t in g) if isinstance(g, tuple) else g
            for g in (train_data, val_data)
        )

    def _validation_loss(
        self,
        loader: DataLoader | None,
        loss_func: nn.Module,
        device: torch.device,
        collect: bool = False,
    ) -> tuple[float | None, np.ndarray | None, np.ndarray | None]:
        """
        Return the mean validation loss per sample, and the outputs if asked.

        Parameters
        ----------
        loader : DataLoader or None
            The validation batches, or ``None`` when there are none.
        loss_func : torch.nn.Module
            The training loss.
        device : torch.device
            Where the model runs.
        collect : bool
            Whether to also return the labels and the probabilities of the same
            pass, for a monitor; ``False`` keeps nothing beyond the loss.

        Returns
        -------
        tuple
            ``(loss, y_true, y_score)``; all ``None`` without *loader*, and the
            last two ``None`` unless *collect*.

        Raises
        ------
        ValueError
            If the loader yields no samples.
        """
        if loader is None:
            return None, None, None
        self.eval()
        total = torch.zeros((), dtype=_sum_dtype(device), device=device)
        n_samples = 0
        labels, probs = [], []
        with torch.no_grad():
            for x_batch, y_batch in loader:
                # A loader may bring float64, which numpy makes by default.
                x_batch = x_batch.to(
                    device, torch.float32, non_blocking=device.type == "cuda"
                )
                y_batch = y_batch.to(device, non_blocking=device.type == "cuda")
                logits = self(x_batch)
                total += loss_func(logits, y_batch) * len(x_batch)
                n_samples += len(x_batch)
                if collect:
                    labels.append(y_batch)
                    probs.append(_activate(logits, self.output_activation))
        if n_samples == 0:
            raise ValueError("train_model got a validation loader with no samples.")
        if not collect:
            return total.item() / n_samples, None, None
        return (
            total.item() / n_samples,
            torch.cat(labels).cpu().numpy(),
            torch.cat(probs).cpu().numpy(),
        )

    # ── Persistence ──────────────────────────────────────────────────────────

    @staticmethod
    def config_path_for(checkpoint_path: Path | str) -> Path:
        """
        Return the config file path belonging to *checkpoint_path*.

        The config file is named after its checkpoint with ``_config.json`` in
        place of the suffix, e.g. ``FCN_epoch_10.pt`` ->
        ``FCN_epoch_10_config.json``, so the two are unambiguously paired.

        Parameters
        ----------
        checkpoint_path : Path or str
            Path to a ``.pt`` checkpoint.

        Returns
        -------
        Path
            Path to the matching config file, in the same directory.
        """
        checkpoint_path = Path(checkpoint_path)
        return checkpoint_path.with_name(f"{checkpoint_path.stem}_config.json")

    def _save_checkpoint_config(self, checkpoint_path: Path, epoch: int | None) -> None:
        """
        Write the config file describing how to rebuild *checkpoint_path*.

        The checkpoints this class writes are bare state dicts, which carry no
        record of the class or the constructor arguments they belong to.  This
        file supplies both, so :func:`~xai4tsc.models.models.load_model` can
        rebuild a checkpoint given only its path and class.  The arguments are
        recorded when the model is constructed; a model built with ``*args``
        has no record and writes no file.

        Parameters
        ----------
        checkpoint_path : Path
            The checkpoint this config describes.
        epoch : int or None
            Total epochs of training the checkpoint represents; ``None`` when
            that is unknown, which is recorded rather than guessed as ``0``.
        """
        if self._init_params is None:
            return
        cfg = {
            "model": self.name,
            "class": type(self).__qualname__,
            "init_params": self._init_params,
            "epoch": epoch,
        }
        # Only recorded when there actually was a resume, so the file never
        # carries a key that says nothing.
        if self._loaded_from is not None:
            cfg["resumed_from"] = str(self._loaded_from)
        cfg_path = self.config_path_for(checkpoint_path)
        # Serialised in full before the file is opened: json.dump writes as it
        # goes, so a value it cannot encode would leave a truncated config
        # behind, which reloads worse than no config at all.
        try:
            payload = json.dumps(cfg, indent=2)
        except TypeError:
            unencodable = [
                key for key, value in self._init_params.items() if not _json_safe(value)
            ]
            logger.warning(
                "Not writing %s: init_params %s cannot be stored as JSON, so this "
                "checkpoint cannot record how to rebuild itself. Pass plain values "
                "(numbers, strings, lists) as constructor arguments to fix this.",
                cfg_path,
                unencodable or sorted(self._init_params),
            )
            return
        try:
            with open(cfg_path, "w") as f:
                f.write(payload)
        except OSError as exc:  # pragma: no cover - diagnostics only
            logger.warning("Could not write %s: %s", cfg_path, exc)

    def save_model(self, save_path: Path | str, epoch: int | None = None) -> None:
        """
        Save the model state dict to *save_path*, with its config file beside it.

        Parameters
        ----------
        save_path : Path or str
            Destination ``.pt`` file for the state dict.
        epoch : int, optional
            Total epochs of training these weights represent, recorded in the
            config file.  Defaults to :attr:`best_epoch`.
        """
        save_path = Path(save_path) if isinstance(save_path, str) else save_path
        logger.info("Saving model to %s", save_path.resolve())
        torch.save(self.state_dict(), save_path)
        self._save_checkpoint_config(
            save_path, epoch if epoch is not None else self.best_epoch
        )

    # ── Evaluation ───────────────────────────────────────────────────────────

    @property
    def epoch_label(self) -> int:
        """
        Epochs of training behind the weights being scored, for file names.

        :attr:`best_epoch` is ``None`` for a model this process never trained
        and whose checkpoint recorded no epoch, which as a file name reads
        ``_eNone_``. The result files, figures and log lines written here use
        this instead, where that case is ``0``. A caller tabulating results
        wants :attr:`best_epoch` itself, which can say "no epoch is known"
        without asserting the weights are untrained.

        Returns
        -------
        int
            :attr:`best_epoch`, or ``0`` when it is not set.
        """
        return self.best_epoch if self.best_epoch is not None else 0

    def evaluate_model(
        self,
        test: Batches,
        batch_size: int = 8,
        threshold: float = 0.5,
        save_path: Path | str | None = None,
        class_names: Sequence[str] | None = None,
    ) -> dict:
        """
        Evaluate on test data and return a metrics dict.

        Computes accuracy for all tasks and additionally sensitivity, specificity,
        PPV, NPV, and AUC for binary classification, where ``pos`` / ``neg`` are
        the class balance. For more than two classes those two would be the
        counts of class indices 1 and 0, so they are omitted and macro-averaged
        rates reported instead. Either way the one-vs-rest confusion counts of
        every class, and every rate derived from them - that class's own
        accuracy included - are written to a ``*_test_per_class.csv`` beside the
        summary, which holds only the aggregate. Saves ROC and confusion-matrix
        plots to *save_path*.

        The summary's columns depend on the formulation, not on the test split:
        a split with one class present reports a nan AUC and keeps every other
        column, so two runs of the same problem type return the same keys.

        A 2-D *labels* array is one column per model output, i.e. a multi-label
        problem: each output is thresholded on its own, and there is no single
        class per sample to take an argmax of, so the summary reports subset
        accuracy (every output of a sample correct), bit accuracy
        (``1 - hamming_loss``), the Hamming loss and the macro AUC over the
        outputs, and a 2x2 matrix is drawn per output in place of a K-by-K one.
        Its per-output table has the same columns as the per-class one. The
        formulation decides this rather than the output width, so a two-label
        problem is not mistaken for a binary one.

        Parameters
        ----------
        test : DataLoader or tuple of np.ndarray
            The test data, as ``(data, labels)`` - labels as 1-D integer class
            indices or a 2-D multi-hot array with one column per model output -
            or as a :class:`~torch.utils.data.DataLoader` yielding ``(x, y)``
            batches in that form.
        batch_size : int
            Samples per batch of tuple input, 8 by default. With a loader, a
            value away from the default warns that it has no effect.
        threshold : float
            Decision threshold for binary classification.
        save_path : Path or str, optional
            Directory for the ROC and confusion-matrix plots.  Takes priority over
            the destination given to
            :func:`~xai4tsc.models.models.load_model`, and falls back to it.
            Raises if neither is set.
        class_names : sequence of str, optional
            One display name per class index, as
            :func:`~xai4tsc.data.base.class_names` returns them, used to label
            the plots and the per-class results. Classes are named by index when
            this is not given.

        Returns
        -------
        dict
            Metric values keyed by name. The summary only; the per-class counts
            are written to file.
        """
        _check_batches("test", test)
        out_dir = self._resolve_save_path(save_path)
        self.eval()

        # The labels are only compared on the CPU, so they never visit the device.
        if isinstance(test, DataLoader):
            _warn_unused_options(ModelBase.evaluate_model, batch_size=batch_size)
            probs, labels = [], []
            for x_batch, y_batch in test:
                probs.append(predict_probs(self, x_batch))
                labels.append(torch.as_tensor(y_batch).cpu().numpy())
            if not probs:
                raise ValueError("evaluate_model got a test loader with no samples.")
            y_true = np.concatenate(labels).astype(np.int64)
            y_probs = np.concatenate(probs).astype(np.float32)
        else:
            data, labels = test
            y_true = np.asarray(labels).astype(np.int64)
            y_probs = predict_probs(self, data, batch_size).astype(np.float32)

        if len(y_true) == 0:
            raise ValueError("evaluate_model got a test set with no samples.")

        # The FORMULATION picks the predictions, not the output width. A 2-D target
        # is one column per output, each its own binary decision; a 1-D target is
        # one class per sample. Deciding on the width instead would send a
        # two-label problem down the binary path, which would report pos/neg as a
        # class balance that does not exist.
        multi_label = y_true.ndim > 1
        n, n_classes = len(y_true), y_probs.shape[1]
        # Binary vs. multiclass follows the model's output width, not the test
        # labels, so a 3-class model whose test split holds 2 classes stays
        # multiclass.
        binary = not multi_label and n_classes == 2
        if multi_label:
            y_pred = (y_probs >= threshold).astype(np.int64)
            truth = y_true
        else:
            # The positive class of a binary model is output column 1, which is
            # class index 1 because labels are encoded 0..K-1.
            y_pred = (
                (y_probs[:, 1] >= threshold).astype(np.int64)
                if binary
                else np.argmax(y_probs, axis=1).astype(np.int64)
            )
            truth = (y_true[:, None] == np.arange(n_classes)).astype(np.int64)

        # One one-vs-rest 2x2 per class or output, [[tn, fp], [fn, tp]], over all
        # model classes: built over only those present, rows would no longer be
        # indexed by class and an absent class would shift every one after it.
        matrices = multilabel_confusion_matrix(
            y_true, y_pred, labels=np.arange(n_classes)
        )
        per_class = [
            {
                "samples": int(tp + fn),
                "tp": int(tp),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
            }
            for (tn, fp), (fn, tp) in matrices
        ]
        class_rates = [_rates(c["tp"], c["tn"], c["fp"], c["fn"]) for c in per_class]

        # One-vs-rest AUC per column, on that column's own probabilities; the
        # same values draw the curves, so the number and the picture cannot
        # disagree. A column that is all one value in the test data (an absent
        # class, a constant output, a one-class split) has nothing to separate
        # and stays nan rather than excluding the rest.
        defined = [j for j in range(n_classes) if np.unique(truth[:, j]).size == 2]
        class_aucs = np.full(n_classes, np.nan)
        if defined:
            class_aucs[defined] = roc_auc_score(
                truth[:, defined], y_probs[:, defined].astype(np.float64), average=None
            )
        values = [float(class_aucs[j]) for j in defined]
        auc = sum(values) / len(values) if values else float("nan")
        unit = "outputs" if multi_label else "classes"
        if not defined:
            logger.warning("AUC undefined: only one class present in test labels.")
        elif len(defined) < n_classes:
            logger.warning(
                "Partial AUC (OvR): %d of %d %s have only one class in the test data.",
                n_classes - len(defined),
                n_classes,
                unit,
            )
        auc_label = f"{auc:.4f}"
        if 0 < len(defined) < n_classes:
            # Labelled only where an average was actually taken.
            auc_label += f" (partial, {len(defined)}/{n_classes} {unit})"

        if multi_label:
            # None of these is called "accuracy": the key would then name a
            # different quantity than on the single-label path. The per-output
            # table carries each output's own accuracy, which a subset accuracy
            # hides.
            hamming = float((y_pred != y_true).mean())
            results = {
                "samples": n,
                "outputs": n_classes,
                "subset_accuracy": f"{(y_pred == y_true).all(axis=1).mean():.4f}",
                "bit_accuracy": f"{(1 - hamming):.4f}",  # = 1 - hamming_loss
                "hamming_loss": f"{hamming:.4f}",
                "auc": auc_label,
                "macro_f1": f"{_macro(class_rates, 'f1'):.4f}",
                "macro_mcc": f"{_macro(class_rates, 'mcc'):.4f}",
            }
        elif binary:
            # Class 1 is the positive class, so its one-vs-rest counts and AUC
            # are the binary ones and come from the table the per-class CSV
            # reports. pos/neg are the class balance; for more than two classes
            # they would be the counts of class indices 1 and 0.
            counts, rates = per_class[1], class_rates[1]
            results = {
                "samples": n,
                "pos": counts["samples"],
                "neg": per_class[0]["samples"],
                "accuracy": f"{(y_pred == y_true).mean():.4f}",
                "sensitivity": f"{rates['sensitivity']:.4f}",
                "specificity": f"{rates['specificity']:.4f}",
                "auc": f"{class_aucs[1]:.4f}",
                "f1": f"{rates['f1']:.4f}",
                "mcc": f"{rates['mcc']:.4f}",
                "ppv": f"{rates['ppv']:.4f}",
                "npv": f"{rates['npv']:.4f}",
                **{key: counts[key] for key in ("tp", "tn", "fp", "fn")},
            }
        else:
            results = {
                "samples": n,
                "accuracy": f"{(y_pred == y_true).mean():.4f}",
                "auc": auc_label,
                "macro_f1": f"{_macro(class_rates, 'f1'):.4f}",
                "macro_mcc": f"{_macro(class_rates, 'mcc'):.4f}",
            }

        names = _display_names(class_names, n_classes)
        out_dir.mkdir(parents=True, exist_ok=True)
        epoch = self.epoch_label
        # A binary model has one curve, its positive class.
        curves = [1] if binary and defined else defined
        if curves:
            self._plot_roc(out_dir, truth, y_probs, curves, names, auc, binary)
        else:
            logger.warning(
                "ROC curve not plotted: nothing to separate in the test labels."
            )
        if multi_label:
            # A K-by-K matrix is meaningless when a sample can be several classes
            # at once, so each output gets its own 2x2 matrix instead.
            self._plot_confusion_matrices(out_dir, matrices, epoch, names)
        else:
            cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
            self._plot_confusion_matrix(out_dir, cm, epoch, display_labels=names)

        results_path = out_dir / f"{self.name}_e{epoch}_test_results.csv"
        pd.DataFrame([results]).to_csv(results_path, index=False)
        logger.info("Test set results saved to %s", results_path)
        per_class_rows = [
            {
                "class": k,
                "name": names[k],
                **per_class[k],
                **{key: f"{value:.4f}" for key, value in class_rates[k].items()},
                "auc": f"{class_aucs[k]:.4f}",
            }
            for k in range(n_classes)
        ]
        per_class_path = out_dir / f"{self.name}_e{epoch}_test_per_class.csv"
        pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)
        logger.info("Per-class test results saved to %s", per_class_path)

        logger.info(
            "Test results Epoch %s: %s",
            epoch,
            " ".join(f"{key}={value}" for key, value in results.items()),
        )
        if multi_label:
            # Which output lags is the diagnostic a subset accuracy hides, and it
            # is why this formulation exists.
            for j, (counts, rates) in enumerate(
                zip(per_class, class_rates, strict=True)
            ):
                logger.info(
                    "  output %d (%s): samples=%d acc=%.4f f1=%.4f auc=%.4f "
                    "| TP=%d TN=%d FP=%d FN=%d",
                    j,
                    names[j],
                    counts["samples"],
                    rates["accuracy"],
                    rates["f1"],
                    class_aucs[j],
                    counts["tp"],
                    counts["tn"],
                    counts["fp"],
                    counts["fn"],
                )

        return results

    # ── Private plot helpers ─────────────────────────────────────────────────

    def _plot_roc(
        self,
        save_dir: Path,
        truth: np.ndarray,
        y_probs: np.ndarray,
        columns: Sequence[int],
        names: Sequence[str],
        auc: float,
        binary: bool,
    ) -> None:
        """
        Draw the one-vs-rest ROC curve of every listed column into one figure.

        Parameters
        ----------
        save_dir : Path
            Directory to write the figure to.
        truth : np.ndarray
            ``(n_samples, n_classes)`` indicator of the true classes.
        y_probs : np.ndarray
            Probabilities, same shape.
        columns : sequence of int
            The columns to draw, each with both classes in *truth*.
        names : sequence of str
            One display name per column.
        auc : float
            The AUC the title reports: the binary AUC or the macro average.
        binary : bool
            Whether the single curve is a binary model's positive class.
        """
        _fig, ax = plt.subplots(figsize=(6, 5))
        for j in columns:
            RocCurveDisplay.from_predictions(
                truth[:, j],
                y_probs[:, j],
                name=names[j],
                ax=ax,
                plot_chance_level=j == columns[-1],
            )
        n_classes = truth.shape[1]
        if binary:
            title = f"ROC - AUC = {auc:.3f}"
        else:
            title = f"ROC curves (OvR) - macro AUC = {auc:.3f}"
            if len(columns) < n_classes:
                title += (
                    f"\n{len(columns)}/{n_classes} scored, the rest have one class only"
                )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.6)
        path = save_dir / f"{self.name}_e{self.epoch_label}_roc.png"
        plt.savefig(path, dpi=300, bbox_inches="tight")
        logger.info("ROC curve saved to %s", path)
        plt.close()

    def _plot_confusion_matrix(
        self,
        save_dir: Path,
        cm: np.ndarray,
        best_epoch: int,
        display_labels: Sequence[str] | None = None,
    ) -> None:
        _fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(ax=ax)
        ax.set_title(f"Confusion Matrix - Epoch {best_epoch}")
        path = save_dir / f"{self.name}_e{best_epoch}_confusion_matrix.png"
        plt.savefig(path, dpi=300, bbox_inches="tight")
        logger.info("Confusion matrix saved to %s", path)
        plt.close()

    def _plot_confusion_matrices(
        self,
        save_dir: Path,
        matrices: np.ndarray,
        best_epoch: int,
        display_labels: Sequence[str],
    ) -> None:
        """
        Draw one 2x2 confusion matrix per output of a multi-label model.

        A single K-by-K matrix cannot describe a problem where one sample is
        several classes at once - its rows would not sum to the sample count -
        so each output gets its own absent/present matrix, in its own file
        named after the class. Reading them side by side is what shows which
        label the model has and has not learnt, which a subset accuracy
        averages away.

        The filename carries the output's index as well as its name: names come
        from the encoder and may be supplied by the user, so two of them can
        reduce to the same slug, and the index keeps one from overwriting the
        other's figure.

        Parameters
        ----------
        save_dir : Path
            Directory to write the figures to.
        matrices : np.ndarray
            ``(n_outputs, 2, 2)`` as
            :func:`~sklearn.metrics.multilabel_confusion_matrix` returns it:
            rows are the truth and columns the prediction, the same orientation
            as the single-label matrix.
        best_epoch : int
            Epoch the evaluated weights come from, used in the title; ``0``
            when no epoch is known (see :attr:`ModelBase.epoch_label`).
        display_labels : sequence of str
            One name per output, in order.
        """
        for index, (matrix, name) in enumerate(
            zip(matrices, display_labels, strict=True)
        ):
            _fig, ax = plt.subplots(figsize=(5, 5))
            ConfusionMatrixDisplay(matrix, display_labels=["absent", "present"]).plot(
                ax=ax
            )
            ax.set_title(f"Confusion Matrix - {name} - Epoch {best_epoch}")
            slug = _filename_slug(name, str(index))
            path = (
                save_dir
                / f"{self.name}_e{best_epoch}_confusion_matrix_{index}_{slug}.png"
            )
            plt.savefig(path, dpi=300, bbox_inches="tight")
            logger.info("Confusion matrix for '%s' saved to %s", name, path)
            plt.close()

    def _plot_training_curve(
        self,
        save_dir: Path,
        epoch_losses: list[float],
        epoch_accs: list[float],
        start_epoch: int = 0,
    ) -> None:
        epochs_ran = list(range(start_epoch + 1, start_epoch + len(epoch_losses) + 1))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.plot(epochs_ran, epoch_losses)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training Loss")
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax2.plot(epochs_ran, epoch_accs)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Training Accuracy")
        ax2.grid(True, linestyle="--", alpha=0.6)
        fig.tight_layout()
        path = save_dir / f"{self.name}_training_curve.png"
        plt.savefig(path, dpi=300, bbox_inches="tight")
        logger.info("Training curve saved to %s", path)
        plt.close()
