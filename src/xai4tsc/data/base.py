"""``DatasetBase`` ABC: splitting, label encoding, saving, loading pre-split data."""

import inspect
import json
import logging
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .._domains import Domain
from .._random import DEFAULT_SEED, resolve_rng
from ..utils.utils import _check_option

logger = logging.getLogger(__name__)

SampleStrategy = Literal["random", "first", "last", "stratified"]
"""How :class:`DatasetBase` selects the samples it keeps under ``max_samples``."""

SeriesPosition = Literal["first", "last"]
"""Which end of a long series :class:`DatasetBase` keeps under ``max_series_length``."""

_SPLIT_NAMES = ("train", "test", "val")
"""Split order of :meth:`DatasetBase.split` and the stored file prefixes."""

Layout = Literal["bct", "btc"]
"""Axis order of a stored array, read by :func:`_ensure_bct`."""


# ── Module-level helpers ───────────────────────────────────────────────────────


def _ensure_bct(data: np.ndarray, layout: Layout) -> np.ndarray:
    """
    Return *data* in the framework's canonical ``(B, C, T)`` order.

    The framework always expects ``(batch, channels, timesteps)``. A shape alone
    cannot tell ``(B, T, C)`` from a ``(B, C, T)`` dataset that genuinely has more
    channels than timesteps (a spectrogram, say), so the caller states the order.
    Never call this on UCR/UEA data from sktime, which is already ``(B, C, T)``.

    Parameters
    ----------
    data : np.ndarray
        Loaded data array.
    layout : str
        ``"bct"`` trusts the data as-is; ``"btc"`` transposes a 3-D array.

    Returns
    -------
    np.ndarray
        Data in ``(B, C, T)`` order.

    Raises
    ------
    ValueError
        If *layout* is not one of ``"bct"`` or ``"btc"``.
    """
    _check_option("layout", layout, Layout)
    if data.ndim == 3 and layout == "btc":
        return data.transpose(0, 2, 1)
    return data


def _impute_data(data: np.ndarray) -> np.ndarray:
    """
    Replace NaN values with per-channel mean across all samples and timesteps.

    Parameters
    ----------
    data : np.ndarray
        Array of shape ``(B, C, T)`` that may contain NaN values.

    Returns
    -------
    np.ndarray
        Array of the same shape with NaN values replaced, dtype ``float32``.

    Raises
    ------
    ValueError
        If a channel holds only NaN, so there is no mean to fill it with.
    """
    empty = np.isnan(data).all(axis=(0, 2))
    if empty.any():
        raise ValueError(
            f"Channel(s) {np.flatnonzero(empty).tolist()} contain only NaN values, "
            "so there is no per-channel mean to impute them with."
        )
    mean = np.nanmean(data, axis=(0, 2), keepdims=True)
    return np.where(np.isnan(data), mean, data).astype(np.float32)


def handle_missing(data: np.ndarray, impute_missing: bool, what: str) -> np.ndarray:
    """
    Return *data* unchanged, imputed, or raise, depending on NaN and the flag.

    The NaN check the default and archive splits run before the data is
    assembled; a :meth:`~xai4tsc.data.base.DatasetBase.split` override calls it
    on its data before :func:`assemble_splits` and passes its ``impute_missing``
    on.

    Parameters
    ----------
    data : np.ndarray
        Array of shape ``(B, C, T)``.
    impute_missing : bool
        Replace each NaN with the mean of its channel over all samples and
        timesteps instead of raising.
    what : str
        Names the array in the messages, e.g. ``"Dataset"``.

    Returns
    -------
    np.ndarray
        *data* itself if it holds no NaN, otherwise an imputed float32 copy.

    Raises
    ------
    ValueError
        If *data* holds NaN and *impute_missing* is ``False``, or a channel holds
        only NaN, so there is no mean to impute it with.
    """
    n_nan = int(np.isnan(data).sum())
    if not n_nan:
        return data
    if not impute_missing:
        raise ValueError(
            f"{what} contains {n_nan} NaN value(s). "
            "Remove missing values before training, or set "
            "impute_missing=True to replace them with the per-channel "
            "mean."
        )
    logger.info("Imputing %d NaN value(s) in %s with per-channel mean.", n_nan, what)
    return _impute_data(data)


def _multi_hot_rows(y: np.ndarray, encoder_name: str) -> np.ndarray:
    """
    Return *y* as a 2-D multi-hot array, raising if it is not one.

    Shared by the two encoders that consume multi-hot rows, so both report the
    same complaint. Text such as ``"0"`` / ``"1"`` is converted to integers
    first. A value other than 0 and 1 (a ``-1`` "unknown" sentinel, a typo) would
    otherwise reach the loss as a target.

    Parameters
    ----------
    y : np.ndarray
        Labels as given.
    encoder_name : str
        Name used in the error message.

    Returns
    -------
    np.ndarray
        *y* as an array, guaranteed 2-D and holding only 0 and 1.

    Raises
    ------
    ValueError
        If *y* is not 2-D, or holds a value other than 0 and 1.
    """
    arr = np.asarray(y)
    if arr.ndim != 2:
        raise ValueError(
            f"{encoder_name} expects 2-D multi-hot labels (n, n_attrs); "
            f"got shape {arr.shape}."
        )
    if arr.dtype.kind in "US":  # labels read from text files
        arr = arr.astype(np.int64)
    bad = np.unique(arr[(arr != 0) & (arr != 1)])
    if bad.size:
        raise ValueError(
            f"{encoder_name} expects multi-hot labels of 0 and 1; got {bad.tolist()}."
        )
    return arr


class PowersetLabelEncoder:
    """
    Collapse multi-hot label rows to single class indices, preserving the combos.

    Multi-label datasets emit a multi-hot label row per sample (e.g.
    ``[0, 1, 1]`` = attributes 1 and 2 present). Training with
    :class:`~torch.nn.CrossEntropyLoss` needs 1-D integer class indices, so each
    distinct combination is mapped to one class index - the label-powerset
    reduction. The combination itself is kept as the **class name**
    (``classes_``) so predictions can be decoded back to multi-hot later;
    :func:`_split_dataset` / :meth:`DatasetBase.load_saved_splits` log the
    index→name mapping.

    The cost is that the number of outputs grows as ``2**L`` while the
    supervision per output shrinks, and that an attribution explains a
    *combination* - whose meaning includes the absence of the labels it omits -
    rather than one label. :class:`MultiHotLabelEncoder` is the alternative that
    keeps one output per label.

    Implements the small subset of the sklearn encoder interface the framework
    uses (``fit`` / ``transform`` / ``fit_transform`` / ``inverse_transform`` and
    the ``classes_`` attribute), so it slots into the same code paths as
    :class:`~sklearn.preprocessing.LabelEncoder`.
    """

    def fit(self, y: np.ndarray) -> "PowersetLabelEncoder":
        """Record the sorted unique multi-hot rows as ``classes_``."""
        arr = _multi_hot_rows(y, type(self).__name__)
        self.classes_ = np.unique(arr, axis=0)
        self._index = {
            tuple(int(v) for v in row): i for i, row in enumerate(self.classes_)
        }
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Map each multi-hot row to its class index (1-D int64)."""
        arr = _multi_hot_rows(y, type(self).__name__)
        return np.array(
            [self._index[tuple(int(v) for v in row)] for row in arr], dtype=np.int64
        )

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        """Fit then transform in one call."""
        return self.fit(y).transform(y)

    def inverse_transform(self, indices: np.ndarray) -> np.ndarray:
        """Map class indices back to their multi-hot rows."""
        return self.classes_[np.asarray(indices, dtype=np.int64)]


class MultiHotLabelEncoder:
    """
    Keep multi-hot label rows as one target column per model output.

    A multi-label dataset emits a multi-hot row per sample (e.g. ``[0, 1, 1]`` =
    labels 1 and 2 present), which already *is* the indicator matrix a per-output
    head is trained against with :class:`~torch.nn.BCEWithLogitsLoss`. So there
    is nothing to compute here: the targets are the stored labels. The class
    exists to supply the encoder contract the rest of the framework reads off
    it - ``fit`` / ``transform``, and the ``classes_`` that names each output.

    scikit-learn has no target encoder for this input.
    :class:`~sklearn.preprocessing.LabelBinarizer` takes 1-D labels, and
    :class:`~sklearn.preprocessing.MultiLabelBinarizer` takes label *sets*:
    fitting it on multi-hot rows does not raise, it reads ``[0, 1, 1]`` as the
    set ``{0, 1}`` and yields ``classes_ = [0 1]``, a two-column target that
    would size a model at two outputs. Pass ``MultiLabelBinarizer`` itself when
    the labels really are sets.

    Parameters
    ----------
    classes : array-like, optional
        The label identities in column order, with scikit-learn's meaning:
        ``classes_`` becomes a copy of this. The columns of a multi-hot row are
        positional, so unlike
        :class:`~sklearn.preprocessing.MultiLabelBinarizer` this cannot
        *determine* how many there are - it has to agree with the row width, and
        a mismatch raises rather than attaching the wrong name to an output.
        Omitted, ``classes_`` is ``arange(n_outputs)``.

    See Also
    --------
    PowersetLabelEncoder : collapses the same rows to one index per combination.
    """

    def __init__(self, classes: object | None = None) -> None:
        self.classes = None if classes is None else list(classes)

    def fit(self, y: np.ndarray) -> "MultiHotLabelEncoder":
        """Record the label identity of each column as ``classes_``."""
        width = _multi_hot_rows(y, type(self).__name__).shape[1]
        if self.classes is None:
            self.classes_ = np.arange(width)
        elif len(self.classes) != width:
            raise ValueError(
                f"{type(self).__name__} was given {len(self.classes)} class name(s) "
                f"{self.classes} for a {width}-column multi-hot target. The columns "
                "are positional, so a mismatched list cannot be reordered to fit - "
                "it would label an output with another output's name."
            )
        else:
            self.classes_ = np.asarray(self.classes)
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Return the multi-hot rows as an int64 target, one column per output."""
        arr = _multi_hot_rows(y, type(self).__name__)
        if arr.shape[1] != len(self.classes_):
            raise ValueError(
                f"{type(self).__name__} was fitted on {len(self.classes_)} outputs "
                f"but given a {arr.shape[1]}-column target."
            )
        return arr.astype(np.int64, copy=False)

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        """Fit then transform in one call."""
        return self.fit(y).transform(y)

    def inverse_transform(self, rows: np.ndarray) -> np.ndarray:
        """Return the multi-hot rows unchanged; they are their own decoding."""
        return np.asarray(rows, dtype=np.int64)


def _largest_remainder(counts: np.ndarray, k: int) -> np.ndarray:
    """
    Split *k* over groups of the given sizes in proportion, summing to exactly *k*.

    Whole shares first, then one extra to each of the largest fractions. A group
    only gains one when its share has a fraction, so it never gets more than its
    size (for ``k <= counts.sum()``).

    Parameters
    ----------
    counts : np.ndarray
        Size of each group.
    k : int
        Total to distribute.

    Returns
    -------
    np.ndarray
        Integer share per group.
    """
    share = np.asarray(counts) * k / np.sum(counts)
    per_group = np.floor(share).astype(int)
    order = np.argsort(per_group - share, kind="stable")
    per_group[order[: k - per_group.sum()]] += 1
    return per_group


def _resolve_encoder(encoder: object | None) -> object:
    """
    Return the label encoder to use, defaulting to scikit-learn's.

    Parameters
    ----------
    encoder : object or None
        A target encoder supplied by the caller, or ``None`` for the default.

    Returns
    -------
    object
        *encoder* itself, or a fresh :class:`~sklearn.preprocessing.LabelEncoder`.
    """
    if encoder is None:
        return LabelEncoder()
    _reject_feature_encoder(encoder)
    return encoder


def _reject_feature_encoder(encoder: object) -> None:
    """
    Raise when a scikit-learn *feature* encoder was passed as a label encoder.

    Labels are a target, so the encoder belongs to scikit-learn's target family
    (``LabelEncoder``, ``LabelBinarizer``, ``MultiLabelBinarizer``), which takes
    labels as given and exposes ``classes_``. A feature encoder encodes columns of
    ``X``: in this slot it misreads rather than fails, so it is refused here.

    Parameters
    ----------
    encoder : object
        The encoder a caller supplied.

    Raises
    ------
    TypeError
        If *encoder* is a scikit-learn feature encoder.
    """
    fit = getattr(encoder, "fit", None)
    first = ""
    if fit is not None:
        try:
            params = list(inspect.signature(fit).parameters)
        except (TypeError, ValueError):  # a callable without an inspectable signature
            params = []
        first = params[0] if params else ""
    if first == "X" or hasattr(encoder, "categories_"):
        raise TypeError(
            f"{type(encoder).__name__} is a scikit-learn feature encoder (it encodes "
            "columns of X and exposes 'categories_'), but labels are a target. Pass a "
            "target encoder instead: LabelEncoder for class indices, LabelBinarizer "
            "or MultiLabelBinarizer for one column per output, MultiHotLabelEncoder "
            "to keep multi-hot rows as they are, or PowersetLabelEncoder for the "
            "label-powerset reduction."
        )


def class_names(encoder: object) -> list[str]:
    """
    Return the display name of each class, ordered by class index.

    Parameters
    ----------
    encoder : object
        A fitted label encoder.

    Returns
    -------
    list of str
        One name per class index; empty when the encoder exposes no classes.
    """
    return list(_class_name_map(encoder).values())


def decode_labels(encoder: object, indices: np.ndarray) -> np.ndarray:
    """
    Map class indices back to their original label values.

    The pipeline carries ``int64`` class indices, so this is the inverse every
    consumer needs. It indexes ``classes_`` directly rather than calling
    ``inverse_transform``, which for a binarizer expects its own indicator matrix
    rather than indices.

    Parameters
    ----------
    encoder : object
        The fitted encoder the indices came from.
    indices : np.ndarray
        1-D array of class indices.

    Returns
    -------
    np.ndarray
        Original label values, one per index. A powerset encoder returns 2-D rows.

    Raises
    ------
    ValueError
        If *indices* is not 1-D: a multi-hot row holds indicator bits, and reading
        them as class indices would name the wrong classes.
    """
    if np.ndim(indices) != 1:
        raise ValueError(
            f"decode_labels takes 1-D class indices, got shape {np.shape(indices)}; "
            "a multi-hot row is already the label and needs no decoding."
        )
    idx = np.asarray(indices, dtype=np.int64)
    classes = getattr(encoder, "classes_", None)
    if classes is not None:
        return np.asarray(classes)[idx]
    if hasattr(encoder, "inverse_transform"):
        # A custom encoder that exposes no classes but can still decode.
        return np.asarray(encoder.inverse_transform(idx))
    return idx


def _class_name_map(encoder: object) -> dict[int, str]:
    """Return an ``{index: name}`` map from a fitted encoder."""
    classes = getattr(encoder, "classes_", None)
    if classes is None:
        return {}
    names = []
    for cls in np.asarray(classes):
        arr = np.asarray(cls)
        names.append("-".join(map(str, arr.tolist())) if arr.ndim else str(cls))
    return dict(enumerate(names))


def _encoded_targets(encoder: object, labels: np.ndarray) -> np.ndarray:
    """
    Transform *labels* with a fitted *encoder* and check the target contract.

    1-D means one class index per sample (what :class:`~torch.nn.CrossEntropyLoss`
    consumes), 2-D means one column per model output. The dtype is checked rather
    than cast, because casting a float output would silently truncate it.

    Parameters
    ----------
    encoder : object
        A fitted target encoder.
    labels : np.ndarray
        Labels in the form the encoder was fitted on.

    Returns
    -------
    np.ndarray
        The encoded targets as ``int64``, 1-D or 2-D.

    Raises
    ------
    ValueError
        If the encoder returns a non-integer dtype, or more than two dimensions.
    """
    targets = np.asarray(encoder.transform(labels))
    if targets.ndim > 2:
        raise ValueError(
            f"{type(encoder).__name__}.transform returned a {targets.ndim}-D array; "
            "labels must encode to class indices (1-D) or one column per output (2-D)."
        )
    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError(
            f"{type(encoder).__name__}.transform returned dtype {targets.dtype}; "
            "labels must encode to integer class codes. A float output is not cast "
            "here because truncating it would change the labels silently."
        )
    return targets.astype(np.int64, copy=False)


def fit_label_encoder(labels: np.ndarray, encoder: object | None = None) -> tuple:
    """
    Fit *encoder* on *labels* and return it with the encoded targets.

    For a :meth:`~xai4tsc.data.base.DatasetBase.split` override that owns its
    partition (archive files, published folds), together with
    :func:`assemble_splits`; the default split uses it too, so the default
    encoder, the target checks and the logged class-name map are the same on
    every path. Pass the labels of all parts together: an encoder fit on one part
    gives a class that only occurs in another part no index.

    Parameters
    ----------
    labels : np.ndarray
        Raw labels of every part, in the form the encoder consumes: scalars for
        :class:`~sklearn.preprocessing.LabelEncoder`, multi-hot rows for
        :class:`MultiHotLabelEncoder` and :class:`PowersetLabelEncoder`.
    encoder : object or None
        An sklearn-style target encoder. ``None`` uses
        :class:`~sklearn.preprocessing.LabelEncoder`.

    Returns
    -------
    tuple[object, np.ndarray]
        The fitted encoder and the encoded targets (1-D class indices, or 2-D with
        one column per model output), row-aligned with *labels*.

    Raises
    ------
    ValueError
        If the encoder's output is not 1-D or 2-D integer codes.
    """
    encoder = _resolve_encoder(encoder)
    encoder.fit(labels)
    targets = _encoded_targets(encoder, labels)
    logger.info("Label classes (index -> name): %s", _class_name_map(encoder))
    return encoder, targets


def assemble_splits(
    data: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame | None,
    index_sets: list[np.ndarray],
) -> list[tuple]:
    """
    Build ``[(x, y, metadata), ...]`` from precomputed per-part index arrays.

    For a :meth:`~xai4tsc.data.base.DatasetBase.split` override that owns its
    partition, after :func:`fit_label_encoder`. The default split hands its own
    indices to this function, so an override gets the same shapes, dtype and
    metadata form (one list of per-sample dicts per part) and the rest of the
    pipeline cannot tell which path produced a split.

    Parameters
    ----------
    data : np.ndarray
        Full ``(B, C, T)`` array; each part is copied out as float32.
    labels : np.ndarray
        Encoded targets from :func:`fit_label_encoder`, row-aligned with *data*.
    metadata : pd.DataFrame or None
        Per-sample metadata, one row per sample, row-aligned with *data*.
    index_sets : list of np.ndarray
        Row indices per part in ``[train, test, val]`` order; leave out ``val``
        for no validation split.

    Returns
    -------
    list of tuple
        One ``(x, y, metadata)`` tuple per entry in *index_sets*, with *metadata*
        a list of per-sample dicts or ``None``.
    """
    records = metadata.to_dict("records") if metadata is not None else None
    splits = []
    for indices in index_sets:
        idx = np.asarray(indices, dtype=int)
        meta = [records[i] for i in idx] if records is not None else None
        splits.append(
            (
                np.asarray(data[idx], dtype=np.float32),
                np.asarray(labels)[idx],
                meta,
            )
        )
    return splits


def _stratified_or_random(
    indices: np.ndarray,
    test_size: float | int,
    keys: object | None,
    random_state: int | None,
    warning: str,
) -> list[np.ndarray]:
    """
    Split *indices* with ``train_test_split``, stratified by *keys* if possible.

    sklearn raises when a class has too few members to stratify; that size is the
    caller's to choose, so this logs *warning* and falls back to a random split
    instead of failing.

    Parameters
    ----------
    indices : np.ndarray
        Row indices to divide.
    test_size : float or int
        Passed to ``train_test_split``.
    keys : array-like or None
        Stratification key per entry of *indices*; ``None`` splits randomly.
    random_state : int or None
        Passed to ``train_test_split``.
    warning : str
        Logged when stratification fails.

    Returns
    -------
    list of np.ndarray
        ``[kept, held_out]`` index arrays.
    """
    try:
        return train_test_split(
            indices, test_size=test_size, random_state=random_state, stratify=keys
        )
    except ValueError:
        if keys is None:
            raise
        logger.warning(warning)
        return train_test_split(indices, test_size=test_size, random_state=random_state)


def _split_dataset(
    data: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame | None = None,
    train_split: float = 0.8,
    val_split: float = 0.1,
    random_state: int | None = DEFAULT_SEED,
    encoder: object | None = None,
    stratify: bool = True,
) -> tuple:
    """Split data into train / test / (optional) val with label encoding."""
    encoder, labels = fit_label_encoder(labels, encoder)

    # Fraction held out of training (validation + test combined).
    holdout = round(1 - train_split, 4)
    train_idx, test_idx = _stratified_or_random(
        np.arange(len(labels)),
        holdout,
        labels if stratify else None,
        random_state,
        "Stratified split not possible (a class has too few samples); "
        "falling back to random split.",
    )
    index_sets = [train_idx, test_idx]
    if not math.isclose(val_split, 0.0):
        # Within the holdout, the test portion is (1 - train - val) / (1 - train);
        # the remainder becomes the validation set.
        rel_test = (1 - train_split - val_split) / (1 - train_split)
        val_idx, test_idx = _stratified_or_random(
            test_idx,
            rel_test,
            labels[test_idx] if stratify else None,
            random_state,
            "Stratified val split not possible; falling back to random split.",
        )
        index_sets = [train_idx, test_idx, val_idx]

    splits = assemble_splits(data, labels, metadata, index_sets)
    for what, (x, _, _) in zip(
        ("Training", "Test", "Validation"), splits, strict=False
    ):
        logger.info("%s data shape: %s", what, x.shape)
    return splits, encoder


class DatasetBase(ABC):
    """
    Base class for all datasets in xai4tsc.

    Provides concrete implementations of splitting, saving, and loading
    pre-split data.  Subclasses only need to implement :meth:`load`.

    Data domain
    -----------
    :attr:`data_domain` is the signal domain the loaded arrays are *expressed in*,
    and it travels downstream on :attr:`xai4tsc.Explanation.data_domain`, where it
    defines the model-native domain that explainers and metrics are checked against.
    It is the time domain for raw series, which is every dataset shipped here;
    a dataset of spectra declares otherwise. Subclasses that know their own
    domain set it as a class attribute; :class:`~xai4tsc.data.LocalDataset` takes it
    as a constructor argument, since only the user knows what is in the file.
    """

    name: str = None
    """Human-readable dataset identifier."""
    data_domain: Domain = Domain.TIME
    """Signal domain the loaded arrays are expressed in (see above)."""
    sampling_rate: float | None = None
    """Sampling rate in Hz of the series; ``None`` when unknown. It labels plot
    axes (as a transform's ``fs``) and never changes a number."""
    _splits: list = None
    """Cached list of (X, y, metadata) tuples set by :meth:`split`."""
    _encoder = None
    """Fitted sklearn encoder set alongside ``_splits``."""

    def __init__(
        self,
        max_samples: int | None = None,
        sample_strategy: SampleStrategy = "random",
        max_series_length: int | None = None,
        series_position: SeriesPosition = "first",
    ) -> None:
        """
        Store dataset restriction parameters.

        Parameters
        ----------
        max_samples : int | None
            If set, at most this many samples are kept in total, across all
            splits.  Without a predefined partition the pool is subsampled
            before splitting; with one (``use_predefined_splits``) each part
            keeps its proportional share, so the result is a subset of the
            defined partition.  Strategy is controlled by *sample_strategy*.
        sample_strategy : str
            How to select the subset when *max_samples* is active:
            ``"random"`` (default), ``"first"``, ``"last"``, or
            ``"stratified"`` (proportional per-class draw; a multi-hot row
            counts as one class).  Applied within each part of a predefined
            partition.
        max_series_length : int | None
            If set, each time series is truncated to at most this many
            timesteps.  Which end is kept is controlled by *series_position*.
        series_position : str
            Which part of a long series to retain: ``"first"`` (default,
            keep the beginning) or ``"last"`` (keep the end).

        Raises
        ------
        ValueError
            If *sample_strategy* or *series_position* is not an allowed value.
        """
        self._max_samples = max_samples
        self._sample_strategy = _check_option(
            "sample_strategy", sample_strategy, SampleStrategy
        )
        self._max_series_length = max_series_length
        self._series_position = _check_option(
            "series_position", series_position, SeriesPosition
        )
        self._split_rng: np.random.Generator | None = None

    # ── Abstract ──────────────────────────────────────────────────────────────

    @abstractmethod
    def load(self) -> tuple:
        """
        Load raw (unsplit) data from the source.

        Returns
        -------
        tuple[np.ndarray, array-like, pd.DataFrame | None]
            ``(data, labels, metadata)`` where data has shape
            ``(n_samples, n_channels, n_timesteps)``.
        """

    # ── Restriction helpers ───────────────────────────────────────────────────

    def _select_sample_idx(
        self, labels_arr: np.ndarray, k: int, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Return the sorted indices of *k* rows chosen by ``sample_strategy``.

        Parameters
        ----------
        labels_arr : np.ndarray
            Labels of the rows to choose from: scalars, or multi-hot rows, where
            ``"stratified"`` treats each distinct row as one class.
        k : int
            Number of rows to keep.
        rng : np.random.Generator
            Stream for the ``"random"`` and ``"stratified"`` draws.

        Returns
        -------
        np.ndarray
            Sorted row indices, all of them when *k* is not smaller.
        """
        labels_arr = np.asarray(labels_arr)
        n = len(labels_arr)
        if n <= k:
            return np.arange(n)
        strategy = getattr(self, "_sample_strategy", "random")
        if strategy == "first":
            return np.arange(k)
        if strategy == "last":
            return np.arange(n - k, n)
        if strategy == "random":
            idx = rng.choice(n, size=k, replace=False)
            idx.sort()
            return idx
        if strategy == "stratified":
            # A multi-hot row is one class, as in the synthetic partition's key;
            # unique over the values would mix rows and over-draw.
            axis = {"axis": 0} if labels_arr.ndim > 1 else {}
            _, inverse, counts = np.unique(
                labels_arr, return_inverse=True, return_counts=True, **axis
            )
            inverse = inverse.ravel()
            parts = [
                rng.choice(np.flatnonzero(inverse == c), size=int(m), replace=False)
                for c, m in enumerate(_largest_remainder(counts, k))
                if m > 0
            ]
            idx = np.concatenate(parts)
            idx.sort()
            return idx
        raise ValueError(f"Unknown sample_strategy: '{strategy}'")

    def _select_max_samples(
        self, part_labels: list[np.ndarray], rng: np.random.Generator
    ) -> list[np.ndarray]:
        """
        Choose at most ``max_samples`` rows in total across the given parts.

        The total is spread over the parts in proportion to their sizes, so a
        predefined partition keeps its ratios and the result is a subset of it.
        ``sample_strategy`` then picks each part's rows within that part. A pool
        that is not partitioned yet is one part.

        Parameters
        ----------
        part_labels : list of np.ndarray
            Labels of each part, e.g. ``[train, test]`` of an archive.
        rng : np.random.Generator
            Stream for the selection.

        Returns
        -------
        list of np.ndarray
            Sorted row indices into each part, in the order of *part_labels*.
        """
        sizes = np.array([len(y) for y in part_labels])
        n, k = int(sizes.sum()), getattr(self, "_max_samples", None)
        if k is None or n <= k:
            return [np.arange(size) for size in sizes]
        logger.info(
            "Subsampling dataset from %d to %d samples (strategy: %s).",
            n,
            k,
            getattr(self, "_sample_strategy", "random"),
        )
        return [
            self._select_sample_idx(y, int(m), rng)
            for y, m in zip(part_labels, _largest_remainder(sizes, k), strict=True)
        ]

    def _restrict_samples(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        metadata: pd.DataFrame | None,
        rng: np.random.Generator,
    ) -> tuple:
        """
        Subsample to at most ``max_samples`` rows, metadata included.

        The selected indices are applied to all three, because *metadata* is one
        row per sample and index-aligned with *data*: restricting the arrays alone
        would leave it describing the samples that were dropped, and
        :func:`_split_dataset` pairs the two by position.

        Parameters
        ----------
        data : np.ndarray
            Full ``(B, C, T)`` array.
        labels : np.ndarray
            Full label array.
        metadata : pd.DataFrame or None
            Per-sample metadata, or ``None`` when the dataset carries none.
        rng : np.random.Generator
            Stream for the sample selection.

        Returns
        -------
        tuple
            ``(data, labels, metadata)``, restricted and still index-aligned.
        """
        (idx,) = self._select_max_samples([labels], rng)
        if len(idx) == len(labels):
            return data, labels, metadata
        restricted = (
            metadata.iloc[idx].reset_index(drop=True) if metadata is not None else None
        )
        return data[idx], labels[idx], restricted

    def _restrict_length_numpy(self, data: np.ndarray) -> np.ndarray:
        """Truncate the time axis to at most ``max_series_length`` timesteps."""
        t = getattr(self, "_max_series_length", None)
        if t is None or data.shape[2] <= t:
            return data
        logger.info(
            "Truncating series from %d to %d timesteps (position: %s).",
            data.shape[2],
            t,
            getattr(self, "_series_position", "first"),
        )
        if getattr(self, "_series_position", "first") == "last":
            return data[:, :, -t:]
        return data[:, :, :t]

    # ── Splitting ─────────────────────────────────────────────────────────────

    def split(
        self,
        train_split: float = 0.8,
        val_split: float = 0.1,
        random_state: int | None = DEFAULT_SEED,
        encoder: object | None = None,
        impute_missing: bool = False,
        rng: np.random.Generator | None = None,
        stratify: bool = True,
        use_predefined_splits: bool = False,
    ) -> tuple:
        """
        Load and split the dataset into train / test / (optional) val.

        Parameters
        ----------
        train_split : float
            Fraction of samples for training.
        val_split : float
            Fraction of samples for validation (0 disables validation set).
        random_state : int or None
            Seed for reproducible splits, :data:`~xai4tsc.DEFAULT_SEED` by
            default.  ``None`` draws from OS entropy and is not reproducible.
            Ignored when *rng* is provided.
        encoder : object, optional
            An sklearn-style target encoder (``fit`` / ``transform`` /
            ``classes_``), used to turn the stored labels into model targets and
            retained so class indices can be mapped back to names. ``None``
            (default) uses :class:`~sklearn.preprocessing.LabelEncoder`. The
            encoded rank is the formulation: 1-D gives one class index per sample,
            2-D gives one column per model output. scikit-learn *feature*
            encoders (``OneHotEncoder``, ``OrdinalEncoder``) are rejected - see
            :func:`_reject_feature_encoder`.
        impute_missing : bool
            If ``True``, NaN values are replaced with the per-channel mean
            before splitting.  If ``False`` (default), a :class:`ValueError`
            is raised when NaN values are detected.
        rng : np.random.Generator | None
            A shared ``numpy`` Generator instance.  When supplied, *random_state*
            is ignored and this generator is used for all random operations
            (sample restriction, sklearn split seed) so that the entire pipeline
            draws from a single reproducible random stream.
        stratify : bool
            If ``True`` (default), splits are stratified by class label so that
            every class is proportionally represented in each split.  Falls back
            to random splitting with a warning when a class has too few samples
            to stratify.
        use_predefined_splits : bool
            Use the partition the dataset itself defines, where it has one, and
            ignore *train_split* / *val_split* / *stratify*. Only subclasses that
            own a partition accept it - the archive's ``_TRAIN``/``_TEST`` files
            for :class:`~xai4tsc.data.UcrUeaDataset`, the source project's
            partition for
            :class:`~xai4tsc.data.datasets.SynthMultilabelFreqDataset`. A dataset
            with no such partition raises, so the flag always means the
            fractions were not used.

        Returns
        -------
        tuple[list, encoder]
            ``(splits, fitted_encoder)`` where *splits* is a list of
            ``(X, y, metadata)`` tuples in order ``[train, test, val]``.

        Raises
        ------
        ValueError
            If *use_predefined_splits* is ``True``, since this dataset defines no
            partition of its own.
        """
        if use_predefined_splits:
            raise ValueError(
                f"'{getattr(self, 'name', type(self).__name__)}' defines no "
                "partition of its own, so use_predefined_splits=True cannot be "
                "honored. Pass False to split by train_split / val_split, or load "
                "pre-split data on disk with load_saved_splits()."
            )
        rng = resolve_rng(random_state, rng)
        sklearn_seed = int(rng.integers(2**31))

        # Store rng so load() implementations can use it for pre-pad restriction.
        self._split_rng = rng
        try:
            data, labels, metadata = self.load()
        finally:
            self._split_rng = None

        labels = np.asarray(labels)
        data, labels, metadata = self._restrict_samples(data, labels, metadata, rng)
        data = self._restrict_length_numpy(data)

        data = handle_missing(data, impute_missing, "Dataset")
        self._splits, self._encoder = _split_dataset(
            data,
            labels,
            metadata,
            train_split,
            val_split,
            sklearn_seed,
            encoder,
            stratify=stratify,
        )
        return self._splits, self._encoder

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_splits(self, save_path: Path | str) -> None:
        """
        Save the current splits to *save_path/splits/*.

        Each split is stored as ``{split}_x.npy`` (data) and ``{split}_y.npy``
        (decoded labels) for ``train``, ``test`` and, when present, ``val``.
        Metadata goes to one ``metadata.json`` mapping each split name to its
        records. :meth:`load_saved_splits` reads exactly this layout.

        Parameters
        ----------
        save_path : Path or str
            Parent directory.  A ``splits/`` sub-directory is created inside it.

        Raises
        ------
        RuntimeError
            If no splits are available yet.
        """
        if self._splits is None:
            raise RuntimeError("No splits to save. Call split() first.")
        splits_dir = Path(save_path) / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)

        metadata_out = {}
        for name, split in zip(_SPLIT_NAMES, self._splits, strict=False):
            x, y = split[0], split[1]
            metadata = split[2] if len(split) > 2 else None
            if np.ndim(y) > 1:
                # A 2-D target is one column per model output, which for a
                # multi-hot encoding already *is* the stored label row.
                # decode_labels cannot help: it indexes classes_, and these are
                # indicator columns rather than indices. Persisting the rows is
                # also what a reload re-fits on, so the class set round-trips.
                decoded = np.asarray(y)
            else:
                decoded = decode_labels(self._encoder, y)
            if decoded.dtype == object:
                # LabelEncoder keeps object classes_; a plain array saves without
                # pickle, and a str label stays a str.
                decoded = np.array(decoded.tolist())
            np.save(splits_dir / f"{name}_x.npy", x, allow_pickle=False)
            np.save(splits_dir / f"{name}_y.npy", decoded, allow_pickle=False)
            if metadata is not None:
                # pandas turns numpy scalars and NaN into plain JSON values.
                records = pd.DataFrame.from_records(metadata).to_json(orient="records")
                metadata_out[name] = json.loads(records)
        if metadata_out:
            (splits_dir / "metadata.json").write_text(json.dumps(metadata_out))

        logger.info("Splits saved to %s", splits_dir)

    def load_saved_splits(
        self, directory: Path | str, encoder: object | None = None
    ) -> tuple:
        """
        Load pre-split files from *directory*.

        Reads the layout :meth:`save_splits` writes: ``train_x.npy``,
        ``train_y.npy``, ``test_x.npy``, ``test_y.npy``, optionally ``val_x.npy``
        and ``val_y.npy``, and an optional ``metadata.json`` mapping each split
        name to a list of per-sample records. Arrays are loaded with
        ``allow_pickle=False``, so labels have to be plain numeric or string
        arrays.

        Parameters
        ----------
        directory : Path or str
            Directory containing the split files.
        encoder : object, optional
            An sklearn-style target encoder, as in :meth:`split`. ``None`` uses
            :class:`~sklearn.preprocessing.LabelEncoder`. It is fitted on the union
            of the splits so every class is represented even when one split lacks
            it.

        Returns
        -------
        tuple[list, encoder]
            ``(splits, fitted_encoder)``.

        Raises
        ------
        ValueError
            If *directory* is not a directory, or ``metadata.json`` holds a
            different number of records for a split than it has rows.
        FileNotFoundError
            If a train or test file is missing, or only one of the two ``val``
            files is present.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"Not a directory: {directory}")

        names = list(_SPLIT_NAMES)
        if not any((directory / f"val_{part}.npy").exists() for part in "xy"):
            names.remove("val")
        for name in names:
            for part in "xy":
                if not (directory / f"{name}_{part}.npy").exists():
                    raise FileNotFoundError(
                        f"Missing {name}_{part}.npy in {directory}. A split folder "
                        "holds train_x.npy, train_y.npy, test_x.npy, test_y.npy, "
                        "optionally val_x.npy and val_y.npy, and an optional "
                        "metadata.json."
                    )
        xs = [np.load(directory / f"{n}_x.npy", allow_pickle=False) for n in names]
        ys = [np.load(directory / f"{n}_y.npy", allow_pickle=False) for n in names]
        meta_file = directory / "metadata.json"
        stored = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        metadata = [
            pd.DataFrame.from_records(stored[n]) if stored.get(n) else None
            for n in names
        ]
        # Records map to rows by position, so a count mismatch would shift them.
        for name, x, m in zip(names, xs, metadata, strict=True):
            if m is not None and len(m) != len(x):
                raise ValueError(
                    f"metadata.json holds {len(m)} '{name}' records for "
                    f"{len(x)} rows of {name}_x.npy in {directory}."
                )

        encoder = _resolve_encoder(encoder)
        # Stacking follows the stored label layout, not the encoder: rows stay rows
        # (multi-hot) and scalars stay scalars.
        encoder.fit(np.vstack(ys) if ys[0].ndim == 2 else np.concatenate(ys))
        logger.info("Label classes (index -> name): %s", _class_name_map(encoder))

        # Same target contract as _split_dataset.
        splits = [
            (x, _encoded_targets(encoder, y), m)
            for x, y, m in zip(xs, ys, metadata, strict=True)
        ]
        self._splits = splits
        self._encoder = encoder
        return splits, encoder
