"""Dataset classes: ``UcrUeaDataset``, ``LocalDataset``, ``SyntheticDataset``."""

import inspect
import logging
import math
from abc import ABC, abstractmethod
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sktime.datasets import load_UCR_UEA_dataset

from .._domains import Domain
from .._random import DEFAULT_SEED, resolve_rng
from ..utils.fourier_transforms import _check_fs
from ..utils.utils import _check_option
from .base import (
    DatasetBase,
    Layout,
    SampleStrategy,
    SeriesPosition,
    _ensure_bct,
    _stratified_or_random,
    assemble_splits,
    fit_label_encoder,
    handle_missing,
)
from .data_loaders import _load_numpy

logger = logging.getLogger(__name__)


def _powerset(items: tuple | list) -> list[tuple]:
    """
    Return all ``2 ** n`` subsets of *items*, ordered by size then by value.

    Parameters
    ----------
    items : tuple or list
        The elements to combine.

    Returns
    -------
    list of tuple
        The subsets, starting with the empty one.
    """
    return [
        combination
        for size in range(len(items) + 1)
        for combination in combinations(items, size)
    ]


def _pad_variable_length(cases: list[np.ndarray]) -> np.ndarray:
    """
    Right-pad a list of ``(C, T_i)`` cases with zeros to one ``(B, C, T)`` array.

    Parameters
    ----------
    cases : list of np.ndarray
        One ``(n_channels, length)`` array per case; lengths may differ.

    Returns
    -------
    np.ndarray
        Array of shape ``(n_samples, n_channels, max_length)``, dtype ``float32``.
    """
    max_len = max(case.shape[1] for case in cases)
    result = np.zeros((len(cases), cases[0].shape[0], max_len), dtype=np.float32)
    for i, case in enumerate(cases):
        result[i, :, : case.shape[1]] = case
    return result


class UcrUeaDataset(DatasetBase):
    """Download from the UCR/UEA archive and load raw (unsplit) data."""

    def __init__(
        self,
        name: str,
        cache_dir: Path | None = None,
        download: bool = True,
        pad_series: bool = False,
        max_samples: int | None = None,
        sample_strategy: SampleStrategy = "random",
        max_series_length: int | None = None,
        series_position: SeriesPosition = "first",
        sampling_rate: float | None = None,
    ) -> None:
        """
        Instantiate a UCR/UEA dataset.

        Parameters
        ----------
        name : str
            Official UCR/UEA dataset name, e.g. ``"ECG5000"``.
        cache_dir : Path | None
            Passed to sktime as ``extract_path``.  sktime stores the downloaded
            ``.ts`` files under ``cache_dir/{name}/`` and reuses them on
            subsequent calls.  If ``None``, sktime falls back to its default
            cache inside the package directory (lost on env recreation).
        download : bool
            If ``False``, raise :class:`FileNotFoundError` when the dataset is not
            found in *cache_dir* instead of downloading.
        pad_series : bool
            If ``True``, variable-length datasets are zero-padded to the length
            of the longest series before returning.  If ``False`` (default), a
            :class:`ValueError` is raised for variable-length data.
        max_samples : int | None
            Subsample to at most this many samples in total before padding.
            Prevents OOM on very large datasets.  Under
            ``use_predefined_splits`` the TRAIN and TEST files keep shares in
            their proportions.  See :class:`DatasetBase` for details.
        sample_strategy : str
            How to select the subset: ``"random"``, ``"first"``, ``"last"``, or
            ``"stratified"``.  See :class:`DatasetBase` for details.
        max_series_length : int | None
            Truncate series to at most this many timesteps.  Applied before
            padding for variable-length datasets.
        series_position : str
            Which end to retain: ``"first"`` or ``"last"``.
        sampling_rate : float, optional
            Sampling rate in Hz; the archive does not record one. See
            :attr:`DatasetBase.sampling_rate`.
        """
        super().__init__(
            max_samples=max_samples,
            sample_strategy=sample_strategy,
            max_series_length=max_series_length,
            series_position=series_position,
        )
        self.sampling_rate = _check_fs(sampling_rate, "sampling_rate")
        self.name = name
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.download = download
        self.pad_series = pad_series

    def _read_archive(self, split: str | None) -> tuple:
        """
        Read one archive file, or both pooled, without restricting it.

        Parameters
        ----------
        split : str or None
            ``"TRAIN"``, ``"TEST"``, or ``None`` for both files pooled.

        Returns
        -------
        tuple
            ``(cases, labels)``: *cases* is a ``(n, C, T)`` array, or for
            variable-length data a list of ``(T_i, C)`` frames, still unpadded so
            the rows can be restricted before padding.

        Raises
        ------
        FileNotFoundError
            If ``download=False`` and the ``.ts`` files are not in ``cache_dir``.
        ValueError
            If the series differ in length and ``pad_series=False``.
        """
        extract_path = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(exist_ok=True, parents=True)
            extract_path = self.cache_dir.absolute()

        if not self.download:
            if extract_path is None:
                raise FileNotFoundError(
                    f"Dataset '{self.name}': download=False but no cache_dir provided."
                )
            ts_dir = self.cache_dir / self.name
            if not ts_dir.exists() or not any(ts_dir.glob("*.ts")):
                raise FileNotFoundError(
                    f"Dataset '{self.name}' not found in cache ({ts_dir}) "
                    "and download=False."
                )

        logger.info(
            "Loading UCR/UEA dataset '%s' (%s) via sktime…", self.name, split or "full"
        )
        kwargs = {"name": self.name, "split": split, "return_X_y": True}
        try:
            data, labels = load_UCR_UEA_dataset(
                **kwargs, return_type="numpy3d", extract_path=extract_path
            )
        except ValueError as exc:
            if "same shape" not in str(exc):
                raise
            if not self.pad_series:
                raise ValueError(
                    f"Dataset '{self.name}' contains variable-length time series "
                    "and cannot be converted to a fixed-shape array.  Set "
                    "pad_series=True to zero-pad all series to the maximum "
                    "length."
                ) from exc
            # Leave the except block first: its traceback holds sktime's parsed
            # data, which would otherwise stay alive through the second read.
            data = None
        if data is None:
            data, labels = load_UCR_UEA_dataset(
                **kwargs, return_type="df-list", extract_path=extract_path
            )
        return data, np.asarray(labels)

    def _finish_archive(
        self, cases: np.ndarray | list, labels: np.ndarray, idx: np.ndarray, part: str
    ) -> tuple:
        """
        Keep the rows *idx* of one read, truncate them and pad variable lengths.

        Parameters
        ----------
        cases : np.ndarray or list
            What :meth:`_read_archive` returned.
        labels : np.ndarray
            Labels of all rows of *cases*.
        idx : np.ndarray
            Rows to keep, from :meth:`~DatasetBase._select_max_samples`.
        part : str
            Name of the read, for the log.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(data, labels)`` with shape ``(n, C, T)`` and ``(n,)``.
        """
        if isinstance(cases, np.ndarray):
            data = self._restrict_length_numpy(cases[idx])
        else:
            logger.info(
                "Dataset '%s' (%s) has variable-length series; zero-padding to "
                "max length.",
                self.name,
                part,
            )
            # Restricted before padding, so padding cannot run out of memory.
            # Each frame is (T_i, C); transpose to (C, T_i).
            arrays = [cases[i].to_numpy().T for i in idx]
            t = self._max_series_length
            if t is not None:
                last = self._series_position == "last"
                arrays = [a[:, -t:] if last else a[:, :t] for a in arrays]
            data = _pad_variable_length(arrays)
        logger.info("Loaded '%s' (%s): %d samples", self.name, part, len(data))
        return data, labels[idx]

    def load(self) -> tuple:
        """
        Load raw data from the UCR/UEA archive via sktime.

        sktime downloads and caches the ``.ts`` files under ``cache_dir``
        (passed as ``extract_path``).  Restrictions (``max_samples``,
        ``max_series_length``) are applied after loading.  The caller
        (``split()``) saves the processed train / val / test arrays to the
        split cache.
        """
        rng = resolve_rng(DEFAULT_SEED, self._split_rng)
        cases, labels = self._read_archive(None)
        (idx,) = self._select_max_samples([labels], rng)
        data, labels_arr = self._finish_archive(cases, labels, idx, "full")
        return data, pd.Series(labels_arr), None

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
        Load and split the dataset.

        When *use_predefined_splits* is ``True``, loads the official
        ``_TRAIN.ts`` and ``_TEST.ts`` files directly and ignores
        ``train_split``, ``val_split``, and ``stratify``.  ``max_samples`` is
        then the total over both files, each keeping its proportional share
        (``sample_strategy`` applies within each file), so the rows are a
        subset of the official partition.  No validation set
        is produced, and passing a non-default value for any of the three is
        reported rather than silently dropped.  It defaults to ``False``
        because the archive partition has no validation split, so selecting it
        would silently void the fractions a caller asked for and leave early
        stopping monitoring training loss.

        Otherwise delegates to :meth:`DatasetBase.split` for random /
        stratified splitting.
        """
        if not use_predefined_splits:
            return super().split(
                train_split=train_split,
                val_split=val_split,
                random_state=random_state,
                encoder=encoder,
                impute_missing=impute_missing,
                rng=rng,
                stratify=stratify,
            )

        self._report_ignored_split_args(train_split, val_split, stratify)

        rng = resolve_rng(random_state, rng)
        train, test = self._read_archive("TRAIN"), self._read_archive("TEST")
        # max_samples is the total; each file keeps its proportional share.
        idx_train, idx_test = self._select_max_samples([train[1], test[1]], rng)
        data_train, labels_train = self._finish_archive(*train, idx_train, "TRAIN")
        data_test, labels_test = self._finish_archive(*test, idx_test, "TEST")

        # Imputed per file, before the common-length pad adds zeros.
        data_train = handle_missing(data_train, impute_missing, "TRAIN split")
        data_test = handle_missing(data_test, impute_missing, "TEST split")

        # Each file of a ragged set is padded to its own longest series; pad both
        # to the longer one so train and test share T.
        t = max(data_train.shape[2], data_test.shape[2])
        data = np.concatenate(
            [
                np.pad(x, ((0, 0), (0, 0), (0, t - x.shape[2])))
                for x in (data_train, data_test)
            ]
        )
        # Fit encoder on union of both splits so all classes are represented
        encoder, targets = fit_label_encoder(
            np.concatenate([labels_train, labels_test]), encoder
        )
        n_train, n = len(data_train), len(data)
        self._splits = assemble_splits(
            data, targets, None, [np.arange(n_train), np.arange(n_train, n)]
        )
        self._encoder = encoder

        logger.info("Predefined TRAIN split shape: %s", self._splits[0][0].shape)
        logger.info("Predefined TEST split shape: %s", self._splits[1][0].shape)
        return self._splits, self._encoder

    def _report_ignored_split_args(
        self, train_split: float, val_split: float, stratify: bool
    ) -> None:
        """
        Warn when split arguments are passed that the archive partition ignores.

        Silently dropping them leaves a user editing ``val_split`` with no
        effect and no explanation - and the validation set they asked for is
        the one that decides whether early stopping monitors validation or
        training loss, so the consequence is worth stating rather than
        inferring.

        Parameters
        ----------
        train_split : float
            The requested training fraction.
        val_split : float
            The requested validation fraction.
        stratify : bool
            Whether stratified splitting was requested.
        """
        ignored = []
        if not math.isclose(train_split, 0.8, abs_tol=1e-9):
            ignored.append(f"train_split={train_split:.4g}")
        # Compared against zero rather than against this argument's default:
        # any non-zero fraction is unachievable on this path, inherited or
        # stated, and the default is 0.1.
        if not math.isclose(val_split, 0.0, abs_tol=1e-9):
            ignored.append(f"val_split={val_split:.4g}")
        if not stratify:
            ignored.append("stratify=False")
        if not ignored:
            return

        logger.warning(
            "'%s' uses the archive's own TRAIN/TEST partition, so %s %s ignored "
            "and no validation set is produced - early stopping will monitor "
            "training loss. Set use_predefined_splits=False to split the pooled "
            "data by these fractions instead.",
            self.name,
            ", ".join(ignored),
            "is" if len(ignored) == 1 else "are",
        )


class LocalDataset(DatasetBase):
    """
    Load a single-file dataset from a local directory.

    The directory must contain one ``data*.npy`` file and one ``label*.json``
    file (unsplit layout).  For pre-split local data (``train_x.npy``,
    ``train_y.npy``, ``test_x.npy``, ...), use
    :meth:`~xai4tsc.data.DatasetBase.load_saved_splits` directly.

    ``data*.npy`` is memory-mapped: :meth:`load` returns a read-only
    :class:`numpy.memmap`, and :meth:`~xai4tsc.data.DatasetBase.split` reads only
    the rows of each split, so peak memory is about the size of the splits rather
    than the file plus the splits. Each split is cast to float32, so a float32
    file is the cheap case; a float64 file is read at double size per split.
    """

    def __init__(
        self,
        path: str | Path,
        name: str,
        layout: Layout = "bct",
        data_domain: str | Domain = "time",
        max_samples: int | None = None,
        sample_strategy: SampleStrategy = "random",
        max_series_length: int | None = None,
        series_position: SeriesPosition = "first",
        sampling_rate: float | None = None,
    ) -> None:
        """
        Instantiate a local dataset.

        Parameters
        ----------
        path : str | Path
            Path to the directory containing ``data*.npy`` and ``label*.json``.
        name : str
            Human-readable identifier used for logging and cache-key generation.
            Required because paths may differ across machines.
        layout : str
            Axis order of the stored array: ``"bct"`` (default) keeps it as
            ``(B, C, T)``, ``"btc"`` transposes it from ``(B, T, C)``.
        data_domain : str or Domain
            Signal domain the stored arrays are expressed in: ``"time"`` (default),
            ``"frequency"`` or ``"time_frequency"``. Only the user knows this about
            a file, it is set downstream as the model-native domain (see
            :class:`~xai4tsc.data.DatasetBase`). Non-time data must still be real
            ``float32``, e.g. magnitude spectra, not complex coefficients.
        max_samples : int | None
            Subsample to at most this many samples.  See :class:`DatasetBase`.
        sample_strategy : str
            Selection strategy: ``"random"``, ``"first"``, ``"last"``, or
            ``"stratified"``.  See :class:`DatasetBase`.
        max_series_length : int | None
            Truncate series to at most this many timesteps.
        series_position : str
            Which end to retain: ``"first"`` or ``"last"``.
        sampling_rate : float, optional
            Sampling rate in Hz of the stored series. See
            :attr:`DatasetBase.sampling_rate`.
        """
        super().__init__(
            max_samples=max_samples,
            sample_strategy=sample_strategy,
            max_series_length=max_series_length,
            series_position=series_position,
        )
        self.path = Path(path)
        self.name = name
        self.sampling_rate = _check_fs(sampling_rate, "sampling_rate")
        self.layout = _check_option("layout", layout, Layout)
        self.data_domain = Domain(data_domain)

    def load(self) -> tuple:
        """
        Load raw data from the local directory.

        Returns
        -------
        tuple
            ``(data, labels, metadata)`` with data a read-only
            :class:`numpy.memmap` in ``(B, C, T)`` layout. It reads from the
            file: in-place writes raise, and overwriting or deleting
            ``data*.npy`` while it is in use crashes the process on the next
            read. Take ``np.array(data)`` for an independent, writable copy.
        """
        data, labels, metadata = _load_numpy(self.path)
        # Local data only: UCR/UEA data is already (B, C, T).
        data = _ensure_bct(data, self.layout)
        logger.info("Loaded local dataset '%s' — %d samples", self.name, len(data))
        return data, labels, metadata


class SyntheticDataset(DatasetBase, ABC):
    """
    Base class for programmatically generated datasets.

    Subclasses implement :meth:`generate_dataset` (pure, deterministic given the
    constructor's ``seed`` + parameters). :meth:`load` generates the dataset
    afresh on every call; nothing is persisted.

    **Metadata convention:** one row per sample, index-aligned with ``data`` in
    the same order. For ground-truth localization datasets it carries the
    discriminative regions keyed **per class** (``ground_truth``) plus distractors
    (``non_discriminative``); see the package data conventions.

    Example::

        class GaussianDataset(SyntheticDataset):
            def generate_dataset(self):
                rng = np.random.default_rng(self.seed)
                data = rng.standard_normal((self.n_samples, 1, self.length))
                labels = rng.integers(0, self.n_classes, self.n_samples)
                return data.astype("float32"), labels, None
    """

    def __init__(
        self,
        name: str,
        seed: int = DEFAULT_SEED,
        max_samples: int | None = None,
        sample_strategy: SampleStrategy = "random",
        max_series_length: int | None = None,
        series_position: SeriesPosition = "first",
    ) -> None:
        """
        Store identity and generation seed.

        Parameters
        ----------
        name : str
            Dataset identifier (also the registry key).
        seed : int
            Seed for deterministic generation.
        max_samples, sample_strategy, max_series_length, series_position
            Restriction parameters forwarded to :class:`DatasetBase`.
        """
        super().__init__(
            max_samples=max_samples,
            sample_strategy=sample_strategy,
            max_series_length=max_series_length,
            series_position=series_position,
        )
        self.name = name
        self.seed = seed

    @abstractmethod
    def generate_dataset(self) -> tuple:
        """
        Generate and return ``(data, labels, metadata)`` — deterministic.

        ``data`` is ``(B, C, T)`` float32; ``labels`` is ``(B,)`` integer or
        ``(B, n_attrs)`` multi-hot (collapsed to class indices by the
        ``multihot`` encoder); ``metadata`` is the per-sample DataFrame (or
        ``None``).
        """

    def load(self) -> tuple:
        """
        Return raw ``(data, labels, metadata)``, generated afresh.

        Returns
        -------
        tuple
            The output of :meth:`generate_dataset`.
        """
        return self.generate_dataset()


class SynthMultilabelFreqDataset(SyntheticDataset):
    """
    Multi-label synthetic dataset with time-frequency ground-truth explanations.

    Each sample is a sum of sinusoidal bursts. A multi-hot label marks which
    discriminative frequencies are present: frequency ``k`` of
    ``discriminative_frequencies`` contributes a burst of
    ``frequency_window_length`` samples at a random time window, and the classes
    are the power set of those frequencies (3 frequencies give 8 classes).
    Non-discriminative distractor sinusoids are added at other frequencies, some
    spanning the whole series and some windowed, so the discriminative signal has
    to be localized in both time and frequency to be found.

    Per-sample metadata records the discriminative regions under ``ground_truth``
    and the distractors under ``non_discriminative``, which makes this dataset a
    ground truth for the localization metrics (e.g. ``Time-Frequency AUC``).
    Regions are stored as the plain mappings that survive the JSON round-trip of
    :meth:`~xai4tsc.data.base.DatasetBase.save_splits`, with the singular
    ``channel`` / ``freq`` / ``phase`` keys;
    :meth:`~xai4tsc.evaluation._ground_truth.GroundTruthRegion.from_mapping`
    parses them.

    Region frequencies are recorded in Hz, as the source dataset writes them, and
    every metadata row carries the ``sampling_rate`` they are relative to.

    The dataset owns its own train / test / val partition - the source
    repository's two-stage stratified split, seeded by ``seed`` - so the
    ``train_split`` and ``val_split`` arguments of :meth:`split` are not used.
    Configure the partition with ``train_ratio`` and ``test_ratio`` instead.

    Notes
    -----
    Adapted from the reference implementation at
    https://github.com/TimeXAIgroup/multilabel-ts-xai-benchmark
    (``data/benchmark.py``, ``generate_dataset.py``, ``utils.py``), MIT licensed,
    Copyright (c) 2026 TimeXAIgroup; see ``THIRD_PARTY_LICENSES.md``.

    References
    ----------
    J. Fischer, N. Gumpfer, T. Papenbrock, and J. Hannig, "A Synthetic Multi-Label
    Time Series Classification Dataset with Time-Frequency Ground-Truth Explanation
    for Evaluating Explainable Artificial Intelligence Methods", SSRN preprint
    7389286. Dataset: https://doi.org/10.5281/zenodo.20744119
    """

    data_domain: Domain = Domain.TIME
    """Raw series: the discriminative features are frequencies localized in time,
    but the arrays themselves are time-domain ``(B, 1, T)`` ``float32``."""

    def __init__(
        self,
        name: str = "Synth_Multilabel_Freq",
        seed: int = 42,
        sample_length: int = 500,
        sampling_rate: int = 100,
        discriminative_frequencies: tuple[int, ...] = (7, 19, 37),
        frequency_window_length: int = 150,
        num_samples_per_pattern: int = 500,
        overlap_min: float = 0.25,
        overlap_max: float = 0.5,
        noise_std: float = 0.1,
        sin_amplitude: float = 1.0,
        num_full_distractions: int = 3,
        num_window_distractions: int = 3,
        train_ratio: float = 0.7,
        test_ratio: float = 0.15,
        max_samples: int | None = None,
        sample_strategy: SampleStrategy = "random",
        max_series_length: int | None = None,
        series_position: SeriesPosition = "first",
    ) -> None:
        """
        Configure the generator and the partition.

        The defaults are the source repository's, and reproduce its published
        dataset exactly: 4000 samples of length 500 at 100 Hz, split 2800/600/600.

        Parameters
        ----------
        name : str
            Dataset identifier (also the registry key).
        seed : int
            Seed for generation and for the partition, as the source repository
            uses one seed for both.
        sample_length : int
            Number of timesteps per sample.
        sampling_rate : int
            Sampling rate in Hz. Sets the time axis and the Nyquist frequency that
            bounds the distractor pool.
        discriminative_frequencies : tuple of int
            Frequencies in Hz whose presence or absence defines the label bits.
            All must lie below the Nyquist frequency.
        frequency_window_length : int
            Length in samples of each discriminative burst.
        num_samples_per_pattern : int
            Samples generated per class pattern; the total is this times
            ``2 ** len(discriminative_frequencies)``.
        overlap_min : float
            Minimum fractional overlap between consecutive discriminative bursts.
        overlap_max : float
            Maximum fractional overlap between consecutive discriminative bursts.
        noise_std : float
            Standard deviation of the additive Gaussian background noise.
        sin_amplitude : float
            Amplitude of every sinusoidal component, discriminative or distractor.
        num_full_distractions : int
            Distractor sinusoids spanning the whole sample.
        num_window_distractions : int
            Distractor sinusoids placed in random windows of
            ``frequency_window_length``. These are placed independently, so they
            are not subject to the overlap bounds.
        train_ratio : float
            Fraction of samples in the training split.
        test_ratio : float
            Fraction of samples in the test split; validation takes the remainder.
        max_samples, sample_strategy, max_series_length, series_position
            Restriction parameters forwarded to
            :class:`~xai4tsc.data.base.DatasetBase`. A sample restriction is
            applied before the partition, so it changes which rows each split
            holds.

        Raises
        ------
        ValueError
            If a burst is longer than a sample, a discriminative frequency is not
            below the Nyquist frequency, the distractor pool cannot supply the
            requested number of distinct distractors, or the split ratios do not
            leave a positive validation fraction.
        """
        super().__init__(
            name=name,
            seed=seed,
            max_samples=max_samples,
            sample_strategy=sample_strategy,
            max_series_length=max_series_length,
            series_position=series_position,
        )
        if frequency_window_length > sample_length:
            raise ValueError(
                f"frequency_window_length ({frequency_window_length}) must not "
                f"exceed sample_length ({sample_length})."
            )
        nyquist = int(sampling_rate / 2)
        out_of_band = [f for f in discriminative_frequencies if not 0 < f < nyquist]
        if out_of_band:
            raise ValueError(
                f"discriminative_frequencies {out_of_band} are not below the "
                f"Nyquist frequency ({nyquist} Hz) of sampling_rate "
                f"{sampling_rate}."
            )
        pool_size = len(
            [f for f in range(1, nyquist) if f not in discriminative_frequencies]
        )
        needed = max(num_full_distractions, num_window_distractions)
        if needed > pool_size:
            raise ValueError(
                f"{needed} distinct distractors requested but only {pool_size} "
                f"non-discriminative frequencies exist below {nyquist} Hz."
            )
        if not 0 < train_ratio < 1 or not 0 < test_ratio < 1:
            raise ValueError(
                f"train_ratio ({train_ratio}) and test_ratio ({test_ratio}) must "
                "each lie strictly between 0 and 1."
            )
        if train_ratio + test_ratio >= 1:
            raise ValueError(
                f"train_ratio ({train_ratio}) + test_ratio ({test_ratio}) must be "
                "below 1 so the validation split is non-empty."
            )
        self.sample_length = sample_length
        self.sampling_rate = sampling_rate
        self.discriminative_frequencies = tuple(discriminative_frequencies)
        self.frequency_window_length = frequency_window_length
        self.num_samples_per_pattern = num_samples_per_pattern
        self.overlap_min = overlap_min
        self.overlap_max = overlap_max
        self.noise_std = noise_std
        self.sin_amplitude = sin_amplitude
        self.num_full_distractions = num_full_distractions
        self.num_window_distractions = num_window_distractions
        self.train_ratio = train_ratio
        self.test_ratio = test_ratio

    # ── Generation ─────────────────────────────────────────────────────────────

    @property
    def nyquist_frequency(self) -> int:
        """Highest representable frequency in Hz, bounding the distractor pool."""
        return int(self.sampling_rate / 2)

    @property
    def distractor_pool(self) -> np.ndarray:
        """Integer frequencies in Hz available to distractors, in ascending order."""
        return np.array(
            [
                f
                for f in range(1, self.nyquist_frequency)
                if f not in self.discriminative_frequencies
            ]
        )

    def generate_dataset(self) -> tuple:
        """
        Generate the whole dataset, unsplit.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, pd.DataFrame]
            ``(data, labels, metadata)`` where *data* is ``(B, 1, T)`` float32,
            *labels* is ``(B, n_frequencies)`` multi-hot and *metadata* holds one
            row per sample with ``ground_truth``, ``non_discriminative`` and
            ``sampling_rate``.
        """
        rng = np.random.default_rng(self.seed)
        time_axis = np.arange(self.sample_length) / self.sampling_rate
        pool = self.distractor_pool

        # First pass: draw every sample's regions. The signals are synthesised only
        # afterwards, so the noise stream sits entirely downstream of this one.
        labels, metadata = [], []
        for pattern in _powerset(self.discriminative_frequencies):
            label = [int(f in pattern) for f in self.discriminative_frequencies]
            active = np.array(pattern)
            for _ in range(self.num_samples_per_pattern):
                labels.append(label)
                if len(active) > 1:
                    rng.shuffle(active)
                metadata.append(
                    {
                        "ground_truth": self._draw_bursts(rng, active),
                        "non_discriminative": self._draw_distractors(rng, pool),
                        "sampling_rate": self.sampling_rate,
                    }
                )

        # Second pass: synthesise each signal from the regions already drawn.
        data = np.stack([self._make_sample(rng, row, time_axis) for row in metadata])
        logger.info(
            "Generated %d samples of length %d at %d Hz (%d classes).",
            len(labels),
            self.sample_length,
            self.sampling_rate,
            2 ** len(self.discriminative_frequencies),
        )
        return (
            data[:, None, :],
            np.array(labels, dtype=np.int64),
            pd.DataFrame(metadata),
        )

    def _draw_bursts(self, rng: np.random.Generator, freqs: np.ndarray) -> list[dict]:
        """
        Draw one discriminative region per frequency in *freqs*.

        Parameters
        ----------
        rng : np.random.Generator
            The generation stream.
        freqs : np.ndarray
            Active discriminative frequencies in Hz, already shuffled so that the
            earliest window is not always the lowest frequency.

        Returns
        -------
        list of dict
            One region mapping per frequency, ordered by window position.
        """
        windows = self._place_windows(rng, len(freqs))
        return [
            {
                "channel": 0,
                "pos": start,
                "len": stop - start,
                "freq": int(freq),
                "phase": float(rng.uniform(0, 2 * np.pi)),
            }
            for freq, (start, stop) in zip(freqs, windows, strict=True)
        ]

    def _draw_distractors(
        self, rng: np.random.Generator, pool: np.ndarray
    ) -> list[dict]:
        """
        Draw the non-discriminative components: full-length first, then windowed.

        The two groups are drawn without replacement independently, so one
        frequency may appear once in each group of the same sample.

        Parameters
        ----------
        rng : np.random.Generator
            The generation stream.
        pool : np.ndarray
            Candidate frequencies in Hz, excluding the discriminative ones.

        Returns
        -------
        list of dict
            Region mappings for the full-length then the windowed distractors.
        """
        full = rng.choice(pool, size=self.num_full_distractions, replace=False)
        regions = [
            {
                "channel": 0,
                "pos": 0,
                "len": self.sample_length,
                "freq": int(freq),
                "phase": float(rng.uniform(0, 2 * np.pi)),
            }
            for freq in full
        ]
        windowed = rng.choice(pool, size=self.num_window_distractions, replace=False)
        # Placed one at a time, so these are exempt from the overlap bounds that
        # apply between consecutive discriminative bursts.
        windows = [self._place_windows(rng, 1)[0] for _ in windowed]
        regions += [
            {
                "channel": 0,
                "pos": start,
                "len": stop - start,
                "freq": int(freq),
                "phase": float(rng.uniform(0, 2 * np.pi)),
            }
            for freq, (start, stop) in zip(windowed, windows, strict=True)
        ]
        return regions

    def _place_windows(
        self, rng: np.random.Generator, num_windows: int
    ) -> list[tuple[int, int]]:
        """
        Return ``(start, stop)`` for *num_windows* windows placed in the series.

        A single window is placed uniformly. Two or more are placed as one chain:
        a hop is drawn per adjacent pair so consecutive windows overlap by between
        ``overlap_min`` and ``overlap_max`` of their length, and the whole chain is
        then shifted to a uniformly drawn offset. Only consecutive windows are
        constrained, so with three windows the first and last never overlap.

        Parameters
        ----------
        rng : np.random.Generator
            The generation stream.
        num_windows : int
            How many windows to place; ``0`` draws nothing and returns an empty
            list.

        Returns
        -------
        list of tuple of int
            One ``(start, stop)`` pair per window, ordered in time.
        """
        width = self.frequency_window_length
        if num_windows == 0:
            return []
        if num_windows == 1:
            start = int(rng.integers(0, max(1, self.sample_length - width + 1)))
            return [(start, start + width)]

        hop_min = max(1, int(width * (1 - self.overlap_max)))
        hop_max = max(hop_min, int(width * (1 - self.overlap_min)))
        hops = rng.integers(hop_min, hop_max + 1, size=num_windows - 1)

        span = int(hops.sum()) + width
        if span > self.sample_length:
            # The chain does not fit: shrink the hops proportionally, which tightens
            # the overlap past overlap_max rather than dropping a window.
            scale = (self.sample_length - width) / max(1, int(hops.sum()))
            hops = np.maximum(1, (hops * scale)).astype(int)
            span = int(hops.sum()) + width

        offset = int(rng.integers(0, max(1, self.sample_length - span + 1)))
        starts = [offset] + [
            offset + int(hops[:k].sum()) for k in range(1, num_windows)
        ]
        return [(start, start + width) for start in starts]

    def _make_sample(
        self, rng: np.random.Generator, row: dict, time_axis: np.ndarray
    ) -> np.ndarray:
        """
        Synthesise one signal from the regions already recorded for it.

        Every component is a slice of a sinusoid evaluated on absolute time, so a
        region's ``phase`` is its phase at ``t=0`` rather than at the window onset,
        and the envelope is rectangular.

        Parameters
        ----------
        rng : np.random.Generator
            The generation stream; one noise draw is taken per sample.
        row : dict
            One metadata row, holding ``ground_truth`` and ``non_discriminative``.
        time_axis : np.ndarray
            ``arange(sample_length) / sampling_rate``, in seconds.

        Returns
        -------
        np.ndarray
            The signal, ``(sample_length,)`` float32.
        """
        signal = rng.normal(0, self.noise_std, self.sample_length).astype(np.float32)
        regions = row["ground_truth"] + row["non_discriminative"]
        for region in regions:
            start = region["pos"]
            stop = min(start + region["len"], self.sample_length)
            signal[start:stop] += self.sin_amplitude * np.sin(
                2 * np.pi * region["freq"] * time_axis[start:stop] + region["phase"]
            )
        return signal

    # ── Splitting ──────────────────────────────────────────────────────────────

    def split(
        self,
        train_split: float = 0.8,
        val_split: float = 0.1,
        random_state: int | None = DEFAULT_SEED,
        encoder: object | None = None,
        impute_missing: bool = False,
        rng: np.random.Generator | None = None,
        stratify: bool = True,
        use_predefined_splits: bool = True,
    ) -> tuple:
        """
        Generate and split, by this dataset's own partition.

        With *use_predefined_splits* (the default), the partition is the source
        repository's: two chained stratified ``train_test_split`` calls seeded by
        this dataset's ``seed``, giving ``train_ratio`` / ``test_ratio`` /
        remainder. It is then a property of the dataset rather than of the run, so
        re-running returns the same rows and the published dataset is reproduced.

        Set it to ``False`` for the framework's ordinary splitting, which honours
        ``train_split`` / ``val_split`` / ``stratify`` like any other dataset. The
        ground-truth regions are scoped to their classes on both paths.

        Parameters
        ----------
        train_split : float
            Fraction of samples for training. Ignored under
            *use_predefined_splits*, where the partition comes from
            ``train_ratio``; a value set away from the default is reported.
        val_split : float
            Fraction of samples for validation. Ignored under
            *use_predefined_splits*, where it is
            ``1 - train_ratio - test_ratio``; a value set away from the default
            is reported.
        random_state : int or None
            Seeds the sample restriction only. The partition uses the dataset's
            own ``seed``. Under *use_predefined_splits*, ``max_samples`` is the
            total over the partition's parts, each keeping its proportional share
            (``sample_strategy`` applies within each part), so the rows are a
            subset of the published partition.
        encoder : object, optional
            An sklearn-style target encoder.
            :class:`~xai4tsc.data.base.MultiHotLabelEncoder` (one output per
            frequency) or :class:`~xai4tsc.data.base.PowersetLabelEncoder` (one
            class per combination) both fit this dataset's multi-hot labels, and
            either lets a region be scoped to the classes it discriminates.
        impute_missing : bool
            Accepted for signature parity. Generated data holds no NaN, so there
            is nothing to impute.
        rng : np.random.Generator or None
            Shared generator for the sample restriction; overrides *random_state*.
        stratify : bool
            Stratify the splits by class. Ignored under *use_predefined_splits*,
            where the partition is stratified by class combination by
            construction; ``False`` is reported.
        use_predefined_splits : bool
            Use this dataset's own partition, the default here because that
            partition is part of the published dataset this generator reproduces
            and it already yields a validation split, so nothing is lost by
            preferring it.

        Returns
        -------
        tuple[list, encoder]
            ``(splits, fitted_encoder)`` where *splits* is a list of
            ``(X, y, metadata)`` tuples in order ``[train, test, val]``.
        """
        if not use_predefined_splits:
            splits, encoder = super().split(
                train_split=train_split,
                val_split=val_split,
                random_state=random_state,
                encoder=encoder,
                impute_missing=impute_missing,
                rng=rng,
                stratify=stratify,
            )
            # The base splits the rows but cannot scope the regions: that needs the
            # fitted encoder, which only exists once the labels are encoded.
            self._splits = [
                (x, y, self._scope_metadata(m, encoder)) for x, y, m in splits
            ]
            return self._splits, self._encoder

        self._report_ignored_split_args(train_split, val_split, stratify)
        rng = resolve_rng(random_state, rng)

        self._split_rng = rng
        try:
            data, labels, metadata = self.load()
        finally:
            self._split_rng = None

        labels = np.asarray(labels)
        # Partition first, then keep max_samples in total, each part its share:
        # the rows stay a subset of the published partition.
        parts = self._partition(labels)
        keep = self._select_max_samples([labels[p] for p in parts], rng)
        rows = np.concatenate([p[i] for p, i in zip(parts, keep, strict=True)])
        data, labels = self._restrict_length_numpy(data[rows]), labels[rows]
        if metadata is not None:
            metadata = metadata.iloc[rows].reset_index(drop=True)
        bounds = np.cumsum([len(i) for i in keep])[:-1]

        encoder, targets = fit_label_encoder(labels, encoder)
        splits = assemble_splits(
            data, targets, metadata, np.split(np.arange(len(rows)), bounds)
        )
        splits = [(x, y, self._scope_metadata(m, encoder)) for x, y, m in splits]
        names = ("Training", "Test", "Validation")
        for name, (x, _, _) in zip(names, splits, strict=True):
            logger.info("%s data shape: %s", name, x.shape)
        self._splits, self._encoder = splits, encoder
        return self._splits, self._encoder

    def _restrict_length_numpy(self, data: np.ndarray) -> np.ndarray:
        """
        Truncate the time axis, reporting what it does to the ground truth.

        The regions are positions in the generated series. Truncating it does not
        move them, so a region past the cut now describes signal that is no longer
        there; the masks clip rather than crash, which is exactly what makes this
        worth saying out loud. It lives here rather than in :meth:`split` so both
        partitions report it.

        Parameters
        ----------
        data : np.ndarray
            Full ``(B, C, T)`` array.

        Returns
        -------
        np.ndarray
            The array, truncated to ``max_series_length`` where that is shorter.
        """
        full_length = data.shape[-1]
        data = super()._restrict_length_numpy(data)
        if data.shape[-1] != full_length:
            logger.warning(
                "'%s' was truncated from %d to %d timesteps, but its ground-truth "
                "regions still describe the full series. Localization metrics will "
                "score against regions that may fall outside the truncated signal.",
                self.name,
                full_length,
                data.shape[-1],
            )
        return data

    def _report_ignored_split_args(
        self, train_split: float, val_split: float, stratify: bool
    ) -> None:
        """
        Warn when split arguments are set that ``use_predefined_splits`` ignores.

        Silently ignoring them would leave a user editing ``train_split`` with no
        effect and no explanation. A value is reported when it differs from
        :meth:`split`'s default, so a call that sets nothing stays quiet, as
        :class:`UcrUeaDataset` does. Unlike there, any validation fraction is
        fine: this partition always yields a validation set.

        Parameters
        ----------
        train_split : float
            The requested training fraction.
        val_split : float
            The requested validation fraction.
        stratify : bool
            Whether stratified splitting was requested.
        """
        defaults = inspect.signature(type(self).split).parameters
        ignored = [
            f"{name}={value:.4g}"
            for name, value in (("train_split", train_split), ("val_split", val_split))
            if not math.isclose(value, defaults[name].default, abs_tol=1e-9)
        ]
        if not stratify:
            ignored.append("stratify=False")
        if not ignored:
            return
        own_val = round(1 - self.train_ratio - self.test_ratio, 10)
        logger.warning(
            "'%s' uses its own partition under use_predefined_splits=True (train "
            "%.4g / test %.4g / val %.4g, from the dataset's train_ratio and "
            "test_ratio), so %s %s ignored. Set use_predefined_splits=False to "
            "split by these fractions instead.",
            self.name,
            self.train_ratio,
            self.test_ratio,
            own_val,
            ", ".join(ignored),
            "is" if len(ignored) == 1 else "are",
        )

    def _partition(self, labels: np.ndarray) -> list[np.ndarray]:
        """
        Return the per-split row indices, in ``[train, test, val]`` order.

        Ported from the source repository: a first stratified split peels off the
        training rows, a second divides what is left into validation and test. The
        stratification key is the string form of the multi-hot row, as there, and
        both calls use this dataset's ``seed``. Sizes are rounded to absolute
        counts before the call, which is what keeps the ratios exact.

        Parameters
        ----------
        labels : np.ndarray
            Multi-hot label rows, one per sample.

        Returns
        -------
        list of np.ndarray
            Train, test and validation row indices.
        """
        indices = np.arange(len(labels))
        keys = [str(row) for row in np.asarray(labels).astype(int)]

        # A small num_samples_per_pattern can leave a combination too rare to
        # stratify; that size is the user's to choose, so warn and split randomly.
        warning = (
            f"Stratified split not possible for '{self.name}' (a class combination "
            "has too few samples); falling back to a random split. Raise "
            "num_samples_per_pattern to stratify."
        )
        train_size = round(self.train_ratio * len(indices))
        train_idx, rest_idx = _stratified_or_random(
            indices, len(indices) - train_size, keys, self.seed, warning
        )
        rest_keys = [keys[i] for i in rest_idx]
        test_size = round(self.test_ratio / (1 - self.train_ratio) * len(rest_idx))
        val_idx, test_idx = _stratified_or_random(
            rest_idx, test_size, rest_keys, self.seed, warning
        )
        return [train_idx, test_idx, val_idx]

    # ── Ground-truth class scoping ─────────────────────────────────────────────

    def load_saved_splits(
        self, directory: Path | str, encoder: object | None = None
    ) -> tuple:
        """
        Load the saved splits and scope each region to the classes it marks.

        Parameters
        ----------
        directory : Path or str
            Directory containing the split files.
        encoder : object, optional
            An sklearn-style target encoder, as in :meth:`split`.

        Returns
        -------
        tuple[list, encoder]
            As :meth:`~xai4tsc.data.base.DatasetBase.load_saved_splits`, with
            ``classes`` added to every ground-truth region.
        """
        splits, encoder = super().load_saved_splits(directory, encoder=encoder)
        scoped = [
            (x, y, self._scope_metadata(metadata, encoder)) for x, y, metadata in splits
        ]
        self._splits = scoped
        return scoped, encoder

    def _scope_metadata(self, metadata: object, encoder: object) -> object:
        """
        Return *metadata* with each ground-truth region scoped to its classes.

        A label bit of this dataset means "the sample contains a burst at
        ``discriminative_frequencies[bit]``", so a region's frequency says which
        bit it belongs to. Under the multi-hot encoding every combination is its
        own class, so a region marks every class whose combination has that bit
        set, and the evaluation side can then score a per-class explanation
        against the regions that actually belong to that class.

        The scoping happens here rather than in the stored files because it
        depends on the label encoding, which is only resolved at load time.

        Parameters
        ----------
        metadata : object
            Per-sample metadata: a ``pd.DataFrame`` or a list of row mappings.
            Anything else is returned unchanged.
        encoder : object
            The fitted label encoder.

        Returns
        -------
        object
            The same form as *metadata*, with ``classes`` added to each region.
            Regions are rebuilt rather than mutated, so the loaded JSON objects
            are left alone.
        """
        classes_for = self._classes_per_frequency(encoder)
        if not classes_for or metadata is None:
            return metadata

        def scope(regions: object) -> object:
            """Add the class scope to every region of one sample."""
            if not isinstance(regions, list):
                return regions
            out = []
            for region in regions:
                if not isinstance(region, dict):
                    out.append(region)
                    continue
                classes = classes_for.get(region.get("freq"))
                out.append({**region, "classes": list(classes)} if classes else region)
            return out

        if isinstance(metadata, pd.DataFrame):
            if "ground_truth" not in metadata:
                return metadata
            scoped = metadata.copy()
            scoped["ground_truth"] = scoped["ground_truth"].map(scope)
            return scoped
        return [
            {**row, "ground_truth": scope(row["ground_truth"])}
            if isinstance(row, dict) and "ground_truth" in row
            else row
            for row in metadata
        ]

    def _classes_per_frequency(self, encoder: object) -> dict[int, tuple[int, ...]]:
        """
        Map each discriminative frequency to the class indices it marks.

        Parameters
        ----------
        encoder : object
            The fitted label encoder; ``classes_`` must hold one multi-hot row per
            class for the mapping to be derivable.

        Returns
        -------
        dict
            ``{frequency: (class_index, ...)}``, or empty when the encoding says
            nothing about which class a frequency discriminates.
        """
        classes = list(getattr(encoder, "classes_", []))
        n_bits = len(self.discriminative_frequencies)
        if not classes:
            return {}

        # Per-output encoding (MultiHotLabelEncoder): one class per label, so a
        # frequency's bit index already IS its class index and the powerset
        # expansion collapses to the identity. This needs its own branch rather
        # than the empty-dict fallback below, which would silently leave every
        # region unscoped and hand each class the union of all of them. The
        # class *names* are irrelevant here - `classes_` may hold "7Hz" rather
        # than 0 - because what a region's scope is matched against is the
        # integer index.
        if all(np.ndim(c) == 0 for c in classes):
            if len(classes) != n_bits:
                return {}
            return {
                freq: (bit,) for bit, freq in enumerate(self.discriminative_frequencies)
            }

        # Powerset encoding (PowersetLabelEncoder): each class is a multi-hot
        # combination, and a frequency marks every combination carrying its bit.
        if any(np.ndim(c) != 1 or len(c) != n_bits for c in classes):
            return {}
        return {
            freq: tuple(
                index for index, combo in enumerate(classes) if int(combo[bit]) == 1
            )
            for bit, freq in enumerate(self.discriminative_frequencies)
        }


# ── Synthetic-dataset registry ──────────────────────────────────────────────────

SYNTHETIC_DATASETS: dict[str, type] = {
    "Synth_Multilabel_Freq": SynthMultilabelFreqDataset,
}
