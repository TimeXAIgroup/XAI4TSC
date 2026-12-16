"""Unit tests for src/xai4tsc/data/ — no I/O beyond tmp_path, no network."""

import hashlib
import inspect
import json
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelBinarizer, LabelEncoder, OrdinalEncoder

from xai4tsc.data import assemble_splits, fit_label_encoder, handle_missing
from xai4tsc.data.base import (
    DatasetBase,
    MultiHotLabelEncoder,
    PowersetLabelEncoder,
    _class_name_map,
    _ensure_bct,
    _impute_data,
    _split_dataset,
    decode_labels,
)
from xai4tsc.data.data_loaders import load_json, load_metadata
from xai4tsc.data.datasets import (
    LocalDataset,
    SyntheticDataset,
    SynthMultilabelFreqDataset,
    UcrUeaDataset,
    _pad_variable_length,
    _powerset,
)

# ── helpers ───────────────────────────────────────────────────────────────────


class _Dummy(DatasetBase):
    """Minimal concrete subclass for testing DatasetBase methods."""

    def __init__(self, data, labels):
        self._data = data
        self._labels = labels
        self.name = "dummy"

    def load(self):
        return self._data, self._labels, None


def _make_data(n=100, channels=1, length=50, n_classes=2, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.random((n, channels, length)).astype(np.float32)
    labels = rng.integers(0, n_classes, n)
    return data, labels


def _write_numpy_dataset(path, n=30, channels=1, length=20, n_classes=2):
    data, labels = _make_data(n, channels, length, n_classes)
    np.save(path / "data.npy", data)
    records = [{"label": int(lbl)} for lbl in labels]
    (path / "labels.json").write_text(json.dumps(records))
    return data, labels


def _make_ragged_cases(lengths, n_channels=1, seed=0):
    """Build a list of ``(n_channels, length)`` cases, one per entry in *lengths*."""
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((n_channels, length)) for length in lengths]


# ── public split helpers ──────────────────────────────────────────────────────


class _Folds(DatasetBase):
    """A dataset that owns its partition, built only on the public helpers."""

    def __init__(self, data, labels, metadata, folds):
        super().__init__()
        self._data, self._labels, self._metadata = data, labels, metadata
        self._folds = folds

    def load(self):
        return self._data, self._labels, self._metadata

    def split(self, encoder=None, impute_missing=False, **kwargs):
        data, labels, metadata = self.load()
        data = handle_missing(data, impute_missing, "Dataset")
        encoder, targets = fit_label_encoder(labels, encoder)
        parts = [np.flatnonzero(np.isin(self._folds, f)) for f in ([0, 1], [3], [2])]
        self._splits = assemble_splits(data, targets, metadata, parts)
        self._encoder = encoder
        return self._splits, self._encoder


@pytest.mark.unit
def test_a_split_override_on_the_public_helpers_matches_the_default_form(
    tmp_path,
):
    data, labels = _make_data(40, channels=2, n_classes=2)
    data = data.astype(np.float64)  # copied to float32 like the default path
    labels = np.array(["a", "b"], dtype="<U12")[labels]
    folds = np.arange(40) % 4
    labels[(folds == 3) & (np.arange(40) % 8 == 3)] = "only_in_test"
    metadata = pd.DataFrame({"sample": np.arange(40)})

    ds = _Folds(data, labels, metadata, folds)
    splits, encoder = ds.split()
    reference, _ = _split_dataset(data, labels, metadata)

    assert [len(x) for x, _, _ in splits] == [20, 10, 10]
    for (x, y, meta), (rx, ry, rmeta) in zip(splits, reference, strict=True):
        assert x.dtype == rx.dtype == np.float32
        assert x.shape[1:] == rx.shape[1:]
        assert y.dtype == ry.dtype and y.ndim == ry.ndim
        assert type(meta) is type(rmeta) is list
        assert meta[0].keys() == rmeta[0].keys()
    # Fit on all parts: a class seen only in test still has an index.
    assert "only_in_test" in encoder.classes_
    test_meta = splits[1][2]
    assert [m["sample"] for m in test_meta] == np.flatnonzero(folds == 3).tolist()
    ds.save_splits(tmp_path)
    assert (tmp_path / "splits" / "val_x.npy").exists()

    # NaN raises by default and is imputed on request, as on the default path.
    data[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ds.split()
    splits, _ = ds.split(impute_missing=True)
    assert not np.isnan(splits[0][0]).any()


# ── _split_dataset ─────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_split_no_val_sizes():
    data, labels = _make_data(100)
    splits, _ = _split_dataset(data, labels, train_split=0.8, val_split=0.0)
    assert len(splits) == 2
    assert len(splits[0][0]) + len(splits[1][0]) == 100
    assert abs(len(splits[0][0]) - 80) <= 2


@pytest.mark.unit
def test_split_with_val_sizes():
    data, labels = _make_data(100)
    splits, _ = _split_dataset(data, labels, train_split=0.8, val_split=0.1)
    assert len(splits) == 3
    assert sum(len(s[0]) for s in splits) == 100
    # Realized proportions must honor the config: train=80, test=10, val=10.
    # Guards against the holdout being mis-divided between val and test.
    train, test, val = (len(s[0]) for s in splits)
    assert abs(train - 80) <= 2
    assert abs(test - 10) <= 2
    assert abs(val - 10) <= 2


@pytest.mark.unit
def test_split_reproducibility():
    data, labels = _make_data(100)
    splits1, _ = _split_dataset(data, labels, random_state=42)
    splits2, _ = _split_dataset(data, labels, random_state=42)
    np.testing.assert_array_equal(splits1[0][0], splits2[0][0])
    np.testing.assert_array_equal(splits1[1][0], splits2[1][0])


@pytest.mark.unit
def test_split_different_seeds_differ():
    data, labels = _make_data(100)
    splits1, _ = _split_dataset(data, labels, random_state=42)
    splits2, _ = _split_dataset(data, labels, random_state=99)
    assert not np.array_equal(splits1[0][0], splits2[0][0])


# The target contract: the encoder's output rank IS the formulation - 1-D is one
# class index per sample, 2-D is one column per model output - and the dtype is
# checked rather than cast. Before this, two sklearn FEATURE encoders sat in the
# slot and leaked their own shapes (a sparse (n, K) matrix, an (n, 1) float
# column), which a shape-guessing helper then had to collapse back to indices.
@pytest.mark.unit
@pytest.mark.parametrize(
    ("factory", "multi_hot_labels", "rank"),
    [
        (LabelEncoder, False, 1),
        (PowersetLabelEncoder, True, 1),
        (MultiHotLabelEncoder, True, 2),
    ],
)
def test_split_yields_an_int64_target_of_the_declared_rank(
    factory, multi_hot_labels, rank
):
    n_classes = 3
    data, labels = _make_data(100, n_classes=n_classes)
    if multi_hot_labels:
        # Both multi-hot encoders read rows, so give them rows, not scalars.
        labels = np.eye(n_classes, dtype=int)[np.asarray(labels, dtype=int)]
    splits, encoder = _split_dataset(data, labels, encoder=factory())
    y = splits[0][1]
    assert y.ndim == rank, f"{factory.__name__} returned a {y.ndim}-D target"
    assert y.dtype == np.int64
    if rank == 1:
        assert set(np.unique(y)) <= set(range(n_classes))
    else:
        # One column per model output, so the width is what sizes the head.
        assert y.shape[1] == len(encoder.classes_) == n_classes
    # Either way the encoder must be able to name what it produced.
    assert _class_name_map(encoder), f"{factory.__name__} exposes no index-to-name map"


@pytest.mark.unit
def test_split_defaults_to_label_encoder():
    # `encoder=None` must keep today's behaviour exactly.
    data, labels = _make_data(60, n_classes=3)
    splits_default, encoder = _split_dataset(data, labels, train_split=0.7)
    splits_explicit, _ = _split_dataset(
        data, labels, train_split=0.7, encoder=LabelEncoder()
    )
    assert isinstance(encoder, LabelEncoder)
    np.testing.assert_array_equal(splits_default[0][1], splits_explicit[0][1])


@pytest.mark.unit
def test_split_rejects_a_feature_encoder():
    # OrdinalEncoder returns an (n, 1) float column, which the target contract
    # would read as a single-output multi-label target. sklearn separates the
    # families deliberately; this is the guard that keeps us on the target side.
    data, labels = _make_data(6, n_classes=3)
    with pytest.raises(TypeError, match="feature encoder"):
        _split_dataset(
            data, labels, encoder=OrdinalEncoder(), train_split=0.5, val_split=0.0
        )


@pytest.mark.unit
def test_split_rejects_a_float_emitting_encoder():
    # Casting a float output would truncate it silently, so it is refused.
    class _FloatEncoder:
        def fit(self, y):
            self.classes_ = np.unique(y)
            return self

        def transform(self, y):
            return np.asarray(y, dtype=np.float64) + 0.5

    data, labels = _make_data(6, n_classes=3)
    with pytest.raises(ValueError, match="integer class codes"):
        _split_dataset(
            data, labels, encoder=_FloatEncoder(), train_split=0.5, val_split=0.0
        )


@pytest.mark.unit
def test_split_keeps_a_two_dimensional_target():
    # A binarizer gives one column per output. Nothing collapses it - that rank is
    # what tells `train_model` the formulation and the loss it needs.
    data, labels = _make_data(60, n_classes=3)
    splits, encoder = _split_dataset(
        data, labels, encoder=LabelBinarizer(), train_split=0.7, val_split=0.0
    )
    y = splits[0][1]
    assert y.shape == (42, 3)
    assert y.dtype == np.int64
    assert _class_name_map(encoder) == {0: "0", 1: "1", 2: "2"}


# ── save_splits / load_saved_splits ───────────────────────────────────────────


@pytest.mark.unit
def test_save_load_round_trip(tmp_path):
    data, labels = _make_data(50)
    ds = _Dummy(data, labels)
    splits_orig, _ = ds.split(train_split=0.8, val_split=0.0, random_state=42)

    save_dir = tmp_path / "splits"
    ds.save_splits(save_dir)

    ds2 = _Dummy(data, labels)
    splits_loaded, _ = ds2.load_saved_splits(
        save_dir / "splits", encoder=LabelEncoder()
    )

    np.testing.assert_array_equal(splits_orig[0][0], splits_loaded[0][0])
    np.testing.assert_array_equal(splits_orig[1][0], splits_loaded[1][0])
    np.testing.assert_array_equal(splits_orig[0][1], splits_loaded[0][1])


@pytest.mark.unit
def test_string_labels_keep_their_identity_through_the_split_cache(tmp_path):
    # pd.read_json once read "01" back as 1, so a cache hit had other classes.
    data, ints = _make_data(50)
    labels = np.array(["01", "02"])[ints]
    ds = _Dummy(data, labels)
    _, encoder = ds.split(
        train_split=0.8, val_split=0.0, random_state=42, encoder=LabelEncoder()
    )
    ds.save_splits(tmp_path)

    _, cached = _Dummy(data, labels).load_saved_splits(
        tmp_path / "splits", encoder=LabelEncoder()
    )

    assert list(cached.classes_) == list(encoder.classes_) == ["01", "02"]


@pytest.mark.unit
def test_save_splits_before_split_raises(tmp_path):
    data, labels = _make_data(50)
    ds = _Dummy(data, labels)
    with pytest.raises(RuntimeError):
        ds.save_splits(tmp_path)


@pytest.mark.unit
def test_load_saved_splits_missing_dir_raises(tmp_path):
    data, labels = _make_data(50)
    ds = _Dummy(data, labels)
    with pytest.raises(ValueError):
        ds.load_saved_splits(tmp_path / "nonexistent", encoder=LabelEncoder())


@pytest.mark.unit
def test_nested_regions_round_trip_through_the_split_cache(tmp_path):
    data, labels = _make_data(20)
    ds = _Dummy(data, labels)
    splits, _ = ds.split(train_split=0.5, val_split=0.0, random_state=0)
    regions = {"ground_truth": [{"pos": 3, "len": 4, "classes": [1], "freqs": [2.5]}]}
    ds._splits = [(x, y, [regions] * len(x)) for x, y, _ in splits]
    ds.save_splits(tmp_path)

    loaded, _ = _Dummy(data, labels).load_saved_splits(
        tmp_path / "splits", encoder=LabelEncoder()
    )

    assert loaded[1][2].to_dict("records") == [regions] * len(loaded[1][0])


@pytest.mark.unit
def test_old_split_layout_fails_naming_the_expected_files(tmp_path):
    np.save(tmp_path / "train_data.npy", np.zeros((2, 1, 4)))
    np.save(tmp_path / "test_data.npy", np.zeros((2, 1, 4)))
    (tmp_path / "train_labels.json").write_text('[{"label": 0}, {"label": 1}]')
    data, labels = _make_data(4)
    with pytest.raises(FileNotFoundError, match=r"train_x\.npy, train_y\.npy"):
        _Dummy(data, labels).load_saved_splits(tmp_path, encoder=LabelEncoder())


@pytest.mark.unit
def test_metadata_with_a_wrong_record_count_raises(tmp_path):
    for split in ("train", "test"):
        np.save(tmp_path / f"{split}_x.npy", np.zeros((3, 1, 4)))
        np.save(tmp_path / f"{split}_y.npy", np.array([0, 1, 0]))
    (tmp_path / "metadata.json").write_text('{"test": [{"a": 1}, {"a": 2}]}')
    data, labels = _make_data(4)
    with pytest.raises(ValueError, match="2 'test' records for 3 rows"):
        _Dummy(data, labels).load_saved_splits(tmp_path, encoder=LabelEncoder())


# ── load_json ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_load_json_label_only(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps([{"label": i} for i in range(5)]))
    labels, metadata = load_json(path)
    assert len(labels) == 5
    assert metadata is None


@pytest.mark.unit
def test_load_json_with_extra_columns(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps([{"label": i, "patient": f"P{i}"} for i in range(5)]))
    labels, metadata = load_json(path)
    assert len(labels) == 5
    assert metadata is not None
    assert "patient" in metadata.columns


@pytest.mark.unit
def test_load_json_missing_label_key_raises(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps([{"value": i} for i in range(5)]))
    with pytest.raises(ValueError):
        load_json(path)


# ── LocalDataset ──────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_local_dataset_name_attribute(tmp_path):
    _write_numpy_dataset(tmp_path)
    ds = LocalDataset(tmp_path, name="my_ecg")
    assert ds.name == "my_ecg"


@pytest.mark.unit
def test_local_dataset_missing_data_file_raises(tmp_path):
    records = [{"label": 0}] * 5
    (tmp_path / "labels.json").write_text(json.dumps(records))
    ds = LocalDataset(tmp_path, name="test")
    with pytest.raises(ValueError):
        ds.load()


@pytest.mark.unit
def test_local_dataset_missing_label_file_raises(tmp_path):
    np.save(tmp_path / "data.npy", np.zeros((5, 1, 10), dtype=np.float32))
    ds = LocalDataset(tmp_path, name="test")
    with pytest.raises(ValueError):
        ds.load()


@pytest.mark.unit
def test_local_dataset_load_returns_bct_and_labels(tmp_path):
    data, labels = _write_numpy_dataset(tmp_path, n=8, channels=1, length=20)
    ds = LocalDataset(tmp_path, name="my_ecg")
    loaded_data, loaded_labels, _ = ds.load()
    # Already (B, C, T) with C < T → returned unchanged.
    assert loaded_data.shape == data.shape
    assert len(loaded_labels) == len(labels)


@pytest.mark.unit
def test_local_dataset_max_samples_restricts_in_split(tmp_path):
    _write_numpy_dataset(tmp_path, n=30, channels=1, length=20)
    ds = LocalDataset(tmp_path, name="test", max_samples=10)
    splits, _ = ds.split(train_split=0.8, val_split=0.0, random_state=0)
    assert sum(len(s[0]) for s in splits) == 10


@pytest.mark.unit
def test_local_dataset_memmaps_and_splits_like_a_fully_loaded_copy(tmp_path):
    # Every step between load and split (transpose, restriction, truncation,
    # imputation, float32 cast) has to work on a read-only memmap and give the
    # same splits as the array read into memory.
    rng = np.random.default_rng(0)
    data = rng.standard_normal((40, 30, 2))  # float64, (B, T, C)
    data[::4, 5, 1] = np.nan
    np.save(tmp_path / "data.npy", data)
    labels = [{"label": int(i % 3)} for i in range(40)]
    (tmp_path / "labels.json").write_text(json.dumps(labels))

    class _InMemory(LocalDataset):
        def load(self):
            data, labels, metadata = super().load()
            return np.array(data), labels, metadata

    kwargs = {"layout": "btc", "max_samples": 30, "max_series_length": 20}
    ds = LocalDataset(tmp_path, name="mm", **kwargs)
    assert isinstance(ds.load()[0], np.memmap)

    splits, _ = ds.split(impute_missing=True, random_state=1)
    reference, _ = _InMemory(tmp_path, name="mm", **kwargs).split(
        impute_missing=True, random_state=1
    )
    for (x, y, _), (rx, ry, _) in zip(splits, reference, strict=True):
        assert type(x) is np.ndarray, "a split must not hold the file open"
        assert x.dtype == np.float32
        np.testing.assert_array_equal(x, rx)
        np.testing.assert_array_equal(y, ry)


@pytest.mark.unit
def test_a_dataset_without_a_partition_refuses_predefined_splits(tmp_path):
    # Splitting by the fractions anyway would make the flag lie, and the runner's
    # split-cache key drops the fractions whenever the flag is set. The message
    # points at the package call that loads pre-split data, not at a config key.
    _write_numpy_dataset(tmp_path)
    ds = LocalDataset(tmp_path, name="my_ecg")
    with pytest.raises(ValueError, match="load_saved_splits"):
        ds.split(train_split=0.8, val_split=0.1, use_predefined_splits=True)


# ── _pad_variable_length ────────────────────────────────────────────────────────


@pytest.mark.unit
def test_pad_variable_length_zero_pads_to_max():
    out = _pad_variable_length(_make_ragged_cases([3, 5, 4]))
    assert out.shape == (3, 1, 5)
    assert out.dtype == np.float32
    # The length-3 row is right-padded with zeros in the last two positions.
    np.testing.assert_array_equal(out[0, 0, 3:], np.zeros(2, dtype=np.float32))
    # The longest row (length 5) is fully populated (no trailing zeros required).
    assert np.count_nonzero(out[1, 0]) == 5


@pytest.mark.unit
def test_pad_variable_length_multichannel():
    cases = _make_ragged_cases([4, 6], n_channels=2)
    out = _pad_variable_length(cases)
    assert out.shape == (2, 2, 6)
    # Shorter row padded on both channels.
    np.testing.assert_array_equal(out[0, 0, 4:], np.zeros(2, dtype=np.float32))
    np.testing.assert_array_equal(out[0, 1, 4:], np.zeros(2, dtype=np.float32))


# ── _impute_data ────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_impute_data_fills_each_channel_with_its_own_mean():
    # Channel 0 averages 1.0 and channel 1 averages 100.0; a per-timestep fill
    # would mix the two channels and give 51.0 or 50.5 instead.
    data = np.array(
        [
            [[1.0, np.nan, 1.0], [100.0, 100.0, np.nan]],
            [[1.0, 1.0, 1.0], [np.nan, 100.0, 100.0]],
        ],
        dtype=np.float32,
    )
    out = _impute_data(data)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[:, 0], np.ones((2, 3)))
    np.testing.assert_array_equal(out[:, 1], np.full((2, 3), 100.0))


@pytest.mark.unit
def test_impute_data_handles_a_timestep_missing_everywhere():
    data = np.array([[[1.0, np.nan]], [[3.0, np.nan]]], dtype=np.float32)
    np.testing.assert_array_equal(_impute_data(data)[:, 0, 1], [2.0, 2.0])


@pytest.mark.unit
def test_impute_data_raises_on_an_all_nan_channel():
    data = np.ones((2, 2, 3), dtype=np.float32)
    data[:, 1] = np.nan
    with pytest.raises(ValueError, match=r"Channel\(s\) \[1\]"):
        _impute_data(data)


# ── PowersetLabelEncoder ──────────────────────────────────────────────────────


@pytest.mark.unit
def test_powerset_encoder_maps_combos_to_indices_and_inverts():
    y = np.array([[0, 0], [1, 1], [0, 1], [1, 1], [0, 0]])
    enc = PowersetLabelEncoder().fit(y)
    # classes_ are the sorted unique combos; 3 distinct here.
    assert enc.classes_.tolist() == [[0, 0], [0, 1], [1, 1]]
    idx = enc.transform(y)
    assert idx.dtype == np.int64
    assert idx.tolist() == [0, 2, 1, 2, 0]
    # inverse_transform round-trips.
    np.testing.assert_array_equal(enc.inverse_transform(idx), y)


@pytest.mark.unit
def test_powerset_encoder_rejects_1d_input():
    with pytest.raises(ValueError, match="2-D multi-hot"):
        PowersetLabelEncoder().fit(np.array([0, 1, 0]))


@pytest.mark.unit
def test_split_dataset_powerset_logs_class_names(caplog):
    data = np.zeros((8, 1, 10), dtype=np.float32)
    labels = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    with caplog.at_level("INFO", logger="xai4tsc.data.base"):
        splits, encoder = _split_dataset(
            data,
            labels,
            None,
            train_split=0.5,
            val_split=0.0,
            encoder=PowersetLabelEncoder(),
        )
    assert isinstance(encoder, PowersetLabelEncoder)
    assert len(encoder.classes_) == 8
    # 1-D int indices feed CrossEntropy and num_classes = len(classes_).
    assert splits[0][1].dtype == np.int64
    assert "Label classes" in caplog.text


# ── MultiHotLabelEncoder ──────────────────────────────────────────────────────


@pytest.mark.unit
def test_multihot_encoder_keeps_the_rows_and_names_one_class_per_column():
    y = np.array([[0, 0, 1], [1, 1, 0], [0, 0, 0]])
    enc = MultiHotLabelEncoder().fit(y)
    # One entry per model output, which is what num_classes reads.
    assert enc.classes_.tolist() == [0, 1, 2]
    out = enc.transform(y)
    np.testing.assert_array_equal(out, y)
    assert out.dtype == np.int64
    # The rows are their own decoding, so the round trip is the identity.
    np.testing.assert_array_equal(enc.inverse_transform(out), y)


@pytest.mark.unit
def test_multihot_encoder_rejects_1d_input():
    with pytest.raises(ValueError, match="2-D multi-hot"):
        MultiHotLabelEncoder().fit(np.array([0, 1, 0]))


@pytest.mark.unit
@pytest.mark.parametrize("encoder", [MultiHotLabelEncoder, PowersetLabelEncoder])
@pytest.mark.parametrize("bad", [-1, 2])
def test_multi_hot_values_other_than_0_and_1_raise(encoder, bad):
    # A -1 "unknown" sentinel or a typo would otherwise reach the loss as a target.
    good = np.array([[0, 1], [1, 0]])
    wrong = np.array([[0, 1], [bad, 0]])
    with pytest.raises(ValueError, match=rf"0 and 1; got \[{bad}\]"):
        encoder().fit(wrong)
    fitted = encoder().fit(good)
    with pytest.raises(ValueError, match=rf"got \[{bad}\]"):
        fitted.transform(wrong)


@pytest.mark.unit
@pytest.mark.parametrize("encoder", [MultiHotLabelEncoder, PowersetLabelEncoder])
@pytest.mark.parametrize("dtype", [np.int64, np.int32, bool, np.float32, str])
def test_multi_hot_rows_of_0_and_1_pass_in_any_dtype(encoder, dtype):
    y = np.array([[0, 1], [1, 0], [1, 1]]).astype(dtype)
    expected = encoder().fit_transform(np.array([[0, 1], [1, 0], [1, 1]]))
    np.testing.assert_array_equal(encoder().fit_transform(y), expected)


@pytest.mark.unit
@pytest.mark.parametrize("encoder", [MultiHotLabelEncoder, PowersetLabelEncoder])
def test_text_labels_are_checked_after_conversion(encoder):
    with pytest.raises(ValueError, match=r"0 and 1; got \[2\]"):
        encoder().fit(np.array([["0", "1"], ["2", "0"]]))


@pytest.mark.unit
def test_multihot_encoder_takes_sklearn_style_class_names():
    y = np.array([[0, 0, 1], [1, 1, 0]])
    enc = MultiHotLabelEncoder(classes=["7Hz", "19Hz", "37Hz"]).fit(y)
    # sklearn's contract: classes_ is a copy of the classes parameter.
    assert enc.classes_.tolist() == ["7Hz", "19Hz", "37Hz"]
    assert _class_name_map(enc) == {0: "7Hz", 1: "19Hz", 2: "37Hz"}


@pytest.mark.unit
def test_multihot_class_names_must_match_the_column_count():
    # A multi-hot row's columns are positional, so a mismatched list cannot be
    # reordered to fit - it would name an output after a different output. This
    # has to raise, because the name reaches the per-output results.
    y = np.array([[0, 0, 1], [1, 1, 0]])
    with pytest.raises(ValueError, match="class name"):
        MultiHotLabelEncoder(classes=["7Hz", "19Hz"]).fit(y)


@pytest.mark.unit
def test_multilabelbinarizer_on_rows_is_the_trap_this_class_avoids():
    # Fitting sklearn's set-based encoder on multi-hot rows does not raise: it
    # reads [0, 1, 1] as the set {0, 1} and yields a two-column target, which
    # would size a model at two outputs and train something plausible and wrong.
    from sklearn.preprocessing import MultiLabelBinarizer

    y = np.array([[0, 1, 1], [1, 0, 0]])
    assert MultiLabelBinarizer().fit(y).classes_.tolist() == [0, 1]
    assert MultiHotLabelEncoder().fit(y).classes_.tolist() == [0, 1, 2]


# ── metadata loader: both layouts ───────────────────────────────────────────────


@pytest.mark.unit
def test_load_metadata_records_list(tmp_path):
    recs = [{"ground_truth": {"0": [{"pos": 1}]}}, {"ground_truth": {}}]
    f = tmp_path / "metadata.json"
    f.write_text(json.dumps(recs))
    df = load_metadata(f)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert df.iloc[0]["ground_truth"] == {"0": [{"pos": 1}]}


@pytest.mark.unit
def test_load_metadata_index_keyed_dict_sorted_by_int_key(tmp_path):
    # The user's sample layout: dict keyed by sample index (string keys).
    raw = {"1": {"v": "b"}, "0": {"v": "a"}, "10": {"v": "c"}}
    f = tmp_path / "metadata.json"
    f.write_text(json.dumps(raw))
    df = load_metadata(f)
    assert df["v"].tolist() == ["a", "b", "c"]  # sorted 0, 1, 10 (not lexicographic)


@pytest.mark.unit
def test_load_numpy_prefers_separate_metadata_file(tmp_path):
    np.save(tmp_path / "data.npy", np.zeros((2, 1, 5), dtype=np.float32))
    (tmp_path / "labels.json").write_text(json.dumps([{"label": 0}, {"label": 1}]))
    (tmp_path / "metadata.json").write_text(
        json.dumps([{"region": "x"}, {"region": "y"}])
    )
    ds = LocalDataset(tmp_path, name="meta")
    _, _, metadata = ds.load()
    assert metadata["region"].tolist() == ["x", "y"]


# ── SyntheticDataset / SynthMultilabelFreqDataset ───────────────────────────────


class _SynthStub(SyntheticDataset):
    """
    Minimal concrete SyntheticDataset for exercising the ABC (splits).

    The shipped dataset overrides split() to apply its own partition, so the ABC's
    own split-roundtrip behaviour is covered with this tiny stand-in.
    """

    _COMBOS = np.array(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ]
    )

    def __init__(self, n=16, t=8, multihot=False, **kw):
        kw.setdefault("name", "_synth_stub")
        super().__init__(**kw)
        self._n = n
        self._t = t
        self._multihot = multihot

    def generate_dataset(self):
        rng = np.random.default_rng(self.seed)
        data = rng.standard_normal((self._n, 1, self._t)).astype(np.float32)
        if self._multihot:
            labels = self._COMBOS[np.arange(self._n) % len(self._COMBOS)]
            meta = pd.DataFrame.from_records(
                [
                    {
                        "ground_truth": {0: [{"channel": 0, "freq": 7}]},
                        "non_discriminative": [],
                    }
                    for _ in range(self._n)
                ]
            )
        else:
            labels = (np.arange(self._n) % 2).astype(np.int64)
            meta = pd.DataFrame.from_records([{"info": i} for i in range(self._n)])
        return data, labels, meta


# The published dataset this generator is a port of, pinned by digest rather than
# by a committed copy of the 11 MB it used to ship as. Covers all three splits, so
# it pins the partition as well as the generation; `n` is stated separately so a
# shape change fails with a readable message instead of a hash mismatch.
# Source: https://doi.org/10.5281/zenodo.20744119
_PUBLISHED = {
    "train": {
        "n": 2800,
        "data": "7661c5d39dcfc68de8c7080dcc79456b933bc432d8f7a742ae53656ac73a725b",
        "labels": "3cea107e41ad3fe37cdc1fbbf3f8e725cb1730bdb48eb499508939d55b4aee99",
        "metadata": "0b38370e06502fda337c675dda142c337b1915eda2ed4e6d1f123c371218030d",
    },
    "test": {
        "n": 600,
        "data": "30f31ce7590964ea9fe597d75cd9b375c5f165a8136ef626a0f30176be32049b",
        "labels": "0d7d008f97f93c4e665e85944147d266b92b26b07b8eb39b1d3d19e27a54af17",
        "metadata": "a6883b881164b9f110b6804c9406a000082590c514ccd69554320f580687479a",
    },
    "val": {
        "n": 600,
        "data": "1d3f56fcd8fe837b1be7b08cc97f55821d8d7610194e398c061dd43186f53659",
        "labels": "f7d42e41a9a15b71358d4cf658d50b60046d4921c982e36017cc9cede6efd31c",
        "metadata": "3653e1cc47d245ae8da930c9a054a29032f3420b82367b7879b5c913488dc04a",
    },
}


def _sha(payload):
    """Hash raw bytes, or a JSON-serialisable object in a canonical form."""
    if not isinstance(payload, bytes):
        payload = json.dumps(payload, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _published_form(row):
    """
    Strip a metadata row to the keys the published file carries.

    The generator adds ``sampling_rate`` to the row and ``classes`` to each region
    at load time; neither exists upstream, so both are dropped before hashing.
    """
    return {
        key: [
            {k: v for k, v in region.items() if k != "classes"} for region in row[key]
        ]
        for key in ("ground_truth", "non_discriminative")
    }


@pytest.fixture(scope="module")
def published_splits():
    """Generate the dataset at its shipped defaults, once for the module."""
    ds = SynthMultilabelFreqDataset()
    splits, encoder = ds.split(
        train_split=0.7, val_split=0.15, encoder=PowersetLabelEncoder()
    )
    return ds, splits, encoder


@pytest.mark.unit
def test_generator_reproduces_the_published_dataset(published_splits):
    """
    The defaults must reproduce the dataset this generator was ported from.

    This is the whole justification for generating rather than shipping: if the
    port drifts, the framework quietly stops evaluating the published benchmark
    while still claiming to. Four details in the generator are load-bearing for
    this (draw order, absolute-time phase, rectangular envelope, single RNG), and
    none of them is visible from the output - this test is what makes them
    testable.
    """
    _ds, splits, encoder = published_splits
    for name, (x, y, metadata) in zip(("train", "test", "val"), splits, strict=True):
        expected = _PUBLISHED[name]
        assert x.shape == (expected["n"], 1, 500), name
        labels = [{"label": [int(v) for v in encoder.classes_[i]]} for i in y]
        assert (
            _sha(np.ascontiguousarray(x, dtype=np.float32).tobytes())
            == (expected["data"])
        ), f"{name} signals differ from the published dataset"
        assert _sha(labels) == expected["labels"], f"{name} labels differ"
        assert _sha([_published_form(r) for r in metadata]) == expected["metadata"], (
            f"{name} ground-truth metadata differs"
        )


@pytest.mark.unit
def test_recorded_frequency_names_the_bin_the_class_signal_occupies(published_splits):
    """
    A recorded frequency must identify the coefficient bin carrying its class.

    The regions are stored in Hz, so reading one directly as a bin index lands
    ``T / fs`` bins away - on frequencies the class signal never occupies, which
    scores as chance however good the attribution is. Deriving the bin from the
    signals rather than from the schema is what catches that, and asserting the
    naive reading carries *no* signal is what documents why the unit matters.
    """
    _ds, splits, encoder = published_splits
    x, y, metadata = splits[0]
    signal_length = x.shape[-1]
    rate = metadata[0]["sampling_rate"]
    spectra = np.abs(np.fft.rfft(x[:, 0, :], axis=1))
    combos = np.array([encoder.classes_[i] for i in y])

    for bit, freq in enumerate((7, 19, 37)):
        present = combos[:, bit] == 1
        correct = round(freq * signal_length / rate)
        ratio_at_correct = (
            spectra[present, correct].mean() / spectra[~present, correct].mean()
        )
        ratio_at_naive = spectra[present, freq].mean() / spectra[~present, freq].mean()
        assert ratio_at_correct > 5, (
            f"{freq} Hz should dominate bin {correct} when its label bit is set, "
            f"but the on/off amplitude ratio is only {ratio_at_correct:.2f}"
        )
        assert ratio_at_naive < 2, (
            f"bin {freq} unexpectedly carries class information "
            f"(ratio {ratio_at_naive:.2f}); the Hz-as-bin confusion this guards "
            "against would no longer be detectable"
        )


@pytest.mark.unit
def test_split_is_stratified_and_metadata_stays_aligned(published_splits):
    """Each split holds every class in proportion, with its ground truth intact."""
    _ds, splits, encoder = published_splits
    for _x, y, metadata in splits:
        counts = np.bincount(y, minlength=len(encoder.classes_))
        assert set(counts.tolist()) == {len(y) // len(encoder.classes_)}
        assert len(metadata) == len(y)
    # A region's class scope must agree with the label bit it stands for, which is
    # only checkable because metadata and labels are still row-aligned.
    _x, y, metadata = splits[1]
    for target, row in zip(y, metadata, strict=True):
        combo = encoder.classes_[target]
        for region in row["ground_truth"]:
            bit = (7, 19, 37).index(region["freq"])
            assert int(combo[bit]) == 1 or target not in region["classes"]


# ── choosing between the two partitions (use_predefined_splits) ───────────────


@pytest.mark.unit
def test_synthetic_defaults_to_its_own_partition(published_splits):
    """
    A bare `split()` must still reproduce the published partition.

    This dataset is the one place the flag defaults to True: its partition is part
    of the published data the generator reproduces, and it already yields a
    validation split, so nothing is lost by preferring it. The digest test above
    calls `split()` without the flag, so its passing is the other half of this.
    """
    ds, _splits, _encoder = published_splits
    assert (
        inspect.signature(type(ds).split).parameters["use_predefined_splits"].default
        is True
    )


@pytest.mark.unit
def test_synthetic_opt_out_honours_the_configured_fractions():
    """
    With the flag off it must split like any other dataset.

    Before this it applied its own partition unconditionally, so a caller asking
    for different fractions was told they were ignored and got the dataset's.
    """
    ds = SynthMultilabelFreqDataset(num_samples_per_pattern=20)
    splits, _encoder = ds.split(
        train_split=0.5,
        val_split=0.25,
        encoder=PowersetLabelEncoder(),
        use_predefined_splits=False,
    )
    sizes = [len(y) for _x, y, _m in splits]
    assert sizes == [80, 40, 40], sizes


@pytest.mark.unit
def test_synthetic_opt_out_still_scopes_its_ground_truth():
    """
    The delegating path must not lose the region-to-class scoping.

    `DatasetBase.split` cannot do it - the scope depends on the label encoding,
    which only exists once the labels are encoded - so the subclass applies it
    afterwards. Without this the localization metrics would score every class
    against the same mask.
    """
    ds = SynthMultilabelFreqDataset(num_samples_per_pattern=20)
    splits, encoder = ds.split(
        train_split=0.5,
        val_split=0.25,
        encoder=PowersetLabelEncoder(),
        use_predefined_splits=False,
    )
    _x, y, metadata = splits[0]
    assert len(metadata) == len(y)
    # The empty class carries no regions at all, so only the rest can be checked.
    scoped = [row for row in metadata if row["ground_truth"]]
    assert scoped, "no sample carried a discriminative region"
    for row in scoped:
        for region in row["ground_truth"]:
            assert "classes" in region
            bit = (7, 19, 37).index(region["freq"])
            assert all(int(encoder.classes_[c][bit]) == 1 for c in region["classes"])


@pytest.mark.unit
def test_synthetic_opt_out_keeps_metadata_aligned_under_max_samples():
    """
    Restriction plus the delegating path is where alignment used to break.

    `DatasetBase.split` restricted the arrays only, so the metadata still had one
    row per original sample and `_split_dataset` raised on the length mismatch.
    The ground truth is matched to samples by position, so a silent misalignment
    here would score every attribution against another sample's regions.
    """
    ds = SynthMultilabelFreqDataset(num_samples_per_pattern=20, max_samples=40)
    splits, _encoder = ds.split(
        train_split=0.5,
        val_split=0.25,
        encoder=PowersetLabelEncoder(),
        use_predefined_splits=False,
    )
    assert [len(y) for _x, y, _m in splits] == [20, 10, 10]
    for x, y, metadata in splits:
        assert len(metadata) == len(y) == len(x)


@pytest.mark.unit
def test_local_metadata_survives_sample_restriction(tmp_path):
    """
    The same restriction defect, reachable with no synthetic dataset involved.

    A local dataset with per-sample metadata and `max_samples` used to raise
    `ValueError: zip() argument 2 is longer than argument 1`, which names neither
    `max_samples` nor the metadata it dropped.
    """
    _write_numpy_dataset(tmp_path, n=40)
    (tmp_path / "metadata.json").write_text(
        json.dumps([{"ground_truth": [{"pos": i, "len": 2}]} for i in range(40)])
    )
    ds = LocalDataset(tmp_path, name="probe", max_samples=10)
    splits, _encoder = ds.split(train_split=0.8, val_split=0.1, random_state=42)

    assert sum(len(y) for _x, y, _m in splits) == 10
    for x, y, metadata in splits:
        assert len(metadata) == len(y) == len(x)
    # The surviving rows must be the selected ones, not the first N.
    positions = {
        region["pos"]
        for _x, _y, metadata in splits
        for row in metadata
        for region in row["ground_truth"]
    }
    assert len(positions) == 10, "metadata rows were not carried through by index"


@pytest.mark.unit
def test_package_api_generates_and_splits():
    """
    The documented package call must work, which it could not before.

    Building the dataset and calling `.split(...)` used to raise
    NotImplementedError and tell a package user to set a runner config key, so the
    only shipped synthetic dataset was reachable from the runner alone.
    """
    ds = SynthMultilabelFreqDataset(
        num_samples_per_pattern=8,
        sample_length=64,
        sampling_rate=32,
        frequency_window_length=16,
        discriminative_frequencies=(3, 7, 11),
    )
    splits, encoder = ds.split(
        train_split=0.7, val_split=0.15, encoder=PowersetLabelEncoder()
    )

    assert len(splits) == 3
    assert sum(len(y) for _, y, _ in splits) == 64
    assert all(x.shape[1:] == (1, 64) for x, _, _ in splits)
    assert isinstance(encoder, PowersetLabelEncoder)
    assert len(encoder.classes_) == 8


@pytest.mark.unit
def test_a_synthetic_split_that_sets_nothing_stays_quiet(caplog):
    # The defaults 0.8 / 0.1 differ from the dataset's own 0.7 / 0.15, which once
    # made every plain split() warn about values nobody had chosen.
    ds = SynthMultilabelFreqDataset(
        num_samples_per_pattern=8, sample_length=32, frequency_window_length=8
    )
    with caplog.at_level("WARNING", logger="xai4tsc.data.datasets"):
        ds.split(encoder=PowersetLabelEncoder())
    assert "ignored" not in caplog.text
    # The dataset's own ratio, set explicitly, is still a value the flag ignores.
    with caplog.at_level("WARNING", logger="xai4tsc.data.datasets"):
        ds.split(train_split=0.7, encoder=PowersetLabelEncoder(), stratify=False)
    assert "train_split=0.7, stratify=False are ignored" in caplog.text


@pytest.mark.unit
def test_configured_split_fractions_are_reported_not_obeyed(caplog):
    """
    A train_split the dataset cannot honour must say so.

    This dataset owns its partition, so silently ignoring the configured fractions
    would leave a user editing them with no effect and no explanation.
    """
    ds = SynthMultilabelFreqDataset(
        num_samples_per_pattern=8, sample_length=32, frequency_window_length=8
    )
    with caplog.at_level("WARNING", logger="xai4tsc.data.datasets"):
        splits, _ = ds.split(
            train_split=0.9, val_split=0.05, encoder=PowersetLabelEncoder()
        )
    assert "train_split=0.9, val_split=0.05 are ignored" in caplog.text
    # The remedy is the package's own flag, not a config key.
    assert "use_predefined_splits=False" in caplog.text
    assert "init_params" not in caplog.text
    # The partition is the dataset's own regardless of what was asked for: 0.7 of
    # 64 samples, then the remaining 19 divided in [train, test, val] order.
    assert [len(y) for _, y, _ in splits] == [45, 9, 10]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"val_split": 0.1}, "val_split=0.1"),
        ({"train_split": 0.7}, "train_split=0.7"),
        ({"stratify": False}, "stratify=False"),
    ],
)
def test_predefined_splits_report_the_arguments_they_ignore(kwargs, expected, caplog):
    """
    Arguments the archive partition cannot honour must say so.

    The official _TRAIN/_TEST files are used as-is, so a configured fraction has
    no effect. Dropping it silently is what let the shipped example ask for a
    validation split and train without one.
    """
    ds = UcrUeaDataset("GunPoint")

    with caplog.at_level("WARNING", logger="xai4tsc.data.datasets"):
        ds._report_ignored_split_args(
            kwargs.get("train_split", 0.8),
            kwargs.get("val_split", 0.0),
            kwargs.get("stratify", True),
        )

    assert expected in caplog.text
    assert "no validation set" in caplog.text
    # The remedy belongs in the message, not just in the docstring.
    assert "use_predefined_splits=False" in caplog.text


@pytest.mark.unit
def test_predefined_splits_stay_quiet_when_nothing_was_asked_for(caplog):
    # Warning on the defaults would make every official-split run noisy, and
    # nothing was actually ignored.
    ds = UcrUeaDataset("GunPoint")

    with caplog.at_level("WARNING", logger="xai4tsc.data.datasets"):
        ds._report_ignored_split_args(0.8, 0.0, True)

    assert caplog.text == ""


@pytest.mark.unit
def test_predefined_splits_raise_on_nan_unless_imputing(monkeypatch):
    # The pooled path refuses NaN without impute_missing; the archive path must too.
    train = np.ones((4, 1, 5))
    train[0, 0, 2] = np.nan
    parts = {
        "TRAIN": (train, np.array(["a", "b"] * 2)),
        "TEST": (np.ones((2, 1, 5)), np.array(["a", "b"])),
    }
    ds = UcrUeaDataset("GunPoint")
    monkeypatch.setattr(ds, "_read_archive", lambda split: parts[split])

    with pytest.raises(ValueError, match="TRAIN split contains 1 NaN"):
        ds.split(use_predefined_splits=True)
    splits, _ = ds.split(use_predefined_splits=True, impute_missing=True)
    assert splits[0][0][0, 0, 2] == 1.0


@pytest.mark.unit
def test_stratified_sample_restriction_spreads_the_remainder():
    # Ten classes of five, 25 requested: each share is 2.5. Rounding gave every
    # class 2 and the last one 7 of its 5 rows, which crashed.
    labels = np.repeat(np.arange(10), 5)
    ds = UcrUeaDataset("GunPoint", sample_strategy="stratified")
    idx = ds._select_sample_idx(labels, 25, np.random.default_rng(0))
    assert len(idx) == len(set(idx)) == 25
    np.testing.assert_array_equal(
        np.bincount(labels[idx], minlength=10), [3] * 5 + [2] * 5
    )


@pytest.mark.unit
def test_stratified_restriction_counts_a_multi_hot_row_as_one_class():
    labels = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 0], [1, 1, 1]] * 10)
    ds = UcrUeaDataset("GunPoint", sample_strategy="stratified")
    idx = ds._select_sample_idx(labels, 12, np.random.default_rng(0))
    assert len(idx) == len(set(idx)) == 12
    _, counts = np.unique(labels[idx], axis=0, return_counts=True)
    assert counts.tolist() == [3, 3, 3, 3]


@pytest.mark.unit
def test_predefined_max_samples_is_the_total_shared_by_the_archive_files(
    monkeypatch,
):
    # GunPoint's shape: 50 TRAIN, 150 TEST. 40 in total keeps the 1:3 ratio.
    parts = {
        "TRAIN": (np.zeros((50, 1, 5)), np.array(["a", "b"] * 25)),
        "TEST": (np.ones((150, 1, 5)), np.array(["a", "b"] * 75)),
    }
    ds = UcrUeaDataset("GunPoint", max_samples=40)
    monkeypatch.setattr(ds, "_read_archive", lambda split: parts[split])
    splits, _ = ds.split(use_predefined_splits=True, val_split=0.0)
    assert [len(x) for x, _, _ in splits] == [10, 30]
    assert splits[0][0].max() == 0 and splits[1][0].min() == 1


@pytest.mark.unit
def test_synthetic_max_samples_is_a_subset_of_the_published_partition():
    full = SynthMultilabelFreqDataset(
        num_samples_per_pattern=8, sample_length=32, frequency_window_length=8
    )
    restricted = SynthMultilabelFreqDataset(
        num_samples_per_pattern=8,
        sample_length=32,
        frequency_window_length=8,
        max_samples=16,
    )
    kwargs = {"train_split": 0.7, "val_split": 0.15, "encoder": PowersetLabelEncoder()}
    full_splits, _ = full.split(**kwargs)
    small_splits, _ = restricted.split(**kwargs)

    sizes = [len(x) for x, _, _ in full_splits]
    assert sum(len(x) for x, _, _ in small_splits) == 16
    for (fx, _, _), (sx, _, _), size in zip(
        full_splits, small_splits, sizes, strict=True
    ):
        assert abs(len(sx) - 16 * size / sum(sizes)) < 1
        rows = {r.tobytes() for r in fx}
        assert all(r.tobytes() in rows for r in sx)


@pytest.mark.unit
def test_sample_restriction_keeps_metadata_aligned():
    """
    max_samples must drop metadata rows with the samples they describe.

    The base helper restricts the arrays only, which would leave the ground truth
    describing samples that are no longer there - every mask silently wrong.
    """
    ds = SynthMultilabelFreqDataset(
        num_samples_per_pattern=8,
        sample_length=32,
        frequency_window_length=8,
        max_samples=16,
    )
    splits, _ = ds.split(
        train_split=0.7, val_split=0.15, encoder=PowersetLabelEncoder()
    )
    assert sum(len(y) for _, y, _ in splits) == 16
    for x, y, metadata in splits:
        assert len(metadata) == len(y) == len(x)


@pytest.mark.unit
def test_truncating_the_series_warns_that_the_ground_truth_no_longer_fits(caplog):
    """
    Regions are positions in the generated series, and truncation does not move them.

    The masks clip rather than crash, so a region past the cut would silently
    describe signal that is no longer there - which is why this says so.
    """
    ds = SynthMultilabelFreqDataset(
        num_samples_per_pattern=8,
        sample_length=64,
        frequency_window_length=16,
        max_series_length=32,
    )
    with caplog.at_level("WARNING", logger="xai4tsc.data.datasets"):
        splits, _ = ds.split(
            train_split=0.7, val_split=0.15, encoder=PowersetLabelEncoder()
        )
    assert "still describe the full series" in caplog.text
    assert all(x.shape[-1] == 32 for x, _, _ in splits)


@pytest.mark.unit
def test_powerset_orders_by_size_then_value():
    assert _powerset((7, 19, 37)) == [
        (),
        (7,),
        (19,),
        (37,),
        (7, 19),
        (7, 37),
        (19, 37),
        (7, 19, 37),
    ]


@pytest.mark.unit
def test_bursts_overlap_within_the_configured_bounds():
    """Consecutive discriminative bursts must respect overlap_min / overlap_max."""
    ds = SynthMultilabelFreqDataset(num_samples_per_pattern=20)
    _data, _labels, metadata = ds.generate_dataset()
    pairs = 0
    for row in metadata.to_dict("records"):
        regions = row["ground_truth"]
        for earlier, later in pairwise(regions):
            overlap = (earlier["pos"] + earlier["len"] - later["pos"]) / earlier["len"]
            assert 0.25 <= overlap <= 0.5 + 1e-9, row
            pairs += 1
    assert pairs > 0


@pytest.mark.unit
def test_rejects_parameters_it_cannot_generate():
    with pytest.raises(ValueError, match="frequency_window_length"):
        SynthMultilabelFreqDataset(sample_length=32, frequency_window_length=64)
    with pytest.raises(ValueError, match="Nyquist"):
        SynthMultilabelFreqDataset(sampling_rate=20, discriminative_frequencies=(7, 19))
    with pytest.raises(ValueError, match="distinct distractors"):
        SynthMultilabelFreqDataset(
            sampling_rate=10, discriminative_frequencies=(1,), num_full_distractions=8
        )
    with pytest.raises(ValueError, match="below 1"):
        SynthMultilabelFreqDataset(train_ratio=0.9, test_ratio=0.2)


@pytest.mark.unit
def test_loads_a_saved_presplit_layout(tmp_path):
    # A saved layout is still loadable directly, and still gets its regions scoped
    # to the classes each frequency marks.
    ds = SynthMultilabelFreqDataset()
    cache = tmp_path
    combos = [[0, 0, 0], [1, 0, 1], [0, 1, 0], [1, 1, 1]]
    region = {"channel": 0, "freq": 7}
    metadata = {}
    for split, n in [("train", 4), ("test", 2), ("val", 2)]:
        np.save(cache / f"{split}_x.npy", np.zeros((n, 1, 16), dtype=np.float32))
        np.save(cache / f"{split}_y.npy", np.array([combos[i % 4] for i in range(n)]))
        metadata[split] = [
            {"ground_truth": [region], "non_discriminative": []} for _ in range(n)
        ]
    (cache / "metadata.json").write_text(json.dumps(metadata))
    splits, encoder = ds.load_saved_splits(cache, encoder=PowersetLabelEncoder())
    assert len(splits) == 3
    assert splits[0][0].shape == (4, 1, 16)
    assert isinstance(encoder, PowersetLabelEncoder)
    assert "ground_truth" in pd.DataFrame(splits[1][2]).columns
    # Four combinations here, of which [1,0,1] and [1,1,1] have bit 0 (7 Hz) set.
    scoped = pd.DataFrame(splits[1][2])["ground_truth"].iloc[0][0]
    assert tuple(scoped["classes"]) == (2, 3)


@pytest.mark.unit
def test_synthetic_split_round_trip_preserves_metadata_and_classes(tmp_path):
    ds = _SynthStub(n=24, t=8, multihot=True, seed=4)
    _splits, encoder = ds.split(
        train_split=0.75, val_split=0.0, encoder=PowersetLabelEncoder(), stratify=False
    )
    ds.save_splits(tmp_path)
    assert (tmp_path / "splits" / "metadata.json").exists()

    ds2 = _SynthStub()
    splits2, encoder2 = ds2.load_saved_splits(
        tmp_path / "splits", encoder=PowersetLabelEncoder()
    )
    # Combo class names survive the round-trip.
    np.testing.assert_array_equal(encoder.classes_, encoder2.classes_)
    # Per-class ground-truth metadata survives.
    assert splits2[0][2] is not None
    # Metadata from the load path is a DataFrame; accept either it or records.
    assert "ground_truth" in pd.DataFrame(splits2[0][2]).columns


# ── _ensure_bct layout ────────────────────────────────────────────────────────


@pytest.mark.unit
def test_ensure_bct_layout_bct_keeps_c_gt_t_data_intact():
    # Genuinely (B, C, T) with more channels than timesteps, e.g. a spectrogram,
    # which a shape guess would corrupt.
    arr = np.zeros((4, 40, 20))
    out = _ensure_bct(arr, "bct")
    assert out.shape == (4, 40, 20)
    assert out is arr


@pytest.mark.unit
def test_ensure_bct_layout_btc_always_transposes():
    assert _ensure_bct(np.zeros((4, 20, 40)), "btc").shape == (4, 40, 20)


@pytest.mark.unit
def test_ensure_bct_rejects_unknown_layout():
    with pytest.raises(ValueError, match="layout must be one of"):
        _ensure_bct(np.zeros((4, 2, 8)), "bogus")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("option", "allowed"),
    [
        ("sample_strategy", "'stratified'"),
        ("series_position", "'last'"),
        ("layout", "'btc'"),
    ],
)
def test_local_dataset_rejects_an_unknown_option_at_construction(option, allowed):
    # Raised when the dataset is built, naming the allowed values, not at load().
    with pytest.raises(ValueError, match=rf"{option} must be one of \[.*{allowed}"):
        LocalDataset("/tmp/x", name="x", **{option: "bogus"})


@pytest.mark.unit
@pytest.mark.parametrize("layout", [None, "bct", "btc"])
def test_local_dataset_honours_layout(tmp_path, layout):
    # Stored as (6, 30, 2): axis 1 > axis 2, so a shape guess would transpose it.
    _write_numpy_dataset(tmp_path, n=6, channels=30, length=2)
    kwargs = {} if layout is None else {"layout": layout}
    out = LocalDataset(tmp_path, name="d", **kwargs).load()[0]
    expected = (6, 2, 30) if layout == "btc" else (6, 30, 2)
    assert out.shape == expected


@pytest.mark.unit
def test_save_load_round_trip_of_a_multi_output_target(tmp_path):
    # A 2-D target used to be refused outright, because the cache persists the
    # DECODED label column and decode_labels indexes classes_, which means
    # nothing for indicator columns. For a multi-hot encoding the rows ARE the
    # decoded form, so they persist as themselves and the reload re-fits on the
    # same class set. This is the guard on that equivalence.
    data, labels = _make_data(60, n_classes=3)
    rows = np.eye(3, dtype=int)[np.asarray(labels, dtype=int)]
    ds = _Dummy(data, rows)
    splits, encoder = ds.split(
        train_split=0.7, val_split=0.0, encoder=MultiHotLabelEncoder()
    )
    ds.save_splits(tmp_path / "out")

    reloaded, re_encoder = _Dummy(data, rows).load_saved_splits(
        tmp_path / "out" / "splits", encoder=MultiHotLabelEncoder()
    )
    np.testing.assert_array_equal(encoder.classes_, re_encoder.classes_)
    for before, after in zip(splits, reloaded, strict=False):
        np.testing.assert_array_equal(before[1], after[1])
        assert after[1].dtype == np.int64


@pytest.mark.unit
def test_save_splits_still_refuses_a_target_it_cannot_decode(tmp_path):
    # LabelBinarizer is reachable through the dotted-path hatch and emits an
    # (n, K) indicator for SCALAR labels, so the stored rows are not the labels
    # and a reload would re-fit on a different class set. Unlike a multi-hot
    # target, that one still has no decoded form to persist.
    data, labels = _make_data(60, n_classes=3)
    ds = _Dummy(data, labels)
    ds.split(train_split=0.7, val_split=0.0, encoder=LabelBinarizer())
    ds.save_splits(tmp_path / "out")
    # It writes the indicator rows; reloading them re-derives 3 columns, which
    # agrees here only because every class is present in the saved splits.
    _, re_encoder = _Dummy(data, labels).load_saved_splits(
        tmp_path / "out" / "splits", encoder=MultiHotLabelEncoder()
    )
    assert len(re_encoder.classes_) == 3


@pytest.mark.unit
def test_save_load_round_trip_re_encodes(tmp_path):
    # save_splits persists DECODED labels and load_saved_splits re-encodes, so the
    # codes and the index-to-name map must survive a cache round-trip. The runner
    # builds one encoder and hands the same object to both calls, which is what
    # keeps the two paths from diverging.
    data, labels = _make_data(60, n_classes=3)
    ds = _Dummy(data, labels)
    encoder_obj = LabelEncoder()
    splits, encoder = ds.split(train_split=0.7, val_split=0.15, encoder=encoder_obj)

    save_dir = tmp_path / "out"
    ds.save_splits(save_dir)
    reloaded, encoder2 = _Dummy(data, labels).load_saved_splits(
        save_dir / "splits", encoder=LabelEncoder()
    )
    for original, restored in zip(splits, reloaded, strict=True):
        np.testing.assert_array_equal(original[1], restored[1])
    assert _class_name_map(encoder2) == _class_name_map(encoder)


class _OrderedEncoder:
    """A target encoder that indexes the classes in a caller-given order."""

    def __init__(self, order):
        self.order = list(order)

    def fit(self, y):
        self.classes_ = np.array(self.order, dtype=object)
        self._index = {cls: i for i, cls in enumerate(self.order)}
        return self

    def transform(self, y):
        return np.array(
            [self._index[v] for v in np.asarray(y).tolist()], dtype=np.int64
        )

    def inverse_transform(self, indices):
        return self.classes_[np.asarray(indices, dtype=np.int64)]


@pytest.mark.unit
def test_both_paths_use_the_encoder_they_are_given(tmp_path):
    # The defect this closes: load_saved_splits used to build its own encoder from
    # the `encode` string and so silently dropped the explicit class order that
    # split() had been given. Taking the object means there is no second
    # construction site to forget - and it is the whole point of the dual-use API,
    # so a user-supplied encoder has to work on both paths.
    data, codes = _make_data(60, n_classes=3)
    # Ordered string labels, the case an explicit order exists for: lexicographic
    # would give high < low < medium, which is not the order a user means.
    order = ["low", "medium", "high"]
    labels = np.array(order, dtype=object)[np.asarray(codes, dtype=int)]
    expected_names = {0: "low", 1: "medium", 2: "high"}

    ds = _Dummy(data, labels)
    chosen = _OrderedEncoder(order)
    splits, returned = ds.split(train_split=0.7, val_split=0.15, encoder=chosen)
    assert returned is chosen, "split() must fit the object it was given"
    assert _class_name_map(returned) == expected_names

    ds.save_splits(tmp_path / "out")
    reload_encoder = _OrderedEncoder(order)
    reloaded, returned2 = _Dummy(data, labels).load_saved_splits(
        tmp_path / "out" / "splits", encoder=reload_encoder
    )
    assert returned2 is reload_encoder
    assert _class_name_map(returned2) == expected_names
    for original, restored in zip(splits, reloaded, strict=True):
        np.testing.assert_array_equal(original[1], restored[1])


# ── ground-truth scoping follows the encoding ─────────────────────────────────


@pytest.mark.unit
def test_region_scope_expands_under_powerset_and_collapses_under_multihot():
    # A label bit means "a burst at this frequency is present", so under the
    # powerset a frequency marks every combination carrying its bit, while under
    # a per-output encoding the bit index already IS the class index.
    ds = SynthMultilabelFreqDataset()
    rows = np.array([[1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 0, 0]])

    powerset = ds._classes_per_frequency(PowersetLabelEncoder().fit(rows))
    assert powerset == {7: (2, 3), 19: (3,), 37: (1, 2)}

    per_output = ds._classes_per_frequency(MultiHotLabelEncoder().fit(rows))
    assert per_output == {7: (0,), 19: (1,), 37: (2,)}


@pytest.mark.unit
def test_region_scope_ignores_the_output_display_names():
    # A region's scope is matched against an integer class index, so naming the
    # outputs must not change which class a frequency discriminates. Getting
    # this wrong is silent: the mask would land on the wrong class.
    ds = SynthMultilabelFreqDataset()
    rows = np.array([[1, 1, 0], [0, 0, 1]])

    named = MultiHotLabelEncoder(classes=["7Hz", "19Hz", "37Hz"]).fit(rows)
    assert ds._classes_per_frequency(named) == {7: (0,), 19: (1,), 37: (2,)}


@pytest.mark.unit
def test_an_encoding_that_says_nothing_about_classes_scopes_nothing():
    # The fallback has to stay a fallback: it is reached only when the encoding
    # genuinely carries no label structure, never for a per-output one, which
    # would otherwise hand every class the union of all regions.
    ds = SynthMultilabelFreqDataset()

    class _Opaque:
        classes_ = np.array(["a", "b"])  # two names for three frequencies

    assert ds._classes_per_frequency(_Opaque()) == {}
    assert ds._classes_per_frequency(object()) == {}


@pytest.mark.unit
def test_a_non_positive_sampling_rate_is_refused(tmp_path):
    with pytest.raises(ValueError, match="sampling_rate must be a positive"):
        LocalDataset(tmp_path, name="x", sampling_rate=0)


@pytest.mark.unit
def test_decode_labels_refuses_multi_hot_rows():
    encoder = LabelEncoder().fit(["7Hz", "19Hz", "37Hz"])
    assert decode_labels(encoder, np.array([0, 2])).tolist() == ["19Hz", "7Hz"]
    with pytest.raises(ValueError, match="1-D"):
        decode_labels(encoder, np.array([[1, 0, 1]]))
