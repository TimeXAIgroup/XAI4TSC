"""Unit tests for experiment_runner/cache.py — pure path/string construction."""

from pathlib import Path

import pytest
from experiment_runner.cache import (
    get_dataset_cache_dir,
    get_split_cache_path,
    split_cache_params,
)

_ROOT = Path("/tmp/xai4tsc_cache")
_ENTRY = {
    "dataset": "GunPoint",
    "train_split": 0.8,
    "val_split": 0.1,
    "encode": "label",
    "layout": "bct",
    "use_predefined_splits": False,
    "init_params": {},
    "skip_models": False,
}


def _folder_name(split_seed=42, **overrides):
    params = split_cache_params({**_ENTRY, **overrides}, split_seed)
    return get_split_cache_path(_ROOT, "GunPoint", params).name


# ── get_dataset_cache_dir ─────────────────────────────────────────────────────


@pytest.mark.unit
def test_get_dataset_cache_dir_none_disables():
    assert get_dataset_cache_dir(None) is None


@pytest.mark.unit
def test_get_dataset_cache_dir_appends_datasets():
    assert get_dataset_cache_dir(_ROOT) == _ROOT / "datasets"


# ── get_split_cache_path ──────────────────────────────────────────────────────


@pytest.mark.unit
def test_get_split_cache_path_none_disables():
    assert get_split_cache_path(None, "GunPoint", {}) is None


@pytest.mark.unit
def test_folder_is_the_dataset_name_and_a_hash_under_splits():
    path = get_split_cache_path(_ROOT, "GunPoint", split_cache_params(_ENTRY, 42))
    assert path.parent == _ROOT / "splits"
    assert path.name.startswith("GunPoint_") and len(path.name) == len("GunPoint_") + 12


@pytest.mark.unit
def test_get_split_cache_path_is_stable_across_calls():
    # The cache key must be deterministic for identical logical params, otherwise
    # cached splits would never be reused.
    assert _folder_name() == _folder_name()


@pytest.mark.unit
@pytest.mark.parametrize(
    "override",
    [
        {"train_split": 0.7},
        {"val_split": 0.2},
        {"encode": "multihot"},
        {"layout": "btc"},
        {"use_predefined_splits": True},
        {"init_params": {"train_ratio": 0.6}},
        {"init_params": {"test_ratio": 0.3}},
        {"max_samples": 500},
        {"split_seed": 7},
    ],
)
def test_every_split_relevant_key_changes_the_folder(override):
    assert _folder_name(**override) != _folder_name()


@pytest.mark.unit
@pytest.mark.parametrize(
    "override",
    [{"train_split": 0.7}, {"val_split": 0.3}, {"stratify": False}, {"split_seed": 7}],
)
def test_predefined_splits_reuse_the_folder_when_an_ignored_key_changes(override):
    # The dataset's own partition ignores these, so a new folder would only hold a
    # byte-identical copy.
    predefined = {"use_predefined_splits": True}
    assert _folder_name(**predefined, **override) == _folder_name(**predefined)


@pytest.mark.unit
def test_predefined_splits_keep_the_seed_when_samples_are_restricted():
    # The seed picks which rows survive the restriction, so one folder must never
    # serve two seeds' subsamples.
    restricted = {"use_predefined_splits": True, "max_samples": 500}
    assert _folder_name(**restricted, split_seed=7) != _folder_name(**restricted)


@pytest.mark.unit
@pytest.mark.parametrize(
    "override",
    [{"init_params": {"train_ratio": 0.6}}, {"layout": "btc"}, {"max_samples": 50}],
)
def test_predefined_splits_still_key_on_what_shapes_the_partition(override):
    predefined = {"use_predefined_splits": True}
    assert _folder_name(**predefined, **override) != _folder_name(**predefined)


@pytest.mark.unit
def test_presentation_only_keys_keep_the_folder():
    assert (
        _folder_name(skip_models=True, download=False, sampling_rate=100)
        == _folder_name()
    )


# ── path in the key ──────────────────────────────────────────────────


@pytest.mark.unit
def test_different_paths_get_different_keys(tmp_path):
    # Two local datasets can share a name while pointing at different folders;
    # without the path in the key one would silently serve the other's data.
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    name_a = _folder_name(path=str(tmp_path / "a"))
    name_b = _folder_name(path=str(tmp_path / "b"))
    assert name_a != name_b
    assert name_a != _folder_name()


@pytest.mark.unit
def test_a_relative_and_an_absolute_path_share_a_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _folder_name(path="data") == _folder_name(path=str(tmp_path / "data"))
