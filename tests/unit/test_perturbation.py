"""Unit tests for the perturbation contract and ``baseline_replacement``."""

import numpy as np
import pytest
import quantus
import torch
from quantus.functions.perturb_func import batch_baseline_replacement_by_indices
from torch import nn

from xai4tsc.utils.perturbation import baseline_replacement


def _batch():
    arr = np.random.default_rng(0).standard_normal((3, 2 * 5)).astype(np.float32)
    indices = np.array([[0, 3, 7], [1, 5, 9], [2, 4, 6]])
    return arr, indices


@pytest.mark.unit
@pytest.mark.parametrize("baseline", [0.0, 2, -1.5, "mean", "black", "white"])
def test_matches_quantus_bit_for_bit(baseline):
    arr, indices = _batch()
    ours = baseline_replacement(arr, indices, baseline)
    theirs = batch_baseline_replacement_by_indices(arr, indices, baseline)
    assert ours.dtype == theirs.dtype
    assert np.array_equal(ours, theirs)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["mean", "min", "max"])
def test_per_channel_uses_each_channels_statistic(name):
    arr, indices = _batch()
    out = baseline_replacement(arr, indices, name, shape=(2, 5), per_channel=True)
    stat = getattr(arr.reshape(3, 2, 5), name)(axis=2)  # (B, C)
    for b in range(3):
        for i in indices[b]:
            assert out[b, i] == np.float32(stat[b, i // 5])


@pytest.mark.unit
def test_uniform_draws_one_value_per_sample_and_repeats_with_the_same_rng():
    arr, indices = _batch()
    a = baseline_replacement(arr, indices, "uniform", rng=np.random.default_rng(1))
    b = baseline_replacement(arr, indices, "uniform", rng=np.random.default_rng(1))
    assert np.array_equal(a, b)
    values = a[np.arange(3)[:, None], indices]
    assert np.all(values == values[:, :1])  # one value per sample
    assert len(np.unique(values[:, 0])) == 3
    assert np.all((values >= 0.0) & (values < 1.0))


@pytest.mark.unit
def test_gaussian_repeats_with_the_same_rng_and_leaves_other_positions():
    arr, indices = _batch()
    a = baseline_replacement(arr, indices, "gaussian", rng=np.random.default_rng(1))
    b = baseline_replacement(arr, indices, "gaussian", rng=np.random.default_rng(1))
    assert np.array_equal(a, b)
    keep = np.ones_like(arr, dtype=bool)
    keep[np.arange(3)[:, None], indices] = False
    assert np.array_equal(a[keep], arr[keep])


@pytest.mark.unit
def test_centroid_reads_the_reference():
    arr, indices = _batch()
    ref = np.arange(10, dtype=np.float32)
    out = baseline_replacement(arr, indices, "centroid", reference=ref)
    assert np.array_equal(out[np.arange(3)[:, None], indices], ref[indices])


@pytest.mark.unit
def test_arr_is_not_modified():
    arr, indices = _batch()
    before = arr.copy()
    for baseline in (0.0, "mean", "gaussian", "uniform"):
        baseline_replacement(arr, indices, baseline)
    assert np.array_equal(arr, before)


@pytest.mark.unit
def test_numbers_work_on_complex_input_and_names_raise():
    arr = np.ones((1, 4), dtype=complex)
    out = baseline_replacement(arr, np.array([[1, 2]]), 0.0)
    assert np.array_equal(out, [[1, 0, 0, 1]])
    with pytest.raises(ValueError, match="complex"):
        baseline_replacement(arr, np.array([[1]]), "mean")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"perturb_baseline": "mean", "shape": (3, 5)}, ValueError, "does not fit"),
        ({"perturb_baseline": "centroid"}, ValueError, "reference"),
        ({"perturb_baseline": "random"}, ValueError, "Unknown perturb_baseline"),
        ({"perturb_baseline": "mean", "per_channel": True}, ValueError, "shape"),
    ],
)
def test_invalid_calls_raise(kwargs, error, match):
    arr, indices = _batch()
    with pytest.raises(error, match=match):
        baseline_replacement(arr, indices, **kwargs)


@pytest.mark.unit
def test_a_tensor_raises():
    arr, indices = _batch()
    with pytest.raises(TypeError, match="numpy"):
        baseline_replacement(torch.from_numpy(arr), indices, 0.0)


@pytest.mark.unit
def test_runs_as_perturb_func_of_a_quantus_pixel_flipping_metric():
    model = nn.Sequential(nn.Flatten(), nn.Linear(10, 2)).eval()
    x = np.random.default_rng(0).standard_normal((2, 1, 10)).astype(np.float32)
    a = np.abs(x)
    metric = quantus.PixelFlipping(
        perturb_func=baseline_replacement,
        perturb_baseline="black",
        features_in_step=2,
        disable_warnings=True,
    )
    scores = metric(
        model=model,
        x_batch=x,
        y_batch=np.array([0, 1]),
        a_batch=a,
        device="cpu",
        channel_first=True,
    )
    assert np.all(np.isfinite(np.asarray(scores)))
