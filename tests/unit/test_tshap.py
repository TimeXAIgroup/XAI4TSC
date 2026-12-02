"""
Unit tests for TSHAP: perturbation helpers, the explainer, and runner wiring.

The Shapley efficiency identity holds for *any* model, so these tests use tiny
analytic stub models instead of training a network — no I/O. They are real
``nn.Module`` subclasses returning **logits**, because TSHAP queries the model
the way Captum and Quantus do, by calling it; the softmax applied downstream
reproduces the probabilities each stub is defined by.
"""

import numpy as np
import pytest
import torch
from experiment_runner import explain as runner_explain
from sklearn.preprocessing import LabelEncoder
from torch import nn

from xai4tsc.utils.perturbation import baseline_replacement
from xai4tsc.xai import DataType, is_multi_target
from xai4tsc.xai._types import Explanation
from xai4tsc.xai.explain import generate_explanation
from xai4tsc.xai.feature_attribution import TSHAPExplainer

# ── stub models ───────────────────────────────────────────────────────────────


class _SumModel(nn.Module):
    """Two-class model whose class-1 logit is the sum of all inputs."""

    def forward(self, x):
        s = x.reshape(x.shape[0], -1).sum(dim=1)
        return torch.stack([torch.zeros_like(s), s], dim=1)


class _ChannelSumModel(nn.Module):
    """Class-1 logit is the sum of channel 0 only (channels are not symmetric)."""

    def forward(self, x):
        s = x[:, 0, :].sum(dim=1)
        return torch.stack([torch.zeros_like(s), s], dim=1)


class _ConstModel(nn.Module):
    """Constant logits, so the softmax is a fixed ``[0.3, 0.7]`` for any input."""

    def forward(self, x):
        logits = torch.log(torch.tensor([0.3, 0.7], dtype=x.dtype))
        return logits.expand(x.shape[0], 2)


def _make_exp(data, encoder=None):
    return Explanation(
        explainer="tshap",
        explanation_type="feature_attribution",
        exp_values=None,
        data=data.astype(np.float32),
        labels=np.zeros(len(data), dtype=int),
        indices=np.arange(len(data)),
        encoder=encoder,
        meta=None,
    )


# ── perturb_func ──────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_tshap_is_time_series_specific():
    assert TSHAPExplainer.data_applicability == {DataType.TIME_SERIES}


@pytest.mark.unit
def test_tshap_perturb_func_takes_a_callable():
    def custom(arr, indices, perturb_baseline, **kwargs):
        return arr

    expl = TSHAPExplainer(perturb_func=custom, perturb_baseline="mean")
    assert expl._perturb_func.func is custom
    assert TSHAPExplainer(perturb_baseline="mean")._perturb_func.func is (
        baseline_replacement
    )
    with pytest.raises(TypeError, match="perturb_func must be a callable"):
        TSHAPExplainer(perturb_func="mean")


@pytest.mark.unit
def test_tshap_binds_only_what_a_contract_function_names():
    # A Quantus-style function: no shape / rng / reference, kwargs pass through.
    calls = []

    def custom(arr, indices, perturb_baseline, offset):
        calls.append((arr.shape, indices.shape, perturb_baseline))
        out = arr.copy()
        out[np.arange(len(arr))[:, None], indices] = offset
        return out

    expl = TSHAPExplainer(
        perturb_func=custom,
        perturb_func_kwargs={"offset": 5.0},
        perturb_baseline="whatever",
        background_data=np.zeros((2, 2, 6), dtype=np.float32),
    )
    x = np.ones((2, 6), dtype=np.float32)
    x_bar = expl._full_background(x, np.random.default_rng(0))
    assert calls == [((1, 12), (1, 12), "whatever")]
    assert x_bar.shape == (2, 6)
    assert np.all(x_bar == 5.0)


@pytest.mark.unit
def test_tshap_passes_perturb_func_kwargs_to_baseline_replacement():
    x = np.array([[0.0, 2.0], [10.0, 30.0]], dtype=np.float32)  # (C, T)
    shared = TSHAPExplainer(perturb_baseline="mean")
    per_ch = TSHAPExplainer(
        perturb_baseline="mean", perturb_func_kwargs={"per_channel": True}
    )
    rng = np.random.default_rng(0)
    assert np.all(shared._full_background(x, rng) == 10.5)
    assert np.array_equal(per_ch._full_background(x, rng), [[1, 1], [20, 20]])


@pytest.mark.unit
def test_tshap_rejects_unknown_baseline():
    with pytest.raises(ValueError, match="perturb_baseline must be one of"):
        TSHAPExplainer(perturb_baseline="nope")


# ── Shapley correctness ───────────────────────────────────────────────────────


@pytest.mark.unit
def test_window_shapley_efficiency():
    """phi(w) + phi(comp) == f(x) - f(xbar) for a window and its complement."""
    rng = np.random.default_rng(0)
    model = _SumModel()
    expl = TSHAPExplainer(perturb_baseline="black", window_length=3, stride=1)
    x = rng.standard_normal((1, 10)).astype(np.float32)
    target = 1

    x_bar = expl._full_background(x, rng)
    f_x = expl._target_probs(model, x[None], target)[0]
    f_x_bar = expl._target_probs(model, x_bar[None], target)[0]

    mask = np.zeros_like(x, dtype=bool)
    mask[:, 2:5] = True
    phi = expl._phi_for_masks(model, x, x_bar, target, f_x, f_x_bar, [mask, ~mask])
    assert np.isclose(phi[0] + phi[1], f_x - f_x_bar, atol=1e-5)


@pytest.mark.unit
def test_constant_model_gives_zero_attribution():
    expl = TSHAPExplainer(perturb_baseline="black", window_length=3, stride=1)
    data = np.random.default_rng(1).standard_normal((2, 1, 12)).astype(np.float32)
    out = expl.explain(_ConstModel(), _make_exp(data), "cpu", targets=[1, 1])
    assert np.allclose(out, 0.0, atol=1e-6)


# ── shapes & dtype ────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_output_shape_and_dtype():
    data = np.random.default_rng(2).standard_normal((3, 2, 16)).astype(np.float32)
    expl = TSHAPExplainer(perturb_baseline="black", window_length=4, stride=2)
    out = expl.explain(_SumModel(), _make_exp(data), "cpu", targets=[1, 1, 1])
    assert out.shape == (3, 2, 16)
    assert out.dtype == np.float32


@pytest.mark.unit
def test_targets_all_path_shape():
    data = np.random.default_rng(3).standard_normal((2, 1, 12)).astype(np.float32)
    encoder = LabelEncoder().fit(np.array([0, 1]))
    exp = generate_explanation(
        explainer=TSHAPExplainer(window_length=3, stride=1, perturb_baseline="black"),
        model=_SumModel(),
        data=data,
        labels=np.array([0, 1]),
        targets="all",
        indices=[0, 1],
        encoder=encoder,
        device="cpu",
    )
    # (n_classes, n_samples, C, T)
    assert exp.exp_values.shape == (2, 2, 1, 12)
    assert is_multi_target(exp) is True


@pytest.mark.unit
def test_an_unknown_targets_option_is_rejected():
    data = np.zeros((2, 1, 12), dtype=np.float32)
    with pytest.raises(ValueError, match=r"targets must be one of \[.*'all'"):
        generate_explanation(
            TSHAPExplainer(perturb_baseline="mean"),
            model=_SumModel(),
            data=data,
            targets="labels",
        )


# ── channel modes ─────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_shared_mode_broadcasts_across_channels():
    data = np.random.default_rng(4).standard_normal((1, 3, 12)).astype(np.float32)
    expl = TSHAPExplainer(
        perturb_baseline="black", window_length=3, stride=1, channel_mode="shared"
    )
    out = expl.explain(_SumModel(), _make_exp(data), "cpu", targets=[1])
    assert np.allclose(out[0, 0], out[0, 1])
    assert np.allclose(out[0, 0], out[0, 2])


@pytest.mark.unit
def test_per_channel_mode_resolves_channels():
    data = np.random.default_rng(5).standard_normal((1, 2, 12)).astype(np.float32)
    expl = TSHAPExplainer(
        perturb_baseline="black",
        window_length=3,
        stride=1,
        channel_mode="per_channel",
    )
    # Only channel 0 drives the prediction → channel 1 gets ~zero attribution.
    out = expl.explain(_ChannelSumModel(), _make_exp(data), "cpu", targets=[1])
    assert out.shape == (1, 2, 12)
    assert np.abs(out[0, 1]).max() < 1e-6
    assert np.abs(out[0, 0]).max() > 1e-6


@pytest.mark.unit
def test_invalid_channel_mode_raises():
    with pytest.raises(ValueError, match="channel_mode"):
        TSHAPExplainer(channel_mode="nonsense")


# ── ROI ───────────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_roi_sharpens_to_uniform_regions():
    # Signal localised to timesteps 5:8 → ROI keeps that region, zeros elsewhere.
    x = np.zeros((1, 1, 15), dtype=np.float32)
    x[0, 0, 5:8] = 3.0
    expl = TSHAPExplainer(perturb_baseline="black", window_length=3, stride=1, roi=True)
    out = expl.explain(_SumModel(), _make_exp(x[0][None]), "cpu", targets=[1])[0, 0]
    assert (np.abs(out) < 1e-9).any()  # zeros outside the region
    nonzero = out[np.abs(out) > 1e-9]
    assert nonzero.size > 0
    # Values are assigned uniformly within each region.
    assert np.unique(np.round(nonzero, 5)).size <= 2


@pytest.mark.unit
def test_roi_no_relevant_windows_returns_zeros():
    # A constant model yields φ ≡ 0, so no window crosses the ROI threshold.
    data = np.random.default_rng(9).standard_normal((1, 1, 14)).astype(np.float32)
    expl = TSHAPExplainer(perturb_baseline="black", window_length=3, stride=1, roi=True)
    out = expl.explain(_ConstModel(), _make_exp(data), "cpu", targets=[1])
    assert out.shape == (1, 1, 14)
    assert np.all(out == 0.0)


@pytest.mark.unit
def test_roi_per_channel_runs():
    data = np.random.default_rng(10).standard_normal((1, 2, 14)).astype(np.float32)
    expl = TSHAPExplainer(
        perturb_baseline="black",
        window_length=3,
        stride=2,
        roi=True,
        channel_mode="per_channel",
    )
    out = expl.explain(_ChannelSumModel(), _make_exp(data), "cpu", targets=[1])
    assert out.shape == (1, 2, 14)
    assert np.all(np.isfinite(out))
    # The inert channel stays exactly zero after ROI sharpening.
    assert np.all(out[0, 1] == 0.0)


# ── window-coverage edges ─────────────────────────────────────────────────────


@pytest.mark.unit
def test_single_window_when_length_ge_series():
    # window_length=1.0 (fraction) → one window spanning the whole series.
    data = np.random.default_rng(11).standard_normal((1, 1, 8)).astype(np.float32)
    expl = TSHAPExplainer(perturb_baseline="black", window_length=1.0, stride=1)
    out = expl.explain(_SumModel(), _make_exp(data), "cpu", targets=[1])
    assert out.shape == (1, 1, 8)
    assert np.all(np.isfinite(out))


@pytest.mark.unit
def test_large_stride_still_covers_endpoints():
    # stride larger than the window count must still attribute the final timestep.
    data = np.random.default_rng(12).standard_normal((1, 1, 12)).astype(np.float32)
    expl = TSHAPExplainer(perturb_baseline="black", window_length=3, stride=100)
    out = expl.explain(_SumModel(), _make_exp(data), "cpu", targets=[1])[0, 0]
    assert out.shape == (12,)
    assert np.all(np.isfinite(out))
    assert np.abs(out[-1]) > 0  # last timestep is covered, not left at zero


# ── determinism & window length ───────────────────────────────────────────────


@pytest.mark.unit
def test_gaussian_baseline_deterministic_with_seed():
    data = np.random.default_rng(6).standard_normal((1, 1, 12)).astype(np.float32)
    kw = dict(
        perturb_baseline="gaussian",
        window_length=3,
        stride=1,
        n_perturb_samples=3,
        seed=42,
    )
    a = TSHAPExplainer(**kw).explain(_SumModel(), _make_exp(data), "cpu", [1])
    b = TSHAPExplainer(**kw).explain(_SumModel(), _make_exp(data), "cpu", [1])
    assert np.array_equal(a, b)


@pytest.mark.unit
def test_window_length_fraction_and_int():
    expl = TSHAPExplainer(window_length=0.1, perturb_baseline="black")
    assert expl._window_len(100) == 10
    expl_int = TSHAPExplainer(window_length=5, perturb_baseline="black")
    assert expl_int._window_len(100) == 5
    # Clamped to series length.
    assert expl_int._window_len(3) == 3


# ── centroid / background guard ───────────────────────────────────────────────


@pytest.mark.unit
def test_centroid_constructed_from_background_data():
    bg = np.stack([np.full((1, 6), 2.0), np.full((1, 6), 4.0)]).astype(
        np.float32
    )  # (2, 1, 6)
    expl = TSHAPExplainer(perturb_baseline="centroid", background_data=bg)
    assert expl.centroid.shape == (1, 6)
    assert np.allclose(expl.centroid, 3.0)


@pytest.mark.unit
def test_centroid_without_background_raises():
    with pytest.raises(ValueError, match="background_data"):
        TSHAPExplainer(perturb_baseline="centroid", background_data=None)


@pytest.mark.unit
def test_an_array_baseline_reaches_a_quantus_function():
    from quantus.functions.perturb_func import (
        batch_baseline_replacement_by_indices,
    )

    expl = TSHAPExplainer(
        perturb_func=batch_baseline_replacement_by_indices,
        perturb_baseline=np.full((1, 12), 7.0),
    )
    x = np.zeros((2, 6), dtype=np.float32)
    assert np.all(expl._full_background(x, np.random.default_rng(0)) == 7.0)


@pytest.mark.unit
def test_centroid_background_is_the_mean_of_background_data():
    bg = np.stack([np.full((1, 6), 2.0), np.full((1, 6), 4.0)]).astype(np.float32)
    expl = TSHAPExplainer(perturb_baseline="centroid", background_data=bg)
    x = np.zeros((1, 6), dtype=np.float32)
    assert np.all(expl._full_background(x, np.random.default_rng(0)) == 3.0)


@pytest.mark.unit
def test_black_and_white_are_the_sample_min_and_max():
    x = np.array([[-2.0, 1.0, 4.0]], dtype=np.float32)
    rng = np.random.default_rng(0)
    black = TSHAPExplainer(perturb_baseline="black")._full_background(x, rng)
    white = TSHAPExplainer(perturb_baseline="white")._full_background(x, rng)
    assert np.all(black == -2.0)
    assert np.all(white == 4.0)


@pytest.mark.unit
def test_non_array_background_data_raises():
    with pytest.raises(TypeError, match="numpy array"):
        TSHAPExplainer(background_data="train_set")


# ── runner: background-data selector resolution ───────────────────────────────


@pytest.mark.unit
def test_resolve_background_data_known_selector():
    train = np.zeros((4, 1, 6), dtype=np.float32)
    splits = {"train_set": train, "test_set": None, "val_set": None}
    assert runner_explain._resolve_background_data("train_set", splits) is train


@pytest.mark.unit
def test_resolve_background_data_unknown_selector_warns(caplog):
    with caplog.at_level("WARNING", logger="xai4tsc.runner.explain"):
        out = runner_explain._resolve_background_data("bogus", {"train_set": None})
    assert out is None
    assert "unknown background_data selector" in caplog.text.lower()


@pytest.mark.unit
def test_resolve_background_data_none_and_passthrough():
    assert runner_explain._resolve_background_data(None, {}) is None
    arr = np.zeros((1, 1, 3))
    assert runner_explain._resolve_background_data(arr, {}) is arr


# ── bare nn.Module support ────────────────────────────────────────────────────


@pytest.mark.unit
def test_tshap_explains_a_bare_nn_module():
    """
    TSHAP must work on a plain ``nn.Module``, which is what its signature promises.

    It previously called ``ModelBase.predict`` from ``_target_probs``, so anything
    but a ``ModelBase`` raised ``AttributeError`` on every call.
    """
    bare = nn.Sequential(nn.Flatten(), nn.Linear(16, 2))
    data = np.random.randn(2, 1, 16).astype(np.float32)

    out = TSHAPExplainer(window_length=0.25, stride=4, perturb_baseline="mean").explain(
        bare, _make_exp(data), "cpu", targets=[1, 1]
    )

    assert out.shape == data.shape
    assert np.all(np.isfinite(out))


@pytest.mark.unit
def test_tshap_infers_targets_from_a_bare_nn_module():
    """The ``targets is None`` fallback must not need ``ModelBase`` either."""
    bare = nn.Sequential(nn.Flatten(), nn.Linear(16, 2))
    data = np.random.randn(2, 1, 16).astype(np.float32)

    out = TSHAPExplainer(window_length=0.25, stride=4, perturb_baseline="mean").explain(
        bare, _make_exp(data), "cpu", targets=None
    )

    assert out.shape == data.shape


@pytest.mark.unit
def test_batch_size_bounds_each_forward_pass_and_keeps_the_result():
    # The masked variants of one sample number about 2 T / stride, which on a
    # long series is thousands of full-length series in one forward pass.
    data = np.random.default_rng(0).standard_normal((2, 1, 40)).astype(np.float32)
    model = _SumModel()
    sizes = []
    model.register_forward_pre_hook(lambda _m, args: sizes.append(len(args[0])))
    params = {"window_length": 5, "stride": 1, "perturb_baseline": "mean"}

    one_pass = TSHAPExplainer(**params).explain(model, _make_exp(data), "cpu", None)
    assert max(sizes) > 7, "the unbatched variants exceed the bound below"
    sizes.clear()
    batched = TSHAPExplainer(**params, batch_size=7).explain(
        model, _make_exp(data), "cpu", None
    )

    assert max(sizes) <= 7
    np.testing.assert_allclose(batched, one_pass, rtol=1e-6)
