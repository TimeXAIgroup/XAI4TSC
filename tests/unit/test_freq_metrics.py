"""
Unit tests for the Phase 3 frequency / time-frequency evaluation metrics.

Covers the RFFTransform (Step 0), the EvaluatorBase.real_attribution invariant,
the FrequencyEvaluator / TimeFrequencyEvaluator metrics on both
real (FreqRISE) and complex (explanation-space wrapper) relevance, their
required_domains declarations, and the config-level domain-compatibility check.
"""

import numpy as np
import pytest
import torch
from torch import nn

from xai4tsc import EvaluatorBase
from xai4tsc.evaluation.evaluate import (
    METRICS,
    NotScorableError,
    check_scorable,
    evaluate,
)
from xai4tsc.evaluation.frequency_evaluate import FrequencyEvaluator
from xai4tsc.evaluation.timefrequency_auc import (
    TimeFrequencyAUCEvaluator,
)
from xai4tsc.evaluation.timefrequency_perturbation import (
    TimeFrequencyEvaluator,
)
from xai4tsc.utils import RFFTransform, STFTransform
from xai4tsc.xai import Domain
from xai4tsc.xai._types import Explanation
from xai4tsc.xai.explain import EXPLAINERS, _get_explanation


def _stft():
    return STFTransform(n_fft=16, win_length=16, hop_length=4)


class _TinyNet(nn.Module):
    def __init__(self, channels: int, timesteps: int, n_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(channels * timesteps, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


def _explain(method, params, data, labels, model):
    return _get_explanation(
        explainer=EXPLAINERS[method](**params),
        model=model,
        data=data,
        labels=labels,
        encoder=None,
        targets="label",
        device="cpu",
        orig_indices=np.arange(len(data)),
    )[0]


# ── RFFTransform (Step 0) ─────────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.parametrize("t_len", [32, 31])
def test_rfftransform_round_trip(t_len):
    x = torch.randn(3, 1, t_len)
    r = RFFTransform()
    fwd = r.forward(x)
    assert fwd.shape == (3, 1, t_len // 2 + 1)
    assert torch.is_complex(fwd)
    recon = r.inverse(fwd)
    assert recon.shape == x.shape
    assert torch.allclose(recon, x, atol=1e-5)


@pytest.mark.unit
def test_freqrise_fft_exposes_rfftransform():
    data = np.random.default_rng(0).standard_normal((2, 1, 32)).astype(np.float32)
    model = _TinyNet(1, 32, 2).eval()
    exp = _explain(
        "freqrise",
        {
            "domain": "fft",
            "num_batches": 2,
            "masks_per_batch": 2,
            "num_cells": 8,
            "seed": 0,
        },
        data,
        np.array([0, 1], dtype=np.int64),
        model,
    )
    assert isinstance(exp.transform, RFFTransform)
    assert exp.transform.forward(torch.as_tensor(data)).shape == exp.exp_values.shape


# ── real_attribution invariant ────────────────────────────────────────────────


@pytest.mark.unit
def test_real_attribution_reduces_complex():
    a = np.array([3 + 4j, 0 + 1j], dtype=np.complex64)
    out = EvaluatorBase.real_attribution(a)
    assert not np.iscomplexobj(out)
    np.testing.assert_allclose(out, [5.0, 1.0], atol=1e-5)


@pytest.mark.unit
def test_real_attribution_passes_real_through_and_none():
    a = np.array([-1.0, 2.0], dtype=np.float32)
    assert EvaluatorBase.real_attribution(a) is a  # untouched (signed preserved)
    assert EvaluatorBase.real_attribution(None) is None


# ── metric registration + required_domains ────────────────────────────────────


@pytest.mark.unit
def test_freq_metrics_registered_and_required_domains():
    assert METRICS["Frequency Perturbation"] is FrequencyEvaluator
    assert METRICS["Time-Frequency Perturbation"] is TimeFrequencyEvaluator
    assert FrequencyEvaluator.required_domains == {Domain.FREQUENCY}
    assert TimeFrequencyEvaluator.required_domains == {Domain.TIME_FREQUENCY}


# ── FrequencyPerturbation (real + complex relevance via evaluate) ─────────────


@pytest.mark.unit
def test_frequency_perturbation_on_real_relevance():
    data = np.random.default_rng(1).standard_normal((4, 1, 32)).astype(np.float32)
    labels = np.array([0, 1, 2, 0], dtype=np.int64)
    model = _TinyNet(1, 32, 3).eval()
    exp = _explain(
        "freqrise",
        {
            "domain": "fft",
            "num_batches": 3,
            "masks_per_batch": 4,
            "num_cells": 8,
            "seed": 0,
        },
        data,
        labels,
        model,
    )
    res = np.asarray(
        evaluate(
            FrequencyEvaluator(features_in_step=3),
            model=model,
            explanation=exp,
            data=data,
            labels=labels,
        )
    )
    assert res.shape[0] == 4
    assert np.isfinite(res).all()


@pytest.mark.unit
def test_frequency_perturbation_on_complex_relevance():
    # FrequencyExplainer relevance is complex; the boundary reduces it to magnitude.
    data = np.random.default_rng(2).standard_normal((3, 1, 32)).astype(np.float32)
    labels = np.array([0, 1, 2], dtype=np.int64)
    model = _TinyNet(1, 32, 3).eval()
    exp = _explain("frequency", {}, data, labels, model)
    assert np.iscomplexobj(exp.exp_values)
    res = np.asarray(
        evaluate(
            FrequencyEvaluator(features_in_step=4),
            model=model,
            explanation=exp,
            data=data,
            labels=labels,
        )
    )
    assert res.shape[0] == 3
    assert np.isfinite(res).all()


@pytest.mark.unit
def test_frequency_perturbation_aoc_mode():
    data = np.random.default_rng(3).standard_normal((3, 1, 32)).astype(np.float32)
    labels = np.array([0, 1, 0], dtype=np.int64)
    model = _TinyNet(1, 32, 2).eval()
    exp = _explain(
        "freqrise",
        {
            "domain": "fft",
            "num_batches": 2,
            "masks_per_batch": 4,
            "num_cells": 8,
            "seed": 0,
        },
        data,
        labels,
        model,
    )
    res = evaluate(
        FrequencyEvaluator(features_in_step=3, return_aoc_per_sample=True),
        model=model,
        explanation=exp,
        data=data,
        labels=labels,
    )
    assert isinstance(res, list)
    assert len(res) == 3
    assert all(np.isfinite(r) for r in res)


@pytest.mark.unit
def test_frequency_perturbation_puts_the_model_in_eval_mode():
    # evaluate() sets eval mode, but an evaluator's own evaluate() can be called
    # directly with a model still in train mode; dropout would then move every
    # point of the curve from one call to the next.
    data = np.random.default_rng(5).standard_normal((3, 1, 32)).astype(np.float32)
    labels = np.array([0, 1, 0], dtype=np.int64)
    model = nn.Sequential(nn.Dropout(0.5), _TinyNet(1, 32, 2)).eval()
    exp = _explain("frequency", {}, data, labels, model)
    metric = FrequencyEvaluator(features_in_step=4)

    first = metric.evaluate(model.train(), exp, data, labels)
    second = metric.evaluate(model.train(), exp, data, labels)

    assert not model.training
    np.testing.assert_array_equal(first, second)


@pytest.mark.unit
def test_frequency_perturbation_batches_its_forward_passes(monkeypatch):
    # A large test set would otherwise go through the model in one pass per step.
    import xai4tsc.evaluation.frequency_evaluate as fe

    data = np.random.default_rng(6).standard_normal((5, 1, 32)).astype(np.float32)
    labels = np.array([0, 1, 0, 1, 0], dtype=np.int64)
    model = _TinyNet(1, 32, 2).eval()
    exp = _explain("frequency", {}, data, labels, model)
    metric = FrequencyEvaluator(features_in_step=4)
    whole = metric.evaluate(model, exp, data, labels)

    seen = []
    real = fe.predict_probs
    monkeypatch.setattr(
        fe, "predict_probs", lambda m, x, b=None: seen.append(b) or real(m, x, b)
    )
    batched = evaluate(metric, model, exp, data, labels, call_params={"batch_size": 2})

    assert set(seen) == {2}
    np.testing.assert_allclose(batched, whole, rtol=1e-6)


# ── TimeFrequency metrics ─────────────────────────────────────────────────────


@pytest.mark.unit
def test_timefrequency_perturbation():
    data = np.random.default_rng(4).standard_normal((2, 1, 64)).astype(np.float32)
    labels = np.array([0, 1], dtype=np.int64)
    model = _TinyNet(1, 64, 2).eval()
    exp = _explain(
        "timefrequency",
        {"transform": _stft()},
        data,
        labels,
        model,
    )
    res = np.asarray(
        evaluate(
            TimeFrequencyEvaluator(features_in_step=5),
            model=model,
            explanation=exp,
            data=data,
            labels=labels,
        )
    )
    assert res.shape[0] == 2
    assert np.isfinite(res).all()


# ── pluggable perturbation ────────────────────────────────────────────────────


def _old_zero_replacement(arr, indices, perturb_baseline):
    """Replace row by row, as the native evaluators did before the contract."""
    out = arr.copy()
    for b in range(out.shape[0]):
        out[b, indices[b]] = perturb_baseline
    return out


def _coefficient_case(metric_cls):
    data = np.random.default_rng(5).standard_normal((3, 1, 64)).astype(np.float32)
    transform = RFFTransform() if metric_cls is FrequencyEvaluator else _stft()
    a = np.random.default_rng(6).standard_normal(
        tuple(transform.forward(torch.as_tensor(data)).shape)
    )
    exp = Explanation(
        explainer=None,
        explanation_type="feature_attribution",
        exp_values=a.astype(np.float32),
        data=data,
        labels=None,
        indices=np.arange(3),
        encoder=None,
        meta={},
        transform=transform,
    )
    return _TinyNet(1, 64, 2).eval(), exp, data, np.array([0, 1, 0])


@pytest.mark.unit
@pytest.mark.parametrize("metric_cls", [FrequencyEvaluator, TimeFrequencyEvaluator])
@pytest.mark.parametrize("baseline", [0.0, 0.5])
def test_default_perturbation_scores_as_before(metric_cls, baseline):
    model, exp, data, labels = _coefficient_case(metric_cls)
    default = metric_cls(perturb_baseline=baseline, return_aoc_per_sample=True)
    old = metric_cls(
        perturb_baseline=baseline,
        return_aoc_per_sample=True,
        perturb_func=_old_zero_replacement,
    )
    assert default.evaluate(model, exp, data, labels) == old.evaluate(
        model, exp, data, labels
    )


@pytest.mark.unit
@pytest.mark.parametrize("metric_cls", [FrequencyEvaluator, TimeFrequencyEvaluator])
def test_a_custom_perturb_func_is_used_with_its_kwargs_and_shape(metric_cls):
    model, exp, data, labels = _coefficient_case(metric_cls)
    calls = []

    def custom(arr, indices, perturb_baseline, scale, shape):
        calls.append((perturb_baseline, scale, shape))
        out = arr.copy()
        out[np.arange(len(arr))[:, None], indices] *= scale
        return out

    metric = metric_cls(
        perturb_func=custom, perturb_func_kwargs={"scale": 0.0}, perturb_baseline=7
    )
    metric.evaluate(model, exp, data, labels)
    coeff_shape = tuple(exp.transform.forward(torch.as_tensor(data)).shape[1:])
    assert calls
    assert set(calls) == {(7, 0.0, coeff_shape)}


@pytest.mark.unit
@pytest.mark.parametrize("metric_cls", [FrequencyEvaluator, TimeFrequencyEvaluator])
def test_a_baseline_name_raises_on_complex_coefficients(metric_cls):
    model, exp, data, labels = _coefficient_case(metric_cls)
    with pytest.raises(ValueError, match="complex"):
        metric_cls(perturb_baseline="mean").evaluate(model, exp, data, labels)


# ── TimeFrequencyAUC (ground-truth localization) ──────────────────────────────


def _gt_meta(n, freq=7, pos=0, length=None, channel=0):
    """One discriminative region per sample at *freq* (class key 0)."""
    region = {"channel": channel, "pos": pos, "len": length, "freq": freq, "phase": 0.0}
    return [
        {"ground_truth": {0: [dict(region)]}, "non_discriminative": []}
        for _ in range(n)
    ]


def _freq_explanation(a, data, metadata, transform):
    return Explanation(
        explainer="x",
        explanation_type="feature_attribution",
        exp_values=a,
        data=data,
        labels=np.zeros(len(data), dtype=np.int64),
        indices=np.arange(len(data)),
        encoder=None,
        meta={},
        explanation_domain=Domain.FREQUENCY,
        transform=transform,
        metadata=metadata,
    )


@pytest.mark.unit
def test_tfauc_registered_and_required_domains():
    assert METRICS["Time-Frequency AUC"] is TimeFrequencyAUCEvaluator
    assert TimeFrequencyAUCEvaluator.required_domains == {
        Domain.FREQUENCY,
        Domain.TIME_FREQUENCY,
    }


@pytest.mark.unit
def test_tfauc_perfect_localization_scores_one():
    t_len, n = 64, 4
    data = np.random.default_rng(0).standard_normal((n, 1, t_len)).astype(np.float32)
    rfft = RFFTransform()
    rfft.forward(torch.as_tensor(data))
    n_freq = t_len // 2 + 1
    a = np.full((n, 1, n_freq), 0.01, dtype=np.float32)
    a[:, :, 7] = 9.0  # all relevance on the discriminative bin
    exp = _freq_explanation(a, data, _gt_meta(n, freq=7), rfft)
    res = evaluate(
        TimeFrequencyAUCEvaluator(return_aggregate=True),
        model=_TinyNet(1, t_len, 2).eval(),
        explanation=exp,
        data=data,
        labels=np.zeros(n, dtype=np.int64),
    )
    assert res == pytest.approx(1.0)


@pytest.mark.unit
def test_tfauc_per_sample_and_random_baseline():
    t_len, n = 64, 4
    data = np.random.default_rng(1).standard_normal((n, 1, t_len)).astype(np.float32)
    rfft = RFFTransform()
    rfft.forward(torch.as_tensor(data))
    n_freq = t_len // 2 + 1
    a = np.random.default_rng(2).random((n, 1, n_freq)).astype(np.float32)
    exp = _freq_explanation(a, data, _gt_meta(n, freq=11), rfft)
    res = evaluate(
        TimeFrequencyAUCEvaluator(return_aggregate=False),
        model=_TinyNet(1, t_len, 2).eval(),
        explanation=exp,
        data=data,
        labels=np.zeros(n, dtype=np.int64),
    )
    assert isinstance(res, list) and len(res) == n
    assert all(0.0 <= r <= 1.0 for r in res)


@pytest.mark.unit
def test_tfauc_without_any_region_is_not_scorable():
    # No sample has a region (e.g. all carry the all-zero label): nothing to score.
    t_len, n = 64, 2
    data = np.random.default_rng(3).standard_normal((n, 1, t_len)).astype(np.float32)
    rfft = RFFTransform()
    rfft.forward(torch.as_tensor(data))
    n_freq = t_len // 2 + 1
    a = np.random.default_rng(4).random((n, 1, n_freq)).astype(np.float32)
    empty_meta = [{"ground_truth": {}, "non_discriminative": []} for _ in range(n)]
    exp = _freq_explanation(a, data, empty_meta, rfft)
    with pytest.raises(NotScorableError) as info:
        evaluate(
            TimeFrequencyAUCEvaluator(return_aggregate=True),
            model=_TinyNet(1, t_len, 2).eval(),
            explanation=exp,
            data=data,
            labels=np.zeros(n, dtype=np.int64),
        )
    assert info.value.reason == "ground_truth"


@pytest.mark.unit
def test_tfauc_without_metadata_is_not_scorable():
    data = np.zeros((2, 1, 8), dtype=np.float32)
    exp = _freq_explanation(
        np.zeros((2, 1, 5), dtype=np.float32), data, None, RFFTransform()
    )
    metric = TimeFrequencyAUCEvaluator()
    with pytest.raises(NotScorableError) as info:
        check_scorable(metric, exp)
    assert info.value.reason == "ground_truth"
    # Called directly, the metric refuses the same way rather than returning nan,
    # and an empty list is no metadata either.
    for metadata in (None, []):
        exp.metadata = metadata
        with pytest.raises(NotScorableError, match="no metadata"):
            metric.evaluate(None, exp, data, np.zeros(2, dtype=np.int64))


# ── domain-compatibility validation (config_sanity_check) ─────────────────────


def _cfg(explainer_method, metric_name):
    return {
        "general": {},
        "train_config": {"models": [{"model": "FCN"}]},
        "explanation_config": {"explainers": [{"explainer": explainer_method}]},
        "evaluation_config": {"metrics": [{"metric": metric_name}]},
    }


@pytest.mark.unit
def test_config_rejects_incompatible_metric():
    from experiment_runner.config import config_sanity_check

    with pytest.raises(ValueError, match="requires an explanation in domain"):
        config_sanity_check(_cfg("Integrated_Gradients", "Frequency Perturbation"))


@pytest.mark.unit
def test_config_accepts_compatible_metric():
    from experiment_runner.config import config_sanity_check

    assert config_sanity_check(_cfg("FreqRISE", "Frequency Perturbation"))


@pytest.mark.unit
def test_config_rejects_tfauc_on_time_domain_explainer():
    from experiment_runner.config import config_sanity_check

    with pytest.raises(ValueError, match="requires an explanation in domain"):
        config_sanity_check(_cfg("Integrated_Gradients", "Time-Frequency AUC"))


@pytest.mark.unit
def test_config_accepts_tfauc_on_frequency_explainer():
    from experiment_runner.config import config_sanity_check

    assert config_sanity_check(_cfg("FreqRISE", "Time-Frequency AUC"))


@pytest.mark.unit
def test_config_rejects_quantus_metric_without_a_time_explainer():
    # Quantus metrics that perturb the input need a time-domain explanation; a
    # frequency-only config pairing one with them cannot produce a single score.
    from experiment_runner.config import config_sanity_check

    with pytest.raises(ValueError, match="requires an explanation in domain"):
        config_sanity_check(_cfg("FreqRISE", "Pixel-Flipping"))


@pytest.mark.unit
def test_config_accepts_an_attribution_only_metric_on_a_frequency_explainer():
    # Complexity reads only the attribution, so it applies in any domain.
    from experiment_runner.config import config_sanity_check

    assert config_sanity_check(_cfg("FreqRISE", "Complexity"))


@pytest.mark.unit
def test_tfauc_warns_on_a_rate_mismatch_and_scores_the_same(caplog):
    t_len, n = 64, 2
    data = np.random.default_rng(4).standard_normal((n, 1, t_len)).astype(np.float32)
    a = np.random.default_rng(5).random((n, 1, t_len // 2 + 1)).astype(np.float32)
    meta = [{**row, "sampling_rate": 64} for row in _gt_meta(n, freq=11)]

    def score(fs):
        rfft = RFFTransform(fs=fs)
        rfft.forward(torch.as_tensor(data))
        return evaluate(
            TimeFrequencyAUCEvaluator(return_aggregate=False),
            model=_TinyNet(1, t_len, 2).eval(),
            explanation=_freq_explanation(a, data, meta, rfft),
            data=data,
            labels=np.zeros(n, dtype=np.int64),
        )

    plain = score(None)
    with caplog.at_level("WARNING"):
        assert score(128.0) == plain
    assert "the transform's fs is 128 Hz" in caplog.text
