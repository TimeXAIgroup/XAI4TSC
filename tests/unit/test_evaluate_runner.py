"""Unit tests for the runner's metric adapter in experiment_runner/evaluate.py."""

import numpy as np
import pytest
from experiment_runner.evaluate import build_evaluator
from experiment_runner.lookups import build_perturb_func
from quantus.functions.perturb_func import batch_baseline_replacement_by_indices

from xai4tsc.utils.perturbation import baseline_replacement


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "func"),
    [
        (
            "batch_baseline_replacement_by_indices",
            batch_baseline_replacement_by_indices,
        ),
        ("baseline_replacement", baseline_replacement),
    ],
)
def test_build_perturb_func_names_a_contract_function(name, func):
    assert build_perturb_func(name) is func


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "math.sqrt",
        "garbage",
        "random",
        # Quantus functions outside the batched contract are not in the lookup.
        "baseline_replacement_by_indices",
        "batched_translation",
        "baseline_replacement_by_mask",
        "baseline_replacement_by_shift",
        "noisy_linear_imputation",
    ],
)
def test_build_perturb_func_rejects_anything_else(name):
    with pytest.raises(ValueError, match="Unknown perturb_func"):
        build_perturb_func(name)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["black", "white", "mean", "uniform"])
def test_a_quantus_baseline_name_as_perturb_func_says_to_set_the_baseline(name):
    conf = {
        "metric": "Region Segmentation",
        "init_params": {"perturb_func": name},
        "call_params": {},
    }
    with pytest.raises(
        ValueError, match=rf"Region Segmentation: .*Set perturb_baseline: {name}\.$"
    ):
        build_evaluator(conf)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["min", "max", "centroid", "gaussian"])
def test_one_of_our_baseline_names_also_names_baseline_replacement(name):
    with pytest.raises(
        ValueError,
        match=f"perturb_baseline: {name} together with perturb_func: "
        "baseline_replacement",
    ):
        build_perturb_func(name)


@pytest.mark.unit
def test_baseline_replacement_reaches_a_quantus_metric_tshap_and_a_native_metric():
    from experiment_runner.explain import _build_from_entry

    params = {"perturb_func": "baseline_replacement"}
    quantus_metric = build_evaluator(
        {"metric": "Pixel-Flipping", "init_params": params}
    )
    native = build_evaluator(
        {"metric": "Frequency Perturbation", "init_params": params}
    )
    tshap = _build_from_entry("tshap", {**params, "perturb_baseline": "mean"})

    assert quantus_metric._metric_class_params["perturb_func"] is baseline_replacement
    assert native._perturb_func.func is baseline_replacement
    assert tshap._perturb_func.func is baseline_replacement


@pytest.mark.unit
@pytest.mark.parametrize(
    "spec", [{"source": "./nowhere.py:f"}, {"path": "./x.py:f"}, ["baseline"]]
)
def test_an_unloaded_or_malformed_perturb_func_spec_raises(spec, monkeypatch):
    import experiment_runner.lookups as lookups

    monkeypatch.setattr(lookups, "_EXTERNAL_PERTURB_FUNCS", {})
    with pytest.raises(ValueError, match="perturb_func"):
        build_perturb_func(spec)


@pytest.mark.unit
def test_a_native_metric_gets_its_perturb_func_name_mapped():
    from quantus.functions.perturb_func import batch_gaussian_noise

    conf = {
        "metric": "Frequency Perturbation",
        "init_params": {"perturb_func": "batch_gaussian_noise"},
    }
    assert build_evaluator(conf)._perturb_func.func is batch_gaussian_noise


@pytest.mark.unit
def test_build_evaluator_maps_a_quantus_name_to_its_class():
    import quantus

    from xai4tsc.evaluation import QuantusEvaluator

    evaluator = build_evaluator(
        {"metric": "Region Segmentation", "init_params": {"patch_size": 4}}
    )
    assert isinstance(evaluator, QuantusEvaluator)
    assert evaluator.quantus_class is quantus.RegionPerturbation


@pytest.mark.unit
def test_build_evaluator_filters_params_a_native_metric_does_not_take():
    from xai4tsc.evaluation.frequency_evaluate import FrequencyEvaluator

    evaluator = build_evaluator(
        {
            "metric": "Frequency Perturbation",
            "init_params": {"normalise": True, "features_in_step": 3},
        }
    )
    assert isinstance(evaluator, FrequencyEvaluator)
    assert evaluator.features_in_step == 3


# ── _animate reuses the runner-built evaluator ────────────────────────────────


@pytest.mark.unit
def test_animate_uses_the_evaluator_built_for_the_metric(tmp_path):
    import torch
    from experiment_runner.evaluate import _animate, build_evaluator
    from torch import nn

    from xai4tsc.utils import RFFTransform
    from xai4tsc.xai import Domain, Explanation

    data = np.random.default_rng(0).standard_normal((2, 1, 32)).astype(np.float32)
    conf = {
        "metric": "Frequency Perturbation",
        "init_params": {"features_in_step": 4},
        "animate_fps": 3,
    }
    evaluator = build_evaluator(conf)
    exp = Explanation(
        explainer=None,
        explanation_type="feature_attribution",
        exp_values=np.abs(RFFTransform().forward(torch.as_tensor(data)).numpy()),
        data=data,
        labels=None,
        indices=np.arange(2),
        encoder=None,
        meta={},
        explanation_domain=Domain.FREQUENCY,
        transform=RFFTransform(),
    )
    model = nn.Sequential(nn.Flatten(), nn.Linear(32, 2)).eval()

    out = _animate(
        evaluator, model, conf, exp, data, np.array([0, 1]), tmp_path / "a.gif"
    )

    assert out.exists() and out.stat().st_size > 0


@pytest.mark.unit
def test_animate_skips_a_metric_without_animation(tmp_path, caplog):
    from experiment_runner.evaluate import _animate, build_evaluator

    conf = {"metric": "Complexity"}
    with caplog.at_level("WARNING", logger="xai4tsc.runner.evaluate"):
        out = _animate(build_evaluator(conf), None, conf, None, None, None, tmp_path)
    assert out is None
    assert "does not support animation" in caplog.text


@pytest.mark.unit
def test_a_failed_animation_is_logged_not_raised(tmp_path, caplog):
    """The runner animates per target after scoring it; a raise would cost rows."""
    from experiment_runner.evaluate import _animate

    class _Broken:
        def animate(self, *args, **kwargs):
            raise IndexError("sample 2 is out of range")

    conf = {"metric": "Frequency Perturbation", "animate_sample": 2}
    with caplog.at_level("ERROR", logger="xai4tsc.runner.evaluate"):
        out = _animate(_Broken(), None, conf, None, None, None, tmp_path / "a.gif")

    assert out is None
    assert "out of range" in caplog.text
