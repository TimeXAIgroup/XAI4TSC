"""
Unit tests for experiment_runner/explain.py adapter — no model, no torch.

The heavy ``generate_explanation`` call is monkeypatched with a recorder that
returns a prebuilt :class:`Explanation`, so these tests exercise only the
runner adapter's config unpacking, sample-selection branches, and artifact
saving.
"""

import json

import numpy as np
import pytest
from experiment_runner import explain as runner_explain
from experiment_runner.lookups import build_transform

from xai4tsc.utils import FourierTransform, RFFTransform, STFTransform
from xai4tsc.xai import SignExplainer
from xai4tsc.xai._types import Explanation
from xai4tsc.xai.explanation_domains import FrequencyExplainer
from xai4tsc.xai.feature_attribution import IntegratedGradientsExplainer

# ── wrapper display name ──────────────────────────────────────────────────────


@pytest.mark.unit
def test_display_name_plain_method():
    assert (
        runner_explain._explainer_display_name({"explainer": "integrated_gradients"})
        == "integrated_gradients"
    )


@pytest.mark.unit
def test_display_name_wrapper_appends_base():
    cfg = {
        "explainer": "SIGN",
        "init_params": {"base": {"explainer": "Integrated_Gradients"}},
    }
    assert runner_explain._explainer_display_name(cfg) == "SIGN-Integrated_Gradients"


class _OkEncoder:
    """Encoder whose inverse_transform succeeds."""

    def inverse_transform(self, labels):
        return np.asarray([f"class_{int(v)}" for v in np.asarray(labels).ravel()])


class _BadEncoder:
    """Encoder whose inverse_transform raises (exercises the fallback path)."""

    def inverse_transform(self, labels):
        raise ValueError("cannot decode")


def _make_explanation(encoder):
    return Explanation(
        explainer="integrated_gradients",
        explanation_type="feature_attribution",
        exp_values=np.zeros((2, 1, 4), dtype=np.float32),
        data=np.zeros((2, 1, 4), dtype=np.float32),
        labels=np.array([0, 1]),
        indices=np.array([0, 2]),
        encoder=encoder,
        meta=None,
    )


def _patch_recorder(monkeypatch, return_value):
    """Patch generate_explanation to record kwargs and return *return_value*."""
    calls = {}

    def _recorder(**kwargs):
        calls.update(kwargs)
        return [return_value]

    monkeypatch.setattr(runner_explain, "generate_explanation", _recorder)
    return calls


def _explainer_config(sample_type, **extra):
    cfg = {
        "explainer": "integrated_gradients",
        "target": "predicted",
        "threshold": 0.5,
        "samples": {"type": sample_type},
        "visualization_type": ["points"],
        "save_exp_values": False,
    }
    cfg.update(extra)
    return cfg


# ── sample-selection branches ───────────────────────────────────────────────────


@pytest.mark.unit
def test_by_index_branch_passes_indices(tmp_path, monkeypatch):
    calls = _patch_recorder(monkeypatch, _make_explanation(_OkEncoder()))
    cfg = _explainer_config("index")
    cfg["samples"]["indices"] = [0, 2]

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_OkEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
    )

    assert calls["indices"] == [0, 2]
    assert "n_samples" not in calls  # index does not forward a random count
    assert (
        calls["save_path"]
        == tmp_path / "explanations" / "explanations_integrated_gradients"
    )


@pytest.mark.unit
def test_wrapper_save_folder_uses_qualified_name(tmp_path, monkeypatch):
    calls = _patch_recorder(monkeypatch, _make_explanation(_OkEncoder()))
    cfg = {
        "explainer": "SIGN",
        "target": "predicted",
        "threshold": 0.5,
        "samples": {"type": "index", "indices": [0, 2]},
        "visualization_type": ["points"],
        "save_exp_values": False,
        "init_params": {"base": {"explainer": "Integrated_Gradients"}},
    }

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_OkEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
    )

    assert (
        calls["save_path"]
        == tmp_path / "explanations" / "explanations_SIGN-Integrated_Gradients"
    )


@pytest.mark.unit
def test_wrapper_base_is_built_before_the_wrapper(tmp_path, monkeypatch):
    calls = _patch_recorder(monkeypatch, _make_explanation(_OkEncoder()))
    cfg = _explainer_config(
        "index",
        explainer="Frequency",
        init_params={
            "base": {
                "explainer": "SIGN",
                "init_params": {
                    "base": {
                        "explainer": "Integrated_Gradients",
                        "init_params": {"n_steps": 7},
                    }
                },
            }
        },
    )
    cfg["samples"]["indices"] = [0]

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_OkEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
    )

    assert isinstance(calls["explainer"], FrequencyExplainer)
    sign = calls["explainer"]._base
    assert isinstance(sign, SignExplainer)
    assert isinstance(sign._base, IntegratedGradientsExplainer)
    assert sign._base._attribute_kwargs["n_steps"] == 7
    # The config is not consumed: no derived seed or built object written back.
    assert cfg["init_params"]["base"]["init_params"]["base"] == {
        "explainer": "Integrated_Gradients",
        "init_params": {"n_steps": 7},
    }


@pytest.mark.unit
def test_random_branch_passes_count(tmp_path, monkeypatch):
    calls = _patch_recorder(monkeypatch, _make_explanation(_OkEncoder()))
    cfg = _explainer_config("random")
    cfg["samples"]["count"] = 3

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_OkEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
    )

    assert calls["indices"] is None
    assert calls["n_samples"] == 3


@pytest.mark.unit
def test_all_branch_passes_every_index(tmp_path, monkeypatch):
    calls = _patch_recorder(monkeypatch, _make_explanation(_OkEncoder()))

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_OkEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=_explainer_config("all"),
    )

    assert calls["indices"] == [0, 1, 2, 3]
    assert "n_samples" not in calls


@pytest.mark.unit
@pytest.mark.parametrize(
    "samples",
    [
        {"type": "index", "indices": [0]},
        {"type": "random", "count": 2},
        {"type": "all"},
    ],
    ids=["index", "random", "all"],
)
def test_every_branch_passes_the_batch_size(tmp_path, monkeypatch, samples):
    calls = _patch_recorder(monkeypatch, _make_explanation(_OkEncoder()))
    cfg = _explainer_config(samples["type"])
    cfg["samples"] = samples

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_OkEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
        batch_size=16,
    )

    assert calls["batch_size"] == 16


# ── artifact saving ─────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_save_exp_values_writes_artifacts(tmp_path, monkeypatch):
    _patch_recorder(monkeypatch, _make_explanation(_OkEncoder()))
    cfg = _explainer_config("index", save_exp_values=True)
    cfg["samples"]["indices"] = [0, 2]

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_OkEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
    )

    save_to = tmp_path / "explanations" / "explanations_integrated_gradients"
    assert (save_to / "exp_values.npy").exists()
    assert (save_to / "indices.npy").exists()
    labels = json.loads((save_to / "labels.json").read_text())
    assert labels == ["class_0", "class_1"]  # decoded via the encoder


@pytest.mark.unit
def test_save_exp_values_keeps_multi_hot_rows(tmp_path, monkeypatch):
    # Read as class indices, the bits of [1, 0, 1] would name 19Hz, 7Hz, 19Hz.
    encoder = _NamedEncoder()
    encoder.classes_ = np.array(["7Hz", "19Hz", "37Hz"])
    exp = _make_explanation(encoder)
    exp.labels = np.array([[1, 0, 1], [0, 1, 0]])
    exp.explained_targets = np.array([0, 0])  # the explanation of output 0
    _patch_recorder(monkeypatch, exp)
    cfg = _explainer_config("index", save_exp_values=True)
    cfg["samples"]["indices"] = [0, 2]

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([[1, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 1]]),
        encoder=encoder,
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
    )

    save_to = tmp_path / "explanations" / "explanations_integrated_gradients"
    labels = json.loads((save_to / "0_7Hz" / "labels.json").read_text())
    assert labels == [[1, 0, 1], [0, 1, 0]]


class _NamedEncoder:
    """Fitted-encoder stand-in whose classes are named "1", "2", "3"."""

    classes_ = np.array(["1", "2", "3"])


def _run_target_list(tmp_path, monkeypatch, target):
    """Run the adapter with a target list; record each package call."""
    calls = []

    def _recorder(**kwargs):
        calls.append(kwargs)
        # The package draws the random samples on the first call only.
        indices = np.array([3, 1]) if kwargs["indices"] is None else kwargs["indices"]
        exp = Explanation(
            explainer="integrated_gradients",
            explanation_type="feature_attribution",
            exp_values=np.full((2, 1, 4), kwargs["targets"], dtype=np.float32),
            data=np.zeros((2, 1, 4), dtype=np.float32),
            labels=np.array([0, 1]),
            indices=indices,
            encoder=_NamedEncoder(),
            meta=None,
            explained_targets=np.full(2, kwargs["targets"]),
        )
        return [exp]

    monkeypatch.setattr(runner_explain, "generate_explanation", _recorder)
    cfg = _explainer_config("random", target=target, save_exp_values=True)
    cfg["samples"]["count"] = 2
    result = runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 2, 0]),
        encoder=_NamedEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
    )
    return result, calls


@pytest.mark.unit
def test_a_target_list_explains_each_class_on_the_same_samples(tmp_path, monkeypatch):
    # An int is an output index, a string a class name: on classes named "1",
    # "2", "3", the index 2 is the class named "3", and "1" is index 0.
    result, calls = _run_target_list(tmp_path, monkeypatch, [2, "1"])

    assert [c["targets"] for c in calls] == [2, 0]
    assert calls[0]["indices"] is None and calls[0]["n_samples"] == 2
    assert calls[1]["indices"].tolist() == [3, 1], "the first call's draw is reused"
    assert [k for k, _ in result] == [2, 0]
    assert [e.explained_targets[0] for _, e in result] == [2, 0]

    # One folder per class, named by its index and name; nothing at the top.
    save_to = tmp_path / "explanations" / "explanations_integrated_gradients"
    assert sorted(p.name for p in save_to.iterdir()) == ["0_1", "2_3"]
    assert np.load(save_to / "2_3" / "exp_values.npy")[0, 0, 0] == 2.0
    assert np.load(save_to / "0_1" / "indices.npy").tolist() == [3, 1]
    assert (save_to / "0_1" / "labels.json").exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("target", "expected"),
    [(["4"], r"'4' is not a class.*\['1', '2', '3'\]"), ([0, "1"], "same class")],
)
def test_a_target_list_that_does_not_name_distinct_classes_raises(
    tmp_path, monkeypatch, target, expected
):
    with pytest.raises(ValueError, match=expected):
        _run_target_list(tmp_path, monkeypatch, target)


@pytest.mark.unit
def test_inverse_transform_fallback_on_exception(tmp_path, monkeypatch):
    _patch_recorder(monkeypatch, _make_explanation(_BadEncoder()))
    cfg = _explainer_config("index", save_exp_values=True)
    cfg["samples"]["indices"] = [0, 2]

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_BadEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
    )

    save_to = tmp_path / "explanations" / "explanations_integrated_gradients"
    labels = json.loads((save_to / "labels.json").read_text())
    assert labels == [0, 1]  # fell back to raw labels when decoding failed


@pytest.mark.unit
def test_save_path_overrides_config_base(tmp_path, monkeypatch):
    calls = _patch_recorder(monkeypatch, _make_explanation(_OkEncoder()))
    cfg = _explainer_config("index")
    cfg["samples"]["indices"] = [0, 2]
    alt = tmp_path / "alt"

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_OkEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
        save_path=alt,
    )

    assert (
        calls["save_path"] == alt / "explanations" / "explanations_integrated_gradients"
    )


# ── only init_params reach the constructor ─────────────────────────────────────


@pytest.mark.unit
def test_only_init_params_reach_the_constructor(tmp_path, monkeypatch):
    """
    The runner's own keys sit beside init_params and never reach the explainer.

    `dict_to_args` hands a constructor declaring `**kwargs` the whole dict, so this
    dict is exactly what such an explainer would be built with.
    """
    _patch_recorder(monkeypatch, _make_explanation(_OkEncoder()))
    built = {}

    def _build(name, params):
        built["params"] = params
        return IntegratedGradientsExplainer()

    monkeypatch.setattr(runner_explain, "build_explainer", _build)
    cfg = _explainer_config("index", init_params={"n_steps": 5})
    cfg["samples"]["indices"] = [0]

    runner_explain._generate_explanation(
        model=object(),
        data=np.zeros((4, 1, 4), dtype=np.float32),
        labels=np.array([0, 1, 0, 1]),
        encoder=_OkEncoder(),
        config={"results_rel_path": tmp_path},
        explainer_config=cfg,
        seed=11,
    )

    assert built["params"] == {"n_steps": 5, "seed": 11}


# ── build_explainer ───────────────────────────────────────────────────────────


@pytest.mark.unit
def test_build_explainer_returns_instance_for_known_method():
    inst = runner_explain.build_explainer("integrated_gradients", {"n_steps": 7})
    assert isinstance(inst, IntegratedGradientsExplainer)
    assert inst._attribute_kwargs["n_steps"] == 7


@pytest.mark.unit
def test_build_explainer_unknown_method_raises():
    with pytest.raises(NotImplementedError, match="not supported"):
        runner_explain.build_explainer("definitely_not_a_method", None)


# ── transform table ───────────────────────────────────────────────────────────


@pytest.mark.unit
def test_build_transform_none_keeps_the_explainer_default():
    assert build_transform(None) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("entry", "cls"),
    [
        ({"name": "fft", "params": {}}, FourierTransform),
        ({"name": "rfft"}, RFFTransform),
        ({"name": "stft", "params": {"n_fft": 16, "win_length": 16}}, STFTransform),
    ],
)
def test_build_transform_from_the_table(entry, cls):
    assert isinstance(build_transform(entry), cls)


@pytest.mark.unit
def test_build_transform_unknown_name_raises():
    with pytest.raises(ValueError, match="Unknown transform"):
        build_transform({"name": "wavelet"})


@pytest.mark.unit
def test_build_transform_dotted_path_to_a_non_transform_is_never_called(monkeypatch):
    import os

    calls = []
    monkeypatch.setattr(os, "getcwd", lambda *a, **k: calls.append(a))
    with pytest.raises(ValueError, match="DomainTransform"):
        build_transform({"name": "os.getcwd", "params": {}})
    assert calls == []


# ── sampling rate from the dataset ────────────────────────────────────────────


@pytest.mark.unit
def test_the_dataset_rate_fills_transforms_without_one_down_the_base_chain():
    # No built-in wrapper takes a transform-carrying base, so stand-ins show the
    # walk; an external wrapper may.
    from types import SimpleNamespace

    inner = SimpleNamespace(transform=RFFTransform(), base=None)
    outer = SimpleNamespace(transform=None, base=inner)
    runner_explain._fill_sampling_rate(outer, 100.0)
    assert inner.transform.fs == 100.0


@pytest.mark.unit
def test_a_configured_fs_is_kept_and_no_rate_changes_nothing():
    explainer = FrequencyExplainer(
        base=IntegratedGradientsExplainer(), transform=FourierTransform(fs=250)
    )
    runner_explain._fill_sampling_rate(explainer, 100.0)
    assert explainer.transform.fs == 250
    plain = FrequencyExplainer(base=IntegratedGradientsExplainer())
    runner_explain._fill_sampling_rate(plain, None)
    assert plain.transform.fs is None


@pytest.mark.unit
def test_an_explanation_out_of_its_place_raises(tmp_path, monkeypatch):
    # The runner names, seeds and saves a part by its position, so an explanation
    # of another class there would be scored and filed under the wrong name.
    exp = _make_explanation(_NamedEncoder())
    exp.explained_targets = np.array([1, 1])
    _patch_recorder(monkeypatch, exp)
    cfg = _explainer_config("index", target="all")
    cfg["samples"]["indices"] = [0, 2]

    with pytest.raises(RuntimeError, match="place of class 0"):
        runner_explain._generate_explanation(
            model=object(),
            data=np.zeros((4, 1, 4), dtype=np.float32),
            labels=np.array([0, 1, 0, 1]),
            encoder=_NamedEncoder(),
            config={"results_rel_path": tmp_path},
            explainer_config=cfg,
        )
