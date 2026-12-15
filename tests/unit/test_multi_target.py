"""
Unit tests for explaining several classes: one explanation per explained class.

Covers the ``targets="all"`` list producing correctly shaped and typed
explanations for the time / frequency / time-frequency domains (including
complex-dtype preservation for the wrapper explainers), the zero-row explanation
of a class no sample carries, and ``plot_exp`` writing flat, index-tagged files
named after the explained class.
"""

import numpy as np
import pytest
import quantus
import torch
from sklearn.preprocessing import LabelEncoder
from torch import nn

from xai4tsc.data.base import MultiHotLabelEncoder, PowersetLabelEncoder
from xai4tsc.evaluation import NotScorableError, QuantusEvaluator, evaluate
from xai4tsc.evaluation.frequency_evaluate import FrequencyEvaluator
from xai4tsc.evaluation.timefrequency_auc import TimeFrequencyAUCEvaluator
from xai4tsc.utils import STFTransform
from xai4tsc.xai import Domain, Explanation
from xai4tsc.xai.explain import _get_explanation, plot_exp
from xai4tsc.xai.explanation_domains import FrequencyExplainer
from xai4tsc.xai.feature_attribution import IntegratedGradientsExplainer
from xai4tsc.xai.freqrise import FreqRISEExplainer


class _TinyNet(nn.Module):
    """Minimal logit model over flattened ``(C, T)`` input, with ``predict``."""

    def __init__(self, channels: int, timesteps: int, n_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(channels * timesteps, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


def _exp(exp_values: np.ndarray, domain: Domain) -> Explanation:
    """Build a minimal Explanation carrying only what the detectors read."""
    return Explanation(
        explainer="x",
        explanation_type="feature_attribution",
        exp_values=exp_values,
        labels=np.zeros(1),
        encoder=None,
        indices=np.arange(1),
        meta=None,
        explanation_domain=domain,
    )


@pytest.mark.unit
def test_a_fixed_target_equals_that_class_of_all():
    data = np.random.default_rng(0).standard_normal((3, 1, 8)).astype(np.float32)
    kwargs = {
        "explainer": IntegratedGradientsExplainer(n_steps=4),
        "model": _TinyNet(1, 8, 3).eval(),
        "data": data,
        "labels": np.array([0, 1, 2]),
        "encoder": LabelEncoder().fit(np.array([0, 1, 2])),
        "orig_indices": np.arange(3),
    }
    (fixed,) = _get_explanation(targets=1, **kwargs)
    part = _get_explanation(targets="all", **kwargs)[1]

    np.testing.assert_array_equal(fixed.exp_values, part.exp_values)
    np.testing.assert_array_equal(fixed.explained_targets, part.explained_targets)


# ── targets="all": one explanation per class, shape + dtype per domain ────────


@pytest.mark.unit
def test_all_path_freqrise_fft_shape():
    data = np.random.default_rng(0).standard_normal((3, 1, 32)).astype(np.float32)
    encoder = LabelEncoder().fit(np.array([0, 1]))
    exps = _get_explanation(
        explainer=FreqRISEExplainer(
            domain="fft", num_cells=16, num_batches=2, masks_per_batch=2
        ),
        model=_TinyNet(1, 32, 2).eval(),
        data=data,
        labels=np.array([0, 1, 0], dtype=np.int64),
        encoder=encoder,
        targets="all",
        device="cpu",
        orig_indices=np.arange(3),
    )
    # One per class, each (n_samples, C=1, T//2 + 1).
    assert [e.exp_values.shape for e in exps] == [(3, 1, 17)] * 2
    assert all(e.explanation_domain is Domain.FREQUENCY for e in exps)
    assert not np.iscomplexobj(exps[0].exp_values)  # FreqRISE relevance is real


@pytest.mark.unit
def test_all_path_freqrise_stft_is_4d_per_class():
    data = np.random.default_rng(1).standard_normal((2, 1, 64)).astype(np.float32)
    encoder = LabelEncoder().fit(np.array([0, 1]))
    transform = STFTransform(n_fft=16, win_length=16, hop_length=4)
    exps = _get_explanation(
        explainer=FreqRISEExplainer(
            domain="stft",
            transform=transform,
            num_cells=16,
            num_batches=2,
            masks_per_batch=2,
        ),
        model=_TinyNet(1, 64, 2).eval(),
        data=data,
        labels=np.array([0, 1], dtype=np.int64),
        encoder=encoder,
        targets="all",
        device="cpu",
        orig_indices=np.arange(2),
    )
    # One per class, each (n_samples, C=1, n_freq, n_time).
    assert len(exps) == 2
    assert all(e.exp_values.ndim == 4 for e in exps)
    assert exps[0].exp_values.shape[:2] == (2, 1)
    assert all(e.explanation_domain is Domain.TIME_FREQUENCY for e in exps)


@pytest.mark.unit
def test_all_path_frequency_wrapper_preserves_complex():
    # The wrapper transforms the *relevance* itself, so exp_values is complex,
    # and nothing on the way may drop the imaginary part.
    data = np.random.default_rng(2).standard_normal((2, 1, 32)).astype(np.float32)
    encoder = LabelEncoder().fit(np.array([0, 1]))
    exps = _get_explanation(
        explainer=FrequencyExplainer(
            IntegratedGradientsExplainer(multiply_by_inputs=False)
        ),
        model=_TinyNet(1, 32, 2).eval(),
        data=data,
        labels=np.array([0, 1], dtype=np.int64),
        encoder=encoder,
        targets="all",
        device="cpu",
        orig_indices=np.arange(2),
    )
    assert [e.exp_values.shape for e in exps] == [(2, 1, 32)] * 2  # full FFT keeps T
    assert all(np.iscomplexobj(e.exp_values) for e in exps)


# ── a class no sample carries: a zero-row explanation ─────────────────────────


def _empty_class():
    """Explain per-output labels where output 1 is carried by no sample."""
    data = np.random.default_rng(4).standard_normal((2, 1, 32)).astype(np.float32)
    return data, _get_explanation(
        explainer=FreqRISEExplainer(
            domain="fft", num_cells=16, num_batches=2, masks_per_batch=2
        ),
        model=_TinyNet(1, 32, 2).eval(),
        data=data,
        labels=np.array([[1, 0], [1, 0]]),
        encoder=MultiHotLabelEncoder().fit(np.array([[1, 0], [0, 1]])),
        targets="label",
        orig_indices=np.array([5, 6]),
        metadata=[{"ground_truth": []}, {"ground_truth": []}],
    )


@pytest.mark.unit
def test_a_class_no_sample_carries_keeps_its_place_with_no_rows():
    _, (carried, empty) = _empty_class()

    assert carried.indices.tolist() == [5, 6]
    assert len(empty.exp_values) == 0
    assert empty.indices.tolist() == []
    assert empty.metadata == []
    assert empty.explanation_domain is Domain.FREQUENCY


@pytest.mark.unit
@pytest.mark.parametrize(
    "evaluator",
    [
        QuantusEvaluator(quantus.Sparseness, disable_warnings=True),
        FrequencyEvaluator(),
        TimeFrequencyAUCEvaluator(),
    ],
    ids=["quantus", "frequency_perturbation", "tf_auc"],
)
def test_scoring_an_empty_explanation_raises_no_targets(evaluator):
    data, (_, empty) = _empty_class()
    model = _TinyNet(1, 32, 2).eval()

    with pytest.raises(NotScorableError) as raised:
        evaluate(evaluator, model, empty, data=data[:0])
    assert raised.value.reason == "no_targets"
    # Called directly, a package evaluator refuses it too.
    if not isinstance(evaluator, QuantusEvaluator):
        with pytest.raises(NotScorableError, match="no explained sample"):
            evaluator.evaluate(model, empty, data[:0], np.zeros(0, int))


@pytest.mark.unit
def test_plotting_an_empty_explanation_raises_no_targets(tmp_path):
    data, (_, empty) = _empty_class()

    with pytest.raises(NotScorableError) as raised:
        plot_exp(empty, data[:0], save_path=tmp_path)
    assert raised.value.reason == "no_targets"
    assert not list(tmp_path.iterdir())


# ── plot_exp: flat, index-tagged output, no per-sample sub-directories ─────────


@pytest.mark.unit
def test_plot_exp_time_writes_flat_files(tmp_path):
    encoder = LabelEncoder().fit(np.array([0, 1]))
    data = np.zeros((2, 1, 8), dtype=np.float32)
    exp_values = np.zeros((2, 1, 8), dtype=np.float32)  # (n, C, T)
    exp = Explanation(
        explainer="x",
        explanation_type="feature_attribution",
        exp_values=exp_values,
        labels=np.array([0, 1], dtype=np.int64),
        encoder=encoder,
        indices=np.array([7, 9]),
        meta=None,
        explanation_domain=Domain.TIME,
    )
    plot_exp(exp, data, save_path=tmp_path, visualization_type=["points"])

    # Flat files tagged by index; no per-index sub-directories. (The plotters
    # append a per-sample counter before the extension, so match with a glob.)
    assert not any(p.is_dir() for p in tmp_path.iterdir())
    assert list(tmp_path.glob("relevance_index_7_class_0_points*.png"))
    assert list(tmp_path.glob("relevance_index_9_class_1_points*.png"))


@pytest.mark.unit
def test_plot_exp_timefrequency_writes_flat_files(tmp_path):
    encoder = LabelEncoder().fit(np.array([0, 1]))
    data = np.random.default_rng(3).standard_normal((2, 1, 64)).astype(np.float32)
    transform = STFTransform(n_fft=16, win_length=16, hop_length=4)
    coeffs = transform.forward(torch.as_tensor(data)).cpu().numpy()  # (n, C, nf, nt)
    grid = coeffs.shape[1:]
    exp_values = np.abs(coeffs)
    exp = Explanation(
        explainer="x",
        explanation_type="feature_attribution",
        exp_values=exp_values,
        labels=np.array([0, 1], dtype=np.int64),
        encoder=encoder,
        indices=np.array([3, 5]),
        meta=None,
        explanation_domain=Domain.TIME_FREQUENCY,
        transform=transform,
    )
    assert grid  # sanity: grid is non-empty
    plot_exp(exp, data, save_path=tmp_path)

    assert not any(p.is_dir() for p in tmp_path.iterdir())
    assert list(tmp_path.glob("relevance_index_3_class_0_timefrequency*.png"))
    assert list(tmp_path.glob("relevance_index_5_class_1_timefrequency*.png"))


# ── plot_exp: filenames name the explained class, spelled for a filesystem ────


# The two samples a _time_exp explains.
_TIME_DATA = np.zeros((2, 1, 8), dtype=np.float32)


def _time_exp(labels, encoder, explained=None):
    """Build a minimal 2-sample time-domain explanation for the filename tests."""
    return Explanation(
        explainer="x",
        explanation_type="feature_attribution",
        exp_values=np.zeros((2, 1, 8), dtype=np.float32),
        encoder=encoder,
        labels=np.asarray(labels, dtype=np.int64),
        indices=np.array([7, 9]),
        meta=None,
        explanation_domain=Domain.TIME,
        explained_targets=None if explained is None else np.asarray(explained, int),
    )


@pytest.mark.unit
def test_plot_exp_multihot_filenames_need_no_quoting(tmp_path):
    # The raw decoded label is a numpy row, so interpolating it gave names like
    # "relevance_index_7_class_[0 0 1]_points.png": invalid on Windows, and a
    # single `find | xargs` splits one such name across three words.
    encoder = PowersetLabelEncoder().fit(np.array([[0, 0, 1], [1, 0, 0]]))
    exp = _time_exp([0, 1], encoder)

    plot_exp(exp, _TIME_DATA, save_path=tmp_path, visualization_type=["points"])

    written = [p.name for p in tmp_path.iterdir()]
    assert written
    assert not [p for p in written if set(" []") & set(p)], written
    assert list(tmp_path.glob("relevance_index_7_class_0-0-1_points*.png"))


@pytest.mark.unit
def test_plot_exp_names_the_explained_class_not_the_label(tmp_path):
    # Every shipped config explains target: "predicted", so for a misclassified
    # sample the label is not the class the attribution is about.
    encoder = LabelEncoder().fit(np.array([0, 1, 2]))
    exp = _time_exp([0, 1], encoder, explained=[2, 2])

    plot_exp(exp, _TIME_DATA, save_path=tmp_path, visualization_type=["points"])

    assert list(tmp_path.glob("relevance_index_7_class_2_points*.png"))
    assert not list(tmp_path.glob("relevance_index_7_class_0_points*.png"))


@pytest.mark.unit
def test_plot_exp_falls_back_to_the_class_index_when_unnamed(tmp_path):
    # An encoder exposing no classes names nothing; the index is then the only
    # identifier, and a plot is still written rather than an IndexError raised.
    exp = _time_exp([0, 1], LabelEncoder())

    plot_exp(exp, _TIME_DATA, save_path=tmp_path, visualization_type=["points"])

    assert list(tmp_path.glob("relevance_index_7_class_0_points*.png"))
    assert list(tmp_path.glob("relevance_index_9_class_1_points*.png"))


@pytest.mark.unit
def test_plot_exp_makes_a_supplied_class_name_safe_for_the_filesystem(tmp_path):
    # Class names used to be generated - an index, or a dash-joined multi-hot
    # row - and so were always usable as-is. An encoder's `classes` argument
    # puts arbitrary text in `classes_`, and a '/' would write into a
    # subdirectory that does not exist rather than naming the file.
    encoder = MultiHotLabelEncoder(classes=["a/b", "7 Hz"]).fit(
        np.array([[1, 0], [0, 1]])
    )
    exp = _time_exp([0, 1], encoder)

    plot_exp(exp, _TIME_DATA, save_path=tmp_path, visualization_type=["points"])

    written = [p.name for p in tmp_path.iterdir()]
    assert written
    assert not [p for p in written if set(" /[]") & set(p)], written
    assert any("a_b" in name for name in written)


@pytest.mark.unit
def test_plot_exp_refuses_data_that_is_not_the_explained_rows(tmp_path):
    # Uncut data would pair sample i's relevance with another sample's signal.
    exp = _time_exp([0, 1], LabelEncoder().fit(np.array([0, 1])))

    with pytest.raises(ValueError, match=r"x\[exp.indices\]"):
        plot_exp(exp, np.zeros((5, 1, 8), np.float32), save_path=tmp_path)
