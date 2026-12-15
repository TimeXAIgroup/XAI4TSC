"""
Unit tests for frequency / time-frequency plotting — headless (Agg), tmp_path only.

Covers plot_relevance_f (frequency, reuses plot_relevance), plot_relevance_tf
(2-D spectrogram heatmaps), and the domain dispatch in plot_exp.
"""

import matplotlib
import numpy as np
import pytest
import torch
from sklearn.preprocessing import LabelEncoder

from xai4tsc.utils import FourierTransform, RFFTransform, STFTransform
from xai4tsc.utils.plot import (
    plot_perturbation_curve,
    plot_relevance,
    plot_relevance_f,
    plot_relevance_tf,
)
from xai4tsc.xai import Domain
from xai4tsc.xai import explain as xai_explain
from xai4tsc.xai._types import Explanation
from xai4tsc.xai.explain import plot_exp


@pytest.fixture(autouse=True)
def _agg_backend():
    matplotlib.use("Agg", force=True)
    yield
    from matplotlib import pyplot as plt

    plt.close("all")


def _exp(domain, exp_values, data, transform):
    labels = np.zeros(data.shape[0], dtype=np.int64)
    return Explanation(
        explainer="x",
        explanation_type="feature_attribution",
        exp_values=exp_values,
        labels=labels,
        indices=np.arange(data.shape[0]),
        encoder=LabelEncoder().fit(labels),
        meta=None,
        explanation_domain=domain,
        transform=transform,
    )


# ── plot_relevance xlabel passthrough ─────────────────────────────────────────


@pytest.mark.unit
def test_plot_relevance_accepts_xlabel(tmp_path):
    sig = np.random.default_rng(0).standard_normal((1, 1, 20)).astype(np.float32)
    out = plot_relevance(sig, sig, save_path=tmp_path / "p.png", xlabel="Frequency")
    assert out is not None and out.exists()


# ── plot_relevance_f ──────────────────────────────────────────────────────────


@pytest.mark.unit
def test_plot_relevance_f_complex_inputs(tmp_path):
    # Complex spectrum + complex relevance are reduced to magnitude and rendered.
    rng = np.random.default_rng(1)
    spec = (
        rng.standard_normal((1, 1, 17)) + 1j * rng.standard_normal((1, 1, 17))
    ).astype(np.complex64)
    rel = (
        rng.standard_normal((1, 1, 17)) + 1j * rng.standard_normal((1, 1, 17))
    ).astype(np.complex64)
    out = plot_relevance_f(spec, rel, save_path=tmp_path / "f.png")
    assert out is not None and out.exists()


# ── plot_relevance_tf ─────────────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.parametrize("channels", [1, 2])
def test_plot_relevance_tf_writes_file(tmp_path, channels):
    rng = np.random.default_rng(2)
    spec = rng.standard_normal((1, channels, 9, 13)).astype(np.float32)
    rel = np.abs(rng.standard_normal((1, channels, 9, 13))).astype(np.float32)
    out = plot_relevance_tf(spec, rel, save_path=tmp_path / "tf.png")
    assert out is not None and out.exists()


@pytest.mark.unit
@pytest.mark.parametrize("as_str", [False, True])
@pytest.mark.parametrize(
    ("plot", "shape", "name", "expected"),
    [
        (plot_relevance, (1, 20), "r.png", {1: ["r.png"], 2: ["r/r0.png", "r/r1.png"]}),
        (
            plot_relevance_tf,
            (1, 9, 13),
            "tf.png",
            {1: ["tf.png"], 2: ["tf/tf0.png", "tf/tf1.png"]},
        ),
        # Without a suffix the time-frequency plot defaults to .png.
        (
            plot_relevance_tf,
            (1, 9, 13),
            "tf",
            {1: ["tf.png"], 2: ["tf/tf0.png", "tf/tf1.png"]},
        ),
    ],
)
def test_save_path_names_per_sample(tmp_path, as_str, plot, shape, name, expected):
    for batch, files in expected.items():
        out_dir = tmp_path / f"batch{batch}"
        out_dir.mkdir()
        data = np.ones((batch, *shape), dtype=np.float32)
        save_path = out_dir / name
        out = plot(data, data, save_path=str(save_path) if as_str else save_path)
        written = sorted(
            f.relative_to(out_dir).as_posix() for f in out_dir.rglob("*.*")
        )
        assert written == files
        assert out == out_dir / files[-1]


@pytest.mark.unit
def test_plot_relevance_tf_rejects_non_4d(tmp_path):
    bad = np.zeros((1, 1, 10), dtype=np.float32)
    with pytest.raises(ValueError, match="4-D"):
        plot_relevance_tf(bad, bad, save_path=tmp_path / "x.png")


# ── plot_exp domain dispatch ──────────────────────────────────────────────────


@pytest.mark.unit
def test_plot_exp_frequency_dispatch(tmp_path):
    data = np.random.default_rng(3).standard_normal((2, 1, 32)).astype(np.float32)
    exp = _exp(
        Domain.FREQUENCY,
        np.abs(np.random.default_rng(4).standard_normal((2, 1, 32))).astype(np.float32),
        data,
        FourierTransform(),
    )
    plot_exp(exp, data, save_path=tmp_path, visualization_type=["points"])
    files = list(tmp_path.rglob("*frequency*.png"))
    assert len(files) == 2


@pytest.mark.unit
def test_plot_exp_timefrequency_dispatch(tmp_path):
    data = np.random.default_rng(5).standard_normal((2, 1, 64)).astype(np.float32)
    transform = STFTransform(n_fft=16, win_length=16, hop_length=4)
    tf_shape = transform.forward(torch.as_tensor(data)).shape
    exp = _exp(
        Domain.TIME_FREQUENCY,
        np.abs(np.random.default_rng(6).standard_normal(tf_shape)).astype(np.float32),
        data,
        transform,
    )
    plot_exp(exp, data, save_path=tmp_path)
    files = list(tmp_path.rglob("*timefrequency*.png"))
    assert len(files) == 2


# ── plot_perturbation_curve ───────────────────────────────────────────────────


@pytest.mark.unit
def test_plot_perturbation_curve_writes_file(tmp_path):
    scores = np.random.default_rng(8).random((6, 11))
    labels = np.array([0, 0, 1, 1, 2, 2])
    out = plot_perturbation_curve(scores, labels=labels, save_path=tmp_path / "c.png")
    assert out is not None and out.exists()


@pytest.mark.unit
def test_plot_perturbation_curve_without_labels(tmp_path):
    scores = np.random.default_rng(9).random((4, 8))
    out = plot_perturbation_curve(scores, save_path=tmp_path / "c.png")
    assert out is not None and out.exists()


@pytest.mark.unit
def test_plot_perturbation_curve_rejects_non_2d(tmp_path):
    with pytest.raises(ValueError, match="2-D"):
        plot_perturbation_curve(np.zeros((3,)), save_path=tmp_path / "x.png")


@pytest.mark.unit
def test_plot_exp_freq_without_transform_raises(tmp_path):
    data = np.random.default_rng(7).standard_normal((1, 1, 32)).astype(np.float32)
    exp = _exp(
        Domain.FREQUENCY,
        np.abs(data),
        data,
        None,  # no transform → cannot derive the spectrum
    )
    with pytest.raises(ValueError, match=r"without exp\.transform"):
        plot_exp(exp, data, save_path=tmp_path)


# ── axis values: Hz and seconds ───────────────────────────────────────────────


@pytest.mark.unit
def test_tf_plot_labels_its_ticks_with_the_given_freqs_and_times(monkeypatch):
    from matplotlib import pyplot as plt

    figures = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    spec = np.random.default_rng(0).random((1, 1, 5, 4))
    plot_relevance_tf(
        spec,
        spec,
        freqs=np.arange(5) * 12.5,
        times=np.arange(4) * 0.25,
        xlabel="Time [s]",
        ylabel="Frequency [Hz]",
    )
    ax = figures[0].axes[0]
    assert ax.get_xlabel() == "Time [s]"
    assert ax.get_ylabel().endswith("Frequency [Hz]")
    assert ax.xaxis.get_major_formatter()(2, 0) == "0.5"
    assert ax.yaxis.get_major_formatter()(2, 0) == "25"


def _record_plotter(monkeypatch, name):
    calls = []
    monkeypatch.setattr(xai_explain, name, lambda *a, **kw: calls.append(kw))
    return calls


@pytest.mark.unit
def test_plot_exp_takes_the_metadata_rate_over_the_transform_fs(monkeypatch, tmp_path):
    calls = _record_plotter(monkeypatch, "plot_relevance_f")
    data = np.random.default_rng(0).standard_normal((2, 1, 100)).astype(np.float32)
    exp = _exp(Domain.FREQUENCY, np.zeros((2, 1, 51)), data, RFFTransform(fs=200))
    exp.metadata = [{"sampling_rate": 50}, {}]
    plot_exp(exp, data, save_path=tmp_path)
    first, second = calls
    assert first["freqs"][1] == pytest.approx(0.5)  # 50 Hz over 100 samples
    assert second["freqs"][1] == pytest.approx(2.0)  # no row rate: the fs
    assert first["xlabel"] == "Frequency [Hz]"


@pytest.mark.unit
def test_plot_exp_without_a_rate_labels_cycles_and_samples(monkeypatch, tmp_path):
    calls = _record_plotter(monkeypatch, "plot_relevance_tf")
    data = np.random.default_rng(0).standard_normal((1, 1, 64)).astype(np.float32)
    stft = STFTransform(n_fft=16, win_length=16, hop_length=8)
    shape = stft.forward(torch.as_tensor(data)).shape
    exp = _exp(Domain.TIME_FREQUENCY, np.zeros(shape), data, stft)
    plot_exp(exp, data, save_path=tmp_path)
    (kwargs,) = calls
    assert kwargs["ylabel"] == "Frequency [cycles per series]"
    assert kwargs["xlabel"] == "Time [samples]"
    assert kwargs["times"][1] == 8


@pytest.mark.unit
def test_plot_exp_time_axis_is_seconds_with_a_rate_and_samples_without(
    monkeypatch, tmp_path
):
    calls = _record_plotter(monkeypatch, "plot_relevance")
    data = np.zeros((2, 1, 50), dtype=np.float32)
    exp = _exp(Domain.TIME, np.zeros_like(data), data, None)
    exp.metadata = [{"sampling_rate": 25}, {}]
    plot_exp(exp, data, save_path=tmp_path)
    with_rate, without = calls
    assert with_rate["xlabel"] == "Time [s]"
    assert with_rate["x_values"][1] == pytest.approx(0.04)
    assert without["xlabel"] == "Time [samples]"
    assert "x_values" not in without


@pytest.mark.unit
def test_the_sampling_rate_argument_is_the_last_fallback(monkeypatch, tmp_path):
    calls = _record_plotter(monkeypatch, "plot_relevance")
    data = np.zeros((2, 1, 50), dtype=np.float32)
    exp = _exp(Domain.TIME, np.zeros_like(data), data, None)
    exp.metadata = [{"sampling_rate": 25}, {}]
    plot_exp(exp, data, save_path=tmp_path, sampling_rate=10)
    from_row, from_argument = calls
    assert from_row["x_values"][1] == pytest.approx(0.04)
    assert from_argument["x_values"][1] == pytest.approx(0.1)


@pytest.mark.unit
def test_a_non_positive_sampling_rate_argument_raises(tmp_path):
    data = np.zeros((1, 1, 8), dtype=np.float32)
    exp = _exp(Domain.TIME, np.zeros_like(data), data, None)
    with pytest.raises(ValueError, match="sampling_rate must be a positive"):
        plot_exp(exp, data, save_path=tmp_path, sampling_rate=0)


# ── time-frequency sign and shared limits ─────────────────────────────────────


def _tf_relevance_panel(monkeypatch, relevance, **kwargs):
    from matplotlib import pyplot as plt

    figures = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    plot_relevance_tf(np.ones_like(relevance, dtype=float), relevance, **kwargs)
    return figures[0].axes[1].images[0]  # both panels first, then the colour bars


@pytest.mark.unit
def test_tf_signed_relevance_keeps_its_sign_with_zero_white(monkeypatch):
    relevance = np.array([[-0.2, 0.0], [0.3, 1.0]]).reshape(1, 1, 2, 2)
    panel = _tf_relevance_panel(monkeypatch, relevance)
    assert panel.get_cmap().name == "bwr"
    assert panel.get_clim() == (-1.0, 1.0)
    assert panel.get_array().min() == pytest.approx(-0.2)


@pytest.mark.unit
def test_tf_complex_relevance_is_its_magnitude_from_zero(monkeypatch):
    relevance = np.array([[-3j, 0.0], [0.5, 4.0]]).reshape(1, 1, 2, 2)
    panel = _tf_relevance_panel(monkeypatch, relevance)
    assert panel.get_cmap().name == "Reds"
    assert panel.get_clim() == (0.0, 4.0)


@pytest.mark.unit
def test_tf_given_limits_are_used(monkeypatch):
    relevance = np.array([[0.1, 0.2], [0.3, 0.4]]).reshape(1, 1, 2, 2)
    panel = _tf_relevance_panel(monkeypatch, relevance, vmin=-2.0, vmax=2.0)
    assert panel.get_clim() == (-2.0, 2.0)
    assert panel.get_cmap().name == "bwr"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("domain", "plotter"),
    [(Domain.TIME, "plot_relevance"), (Domain.TIME_FREQUENCY, "plot_relevance_tf")],
)
def test_plot_exp_passes_the_limits_to_every_plot(
    monkeypatch, tmp_path, domain, plotter
):
    calls = _record_plotter(monkeypatch, plotter)
    data = np.zeros((2, 1, 64), dtype=np.float32)
    stft = STFTransform(n_fft=16, win_length=16, hop_length=8)
    transform = stft if domain == Domain.TIME_FREQUENCY else None
    shape = stft.forward(torch.as_tensor(data)).shape if transform else data.shape
    exp = _exp(domain, np.zeros(shape), data, transform)
    plot_exp(exp, data, save_path=tmp_path, vmin=-3.0, vmax=3.0)
    assert [(c["vmin"], c["vmax"]) for c in calls] == [(-3.0, 3.0)] * 2


@pytest.mark.unit
def test_generate_explanation_refuses_a_lone_vmin_before_explaining():
    from xai4tsc.xai.explain import generate_explanation
    from xai4tsc.xai.feature_attribution import IntegratedGradientsExplainer

    with pytest.raises(ValueError, match="together"):
        generate_explanation(
            IntegratedGradientsExplainer(),
            model=None,
            data=np.zeros((1, 1, 4), dtype=np.float32),
            vmin=-1.0,
        )
