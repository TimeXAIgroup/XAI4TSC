"""
Unit tests for src/xai4tsc/utils/plot.py — headless (Agg), saves to tmp_path.

These render with the non-interactive Agg backend and write PNGs into
``tmp_path`` only, so they stay fast and need no display, model, or real data.
"""

import matplotlib
import numpy as np
import pytest

from xai4tsc.utils.plot import plot_relevance


@pytest.fixture(autouse=True)
def _agg_backend():
    """Force the headless Agg backend and close figures after each test."""
    matplotlib.use("Agg", force=True)
    yield
    from matplotlib import pyplot as plt

    plt.close("all")


def _signal_relevance(shape=(1, 1, 20), seed=0):
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(shape).astype(np.float32)
    relevance = rng.random(shape).astype(np.float32)
    return signal, relevance


# ── rel_type branches ───────────────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.parametrize(
    "rel_type", ["points", "background", "intensity", "graph", "bar", None]
)
def test_plot_relevance_rel_types(tmp_path, rel_type):
    signal, relevance = _signal_relevance()
    out = plot_relevance(
        signal, relevance, rel_type=rel_type, save_path=tmp_path / "r.png"
    )
    assert out is not None
    assert out.exists()


@pytest.mark.unit
def test_unknown_rel_type_raises_listing_the_allowed_ones(tmp_path):
    signal, relevance = _signal_relevance()
    with pytest.raises(ValueError, match=r"rel_type must be one of .*'bar'"):
        plot_relevance(
            signal, relevance, rel_type="pionts", save_path=tmp_path / "r.png"
        )


@pytest.mark.unit
def test_point_size_override_is_honoured(tmp_path):
    # The kwarg was named bubble_size until the style was renamed to points.
    signal, relevance = _signal_relevance()
    small = plot_relevance(
        signal,
        relevance,
        rel_type="points",
        rel_type_kwargs={"point_size": 2},
        save_path=tmp_path / "small.png",
    )
    large = plot_relevance(
        signal,
        relevance,
        rel_type="points",
        rel_type_kwargs={"point_size": 60},
        save_path=tmp_path / "large.png",
    )

    assert small.read_bytes() != large.read_bytes()


# ── shape handling ───────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_plot_relevance_dimension_mismatch_raises(tmp_path):
    signal = np.zeros((1, 1, 20), dtype=np.float32)
    relevance = np.zeros((1, 20), dtype=np.float32)  # one fewer axis
    with pytest.raises(ValueError, match="mismatch"):
        plot_relevance(signal, relevance, save_path=tmp_path / "r.png")


@pytest.mark.unit
def test_plot_relevance_2d_autoexpands_with_warning(tmp_path, caplog):
    signal = np.zeros((1, 20), dtype=np.float32)
    relevance = np.zeros((1, 20), dtype=np.float32)
    with caplog.at_level("WARNING", logger="xai4tsc.utils.plot"):
        out = plot_relevance(signal, relevance, save_path=tmp_path / "r.png")
    assert "missing one dimension" in caplog.text.lower()
    assert out is not None
    assert out.exists()


@pytest.mark.unit
def test_plot_relevance_1d_autoexpands_with_warning(tmp_path, caplog):
    signal = np.zeros((20,), dtype=np.float32)
    relevance = np.zeros((20,), dtype=np.float32)
    with caplog.at_level("WARNING", logger="xai4tsc.utils.plot"):
        out = plot_relevance(signal, relevance, save_path=tmp_path / "r.png")
    assert "missing two dimensions" in caplog.text.lower()
    assert out is not None
    assert out.exists()


# ── colour-map / decoration branches ─────────────────────────────────────────────


@pytest.mark.unit
def test_plot_relevance_negative_relevance_uses_bwr(tmp_path):
    signal = np.zeros((1, 1, 20), dtype=np.float32)
    relevance = np.linspace(-1, 1, 20, dtype=np.float32).reshape(1, 1, 20)
    out = plot_relevance(
        signal, relevance, rel_type="points", save_path=tmp_path / "r.png"
    )
    assert out is not None
    assert out.exists()


@pytest.mark.unit
def test_plot_relevance_intensity_negative_relevance(tmp_path):
    # "intensity" has its own diverging colour-map branch for negative values.
    signal = np.sin(np.linspace(0, 6, 20)).astype(np.float32).reshape(1, 1, 20)
    relevance = np.linspace(-1, 1, 20, dtype=np.float32).reshape(1, 1, 20)
    out = plot_relevance(
        signal, relevance, rel_type="intensity", save_path=tmp_path / "r.png"
    )
    assert out is not None
    assert out.exists()


@pytest.mark.unit
def test_plot_relevance_graph_only_and_colorbar(tmp_path):
    signal, relevance = _signal_relevance()
    out = plot_relevance(
        signal,
        relevance,
        rel_type="points",
        graph_only=True,
        colorbar=True,
        title="demo",
        save_path=tmp_path / "r.png",
    )
    assert out is not None
    assert out.exists()


@pytest.mark.unit
def test_plot_relevance_graph_type_skips_colorbar(tmp_path):
    # colorbar is suppressed for rel_type="graph" (the guard branch).
    signal, relevance = _signal_relevance()
    out = plot_relevance(
        signal, relevance, rel_type="graph", colorbar=True, save_path=tmp_path / "r.png"
    )
    assert out is not None
    assert out.exists()


# ── colour scale ─────────────────────────────────────────────────────────────────


def _scatters(monkeypatch, signal, relevance, rel_type="points", **kwargs):
    """Plot without saving and return the colour-mapped artist of each channel."""
    from matplotlib import pyplot as plt

    figures = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    plot_relevance(signal, relevance, rel_type=rel_type, **kwargs)
    # The colourbar adds an axes of its own; only the plot axes hold relevance.
    return [
        (ax.images or ax.collections)[0]
        for fig in figures
        for ax in fig.axes
        if ax.get_label() != "<colorbar>"
    ]


@pytest.mark.unit
def test_signed_relevance_draws_zero_at_the_colormap_midpoint(monkeypatch):
    # Min-max rescaling put white at (min + max) / 2 = 0.4 and drew 0.3 blue.
    relevance = np.array([-0.2, 0.0, 0.3, 1.0], dtype=np.float32).reshape(1, 1, 4)
    (scatter,) = _scatters(monkeypatch, np.zeros_like(relevance), relevance)
    assert scatter.norm(0.0) == pytest.approx(0.5)
    assert scatter.norm(scatter.get_array()[2]) > 0.5


@pytest.mark.unit
def test_given_limits_are_shared_and_skip_rescaling(monkeypatch):
    weak = np.array([-0.1, 0.0, 0.2], dtype=np.float32).reshape(1, 1, 3)
    strong = np.array([-2.0, 0.0, 3.0], dtype=np.float32).reshape(1, 1, 3)
    for relevance in (weak, strong):
        (scatter,) = _scatters(
            monkeypatch, np.zeros_like(relevance), relevance, vmin=-3.0, vmax=3.0
        )
        assert scatter.get_clim() == (-3.0, 3.0)
        np.testing.assert_array_equal(scatter.get_array(), relevance.ravel())


@pytest.mark.unit
def test_unsigned_relevance_is_plotted_on_zero_to_one(monkeypatch):
    # Per-axes limits drew 0.2 white while the colourbar said white is 0.
    relevance = np.array([0.2, 0.3, 0.5], dtype=np.float32).reshape(1, 1, 3)
    (scatter,) = _scatters(monkeypatch, np.zeros_like(relevance), relevance)
    assert scatter.get_clim() == (0.0, 1.0)
    np.testing.assert_array_equal(scatter.get_array(), relevance.ravel())


@pytest.mark.unit
def test_unsigned_relevance_above_one_keeps_zero_white(monkeypatch):
    # Min-max rescaling drew the smallest value, 0.5, as zero relevance.
    relevance = np.array([0.5, 1.0, 2.0], dtype=np.float32).reshape(1, 1, 3)
    (scatter,) = _scatters(monkeypatch, np.zeros_like(relevance), relevance)
    np.testing.assert_allclose(scatter.get_array(), [0.25, 0.5, 1.0])


@pytest.mark.unit
def test_add_relevance_alone_centres_signed_relevance():
    from matplotlib import pyplot as plt

    from xai4tsc.utils.plot import add_relevance

    relevance = np.array([-0.2, 0.0, 0.3, 1.0])
    _, ax = plt.subplots()
    add_relevance(ax, np.zeros(4), relevance, rel_type="points")
    assert ax.collections[0].get_clim() == (-1.0, 1.0)


@pytest.mark.unit
def test_vmin_without_vmax_raises():
    signal, relevance = _signal_relevance()
    with pytest.raises(ValueError, match="together"):
        plot_relevance(signal, relevance, vmin=-1.0)


@pytest.mark.unit
@pytest.mark.parametrize("rel_type", ["background", "intensity", "bar"])
def test_given_limits_reach_every_style(monkeypatch, rel_type):
    signal, relevance = _signal_relevance()
    (artist,) = _scatters(
        monkeypatch, signal, relevance, rel_type=rel_type, vmin=-2.0, vmax=2.0
    )
    assert artist.get_clim() == (-2.0, 2.0)


# ── batch handling ───────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_plot_relevance_batch_gt_1_creates_dir(tmp_path):
    signal, relevance = _signal_relevance(shape=(2, 1, 20))
    out = plot_relevance(
        signal, relevance, rel_type="points", save_path=tmp_path / "r.png"
    )
    assert out is not None
    # A directory named after the save stem is created for multi-sample output.
    out_dir = tmp_path / "r"
    assert out_dir.is_dir()
    assert (out_dir / "r0.png").exists()
    assert (out_dir / "r1.png").exists()
