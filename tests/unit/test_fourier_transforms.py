"""Unit tests for src/xai4tsc/utils/fourier_transforms.py and the Domain schema."""

import numpy as np
import pytest
import torch

from xai4tsc import Domain, Explanation
from xai4tsc.utils import (
    FourierTransform,
    RFFTransform,
    STFTransform,
)
from xai4tsc.xai import ExplainerBase

# ── FourierTransform ──────────────────────────────────────────────────────────


@pytest.mark.unit
def test_fourier_forward_shape():
    x = torch.randn(4, 2, 32)
    out = FourierTransform().forward(x)
    assert out.shape == (4, 2, 32)
    assert torch.is_complex(out)


@pytest.mark.unit
def test_fourier_round_trip():
    x = torch.randn(4, 2, 32)
    ft = FourierTransform()
    recon = ft.inverse(ft.forward(x))
    assert recon.shape == x.shape
    assert torch.allclose(recon.real, x, atol=1e-5)
    assert torch.allclose(recon.imag, torch.zeros_like(recon.imag), atol=1e-5)


@pytest.mark.unit
def test_fourier_rejects_1d():
    with pytest.raises(ValueError, match="dimension 2 or higher"):
        FourierTransform().forward(torch.randn(16))
    with pytest.raises(ValueError, match="dimension 2 or higher"):
        FourierTransform().inverse(torch.randn(16))


# ── STFTransform ──────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_stft_forward_shape():
    x = torch.randn(3, 1, 64)
    out = STFTransform(n_fft=16, win_length=16, hop_length=4).forward(x)
    # (B, C, n_freq, n_time); n_freq = n_fft // 2 + 1 for the default one-sided STFT
    assert out.shape[0] == 3
    assert out.shape[1] == 1
    assert out.shape[2] == 16 // 2 + 1
    assert torch.is_complex(out)


@pytest.mark.unit
def test_stft_round_trip():
    x = torch.randn(3, 1, 64)
    st = STFTransform(n_fft=16, win_length=16, hop_length=4)
    recon = st.inverse(st.forward(x))
    assert recon.shape[0] == 3
    assert recon.shape[1] == 1
    # hann + hop = win/4 satisfies NOLA; interior reconstructs to precision.
    n = min(recon.shape[-1], x.shape[-1])
    assert torch.allclose(recon[..., :n], x[..., :n], atol=1e-4)


@pytest.mark.unit
def test_stft_default_hop_length():
    st = STFTransform(n_fft=16, win_length=16)
    assert st.hop_length == 8


@pytest.mark.unit
def test_stft_takes_any_scipy_window_symmetric():
    from scipy.signal import get_window

    st = STFTransform(n_fft=16, win_length=16, hop_length=4, window="blackman")
    expected = get_window("blackman", 16, fftbins=False)
    assert st.window.dtype == torch.float32
    assert np.allclose(st.window.numpy(), expected)
    x = torch.randn(3, 1, 64)
    recon = st.inverse(st.forward(x))
    assert torch.allclose(recon, x, atol=1e-4)


@pytest.mark.unit
def test_stft_rejects_2d():
    with pytest.raises(ValueError, match="dimension 3 or higher"):
        STFTransform(n_fft=16, win_length=16).inverse(torch.randn(4, 16))


# ── Domain schema (Explanation defaults + explainer capability) ───────────────


@pytest.mark.unit
def test_explanation_domain_defaults_are_time():
    exp = Explanation(
        explainer="x",
        explanation_type="feature_attribution",
        exp_values=None,
        data=np.zeros((2, 1, 8)),
        labels=np.zeros(2),
        indices=np.arange(2),
        encoder=None,
        meta=None,
    )
    assert exp.data_domain is Domain.TIME
    assert exp.explanation_domain is Domain.TIME
    assert exp.transform is None


@pytest.mark.unit
def test_explainer_base_default_capability_is_time():
    assert ExplainerBase.explanation_domains == {Domain.TIME}


# ── sampling rate: freqs / times ──────────────────────────────────────────────


@pytest.mark.unit
def test_freqs_are_hz_with_a_rate_and_cycles_per_series_without():
    t_len = 500
    np.testing.assert_allclose(RFFTransform().freqs(t_len)[:3], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(RFFTransform(fs=100).freqs(t_len)[:3], [0, 0.2, 0.4])
    # An STFT bin k is k * T / n_fft cycles per series, k * fs / n_fft Hz.
    stft = STFTransform(n_fft=64, win_length=64)
    assert stft.freqs(t_len)[1] == pytest.approx(t_len / 64)
    assert stft.freqs(t_len, fs=128)[1] == pytest.approx(2.0)
    assert FourierTransform(fs=8).freqs(8).tolist() == [0, 1, 2, 3, -4, -3, -2, -1]


@pytest.mark.unit
@pytest.mark.parametrize(
    "transform",
    [FourierTransform(), RFFTransform(), STFTransform(n_fft=64, win_length=32)],
)
def test_freqs_and_times_label_every_coefficient(transform):
    t_len = 250
    coeffs = transform.forward(torch.randn(2, 1, t_len))
    if isinstance(transform, STFTransform):
        assert len(transform.freqs(t_len)) == coeffs.shape[-2]
        assert len(transform.times(t_len)) == coeffs.shape[-1]
    else:
        assert len(transform.freqs(t_len)) == coeffs.shape[-1]


@pytest.mark.unit
def test_stft_times_are_frame_centres_in_seconds_with_a_rate():
    stft = STFTransform(n_fft=64, win_length=64, hop_length=32)
    np.testing.assert_allclose(stft.times(128)[:3], [0, 32, 64])
    np.testing.assert_allclose(stft.times(128, fs=64)[:3], [0, 0.5, 1.0])


@pytest.mark.unit
@pytest.mark.parametrize(
    "make",
    [
        lambda fs: FourierTransform(fs=fs),
        lambda fs: RFFTransform(fs=fs),
        lambda fs: STFTransform(n_fft=32, win_length=32, fs=fs),
    ],
)
def test_fs_leaves_the_coefficients_bit_identical(make):
    x = torch.randn(2, 1, 128)
    assert torch.equal(make(None).forward(x), make(250.0).forward(x))


@pytest.mark.unit
@pytest.mark.parametrize("fs", [0, -100])
def test_a_non_positive_fs_raises(fs):
    with pytest.raises(ValueError, match="positive sampling rate"):
        RFFTransform(fs=fs)
