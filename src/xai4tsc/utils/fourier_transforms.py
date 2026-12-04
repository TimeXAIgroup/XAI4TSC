"""
Domain transforms (Fourier / short-time Fourier) used by frequency-domain XAI.

A :class:`DomainTransform` maps a time-domain signal to a target domain
(frequency or time-frequency) and back. Explainers use the forward direction to
express relevance in the target domain; perturbation metrics use the inverse to
return a perturbed representation to the time domain before re-querying the
model. Transform objects are *stateful* (they may cache expensive setup) and are
meant to be built once and shared via :attr:`xai4tsc.Explanation.transform`.

Mixing Fourier implementations from different libraries (e.g. torch and scipy)
has historically produced inconsistent results, so this module standardises on
``torch.fft`` / ``torch.stft``.
"""

from abc import ABC, abstractmethod

import numpy as np
import torch
from scipy.signal import get_window


def _get_window(
    window: str,
    win_length: int,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Build a window tensor for the short-time Fourier transform.

    Parameters
    ----------
    window : str
        Any window name :func:`scipy.signal.get_window` accepts, e.g. ``"hann"``,
        ``"boxcar"`` or ``"tukey"``. The window is symmetric (``fftbins=False``).
    win_length : int
        Length of the window in samples.
    device : str or torch.device
        Device to place the window tensor on.

    Returns
    -------
    torch.Tensor
        A ``float32`` window tensor of length *win_length*.

    Raises
    ------
    ValueError
        If scipy does not know *window*.
    """
    win = get_window(window, win_length, fftbins=False)
    return torch.as_tensor(win, dtype=torch.float32, device=device)


def _check_fs(fs: float | None, name: str = "fs") -> float | None:
    """
    Validate a sampling rate, returning it unchanged.

    Parameters
    ----------
    fs : float or None
        Sampling rate in Hz, or ``None`` when it is unknown.
    name : str
        Parameter name the error message uses.

    Returns
    -------
    float or None
        *fs*.

    Raises
    ------
    ValueError
        If *fs* is not positive.
    """
    if fs is not None and not fs > 0:
        raise ValueError(f"{name} must be a positive sampling rate in Hz, got {fs!r}.")
    return fs


class DomainTransform(ABC):
    """
    Abstract base for invertible time-domain ↔ target-domain transforms.

    Subclasses implement :meth:`forward` (to the target domain) and
    :meth:`inverse` (back to the time domain). Instances are stateful and may
    cache setup between calls; build once and reuse.

    :attr:`fs` and :meth:`freqs` only label the coefficient grid: no forward,
    inverse or ground-truth mask reads them, so setting a rate never changes a
    number.
    """

    fs: float | None = None
    """Sampling rate in Hz of the time-domain signal; ``None`` when unknown."""

    def freqs(self, signal_length: int, fs: float | None = None) -> np.ndarray:
        """
        Return the frequency of each coefficient bin.

        Parameters
        ----------
        signal_length : int
            Length ``T`` of the time-domain series.
        fs : float, optional
            Sampling rate in Hz to use instead of :attr:`fs`.

        Returns
        -------
        np.ndarray
            One frequency per bin: in Hz when a rate is known, else in cycles per
            series.

        Raises
        ------
        NotImplementedError
            If the transform does not describe its coefficient grid.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not describe its coefficient grid."
        )

    def _rate(self, signal_length: int, fs: float | None) -> float:
        """Return the rate *fs* or :attr:`fs` names, else the series length."""
        fs = _check_fs(fs) if fs is not None else self.fs
        return float(signal_length) if fs is None else float(fs)

    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """Transform *x* from the time domain to the target domain."""

    @abstractmethod
    def inverse(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """Transform *x* from the target domain back to the time domain."""


class FourierTransform(DomainTransform):
    """
    Discrete Fourier transform and its inverse.

    Wraps :func:`torch.fft.fft` / :func:`torch.fft.ifft` (full complex FFT) on
    the last axis.

    Parameters
    ----------
    fs : float, optional
        Sampling rate in Hz, for :meth:`freqs` only.
    """

    def __init__(self, fs: float | None = None) -> None:
        self.fs = _check_fs(fs)

    def freqs(self, signal_length: int, fs: float | None = None) -> np.ndarray:
        """
        Return the frequency of each bin, negative ones included.

        Parameters
        ----------
        signal_length : int
            Length ``T`` of the time-domain series.
        fs : float, optional
            Sampling rate in Hz to use instead of :attr:`fs`.

        Returns
        -------
        np.ndarray
            ``T`` frequencies in :func:`numpy.fft.fftfreq` order: Hz with a rate,
            else cycles per series.
        """
        return np.fft.fftfreq(signal_length, 1 / self._rate(signal_length, fs))

    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """
        Apply the Fourier transform.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(B, ..., T)`` where ``B`` is the batch dimension.
            Every series along the last axis is transformed independently.
        **kwargs : object
            Extra keyword arguments forwarded to :func:`torch.fft.fft`.

        Returns
        -------
        torch.Tensor
            Complex frequencies of shape ``(B, ..., T)``.
        """
        if x.dim() <= 1:
            raise ValueError(
                f"Input signals must have dimension 2 or higher, got {x.dim()}."
            )
        return torch.fft.fft(x, dim=-1, **kwargs)

    def inverse(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """
        Apply the inverse Fourier transform.

        Parameters
        ----------
        x : torch.Tensor
            Frequencies of shape ``(B, ..., n_freq)``. Every spectrum along the
            last axis is transformed independently.
        **kwargs : object
            Extra keyword arguments forwarded to :func:`torch.fft.ifft`.

        Returns
        -------
        torch.Tensor
            Reconstructed signals of shape ``(B, ..., T)``.
        """
        if x.dim() <= 1:
            raise ValueError(
                f"Input frequencies must have dimension 2 or higher, got {x.dim()}."
            )
        return torch.fft.ifft(x, dim=-1, **kwargs)


class RFFTransform(DomainTransform):
    """
    One-sided real Fourier transform and its inverse.

    Wraps :func:`torch.fft.rfft` / :func:`torch.fft.irfft`. For a length-``T`` real
    signal the forward yields ``T // 2 + 1`` complex bins. ``irfft`` needs the
    original length to invert exactly (it otherwise assumes an even length), so this
    transform is **stateful**: :meth:`forward` records the signal length and
    :meth:`inverse` reuses it (overridable via the ``length`` keyword). Used by
    FFT-mode FreqRISE so its explanation carries a usable transform.

    Parameters
    ----------
    n : int, optional
        Signal length for the inverse. If ``None`` it is captured on the first
        :meth:`forward` call.
    fs : float, optional
        Sampling rate in Hz, for :meth:`freqs` only.
    """

    def __init__(self, n: int | None = None, fs: float | None = None) -> None:
        self.n = n
        self.fs = _check_fs(fs)

    def freqs(self, signal_length: int, fs: float | None = None) -> np.ndarray:
        """
        Return the frequency of each one-sided bin.

        Parameters
        ----------
        signal_length : int
            Length ``T`` of the time-domain series.
        fs : float, optional
            Sampling rate in Hz to use instead of :attr:`fs`.

        Returns
        -------
        np.ndarray
            ``T // 2 + 1`` frequencies: Hz with a rate, else cycles per series
            (bin ``k`` is ``k``).
        """
        return np.fft.rfftfreq(signal_length, 1 / self._rate(signal_length, fs))

    def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        """
        Apply the one-sided real Fourier transform.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(B, ..., T)``. Records ``T`` as the inverse length.
            Every series along the last axis is transformed independently.
        **kwargs : object
            Extra keyword arguments forwarded to :func:`torch.fft.rfft`.

        Returns
        -------
        torch.Tensor
            Complex coefficients of shape ``(B, ..., T // 2 + 1)``.
        """
        if x.dim() <= 1:
            raise ValueError(
                f"Input signals must have dimension 2 or higher, got {x.dim()}."
            )
        self.n = x.shape[-1]
        return torch.fft.rfft(x, dim=-1, **kwargs)

    def inverse(
        self, x: torch.Tensor, length: int | None = None, **kwargs: object
    ) -> torch.Tensor:
        """
        Apply the inverse one-sided real Fourier transform.

        Parameters
        ----------
        x : torch.Tensor
            One-sided coefficients of shape ``(B, ..., T // 2 + 1)``.
        length : int, optional
            Output signal length. Defaults to the length recorded by
            :meth:`forward` (``self.n``).
        **kwargs : object
            Extra keyword arguments forwarded to :func:`torch.fft.irfft`.

        Returns
        -------
        torch.Tensor
            Real signals of shape ``(B, ..., length)``.
        """
        if x.dim() <= 1:
            raise ValueError(
                f"Input frequencies must have dimension 2 or higher, got {x.dim()}."
            )
        n = length if length is not None else self.n
        return torch.fft.irfft(x, n=n, dim=-1, **kwargs)


class STFTransform(DomainTransform):
    """
    Short-time Fourier transform and its inverse.

    Wraps :func:`torch.stft` / :func:`torch.istft`.

    Parameters
    ----------
    n_fft : int
        Size of the Fourier transform.
    win_length : int
        Size of the window frame and STFT filter.
    hop_length : int, optional
        Distance between neighbouring sliding window frames. Defaults to
        ``floor(win_length / 2)``.
    window : str
        Any :func:`scipy.signal.get_window` name, built symmetric (see
        :func:`_get_window`). Default ``"hann"``.
    fs : float, optional
        Sampling rate in Hz, for :meth:`freqs` and :meth:`times` only.
    """

    def __init__(
        self,
        n_fft: int,
        win_length: int,
        hop_length: int | None = None,
        window: str = "hann",
        fs: float | None = None,
    ) -> None:
        self.fs = _check_fs(fs)
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length if hop_length is not None else int(win_length // 2)
        self.window = _get_window(window, win_length)
        # Recorded on forward() so inverse() can reconstruct the exact original
        # length (istft otherwise returns a frame-derived length that may differ).
        self.signal_length: int | None = None

    def freqs(self, signal_length: int, fs: float | None = None) -> np.ndarray:
        """
        Return the frequency of each one-sided STFT bin.

        Parameters
        ----------
        signal_length : int
            Length ``T`` of the time-domain series.
        fs : float, optional
            Sampling rate in Hz to use instead of :attr:`fs`.

        Returns
        -------
        np.ndarray
            ``n_fft // 2 + 1`` frequencies: Hz with a rate, else cycles per series
            (bin ``k`` is ``k * T / n_fft``).
        """
        return np.fft.rfftfreq(self.n_fft, 1 / self._rate(signal_length, fs))

    def times(self, signal_length: int, fs: float | None = None) -> np.ndarray:
        """
        Return the centre of each STFT frame.

        Parameters
        ----------
        signal_length : int
            Length ``T`` of the time-domain series.
        fs : float, optional
            Sampling rate in Hz to use instead of :attr:`fs`.

        Returns
        -------
        np.ndarray
            ``1 + T // hop_length`` frame centres (``torch.stft`` pads with
            ``center=True``): seconds with a rate, else samples.
        """
        fs = _check_fs(fs) if fs is not None else self.fs
        centres = np.arange(1 + signal_length // self.hop_length) * self.hop_length
        return centres / fs if fs is not None else centres.astype(float)

    def forward(
        self,
        x: torch.Tensor,
        return_complex: bool = True,
        **kwargs: object,
    ) -> torch.Tensor:
        """
        Apply the short-time Fourier transform.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(B, ..., T)`` where ``B`` is the batch dimension.
            Higher-dimensional inputs are flattened so every series is
            transformed independently.
        return_complex : bool
            Whether to return a complex spectrogram. Default ``True``.
        **kwargs : object
            Extra keyword arguments forwarded to :func:`torch.stft`.

        Returns
        -------
        torch.Tensor
            Spectrograms of shape ``(B, -1, n_freq, n_time)``.
        """
        if x.dim() <= 1:
            raise ValueError(
                f"Input signals must have dimension 2 or higher, got {x.dim()}."
            )

        batch_size = x.shape[0]
        timeseries_len = x.shape[-1]
        self.signal_length = timeseries_len
        x = x.reshape(-1, timeseries_len)

        spectrograms = torch.stft(
            x,
            return_complex=return_complex,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(x.device),
            **kwargs,
        )

        return spectrograms.reshape(
            batch_size, -1, spectrograms.shape[-2], spectrograms.shape[-1]
        )

    def inverse(
        self, x: torch.Tensor, length: int | None = None, **kwargs: object
    ) -> torch.Tensor:
        """
        Apply the inverse short-time Fourier transform.

        Parameters
        ----------
        x : torch.Tensor
            Spectrograms of shape ``(B, ..., n_freq, n_time)``.
            Higher-dimensional inputs are flattened so every spectrogram is
            transformed independently.
        length : int, optional
            Output signal length. Defaults to the length recorded by
            :meth:`forward` (``self.signal_length``); ``istft`` otherwise returns
            a frame-derived length that may not equal the original.
        **kwargs : object
            Extra keyword arguments forwarded to :func:`torch.istft`.

        Returns
        -------
        torch.Tensor
            Reconstructed signals of shape ``(B, -1, T)``.
        """
        if x.dim() <= 2:
            raise ValueError(
                f"Input spectrograms must have dimension 3 or higher, got {x.dim()}."
            )

        batch_size = x.shape[0]
        num_frequencies = x.shape[-2]
        num_timesteps = x.shape[-1]
        x = x.reshape(-1, num_frequencies, num_timesteps)

        signals = torch.istft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(x.device),
            length=length if length is not None else self.signal_length,
            **kwargs,
        )

        return signals.reshape(batch_size, -1, signals.shape[-1])


def check_transform(transform: DomainTransform | None) -> DomainTransform | None:
    """
    Validate a transform argument, returning it unchanged.

    Called from explainer constructors, so a wrong type fails when the explainer
    is built rather than at the first explanation.

    Parameters
    ----------
    transform : DomainTransform or None
        The transform, or ``None`` for the explainer's default.

    Returns
    -------
    DomainTransform or None
        *transform*.

    Raises
    ------
    TypeError
        If *transform* is neither a ``DomainTransform`` nor ``None``, for
        example a ``{"name", "params"}`` mapping.
    """
    if transform is None or isinstance(transform, DomainTransform):
        return transform
    raise TypeError(
        f"transform must be a DomainTransform or None, got "
        f"{type(transform).__name__}; build it directly, e.g. STFTransform(n_fft=64)."
    )
