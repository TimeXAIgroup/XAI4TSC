"""
FreqRISE — explaining time series by random frequency masking.

Perturbation-based attribution that masks coefficients in the frequency (real
FFT) or time-frequency (STFT) domain and measures the effect on the model's
score for the target class. Univariate series (``C == 1``) are the validated
path; multivariate inputs are masked with a shared coefficient mask broadcast
across channels.

Method
------
For an invertible spectral transform ``g`` and a random binary mask ``M`` over
the coefficient grid, the masked signal fed to the classifier is
``x̂(M) = g⁻¹(g(x) ⊙ M)``. Averaging the masked predictions weighted by the masks
gives the per-coefficient relevance for class ``c`` (Brüsch et al., Eq. 3):

    R_c = 1 / (N · E[M]) · Σ_n  ŷ_c(x̂(M_n)) · M_n

where ``N`` is the number of masks, ``ŷ_c`` is the model's **logit** for the
target class, and ``E[M]`` is the Bernoulli keep probability. Masks are sampled
on a coarse ``num_cells`` grid and interpolated up to the coefficient grid to
make them smooth.

The logit is the paper's choice, "since these show higher sensitivity to changes
in the input": softmax saturates, so on a confident model masking a genuinely
important coefficient barely moves the probability while it moves the logit a
lot, which compresses exactly the signal being measured. A logit is signed and
unbounded, so the accumulated relevance may be negative; :meth:`_rescale` min-max
scales each map to ``[0, 1]`` at the end, which is order-preserving, so the
ranking a metric or plot reads is unaffected by the offset.

Reference
---------
T. Brüsch, K. K. Wickstrøm, M. N. Schmidt, T. S. Alstrøm, and R. Jenssen,
"FreqRISE: Explaining time series using frequency masking," in Proc. 6th Northern
Lights Deep Learning Conf. (NLDL), PMLR vol. 265, 2025, pp. 16-31.
https://proceedings.mlr.press/v265/brusch25a.html (arXiv:2406.13584)

This is an independent reimplementation written from the published algorithm
(Eq. 3 and the masking procedure above); it does not derive from any third-party
FreqRISE source code.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
from torch.fft import irfft, rfft
from torch.nn.functional import interpolate

from .._random import DEFAULT_SEED
from ..models.base import predict_probs
from ..utils.fourier_transforms import (
    DomainTransform,
    RFFTransform,
    check_transform,
)
from ._types import DataType, Domain
from .base import PerturbationExplainer

if TYPE_CHECKING:
    from ._types import Explanation

logger = logging.getLogger(__name__)


class FreqRISEExplainer(PerturbationExplainer):
    """
    FreqRISE: attribution via random masking in the frequency / TF domain.

    Parameters
    ----------
    masks_per_batch : int
        Number of masks evaluated per forward pass. Also the batch size when
        :meth:`explain` picks the predicted classes itself (no *targets*).
    num_batches : int
        Number of mask batches; the total mask count is
        ``num_batches * masks_per_batch``.
    domain : str
        ``"fft"`` (frequency, via real FFT) or ``"stft"`` (time-frequency).
    transform : DomainTransform, optional
        Transform used for ``domain="stft"`` (an
        :class:`~xai4tsc.utils.fourier_transforms.STFTransform`). Required for
        ``"stft"``; ignored for ``"fft"`` (which uses ``torch.fft.rfft``).
    num_cells : int
        Resolution of the coarse mask grid before it is interpolated up to the
        coefficient grid, by default ``8``. ``num_cells // 2`` must be smaller
        than the smallest transform dimension, so the default is deliberately
        coarse: a finer grid fails on any small STFT.
    probability_of_keep : float
        Bernoulli probability that a coarse cell is kept; equals ``E[M]`` in the
        relevance normalisation (default 0.5, as in the paper).
    seed : int or None
        Seed for the mask draw, :data:`~xai4tsc.DEFAULT_SEED` by default. A
        local generator is built from it on every :meth:`explain` call, so an
        attribution is a pure function of ``(model, data, params, seed)`` and
        the process-global ``torch`` stream is never touched. ``None`` draws
        from the ambient global stream instead, which is not reproducible.

        Masks are aligned by a sample's position within one call. A metric that
        re-explains in chunks (Quantus batches at 64) therefore aligns with the
        attribution it scores only while the explained samples fit in one
        chunk; beyond that, later chunks restart the mask sequence.
    """

    data_applicability: ClassVar[set[DataType]] = {DataType.TIME_SERIES}
    explanation_domains: ClassVar[set[Domain]] = {
        Domain.FREQUENCY,
        Domain.TIME_FREQUENCY,
    }
    explains_in_data_domain: ClassVar[bool] = False
    accepts_data_domains: ClassVar[set[Domain]] = {Domain.TIME}

    def __init__(
        self,
        masks_per_batch: int = 10,
        num_batches: int = 300,
        domain: str = "stft",
        transform: DomainTransform | None = None,
        num_cells: int = 8,
        probability_of_keep: float = 0.5,
        seed: int | None = DEFAULT_SEED,
    ) -> None:
        if domain not in ("fft", "stft"):
            raise ValueError(f"domain must be 'fft' or 'stft', got {domain!r}.")
        self.masks_per_batch = masks_per_batch
        self.num_batches = num_batches
        self.domain = domain
        self.transform = check_transform(transform)
        if domain == "stft" and self.transform is None:
            raise ValueError(
                "FreqRISE with domain='stft' requires a time-frequency transform "
                "(e.g. an STFTransform); none was supplied."
            )
        # FFT mode masks the one-sided real FFT directly. Expose a matching
        # RFFTransform so the explanation carries a transform that downstream
        # metrics can forward/invert (its shape matches the (n, C, T//2+1)
        # relevance grid).
        if domain == "fft" and self.transform is None:
            self.transform = RFFTransform()
        self.num_cells = num_cells
        self.probability_of_keep = probability_of_keep
        self.seed = seed

    def explain(
        self,
        model: torch.nn.Module,
        exp: Explanation,
        device: str | torch.device,
        targets: list | None,
        **kwargs: object,
    ) -> np.ndarray:
        """Compute FreqRISE relevance for the samples in *exp*."""
        # A local RNG generator to ensure same results.
        generator = (
            torch.Generator().manual_seed(int(self.seed))
            if self.seed is not None
            else None
        )
        data = torch.as_tensor(exp.data, dtype=torch.float32)
        timesteps = data.shape[-1]
        if isinstance(self.transform, RFFTransform):
            self.transform.n = timesteps
        if targets is None:
            targets = (
                predict_probs(model, exp.data, self.masks_per_batch)
                .argmax(axis=1)
                .tolist()
            )

        model = model.eval().to(device)
        spatial_dims = 2 if self.domain == "stft" else 1

        relevances = []
        for idx, (sample, target) in enumerate(zip(data, targets, strict=True)):
            logger.info("FreqRISE: explaining sample %d / %d", idx + 1, len(data))
            with torch.no_grad():
                relevance = self._relevance(
                    model,
                    sample.to(device),
                    int(target),
                    device,
                    spatial_dims,
                    generator,
                )
            relevances.append(self._rescale(relevance.cpu()))

        # (n_samples, *grid) → insert the channel axis: (n, 1, *grid).
        result = torch.stack(relevances).unsqueeze(1).numpy()
        exp.explanation_domain = (
            Domain.FREQUENCY if self.domain == "fft" else Domain.TIME_FREQUENCY
        )
        return result

    def _relevance(
        self,
        model: torch.nn.Module,
        sample: torch.Tensor,
        target: int,
        device: str | torch.device,
        spatial_dims: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Accumulate Eq. 3 relevance over all masks for a single ``(C, T)`` sample."""
        timesteps = sample.shape[-1]
        coeffs = self._to_spectral(sample.unsqueeze(0))  # (1, C, *grid)
        grid = tuple(coeffs.shape[-spatial_dims:])
        if self.num_cells // 2 >= min(grid):
            raise ValueError(
                f"num_cells // 2 ({self.num_cells // 2}) must be smaller than the "
                f"smallest transform dimension {min(grid)} (grid {grid}); reduce "
                f"num_cells or use a finer transform."
            )

        # Eq. 3 numerator: Σ_n ŷ_c(x̂(M_n)) · M_n, accumulated over mask batches.
        importance = torch.zeros(grid, device=device)
        for _ in range(self.num_batches):
            masks = self._sample_masks(
                self.masks_per_batch, grid, device, generator
            )  # (B, *grid)
            masked = coeffs * masks.unsqueeze(1)  # broadcast over channels
            recon = self._from_spectral(masked, timesteps)  # (B, C, T)
            # Raw logits, not softmax probabilities: the paper weights each mask
            # by the pre-activation score, which stays sensitive where the
            # probability has saturated. Models here emit logits by contract.
            logits = model(recon.float())[:, target]  # ŷ_c per mask
            importance += torch.tensordot(logits, masks, dims=([0], [0]))

        total_masks = self.num_batches * self.masks_per_batch
        return importance / (total_masks * self.probability_of_keep)

    def _to_spectral(self, x: torch.Tensor) -> torch.Tensor:
        """Transform a time-domain signal to the masking (coefficient) domain."""
        if self.domain == "fft":
            return rfft(x)
        return self.transform.forward(x)

    def _from_spectral(self, coeffs: torch.Tensor, timesteps: int) -> torch.Tensor:
        """Invert masked coefficients back to a ``(B, C, T)`` time-domain signal."""
        if self.domain == "fft":
            return irfft(coeffs, n=timesteps, dim=-1)
        return self.transform.inverse(coeffs, length=timesteps, return_complex=False)

    def _sample_masks(
        self,
        batch: int,
        grid: tuple[int, ...],
        device: str | torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Sample a batch of smooth random masks over the coefficient *grid*.

        Bernoulli cells on a coarse ``num_cells`` grid are interpolated up to the
        full coefficient grid. Masks are drawn on CPU, from *generator* when one
        is supplied, so a fixed seed gives the same masks on any device (and to
        avoid backend gaps in ``interpolate``).
        """
        spatial = len(grid)
        coarse = (
            torch.rand(batch, 1, *((self.num_cells,) * spatial), generator=generator)
            < self.probability_of_keep
        ).float()
        if spatial == 1:
            smooth = interpolate(
                coarse, size=grid[-1], mode="linear", align_corners=False
            )
        else:
            smooth = interpolate(
                coarse, size=tuple(grid), mode="bilinear", align_corners=False
            )
        return smooth.squeeze(1).to(device)

    @staticmethod
    def _rescale(relevance: torch.Tensor) -> torch.Tensor:
        """Min-max scale a relevance map to ``[0, 1]`` (identity if constant)."""
        low, high = relevance.min(), relevance.max()
        if high > low:
            return (relevance - low) / (high - low)
        return relevance
