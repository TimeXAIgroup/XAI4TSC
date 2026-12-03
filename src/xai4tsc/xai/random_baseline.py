"""
Random-baseline explainers in the frequency and time-frequency domains.

Sanity baselines for evaluation: they ignore the model and return uniform-random
relevance shaped like the transformed input. A faithful explainer should beat
these on perturbation metrics.

Each sample is seeded from its own data, so its map does not depend on its
position in a call, and a perturbed input gets a new map; a baseline that ignores
the model therefore cannot score perfect stability on a re-explaining metric.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from .._random import DEFAULT_SEED, derive_seed
from ..utils.fourier_transforms import (
    DomainTransform,
    FourierTransform,
    check_transform,
)
from ._types import DataType, Domain
from .base import PerturbationExplainer

if TYPE_CHECKING:
    from ._types import Explanation


def _uniform_per_sample(
    data: object, sample_shape: tuple[int, ...], seed: int | None
) -> np.ndarray:
    """
    Draw one uniform map per sample, seeded from the sample's data.

    Parameters
    ----------
    data : array-like
        Inputs ``(n, C, T)``.
    sample_shape : tuple of int
        Shape of one sample's map.
    seed : int or None
        Parent seed. ``None`` draws every map from OS entropy.

    Returns
    -------
    np.ndarray
        ``(n, *sample_shape)`` float32 maps.
    """
    data = np.asarray(data)
    if seed is None:
        rng = np.random.default_rng()
        return rng.uniform(size=(len(data), *sample_shape)).astype(np.float32)
    maps = []
    for x in data:
        # Hash the bytes rather than pass the array to derive_seed, whose str()
        # shortens long arrays; float32 so a float64 re-explanation agrees.
        x32 = np.ascontiguousarray(x, dtype=np.float32)
        digest = hashlib.blake2b(x32.tobytes(), digest_size=16).hexdigest()
        rng = np.random.default_rng(derive_seed(seed, x32.shape, digest))
        maps.append(rng.uniform(size=sample_shape))
    return np.stack(maps).astype(np.float32)


class RandomFrequencyExplainer(PerturbationExplainer):
    """
    Uniform-random baseline relevance in the frequency domain.

    Parameters
    ----------
    transform : DomainTransform, optional
        Transform from time to frequency domain. Defaults to a full
        :class:`~xai4tsc.utils.fourier_transforms.FourierTransform`.
    seed : int or None
        Seed for the relevance draw, :data:`~xai4tsc.DEFAULT_SEED` by default.
        Each sample's generator is seeded from it and a hash of the sample's
        data, so the same input gets the same map at any position in any call,
        and a different input a new one. ``None`` draws from OS entropy and is
        not reproducible.
    """

    data_applicability: ClassVar[set[DataType]] = {DataType.TIME_SERIES}
    explanation_domains: ClassVar[set[Domain]] = {Domain.FREQUENCY}
    explains_in_data_domain: ClassVar[bool] = False
    accepts_data_domains: ClassVar[set[Domain]] = {Domain.TIME}

    def __init__(
        self,
        transform: DomainTransform | None = None,
        seed: int | None = DEFAULT_SEED,
    ) -> None:
        self.transform = check_transform(transform) or FourierTransform()
        self.seed = seed

    def explain(
        self,
        model: torch.nn.Module,
        exp: Explanation,
        device: str | torch.device,
        targets: list | None,
        **kwargs: object,
    ) -> np.ndarray:
        """Return uniform-random relevance shaped like the frequency transform."""
        frequencies = self.transform.forward(
            torch.as_tensor(exp.data, dtype=torch.float32)
        )
        return _uniform_per_sample(exp.data, tuple(frequencies.shape[1:]), self.seed)


class RandomTimeFreqExplainer(PerturbationExplainer):
    """
    Uniform-random baseline relevance in the time-frequency domain.

    Parameters
    ----------
    transform : DomainTransform
        Transform from time to time-frequency domain (e.g. an
        :class:`~xai4tsc.utils.fourier_transforms.STFTransform`). Required — there
        is no sensible default window configuration.
    seed : int or None
        Seed for the relevance draw, :data:`~xai4tsc.DEFAULT_SEED` by default.
        Each sample's generator is seeded from it and a hash of the sample's
        data, so the same input gets the same map at any position in any call,
        and a different input a new one. ``None`` draws from OS entropy and is
        not reproducible.
    """

    data_applicability: ClassVar[set[DataType]] = {DataType.TIME_SERIES}
    explanation_domains: ClassVar[set[Domain]] = {Domain.TIME_FREQUENCY}
    explains_in_data_domain: ClassVar[bool] = False
    accepts_data_domains: ClassVar[set[Domain]] = {Domain.TIME}

    def __init__(
        self,
        transform: DomainTransform | None = None,
        seed: int | None = DEFAULT_SEED,
    ) -> None:
        self.transform = check_transform(transform)
        if self.transform is None:
            raise ValueError(
                "RandomTimeFreqExplainer requires a time-frequency transform "
                "(e.g. an STFTransform); none was supplied."
            )
        self.seed = seed

    def explain(
        self,
        model: torch.nn.Module,
        exp: Explanation,
        device: str | torch.device,
        targets: list | None,
        **kwargs: object,
    ) -> np.ndarray:
        """Return uniform-random relevance shaped like the time-frequency transform."""
        spectrograms = self.transform.forward(
            torch.as_tensor(exp.data, dtype=torch.float32)
        )
        return _uniform_per_sample(exp.data, tuple(spectrograms.shape[1:]), self.seed)
