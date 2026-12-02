"""
Perturbation functions and their contract.

A perturbation function follows the batched contract of Quantus' current metrics,
``f(arr=(B, F), indices=(B, k), **params) -> (B, F)``: it returns a new array in
which the positions *indices* of each flattened sample are replaced, and never
modifies *arr*. Parameters are bound beforehand with :func:`functools.partial`, as
Quantus' ``make_perturb_func`` does, so every Quantus ``batch_*`` function is one of
ours and ours run inside Quantus metrics.
"""

from __future__ import annotations

import math
import numbers
from typing import Literal, Protocol, get_args

import numpy as np
import torch

from .._random import DEFAULT_SEED, resolve_rng

Baseline = Literal[
    "mean", "min", "max", "black", "white", "uniform", "centroid", "gaussian"
]
"""Baseline names understood by :func:`baseline_replacement`."""

#: The values of :data:`Baseline`.
BASELINES: frozenset[str] = frozenset(get_args(Baseline))

_ALIASES = {"black": "min", "white": "max"}


class PerturbFunc(Protocol):
    """
    The perturbation-function contract shared by explainers and metrics.

    Only numpy is implemented today; the tensor type is part of the protocol so a
    torch implementation can follow without changing the API.
    """

    def __call__[A: (np.ndarray, torch.Tensor)](
        self, arr: A, indices: A, **params: object
    ) -> A:
        """
        Return a copy of *arr* with *indices* perturbed.

        Parameters
        ----------
        arr : np.ndarray or torch.Tensor
            Flattened samples of shape ``(B, F)``.
        indices : np.ndarray or torch.Tensor
            Positions to perturb per sample, shape ``(B, k)``.
        **params : object
            Parameters bound by the caller.

        Returns
        -------
        np.ndarray or torch.Tensor
            The perturbed samples, same type and shape as *arr*.
        """
        ...


def _require_numpy(*arrays: object) -> None:
    """
    Raise on a torch tensor: the functions here are numpy only for now.

    Parameters
    ----------
    *arrays : object
        The inputs to check.

    Raises
    ------
    TypeError
        If any input is a :class:`torch.Tensor`.
    """
    if any(isinstance(a, torch.Tensor) for a in arrays):
        raise TypeError(
            "Perturbation functions take numpy arrays only for now; convert the "
            "tensor with .cpu().numpy() first."
        )


def baseline_replacement(
    arr: np.ndarray,
    indices: np.ndarray,
    perturb_baseline: Baseline | float,
    *,
    shape: tuple[int, ...] | None = None,
    per_channel: bool = False,
    reference: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    uniform_low: float = 0.0,
    uniform_high: float = 1.0,
) -> np.ndarray:
    """
    Return a copy of *arr* with *indices* replaced by a baseline.

    Equal to Quantus' ``batch_baseline_replacement_by_indices`` for numbers,
    ``mean``, ``black``, ``white`` and ``uniform`` (the latter drawn from *rng*
    instead of the global numpy stream), but not a superset: it takes no ``(B, k)``
    array baseline and no ``neighbourhood_*`` names.

    Parameters
    ----------
    arr : np.ndarray
        Flattened samples of shape ``(B, F)``. Not modified.
    indices : np.ndarray
        Positions to replace per sample, shape ``(B, k)``.
    perturb_baseline : Baseline or float
        A number is a constant. Names:

        - ``"mean"``, ``"min"``, ``"max"`` (``"black"`` and ``"white"`` are aliases
          of ``"min"`` and ``"max"``): the sample's statistic, or each channel's
          with *per_channel*.
        - ``"uniform"``: one value per sample from ``U(uniform_low, uniform_high)``.
        - ``"centroid"``: the matching positions of *reference*.
        - ``"gaussian"``: noise with the sample's (or channel's) mean and standard
          deviation.

        Names raise on complex input, numbers work.
    shape : tuple of int, optional
        Shape of one sample, e.g. ``(C, T)``; its product must equal ``F``.
        Required by *per_channel*.
    per_channel : bool
        Take ``mean`` / ``min`` / ``max`` / ``gaussian`` statistics per channel
        (the first axis of *shape*) instead of over the whole sample.
    reference : np.ndarray, optional
        Waveform of shape ``(F,)`` or ``(B, F)``, read by ``"centroid"``.
    rng : np.random.Generator, optional
        Generator for ``"uniform"`` and ``"gaussian"``; ``None`` uses one seeded with
        :data:`~xai4tsc.DEFAULT_SEED`.
    uniform_low, uniform_high : float
        Bounds of ``"uniform"``.

    Returns
    -------
    np.ndarray
        The perturbed copy, shape ``(B, F)``.

    Raises
    ------
    TypeError
        If *arr*, *indices* or *reference* is a torch tensor.
    ValueError
        If the shapes do not fit, *per_channel* has no *shape*, a name is unknown,
        a name meets complex input, or ``"centroid"`` has no *reference*.
    """
    _require_numpy(arr, indices, reference)
    if arr.ndim != 2 or indices.ndim != 2:
        raise ValueError(
            f"arr and indices must be (B, F) and (B, k), got {arr.shape} and "
            f"{indices.shape}."
        )
    n_samples, n_features = arr.shape
    if shape is not None and math.prod(shape) != n_features:
        raise ValueError(
            f"shape {tuple(shape)} does not fit {n_features} features per sample."
        )
    if per_channel and shape is None:
        raise ValueError("per_channel=True needs the per-sample shape.")

    out = arr.copy()
    rows = np.arange(n_samples)[:, None]
    if isinstance(perturb_baseline, numbers.Number):
        out[rows, indices] = perturb_baseline
        return out
    if not isinstance(perturb_baseline, str) or perturb_baseline not in BASELINES:
        raise ValueError(
            f"Unknown perturb_baseline {perturb_baseline!r}. Use a number or one "
            f"of {sorted(BASELINES)}."
        )
    if np.iscomplexobj(arr):
        raise ValueError(
            f"perturb_baseline {perturb_baseline!r} is undefined on complex input; "
            "use a number."
        )
    name = _ALIASES.get(perturb_baseline, perturb_baseline)

    if name == "centroid":
        if reference is None:
            raise ValueError("perturb_baseline='centroid' needs a reference.")
        ref = np.broadcast_to(reference, arr.shape)
        out[rows, indices] = ref[rows, indices]
        return out
    if name == "uniform":
        draw = resolve_rng(DEFAULT_SEED, rng).uniform(
            uniform_low, uniform_high, size=n_samples
        )
        out[rows, indices] = draw[:, None]
        return out

    def stat(op: str) -> np.ndarray:
        # (B, 1) over the sample, or (B, k) with each position's channel statistic.
        if not per_channel:
            return getattr(arr, op)(axis=1)[:, None]
        per_ch = getattr(arr.reshape(n_samples, shape[0], -1), op)(axis=2)
        return per_ch[rows, indices // (n_features // shape[0])]

    if name == "gaussian":
        noise = resolve_rng(DEFAULT_SEED, rng).standard_normal(indices.shape)
        out[rows, indices] = stat("mean") + stat("std") * noise
    else:
        out[rows, indices] = stat(name)
    return out
