"""
Frequency-domain perturbation metric (frequency pixel-flipping).

Ranks the explanation's frequency coefficients by importance, progressively
replaces the most-important ones with a baseline, inverts back to the time domain,
and tracks the model's predicted probability for the target class. A faithful
explanation makes the prediction drop quickly.

Implemented as :class:`FrequencyEvaluator`, an
:class:`~xai4tsc.evaluation.base.EvaluatorBase` subclass that reads the domain transform
from the explanation. The shared perturbation-curve logic lives in
:class:`PerturbationEvaluator`, which perturbs through a function following the
contract of :mod:`xai4tsc.utils.perturbation`.
"""

from __future__ import annotations

import functools
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from ..models.base import predict_probs
from ..utils.perturbation import Baseline, baseline_replacement
from ..utils.utils import _accepts_named
from ..xai._types import DataType, Domain
from .base import EvaluatorBase

if TYPE_CHECKING:
    from torch import nn

    from ..utils.fourier_transforms import DomainTransform
    from ..utils.perturbation import PerturbFunc
    from ..xai._types import Explanation


def _perturbation_curve(
    model: nn.Module,
    x_batch: np.ndarray,
    y_batch: np.ndarray,
    a_batch: np.ndarray,
    transform: DomainTransform,
    *,
    features_in_step: int,
    perturb_func: PerturbFunc,
    return_aoc: bool,
    collect_frames: bool = False,
    frame_sample: int = 0,
    batch_size: int | None = None,
) -> list | tuple[list, dict]:
    """
    Run a domain perturbation curve and return per-sample curves or AOC scores.

    Parameters
    ----------
    model : torch.nn.Module
        Any module returning logits; its probabilities come from
        :func:`~xai4tsc.models.base.predict_probs`. It is put in eval mode.
    x_batch : np.ndarray
        Time-domain inputs ``(B, C, T)``.
    y_batch : np.ndarray
        Target class index per sample.
    a_batch : np.ndarray
        Attribution in the transform's coefficient shape. Complex arrays are
        reduced to magnitude for ranking.
    transform : DomainTransform
        The domain transform (forward to coefficients, inverse back to time).
    features_in_step : int
        Number of coefficients perturbed per step.
    perturb_func : PerturbFunc
        Called as ``perturb_func(arr=(B, F), indices=(B, k))`` on the flattened
        coefficients, with its parameters already bound; ``shape`` (the
        per-sample coefficient shape) is added when it names it.
    return_aoc : bool
        If ``True`` return per-sample AOC (``1 - AUC / n_steps``); else the raw
        per-sample perturbation curves.
    collect_frames : bool
        If ``True`` also record per-step animation frames for a single sample and
        return ``(result, frames)``. Off by default (scoring is unaffected).
    frame_sample : int
        Index of the sample to record frames for when *collect_frames* is set.
    batch_size : int, optional
        Samples per forward pass when the perturbed inputs are scored. ``None``
        runs the whole batch at once.

    Returns
    -------
    list or tuple of (list, dict)
        Per-sample AOC floats / per-sample curves; plus a frame dict when
        *collect_frames* is set (keys ``time``, ``coeffs``, ``relevance``,
        ``prediction``).
    """
    # A caller of an evaluator's own evaluate() may pass a model in train mode,
    # where dropout and batch norm would move every point of the curve.
    model.eval()
    coeffs = transform.forward(torch.as_tensor(x_batch, dtype=torch.float32))
    coeffs = coeffs.cpu().numpy()
    coeff_shape = coeffs.shape
    n_samples = coeff_shape[0]

    a = np.asarray(a_batch)
    a = np.abs(a) if np.iscomplexobj(a) else a
    if a.shape != coeff_shape:
        a = np.broadcast_to(a, coeff_shape)
    a_flat = a.reshape(n_samples, -1)
    n_features = a_flat.shape[-1]
    # Most-important coefficient first.
    a_indices = np.argsort(-a_flat, axis=1)

    n_steps = math.ceil(n_features / features_in_step)
    shape = {"shape": coeff_shape[1:]} if _accepts_named(perturb_func, "shape") else {}
    perturbed = coeffs.reshape(n_samples, -1).copy()

    preds = []
    time_frames: list = []
    coeff_frames: list = []
    for step in range(n_steps + 1):
        if step > 0:
            ix = a_indices[:, (step - 1) * features_in_step : step * features_in_step]
            perturbed = perturb_func(arr=perturbed, indices=ix, **shape)
        recon = transform.inverse(torch.as_tensor(perturbed.reshape(coeff_shape)))
        if torch.is_complex(recon):
            recon = recon.real
        recon = recon.cpu().numpy().reshape(x_batch.shape).astype(np.float32)
        probs = predict_probs(model, recon, batch_size)
        preds.append(probs[np.arange(n_samples), y_batch])
        if collect_frames:
            time_frames.append(recon[frame_sample])
            coeff_frames.append(perturbed.reshape(coeff_shape)[frame_sample])

    curve = np.stack(preds, axis=1)
    if return_aoc:
        auc = np.trapezoid(curve, axis=1)
        result = [float(1.0 - (a_ / n_steps)) for a_ in auc]
    else:
        result = curve.tolist()

    if collect_frames:
        frames = {
            "time": np.stack(time_frames),  # (n_steps+1, C, T)
            "coeffs": np.stack(coeff_frames),  # (n_steps+1, C, *F)
            "relevance": a[frame_sample],  # (C, *F)
            "prediction": curve[frame_sample],  # (n_steps+1,)
        }
        return result, frames
    return result


class PerturbationEvaluator(EvaluatorBase, ABC):
    """
    Shared base for domain perturbation-curve metrics (frequency / time-frequency).

    Subclasses declare :attr:`required_domains`, a default ``features_in_step``
    (:attr:`_default_features_in_step`), and supply an :meth:`_animation_cls`.
    :meth:`evaluate` and :meth:`animate` take the same inputs and read the domain
    ``transform`` from the explanation unless the constructor sets one.

    Parameters
    ----------
    transform : DomainTransform, optional
        Domain transform. Usually left ``None``, so it is read from the
        explanation; a transform set here takes precedence.
    features_in_step : int, optional
        Number of coefficients perturbed per step; falls back to
        :attr:`_default_features_in_step` when ``None``.
    perturb_baseline : Baseline or float
        Baseline passed to *perturb_func*, as in a Quantus metric. With the default
        function a number is the value the coefficients are set to (``0.0``
        removes them); a name raises, because the coefficients are complex.
    return_aoc_per_sample : bool
        Return per-sample AOC instead of the raw perturbation curves.
    perturb_func : PerturbFunc, optional
        Perturbation function following the contract of
        :mod:`xai4tsc.utils.perturbation`, called on the flattened coefficients.
        ``None`` uses :func:`~xai4tsc.utils.perturbation.baseline_replacement`.
    perturb_func_kwargs : dict, optional
        Further keyword arguments for *perturb_func*.
    """

    data_applicability: ClassVar[set[DataType]] = {DataType.TIME_SERIES}
    required_domains: ClassVar[set[Domain]] = set()
    _default_features_in_step: ClassVar[int] = 1

    def __init__(
        self,
        transform: DomainTransform | None = None,
        features_in_step: int | None = None,
        perturb_baseline: Baseline | float = 0.0,
        return_aoc_per_sample: bool = False,
        perturb_func: PerturbFunc | None = None,
        perturb_func_kwargs: dict | None = None,
    ) -> None:
        self.transform = transform
        self.features_in_step = (
            self._default_features_in_step
            if features_in_step is None
            else features_in_step
        )
        self.perturb_baseline = perturb_baseline
        self.return_aoc_per_sample = return_aoc_per_sample
        kwargs = {**(perturb_func_kwargs or {}), "perturb_baseline": perturb_baseline}
        self._perturb_func = functools.partial(
            perturb_func or baseline_replacement, **kwargs
        )

    @abstractmethod
    def _animation_cls(self) -> type:
        """Return the animation class for this metric's domain."""

    def evaluate(
        self,
        model: nn.Module,
        explanation: Explanation,
        data: np.ndarray,
        labels: np.ndarray,
        device: str = "cpu",
        batch_size: int | None = None,
        **kwargs: object,
    ) -> list:
        """
        Compute the domain perturbation curve (or AOC) for the batch.

        The domain ``transform`` is taken from the constructor if set, else from the
        explanation; complex attributions are reduced to magnitude first.

        Parameters
        ----------
        model : torch.nn.Module
            Any module returning logits.
        explanation : Explanation
            The explanation to score; supplies the attribution and its transform.
        data : np.ndarray
            Time-domain inputs ``(B, C, T)``.
        labels : np.ndarray
            Target class index per sample.
        device : str
            Unused; the model is run on its own device.
        batch_size : int, optional
            Samples per forward pass, as Quantus' ``batch_size``. Bounds the
            memory of each step's forward pass; ``None`` (default) runs the whole
            batch at once. Scores do not depend on it.
        **kwargs : object
            Ignored; accepted so the shared evaluation call can pass ``seed``.

        Returns
        -------
        list
            Per-sample perturbation curves, or per-sample AOC scores.

        Raises
        ------
        NotScorableError
            If the explanation has no rows.
        """
        from .evaluate import _require_rows

        _require_rows(explanation, self.metric_name or type(self).__name__)
        transform, a_batch = self._transform_and_attribution(explanation)
        return _perturbation_curve(
            model,
            data,
            labels,
            a_batch,
            transform,
            features_in_step=self.features_in_step,
            perturb_func=self._perturb_func,
            return_aoc=self.return_aoc_per_sample,
            batch_size=batch_size,
        )

    def _transform_and_attribution(
        self, explanation: Explanation
    ) -> tuple[DomainTransform, np.ndarray]:
        """
        Return the domain transform and the real-valued attribution to rank by.

        Parameters
        ----------
        explanation : Explanation
            Supplies the attribution and, unless the constructor set one, the
            transform.

        Returns
        -------
        tuple
            ``(transform, attribution)``; complex attributions are reduced to
            magnitude.

        Raises
        ------
        ValueError
            If neither the constructor nor the explanation has a transform.
        """
        transform = (
            self.transform if self.transform is not None else explanation.transform
        )
        if transform is None:
            raise ValueError(
                f"{type(self).__name__} requires a domain transform; none was "
                "available on the explanation."
            )
        return transform, self.real_attribution(explanation.exp_values)

    def animate(
        self,
        model: nn.Module,
        explanation: Explanation,
        data: np.ndarray,
        labels: np.ndarray,
        save_path: Path | str,
        sample: int = 0,
        fps: int = 20,
    ) -> Path:
        """
        Render one sample's perturbation process as a GIF (does not affect scoring).

        Takes the same inputs as :meth:`evaluate`, so the evaluator that scored an
        explanation can animate it.

        Parameters
        ----------
        model : torch.nn.Module
            Any module returning logits.
        explanation : Explanation
            Supplies the attribution and, unless the constructor set one, the
            domain transform.
        data : np.ndarray
            Time-domain inputs ``(B, C, T)``.
        labels : np.ndarray
            Target class index per sample.
        save_path : Path or str
            Output GIF path (a ``.gif`` suffix is enforced).
        sample : int
            Index of the sample to animate.
        fps : int
            Frames per second.

        Returns
        -------
        Path
            The written GIF path.

        Raises
        ------
        ValueError
            If neither the constructor nor the explanation has a transform.
        """
        transform, a_batch = self._transform_and_attribution(explanation)
        _, frames = _perturbation_curve(
            model,
            data,
            labels,
            a_batch,
            transform,
            features_in_step=self.features_in_step,
            perturb_func=self._perturb_func,
            return_aoc=False,
            collect_frames=True,
            frame_sample=sample,
        )
        return self._animation_cls()(frames).save(save_path, fps=fps)


class FrequencyEvaluator(PerturbationEvaluator):
    """
    Frequency-domain perturbation curve (frequency pixel-flipping).

    Ranks the explanation's frequency coefficients by importance, progressively
    replaces the most-important ones with a baseline, inverts back to the time
    domain, and tracks the model's predicted probability for the target class.
    See :class:`PerturbationEvaluator` for the constructor parameters.
    """

    required_domains: ClassVar[set[Domain]] = {Domain.FREQUENCY}
    _default_features_in_step: ClassVar[int] = 1

    def _animation_cls(self) -> type:
        from ..utils.animation import FrequencyPerturbationAnimation

        return FrequencyPerturbationAnimation
