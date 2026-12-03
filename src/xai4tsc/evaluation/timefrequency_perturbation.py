"""
Time-frequency perturbation metric (STFT pixel-flipping).

Like :class:`~xai4tsc.evaluation.frequency_evaluate.FrequencyEvaluator` but in the
time-frequency (STFT) domain; a
:class:`~xai4tsc.evaluation.frequency_evaluate.PerturbationEvaluator` subclass.
"""

from __future__ import annotations

from typing import ClassVar

from ..xai._types import Domain
from .frequency_evaluate import PerturbationEvaluator


class TimeFrequencyEvaluator(PerturbationEvaluator):
    """
    Time-frequency perturbation curve (STFT pixel-flipping).

    Like :class:`~xai4tsc.evaluation.frequency_evaluate.FrequencyEvaluator` but in the
    time-frequency (STFT) domain: the most-important STFT coefficients are replaced
    by the baseline (set to ``0.0`` by default). See
    :class:`~xai4tsc.evaluation.frequency_evaluate.PerturbationEvaluator` for the
    constructor parameters.
    """

    required_domains: ClassVar[set[Domain]] = {Domain.TIME_FREQUENCY}
    _default_features_in_step: ClassVar[int] = 5

    def _animation_cls(self) -> type:
        from ..utils.animation import TimeFrequencyPerturbationAnimation

        return TimeFrequencyPerturbationAnimation
