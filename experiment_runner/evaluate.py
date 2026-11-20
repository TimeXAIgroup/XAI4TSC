"""
Runner adapter for :mod:`xai4tsc.evaluation`.

Builds the evaluator a metric configuration dict names, for the package
:func:`~xai4tsc.evaluation.evaluate` function.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from xai4tsc.utils.utils import dict_to_args

from .lookups import METRICS, QUANTUS_METRICS, build_perturb_func

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from torch import nn

    from xai4tsc.evaluation import EvaluatorBase
    from xai4tsc.xai._types import Explanation

logger = logging.getLogger("xai4tsc.runner.evaluate")


def build_evaluator(metric_conf: dict) -> EvaluatorBase:
    """
    Build the evaluator a metric entry names.

    Parameters
    ----------
    metric_conf : dict
        Metric configuration dict with keys ``"metric"`` (a ``METRICS`` key) and
        ``"init_params"``. The params are filtered to the metric's
        constructor, so shared Quantus-only params (e.g. ``normalise``) do not
        break a native evaluator.

    Returns
    -------
    EvaluatorBase
        The configured evaluator, to pass to :func:`~xai4tsc.evaluate` with the
        entry's ``call_params``.

    Raises
    ------
    ValueError
        If a Quantus metric's ``perturb_func`` names no Quantus perturbation
        function.
    """
    name = metric_conf["metric"]
    class_params = dict(metric_conf.get("init_params") or {})
    perturb = class_params.get("perturb_func")
    if name in QUANTUS_METRICS and isinstance(perturb, str):
        try:
            class_params["perturb_func"] = build_perturb_func(perturb)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    factory = METRICS[name]
    return factory(**(dict_to_args(class_params, factory) or {}))


def _animate(
    evaluator: EvaluatorBase,
    model: nn.Module,
    metric_conf: dict,
    explanation: Explanation,
    data: np.ndarray,
    labels: np.ndarray,
    save_path: Path,
) -> Path | None:
    """
    Render a perturbation-process GIF with the evaluator that scored the metric.

    Only the perturbation metrics (frequency / time-frequency) have an ``animate``
    method; for any other metric this warns and does nothing. A failure is logged
    and not raised: the GIF is optional, and the runner animates each target right
    after scoring it, so a raise would leave the later targets unscored.

    Parameters
    ----------
    evaluator : EvaluatorBase
        The evaluator built from *metric_conf* by :func:`build_evaluator`.
    model :
        The model being explained.
    metric_conf : dict
        The metric entry, read for ``animate_sample`` and ``animate_fps``.
    explanation : Explanation
        The explanation to animate.
    data, labels : np.ndarray
        The samples and target labels the explanation was computed on.
    save_path : Path
        Output GIF path.

    Returns
    -------
    Path or None
        The written GIF path, or ``None`` if the metric does not animate or the
        animation failed.
    """
    if not hasattr(evaluator, "animate"):
        logger.warning(
            "Metric '%s' does not support animation; skipping.", metric_conf["metric"]
        )
        return None
    try:
        return evaluator.animate(
            model,
            explanation,
            data,
            labels,
            save_path=save_path,
            sample=metric_conf.get("animate_sample", 0),
            fps=metric_conf.get("animate_fps", 10),
        )
    except Exception:
        logger.exception(
            "Animation %s failed; the metric's scores are unaffected.", save_path
        )
        return None
