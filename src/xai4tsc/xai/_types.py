"""``Explanation`` dataclass; re-exports the ``DataType`` / ``Domain`` vocabulary."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .._domains import DataType, Domain

__all__ = [
    "DataType",
    "Domain",
    "Explanation",
]

if TYPE_CHECKING:
    from xai4tsc.utils.fourier_transforms import DomainTransform
    from xai4tsc.xai.base import ExplainerBase


@dataclass
class Explanation:
    """
    A standard container for explanation results.

    Attributes
    ----------
    explainer : ExplainerBase
        The explainer instance that produced this explanation. The
        re-explaining evaluation metrics run a deep copy of it, so they use the
        same method with the same settings and leave this one untouched.
    explainer_call_params : dict
        Per-call options ``explain()`` was called with, beside the construction
        options held by ``explainer``. Recorded so the re-explaining metrics
        replay the same call: an attribution scored with one set of call options
        and re-computed with another would make the metric report a configuration
        difference as a property of the explainer. Empty when none were given.
    explanation_type : str
        Category of explanation, e.g. ``"feature_attribution"``.
    exp_values : np.ndarray
        Raw explanation values, one attribution per explained sample:
        ``(n_samples, C, T)`` for :attr:`Domain.TIME` and :attr:`Domain.FREQUENCY`
        (``T`` is the coefficient count for the latter) and
        ``(n_samples, C, n_freq, n_time)`` for :attr:`Domain.TIME_FREQUENCY`.
        Empty, with no rows, for a class no sample carries; such an explanation
        cannot be scored, plotted or saved.
    labels : np.ndarray or None
        Class labels of the explained samples, one per row; ``None`` when the
        explanation was generated without labels.
    indices : np.ndarray
        Row of each explained sample in the data it was drawn from, one per
        row. The only link back to that data (``data[indices]`` gives the
        explained rows) and the key for joining explanations by sample.
    encoder : object
        Fitted label encoder used during dataset preparation.
    meta : dict
        Any extra metadata returned by the explainer.
    data_domain : Domain
        Signal domain of the explained data. Defaults to :attr:`Domain.TIME`.
    explanation_domain : Domain
        Signal domain of ``exp_values``. Defaults to :attr:`Domain.TIME`. May
        differ from ``data_domain`` (e.g. a frequency explainer consumes
        time-domain data and emits frequency-domain relevance).
    transform : DomainTransform, optional
        The stateful transform mapping between the time domain and
        ``data_domain`` / ``explanation_domain``. ``None`` for pure time-domain
        explanations. Freq/TF views of the data are *derived* on demand via
        ``transform.forward(data)`` rather than stored.
    explained_targets : np.ndarray, optional
        Class index each attribution explains, one per sample. An attribution is
        always *for* a class, and a ground-truth localization metric has to know
        which one to pick the right discriminative region. ``None`` only when the
        producer did not record it.
    metadata : list, optional
        Per-sample dataset metadata for the explained samples, aligned to
        ``exp_values`` / ``indices`` (one entry per row). Carries ground-truth
        localization (e.g. ``{"ground_truth": {class: [regions]}, ...}``) from
        datasets that provide it; consumed by ground-truth localization metrics
        such as ``TimeFrequencyAUC``. ``None`` when the dataset has no metadata.
    """

    explainer: ExplainerBase
    explanation_type: str
    exp_values: np.ndarray
    labels: np.ndarray | None
    indices: np.ndarray
    encoder: object
    meta: dict
    data_domain: Domain = Domain.TIME
    explanation_domain: Domain = Domain.TIME
    transform: DomainTransform | None = None
    metadata: list | None = None
    explained_targets: np.ndarray | None = None
    explainer_call_params: dict = field(default_factory=dict)
