"""
A sample's random draws do not depend on its position in an ``explain()`` call.

Re-explaining metrics explain again in chunks of Quantus' ``batch_size`` (64), and
the runner scores each target on the subset of samples carrying it, so the same
sample sits at another position. Its unperturbed re-explanation must still equal
the attribution being scored.
"""

import numpy as np
import pytest
from torch import nn

from xai4tsc.utils import STFTransform
from xai4tsc.xai._types import Explanation
from xai4tsc.xai.feature_attribution import TSHAPExplainer
from xai4tsc.xai.freqrise import FreqRISEExplainer
from xai4tsc.xai.random_baseline import (
    RandomFrequencyExplainer,
    RandomTimeFreqExplainer,
)

_N, _T = 70, 32  # more samples than one Quantus chunk of 64


def _exp(data):
    return Explanation(
        explainer=None,
        explanation_type="feature_attribution",
        exp_values=None,
        data=data,
        labels=np.zeros(len(data), dtype=np.int64),
        indices=np.arange(len(data)),
        encoder=None,
        meta=None,
    )


_EXPLAINERS = {
    "FreqRISE": lambda: FreqRISEExplainer(
        domain="fft", num_batches=2, masks_per_batch=4, num_cells=4, seed=7
    ),
    "TSHAP-gaussian": lambda: TSHAPExplainer(
        perturb_baseline="gaussian", window_length=4, stride=4, n_perturb_samples=2
    ),
    "Random_Frequency": lambda: RandomFrequencyExplainer(seed=7),
    "Random_TimeFrequency": lambda: RandomTimeFreqExplainer(
        transform=STFTransform(n_fft=16, win_length=16, hop_length=4), seed=7
    ),
}


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(_EXPLAINERS))
def test_a_sample_gets_the_same_attribution_at_any_position(name):
    model = nn.Sequential(nn.Flatten(), nn.Linear(_T, 2)).eval()
    data = np.random.default_rng(0).standard_normal((_N, 1, _T)).astype(np.float32)
    targets = [i % 2 for i in range(_N)]

    def explain(rows):
        rows = list(rows)
        explainer = _EXPLAINERS[name]()
        return explainer.explain(
            model, _exp(data[rows]), "cpu", [targets[i] for i in rows]
        )

    full = explain(range(_N))
    for rows in ([0], [65], range(64, _N), [3, 40, 66]):
        np.testing.assert_array_equal(explain(rows), full[list(rows)])
