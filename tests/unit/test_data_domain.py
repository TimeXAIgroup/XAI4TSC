"""
Unit tests for the data domain: the domain a dataset's arrays are expressed in.

Covers the string spelling of a domain, where each dataset kind gets its domain from,
how it reaches the Explanation, how it decides a plain attributor's explanation
domain, and the refusal of a domain-lifting explainer on data it cannot transform.
"""

import numpy as np
import pytest
import torch
from torch import nn

from xai4tsc.data.base import DatasetBase
from xai4tsc.data.datasets import LocalDataset, SynthMultilabelFreqDataset
from xai4tsc.utils import STFTransform
from xai4tsc.xai import Domain
from xai4tsc.xai.explain import (
    EXPLAINERS,
    NotExplainableError,
    _get_explanation,
    check_explainable,
)
from xai4tsc.xai.explanation_domains import FrequencyExplainer
from xai4tsc.xai.feature_attribution import IntegratedGradientsExplainer


def _stft():
    return STFTransform(n_fft=16, win_length=16, hop_length=8)


class _TinyNet(nn.Module):
    def __init__(self, channels: int, timesteps: int, n_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(channels * timesteps, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


def _explain(method, params, data_domain):
    data = np.random.default_rng(0).standard_normal((3, 1, 33)).astype(np.float32)
    labels = np.array([0, 1, 0], dtype=np.int64)
    return _get_explanation(
        explainer=EXPLAINERS[method](**params),
        model=_TinyNet(1, 33, 2).eval(),
        data=data,
        labels=labels,
        encoder=None,
        targets="label",
        device="cpu",
        data_domain=data_domain,
    )[0]


# ── the string spelling ───────────────────────────────────────────────────────


@pytest.mark.unit
def test_domain_accepts_names_and_members():
    assert Domain("time") is Domain.TIME
    assert Domain("frequency") is Domain.FREQUENCY
    assert Domain("time_frequency") is Domain.TIME_FREQUENCY
    assert Domain(Domain.FREQUENCY) is Domain.FREQUENCY
    assert Domain.TIME == "time"


@pytest.mark.unit
def test_domain_rejects_an_unknown_name_listing_the_allowed_ones():
    with pytest.raises(ValueError, match=r"Unknown domain 'freq'.*'time_frequency'"):
        Domain("freq")


# ── where each dataset kind gets its domain ───────────────────────────────────


@pytest.mark.unit
def test_time_domain_is_the_default():
    assert DatasetBase.data_domain is Domain.TIME


@pytest.mark.unit
def test_local_dataset_takes_its_domain_from_the_caller():
    # Only the user knows what is in the file, so this one is a parameter.
    assert LocalDataset("/tmp/x", name="x").data_domain is Domain.TIME
    assert (
        LocalDataset("/tmp/x", name="x", data_domain="frequency").data_domain
        is Domain.FREQUENCY
    )


@pytest.mark.unit
def test_multilabel_freq_is_time_domain_despite_its_name():
    # The discriminative features are frequencies localized in time; the arrays
    # themselves are raw series, so a frequency explainer still applies to it.
    assert SynthMultilabelFreqDataset.data_domain is Domain.TIME


# ── what it decides downstream ────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.parametrize(
    "data_domain", [Domain.TIME, Domain.FREQUENCY, Domain.TIME_FREQUENCY]
)
def test_a_plain_attributor_explains_in_the_data_domain(data_domain):
    # Relevance is assigned to the features the model was given, so the attribution
    # lives wherever its input does: the model-native domain.
    exp = _explain("integrated_gradients", {}, data_domain)
    assert exp.data_domain is data_domain
    assert exp.explanation_domain is data_domain


@pytest.mark.unit
def test_a_lifting_explainer_still_names_its_own_output_domain():
    exp = _explain("frequency", {}, Domain.TIME)
    assert exp.data_domain is Domain.TIME
    assert exp.explanation_domain is Domain.FREQUENCY


@pytest.mark.unit
@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("frequency", {}),
        (
            "timefrequency",
            {"base": IntegratedGradientsExplainer(), "transform": _stft()},
        ),
        ("freqrise", {"domain": "fft"}),
        ("random_frequency", {}),
    ],
)
def test_a_lifting_explainer_is_refused_on_data_it_cannot_transform(method, params):
    # Lifting frequency data into the frequency domain would transform it twice.
    with pytest.raises(NotExplainableError, match="consumes"):
        _explain(method, params, Domain.FREQUENCY)


@pytest.mark.unit
@pytest.mark.parametrize("explainer", [FrequencyExplainer, FrequencyExplainer()])
def test_check_explainable_reads_a_class_and_an_instance_alike(explainer):
    check_explainable(explainer, "time")
    with pytest.raises(NotExplainableError) as info:
        check_explainable(explainer, Domain.FREQUENCY)
    assert info.value.accepted == {Domain.TIME}
    assert info.value.data_domain is Domain.FREQUENCY


@pytest.mark.unit
def test_an_attributor_accepts_any_domain():
    for domain in Domain:
        check_explainable(IntegratedGradientsExplainer, domain)


@pytest.mark.unit
def test_config_lists_every_refusal_with_the_package_message(monkeypatch):
    # Every shipped dataset is a raw series, so the other domains are patched in.
    from experiment_runner import config as runner_config

    domains = {Domain.FREQUENCY, Domain.TIME_FREQUENCY}
    monkeypatch.setattr(runner_config, "_configured_data_domains", lambda _c: domains)
    cfg = {
        "general": {},
        "train_config": {"models": [{"model": "FCN"}]},
        "explanation_config": {
            "explainers": [{"explainer": "Frequency"}, {"explainer": "FreqRISE"}]
        },
        "evaluation_config": {"metrics": [{"metric": "Complexity"}]},
    }
    with pytest.raises(ValueError) as info:
        runner_config.config_sanity_check(cfg)
    for explainer in (FrequencyExplainer, EXPLAINERS["freqrise"]):
        for domain in domains:
            refusal = NotExplainableError(explainer.__name__, {Domain.TIME}, domain)
            assert str(refusal) in str(info.value)


# ── config validation ─────────────────────────────────────────────────────────


@pytest.mark.unit
def test_configured_data_domains_reads_each_dataset_kind():
    from experiment_runner.config import _configured_data_domains

    config = {
        "data_config": {
            "datasets": [
                {"dataset": "ECG200"},  # UCR: always raw series
                {"dataset": "Synth_Multilabel_Freq"},  # synthetic: declares its own
                {"dataset": "local", "path": "/tmp/x"},  # local: always raw series
            ]
        }
    }
    assert _configured_data_domains(config) == {Domain.TIME}
