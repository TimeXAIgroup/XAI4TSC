"""Unit tests for the runner's model dispatch - builds and reloads, trains none."""

import json

import experiment_runner.main as runner_main
import pytest
import torch
from experiment_runner.main import _build_model
from torch import nn

from xai4tsc.models.base import ModelBase
from xai4tsc.models.models import FCN

_PARAMS = {"in_channels": 1, "num_classes": 2, "filters": [4, 8, 4]}


def _checkpoint(tmp_path):
    """Write a checkpoint with its config file, as training does."""
    model = FCN(**_PARAMS)
    model.save_model(tmp_path / "FCN_epoch_3.pt", epoch=3)
    return model, tmp_path / "FCN_epoch_3.pt"


@pytest.mark.unit
def test_checkpoint_entry_is_rebuilt_from_its_config_file(tmp_path):
    original, ckpt = _checkpoint(tmp_path)
    # A key the entry sets with the recorded value, or does not set, is no conflict.
    entry = {
        "model": "FCN",
        "model_ckpt_path": str(ckpt),
        "init_params": {"in_channels": 1},
    }

    model = _build_model(entry, "cpu", tmp_path)

    assert model.name == "FCN"
    assert model.best_epoch == 3
    for key, tensor in original.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[key])


@pytest.mark.unit
def test_init_params_contradicting_the_checkpoint_raise(tmp_path):
    _, ckpt = _checkpoint(tmp_path)
    entry = {
        "model": "FCN",
        "model_ckpt_path": str(ckpt),
        "init_params": {"in_channels": 1, "num_classes": 5},
    }

    with pytest.raises(ValueError, match=r"num_classes: 5 \(checkpoint: 2\)"):
        _build_model(entry, "cpu", tmp_path)


class _Unrecorded(ModelBase):
    """A class that does not record its constructor arguments."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(1, num_classes)

    def forward(self, x):
        return self.fc(x.mean(-1))


@pytest.mark.unit
def test_conflict_is_caught_for_a_class_that_records_no_arguments(
    tmp_path, monkeypatch
):
    # The config file is the record, not _init_params, which stays empty here.
    monkeypatch.setitem(runner_main.MODELS, "unrecorded", _Unrecorded)
    ckpt = tmp_path / "Unrecorded_epoch_1.pt"
    torch.save(_Unrecorded(num_classes=3).state_dict(), ckpt)
    config = {"class": "_Unrecorded", "init_params": {"num_classes": 3}, "epoch": 1}
    ModelBase.config_path_for(ckpt).write_text(json.dumps(config))
    entry = {
        "model": "Unrecorded",
        "model_ckpt_path": str(ckpt),
        "init_params": {"num_classes": 5},
    }

    with pytest.raises(ValueError, match=r"num_classes: 5 \(checkpoint: 3\)"):
        _build_model(entry, "cpu", tmp_path)


@pytest.mark.unit
def test_checkpoint_without_config_file_loads_into_the_entry_model(tmp_path):
    original, ckpt = _checkpoint(tmp_path)
    ModelBase.config_path_for(ckpt).unlink()
    entry = {"model": "FCN", "model_ckpt_path": str(ckpt), "init_params": _PARAMS}

    model = _build_model(entry, "cpu", tmp_path)

    for key, tensor in original.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[key])
