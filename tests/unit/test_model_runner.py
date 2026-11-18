"""Unit tests for the runner's model dispatch - builds and reloads, trains none."""

import pytest
import torch
from experiment_runner.main import _build_model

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


@pytest.mark.unit
def test_an_inferred_value_contradicting_the_checkpoint_names_the_dataset(tmp_path):
    # The user never wrote num_classes, so the message speaks of the dataset.
    _, ckpt = _checkpoint(tmp_path)
    entry = {
        "model": "FCN",
        "model_ckpt_path": str(ckpt),
        "init_params": {"in_channels": 1, "num_classes": 5},
    }

    with pytest.raises(
        ValueError,
        match=r"the checkpoint was trained with num_classes=2, this dataset has 5",
    ):
        _build_model(entry, "cpu", tmp_path, inferred={"num_classes"})


@pytest.mark.unit
def test_checkpoint_without_config_file_loads_into_the_entry_model(tmp_path):
    original, ckpt = _checkpoint(tmp_path)
    ModelBase.config_path_for(ckpt).unlink()
    entry = {"model": "FCN", "model_ckpt_path": str(ckpt), "init_params": _PARAMS}

    model = _build_model(entry, "cpu", tmp_path)

    for key, tensor in original.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[key])
