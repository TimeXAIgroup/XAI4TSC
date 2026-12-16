"""Unit tests for experiment_runner/lookups.py - the string to a torch factory."""

from functools import partial

import numpy as np
import pytest
import torch
from experiment_runner.lookups import (
    OPTIMIZERS,
    build_monitor,
    build_optimizer,
    build_scheduler,
)
from sklearn.metrics import f1_score, roc_auc_score
from torch import optim
from torch.optim import lr_scheduler


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("adam", optim.Adam),
        ("adamw", optim.AdamW),
        ("sgd", optim.SGD),
        ("rmsprop", optim.RMSprop),
    ],
)
def test_build_optimizer_returns_the_named_class(name, expected):
    # With no parameters to bind it is the bare class, which keeps logs readable.
    assert build_optimizer(name) is expected


@pytest.mark.unit
def test_the_table_is_matched_case_insensitively():
    assert build_optimizer("AdamW") is optim.AdamW


@pytest.mark.unit
@pytest.mark.parametrize("empty", [None, "", "  "])
def test_no_name_leaves_the_package_default(empty):
    assert build_optimizer(empty) is None


@pytest.mark.unit
def test_params_are_bound_into_a_partial():
    # The optimizer cannot be constructed here: it needs model.parameters().
    built = build_optimizer("sgd", {"momentum": 0.9, "nesterov": True})
    assert isinstance(built, partial)
    assert built.func is optim.SGD
    assert built.keywords == {"momentum": 0.9, "nesterov": True}
    # It is callable exactly the way train_model calls it.
    weights = [torch.nn.Parameter(torch.zeros(2))]
    instance = built(weights, lr=0.01)
    assert isinstance(instance, optim.SGD)
    assert instance.param_groups[0]["momentum"] == 0.9
    assert instance.param_groups[0]["lr"] == 0.01


@pytest.mark.unit
def test_build_optimizer_resolves_a_dotted_path():
    assert build_optimizer("torch.optim.NAdam") is optim.NAdam


@pytest.mark.unit
def test_an_unknown_name_raises_and_names_the_available_keys():
    with pytest.raises(ValueError, match="Unknown optimizer: 'nadam'") as err:
        build_optimizer("nadam")  # the table holds no nadam; the dotted path does
    for key in OPTIMIZERS:
        assert key in str(err.value)


@pytest.mark.unit
@pytest.mark.parametrize("bad", [{"a": 1}, ["sgd"], 3])
def test_a_non_string_name_is_a_config_error(bad):
    with pytest.raises(ValueError, match="must be a string naming an optimizer"):
        build_optimizer(bad)


@pytest.mark.unit
def test_params_without_a_name_raise():
    with pytest.raises(ValueError, match="without an optimizer"):
        build_optimizer(None, {"momentum": 0.9})


@pytest.mark.unit
@pytest.mark.parametrize("path", ["os.system", "torch.nn.MSELoss"])
def test_a_dotted_path_that_is_not_an_optimizer_class_is_rejected(path):
    with pytest.raises(ValueError, match="not a subclass of Optimizer"):
        build_optimizer(path)


# ── schedulers ────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_build_scheduler_binds_its_params_and_takes_the_optimizer():
    built = build_scheduler("Step", {"step_size": 2, "gamma": 0.5})
    assert built.func is lr_scheduler.StepLR
    optimizer = optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=1.0)
    assert built(optimizer).step_size == 2


@pytest.mark.unit
def test_a_plateau_scheduler_takes_the_monitored_direction_unless_set():
    # The runner passes "min" without a val split, where the monitor falls back
    # to the training loss; a mode set in the config is left for train_model to
    # check.
    assert build_scheduler("plateau", mode="max").keywords == {"mode": "max"}
    assert build_scheduler("plateau").keywords == {"mode": "min"}
    built = build_scheduler("plateau", {"mode": "min", "factor": 0.5}, mode="max")
    assert built.keywords == {"mode": "min", "factor": 0.5}
    assert build_scheduler("step", {"step_size": 2}, mode="max").keywords == {
        "step_size": 2
    }


@pytest.mark.unit
def test_no_scheduler_name_keeps_the_rate_fixed_and_a_bad_one_raises():
    assert build_scheduler(None) is None
    assert build_scheduler("plateau").func is lr_scheduler.ReduceLROnPlateau
    with pytest.raises(ValueError, match="Unknown scheduler: 'steps'"):
        build_scheduler("steps")
    with pytest.raises(ValueError, match="not a subclass of LRScheduler"):
        build_scheduler("torch.optim.SGD")


# ── monitors ──────────────────────────────────────────────────────────────────

_RNG = np.random.default_rng(0)
_P3 = _RNG.dirichlet(np.ones(3), size=12)  # softmax-like rows over 3 classes


@pytest.mark.unit
def test_auroc_takes_every_task_type_as_train_model_hands_it_over():
    auroc, mode = build_monitor("AUROC")
    assert mode == "max"
    # Binary: two columns, scored as the positive one.
    y2, p2 = np.array([0, 1] * 6), _RNG.dirichlet(np.ones(2), size=12)
    assert auroc(y2, p2) == pytest.approx(roc_auc_score(y2, p2[:, 1]))
    # Multiclass: macro one-vs-rest.
    y3 = np.arange(12) % 3
    assert auroc(y3, _P3) == pytest.approx(
        roc_auc_score(y3, _P3, multi_class="ovr", average="macro")
    )
    # Multi-label: as scikit-learn takes it.
    ym = (_RNG.random((12, 3)) > 0.5).astype(np.float32)
    assert auroc(ym, _P3) == pytest.approx(roc_auc_score(ym, _P3, average="macro"))


@pytest.mark.unit
def test_a_class_missing_from_the_validation_split_is_left_out_not_nan():
    # scikit-learn makes the whole macro AUROC NaN here, and a NaN never counts
    # as an improvement, so training would keep its last epoch.
    auroc, _ = build_monitor("auroc")
    y = np.array([0, 1] * 6)  # class 2 never occurs
    expected = np.mean([roc_auc_score(y == k, _P3[:, k]) for k in (0, 1)])
    assert auroc(y, _P3) == pytest.approx(expected)


@pytest.mark.unit
def test_label_monitors_take_the_argmax_or_the_half_threshold():
    f1, _ = build_monitor("f1_macro")
    y3 = np.arange(12) % 3
    assert f1(y3, _P3) == pytest.approx(
        f1_score(y3, _P3.argmax(1), average="macro", zero_division=0)
    )
    ym = (_RNG.random((12, 3)) > 0.5).astype(np.float32)
    assert f1(ym, _P3) == pytest.approx(
        f1_score(ym, (_P3 >= 0.5).astype(int), average="macro", zero_division=0)
    )


@pytest.mark.unit
def test_no_monitor_keeps_the_loss_and_an_unknown_one_raises():
    assert build_monitor(None) == (None, "min")
    with pytest.raises(ValueError, match="Unknown monitor: 'auc'"):
        build_monitor("auc")
