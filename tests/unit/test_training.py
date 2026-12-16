"""Unit tests for the loss and optimizer contract of ``ModelBase.train_model``."""

import warnings
from functools import partial

import numpy as np
import pytest
import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset

from xai4tsc.models.base import (
    _batch_accuracy_counts,
    _loader,
    _target_tensor,
    predict_probs,
)
from xai4tsc.models.models import FCN

_TINY_FCN = {
    "in_channels": 1,
    "num_classes": 2,
    "filters": [4, 8, 4],
    "kernel_sizes": [7, 5, 3],
}
_HP = {"epochs": 2, "batch_size": 8, "patience": 5, "save_best": False}


def _batch(n_classes=2, multi_label=False):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((16, 1, 32)).astype("float32")
    if multi_label:
        labels = rng.integers(0, 2, size=(16, n_classes)).astype(np.int64)
    else:
        labels = np.array(list(range(n_classes)) * (16 // n_classes))
    return data, labels


def _model(tmp_path, n_classes=2, output_activation="softmax"):
    model = FCN(
        **{**_TINY_FCN, "num_classes": n_classes},
        output_activation=output_activation,
    )
    return model.configure(device="cpu", save_path=tmp_path)


# ── the target dtype follows the rank ─────────────────────────────────────────


@pytest.mark.unit
def test_target_tensor_dtype_follows_the_rank():
    # CrossEntropyLoss takes int64 indices and rejects int32 and float32;
    # BCEWithLogitsLoss needs float and rejects int64. The rank decides which.
    assert _target_tensor(np.array([0, 1, 2])).dtype == torch.int64
    assert _target_tensor(np.array([[0, 1], [1, 0]])).dtype == torch.float32


# ── early stopping ───────────────────────────────────────────────────────────


@pytest.mark.unit
@pytest.mark.parametrize("save_best", [True, False])
def test_early_stopping_does_not_depend_on_save_best(tmp_path, caplog, save_best):
    # A zero learning rate keeps the loss flat: epoch 1 improves on the start
    # value, the next `patience` epochs do not. Once, best_loss was only updated
    # when save_best was set, so without it every epoch counted as improving.
    data, labels = _batch()
    with caplog.at_level("INFO", logger="xai4tsc.models.base"):
        _model(tmp_path).train_model(
            (data, labels),
            epochs=12,
            batch_size=8,
            patience=3,
            learn_rate=0.0,
            save_best=save_best,
            # BatchNorm sees other batches in another order, so the loss moves.
            shuffle=False,
        )
    assert "Early stopping at epoch 4" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(("min_delta", "stop"), [(0.05, 5), (0.15, 4)])
def test_min_delta_decides_what_counts_as_an_improvement(
    tmp_path, caplog, min_delta, stop
):
    # The score falls by 0.1 once, then stays flat: that step is an improvement
    # under a 0.05 threshold and none under 0.15, so patience counts from it or
    # from epoch 1.
    scores = iter([1.0, 0.9, 0.9, 0.9, 0.9, 0.9])
    data, labels = _batch()
    with caplog.at_level("INFO", logger="xai4tsc.models.base"):
        _model(tmp_path).train_model(
            (data, labels),
            (data, labels),
            epochs=6,
            patience=3,
            min_delta=min_delta,
            monitor=lambda y, p: next(scores),
            save_best=False,
        )
    assert f"Early stopping at epoch {stop} " in caplog.text


@pytest.mark.unit
def test_a_score_far_from_zero_still_counts_as_an_improvement(tmp_path):
    # A fixed start value of -1e6 would never be beaten by these scores, so
    # nothing would be kept but the last epoch.
    scores = iter([-3e6, -2e6, -2.5e6])
    data, labels = _batch()
    model = _model(tmp_path)
    model.train_model(
        (data, labels),
        (data, labels),
        epochs=3,
        patience=5,
        monitor=lambda y, p: next(scores),
        mode="max",
    )
    assert model.best_epoch == 2


@pytest.mark.unit
def test_a_negative_min_delta_still_stops_early(tmp_path, caplog):
    # Read as -0.005 the check would count a flat loss as improving forever.
    data, labels = _batch()
    with caplog.at_level("INFO", logger="xai4tsc.models.base"):
        _model(tmp_path).train_model(
            (data, labels),
            epochs=12,
            batch_size=8,
            patience=3,
            learn_rate=0.0,
            shuffle=False,
            min_delta=-5e-3,
            save_best=False,
        )
    assert "Early stopping at epoch 4" in caplog.text


@pytest.mark.unit
def test_a_max_monitor_keeps_its_highest_epoch_and_stops_on_its_patience(
    tmp_path, caplog
):
    # The loss falls every epoch; the monitor peaks at epoch 2, so the loss
    # would keep epoch 6 and the monitor has to keep epoch 2.
    scores = iter([0.1, 0.5, 0.3, 0.2, 0.4, 0.45])
    data, labels = _batch()
    model = _model(tmp_path)
    with caplog.at_level("INFO", logger="xai4tsc.models.base"):
        model.train_model(
            (data, labels),
            (data, labels),
            epochs=6,
            patience=4,
            min_delta=0.0,
            monitor=lambda y, p: next(scores),
            mode="max",
        )
    assert "Early stopping at epoch 6" in caplog.text
    assert "monitor: 0.5000" in caplog.text
    assert model.best_epoch == 2


@pytest.mark.unit
def test_a_nan_monitor_value_is_reported_once(tmp_path, caplog):
    data, labels = _batch()
    with caplog.at_level("WARNING", logger="xai4tsc.models.base"):
        _model(tmp_path).train_model(
            (data, labels),
            (data, labels),
            monitor=lambda y, p: float("nan"),
            mode="max",
            **{**_HP, "epochs": 3},
        )
    assert caplog.text.count("The monitor returned NaN") == 1


@pytest.mark.unit
def test_mode_max_without_a_monitor_raises(tmp_path):
    data, labels = _batch()
    with pytest.raises(ValueError, match='mode="max" needs a monitor'):
        _model(tmp_path).train_model((data, labels), mode="max", **_HP)
    with pytest.raises(ValueError, match="mode must be one of"):
        _model(tmp_path).train_model((data, labels), mode="maximum", **_HP)


@pytest.mark.unit
def test_a_step_scheduler_changes_the_learning_rate_per_epoch(tmp_path, caplog):
    data, labels = _batch()
    with caplog.at_level("INFO", logger="xai4tsc.models.base"):
        _model(tmp_path).train_model(
            (data, labels),
            learn_rate=0.1,
            scheduler=partial(lr_scheduler.StepLR, step_size=1, gamma=0.5),
            **{**_HP, "epochs": 3},
        )
    assert [
        r.message.split("lr: ")[1] for r in caplog.records if "lr: " in r.message
    ] == [
        "0.1",
        "0.05",
        "0.025",
    ]


@pytest.mark.unit
def test_reduce_on_plateau_is_stepped_with_the_monitored_value(tmp_path):
    seen = []

    class Recording(lr_scheduler.ReduceLROnPlateau):
        def step(self, metrics):
            seen.append(metrics)
            super().step(metrics)

    scores = iter([0.3, 0.6, 0.7])
    data, labels = _batch()
    _model(tmp_path).train_model(
        (data, labels),
        (data, labels),
        monitor=lambda y, p: next(scores),
        mode="max",
        scheduler=partial(Recording, mode="max"),
        **{**_HP, "epochs": 3},
    )
    assert seen == [0.3, 0.6, 0.7]


@pytest.mark.unit
def test_a_plateau_scheduler_with_the_other_mode_raises(tmp_path):
    # Left alone it would cut the rate every time the score improved.
    data, labels = _batch()
    with pytest.raises(ValueError, match="ReduceLROnPlateau scheduler has mode='min'"):
        _model(tmp_path).train_model(
            (data, labels),
            (data, labels),
            monitor=lambda y, p: 0.0,
            mode="max",
            scheduler=lr_scheduler.ReduceLROnPlateau,
            **_HP,
        )


@pytest.mark.unit
@pytest.mark.parametrize("multi_label", [False, True])
def test_the_monitor_gets_the_validation_labels_and_probabilities(
    tmp_path, multi_label
):
    # One epoch, so the restored best checkpoint holds the weights the monitor
    # scored, and predict_probs can reproduce what it was given.
    seen = []
    # More than two outputs: the monitor gets every column, unreduced.
    n_classes = 3 if multi_label else 4
    data, labels = _batch(n_classes=n_classes, multi_label=multi_label)
    model = _model(
        tmp_path,
        n_classes=n_classes,
        output_activation="sigmoid" if multi_label else "softmax",
    )
    model.train_model(
        (data, labels),
        (data, labels),
        monitor=lambda y, p: seen.append((y, p)) or 0.0,
        loss_func=nn.BCEWithLogitsLoss() if multi_label else None,
        **{**_HP, "epochs": 1},
    )
    ((y_true, y_score),) = seen
    np.testing.assert_array_equal(y_true, labels)
    np.testing.assert_allclose(y_score, predict_probs(model, data), atol=1e-6)


@pytest.mark.unit
def test_without_validation_data_a_monitor_falls_back_to_the_training_loss(
    tmp_path, caplog
):
    # Same flat-loss setup as the save_best test: stops at epoch 4 on the loss.
    data, labels = _batch()
    with caplog.at_level("INFO", logger="xai4tsc.models.base"):
        _model(tmp_path).train_model(
            (data, labels),
            epochs=12,
            patience=3,
            learn_rate=0.0,
            shuffle=False,
            monitor=lambda y, p: pytest.fail("the monitor has nothing to score"),
            mode="max",
        )
    assert "use the training loss instead" in caplog.text
    assert "monitor:" not in caplog.text
    assert "Early stopping at epoch 4 on training loss" in caplog.text


@pytest.mark.unit
def test_in_the_fallback_a_max_plateau_scheduler_raises(tmp_path):
    data, labels = _batch()
    with pytest.raises(ValueError, match="minimises the training loss"):
        _model(tmp_path).train_model(
            (data, labels),
            monitor=lambda y, p: 0.0,
            mode="max",
            scheduler=partial(lr_scheduler.ReduceLROnPlateau, mode="max"),
            **_HP,
        )


# ── the loss: default, object, and the two compatibility layers ───────────────


@pytest.mark.unit
def test_the_default_loss_trains_exactly_as_the_explicit_one(tmp_path):
    # `None` must be indistinguishable from what the whitelist used to build.
    data, labels = _batch()
    torch.manual_seed(0)
    default = _model(tmp_path / "a").train_model((data, labels), **_HP)
    torch.manual_seed(0)
    explicit = _model(tmp_path / "b").train_model(
        (data, labels), loss_func=nn.CrossEntropyLoss(), **_HP
    )
    for left, right in zip(
        default.state_dict().values(), explicit.state_dict().values(), strict=True
    ):
        assert torch.equal(left, right)


@pytest.mark.unit
def test_a_weighted_loss_is_accepted_and_changes_the_training(tmp_path):
    data, labels = _batch()
    weighted = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 5.0]))
    torch.manual_seed(0)
    a = _model(tmp_path / "a").train_model((data, labels), **_HP)
    torch.manual_seed(0)
    b = _model(tmp_path / "b").train_model((data, labels), loss_func=weighted, **_HP)
    assert any(
        not torch.equal(x, y)
        for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True)
    )


@pytest.mark.unit
def test_an_index_loss_against_per_output_targets_raises(tmp_path):
    # The one case a smoke call cannot catch: CrossEntropyLoss accepts a 2-D
    # float target, reads each row as soft class probabilities over a competitive
    # softmax, and optimises a different objective without complaint.
    data, labels = _batch(n_classes=3, multi_label=True)
    with pytest.raises(ValueError, match="bcewithlogits"):
        _model(tmp_path, n_classes=3).train_model((data, labels), **_HP)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("multi_label", "activation", "wanted"),
    [(True, "softmax", "'sigmoid'"), (False, "sigmoid", "'softmax'")],
)
def test_an_output_activation_that_does_not_fit_the_targets_raises(
    tmp_path, multi_label, activation, wanted
):
    # Training on logits would run fine; probabilities and Quantus scores would not.
    data, labels = _batch(n_classes=2, multi_label=multi_label)
    loss = nn.BCEWithLogitsLoss() if multi_label else nn.CrossEntropyLoss()
    model = _model(tmp_path, n_classes=2, output_activation=activation)
    with pytest.raises(ValueError, match=f"output_activation={wanted}"):
        model.train_model((data, labels), loss_func=loss, **_HP)


@pytest.mark.unit
def test_a_mismatched_loss_raises_before_the_first_epoch(tmp_path, caplog):
    # Layer 1: any other mismatch becomes a startup error naming both sides.
    data, labels = _batch()
    with (
        caplog.at_level("INFO", logger="xai4tsc.models.base"),
        pytest.raises(ValueError, match="cannot score this model's output"),
    ):
        _model(tmp_path).train_model(
            (data, labels), loss_func=nn.BCEWithLogitsLoss(), **_HP
        )
    assert "Epoch" not in caplog.text, "it must fail before any epoch runs"


@pytest.mark.unit
def test_a_weight_of_the_wrong_length_raises_before_the_first_epoch(tmp_path):
    data, labels = _batch()
    wrong = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0, 3.0]))  # 2 classes
    with pytest.raises(ValueError, match="cannot score this model's output"):
        _model(tmp_path).train_model((data, labels), loss_func=wrong, **_HP)


@pytest.mark.unit
def test_per_output_targets_train_with_bcewithlogits(tmp_path, caplog):
    # The combination B exists to enable, end to end: a 2-D target, a float cast
    # at the tensor boundary, and an accuracy that is reported per output.
    data, labels = _batch(n_classes=3, multi_label=True)
    with caplog.at_level("INFO", logger="xai4tsc.models.base"):
        model = _model(tmp_path, n_classes=3, output_activation="sigmoid")
        model.train_model((data, labels), loss_func=nn.BCEWithLogitsLoss(), **_HP)
    assert model.best_epoch is not None
    assert "bit_acc" in caplog.text, "a per-output accuracy must say so"
    assert "nan" not in caplog.text.lower()


# ── the accuracy counts ───────────────────────────────────────────────────────


@pytest.mark.unit
def test_accuracy_counts_are_argmax_for_index_targets():
    outputs = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]])
    targets = torch.tensor([0, 1, 1])
    correct, total = _batch_accuracy_counts(outputs, targets)
    assert (int(correct), total) == (2, 3)


@pytest.mark.unit
def test_accuracy_counts_are_per_output_for_two_dimensional_targets():
    # Before this, argmax was compared against the rows: it raised when the batch
    # size differed from the column count, and silently reported above 100% when
    # they matched (133% for a 3x3 batch).
    outputs = torch.tensor([[2.0, -2.0, 2.0], [-2.0, 2.0, -2.0]])
    targets = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    correct, total = _batch_accuracy_counts(outputs, targets)
    assert (int(correct), total) == (5, 6)
    assert 0 <= 100 * correct / total <= 100


@pytest.mark.unit
def test_a_square_batch_no_longer_reports_above_one_hundred_percent():
    outputs = torch.randn(3, 3)
    targets = torch.randint(0, 2, (3, 3)).float()
    correct, total = _batch_accuracy_counts(outputs, targets)
    assert 100 * correct / total <= 100


# ── batching and data placement ───────────────────────────────────────────────


@pytest.mark.unit
def test_batches_cover_every_sample_with_a_short_last_batch():
    data = torch.arange(10.0).reshape(10, 1, 1)
    targets = torch.arange(10)
    batches = list(_loader((data, targets), 4, torch.device("cpu")))
    assert [len(x) for x, _ in batches] == [4, 4, 2]
    assert torch.equal(torch.cat([y for _, y in batches]), targets)


@pytest.mark.unit
def test_iterating_the_loader_leaves_the_global_torch_stream_alone():
    # A DataLoader seeds each iteration from a generator; without its own, it
    # draws from the global stream and shifts every later dropout mask.
    loader = _loader((torch.zeros(10, 1, 1),), 4, torch.device("cpu"))
    torch.manual_seed(0)
    expected = torch.rand(1)
    torch.manual_seed(0)
    for _ in range(2):
        list(loader)
    assert torch.equal(torch.rand(1), expected)


@pytest.mark.unit
def test_batched_predict_probs_matches_one_pass(tmp_path):
    data = np.random.default_rng(0).standard_normal((10, 1, 32)).astype("float32")
    model = _model(tmp_path).eval()
    np.testing.assert_allclose(
        predict_probs(model, data, batch_size=4), predict_probs(model, data), rtol=1e-6
    )


@pytest.mark.unit
def test_batched_predict_probs_takes_reversed_views_and_empty_data(tmp_path):
    data = np.random.default_rng(0).standard_normal((10, 1, 32)).astype("float32")
    model = _model(tmp_path).eval()
    np.testing.assert_allclose(
        predict_probs(model, data[:, :, ::-1], batch_size=4),
        predict_probs(model, data[:, :, ::-1].copy()),
        rtol=1e-6,
    )
    assert predict_probs(model, data[:0], batch_size=4).shape == (0, 2)


@pytest.mark.unit
def test_validation_loss_is_the_mean_per_sample_over_a_short_last_batch(tmp_path):
    # Batches of 4, 4 and 2: an unweighted mean of batch means would count the
    # last two samples twice as much as the others.
    rng = np.random.default_rng(0)
    data = torch.from_numpy(rng.standard_normal((10, 1, 32)).astype("float32"))
    targets = torch.tensor([0, 1] * 5)
    model = _model(tmp_path)
    loss_func = nn.CrossEntropyLoss()
    cpu = torch.device("cpu")
    got, _, _ = model._validation_loss(_loader((data, targets), 4, cpu), loss_func, cpu)
    with torch.no_grad():
        expected = loss_func(model(data), targets).item()
    assert got == pytest.approx(expected, rel=1e-6)


def _trained_state(tmp_path, device, data_on_device):
    data, labels = _batch()
    torch.manual_seed(0)
    model = FCN(**_TINY_FCN).configure(device=device, save_path=tmp_path / str(device))
    model.train_model(
        (data, labels),
        val=(data, labels),
        data_on_device=data_on_device,
        # 16 samples in batches of 3: the last batch is short.
        **{**_HP, "batch_size": 3},
    )
    return {k: v.cpu() for k, v in model.state_dict().items()}


@pytest.mark.unit
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs a CUDA device"
            ),
        ),
    ],
)
def test_data_on_device_does_not_change_the_trained_weights(tmp_path, device):
    on = _trained_state(tmp_path / "on", device, True)
    off = _trained_state(tmp_path / "off", device, False)
    # On a GPU the kernel a library picks can depend on where a batch's buffer
    # lies in memory, which changes float32 rounding; on the CPU they are equal.
    tolerance = {} if device == "cpu" else {"rtol": 1e-3, "atol": 1e-4}
    for key in on:
        torch.testing.assert_close(on[key], off[key], **tolerance)


@pytest.mark.unit
def test_auto_keeps_data_on_the_cpu_when_it_does_not_fit(tmp_path, monkeypatch, caplog):
    data = torch.zeros(10, 1, 100)  # 4000 bytes
    targets = torch.zeros(10, dtype=torch.int64)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 10**9))
    with caplog.at_level("INFO", logger="xai4tsc.models.base"):
        train, val = _model(tmp_path)._place_data(
            (data, targets), None, torch.device("cuda"), "auto", 1.0
        )
    assert train[0] is data and val is None
    assert "kept on the CPU" in caplog.text


@pytest.mark.unit
def test_auto_honours_the_device_memory_fraction(tmp_path, monkeypatch):
    # 4080 bytes of data and 6000 bytes free: it would fit whole, not in half.
    data = torch.zeros(10, 1, 100)
    targets = torch.zeros(10, dtype=torch.int64)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (6000, 10**9))
    train, _ = _model(tmp_path)._place_data(
        (data, targets), None, torch.device("cuda"), "auto", 0.5
    )
    assert train[0] is data


@pytest.mark.unit
@pytest.mark.parametrize("fraction", [0.0, 1.5])
def test_device_memory_fraction_outside_zero_one_raises(tmp_path, fraction):
    with pytest.raises(ValueError, match="device_memory_fraction"):
        _model(tmp_path)._place_data(
            (torch.zeros(2, 1, 4), torch.zeros(2)),
            None,
            torch.device("cpu"),
            "auto",
            fraction,
        )


@pytest.mark.unit
def test_auto_on_mps_measures_against_the_recommended_memory(tmp_path, monkeypatch):
    # 4080 bytes of data; Metal recommends 10000 bytes, of which 4000 are in use.
    data = torch.zeros(10, 1, 100)
    targets = torch.zeros(10, dtype=torch.int64)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 10000)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 4000)
    train, _ = _model(tmp_path)._place_data(
        (data, targets), None, torch.device("mps"), "auto", 0.5
    )
    assert train[0] is data, "4080 bytes do not fit in half of 6000"


@pytest.mark.unit
def test_auto_keeps_data_on_the_cpu_on_a_cpu_device(tmp_path):
    data = torch.zeros(4, 1, 8)
    train, _ = _model(tmp_path)._place_data(
        (data, torch.zeros(4)), None, torch.device("cpu"), "auto", 1.0
    )
    assert train[0] is data


# ── the optimizer: class, factory, instance ───────────────────────────────────


@pytest.mark.unit
def test_the_default_optimizer_trains_exactly_as_adam(tmp_path):
    data, labels = _batch()
    torch.manual_seed(0)
    default = _model(tmp_path / "a").train_model((data, labels), **_HP)
    torch.manual_seed(0)
    explicit = _model(tmp_path / "b").train_model(
        (data, labels), optimizer=optim.Adam, **_HP
    )
    for left, right in zip(
        default.state_dict().values(), explicit.state_dict().values(), strict=True
    ):
        assert torch.equal(left, right)


@pytest.mark.unit
def test_an_optimizer_class_is_constructed_with_the_learn_rate(tmp_path):
    data, labels = _batch()
    model = _model(tmp_path)
    model.train_model((data, labels), optimizer=optim.SGD, learn_rate=0.05, **_HP)
    # Nothing in the repo exercised a non-Adam optimizer before this.
    assert model.best_epoch is not None


@pytest.mark.unit
def test_a_factory_carries_its_constructor_arguments(tmp_path):
    from functools import partial

    data, labels = _batch()
    model = _model(tmp_path)
    model.train_model((data, labels), optimizer=partial(optim.SGD, momentum=0.9), **_HP)
    assert model.best_epoch is not None


@pytest.mark.unit
def test_an_optimizer_instance_is_used_and_reports_that_learn_rate_is_ignored(
    tmp_path, caplog
):
    data, labels = _batch()
    model = _model(tmp_path)
    instance = optim.SGD(model.parameters(), lr=0.123)
    with caplog.at_level("WARNING", logger="xai4tsc.models.base"):
        model.train_model((data, labels), optimizer=instance, learn_rate=0.001, **_HP)
    assert "does not apply" in caplog.text
    assert "0.123" in caplog.text, "the lr actually in force must be recorded"


# ── a DataLoader in place of (data, labels) ──────────────────────────────────


def _as_loader(data, labels, batch_size=8):
    tensors = (torch.from_numpy(data), _target_tensor(labels))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size)


@pytest.mark.unit
def test_a_loader_trains_and_evaluates_like_the_tuple(tmp_path):
    data, labels = _batch()
    results = []
    for name, batches, order in [
        ("tuple", (data, labels), {"shuffle": False}),
        ("loader", _as_loader(data, labels), {}),
    ]:
        torch.manual_seed(0)
        model = _model(tmp_path / name)
        model.train_model(batches, val=batches, **_HP, **order)
        results.append((model.state_dict(), model.evaluate_model(batches)))
    (weights_a, summary_a), (weights_b, summary_b) = results
    for key in weights_a:
        assert torch.equal(weights_a[key], weights_b[key]), key
    assert summary_a == pytest.approx(summary_b, nan_ok=True)


@pytest.mark.unit
def test_an_array_option_set_with_a_loader_warns(tmp_path):
    data, labels = _batch()
    loader = _as_loader(data, labels)
    with pytest.warns(UserWarning, match="batch_size only applies"):
        _model(tmp_path / "a").train_model(loader, **{**_HP, "batch_size": 4})
    with pytest.warns(UserWarning, match="batch_size only applies"):
        _model(tmp_path / "b").evaluate_model(loader, batch_size=4)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*only appl")
        # Left at their defaults, or with a tuple to shape, they say nothing.
        _model(tmp_path / "c").train_model(loader)
        _model(tmp_path / "d").train_model(loader, val=(data, labels), batch_size=4)


@pytest.mark.unit
def test_bare_arrays_are_refused(tmp_path):
    data, labels = _batch()
    with pytest.raises(TypeError, match=r"DataLoader or a \(data, labels\) tuple"):
        _model(tmp_path).train_model(data, labels)


@pytest.mark.unit
def test_a_float64_loader_trains(tmp_path):
    # numpy makes float64 by default, so this is the loader a user builds first.
    data, labels = _batch()
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(data.astype(np.float64)), _target_tensor(labels)
        ),
        batch_size=8,
    )
    _model(tmp_path).train_model(loader, val=loader, **_HP)


@pytest.mark.unit
def test_a_mismatched_validation_tuple_fails_before_training(tmp_path, caplog):
    data, labels = _batch()
    with (
        caplog.at_level("INFO", logger="xai4tsc.models.base"),
        pytest.raises(AssertionError, match="Size mismatch"),
    ):
        _model(tmp_path).train_model((data, labels), val=(data, labels[:5]), **_HP)
    assert "Epoch" not in caplog.text


# ── shuffling ────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_shuffled_batches_draw_a_new_order_each_epoch():
    loader = _loader(
        (torch.arange(16),), 4, torch.device("cpu"), np.random.default_rng(0)
    )

    first, second = ([b[0].tolist() for b in loader] for _ in range(2))

    assert first != second
    assert sorted(i for b in first for i in b) == list(range(16)), "each once"
    assert [len(b) for b in first] == [4, 4, 4, 4]


@pytest.mark.unit
def test_the_same_prng_trains_the_same_weights_without_the_global_stream(tmp_path):
    data, labels = _batch()
    weights = []
    for name, seed in [("a", 1), ("b", 1), ("c", 2)]:
        torch.manual_seed(0)
        model = _model(tmp_path / name)
        state = torch.get_rng_state()
        model.train_model(
            (data, labels),
            **{**_HP, "batch_size": 4},
            prng=np.random.default_rng(seed),
        )
        assert torch.equal(torch.get_rng_state(), state), "global stream drawn"
        weights.append(model.state_dict())
    same, other = weights[1], weights[2]
    assert all(torch.equal(weights[0][k], same[k]) for k in same)
    assert not all(torch.equal(weights[0][k], other[k]) for k in other)


@pytest.mark.unit
def test_shuffle_set_with_a_loader_warns(tmp_path):
    data, labels = _batch()
    with pytest.warns(UserWarning, match="shuffle only applies"):
        _model(tmp_path).train_model(_as_loader(data, labels), **_HP, shuffle=False)
