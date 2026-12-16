"""Pick the best epoch by a validation score instead of the validation loss."""

from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

import xai4tsc
from xai4tsc.models.base import predict_probs

# A monitor is called as monitor(y_true, y_score) once per epoch:
#   y_true  - the validation labels as passed to train_model: class indices (n,)
#             or multi-hot rows (n, n_outputs);
#   y_score - the validation probabilities (n, n_outputs), from the same pass
#             that computes the validation loss, always with one column per
#             model output.
# A scikit-learn score metric fits once it is adapted to that shape.

# Multi-label: multi-hot rows and one column per label, as scikit-learn takes them.
multilabel_auroc = partial(roc_auc_score, average="macro")

# Multiclass: one-vs-rest has to be asked for.
multiclass_auroc = partial(roc_auc_score, multi_class="ovr", average="macro")


# Binary: two columns, but scikit-learn wants the positive class only.
def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Return the AUROC of the positive class."""
    return roc_auc_score(y_true, y_score[:, 1])


# Label metrics such as F1 and accuracy take predicted labels, not probabilities.
def macro_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Return the macro F1 of the argmax, or of a 0.5 threshold for multi-hot."""
    y_pred = (y_score >= 0.5).astype(int) if y_true.ndim == 2 else y_score.argmax(1)
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


# The forms above fail or return NaN when a class is missing from the validation
# split, and a NaN never counts as an improvement. This one, which the runner's
# `monitor: auroc` uses, scores only the columns that have both classes.
def macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Return the macro one-vs-rest AUROC over the classes present."""
    if y_true.ndim == 1:
        y_true = y_true[:, None] == np.arange(y_score.shape[1])
    keep = [j for j in range(y_true.shape[1]) if np.unique(y_true[:, j]).size == 2]
    if not keep:
        return float("nan")
    return roc_auc_score(y_true[:, keep], y_score[:, keep], average="macro")


CLASSES = ["7Hz", "19Hz", "37Hz"]
"""One output per discriminative frequency of the synthetic dataset."""


def _subset(seed: int, n_samples: int) -> list[tuple]:
    """
    Generate the synthetic multi-label dataset and split a subset of it.

    Parameters
    ----------
    seed : int
        Seed of the generator and of its own train / test / val partition.
    n_samples : int
        How many of the generated samples to keep, drawn at random before the
        partition. ``max_samples`` is how any dataset class takes a subset.

    Returns
    -------
    list of tuple
        ``[train, test, val]``, each ``(data, multi-hot labels, metadata)``.
    """
    dataset = xai4tsc.SynthMultilabelFreqDataset(seed=seed, max_samples=n_samples)
    splits, _ = dataset.split(
        encoder=xai4tsc.data.MultiHotLabelEncoder(classes=CLASSES), random_state=seed
    )
    return splits


def _model(out_dir: Path) -> xai4tsc.ModelBase:
    """
    Return a narrow FCN with one independent sigmoid output per label.

    Parameters
    ----------
    out_dir : Path
        Where its checkpoints and plots go.

    Returns
    -------
    ModelBase
        The configured, untrained model.
    """
    # Narrower than the default (128, 256, 128 filters), so the example runs in
    # seconds on a CPU.
    model = xai4tsc.FCN(
        in_channels=1,
        num_classes=len(CLASSES),
        filters=[16, 32, 16],
        output_activation="sigmoid",
    )
    return model.configure(device="cpu", save_path=out_dir)


def main(out_dir: str) -> dict:
    """
    Train one model on a validation score and one on a held-out score.

    Parameters
    ----------
    out_dir : str
        Directory to save the checkpoints, plots and log to.

    Returns
    -------
    dict
        The best epoch of each run, under ``"validation"`` and ``"held_out"``.
    """
    xai4tsc.enable_logging(Path(out_dir) / "xai4tsc.log")
    torch.manual_seed(0)  # the weight initialisation

    # 600 of the 4000 generated samples, which the dataset partitions 420/90/90.
    (x_train, y_train, _), _, (x_val, y_val, _) = _subset(seed=42, n_samples=600)
    train, val = (x_train, y_train), (x_val, y_val)
    # Per-output targets need a per-output loss.
    loss = nn.BCEWithLogitsLoss()

    # 1. Choose the epoch by macro AUROC on the validation split. A score is
    #    better when higher, so mode="max". A plateau scheduler steps on the same
    #    value and so must use the same mode.
    model = _model(Path(out_dir) / "validation")
    model.train_model(
        train,
        val,
        epochs=15,
        batch_size=32,
        patience=5,
        loss_func=loss,
        monitor=macro_auroc,
        mode="max",
        scheduler=partial(ReduceLROnPlateau, mode="max", factor=0.5, patience=2),
    )

    # 2. Score data the validation split does not hold: the monitor ignores its
    #    arguments and closes over the model being trained. Here that is a second
    #    dataset from the same generator with another seed; never the test split,
    #    which would then no longer measure an unseen model. Validation data is
    #    still needed, since without it training falls back to the training loss.
    _, (x_held_out, y_held_out, _), _ = _subset(seed=7, n_samples=400)
    held_out_model = _model(Path(out_dir) / "held_out")

    def held_out_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
        """Return the macro F1 of the model being trained on the held-out set."""
        return macro_f1(y_held_out, predict_probs(held_out_model, x_held_out))

    held_out_model.train_model(
        train,
        val,
        epochs=15,
        batch_size=32,
        patience=5,
        loss_func=loss,
        monitor=held_out_f1,
        mode="max",
    )
    return {"validation": model.best_epoch, "held_out": held_out_model.best_epoch}


if __name__ == "__main__":
    print(main("experiments/results/custom_monitors"))
