"""
TSC model base class, built-in models, and the ``MODELS`` catalog.

Submodules:

- :mod:`~xai4tsc.models.models` — built-in architectures (FCN, LeNet,
  ResNet, LSTM, XLSTM, PatchTST), the ``MODELS`` catalog, and the
  :func:`load_model` checkpoint loader.
- :mod:`~xai4tsc.models.base` — the :class:`ModelBase` ABC (training,
  prediction, evaluation, checkpoint save/load) and
  :func:`~xai4tsc.models.base.predict_probs`, which runs inference on any
  ``nn.Module``.

Subclass :class:`~xai4tsc.models.base.ModelBase` to add a custom model;
construct a model directly and use :func:`~xai4tsc.models.models.load_model`
to reload one from a checkpoint.
"""

from .base import ModelBase, predict_probs
from .models import (
    FCN,
    LSTM,
    MODELS,
    XLSTM,
    LeNet,
    PatchTST,
    ResNet,
    infer_init_params,
    load_model,
)

__all__ = [
    "FCN",
    "LSTM",
    "MODELS",
    "XLSTM",
    "LeNet",
    "ModelBase",
    "PatchTST",
    "ResNet",
    "infer_init_params",
    "load_model",
    "predict_probs",
]
