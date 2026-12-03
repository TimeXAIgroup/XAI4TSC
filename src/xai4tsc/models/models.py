"""Built-in models, the ``MODELS`` catalog, ``load_model``, ``infer_init_params``."""

import json
import logging
import math
import re
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 — PyTorch ecosystem convention
from torch import nn

from ..models.base import ModelBase, OutputActivation
from ..utils.utils import _accepts_named, _check_option

logger = logging.getLogger(__name__)


def _epoch_from_filename(checkpoint_path: Path) -> int | None:
    """Return the epoch encoded in a ``<Model>_epoch_<N>.pt`` name, else ``None``."""
    match = re.search(r"_epoch_(\d+)$", checkpoint_path.stem)
    return int(match.group(1)) if match else None


def load_model(
    checkpoint: str | Path,
    model: type[ModelBase] | ModelBase,
    *,
    device: str | torch.device = "cpu",
    save_path: str | Path | None = None,
) -> ModelBase:
    """
    Reload a model from a ``<Model>_epoch_<N>.pt`` checkpoint.

    The checkpoint is the bare state dict training writes, with the
    ``<stem>_config.json`` file beside it that records the constructor arguments.
    Pass the class to rebuild the architecture from that file, or an instance
    to load the weights into it.  To build a new, untrained model, call the
    constructor and :meth:`~xai4tsc.models.base.ModelBase.configure` instead.

    Parameters
    ----------
    checkpoint : str or Path
        The ``.pt`` checkpoint.
    model : type[ModelBase] or ModelBase
        A class, built from the config file's ``init_params``, or an instance
        that receives the weights.  The config file needs to exist only for a
        class.
    device : str or torch.device, optional
        Device on which to load the model, by default ``"cpu"``.
    save_path : str or Path, optional
        Directory used for saving checkpoints during training.

    Returns
    -------
    ModelBase
        The model with its weights loaded, ``device`` and ``save_path`` set, and
        :attr:`~xai4tsc.models.base.ModelBase.best_epoch` read from the config
        file or the file name.

    Raises
    ------
    FileNotFoundError
        If *checkpoint* does not exist.
    ValueError
        If *checkpoint* is not a ``.pt`` file, is a wrapped ``model_dict.pt``
        from an earlier version, has only a directory-level ``config.json``
        beside it, was written by another class than *model*, or has no config
        file while *model* is a class.
    pickle.UnpicklingError
        If the checkpoint holds anything but tensors and plain containers.
        Weights are loaded with ``weights_only=True``, so a checkpoint cannot run
        code on load.
    """
    path = Path(checkpoint).absolute()
    if path.suffix != ".pt":
        raise ValueError(
            f"Unsupported checkpoint format '{path.suffix}' for '{path}': only .pt "
            "checkpoints can be loaded."
        )
    if not path.is_file():
        siblings = (
            sorted(f.name for f in path.parent.glob("*.pt"))
            if path.parent.is_dir()
            else []
        )
        hint = (
            f" Checkpoints present in {path.parent}: {siblings}."
            if siblings
            else f" No '.pt' files found in {path.parent}."
        )
        raise FileNotFoundError(f"Model checkpoint '{path}' does not exist.{hint}")

    cfg_path = ModelBase.config_path_for(path)
    cfg = {}
    if cfg_path.is_file():
        with open(cfg_path) as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise ValueError(f"{cfg_path} does not hold a JSON object.")
    elif path.with_name("config.json").is_file():
        raise ValueError(
            f"'{path.parent / 'config.json'}' is the directory-level config of an "
            f"earlier version, which is no longer read. Rename it to "
            f"'{cfg_path.name}' if it describes '{path.name}'."
        )

    model_class = model if isinstance(model, type) else type(model)
    # Sidecars written before the class was recorded skip this check;
    # load_state_dict still rejects weights of another architecture.
    recorded = cfg.get("class")
    if recorded is not None and recorded != model_class.__qualname__:
        raise ValueError(
            f"'{path.name}' was written by {recorded}, not {model_class.__qualname__}."
        )

    state_dict = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        raise ValueError(
            f"'{path.name}' is a wrapped checkpoint (a dict with 'model_state_dict') "
            "from an earlier version, which is no longer read. Load it with "
            "torch.load and pass state_dict['model_state_dict'] to "
            "model.load_state_dict()."
        )

    if isinstance(model, type):
        if not cfg_path.is_file():
            raise ValueError(
                f"Cannot rebuild {model.__qualname__} for '{path.name}': there is no "
                f"{cfg_path.name} recording its init_params. Pass an instance "
                "built with the right arguments instead."
            )
        model = model(**(cfg.get("init_params") or {}))
    model.load_state_dict(state_dict)
    model.configure(device=device, save_path=save_path)

    epoch = cfg.get("epoch")
    if epoch is None:
        epoch = _epoch_from_filename(path)
    if epoch is None:
        logger.warning(
            "Cannot tell how many epochs '%s' was trained for (no 'epoch' in a %s "
            "and the name is not '<Model>_epoch_<N>.pt'). Epoch numbering restarts "
            "at 1 and will not reflect total training.",
            path.name,
            cfg_path.name,
        )
    model.best_epoch = epoch
    model._loaded_from = path
    logger.info(
        "Loaded %s from checkpoint %s (%s)",
        model.name,
        path,
        f"trained {epoch} epoch(s)"
        if epoch is not None
        else "training history unknown",
    )
    return model


def infer_init_params(
    data: np.ndarray,
    labels: np.ndarray,
    encoder: object | None = None,
    *,
    model_class: type | None = None,
    **given: object,
) -> dict:
    """
    Fill in the constructor arguments a dataset determines.

    ``num_classes``, ``in_channels`` and ``output_activation`` follow from the
    data, so a model can be built without restating them; so does ``seq_len``
    for a *model_class* that takes it, such as :class:`PatchTST`.  A value in
    *given* wins; ``None`` counts as not given.  Each inferred value is logged.

    Parameters
    ----------
    data : np.ndarray
        Training data, shape ``(B, C, T)``.
    labels : np.ndarray
        Encoded training labels: 1-D class indices, or a 2-D array with one
        column per model output.
    encoder : object, optional
        The fitted label encoder.  Its ``classes_`` give ``num_classes``, which
        then counts classes absent from *labels* too.  Without one,
        ``num_classes`` is the column count of 2-D labels, or the largest
        class index plus one for 1-D labels.
    model_class : type, optional
        The model to build. ``seq_len`` (the series length ``T``) is filled in
        only when its constructor names it, so the result still splats into a
        model that does not take it.
    **given : object
        Constructor arguments already chosen; passed through unchanged.

    Returns
    -------
    dict
        *given* with the missing values filled in.
    """
    labels = np.asarray(labels)
    inferred = {}
    if given.get("num_classes") is None:
        if hasattr(encoder, "classes_"):
            inferred["num_classes"] = len(encoder.classes_)
        elif labels.ndim > 1:
            inferred["num_classes"] = int(labels.shape[1])
        else:
            inferred["num_classes"] = int(labels.max()) + 1
    if given.get("in_channels") is None:
        inferred["in_channels"] = int(data.shape[1])
    # The class's own signature is (*args, **kwargs) through ModelBase.__new__.
    init = getattr(model_class, "__init__", None) if model_class else None
    if given.get("seq_len") is None and _accepts_named(init, "seq_len"):
        inferred["seq_len"] = int(data.shape[-1])
    # A 2-D target is one column per output: the outputs do not compete, so a
    # softmax over them would be wrong everywhere predict_probs is read.
    if given.get("output_activation") is None:
        inferred["output_activation"] = "sigmoid" if labels.ndim > 1 else "softmax"
    for key, value in inferred.items():
        logger.info("Inferred %s=%r from the data.", key, value)
    return {**given, **inferred}


class FCN(ModelBase):
    """
    Fully Convolutional Network for time series classification.

    A dataset-agnostic 3-block FCN (Wang et al., 2017) that works on any UCR/UEA
    dataset regardless of sequence length or number of channels, because the final
    global average pooling collapses the time axis.

    Architecture: three ``[Conv1d → BatchNorm → ReLU]`` blocks followed by
    global average pooling and a linear classifier.

    Input shape:  ``(B, in_channels, T)``
    Output shape: ``(B, num_classes)`` (logits)

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for univariate, >1 for multivariate).
    num_classes : int
        Number of output classes.
    filters : tuple[int, int, int]
        Number of conv filters in each of the three blocks.
        Defaults to ``(128, 256, 128)`` as in the original paper.
    kernel_sizes : tuple[int, int, int]
        Kernel sizes for the three blocks. Defaults to ``(8, 5, 3)``.
    output_activation : str
        ``"softmax"`` (default) or ``"sigmoid"``: what
        :func:`~xai4tsc.models.base.predict_probs` applies to this model's
        logits. ``"sigmoid"`` is for independent per-label outputs trained with
        :class:`~torch.nn.BCEWithLogitsLoss`. It is a constructor argument so it
        rides into the checkpoint's ``init_params`` and survives a reload.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        filters: tuple[int, int, int] = (128, 256, 128),
        kernel_sizes: tuple[int, int, int] = (8, 5, 3),
        output_activation: OutputActivation = "softmax",
    ) -> None:
        super().__init__(output_activation=output_activation)
        channels = [in_channels, *filters]
        blocks = []
        for i in range(3):
            k = kernel_sizes[i]
            blocks += [
                nn.Conv1d(
                    channels[i],
                    channels[i + 1],
                    kernel_size=k,
                    padding=k // 2,
                    bias=False,
                ),
                nn.BatchNorm1d(channels[i + 1]),
                nn.ReLU(inplace=True),
            ]
        self.features = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(filters[-1], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for input of shape ``(B, C, T)``."""
        x = self.features(x)
        x = self.gap(x).squeeze(-1)
        return self.classifier(x)


class LeNet(ModelBase):
    """
    Shallow LeNet-inspired 1D CNN for time series classification.

    Reproduces the shallow model of Wagner et al. (2024) for ECG
    classification: three ``Conv1d`` layers (kernel size 5, stride 2, output
    channels 32 → 64 → 128), each interleaved with ``BatchNorm`` → ``ReLU`` →
    pooling (the first two pools ``MaxPool``, the last ``AvgPool``), followed by
    two fully-connected layers interleaved with ``ReLU``.

    Reference
    ---------
    Wagner et al., *Explaining deep learning for ECG analysis: Building blocks
    for auditing and knowledge discovery*, Computers in Biology and Medicine,
    2024. (LeNet architecture: LeCun et al., 1998.)

    Notes
    -----
    To stay dataset-agnostic (xai4tsc runs on any UCR/UEA length), the final
    ``AvgPool`` is a global :class:`~torch.nn.AdaptiveAvgPool1d` so the
    fully-connected head sees a fixed-size input regardless of ``T``; the
    original fixed-length PTB-XL setup (1000 timesteps) used a plain ``AvgPool``.
    Convolutions use ``padding = kernel_size // 2``.

    Input shape:  ``(B, in_channels, T)``
    Output shape: ``(B, num_classes)`` (logits)

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for univariate, >1 for multivariate).
    num_classes : int
        Number of output classes.
    head_hidden : int
        Width of the hidden fully-connected layer. Defaults to 128.
    output_activation : str
        ``"softmax"`` (default) or ``"sigmoid"``: what
        :func:`~xai4tsc.models.base.predict_probs` applies to this model's
        logits. ``"sigmoid"`` is for independent per-label outputs trained with
        :class:`~torch.nn.BCEWithLogitsLoss`. It is a constructor argument so it
        rides into the checkpoint's ``init_params`` and survives a reload.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 2,
        head_hidden: int = 128,
        output_activation: OutputActivation = "softmax",
    ) -> None:
        super().__init__(output_activation=output_activation)
        channels = [in_channels, 32, 64, 128]
        pools = [nn.MaxPool1d(2), nn.MaxPool1d(2), nn.AdaptiveAvgPool1d(1)]
        blocks = []
        for i in range(3):
            blocks += [
                nn.Conv1d(
                    channels[i],
                    channels[i + 1],
                    kernel_size=5,
                    stride=2,
                    padding=2,
                ),
                nn.BatchNorm1d(channels[i + 1]),
                nn.ReLU(inplace=True),
                pools[i],
            ]
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1], head_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for input of shape ``(B, C, T)``."""
        x = self.features(x)
        return self.classifier(x)


class _ResidualBlock(nn.Module):
    """
    One Wang et al. (2017) residual block: three Conv-BN-ReLU layers + shortcut.

    Each convolution uses ``padding="same"`` so the time axis is preserved and
    the residual shortcut can be added without resampling. The final ReLU is
    applied *after* the shortcut is summed in. The shortcut is a ``1x1`` conv +
    BatchNorm when the channel count changes, and a plain BatchNorm otherwise
    (matching the original architecture).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple[int, int, int] = (8, 5, 3),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        ch = in_channels
        for k in kernel_sizes:
            layers += [
                nn.Conv1d(ch, out_channels, kernel_size=k, padding="same", bias=False),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
            ]
            ch = out_channels
        # Drop the trailing ReLU — it is applied after the residual sum.
        self.conv_block = nn.Sequential(*layers[:-1])

        if in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for input of shape ``(B, C, T)``."""
        return self.act(self.conv_block(x) + self.shortcut(x))


class ResNet(ModelBase):
    """
    Residual Network for time series classification (Wang et al., 2017).

    The strong TSC baseline from *Time Series Classification from Scratch with
    Deep Neural Networks* — three residual blocks (channel widths
    ``[F, 2F, 2F]`` for feature-map width ``F``), each with three
    ``[Conv1d → BatchNorm → ReLU]`` layers (kernel sizes ``8, 5, 3``) and a
    residual shortcut, followed by global average pooling and a linear
    classifier. It is the residual sibling of :class:`FCN` from the same paper.

    Dataset-agnostic: ``padding="same"`` keeps the time axis intact through the
    blocks and the global average pool collapses it, so the model runs on any
    UCR/UEA length ``T`` and channel count.

    Reference
    ---------
    Z. Wang, W. Yan, and T. Oates, *Time Series Classification from Scratch with
    Deep Neural Networks: A Strong Baseline*, IJCNN, 2017.

    Input shape:  ``(B, in_channels, T)``
    Output shape: ``(B, num_classes)`` (logits)

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for univariate, >1 for multivariate).
    num_classes : int
        Number of output classes.
    n_feature_maps : int
        Base number of convolution filters ``F``; blocks use ``F, 2F, 2F``.
        Defaults to 64, as in the original paper.
    kernel_sizes : tuple[int, int, int]
        Kernel sizes of the three convolutions inside each residual block.
        Defaults to ``(8, 5, 3)``.
    output_activation : str
        ``"softmax"`` (default) or ``"sigmoid"``: what
        :func:`~xai4tsc.models.base.predict_probs` applies to this model's
        logits. ``"sigmoid"`` is for independent per-label outputs trained with
        :class:`~torch.nn.BCEWithLogitsLoss`. It is a constructor argument so it
        rides into the checkpoint's ``init_params`` and survives a reload.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        n_feature_maps: int = 64,
        kernel_sizes: tuple[int, int, int] = (8, 5, 3),
        output_activation: OutputActivation = "softmax",
    ) -> None:
        super().__init__(output_activation=output_activation)
        self.blocks = nn.Sequential(
            _ResidualBlock(in_channels, n_feature_maps, kernel_sizes),
            _ResidualBlock(n_feature_maps, n_feature_maps * 2, kernel_sizes),
            _ResidualBlock(n_feature_maps * 2, n_feature_maps * 2, kernel_sizes),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(n_feature_maps * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for input of shape ``(B, C, T)``."""
        x = self.blocks(x)
        x = self.gap(x).squeeze(-1)
        return self.classifier(x)


class LSTM(ModelBase):
    """
    Recurrent LSTM (bidirectional by default) for time series classification.

    A stack of LSTM layers reads the series along the time axis; the per-timestep
    outputs are mean-pooled over time and passed to a linear classification head.
    Channels are the LSTM input features, so the model handles univariate and
    multivariate series alike.

    This is the dependable recurrent baseline. The state-of-the-art recurrent
    upgrade is :class:`XLSTM` in this module.

    Notes
    -----
    Mean-pooling over time (rather than taking the last hidden state) keeps the
    model agnostic to series length ``T`` and gives smoother gradients for
    attribution.

    ``dropout`` only takes effect between stacked layers and is therefore ignored
    when ``num_layers == 1`` (PyTorch ``nn.LSTM`` semantics).

    **On xLSTM and the dependency tradeoff.** :class:`XLSTM` is the modern,
    state-of-the-art successor to this model (Beck et al., 2024). The official
    NX-AI ``xlstm`` package ships the full sLSTM + mLSTM stack, but its fast path
    relies on **Triton/CUDA kernels** (plus extra dependencies such as ``einops``,
    ``dacite`` and a ``ninja`` build toolchain). That would break the CPU-only
    ``ubuntu-latest`` CI and the M-series/MPS dev loop, and a compiled kernel is
    hostile to Captum's gradient attribution. xai4tsc therefore does **not** depend
    on it: :class:`XLSTM` clean-room reimplements only the *parallelizable* mLSTM
    block in pure PyTorch (no kernel) and intentionally omits the strictly
    recurrent sLSTM block — the part whose value is the fast kernel we are avoiding.

    Captum note: cuDNN's RNN backward does not support the double-backward some
    Captum methods need, but only on **CUDA + cuDNN**. CPU CI and MPS are
    unaffected; on a CUDA GPU, run attribution with ``cudnn`` disabled.

    Input shape:  ``(B, in_channels, T)``
    Output shape: ``(B, num_classes)`` (logits)

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for univariate, >1 for multivariate).
    num_classes : int
        Number of output classes.
    hidden_size : int
        Number of features in each LSTM hidden state. Defaults to 128.
    num_layers : int
        Number of stacked LSTM layers. Defaults to 2.
    bidirectional : bool
        If ``True`` (default), use a bidirectional LSTM; the head input width is
        then ``2 * hidden_size``.
    dropout : float
        Dropout applied between stacked LSTM layers (ignored when
        ``num_layers == 1``). Defaults to 0.0.
    output_activation : str
        ``"softmax"`` (default) or ``"sigmoid"``: what
        :func:`~xai4tsc.models.base.predict_probs` applies to this model's
        logits. ``"sigmoid"`` is for independent per-label outputs trained with
        :class:`~torch.nn.BCEWithLogitsLoss`. It is a constructor argument so it
        rides into the checkpoint's ``init_params`` and survives a reload.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.0,
        output_activation: OutputActivation = "softmax",
    ) -> None:
        super().__init__(output_activation=output_activation)
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        head_in = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Linear(head_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for input of shape ``(B, C, T)``."""
        # (B, C, T) -> (B, T, C); C is the per-timestep LSTM input feature dim.
        out, _ = self.lstm(x.transpose(1, 2))  # (B, T, H * num_directions)
        feat = out.mean(dim=1)  # length-agnostic temporal pooling
        return self.classifier(feat)


PatchTSTPadding = Literal["crop", "end"]
"""How PatchTST fits patches to a series they do not tile."""

PatchTSTPositionalEncoding = Literal["learned", "sincos"]
"""PatchTST's positional encoding."""

PatchTSTPooling = Literal["last", "mean"]
"""How PatchTST pools the patch tokens of a channel for the head."""

_PATCHTST_SOURCE = "yuqinie98/PatchTST@204c21e"


class _ResidualAttention(nn.Module):
    """
    Multi-head self-attention that adds the previous layer's scores.

    A port of the official ``_MultiheadAttention`` with ``res_attention=True``
    (``PatchTST_supervised/layers/PatchTST_backbone.py:285-375``): the pre-softmax
    scores of the previous layer are added to this layer's, as in RealFormer.

    Parameters
    ----------
    d_model : int
        Embedding width.
    nhead : int
        Number of heads; divides ``d_model``.
    dropout : float
        Dropout after the output projection.
    """

    def __init__(self, d_model: int, nhead: int, dropout: float) -> None:
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.to_out = nn.Sequential(nn.Linear(d_model, d_model), nn.Dropout(dropout))

    def forward(
        self, x: torch.Tensor, prev: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the attended ``(n, N, d_model)`` and the pre-softmax scores."""
        n = x.shape[0]
        q = self.W_Q(x).view(n, -1, self.nhead, self.head_dim).transpose(1, 2)
        k = self.W_K(x).view(n, -1, self.nhead, self.head_dim).permute(0, 2, 3, 1)
        v = self.W_V(x).view(n, -1, self.nhead, self.head_dim).transpose(1, 2)
        scores = (q @ k) * self.head_dim**-0.5
        if prev is not None:
            scores = scores + prev
        out = F.softmax(scores, dim=-1) @ v  # official attn_dropout defaults to 0
        out = out.transpose(1, 2).reshape(n, -1, self.nhead * self.head_dim)
        return self.to_out(out), scores


class _BatchNormTokens(nn.BatchNorm1d):
    """BatchNorm over the embedding of ``(n, N, d_model)`` tokens."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise each embedding feature over the tokens and the batch."""
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class _TSTEncoderLayer(nn.Module):
    """
    The official PatchTST encoder layer: post-norm, BatchNorm, GELU.

    A port of ``TSTEncoderLayer`` (``PatchTST_backbone.py:222-283``) with its
    defaults ``norm='BatchNorm'``, ``activation='gelu'``, ``res_attention=True``,
    ``pre_norm=False``.

    Parameters
    ----------
    d_model, nhead, dim_feedforward, dropout :
        See :class:`PatchTST`.
    """

    def __init__(
        self, d_model: int, nhead: int, dim_feedforward: int, dropout: float
    ) -> None:
        super().__init__()
        self.self_attn = _ResidualAttention(d_model, nhead, dropout)
        self.dropout_attn = nn.Dropout(dropout)
        self.norm_attn = _BatchNormTokens(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.dropout_ffn = nn.Dropout(dropout)
        self.norm_ffn = _BatchNormTokens(d_model)

    def forward(
        self, x: torch.Tensor, prev: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the layer output and its attention scores for the next layer."""
        attended, scores = self.self_attn(x, prev)
        x = self.norm_attn(x + self.dropout_attn(attended))
        x = self.norm_ffn(x + self.dropout_ffn(self.ff(x)))
        return x, scores


class PatchTST(ModelBase):
    """
    Channel-independent patch transformer for time series classification.

    PatchTST (Nie et al., 2023) as published, with the classification head of the
    official repository. Each channel is processed on its own: instance-normalised
    (RevIN), split into patches, linearly embedded to ``d_model``, given a
    positional encoding, and encoded by a stack of transformer layers. One token
    per channel is kept and the channels' tokens are concatenated, so the head
    ``Linear(C * d_model)`` sees which channel each feature came from.

    The official repository trains only forecasters; its classification head
    (``ClassificationHead``) sits in the self-supervised code base, which patches
    outside the model. The defaults follow that code path, each against the
    source (``yuqinie98/PatchTST`` at ``204c21e``):

    ===================  ======================================================
    Part                 Default, and where the official code does it
    ===================  ======================================================
    Normalisation        RevIN per sample and channel, ``affine=False``, the
                         statistics detached
                         (``PatchTST_self_supervised/patchtst_finetune.py:37``
                         ``--revin 1``; ``src/callback/transforms.py`` RevInCB;
                         ``PatchTST_supervised/layers/RevIN.py:35-41``)
    Patching             crop the first ``(T - patch_len) % stride`` steps so
                         the patches tile the rest
                         (``src/callback/patch_mask.py:73-84``)
    Positional encoding  learned, initialised uniform(-0.02, 0.02)
                         (``PatchTST_layers.py:96-121``, ``pe='zeros'``,
                         ``learn_pe=True``)
    Encoder layer        post-norm, BatchNorm, GELU, residual attention
                         (``PatchTST_backbone.py:222-375``)
    Head                 last patch token per channel, channels concatenated,
                         ``Linear(C * d_model)``
                         (``src/models/patchTST.py:94-110``)
    ===================  ======================================================

    The options are the variants the published code itself has: ``padding="end"``
    is the forecasting default (``PatchTST_supervised/run_longExp.py:45``,
    ``ReplicationPad1d((0, stride))``), ``positional_encoding="sincos"`` the
    official normalised sinusoid (``PatchTST_layers.py:61-70``) kept fixed, as
    upstream's ``learn_pe=False`` and HuggingFace's default do, so any length
    works (upstream's default ``learn_pe=True`` would train it), and
    ``pooling="mean"`` the head of HuggingFace's ``PatchTSTForClassification``.

    Notes
    -----
    With ``padding="crop"`` the cropped steps reach the model only through
    RevIN's mean and standard deviation, which are taken over the whole series as
    upstream does. Gradient methods give them zero relevance (the statistics are
    detached); perturbation methods and metrics still see them. With the defaults
    ``patch_len=16, stride=8`` that is at most seven steps at the start of the
    series; ``padding="end"`` keeps every step.

    RevIN detaches its mean and standard deviation, as the official layer does, so
    gradients treat them as constants.

    A learned positional encoding has one row per patch, so the model is built for
    one series length ``seq_len``; the runner infers it from the data.

    Captum note: the internal patching does not block attribution; gradients flow
    through the patch-embedding ``Linear`` back to the raw ``(B, C, T)`` input.

    Input shape:  ``(B, in_channels, seq_len)``
    Output shape: ``(B, num_classes)`` (logits)

    Reference
    ---------
    Nie, Nguyen, Sinthong & Kalagnanam, *A Time Series is Worth 64 Words:
    Long-term Forecasting with Transformers*, ICLR 2023.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    num_classes : int
        Number of output classes.
    seq_len : int, optional
        Series length ``T``. Required by the learned positional encoding, whose
        size depends on it; unused by ``"sincos"``.
    d_model : int
        Transformer embedding dimension. Must be divisible by ``nhead``.
        Defaults to 128.
    patch_len : int
        Length of each patch; the series must be at least this long. Defaults
        to 16.
    stride : int
        Step between consecutive patches (``< patch_len`` gives overlap).
        Defaults to 8.
    num_layers : int
        Number of encoder layers. Defaults to 3.
    nhead : int
        Number of attention heads. Must divide ``d_model``. Defaults to 8.
    dim_feedforward : int
        Width of the encoder feed-forward sublayer. Defaults to 256.
    dropout : float
        Dropout after the positional encoding and inside the encoder, as the
        official ``dropout``. Defaults to 0.1.
    revin : bool
        Normalise each sample's channels to zero mean and unit variance first.
        Defaults to ``True``.
    padding : PatchTSTPadding
        ``"crop"`` (default) or ``"end"``, see above.
    positional_encoding : PatchTSTPositionalEncoding
        ``"learned"`` (default) or ``"sincos"``.
    pooling : PatchTSTPooling
        ``"last"`` (default) or ``"mean"`` over a channel's patch tokens.
    output_activation : str
        ``"softmax"`` (default) or ``"sigmoid"``: what
        :func:`~xai4tsc.models.base.predict_probs` applies to this model's
        logits. ``"sigmoid"`` is for independent per-label outputs trained with
        :class:`~torch.nn.BCEWithLogitsLoss`. It is a constructor argument so it
        rides into the checkpoint's ``init_params`` and survives a reload.

    Raises
    ------
    ValueError
        If ``d_model`` is not divisible by ``nhead``, an option is unknown, or the
        learned encoding has no ``seq_len`` (as a checkpoint written before this
        layout records none) or one shorter than ``patch_len``.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        seq_len: int | None = None,
        d_model: int = 128,
        patch_len: int = 16,
        stride: int = 8,
        num_layers: int = 3,
        nhead: int = 8,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        revin: bool = True,
        padding: PatchTSTPadding = "crop",
        positional_encoding: PatchTSTPositionalEncoding = "learned",
        pooling: PatchTSTPooling = "last",
        output_activation: OutputActivation = "softmax",
    ) -> None:
        super().__init__(output_activation=output_activation)
        if d_model % nhead != 0:
            msg = f"d_model ({d_model}) must be divisible by nhead ({nhead})."
            raise ValueError(msg)
        _check_option("padding", padding, PatchTSTPadding)
        _check_option(
            "positional_encoding", positional_encoding, PatchTSTPositionalEncoding
        )
        _check_option("pooling", pooling, PatchTSTPooling)
        self.patch_len = patch_len
        self.stride = stride
        self.revin = revin
        self.padding = padding
        self.pooling = pooling
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)
        if positional_encoding == "learned":
            if seq_len is None:
                raise ValueError(
                    "PatchTST's learned positional encoding needs seq_len, the "
                    "series length (the runner infers it from the data). A "
                    f"checkpoint written before PatchTST followed {_PATCHTST_SOURCE} "
                    "records none and cannot be loaded into this layout; retrain "
                    "it."
                )
            pos = torch.empty(self._num_patches(seq_len), d_model)
            nn.init.uniform_(pos, -0.02, 0.02)
            self.pos_embed = nn.Parameter(pos)
        else:
            self.pos_embed = None
        self.layers = nn.ModuleList(
            _TSTEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        )
        self.head = nn.Linear(in_channels * d_model, num_classes)

    def _num_patches(self, t: int) -> int:
        """Return the patch count for a series of length *t*."""
        if t < self.patch_len:
            raise ValueError(
                f"PatchTST needs series of at least patch_len={self.patch_len} "
                f"steps, got {t}."
            )
        n = (t - self.patch_len) // self.stride + 1
        return n + 1 if self.padding == "end" else n

    @staticmethod
    def _sincos(n: int, d: int, device: torch.device) -> torch.Tensor:
        """Return the official normalised sinusoidal encoding ``(n, d)``."""
        pos = torch.arange(n, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(1e4) / d))
        pe = torch.zeros(n, d, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe - pe.mean()
        return pe / (pe.std() * 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for input of shape ``(B, C, T)``."""
        b, c, t = x.shape
        n = self._num_patches(t)
        if self.revin:
            mean = x.mean(dim=-1, keepdim=True).detach()
            std = torch.sqrt(x.var(dim=-1, keepdim=True, unbiased=False) + 1e-5)
            x = (x - mean) / std.detach()
        if self.padding == "end":
            x = F.pad(x, (0, self.stride), mode="replicate")
        else:
            x = x[..., t - (self.patch_len + self.stride * (n - 1)) :]
        patches = x.reshape(b * c, -1).unfold(-1, self.patch_len, self.stride)
        emb = self.patch_embed(patches)  # (B*C, N, d_model)
        if self.pos_embed is None:
            pos = self._sincos(n, emb.shape[-1], emb.device).to(emb.dtype)
        elif self.pos_embed.shape[0] != n:
            raise ValueError(
                f"PatchTST was built for series with {self.pos_embed.shape[0]} "
                f"patches (seq_len), got {t} steps giving {n}."
            )
        else:
            pos = self.pos_embed
        z = self.dropout(emb + pos)
        scores = None
        for layer in self.layers:
            z, scores = layer(z, scores)
        token = z[:, -1] if self.pooling == "last" else z.mean(dim=1)
        return self.head(token.reshape(b, c * token.shape[-1]))


def _parallel_mlstm(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    igate_preact: torch.Tensor,
    fgate_preact: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Parallel, numerically stabilized mLSTM cell (no time loop).

    Computes the matrix-memory mLSTM (Beck et al., 2024) in its parallel form: an
    attention-like ``(Q Kᵀ) ⊙ D`` interaction where ``D`` is the cumulative
    forget-gate decay matrix and the exponential input gate enters in log space.
    Stabilized by subtracting the row-wise max of the log-decay matrix. Equivalent
    to the sequential recurrence but fully parallel, so it needs no custom kernel.

    Parameters
    ----------
    q, k, v : torch.Tensor
        Query/key/value, shape ``(B, num_heads, S, head_dim)``.
    igate_preact, fgate_preact : torch.Tensor
        Input- and forget-gate pre-activations, shape ``(B, num_heads, S, 1)``.
    eps : float
        Numerical floor added to the normalizer.

    Returns
    -------
    torch.Tensor
        Cell output ``(B, num_heads, S, head_dim)`` (before the output gate).
    """
    b, nh, s, dh = q.shape
    log_fgates = F.logsigmoid(fgate_preact)  # (B, NH, S, 1)
    cumsum = torch.cat(
        [
            torch.zeros(b, nh, 1, 1, device=q.device, dtype=q.dtype),
            torch.cumsum(log_fgates, dim=-2),
        ],
        dim=-2,
    )  # (B, NH, S+1, 1)
    rep = cumsum.expand(b, nh, s + 1, s + 1)
    # entry [t, s'] = sum of log-forget gates over (s', t]; crop the leading 0 row/col
    log_fg = (rep - rep.transpose(-2, -1))[:, :, 1:, 1:]
    ltr = torch.tril(torch.ones(s, s, dtype=torch.bool, device=q.device))
    log_fg = log_fg.masked_fill(~ltr, float("-inf"))
    log_d = log_fg + igate_preact.transpose(-2, -1)  # add log input gate per column
    max_log_d = log_d.max(dim=-1, keepdim=True).values
    d = torch.exp(log_d - max_log_d)
    qk = q @ (k / math.sqrt(dh)).transpose(-2, -1)
    c = qk * d
    normalizer = torch.maximum(c.sum(-1, keepdim=True).abs(), torch.exp(-max_log_d))
    return (c / (normalizer + eps)) @ v


class _MLSTMBlock(nn.Module):
    """Pre-norm mLSTM block: matrix-memory cell + output gate, then a feed-forward."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.norm1 = nn.LayerNorm(embed_dim)
        self.q = nn.Linear(embed_dim, embed_dim)
        self.k = nn.Linear(embed_dim, embed_dim)
        self.v = nn.Linear(embed_dim, embed_dim)
        self.igate = nn.Linear(embed_dim, num_heads)
        self.fgate = nn.Linear(embed_dim, num_heads)
        self.ogate = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        self.drop = nn.Dropout(dropout)

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        """Reshape ``(B, S, E)`` to multi-head ``(B, num_heads, S, head_dim)``."""
        b, s, _ = t.shape
        return t.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for input of shape ``(B, S, embed_dim)``."""
        h = self.norm1(x)
        b, s, e = h.shape
        q, k, v = self._heads(self.q(h)), self._heads(self.k(h)), self._heads(self.v(h))
        ig = self.igate(h).transpose(1, 2).unsqueeze(-1)  # (B, num_heads, S, 1)
        fg = self.fgate(h).transpose(1, 2).unsqueeze(-1)
        cell = _parallel_mlstm(q, k, v, ig, fg)  # (B, num_heads, S, head_dim)
        cell = cell.transpose(1, 2).reshape(b, s, e)
        gated = torch.sigmoid(self.ogate(h)) * cell
        x = x + self.drop(self.proj(gated))
        return x + self.drop(self.ffn(self.norm2(x)))


class XLSTM(ModelBase):
    """
    xLSTM (mLSTM) for time series classification — clean-room, pure PyTorch.

    State-of-the-art recurrent model: a stack of pre-norm **mLSTM** blocks
    (matrix-memory LSTM with exponential gating, Beck et al., 2024) reads the
    series, and the per-timestep representations are mean-pooled over time and
    mapped to logits by a linear head. Channels are first projected to
    ``embed_dim`` per timestep, so univariate and multivariate series are handled
    alike. The dependable, lighter recurrent baseline is :class:`LSTM`.

    Reference
    ---------
    Beck, Pöppel, Spanring, Auer, Prudnikova, Kopp, Klambauer, Brandstetter &
    Hochreiter, *xLSTM: Extended Long Short-Term Memory*, NeurIPS 2024.

    Notes
    -----
    **Dependency tradeoff (see also** :class:`LSTM` **).** The official NX-AI
    ``xlstm`` package ships the full sLSTM + mLSTM stack but its fast path relies
    on **Triton/CUDA kernels** (plus ``einops``, ``dacite`` and a ``ninja`` build
    toolchain), which would break the CPU-only CI and the MPS dev loop and is
    hostile to Captum's gradient attribution. xai4tsc therefore depends on none of
    it: this model clean-room reimplements only the **mLSTM** block in its
    *parallel* form (:func:`_parallel_mlstm`) — fully differentiable, no kernel —
    and **intentionally omits the sLSTM block** (the strictly recurrent, scalar-
    memory part whose value is precisely the fast kernel being avoided).

    Mean-pooling over time keeps the head independent of series length ``T``.

    Input shape:  ``(B, in_channels, T)``
    Output shape: ``(B, num_classes)`` (logits)

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for univariate, >1 for multivariate).
    num_classes : int
        Number of output classes.
    embed_dim : int
        Model width. Must be divisible by ``num_heads``. Defaults to 128.
    num_blocks : int
        Number of stacked mLSTM blocks. Defaults to 2.
    num_heads : int
        Number of mLSTM heads. Must divide ``embed_dim``. Defaults to 4.
    dropout : float
        Dropout applied to the block residual branches. Defaults to 0.0.
    output_activation : str
        ``"softmax"`` (default) or ``"sigmoid"``: what
        :func:`~xai4tsc.models.base.predict_probs` applies to this model's
        logits. ``"sigmoid"`` is for independent per-label outputs trained with
        :class:`~torch.nn.BCEWithLogitsLoss`. It is a constructor argument so it
        rides into the checkpoint's ``init_params`` and survives a reload.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        embed_dim: int = 128,
        num_blocks: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
        output_activation: OutputActivation = "softmax",
    ) -> None:
        super().__init__(output_activation=output_activation)
        if embed_dim % num_heads != 0:
            msg = (
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
            raise ValueError(msg)
        self.embed = nn.Linear(in_channels, embed_dim)
        self.blocks = nn.ModuleList(
            [_MLSTMBlock(embed_dim, num_heads, dropout) for _ in range(num_blocks)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for input of shape ``(B, C, T)``."""
        h = self.embed(x.transpose(1, 2))  # (B, T, embed_dim)
        for block in self.blocks:
            h = block(h)
        feat = self.norm(h).mean(dim=1)  # length-agnostic temporal pooling
        return self.head(feat)


MODELS = {
    "fcn": FCN,
    "lenet": LeNet,
    "resnet": ResNet,
    "lstm": LSTM,
    "patchtst": PatchTST,
    "xlstm": XLSTM,
}
