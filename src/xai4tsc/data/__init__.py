"""
Dataset loading and splitting for time series classification.

Submodules:

- :mod:`~xai4tsc.data.datasets` - the :class:`UcrUeaDataset` /
  :class:`LocalDataset` / :class:`SyntheticDataset` classes and the
  ``SYNTHETIC_DATASETS`` catalog.
- :mod:`~xai4tsc.data.data_loaders` - the numpy dataset loader
  and JSON / metadata I/O helpers.
- :mod:`~xai4tsc.data.base` - the :class:`DatasetBase` ABC (splitting, label
  encoding, save/load of pre-split data) and the two encoders for multi-hot
  labels: :class:`MultiHotLabelEncoder`, which keeps one column per output, and
  :class:`PowersetLabelEncoder`, which collapses each combination to one index.
  :func:`handle_missing`, :func:`fit_label_encoder` and :func:`assemble_splits`
  are for a ``split()`` override on a dataset that owns its partition.

Construct the class for the data at hand: :class:`UcrUeaDataset` for an archive
dataset, :class:`LocalDataset` for files on disk, or a :class:`SyntheticDataset`
subclass such as :class:`SynthMultilabelFreqDataset`.
"""

from .base import (
    DatasetBase,
    MultiHotLabelEncoder,
    PowersetLabelEncoder,
    assemble_splits,
    class_names,
    decode_labels,
    fit_label_encoder,
    handle_missing,
)
from .data_loaders import load_json, load_metadata
from .datasets import (
    SYNTHETIC_DATASETS,
    LocalDataset,
    SyntheticDataset,
    SynthMultilabelFreqDataset,
    UcrUeaDataset,
)

__all__ = [
    "SYNTHETIC_DATASETS",
    "DatasetBase",
    "LocalDataset",
    "MultiHotLabelEncoder",
    "PowersetLabelEncoder",
    "SynthMultilabelFreqDataset",
    "SyntheticDataset",
    "UcrUeaDataset",
    "assemble_splits",
    "class_names",
    "decode_labels",
    "fit_label_encoder",
    "handle_missing",
    "load_json",
    "load_metadata",
]
