"""
Cache utilities for the experiment runner.

All caching decisions live here, never in the package (src/xai4tsc/).

Cache layout
------------
The root cache directory (``cache_path`` from the experiment config) contains
two independent sub-trees:

``{cache_path}/datasets/``
    Raw UCR and UEA archive downloads.  When ``UcrUeaDataset`` is given a
    ``cache_dir``, that path is forwarded to sktime as ``extract_path``.
    sktime stores the ``.ts`` files under
    ``datasets/{dataset_name}/{dataset_name}_TRAIN.ts`` (and ``_TEST.ts``).
    Deleting this sub-tree forces a fresh download on the next run;
    everything else (split cache) remains intact.

``{cache_path}/splits/``
    Processed train / val / test splits ready for training, one folder per
    split, named ``{dataset}_{hash}``. The hash covers every value that shapes
    the stored arrays (see :func:`get_split_cache_path`), and ``params.json``
    inside the folder's ``splits/`` lists them, so a folder stays readable.
    Deleting this sub-tree forces re-parsing from ``.ts`` and re-splitting on
    the next run.
"""

import hashlib
import json
from pathlib import Path


def get_dataset_cache_dir(cache_path: Path | None) -> Path | None:
    """Return ``cache_path/datasets/``, or ``None`` if caching is disabled."""
    if cache_path is None:
        return None
    return cache_path / "datasets"


SPLIT_CACHE_FORMAT = 3
"""Bumped when the stored split files, or the rows a key selects, change."""


def get_split_cache_path(
    cache_path: Path | None, dataset_name: str, params: dict
) -> Path | None:
    """
    Return the path for a specific cached split, or ``None`` if disabled.

    The folder is ``{dataset_name}_{hash}``, the hash taken over *params* plus
    :data:`SPLIT_CACHE_FORMAT`, so any value that shapes the split lands in the
    key without a rule of its own.

    Parameters
    ----------
    cache_path : Path or None
        Root cache directory.  ``None`` disables caching.
    dataset_name : str
        Human-readable dataset identifier, the readable part of the folder name.
    params : dict
        Every split-relevant value, JSON-serializable (see
        :func:`split_cache_params`).

    Returns
    -------
    Path or None
        ``cache_path/splits/{dataset_name}_{hash}/``, or ``None`` if caching is
        disabled.
    """
    if cache_path is None:
        return None
    keyed = {**params, "format": SPLIT_CACHE_FORMAT}
    digest = hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()
    return cache_path / "splits" / f"{dataset_name}_{digest[:12]}"


_PRESENTATION_KEYS = frozenset(
    {
        "download",
        "is_presplit",
        "sampling_rate",
        "skip_dataset",
        "skip_models",
        "skip_explainers",
        "skip_metrics",
    }
)
"""Dataset-entry keys that never change the stored arrays (``sampling_rate`` only
labels plot axes)."""


def split_cache_params(dataset: dict, split_seed: int) -> dict:
    """
    Return the split-relevant values of a resolved ``datasets`` entry.

    That is the whole entry minus :data:`_PRESENTATION_KEYS`, with ``path``
    resolved so two relative spellings of one folder share a key, plus the
    split seed. Under ``use_predefined_splits`` the dataset's own partition
    ignores ``train_split``, ``val_split`` and ``stratify`` (a dataset without
    one raises), so they are left out, and so is the seed unless
    ``max_samples`` is set, where it picks the rows that survive. Editing an
    ignored key then reuses the folder instead of re-splitting into a copy.

    Parameters
    ----------
    dataset : dict
        A resolved ``data_config.datasets`` entry.
    split_seed : int
        Seed the split is drawn with.

    Returns
    -------
    dict
        The values :func:`get_split_cache_path` hashes and ``params.json`` holds.
    """
    ignored = set(_PRESENTATION_KEYS)
    if dataset.get("use_predefined_splits"):
        ignored |= {"train_split", "val_split", "stratify"}
    params = {k: v for k, v in dataset.items() if k not in ignored}
    if params.get("path"):
        params["path"] = str(Path(params["path"]).resolve())
    if not dataset.get("use_predefined_splits") or dataset.get("max_samples"):
        params["split_seed"] = split_seed
    return params
