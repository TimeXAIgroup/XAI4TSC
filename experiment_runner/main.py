"""
Entry point for the xai4tsc experiment runner.

Run from the repository root as a module::

    python -m experiment_runner --conf path/to/config.yaml

Orchestrates the full evaluation pipeline as a nested loop over datasets,
models, explainers, and metrics. Results are saved as ``metrics.csv`` files
at three granularity levels (global, per-dataset, per-model) under
``results_rel_path``.
"""

import argparse
import copy
import gc
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from xai4tsc.data import (
    DatasetBase,
    LocalDataset,
    UcrUeaDataset,
    class_names,
)
from xai4tsc.evaluation.evaluate import NotScorableError, check_scorable, evaluate
from xai4tsc.models.base import ModelBase
from xai4tsc.models.models import infer_init_params, load_model
from xai4tsc.utils import resolve_rng
from xai4tsc.utils.utils import _filename_slug, dict_to_args

from .cache import (
    get_dataset_cache_dir,
    get_split_cache_path,
    split_cache_params,
)
from .config import (
    ConfigIssues,
    config_resolve,
    config_sanity_check,
    result_identities,
    validate_user_config,
)
from .download_datasets import ensure_datasets_cached
from .evaluate import _animate, build_evaluator
from .explain import (
    _class_name,
    _explainer_display_name,
    _generate_explanation,
)
from .log_setup import _setup_console_logging, add_file_log, remove_file_log
from .lookups import (
    MODELS,
    SYNTHETIC_DATASETS,
    build_encoder,
    build_loss,
    build_monitor,
    build_optimizer,
    build_scheduler,
)
from .seeding import boundary_seed, seed_globals, use_deterministic_kernels
from .utils import (
    _METRICS_COLUMNS,
    _aggregate_metric,
    _as_integer_columns,
    _check_sample_indices,
    _format_label_list,
    _model_frame,
    _model_row,
    _result_row,
    expand_datasets,
)

logger = logging.getLogger("xai4tsc.runner")

_HERE = Path(__file__).parent
MASTER_CONFIG = _HERE / "configs" / "master.yaml"

# Why the package says a metric cannot score an explanation -> the row status.
_SKIP_STATUS = {
    "domain": "skipped-domain",
    "backend": "skipped-unsupported",
    "ground_truth": "skipped-no-ground-truth",
    "no_targets": "skipped-no-targets",
}


def main(config_path: str, debug: bool = False) -> int:
    """
    Run a complete XAI evaluation experiment from a YAML configuration file.

    Orchestrates the full pipeline as a nested loop over datasets → models →
    explainers → metrics. Results are saved as ``metrics.csv`` at three
    granularity levels (global, per-dataset, per-model) under
    ``results_rel_path``.

    Failures are isolated at the level they occur: a raising metric costs only
    that metric, a raising explainer only that explainer, and a raising model
    only that model, so the rest of the dataset's results are still collected
    and written.

    Returns
    -------
    int
        Total number of failures across all four levels (datasets, models,
        explainers and metric evaluations). ``0`` means everything configured
        either completed or was explicitly skipped, so callers can treat a
        non-zero value as "this run needs attention" (the CLI turns it into a
        non-zero exit status).
    """
    # One collector for every config problem found anywhere in setup, so the run
    # reports them as a single block once file logging is attached - and again at
    # the end, where a user returning to a finished run will actually look.
    issues = ConfigIssues()
    config, run_log = initial_setup(config_path, debug=debug, issues=issues)
    try:
        return _run(config, issues)
    finally:
        # Detach the run-level log, so a second run in this process does not
        # also write into this one's experiment.log.
        remove_file_log(run_log)


def _run(config: dict, issues: ConfigIssues) -> int:
    """
    Execute the pipeline for an already-resolved *config*.

    Split from :func:`main` so the run-level log handler attached during setup is
    always detached, whatever the run does.

    Parameters
    ----------
    config : dict
        Configuration as returned by :func:`initial_setup`.
    issues : ConfigIssues
        Collector already holding anything :func:`initial_setup` found; the
        remaining checks append to it and it is reported once, here.

    Returns
    -------
    int
        Total number of failures, as described on :func:`main`.
    """
    config = config_resolve(config, master_path=MASTER_CONFIG, issues=issues)
    config_sanity_check(config, issues=issues)
    issues.report()
    log_config = {**config, "results_rel_path": str(config["results_rel_path"])}
    logger.info(
        "Resolved configuration:\n%s",
        yaml.dump(log_config, default_flow_style=False, sort_keys=False),
    )

    g_con = config["general"]
    d_con = config["data_config"]
    t_con = config["train_config"]
    e_con = config["explanation_config"]
    eval_con = config["evaluation_config"]

    # Detect wildcard usage before expansion (needed for bulk download decision).
    _uses_ucr = any(e.get("dataset") == "UCR" for e in d_con["datasets"])
    _uses_uea = any(e.get("dataset") == "UEA" for e in d_con["datasets"])

    # Expand "UCR" / "UEA" keywords and resolve per-member overrides.
    d_con["datasets"] = expand_datasets(d_con["datasets"])

    # Construct identifiers for each dataset/model/explainer/metric, allows
    # running same instances multiple times
    dataset_names = [d["dataset"] for d in d_con["datasets"]]
    model_names = [m["model"] for m in t_con["models"]]
    explainer_names = [_explainer_display_name(e) for e in e_con["explainers"]]
    metric_names = [m["metric"] for m in eval_con["metrics"]]
    # Display identities name the output paths and result rows; the occurrence
    # numbers key the derived seeds.
    dataset_ids, dataset_occurrences = result_identities(dataset_names)
    model_ids, model_occurrences = result_identities(model_names)
    explainer_ids, explainer_occurrences = result_identities(explainer_names)
    metric_ids, metric_occurrences = result_identities(metric_names)
    logger.info("Running experiment on %d dataset(s).", len(d_con["datasets"]))

    # Make results reproducible. Each dataset, model, explainer and metric
    # derives its own seed from this one plus its position in the config.
    reproducible = config["general"]["reproducible"]
    run_seed = config["general"]["seed"] if reproducible else None
    if reproducible:
        use_deterministic_kernels()
        seed_globals(run_seed)
        logger.info("Run seed: %s (per-result seeds derive from it)", run_seed)
    else:
        logger.info(
            "reproducible: false - draws are unseeded and splits are neither "
            "read from nor written to the split cache."
        )

    # The accelerator this torch build supports (CUDA, MPS, ...) if usable, else CPU.
    if g_con["device"] == "use_available":
        device = torch.accelerator.current_accelerator(check_available=True)
        device = device or torch.device("cpu")
    else:
        device = torch.device(g_con["device"])
    logger.info("Using device %s for computation", device)

    # Start
    logger.info("--- Starting Experiment: %s ---", config["experiment_name"])
    metric_rows = []
    model_rows = []

    cache_path = Path(config["cache_path"]) if config.get("cache_path") else None
    cache_dir = get_dataset_cache_dir(cache_path)

    if cache_dir is not None:
        ensure_datasets_cached(
            cache_dir,
            [d["dataset"] for d in d_con["datasets"]],
            uses_ucr_wildcard=_uses_ucr,
            uses_uea_wildcard=_uses_uea,
        )

    # Capture per-dataset outcomes, to report in the summary.
    completed_datasets: list[str] = []
    skipped_datasets: list[str] = []
    failed_datasets: list[str] = []
    # Failures inside a dataset are isolated at their own level so one bad
    # component does not discard the rest of the dataset's results. Each list
    # holds "dataset/model/explainer/metric" style labels, trimmed to the level
    # that failed.
    failed_models: list[str] = []
    failed_explainers: list[str] = []
    failed_metrics: list[str] = []

    # Step 1: Prepare the data
    for d_ind, dataset in enumerate(d_con["datasets"]):
        ds = splits = encoder = None
        train_data = train_labels = test_data = test_labels = None
        dataset_id = dataset_ids[d_ind]
        dataset_seed = boundary_seed(
            run_seed, "dataset", dataset["dataset"], dataset_occurrences[d_ind]
        )
        seed_globals(dataset_seed)
        # The split and the explained-sample selection each get their own
        # stream, so neither depends on how much the other drew first.
        split_seed = boundary_seed(dataset_seed, "split", dataset["dataset"])
        sample_seed = boundary_seed(dataset_seed, "samples", dataset["dataset"])
        try:
            # Log dataset preparation
            logger.info(
                "%s/%s: Preparing data from dataset %s",
                d_ind + 1,
                len(d_con["datasets"]),
                dataset["dataset"],
            )

            if dataset.get("skip_dataset"):
                logger.info(
                    "Skipping dataset '%s' (skip_dataset: true).", dataset["dataset"]
                )
                skipped_datasets.append(dataset_id)
                continue

            dataset_path = Path(config["results_rel_path"]) / dataset_id
            dataset_path.mkdir(parents=True, exist_ok=True)

            label_encoder = build_encoder(
                dataset["encode"], dataset.get("encode_params")
            )

            if dataset.get("is_presplit"):
                # Pre-split local data: load directly, skip split() and cache entirely
                ds = LocalDataset(
                    dataset["path"],
                    name=dataset["dataset"],
                    sampling_rate=dataset.get("sampling_rate"),
                )
                splits, encoder = ds.load_saved_splits(
                    Path(dataset["path"]), encoder=label_encoder
                )
            else:
                use_predefined_splits = dataset["use_predefined_splits"]
                ds = _build_dataset(dataset, cache_dir)

                cache_params = split_cache_params(dataset, split_seed)
                split_cache = get_split_cache_path(
                    cache_path if reproducible else None,
                    dataset["dataset"],
                    cache_params,
                )
                split_dir = split_cache / "splits" if split_cache else None
                if split_dir and split_dir.exists():
                    logger.info("Loading cached splits from %s", split_dir)
                    splits, encoder = ds.load_saved_splits(
                        split_dir, encoder=label_encoder
                    )
                else:
                    splits, encoder = ds.split(
                        train_split=dataset["train_split"],
                        val_split=dataset["val_split"],
                        encoder=label_encoder,
                        impute_missing=dataset["allow_imputation"],
                        rng=resolve_rng(split_seed),
                        stratify=dataset["stratify"],
                        use_predefined_splits=use_predefined_splits,
                    )
                    if split_cache:
                        logger.info("Saving splits to cache: %s", split_cache)
                        ds.save_splits(split_cache)
                        (split_dir / "params.json").write_text(
                            json.dumps(cache_params, indent=2, sort_keys=True)
                        )

            train_data, train_labels = splits[0][0], splits[0][1]
            test_data, test_labels = splits[1][0], splits[1][1]
            val_data, val_labels = (
                (splits[2][0], splits[2][1]) if len(splits) > 2 else (None, None)
            )
            # Per-sample test metadata (ground-truth localization, when present)
            # rides through to explanations for ground-truth metrics.
            test_metadata = splits[1][2] if len(splits[1]) > 2 else None

            # The test-split size is the one thing config validation cannot know,
            # so the index bound is checked here: after the split, before any
            # model trains. Otherwise a typo costs a full training run and then
            # surfaces as a bare IndexError from inside the explainer.
            _check_sample_indices(e_con, len(test_data), dataset_id)

            if dataset.get("skip_models"):
                logger.info(
                    "Skipping model/explainer/metrics for '%s' (skip_models: true).",
                    dataset["dataset"],
                )
                continue

            # Step 2: Train the models
            for m_ind, model_config in enumerate(t_con["models"]):
                model_wrapper = None
                model_log = None
                model_id = model_ids[m_ind]
                # Deep-copy so auto-detected values don't persist into the next
                # dataset iteration via the shared YAML config object.
                model_config = copy.deepcopy(model_config)
                try:
                    given = model_config.get("init_params") or {}
                    model_config["init_params"] = infer_init_params(
                        train_data,
                        train_labels,
                        encoder,
                        model_class=MODELS.get(str(model_config["model"]).lower()),
                        **given,
                    )
                    inferred = {
                        key
                        for key, value in model_config["init_params"].items()
                        if given.get(key) is None and value is not None
                    }

                    model_path = dataset_path / model_id
                    model_path.mkdir(parents=True, exist_ok=True)

                    # Attach a per-model log file capturing this model's
                    # training, explanation, and evaluation. Detached in the
                    # finally below so it never leaks into the next model.
                    model_log = add_file_log(
                        model_path / f"{dataset_id}_{model_id}.log"
                    )

                    # Derived after the log handler is attached, so the seed
                    # lands in this model's own log, and before the model is built,
                    # because weight init draws from the global torch stream.
                    model_seed = boundary_seed(
                        dataset_seed,
                        "model",
                        model_config["model"],
                        model_occurrences[m_ind],
                    )
                    seed_globals(model_seed)

                    # Load the model
                    model_wrapper = _build_model(
                        model_config, device, model_path, inferred
                    )

                    # Should the model be trained
                    if not model_config.get("train"):
                        logger.info(
                            "%s/%s: Not training %s ('train' is not set) - %s.",
                            m_ind + 1,
                            len(t_con["models"]),
                            model_config["model"],
                            "explaining the weights loaded from the checkpoint"
                            if "model_ckpt_path" in model_config
                            else "the model is freshly initialised",
                        )
                    else:
                        # Log training start
                        logger.info(
                            "%s/%s: Training %s model...",
                            m_ind + 1,
                            len(t_con["models"]),
                            model_config["model"],
                        )
                        # Train the model (validation drives early stopping
                        # when a val split is present)
                        # The package takes the loss object and optimizer and
                        # scheduler factories; the names and their constructor
                        # arguments are the runner's, so they are resolved here.
                        # The `*_params` mappings are consumed, not forwarded.
                        hyperparams = dict(model_config["hyperparams"])
                        hyperparams["loss_func"] = build_loss(
                            hyperparams.get("loss_func"),
                            hyperparams.pop("loss_params", None),
                        )
                        hyperparams["optimizer"] = build_optimizer(
                            hyperparams.get("optimizer"),
                            hyperparams.pop("optimizer_params", None),
                        )
                        hyperparams["monitor"], hyperparams["mode"] = build_monitor(
                            hyperparams.get("monitor")
                        )
                        # Without a val split the monitor falls back to the
                        # training loss, so a plateau scheduler minimises.
                        hyperparams["scheduler"] = build_scheduler(
                            hyperparams.get("scheduler"),
                            hyperparams.pop("scheduler_params", None),
                            hyperparams["mode"] if val_data is not None else "min",
                        )
                        # Its own named seed, logged for replay like the split
                        # and sample seeds.
                        training_shuffle_seed = boundary_seed(
                            model_seed,
                            "training_shuffle",
                            model_config["model"],
                            model_occurrences[m_ind],
                        )
                        model_wrapper.train_model(
                            (train_data, train_labels),
                            None if val_data is None else (val_data, val_labels),
                            **hyperparams,
                            save_path=model_path,
                            prng=np.random.default_rng(training_shuffle_seed),
                        )

                    # Every model is scored on the test split, whether this run
                    # trained it or not.
                    summary = model_wrapper.evaluate_model(
                        (test_data, test_labels),
                        batch_size=model_config["hyperparams"]["batch_size"],
                        save_path=model_path,
                        class_names=class_names(encoder),
                    )
                    model_rows.append(
                        _model_row(
                            dataset_id,
                            model_id,
                            "ok",
                            summary=summary,
                            epoch=model_wrapper.best_epoch,
                        )
                    )

                    if dataset.get("skip_explainers"):
                        logger.info(
                            "Skipping explainer/metrics for '%s' "
                            "(skip_explainers: true).",
                            dataset["dataset"],
                        )
                        continue

                    # Step 3: Generate explanations
                    for e_ind, explainer_config in enumerate(e_con["explainers"]):
                        explained = None
                        try:
                            # Log explanation generation. For wrapper methods
                            # show "WRAPPER-BASE" (e.g. SIGN-Integrated_Gradients).
                            explainer = explainer_ids[e_ind]
                            explainer_seed = boundary_seed(
                                model_seed,
                                "explainer",
                                explainer_names[e_ind],
                                explainer_occurrences[e_ind],
                            )
                            seed_globals(explainer_seed)
                            explanation_dir = (
                                model_path
                                / "explanations"
                                / f"explanations_{explainer}"
                            )
                            logger.info(
                                "%s/%s: Generating %s explanations...",
                                e_ind + 1,
                                len(e_con["explainers"]),
                                explainer,
                            )

                            explained = _generate_explanation(
                                model=model_wrapper,
                                data=test_data,
                                labels=test_labels,
                                encoder=encoder,
                                # Derived from the dataset, not the explainer,
                                # so every explainer scores the same samples.
                                prng=resolve_rng(sample_seed),
                                seed=explainer_seed,
                                device=device,
                                config=config,
                                explainer_config=explainer_config,
                                data_config=dataset,
                                save_path=model_path,
                                splits={
                                    "train_set": train_data,
                                    "test_set": test_data,
                                    "val_set": val_data,
                                },
                                metadata=test_metadata,
                                explanation_dir=explanation_dir,
                                data_domain=ds.data_domain,
                                sampling_rate=ds.sampling_rate,
                                batch_size=model_config["hyperparams"]["batch_size"],
                            )

                            logger.info(
                                "Finished generating %s explanations!", explainer
                            )

                            if dataset.get("skip_metrics"):
                                logger.info(
                                    "Skipping metrics for '%s' (skip_metrics: true).",
                                    dataset["dataset"],
                                )
                                continue

                            # Step 4: Evaluate explanations
                            logger.info("Starting to evaluate method %s", explainer)
                            for metric_ind, metric_config in enumerate(
                                eval_con["metrics"]
                            ):
                                logger.info(
                                    "%s/%s: Evaluating %s...",
                                    metric_ind + 1,
                                    len(eval_con["metrics"]),
                                    metric_config["metric"],
                                )
                                metric_name = metric_config["metric"]
                                metric_id = metric_ids[metric_ind]
                                # Before the skip checks below, so a skipped
                                # row still records the seed it would have used.
                                metric_seed = boundary_seed(
                                    explainer_seed,
                                    "metric",
                                    metric_name,
                                    metric_occurrences[metric_ind],
                                )
                                metric_label = (
                                    f"{dataset_id}/{model_id}/{explainer}/{metric_id}"
                                )

                                try:
                                    evaluator = build_evaluator(metric_config)
                                except Exception as exc:
                                    failed_metrics.append(metric_label)
                                    metric_rows.append(
                                        _metric_error_row(
                                            exc,
                                            "could not be built",
                                            (
                                                dataset_id,
                                                model_id,
                                                explainer,
                                                metric_id,
                                            ),
                                            metric_seed,
                                            metric_name,
                                            metric_label,
                                        )
                                    )
                                    continue

                                # One part per row: the explanation of one class,
                                # since averaging them would hide the per-class
                                # spread that is the point of explaining each one.
                                parts = [
                                    (
                                        "" if k is None else _class_name(encoder, k),
                                        k,
                                        part,
                                    )
                                    for k, part in explained
                                ]
                                try:
                                    # An obstacle every part with rows shares (domain,
                                    # backend, no ground truth at all) is one row; one
                                    # class lacking ground truth another has is a row
                                    # of its own, written below.
                                    obstacles = []
                                    for _, _, part in parts:
                                        if len(part.exp_values):
                                            try:
                                                check_scorable(evaluator, part)
                                                obstacles.append(None)
                                            except NotScorableError as exc:
                                                obstacles.append(exc)
                                    if obstacles and all(obstacles):
                                        exc = obstacles[0]
                                        logger.info(
                                            "Skipping %s: %s.", metric_name, exc.detail
                                        )
                                        metric_rows.append(
                                            _result_row(
                                                dataset_id,
                                                model_id,
                                                explainer,
                                                metric_id,
                                                _SKIP_STATUS[exc.reason],
                                                seed=metric_seed,
                                                detail=exc.detail,
                                            )
                                        )
                                        continue
                                    for target_label, class_idx, part in parts:
                                        if not len(part.exp_values):
                                            metric_rows.append(
                                                _result_row(
                                                    dataset_id,
                                                    model_id,
                                                    explainer,
                                                    metric_id,
                                                    "skipped-no-targets",
                                                    seed=metric_seed,
                                                    target=target_label,
                                                    samples=0,
                                                    detail=(
                                                        "no explained sample "
                                                        "carries this target"
                                                    ),
                                                )
                                            )
                                            continue
                                        # One seed per target, recorded on its own
                                        # row, which makes it replayable.
                                        seed = (
                                            metric_seed
                                            if class_idx is None
                                            else boundary_seed(
                                                metric_seed,
                                                "class",
                                                str(class_idx),
                                                log=False,
                                            )
                                        )
                                        seed_globals(seed)
                                        # Scored on the class each attribution
                                        # explains: evaluate() takes it from the part.
                                        try:
                                            result = evaluate(
                                                evaluator,
                                                model=model_wrapper,
                                                explanation=part,
                                                data=test_data[part.indices],
                                                call_params=metric_config[
                                                    "call_params"
                                                ],
                                                device=device,
                                                seed=seed,
                                            )
                                        except NotScorableError as exc:
                                            # One target can lack ground truth
                                            # where the explanation as a whole
                                            # has some.
                                            logger.info(
                                                "Skipping %s for %s: %s.",
                                                metric_name,
                                                target_label,
                                                exc.detail,
                                            )
                                            metric_rows.append(
                                                _result_row(
                                                    dataset_id,
                                                    model_id,
                                                    explainer,
                                                    metric_id,
                                                    _SKIP_STATUS[exc.reason],
                                                    seed=seed,
                                                    target=target_label,
                                                    samples=len(part.indices),
                                                    detail=exc.detail,
                                                )
                                            )
                                            continue
                                        score = _aggregate_metric(result)
                                        metric_rows.append(
                                            _result_row(
                                                dataset_id,
                                                model_id,
                                                explainer,
                                                metric_id,
                                                "nan" if score is None else "ok",
                                                seed=seed,
                                                target=target_label,
                                                samples=len(part.indices),
                                                score=score,
                                                detail=(
                                                    "metric returned an empty or "
                                                    "all-NaN result"
                                                    if score is None
                                                    else ""
                                                ),
                                            )
                                        )
                                        # Optional: a perturbation-process GIF of
                                        # what was just scored, one per target.
                                        if metric_config.get("animate"):
                                            explanation_dir.mkdir(
                                                parents=True, exist_ok=True
                                            )
                                            name = metric_id.replace(" ", "_")
                                            if target_label:
                                                slug = _filename_slug(target_label, "?")
                                                name = f"{name}_{slug}"
                                            _animate(
                                                evaluator,
                                                model=model_wrapper,
                                                metric_conf=metric_config,
                                                explanation=part,
                                                data=test_data[part.indices],
                                                labels=part.explained_targets,
                                                save_path=explanation_dir
                                                / f"animation_{name}.gif",
                                            )
                                except Exception as exc:
                                    failed_metrics.append(metric_label)
                                    metric_rows.append(
                                        _metric_error_row(
                                            exc,
                                            "failed",
                                            (
                                                dataset_id,
                                                model_id,
                                                explainer,
                                                metric_id,
                                            ),
                                            metric_seed,
                                            metric_name,
                                            metric_label,
                                        )
                                    )

                        except Exception:
                            failed_explainers.append(
                                f"{dataset_id}/{model_id}/{explainer}"
                            )
                            logger.exception(
                                "Explainer '%s' failed on %s/%s, skipping to the "
                                "next explainer.",
                                explainer,
                                dataset["dataset"],
                                model_config["model"],
                            )
                        finally:
                            del explained
                            gc.collect()
                except Exception as exc:
                    failed_models.append(f"{dataset_id}/{model_id}")
                    logger.exception(
                        "Model '%s' failed on dataset '%s', skipping to the next "
                        "model.",
                        model_config["model"],
                        dataset["dataset"],
                    )
                    # Append a row for the failure too. Reached for anything in
                    # the iteration, including a checkpoint whose weights do not fit
                    # the data, which is only noticed now that every model is evaluated.
                    model_rows.append(
                        _model_row(
                            dataset_id,
                            model_id,
                            "failed",
                            epoch=(
                                model_wrapper.best_epoch
                                if model_wrapper is not None
                                else None
                            ),
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )
                finally:
                    remove_file_log(model_log)
                    del model_wrapper
                    # Cached accelerator memory; RAM is freed by the del above.
                    torch.accelerator.empty_cache()
                    gc.collect()

            completed_datasets.append(dataset_id)
        except Exception:
            failed_datasets.append(dataset_id)
            logger.exception("Dataset '%s' failed, skipping.", dataset["dataset"])
        finally:
            del ds, splits, encoder, train_data, train_labels, test_data, test_labels
            gc.collect()

    df = _as_integer_columns(pd.DataFrame(metric_rows, columns=_METRICS_COLUMNS))

    # Global — all results
    global_path = Path(config["results_rel_path"]) / "metrics.csv"
    df.to_csv(global_path, index=False)
    if metric_rows:
        logger.info("Global metrics saved to %s", global_path)
    else:
        logger.warning(
            "No metric results were produced; wrote a header-only %s. Check the "
            "failures reported below and that the configured metrics are "
            "compatible with the configured explainers.",
            global_path,
        )

    if metric_rows:
        # Per dataset — derive path from "dataset" column
        for dataset_name, group in df.groupby("dataset"):
            path = (
                Path(config["results_rel_path"])
                / dataset_name
                / f"{dataset_name}_metrics.csv"
            )
            group.to_csv(path, index=False)
            logger.info("Dataset metrics saved to %s", path)

        # Per model — derive path from "dataset" + "model" columns
        for (dataset_name, model_name), group in df.groupby(["dataset", "model"]):
            path = (
                Path(config["results_rel_path"])
                / dataset_name
                / model_name
                / f"{dataset_name}_{model_name}_metrics.csv"
            )
            group.to_csv(path, index=False)
            logger.info("Model metrics saved to %s", path)

    # Model performance, kept apart from the metric scores: a different
    # measurement, one row per (dataset, model), and its own columns - which
    # vary by formulation, so they are a union over the rows produced.
    models_df = _model_frame(model_rows)
    models_path = Path(config["results_rel_path"]) / "models.csv"
    models_df.to_csv(models_path, index=False)
    if model_rows:
        logger.info("Model performance saved to %s", models_path)
    else:
        logger.warning("No models were built; wrote a header-only %s.", models_path)

    if model_rows:
        for dataset_name, group in models_df.groupby("dataset"):
            path = (
                Path(config["results_rel_path"])
                / dataset_name
                / f"{dataset_name}_models.csv"
            )
            # Every column is a column of this dataset's own rows, so a metric
            # only another formulation defines would be an all-empty column here.
            group.dropna(axis=1, how="all").to_csv(path, index=False)
            logger.info("Dataset model performance saved to %s", path)

    # Print dataset summary
    logger.info(
        "\n--- Experiment Finished: %d/%d dataset(s) completed, %d skipped, "
        "%d failed ---",
        len(completed_datasets),
        len(d_con["datasets"]),
        len(skipped_datasets),
        len(failed_datasets),
    )
    if skipped_datasets:
        logger.info("Skipped dataset(s): %s", _format_label_list(skipped_datasets))
    if failed_datasets:
        logger.error(
            "Failed dataset(s): %s - see the tracebacks above.",
            _format_label_list(failed_datasets),
        )

    # Failures inside a dataset are reported separately
    for label, failures in (
        ("model(s)", failed_models),
        ("explainer(s)", failed_explainers),
        ("metric evaluation(s)", failed_metrics),
    ):
        if failures:
            logger.error(
                "Failed %s (%d): %s - see the tracebacks above.",
                label,
                len(failures),
                _format_label_list(failures),
            )

    # A long run scrolls its configuration report out of view, so repeat the
    # warnings here where someone coming back to a finished run will see them.
    issues.report(repeat=True)

    return (
        len(failed_datasets)
        + len(failed_models)
        + len(failed_explainers)
        + len(failed_metrics)
    )


def _build_model(
    entry: dict, device: str, save_path: Path, inferred: set[str] = frozenset()
) -> ModelBase:
    """
    Construct or reload the model a resolved ``models`` entry names.

    The class comes from :data:`~experiment_runner.lookups.MODELS`, so a
    ``source`` model loaded by the config check is built like a built-in. A
    checkpoint with a config file beside it is rebuilt from that file, and an
    entry ``init_params`` value that contradicts it raises; keys the entry does
    not set are not conflicts. A checkpoint without one is loaded into a model
    built from the entry.

    Parameters
    ----------
    entry : dict
        A resolved ``train_config.models`` entry.
    device : str
        Compute device.
    save_path : Path
        The model's results directory.
    inferred : set of str, optional
        ``init_params`` keys taken from the dataset rather than the entry; a
        conflict on one says the checkpoint belongs to another dataset.

    Returns
    -------
    ModelBase
        The configured model.

    Raises
    ------
    ValueError
        If the entry's ``init_params`` contradict the checkpoint's config file.
    """
    model_class = MODELS[entry["model"].lower()]
    params = entry.get("init_params")
    params = dict_to_args(params, model_class) if params else {}
    if "model_ckpt_path" in entry:
        checkpoint = Path(entry["model_ckpt_path"])
        sidecar = ModelBase.config_path_for(checkpoint)
        has_sidecar = sidecar.is_file()
        model = load_model(
            checkpoint,
            model_class if has_sidecar else model_class(**params),
            device=device,
            save_path=save_path,
        )
        # Read from the file rather than _init_params, which a model built with
        # *args leaves empty.
        recorded = (
            json.loads(sidecar.read_text()).get("init_params") or {}
            if has_sidecar
            else {}
        )
        conflicts = [
            f"the checkpoint was trained with {key}={recorded[key]!r}, this "
            f"dataset has {value!r}"
            if key in inferred
            else f"{key}: {value!r} (checkpoint: {recorded[key]!r})"
            for key, value in params.items()
            if key in recorded and recorded[key] != value
        ]
        if conflicts:
            raise ValueError(
                f"init_params of model {entry['model']!r} contradict "
                f"{sidecar.name}, which the weights were trained with: "
                f"{'; '.join(conflicts)}. Point model_ckpt_path at a checkpoint "
                "trained on this dataset, or set init_params to the checkpoint's "
                "values."
            )
        return model.configure(name=entry["model"])
    model = model_class(**params)
    model.configure(device=device, save_path=save_path, name=entry["model"])
    logger.info("Built %s from the MODELS table (no checkpoint supplied).", model.name)
    return model


def _build_dataset(dataset: dict, cache_dir: Path | None) -> DatasetBase:
    """
    Construct the dataset a resolved ``datasets`` entry names.

    A name in ``SYNTHETIC_DATASETS`` builds that class from its ``init_params``, an
    entry with a ``path`` builds a ``LocalDataset``, anything else a
    ``UcrUeaDataset``. Only the dataset is constructed; nothing is loaded yet.

    Parameters
    ----------
    dataset : dict
        A resolved ``data_config.datasets`` entry.
    cache_dir : Path | None
        Cache root for UCR/UEA downloads.

    Returns
    -------
    DatasetBase
        The unloaded dataset.
    """
    name = dataset["dataset"]
    path = dataset.get("path") or None
    restriction = dict(
        max_samples=dataset.get("max_samples"),
        sample_strategy=dataset["sample_strategy"],
        max_series_length=dataset.get("max_series_length"),
        series_position=dataset["series_position"],
    )
    if name in SYNTHETIC_DATASETS:
        return SYNTHETIC_DATASETS[name](
            name=name,
            **restriction,
            **dataset.get("init_params", {}),
        )
    if path is not None:
        return LocalDataset(
            path,
            name=name,
            layout=dataset["layout"],
            sampling_rate=dataset.get("sampling_rate"),
            **restriction,
        )
    return UcrUeaDataset(
        name,
        cache_dir=cache_dir,
        download=dataset["download"],
        pad_series=dataset["allow_padding"],
        sampling_rate=dataset.get("sampling_rate"),
        **restriction,
    )


def _metric_error_row(
    exc: Exception, what: str, ids: tuple, seed: int, name: str, label: str
) -> dict:
    """
    Log a metric's exception and return its ``error`` row.

    Call it from inside the ``except`` block, so the traceback is logged.

    Parameters
    ----------
    exc : Exception
        The exception the metric raised.
    what : str
        What went wrong, for the log line (``"failed"``, ``"could not be built"``).
    ids : tuple
        ``(dataset_id, model_id, explainer_id, metric_id)`` of the row.
    seed : int
        The metric's seed, recorded on the row.
    name : str
        The metric's configured name, for the log line.
    label : str
        The metric's ``dataset/model/explainer/metric`` label, for the log line.

    Returns
    -------
    dict
        The ``error`` row naming the exception.
    """
    logger.exception(
        "Metric '%s' %s for %s, skipping to the next metric.", name, what, label
    )
    return _result_row(*ids, "error", seed=seed, detail=f"{type(exc).__name__}: {exc}")


def initial_setup(
    config_path: str, debug: bool = False, issues: ConfigIssues | None = None
) -> tuple[dict, logging.Handler]:
    """
    Set up experiment as described in the given configuration file.

    Parameters
    ----------
    config_path : str
        Path to the experiment configuration.
    debug : bool
        Enable debug-level logging.
    issues : ConfigIssues, optional
        Collector for config warnings found here.  Deferring them is what gets
        them into ``experiment.log``, which does not exist yet at this point.

    Returns
    -------
    tuple[dict, logging.Handler]
        The extracted configuration and the run-level log handler, which the
        caller detaches when the run ends.
    """
    _setup_console_logging(debug)

    # Read the experiment configuration
    path = Path(config_path).absolute()
    if path.resolve() == MASTER_CONFIG.resolve():
        err_msg = (
            "master.yaml is the annotated reference for every available option and "
            "the source of default values, not a runnable config. Copy the entries "
            "you need into your own file and run that instead - "
            "experiment_runner/configs/example.yaml is a working starting point."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)

    with open(path) as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            msg = f"Error loading configuration file from:\n{path}"
            e.add_note(msg)
            raise

    # Reject an incomplete config before anything is created on disk.
    validate_user_config(config, issues)

    logger.info("--- Starting setup ---")
    # Generate a folder for the experiment:
    if config.get("results_rel_path") is not None:
        path = Path(config["results_rel_path"]) / config["experiment_name"]
        if Path(path).resolve().exists():
            timestamp = datetime.now(datetime.now().astimezone().tzinfo)
            timestamp = timestamp.strftime("%Y%m%d%H%M%S")
            if Path(path / timestamp).exists():
                logger.error("Could not create results directory!")
                sys.exit(-1)
            logger.warning("Specified directory already exists")
            logger.warning("Creating directory with timestamp")
            path = path.with_name(path.name + f"_{timestamp}" + path.suffix)
        try:
            logger.info("Creating results directory: %s", path)
            path.mkdir(parents=True)
            try:
                config["results_rel_path"] = path.relative_to(Path.cwd())
            except ValueError:
                config["results_rel_path"] = path  # absolute path — keep as-is
        except Exception as error:
            logger.exception("Could not create results directory: %s", error)
            sys.exit(1)

    # Add file logging now that the results directory exists
    run_log = add_file_log(path / "experiment.log")

    return config, run_log


def cli() -> None:
    """
    Parse command-line arguments, run the experiment, and exit.

    The entry point behind ``python -m experiment_runner``. Takes no arguments so
    that :mod:`experiment_runner.__main__` has a single callable to delegate to.

    Raises
    ------
    SystemExit
        Always: 1 if anything failed during the run, 0 otherwise. The failure
        count :func:`main` returns is collapsed to a shell exit status.
    """
    parser = argparse.ArgumentParser(
        prog="python -m experiment_runner",
        description="Run an experiment for time series classification.",
    )
    parser.add_argument(
        "--conf",
        "-c",
        type=str,
        default=str(_HERE / "configs" / "example.yaml"),
        help="Configuration for the experiment run",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug-level logging",
    )
    args = parser.parse_args()

    # Exit non-zero if any dataset failed
    sys.exit(1 if main(args.conf, debug=args.debug) else 0)


if __name__ == "__main__":
    cli()
