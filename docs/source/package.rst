Package
=======

The xai4tsc package is the importable use case. Install it with pip and use
the public API in your own code, notebooks, or scripts to load datasets, train
classifiers, generate explanations, and evaluate them quantitatively. The
catalogs (``MODELS``, ``EXPLAINERS``, ``METRICS``, ``SYNTHETIC_DATASETS``) list
the built-in components by name for discovery; the API itself takes the
objects.

Installation
------------

.. code-block:: bash

   # editable install from a local clone (not yet published to PyPI)
   pip install -e PATH/TO/XAI4TSC

Getting Started
---------------

The typical workflow follows four steps: load data, train a model, generate
explanations, and evaluate them. The example below shows the full sequence
using a UCR dataset and a built-in model.

Example
-------
.. literalinclude:: ../../examples/getting_started.py
   :language: python

Choosing the best epoch by a score
----------------------------------

By default, early stopping and the kept checkpoint follow the validation loss.
``train_model(monitor=..., mode="max")`` follows a score of the validation
predictions instead, such as macro AUROC. The example below shows how to adapt
scikit-learn metrics to the monitor's arguments for binary, multiclass and
multi-label data, and how to score data outside the validation split.

.. literalinclude:: ../../examples/custom_monitors.py
   :language: python

API Reference
-------------

The package is organised into the following submodules:

- :mod:`xai4tsc.data` — dataset loading and splitting
- :mod:`xai4tsc.models` — model base class and implementations
- :mod:`xai4tsc.xai` — explainer base classes and methods
- :mod:`xai4tsc.evaluation` — evaluation metrics

Key functions
~~~~~~~~~~~~~

The four functions a package user reaches for, in pipeline order. Each is also
re-exported at the top level (e.g. ``from xai4tsc import generate_explanation``)
and from its submodule (e.g. ``from xai4tsc.models import load_model``).

==========================================================  ===============================================================
Function                                                     Purpose
==========================================================  ===============================================================
:func:`~xai4tsc.models.models.load_model`                   Reload a model from a checkpoint.
:func:`~xai4tsc.xai.explain.generate_explanation`           Produce one :class:`~xai4tsc.xai.Explanation` per explained class.
:func:`~xai4tsc.evaluation.evaluate.evaluate`               Score an explanation with an evaluator.
:func:`~xai4tsc.xai.explain.plot_exp`                       Plot an explanation over its data rows, one file per sample.
==========================================================  ===============================================================

Data comes first and has no loader function: construct the dataset class for
the data at hand and call its ``split`` method.

.. code-block:: python

   ds = xai4tsc.UcrUeaDataset("GunPoint", cache_dir="cache/datasets")
   # ds = xai4tsc.LocalDataset("data/my_dataset", name="my_dataset", layout="bct")
   # ds = xai4tsc.SynthMultilabelFreqDataset()
   splits, encoder = ds.split(train_split=0.8, val_split=0.1)

Building and reloading models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To build a **new** model, call its constructor and then
:meth:`~xai4tsc.models.base.ModelBase.configure`:

.. code-block:: python

   model = xai4tsc.FCN(in_channels=1, num_classes=2).configure(
       device="cpu", save_path="results/run_1"
   )

``device`` and ``save_path`` are properties of the machine and the run, not of
the architecture, so they are not constructor arguments. ``configure`` returns
the model, so it chains, and an omitted argument leaves the current value
alone. The methods that write
(:meth:`~xai4tsc.models.base.ModelBase.train_model`,
:meth:`~xai4tsc.models.base.ModelBase.evaluate_model`) raise rather than guess a
destination, so nothing lands in the working directory by accident.

To **reload** a model, use :func:`~xai4tsc.models.models.load_model` with the
checkpoint and the class. It reads the constructor arguments back out of the
``<checkpoint>_config.json`` written beside the checkpoint, so the architecture
does not have to be restated, and raises if the checkpoint was written by
another class:

.. code-block:: python

   model = load_model(
       "results/run_1/FCN_epoch_12.pt",
       xai4tsc.FCN,
       device="cpu",
       save_path="results/run_1",
   )

Pass an instance instead of the class to load the weights into a model you have
built yourself, which is the way to load a checkpoint without a config file:

.. code-block:: python

   model = load_model(path, MyCNN(in_channels=1, num_classes=2))

Built-in components
~~~~~~~~~~~~~~~~~~~~~

These are the concrete classes you select at runtime — by **registry key** in a
YAML config, or in the package API by constructing the class and passing it (or
the instance) to ``load_model``, ``generate_explanation`` or ``evaluate``. The
class is where its parameters and behaviour are
documented. A custom component is a subclass of the matching base class,
passed as an instance; the experiment runner loads one from a source file
named by an entry's ``source`` (``./my_model.py:MyModel``).

**Models** (``xai4tsc.MODELS``)

=============  ==========================================
Registry key   Class
=============  ==========================================
``fcn``        :class:`~xai4tsc.models.models.FCN`
``lenet``      :class:`~xai4tsc.models.models.LeNet`
``resnet``     :class:`~xai4tsc.models.models.ResNet`
``lstm``       :class:`~xai4tsc.models.models.LSTM`
``patchtst``   :class:`~xai4tsc.models.models.PatchTST`
``xlstm``      :class:`~xai4tsc.models.models.XLSTM`
=============  ==========================================

**Explainers** (``xai4tsc.EXPLAINERS``)

===========================  =========================================================================  ============
Registry key                 Class                                                                      Data
===========================  =========================================================================  ============
``integrated_gradients``     :class:`~xai4tsc.xai.feature_attribution.IntegratedGradientsExplainer`     agnostic
``guided_backpropagation``   :class:`~xai4tsc.xai.feature_attribution.GuidedBackpropagationExplainer`   agnostic
``deconvolution``            :class:`~xai4tsc.xai.feature_attribution.DeconvolutionExplainer`           agnostic
``deeplift``                 :class:`~xai4tsc.xai.feature_attribution.DeepLiftExplainer`                agnostic
``occlusion``                :class:`~xai4tsc.xai.feature_attribution.OcclusionExplainer`               agnostic
``tshap``                    :class:`~xai4tsc.xai.feature_attribution.TSHAPExplainer`                   time series
``sign``                     :class:`~xai4tsc.xai.wrappers.SignExplainer`                               as its base
``freqrise``                 :class:`~xai4tsc.xai.freqrise.FreqRISEExplainer`                           time series
``frequency``                :class:`~xai4tsc.xai.explanation_domains.FrequencyExplainer`               time series
``timefrequency``            :class:`~xai4tsc.xai.explanation_domains.TimeFrequencyExplainer`           time series
``random_frequency``         :class:`~xai4tsc.xai.random_baseline.RandomFrequencyExplainer`             time series
``random_timefrequency``     :class:`~xai4tsc.xai.random_baseline.RandomTimeFreqExplainer`              time series
===========================  =========================================================================  ============

**Metrics** (``xai4tsc.METRICS``)

Every ``METRICS`` value is a callable that produces an
:class:`~xai4tsc.evaluation.base.EvaluatorBase`. Most registry keys map to
`Quantus <https://github.com/understandable-machine-intelligence-lab/Quantus>`_ metric
classes (listed in ``xai4tsc.QUANTUS_METRICS``, e.g. ``"Complexity"``,
``"Faithfulness Correlation"``, ``"ROAD"``), adapted by the single
:class:`~xai4tsc.evaluation.base.QuantusEvaluator`, which takes the Quantus class
(``QuantusEvaluator(quantus.Complexity, disable_warnings=True)``); see the Quantus
documentation for those. The xai4tsc-native metrics are:

=========================================  =======================================================================================  ============
Registry key                               Class                                                                                    Data
=========================================  =======================================================================================  ============
``Frequency Perturbation``                 :class:`~xai4tsc.evaluation.frequency_evaluate.FrequencyEvaluator`                       time series
``Time-Frequency Perturbation``            :class:`~xai4tsc.evaluation.timefrequency_perturbation.TimeFrequencyEvaluator`           time series
``Time-Frequency AUC``                     :class:`~xai4tsc.evaluation.timefrequency_auc.TimeFrequencyAUCEvaluator`                 time series
=========================================  =======================================================================================  ============

The Data column is the class's ``data_applicability`` (``xai4tsc.DataType``):
``agnostic`` methods work on any input type, ``time series`` ones only on time
series; it is declared, not enforced.

Data domain
~~~~~~~~~~~

A dataset declares the signal domain its arrays are *expressed in* via
:attr:`xai4tsc.data.DatasetBase.data_domain`, and that is the domain the model
trained on it consumes - the **model-native domain**. It is the time domain for raw
series, which is every dataset shipped here; a dataset of (real-valued) spectra
declares ``"frequency"``. A :class:`~xai4tsc.data.LocalDataset` takes it as a
constructor argument, because only the caller knows what is in the file, while
UCR/UEA data is always raw series and a synthetic dataset declares its own on the
class. Unlike ``layout``, which describes a file and is resolved away at load time,
this one travels: pass it to
:func:`~xai4tsc.xai.generate_explanation` and it lands on
:attr:`xai4tsc.Explanation.data_domain`, where it decides two things.

First, what a plain attributor's explanation domain *is*: relevance is assigned to
the features the model was given, so it comes out in the data's own domain, and
``Integrated_Gradients`` on a spectra-trained model yields a frequency explanation.
Explainers that deliberately change domain (``Frequency``, ``TimeFrequency``,
``FreqRISE``, the ``Random_*`` baselines) set
:attr:`~xai4tsc.xai.ExplainerBase.explains_in_data_domain` to ``False`` and name
their output instead. An explainer instance reports its explanation domain before it
runs, through :meth:`~xai4tsc.xai.ExplainerBase.explanation_domain`; ``FreqRISE``,
which can produce either, answers from its ``domain`` argument.

Second, which explainers can read the data at all:
:attr:`~xai4tsc.xai.ExplainerBase.accepts_data_domains` declares the domains an
explainer can consume (empty means any). The domain-lifting explainers consume
time-domain data only, so pointing one at frequency data is refused rather than
transforming it a second time:
:func:`~xai4tsc.xai.check_explainable` raises
:class:`~xai4tsc.xai.NotExplainableError` for that pairing, and
:func:`~xai4tsc.generate_explanation` calls it first.

Metric domains
~~~~~~~~~~~~~~

Which explanation domains a metric can score is declared on the evaluator, and
:func:`~xai4tsc.evaluation.required_domains_for` is the reader. A metric defined
*for* a domain names it in ``required_domains`` (an empty set means any domain); one
that perturbs the input and re-queries the model instead sets
``requires_native_domain``, which ties it to the **model-native domain** - the domain
the model's inputs live in, :attr:`xai4tsc.Explanation.data_domain`. That is the time
domain for a model trained on raw series and the frequency domain for one trained on
spectra, so these metrics follow the model rather than being fixed to time.

For the Quantus metrics the choice follows from what each one consumes, recorded per Quantus class in
:data:`~xai4tsc.evaluation.quantus_groups.QUANTUS_GROUPS`:

=======================  ===========================  ===  ===========================
Group                    Its own code reads           n    Explanation domain
=======================  ===========================  ===  ===========================
``ATTRIBUTION_ONLY``     ``a_batch``                  3    any
``MODEL_PERTURBATION``   ``x_batch`` + ``model``      16   model-native
``LOCALISATION``         ``x_batch`` + ``s_batch``    6    model-native
``RE_EXPLAIN``           ``+ explain_func``           12   model-native
=======================  ===========================  ===  ===========================

So ``"Complexity"``, ``"Effective Complexity"`` and ``"Sparseness"`` score an
explanation in any domain, including one lifted out of the data's own (the adapter
supplies inputs on the same coefficient grid), while a metric that perturbs the input
needs the explanation in the domain the model predicts in.

The ``RE_EXPLAIN`` metrics re-run the explainer on perturbed or randomised inputs,
so they need a callable rather than just the stored attribution. The adapter builds
one from a deep copy of :attr:`xai4tsc.Explanation.explainer`, the instance that
produced the explanation, which is why the explanation keeps it: a re-explanation
has to use the *same* method with the *same* settings, or the metric measures a
configuration difference instead of the property it claims to. The copy leaves the
stored explainer untouched. :attr:`xai4tsc.Explanation.explainer_call_params` closes the same gap
for options a method takes per call rather than at construction: the adapter
replays them, and the ``explain_func_kwargs`` Quantus itself injects cannot
override them.

Seven metrics across the groups are refused rather than scored, each with its
reason in :data:`~xai4tsc.evaluation.quantus_groups.BLOCKED_BY_BACKEND`. Six of them
index a second spatial axis a ``(B, C, T)`` series does not have - super-pixels,
quadrants, 2-D padding, pixel neighbourhoods - and raise inside the library, so
refusing them replaces an obscure ``IndexError`` with a stated reason. The seventh,
``"Smooth MPRT"``, is the one worth knowing about: it *returns a number*, because it
calls the library's own explain function instead of the one it is given, so without
the entry it would report a plausible score for an explainer it never ran.

Ground-truth localization
~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``LOCALISATION`` metrics and ``Time-Frequency AUC`` compare attributions to a
supplied ground truth (GT); they declare it with
:attr:`~xai4tsc.evaluation.base.EvaluatorBase.requires_ground_truth`. That means
the dataset has to supply the GT, as per-sample metadata. A localization metric
cannot score an explanation none of whose samples has a region for the class it
explains: :func:`~xai4tsc.evaluate` raises
:class:`~xai4tsc.evaluation.evaluate.NotScorableError` with the reason (so does a
metric whose explanation domain or backend does not fit;
:func:`~xai4tsc.evaluation.evaluate.check_scorable` asks up front), and the runner
reports it as ``skipped-no-ground-truth``, per target where it splits one.

A dataset that does know records a list of **regions** under ``ground_truth`` in 
each sample's metadata. A region is **one interval**: ``pos`` and ``len`` define it,
and every other field is a scope that broadcasts over the whole of it.

====================  ================================================================
Field                 Meaning
====================  ================================================================
``pos``, ``len``      The interval, in samples. All a time-domain dataset needs
``channels``          Channels it applies to; omitted means all
``classes``           Classes it discriminates; omitted means all
``freqs``             Components in cycles per series - frequency / time-frequency only
``phases``            Paired with ``freqs``; recorded only
====================  ================================================================

Every field is optional and an omitted one means all, so a time-domain dataset
writes ``{"pos": ..., "len": ...}`` and the classes. A region must still localize
something, and an unrecognized field is an error rather than ignored - a misspelled
``len`` would otherwise read as *no* interval, which means "the whole series", and
quietly widen the mask over the entire sample.

Stored metadata is never rewritten to match this schema:
:meth:`~xai4tsc.evaluation._ground_truth.GroundTruthRegion.from_mapping` is the one
place that parses it, and it accepts the singular ``channel`` / ``freq`` / ``phase``
spellings and the per-class ``{class: [region, ...]}`` mapping alongside the forms
above.

An attribution is always for a class, so it is scored against the evidence for
that class. :attr:`xai4tsc.Explanation.explained_targets` records which class each
attribution explains, and
:func:`~xai4tsc.evaluation._ground_truth.regions_for_class` keeps only the regions
scoped to it; a region that declares no ``classes`` still applies to every class,
which is the right default for a single-label dataset whose sample label already
says which class it is. This matters most for a multi-label dataset: without it
every class would be scored against the union of the sample's regions, so each
class would get an identical mask.

Three consequences worth knowing when reading a score. Quantus requires its masks
to have a single channel, so a region's ``channels`` scope is unioned away on that
path and the score cannot say whether an attribution found the right channel, it
**warns** when that collapse discards something, which needs multivariate ground
truth. Samples with no region for the class in question are **dropped** rather 
than scored: an all-``False`` mask passes Quantus' own guard, which counts array
dimensions rather than elements, and would score 0 like a genuine result.

That dropping has a consequence for ``targets: predicted``: a sample carrying no
evidence for the class the model predicted is excluded, so the scored subset depends
on model accuracy. Use ``targets: label`` when the sample set has to be fixed across
models.

:meth:`~xai4tsc.evaluation.base.QuantusEvaluator.evaluate` also takes
``channel_first``, the axis order of the inputs, which defaults to ``True`` for the
framework's canonical ``(B, C, T)``. It is passed on to the Quantus metric; left
unset there it is inferred from the shape, and the guess is wrong for an input with
more channels than timesteps. Pass it through ``call_params`` when calling
:func:`~xai4tsc.evaluation.evaluate`, or set it under
``evaluation_config.default_settings.call_params`` in a runner config.
``softmax`` likewise follows ``model.output_activation`` unless given in
``call_params``.

.. _reproducing-a-runner-result:

Reproducing a runner result
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A runner result can be replayed with the package alone, from its run folder. The
run's ``experiment.log`` holds the resolved configuration (every setting a result
used, printed at the start of the run) and one line per derived seed::

    Seed for split 'GunPoint' (#1): 3606688131

``#1`` counts the config entries of that name. A seed is derived anew under every
enclosing entry, so the same line, with another value, appears once per dataset,
model or explainer above it. Read each seed where it belongs to one result only:

================================  ===========================================  ==============================================================
Seed                              Read it from                                 Where it goes
================================  ===========================================  ==============================================================
``dataset``                       the dataset's block of ``experiment.log``    reset the global streams (below) before loading the data
``split``                         the dataset's block of ``experiment.log``    ``ds.split(..., rng=resolve_rng(seed))``
``samples``                       the dataset's block of ``experiment.log``    ``generate_explanation(..., prng=resolve_rng(seed))``
``model``                         the result's model log                       ``torch.manual_seed(seed)`` before constructing the model
``training_shuffle``              the result's model log                       ``train_model(..., prng=np.random.default_rng(seed))``
``explainer``                     the result's model log                       the explainer's ``seed``
``metric``                        the ``seed`` column of the result's row      ``evaluate(..., seed=seed)``, after ``np.random.seed(seed)``
================================  ===========================================  ==============================================================

A dataset's block runs from its own ``dataset`` line to the next one. The model
log is ``<dataset>/<model>/<dataset>_<model>.log`` in the run folder and holds only
that model's seeds. The row in ``metrics.csv`` is the only place that names one
metric seed: the log repeats a metric's line under every explainer, and for an
explanation of several classes (a ``target`` of ``"all"`` or a list, or
``"predicted"`` / ``"label"`` on multi-label data) each class is scored with a
seed of its own, derived from the metric seed and recorded only in its row.
:func:`~xai4tsc.generate_explanation` returns one explanation per class, in the
order its docstring gives; the row's ``target`` names the class.

Two stages draw from the process-global streams, which the package never reseeds:
model initialisation draws from torch's, and a Quantus metric that adds noise
draws from numpy's. The runner resets both at every stage boundary (dataset,
model, explainer and metric, each with that stage's seed); a replay that does the
same, as the example below does, cannot miss one.

A synthetic dataset's own ``seed`` parameter, which drives its generation, is a
setting, not a derived seed: read it from the configuration in the log.

.. code-block:: python

    import re
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import quantus as q
    import torch
    from sklearn.preprocessing import LabelEncoder

    from xai4tsc import FCN, QuantusEvaluator, evaluate, generate_explanation
    from xai4tsc import resolve_rng
    from xai4tsc.data import UcrUeaDataset
    from xai4tsc.xai.feature_attribution import TSHAPExplainer

    SEED_LINE = re.compile(r"Seed for (\w+) '(.+?)' \(#(\d+)\): (\d+)")


    def read_seeds(text):
        """Map (kind, name, occurrence) to the seed, for every seed line in text."""
        return {(k, n, int(o)): int(s) for k, n, o, s in SEED_LINE.findall(text)}


    def reset_globals(seed):
        """Reset numpy's and torch's global streams, as the runner does."""
        np.random.seed(seed)
        torch.manual_seed(seed)


    run = Path("results/my_run/test_run_<timestamp>")
    # One block per dataset entry, in config order; GunPoint is the first.
    blocks = (run / "experiment.log").read_text().split("Seed for dataset ")[1:]
    data_seeds = read_seeds("Seed for dataset " + blocks[0])
    model_seeds = read_seeds((run / "GunPoint/FCN/GunPoint_FCN.log").read_text())
    rows = pd.read_csv(run / "metrics.csv")
    row = rows[
        (rows.dataset == "GunPoint")
        & (rows.model == "FCN")
        & (rows.explainer == "TSHAP")
        & (rows.metric == "Avg-Sensitivity")
    ].iloc[0]

    # Data: the split
    reset_globals(data_seeds["dataset", "GunPoint", 1])
    ds = UcrUeaDataset("GunPoint", cache_dir="cache/datasets")
    splits, encoder = ds.split(
        train_split=0.8,
        val_split=0.1,
        encoder=LabelEncoder(),
        rng=resolve_rng(data_seeds["split", "GunPoint", 1]),
    )
    (train_x, train_y, _), (test_x, test_y, _), (val_x, val_y, _) = splits

    # Model: weight initialisation and batch shuffling
    reset_globals(model_seeds["model", "FCN", 1])
    model = FCN(in_channels=1, num_classes=2).configure(
        device="cpu", save_path="replay/model"
    )
    model.train_model(
        (train_x, train_y),
        (val_x, val_y),
        epochs=2,
        batch_size=8,
        loss_func=torch.nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam,
        learn_rate=0.001,
        patience=2,
        save_best=True,
        prng=np.random.default_rng(model_seeds["training_shuffle", "FCN", 1]),
    )

    # Samples and explainer: the explained subset and the explainer's draws
    explainer_seed = model_seeds["explainer", "TSHAP", 1]
    reset_globals(explainer_seed)
    explanation = generate_explanation(
        explainer=TSHAPExplainer(perturb_baseline="gaussian", seed=explainer_seed),
        model=model,
        data=test_x,
        labels=test_y,
        encoder=encoder,
        targets="predicted",
        n_samples=3,
        prng=resolve_rng(data_seeds["samples", "GunPoint", 1]),
        device="cpu",
    )[0]

    # Metric: its own draws, on the explained rows
    metric_seed = int(row.seed)
    reset_globals(metric_seed)
    score = evaluate(
        QuantusEvaluator(q.AvgSensitivity, nr_samples=5),
        model=model,
        explanation=explanation,
        data=test_x[explanation.indices],
        device="cpu",
        seed=metric_seed,
    )

Every argument other than a seed (split fractions, training settings, explainer
and metric parameters, the number of samples) is the one the configuration in
the log shows; the values above are placeholders for them.
``tests/integration/test_runner.py::test_a_logged_result_replays_through_the_whole_pipeline``
runs this replay against a real run and compares every stage bit for bit.

The replay matches the run exactly only on the same device and the same software
versions (torch, CUDA, Quantus). On the CPU it is bit-identical; on a GPU only
with deterministic kernels, which the runner switches on under
``reproducible: true`` and a replay has to switch on the same way, before the
first CUDA operation: set the environment variable
``CUBLAS_WORKSPACE_CONFIG=:4096:8`` (without it cuBLAS raises in deterministic
mode), then ``torch.use_deterministic_algorithms(True, warn_only=True)``
(``warn_only`` as in the runner: an operation with no deterministic version warns
instead of stopping the replay), ``torch.backends.cudnn.deterministic = True`` and
``torch.backends.cudnn.benchmark = False``.

Extending the package
~~~~~~~~~~~~~~~~~~~~~~~

If you want to add a custom dataset, model, explainer or evaluator, subclass the
relevant base class:

- :class:`xai4tsc.data.base.DatasetBase` — subclass to add a dataset
- :class:`xai4tsc.models.base.ModelBase` — subclass to add a model
- :class:`xai4tsc.xai.base.ExplainerBase` — subclass to add an explainer
- :class:`xai4tsc.evaluation.base.EvaluatorBase` — subclass to add a metric

A dataset whose partition is part of the dataset, such as published folds,
overrides :meth:`~xai4tsc.data.base.DatasetBase.split` and builds the splits with
:func:`~xai4tsc.data.handle_missing`, :func:`~xai4tsc.data.fit_label_encoder` and
:func:`~xai4tsc.data.assemble_splits`, so they come out in the same form as the
default split and NaN raises or is imputed as there. Fit the encoder on the labels of all parts together, so a class
missing from one part still gets an index, pass the parts in
``[train, test, val]`` order, and keep the splits and encoder on the instance for
:meth:`~xai4tsc.data.base.DatasetBase.save_splits`. Without
``use_predefined_splits`` the override hands the call to the default split, as
the built-in datasets do, so the fractions a caller passes are not dropped:

.. code-block:: python

   import numpy as np
   from xai4tsc.data import (
       DatasetBase,
       assemble_splits,
       fit_label_encoder,
       handle_missing,
   )

   class FoldDataset(DatasetBase):
       def __init__(self, data, labels, folds):
           super().__init__()
           self.data, self.labels, self.folds = data, labels, folds

       def load(self):
           return self.data, self.labels, None

       def split(self, *args, use_predefined_splits=False, **kwargs):
           if not use_predefined_splits:
               return super().split(*args, **kwargs)
           data, labels, metadata = self.load()
           impute = kwargs.get("impute_missing", False)
           data = handle_missing(data, impute, "Dataset")
           encoder, targets = fit_label_encoder(labels, kwargs.get("encoder"))
           folds = ([1, 2, 3], [5], [4])  # train, test, val
           parts = [np.flatnonzero(np.isin(self.folds, f)) for f in folds]
           self._splits = assemble_splits(data, targets, metadata, parts)
           self._encoder = encoder
           return self._splits, self._encoder

See the full :doc:`autoapi/xai4tsc/index` for complete details.
