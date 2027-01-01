# Unit classifier specification

Status: implemented on the unreleased phy 2.2 branch for Template GUI datasets. Its accuracy
has not been measured: no curated recording was available during development. The default
model and feature groups in section 3 are provisional until `phy classifier-benchmark` has
been run on real curated datasets (section 8).

User documentation: `docs/clustering.md#first-pass-group-suggestions` and
`docs/cli.md#unit-classifier`.

## 1. Purpose

Give every cluster a suggested group (`good`, `mua`, `noise`) from its waveform morphology,
learned from the user's own curated datasets, so that curation becomes verification. The
classifier improves as the user corrects it.

## 2. Decisions

| Topic | Decision |
|---|---|
| Output | `good` / `mua` / `noise`, with a calibrated probability |
| Inputs | Template always; mean raw waveform when raw data exist; several channels and per-cluster statistics allowed; refractoriness optional and off by default |
| Training data | Datasets the user names; every non-unsorted group in them is treated as human-verified |
| Applying a suggestion | Only on a user action. `group` never changes otherwise |
| Learning loop | On Save, the dataset enters a user-level store and the model is fitted again; the next dataset opened uses it |
| Corrections | A group that differs from the suggestion shown weighs 2 (`CORRECTION_WEIGHT`), or the weight that the user sets |
| Bulk acceptance | Marked on disk, excluded from training until verified |
| Dependency | scikit-learn only (`classifier` extra). PyTorch is deferred (section 9) |

This is supervised classification with human-in-the-loop retraining. It is not reinforcement
learning: there is a labelled target and no sequential decision problem.

## 3. Method

### 3.1 Features (`phy/cluster/_unit_features.py`, schema version 1)

Pure NumPy/SciPy, no Qt and no files. `compute_unit_features` takes the cluster's template on
its best channels, the channel positions, the sampling rate and optional raw waveforms, spike
times and spike amplitudes. It returns 39 named values in five groups and a canonical waveform.

| Group | Features |
|---|---|
| `shape` (12) | Peak-channel template: polarity, trough-to-peak, half-width, peak/trough ratios, repolarization and recovery slopes, trough asymmetry, extrema count, baseline and tail RMS, central energy |
| `footprint` (9) | Channel counts above half and a fifth of the peak, second-channel ratio, spatial spread and decay, shape correlation and trough-lag spread across neighbours |
| `raw` (9) | From the mean of sampled raw waveforms: amplitude, SNR, amplitude CV, SD ratio, correlation with the template (peak channel and footprint), durations |
| `scalar` (7) | Template amplitude, log spike count, firing rate, template count, spike-amplitude CV and skew, presence ratio |
| `isolation` (2) | ISI violation fraction and contamination. Not in the default groups |

The canonical waveform is the peak-channel template resampled to 91 samples from -0.75 to
+1.5 ms around its trough at 0.025 ms, with the trough at -1. A missing feature is NaN; a
feature group that cannot be computed (no raw data) is NaN for the whole cluster.

### 3.2 Feature source (`phy/apps/_unit_feature_source.py`)

`UnitFeatureSource(model).features(spike_ids)` is the only place where features are computed
from a dataset. The curation session and the headless commands both call it, with functions of
`(model, spike_ids)` shared with the controller (`phy/apps/_cluster_data.py`), so training and
prediction cannot diverge.

Features depend only on the dataset's files and the cluster's spikes:

- at most 12 channels, ordered by template amplitude;
- raw waveforms of 100 spikes sampled evenly across the cluster, median-subtracted, with a fixed
  150 Hz high-pass. The controller's `_get_mean_waveforms` is not used: its spike count depends
  on the selection and its filter on the GUI's current raw data filter;
- raw features are refused when a requested channel is all zeros.

`description` (`sample_rate`, `templates_normalized`) identifies which datasets are comparable.

### 3.3 Model (`phy/cluster/_unit_classifier.py`, `_unit_classifier_sklearn.py`)

- Default backend `hgb`: `HistGradientBoostingClassifier` on the feature groups `shape`,
  `footprint`, `raw`, `scalar` plus 8 principal components of the canonical waveform. It handles
  NaN natively, so datasets without raw data need no imputation.
- Probabilities are calibrated with `CalibratedClassifierCV` on folds that hold whole datasets
  out (`StratifiedGroupKFold`): sigmoid below 5000 rows, isotonic from 5000. With one dataset the
  folds hold clusters out instead, and the model description says so.
- A group with fewer than 5 rows is not learned; its probability is 0. With fewer than two
  learnable groups no model is fitted (`InsufficientTrainingDataError`).
- Other backends, behind the same interface: `logreg` (linear reference) and `mlp`
  (`MLPClassifier` on features and waveform, the learned-representation challenger).
- Fitting is deterministic for given data, weights and settings; `model_id` is a digest of them.
- `TRAINING_OPTIONS` lists every other setting with its default, its limits and the backends that use
  it. The settings file, the dialog (section 5.3) and the benchmark all read this table. The defaults
  are those of scikit-learn, so a model trained before the options existed is the model of the
  default options, and stays valid.
- `balance` multiplies the weight of a row by the inverse size of its group (`full`) or its square
  root (`partial`). The weights reach the calibration as well: calibrated on the actual frequencies,
  the probabilities would undo the balance. Measured on real curated datasets, most of whose clusters
  were noise: weights that did not reach the calibration changed almost nothing, `partial` raised
  the held-out recall of `good` and lowered its precision by similar amounts, and `full` lowered the
  accuracy a lot.

## 4. Storage (`phy/apps/_classifier_io.py`)

`<config_dir>/unit_classifier/`, by default `~/.phy/unit_classifier/`:

| File | Content |
|---|---|
| `datasets/<dataset_id>.npz` | One `DatasetEntry` per dataset: features `X`, waveforms `W`, cluster ids, groups, the suggestion and confidence shown, the bulk-acceptance flag, the sorter label (only of clusters that are still the sorter's), a digest of the spikes, and metadata (path, description, source, model id, save time). Loaded with `allow_pickle=False` |
| `settings.json` | Backend, feature groups and training options |
| `model.joblib`, `model.json` | Fitted estimator and its description |
| `model.previous.joblib` | The estimator before it, used if writing a new one was interrupted before its description |

- `dataset_id` is a digest of the spike samples and spike templates. Saving a dataset again
  replaces its entry; a copy of a dataset in another directory is the same dataset. Of the
  copies named in one `classifier-train` run, the one with more signs of curation is used.
  `classifier-train` keeps the suggestions recorded for clusters whose spikes and group are
  unchanged.
- **The store is the source of truth; the model is a cache.** `classifier_status` refuses a model
  whose file digest, feature schema, scikit-learn version, settings or training-data
  fingerprint differ from the current ones, and `fit_from_store` rebuilds it. A session is not
  created for a refused model, so nothing rebuilds it on Save: the log tells the user to run
  `phy classifier-train`.
- A curation session accepts a model whose training-data fingerprint is stale: a refit may be
  running, and the previous model is still valid for the datasets it was trained on. With
  threading on, the session also starts a refit, for the next one.
- All files are written through a temporary sibling and renamed.
- The model file is a joblib pickle. It is loaded only from the user's configuration directory
  and only when its SHA-256 matches `model.json`. This is an integrity check, not a security
  boundary against someone who can write both files.

## 5. Curation session (`phy/apps/_classifier.py`, `BaseController`)

`enable_unit_classifier` is `False` on `BaseController` and `True` on `TemplateController`.
`BaseController._set_supervisor` calls `load_unit_classifier_session`, which returns a
`UnitClassifierSession` only if scikit-learn imports, a usable model exists, the dataset has no
column named `pred` or `pred_conf`, and the dataset's description matches a training dataset.
Otherwise the feature is absent; a warning is logged only if a model exists.

- **Columns.** `pred` and `pred_conf` are cluster metrics: sortable, filterable, written to
  `cluster_info.tsv`, never to `cluster_<name>.tsv` (which phylib would reload as an editable
  label).
- **Computation.** Metric functions run for every cluster when the table is built, so they only
  read results. Missing results are queued and computed on the Qt thread in ticks of about
  30 ms scheduled with `QTimer.singleShot`, deferred while the supervisor is busy, then shown
  with `Supervisor.refresh_cluster_metrics`. No worker thread reads the model: phy's readers
  are not known to be thread-safe. With `enable_threading=False` results are computed on demand.
- **Cache.** Features are cached in `<dataset>/.phy/unit_classifier/features.npz`, keyed by
  the extraction parameters, the dataset id and a digest of each cluster's spikes. Predictions
  are not cached: a new model never serves old predictions.
- **Session stability.** The model loaded at open is used until the session ends, unless the user
  trains another one from the dialog (section 5.3).
- **Closing.** Closing the GUI drops the queue (a new GUI around the same controller asks
  again); closing the controller stops the session. Clusters whose features were not computed
  when the dataset was last saved enter the training data at a later save.
- **Failure.** An exception while computing suggestions disables the session and logs once.

### 5.1 Actions (`phy/cluster/supervisor.py`)

- `accept_suggestion` (`alt+a`): selected clusters get their suggestion, whatever their group;
  clears `bulk_accepted` for them.
- `accept_suggestions_above(threshold)` (`:a`): clusters shown in the Cluster View whose group is
  `None` or `unsorted` and whose confidence is at least the threshold get their suggestion, and
  the label `bulk_accepted` is set to the accepted group.
- Both put all their `ClusterMeta.set` calls in one `GlobalHistory` entry: one undo step that
  restores `group` and `bulk_accepted` together. Both are blocked in Merge mode.
- A cluster is unverified exactly when `bulk_accepted == group`. Moving it to another group or
  accepting its suggestion individually verifies it. `bulk_accepted` is an ordinary label:
  saved as `cluster_bulk_accepted.tsv`, reloaded, inherited across merge and split.

### 5.2 Save

`BaseController._on_curation_saved` runs after every save step succeeded and after the
provenance record. Inside its own `try/except` it calls `save_training_entry`, which snapshots
the saved groups, writes the dataset's entry, and fits the model again (in a thread that
touches only store files and that the process waits for before it exits; synchronously in
tests). If suggestions are still being computed, the
remaining clusters are added when the computation ends, with the groups of the snapshot: an
unsaved later change never reaches the training data. Until then, and if the GUI closes before,
the entry keeps the rows that the store had for clusters with the same spikes. A session that
a failure disabled does not write the entry.

Training rows are the clusters with a group in {good, mua, noise} minus unverified bulk
acceptances.

### 5.3 Retraining dialog (`phy/apps/_classifier_dialog.py`)

`attach_classifier_dialog` adds **Retrain classifier** to the menu of the suggestions when
`enable_unit_classifier` is set, with or without a usable model.

- Training data are read and models fitted by a `LatestTask`, on another thread that touches only
  store files. A fit cannot be interrupted: stopping drops its result. `fit_from_store(settings=,
  check=)` calls `check` last before it writes anything, and writes the settings after the model, so
  a training that fails or is stopped leaves the store as it was.
- **Test** is `evaluate_settings`: the benchmark of one configuration, holding whole datasets out.
  Scores are kept for the settings already measured, and dropped when the training data change.
- After a training, `UnitClassifierSession.use_classifier` replaces the model of the session, if it
  applies to the dataset. The suggestions are computed again in ticks, and the table shows the
  previous ones until then.
- `use_classifier` records the replaced suggestion of every cluster with the group it had. While the
  group stays the same, that suggestion is the one written in the training entry: a correction made
  before the retraining still counts as one, and agreement with the new model is not credited to a
  suggestion that was never shown.

## 6. Data-fidelity rules

1. The classifier never writes `spike_clusters.npy`, `cluster_group.tsv` or a sorter file.
   `group` changes only through a user action and the normal Save.
2. Suggestions (`cluster_info.tsv`), unverified acceptances (`cluster_bulk_accepted.tsv`) and
   decisions (`cluster_group.tsv`) are separate on disk.
3. Saving with and without the classifier writes identical `spike_clusters.npy` and
   `cluster_group.tsv` for the same actions.
4. A classifier failure cannot block or alter a curation save or its provenance record.
5. `classifier-train` reads datasets with a model subclass that suppresses phylib's writes on
   load, without a controller: no `.phy/`, no `phy.log`, no `whitening_mat_inv.npy`. A dataset
   without `spike_clusters.npy` is skipped, since phylib would create the file.
6. Training uses only datasets the user names or saves. The report printed per dataset shows
   what indicates human curation; phy cannot distinguish an untouched Kilosort group from a
   confirmed one.
7. The store holds the groups as saved, never unsaved state.

Each rule has a regression test in `phy/apps/tests/test_classifier.py` or
`phy/cluster/tests/test_supervisor.py`.

## 7. Commands

`phy classifier-train [PARAMS_PATH...] [--recursive] [--backend] [--feature-groups]`,
`phy classifier-benchmark [--output]`,
`phy classifier-report [--output] [--no-benchmark] [--benchmark-output]`,
`phy classifier-status`. See `docs/cli.md`.

`--recursive` takes every `params.py` below a directory (`find_params_paths`). Paths are
resolved before anything is written. Released phylib executes `params.py`, so a search must not
open arbitrary files of that name: `extract_dataset_entry` reads a `params.py` only if its
directory holds `spike_clusters.npy`, and directories whose name starts with a dot are not
searched. A dataset that raises while being read is reported and left out; the run goes on.

### 7.1 Report (`phy/apps/_classifier_report.py`)

`report_data(store)` computes every number of the report as plain data; `render_report(data)`
draws them with matplotlib (SVG, no `pyplot`, text as outlines) into one HTML file that also
embeds the data as JSON. The split keeps the numbers testable without reading figures.

Rules:

- Performance figures use only held-out predictions: `benchmark_unit_classifier(...,
  return_predictions=True)` returns, for every cluster, the probabilities of the model fitted
  without its dataset. Agreement inside curation sessions is a separate section and is
  labelled as not being accuracy.
- Every figure states its n; every figure has a table of its values, except the
  two-dimensional view, whose coordinates are in the embedded data.
- Histograms are counts on shared bins between the 1st and 99th percentile, divided by the
  number of clusters of the group that have a value; clusters outside the range or without a
  value are counted in the table. Nothing is smoothed.
- Only the scatter is subsampled (5000 clusters per group, fixed seed), and says so.
- The command writes only its output files.
- Colours: the three groups take the first three slots of a categorical palette checked for
  colour-blind separation between every pair; other marks are one hue or gray.

## 8. Benchmark and open decisions

`benchmark_unit_classifier` cross-validates with whole datasets held out. It reports, per
configuration: accuracy, macro-F1 (pooled and per fold), per-group precision/recall/F1, confusion
matrix, Brier score, a reliability table, and accuracy against coverage at confidence
thresholds. Baselines: majority class, and the sorter's `KSLabel` against the manual groups.
Configurations: the default; peak channel only; without raw data; with isolation; `logreg`;
`mlp`.

Decisions that the report on real data settles:

- whether the default backend and feature groups stay as they are;
- whether the footprint, raw and isolation groups earn their place (ablations);
- whether `pred_conf` is calibrated well enough to recommend a bulk-acceptance threshold;
- whether a learned representation (`mlp` against `hgb`) helps enough to justify section 9.

Known limits:

- Below roughly a hundred labelled clusters the default model is constant.
- Suggestions for a dataset that is in the training data are in-sample.
- Kilosort initializes `cluster_group.tsv` from `KSLabel`, so on untouched sorter output no
  cluster is unsorted and `accept_suggestions_above` changes nothing. Overwriting untouched
  sorter groups would need a reliable way to know that they are untouched.
- Bulk acceptance reaches only rows shown in the Cluster View and has no confirmation dialog;
  it is one undo step and reports its counts.
- The cost of computing features on real recordings has not been measured. Raw waveforms are
  read for every cluster once per dataset, on the Qt thread between events; the feature cache
  makes later sessions immediate. If this makes the first session sluggish, lower
  `_TICK_BUDGET` or move the raw read behind a thread-safe reader.

## 9. Deferred

- A 1D-CNN backend on the canonical waveform (PyTorch). It needs a large change to the
  multi-platform lock file; the `mlp` comparison shows first whether it is warranted.
- Per-rig models. One model serves all datasets with a matching description.
- Applying the classifier in the Kwik and trace GUIs.
