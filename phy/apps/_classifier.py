"""Unit classifier in a curation session and on the command line.

`UnitClassifierSession` gives the clusters of an open dataset a suggested group, and adds
the dataset to the training data when it is saved. The `classifier_*` functions back the
`phy classifier-train`, `classifier-benchmark` and `classifier-status` commands, which read
curated datasets without opening a curation session.

"""

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

from phy.cluster._unit_classifier import (
    CLASSES,
    InsufficientTrainingDataError,
    benchmark_configs,
    benchmark_unit_classifier,
    changed_options,
    format_benchmark,
    sklearn_version,
)
from phy.cluster._unit_features import (
    FEATURE_SCHEMA_VERSION,
    N_CANONICAL_SAMPLES,
    N_FEATURES,
)
from phy.utils._cluster_files import resolve_model_metadata

from ._classifier_io import (
    DatasetEntry,
    _replace_atomically,
    _stored_entry,
    description_mismatch,
    fit_from_store,
    keep_recorded_suggestions,
    keep_stored_rows,
    read_classifier,
    read_classifier_metadata,
    read_dataset_entries,
    read_settings,
    store_dir,
    training_set,
    write_dataset_entry,
    write_settings,
)
from ._classifier_io import classifier_status as model_status
from ._unit_feature_source import (
    MAX_FEATURE_CHANNELS,
    N_RAW_SPIKES,
    UnitFeatureSource,
    dataset_identity,
    spikes_digest,
)
from ._utils import _close_trace_reader

logger = logging.getLogger(__name__)

# Cluster view columns.
SUGGESTION_COLUMN = 'pred'
CONFIDENCE_COLUMN = 'pred_conf'
BULK_ACCEPTED_FIELD = 'bulk_accepted'
SORTER_LABEL_FIELD = 'KSLabel'
PARAMS_FILENAME = 'params.py'

# Seconds spent computing features before giving control back to the GUI.
_TICK_BUDGET = 0.03
# Milliseconds to wait when the GUI is in the middle of an action.
_BUSY_DELAY_MS = 100

_refit_lock = threading.Lock()
_REFIT_THREAD = 'phy-unit-classifier'


def _extraction_key(has_raw):
    """What cached features depend on, besides the spikes of the cluster."""
    return {
        'feature_schema_version': FEATURE_SCHEMA_VERSION,
        'max_feature_channels': MAX_FEATURE_CHANNELS,
        'n_raw_spikes': N_RAW_SPIKES,
        'has_raw': bool(has_raw),
    }


def spikes_per_cluster(spike_clusters):
    """Return `{cluster_id: sorted spike ids}` in one pass over the spikes."""
    spike_clusters = np.asarray(spike_clusters)
    order = np.argsort(spike_clusters, kind='stable')
    cluster_ids, starts = np.unique(spike_clusters[order], return_index=True)
    return {
        int(cluster_id): spikes
        for cluster_id, spikes in zip(cluster_ids, np.split(order, starts[1:]))
    }


def refit_from_store(store):
    """Fit the model again on the training data, unless it is up to date. Never raises."""
    with _refit_lock:
        try:
            if model_status(store) is None:
                return None
            classifier, data = fit_from_store(store)
        except InsufficientTrainingDataError as e:
            logger.info('Unit classifier not trained again: %s', e)
        except Exception:
            logger.warning('Unit classifier: could not train the model again.', exc_info=True)
        else:
            logger.info(
                'Unit classifier trained on %d clusters from %d datasets (model %s).',
                len(data.y),
                len(data.report),
                classifier.model_id,
            )
            return classifier
    return None


def _start_refit(store):
    """Train the model again on another thread, which the process waits for before it exits:
    a model that is not trained before then would be out of date for the next session."""
    threading.Thread(
        target=refit_from_store, args=(store,), name=_REFIT_THREAD, daemon=False
    ).start()


def wait_for_refit():
    """Wait until the model being trained is saved, and say so."""
    threads = [thread for thread in threading.enumerate() if thread.name == _REFIT_THREAD]
    if threads:
        logger.info('Unit classifier: waiting for the model to be trained before exiting.')
    for thread in threads:
        thread.join()


def _sorter_label(sorter, cluster_id, spike_ids, spike_templates, template_counts):
    """Return the sorter's label of a cluster, or an empty string if the cluster is not one
    that the sorter made: all the spikes of a template, under its id. A save rewrites the
    labels of the other clusters with values that phy computes from what was curated."""
    label = sorter.get(cluster_id)
    if (
        not label
        or spike_ids is None
        or not 0 <= cluster_id < len(template_counts)
        or len(spike_ids) != template_counts[cluster_id]
        or np.any(spike_templates[spike_ids] != cluster_id)
    ):
        return ''
    return str(label)


def train_with_settings(store, settings, check=None):
    """Fit the model with new settings, which the store keeps for the next trainings. Return the
    classifier and its training set, as `fit_from_store`."""
    with _refit_lock:
        return fit_from_store(store, settings=settings, check=check)


def evaluate_settings(store, settings, progress=None):
    """Measure settings on datasets held out from training, without changing the store.

    Return the scores of this model, as in the `models` of `benchmark_unit_classifier`, which
    also calls `progress`.

    """
    entries, _ = read_dataset_entries(store)
    data = training_set(entries, settings['options']['correction_weight'])
    config = ('model', settings['backend'], settings['feature_groups'], settings['options'])
    report = benchmark_unit_classifier(
        data.X,
        data.W,
        data.y,
        data.groups,
        sample_weight=data.sample_weight,
        configs=(config,),
        progress=progress,
    )
    return report['models']['model']


# ------------------------------------------------------------------------------
# Curation session
# ------------------------------------------------------------------------------


class UnitClassifierSession:
    """Suggested groups for the clusters of one open dataset.

    The model loaded when the session starts is used until it ends, unless the user asks for
    another one (`use_classifier`): suggestions do not change by themselves while the dataset is
    curated, even though saving trains a new model.

    Features are computed on the GUI thread, a few clusters at a time between GUI events,
    because the model and its raw data readers are not known to be thread-safe. Without an
    event loop (`enable_threading=False`), they are computed when first asked for.

    Parameters
    ----------
    model : TemplateModel
    classifier : UnitClassifier
    store : Path
        Directory of the training data and model.
    cache_dir : Path, optional
        Where to cache the features of this dataset.
    synchronous : bool
        Whether to compute a suggestion as soon as it is asked for.

    """

    def __init__(self, model, classifier, store, cache_dir=None, synchronous=False):
        self.model = model
        self.classifier = classifier
        self.store = Path(store)
        self.synchronous = synchronous
        self.source = UnitFeatureSource(model)
        self.dataset_id = dataset_identity(model)
        self.supervisor = None
        self._cache_path = (
            Path(cache_dir) / 'unit_classifier' / 'features.npz' if cache_dir else None
        )
        # cluster_id => (digest of its spikes, values, waveform), values being None for a
        # cluster without template.
        self._features = {}
        # cluster_id => (group, confidence), or None for a cluster without features.
        self._suggestions = {}
        # cluster_id => (suggestion, group) when another model replaced the one that made the
        # suggestion: what was shown when the group was decided.
        self._replaced = {}
        self._pending = []
        self._scheduled = False
        self._cache_dirty = False
        self._entry_pending = False
        self._saved = None
        # `{cluster_id: spike ids}` of the clusters of the last save.
        self._saved_spikes = {}
        self._closed = False
        self._load_cache()

    # Feature cache
    # -------------------------------------------------------------------------

    def _load_cache(self):
        path = self._cache_path
        if path is None or not path.exists():
            return
        try:
            with np.load(path, allow_pickle=False) as data:
                key = json.loads(str(data['key']))
                expected = {**_extraction_key(self.source.has_raw), 'dataset_id': self.dataset_id}
                if key != expected:
                    return
                for cluster_id, digest, valid, values, waveform in zip(
                    data['cluster_ids'], data['digests'], data['valid'], data['X'], data['W']
                ):
                    self._features[int(cluster_id)] = (
                        str(digest),
                        values if valid else None,
                        waveform if valid else None,
                    )
        except Exception as e:
            logger.debug('Unit classifier: ignoring the feature cache (%s).', e)
            self._features = {}

    def _save_cache(self):
        if self._cache_path is None or not self._cache_dirty:
            return
        cluster_ids = sorted(self._features)
        n = len(cluster_ids)
        X = np.full((n, N_FEATURES), np.nan)
        W = np.zeros((n, N_CANONICAL_SAMPLES), dtype=np.float32)
        valid = np.zeros(n, dtype=bool)
        digests = []
        for row, cluster_id in enumerate(cluster_ids):
            digest, values, waveform = self._features[cluster_id]
            digests.append(digest)
            if values is not None:
                X[row], W[row], valid[row] = values, waveform, True
        key = {**_extraction_key(self.source.has_raw), 'dataset_id': self.dataset_id}

        def write(tmp):
            with open(tmp, 'wb') as f:
                np.savez(
                    f,
                    key=np.array(json.dumps(key, sort_keys=True)),
                    cluster_ids=np.array(cluster_ids, dtype=np.int64),
                    digests=np.array(digests, dtype='<U16'),
                    valid=valid,
                    X=X,
                    W=W,
                )

        try:
            _replace_atomically(self._cache_path, write)
            self._cache_dirty = False
        except OSError as e:
            logger.debug('Unit classifier: could not save the feature cache (%s).', e)

    # Features and suggestions
    # -------------------------------------------------------------------------

    def attach(self, supervisor):
        """Use the live clusters of a supervisor."""
        self.supervisor = supervisor

    def _spike_ids(self, cluster_id):
        return self.supervisor.clustering.spikes_per_cluster.get(cluster_id)

    def _compute_features(self, cluster_id):
        """Return the cached or computed `(values, waveform)` of a cluster, or None."""
        spike_ids = self._spike_ids(cluster_id)
        if spike_ids is None:
            return None
        digest = spikes_digest(spike_ids)
        cached = self._features.get(cluster_id)
        if cached is None or cached[0] != digest:
            features = self.source.features(spike_ids)
            cached = (
                digest,
                features.values if features is not None else None,
                features.waveform if features is not None else None,
            )
            self._features[cluster_id] = cached
            self._cache_dirty = True
        return cached[1:] if cached[1] is not None else None

    def _predict(self, cluster_ids):
        """Compute the suggestion of some clusters."""
        self._predict_from({c: self._compute_features(c) for c in cluster_ids})

    def _predict_from(self, computed_features):
        """Set the suggestion of clusters from their `(values, waveform)` or None, with one
        call to the model."""
        rows, features = [], []
        for cluster_id, computed in computed_features.items():
            if computed is None:
                # A cluster that does not exist now has no result yet: an undo can bring it
                # back, and it is then asked for again.
                if self._spike_ids(cluster_id) is not None:
                    self._suggestions[cluster_id] = None
            else:
                rows.append(cluster_id)
                features.append(computed)
        if rows:
            X = np.vstack([values for values, _ in features])
            W = np.vstack([waveform for _, waveform in features])
            labels, confidences = self.classifier.predict(X, W)
            for cluster_id, label, confidence in zip(rows, labels, confidences):
                self._suggestions[cluster_id] = (str(label), float(confidence))

    def suggestion(self, cluster_id):
        """Return the `(group, confidence)` suggested for a cluster, or None if it has none
        or if it is not computed yet."""
        cluster_id = int(cluster_id)
        if cluster_id not in self._suggestions:
            if self.supervisor is None or self._closed:
                return None
            if self.synchronous:
                self._predict([cluster_id])
            else:
                if cluster_id not in self._pending:
                    self._pending.append(cluster_id)
                self._schedule()
                return None
        return self._suggestions.get(cluster_id)

    def has_result(self, cluster_id):
        """Whether the suggestion of a cluster was computed, even if it has none. It never is
        after a failure disabled the classifier."""
        return int(cluster_id) in self._suggestions

    def use_classifier(self, classifier):
        """Suggest groups with another model from now on.

        Return why the session keeps its model, or None if it takes the new one. The clusters
        whose group does not change afterwards enter the training data with the suggestion of
        the model that was used when the group was decided.

        """
        if self._closed:
            return 'the suggestions of this session were stopped'
        reason = description_mismatch(classifier, self.source.description)
        if reason is not None:
            return reason
        meta = self.supervisor.cluster_meta
        for cluster_id, suggestion in self._suggestions.items():
            group = meta.get('group', cluster_id)
            if cluster_id not in self._replaced or self._replaced[cluster_id][1] != group:
                self._replaced[cluster_id] = (suggestion, group)
        self.classifier = classifier
        self._suggestions.clear()
        cluster_ids = [int(c) for c in self.supervisor.clustering.cluster_ids]
        if self.synchronous:
            self.supervisor.refresh_cluster_metrics(
                cluster_ids, [SUGGESTION_COLUMN, CONFIDENCE_COLUMN]
            )
        else:
            # The table shows the previous suggestions until the new ones are computed.
            self._pending = cluster_ids
            self._schedule()
        return None

    def _suggestion_for_training(self, cluster_id, group):
        """Return whether the suggestion that was shown when a cluster got its group is known,
        and this suggestion."""
        suggestion, replaced_group = self._replaced.get(cluster_id, (None, None))
        if replaced_group == group:
            return True, suggestion
        if self.synchronous and cluster_id not in self._suggestions:
            self.suggestion(cluster_id)
        return cluster_id in self._suggestions, self._suggestions.get(cluster_id)

    def suggested_group(self, cluster_id):
        """Cluster metric: the suggested group."""
        suggestion = self.suggestion(cluster_id)
        return suggestion[0] if suggestion else None

    def confidence(self, cluster_id):
        """Cluster metric: the probability of the suggested group."""
        suggestion = self.suggestion(cluster_id)
        return round(suggestion[1], 3) if suggestion else None

    # Incremental computation
    # -------------------------------------------------------------------------

    def _schedule(self, delay=0):
        if self._scheduled or self._closed:
            return
        from phy.gui.qt import QTimer

        self._scheduled = True
        QTimer.singleShot(delay, self._tick)

    def _is_gui_busy(self):
        supervisor = self.supervisor
        task_logger = getattr(supervisor, 'task_logger', None)
        # A merge preview hides the clusters it shows as merged until its key is released.
        clustering = getattr(supervisor, 'clustering', None)
        return bool(
            getattr(supervisor, '_is_busy', False)
            or getattr(task_logger, '_processing', False)
            or getattr(clustering, 'merge_preview', None) is not None
        )

    def _tick(self):
        """Compute the suggestions of a few pending clusters and show them."""
        self._scheduled = False
        if self._closed or not self._pending:
            return
        if self._is_gui_busy():
            self._schedule(_BUSY_DELAY_MS)
            return
        start = time.monotonic()
        computed = {}
        try:
            while self._pending and time.monotonic() - start < _TICK_BUDGET:
                cluster_id = self._pending.pop(0)
                computed[cluster_id] = self._compute_features(cluster_id)
            self._predict_from(computed)
            self.supervisor.refresh_cluster_metrics(
                list(computed), [SUGGESTION_COLUMN, CONFIDENCE_COLUMN]
            )
        except Exception:
            # A failure must not come back at every GUI event.
            logger.warning('Unit classifier disabled: could not compute suggestions.', exc_info=1)
            self._pending.clear()
            self._closed = True
            return
        if self._pending:
            self._schedule()
        else:
            self._save_cache()
            if self._entry_pending:
                self._write_training_entry()

    # Saving
    # -------------------------------------------------------------------------

    def _saved_groups(self):
        """Return `{cluster_id: (group, accepted in bulk and not verified)}` for the clusters
        that have a group now, and the number of clusters that have none."""
        supervisor = self.supervisor
        meta = supervisor.cluster_meta
        has_bulk = BULK_ACCEPTED_FIELD in meta.fields
        groups = {}
        n_not_labelled = 0
        for cluster_id in map(int, supervisor.clustering.cluster_ids):
            group = meta.get('group', cluster_id)
            if group not in CLASSES:
                n_not_labelled += 1
                continue
            bulk = has_bulk and meta.get(BULK_ACCEPTED_FIELD, cluster_id) == group
            groups[cluster_id] = (group, bool(bulk))
        return groups, n_not_labelled

    def training_entry(self, saved=None):
        """Return the `DatasetEntry` of the clusters that have a group and whose features
        are computed, and the number of clusters with a group whose features are not.

        `saved` is the result of `_saved_groups()` at the time of a save; by default, the
        groups as they are now.

        """
        groups, n_not_labelled = saved if saved is not None else self._saved_groups()
        spikes = (
            self._saved_spikes if saved is not None else {c: self._spike_ids(c) for c in groups}
        )
        spike_templates = np.asarray(self.model.spike_templates)
        sorter = self.model.metadata.get(SORTER_LABEL_FIELD, {})
        rows = []
        n_missing = 0
        for cluster_id, (group, bulk) in groups.items():
            is_known, suggestion = self._suggestion_for_training(cluster_id, group)
            cached = self._features.get(cluster_id)
            if not is_known or cached is None:
                n_missing += 1
                continue
            if cached[1] is None:
                continue
            rows.append(
                (
                    cluster_id,
                    cached[1],
                    cached[2],
                    group,
                    suggestion[0] if suggestion else '',
                    suggestion[1] if suggestion else np.nan,
                    bulk,
                    _sorter_label(
                        sorter,
                        cluster_id,
                        spikes.get(cluster_id),
                        spike_templates,
                        self.source.totals.counts,
                    ),
                    cached[0],
                )
            )
        columns = list(zip(*rows)) if rows else [[]] * 9
        entry = DatasetEntry(
            dataset_id=self.dataset_id,
            cluster_ids=columns[0],
            X=np.array(columns[1], dtype=np.float64).reshape((len(rows), N_FEATURES)),
            W=np.array(columns[2], dtype=np.float32).reshape((len(rows), N_CANONICAL_SAMPLES)),
            labels=columns[3],
            suggestions=columns[4],
            confidences=columns[5],
            bulk_accepted=columns[6],
            sorter_labels=columns[7],
            digests=columns[8],
            metadata={
                'dataset_path': str(self.model.dir_path),
                'description': self.source.description,
                'source': 'curation session',
                'model_id': self.classifier.model_id,
                'has_raw': self.source.has_raw,
                'n_not_labelled': n_not_labelled,
            },
        )
        return entry, n_missing

    def save_training_entry(self):
        """Add this dataset, as it was just saved, to the training data, and train the model
        again.

        Called after the curation was saved. If suggestions are still being computed, the
        clusters that have theirs are added now and the others when the computation ends,
        with the groups that were saved: later changes that are not saved are not added.
        Until then, and if the GUI closes before, the training data keep what they had for
        these clusters. They are left as they are after a failure disabled the session.

        """
        if self._closed:
            logger.warning(
                'Unit classifier: this dataset was not added to the training data, as the '
                'suggestions of this session were stopped. Open it again to add it.'
            )
            return
        self._saved = self._saved_groups()
        self._saved_spikes = {c: self._spike_ids(c) for c in self._saved[0]}
        self._write_training_entry()

    def _keep_stored_rows(self, entry):
        """Keep the stored rows of the saved clusters that are not in a new entry."""
        present = set(map(int, entry.cluster_ids))
        sorter = self.model.metadata.get(SORTER_LABEL_FIELD, {})
        spike_templates = np.asarray(self.model.spike_templates)
        missing = {}
        for cluster_id, (group, bulk) in self._saved[0].items():
            spike_ids = self._saved_spikes.get(cluster_id)
            if cluster_id in present or spike_ids is None:
                continue
            label = _sorter_label(
                sorter, cluster_id, spike_ids, spike_templates, self.source.totals.counts
            )
            missing[cluster_id] = (spikes_digest(spike_ids), group, bulk, label)
        return keep_stored_rows(self.store, entry, missing)

    def _write_training_entry(self):
        entry, n_missing = self.training_entry(self._saved)
        self._entry_pending = n_missing > 0 and bool(self._pending)
        n_kept = 0
        if n_missing:
            # Never replace rows of the store by nothing.
            entry, n_kept = self._keep_stored_rows(entry)
            n_missing = max(n_missing - n_kept, 0)
        write_dataset_entry(self.store, entry)
        self._save_cache()
        logger.info(
            'Unit classifier: saved %d labelled clusters of this dataset as training data%s.',
            len(entry.labels),
            f' ({n_missing} more when their features are computed)'
            if self._entry_pending and n_missing
            else '',
        )
        if self.synchronous:
            refit_from_store(self.store)
        else:
            _start_refit(self.store)

    def pause(self):
        """Stop computing the suggestions that were asked for, as when the GUI closes: its
        tables can no longer show them. A new GUI asks for them again."""
        self._pending.clear()
        self._save_cache()

    def close(self):
        """Stop computing suggestions for good and save the feature cache."""
        self._closed = True
        self.pause()


def has_unit_classifier(config_dir=None):
    """Whether a model was trained, usable or not."""
    try:
        return read_classifier_metadata(store_dir(config_dir)) is not None
    except Exception:
        return True


def load_unit_classifier_session(model, config_dir=None, cache_dir=None, synchronous=False):
    """Return the unit classifier session of a dataset, or None with the reason why the
    classifier is not used.

    The classifier is used when scikit-learn is installed, a model has been trained, and the
    model applies to this dataset.

    """
    store = store_dir(config_dir)
    try:
        sklearn_version()
        classifier, reason = read_classifier(store, allow_stale_data=True)
    except ImportError as e:
        return None, str(e)
    if classifier is None:
        if has_unit_classifier(config_dir):
            reason += '; run `phy classifier-train` to train the model again'
        return None, reason
    taken = {SUGGESTION_COLUMN, CONFIDENCE_COLUMN} & set(getattr(model, 'metadata', {}))
    if taken:
        return None, f'the dataset already has a column named `{sorted(taken)[0]}`'
    session = UnitClassifierSession(
        model, classifier, store, cache_dir=cache_dir, synchronous=synchronous
    )
    reason = description_mismatch(classifier, session.source.description)
    if reason is not None:
        return None, reason
    # The model was fitted before the last change of the training data or of the settings,
    # and no training may be left running: an earlier one can have been interrupted.
    if not synchronous and model_status(store) is not None:
        logger.info('Unit classifier: the model is out of date, training it again.')
        _start_refit(store)
    return session, None


# ------------------------------------------------------------------------------
# Headless commands
# ------------------------------------------------------------------------------


def _curation_report(model, groups, sorter):
    """What tells whether a dataset was curated by a person."""
    dir_path = Path(model.dir_path)
    cluster_ids = np.unique(model.spike_clusters)
    labels = {int(c): groups.get(int(c)) for c in cluster_ids}
    compared = [c for c in labels if labels[c] in CLASSES and sorter.get(c)]
    return {
        'n_clusters': int(len(cluster_ids)),
        'groups': {name: sum(value == name for value in labels.values()) for name in CLASSES},
        'no_group': sum(value not in CLASSES for value in labels.values()),
        'sorter_labels_compared': len(compared),
        'same_as_sorter_label': sum(labels[c] == sorter[c] for c in compared),
        'has_curation_history': (dir_path / 'phy_curation_history.jsonl').exists(),
        'clusters_changed': bool(
            np.any(np.asarray(model.spike_clusters) != np.asarray(model.spike_templates))
        ),
    }


def _looks_uncurated(report):
    """Whether nothing shows that a person changed the sorter's output."""
    return (
        report['sorter_labels_compared'] > 0
        and report['same_as_sorter_label'] == report['sorter_labels_compared']
        and not report['groups']['noise']
        and not report['has_curation_history']
        and not report['clusters_changed']
    )


def _has_spike_clusters(dir_path):
    """Whether a dataset has cluster assignments of its own."""
    return (dir_path / 'spike_clusters.npy').exists() or any(dir_path.glob('spikes.clusters*.npy'))


def _load_model_read_only(params_path, allow_python_execution=False):
    """Load a dataset without writing anything in its directory."""
    from phylib.io.model import get_template_params

    from phy.utils._read_only_model import ReadOnlyTemplateModel

    from ._config import _config_execution_kwargs

    params = get_template_params(
        params_path, **_config_execution_kwargs(get_template_params, allow_python_execution)
    )
    model = ReadOnlyTemplateModel(**params)
    resolve_model_metadata(model)
    return model


def extract_dataset_entry(params_path, allow_python_execution=False):
    """Compute the training entry of a curated dataset from its files.

    The dataset is read without a curation session and without phylib's writes on load, so
    nothing is created, logged or cached in its directory.

    Returns
    -------
    entry : DatasetEntry or None
    report : dict
        Counts of the groups and what shows that the dataset was curated, with a `skipped`
        reason if there is no entry.

    """
    params_path = Path(params_path)
    # phylib creates `spike_clusters.npy` when it is missing. A dataset without it was
    # never opened, let alone curated: leave it untouched.
    if not _has_spike_clusters(params_path.parent):
        return None, {'skipped': 'no spike_clusters.npy: the dataset was never opened in phy'}
    model = _load_model_read_only(params_path, allow_python_execution=allow_python_execution)
    try:
        groups = {int(c): v for c, v in model.metadata.get('group', {}).items()}
        accepted = {int(c): v for c, v in model.metadata.get(BULK_ACCEPTED_FIELD, {}).items()}
        sorter = {int(c): v for c, v in model.metadata.get(SORTER_LABEL_FIELD, {}).items()}
        report = _curation_report(model, groups, sorter)
        report['looks_uncurated'] = _looks_uncurated(report)
        clusters = spikes_per_cluster(model.spike_clusters)
        labelled = [c for c in clusters if groups.get(c) in CLASSES]
        if not labelled:
            report['skipped'] = 'no cluster has a good, mua or noise group'
            return None, report
        source = UnitFeatureSource(model)
        rows = []
        for cluster_id in labelled:
            features = source.features(clusters[cluster_id])
            if features is not None:
                rows.append((cluster_id, features.values, features.waveform))
        spike_templates = np.asarray(model.spike_templates)
        if not rows:
            report['skipped'] = 'no labelled cluster has a template'
            return None, report
        cluster_ids = [row[0] for row in rows]
        entry = DatasetEntry(
            dataset_id=dataset_identity(model),
            cluster_ids=cluster_ids,
            X=np.vstack([row[1] for row in rows]),
            W=np.vstack([row[2] for row in rows]),
            labels=[groups[c] for c in cluster_ids],
            bulk_accepted=[accepted.get(c) == groups[c] for c in cluster_ids],
            sorter_labels=[
                _sorter_label(sorter, c, clusters[c], spike_templates, source.totals.counts)
                for c in cluster_ids
            ],
            digests=[spikes_digest(clusters[c]) for c in cluster_ids],
            metadata={
                'dataset_path': str(Path(model.dir_path)),
                'description': source.description,
                'source': 'classifier-train',
                'has_raw': source.has_raw,
                'n_not_labelled': report['no_group'],
                'curation_report': report,
            },
        )
        return entry, report
    finally:
        # `model.close()` leaves the raw data mapped: an open file cannot be moved or
        # deleted on Windows.
        _close_trace_reader(getattr(model, 'traces', None))
        model.close()


def _format_curation_report(path, report):
    groups = ', '.join(f'{report["groups"][name]} {name}' for name in CLASSES)
    line = f'{path}: {groups}, {report["no_group"]} without group'
    if report['sorter_labels_compared']:
        line += (
            f'; {report["same_as_sorter_label"]} of {report["sorter_labels_compared"]} '
            f'groups equal to {SORTER_LABEL_FIELD}'
        )
    line += f'; curation history {"present" if report["has_curation_history"] else "absent"}'
    return line


def _curation_signs(report):
    """What orders two copies of a dataset: the greater, the surer that a person curated it."""
    return (
        not report['looks_uncurated'],
        report['has_curation_history'],
        report['clusters_changed'],
        report['sorter_labels_compared'] - report['same_as_sorter_label'],
        report['groups']['noise'],
    )


def find_params_paths(paths, recursive=False, echo=None):
    """Return the `params.py` files that some paths name.

    A path is a `params.py` file or, if `recursive`, a directory: every `params.py` below
    it is taken, except in directories whose name starts with a dot. No file is opened.
    A dataset named twice is returned once.

    """
    found = []
    for path in map(Path, paths):
        if not path.is_dir():
            found.append(path)
            continue
        if not recursive:
            raise ValueError(
                f'{path} is a directory. Name the params.py file of a dataset, or use '
                f'--recursive to take every {PARAMS_FILENAME} below the directory.'
            )
        below = [
            p
            for p in sorted(path.rglob(PARAMS_FILENAME))
            if p.is_file() and not any(part.startswith('.') for part in p.relative_to(path).parts)
        ]
        if not below:
            raise ValueError(f'No {PARAMS_FILENAME} file under {path}.')
        if echo is not None:
            echo(f'Found {len(below)} {PARAMS_FILENAME} files under {path}.')
        found.extend(below)
    unique = {}
    for path in found:
        unique.setdefault(path.resolve(), path)
    return list(unique.values())


def classifier_train(
    params_paths=(),
    config_dir=None,
    backend=None,
    feature_groups=None,
    allow_python_execution=False,
    recursive=False,
    echo=print,
):
    """Add curated datasets to the training data and train the model.

    `params_paths` are `params.py` files and, if `recursive`, directories in which to look
    for them. A dataset that cannot be read is reported and left out; the others are used.

    Returns the trained `UnitClassifier`, or None if there are too few labelled clusters.

    """
    sklearn_version()
    store = store_dir(config_dir)
    # Before anything is written: a wrong path changes nothing.
    params_paths = find_params_paths(params_paths, recursive=recursive, echo=echo)
    if backend is not None or feature_groups is not None:
        write_settings(store, backend=backend, feature_groups=feature_groups)
    n_skipped = 0
    failed = []
    # dataset id => (params path, report) of the copy that is used.
    added = {}
    # dataset id => the entry that the store had before this run.
    previous = {}
    for params_path in params_paths:
        try:
            entry, report = extract_dataset_entry(
                params_path, allow_python_execution=allow_python_execution
            )
        except Exception as e:
            logger.debug('Could not read %s.', params_path, exc_info=True)
            failed.append(f'{params_path}: {type(e).__name__}: {e}')
            echo(f'{params_path}: NOT READ ({type(e).__name__}: {e}).')
            continue
        if entry is None:
            n_skipped += 1
            echo(f'{params_path}: skipped ({report["skipped"]}).')
            continue
        echo(_format_curation_report(params_path, report))
        if np.any(entry.bulk_accepted):
            echo(
                f'  {int(np.sum(entry.bulk_accepted))} groups accepted in bulk and not '
                'verified since are not used.'
            )
        if entry.dataset_id in added:
            # Copies of a dataset share one entry: a copy made before curation must not
            # replace the curated one.
            other_path, other_report = added[entry.dataset_id]
            signs, other_signs = _curation_signs(report), _curation_signs(other_report)
            used = params_path if signs > other_signs else other_path
            why = (
                'it shows more signs of curation'
                if signs != other_signs
                else 'neither shows more signs of curation, so the first one: name only the '
                'one to use to choose'
            )
            echo(
                f'  SAME DATASET: {params_path} and {other_path} have the same spikes and '
                f'templates, and only one can be in the training data. Used: {used} ({why}).'
            )
            if used != params_path:
                continue
        else:
            previous[entry.dataset_id] = _stored_entry(store, entry.dataset_id)
        added[entry.dataset_id] = (params_path, report)
        keep_recorded_suggestions(entry, previous[entry.dataset_id])
        write_dataset_entry(store, entry)
    for dataset_id, (params_path, report) in added.items():
        if report['looks_uncurated']:
            echo(
                f'{params_path}:\n'
                '  WARNING: every group equals the sorter label, there is no noise cluster '
                'and no curation history. If nobody curated this dataset, its groups are '
                f"the sorter's, not a person's: remove {dataset_id}.npz from "
                f'{store / "datasets"} and train again.'
            )
    if params_paths:
        echo(
            f'{len(added)} datasets added or replaced, {n_skipped} skipped, '
            f'{len(failed)} could not be read.'
        )
    if failed:
        echo('Not read, and so not in the training data unless an earlier run added them:')
        for line in failed:
            echo(f'  {line}')
    entries, skipped = read_dataset_entries(store)
    data = training_set(entries)
    counts = ', '.join(f'{int(np.sum(data.y == name))} {name}' for name in CLASSES)
    echo(f'Training data: {len(data.y)} clusters from {len(entries)} datasets ({counts}).')
    for name, reason in skipped.items():
        echo(f'  ignored {name}: {reason}.')
    try:
        classifier, _ = fit_from_store(store)
    except InsufficientTrainingDataError as e:
        echo(f'No model trained: {e}')
        return None
    metadata = classifier.metadata
    echo(
        f'Trained model {classifier.model_id} ({metadata["backend"]}; features: '
        f'{", ".join(metadata["feature_groups"])}; calibration: {metadata["calibration"]}).'
    )
    echo(f'Saved in {store}.')
    return classifier


def benchmark_training_set(data, settings=None, return_predictions=False, progress=None):
    """Benchmark the classifier on a training set, as `training_set` returns it, against the
    sorter's labels when the datasets have them. The model that `settings` select is measured
    with the others."""
    baselines = {}
    if np.any(data.sorter_labels != ''):
        baselines[SORTER_LABEL_FIELD] = data.sorter_labels
    result = benchmark_unit_classifier(
        data.X,
        data.W,
        data.y,
        data.groups,
        sample_weight=data.sample_weight,
        baselines=baselines,
        configs=benchmark_configs(settings),
        return_predictions=return_predictions,
        progress=progress,
    )
    report = result[0] if return_predictions else result
    report['datasets'] = data.report
    return result


def classifier_benchmark(config_dir=None, output=None, echo=print):
    """Benchmark the classifier on the training data, holding whole datasets out.

    Returns the report, also written as JSON to `output` if given.

    """
    sklearn_version()
    store = store_dir(config_dir)
    entries, _ = read_dataset_entries(store)
    settings = read_settings(store)
    data = training_set(entries, settings['options']['correction_weight'])
    report = benchmark_training_set(data, settings=settings, progress=echo)
    echo(format_benchmark(report))
    if output is not None:
        Path(output).write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        echo(f'Report written to {output}.')
    return report


def format_settings(settings):
    """Return the settings of the model as text, with the options that were changed."""
    text = f'{settings["backend"]}; features: {", ".join(settings["feature_groups"])}'
    changed = changed_options(settings['backend'], settings.get('options'))
    if changed:
        text += '; options: ' + ', '.join(f'{name} {value}' for name, value in changed.items())
    return text


def classifier_status(config_dir=None, echo=print):
    """Describe the training data and the model."""
    store = store_dir(config_dir)
    echo(f'Unit classifier directory: {store}')
    entries, skipped = read_dataset_entries(store)
    data = training_set(entries)
    counts = ', '.join(f'{int(np.sum(data.y == name))} {name}' for name in CLASSES)
    echo(f'Training data: {len(data.y)} clusters from {len(entries)} datasets ({counts}).')
    for dataset_id, report in data.report.items():
        used = ', '.join(f'{report["used"][name]} {name}' for name in CLASSES)
        echo(
            f'  {dataset_id}  {report["dataset_path"]}  saved {report["saved_at"]}: {used}; '
            f'{report["corrections"]} corrected suggestions; '
            f'{report["accepted_in_bulk"]} accepted in bulk, not used'
        )
    for name, reason in skipped.items():
        echo(f'  ignored {name}: {reason}.')
    echo(f'Settings: {format_settings(read_settings(store))}.')
    metadata = read_classifier_metadata(store)
    if metadata is None:
        echo('Model: none. Train one with `phy classifier-train`.')
        return
    echo(
        f'Model {metadata.get("model_id")}: trained {metadata.get("trained_at")} on '
        f'{sum(metadata.get("n_rows", {}).values())} clusters from '
        f'{metadata.get("n_datasets")} datasets; calibration: {metadata.get("calibration")}.'
    )
    try:
        reason = model_status(store)
    except ImportError as e:
        reason = str(e)
    echo('Model status: ' + ('up to date.' if reason is None else f'not usable as is: {reason}.'))
