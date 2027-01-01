"""Storage of the unit classifier's training data and model.

Everything lives in the user's phy configuration directory, under `unit_classifier/`:

* `datasets/<dataset id>.npz`: the features and labels of the clusters of one curated
  dataset. Saving a dataset again replaces its file.
* `model.joblib` and `model.json`: the model fitted on these files, and its description.
  `model.previous.joblib` is the model that they replaced.
* `settings.json`: the model backend, feature groups and training options to fit.

The dataset files are the source of truth. The model is derived from them and is fitted
again whenever they change, or when it cannot be used with the installed software.

"""

import hashlib
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from phylib.utils import Bunch

from phy.cluster._unit_classifier import (
    BACKENDS,
    CLASSES,
    CORRECTION_WEIGHT,
    DEFAULT_BACKEND,
    DEFAULT_FEATURE_GROUPS,
    TRAINING_OPTIONS,
    UnitClassifier,
    fit_unit_classifier,
    relevant_options,
    resolve_options,
    sklearn_version,
    training_weights,
)
from phy.cluster._unit_features import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    N_CANONICAL_SAMPLES,
    N_FEATURES,
)
from phy.utils.config import phy_config_dir

from ._proposition_io import file_sha256, read_json_mapping, write_json_atomic

logger = logging.getLogger(__name__)

STORE_DIRNAME = 'unit_classifier'
MODEL_FILENAME = 'model.joblib'
MODEL_METADATA_FILENAME = 'model.json'
# The model before the last one, which `model.json` still describes if the writing of a new
# model was interrupted.
PREVIOUS_MODEL_FILENAME = 'model.previous.joblib'
SETTINGS_FILENAME = 'settings.json'

_LABEL_DTYPE = '<U32'


def store_dir(config_dir=None):
    """Return the directory of the unit classifier in a phy configuration directory."""
    return Path(config_dir or phy_config_dir()) / STORE_DIRNAME


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _replace_atomically(path, write):
    """Write a file through a temporary sibling, so that readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(handle)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ------------------------------------------------------------------------------
# Dataset entries
# ------------------------------------------------------------------------------


@dataclass
class DatasetEntry:
    """The clusters of one dataset: features, group, and the suggestion shown for each.

    Attributes
    ----------
    dataset_id : str
    X : array, shape `(n_clusters, N_FEATURES)`
    W : array, shape `(n_clusters, N_CANONICAL_SAMPLES)`
    cluster_ids : array
    labels : array of str
        Group of every cluster. Only clusters in `CLASSES` train the model.
    suggestions : array of str
        Group suggested for the cluster while it was curated, or an empty string.
    confidences : array
        Probability of the suggestion, or NaN.
    bulk_accepted : array of bool
        Whether the group was accepted in bulk and not verified since.
    sorter_labels : array of str
        Label that the sorter gave the cluster (`KSLabel`), or an empty string. Only used
        as a baseline by the benchmark.
    digests : array of str
        Digest of the spikes of every cluster, or an empty string if it was not recorded.
    metadata : dict
        `dataset_path`, `saved_at`, `source`, `model_id`, `description`...

    """

    dataset_id: str
    X: np.ndarray
    W: np.ndarray
    cluster_ids: np.ndarray
    labels: np.ndarray
    suggestions: np.ndarray = None
    confidences: np.ndarray = None
    bulk_accepted: np.ndarray = None
    sorter_labels: np.ndarray = None
    digests: np.ndarray = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.cluster_ids)
        self.X = np.asarray(self.X, dtype=np.float64).reshape((n, N_FEATURES))
        self.W = np.asarray(self.W, dtype=np.float32).reshape((n, N_CANONICAL_SAMPLES))
        self.cluster_ids = np.asarray(self.cluster_ids, dtype=np.int64)
        # A fixed width: a narrower array would silently truncate a value assigned later.
        self.labels = np.asarray(self.labels, dtype=_LABEL_DTYPE).reshape((n,))
        if self.suggestions is None:
            self.suggestions = np.full(n, '')
        if self.confidences is None:
            self.confidences = np.full(n, np.nan)
        if self.bulk_accepted is None:
            self.bulk_accepted = np.zeros(n, dtype=bool)
        if self.sorter_labels is None:
            self.sorter_labels = np.full(n, '')
        if self.digests is None:
            self.digests = np.full(n, '')
        self.digests = np.asarray(self.digests, dtype=_LABEL_DTYPE).reshape((n,))
        self.suggestions = np.asarray(self.suggestions, dtype=_LABEL_DTYPE).reshape((n,))
        self.sorter_labels = np.asarray(self.sorter_labels, dtype=_LABEL_DTYPE).reshape((n,))
        self.confidences = np.asarray(self.confidences, dtype=np.float64).reshape((n,))
        self.bulk_accepted = np.asarray(self.bulk_accepted, dtype=bool).reshape((n,))
        self.metadata = {
            'feature_schema_version': FEATURE_SCHEMA_VERSION,
            'feature_names': list(FEATURE_NAMES),
            **self.metadata,
            'dataset_id': self.dataset_id,
        }

    @property
    def trainable(self):
        """Clusters whose group a person set or verified."""
        return np.isin(self.labels, CLASSES) & ~self.bulk_accepted


def _dataset_path(store, dataset_id):
    return Path(store) / 'datasets' / f'{dataset_id}.npz'


def write_dataset_entry(store, entry):
    """Save the entry of a dataset, replacing the previous entry of this dataset."""
    metadata = {'saved_at': _timestamp(), **entry.metadata}
    path = _dataset_path(store, entry.dataset_id)

    def write(tmp):
        with open(tmp, 'wb') as f:
            np.savez(
                f,
                X=entry.X,
                W=entry.W,
                cluster_ids=entry.cluster_ids,
                labels=entry.labels,
                suggestions=entry.suggestions,
                confidences=entry.confidences,
                bulk_accepted=entry.bulk_accepted,
                sorter_labels=entry.sorter_labels,
                digests=entry.digests,
                metadata=np.array(json.dumps(metadata, sort_keys=True)),
            )

    _replace_atomically(path, write)
    return path


def read_dataset_entry(path):
    """Read a dataset entry. Arrays are loaded without pickle."""
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata']))
        return DatasetEntry(
            dataset_id=metadata['dataset_id'],
            X=data['X'],
            W=data['W'],
            cluster_ids=data['cluster_ids'],
            labels=data['labels'],
            suggestions=data['suggestions'],
            confidences=data['confidences'],
            bulk_accepted=data['bulk_accepted'],
            sorter_labels=data['sorter_labels'],
            # Entries written by earlier versions have none.
            digests=data['digests'] if 'digests' in data.files else None,
            metadata=metadata,
        )


def _stored_entry(store, dataset_id):
    """Return the usable entry of a dataset in a store, or None."""
    path = _dataset_path(store, dataset_id)
    if not path.exists():
        return None
    try:
        entry = read_dataset_entry(path)
    except Exception as e:
        logger.debug('Unit classifier: ignoring the unreadable entry %s (%s).', path.name, e)
        return None
    if entry.metadata.get('feature_schema_version') != FEATURE_SCHEMA_VERSION:
        return None
    return entry


# The arrays of an entry that have one row per cluster.
_ROW_ARRAYS = (
    'cluster_ids',
    'X',
    'W',
    'labels',
    'suggestions',
    'confidences',
    'bulk_accepted',
    'sorter_labels',
    'digests',
)


def keep_stored_rows(store, entry, clusters):
    """Add to an entry the rows that the store already has for some clusters of its dataset,
    whose features could not be computed again.

    `clusters` maps a cluster id to its current `(digest, group, accepted in bulk, sorter
    label)`. A stored row is kept if the cluster still has the same spikes. Rows without a
    digest, from an earlier version, are matched by cluster id, which phy does not reuse, and
    still have no digest: nothing shows that their features are those of the current spikes.
    The suggestion of a row is kept while its group does not change.

    Returns the entry and the number of rows that were kept.

    """
    stored = _stored_entry(store, entry.dataset_id)
    if stored is None:
        return entry, 0
    rows = [
        row
        for row, cluster_id in enumerate(map(int, stored.cluster_ids))
        if cluster_id in clusters and stored.digests[row] in ('', clusters[cluster_id][0])
    ]
    if not rows:
        return entry, 0
    kept = {name: getattr(stored, name)[rows].copy() for name in _ROW_ARRAYS}
    for i, cluster_id in enumerate(map(int, kept['cluster_ids'])):
        _, group, bulk, sorter_label = clusters[cluster_id]
        if kept['labels'][i] != group:
            kept['suggestions'][i], kept['confidences'][i] = '', np.nan
        kept['labels'][i] = group
        kept['bulk_accepted'][i] = bulk
        kept['sorter_labels'][i] = sorter_label
    arrays = {name: np.concatenate([getattr(entry, name), kept[name]]) for name in _ROW_ARRAYS}
    merged = DatasetEntry(dataset_id=entry.dataset_id, metadata=dict(entry.metadata), **arrays)
    return merged, len(rows)


def keep_recorded_suggestions(entry, stored):
    """Give to the clusters of an entry without suggestions, such as one read by
    `classifier-train`, the suggestions that a curation session recorded in a stored entry.

    A suggestion is kept if the cluster has the same spikes (or, if they were not recorded,
    the same features) and the same group. Return the number of suggestions that were kept.

    """
    if stored is None:
        return 0
    rows = {int(cluster_id): row for row, cluster_id in enumerate(stored.cluster_ids)}
    n_kept = 0
    for i, cluster_id in enumerate(map(int, entry.cluster_ids)):
        row = rows.get(cluster_id)
        if row is None or not stored.suggestions[row] or stored.labels[row] != entry.labels[i]:
            continue
        if stored.digests[row] and entry.digests[i]:
            unchanged = stored.digests[row] == entry.digests[i]
        else:
            unchanged = np.allclose(entry.X[i], stored.X[row], equal_nan=True) and np.allclose(
                entry.W[i], stored.W[row]
            )
        if not unchanged:
            continue
        entry.suggestions[i] = stored.suggestions[row]
        entry.confidences[i] = stored.confidences[row]
        n_kept += 1
    if n_kept:
        for name in ('source', 'model_id'):
            if name in stored.metadata:
                entry.metadata[name] = stored.metadata[name]
    return n_kept


def read_dataset_entries(store):
    """Return the usable dataset entries of a store and the reason why the others are not.

    An entry computed with another feature schema is not usable: its features do not mean
    the same thing. Saving the dataset again, or training on it again, replaces it.

    """
    entries, skipped = [], {}
    for path in sorted((Path(store) / 'datasets').glob('*.npz')):
        try:
            entry = read_dataset_entry(path)
        except Exception as e:
            skipped[path.name] = f'unreadable: {e}'
            continue
        version = entry.metadata.get('feature_schema_version')
        if version != FEATURE_SCHEMA_VERSION:
            skipped[path.name] = (
                f'features of schema {version}, this version of phy uses '
                f'{FEATURE_SCHEMA_VERSION}: train on this dataset again'
            )
            continue
        entries.append(entry)
    for name, reason in skipped.items():
        logger.warning('Unit classifier: ignoring training data `%s` (%s).', name, reason)
    return entries, skipped


def store_fingerprint(store):
    """Return a digest of the dataset entries of a store."""
    digest = hashlib.sha256()
    for path in sorted((Path(store) / 'datasets').glob('*.npz')):
        digest.update(path.name.encode())
        digest.update(file_sha256(path).encode())
    return digest.hexdigest()[:16]


def _description_key(description):
    description = description or {}
    return (description.get('sample_rate'), description.get('templates_normalized'))


def training_set(entries, correction_weight=CORRECTION_WEIGHT):
    """Assemble the training set from dataset entries.

    A cluster trains the model if its group is good, mua or noise and was not accepted in
    bulk without being verified since. A group that corrects the suggestion that was shown
    weighs `correction_weight`.

    Returns
    -------
    data : Bunch
        `X`, `W`, `y`, `groups` (the dataset of every cluster), `cluster_ids`,
        `sample_weight`, `suggestions`, `sorter_labels`, and `report`: for every dataset,
        the number of clusters used per group and of those left out.

    """
    X, W, y, groups, suggestions, sorter_labels, report = [], [], [], [], [], [], {}
    cluster_ids = []
    for entry in entries:
        keep = entry.trainable
        X.append(entry.X[keep])
        W.append(entry.W[keep])
        y.append(entry.labels[keep])
        groups.append(np.full(int(np.sum(keep)), entry.dataset_id))
        cluster_ids.append(entry.cluster_ids[keep])
        suggestions.append(entry.suggestions[keep])
        sorter_labels.append(entry.sorter_labels[keep])
        labelled = np.isin(entry.labels, CLASSES)
        report[entry.dataset_id] = {
            'dataset_path': entry.metadata.get('dataset_path'),
            'saved_at': entry.metadata.get('saved_at'),
            'description': entry.metadata.get('description'),
            'n_clusters': int(len(entry.labels)),
            'used': {name: int(np.sum(entry.labels[keep] == name)) for name in CLASSES},
            'not_labelled': int(np.sum(~labelled)) + int(entry.metadata.get('n_not_labelled', 0)),
            'accepted_in_bulk': int(np.sum(labelled & entry.bulk_accepted)),
            'corrections': int(
                np.sum((entry.suggestions[keep] != '') & (entry.suggestions != entry.labels)[keep])
            ),
        }
    if not entries:
        X, W = [np.zeros((0, N_FEATURES))], [np.zeros((0, N_CANONICAL_SAMPLES))]
        y = groups = suggestions = sorter_labels = [np.array([], dtype=str)]
        cluster_ids = [np.array([], dtype=np.int64)]
    y = np.concatenate(y)
    suggestions = np.concatenate(suggestions)
    return Bunch(
        X=np.vstack(X),
        W=np.vstack(W),
        y=y,
        groups=np.concatenate(groups),
        cluster_ids=np.concatenate(cluster_ids),
        suggestions=suggestions,
        sorter_labels=np.concatenate(sorter_labels),
        sample_weight=training_weights(y, suggestions, correction_weight),
        report=report,
    )


# ------------------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------------------


def default_settings():
    """Return the settings of a store where none were chosen."""
    return {
        'backend': DEFAULT_BACKEND,
        'feature_groups': list(DEFAULT_FEATURE_GROUPS),
        'options': resolve_options(),
    }


def settings_key(settings):
    """Return a hashable value that is the same for settings that give the same model: the
    options of the other models are left out."""
    backend = settings.get('backend')
    options = relevant_options(backend, settings.get('options'))
    return backend, tuple(settings.get('feature_groups') or ()), tuple(sorted(options.items()))


def read_settings(store):
    """Return the model backend, feature groups and training options to fit."""
    settings = default_settings()
    try:
        stored = read_json_mapping(Path(store) / SETTINGS_FILENAME, missing_ok=True) or {}
    except (OSError, ValueError) as e:
        logger.warning('Unit classifier: ignoring unreadable settings (%s).', e)
        stored = {}
    if stored.get('backend') in BACKENDS:
        settings['backend'] = stored['backend']
    groups = stored.get('feature_groups')
    if isinstance(groups, list) and groups and set(groups) <= set(FEATURE_GROUPS):
        settings['feature_groups'] = groups
    options = stored.get('options')
    for name, value in options.items() if isinstance(options, dict) else ():
        try:
            settings['options'][name] = TRAINING_OPTIONS[name].validate(value)
        except (KeyError, ValueError):
            logger.warning('Unit classifier: ignoring the invalid setting `%s`.', name)
    return settings


def update_settings(settings, backend=None, feature_groups=None, options=None):
    """Return settings with another model backend, other feature groups, or other values of some
    training options. Invalid ones raise a ValueError."""
    settings = dict(settings)
    if backend is not None:
        if backend not in BACKENDS:
            raise ValueError(f'Unknown backend `{backend}`: use one of {", ".join(BACKENDS)}.')
        settings['backend'] = backend
    if feature_groups is not None:
        unknown = set(feature_groups) - set(FEATURE_GROUPS)
        if unknown or not feature_groups:
            raise ValueError(
                f'The feature groups must be some of {", ".join(FEATURE_GROUPS)}'
                + (f' (unknown: {", ".join(sorted(unknown))}).' if unknown else '.')
            )
        settings['feature_groups'] = [g for g in FEATURE_GROUPS if g in feature_groups]
    settings['options'] = resolve_options({**settings.get('options', {}), **(options or {})})
    return settings


def write_settings(store, backend=None, feature_groups=None, options=None):
    """Change the model backend, the feature groups or some training options to fit."""
    settings = update_settings(read_settings(store), backend, feature_groups, options)
    Path(store).mkdir(parents=True, exist_ok=True)
    write_json_atomic(Path(store) / SETTINGS_FILENAME, settings)
    return settings


# ------------------------------------------------------------------------------
# Model
# ------------------------------------------------------------------------------


def write_classifier(store, classifier):
    """Save a model and its description. The description holds the digest of the model file:
    a model that does not match its description is never loaded."""
    import joblib

    store = Path(store)
    # The model and its description cannot be replaced as one unit. Keep the model that the
    # current description describes until the new description is written.
    described = read_classifier_metadata(store)
    if _model_path(store, described) == store / MODEL_FILENAME:
        _replace_atomically(
            store / PREVIOUS_MODEL_FILENAME,
            lambda tmp: shutil.copyfile(store / MODEL_FILENAME, tmp),
        )
    _replace_atomically(store / MODEL_FILENAME, lambda tmp: joblib.dump(classifier.estimator, tmp))
    metadata = {
        **classifier.metadata,
        'sha256': file_sha256(store / MODEL_FILENAME),
        'trained_at': _timestamp(),
    }
    write_json_atomic(store / MODEL_METADATA_FILENAME, metadata)
    classifier.metadata = metadata
    return metadata


def read_classifier_metadata(store):
    """Return the description of the saved model, or None."""
    try:
        return read_json_mapping(Path(store) / MODEL_METADATA_FILENAME, missing_ok=True)
    except (OSError, ValueError) as e:
        logger.warning('Unit classifier: unreadable model description (%s).', e)
        return None


def _model_path(store, metadata):
    """Return the model file that a description describes, or None."""
    for name in (MODEL_FILENAME, PREVIOUS_MODEL_FILENAME):
        path = Path(store) / name
        if metadata and path.exists() and metadata.get('sha256') == file_sha256(path):
            return path
    return None


def classifier_status(store):
    """Return why the saved model cannot be used as is, or None if it can.

    The model must have been fitted on the current training data, with the current settings
    and feature schema, by the installed version of scikit-learn.

    """
    store = Path(store)
    metadata = read_classifier_metadata(store)
    if metadata is None or not (store / MODEL_FILENAME).exists():
        return 'no model has been trained'
    if metadata.get('feature_schema_version') != FEATURE_SCHEMA_VERSION:
        return 'the model uses another version of the features'
    if metadata.get('sklearn_version') != sklearn_version():
        return (
            f'the model was trained with scikit-learn {metadata.get("sklearn_version")}, '
            f'and scikit-learn {sklearn_version()} is installed'
        )
    if _model_path(store, metadata) is None:
        return 'the model file does not match its description'
    # A model without options was trained before they existed, with their defaults.
    try:
        is_current = settings_key(metadata) == settings_key(read_settings(store))
    except ValueError:
        is_current = False
    if not is_current:
        return 'the model settings changed'
    if metadata.get('store_fingerprint') != store_fingerprint(store):
        return 'the training data changed'
    return None


def read_classifier(store, allow_stale_data=False):
    """Load the saved model.

    Parameters
    ----------
    store : Path
    allow_stale_data : bool
        Whether to load a model that is valid but was fitted before the training data or
        the settings last changed. A session uses such a model while a new one is fitted.

    Returns
    -------
    classifier : UnitClassifier or None
    reason : str or None
        Why there is no usable model.

    """
    import joblib

    reason = classifier_status(store)
    stale = reason in ('the training data changed', 'the model settings changed')
    if reason is not None and not (stale and allow_stale_data):
        return None, reason
    metadata = read_classifier_metadata(store)
    try:
        estimator = joblib.load(_model_path(store, metadata))
    except Exception as e:
        return None, f'the model file could not be loaded: {e}'
    return UnitClassifier(estimator, metadata), None


def fit_from_store(store, settings=None, check=None):
    """Fit the model on the dataset entries of a store and save it.

    Parameters
    ----------
    store : Path
    settings : dict, optional
        Settings to use instead of those of the store. They become those of the store once the
        model is saved: a training that fails or is cancelled changes nothing.
    check : function, optional
        Called between the steps, and last before anything is written. It cancels the training
        by raising an exception.

    Returns
    -------
    classifier : UnitClassifier
    data : Bunch
        The training set, with its per-dataset `report`.

    Raises
    ------
    InsufficientTrainingDataError
        If there are too few labelled clusters. The saved model, if any, is left as is.

    """
    store = Path(store)
    check = check or (lambda: None)
    new_settings = update_settings(default_settings(), **settings) if settings else None
    settings = new_settings or read_settings(store)
    fingerprint = store_fingerprint(store)
    entries, skipped = read_dataset_entries(store)
    data = training_set(entries, settings['options']['correction_weight'])
    check()
    classifier = fit_unit_classifier(
        data.X,
        data.W,
        data.y,
        groups=data.groups,
        sample_weight=data.sample_weight,
        backend=settings['backend'],
        feature_groups=tuple(settings['feature_groups']),
        options=settings['options'],
    )
    check()
    descriptions = sorted(
        {_description_key(entry.metadata.get('description')) for entry in entries},
        key=str,
    )
    classifier.metadata.update(
        store_fingerprint=fingerprint,
        dataset_ids=[entry.dataset_id for entry in entries],
        skipped_entries=skipped,
        descriptions=[list(key) for key in descriptions],
        # Counted here: with a weight of 1, the weights do not tell the corrections.
        n_corrections=sum(report['corrections'] for report in data.report.values()),
    )
    write_classifier(store, classifier)
    if new_settings is not None:
        write_settings(store, **new_settings)
    return classifier, data


def description_mismatch(classifier, description):
    """Return why a model does not apply to a dataset, or None if it does.

    The dataset must have the sampling rate and the kind of templates (normalized or not) of
    a dataset that the model was trained on: amplitude features do not compare otherwise.

    """
    known = {tuple(key) for key in classifier.metadata.get('descriptions', [])}
    if _description_key(description) in known:
        return None
    return (
        f'this dataset (sampling rate {description.get("sample_rate")}, '
        f'{"normalized" if description.get("templates_normalized") else "scaled"} templates) '
        'differs from every dataset that the model was trained on'
    )
