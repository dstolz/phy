"""Storage of the unit classifier's training data and model.

Everything lives in the user's phy configuration directory, under `unit_classifier/`:

* `datasets/<dataset id>.npz`: the features and labels of the clusters of one curated
  dataset. Saving a dataset again replaces its file.
* `model.joblib` and `model.json`: the model fitted on these files, and its description.
* `settings.json`: the model backend and feature groups to fit.

The dataset files are the source of truth. The model is derived from them and is fitted
again whenever they change, or when it cannot be used with the installed software.

"""

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from phylib.utils import Bunch

from phy.cluster._unit_classifier import (
    BACKENDS,
    CLASSES,
    DEFAULT_BACKEND,
    DEFAULT_FEATURE_GROUPS,
    UnitClassifier,
    fit_unit_classifier,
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
            metadata=metadata,
        )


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


def training_set(entries):
    """Assemble the training set from dataset entries.

    A cluster trains the model if its group is good, mua or noise and was not accepted in
    bulk without being verified since.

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
        sample_weight=training_weights(y, suggestions),
        report=report,
    )


# ------------------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------------------


def read_settings(store):
    """Return the model backend and feature groups to fit."""
    settings = {'backend': DEFAULT_BACKEND, 'feature_groups': list(DEFAULT_FEATURE_GROUPS)}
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
    return settings


def write_settings(store, backend=None, feature_groups=None):
    """Change the model backend or feature groups to fit."""
    settings = read_settings(store)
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
    if metadata.get('sha256') != file_sha256(store / MODEL_FILENAME):
        return 'the model file does not match its description'
    settings = read_settings(store)
    if (metadata.get('backend'), metadata.get('feature_groups')) != (
        settings['backend'],
        settings['feature_groups'],
    ):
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
    try:
        estimator = joblib.load(Path(store) / MODEL_FILENAME)
    except Exception as e:
        return None, f'the model file could not be loaded: {e}'
    return UnitClassifier(estimator, read_classifier_metadata(store)), None


def fit_from_store(store):
    """Fit the model on the dataset entries of a store and save it.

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
    fingerprint = store_fingerprint(store)
    entries, skipped = read_dataset_entries(store)
    data = training_set(entries)
    settings = read_settings(store)
    classifier = fit_unit_classifier(
        data.X,
        data.W,
        data.y,
        groups=data.groups,
        sample_weight=data.sample_weight,
        backend=settings['backend'],
        feature_groups=tuple(settings['feature_groups']),
    )
    descriptions = sorted(
        {_description_key(entry.metadata.get('description')) for entry in entries},
        key=str,
    )
    classifier.metadata.update(
        store_fingerprint=fingerprint,
        dataset_ids=[entry.dataset_id for entry in entries],
        skipped_entries=skipped,
        descriptions=[list(key) for key in descriptions],
    )
    write_classifier(store, classifier)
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
