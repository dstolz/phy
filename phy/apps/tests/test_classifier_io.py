"""Tests of the unit classifier's training data and model storage."""

import json

import numpy as np
from pytest import importorskip, raises

from phy.cluster._unit_classifier import (
    CLASSES,
    CORRECTION_WEIGHT,
    InsufficientTrainingDataError,
)
from phy.cluster._unit_features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    N_CANONICAL_SAMPLES,
    N_FEATURES,
)

from .. import _classifier_io as io
from .._classifier_io import (
    DatasetEntry,
    classifier_status,
    description_mismatch,
    fit_from_store,
    read_classifier,
    read_dataset_entries,
    read_dataset_entry,
    read_settings,
    store_dir,
    store_fingerprint,
    training_set,
    write_dataset_entry,
    write_settings,
)

DESCRIPTION = {'sample_rate': 30000.0, 'templates_normalized': True}


def _entry(dataset_id='a' * 16, n_per_class=20, seed=0, description=DESCRIPTION):
    rng = np.random.default_rng(seed)
    labels = np.repeat(CLASSES, n_per_class)
    n = len(labels)
    X = rng.normal(0, 1, (n, N_FEATURES))
    X[:, FEATURE_NAMES.index('trough_to_peak_ms')] = np.repeat(np.arange(3) * 4.0, n_per_class)
    X[:, FEATURE_NAMES.index('raw_snr')] = np.nan
    return DatasetEntry(
        dataset_id=dataset_id,
        X=X,
        W=rng.normal(0, 0.1, (n, N_CANONICAL_SAMPLES)),
        cluster_ids=np.arange(n) + 10,
        labels=labels,
        metadata={'dataset_path': f'/data/{dataset_id}', 'description': description},
    )


def test_store_dir(tempdir):
    assert store_dir(tempdir) == tempdir / 'unit_classifier'
    assert store_dir().name == 'unit_classifier'


def test_dataset_entry_round_trip(tempdir):
    entry = _entry()
    entry.suggestions[:3] = ['good', 'mua', 'noise']
    entry.confidences[:3] = [0.9, 0.8, 0.7]
    entry.bulk_accepted[1] = True
    path = write_dataset_entry(tempdir, entry)
    assert path == tempdir / 'datasets' / f'{"a" * 16}.npz'

    loaded = read_dataset_entry(path)
    assert loaded.dataset_id == entry.dataset_id
    assert np.array_equal(loaded.X, entry.X, equal_nan=True)
    assert np.array_equal(loaded.W, entry.W)
    assert np.array_equal(loaded.cluster_ids, entry.cluster_ids)
    assert list(loaded.labels) == list(entry.labels)
    assert list(loaded.suggestions[:4]) == ['good', 'mua', 'noise', '']
    assert np.array_equal(loaded.confidences, entry.confidences, equal_nan=True)
    assert np.array_equal(loaded.bulk_accepted, entry.bulk_accepted)
    assert loaded.metadata['dataset_path'] == f'/data/{"a" * 16}'
    assert loaded.metadata['feature_schema_version'] == FEATURE_SCHEMA_VERSION
    assert loaded.metadata['description'] == DESCRIPTION
    assert 'saved_at' in loaded.metadata
    # No temporary file is left behind.
    assert [p.name for p in (tempdir / 'datasets').iterdir()] == [path.name]


def test_dataset_entry_is_replaced_not_duplicated(tempdir):
    write_dataset_entry(tempdir, _entry(n_per_class=20))
    before = store_fingerprint(tempdir)
    write_dataset_entry(tempdir, _entry(n_per_class=10))
    entries, skipped = read_dataset_entries(tempdir)
    assert len(entries) == 1
    assert len(entries[0].labels) == 30
    assert not skipped
    assert store_fingerprint(tempdir) != before


def test_failed_write_keeps_the_previous_entry(tempdir, monkeypatch):
    path = write_dataset_entry(tempdir, _entry())
    content = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError('disk full')

    monkeypatch.setattr(io.np, 'savez', fail)
    with raises(OSError):
        write_dataset_entry(tempdir, _entry(n_per_class=5))
    assert path.read_bytes() == content
    assert [p.name for p in (tempdir / 'datasets').iterdir()] == [path.name]


def test_entries_of_another_schema_or_unreadable_are_skipped(tempdir):
    write_dataset_entry(tempdir, _entry('a' * 16))
    old = _entry('b' * 16)
    old.metadata['feature_schema_version'] = FEATURE_SCHEMA_VERSION - 1
    write_dataset_entry(tempdir, old)
    (tempdir / 'datasets' / 'broken.npz').write_bytes(b'not an archive')

    entries, skipped = read_dataset_entries(tempdir)
    assert [entry.dataset_id for entry in entries] == ['a' * 16]
    assert set(skipped) == {f'{"b" * 16}.npz', 'broken.npz'}
    assert 'train on this dataset again' in skipped[f'{"b" * 16}.npz']
    assert skipped['broken.npz'].startswith('unreadable')


def test_training_set_selects_verified_labels():
    entry = _entry(n_per_class=4)
    # good, good, good, good, mua, mua, mua, mua, noise, noise, noise, noise
    entry.labels[0] = 'unsorted'
    entry.labels[4] = ''
    entry.bulk_accepted[1] = True  # accepted in bulk, never verified
    entry.suggestions[1] = 'good'
    entry.suggestions[2] = 'good'  # agrees with the label
    entry.suggestions[5] = 'good'  # corrected to mua
    entry.suggestions[8] = 'mua'  # corrected to noise
    other = _entry('b' * 16, n_per_class=2, seed=1)

    data = training_set([entry, other])
    assert len(data.y) == 9 + 6
    assert list(data.y[:9]) == ['good', 'good', 'mua', 'mua', 'mua'] + ['noise'] * 4
    assert list(data.groups[:9]) == ['a' * 16] * 9
    assert list(data.groups[9:]) == ['b' * 16] * 6
    expected = np.ones(15)
    expected[[2, 5]] = CORRECTION_WEIGHT
    assert np.array_equal(data.sample_weight, expected)
    assert data.X.shape == (15, N_FEATURES)
    assert data.W.shape == (15, N_CANONICAL_SAMPLES)
    assert np.array_equal(data.X[:9], entry.X[[2, 3, 5, 6, 7, 8, 9, 10, 11]], equal_nan=True)

    report = data.report['a' * 16]
    assert report['n_clusters'] == 12
    assert report['used'] == {'good': 2, 'mua': 3, 'noise': 4}
    assert report['not_labelled'] == 2
    assert report['accepted_in_bulk'] == 1
    assert report['corrections'] == 2
    assert data.report['b' * 16]['used'] == dict.fromkeys(CLASSES, 2)

    empty = training_set([])
    assert empty.X.shape == (0, N_FEATURES)
    assert empty.W.shape == (0, N_CANONICAL_SAMPLES)
    assert len(empty.y) == len(empty.groups) == len(empty.sample_weight) == 0


def test_settings(tempdir):
    assert read_settings(tempdir) == {
        'backend': 'hgb',
        'feature_groups': ['shape', 'footprint', 'raw', 'scalar'],
    }
    settings = write_settings(tempdir, feature_groups=['isolation', 'shape'])
    # Groups are kept in the order of the feature vector.
    assert settings == {'backend': 'hgb', 'feature_groups': ['shape', 'isolation']}
    assert write_settings(tempdir, backend='mlp')['feature_groups'] == ['shape', 'isolation']
    assert read_settings(tempdir) == {'backend': 'mlp', 'feature_groups': ['shape', 'isolation']}
    with raises(ValueError):
        write_settings(tempdir, backend='unknown')
    with raises(ValueError):
        write_settings(tempdir, feature_groups=['unknown'])
    with raises(ValueError):
        write_settings(tempdir, feature_groups=[])

    # Invalid stored values fall back to the defaults.
    (tempdir / 'settings.json').write_text('{"backend": "x", "feature_groups": ["y"]}')
    assert read_settings(tempdir)['backend'] == 'hgb'
    (tempdir / 'settings.json').write_text('not json')
    assert read_settings(tempdir)['feature_groups'] == ['shape', 'footprint', 'raw', 'scalar']


def test_fit_from_store_and_reload(tempdir):
    importorskip('sklearn')
    assert classifier_status(tempdir) == 'no model has been trained'
    assert read_classifier(tempdir) == (None, 'no model has been trained')

    write_dataset_entry(tempdir, _entry('a' * 16, seed=0))
    write_dataset_entry(tempdir, _entry('b' * 16, seed=1))
    classifier, data = fit_from_store(tempdir)
    assert len(data.y) == 120
    assert set(data.report) == {'a' * 16, 'b' * 16}
    assert classifier_status(tempdir) is None

    metadata = json.loads((tempdir / 'model.json').read_text())
    assert metadata['model_id'] == classifier.model_id
    assert metadata['dataset_ids'] == ['a' * 16, 'b' * 16]
    assert metadata['n_rows'] == dict.fromkeys(CLASSES, 40)
    assert metadata['n_datasets'] == 2
    assert metadata['descriptions'] == [[30000.0, True]]
    assert metadata['store_fingerprint'] == store_fingerprint(tempdir)
    assert metadata['feature_schema_version'] == FEATURE_SCHEMA_VERSION
    assert 'trained_at' in metadata

    loaded, reason = read_classifier(tempdir)
    assert reason is None
    assert loaded.model_id == classifier.model_id
    assert np.array_equal(
        loaded.predict_proba(data.X, data.W), classifier.predict_proba(data.X, data.W)
    )

    assert description_mismatch(loaded, DESCRIPTION) is None
    assert 'sampling rate 25000.0' in description_mismatch(
        loaded, {'sample_rate': 25000.0, 'templates_normalized': True}
    )
    assert 'scaled templates' in description_mismatch(
        loaded, {'sample_rate': 30000.0, 'templates_normalized': False}
    )

    # Fitting the same data again gives the same model.
    again, _ = fit_from_store(tempdir)
    assert again.model_id == classifier.model_id


def test_model_is_refused_when_it_cannot_be_trusted(tempdir, monkeypatch):
    importorskip('sklearn')
    write_dataset_entry(tempdir, _entry('a' * 16))
    classifier, _ = fit_from_store(tempdir)

    # New training data: the model is stale but still valid.
    write_dataset_entry(tempdir, _entry('b' * 16, seed=1))
    assert classifier_status(tempdir) == 'the training data changed'
    assert read_classifier(tempdir)[0] is None
    stale, reason = read_classifier(tempdir, allow_stale_data=True)
    assert reason is None
    assert stale.model_id == classifier.model_id
    fit_from_store(tempdir)
    assert classifier_status(tempdir) is None

    # Other settings.
    write_settings(tempdir, feature_groups=['shape'])
    assert classifier_status(tempdir) == 'the model settings changed'
    assert read_classifier(tempdir, allow_stale_data=True)[0] is not None
    refit, _ = fit_from_store(tempdir)
    assert refit.metadata['feature_groups'] == ['shape']
    assert classifier_status(tempdir) is None

    # A model file that is not the one described.
    model_path = tempdir / 'model.joblib'
    content = model_path.read_bytes()
    model_path.write_bytes(content + b'x')
    assert classifier_status(tempdir) == 'the model file does not match its description'
    assert read_classifier(tempdir, allow_stale_data=True)[0] is None
    model_path.write_bytes(content)
    assert classifier_status(tempdir) is None

    # Another version of scikit-learn or of the features.
    monkeypatch.setattr(io, 'sklearn_version', lambda: '0.0')
    assert 'scikit-learn 0.0 is installed' in classifier_status(tempdir)
    assert read_classifier(tempdir, allow_stale_data=True)[0] is None
    monkeypatch.undo()
    monkeypatch.setattr(io, 'FEATURE_SCHEMA_VERSION', FEATURE_SCHEMA_VERSION + 1)
    assert classifier_status(tempdir) == 'the model uses another version of the features'
    monkeypatch.undo()

    # A missing or unreadable description.
    (tempdir / 'model.json').write_text('not json')
    assert classifier_status(tempdir) == 'no model has been trained'


def test_fit_from_store_without_enough_labels_keeps_the_model(tempdir):
    importorskip('sklearn')
    with raises(InsufficientTrainingDataError):
        fit_from_store(tempdir)
    assert not (tempdir / 'model.joblib').exists()

    write_dataset_entry(tempdir, _entry('a' * 16))
    classifier, _ = fit_from_store(tempdir)
    # The dataset is saved again with almost no label left.
    write_dataset_entry(tempdir, _entry('a' * 16, n_per_class=1))
    with raises(InsufficientTrainingDataError):
        fit_from_store(tempdir)
    stale, _ = read_classifier(tempdir, allow_stale_data=True)
    assert stale.model_id == classifier.model_id
