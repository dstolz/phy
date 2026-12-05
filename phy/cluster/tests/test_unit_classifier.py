"""Tests of the unit classifier model."""

import json
import sys

import numpy as np
from pytest import approx, importorskip, raises

from .._unit_classifier import (
    CLASSES,
    CORRECTION_WEIGHT,
    InsufficientTrainingDataError,
    benchmark_unit_classifier,
    fit_unit_classifier,
    format_benchmark,
    sklearn_version,
    training_weights,
)
from .._unit_features import FEATURE_NAMES, N_CANONICAL_SAMPLES, N_FEATURES

importorskip('sklearn')


def _data(n_per_class=60, n_datasets=4, seed=0, counts=None, informative='trough_to_peak_ms'):
    """Clusters whose group is given by one feature and by the sign of the waveform."""
    rng = np.random.default_rng(seed)
    counts = counts or dict.fromkeys(CLASSES, n_per_class)
    column = FEATURE_NAMES.index(informative)
    X, W, y, groups = [], [], [], []
    for index, name in enumerate(CLASSES):
        n = counts[name]
        x = rng.normal(0, 1, (n, N_FEATURES))
        x[:, column] = rng.normal(4.0 * index, 0.5, n)
        w = rng.normal(0, 0.1, (n, N_CANONICAL_SAMPLES))
        if informative == 'trough_to_peak_ms':
            w[:, 10] += index
        X.append(x)
        W.append(w)
        y += [name] * n
        groups += [f'dataset{i % n_datasets}' for i in range(n)]
    return np.vstack(X), np.vstack(W), np.array(y), np.array(groups)


def test_training_weights():
    labels = ['good', 'mua', 'noise', 'good']
    suggestions = ['good', 'good', '', 'noise']
    weights = training_weights(labels, suggestions)
    assert list(weights) == [1, CORRECTION_WEIGHT, 1, CORRECTION_WEIGHT]


def test_fit_predict():
    X, W, y, groups = _data()
    classifier = fit_unit_classifier(X, W, y, groups=groups)
    proba = classifier.predict_proba(X, W)
    assert proba.shape == (len(y), 3)
    assert np.allclose(proba.sum(axis=1), 1)
    labels, confidence = classifier.predict(X, W)
    assert np.mean(labels == y) > 0.95
    assert np.all((confidence > 1 / 3) & (confidence <= 1))
    assert np.array_equal(confidence, proba.max(axis=1))

    # Clusters that the model has not seen.
    X2, W2, y2, _ = _data(seed=1)
    assert np.mean(classifier.predict(X2, W2)[0] == y2) > 0.95

    metadata = classifier.metadata
    assert metadata['n_rows'] == dict.fromkeys(CLASSES, 60)
    assert metadata['learned_classes'] == list(CLASSES)
    assert metadata['n_datasets'] == 4
    assert metadata['calibration'] == 'sigmoid, held out by dataset'
    assert metadata['sklearn_version'] == sklearn_version()
    assert len(classifier.model_id) == 12
    json.dumps(metadata)

    # No cluster.
    assert classifier.predict_proba(X[:0], W[:0]).shape == (0, 3)


def test_fit_is_deterministic():
    X, W, y, groups = _data()
    a = fit_unit_classifier(X, W, y, groups=groups)
    b = fit_unit_classifier(X.copy(), W.copy(), y.copy(), groups=groups.copy())
    assert a.model_id == b.model_id
    assert np.array_equal(a.predict_proba(X, W), b.predict_proba(X, W))

    # Other labels, weights or settings make another model.
    weights = np.ones(len(y))
    weights[0] = CORRECTION_WEIGHT
    c = fit_unit_classifier(X, W, y, groups=groups, sample_weight=weights)
    assert c.metadata['n_corrections'] == 1
    d = fit_unit_classifier(X, W, y, groups=groups, feature_groups=('shape',))
    assert len({a.model_id, c.model_id, d.model_id}) == 3


def test_fit_with_missing_features():
    # Datasets without raw data have no raw-derived features.
    X, W, y, groups = _data()
    X[:, [name.startswith('raw_') for name in FEATURE_NAMES]] = np.nan
    X[::7, FEATURE_NAMES.index('spatial_decay')] = np.inf
    classifier = fit_unit_classifier(X, W, y, groups=groups)
    proba = classifier.predict_proba(X, W)
    assert np.all(np.isfinite(proba))
    assert np.mean(classifier.predict(X, W)[0] == y) > 0.95


def test_feature_groups_select_the_inputs():
    # Only an isolation feature tells the groups apart: the default groups cannot learn them.
    X, W, y, groups = _data(informative='isi_contamination')
    X2, W2, y2, _ = _data(informative='isi_contamination', seed=1)
    without = fit_unit_classifier(X, W, y, groups=groups)
    assert np.mean(without.predict(X2, W2)[0] == y2) < 0.6
    isolation = fit_unit_classifier(X, W, y, groups=groups, feature_groups=('shape', 'isolation'))
    assert np.mean(isolation.predict(X2, W2)[0] == y2) > 0.95


def test_fit_backends():
    X, W, y, groups = _data()
    X[::5, 3] = np.nan
    for backend in ('logreg', 'mlp'):
        classifier = fit_unit_classifier(X, W, y, groups=groups, backend=backend)
        assert classifier.metadata['backend'] == backend
        assert np.mean(classifier.predict(X, W)[0] == y) > 0.9
    with raises(ValueError):
        fit_unit_classifier(X, W, y, backend='unknown')


def test_fit_calibration_fallbacks():
    # One dataset: probabilities are calibrated on held-out clusters of this dataset.
    X, W, y, groups = _data(n_datasets=1)
    classifier = fit_unit_classifier(X, W, y, groups=groups)
    assert classifier.metadata['calibration'] == 'sigmoid, held out across datasets'
    classifier = fit_unit_classifier(X, W, y)
    assert classifier.metadata['calibration'] == 'sigmoid, held out across datasets'
    assert classifier.metadata['n_datasets'] is None


def test_fit_class_with_too_few_clusters():
    X, W, y, groups = _data(counts={'good': 40, 'mua': 40, 'noise': 3})
    classifier = fit_unit_classifier(X, W, y, groups=groups)
    assert classifier.metadata['learned_classes'] == ['good', 'mua']
    assert classifier.metadata['n_rows'] == {'good': 40, 'mua': 40, 'noise': 3}
    proba = classifier.predict_proba(X, W)
    assert np.all(proba[:, CLASSES.index('noise')] == 0)
    assert np.allclose(proba.sum(axis=1), 1)
    assert set(classifier.predict(X, W)[0]) == {'good', 'mua'}


def test_fit_insufficient_data():
    X, W, y, groups = _data(counts={'good': 40, 'mua': 4, 'noise': 0})
    with raises(InsufficientTrainingDataError) as e:
        fit_unit_classifier(X, W, y, groups=groups)
    assert "'mua': 4" in str(e.value)
    with raises(InsufficientTrainingDataError):
        fit_unit_classifier(X[:0], W[:0], y[:0])


def test_fit_rejects_invalid_inputs():
    X, W, y, groups = _data()
    with raises(ValueError):
        fit_unit_classifier(X[:, :-1], W, y)
    with raises(ValueError):
        fit_unit_classifier(X, W[:, :-1], y)
    y = y.astype(object)
    y[0] = 'unsorted'
    with raises(ValueError) as e:
        fit_unit_classifier(X, W, y)
    assert 'unsorted' in str(e.value)


def test_missing_sklearn(monkeypatch):
    X, W, y, groups = _data()
    monkeypatch.setitem(sys.modules, 'sklearn', None)
    with raises(ImportError) as e:
        fit_unit_classifier(X, W, y)
    assert 'phy[classifier]' in str(e.value)
    with raises(ImportError):
        benchmark_unit_classifier(X, W, y, groups)


def test_benchmark():
    X, W, y, groups = _data(n_per_class=40)
    sorter = y.copy()
    sorter[y == 'noise'] = 'good'  # the sorter has no noise label
    sorter[:5] = ''
    configs = (
        ('hgb', 'hgb', ('shape', 'footprint', 'raw', 'scalar')),
        ('logreg', 'logreg', ('shape',)),
    )
    report = benchmark_unit_classifier(
        X, W, y, groups, baselines={'KSLabel': sorter}, configs=configs, n_splits=4
    )
    json.dumps(report)
    assert report['n_clusters'] == 120
    assert report['n_datasets'] == 4
    assert report['n_splits'] == 4
    assert report['class_counts'] == dict.fromkeys(CLASSES, 40)

    majority = report['baselines']['majority class']
    assert majority['accuracy'] == approx(1 / 3)
    ks = report['baselines']['KSLabel']
    assert ks['n'] == 115
    assert ks['per_class']['noise']['recall'] == 0
    assert ks['per_class']['mua']['recall'] == 1

    assert list(report['models']) == ['hgb', 'logreg']
    hgb = report['models']['hgb']
    assert hgb['n'] == 120
    assert hgb['accuracy'] > 0.9
    assert hgb['macro_f1'] > 0.9
    assert len(hgb['fold_macro_f1']) == 4
    assert hgb['fold_macro_f1_mean'] == approx(np.mean(hgb['fold_macro_f1']))
    assert np.sum(hgb['confusion_matrix']['rows_true_columns_predicted']) == 120
    assert 0 <= hgb['brier'] < 0.2
    assert sum(row['n'] for row in hgb['reliability']) == 120
    thresholds = [row['threshold'] for row in hgb['coverage']]
    assert thresholds == sorted(thresholds)
    coverage = [row['coverage'] for row in hgb['coverage']]
    assert coverage == sorted(coverage, reverse=True)
    assert not hgb['skipped_folds']

    text = format_benchmark(report)
    assert '120 labelled clusters from 4 datasets' in text
    assert 'KSLabel: n 115' in text
    assert 'hgb: accuracy' in text


def test_benchmark_holds_whole_datasets_out():
    # Every dataset has its own offset on the informative feature, larger than the difference
    # between groups. A split that mixed the clusters of one dataset would learn the offsets
    # and score well; holding whole datasets out cannot.
    rng = np.random.default_rng(0)
    n, column = 40, FEATURE_NAMES.index('trough_to_peak_ms')
    X = rng.normal(0, 1, (4 * 3 * n, N_FEATURES))
    W = rng.normal(0, 0.1, (len(X), N_CANONICAL_SAMPLES))
    y = np.tile(np.repeat(CLASSES, n), 4)
    groups = np.repeat([f'dataset{i}' for i in range(4)], 3 * n)
    permutations = ([0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1])
    for dataset, permutation in enumerate(permutations):
        for index, name in enumerate(CLASSES):
            rows = (groups == f'dataset{dataset}') & (y == name)
            X[rows, column] = rng.normal(10 * dataset + 3 * permutation[index], 0.3, n)
    configs = (('hgb', 'hgb', ('shape',)),)
    report = benchmark_unit_classifier(X, W, y, groups, configs=configs, n_splits=4)
    assert report['models']['hgb']['accuracy'] < 0.6

    with raises(ValueError) as e:
        benchmark_unit_classifier(X, W, y, np.full(len(y), 'one'), configs=configs)
    assert 'at least two datasets' in str(e.value)


def test_benchmark_predictions():
    X, W, y, groups = _data(n_per_class=40)
    # Noise in the informative feature and waveform, so that some predictions are wrong.
    rng = np.random.default_rng(1)
    X[:, FEATURE_NAMES.index('trough_to_peak_ms')] += rng.normal(0, 2.5, len(y))
    W[:, 10] = rng.normal(0, 0.1, len(y))
    configs = (('hgb', 'hgb', ('shape',)), ('logreg', 'logreg', ('shape',)))
    lines = []
    report, predictions = benchmark_unit_classifier(
        X,
        W,
        y,
        groups,
        configs=configs,
        n_splits=4,
        return_predictions=True,
        progress=lines.append,
    )
    assert lines[:2] == ['hgb: fold 1 of 4', 'hgb: fold 2 of 4']
    assert len(lines) == 8
    assert list(predictions) == ['hgb', 'logreg']
    for name, proba in predictions.items():
        assert proba.shape == (len(y), len(CLASSES))
        assert np.allclose(proba.sum(axis=1), 1)
        # The scores of the report are those of these predictions.
        predicted = np.array(CLASSES)[np.argmax(proba, axis=1)]
        result = report['models'][name]
        assert 0.4 < result['accuracy'] < 1
        assert result['accuracy'] == approx(np.mean(predicted == y))
        matrix = np.array(result['confusion_matrix']['rows_true_columns_predicted'])
        for i, true in enumerate(CLASSES):
            for j, guess in enumerate(CLASSES):
                assert matrix[i, j] == np.sum((y == true) & (predicted == guess))
    # The report alone is returned by default, and is the same.
    again = benchmark_unit_classifier(X, W, y, groups, configs=configs, n_splits=4)
    assert again == report

    # A fold that cannot be fitted leaves its clusters without prediction.
    X, W, y, groups = _data(counts={'good': 30, 'mua': 6, 'noise': 0}, n_datasets=2)
    report, predictions = benchmark_unit_classifier(
        X, W, y, groups, configs=configs[:1], return_predictions=True
    )
    assert np.all(np.isnan(predictions['hgb']))


def test_benchmark_skips_folds_without_enough_labels():
    X, W, y, groups = _data(counts={'good': 30, 'mua': 6, 'noise': 0}, n_datasets=2)
    configs = (('hgb', 'hgb', ('shape',)),)
    report = benchmark_unit_classifier(X, W, y, groups, configs=configs)
    result = report['models']['hgb']
    assert len(result['skipped_folds']) == 2
    assert 'accuracy' not in result
    assert 'not scored' in format_benchmark(report)
