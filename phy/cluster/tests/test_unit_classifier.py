"""Tests of the unit classifier model."""

import inspect
import json
import sys

import numpy as np
from pytest import approx, importorskip, raises

from .._unit_classifier import (
    BENCHMARK_CONFIGS,
    CLASSES,
    CORRECTION_WEIGHT,
    CURRENT_SETTINGS,
    DEFAULT_FEATURE_GROUPS,
    TRAINING_OPTIONS,
    InsufficientTrainingDataError,
    balance_weights,
    benchmark_configs,
    benchmark_unit_classifier,
    changed_options,
    fit_unit_classifier,
    format_benchmark,
    relevant_options,
    resolve_options,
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
    assert list(training_weights(labels, suggestions, 5)) == [1, 5, 1, 5]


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


def test_training_options():
    defaults = resolve_options()
    assert set(defaults) == set(TRAINING_OPTIONS)
    assert resolve_options(defaults) == defaults
    assert resolve_options({'max_iter': 50.0})['max_iter'] == 50
    for options in (
        {'max_iter': 5},
        {'max_iter': 50.5},
        {'max_iter': True},
        {'max_iter': None},
        {'learning_rate': float('nan')},
        {'balance': 'x'},
        {'unknown': 1},
    ):
        with raises(ValueError):
            resolve_options(options)

    assert 'C' in relevant_options('logreg') and 'C' not in relevant_options('hgb')
    assert 'n_components' not in relevant_options('mlp')
    assert changed_options('hgb') == {}
    assert changed_options('hgb', {'C': 3, 'balance': 'full'}) == {'balance': 'full'}


def test_training_options_default_to_those_of_sklearn():
    """So that a model trained without options is the one of the default options."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier

    models = {
        'hgb': HistGradientBoostingClassifier,
        'logreg': LogisticRegression,
        'mlp': MLPClassifier,
    }
    n_checked = 0
    for name, option in TRAINING_OPTIONS.items():
        if option.backends is None or name in ('n_components', 'hidden_units'):
            continue
        for backend in option.backends:
            assert inspect.signature(models[backend]).parameters[name].default == option.default
            n_checked += 1
    assert n_checked == 7


def test_balance_weights():
    y = np.array(['good'] * 4 + ['noise'] * 16)
    assert np.all(balance_weights(y, 'none') == 1)
    for balance, ratio in (('partial', 2), ('full', 4)):
        weights = balance_weights(y, balance)
        assert np.mean(weights) == approx(1)
        assert weights[0] / weights[-1] == approx(ratio)
    assert np.sum(weights[:4]) == approx(np.sum(weights[4:]))


def test_fit_balance_finds_more_of_the_rare_group():
    X, W, y, groups = _data(counts={'good': 40, 'mua': 0, 'noise': 400})
    # The groups overlap, on the only feature that tells them apart.
    rng = np.random.default_rng(1)
    X[:, FEATURE_NAMES.index('trough_to_peak_ms')] = rng.normal(np.where(y == 'good', 1.5, 0), 1)
    found = {}
    for balance in ('none', 'partial', 'full'):
        options = {'balance': balance, 'n_components': 0}
        classifier = fit_unit_classifier(X, W, y, groups=groups, backend='logreg', options=options)
        assert classifier.metadata['options']['balance'] == balance
        found[balance] = np.mean(classifier.predict(X, W)[0][y == 'good'] == 'good')
    assert found['none'] < found['partial'] < found['full']


def test_fit_options():
    X, W, y, groups = _data()
    default = fit_unit_classifier(X, W, y, groups=groups)
    assert default.metadata['options'] == relevant_options('hgb')
    same = fit_unit_classifier(X, W, y, groups=groups, options=resolve_options({'C': 3}))
    assert same.model_id == default.model_id

    def model(**kwargs):
        classifier = fit_unit_classifier(X, W, y, groups=groups, **kwargs)
        assert classifier.model_id != default.model_id
        return classifier.metadata, classifier.estimator.calibrated_classifiers_[0].estimator

    metadata, estimator = model(
        options={'max_iter': 20, 'max_leaf_nodes': 4, 'calibration': 'isotonic'}
    )
    assert metadata['calibration'] == 'isotonic, held out by dataset'
    assert estimator.estimator_.max_iter == 20
    assert estimator.estimator_.max_leaf_nodes == 4
    # Without components, the features are the only inputs.
    _, estimator = model(options={'n_components': 0})
    assert estimator.estimator_.n_features_in_ == sum(estimator.feature_mask)
    _, estimator = model(backend='logreg', options={'C': 0.5, 'n_components': 3})
    assert estimator.estimator_.C == 0.5
    assert estimator.estimator_.n_features_in_ == sum(estimator.feature_mask) + 3
    _, estimator = model(backend='mlp', options={'hidden_units': 16, 'alpha': 0.1})
    assert estimator.estimator_.hidden_layer_sizes == (16, 8)
    assert estimator.estimator_.alpha == 0.1


def test_benchmark_configs():
    assert benchmark_configs() == BENCHMARK_CONFIGS
    settings = {'backend': 'hgb', 'feature_groups': list(DEFAULT_FEATURE_GROUPS)}
    assert benchmark_configs(settings) == BENCHMARK_CONFIGS
    # The weight of the corrections is the same for every model.
    settings['options'] = {'correction_weight': 4}
    assert benchmark_configs(settings) == BENCHMARK_CONFIGS

    settings['options'] = {'max_iter': 20}
    configs = benchmark_configs(settings)
    assert len(configs) == len(BENCHMARK_CONFIGS) + 1
    X, W, y, groups = _data()
    report = benchmark_unit_classifier(X, W, y, groups, configs=configs[:2], n_splits=2)
    assert report['models'][CURRENT_SETTINGS]['options']['max_iter'] == 20
    assert report['models']['hgb']['options']['max_iter'] == 100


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
