"""Unit classifier: suggest good / mua / noise from the features of a cluster.

The model is trained on clusters that a person labelled, with probabilities calibrated on
held-out datasets. scikit-learn is an optional dependency (`phy[classifier]`), imported only
when a model is trained or applied.

"""

import hashlib
import json
import logging
from dataclasses import dataclass

import numpy as np

from ._unit_features import (
    FEATURE_GROUPS,
    FEATURE_SCHEMA_VERSION,
    N_CANONICAL_SAMPLES,
    N_FEATURES,
    feature_mask,
)

logger = logging.getLogger(__name__)

# Order of the probability columns.
CLASSES = ('good', 'mua', 'noise')

BACKENDS = ('hgb', 'logreg', 'mlp')
DEFAULT_BACKEND = 'hgb'
# The isolation group is left out until a benchmark shows that it helps.
DEFAULT_FEATURE_GROUPS = ('shape', 'footprint', 'raw', 'scalar')

# A class needs this many labelled clusters to be learned.
MIN_ROWS_PER_CLASS = 5
# Weight of a label that corrects a wrong suggestion, relative to any other verified label.
CORRECTION_WEIGHT = 2.0
N_CALIBRATION_SPLITS = 5

# Confidence thresholds of the accuracy-versus-coverage table.
COVERAGE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)

MISSING_SKLEARN = (
    'The unit classifier needs scikit-learn, which is not installed. '
    'Install it with the `classifier` extra: `pip install phy[classifier]`.'
)


class InsufficientTrainingDataError(ValueError):
    """There are too few labelled clusters to train a model."""


# ------------------------------------------------------------------------------
# Training options
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingOption:
    """A setting of the training, besides the model and the feature groups.

    An option has either `choices` or a range from `minimum` to `maximum`. `backends` are the
    models that use it, or None if all of them do.

    """

    name: str
    default: object
    minimum: float = None
    maximum: float = None
    choices: tuple = None
    backends: tuple = None

    def validate(self, value):
        """Return a value with the type of the default, or raise a ValueError."""
        if self.choices is not None:
            if value in self.choices:
                return value
            raise ValueError(f'`{self.name}` must be one of {", ".join(self.choices)}.')
        kind = type(self.default)
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not is_number or not self.minimum <= value <= self.maximum or kind(value) != value:
            raise ValueError(
                f'`{self.name}` must be {"an integer" if kind is int else "a number"} between '
                f'{self.minimum:g} and {self.maximum:g}.'
            )
        return kind(value)


# The defaults of the model options are those of scikit-learn.
TRAINING_OPTIONS = {
    option.name: option
    for option in (
        TrainingOption('balance', 'none', choices=('none', 'partial', 'full')),
        TrainingOption('correction_weight', CORRECTION_WEIGHT, 1, 20),
        TrainingOption('calibration', 'auto', choices=('auto', 'sigmoid', 'isotonic')),
        TrainingOption('n_components', 8, 0, 30, backends=('hgb', 'logreg')),
        TrainingOption('learning_rate', 0.1, 0.01, 1, backends=('hgb',)),
        TrainingOption('max_iter', 100, 10, 1000, backends=('hgb',)),
        TrainingOption('max_leaf_nodes', 31, 2, 255, backends=('hgb',)),
        TrainingOption('min_samples_leaf', 20, 1, 500, backends=('hgb',)),
        TrainingOption('l2_regularization', 0.0, 0, 100, backends=('hgb',)),
        TrainingOption('C', 1.0, 0.001, 1000, backends=('logreg',)),
        TrainingOption('hidden_units', 64, 4, 512, backends=('mlp',)),
        TrainingOption('alpha', 0.0001, 0, 10, backends=('mlp',)),
    )
}
# Options that are not parameters of the scikit-learn model.
_COMMON_OPTIONS = ('balance', 'correction_weight', 'calibration', 'n_components')
# How much the rarer groups weigh: 0 leaves the clusters as they are, 1 gives every group the
# same total weight.
_BALANCE_EXPONENTS = {'none': 0.0, 'partial': 0.5, 'full': 1.0}


def resolve_options(options=None):
    """Return the value of every training option, the default for those not given. An unknown
    option or an invalid value raises a ValueError."""
    options = dict(options or {})
    unknown = set(options) - set(TRAINING_OPTIONS)
    if unknown:
        raise ValueError(f'Unknown training options: {", ".join(sorted(unknown))}.')
    return {
        name: option.validate(options.get(name, option.default))
        for name, option in TRAINING_OPTIONS.items()
    }


def relevant_options(backend, options=None):
    """Return the value of the training options that a model uses."""
    return {
        name: value
        for name, value in resolve_options(options).items()
        if TRAINING_OPTIONS[name].backends is None or backend in TRAINING_OPTIONS[name].backends
    }


def changed_options(backend, options=None):
    """Return the training options that a model uses and that are not at their default."""
    return {
        name: value
        for name, value in relevant_options(backend, options).items()
        if value != TRAINING_OPTIONS[name].default
    }


def balance_weights(y, balance):
    """Return the weight of every row that makes up for the size of its group, 1 on average.

    `full` gives every group the same total weight, `partial` the square root of these
    weights, and `none` the same weight to every row.

    """
    _, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    weights = (1.0 / counts[inverse]) ** _BALANCE_EXPONENTS[balance]
    return weights / np.mean(weights)


def sklearn_version():
    """Return the installed scikit-learn version, or raise an ImportError that says how to
    install it."""
    try:
        import sklearn
    except ImportError as e:
        raise ImportError(MISSING_SKLEARN) from e
    return sklearn.__version__


def training_weights(labels, suggestions, correction_weight=CORRECTION_WEIGHT):
    """Return the weight of every training row.

    A label that differs from the suggestion shown when it was made corrects the model and
    weighs `correction_weight`. Every other label weighs 1.

    """
    labels = np.asarray(labels, dtype=str)
    suggestions = np.asarray(suggestions, dtype=str)
    corrected = (suggestions != '') & (suggestions != labels)
    return np.where(corrected, correction_weight, 1.0)


def _as_inputs(X, W):
    X = np.asarray(X, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(f'Expected {N_FEATURES} features, got an array of shape {X.shape}.')
    if W.shape != (len(X), N_CANONICAL_SAMPLES):
        raise ValueError(f'Expected {N_CANONICAL_SAMPLES} waveform samples, got {W.shape}.')
    return np.hstack([X, W])


def _calibration_splits(y, groups, random_state):
    """Return the `(train, test)` splits used to calibrate the probabilities, and their kind.

    Splits keep every dataset on one side when the data allow it. A split is usable only if
    every class is on both sides.

    """
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    classes = set(np.unique(y))
    counts = min(np.sum(y == c) for c in classes)
    candidates = []
    if groups is not None and len(np.unique(groups)) >= 2:
        n_splits = min(N_CALIBRATION_SPLITS, len(np.unique(groups)))
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        candidates.append(('by dataset', splitter.split(y, y, groups)))
    if counts >= 2:
        n_splits = min(N_CALIBRATION_SPLITS, int(counts))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        candidates.append(('across datasets', splitter.split(y, y)))
    for kind, splits in candidates:
        splits = list(splits)
        if all(set(y[train]) == classes and set(y[test]) == classes for train, test in splits):
            return splits, kind
    return None, None


class UnitClassifier:
    """A fitted model and the description of how it was trained."""

    def __init__(self, estimator, metadata):
        self.estimator = estimator
        self.metadata = dict(metadata)

    @property
    def model_id(self):
        return self.metadata['model_id']

    def predict_proba(self, X, W):
        """Return the probability of every class of `CLASSES`, shape `(n_rows, 3)`. A class
        absent from the training data has probability 0."""
        Z = _as_inputs(X, W)
        out = np.zeros((len(Z), len(CLASSES)))
        if not len(Z):
            return out
        proba = self.estimator.predict_proba(Z)
        for column, name in enumerate(self.estimator.classes_):
            out[:, CLASSES.index(name)] = proba[:, column]
        return out

    def predict(self, X, W):
        """Return the most probable class of every row and its probability."""
        proba = self.predict_proba(X, W)
        best = np.argmax(proba, axis=1)
        labels = np.array(CLASSES)[best]
        return labels, proba[np.arange(len(proba)), best]


def fit_unit_classifier(
    X,
    W,
    y,
    *,
    groups=None,
    sample_weight=None,
    backend=DEFAULT_BACKEND,
    feature_groups=DEFAULT_FEATURE_GROUPS,
    options=None,
    random_state=0,
):
    """Train a unit classifier.

    Parameters
    ----------
    X : array, shape `(n_rows, N_FEATURES)`
    W : array, shape `(n_rows, N_CANONICAL_SAMPLES)`
    y : array of str
        One of `CLASSES` for every row.
    groups : array, optional
        Dataset of every row. Probabilities are calibrated on datasets held out from the
        fit when there are at least two.
    sample_weight : array, optional
    backend : str
    feature_groups : tuple of str
    options : dict, optional
        Values of some of `TRAINING_OPTIONS`. `correction_weight` is only recorded: it is
        already in `sample_weight` (see `training_weights`).

    Returns
    -------
    classifier : UnitClassifier

    """
    version = sklearn_version()
    from sklearn.calibration import CalibratedClassifierCV

    from ._unit_classifier_sklearn import WaveformFeatureClassifier

    if backend not in BACKENDS:
        raise ValueError(f'Unknown backend `{backend}`.')
    options = relevant_options(backend, options)
    Z = _as_inputs(X, W)
    y = np.asarray(y, dtype=str)
    unknown = set(y) - set(CLASSES)
    if unknown:
        raise ValueError(f'Unknown labels: {", ".join(sorted(map(str, unknown)))}.')
    if groups is not None:
        groups = np.asarray(groups, dtype=str)
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)

    counts = {name: int(np.sum(y == name)) for name in CLASSES}
    learned = [name for name in CLASSES if counts[name] >= MIN_ROWS_PER_CLASS]
    if len(learned) < 2:
        raise InsufficientTrainingDataError(
            f'At least {MIN_ROWS_PER_CLASS} labelled clusters are needed in at least two '
            f'groups, but the training data have {counts}.'
        )
    keep = np.isin(y, learned)
    if not np.all(keep):
        logger.warning(
            'Too few labelled clusters to learn %s: these groups will never be suggested.',
            ', '.join(name for name in CLASSES if name not in learned),
        )
        Z, y = Z[keep], y[keep]
        groups = groups[keep] if groups is not None else None
        sample_weight = sample_weight[keep] if sample_weight is not None else None

    estimator = WaveformFeatureClassifier(
        backend=backend,
        n_features=N_FEATURES,
        feature_mask=tuple(bool(keep_) for keep_ in feature_mask(feature_groups)),
        # The waveform samples are inputs of the `mlp` model, not their components.
        n_components=options.get('n_components', 0),
        random_state=random_state,
        params={k: v for k, v in options.items() if k not in _COMMON_OPTIONS},
    )
    splits, calibration = _calibration_splits(y, groups, random_state)
    if splits is not None:
        # Isotonic calibration needs many held-out rows not to overfit.
        method = options['calibration']
        if method == 'auto':
            method = 'isotonic' if len(y) >= 5000 else 'sigmoid'
        estimator = CalibratedClassifierCV(estimator, method=method, cv=splits, ensemble=True)
        calibration = f'{method}, held out {calibration}'
    else:
        logger.warning('Too few labelled clusters to calibrate the classifier probabilities.')
    weight = sample_weight
    if options['balance'] != 'none':
        # The weights reach the calibration too: calibrated on the actual frequencies of the
        # groups, the probabilities would undo the balance.
        weight = balance_weights(y, options['balance'])
        if sample_weight is not None:
            weight = weight * sample_weight
    estimator.fit(Z, y, sample_weight=weight)

    digest = hashlib.sha256()
    config = {
        'backend': backend,
        'feature_groups': list(feature_groups),
        'options': options,
        'random_state': random_state,
        'feature_schema_version': FEATURE_SCHEMA_VERSION,
        'sklearn_version': version,
    }
    digest.update(json.dumps(config, sort_keys=True).encode())
    for array in (Z, np.sort(np.unique(y)), sample_weight, groups):
        if array is not None:
            digest.update(np.ascontiguousarray(array).tobytes())
    digest.update('\0'.join(y).encode())
    metadata = {
        **config,
        'model_id': digest.hexdigest()[:12],
        'classes': list(CLASSES),
        'learned_classes': learned,
        'n_rows': counts,
        'n_datasets': int(len(np.unique(groups))) if groups is not None else None,
        'calibration': calibration,
        'n_corrections': int(np.sum(sample_weight > 1)) if sample_weight is not None else 0,
    }
    return UnitClassifier(estimator, metadata)


# ------------------------------------------------------------------------------
# Benchmark
# ------------------------------------------------------------------------------

# Models and feature groups compared by the benchmark.
BENCHMARK_CONFIGS = (
    ('hgb', 'hgb', DEFAULT_FEATURE_GROUPS),
    ('hgb, peak channel only', 'hgb', ('shape',)),
    ('hgb, without raw data', 'hgb', ('shape', 'footprint', 'scalar')),
    ('hgb, with isolation', 'hgb', DEFAULT_FEATURE_GROUPS + ('isolation',)),
    ('logreg', 'logreg', DEFAULT_FEATURE_GROUPS),
    ('mlp', 'mlp', DEFAULT_FEATURE_GROUPS),
)
# Name of the settings of the user in a benchmark, if they are not one of these models.
CURRENT_SETTINGS = 'current settings'


def benchmark_configs(settings=None):
    """Return the models that the benchmark compares, and the one that `settings` select
    (`backend`, `feature_groups` and `options`) if it is not among them."""
    if settings is None:
        return BENCHMARK_CONFIGS
    backend, groups = settings['backend'], tuple(settings['feature_groups'])
    # The weight of the corrections is in the training set, the same for every model.
    changed = set(changed_options(backend, settings.get('options'))) - {'correction_weight'}
    if not changed and any(config[1:] == (backend, groups) for config in BENCHMARK_CONFIGS):
        return BENCHMARK_CONFIGS
    return ((CURRENT_SETTINGS, backend, groups, settings.get('options')), *BENCHMARK_CONFIGS)


def _scores(y, predicted, labels=CLASSES):
    """Agreement between true and predicted labels."""
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=list(labels), zero_division=0
    )
    # A group that no cluster has, and that none is predicted to have, has no score: it does
    # not count as 0 in the mean.
    present = (support > 0) | np.isin(labels, predicted)
    return {
        'n': int(len(y)),
        'accuracy': float(np.mean(y == predicted)) if len(y) else None,
        'macro_f1': float(np.mean(f1[present])) if np.any(present) else 0.0,
        'per_class': {
            name: {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'support': int(support[i]),
            }
            for i, name in enumerate(labels)
        },
        'confusion_matrix': {
            'labels': list(labels),
            'rows_true_columns_predicted': confusion_matrix(
                y, predicted, labels=list(labels)
            ).tolist(),
        },
    }


def _probability_scores(y, proba):
    """Calibration and accuracy-versus-coverage of predicted probabilities."""
    best = np.argmax(proba, axis=1)
    predicted = np.array(CLASSES)[best]
    confidence = proba[np.arange(len(proba)), best]
    correct = predicted == y
    onehot = np.array([[label == name for name in CLASSES] for label in y], dtype=np.float64)

    reliability = []
    edges = np.linspace(0, 1, 11)
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence > low) & (confidence <= high)
        if np.any(inside):
            reliability.append(
                {
                    'confidence_range': [float(low), float(high)],
                    'n': int(np.sum(inside)),
                    'mean_confidence': float(np.mean(confidence[inside])),
                    'accuracy': float(np.mean(correct[inside])),
                }
            )
    coverage = []
    for threshold in COVERAGE_THRESHOLDS:
        accepted = confidence >= threshold
        coverage.append(
            {
                'threshold': threshold,
                'n': int(np.sum(accepted)),
                'coverage': float(np.mean(accepted)),
                'accuracy': float(np.mean(correct[accepted])) if np.any(accepted) else None,
            }
        )
    return {
        'brier': float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        'reliability': reliability,
        'coverage': coverage,
    }


def benchmark_unit_classifier(
    X,
    W,
    y,
    groups,
    *,
    sample_weight=None,
    baselines=None,
    configs=BENCHMARK_CONFIGS,
    n_splits=5,
    random_state=0,
    return_predictions=False,
    progress=None,
):
    """Estimate how well the classifier labels datasets that it was not trained on.

    Every dataset is held out in turn with others (cross-validation grouped by dataset): the
    scores describe clusters from recordings that the model never saw.

    Parameters
    ----------
    X, W, y, groups, sample_weight
        Training set, as in `fit_unit_classifier`. `groups` is required.
    baselines : dict, optional
        `{name: labels}`: other labels of the same clusters to score against `y`, such as
        the sorter's. Empty strings mark clusters without a label.
    configs : sequence of tuples
        `(name, backend, feature_groups)` of every model to measure, or
        `(name, backend, feature_groups, options)`.
    return_predictions : bool
        Whether to also return the probabilities that the scores were computed from.
    progress : function, optional
        Called with a line of text before every model is fitted: the benchmark fits one
        model per configuration and fold, which takes minutes on large training data.

    Returns
    -------
    report : dict
        JSON-serializable.
    predictions : dict
        Only if `return_predictions`. `{configuration: array (n_clusters, 3)}`: for every
        cluster, the probabilities of `CLASSES` given by the model that was fitted without
        the cluster's dataset, or NaN if no model could be fitted for its fold.

    """
    sklearn_version()
    from sklearn.model_selection import StratifiedGroupKFold

    X = np.asarray(X, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    y = np.asarray(y, dtype=str)
    groups = np.asarray(groups, dtype=str)
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError(
            'The benchmark holds whole datasets out, so it needs at least two datasets.'
        )
    n_splits = min(n_splits, n_groups)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(splitter.split(y, y, groups))

    majority = max(CLASSES, key=lambda name: np.sum(y == name))
    report = {
        'feature_schema_version': FEATURE_SCHEMA_VERSION,
        'n_clusters': int(len(y)),
        'n_datasets': int(n_groups),
        'n_splits': int(n_splits),
        'class_counts': {name: int(np.sum(y == name)) for name in CLASSES},
        'baselines': {'majority class': _scores(y, np.full(len(y), majority))},
        'models': {},
    }
    for name, labels in (baselines or {}).items():
        labels = np.asarray(labels, dtype=str)
        known = labels != ''
        report['baselines'][name] = _scores(y[known], labels[known])

    predictions = {}
    for name, backend, feature_groups, *options in configs:
        options = relevant_options(backend, options[0] if options else None)
        proba = np.full((len(y), len(CLASSES)), np.nan)
        fold_macro_f1 = []
        skipped = []
        for fold, (train, test) in enumerate(splits):
            if progress is not None:
                progress(f'{name}: fold {fold + 1} of {n_splits}')
            try:
                classifier = fit_unit_classifier(
                    X[train],
                    W[train],
                    y[train],
                    groups=groups[train],
                    sample_weight=sample_weight[train] if sample_weight is not None else None,
                    backend=backend,
                    feature_groups=feature_groups,
                    options=options,
                    random_state=random_state,
                )
            except InsufficientTrainingDataError as e:
                skipped.append({'fold': fold, 'reason': str(e)})
                continue
            proba[test] = classifier.predict_proba(X[test], W[test])
            predicted = np.array(CLASSES)[np.argmax(proba[test], axis=1)]
            fold_macro_f1.append(_scores(y[test], predicted)['macro_f1'])
        scored = np.all(np.isfinite(proba), axis=1)
        result = {
            'backend': backend,
            'feature_groups': list(feature_groups),
            # The weight of the corrections is a property of the training set.
            'options': {k: v for k, v in options.items() if k != 'correction_weight'},
            'n_features': int(sum(len(FEATURE_GROUPS[group]) for group in feature_groups)),
            'skipped_folds': skipped,
        }
        if np.any(scored):
            predicted = np.array(CLASSES)[np.argmax(proba[scored], axis=1)]
            result.update(_scores(y[scored], predicted))
            result.update(_probability_scores(y[scored], proba[scored]))
            result['fold_macro_f1'] = [float(value) for value in fold_macro_f1]
            result['fold_macro_f1_mean'] = float(np.mean(fold_macro_f1))
            result['fold_macro_f1_sd'] = float(np.std(fold_macro_f1))
        report['models'][name] = result
        predictions[name] = proba
    return (report, predictions) if return_predictions else report


def format_benchmark(report):
    """Return a plain-text summary of a benchmark report."""
    lines = [
        f'{report["n_clusters"]} labelled clusters from {report["n_datasets"]} datasets, '
        f'{report["n_splits"]}-fold cross-validation grouped by dataset.',
        'Labels: ' + ', '.join(f'{k} {v}' for k, v in report['class_counts'].items()) + '.',
        '',
    ]

    def per_class(scores):
        return '  '.join(
            f'{name} P {c["precision"]:.3f} R {c["recall"]:.3f} F1 {c["f1"]:.3f} (n={c["support"]})'
            for name, c in scores['per_class'].items()
        )

    lines.append('Baselines')
    for name, scores in report['baselines'].items():
        if not scores['n']:
            lines.append(f'  {name}: no labelled cluster.')
            continue
        lines.append(
            f'  {name}: n {scores["n"]}, accuracy {scores["accuracy"]:.3f}, '
            f'macro-F1 {scores["macro_f1"]:.3f}'
        )
        lines.append(f'    {per_class(scores)}')
    lines.append('')
    lines.append('Models')
    for name, result in report['models'].items():
        if 'accuracy' not in result:
            lines.append(f'  {name}: not scored ({result["skipped_folds"][0]["reason"]})')
            continue
        lines.append(
            f'  {name}: accuracy {result["accuracy"]:.3f}, macro-F1 {result["macro_f1"]:.3f} '
            f'(folds {result["fold_macro_f1_mean"]:.3f} +/- {result["fold_macro_f1_sd"]:.3f}), '
            f'Brier {result["brier"]:.3f}'
        )
        lines.append(f'    {per_class(result)}')
        matrix = result['confusion_matrix']['rows_true_columns_predicted']
        lines.append(
            f'    confusion (rows true, columns predicted; {", ".join(CLASSES)}): {matrix}'
        )
        lines.append(
            '    accepted at confidence: '
            + '  '.join(
                f'>={row["threshold"]:g}: {100 * row["coverage"]:.0f}% of clusters, '
                + (f'accuracy {row["accuracy"]:.3f}' if row['accuracy'] is not None else 'none')
                for row in result['coverage']
            )
        )
        if result['skipped_folds']:
            lines.append(f'    {len(result["skipped_folds"])} folds skipped: too few labels.')
    return '\n'.join(lines)
