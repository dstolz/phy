"""Report on the unit classifier's training data and performance, as one HTML file.

`report_data` computes every number that the report shows; `render_report` draws them. The
report only reads the training data: it writes nothing but its own file.

"""

import html
import io
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from phy.cluster._unit_classifier import CLASSES, relevant_options, sklearn_version
from phy.cluster._unit_features import CANONICAL_TIMES_MS, FEATURE_GROUPS, FEATURE_NAMES

from ._classifier import SORTER_LABEL_FIELD, benchmark_training_set, format_settings
from ._classifier_io import (
    classifier_status,
    read_classifier_metadata,
    read_dataset_entries,
    read_settings,
    store_dir,
    training_set,
)

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT = 'unit_classifier_report.html'

# Bins of the feature histograms, drawn between these percentiles of the finite values.
N_BINS = 30
HISTOGRAM_PERCENTILES = (1, 99)
# Clusters of each group drawn in the two-dimensional view.
MAX_SCATTER_PER_GROUP = 5000
# Rows of the table of confident disagreements.
MAX_DISAGREEMENTS = 100

# Colours. The three groups take the first three slots of a categorical palette checked for
# colour-blind separation between every pair; everything else is one hue or gray.
GROUP_COLORS = dict(zip(CLASSES, ('#257de0', '#f47230', '#00b894')))
ACCENT = '#257de0'
MUTED = '#9c9c9c'
INK = '#191919'
INK_SECONDARY = '#666666'
GRID = '#e7e7e7'
AXIS = '#c2c2c2'
BLUE_RAMP = (
    '#cce3fd',
    '#b6d5f8',
    '#9dc8f7',
    '#84b9f3',
    '#6aabf1',
    '#519ced',
    '#338ced',
    '#257de0',
    '#2370cd',
    '#1b64be',
    '#1757ac',
    '#0f4a96',
    '#0e3d7e',
)


# ------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------


def _jsonable(value):
    """Convert numpy values for JSON. A number that is not finite becomes None."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _dataset_labels(rows):
    """Short names for datasets: the end of their path, with their id when two are alike."""
    labels = []
    for row in rows:
        # A path written on Windows is also split when the report is made elsewhere.
        parts = [part for part in re.split(r'[\\/]+', str(row.get('dataset_path') or '')) if part]
        labels.append('/'.join(parts[-2:]) if parts else row['dataset_id'])
    return [
        f'{label} [{row["dataset_id"][:6]}]' if labels.count(label) > 1 else label
        for label, row in zip(labels, rows)
    ]


def _datasets(entries, data):
    rows = []
    for entry in entries:
        summary = data.report[entry.dataset_id]
        rows.append(
            {
                'dataset_id': entry.dataset_id,
                'dataset_path': summary['dataset_path'],
                'source': entry.metadata.get('source'),
                'saved_at': summary['saved_at'],
                'used': summary['used'],
                'n_used': int(sum(summary['used'].values())),
                'not_labelled': summary['not_labelled'],
                'accepted_in_bulk': summary['accepted_in_bulk'],
                'corrections': summary['corrections'],
                'has_raw': entry.metadata.get('has_raw'),
            }
        )
    rows.sort(key=lambda row: (str(row['dataset_path']), row['dataset_id']))
    for row, label in zip(rows, _dataset_labels(rows)):
        row['label'] = label
    return rows


def _waveforms(W, y):
    groups = {}
    for name in CLASSES:
        rows = W[y == name]
        groups[name] = {'n': int(len(rows))}
        if len(rows):
            q25, median, q75 = np.percentile(rows, [25, 50, 75], axis=0)
            groups[name].update(median=median, q25=q25, q75=q75)
    return {'times_ms': CANONICAL_TIMES_MS, 'groups': groups}


def _feature_distributions(X, y):
    """Histogram of every feature for every group, on bins shared by the groups."""
    features = []
    for group, names in FEATURE_GROUPS.items():
        for name in names:
            column = X[:, FEATURE_NAMES.index(name)]
            finite = np.isfinite(column)
            item = {'name': name, 'group': group, 'edges': None, 'groups': {}}
            edges = None
            if np.any(finite):
                low, high = np.percentile(column[finite], HISTOGRAM_PERCENTILES)
                if low == high:
                    low, high = low - 0.5, high + 0.5
                edges = np.linspace(low, high, N_BINS + 1)
                item['edges'] = edges
            for label in CLASSES:
                in_group = y == label
                values = column[finite & in_group]
                summary = {
                    'n': int(np.sum(in_group)),
                    'n_finite': int(len(values)),
                    'n_missing': int(np.sum(in_group & ~finite)),
                }
                if edges is not None:
                    counts, _ = np.histogram(values, bins=edges)
                    summary.update(
                        counts=counts,
                        n_below=int(np.sum(values < edges[0])),
                        n_above=int(np.sum(values > edges[-1])),
                    )
                if len(values):
                    q25, median, q75 = np.percentile(values, [25, 50, 75])
                    summary.update(q25=q25, median=median, q75=q75)
                item['groups'][label] = summary
            features.append(item)
    return features


def _missing(features, n_clusters):
    rows = []
    for item in features:
        n_missing = sum(summary['n_missing'] for summary in item['groups'].values())
        if n_missing:
            rows.append(
                {
                    'name': item['name'],
                    'group': item['group'],
                    'n_missing': int(n_missing),
                    'fraction': n_missing / n_clusters,
                }
            )
    return rows


def _projection(X, y, feature_groups, random_state=0):
    """First two principal components of the standardized features of some groups.

    Missing values take the median of their feature. All clusters define the components;
    at most `MAX_SCATTER_PER_GROUP` clusters of each group are returned for drawing.

    """
    names = [name for group in feature_groups for name in FEATURE_GROUPS[group]]
    n_features = len(names)
    Z = X[:, [FEATURE_NAMES.index(name) for name in names]].astype(np.float64)
    Z[~np.isfinite(Z)] = np.nan
    used = [j for j in range(Z.shape[1]) if np.sum(np.isfinite(Z[:, j])) >= 2]
    Z = Z[:, used]
    if Z.shape[0] < 3 or Z.shape[1] < 2:
        return None
    median = np.nanmedian(Z, axis=0)
    Z = np.where(np.isfinite(Z), Z, median)
    scale = Z.std(axis=0)
    Z = (Z[:, scale > 0] - Z.mean(axis=0)[scale > 0]) / scale[scale > 0]
    names = [names[j] for j, keep in zip(used, scale > 0) if keep]
    if Z.shape[1] < 2:
        return None
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    # The sign of a component is arbitrary: make its largest loading positive.
    signs = np.sign(Vt[np.arange(2), np.argmax(np.abs(Vt[:2]), axis=1)])
    scores = U[:, :2] * S[:2] * signs
    explained = S**2 / np.sum(S**2)

    rng = np.random.default_rng(random_state)
    shown, n_shown = [], {}
    for label in CLASSES:
        rows = np.flatnonzero(y == label)
        if len(rows) > MAX_SCATTER_PER_GROUP:
            rows = rng.choice(rows, MAX_SCATTER_PER_GROUP, replace=False)
        n_shown[label] = int(len(rows))
        shown.append(rows)
    # In a random order, so that no group is drawn over the others.
    shown = rng.permutation(np.concatenate(shown))
    return {
        'features': names,
        'n_features': n_features,
        'explained_variance': explained[:2],
        'n_shown': n_shown,
        'n_total': {label: int(np.sum(y == label)) for label in CLASSES},
        'x': scores[shown, 0],
        'y': scores[shown, 1],
        'group': y[shown],
    }


def _emphasized_model(report, settings):
    """The benchmarked configuration that the settings select, or else the first one."""
    options = relevant_options(settings['backend'], settings.get('options'))
    options.pop('correction_weight')
    wanted = (settings['backend'], list(settings['feature_groups']), options)
    for name, result in report['models'].items():
        if (result['backend'], result['feature_groups'], result['options']) == wanted:
            return name, True
    return next(iter(report['models'])), False


def _performance(data, datasets, settings, progress=None):
    """Benchmark with whole datasets held out, and what it says of datasets and clusters."""
    n_datasets = len(np.unique(data.groups))
    if n_datasets < 2:
        return {
            'unavailable': (
                'Performance is measured on datasets held out from training, which needs at '
                f'least two datasets. The training data hold {n_datasets}.'
            )
        }
    report, predictions = benchmark_training_set(
        data, settings=settings, return_predictions=True, progress=progress
    )
    name, matches_settings = _emphasized_model(report, settings)
    proba = predictions[name]
    scored = np.all(np.isfinite(proba), axis=1)
    best = np.argmax(np.where(np.isfinite(proba), proba, -1), axis=1)
    predicted = np.array(CLASSES)[best]
    confidence = proba[np.arange(len(proba)), best]
    correct = predicted == data.y
    by_id = {row['dataset_id']: row for row in datasets}

    per_dataset = []
    for dataset_id in np.unique(data.groups):
        rows = scored & (data.groups == dataset_id)
        per_dataset.append(
            {
                'dataset_id': str(dataset_id),
                'label': by_id[str(dataset_id)]['label'],
                'dataset_path': by_id[str(dataset_id)]['dataset_path'],
                'n': int(np.sum(rows)),
                'n_correct': int(np.sum(correct[rows])),
                'accuracy': float(np.mean(correct[rows])) if np.any(rows) else None,
            }
        )
    per_dataset.sort(key=lambda row: (row['accuracy'] is None, row['accuracy'], row['label']))

    wrong = np.flatnonzero(scored & ~correct)
    order = sorted(wrong, key=lambda i: (-confidence[i], data.groups[i], data.cluster_ids[i]))
    disagreements = [
        {
            'dataset_id': str(data.groups[i]),
            'label': by_id[str(data.groups[i])]['label'],
            'dataset_path': by_id[str(data.groups[i])]['dataset_path'],
            'cluster_id': int(data.cluster_ids[i]),
            'group': str(data.y[i]),
            'predicted': str(predicted[i]),
            'confidence': float(confidence[i]),
        }
        for i in order[:MAX_DISAGREEMENTS]
    ]
    return {
        'report': report,
        'model': name,
        'model_matches_settings': matches_settings,
        'n_scored': int(np.sum(scored)),
        'per_dataset': per_dataset,
        'n_disagreements': int(len(wrong)),
        'disagreements': disagreements,
    }


def _sessions(entries, datasets):
    """Agreement between the groups saved in curation sessions and the suggestions shown."""
    by_id = {row['dataset_id']: row for row in datasets}
    rows = []
    for entry in entries:
        shown = entry.suggestions != ''
        if entry.metadata.get('source') != 'curation session' or not np.any(shown):
            continue
        labelled = np.isin(entry.labels, CLASSES)
        counted = shown & labelled & ~entry.bulk_accepted
        n = int(np.sum(counted))
        n_agree = int(np.sum(counted & (entry.suggestions == entry.labels)))
        rows.append(
            {
                'dataset_id': entry.dataset_id,
                'label': by_id[entry.dataset_id]['label'],
                'dataset_path': entry.metadata.get('dataset_path'),
                'saved_at': entry.metadata.get('saved_at'),
                'model_id': entry.metadata.get('model_id'),
                'n': n,
                'n_agree': n_agree,
                'agreement': n_agree / n if n else None,
                'n_accepted_in_bulk': int(np.sum(shown & labelled & entry.bulk_accepted)),
            }
        )
    rows.sort(key=lambda row: (str(row['saved_at']), row['dataset_id']))
    return rows


def report_data(store, benchmark=True, progress=None):
    """Compute everything that the report shows, from the training data in `store`.

    Parameters
    ----------
    store : Path
        Directory of the training data and model.
    benchmark : bool
        Whether to measure the classifier on held-out datasets, which fits several models.
    progress : function, optional
        Called with a line of text before every model is fitted.

    Returns
    -------
    data : dict
        Plain numbers and arrays, one item per part of the report.

    """
    import phy

    store = Path(store)
    entries, skipped = read_dataset_entries(store)
    settings = read_settings(store)
    data = training_set(entries, settings['options']['correction_weight'])
    datasets = _datasets(entries, data)
    features = _feature_distributions(data.X, data.y)
    try:
        status = classifier_status(store)
    except ImportError as e:
        status = str(e)
    if not benchmark:
        performance = None
    elif not len(data.y):
        performance = {'unavailable': 'There are no training data.'}
    else:
        performance = _performance(data, datasets, settings, progress=progress)
    return {
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'phy': phy.__build_label__,
        'store': str(store),
        'sklearn_version': sklearn_version(),
        'settings': settings,
        'model': read_classifier_metadata(store),
        'model_status': status,
        'skipped_entries': skipped,
        'n_clusters': int(len(data.y)),
        'class_counts': {name: int(np.sum(data.y == name)) for name in CLASSES},
        'datasets': datasets,
        'waveforms': _waveforms(data.W, data.y),
        'features': features,
        'missing': _missing(features, max(1, len(data.y))),
        'projection': _projection(data.X, data.y, settings['feature_groups']),
        'performance': performance,
        'sessions': _sessions(entries, datasets),
    }


# ------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------


_RC = {
    'font.family': 'sans-serif',
    'font.size': 9,
    'axes.titlesize': 9,
    'axes.labelsize': 9,
    'axes.titlecolor': INK,
    'axes.labelcolor': INK_SECONDARY,
    'axes.edgecolor': AXIS,
    'axes.linewidth': 0.75,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.axisbelow': True,
    'axes.grid': False,
    'grid.color': GRID,
    'grid.linewidth': 0.75,
    'xtick.color': INK_SECONDARY,
    'ytick.color': INK_SECONDARY,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'xtick.major.width': 0.75,
    'ytick.major.width': 0.75,
    'legend.frameon': False,
    'legend.fontsize': 8,
    'lines.linewidth': 1.5,
    'lines.markersize': 6,
    'text.color': INK,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
    # Text as outlines: the figure looks the same whatever fonts the reader has.
    'svg.fonttype': 'path',
}


class _Figures:
    """Draw matplotlib figures as SVG markup, the same for the same data."""

    def __init__(self):
        self.count = 0

    def new(self, width, height, **kwargs):
        from matplotlib.figure import Figure

        return Figure(figsize=(width, height), dpi=150, **kwargs)

    def svg(self, figure):
        import matplotlib

        self.count += 1
        buffer = io.StringIO()
        # Ids are derived from the salt: one salt per figure keeps ids apart in the page.
        with matplotlib.rc_context({'svg.hashsalt': f'phy-unit-classifier-{self.count}'}):
            figure.savefig(buffer, format='svg', metadata={'Date': None, 'Creator': None})
        markup = buffer.getvalue()
        markup = markup[markup.index('<svg') :]
        return re.sub(
            r'<svg ', '<svg role="img" style="max-width:100%;height:auto" ', markup, count=1
        )


def _n(value):
    return f'{value:,}'


def _percent(value, digits=1):
    return '–' if value is None else f'{100 * value:.{digits}f}%'


def _score(value):
    return '–' if value is None else f'{value:.3f}'


def _when(timestamp):
    """A saved time, to the minute. Times are stored in UTC."""
    try:
        return datetime.fromisoformat(str(timestamp).replace('Z', '+00:00')).strftime(
            '%Y-%m-%d %H:%M'
        )
    except ValueError:
        return '–' if timestamp is None else str(timestamp)


def _group_handles():
    from matplotlib.lines import Line2D

    return [Line2D([], [], color=GROUP_COLORS[name], label=name) for name in CLASSES]


def _figure_groups_per_dataset(figures, datasets):
    from matplotlib.patches import Patch

    n = len(datasets)
    figure = figures.new(8.5, 0.9 + 0.28 * n, layout='constrained')
    ax = figure.add_subplot()
    positions = np.arange(n)[::-1]
    left = np.zeros(n)
    for name in CLASSES:
        counts = np.array([row['used'][name] for row in datasets], dtype=np.float64)
        # A white edge is the gap between the segments.
        ax.barh(
            positions, counts, left=left, height=0.6, color=GROUP_COLORS[name], edgecolor='white'
        )
        left += counts
    for position, total in zip(positions, left):
        ax.annotate(
            _n(int(total)),
            (total, position),
            xytext=(4, 0),
            textcoords='offset points',
            va='center',
            fontsize=8,
            color=INK_SECONDARY,
        )
    ax.set_yticks(positions, [row['label'] for row in datasets])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel('Clusters used for training')
    ax.margins(x=0.08)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.xaxis.grid(True)
    figure.legend(
        handles=[Patch(color=GROUP_COLORS[name], label=name) for name in CLASSES],
        loc='outside upper left',
        ncols=3,
    )
    return figures.svg(figure)


def _figure_waveforms(figures, waveforms):
    times = np.asarray(waveforms['times_ms'])
    figure = figures.new(10, 2.5, layout='constrained')
    axes = figure.subplots(1, 4, sharex=True, sharey=True)
    for ax, name in zip(axes, CLASSES):
        group = waveforms['groups'][name]
        ax.set_title(f'{name} (n = {_n(group["n"])})', loc='left')
        if group['n']:
            color = GROUP_COLORS[name]
            ax.fill_between(times, group['q25'], group['q75'], color=color, alpha=0.2, lw=0)
            ax.plot(times, group['median'], color=color)
            axes[3].plot(times, group['median'], color=color, label=name)
    axes[3].set_title('Medians', loc='left')
    axes[3].legend(loc='lower right')
    axes[0].set_ylabel('Normalized amplitude')
    for ax in axes:
        ax.axhline(0, color=AXIS, lw=0.75, zorder=0)
        ax.set_xlabel('Time from trough (ms)')
    return figures.svg(figure)


def _figure_features(figures, features):
    n_columns = 4
    n_rows = int(np.ceil(len(features) / n_columns))
    figure = figures.new(10, 0.5 + 1.55 * n_rows, layout='constrained')
    axes = np.atleast_2d(figure.subplots(n_rows, n_columns, squeeze=False))
    for ax in axes.flat[len(features) :]:
        ax.set_visible(False)
    for ax, item in zip(axes.flat, features):
        ax.set_title(item['name'], loc='left')
        ax.tick_params(labelsize=7)
        ax.locator_params(axis='x', nbins=4)
        ax.locator_params(axis='y', nbins=3)
        if item['edges'] is None:
            ax.text(0.5, 0.5, 'no finite value', transform=ax.transAxes, ha='center', va='center')
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        for name in CLASSES:
            summary = item['groups'][name]
            if summary['n_finite']:
                share = np.asarray(summary['counts']) / summary['n_finite']
                ax.stairs(share, item['edges'], color=GROUP_COLORS[name], lw=1.2, alpha=0.85)
        ax.set_ylim(bottom=0)
    figure.legend(handles=_group_handles(), loc='outside upper left', ncols=3)
    figure.supylabel("Share of the group's clusters", fontsize=9, color=INK_SECONDARY)
    return figures.svg(figure)


def _figure_missing(figures, missing):
    n = len(missing)
    figure = figures.new(7, 0.7 + 0.26 * n, layout='constrained')
    ax = figure.add_subplot()
    positions = np.arange(n)[::-1]
    fractions = np.array([row['fraction'] for row in missing])
    ax.barh(positions, 100 * fractions, height=0.6, color=ACCENT)
    for position, fraction in zip(positions, fractions):
        ax.annotate(
            _percent(fraction),
            (100 * fraction, position),
            xytext=(4, 0),
            textcoords='offset points',
            va='center',
            fontsize=8,
            color=INK_SECONDARY,
        )
    ax.set_yticks(positions, [row['name'] for row in missing])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel('Clusters without a value (%)')
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.xaxis.grid(True)
    return figures.svg(figure)


def _figure_projection(figures, projection):
    from matplotlib.lines import Line2D

    figure = figures.new(6.5, 5, layout='constrained')
    ax = figure.add_subplot()
    groups = np.asarray(projection['group'])
    colors = np.array([GROUP_COLORS[name] for name in groups])
    # Fewer points are drawn larger.
    size = 30 if len(groups) < 500 else 12 if len(groups) < 5000 else 5
    ax.scatter(
        projection['x'], projection['y'], c=colors, s=size, alpha=0.55, lw=0, rasterized=True
    )
    first, second = projection['explained_variance']
    ax.set_xlabel(f'Component 1 ({_percent(first)} of the variance)')
    ax.set_ylabel(f'Component 2 ({_percent(second)} of the variance)')
    ax.grid(True)
    handles = [
        Line2D(
            [],
            [],
            marker='o',
            ls='',
            color=GROUP_COLORS[name],
            label=f'{name} ({_n(projection["n_shown"][name])} drawn)',
        )
        for name in CLASSES
    ]
    figure.legend(handles=handles, loc='outside upper left', ncols=3)
    return figures.svg(figure)


def _comparison_rows(performance):
    """Baselines and models, with their scores when they have some."""
    report = performance['report']
    rows = []
    for name, scores in report['baselines'].items():
        rows.append({'name': name, 'kind': 'baseline', **scores})
    for name, result in report['models'].items():
        rows.append({'name': name, 'kind': 'model', **result})
    return rows


def _figure_comparison(figures, performance):
    rows = _comparison_rows(performance)
    n = len(rows)
    figure = figures.new(9, 0.9 + 0.34 * n, layout='constrained')
    axes = figure.subplots(1, 2, sharey=True)
    positions = np.arange(n)[::-1]
    for ax, key, title in zip(axes, ('macro_f1', 'accuracy'), ('Macro-F1', 'Accuracy')):
        ax.set_title(title, loc='left')
        for position, row in zip(positions, rows):
            value = row.get(key) if row.get('n') else None
            if value is None:
                ax.annotate(
                    'not scored', (0.02, position), va='center', fontsize=8, color=INK_SECONDARY
                )
                continue
            emphasized = row['name'] == performance['model'] and row['kind'] == 'model'
            if key == 'macro_f1' and row.get('fold_macro_f1'):
                folds = row['fold_macro_f1']
                # Ticks taller than the dot, so that folds close to it stay visible.
                ax.plot(
                    folds,
                    [position] * len(folds),
                    '|',
                    ms=11,
                    mew=1,
                    color=INK_SECONDARY,
                    zorder=2,
                )
            ax.plot(
                [value],
                [position],
                'o',
                ms=7,
                color=ACCENT if emphasized else MUTED,
                mec='white',
                mew=1.5,
                zorder=3,
            )
            ax.annotate(
                _score(value),
                (value, position),
                xytext=(8, 0),
                textcoords='offset points',
                va='center',
                fontsize=8,
                color=INK_SECONDARY,
            )
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.grid(True)
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks(positions, [row['name'] for row in rows])
    axes[0].set_ylim(-0.6, n - 0.4)
    return figures.svg(figure)


def _figure_precision_recall(figures, performance, series):
    """`series` is `[(label, scores, color)]`."""
    from matplotlib.lines import Line2D

    figure = figures.new(9, 1.9, layout='constrained')
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    measures = ('precision', 'recall')
    offsets = np.linspace(0.14, -0.14, len(series)) if len(series) > 1 else [0]
    for ax, name in zip(axes, CLASSES):
        support = series[0][1]['per_class'][name]['support']
        ax.set_title(f'{name} (n = {_n(support)})', loc='left')
        for (_, scores, color), offset in zip(series, offsets):
            for position, measure in zip((1, 0), measures):
                ax.plot(
                    [scores['per_class'][name][measure]],
                    [position + offset],
                    'o',
                    ms=7,
                    color=color,
                    mec='white',
                    mew=1.5,
                    clip_on=False,
                )
        ax.set_xlim(0, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.grid(True)
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks((1, 0), measures)
    axes[0].set_ylim(-0.6, 1.6)
    if len(series) > 1:
        handles = [
            Line2D([], [], marker='o', ls='', color=color, label=label)
            for label, _, color in series
        ]
        figure.legend(handles=handles, loc='outside upper left', ncols=len(series))
    return figures.svg(figure)


def _figure_confusion(figures, matrices):
    """`matrices` is `[(title, counts)]`, rows being the saved groups."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list('blue', BLUE_RAMP)
    figure = figures.new(3.9 * len(matrices), 3.5, layout='constrained')
    axes = np.atleast_1d(figure.subplots(1, len(matrices)))
    for ax, (title, counts) in zip(axes, matrices):
        counts = np.asarray(counts, dtype=np.float64)
        totals = counts.sum(axis=1, keepdims=True)
        share = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        # White lines are the gaps between the cells.
        for edge in np.arange(1, len(CLASSES)) - 0.5:
            ax.axhline(edge, color='white', lw=2)
            ax.axvline(edge, color='white', lw=2)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                text = f'{_n(int(counts[i, j]))}\n'
                text += _percent(share[i, j], 0) if totals[i, 0] else '–'
                ax.text(
                    j,
                    i,
                    text,
                    ha='center',
                    va='center',
                    fontsize=8.5,
                    color='white' if share[i, j] > 0.5 else INK,
                )
        ax.set_title(title, loc='left')
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel('Predicted group')
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel('Saved group')
    return figures.svg(figure)


def _figure_calibration(figures, reliability):
    figure = figures.new(4.6, 5, layout='constrained')
    top, bottom = figure.subplots(2, 1, sharex=True, height_ratios=(3, 1))
    top.plot([0, 1], [0, 1], color=AXIS, lw=0.75)
    top.annotate('perfect calibration', (0.03, 0.08), fontsize=8, color=INK_SECONDARY, rotation=0)
    top.plot(
        [row['mean_confidence'] for row in reliability],
        [row['accuracy'] for row in reliability],
        'o-',
        color=ACCENT,
        mec='white',
        mew=1.5,
        ms=7,
        clip_on=False,
    )
    top.set_xlim(0, 1)
    top.set_ylim(0, 1.02)
    top.set_ylabel('Share of suggestions that are right')
    top.grid(True)
    centers = [np.mean(row['confidence_range']) for row in reliability]
    bottom.bar(centers, [row['n'] for row in reliability], width=0.08, color=MUTED)
    bottom.set_ylabel('Clusters')
    bottom.set_xlabel('Confidence of the suggestion')
    bottom.yaxis.grid(True)
    return figures.svg(figure)


def _figure_coverage(figures, coverage):
    figure = figures.new(5.2, 4.2, layout='constrained')
    top, bottom = figure.subplots(2, 1, sharex=True)
    positions = np.arange(len(coverage))
    scored = [(p, row['accuracy']) for p, row in zip(positions, coverage) if row['n']]
    if scored:
        top.plot(*zip(*scored), 'o-', color=ACCENT, mec='white', mew=1.5, ms=7, clip_on=False)
    top.set_ylabel('Accuracy of the\naccepted suggestions')
    top.set_ylim(top=1)
    top.grid(True)
    bottom.plot(
        positions,
        [100 * row['coverage'] for row in coverage],
        'o-',
        color=MUTED,
        mec='white',
        mew=1.5,
        ms=7,
        clip_on=False,
    )
    bottom.set_ylabel('Clusters accepted (%)')
    bottom.set_ylim(0, 100)
    bottom.grid(True)
    bottom.set_xticks(positions, [f'≥ {row["threshold"]:g}' for row in coverage])
    bottom.set_xlabel('Confidence threshold')
    return figures.svg(figure)


def _figure_per_dataset(figures, per_dataset, pooled):
    rows = [row for row in per_dataset if row['accuracy'] is not None]
    n = len(rows)
    figure = figures.new(8.5, 0.9 + 0.28 * n, layout='constrained')
    ax = figure.add_subplot()
    positions = np.arange(n)[::-1]
    ax.axvline(pooled, color=AXIS, lw=0.75)
    ax.annotate(
        f'all datasets: {_score(pooled)}',
        (pooled, n - 0.45),
        xytext=(-4, 0),
        textcoords='offset points',
        ha='right',
        va='bottom',
        fontsize=8,
        color=INK_SECONDARY,
    )
    ax.plot(
        [row['accuracy'] for row in rows],
        positions,
        'o',
        ms=7,
        color=ACCENT,
        mec='white',
        mew=1.5,
    )
    ax.set_yticks(positions, [f'{row["label"]} (n = {_n(row["n"])})' for row in rows])
    ax.set_ylim(-0.6, n + 0.1)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel('Accuracy on the dataset, by models that were not trained on it')
    ax.grid(True)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    return figures.svg(figure)


# ------------------------------------------------------------------------------
# HTML
# ------------------------------------------------------------------------------


_CSS = """
body { margin: 0; background: #f9f9f9; color: #191919;
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1000px; margin: 0 auto; padding: 24px 20px 64px; }
h1 { font-size: 26px; margin: 8px 0 4px; }
h2 { font-size: 20px; margin: 44px 0 4px; padding-top: 16px; border-top: 1px solid #e7e7e7; }
h3 { font-size: 16px; margin: 0 0 2px; }
p { margin: 6px 0; max-width: 75ch; }
.meta, figcaption, .note { color: #666666; font-size: 13.5px; }
figure { margin: 18px 0; padding: 16px 18px; background: #ffffff;
  border: 1px solid rgba(11,11,11,0.10); border-radius: 8px; }
figure svg { display: block; margin: 10px 0 6px; }
figcaption { max-width: 80ch; }
details { margin-top: 8px; font-size: 13.5px; }
summary { cursor: pointer; color: #666666; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; margin: 8px 0; font-size: 13px;
  font-variant-numeric: tabular-nums; }
th, td { padding: 3px 10px; text-align: right; border-bottom: 1px solid #e7e7e7;
  white-space: nowrap; }
th { color: #666666; font-weight: 600; }
th:first-child, td:first-child, td.text, th.text { text-align: left; }
td.path { white-space: normal; word-break: break-all; min-width: 14em; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 5px; vertical-align: baseline; }
.warning { background: #fff8e6; border: 1px solid #f2d48a; border-radius: 8px;
  padding: 10px 14px; margin: 14px 0; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 2px 16px; margin: 10px 0;
  font-size: 14px; }
dt { color: #666666; }
dd { margin: 0; word-break: break-all; }
"""


def _e(value):
    return html.escape('' if value is None else str(value))


def _group_cell(name):
    color = GROUP_COLORS.get(name)
    swatch = f'<span class="swatch" style="background:{color}"></span>' if color else ''
    return f'{swatch}{_e(name)}'


def _table(headers, rows, text_columns=(), path_columns=(), raw_columns=()):
    """An HTML table. Cells are escaped, except those of `raw_columns`."""
    parts = ['<div class="scroll"><table><thead><tr>']
    for index, header in enumerate(headers):
        css = ' class="text"' if index in text_columns or index in path_columns else ''
        parts.append(f'<th{css}>{_e(header)}</th>')
    parts.append('</tr></thead><tbody>')
    for row in rows:
        parts.append('<tr>')
        for index, cell in enumerate(row):
            css = ''
            if index in path_columns:
                css = ' class="text path"'
            elif index in text_columns:
                css = ' class="text"'
            parts.append(f'<td{css}>{cell if index in raw_columns else _e(cell)}</td>')
        parts.append('</tr>')
    parts.append('</tbody></table></div>')
    return ''.join(parts)


def _block(title, caption, svg=None, table=None, table_open=False):
    parts = [f'<figure><h3>{_e(title)}</h3>']
    if svg:
        parts.append(svg)
    parts.append(f'<figcaption>{caption}</figcaption>')
    if table and (table_open or not svg):
        parts.append(table)
    elif table:
        parts.append(f'<details><summary>Table of values</summary>{table}</details>')
    parts.append('</figure>')
    return ''.join(parts)


def _header(data):
    model = data['model']
    if model is None:
        model_text = 'none trained'
    else:
        model_text = (
            f'{model.get("model_id")}, trained {model.get("trained_at")} on '
            f'{_n(sum(model.get("n_rows", {}).values()))} clusters from '
            f'{model.get("n_datasets")} datasets; '
            + ('up to date' if data['model_status'] is None else data['model_status'])
        )
    settings = data['settings']
    items = [
        ('Generated (UTC)', _when(data['generated_at'])),
        ('phy', data['phy']),
        ('scikit-learn', data['sklearn_version']),
        ('Training data', data['store']),
        ('Settings', format_settings(settings)),
        ('Model', model_text),
    ]
    rows = ''.join(f'<dt>{_e(key)}</dt><dd>{_e(value)}</dd>' for key, value in items)
    return f'<h1>Unit classifier report</h1><dl>{rows}</dl>'


def _training_section(figures, data):
    counts = data['class_counts']
    datasets = data['datasets']
    parts = ['<h2>1. Training data</h2>']
    parts.append(
        f'<p>{_n(data["n_clusters"])} clusters from {_n(len(datasets))} datasets train the '
        f'model: {", ".join(f"{_n(counts[name])} {name}" for name in CLASSES)}. A cluster is '
        'used if its saved group is good, mua or noise and was not accepted in bulk without '
        'being verified since.</p>'
    )
    if data['skipped_entries']:
        ignored = ', '.join(f'{_e(k)} ({_e(v)})' for k, v in data['skipped_entries'].items())
        parts.append(
            f'<p class="warning">Files of the training data that are ignored: {ignored}.</p>'
        )
    if not data['n_clusters']:
        parts.append(
            '<p>There are no training data. Add curated datasets with '
            '<code>phy classifier-train</code>.</p>'
        )
        return ''.join(parts)

    table = _table(
        [
            'Dataset',
            *CLASSES,
            'No group',
            'Bulk, unused',
            'Corrected',
            'Raw data',
            'Source',
            'Saved (UTC)',
            'Id',
            'Path',
        ],
        [
            [
                row['label'],
                *(_n(row['used'][name]) for name in CLASSES),
                _n(row['not_labelled']),
                _n(row['accepted_in_bulk']),
                _n(row['corrections']),
                {True: 'yes', False: 'no'}.get(row['has_raw'], '–'),
                row['source'],
                _when(row['saved_at']),
                row['dataset_id'],
                row['dataset_path'],
            ]
            for row in datasets
        ],
        text_columns=(0, 8, 9, 10),
        path_columns=(11,),
    )
    weight = data['settings']['options']['correction_weight']
    parts.append(
        _block(
            'Groups per dataset',
            'Clusters of each dataset that train the model, by saved group. In the table: '
            '<em>No group</em> counts clusters without a good, mua or noise group; '
            '<em>Bulk, unused</em> counts groups accepted in bulk and not verified since; '
            '<em>Corrected</em> counts saved groups that differ from the suggestion shown, '
            f'which have a weight of {weight:g} in training (1 for the other groups).',
            _figure_groups_per_dataset(figures, datasets),
            table,
            # A long table is folded.
            table_open=len(datasets) <= 12,
        )
    )

    waveforms = data['waveforms']
    times = np.asarray(waveforms['times_ms'])
    present = [name for name in CLASSES if waveforms['groups'][name]['n']]
    table = _table(
        ['Time (ms)', *(f'{name} {q}' for name in present for q in ('q25', 'median', 'q75'))],
        [
            [
                f'{time:g}',
                *(
                    f'{waveforms["groups"][name][q][i]:.3f}'
                    for name in present
                    for q in ('q25', 'median', 'q75')
                ),
            ]
            for i, time in enumerate(times)
        ],
    )
    parts.append(
        _block(
            'Waveform per group',
            'Template on the peak channel, aligned on its trough, resampled to a common time '
            'base and scaled to unit amplitude: the waveform that the model receives. Line: '
            'median across the clusters of the group at each time. Band: 25th to 75th '
            'percentile.',
            _figure_waveforms(figures, waveforms),
            table,
        )
    )

    low, high = HISTOGRAM_PERCENTILES
    for group in FEATURE_GROUPS:
        items = [item for item in data['features'] if item['group'] == group]
        rows = []
        for item in items:
            for name in CLASSES:
                summary = item['groups'][name]
                edges = item['edges']
                rows.append(
                    [
                        item['name'],
                        name,
                        _n(summary['n_finite']),
                        _n(summary['n_missing']),
                        *(
                            f'{summary[q]:.4g}' if q in summary else '–'
                            for q in ('q25', 'median', 'q75')
                        ),
                        f'{edges[0]:.4g} to {edges[-1]:.4g}' if edges is not None else '–',
                        _n(summary.get('n_below', 0) + summary.get('n_above', 0)),
                    ]
                )
        used = (
            ''
            if group in data['settings']['feature_groups']
            else (' <strong>The current settings do not give this group to the model.</strong>')
        )
        parts.append(
            _block(
                f'Features: {group}',
                f'Histogram of each feature for each group, on {N_BINS} bins shared by the '
                f'groups, between the {low}st and {high}th percentile of the feature over '
                'all clusters. Each histogram is divided by the number of clusters of its '
                'group that have a value, so groups of different sizes compare. Values '
                'outside the drawn range and missing values are counted in the table, not '
                f'drawn.{used}',
                _figure_features(figures, items),
                _table(
                    [
                        'Feature',
                        'Group',
                        'With a value',
                        'Missing',
                        'q25',
                        'Median',
                        'q75',
                        'Range drawn',
                        'Outside the range',
                    ],
                    rows,
                    text_columns=(0, 1),
                ),
            )
        )

    if data['missing']:
        parts.append(
            _block(
                'Missing values',
                'Share of the training clusters for which a feature has no finite value. '
                'Raw-data features are missing for datasets whose raw data were not '
                'available. Features that are never missing are not listed.',
                _figure_missing(figures, data['missing']),
                _table(
                    ['Feature', 'Feature group', 'Clusters without a value', 'Share'],
                    [
                        [
                            row['name'],
                            row['group'],
                            _n(row['n_missing']),
                            _percent(row['fraction']),
                        ]
                        for row in data['missing']
                    ],
                    text_columns=(0, 1),
                ),
            )
        )
    else:
        parts.append('<p class="note">No feature has a missing value.</p>')

    projection = data['projection']
    if projection is not None:
        total, shown = projection['n_total'], projection['n_shown']
        sampled = [
            f'{_n(shown[name])} of {_n(total[name])} {name}'
            for name in CLASSES
            if shown[name] < total[name]
        ]
        sample_text = (
            f' Drawn: a random sample of {", ".join(sampled)}; the other groups in full.'
            if sampled
            else ' Every training cluster is drawn.'
        )
        parts.append(
            _block(
                'Two-dimensional view of the features',
                f'First two principal components of {len(projection["features"])} of the '
                f'{projection["n_features"]} features that the current settings give the '
                'model: those that vary. Each is standardized, and its missing values '
                'replaced by its median. All training '
                f'clusters define the components.{sample_text} This is a linear view of '
                'two directions: groups that overlap here may still be separated by the '
                'model, which uses every feature and the waveform. The coordinates are in '
                'the data embedded in this file.',
                _figure_projection(figures, projection),
            )
        )
    return ''.join(parts)


def _performance_section(figures, data):
    performance = data['performance']
    parts = ['<h2>2. Performance on held-out datasets</h2>']
    if performance is None:
        parts.append('<p>Not measured: the report was made with <code>--no-benchmark</code>.</p>')
        return ''.join(parts)
    if 'unavailable' in performance:
        parts.append(f'<p>{_e(performance["unavailable"])}</p>')
        return ''.join(parts)

    report = performance['report']
    name = performance['model']
    result = report['models'][name]
    which = (
        'the model of the current settings'
        if performance['model_matches_settings']
        else 'the default model (the current settings are not among those measured)'
    )
    parts.append(
        f'<p>{_n(report["n_clusters"])} clusters from {report["n_datasets"]} datasets, in '
        f'{report["n_splits"]} folds. Every dataset is held out in turn: each cluster is '
        'labelled by a model fitted without any cluster of its dataset, and that label is '
        'compared with the saved group. No number in this section comes from a model that '
        'saw the cluster it labels.</p>'
        f'<p>The detailed figures are for <strong>{_e(name)}</strong>, {which}.</p>'
    )

    rows = _comparison_rows(performance)
    parts.append(
        _block(
            'Models and baselines',
            'Dot: score over all held-out clusters. Ticks: macro-F1 of each fold '
            '(not available for accuracy, nor for the baselines, which are not fitted). '
            '<em>majority class</em> gives every cluster the most frequent group. '
            f"<em>{SORTER_LABEL_FIELD}</em>, when listed, is the sorter's own label compared "
            'with the saved group, over the clusters that have one.',
            _figure_comparison(figures, performance),
            _table(
                [
                    'Model',
                    'Kind',
                    'Features',
                    'Clusters scored',
                    'Accuracy',
                    'Macro-F1',
                    'Folds, macro-F1',
                    'Brier',
                ],
                [
                    [
                        row['name'],
                        row['kind'],
                        ', '.join(row.get('feature_groups', [])) or '–',
                        _n(row.get('n', 0)),
                        _score(row.get('accuracy')),
                        _score(row.get('macro_f1') if row.get('n') else None),
                        (
                            f'{row["fold_macro_f1_mean"]:.3f} ± {row["fold_macro_f1_sd"]:.3f}'
                            if 'fold_macro_f1_mean' in row
                            else '–'
                        ),
                        _score(row.get('brier')),
                    ]
                    for row in rows
                ],
                text_columns=(0, 1, 2),
            ),
            table_open=True,
        )
    )
    if 'accuracy' not in result:
        reason = result['skipped_folds'][0]['reason'] if result['skipped_folds'] else ''
        parts.append(f'<p class="warning">{_e(name)} could not be scored. {_e(reason)}</p>')
        return ''.join(parts)

    sorter = report['baselines'].get(SORTER_LABEL_FIELD)
    sorter = sorter if sorter and sorter['n'] else None
    series = [(name, result, ACCENT)]
    if sorter:
        series.append((SORTER_LABEL_FIELD, sorter, MUTED))
    scored_rows = [row for row in rows if row.get('n') and 'per_class' in row]
    parts.append(
        _block(
            'Precision and recall per group',
            'Precision: share of the clusters given a group that have it as saved group. '
            'Recall: share of the clusters saved in a group that are given it. n: clusters '
            f'saved in the group among those scored for {_e(name)}.',
            _figure_precision_recall(figures, performance, series),
            _table(
                ['Model', 'Group', 'Precision', 'Recall', 'F1', 'Clusters in the group'],
                [
                    [
                        row['name'],
                        group,
                        _score(row['per_class'][group]['precision']),
                        _score(row['per_class'][group]['recall']),
                        _score(row['per_class'][group]['f1']),
                        _n(row['per_class'][group]['support']),
                    ]
                    for row in scored_rows
                    for group in CLASSES
                ],
                text_columns=(0, 1),
            ),
        )
    )

    matrices = [(name, result['confusion_matrix']['rows_true_columns_predicted'])]
    if sorter:
        matrices.append(
            (SORTER_LABEL_FIELD, sorter['confusion_matrix']['rows_true_columns_predicted'])
        )
    parts.append(
        _block(
            'Confusion matrix',
            'Rows: saved group. Columns: predicted group. Each cell gives the number of '
            'clusters and their share of the row; the colour is the share of the row.',
            _figure_confusion(figures, matrices),
            _table(
                ['Model', 'Saved group', *(f'Predicted {group}' for group in CLASSES)],
                [
                    [title, CLASSES[i], *(_n(int(value)) for value in row)]
                    for title, counts in matrices
                    for i, row in enumerate(counts)
                ],
                text_columns=(0, 1),
            ),
        )
    )

    parts.append(
        _block(
            'Calibration of the confidence',
            'Held-out suggestions grouped by confidence, in ranges of 0.1. Top: share of '
            'each range that equals the saved group, against the mean confidence of the '
            'range; on the diagonal, a confidence of 0.9 means right nine times out of '
            'ten. Bottom: clusters in each range. Ranges with few clusters are uncertain.',
            _figure_calibration(figures, result['reliability']),
            _table(
                ['Confidence', 'Clusters', 'Mean confidence', 'Share right'],
                [
                    [
                        f'{row["confidence_range"][0]:g} to {row["confidence_range"][1]:g}',
                        _n(row['n']),
                        _score(row['mean_confidence']),
                        _score(row['accuracy']),
                    ]
                    for row in result['reliability']
                ],
            ),
        )
    )
    parts.append(
        _block(
            'Accuracy against confidence threshold',
            'What accepting every suggestion at or above a confidence would give on these '
            'datasets. Top: share of the accepted suggestions that equal the saved group. '
            'Bottom: share of all clusters that would be accepted. The top axis does not '
            'start at zero.',
            _figure_coverage(figures, result['coverage']),
            _table(
                ['Threshold', 'Clusters accepted', 'Share accepted', 'Accuracy of those'],
                [
                    [
                        f'≥ {row["threshold"]:g}',
                        _n(row['n']),
                        _percent(row['coverage']),
                        _score(row['accuracy']),
                    ]
                    for row in result['coverage']
                ],
            ),
            table_open=True,
        )
    )

    per_dataset = performance['per_dataset']
    parts.append(
        _block(
            'Accuracy per dataset',
            'Each dataset is scored only by models that were not trained on it. A dataset '
            'far below the others was recorded or curated differently from them, or has '
            'few clusters: read n.',
            _figure_per_dataset(figures, per_dataset, result['accuracy']),
            _table(
                ['Dataset', 'Path', 'Clusters scored', 'Right', 'Accuracy'],
                [
                    [
                        row['label'],
                        row['dataset_path'],
                        _n(row['n']),
                        _n(row['n_correct']),
                        _score(row['accuracy']),
                    ]
                    for row in per_dataset
                ],
                text_columns=(0,),
                path_columns=(1,),
            ),
        )
    )

    disagreements = performance['disagreements']
    shown = (
        f'The {len(disagreements)} with the highest confidence are listed.'
        if performance['n_disagreements'] > len(disagreements)
        else 'All are listed.'
    )
    parts.append(
        _block(
            'Confident disagreements',
            f'{_n(performance["n_disagreements"])} of {_n(performance["n_scored"])} held-out '
            f'clusters are given a group other than their saved one. {shown} Each is either '
            'an error of the model or a group worth a second look; the report cannot tell '
            'which.',
            None,
            _table(
                ['Dataset', 'Cluster', 'Saved group', 'Predicted', 'Confidence', 'Path'],
                [
                    [
                        row['label'],
                        row['cluster_id'],
                        _group_cell(row['group']),
                        _group_cell(row['predicted']),
                        _score(row['confidence']),
                        row['dataset_path'],
                    ]
                    for row in disagreements
                ],
                text_columns=(0, 2, 3),
                path_columns=(5,),
                raw_columns=(2, 3),
            )
            if disagreements
            else '<p class="note">None.</p>',
        )
    )
    return ''.join(parts)


def _sessions_section(data):
    sessions = data['sessions']
    parts = ['<h2>3. Agreement in curation sessions</h2>']
    if not sessions:
        parts.append(
            '<p>No dataset of the training data was saved from a curation session in which '
            'suggestions were shown.</p>'
        )
        return ''.join(parts)
    parts.append(
        '<p>For each dataset saved from a curation session: how many saved groups equal the '
        'suggestion that was shown. <strong>This is not accuracy.</strong> The person saw the '
        'suggestion before deciding, accepting a suggestion counts as agreement, and the '
        'model that made the suggestions may have been trained on an earlier save of the '
        'same dataset. Groups accepted in bulk and not verified since are left out.</p>'
    )
    parts.append(
        _table(
            [
                'Dataset',
                'Saved',
                'Model',
                'Groups compared',
                'Equal to the suggestion',
                'Share',
                'Bulk, left out',
                'Path',
            ],
            [
                [
                    row['label'],
                    _when(row['saved_at']),
                    row['model_id'],
                    _n(row['n']),
                    _n(row['n_agree']),
                    _percent(row['agreement']),
                    _n(row['n_accepted_in_bulk']),
                    row['dataset_path'],
                ]
                for row in sessions
            ],
            text_columns=(0, 1, 2),
            path_columns=(7,),
        )
    )
    return ''.join(parts)


def render_report(data):
    """Return the report as one HTML document, figures and data included."""
    import matplotlib

    figures = _Figures()
    with matplotlib.rc_context(_RC):
        body = [
            _header(data),
            _training_section(figures, data),
            _performance_section(figures, data),
            _sessions_section(data),
        ]
    embedded = json.dumps(_jsonable(data), sort_keys=True).replace('</', '<\\/')
    body.append(
        '<h2>Data</h2><p class="note">Every number drawn above, including the histogram '
        'counts and the coordinates of the two-dimensional view, is embedded in this file '
        'as JSON, in the element with id <code>report-data</code>.</p>'
        f'<script type="application/json" id="report-data">{embedded}</script>'
    )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Unit classifier report</title><style>{_CSS}</style></head>'
        f'<body><main>{"".join(body)}</main></body></html>\n'
    )


# ------------------------------------------------------------------------------
# Command
# ------------------------------------------------------------------------------


def classifier_report(
    config_dir=None, output=None, benchmark=True, benchmark_output=None, echo=print
):
    """Write the report on the training data and on the classifier's performance.

    Returns the path of the report.

    """
    sklearn_version()
    store = store_dir(config_dir)
    output = Path(output or DEFAULT_OUTPUT)
    if benchmark:
        echo('Measuring the classifier on held-out datasets. This fits several models.')
    data = report_data(store, benchmark=benchmark, progress=echo)
    output.write_text(render_report(data), encoding='utf8')
    echo(f'Report written to {output.resolve()}.')
    performance = data['performance']
    if benchmark and performance and 'unavailable' in performance:
        echo(performance['unavailable'])
    if benchmark_output is not None:
        if performance and 'report' in performance:
            Path(benchmark_output).write_text(
                json.dumps(_jsonable(performance['report']), indent=2, sort_keys=True) + '\n'
            )
            echo(f'Benchmark written to {benchmark_output}.')
        else:
            echo('No benchmark to write.')
    return output
