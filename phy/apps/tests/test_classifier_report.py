"""Tests of the report on the unit classifier's training data and performance."""

import json
import re
import sys
from xml.etree import ElementTree

import numpy as np
from click.testing import CliRunner
from phylib.utils._misc import write_tsv
from pytest import approx, fixture, importorskip, raises

from phy.apps import phycli
from phy.cluster._unit_classifier import CLASSES
from phy.cluster._unit_features import FEATURE_GROUPS, FEATURE_NAMES, N_CANONICAL_SAMPLES

from .. import _classifier_report as report_module
from .._classifier import classifier_train
from .._classifier_io import (
    DatasetEntry,
    read_dataset_entries,
    store_dir,
    training_set,
    write_dataset_entry,
)
from .._classifier_report import (
    MAX_DISAGREEMENTS,
    N_BINS,
    classifier_report,
    render_report,
    report_data,
)
from .test_classifier import _dataset, _groups, _snapshot
from .test_classifier_io import _entry

importorskip('sklearn')


# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


def _figures(document):
    """The `<figure>` blocks of a report."""
    return re.findall(r'<figure>.*?</figure>', document, flags=re.DOTALL)


def _svgs(document):
    return re.findall(r'<svg.*?</svg>', document, flags=re.DOTALL)


def _embedded(document):
    """The data embedded in a report."""
    match = re.search(
        r'<script type="application/json" id="report-data">(.*?)</script>', document, re.DOTALL
    )
    return json.loads(match.group(1).replace('<\\/', '</'))


@fixture(scope='module')
def curated(tmp_path_factory):
    """Three curated datasets with sorter labels, of which one disagrees with the others on
    some clusters, and the model trained on them."""
    path = tmp_path_factory.mktemp('report')
    params_paths = [_dataset(path, name, shift=shift) for shift, name in enumerate('abc')]
    for params_path in params_paths:
        cluster_ids = np.unique(np.load(params_path.parent / 'spike_clusters.npy'))
        write_tsv(
            params_path.parent / 'cluster_KSLabel.tsv',
            [{'cluster_id': int(c), 'KSLabel': ('good', 'mua')[int(c) % 2]} for c in cluster_ids],
            first_field='cluster_id',
        )
    # In the last dataset, eight clusters get another group than their twins elsewhere.
    last = params_paths[-1].parent
    groups = _groups(np.load(last / 'spike_clusters.npy'))
    changed = sorted(groups)[:8]
    for cluster_id in changed:
        groups[cluster_id] = CLASSES[(CLASSES.index(groups[cluster_id]) + 1) % 3]
    write_tsv(
        last / 'cluster_group.tsv',
        [{'cluster_id': c, 'group': group} for c, group in groups.items()],
        first_field='cluster_id',
    )
    config_dir = path / 'config'
    assert classifier_train(params_paths, config_dir=config_dir, echo=lambda s: 0) is not None
    return path, params_paths, config_dir, changed


@fixture(scope='module')
def data(curated):
    _, _, config_dir, _ = curated
    lines = []
    data = report_data(store_dir(config_dir), progress=lines.append)
    data['progress'] = lines
    return data


# ------------------------------------------------------------------------------
# Numbers
# ------------------------------------------------------------------------------


def test_report_data_training(curated, data):
    _, params_paths, config_dir, _ = curated
    entries, _ = read_dataset_entries(store_dir(config_dir))
    training = training_set(entries)
    X, W, y = training.X, training.W, training.y

    assert data['n_clusters'] == len(y) == 3 * 46
    assert data['class_counts'] == {name: int(np.sum(y == name)) for name in CLASSES}
    assert data['model_status'] is None
    assert data['model']['model_id']
    assert data['settings']['backend'] == 'hgb'

    # One row per dataset, with what `classifier-status` reports.
    assert [row['label'] for row in data['datasets']] == [
        f'{p.parent.parent.name}/{p.parent.name}' for p in params_paths
    ]
    for row, params_path in zip(data['datasets'], params_paths):
        assert row['dataset_path'] == str(params_path.parent.resolve())
        assert row['source'] == 'classifier-train'
        assert row['n_used'] == 46
        assert row['has_raw'] is True
        in_dataset = training.groups == row['dataset_id']
        assert row['used'] == {name: int(np.sum(y[in_dataset] == name)) for name in CLASSES}

    waveforms = data['waveforms']
    assert len(waveforms['times_ms']) == N_CANONICAL_SAMPLES
    for name in CLASSES:
        group = waveforms['groups'][name]
        assert group['n'] == np.sum(y == name)
        q25, median, q75 = np.percentile(W[y == name], [25, 50, 75], axis=0)
        assert np.array_equal(group['median'], median)
        assert np.array_equal(group['q25'], q25)
        assert np.array_equal(group['q75'], q75)

    # Every cluster of a group is in a bin, outside the drawn range, or without a value.
    assert [item['name'] for item in data['features']] == [
        name for names in FEATURE_GROUPS.values() for name in names
    ]
    for item in data['features']:
        column = X[:, FEATURE_NAMES.index(item['name'])]
        assert item['edges'] is None or len(item['edges']) == N_BINS + 1
        for name in CLASSES:
            summary = item['groups'][name]
            values = column[y == name]
            assert summary['n'] == len(values)
            assert summary['n_finite'] == np.sum(np.isfinite(values))
            assert summary['n_missing'] == np.sum(~np.isfinite(values))
            if item['edges'] is not None:
                assert len(summary['counts']) == N_BINS
                drawn = int(np.sum(summary['counts']))
                assert drawn + summary['n_below'] + summary['n_above'] == summary['n_finite']
            if summary['n_finite']:
                assert summary['median'] == np.median(values[np.isfinite(values)])

    missing = {row['name']: row for row in data['missing']}
    for index, name in enumerate(FEATURE_NAMES):
        n_missing = int(np.sum(~np.isfinite(X[:, index])))
        assert (name in missing) == bool(n_missing)
        if n_missing:
            assert missing[name]['n_missing'] == n_missing
            assert missing[name]['fraction'] == n_missing / len(y)

    # Every cluster is drawn when there are few of them.
    projection = data['projection']
    assert projection['n_shown'] == projection['n_total'] == data['class_counts']
    assert len(projection['x']) == len(projection['y']) == len(y)
    assert sorted(projection['group']) == sorted(y)
    assert projection['n_features'] == 37
    assert 2 <= len(projection['features']) <= 37
    first, second = projection['explained_variance']
    assert 0 < second <= first < 1


def test_report_data_performance(curated, data):
    _, _, config_dir, changed = curated
    entries, _ = read_dataset_entries(store_dir(config_dir))
    by_id = {entry.dataset_id: entry for entry in entries}
    performance = data['performance']
    report = performance['report']

    assert performance['model'] == 'hgb'
    assert performance['model_matches_settings']
    assert report['n_datasets'] == report['n_splits'] == 3
    assert report['n_clusters'] == performance['n_scored'] == 3 * 46
    assert set(report['baselines']) == {'majority class', 'KSLabel'}
    assert len(report['models']) == 6
    # One line of progress for every model fitted.
    assert len(data['progress']) == 6 * 3
    assert data['progress'][0] == 'hgb: fold 1 of 3'

    # The scores per dataset add up to the scores of the benchmark.
    per_dataset = performance['per_dataset']
    assert sorted(row['dataset_id'] for row in per_dataset) == sorted(by_id)
    assert all(row['n'] == 46 for row in per_dataset)
    n_correct = sum(row['n_correct'] for row in per_dataset)
    assert n_correct / performance['n_scored'] == approx(report['models']['hgb']['accuracy'])
    for row in per_dataset:
        assert row['accuracy'] == row['n_correct'] / row['n']
    accuracies = [row['accuracy'] for row in per_dataset]
    assert accuracies == sorted(accuracies)
    matrix = np.array(report['models']['hgb']['confusion_matrix']['rows_true_columns_predicted'])
    assert matrix.sum() == performance['n_scored']
    assert np.trace(matrix) == n_correct

    # Disagreements are clusters whose saved group differs from the held-out prediction.
    disagreements = performance['disagreements']
    assert performance['n_disagreements'] == performance['n_scored'] - n_correct
    assert 0 < len(disagreements) == min(performance['n_disagreements'], MAX_DISAGREEMENTS)
    confidences = [row['confidence'] for row in disagreements]
    assert confidences == sorted(confidences, reverse=True)
    for row in disagreements:
        assert row['group'] != row['predicted']
        assert row['predicted'] in CLASSES
        assert 1 / 3 < row['confidence'] <= 1
        entry = by_id[row['dataset_id']]
        saved = entry.labels[list(entry.cluster_ids).index(row['cluster_id'])]
        assert saved == row['group']
        assert row['dataset_path'] == entry.metadata['dataset_path']
    # The clusters whose group was changed in one dataset are among them.
    last = data['datasets'][-1]['dataset_id']
    found = {row['cluster_id'] for row in disagreements if row['dataset_id'] == last}
    assert found & set(changed)

    assert data['sessions'] == []


def test_report_data_sessions(tempdir):
    store = store_dir(tempdir / 'config')
    entry = _entry(n_per_class=4)
    entry.metadata.update(source='curation session', model_id='0123456789ab')
    entry.suggestions[:] = entry.labels
    entry.suggestions[[0, 5]] = ['noise', 'good']  # two corrections
    entry.suggestions[11] = ''  # no suggestion shown
    entry.bulk_accepted[[1, 2]] = True
    entry.labels[3] = 'unsorted'
    write_dataset_entry(store, entry)
    # A dataset added by `classifier-train` shows no suggestion.
    write_dataset_entry(store, _entry('b' * 16, n_per_class=4, seed=1))

    data = report_data(store, benchmark=False)
    (session,) = data['sessions']
    assert session['dataset_id'] == entry.dataset_id
    assert session['model_id'] == '0123456789ab'
    # 12 clusters, less one without suggestion, one without group and two accepted in bulk.
    assert session['n'] == 8
    assert session['n_agree'] == 6
    assert session['agreement'] == 0.75
    assert session['n_accepted_in_bulk'] == 2
    assert data['performance'] is None

    document = render_report(data)
    assert 'This is not accuracy.' in document
    assert '75.0%' in document


def test_dataset_labels():
    rows = [
        {'dataset_id': 'a' * 16, 'dataset_path': 'D:\\ephys\\mouse1\\session1'},
        {'dataset_id': 'b' * 16, 'dataset_path': '/data/ephys/mouse1/session2/'},
        {'dataset_id': 'c' * 16, 'dataset_path': None},
        # Two datasets whose paths end alike are told apart by their id.
        {'dataset_id': 'd' * 16, 'dataset_path': '/first/mouse2/session1'},
        {'dataset_id': 'e' * 16, 'dataset_path': 'E:\\second\\mouse2\\session1'},
    ]
    assert report_module._dataset_labels(rows) == [
        'mouse1/session1',
        'mouse1/session2',
        'c' * 16,
        'mouse2/session1 [dddddd]',
        'mouse2/session1 [eeeeee]',
    ]


# ------------------------------------------------------------------------------
# Document
# ------------------------------------------------------------------------------


def test_render_report(data):
    document = render_report(data)
    assert document.startswith('<!DOCTYPE html>')
    for heading in (
        '1. Training data',
        '2. Performance on held-out datasets',
        '3. Agreement in curation sessions',
    ):
        assert f'<h2>{heading}</h2>' in document
    titles = re.findall(r'<figure><h3>(.*?)</h3>', document)
    assert titles == [
        'Groups per dataset',
        'Waveform per group',
        *(f'Features: {group}' for group in FEATURE_GROUPS),
        'Missing values',
        'Two-dimensional view of the features',
        'Models and baselines',
        'Precision and recall per group',
        'Confusion matrix',
        'Calibration of the confidence',
        'Accuracy against confidence threshold',
        'Accuracy per dataset',
        'Confident disagreements',
    ]

    # Every figure is well-formed, and has its values in a table or says where they are.
    figures = _figures(document)
    assert len(figures) == len(titles)
    for title, figure in zip(titles, figures):
        svgs = _svgs(figure)
        assert len(svgs) == (0 if title == 'Confident disagreements' else 1)
        for svg in svgs:
            ElementTree.fromstring(svg)
        if title == 'Two-dimensional view of the features':
            assert 'in the data embedded in this file' in figure
        else:
            assert '<table>' in figure
    assert 'No number in this section comes from a model that saw the cluster' in document

    # The numbers behind the figures are in the file.
    embedded = _embedded(document)
    assert embedded['n_clusters'] == data['n_clusters']
    assert embedded['class_counts'] == data['class_counts']
    assert embedded['performance']['report']['models']['hgb']['accuracy'] == approx(
        data['performance']['report']['models']['hgb']['accuracy']
    )
    assert len(embedded['projection']['x']) == data['n_clusters']
    assert len(embedded['features']) == len(FEATURE_NAMES)

    # The same data give the same document.
    assert render_report(data) == document


def test_render_report_escapes_text(tempdir):
    store = store_dir(tempdir / 'config')
    entry = _entry()
    entry.metadata['dataset_path'] = '/data/<b>bold</b> & "quoted"/</script>'
    write_dataset_entry(store, entry)
    document = render_report(report_data(store, benchmark=False))
    assert '<b>bold</b>' not in document
    assert '&lt;b&gt;bold&lt;/b&gt; &amp; &quot;quoted&quot;' in document
    # The embedded data cannot close their own element.
    assert document.count('</script>') == 1
    assert _embedded(document)['datasets'][0]['dataset_path'] == entry.metadata['dataset_path']


def test_report_without_performance(tempdir):
    store = store_dir(tempdir / 'config')

    # No training data.
    data = report_data(store)
    assert data['n_clusters'] == 0
    assert data['model'] is None
    assert data['projection'] is None
    assert data['performance'] == {'unavailable': 'There are no training data.'}
    document = render_report(data)
    assert 'There are no training data.' in document
    assert not _figures(document)

    # One dataset cannot be held out from itself.
    write_dataset_entry(store, _entry())
    data = report_data(store)
    assert 'needs at least two datasets' in data['performance']['unavailable']
    document = render_report(data)
    assert 'needs at least two datasets' in document
    assert 'Models and baselines' not in document
    assert 'Groups per dataset' in document

    # Not asked for.
    data = report_data(store, benchmark=False)
    assert data['performance'] is None
    assert '--no-benchmark' in render_report(data)


def test_report_marks_feature_groups_that_are_not_used(tempdir):
    store = store_dir(tempdir / 'config')
    write_dataset_entry(store, _entry())
    document = render_report(report_data(store, benchmark=False))
    figures = dict(zip(re.findall(r'<figure><h3>(.*?)</h3>', document), _figures(document)))
    note = 'The current settings do not give this group to the model.'
    assert note in figures['Features: isolation']
    assert note not in figures['Features: shape']


# ------------------------------------------------------------------------------
# Command
# ------------------------------------------------------------------------------


def test_classifier_report_writes_only_the_report(curated, tempdir):
    path, params_paths, config_dir, _ = curated
    before = {p: _snapshot(p.parent) for p in params_paths}
    store_before = _snapshot(store_dir(config_dir))
    output = tempdir / 'report.html'
    benchmark_output = tempdir / 'benchmark.json'
    echoed = []

    result = classifier_report(
        config_dir=config_dir,
        output=output,
        benchmark_output=benchmark_output,
        echo=echoed.append,
    )
    assert result == output
    assert f'Report written to {output.resolve()}.' in echoed
    assert 'hgb: fold 1 of 3' in echoed
    assert {p: _snapshot(p.parent) for p in params_paths} == before
    assert _snapshot(store_dir(config_dir)) == store_before

    document = output.read_text(encoding='utf8')
    assert _embedded(document)['n_clusters'] == 3 * 46
    benchmark = json.loads(benchmark_output.read_text())
    assert benchmark['n_datasets'] == 3
    assert set(benchmark['models']) == set(_embedded(document)['performance']['report']['models'])

    # Without benchmark there is none to write.
    echoed.clear()
    other = tempdir / 'other.json'
    classifier_report(
        config_dir=config_dir,
        output=output,
        benchmark=False,
        benchmark_output=other,
        echo=echoed.append,
    )
    assert not other.exists()
    assert 'No benchmark to write.' in echoed
    assert 'fold' not in '\n'.join(echoed)


def test_cli(curated, tempdir, monkeypatch):
    _, _, config_dir, _ = curated
    store = store_dir(config_dir)
    monkeypatch.setattr(report_module, 'store_dir', lambda config_dir=None: store)

    # By default, in the current directory.
    result = CliRunner().invoke(phycli, ['classifier-report', '--no-benchmark'])
    assert result.exit_code == 0, result.output
    assert 'Report written to' in result.output
    document = (tempdir / 'unit_classifier_report.html').read_text(encoding='utf8')
    assert _embedded(document)['performance'] is None

    output = tempdir / 'named.html'
    result = CliRunner().invoke(
        phycli, ['classifier-report', '--no-benchmark', '--output', str(output)]
    )
    assert result.exit_code == 0, result.output
    assert output.exists()

    monkeypatch.setitem(sys.modules, 'sklearn', None)
    result = CliRunner().invoke(phycli, ['classifier-report', '--output', str(output)])
    assert result.exit_code == 1
    assert 'phy[classifier]' in result.output


def test_report_data_needs_sklearn(tempdir, monkeypatch):
    monkeypatch.setitem(sys.modules, 'sklearn', None)
    with raises(ImportError):
        classifier_report(config_dir=tempdir / 'config', output=tempdir / 'report.html')
    assert not (tempdir / 'report.html').exists()


def test_report_samples_large_groups(tempdir, monkeypatch):
    monkeypatch.setattr(report_module, 'MAX_SCATTER_PER_GROUP', 5)
    store = store_dir(tempdir / 'config')
    write_dataset_entry(store, _entry(n_per_class=20))
    data = report_data(store, benchmark=False)
    projection = data['projection']
    assert projection['n_shown'] == dict.fromkeys(CLASSES, 5)
    assert projection['n_total'] == dict.fromkeys(CLASSES, 20)
    assert len(projection['x']) == 15
    # The same sample every time.
    again = report_data(store, benchmark=False)['projection']
    assert np.array_equal(again['x'], projection['x'])
    assert 'a random sample of 5 of 20 good, 5 of 20 mua, 5 of 20 noise' in render_report(data)


def test_dataset_entry_types_in_embedded_data(tempdir):
    # Values that JSON cannot hold become null rather than invalid JSON.
    store = store_dir(tempdir / 'config')
    entry = _entry()
    write_dataset_entry(
        store, DatasetEntry(**{**entry.__dict__, 'metadata': dict(entry.metadata)})
    )
    document = render_report(report_data(store, benchmark=False))
    assert 'NaN' not in re.search(r'id="report-data">(.*?)</script>', document, re.DOTALL).group(1)
