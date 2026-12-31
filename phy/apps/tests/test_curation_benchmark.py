"""Tests of the benchmark of proposals on a replay set."""

import hashlib
import json

import numpy as np
from click.testing import CliRunner
from phylib.utils._misc import write_tsv
from pytest import fixture, importorskip, raises

from phy.apps import phycli

from .._curation_benchmark import (
    BASELINES,
    amplitude_dip_proposals,
    curation_benchmark,
    group_names,
    ks_label_proposals,
    read_proposals,
    similarity_proposals,
    write_proposals,
)
from .._curation_replay import curation_replay, read_replay
from .test_curation_replay import _dataset

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


def _silent(line):
    pass


def _snapshot(path):
    return {
        p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(path.rglob('*'))
        if p.is_file()
    }


@fixture
def replay(tempdir):
    """A replay set of two curated datasets of two animals: in each, clusters 0 and 9 merged
    as good, 5 spikes taken from cluster 35 as noise, and cluster 1 noise."""
    (tempdir / 'data').mkdir()
    first = _dataset(tempdir / 'data', 'mouse1_day1')
    second = _dataset(tempdir / 'data', 'mouse2_day1', shift=3)
    summary = curation_replay([first, second], tempdir / 'replay', echo=_silent)
    ids = [row['dataset_id'] for row in summary['datasets']]
    return tempdir / 'replay', ids, [first.parent, second.parent]


def _proposals(dataset_id):
    return {
        'dataset_id': dataset_id,
        'proposals': [
            {'kind': 'label', 'unit_ids': [1], 'value': 'noise', 'confidence': 0.99},
            {'kind': 'label', 'unit_ids': [0, 9], 'value': 'good', 'confidence': 0.9},
            # A cluster that the person left without a group.
            {'kind': 'label', 'unit_ids': [2], 'value': 'noise', 'confidence': 0.9},
            {'kind': 'merge', 'unit_ids': [0, 9], 'confidence': 0.95, 'rationale': 'same unit'},
            {'kind': 'merge', 'unit_ids': [1, 2], 'confidence': 0.6},
            {'kind': 'split', 'unit_ids': [35], 'confidence': 0.7},
        ],
    }


# ------------------------------------------------------------------------------
# Proposals
# ------------------------------------------------------------------------------


def test_read_and_write_proposals(tempdir):
    one = tempdir / 'one.json'
    one.write_text(json.dumps(_proposals('aaaa')))
    proposals = read_proposals(one)
    assert list(proposals) == ['aaaa'] and len(proposals['aaaa']) == 6
    assert proposals['aaaa'][3]['rationale'] == 'same unit'

    # Several datasets in a file, and several files in a directory.
    directory = tempdir / 'proposals'
    write_proposals(directory / 'both.json', {'bbbb': proposals['aaaa'], 'cccc': []}, 'a test')
    document = json.loads((directory / 'both.json').read_text())
    assert document['source'] == 'a test'
    assert [dataset['dataset_id'] for dataset in document['datasets']] == ['bbbb', 'cccc']
    (directory / 'one.json').write_text(json.dumps(_proposals('bbbb')))
    proposals = read_proposals(directory)
    assert {name: len(items) for name, items in proposals.items()} == {'bbbb': 12}

    for content, message in (
        ('not json', 'cannot be read as JSON'),
        ('[]', 'holds an object'),
        ('{"dataset_id": "a"}', 'a list `proposals`'),
        ('{"proposals": []}', 'needs `dataset_id`'),
        (
            '{"dataset_id": "a", "proposals": [{"kind": "erase", "unit_ids": [1]}]}',
            'proposal 0: the kind',
        ),
    ):
        bad = tempdir / 'bad.json'
        bad.write_text(content)
        with raises(ValueError, match=message):
            read_proposals(bad)
    (tempdir / 'empty').mkdir()
    with raises(ValueError, match='No .json file'):
        read_proposals(tempdir / 'empty')


def test_group_names(replay):
    replay_dir, ids, paths = replay
    records = [record for record, _ in read_replay(replay_dir)]
    assert group_names(records) == {dataset_id: dataset_id for dataset_id in ids}
    by_animal = group_names(records, r'(mouse\d+)_day')
    assert sorted(by_animal.values()) == ['mouse1', 'mouse2']
    # Without a group in the expression, what it matches.
    assert sorted(group_names(records, r'mouse\d+').values()) == ['mouse1', 'mouse2']
    # A dataset whose path does not match is a group of its own.
    assert group_names(records, 'rat') == {dataset_id: dataset_id for dataset_id in ids}


# ------------------------------------------------------------------------------
# Scores
# ------------------------------------------------------------------------------


def test_curation_benchmark_of_proposals(replay, tempdir):
    replay_dir, ids, paths = replay
    file = tempdir / 'proposals.json'
    document = {'datasets': [_proposals(ids[0]), _proposals('unknown')]}
    file.write_text(json.dumps(document))
    before = [_snapshot(path) for path in paths]
    echoed = []

    report = curation_benchmark(
        replay_dir,
        proposals=[file],
        group_by=r'(mouse\d+)_day',
        target_precision=0.2,
        output=tempdir / 'report.json',
        echo=echoed.append,
    )

    assert [_snapshot(path) for path in paths] == before
    assert json.loads((tempdir / 'report.json').read_text()) == report
    assert (report['n_datasets'], report['n_groups']) == (2, 2)
    result = report['sources'][str(file)]
    assert result['n_datasets'] == 1 and result['unknown_datasets'] == ['unknown']
    assert result['n_unscorable'] == 1
    scores = result['scores']
    # The decisions of both datasets are to be made: the proposals make those of one.
    noise = scores['label:noise']
    assert (noise['n'], noise['n_correct'], noise['n_truth']) == (1, 1, 2)
    assert (noise['precision'], noise['recall']) == (1.0, 0.5)
    good = scores['label:good']
    assert (good['n'], good['n_correct'], good['n_truth']) == (2, 2, 4)
    merge = scores['merge']
    assert (merge['n'], merge['n_correct'], merge['n_truth']) == (2, 1, 2)
    # The lowest confidence above which the merges proposed are right often enough.
    assert merge['operating_point']['threshold'] == 0.7
    # The mock clusters are too small for the 5 spikes taken to count as a cut in two.
    split = scores['split']
    assert (split['n'], split['n_correct'], split['n_truth']) == (1, 0, 0)
    assert split['operating_point'] is None

    # The action of the log of each dataset on its cluster 1, which the noise proposal would
    # have made in the dataset that has proposals. The log does not say which cluster of the
    # sorter the spikes moved to noise came from: that action is not counted.
    assert result['effort']['noise'] == {
        'n': 2,
        'seconds': 18.0,
        'n_covered': 1,
        'seconds_covered': 9.0,
    }
    assert result['groups']['label:noise'] == {
        'n_groups': 1,
        'worst_group': 'mouse1',
        'worst_precision': 1.0,
        'worst_n': 1,
    }

    text = '\n'.join(echoed)
    assert '2 datasets in the replay set, in 2 groups of recordings.' in text
    assert f'{file}: proposals for 1 datasets, 1 that cannot be scored.' in text
    assert '1 datasets of the proposals are not in the replay set.' in text
    assert 'usable without review (precision at least 20%)' in text
    assert 'from confidence 0.7: 1 proposals, 100.0% correct' in text
    assert 'Work on groups that the usable proposals would have done: 1 of 2 good actions' in text
    assert f'Report written to {tempdir / "report.json"}.' in text


def test_curation_benchmark_baselines(replay, tempdir):
    replay_dir, ids, paths = replay
    records = [record for record, _ in read_replay(replay_dir)]
    before = [_snapshot(path) for path in paths]

    # The sorter's labels: every cluster is `good` in the mock datasets.
    labels = ks_label_proposals(records)
    assert set(labels) == set(ids) and len(labels[ids[0]]) == 62
    assert {item['value'] for item in labels[ids[0]]} == {'good'}

    merges = similarity_proposals(records)
    similarity = np.load(paths[0] / 'similar_templates.npy')
    expected = int(np.sum(np.triu(similarity >= 0.5, k=1)))
    assert len(merges.get(ids[0], [])) <= expected
    for item in merges.get(ids[0], []):
        a, b = item['unit_ids']
        assert a < b and item['confidence'] == round(float(similarity[a, b]), 6)

    # Too few spikes in the mock clusters for the test of the amplitudes.
    assert amplitude_dip_proposals(records) == {}
    amplitudes = np.load(paths[0] / 'amplitudes.npy').ravel()
    templates = np.load(paths[0] / 'spike_templates.npy').ravel()
    # A recording in which cluster 0 has many spikes of two amplitudes.
    many = np.concatenate([np.zeros(4000, dtype=templates.dtype), templates])
    values = np.concatenate([np.r_[np.full(2000, 1.0), np.full(2000, 5.0)], amplitudes])
    values[:4000] += np.random.RandomState(0).normal(0, 0.1, 4000)
    bimodal = tempdir / 'bimodal'
    bimodal.mkdir()
    np.save(bimodal / 'spike_templates.npy', many)
    np.save(bimodal / 'amplitudes.npy', values)
    (item,) = amplitude_dip_proposals([{**records[0], 'dataset_path': str(bimodal)}])[ids[0]]
    assert item['unit_ids'] == [0] and item['confidence'] > 0.99

    report = curation_benchmark(
        replay_dir,
        baselines=['ks-label', 'similarity', 'amplitude-dip'],
        write_baselines=tempdir / 'baselines',
        echo=_silent,
    )
    assert [_snapshot(path) for path in paths] == before
    assert list(report['sources']) == ['ks-label', 'similarity', 'amplitude-dip']
    good = report['sources']['ks-label']['scores']['label:good']
    # Right for the two merged clusters of each dataset, wrong for its noise cluster. The
    # clusters that the person gave no group are not scored.
    assert (good['n'], good['n_correct'], good['n_truth']) == (6, 4, 4)
    assert report['sources']['ks-label']['n_unscorable'] == 2 * (62 - 3)
    assert report['sources']['ks-label']['scores']['label:noise']['n_truth'] == 2
    assert sorted(p.name for p in (tempdir / 'baselines').iterdir()) == [
        'amplitude-dip.json',
        'ks-label.json',
        'similarity.json',
    ]
    # The files written are files of proposals.
    assert read_proposals(tempdir / 'baselines' / 'ks-label.json') == {
        dataset_id: [{**item, 'confidence': 1.0} for item in items]
        for dataset_id, items in labels.items()
    }


def test_curation_benchmark_classifier_baseline(tempdir):
    importorskip('sklearn')
    from .._classifier import classifier_train
    from .test_classifier import _groups

    (tempdir / 'data').mkdir()
    params_paths = []
    for k, name in enumerate(('mouse1_day1', 'mouse1_day2', 'mouse2_day1')):
        path = tempdir / 'data' / name
        params_path = _dataset(tempdir / 'data', name, shift=k, curated=False)
        groups = _groups(np.load(path / 'spike_clusters.npy'))
        write_tsv(
            path / 'cluster_group.tsv',
            [{'cluster_id': c, 'group': group} for c, group in groups.items()],
            first_field='cluster_id',
        )
        params_paths.append(params_path)
    config_dir = tempdir / 'config'
    classifier_train(params_paths, config_dir=config_dir, echo=_silent)
    curation_replay(params_paths, tempdir / 'replay', echo=_silent)

    report = curation_benchmark(
        tempdir / 'replay',
        baselines=['classifier'],
        group_by=r'(mouse\d+)_day',
        config_dir=config_dir,
        echo=_silent,
    )

    assert report['n_groups'] == 2
    result = report['sources']['classifier']
    assert result['n_datasets'] == 3
    scores = result['scores']
    n = sum(scores[f'label:{group}']['n'] for group in ('good', 'mua', 'noise'))
    # A suggestion for every cluster with a group, from a model that did not see its animal.
    assert n == sum(len(_groups(np.load(p.parent / 'spike_clusters.npy'))) for p in params_paths)
    assert sum(scores[f'label:{group}']['n_truth'] for group in ('good', 'mua', 'noise')) == n


def test_curation_benchmark_refuses_what_it_cannot_score(replay, tempdir):
    replay_dir, ids, paths = replay
    with raises(ValueError, match='Give proposals to score, or the name of a baseline'):
        curation_benchmark(replay_dir, echo=_silent)
    with raises(ValueError, match='Unknown baseline `guess`'):
        curation_benchmark(replay_dir, baselines=['guess'], echo=_silent)
    with raises(ValueError, match='is not a regular expression'):
        curation_benchmark(replay_dir, baselines=['ks-label'], group_by='(', echo=_silent)
    with raises(ValueError, match='target precision'):
        curation_benchmark(replay_dir, baselines=['ks-label'], target_precision=0, echo=_silent)
    (tempdir / 'empty').mkdir()
    with raises(ValueError, match='holds no replay set'):
        curation_benchmark(tempdir / 'empty', baselines=['ks-label'], echo=_silent)
    bad = tempdir / 'bad.json'
    bad.write_text('{}')
    with raises(ValueError, match='a list `proposals`'):
        curation_benchmark(replay_dir, proposals=[bad], baselines=['similarity'], echo=_silent)
    assert BASELINES == ('ks-label', 'classifier', 'similarity', 'amplitude-dip')


def test_cli(replay, tempdir):
    replay_dir, ids, paths = replay
    file = tempdir / 'proposals.json'
    file.write_text(json.dumps(_proposals(ids[0])))
    runner = CliRunner()

    result = runner.invoke(
        phycli,
        [
            'curation-benchmark',
            str(replay_dir),
            '--proposals',
            str(file),
            '--baseline',
            'ks-label',
            '-b',
            'similarity',
            '--group-by',
            r'(mouse\d+)_day',
            '--target-precision',
            '0.5',
            '--output',
            str(tempdir / 'report.json'),
        ],
    )
    assert result.exit_code == 0, result.output
    assert 'ks-label: proposals for 2 datasets, 118 that cannot be scored.' in result.output
    assert 'precision at least 50%' in result.output
    report = json.loads((tempdir / 'report.json').read_text())
    assert list(report['sources']) == [str(file), 'ks-label', 'similarity']

    result = runner.invoke(phycli, ['curation-benchmark', str(replay_dir)])
    assert result.exit_code == 1
    assert 'Give proposals to score, or the name of a baseline' in result.output
    result = runner.invoke(phycli, ['curation-benchmark', str(replay_dir), '-b', 'guess'])
    assert result.exit_code == 2
