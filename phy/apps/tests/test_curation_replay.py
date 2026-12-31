"""Tests of the replay set of curated datasets."""

import hashlib
import json
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from phylib.io.tests.conftest import _make_dataset
from phylib.utils._misc import write_tsv
from pytest import raises

from phy.apps import phycli

from .._curation_replay import (
    SUMMARY_FILENAME,
    curation_replay,
    format_effort,
    read_replay,
    read_saves,
    replay_dataset,
)

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------

_SESSION = '11111111-2222-3333-4444-555555555555'


def _log_line(seconds, message, level='INFO', name='phy.cluster.supervisor'):
    return f'2026-12-09T18:00:{seconds:06.3f}Z [{level}] {name}: {message}\n'


def _dataset(tempdir, name='dataset', shift=0, curated=True, log=True):
    """A mock dataset in its own directory, curated by a merge, a split and three groups.

    `shift` makes it another dataset.

    """
    path = tempdir / name
    path.mkdir()
    params_path = _make_dataset(path, param='dense', has_spike_attributes=False)
    if shift:
        np.save(path / 'spike_times.npy', np.load(path / 'spike_times.npy') + shift)
    initial = np.load(path / 'spike_templates.npy').ravel()
    cluster_ids = np.unique(initial)
    write_tsv(
        path / 'cluster_KSLabel.tsv',
        [{'cluster_id': int(c), 'KSLabel': 'good'} for c in cluster_ids],
        first_field='cluster_id',
    )
    if not curated:
        return params_path

    final = initial.astype(np.int64)
    # Clusters 0 and 9 merged in 64.
    final[np.isin(initial, [0, 9])] = 64
    # The last 5 spikes of cluster 35 taken out as 65, which renames the rest of it 66.
    spikes = np.flatnonzero(initial == 35)
    final[spikes[:-5]] = 66
    final[spikes[-5:]] = 65
    np.save(path / 'spike_clusters.npy', final.astype(np.int32))
    write_tsv(
        path / 'cluster_group.tsv',
        [
            {'cluster_id': 64, 'group': 'good'},
            {'cluster_id': 65, 'group': 'noise'},
            {'cluster_id': 1, 'group': 'noise'},
        ],
        first_field='cluster_id',
    )
    if log:
        lines = [
            _log_line(0, "Starting Template GUI: {'phy': {}}", name='phy.apps.template.gui'),
            _log_line(
                0.1, f"Curation session started: {{'session_id': '{_SESSION}'}}", name='phy.apps'
            ),
            _log_line(5, 'Clusters selected: [0] (1)', 'DEBUG'),
            _log_line(6, 'Similar clusters selected: [9] (2)', 'DEBUG'),
            _log_line(10, 'Merge clusters 0, 9 to 64.'),
            _log_line(11, 'Move [64] to good.', 'DEBUG'),
            _log_line(11, 'Change metadata_group for clusters 64 to good.'),
            _log_line(15, 'Clusters selected: [35] (36)', 'DEBUG'),
            _log_line(20, 'Assigned 13 spikes.'),
            _log_line(21, 'Move [65] to noise.', 'DEBUG'),
            _log_line(21, 'Change metadata_group for clusters 65 to noise.'),
            _log_line(25, 'Clusters selected: [1, 2] (3)', 'DEBUG'),
            _log_line(30, 'Move [1] to noise.', 'DEBUG'),
            _log_line(30, 'Change metadata_group for clusters 1 to noise.'),
            _log_line(31, 'Clusters selected: [3] (4)', 'DEBUG'),
        ]
        (path / 'phy.log').write_text(''.join(lines), encoding='utf8')
        save = {
            'event': 'curation_saved',
            'session_id': _SESSION,
            'saved_at': '2026-12-09T18:00:40.000+00:00',
        }
        (path / 'phy_curation_history.jsonl').write_text(json.dumps(save) + '\n')
    return params_path


def _snapshot(path):
    """The digest and the modification time of every file of a directory."""
    return {
        p.relative_to(path).as_posix(): (
            hashlib.sha256(p.read_bytes()).hexdigest(),
            p.stat().st_mtime_ns,
        )
        for p in sorted(path.rglob('*'))
        if p.is_file()
    }


def _silent(line):
    pass


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_replay_dataset(tempdir):
    params_path = _dataset(tempdir)
    path = params_path.parent
    before = _snapshot(path)

    record, split_spikes, skipped = replay_dataset(params_path)

    # Reading a dataset for the replay changes nothing in its directory.
    assert _snapshot(path) == before
    assert not (path / '.phy').exists()
    assert not (path / 'whitening_mat_inv.npy').exists()

    assert skipped is None
    assert Path(record['dataset_path']) == path.resolve()
    assert len(record['dataset_id']) == 16
    truth = record['truth']
    assert truth['merges'] == [
        {'final_id': 64, 'group': 'good', 'initial_ids': [0, 9], 'n_spikes': [11, 11]}
    ]
    (split,) = truth['splits']
    assert split['initial_id'] == 35
    assert [part['final_id'] for part in split['parts']] == [66, 65]
    assert truth['counts']['groups'] == {'good': 1, 'mua': 0, 'noise': 2, 'other': 59}
    # The sorter's label of the clusters as the sorter made them.
    assert {unit['sorter_label'] for unit in truth['initial_units']} == {'good'}
    initial = np.load(path / 'spike_templates.npy').ravel()
    assert split_spikes['35_65'].tolist() == np.flatnonzero(initial == 35)[-5:].tolist()
    assert len(record['sensitivity']) == 9

    assert record['n_saves'] == 1
    assert record['reconciliation']['reconciled']
    assert record['reconciliation']['labels_checked'] == 3
    assert [event['type'] for event in record['log']['events']].count('merge') == 1
    assert record['compared_pairs'] == [
        {'unit_ids': [1, 2], 'n_shown': 1, 'shown_s': 5.0, 'merged': False},
        {'unit_ids': [0, 9], 'n_shown': 1, 'shown_s': 4.0, 'merged': True},
    ]
    effort = record['effort']
    assert {name: row['n'] for name, row in effort['categories'].items()} == {
        'good': 1,
        'merge': 1,
        'noise': 2,
        'split': 1,
    }
    assert effort['active_s'] == 31.0
    assert effort['unattributed_s'] == 1.0
    # The record is what is written.
    assert json.loads(json.dumps(record)) == record


def test_replay_dataset_without_log_or_curation(tempdir):
    record, split_spikes, skipped = replay_dataset(_dataset(tempdir, log=False))
    assert record['log'] is None and record['effort'] is None
    assert record['compared_pairs'] == []
    assert record['reconciliation'] == {
        'reconciled': False,
        'reasons': ['the dataset has no phy_curation_journal.jsonl and no phy.log'],
    }
    # The saved state needs no log.
    assert record['truth']['counts']['n_merge_groups'] == 1
    assert sorted(split_spikes) == ['35_65']

    record, split_spikes, _ = replay_dataset(_dataset(tempdir, 'untouched', curated=False))
    assert split_spikes == {}
    assert record['truth']['counts']['n_unchanged'] == record['truth']['counts']['n_initial']


def test_replay_dataset_skips_datasets_never_opened(tempdir):
    params_path = _dataset(tempdir, curated=False)
    (params_path.parent / 'spike_clusters.npy').unlink()
    before = _snapshot(params_path.parent)

    record, split_spikes, skipped = replay_dataset(params_path)

    assert record is None and split_spikes == {}
    assert 'never opened' in skipped
    # phylib would have created the file.
    assert _snapshot(params_path.parent) == before


def test_read_saves(tempdir):
    assert read_saves(tempdir) == []
    lines = [
        json.dumps(
            {'event': 'curation_saved', 'session_id': 'a', 'saved_at': '1970-01-01T00:00:10Z'}
        ),
        'not json',
        json.dumps({'event': 'other', 'session_id': 'a', 'saved_at': '1970-01-01T00:00:20Z'}),
        json.dumps({'event': 'curation_saved', 'session_id': 'b'}),
        json.dumps(
            {'event': 'curation_saved', 'session_id': 'b', 'saved_at': '1970-01-01T00:01:00+00:00'}
        ),
    ]
    (tempdir / 'phy_curation_history.jsonl').write_text('\n'.join(lines) + '\n')
    assert read_saves(tempdir) == [('a', 10.0), ('b', 60.0)]


def test_curation_replay(tempdir):
    first = _dataset(tempdir, 'first')
    second = _dataset(tempdir, 'second', shift=3, log=False)
    never_opened = _dataset(tempdir, 'never', shift=5, curated=False)
    (never_opened.parent / 'spike_clusters.npy').unlink()
    output = tempdir / 'replay'
    before = {p: _snapshot(p.parent) for p in (first, second, never_opened)}
    echoed = []

    summary = curation_replay([first, second, never_opened], output, echo=echoed.append)

    assert {p: _snapshot(p.parent) for p in before} == before
    assert summary['n_skipped'] == 1 and summary['not_read'] == []
    totals = summary['totals']
    assert (totals['n_datasets'], totals['n_with_log'], totals['n_reconciled']) == (2, 1, 1)
    assert totals['counts']['n_merge_groups'] == 2
    assert totals['counts']['groups']['good'] == 2
    assert (totals['n_compared_pairs'], totals['n_compared_pairs_merged']) == (2, 1)
    assert totals['effort']['all']['n_datasets'] == 1
    assert totals['effort']['all']['categories']['noise']['n'] == 2
    assert {row['n_merge_groups'] for row in totals['sensitivity']} == {2}
    assert [row['reconciled'] for row in summary['datasets']] == [True, False]

    # One record and one file of spikes for each dataset, and the summary.
    ids = [row['dataset_id'] for row in summary['datasets']]
    assert len(set(ids)) == 2
    assert sorted(p.name for p in output.iterdir()) == sorted(
        [SUMMARY_FILENAME, *(f'{i}.json' for i in ids), *(f'{i}.npz' for i in ids)]
    )
    assert json.loads((output / SUMMARY_FILENAME).read_text()) == summary

    text = '\n'.join(echoed)
    assert (
        f'{first}: 62 clusters, 62 after curation; 1 merges, 0 splits, 1 clusters trimmed' in text
    )
    assert 'the log agrees.' in text
    assert 'LOG NOT USED (the dataset has no phy_curation_journal.jsonl and no phy.log).' in text
    assert f'{never_opened}: skipped (no spike_clusters.npy' in text
    assert '2 datasets read, 1 skipped, 0 not read.' in text
    assert 'The log agrees with the saved state in 1 of 1 datasets that have a log.' in text
    assert 'Work in all the datasets with a log (1 datasets, 1 sessions' in text
    assert f'Written to {output.resolve()}.' in text

    records = list(read_replay(output))
    assert [record['dataset_id'] for record, _ in records] == sorted(ids)
    record, spikes = records[0]
    assert spikes
    initial = np.load(tempdir / 'first' / 'spike_templates.npy').ravel()
    assert spikes.get(35, 65).tolist() == np.flatnonzero(initial == 35)[-5:].tolist()
    # The largest part of a cluster is what is left of it.
    assert spikes.get(35, 66) is None


def test_curation_replay_twice_and_the_same_dataset_twice(tempdir):
    first = _dataset(tempdir, 'first')
    copy = _dataset(tempdir, 'copy')
    output = tempdir / 'replay'
    echoed = []

    summary = curation_replay([first, copy], output, echo=echoed.append)
    assert summary['totals']['n_datasets'] == 1
    assert summary['n_skipped'] == 1
    assert f'{copy}: skipped (the same dataset as {first}).' in echoed

    # The dataset is saved again without its split: its spikes are not kept from before.
    (dataset_id,) = [row['dataset_id'] for row in summary['datasets']]
    assert (output / f'{dataset_id}.npz').exists()
    initial = np.load(first.parent / 'spike_templates.npy').ravel()
    np.save(first.parent / 'spike_clusters.npy', initial.astype(np.int32))
    curation_replay([first], output, echo=_silent)
    assert not (output / f'{dataset_id}.npz').exists()
    ((record, spikes),) = read_replay(output)
    assert record['truth']['splits'] == [] and not spikes
    assert spikes.get(35, 65) is None


def test_curation_replay_reports_datasets_that_cannot_be_read(tempdir):
    good = _dataset(tempdir, 'good')
    broken = _dataset(tempdir, 'broken', shift=1)
    np.save(broken.parent / 'spike_clusters.npy', np.zeros(3, dtype=np.int32))
    echoed = []

    summary = curation_replay([good, broken], tempdir / 'replay', echo=echoed.append)

    assert summary['totals']['n_datasets'] == 1
    (failure,) = summary['not_read']
    assert failure.startswith(f'{broken}: ')
    assert any(line.startswith(f'{broken}: NOT READ (') for line in echoed)
    assert '1 datasets read, 0 skipped, 1 not read.' in echoed


def test_curation_replay_refuses_to_write_in_a_dataset(tempdir):
    params_path = _dataset(tempdir)
    before = _snapshot(params_path.parent)
    with raises(ValueError, match='choose an output directory outside the datasets'):
        curation_replay([params_path], params_path.parent / 'replay', echo=_silent)
    with raises(ValueError, match='is a directory'):
        curation_replay([tempdir], tempdir / 'replay', echo=_silent)
    assert _snapshot(params_path.parent) == before
    assert not (tempdir / 'replay').exists()


def test_curation_replay_recursive(tempdir):
    for k, name in enumerate(('a', 'b')):
        (tempdir / 'data' / name).mkdir(parents=True)
        _dataset(tempdir / 'data' / name, 'kilosort4', shift=k)
    summary = curation_replay([tempdir / 'data'], tempdir / 'replay', recursive=True, echo=_silent)
    assert summary['totals']['n_datasets'] == 2


def test_format_effort():
    effort = {
        'categories': {
            'merge': {'n': 2, 'seconds': 1800.0, 'n_undone': 0},
            'noise': {'n': 30, 'seconds': 5400.0, 'n_undone': 1},
        },
        'active_s': 9000.0,
        'unattributed_s': 1800.0,
    }
    lines = format_effort(effort)
    assert [line.split() for line in lines[1:]] == [
        ['noise', '30', '1.50', '60%'],
        ['merge', '2', '0.50', '20%'],
        ['(no', 'action)', '0.50', '20%'],
        ['total', '2.50'],
    ]


def test_cli(tempdir):
    params_path = _dataset(tempdir)
    output = tempdir / 'replay'
    runner = CliRunner()

    result = runner.invoke(phycli, ['curation-replay', str(params_path), '-o', str(output)])
    assert result.exit_code == 0, result.output
    assert '1 datasets read, 0 skipped, 0 not read.' in result.output
    assert (output / SUMMARY_FILENAME).exists()

    result = runner.invoke(
        phycli, ['curation-replay', str(tempdir), '--recursive', '--output', str(output)]
    )
    assert result.exit_code == 0, result.output

    # A mistake is an error message, and changes nothing.
    result = runner.invoke(
        phycli, ['curation-replay', str(params_path), '-o', str(params_path.parent / 'out')]
    )
    assert result.exit_code == 1
    assert 'choose an output directory outside the datasets' in result.output
    result = runner.invoke(phycli, ['curation-replay', str(params_path)])
    assert result.exit_code == 2
    assert "Missing option '--output'" in result.output
