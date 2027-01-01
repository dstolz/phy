"""Regression tests of `phy curation-replay` and `phy curation-benchmark`."""

import json

import numpy as np
from click.testing import CliRunner
from phylib.utils._misc import write_tsv
from pytest import importorskip, mark, raises

from phy.apps import phycli

from .._curation_benchmark import classifier_proposals, curation_benchmark, group_names
from .._curation_replay import SUMMARY_FILENAME, curation_replay, read_replay, replay_dataset
from .test_curation_journal import _dataset as _sorted_dataset
from .test_curation_journal import _Session
from .test_curation_replay import _dataset, _silent


def _replay(tempdir, *params_paths):
    """The replay directory of some datasets and their identifiers."""
    summary = curation_replay(params_paths, tempdir / 'replay', echo=_silent)
    return tempdir / 'replay', [row['dataset_id'] for row in summary['datasets']]


def _ids(replay_dir):
    return [record['dataset_id'] for record, _ in read_replay(replay_dir)]


# ------------------------------------------------------------------------------
# Another dataset in the log
# ------------------------------------------------------------------------------


def test_replay_of_a_log_with_the_session_of_another_dataset(tempdir):
    params_path = _dataset(tempdir)
    path = params_path.parent
    log = (path / 'phy.log').read_text(encoding='utf8')
    own = "'session_id': '11111111-2222-3333-4444-555555555555'"
    assert own in log
    log = log.replace(own, f"{own}, 'dataset_path': {str(path)!r}")
    (path / 'phy.log').write_text(log, encoding='utf8')
    expected, _, _ = replay_dataset(params_path)
    assert expected['reconciliation']['reconciled']

    # `phy db-browse` opened another dataset afterwards, and merged two clusters in it.
    session = {'session_id': '99999999', 'dataset_path': str(tempdir / 'other')}
    prefix = '2026-12-09T18:30:00.000Z [INFO] phy'
    with (path / 'phy.log').open('a', encoding='utf8') as stream:
        stream.write(f"{prefix}.apps.template.gui: Starting Template GUI: {{'phy': {{}}}}\n")
        stream.write(f'{prefix}.apps.base: Curation session started: {session}\n')
        stream.write(f'{prefix}.cluster.supervisor: Merge clusters 2, 3 to 64.\n')
    record, _, _ = replay_dataset(params_path)

    assert record['truth'] == expected['truth']
    assert record['truth']['counts']['n_groups_confirmed'] == 3
    for name in ('reconciliation', 'compared_pairs', 'effort'):
        assert record[name] == expected[name]
    assert record['log']['n_foreign_sessions'] == 1


# ------------------------------------------------------------------------------
# Labels of the sorter
# ------------------------------------------------------------------------------


def test_sorter_labels_of_clusters_that_a_save_replaced(qtbot, tempdir):
    params_path = _sorted_dataset(tempdir)
    path = params_path.parent
    initial = np.unique(np.load(path / 'spike_templates.npy')).tolist()
    labels = {c: ('good' if c % 2 else 'mua') for c in initial}
    write_tsv(
        path / 'cluster_KSLabel.tsv',
        [{'cluster_id': c, 'KSLabel': label} for c, label in labels.items()],
        first_field='cluster_id',
    )
    with _Session(tempdir, params_path) as session:
        a, b = session.largest(2)
        session.supervisor.clustering.merge([a, b])
        session.supervisor.save()
    # The next session only finds the labels of the clusters that are left.
    with _Session(tempdir, params_path) as session:
        pass
    saved = (path / 'cluster_KSLabel.tsv').read_text().splitlines()[1:]
    assert not {a, b} & {int(line.split('\t')[0]) for line in saved}

    record, _, _ = replay_dataset(params_path)

    found = {unit['id']: unit['sorter_label'] for unit in record['truth']['initial_units']}
    assert found == labels
    assert record['truth']['counts']['n_without_sorter_label'] == 0


def test_benchmark_says_how_many_clusters_have_no_sorter_label(tempdir):
    params_path = _dataset(tempdir)
    # As phy saves it: clusters 0, 9 and 35 do not exist any more.
    path = params_path.parent / 'cluster_KSLabel.tsv'
    lines = path.read_text().splitlines(keepends=True)
    path.write_text(''.join(x for x in lines if x.split('\t')[0] not in ('0', '9', '35')))
    echoed = []
    summary = curation_replay([params_path], tempdir / 'replay', echo=echoed.append)
    assert summary['totals']['counts']['n_without_sorter_label'] == 3
    assert "The sorter's label is not known for 3 of its 62 clusters" in '\n'.join(echoed)

    echoed = []
    report = curation_benchmark(tempdir / 'replay', baselines=['ks-label'], echo=echoed.append)
    assert report['sources']['ks-label']['n_without_sorter_label'] == 3
    assert "The sorter's label is not known for 3 of 62 clusters" in '\n'.join(echoed)


# ------------------------------------------------------------------------------
# Files of the replay directory
# ------------------------------------------------------------------------------


def test_read_replay_leaves_out_the_records_of_an_earlier_run(tempdir):
    first = _dataset(tempdir, 'first')
    second = _dataset(tempdir, 'second', shift=3)
    replay_dir, before = _replay(tempdir, first, second)
    assert _ids(replay_dir) == sorted(before)

    # One of them is sorted again in place, and the replay made again.
    times = first.parent / 'spike_times.npy'
    np.save(times, np.load(times) + 7)
    _, after = _replay(tempdir, first, second)
    assert len(set(before) - set(after)) == 1
    assert (replay_dir / f'{(set(before) - set(after)).pop()}.json').exists()
    assert _ids(replay_dir) == sorted(after)

    # An interrupted run has no summary: every record is read.
    (replay_dir / SUMMARY_FILENAME).unlink()
    assert _ids(replay_dir) == sorted({*before, *after})
    (replay_dir / SUMMARY_FILENAME).write_text('{}')
    with raises(ValueError, match='is not the summary of a replay set'):
        _ids(replay_dir)


@mark.parametrize('with_summary', [True, False])
def test_benchmark_files_in_the_replay_directory(tempdir, with_summary):
    replay_dir, ids = _replay(tempdir, _dataset(tempdir))
    if not with_summary:
        (replay_dir / SUMMARY_FILENAME).unlink()
    args = ['curation-benchmark', str(replay_dir), '-b', 'ks-label']
    args += ['--output', str(replay_dir / 'report.json'), '--write-baselines', str(replay_dir)]
    for _ in range(2):
        result = CliRunner().invoke(phycli, args)
        assert result.exit_code == 0, result.exception
    assert _ids(replay_dir) == ids
    assert json.loads((replay_dir / 'report.json').read_text())['n_datasets'] == 1


@mark.parametrize('name', ['similarity', 'amplitude-dip'])
def test_baselines_do_not_read_the_files_of_another_sorting(tempdir, monkeypatch, name):
    from .. import _curation_benchmark

    first = _dataset(tempdir, 'first')
    second = _dataset(tempdir, 'second', shift=3)
    replay_dir, ids = _replay(tempdir, first, second)
    read = []

    def proposals(records):
        read.extend(record['dataset_id'] for record in records)
        return {}

    function = f'{name.replace("-", "_")}_proposals'
    monkeypatch.setattr(_curation_benchmark, function, proposals)
    curation_benchmark(replay_dir, baselines=[name], echo=_silent)
    assert read == sorted(ids)

    # The first one was sorted again since.
    path = first.parent / 'spike_templates.npy'
    templates = np.load(path)
    templates[np.flatnonzero(templates == 1)[0]] = 2
    np.save(path, templates)
    read.clear()
    echoed = []
    curation_benchmark(replay_dir, baselines=[name], echo=echoed.append)
    assert read == [ids[1]]
    assert any(
        line.startswith(f'{first.parent.resolve()}: no {name} proposals') for line in echoed
    )


# ------------------------------------------------------------------------------
# Classifier baseline
# ------------------------------------------------------------------------------


def test_classifier_baseline_holds_out_the_whole_training_data_of_an_animal(tempdir, monkeypatch):
    importorskip('sklearn')
    from phy.cluster import _unit_classifier

    from .. import _classifier_io
    from .._classifier import classifier_train
    from .test_classifier import _groups

    (tempdir / 'data').mkdir()
    params_paths = []
    for k, name in enumerate(('M1_day1', 'M1_day2', 'M2_day1', 'M3_day1')):
        params_path = _dataset(tempdir / 'data', name, shift=k, curated=False)
        groups = _groups(np.load(params_path.parent / 'spike_clusters.npy'))
        write_tsv(
            params_path.parent / 'cluster_group.tsv',
            [{'cluster_id': c, 'group': group} for c, group in groups.items()],
            first_field='cluster_id',
        )
        params_paths.append(params_path)
    config_dir = tempdir / 'config'
    classifier_train(params_paths, config_dir=config_dir, echo=_silent)
    # The training data of one dataset do not say where it was.
    store = _classifier_io.store_dir(config_dir)
    entries, _ = _classifier_io.read_dataset_entries(store)
    (last,) = [e for e in entries if 'M3_day1' in e.metadata['dataset_path']]
    del last.metadata['dataset_path']
    _classifier_io.write_dataset_entry(store, last)
    # The replay set has one dataset of the training data only.
    replay_dir, ids = _replay(tempdir, params_paths[0])
    records = [record for record, _ in read_replay(replay_dir)]

    held_out = []
    benchmark = _unit_classifier.benchmark_unit_classifier

    def spy(X, W, y, groups, **kwargs):
        held_out.append(set(groups.tolist()))
        return benchmark(X, W, y, groups, **kwargs)

    monkeypatch.setattr(_unit_classifier, 'benchmark_unit_classifier', spy)
    echoed = []
    report = curation_benchmark(
        replay_dir,
        baselines=['classifier'],
        group_by=r'M\d+',
        config_dir=config_dir,
        echo=echoed.append,
    )
    # Both days of the first animal are held out together.
    assert held_out == [{'M1', 'M2'}]
    assert report['sources']['classifier']['n_datasets'] == 1
    assert any(line.startswith('1 datasets of the training data do not say') for line in echoed)

    # Without groups, every dataset is its own.
    held_out.clear()
    classifier_proposals(records, group_names(records), config_dir=config_dir, echo=_silent)
    assert held_out == [{entry.dataset_id for entry in entries}]
