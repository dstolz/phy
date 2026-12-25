"""Tests of what phy works out from a sort folder for the lab database (no database, no client)."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import json
import os
import types
from pathlib import Path

import numpy as np
from phylib.io.model import TemplateModel
from pytest import fixture, mark, raises

from phy._provenance import _append_curation_save, _new_session

from .. import _labdb_capture as capture
from .._labdb_capture import (
    NotKnownError,
    Pending,
    build_record,
    capture_files,
    label_counts,
    list_folder,
    new_capture,
    record_digest,
    touched_files,
    work_key,
)

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


def _tsv(path, field, values):
    lines = [f'cluster_id\t{field}'] + [f'{c}\t{v}' for c, v in values.items()]
    Path(path).write_text('\n'.join(lines) + '\n')


def _sort_folder(folder, n_clusters=6):
    """A sort as Kilosort 4 leaves it: its labels under the header KSLabel, twice."""
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / 'spike_clusters.npy', np.repeat(np.arange(n_clusters), 3).astype(np.int32))
    np.save(folder / 'spike_times.npy', np.arange(3 * n_clusters, dtype=np.int64))
    labels = {c: ('good' if c % 2 else 'mua') for c in range(n_clusters)}
    _tsv(folder / 'cluster_KSLabel.tsv', 'KSLabel', labels)
    _tsv(folder / 'cluster_group.tsv', 'KSLabel', labels)  # the sorter's copy, not phy's
    (folder / 'params.py').write_text('n_channels_dat = 4\n')
    return folder


def _phy_counts(folder):
    """The counts as phy itself decides them: its model's metadata, its supervisor's rule."""
    metadata = TemplateModel._load_metadata(types.SimpleNamespace(dir_path=Path(folder)))
    groups = metadata.get('group', {})
    ids = [int(c) for c in np.unique(np.load(folder / 'spike_clusters.npy'))]
    shown = [groups.get(c) or 'unsorted' for c in ids]  # Supervisor.save: `... or 'unsorted'`
    return {g: shown.count(g) for g in ('good', 'mua', 'noise', 'unsorted')}


@fixture
def folder(tmp_path):
    return _sort_folder(tmp_path / 'SUBJ-ID-0123' / 's1' / 'kilosort4')


# ------------------------------------------------------------------------------
# The unit labels
# ------------------------------------------------------------------------------


def test_a_sort_never_curated_shows_the_sorters_labels_as_the_sorters(folder):
    counts = label_counts(folder)
    assert counts['source'] == 'sorter' and counts['field'] == 'KSLabel'
    assert (counts['good'], counts['mua'], counts['noise'], counts['unsorted']) == (3, 3, 0, 0)
    assert counts['total'] == 6 and counts['ids_from'] == 'labels'
    # phy itself shows every cluster of such a folder as unsorted: it reads no group.
    assert _phy_counts(folder) == {'good': 0, 'mua': 0, 'noise': 0, 'unsorted': 6}


def test_a_sort_curated_in_phy_is_counted_as_phy_shows_it(folder):
    # What a save in phy leaves: every cluster in cluster_group.tsv (header `group`),
    # the ones never labeled as `unsorted`, and cluster_info.tsv with one row per cluster.
    np.save(folder / 'spike_clusters.npy', np.repeat([0, 1, 2, 3, 4, 7, 8], 2).astype(np.int32))
    groups = {0: 'good', 1: 'good', 2: 'mua', 3: 'noise', 4: 'unsorted', 7: 'unsorted', 8: 'good'}
    _tsv(folder / 'cluster_group.tsv', 'group', groups)
    (folder / 'cluster_info.tsv').write_text(
        'cluster_id\tKSLabel\tgroup\tn_spikes\n'
        + ''.join(f'{c}\tgood\t{g}\t2\n' for c, g in groups.items())
    )
    counts = label_counts(folder)
    assert counts['source'] == 'phy' and counts['field'] == 'group'
    assert counts['ids_from'] == 'cluster_info.tsv' and counts['total'] == 7
    shown = {k: counts[k] for k in ('good', 'mua', 'noise', 'unsorted')}
    assert shown == {'good': 3, 'mua': 1, 'noise': 1, 'unsorted': 2} == _phy_counts(folder)


@mark.parametrize('with_info', [False, True])
def test_a_cluster_without_a_group_is_unsorted_as_in_phy(folder, with_info):
    # An older cluster_group.tsv that lists only the clusters a person labeled.
    _tsv(folder / 'cluster_group.tsv', 'group', {1: 'good', 4: 'noise'})
    if with_info:
        (folder / 'cluster_info.tsv').write_text(
            'cluster_id\tn_spikes\n' + ''.join(f'{c}\t3\n' for c in range(6))
        )
        counts = label_counts(folder)
        assert counts['ids_from'] == 'cluster_info.tsv'
        shown = {k: counts[k] for k in ('good', 'mua', 'noise', 'unsorted')}
        assert shown == {'good': 1, 'mua': 0, 'noise': 1, 'unsorted': 4} == _phy_counts(folder)
    else:
        # Only the label file says which clusters there are: it is said where they come from.
        counts = label_counts(folder)
        assert counts['ids_from'] == 'labels' and counts['total'] == 2
        assert (counts['good'], counts['noise'], counts['unsorted']) == (1, 1, 0)


def test_no_labels_at_all_is_every_cluster_unsorted(folder):
    (folder / 'cluster_KSLabel.tsv').unlink()
    (folder / 'cluster_group.tsv').unlink()
    counts = label_counts(folder)
    assert counts['source'] == 'none' and counts['field'] is None
    assert counts['ids_from'] == 'spike_clusters.npy'
    shown = {k: counts[k] for k in ('good', 'mua', 'noise', 'unsorted')}
    assert shown == {'good': 0, 'mua': 0, 'noise': 0, 'unsorted': 6} == _phy_counts(folder)


def test_a_label_that_is_no_group_of_phys_is_counted_apart(folder):
    _tsv(folder / 'cluster_group.tsv', 'group', {0: 'good', 1: 'Good', 2: 'maybe', 3: 'unsorted'})
    counts = label_counts(folder)
    assert (counts['good'], counts['other'], counts['unsorted'], counts['total']) == (1, 2, 1, 4)


def test_what_cannot_be_read_is_not_known_and_never_a_number(tmp_path, folder, monkeypatch):
    with raises(NotKnownError, match='is not there'):
        label_counts(tmp_path / 'nowhere')
    for name in ('cluster_KSLabel.tsv', 'cluster_group.tsv', 'spike_clusters.npy'):
        (folder / name).unlink()
    with raises(NotKnownError, match='no label file lists the clusters'):
        label_counts(folder)
    # Too large to count the clusters without opening the sort: said, not read.
    np.save(folder / 'spike_clusters.npy', np.zeros(100, dtype=np.int32))
    monkeypatch.setattr(capture, 'MAX_SPIKE_CLUSTERS_BYTES', 10)
    with raises(NotKnownError, match='too large'):
        label_counts(folder)


def test_the_metadata_is_the_models_own(folder):
    _tsv(folder / 'cluster_quality.csv', 'quality', {0: 1.5})
    (folder / 'cluster_info.tsv').write_text(
        'cluster_id\tgroup\n0\tnoise\n'
    )  # never read as labels
    ours = capture.folder_metadata(folder)
    assert ours == TemplateModel._load_metadata(types.SimpleNamespace(dir_path=folder))
    assert 'group' not in ours and set(ours) >= {'KSLabel', 'quality'}


# ------------------------------------------------------------------------------
# The files a save changed
# ------------------------------------------------------------------------------


def test_the_listing_leaves_out_what_is_no_result(folder):
    for name in capture.SKIP_NAMES + ('phy.log', 'x.tmp', 'y.partial'):
        (folder / name).write_text('x')
    (folder / '.phy').mkdir()
    (folder / '.phy' / 'state.json').write_text('{}')
    assert set(list_folder(folder)) == {
        'spike_clusters.npy',
        'spike_times.npy',
        'cluster_KSLabel.tsv',
        'cluster_group.tsv',
        'params.py',
    }
    assert capture.role_of('spike_clusters.npy') == capture.role_of('spike_times.npy') == 'spikes'
    assert capture.role_of('templates.npy') == 'waveforms' and capture.role_of('params.py') is None


def test_only_the_files_a_session_touched_are_read(folder, monkeypatch):
    raw = folder / 'recording.dat'
    raw.write_bytes(b'\0' * 1000)
    before = list_folder(folder)
    # A save: one file rewritten with other bytes, one with the same bytes, one new.
    _tsv(folder / 'cluster_group.tsv', 'group', {0: 'good'})
    os.utime(folder / 'params.py', ns=(1, before['params.py'][1] + 5_000_000_000))
    (folder / 'cluster_info.tsv').write_text('cluster_id\tgroup\n0\tgood\n')
    names = touched_files(folder, before=before)
    assert names == ['cluster_group.tsv', 'cluster_info.tsv', 'params.py']

    read = []
    real = capture.sha256_file
    monkeypatch.setattr(capture, 'sha256_file', lambda p: (read.append(Path(p).name), real(p))[1])
    files = capture_files(folder, names)
    assert read == names and 'recording.dat' not in read
    assert [f['name'] for f in files] == names
    assert files[0]['size_bytes'] == (folder / 'cluster_group.tsv').stat().st_size
    assert len(files[0]['sha256']) == 64

    # Without a listing of the folder as it was: by the files' times against the session's start.
    old = 1_600_000_000
    os.utime(raw, (old, old))
    os.utime(folder / 'spike_times.npy', (old, old))
    assert 'recording.dat' not in touched_files(folder, since=old + 60)
    assert 'cluster_info.tsv' in touched_files(folder, since=old + 60)
    assert 'recording.dat' in touched_files(folder, since=old + 1)  # within the slack
    with raises(ValueError):
        touched_files(folder)


def test_a_file_that_changes_while_it_is_read_is_not_captured(folder, monkeypatch):
    real = capture.sha256_file

    def changing(path):
        out = real(path)
        Path(path).write_text('other bytes, written while it was read')
        return out

    monkeypatch.setattr(capture, 'sha256_file', changing)
    with raises(NotKnownError, match='changed while it was read'):
        capture_files(folder, ['params.py'])
    monkeypatch.setattr(capture, 'sha256_file', real)
    assert capture_files(folder, ['gone.tsv']) == []


# ------------------------------------------------------------------------------
# The record of a save
# ------------------------------------------------------------------------------

CONTEXT = {
    'sort_event_id': '11111111-1111-4111-8111-111111111111',
    'session_id': '22222222-2222-4222-8222-222222222222',
    'subject_id': 'SUBJ-ID-0123',
    'storage_root_id': 3,
    'storage_root': 'nas-main',
    'folder': 'SUBJ-ID-0123/s1/kilosort4',
}


def test_the_work_key_is_the_history_lines_own_text(tmp_path):
    session = _new_session()
    line = _append_curation_save(tmp_path, session)
    written = json.loads((tmp_path / 'phy_curation_history.jsonl').read_text())
    assert line == written
    assert work_key(line) == f'phy:{written["session_id"]}:{written["saved_at"]}'
    assert work_key(None) is None and work_key({'session_id': 'x'}) is None
    assert work_key({'session_id': 'two words', 'saved_at': 't'}) is None
    assert work_key({'session_id': 's' * 200, 'saved_at': 't'}) is None
    assert work_key({'session_id': 'caf\u00e9', 'saved_at': 't'}) is None


def test_the_history_line_is_written_as_it_always_was(tmp_path):
    session = {**_new_session(), 'dataset_path': str(tmp_path)}
    returned = _append_curation_save(tmp_path, session)
    text = (tmp_path / 'phy_curation_history.jsonl').read_bytes()
    # The file is written in text mode, as it always was: the line ends as the platform
    # ends a line (CR LF on Windows).
    assert text == (json.dumps(returned, sort_keys=True) + os.linesep).encode('utf8')
    assert set(returned) == set(session) | {'event', 'saved_at'}
    assert returned['event'] == 'curation_saved'
    # When the line cannot be appended there is nothing to name the save by.
    blocked = tmp_path / 'blocked'
    (blocked / 'phy_curation_history.jsonl').mkdir(parents=True)
    assert _append_curation_save(blocked, session) is None


def test_the_record_of_a_save(folder):
    session = {**_new_session(), 'dataset_path': str(folder)}
    history = _append_curation_save(folder, session)
    files = capture_files(
        folder,
        ['cluster_group.tsv', 'params.py', 'phy_curation_history.jsonl', 'spike_clusters.npy'],
    )
    sha = {f['name']: f['sha256'] for f in files}
    made = new_capture(CONTEXT, session, history, files)
    present = {
        'spike_times.npy': {'artifact_id': 'a-times', 'checksum': 'f' * 64},
        'spike_clusters.npy': {'artifact_id': 'a-clusters', 'checksum': sha['spike_clusters.npy']},
        'cluster_group.tsv': {'artifact_id': 'a-group', 'checksum': 'A' * 64},
        'params.py': {'artifact_id': 'a-params', 'checksum': sha['params.py'].upper()},
    }
    record, digest = build_record(made, present)
    assert record['event_type'] == 'analysis' and record['event_id'] == made['event_id']
    assert record['session_id'] == CONTEXT['session_id']
    assert record['work_key'] == f'phy:{history["session_id"]}:{history["saved_at"]}'
    assert record['occurred_at'] == session['session_started_at']
    assert record['detail'] == {
        'pipeline_name': 'phy',
        'code_version': capture.code_version(session['software']),
        'started_at': session['session_started_at'],
        'finished_at': history['saved_at'],
        'status': 'succeeded',
    }
    assert record['attributes'] == {
        'step': 'curation',
        'tool': 'phy',
        'sort_event_id': CONTEXT['sort_event_id'],
    }
    # The outputs: other bytes replace the present row, a new file is new, the same
    # bytes (whatever the case of the checksum's letters) are no output.
    assert record['outputs'] == [
        {
            'storage_root_id': 3,
            'relative_path': 'SUBJ-ID-0123/s1/kilosort4/cluster_group.tsv',
            'checksum': sha['cluster_group.tsv'],
            'size_bytes': (folder / 'cluster_group.tsv').stat().st_size,
            'replaces': 'a-group',
        },
        {
            'storage_root_id': 3,
            'relative_path': 'SUBJ-ID-0123/s1/kilosort4/phy_curation_history.jsonl',
            'checksum': sha['phy_curation_history.jsonl'],
            'size_bytes': (folder / 'phy_curation_history.jsonl').stat().st_size,
        },
    ]
    # The inputs: the files as the database had them before this save, each once.
    assert record['inputs'] == [
        {'artifact_id': 'a-group'},
        {'artifact_id': 'a-params'},
        {'artifact_id': 'a-clusters'},
        {'artifact_id': 'a-times'},
    ]
    assert digest == record_digest(record) == build_record(made, present)[1]
    assert record_digest({**record, 'work_key': 'other'}) != digest
    json.dumps(record)  # every value is JSON as it stands

    # A role, and no key when the save could not be noted.
    np.save(folder / 'spike_clusters.npy', np.arange(3))
    again = new_capture(CONTEXT, session, None, capture_files(folder, ['spike_clusters.npy']))
    record, _ = build_record(again, present)
    assert 'work_key' not in record and again['saved_at']
    assert record['outputs'][0]['role'] == 'spikes'
    assert record['outputs'][0]['replaces'] == 'a-clusters'


def test_the_code_version_and_times():
    software = {'phy': {'version': '2.2.0', 'commit': 'ec961bde9999', 'dirty': True}}
    assert capture.code_version(software) == '2.2.0+git.ec961bde.dirty'
    assert capture.code_version({'phy': {'version': '2.2.0', 'commit': None}}) == '2.2.0'
    when = capture.parse_time('2026-12-24T22:00:00.123Z')
    assert when.utcoffset().total_seconds() == 0 and when.microsecond == 123000
    with raises(ValueError):
        capture.parse_time('2026-12-24T22:00:00')


# ------------------------------------------------------------------------------
# Saves that wait
# ------------------------------------------------------------------------------


def test_pending_saves_are_kept_whole_and_listed_oldest_first(tmp_path, monkeypatch):
    pending = Pending(tmp_path / 'pending')
    assert pending.entries() == [] and pending.summary() == ''
    times = iter(['2026-12-24T10:00:00.000+00:00', '2026-12-24T09:00:00.000+00:00'])
    monkeypatch.setattr(capture, '_now', lambda: next(times))
    first = pending.add({'event_id': 'b', 'context': CONTEXT, 'files': []})
    second = pending.add({'event_id': 'a', 'context': CONTEXT, 'files': []})
    assert [e['event_id'] for e in pending.entries()] == ['a', 'b']  # by time, not by name
    assert first['state'] == 'waiting' and first['record'] is None
    assert sorted(p.name for p in pending.folder.iterdir()) == ['a.json', 'b.json']

    second['state'], second['reason'] = 'failed', 'the database said no'
    pending.save(second)
    assert pending.counts() == (1, 1, ['the database said no'])
    assert '1 save(s) of this computer are not in the lab database yet' in pending.summary()
    assert 'the database said no' in pending.summary()

    # A file that is no entry is left alone, and nothing is lost by it.
    (pending.folder / 'note.json').write_text('{"format": "something else"}')
    (pending.folder / 'cut.json').write_text('{"format": ')
    assert [e['event_id'] for e in pending.entries()] == ['a', 'b']
    assert (pending.folder / 'cut.json').exists()
    pending.remove('a')
    pending.remove('a')
    assert [e['event_id'] for e in pending.entries()] == ['b']


def test_pending_lives_in_phys_user_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    assert capture.pending_folder() == tmp_path / '.phy' / 'labdb' / 'pending'
