"""Tests of phy's door to the lab database, against a stand-in for the client.

The last test runs against a real database, and only when CARASLABDB_TEST_DB names a
scratch database with the server's schema and the client package is installed.
"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import json
import os
import subprocess
import sys
import threading
import types
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from pytest import fixture, importorskip, mark, raises

from phy._provenance import _append_curation_save, _new_session
from phy.apps import phycli

from .. import _labdb
from .. import _labdb_capture as capture
from .._labdb_capture import NotKnownError, Pending
from .test_labdb_capture import _sort_folder, _tsv

UTC = timezone.utc


def _t(hour, minute=0):
    return datetime(2026, 12, 24, hour, minute, tzinfo=UTC)


# ------------------------------------------------------------------------------
# A stand-in for the client
# ------------------------------------------------------------------------------


class RefusedError(Exception):
    """What the client raises when the database refuses a statement."""


class FakeClient:
    """The client's methods that the door uses, keeping the database's rules it relies on."""

    def __init__(self):
        self.roots = [{'root_id': 3, 'name': 'nas-main'}, {'root_id': 4, 'name': 'ws-rig2-d'}]
        self.sessions = []
        self.persons = [{'person_id': 'p1', 'full_name': 'A. Example'}]
        self.events = []
        self.artifacts = []  # rows with a 'present' flag
        self.dispositions = []
        self.tags = []
        self.calls = []
        self.refuse = None  # a function(record) that raises, or None
        self.refuse_tag = False
        self.closed = False

    # ---- what a test puts in -------------------------------------------------
    def add_session(self, session_id, subject, label, started=None):
        self.sessions.append(
            {
                'session_id': session_id,
                'subject_id': subject,
                'label': label,
                'started_at': started or _t(10),
                'storage_root_id': 3,
                'relative_path': f'{subject}/{label}',
            }
        )

    def add_event(self, event_id, session_id, pipeline, occurred, finished=None, **more):
        row = {
            'event_id': event_id,
            'event_type': 'analysis',
            'session_id': session_id,
            'pipeline_name': pipeline,
            'occurred_at': occurred,
            'finished_at': finished,
            'recorded_by': None,
            'attributes': {},
        }
        row.update(more)
        self.events.append(row)
        return row

    def add_file(self, artifact_id, event_id, path, checksum, role=None, root=3, **more):
        event = next(e for e in self.events if e['event_id'] == event_id)
        session = next((s for s in self.sessions if s['session_id'] == event['session_id']), {})
        row = {
            'artifact_id': artifact_id,
            'produced_by_event_id': event_id,
            'storage_root_id': root,
            'relative_path': path,
            'checksum': checksum,
            'role': role,
            'session_id': event['session_id'],
            'subject_id': session.get('subject_id'),
            'present': True,
        }
        row.update(more)
        self.artifacts.insert(0, row)  # newest first, as the client gives them
        return row

    # ---- the client's reads --------------------------------------------------
    def get_storage_roots(self):
        self.calls.append('get_storage_roots')
        return list(self.roots)

    def get_sessions(self):
        self.calls.append('get_sessions')
        return list(self.sessions)

    def get_persons(self):
        self.calls.append('get_persons')
        return list(self.persons)

    def get_events_with_detail(self, event_type, *, session_id=None):
        self.calls.append('get_events_with_detail')
        assert event_type == 'analysis'
        return [e for e in self.events if session_id is None or e['session_id'] == session_id]

    def get_artifacts(
        self, *, role=None, present_only=False, storage_root_id=None, path_prefix=None,
        relative_path=None,
    ):  # fmt: skip
        self.calls.append('get_artifacts')
        rows = []
        for a in self.artifacts:
            if present_only and not a['present']:
                continue
            if role is not None and a['role'] != role:
                continue
            if storage_root_id is not None and a['storage_root_id'] != storage_root_id:
                continue
            if path_prefix is not None and not a['relative_path'].startswith(path_prefix):
                continue
            if relative_path is not None and a['relative_path'] != relative_path:
                continue
            rows.append(dict(a))
        return rows

    # ---- the client's writes ---------------------------------------------------
    def record_event(self, event_type, *, event_id, digest, occurred_at, session_id, attributes,
                     detail, inputs, outputs, work_key=None):  # fmt: skip
        self.calls.append('record_event')
        record = {'event_id': event_id, 'digest': digest, 'work_key': work_key}
        assert event_type == 'analysis'
        assert occurred_at.tzinfo is not None and detail['finished_at'].tzinfo is not None
        if self.refuse is not None:
            self.refuse(record)
        known = next((e for e in self.events if e['event_id'] == event_id), None)
        if known is not None:
            if known['digest'] != digest:
                raise RefusedError(
                    f'event {event_id} is in the database already as a different record'
                )
            return self._answer(known['event_id'], 'existing', outputs)
        same = next((e for e in self.events if work_key and e.get('work_key') == work_key), None)
        if same is not None:
            return self._answer(same['event_id'], 'same_work', outputs)
        for o in outputs:
            old = o.get('replaces')
            if old and not any(a['artifact_id'] == old and a['present'] for a in self.artifacts):
                raise RefusedError(f'artifact {old} is not present: it cannot be replaced')
        self.add_event(
            event_id, session_id, detail['pipeline_name'], occurred_at, detail['finished_at'],
            attributes=dict(attributes), digest=digest, work_key=work_key, recorded_by='p1',
            inputs=[i['artifact_id'] for i in inputs],
        )  # fmt: skip
        for o in outputs:
            path, checksum = o['relative_path'], o['checksum']
            there = [a for a in self.artifacts if a['present'] and a['relative_path'] == path]
            if any(a['checksum'] == checksum for a in there):
                continue
            new = self.add_file(str(uuid.uuid4()), event_id, path, checksum, o.get('role'),
                                root=o['storage_root_id'], size_bytes=o['size_bytes'])  # fmt: skip
            if o.get('replaces'):
                self._replaced(o['replaces'], new['artifact_id'])
        return self._answer(event_id, 'inserted', outputs)

    def _replaced(self, old, new):
        for a in self.artifacts:
            if a['artifact_id'] == old:
                a['present'] = False
        self.dispositions.append((old, 'replaced', new))

    def _answer(self, event_id, outcome, outputs):
        ids = []
        for o in outputs:
            row = next(
                (
                    a
                    for a in self.artifacts
                    if a['present']
                    and a['relative_path'] == o['relative_path']
                    and a['checksum'] == o['checksum']
                ),
                None,
            )
            ids.append(row['artifact_id'] if row else None)
        return {
            'event_id': event_id,
            'outcome': outcome,
            'output_ids': ids,
            'unchanged': [i is not None and outcome != 'inserted' for i in ids],
            'skipped_inputs': [],
            'skipped_replaces': [],
        }

    def add_artifact(self, *, produced_by_event_id, storage_root_id, relative_path, checksum,
                     size_bytes=None, role=None, subject_id=None, session_id=None):  # fmt: skip
        self.calls.append('add_artifact')
        row = self.add_file(str(uuid.uuid4()), produced_by_event_id, relative_path, checksum,
                            role, root=storage_root_id, size_bytes=size_bytes)  # fmt: skip
        return row['artifact_id']

    def add_artifact_disposition(self, *, artifact_id, disposition, occurred_at,
                                 successor_artifact_id=None):  # fmt: skip
        self.calls.append('add_artifact_disposition')
        assert disposition == 'replaced' and occurred_at.tzinfo is not None
        self._replaced(artifact_id, successor_artifact_id)

    def set_tag(self, kind, entity_id, tag):
        self.calls.append('set_tag')
        if self.refuse_tag:
            raise RefusedError('tag stage:curated is retired')
        self.tags.append((kind, entity_id, tag))

    def disconnect(self):
        self.closed = True


FOLDER = 'SUBJ-ID-0123/s1/kilosort4'


def _sha(path):
    return capture.sha256_file(path)[0]


@fixture
def world(tmp_path):
    """A sort folder on this computer and the database that knows it (the stand-in)."""
    folder = _sort_folder(tmp_path / 'nas' / 'SUBJ-ID-0123' / 's1' / 'kilosort4')
    db = FakeClient()
    db.add_session('ses1', 'SUBJ-ID-0123', 's1')
    db.add_event('sort1', 'ses1', 'kilosort4', _t(11), _t(11, 30))
    for name in sorted(p.name for p in folder.iterdir()):
        db.add_file('a-' + name, 'sort1', f'{FOLDER}/{name}', _sha(folder / name),
                    capture.role_of(name))  # fmt: skip
    row = next(r for r in _labdb.read_sorts(db) if r['folder'] == FOLDER)
    db.calls.clear()
    return types.SimpleNamespace(
        folder=folder, db=db, row=row, tmp=tmp_path, pending=Pending(tmp_path / 'pending')
    )


def _save_in_phy(folder, session, groups=None):
    """What a save in phy leaves in a sort folder; returns the history line."""
    groups = groups or {0: 'good', 1: 'mua', 2: 'noise', 3: 'unsorted', 4: 'good', 5: 'unsorted'}
    _tsv(folder / 'cluster_group.tsv', 'group', groups)
    (folder / 'cluster_info.tsv').write_text(
        'cluster_id\tgroup\n' + ''.join(f'{c}\t{g}\n' for c, g in groups.items())
    )
    return _append_curation_save(folder, session)


def _context(world, connect=None):
    return _labdb.Context(
        world.row, world.folder, connect=connect or (lambda: world.db), pending=world.pending
    )


def _saved(context, history, session, timeout=20):
    context.saved(history, session)
    assert context.wait(timeout), 'the save was not dealt with in time'


# ------------------------------------------------------------------------------
# The rows
# ------------------------------------------------------------------------------


def test_the_rows_are_the_sort_folders_with_their_curations():
    db = FakeClient()
    db.persons.append({'person_id': 'p2', 'full_name': 'B. Example'})
    db.add_session('ses1', 'SUBJ-ID-0123', 's1', _t(10))
    db.add_session('ses2', 'SUBJ-ID-0124', 's1', _t(12))
    db.add_session('ses3', 'SUBJ-ID-0125', 's1')
    # One session with two sorts, and curations of each.
    db.add_event('sortA', 'ses1', 'kilosort4', _t(11), _t(11, 30))
    db.add_event('sortB', 'ses1', 'spikeinterface/kilosort4', _t(13), _t(13, 30))
    db.add_file('f1', 'sortA', 'SUBJ-ID-0123/s1/kilosort4/spike_times.npy', '1' * 64, 'spikes')
    db.add_file('f2', 'sortA', 'SUBJ-ID-0123/s1/kilosort4/spike_clusters.npy', '2' * 64, 'spikes')
    db.add_file('f3', 'sortB', 'SUBJ-ID-0123/s1/si/spike_times.npy', '3' * 64, 'spikes')
    db.add_event('phy1', 'ses1', 'phy', _t(12), _t(12, 30), recorded_by='p1')  # after A only
    db.add_event('phy2', 'ses1', 'phy', _t(14), _t(14, 30), recorded_by='p2')  # latest sort: B
    db.add_event('phy3', 'ses1', 'phy', _t(15), _t(15, 30), recorded_by='p2',
                 attributes={'sort_event_id': 'sortA'})  # fmt: skip
    db.add_event('phy0', 'ses1', 'phy', _t(9))  # before every sort: no sort's
    # A sort never curated, one curation in a session with one sort, a spikes file that is
    # no sort, a sort file that is gone, and an analysis that is no curation.
    db.add_event('sortC', 'ses2', 'kilosort4', _t(13))
    db.add_file('f4', 'sortC', 'SUBJ-ID-0124/s1/kilosort4/spike_times.npy', '4' * 64, 'spikes', 4)
    db.add_file('f5', 'sortC', 'SUBJ-ID-0124/s1/s1_spikes.mat', '5' * 64, 'spikes')
    db.add_event('other', 'ses2', 'my_toolbox/figures', _t(14))
    db.add_event('sortD', 'ses3', 'kilosort4', _t(13))
    db.add_file('f6', 'sortD', 'SUBJ-ID-0125/s1/kilosort4/spike_times.npy', '6' * 64, 'spikes',
                present=False)  # fmt: skip

    rows = _labdb.read_sorts(db)
    assert sorted(db.calls) == ['get_artifacts', 'get_events_with_detail', 'get_persons',
                                'get_sessions', 'get_storage_roots']  # fmt: skip
    assert [(r['subject_id'], r['folder']) for r in rows] == [
        ('SUBJ-ID-0123', 'SUBJ-ID-0123/s1/kilosort4'),
        ('SUBJ-ID-0123', 'SUBJ-ID-0123/s1/si'),
        ('SUBJ-ID-0124', 'SUBJ-ID-0124/s1/kilosort4'),
    ]
    a, b, c = rows
    assert (a['sorter'], a['sorted_at'], a['status'], a['saves']) == (
        'kilosort4', _t(11, 30), 'Curated', 2)  # fmt: skip
    assert (a['curated_at'], a['curated_by']) == (_t(15, 30), 'B. Example')
    assert (b['sorter'], b['status'], b['saves'], b['curated_by']) == (
        'spikeinterface/kilosort4', 'Curated', 1, 'B. Example')  # fmt: skip
    assert (c['status'], c['saves'], c['curated_at'], c['curated_by']) == ('Sorted', 0, None, '')
    assert c['sorted_at'] == _t(13)  # no finished_at: when it occurred
    assert (a['root'], c['root'], a['session'], a['recorded']) == (
        'nas-main', 'ws-rig2-d', 's1', _t(10))  # fmt: skip
    assert a['sort_key'] != b['sort_key'] and a['session_id'] == 'ses1'


def test_the_browser_shows_what_the_files_say(world, monkeypatch):
    importorskip('caraslabdb')
    from caraslabdb.gui import BrowserSpec, Problem

    mapped = {'nas-main': world.tmp / 'nas'}

    class Roots:
        def resolve(self, name, relative_path=''):
            return mapped[name] / relative_path if name in mapped else None

    reads = []
    real = _labdb.label_counts
    monkeypatch.setattr(_labdb, 'label_counts', lambda p: (reads.append(p), real(p))[1])
    facts = _labdb.FolderFacts(Roots())
    spec = _labdb.browser_spec(facts, world.pending)
    assert isinstance(spec, BrowserSpec) and spec.app == 'phy' and spec.row_key == 'sort_key'
    assert [c.label for c in spec.columns] == [
        'Subject', 'Session', 'Status', 'Good', 'Multi', 'Unclassified', 'Noise', 'Labels from',
        'Curated', 'By', 'Saves', 'Sorter', 'Sorted', 'Recorded', 'Storage root', 'Folder',
        'Folder here']  # fmt: skip
    assert [c.label for c in spec.columns if not c.visible] == ['Folder']
    assert [(a.key, a.label, a.default) for a in spec.actions] == [('open', 'Open', True)]
    assert spec.actions[0].is_enabled([{}]) and not spec.actions[0].is_enabled([{}, {}])
    assert (spec.tags.kind, spec.tags.id_key) == ('session', 'session_id')
    lazy = {c.key: c for c in spec.columns if c.lazy}

    rows = spec.source(world.db)
    row = next(r for r in rows if r['folder'] == FOLDER)
    # Never curated: the sorter's own labels, shown as the sorter's.
    good = lazy['good'].lazy(row)
    assert isinstance(good, _labdb.SorterCount) and good == 3
    assert (
        lazy['good'].text(good) == '3 (sorter)'
        and lazy['noise'].text(lazy['noise'].lazy(row)) == '0 (sorter)'
    )
    assert lazy['labels_from'].lazy(row) == 'sorter (KSLabel)'
    assert lazy['folder_here'].lazy(row) == str(world.folder)
    assert len(reads) == 1, 'one read of the folder serves every column'

    # Curated in phy: phy's groups, as plain numbers. The rows read again forget the files.
    _save_in_phy(world.folder, _new_session())
    assert lazy['good'].lazy(row) == 3  # still what was read
    row = next(r for r in spec.source(world.db) if r['folder'] == FOLDER)
    shown = [lazy[k].lazy(row) for k in ('good', 'mua', 'unsorted', 'noise')]
    assert shown == [2, 1, 2, 1] and not any(isinstance(v, _labdb.SorterCount) for v in shown)
    assert lazy['unsorted'].text(2) == '2' and lazy['labels_from'].lazy(row) == 'phy'

    # A root that is not mapped here, and a folder that is not there: not known, never 0.
    elsewhere = dict(row, sort_key='x', root='ws-rig2-d')
    gone = dict(row, sort_key='y', folder='SUBJ-ID-0999/s1/kilosort4')
    for other, why in ((elsewhere, 'is not mapped on this computer'), (gone, 'is not there')):
        for key in ('good', 'mua', 'unsorted', 'noise', 'labels_from', 'folder_here'):
            value = lazy[key].lazy(other)
            assert isinstance(value, Problem) and why in value.reason, (key, value)
    assert _labdb.params_of(row, facts) == (world.folder / 'params.py', '')
    assert 'is not mapped' in _labdb.params_of(elsewhere, facts)[1]
    (world.folder / 'params.py').unlink()
    assert _labdb.params_of(row, facts)[0] is None
    assert 'has no params.py' in _labdb.params_of(row, facts)[1]


def test_the_browser_window_shows_the_rows(qtbot, world, tmp_path, monkeypatch):
    importorskip('caraslabdb')
    from caraslabdb.gui import Browser

    monkeypatch.setenv('CARASLABDB_CLIENT_DIR', str(tmp_path / 'client'))
    assert 'nas-main is' in _labdb.set_root('nas-main', str(world.tmp / 'nas'))
    facts = _labdb.FolderFacts(_labdb.load_roots())
    browser = Browser(_labdb.browser_spec(facts, world.pending), db=world.db,
                      folder=tmp_path / 'client')  # fmt: skip
    qtbot.addWidget(browser)
    browser.show()
    model = browser.widget.view.model()
    qtbot.waitUntil(lambda: model.rowCount() == 1, timeout=10000)

    def cell(label):
        column = next(i for i in range(model.columnCount()) if model.headerData(i, 1) == label)
        return model.data(model.index(0, column))

    assert (cell('Subject'), cell('Sorter'), cell('Status')) == (
        'SUBJ-ID-0123',
        'kilosort4',
        'Sorted',
    )
    qtbot.waitUntil(lambda: cell('Labels from') == 'sorter (KSLabel)', timeout=10000)
    assert [cell(c) for c in ('Good', 'Multi', 'Unclassified', 'Noise')] == [
        '3 (sorter)', '3 (sorter)', '0 (sorter)', '0 (sorter)']  # fmt: skip
    assert cell('Folder here') == str(world.folder)
    browser.widget.select_rows([0])
    assert [r['folder'] for r in browser.selected_rows()] == [FOLDER]
    browser.reject()


def test_browse_opens_the_chosen_sort_with_its_context(world, tmp_path, monkeypatch):
    gui = importorskip('caraslabdb.gui')
    monkeypatch.setenv('CARASLABDB_CLIENT_DIR', str(tmp_path / 'client'))
    _labdb.set_root('nas-main', str(world.tmp / 'nas'))
    monkeypatch.setattr(_labdb, 'Pending', lambda: world.pending)
    monkeypatch.setattr(_labdb, 'connect', lambda: world.db)
    opened, shown = [], []

    class FakeBrowser:
        """Stands in for the window: a person opens the sort once, then closes the browser."""

        def __init__(self, spec, connect=None):
            self.rows = (
                [] if opened else [r for r in spec.source(connect()) if r['folder'] == FOLDER]
            )
            shown.append(spec.title)

        def run(self):
            return self.rows

    def template_gui(params_path, allow_python_execution=False, labdb=None):
        opened.append((params_path, allow_python_execution))
        session = _new_session()
        labdb.saved(_save_in_phy(world.folder, session), session)  # a save, then the GUI closes

    import phy.apps.template.gui as template

    monkeypatch.setattr(gui, 'Browser', FakeBrowser, raising=False)
    monkeypatch.setattr(template, 'template_gui', template_gui)
    _labdb.browse(allow_python_execution=False)
    assert opened == [(str(world.folder / 'params.py'), False)]
    assert shown == ['Sorted recordings', 'Sorted recordings']
    assert [e['pipeline_name'] for e in world.db.events] == ['kilosort4', 'phy']
    assert world.pending.entries() == []


# ------------------------------------------------------------------------------
# Recording a save
# ------------------------------------------------------------------------------


def test_a_save_is_recorded_with_what_it_changed(world):
    raw = world.folder / 'recording.dat'  # nothing phy writes: never read
    raw.write_bytes(b'\0' * 4096)
    context = _context(world)
    session = {**_new_session(), 'dataset_path': str(world.folder)}
    before = {a['relative_path']: a['artifact_id'] for a in world.db.artifacts}
    assert not [t for t in threading.enumerate() if t.name == 'phy-labdb-save']

    history = _save_in_phy(world.folder, session)
    _saved(context, history, session)

    [result] = context.results
    assert result['state'] == 'recorded' and 'recorded as event' in result['message']
    event = world.db.events[-1]
    assert event['pipeline_name'] == 'phy' and event['session_id'] == 'ses1'
    assert event['work_key'] == f'phy:{history["session_id"]}:{history["saved_at"]}'
    assert event['occurred_at'] == capture.parse_time(session['session_started_at'])
    assert event['finished_at'] == capture.parse_time(history['saved_at'])
    assert event['attributes'] == {'step': 'curation', 'tool': 'phy', 'sort_event_id': 'sort1'}
    made = {a['relative_path'][len(FOLDER) + 1 :] for a in world.db.artifacts
            if a['produced_by_event_id'] == event['event_id']}  # fmt: skip
    assert made == {'cluster_group.tsv', 'cluster_info.tsv', 'phy_curation_history.jsonl'}
    assert world.db.dispositions == [
        (before[f'{FOLDER}/cluster_group.tsv'], 'replaced',
         next(a['artifact_id'] for a in world.db.artifacts
              if a['present'] and a['relative_path'] == f'{FOLDER}/cluster_group.tsv'))
    ]  # fmt: skip
    assert sorted(event['inputs']) == sorted(before.values())
    assert world.db.tags == [('artifact', 'a-params.py', 'stage:curated')]
    assert world.pending.entries() == [] and world.db.closed

    # A second save of the session replaces what the first one wrote, and names itself.
    world.db.calls.clear()
    history2 = _save_in_phy(world.folder, session, {0: 'noise', 1: 'mua'})
    _saved(context, history2, session)
    second = world.db.events[-1]
    assert second['work_key'] == f'phy:{history2["session_id"]}:{history2["saved_at"]}'
    assert second['work_key'] != event['work_key']
    replaced = {d[0] for d in world.db.dispositions[1:]}
    first_rows = {a['artifact_id'] for a in world.db.artifacts
                  if a['produced_by_event_id'] == event['event_id']}  # fmt: skip
    assert replaced == first_rows and len(replaced) == 3
    assert world.db.calls.count('record_event') == 1
    assert [r['state'] for r in context.results] == ['recorded', 'recorded']
    assert context.pending.entries() == []


def test_saves_that_follow_each_other_are_one_record(world):
    context = _context(world)
    session = _new_session()
    history = _save_in_phy(world.folder, session)
    later = {'history': history, 'session': session}
    context._queue.put(later)  # another save is waiting behind this one
    context._record({'history': history, 'session': session})
    assert world.db.calls == [] and world.pending.entries() == []
    context._queue.get_nowait()
    context._record(later)
    assert world.db.calls.count('record_event') == 1


def test_a_save_waits_when_the_database_is_out_of_reach(world, caplog):
    def no_database():
        raise ConnectionError('connection to server at "dbhost.example" failed: timeout expired')

    context = _context(world, connect=no_database)
    session = _new_session()
    first = _save_in_phy(world.folder, session)
    _saved(context, first, session)
    second = _save_in_phy(world.folder, session, {0: 'mua'})
    _saved(context, second, session)

    waiting = world.pending.entries()
    assert [e['state'] for e in waiting] == ['waiting', 'waiting']
    assert [e['capture']['work_key'][-len(h['saved_at']):] for e, h in zip(waiting, (first, second))] \
        == [first['saved_at'], second['saved_at']]  # fmt: skip
    assert all(e['record'] is None for e in waiting)
    assert 'kept in' in caplog.text and 'could not be reached' in caplog.text
    text = (world.pending.path(waiting[0]['event_id'])).read_text()
    assert 'dbhost' not in json.dumps(waiting[0]['capture']) and 'password' not in text
    assert world.db.calls == []


def test_waiting_saves_are_sent_oldest_first(world, monkeypatch):
    def no_database():
        raise ConnectionError('timeout expired')

    context = _context(world, connect=no_database)
    session = _new_session()
    first = _save_in_phy(world.folder, session)
    _saved(context, first, session)
    second = _save_in_phy(world.folder, session, {0: 'mua'})
    _saved(context, second, session)
    monkeypatch.setattr(_labdb, 'connect', no_database)
    lines = _labdb.send_lines(pending=world.pending)
    assert len(lines) == 2 and all(
        'waiting\tthe database could not be reached' in x for x in lines
    )
    assert len(world.pending.entries()) == 2

    monkeypatch.setattr(_labdb, 'connect', lambda: world.db)
    lines = _labdb.send_lines(pending=world.pending)
    assert [x.split('\t')[1] for x in lines] == ['recorded', 'recorded']
    keys = [e['work_key'] for e in world.db.events if e['pipeline_name'] == 'phy']
    assert keys == [f'phy:{h["session_id"]}:{h["saved_at"]}' for h in (first, second)]
    # The first save's group file was captured with bytes that are gone from the folder:
    # it is recorded with those bytes, and the second save's bytes replaced it.
    groups = [a for a in world.db.artifacts if a['relative_path'].endswith('cluster_group.tsv')]
    assert [a['present'] for a in groups] == [True, False, False]
    assert world.pending.entries() == []
    assert _labdb.send_lines(pending=world.pending) == [
        'No save of this computer waits for the lab database.'
    ]


def test_a_refused_save_stays_with_its_reason_and_is_not_sent_again(world):
    def refuse(record):
        raise RefusedError('the project is locked, nothing in it can be changed: lock 7')

    world.db.refuse = refuse
    context = _context(world)
    session = _new_session()
    _saved(context, _save_in_phy(world.folder, session), session)
    [entry] = world.pending.entries()
    assert entry['state'] == 'failed' and 'the project is locked' in entry['reason']
    assert entry['record'] is not None and entry['digest'] == capture.record_digest(
        entry['record']
    )
    assert 'refused: the project is locked' in context.results[0]['message']
    kept = world.pending.path(entry['event_id']).read_bytes()

    world.db.refuse = None
    world.db.calls.clear()
    lines = _labdb.send_lines(pending=world.pending)
    assert world.db.calls == [] and 'were refused before and are left as they are' in lines[0]
    assert world.pending.path(entry['event_id']).read_bytes() == kept
    assert '1 save(s) were refused by the lab database' in world.pending.summary()

    # A person asks for it again: the record goes as it was built, with its digest.
    results = _labdb.send_pending(connect=lambda: world.db, pending=world.pending,
                                  retry_failed=True)  # fmt: skip
    assert [r['state'] for r in results] == ['recorded']
    assert world.db.events[-1]['digest'] == entry['digest'] and world.pending.entries() == []


def test_an_earlier_save_is_not_recorded_over_later_work(world):
    def no_database():
        raise ConnectionError('timeout expired')

    context = _context(world, connect=no_database)
    session = _new_session()
    _saved(context, _save_in_phy(world.folder, session), session)
    # Meanwhile another record of later work on the group file has reached the database.
    later = datetime.now(UTC) + timedelta(hours=1)
    world.db.add_event('later', 'ses1', 'phy', later, later)
    for a in world.db.artifacts:
        if a['relative_path'].endswith('cluster_group.tsv'):
            a['present'] = False
    world.db.add_file('a-later', 'later', f'{FOLDER}/cluster_group.tsv', 'e' * 64)
    [result] = _labdb.send_pending(connect=lambda: world.db, pending=world.pending)
    assert result['state'] == 'failed'
    assert 'later work on cluster_group.tsv is in the database already' in result['message']
    assert 'record_event' not in world.db.calls
    assert world.pending.entries()[0]['record'] is None


def test_another_programs_record_of_the_save_is_joined(world):
    def no_database():
        raise ConnectionError('timeout expired')

    context = _context(world, connect=no_database)
    session = _new_session()
    history = _save_in_phy(world.folder, session)
    _saved(context, history, session)
    # The other program found the save first and recorded it under an id of its own,
    # naming the group file only.
    key = f'phy:{history["session_id"]}:{history["saved_at"]}'
    saved_at = capture.parse_time(history['saved_at'])
    world.db.add_event('theirs', 'ses1', 'phy', saved_at, saved_at, work_key=key, digest='x')
    old = next(a for a in world.db.artifacts
               if a['present'] and a['relative_path'].endswith('cluster_group.tsv'))  # fmt: skip
    old['present'] = False
    world.db.add_file('a-theirs', 'theirs', f'{FOLDER}/cluster_group.tsv',
                      _sha(world.folder / 'cluster_group.tsv'))  # fmt: skip

    [result] = _labdb.send_pending(connect=lambda: world.db, pending=world.pending)
    assert result['state'] == 'recorded' and result['recorded_as'] == 'theirs'
    assert 'recorded already by another record of this save as event theirs' in result['message']
    assert '2 file(s) that record did not name were added to it' in result['message']
    mine = [e for e in world.db.events if e['pipeline_name'] == 'phy']
    assert [e['event_id'] for e in mine] == ['theirs'], 'no second event for one save'
    added = {a['relative_path'][len(FOLDER) + 1 :] for a in world.db.artifacts
             if a['produced_by_event_id'] == 'theirs'}  # fmt: skip
    assert added == {'cluster_group.tsv', 'cluster_info.tsv', 'phy_curation_history.jsonl'}
    assert world.pending.entries() == []


def test_a_tag_the_database_refuses_does_not_undo_the_record(world, caplog):
    world.db.refuse_tag = True
    context = _context(world)
    session = _new_session()
    _saved(context, _save_in_phy(world.folder, session), session)
    assert context.results[0]['state'] == 'recorded'
    assert (
        'the tag stage:curated was not set: tag stage:curated is retired'
        in (context.results[0]['message'])
    )
    assert 'was not set' in caplog.text and world.pending.entries() == []
    # And a sort whose params.py the database does not have is said, not guessed.
    for a in world.db.artifacts:
        if a['relative_path'].endswith('params.py'):
            a['present'] = False
    world.db.refuse_tag = False
    _saved(context, _save_in_phy(world.folder, session, {0: 'mua'}), session)
    assert 'the database has no params.py of this sort to tag' in context.results[-1]['message']


def test_a_save_with_nothing_new_makes_no_record(world):
    context = _context(world)
    session = _new_session()
    _saved(context, None, session)  # nothing was written: no file touched
    assert world.db.calls == [] and context.results == [] and world.pending.entries() == []
    # Every touched file is in the database already (another record brought them): no event.
    _save_in_phy(world.folder, session)
    for name in ('cluster_group.tsv', 'cluster_info.tsv', 'phy_curation_history.jsonl'):
        for a in world.db.artifacts:
            if a['relative_path'] == f'{FOLDER}/{name}':
                a['present'] = False
        world.db.add_file('b-' + name, 'sort1', f'{FOLDER}/{name}', _sha(world.folder / name))
    _saved(context, None, session)
    assert [r['state'] for r in context.results] == ['nothing']
    assert 'record_event' not in world.db.calls and world.pending.entries() == []


def test_an_error_while_recording_never_reaches_the_save(world, monkeypatch, caplog):
    context = _context(world)
    monkeypatch.setattr(_labdb, 'touched_files', lambda *a, **k: 1 / 0)
    _saved(context, None, _new_session())
    assert 'a save could not be recorded' in caplog.text
    # The files kept changing while they were read: said, and not recorded.
    monkeypatch.setattr(_labdb, 'touched_files', lambda *a, **k: ['params.py'])

    def changing(*args):
        raise NotKnownError('params.py changed while it was read')

    monkeypatch.setattr(_labdb, 'capture_files', changing)
    monkeypatch.setattr(_labdb.time, 'sleep', lambda s: None)
    _saved(context, None, _new_session())
    assert 'its files kept changing' in caplog.text and world.db.calls == []


# ------------------------------------------------------------------------------
# Nothing changes for anyone who does not use the browser
# ------------------------------------------------------------------------------


def test_importing_phy_does_not_import_the_client():
    code = (
        'import sys, phy, phy.apps, phy.apps.base, phy.apps.template.gui;'
        "bad = [m for m in sys.modules if m.split('.')[0] in ('caraslabdb', 'psycopg', 'qtpy')"
        " or m in ('phy.apps._labdb', 'phy.apps._labdb_capture')];"
        'print(bad)'
    )
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    # qtconsole brings qtpy with it; the client and the door are what must not be there.
    listed = [m for m in eval(out.stdout.strip().splitlines()[-1]) if not m.startswith('qtpy')]
    assert listed == []


def test_a_controller_opened_the_ordinary_way_does_nothing_new(tempdir, tmp_path, monkeypatch):
    from phy.apps.template.tests.test_gui import _make_dataset, _template_controller

    home = tmp_path / 'home'
    home.mkdir()
    # Before the home directory changes: the downloaded test files are kept there.
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    monkeypatch.setattr(Path, 'home', lambda: home)
    threads = {t.name for t in threading.enumerate()}
    controller = _template_controller(tempdir, dataset.parent)
    try:
        assert controller._labdb is None
        before = {p.name for p in dataset.parent.iterdir()}
        controller.supervisor.save()
        written = {p.name for p in dataset.parent.iterdir()} - before
    finally:
        controller.close()
    # Only what a save in phy has always written: its label files and its history line.
    assert written and all(
        n == 'phy_curation_history.jsonl' or (n.startswith('cluster_') and n.endswith('.tsv'))
        for n in written
    ), written
    assert 'phy-labdb-save' not in {t.name for t in threading.enumerate()} - threads
    assert not (home / '.phy' / 'labdb').exists()


def test_a_controller_opened_from_the_browser_records_its_save(tempdir, world):
    from phy.apps.template.tests.test_gui import _make_dataset, _template_controller

    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    folder = dataset.parent
    db = world.db
    db.artifacts.clear()
    for name in sorted(p.name for p in folder.iterdir() if p.is_file()):
        db.add_file('a-' + name, 'sort1', f'{FOLDER}/{name}', _sha(folder / name))
    context = _labdb.Context(world.row, folder, connect=lambda: db, pending=world.pending)
    controller = _template_controller(tempdir, folder, labdb=context)
    try:
        assert controller._labdb is context
        controller.supervisor.save()
        assert context.wait(30)
        history = [
            json.loads(line)
            for line in (folder / 'phy_curation_history.jsonl').read_text().splitlines()
        ]
    finally:
        controller.close()
    [result] = context.results
    assert result['state'] == 'recorded', result
    event = db.events[-1]
    assert event['work_key'] == f'phy:{history[-1]["session_id"]}:{history[-1]["saved_at"]}'
    assert history[-1]['session_id'] == controller._curation_session['session_id']
    made = {a['relative_path'][len(FOLDER) + 1 :] for a in db.artifacts
            if a['produced_by_event_id'] == event['event_id']}  # fmt: skip
    assert {'phy_curation_history.jsonl', 'cluster_info.tsv', 'cluster_group.tsv'} <= made
    assert not [n for n in made if n.endswith('.log')] and world.pending.entries() == []


def test_a_context_that_fails_does_not_fail_the_save(tempdir, caplog):
    from phy.apps.template.tests.test_gui import _make_dataset, _template_controller

    class Broken:
        def saved(self, history, session):
            raise RuntimeError('no')

    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controller = _template_controller(tempdir, dataset.parent, labdb=Broken())
    try:
        controller.supervisor.save()
    finally:
        controller.close()
    assert (dataset.parent / 'phy_curation_history.jsonl').exists()
    assert 'Lab database: the save could not be queued' in caplog.text


# ------------------------------------------------------------------------------
# The commands
# ------------------------------------------------------------------------------


@mark.parametrize('command', ['db-browse', 'db-roots', 'db-send'])
def test_the_commands_say_why_when_the_extra_is_not_installed(command, monkeypatch):
    real_import = __import__

    def no_client(name, *args, **kwargs):
        if name.split('.')[0] == 'caraslabdb':
            raise ModuleNotFoundError("No module named 'caraslabdb'")
        return real_import(name, *args, **kwargs)

    for name in [m for m in sys.modules if m.split('.')[0] == 'caraslabdb']:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr('builtins.__import__', no_client)
    assert _labdb.available()[0] is False
    result = CliRunner().invoke(phycli, [command])
    assert result.exit_code == 1
    assert 'optional extra "labdb"' in result.output and 'uv sync --extra labdb' in result.output
    assert len(result.output.strip().splitlines()) == 1


def test_the_roots_command_lists_and_sets(tmp_path, monkeypatch):
    importorskip('caraslabdb')
    monkeypatch.setenv('CARASLABDB_CLIENT_DIR', str(tmp_path / 'client'))
    run = CliRunner().invoke
    result = run(phycli, ['db-roots'])
    assert result.exit_code == 0 and 'No storage root is mapped' in result.output
    nas = tmp_path / 'nas'
    nas.mkdir()
    result = run(phycli, ['db-roots', 'nas-main', str(nas)])
    assert result.exit_code == 0, result.output
    assert f'nas-main is {nas}' in result.output and 'Note:' in result.output  # no marker there
    (nas / '.caraslabdb-root.json').write_text(json.dumps({'name': 'nas-main'}))
    result = run(phycli, ['db-roots'])
    assert result.output.strip().split('\t') == ['nas-main', str(nas), 'ok']
    # A folder that is another root's is refused with the reason, and one argument is not two.
    other = tmp_path / 'other'
    other.mkdir()
    (other / '.caraslabdb-root.json').write_text(json.dumps({'name': 'ws-rig2-d'}))
    result = run(phycli, ['db-roots', 'nas-main', str(other)])
    assert result.exit_code == 1 and 'ws-rig2-d' in result.output
    assert run(phycli, ['db-roots', 'nas-main']).exit_code == 2
    assert _labdb.load_roots().path_of('nas-main') == str(nas)


def test_the_send_command_prints_one_line_per_save(world, monkeypatch):
    importorskip('caraslabdb')
    monkeypatch.setattr(_labdb, 'Pending', lambda: world.pending)
    monkeypatch.setattr(_labdb, 'connect', lambda: world.db)
    result = CliRunner().invoke(phycli, ['db-send'])
    assert result.exit_code == 0
    assert result.output.strip() == 'No save of this computer waits for the lab database.'

    def refuse(record):
        raise RefusedError('the project is locked, nothing in it can be changed: lock 7')

    world.db.refuse = refuse
    context = _context(world)
    session = _new_session()
    _saved(context, _save_in_phy(world.folder, session), session)
    result = CliRunner().invoke(phycli, ['db-send'])
    assert result.exit_code == 0 and 'were refused before' in result.output
    world.db.refuse = None
    result = CliRunner().invoke(phycli, ['db-send', '--retry-failed'])
    assert result.exit_code == 0 and '\trecorded\trecorded as event' in result.output


# ------------------------------------------------------------------------------
# Against a real database
# ------------------------------------------------------------------------------


@mark.skipif(not os.environ.get('CARASLABDB_TEST_DB'), reason='CARASLABDB_TEST_DB not set')
def test_a_save_in_the_real_database(tmp_path):
    caraslabdb = importorskip('caraslabdb')
    name = os.environ['CARASLABDB_TEST_DB']
    unique = uuid.uuid4().hex[:10]
    db = caraslabdb.CarasLabDB(dbname=name)
    person = db.add_person(full_name='Tester ' + unique, email=unique + '@lab.test')
    db.set_person(person_id=person)
    root_name = 'root-' + unique
    root = db.add_storage_root(name=root_name)
    project = db.add_project(name='project-' + unique)
    subject = 'SUBJ-' + unique
    db.add_subject(subject_id=subject, project_id=project, species_code='meriones_unguiculatus')
    session = db.add_session(subject_id=subject, label='s1', storage_root_id=root,
                             relative_path=f'{subject}/s1')  # fmt: skip
    relative = f'{subject}/s1/kilosort4'
    folder = _sort_folder(tmp_path / 'nas' / subject / 's1' / 'kilosort4')
    (folder / 'spike_times.npy').write_bytes(unique.encode() * 8)  # bytes no other test has
    (folder / 'spike_clusters.npy').write_bytes(unique.encode() * 9)
    (folder / 'params.py').write_text(f'# {unique}\n')
    _tsv(folder / 'cluster_KSLabel.tsv', 'KSLabel', {0: 'good', 1: 'mua', 2: unique})
    _tsv(folder / 'cluster_group.tsv', 'KSLabel', {0: 'good', 1: 'mua', 3: unique})

    # The sort, recorded as the pipeline records one.
    sorted_at = datetime.now(UTC) - timedelta(hours=2)
    sort = db.record_event(
        'analysis', event_id=str(uuid.uuid4()), digest=capture.record_digest({'sort': unique}),
        occurred_at=sorted_at, session_id=session,
        detail={'pipeline_name': 'kilosort4', 'finished_at': sorted_at, 'status': 'succeeded'},
        outputs=[{'storage_root_id': root, 'relative_path': f'{relative}/{p.name}',
                  'checksum': _sha(p), 'size_bytes': p.stat().st_size,
                  **({'role': capture.role_of(p.name)} if capture.role_of(p.name) else {})}
                 for p in sorted(folder.iterdir())],
    )  # fmt: skip
    row = next(r for r in _labdb.read_sorts(db) if r['folder'] == relative)
    assert (row['subject_id'], row['session'], row['sorter'], row['status'], row['saves']) == (
        subject, 's1', 'kilosort4', 'Sorted', 0)  # fmt: skip
    assert row['root'] == root_name and row['sort_event_id'] == sort['event_id']

    def connect():
        return caraslabdb.CarasLabDB(dbname=name, person_id=person, connect_timeout=10)

    # A save in phy, through the door.
    pending = Pending(tmp_path / 'pending')
    context = _labdb.Context(row, folder, connect=connect, pending=pending)
    curation = {**_new_session(), 'dataset_path': str(folder)}
    history = _save_in_phy(folder, curation, {0: 'good', 1: 'noise', 2: 'unsorted'})
    _saved(context, history, curation, timeout=60)
    [result] = context.results
    assert result['state'] == 'recorded', result
    assert pending.entries() == []

    key = f'phy:{history["session_id"]}:{history["saved_at"]}'
    event = db.get_events_with_detail('analysis', event_id=result['recorded_as'])[0]
    assert event['pipeline_name'] == 'phy' and event['status'] == 'succeeded'
    assert event['attributes']['work_key'] == key
    assert event['attributes']['sort_event_id'] == sort['event_id']
    assert event['finished_at'] == capture.parse_time(history['saved_at'])
    assert str(event['session_id']) == session and str(event['recorded_by']) == person
    present = {a['relative_path'][len(relative) + 1 :]: a
               for a in db.get_artifacts(storage_root_id=root, path_prefix=relative + '/',
                                         present_only=True)}  # fmt: skip
    mine = {n for n, a in present.items() if str(a['produced_by_event_id']) == event['event_id']}
    assert mine == {'cluster_group.tsv', 'cluster_info.tsv', 'phy_curation_history.jsonl'}
    assert present['cluster_group.tsv']['checksum'] == _sha(folder / 'cluster_group.tsv')
    old = [a for a in db.get_artifacts(storage_root_id=root,
                                       relative_path=f'{relative}/cluster_group.tsv')
           if str(a['produced_by_event_id']) == sort['event_id']]  # fmt: skip
    disposition = db.get_artifact_dispositions(artifact_id=old[0]['artifact_id'],
                                               latest_per_file=True)[0]  # fmt: skip
    assert disposition['disposition'] == 'replaced'
    assert str(disposition['successor_artifact_id']) == str(
        present['cluster_group.tsv']['artifact_id']
    )
    tags = db.get_entity_tags('artifact', str(present['params.py']['artifact_id']))
    assert 'stage:curated' in [t['tag'] for t in tags]
    inputs = {str(i['artifact_id']) for i in db.get_event_inputs(event_id=event['event_id'])}
    assert len(inputs) == 5 and str(old[0]['artifact_id']) in inputs

    row = next(r for r in _labdb.read_sorts(db) if r['folder'] == relative)
    assert (row['status'], row['saves'], row['curated_by']) == ('Curated', 1, 'Tester ' + unique)
    assert row['curated_at'] == capture.parse_time(history['saved_at'])
    counts = _labdb.label_counts(folder)
    assert (counts['source'], counts['good'], counts['noise'], counts['unsorted']) == (
        'phy',
        1,
        1,
        1,
    )

    # The other program finds the save afterwards and sends its own record of it.
    theirs = db.record_event(
        'analysis', event_id=str(uuid.uuid4()), digest=capture.record_digest({'their': unique}),
        occurred_at=capture.parse_time(history['saved_at']), session_id=session,
        detail={'pipeline_name': 'phy', 'status': 'succeeded'}, work_key=key,
        outputs=[{'storage_root_id': root, 'relative_path': f'{relative}/cluster_group.tsv',
                  'checksum': _sha(folder / 'cluster_group.tsv')}],
    )  # fmt: skip
    assert (theirs['outcome'], theirs['event_id']) == ('same_work', event['event_id'])

    # A second save of the same session is a second event, replacing the first one's files.
    history2 = _save_in_phy(folder, curation, {0: 'mua'})
    _saved(context, history2, curation, timeout=60)
    assert [r['state'] for r in context.results] == ['recorded', 'recorded']
    row = next(r for r in _labdb.read_sorts(db) if r['folder'] == relative)
    assert row['saves'] == 2 and row['curated_at'] == capture.parse_time(history2['saved_at'])
    db.disconnect()
