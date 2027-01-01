"""Regression tests of the lab database capture and the proposition files."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import builtins
import contextlib
import json
import os
import threading
from pathlib import Path

from pytest import fixture, raises

from phy._provenance import _new_session

from .. import _labdb, _proposition_io
from .. import _labdb_capture as capture
from .test_labdb import FOLDER, FakeClient, _context, _save_in_phy, _saved, _sha, _t
from .test_labdb import world as _world

world = _world  # the fixture: a sort folder and the database that knows it

JOURNAL = 'phy_curation_journal.jsonl'


def _made(db, event):
    return {
        a['relative_path'][len(FOLDER) + 1 :]: a['checksum']
        for a in db.artifacts
        if a['produced_by_event_id'] == event['event_id']
    }


@fixture
def no_delays(monkeypatch):
    monkeypatch.setattr(_labdb, 'READ_RETRY_DELAYS_S', (0, 0), raising=False)


def _unreadable(monkeypatch, name):
    """Make the file NAME unreadable, as a lock of another program does; returns the lock."""
    locked = threading.Event()
    locked.set()
    real = builtins.open

    def opened(path, *args, **kwargs):
        if locked.is_set() and Path(str(path)).name == name:
            raise PermissionError(13, 'Permission denied', str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(capture, 'open', opened, raising=False)
    return locked


# ------------------------------------------------------------------------------
# A save while the files of the one before are being read
# ------------------------------------------------------------------------------


def _slow_reads(monkeypatch, target):
    """Hold TARGET open while it is read, as a slow share does; returns (reading, go_on)."""
    reading, go_on = threading.Event(), threading.Event()
    real = builtins.open

    class Slow:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.f.close()

        def read(self, n):
            reading.set()
            go_on.wait(1)  # the file stays open, as during a slow read from a share
            return self.f.read(n)

    def opened(path, *args, **kwargs):
        f = real(path, *args, **kwargs)
        return Slow(f) if Path(str(path)) == target else f

    monkeypatch.setattr(capture, 'open', opened, raising=False)
    return reading, go_on


def test_a_save_can_replace_a_file_that_is_being_read(world, monkeypatch):
    target = world.folder / 'spike_clusters.npy'
    reading, go_on = _slow_reads(monkeypatch, target)
    context = _context(world)
    session = _new_session()
    history = _save_in_phy(world.folder, session)
    target.write_bytes(target.read_bytes() + b'\0')
    context.saved(history, session)
    assert reading.wait(10)

    new = world.folder / 'new.tmp'
    new.write_bytes(b'the next save')
    writing = getattr(context, 'writing', contextlib.nullcontext)
    with writing():
        os.replace(new, target)  # PermissionError on Windows while the file is open
    go_on.set()
    # The files are the second save's from here on: they are recorded under its name only,
    # although it says that it succeeded only after its other steps.
    assert not context.wait(0.5)
    history = _save_in_phy(world.folder, session, {0: 'mua'})
    _saved(context, history, session)
    assert [r['state'] for r in context.results] == ['recorded']
    assert world.db.events[-1]['work_key'] == capture.work_key(history)
    assert _made(world.db, world.db.events[-1])['spike_clusters.npy'] == _sha(target)


def test_a_save_that_fails_does_not_lose_the_one_before(world, monkeypatch):
    target = world.folder / 'spike_clusters.npy'
    reading, go_on = _slow_reads(monkeypatch, target)
    context = _context(world)
    session = _new_session()
    history = _save_in_phy(world.folder, session)
    target.write_bytes(target.read_bytes() + b'\0')
    context.saved(history, session)
    assert reading.wait(10)
    with raises(OSError), context.writing():
        raise OSError('the disk is full')
    go_on.set()
    assert context.wait(20)
    assert [r['state'] for r in context.results] == ['recorded']
    assert world.db.events[-1]['work_key'] == capture.work_key(history)


def test_reading_an_unread_save_gives_way_to_a_save(world, monkeypatch, no_delays):
    locked = _unreadable(monkeypatch, 'cluster_group.tsv')
    context = _context(world)
    session = _new_session()
    keep = context._keep_unread
    target = world.folder / 'cluster_group.tsv'
    slow = []

    def kept(*args):
        entry = keep(*args)
        locked.clear()  # the other program lets go: the file is read as the save is sent
        slow.append(_slow_reads(monkeypatch, target))
        ready.set()
        return entry

    ready = threading.Event()
    monkeypatch.setattr(context, '_keep_unread', kept)
    context.saved(_save_in_phy(world.folder, session), session)
    assert ready.wait(10)
    [(reading, go_on)] = slow
    assert reading.wait(10)
    new = world.folder / 'new.tmp'
    new.write_bytes(target.read_bytes() + b'6\tgood\n')
    with context.writing():
        os.replace(new, target)
    go_on.set()
    history = _save_in_phy(world.folder, session, {0: 'mua'})
    _saved(context, history, session)
    assert context.results[-1]['state'] == 'recorded'
    assert [e['work_key'] for e in world.db.events[1:]] == [capture.work_key(history)]
    assert world.pending.entries() == []


def test_the_controller_says_when_a_save_writes(tmp_path):
    from ..base import BaseController

    steps = []

    class Context:
        @contextlib.contextmanager
        def writing(self):
            steps.append('begin')
            yield
            steps.append('end')

    class Model:
        def save_spike_clusters(self, spike_clusters):
            steps.append('write')

    class Controller:
        _labdb = Context()
        model = Model()
        dir_path = cache_dir = tmp_path
        _sorter_metrics = ()
        supervisor = type('S', (), {'clustering': type('C', (), {'cluster_ids': []})})

        def _save_cluster_info(self):
            steps.append('info')

    BaseController.on_save_clustering(Controller(), None, [], {})
    assert steps == ['begin', 'write', 'info', 'end']
    assert BaseController.on_save_clustering.__name__ == 'on_save_clustering'


# ------------------------------------------------------------------------------
# The journal, which grows while a person works
# ------------------------------------------------------------------------------


def test_a_save_is_recorded_while_the_journal_grows(world, monkeypatch):
    context = _context(world)
    journal = world.folder / JOURNAL
    journal.write_text('{"event": "select"}\n')
    saved_bytes = journal.stat().st_size
    real = capture.sha256_file

    def growing(path, **kwargs):
        if Path(path).name == JOURNAL:
            with open(journal, 'a') as f:
                f.write('{"event": "select"}\n')
        return real(path, **kwargs)

    session = _new_session()
    history = _save_in_phy(world.folder, session)
    first_line = _sha(journal)
    monkeypatch.setattr(capture, 'sha256_file', growing)
    monkeypatch.setattr(_labdb.time, 'sleep', lambda s: None)
    _saved(context, history, session)
    assert [r['state'] for r in context.results] == ['recorded']
    assert journal.stat().st_size > saved_bytes
    assert _made(world.db, world.db.events[-1])[JOURNAL] == first_line


# ------------------------------------------------------------------------------
# Saved files that cannot be read
# ------------------------------------------------------------------------------


def test_a_save_whose_file_cannot_be_read_is_kept_and_sent_later(world, monkeypatch, no_delays):
    locked = _unreadable(monkeypatch, 'cluster_group.tsv')
    context = _context(world)
    session = _new_session()
    history = _save_in_phy(world.folder, session)
    sha = _sha_unlocked(locked, world.folder / 'cluster_group.tsv')
    (world.folder / JOURNAL).write_text('{}\n')
    _saved(context, history, session)
    [entry] = world.pending.entries()
    assert entry['state'] == 'waiting' and 'could not be read' in context.results[0]['message']
    assert 'record_event' not in world.db.calls

    locked.clear()
    with open(world.folder / JOURNAL, 'a') as f:
        f.write('{}\n')
    [result] = _labdb.send_pending(connect=lambda: world.db, pending=world.pending)
    assert result['state'] == 'recorded'
    assert _made(world.db, world.db.events[-1])['cluster_group.tsv'] == sha
    assert world.pending.entries() == []


def _sha_unlocked(locked, path):
    locked.clear()
    try:
        return _sha(path)
    finally:
        locked.set()


def test_an_unread_save_is_not_recorded_with_later_bytes(world, monkeypatch, no_delays):
    locked = _unreadable(monkeypatch, 'cluster_group.tsv')
    context = _context(world)
    session = _new_session()
    _saved(context, _save_in_phy(world.folder, session), session)
    locked.clear()
    (world.folder / 'cluster_group.tsv').write_text('cluster_id\tgroup\n0\tnoise\n')
    [result] = _labdb.send_pending(connect=lambda: world.db, pending=world.pending)
    assert result['state'] == 'failed'
    assert 'cluster_group.tsv has changed since' in result['message']
    assert 'record_event' not in world.db.calls


def test_a_later_save_takes_the_place_of_an_unread_one(world, monkeypatch, no_delays):
    locked = _unreadable(monkeypatch, 'cluster_group.tsv')
    context = _context(world)
    session = _new_session()
    _saved(context, _save_in_phy(world.folder, session), session)
    assert len(world.pending.entries()) == 1
    # A second one that cannot be read either: it names the files of the first.
    _saved(context, _save_in_phy(world.folder, session, {0: 'noise'}), session)
    assert len(world.pending.entries()) == 1
    locked.clear()
    _saved(context, _save_in_phy(world.folder, session, {0: 'mua'}), session)
    assert context.results[-1]['state'] == 'recorded'
    assert world.pending.entries() == []


# ------------------------------------------------------------------------------
# A sort folder sorted again
# ------------------------------------------------------------------------------


def _one_sort(attributes):
    db = FakeClient()
    db.add_session('ses1', 'SUBJ-ID-0123', 's1')
    db.add_event('sortB', 'ses1', 'kilosort4', _t(13), _t(13, 30))
    db.add_file('f1', 'sortB', 'SUBJ-ID-0123/s1/kilosort4/spike_times.npy', '1' * 64, 'spikes')
    db.add_event('phy1', 'ses1', 'phy', _t(11), _t(11, 30), attributes=attributes)
    [row] = _labdb.read_sorts(db)
    return row['status'], row['saves'], row['curated_at']


def test_a_curation_of_a_replaced_sort_is_not_the_new_sorts():
    assert _one_sort({'sort_event_id': 'sortA'}) == ('Sorted', 0, None)
    assert _one_sort({}) == ('Sorted', 0, None)
    assert _one_sort({'sort_event_id': 'sortB'}) == ('Curated', 1, _t(11, 30))


def test_a_curation_of_a_sort_that_is_gone_is_no_other_sorts():
    db = FakeClient()
    db.add_session('ses1', 'SUBJ-ID-0123', 's1')
    for sort, hour in (('sortA', 9), ('sortB', 10)):
        db.add_event(sort, 'ses1', 'kilosort4', _t(hour))
        db.add_file(sort, sort, f'SUBJ-ID-0123/s1/{sort}/spike_times.npy', '1' * 64, 'spikes')
    db.add_event('phy1', 'ses1', 'phy', _t(11), attributes={'sort_event_id': 'gone'})
    assert [r['status'] for r in _labdb.read_sorts(db)] == ['Sorted', 'Sorted']


# ------------------------------------------------------------------------------
# curation.json
# ------------------------------------------------------------------------------


def test_the_digest_is_of_the_bytes_that_were_parsed(tmp_path, monkeypatch):
    path = tmp_path / 'curation.json'
    old, new = {'version': 'old'}, {'version': 'new'}
    path.write_text(json.dumps(old), encoding='utf8')
    real = Path.open
    opens = []

    def replaced_after_first_read(self, *args, **kwargs):
        if self == path:
            if opens:
                with real(self, 'w', encoding='utf8') as f:
                    json.dump(new, f)
            opens.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', replaced_after_first_read)
    documents = _proposition_io.load_proposition_documents(tmp_path)
    monkeypatch.setattr(Path, 'open', real)
    path.write_text(json.dumps(new), encoding='utf8')
    parsed_is_new = documents.curation == new
    assert parsed_is_new == (documents.curation_sha256 == _proposition_io.file_sha256(path))
