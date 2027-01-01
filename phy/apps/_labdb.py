"""phy's door to the lab database (the optional extra `labdb`).

This is the one module of phy that uses the lab database's client (the Python
package `caraslabdb`), and it imports it only inside its functions: phy imports
and runs without it, and nothing here happens unless one of the `phy db-...`
commands is used. It holds no SQL and no table names; it reads and writes
through the client's own methods.

What it does:

- `read_sorts(db)`: the sorted recordings the database knows, one row per sort
  folder, for the browser (`browser_spec`);
- `Context`: given to a controller that was opened from the browser, it records
  each save as the database's own kind of record, off the GUI's thread, after the
  save has succeeded. A save never waits for the database and never fails
  because of it: a record that could not be sent waits in `~/.phy/labdb/pending`
  (`send_pending`);
- `browse`, `roots_lines`, `set_root` and `send_lines`, behind the commands
  `phy db-browse`, `phy db-roots` and `phy db-send`.

See `docs/database.md`.
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import contextlib
import logging
import os
import posixpath
import queue
import threading
import time
from pathlib import Path

from ._labdb_capture import (
    APPEND_ONLY,
    NotKnownError,
    Pending,
    SaveBeganError,
    build_record,
    capture_files,
    label_counts,
    list_folder,
    new_capture,
    parse_time,
    touched_files,
)

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

EXTRA_HINT = (
    'The lab database commands need phy\'s optional extra "labdb": '
    'install it with `uv sync --extra labdb` in a source checkout.'
)
CONNECT_TIMEOUT_S = 10
STATEMENT_TIMEOUT_S = 60
PIPELINE_NAME = 'phy'
CURATED_TAG = 'stage:curated'
SORT_FILE = 'spike_times.npy'  # every sort has it, and phy never rewrites it
WAIT_AFTER_CLOSE_S = 120
READ_RETRY_DELAYS_S = (0.5, 2.0, 5.0)  # a saved file that cannot be read is tried again
WAIT_FOR_READ_S = 10  # the longest a save waits for a file being read to be closed
WAIT_FOR_SAVED_S = 60  # the longest a save that wrote its files takes to say it succeeded


# -----------------------------------------------------------------------------
# The client
# -----------------------------------------------------------------------------


def available():
    """(ok, why): whether the lab database's client and its browser can be used here."""
    try:
        import caraslabdb  # noqa: F401
        import caraslabdb.gui  # noqa: F401
        import caraslabdb.roots  # noqa: F401
        import qtpy  # noqa: F401
    except Exception as e:  # an ImportError, or a Qt binding qtpy cannot use
        return False, f'{EXTRA_HINT} ({type(e).__name__}: {e})'
    return True, ''


def connect():
    """A connection to the lab database, as the person's own login.

    Host, database and login come from the standard `PG*` environment variables and the
    password file, as for any script; nothing about them is kept by phy.
    """
    from caraslabdb import CarasLabDB

    return CarasLabDB(connect_timeout=CONNECT_TIMEOUT_S, statement_timeout=STATEMENT_TIMEOUT_S)


def _reason(e):
    """An error as one line a person can read."""
    text = ' '.join(str(e).split()) or type(e).__name__
    return text[:500]


def _is_outage(e):
    """Whether E means the database could not be reached or answered (try again later).

    Anything else the client raises is the database's refusal of what was sent.
    """
    if isinstance(e, (ConnectionError, TimeoutError)):
        return True
    try:
        import psycopg

        return isinstance(e, psycopg.OperationalError)
    except ImportError:  # pragma: no cover
        return False


# -----------------------------------------------------------------------------
# The rows of the browser
# -----------------------------------------------------------------------------


def _when(event):
    """When an analysis ended: its `finished_at`, else when it occurred."""
    return event.get('finished_at') or event.get('occurred_at')


def read_sorts(db):
    """The sorted recordings the database has, one row (a dict) per sort folder.

    Five statements, whatever the number of rows: the storage roots, the sessions, the
    people, the analysis events with their detail, and the present files with the role
    `spikes`.

    - **A sort folder** is the folder of a present file named `spike_times.npy`; the
      event that produced that file is the sort, and its `pipeline_name` the sorter.
    - **A curation** is an analysis event whose `pipeline_name` is exactly `phy`, in the
      sort's session. A curation belongs to the sort its `attributes.sort_event_id`
      names, and to none when it names a sort that is not there (one that was sorted
      again, or whose folder is gone). A curation that names no sort belongs to the
      latest sort that occurred no later than the curation (to none when every sort of
      the session occurred later).
    - **Status** is `Curated` when the sort has a curation, else `Sorted`; `curated_at`
      and `curated_by` are the latest curation's end and the person who recorded it.

    Nothing here reads a file: the unit counts are read from the folder, row by row, by
    the browser's lazy columns.
    """
    roots = {r['root_id']: r['name'] for r in db.get_storage_roots()}
    sessions = {str(s['session_id']): s for s in db.get_sessions()}
    persons = {str(p['person_id']): p.get('full_name') or '' for p in db.get_persons()}
    analyses = list(db.get_events_with_detail('analysis'))
    events = {str(e['event_id']): e for e in analyses}

    rows = {}
    for a in db.get_artifacts(role='spikes', present_only=True):
        path = str(a['relative_path'])
        if posixpath.basename(path) != SORT_FILE:
            continue
        folder = posixpath.dirname(path)
        key = f'{a["storage_root_id"]}:{folder}'
        if key in rows:
            continue
        sort_event_id = str(a['produced_by_event_id'])
        sort = events.get(sort_event_id, {})
        session_id = str(a['session_id']) if a.get('session_id') else ''
        session = sessions.get(session_id, {})
        rows[key] = {
            'sort_key': key,
            'subject_id': a.get('subject_id') or session.get('subject_id') or '',
            'session_id': session_id,
            'session': session.get('label') or '',
            'recorded': session.get('started_at'),
            'sorter': sort.get('pipeline_name') or '',
            'sorted_at': _when(sort),
            'sort_occurred_at': sort.get('occurred_at'),
            'sort_event_id': sort_event_id,
            'status': 'Sorted',
            'curated_at': None,
            'curated_by': '',
            'saves': 0,
            'storage_root_id': a['storage_root_id'],
            'root': roots.get(a['storage_root_id'], ''),
            'folder': folder,
        }

    by_session = {}
    for row in rows.values():
        by_session.setdefault(row['session_id'], []).append(row)
    for event in analyses:
        if event.get('pipeline_name') != PIPELINE_NAME:
            continue
        candidates = by_session.get(str(event.get('session_id') or ''), [])
        row = _sort_of(event, candidates)
        if row is None:
            continue
        row['saves'] += 1
        row['status'] = 'Curated'
        ended = _when(event)
        if row['curated_at'] is None or (ended is not None and ended > row['curated_at']):
            row['curated_at'] = ended
            row['curated_by'] = persons.get(str(event.get('recorded_by') or ''), '')
    return sorted(rows.values(), key=lambda r: (r['subject_id'], r['session'], r['folder']))


def _sort_of(curation, sorts):
    """The row among SORTS (of one session) that CURATION belongs to, or None."""
    if not sorts:
        return None
    attributes = curation.get('attributes')
    named = attributes.get('sort_event_id') if isinstance(attributes, dict) else None
    if named:
        return next((r for r in sorts if r['sort_event_id'] == str(named)), None)
    when = curation.get('occurred_at')
    if len(sorts) == 1 and (when is None or sorts[0]['sort_occurred_at'] is None):
        return sorts[0]  # nothing says that the only sort came after it
    earlier = [
        r
        for r in sorts
        if r['sort_occurred_at'] is not None and when is not None and r['sort_occurred_at'] <= when
    ]
    return max(earlier, key=lambda r: r['sort_occurred_at']) if earlier else None


class SorterCount(int):
    """A number of clusters counted from the sorter's own labels, not from a curation."""


def _count_text(value):
    from caraslabdb.gui.model import cell_text

    if isinstance(value, SorterCount):
        return f'{int(value)} (sorter)'
    return cell_text(value)


class FolderFacts:
    """What the files of each row's folder on this computer say, read once per row.

    `get(row)` gives `(path, counts)` or raises `NotKnownError`; one read serves the five
    columns that show it. `forget()` drops what was read (the rows were read again).
    """

    def __init__(self, roots):
        self.roots = roots
        self._lock = threading.Lock()
        self._known = {}

    def forget(self):
        with self._lock:
            self._known = {}

    def folder(self, row):
        """Where ROW's sort folder is on this computer (a Path); `NotKnownError` otherwise."""
        path = self.roots.resolve(row['root'], row['folder']) if row.get('root') else None
        if path is None:
            name = row.get('root') or f'number {row.get("storage_root_id")}'
            raise NotKnownError(
                f'storage root {name} is not mapped on this computer '
                f'(phy db-roots {name} <its folder here>)'
            )
        if not path.is_dir():
            raise NotKnownError(f'{path} is not there')
        return path

    def get(self, row):
        key = row['sort_key']
        with self._lock:
            known = self._known.get(key)
        if known is None:
            try:
                path = self.folder(row)
                known = (path, label_counts(path))
            except NotKnownError as e:
                known = e
            except Exception as e:  # never into the window
                known = NotKnownError(_reason(e))
            with self._lock:
                self._known[key] = known
        if isinstance(known, NotKnownError):
            raise known
        return known


def browser_spec(facts, pending=None, title='Sorted recordings'):
    """The browser of sorted recordings, as phy wants it (a `caraslabdb.gui.BrowserSpec`).

    FACTS is a `FolderFacts`. The rows are `read_sorts`'; the saves of this computer that
    still wait (PENDING) are sent first, each time the rows are read.
    """
    from caraslabdb.gui import Action, BrowserSpec, Column, Problem, TagEditing

    def source(db):
        if pending is not None:
            try:
                send_pending(db=db, pending=pending)
            except Exception:  # the rows are still wanted
                logger.warning('Lab database: the waiting saves were not sent.', exc_info=True)
        facts.forget()
        return read_sorts(db)

    def count(kind):
        def read(row):
            try:
                counts = facts.get(row)[1]
            except NotKnownError as e:
                return Problem(str(e))
            n = counts[kind]
            return SorterCount(n) if counts['source'] == 'sorter' else n

        return read

    def labels_from(row):
        try:
            counts = facts.get(row)[1]
        except NotKnownError as e:
            return Problem(str(e))
        text = {
            'phy': 'phy',
            'sorter': f'sorter ({counts["field"]})',
            'none': 'none: no labels yet',
        }[counts['source']]
        if counts['other']:
            text += f'; {counts["other"]} with other labels'
        return text

    def folder_here(row):
        try:
            return str(facts.folder(row))
        except NotKnownError as e:
            return Problem(str(e))

    def lazy_count(key, label):
        return Column(key, label, lazy=count(key), text=_count_text, align='right')

    return BrowserSpec(
        app='phy',
        title=title,
        source=source,
        # What a person choosing a recording to curate asks first comes first: whether it
        # is curated, and how its units are labeled. A person may reorder them (Columns...).
        columns=[
            Column('subject_id', 'Subject'),
            Column('session', 'Session'),
            Column('status', 'Status'),
            lazy_count('good', 'Good'),
            lazy_count('mua', 'Multi'),
            lazy_count('unsorted', 'Unclassified'),
            lazy_count('noise', 'Noise'),
            Column('labels_from', 'Labels from', lazy=labels_from),
            Column('curated_at', 'Curated'),
            Column('curated_by', 'By'),
            Column('saves', 'Saves', align='right'),
            Column('sorter', 'Sorter'),
            Column('sorted_at', 'Sorted'),
            Column('recorded', 'Recorded'),
            Column('root', 'Storage root'),
            Column('folder', 'Folder', visible=False),
            Column('folder_here', 'Folder here', lazy=folder_here),
        ],
        actions=[Action('open', 'Open', default=True, enabled=lambda rows: len(rows) == 1)],
        tags=TagEditing('session', 'session_id'),
        help_topic='python_browser',
        row_key='sort_key',
    )


# -----------------------------------------------------------------------------
# Sending a save
# -----------------------------------------------------------------------------


class _RefusedError(Exception):
    """A save that must not be sent as it is, with the reason for a person."""


class _UnreadError(Exception):
    """The files of a save still cannot be read: it waits, and does not hold up others."""


def _read_unread(capture, reading=None, stop=None):
    """The files of a save that could not be read when it was made, read now.

    Only files that still have the size and time they had then are the save's files.
    READING is the lock to hold meanwhile and STOP says when to stop, for a save (see
    `Context.writing`).
    """
    folder, seen = Path(capture['unread']['folder']), capture['unread']['files']
    changed = 'its files could not be read when it was saved, and '
    if seen is None:
        raise _RefusedError(changed + 'which they were is not known; save the sort again')

    def check(now):
        for name, (size, mtime_ns) in seen.items():
            there = now.get(name)
            if there is not None and name in APPEND_ONLY and there[0] >= size:
                continue
            if there != (size, mtime_ns):
                raise _RefusedError(changed + f'{name} has changed since')

    try:
        with reading or contextlib.nullcontext():
            check(list_folder(folder))
            sizes = {name: size for name, (size, _) in seen.items()}
            files = capture_files(folder, list(seen), stop, sizes=sizes)
        # Another program may have saved while the first of them were read.
        check({f['name']: (f['size_bytes'], f['mtime_ns']) for f in files})
        return files
    except SaveBeganError as e:
        raise _UnreadError('another save began') from e
    except (OSError, NotKnownError) as e:
        raise _UnreadError(_reason(e)) from e


def _present_files(db, context):
    """{name: row} of the files the database has as present directly in the sort's folder."""
    folder = context['folder'].strip('/')
    prefix = folder + '/' if folder else ''
    present = {}
    for row in db.get_artifacts(
        storage_root_id=int(context['storage_root_id']),
        path_prefix=prefix or None,
        present_only=True,
    ):
        name = str(row['relative_path'])[len(prefix) :]
        if not name or '/' in name or name in present:
            continue  # a file of a subfolder; of two rows at one path, the newest
        present[name] = row
    return present


def _recorded_later(db, capture, present):
    """The files of CAPTURE whose present row is of work that ended after this save.

    A save that could not be sent at once is sent as it was captured. When another
    record of later work on the same file has arrived meanwhile, sending this one would
    put the older bytes in the newer one's place, so it is not sent.
    """
    saved_at = parse_time(capture['saved_at'])
    ended = {}
    for event in db.get_events_with_detail(
        'analysis', session_id=capture['context']['session_id']
    ):
        ended[str(event['event_id'])] = _when(event)
    later = []
    for f in capture['files']:
        row = present.get(f['name'])
        if row is None or str(row['checksum']).lower() == f['sha256']:
            continue
        when = ended.get(str(row.get('produced_by_event_id')))
        if when is not None and when > saved_at:
            later.append(f['name'])
    return later


def _record_arguments(record, digest):
    """The client's `record_event` arguments of a stored record (times as aware datetimes)."""
    detail = dict(record['detail'])
    for name in ('started_at', 'finished_at'):
        if detail.get(name):
            detail[name] = parse_time(detail[name])
    arguments = {
        'event_id': record['event_id'],
        'digest': digest,
        'occurred_at': parse_time(record['occurred_at']),
        'session_id': record['session_id'],
        'attributes': dict(record['attributes']),
        'detail': detail,
        'inputs': [dict(i) for i in record['inputs']],
        'outputs': [dict(o) for o in record['outputs']],
    }
    if record.get('work_key'):
        arguments['work_key'] = record['work_key']
    return arguments


def _add_missing_files(db, record, capture, answer):
    """After `same_work`: the files this record names that the work's event lacks.

    Another program's record of this save is the event. A file it did not name is added
    to that event, and the row it took the place of recorded as replaced. Returns the
    number added.
    """
    added = 0
    context = capture['context']
    for output, artifact_id in zip(record['outputs'], answer['output_ids']):
        if artifact_id:
            continue
        new_id = db.add_artifact(
            produced_by_event_id=answer['event_id'],
            storage_root_id=output['storage_root_id'],
            relative_path=output['relative_path'],
            checksum=output['checksum'],
            size_bytes=output['size_bytes'],
            role=output.get('role'),
            subject_id=context.get('subject_id') or None,
            session_id=context['session_id'],
        )
        added += 1
        if output.get('replaces'):
            db.add_artifact_disposition(
                artifact_id=output['replaces'],
                disposition='replaced',
                occurred_at=parse_time(record['detail']['finished_at']),
                successor_artifact_id=new_id,
            )
    return added


def _tag_curated(db, context):
    """Set `stage:curated` on the sort's `params.py`, when the database has it. '' or what to say."""
    folder = context['folder'].strip('/')
    path = f'{folder}/params.py' if folder else 'params.py'
    try:
        rows = db.get_artifacts(
            storage_root_id=int(context['storage_root_id']), relative_path=path, present_only=True
        )
        if not len(rows):
            return 'the database has no params.py of this sort to tag'
        db.set_tag('artifact', str(rows[0]['artifact_id']), CURATED_TAG)
    except Exception as e:
        logger.warning('Lab database: the tag %s was not set: %s', CURATED_TAG, _reason(e))
        return f'the tag {CURATED_TAG} was not set: {_reason(e)}'
    return ''


def _send_entry(db, pending, entry, reading=None, stop=None):
    """Send one waiting save. Returns {event_id, state, message}; never raises.

    `state` is `'recorded'` (the entry is gone), `'nothing'` (every file is in the
    database already: no record is needed, the entry is gone), `'waiting'` (the database
    could not be reached, or the files of a save that could not be read still cannot:
    then `blocks` is False) or `'failed'` (it refused: the entry stays, with the reason).
    """
    capture = entry['capture']
    event_id = entry['event_id']
    try:
        if entry.get('record') is None:
            if 'unread' in capture:
                capture['files'] = _read_unread(capture, reading, stop)
                del capture['unread']
                pending.save(entry)
            present = _present_files(db, capture['context'])
            later = _recorded_later(db, capture, present)
            if later:
                raise _RefusedError(
                    'later work on '
                    + ', '.join(later)
                    + ' is in the database already; this earlier save is not recorded over it'
                )
            record, digest = build_record(capture, present)
            if not record['outputs']:
                pending.remove(event_id)
                return {
                    'event_id': event_id,
                    'state': 'nothing',
                    'message': 'every file of this save is in the database already',
                }
            # From here on the record is sent as it is, however often.
            entry['record'], entry['digest'] = record, digest
            pending.save(entry)
        record, digest = entry['record'], entry['digest']
        answer = db.record_event('analysis', **_record_arguments(record, digest))
        message = {
            'inserted': 'recorded',
            'existing': 'recorded before',
            'same_work': 'recorded already by another record of this save',
        }.get(answer['outcome'], str(answer['outcome']))
        message += f' as event {answer["event_id"]}'
        if answer['outcome'] == 'same_work':
            added = _add_missing_files(db, record, capture, answer)
            if added:
                message += f'; {added} file(s) that record did not name were added to it'
    except Exception as e:
        unread = isinstance(e, _UnreadError)
        waiting = unread or _is_outage(e)
        entry['state'] = 'waiting' if waiting else 'failed'
        entry['reason'] = _reason(e)
        try:
            pending.save(entry)
        except OSError:
            logger.warning('Lab database: %s could not be kept.', pending.path(event_id))
        if unread:
            said = 'its files could not be read: '
        else:
            said = 'the database could not be reached: ' if waiting else 'refused: '
        return {
            'event_id': event_id,
            'state': entry['state'],
            'message': said + entry['reason'],
            'blocks': not unread,
        }
    said = _tag_curated(db, capture['context'])
    if said:
        message += '; ' + said
    pending.remove(event_id)
    return {
        'event_id': event_id,
        'state': 'recorded',
        'message': message,
        'recorded_as': answer['event_id'],
    }


def send_pending(db=None, connect=None, pending=None, retry_failed=False, reading=None, stop=None):
    """Send the saves of this computer that wait, oldest first. Returns one result each.

    DB is an open client; without one, CONNECT() (default: `connect`) opens one for the
    time of the call, and only when something waits. A save the database refused before
    is left alone unless RETRY_FAILED. When the database cannot be reached the rest
    keep their order and wait. READING and STOP are for the files of a save that could
    not be read before (see `_read_unread`). Never raises.
    """
    pending = pending if pending is not None else Pending()
    connect = connect if connect is not None else globals()['connect']
    entries = [e for e in pending.entries() if retry_failed or e.get('state') != 'failed']
    results = []
    if not entries:
        return results
    own = db is None
    if own:
        try:
            db = connect()
        except Exception as e:
            why = 'the database could not be reached: ' + _reason(e)
            return [
                {'event_id': e['event_id'], 'state': 'waiting', 'message': why} for e in entries
            ]
    try:
        for entry in entries:
            result = _send_entry(db, pending, entry, reading, stop)
            results.append(result)
            logger.info('Lab database: save %s: %s.', result['event_id'], result['message'])
            if result['state'] == 'waiting' and result.get('blocks', True):
                break
    finally:
        if own:
            with contextlib.suppress(Exception):
                db.disconnect()
    return results


# -----------------------------------------------------------------------------
# A controller opened from the browser
# -----------------------------------------------------------------------------


class Context:
    """Which sort of the database a controller has open, and what records its saves.

    The browser makes one for the sort a person opens and gives it to the controller
    (`labdb=`). The controller calls `saved(history, session)` after a save has
    succeeded; that only queues the save and returns. A thread of this object then
    reads the files the save changed, keeps the record in `~/.phy/labdb/pending`, and
    sends it. Whatever goes wrong there is logged and never reaches the save.

    Several saves that follow each other before the first was read are one record, of
    the last save: the files then hold the last save's bytes, and the lab's pipeline
    records a folder it finds changed the same way.
    """

    def __init__(self, row, dir_path, connect=None, pending=None):
        self.facts = {
            'sort_event_id': str(row['sort_event_id']),
            'session_id': str(row['session_id']),
            'subject_id': str(row.get('subject_id') or ''),
            'storage_root_id': int(row['storage_root_id']),
            'storage_root': str(row.get('root') or ''),
            'folder': str(row['folder']),
        }
        self.dir_path = Path(dir_path)
        self.pending = pending if pending is not None else Pending()
        self.results = []
        self._connect = connect
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._working = False  # a thread of this object is dealing with the queue
        self._idle = threading.Event()
        self._idle.set()
        self._files = threading.Lock()  # held while files are read, and while a save writes
        self._writing = threading.Event()  # a save writes, or is about to
        self._written = threading.Event()  # a save wrote its files, `saved` is to follow
        self._unread = []  # the pending entries of saves whose files could not be read
        self._opened_at = time.time()
        try:
            # What the folder held when it was opened: a file with another size or time
            # at a save is one the session touched. Only the directory is read.
            self._before = list_folder(self.dir_path)
        except OSError:
            self._before = None

    @contextlib.contextmanager
    def writing(self):
        """Held by the controller while a save writes the files of the folder.

        Windows does not let a file be replaced while it is open, so the reading stops
        and closes its file at the next piece, and starts again after the save.
        """
        self._writing.set()
        held = self._files.acquire(timeout=WAIT_FOR_READ_S)  # a stalled share: go on
        try:
            self._written.clear()
            yield
            self._written.set()
        finally:
            if held:
                self._files.release()
            self._writing.clear()

    def saved(self, history, session):
        """A save succeeded. HISTORY is the line appended for it (or None), SESSION the
        controller's curation session. Returns at once."""
        with self._lock:
            self._idle.clear()
            self._queue.put({'history': history, 'session': dict(session or {})})
            self._written.clear()
            if not self._working:
                # No thread exists until a save is given: a controller that was not
                # opened from the browser has no context and never gets here.
                self._working = True
                threading.Thread(target=self._work, name='phy-labdb-save', daemon=True).start()

    def wait(self, timeout=None):
        """Wait until every save given so far was dealt with; False when TIMEOUT s passed."""
        return self._idle.wait(timeout)

    def _work(self):
        while True:
            with self._lock:
                try:
                    job = self._queue.get_nowait()
                except queue.Empty:
                    self._working = False
                    self._idle.set()
                    return
            try:
                self._record(job)
            except Exception:
                logger.warning('Lab database: a save could not be recorded.', exc_info=True)

    def _another_follows(self):
        """Whether another save follows, once none is writing.

        From its first write to its `saved`, the files are no longer those of the save
        before: read then, they would be recorded under that save's name and time.
        """
        until = None
        while self._queue.empty():
            if self._writing.is_set():
                until = None
            elif not self._written.is_set():
                break
            else:
                until = until or time.monotonic() + WAIT_FOR_SAVED_S
                if time.monotonic() > until:
                    self._written.clear()  # the save failed after it wrote its files
                    break
            time.sleep(0.05)
        return not self._queue.empty()

    def _capture(self, job):
        """The pending entry of a save, or None when there is nothing to record."""
        started = job['session'].get('session_started_at')
        try:
            since = parse_time(started).timestamp()
        except (TypeError, ValueError):
            since = self._opened_at
        changed = failed = 0
        while True:
            if self._another_follows():
                logger.info('Lab database: another save follows, the two are recorded as one.')
                return None
            try:
                with self._files:
                    if self._writing.is_set() or self._written.is_set() or self._queue.qsize():
                        continue  # a save came first
                    names = touched_files(self.dir_path, before=self._before, since=since)
                    files = capture_files(self.dir_path, names, self._writing.is_set)
                break
            except SaveBeganError:
                continue
            except NotKnownError as e:
                changed += 1
                if changed == 2 or not self._queue.empty():
                    logger.warning(
                        'Lab database: this save is not recorded, its files kept changing (%s).', e
                    )
                    return None
                time.sleep(0.5)
            except OSError as e:
                if failed == len(READ_RETRY_DELAYS_S):
                    logger.warning('Lab database: the saved files cannot be read (%s).', e)
                    return self._keep_unread(job, since)
                time.sleep(READ_RETRY_DELAYS_S[failed])
                failed += 1
        if not files:
            logger.info('Lab database: the save changed no file, nothing to record.')
            return None
        capture = new_capture(self.facts, job['session'], job['history'], files)
        entry = self.pending.add(capture)
        self._drop_unread()
        if self._before is not None:
            for f in files:
                self._before[f['name']] = (f['size_bytes'], f['mtime_ns'])
        return entry

    def _drop_unread(self):
        """Remove the entries of earlier saves that are still unread: a later entry names
        every file they name. One that was read since is a save of its own, and stays."""
        for entry in self.pending.entries() if self._unread else ():
            if entry['event_id'] in self._unread and 'unread' in entry['capture']:
                self.pending.remove(entry['event_id'])
        self._unread = []

    def _keep_unread(self, job, since):
        """A pending entry for a save whose files cannot be read now: `db-send` reads them."""
        try:
            now = list_folder(self.dir_path)
            names = touched_files(self.dir_path, before=self._before, since=since)
            seen = {name: now[name] for name in names if name in now}
        except OSError:
            seen = None
        capture = new_capture(self.facts, job['session'], job['history'], [])
        capture['unread'] = {'folder': str(self.dir_path), 'files': seen}
        entry = self.pending.add(capture)
        if seen is not None:
            self._drop_unread()
        self._unread.append(entry['event_id'])
        return entry

    def _record(self, job):
        if not self._queue.empty():
            logger.info('Lab database: another save follows, the two are recorded as one.')
            return
        entry = self._capture(job)
        if entry is None:
            return
        results = send_pending(
            connect=self._connect,
            pending=self.pending,
            reading=self._files,
            stop=self._writing.is_set,
        )
        self.results.extend(results)
        for result in results:
            if result['state'] in ('waiting', 'failed'):
                logger.warning(
                    'Lab database: save %s is kept in %s: %s.',
                    result['event_id'],
                    self.pending.folder,
                    result['message'],
                )


# -----------------------------------------------------------------------------
# The commands
# -----------------------------------------------------------------------------


def load_roots():
    """This computer's mapping of the database's storage roots (`caraslabdb.roots.Roots`)."""
    from caraslabdb.roots import Roots

    return Roots.load()


def roots_lines():
    """The mapping, one line per storage root, with what its marker says."""
    roots = load_roots()
    lines = []
    for name in roots.names():
        ok, why = roots.check_marker(name)
        said = 'ok' if ok and not why else why
        lines.append(f'{name}\t{roots.path_of(name)}\t{said}')
    return lines or ['No storage root is mapped on this computer: phy db-roots NAME FOLDER']


def set_root(name, path):
    """Map storage root NAME to FOLDER on this computer; returns what to say."""
    roots = load_roots()
    why = roots.set(name, path)
    where = roots.save()
    line = f'{name} is {roots.path_of(name)} on this computer (kept in {where}).'
    return line + (f' Note: {why}.' if why else '')


def send_lines(retry_failed=False, pending=None):
    """Send the waiting saves; one line each (`phy db-send`)."""
    pending = pending if pending is not None else Pending()
    results = send_pending(pending=pending, retry_failed=retry_failed)
    lines = [f'{r["event_id"]}\t{r["state"]}\t{r["message"]}' for r in results]
    waiting, failed, _ = pending.counts()
    if not results and not failed:
        lines.append('No save of this computer waits for the lab database.')
    if failed and not retry_failed:
        lines.append(
            f'{failed} save(s) were refused before and are left as they are '
            f'(in {pending.folder}; `phy db-send --retry-failed` sends them again).'
        )
    return lines


def params_of(row, facts):
    """(params.py of ROW's sort on this computer, '') or (None, why it cannot be opened)."""
    try:
        folder = facts.folder(row)
    except NotKnownError as e:
        return None, str(e)
    params = folder / 'params.py'
    if not params.is_file():
        return None, f'{folder} has no params.py: it is not a folder phy can open'
    return params, ''


def browse(allow_python_execution=False):  # pragma: no cover
    """Choose a sorted recording in the browser, curate it, and come back (`phy db-browse`)."""
    os.environ.setdefault('QT_API', 'pyqt5')
    from caraslabdb.gui import Browser

    from phy.gui.qt import QMessageBox, create_app

    from .template.gui import template_gui

    create_app()
    pending = Pending()
    contexts = []

    def settle():
        # A save is kept (and can be sent later) once its files were read: wait for that.
        for context in contexts:
            if not context.wait(WAIT_AFTER_CLOSE_S):
                print('Lab database: a save is still being read and may not be recorded.')

    while True:
        settle()
        said = pending.summary()
        if said:
            print('Lab database: ' + said + '.')
        facts = FolderFacts(load_roots())
        waiting, failed, _ = pending.counts()
        title = 'Sorted recordings'
        if waiting or failed:
            title += f' ({waiting + failed} save(s) of this computer not in the database)'
        rows = Browser(browser_spec(facts, pending, title), connect=connect).run()
        if not rows:
            settle()
            return
        row = rows[0]
        params, why = params_of(row, facts)
        if params is None:
            QMessageBox.information(None, 'Sorted recordings', why[0].upper() + why[1:] + '.')
            continue
        context = Context(row, params.parent, pending=pending)
        contexts.append(context)
        template_gui(str(params), allow_python_execution=allow_python_execution, labdb=context)
