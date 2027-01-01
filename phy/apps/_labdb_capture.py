"""What phy tells the lab database about a sort folder, worked out from files alone.

Nothing in this module talks to the database or imports its client: it reads
a sort's folder (the unit labels as phy shows them, the files a save changed),
builds the record of a save, and keeps records that could not be sent yet in a
folder of this computer. `phy.apps._labdb` is the one module that uses the
client; it calls what is here.

A value that cannot be read is never made up: the functions raise `NotKnownError`
with the reason, and the browser shows it as "not known".
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import contextlib
import hashlib
import json
import logging
import os
import types
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from phy.cluster._journal import JOURNAL_FILENAME

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

PENDING_FORMAT = 'phy-labdb-pending/1'

# Files of a sort's results folder that are no results. These are the lab's MATLAB
# pipeline's rules (ephys_analysis, pipeline/LabCapture.m: `SortingSkip` and
# `recordFiles`), repeated here so that both programs list the same files for one save.
SKIP_NAMES = (
    'ks4_status.json',
    'ks4_exit.txt',
    'sorting_record.json',
    'ks4_launch.cmd',
    'si_launch.cmd',
    'settings.json',
)
SKIP_SUFFIXES = ('.log', '.tmp', '.partial')

# The artifact role of a sort's file, as the pipeline's `LabCapture.roleOf` gives it.
ROLES = {'spike_times.npy': 'spikes', 'spike_clusters.npy': 'spikes', 'templates.npy': 'waveforms'}

GROUPS = ('good', 'mua', 'noise')
SORTER_FIELDS = ('KSLabel', 'SILabel')

# `spike_clusters.npy` is read for the cluster ids only when no label file gives them,
# and only when it is small enough to read at once.
MAX_SPIKE_CLUSTERS_BYTES = 16 * 2**20

# A file modified within this many seconds before the session started still counts as
# touched by it, when no listing of the folder was taken at its start (file servers
# and workstations do not share a clock).
MTIME_SLACK_S = 2.0

# Files that phy only ever appends to, and that grow while a person works (the journal,
# at every selection): the bytes they had at a moment stay what they were.
APPEND_ONLY = (JOURNAL_FILENAME,)


class NotKnownError(Exception):
    """A value that could not be found out, with the reason."""


class SaveBeganError(Exception):
    """The reading of the files was stopped because a save is about to write them."""


# -----------------------------------------------------------------------------
# The unit labels of a sort folder, as phy shows them
# -----------------------------------------------------------------------------


def folder_metadata(folder):
    """The cluster metadata of FOLDER exactly as phy's model loads it: {field: {id: value}}.

    This is phylib's `TemplateModel._load_metadata` itself (every `*.csv` and `*.tsv`
    file but `cluster_info`, a file's header naming its fields), then phy's choice between
    the files with the same field, so the labels counted here are the labels phy reads when
    it opens the folder.
    """
    from phylib.io.model import TemplateModel

    from phy.utils._cluster_files import resolve_cluster_metadata

    folder = Path(folder)
    metadata = TemplateModel._load_metadata(types.SimpleNamespace(dir_path=folder))
    return resolve_cluster_metadata(folder, metadata, warn=False)[0]


def _cluster_info_ids(folder):
    """The cluster ids of `cluster_info.tsv` (written at every save), or None without one."""
    from phylib.utils._misc import read_tsv

    path = Path(folder) / 'cluster_info.tsv'
    if not path.is_file():
        return None
    ids = [row['cluster_id'] for row in read_tsv(path) if 'cluster_id' in row]
    return ids or None


def _spike_cluster_ids(folder):
    import numpy as np

    path = Path(folder) / 'spike_clusters.npy'
    if not path.is_file():
        raise NotKnownError(f'no label file lists the clusters and there is no {path.name}')
    size = path.stat().st_size
    if size > MAX_SPIKE_CLUSTERS_BYTES:
        raise NotKnownError(
            f'no label file lists the clusters, and {path.name} ({size} bytes) is too large '
            'to count them without opening the sort'
        )
    return [int(c) for c in np.unique(np.load(str(path)))]


def label_counts(folder):
    """How many clusters of the sort in FOLDER carry each label, as phy shows them.

    Returns a dict:

    - `good`, `mua`, `noise`: clusters with that label;
    - `unsorted`: clusters with no label (phy's "unsorted");
    - `other`: clusters with a label that is none of those (compared as written);
    - `total`: the clusters counted;
    - `source`: `'phy'` when the labels are phy's group (a metadata field `group`, which
      phy writes at every save and shows in its cluster view), `'sorter'` when no group
      exists and the labels are the sorter's own (`KSLabel`, else `SILabel`), `'none'`
      when the folder has neither: every cluster is then unlabeled;
    - `field`: the metadata field the labels were read from (None for `'none'`);
    - `ids_from`: where the cluster ids come from: `'cluster_info.tsv'`, the label
      field's file rows (`'labels'`) or `'spike_clusters.npy'`.

    The group of a cluster is decided as phy decides it: `metadata.get('group', {})` of
    the model's metadata, a missing group or `'unsorted'` being unsorted. The sorter's
    labels are counted only when there is no group, and are reported as the sorter's.

    Raises `NotKnownError` when the folder is not there, a file cannot be read, or nothing
    says which clusters there are.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotKnownError(f'{folder} is not there')
    try:
        metadata = folder_metadata(folder)
        if 'group' in metadata:
            source, field = 'phy', 'group'
        else:
            field = next((f for f in SORTER_FIELDS if f in metadata), None)
            source = 'sorter' if field else 'none'
        labels = metadata.get(field, {}) if field else {}

        ids = _cluster_info_ids(folder)
        ids_from = 'cluster_info.tsv'
        if ids is None and labels:
            ids, ids_from = list(labels), 'labels'
        if ids is None:
            ids, ids_from = _spike_cluster_ids(folder), 'spike_clusters.npy'
    except NotKnownError:
        raise
    except Exception as e:
        raise NotKnownError(f'the label files of {folder} cannot be read: {e}') from e

    counts = dict.fromkeys(GROUPS, 0)
    unsorted = other = 0
    for cluster_id in ids:
        label = labels.get(cluster_id)
        if label in counts:
            counts[label] += 1
        elif label in (None, '', 'unsorted'):
            unsorted += 1
        else:
            other += 1  # a label that is none of phy's groups: shown as what it is
    return {
        **counts,
        'unsorted': unsorted,
        'other': other,
        'total': len(ids),
        'source': source,
        'field': field,
        'ids_from': ids_from,
    }


# -----------------------------------------------------------------------------
# The files a save changed
# -----------------------------------------------------------------------------


def is_result_file(name):
    """Whether a file of a sort folder is one of its results (the pipeline's rule)."""
    return name not in SKIP_NAMES and not name.endswith(SKIP_SUFFIXES)


def role_of(name):
    """The artifact role of a sort's file, or None."""
    return ROLES.get(name)


def list_folder(folder):
    """{name: (size, mtime_ns)} of the regular result files directly in FOLDER.

    Folders (phy's own `.phy` among them) and the files that are no results are left
    out. Only the directory is read: no file is opened.
    """
    listed = {}
    with os.scandir(str(folder)) as entries:
        for entry in entries:
            if not entry.is_file() or not is_result_file(entry.name):
                continue
            # The file's own record, not the directory's copy of it (which, on Windows,
            # can lag behind), so that it compares with what `capture_files` reads.
            stat = os.stat(entry.path)
            listed[entry.name] = (stat.st_size, stat.st_mtime_ns)
    return listed


def sha256_file(path, chunk=8 * 2**20, stop=None, limit=None):
    """(SHA-256 as lower-case hex, bytes read) of a file, read a piece at a time.

    STOP is asked before each piece: when it says yes, the file is closed and
    `SaveBeganError` is raised. With LIMIT, only that many first bytes are read.
    """
    digest = hashlib.sha256()
    read = 0
    with open(str(path), 'rb') as f:
        while True:
            if stop is not None and stop():
                raise SaveBeganError(str(path))
            piece = f.read(chunk if limit is None else min(chunk, limit - read))
            if not piece:
                break
            digest.update(piece)
            read += len(piece)
    return digest.hexdigest(), read


def touched_files(folder, before=None, since=None):
    """The names of the result files of FOLDER that a session touched, sorted.

    BEFORE is the folder's listing (`list_folder`) taken when the session started: a file
    is touched when it is new or its size or modification time differs. Without one,
    SINCE (seconds since 1970, UTC) is the session's start: a file is touched when it was
    modified no earlier than that, give or take `MTIME_SLACK_S`. A file phy did not write
    to (the raw recording, the templates) is therefore never read.
    """
    now = list_folder(folder)
    if before is not None:
        return sorted(name for name, seen in now.items() if before.get(name) != seen)
    if since is None:
        raise ValueError('touched_files needs the listing before, or the time since.')
    floor = (float(since) - MTIME_SLACK_S) * 1e9
    return sorted(name for name, (_, mtime_ns) in now.items() if mtime_ns >= floor)


def capture_files(folder, names, stop=None, sizes=None):
    """Hash the files NAMES of FOLDER: a list of {name, size_bytes, sha256, mtime_ns}.

    A file that is gone is left out. A file that changed while it was read raises
    `NotKnownError`: its hash would be of bytes that were never one state of the file.
    A file of `APPEND_ONLY` may grow meanwhile: its first bytes, as many as it had when
    the reading began (or as SIZES gives for it), are the ones hashed.

    STOP is passed to `sha256_file`, which says what it does.
    """
    folder = Path(folder)
    files = []
    for name in sorted(names):
        path = folder / name
        try:
            before = path.stat()
        except FileNotFoundError:
            continue
        size = before.st_size
        options = {} if stop is None else {'stop': stop}
        if name in APPEND_ONLY:
            size = options['limit'] = (sizes or {}).get(name, size)
        sha256, read = sha256_file(path, **options)
        after = path.stat()
        if name in APPEND_ONLY:
            changed = after.st_size < size
        else:
            changed = (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
        if changed or read != size:
            raise NotKnownError(f'{name} changed while it was read')
        files.append(
            {
                'name': name,
                'size_bytes': size,
                'sha256': sha256,
                'mtime_ns': before.st_mtime_ns,
            }
        )
    return files


# -----------------------------------------------------------------------------
# The record of a save
# -----------------------------------------------------------------------------


def code_version(software):
    """phy's version for the record, from a curation session's `software`: version+git."""
    phy = (software or {}).get('phy') or {}
    version = str(phy.get('version') or '')
    if phy.get('commit'):
        version += '+git.' + str(phy['commit'])[:8] + ('.dirty' if phy.get('dirty') else '')
    return version


def work_key(history):
    """The name of a save, the same from every program that records it, or None.

    HISTORY is the line phy appended to `phy_curation_history.jsonl` for the save. The key
    is `phy:<session_id>:<saved_at>` with the two values exactly as written there. None
    when there is no line, a value is missing, or the text is not 1 to 200 printable
    ASCII characters without a space (what the database takes as a key).
    """
    if not isinstance(history, dict):
        return None
    session_id, saved_at = history.get('session_id'), history.get('saved_at')
    if not isinstance(session_id, str) or not isinstance(saved_at, str):
        return None
    key = f'phy:{session_id}:{saved_at}'
    if not 1 <= len(key) <= 200 or any(not 33 <= ord(c) <= 126 for c in key):
        return None
    return key


def new_capture(context, session, history, files, saved_at=None):
    """What a save left, before the database is asked anything: a JSON-ready dict.

    CONTEXT says which sort the folder is (see `phy.apps._labdb.Context.facts`), SESSION
    is the controller's curation session, HISTORY the line appended for the save (None
    when it could not be appended: the record then has no work key), FILES the touched
    files as `capture_files` gives them.
    """
    saved_at = (history or {}).get('saved_at') or saved_at or _now()
    return {
        'event_id': str(uuid4()),
        'saved_at': saved_at,
        'session_started_at': session.get('session_started_at') or saved_at,
        'curation_session_id': session.get('session_id'),
        'work_key': work_key(history),
        'code_version': code_version(session.get('software')),
        'context': dict(context),
        'files': list(files),
    }


def build_record(capture, present):
    """(record, digest) of a captured save, against the files the database has as present.

    PRESENT maps the name of a file directly in the sort's folder to its present row
    there (`artifact_id`, `checksum`). A captured file whose bytes are the present row's
    is no output; one with other bytes is an output that replaces that row; one the
    database has no present row for is a new output. The inputs are the present rows,
    each once: the sort's files as recorded before this save.

    The record is a JSON-ready dict of the client's `record_event` arguments, times as
    ISO text with their offset; the digest is the SHA-256 of its canonical JSON text.
    """
    context = capture['context']
    folder = context['folder'].strip('/')
    outputs = []
    for f in capture['files']:
        row = present.get(f['name'])
        if row is not None and str(row['checksum']).lower() == f['sha256']:
            continue  # the same bytes: the same file
        output = {
            'storage_root_id': int(context['storage_root_id']),
            'relative_path': f'{folder}/{f["name"]}' if folder else f['name'],
            'checksum': f['sha256'],
            'size_bytes': int(f['size_bytes']),
        }
        if role_of(f['name']):
            output['role'] = role_of(f['name'])
        if row is not None:
            output['replaces'] = str(row['artifact_id'])
        outputs.append(output)
    inputs = []
    for name in sorted(present):
        artifact_id = str(present[name]['artifact_id'])
        if {'artifact_id': artifact_id} not in inputs:
            inputs.append({'artifact_id': artifact_id})
    record = {
        'event_type': 'analysis',
        'event_id': capture['event_id'],
        'session_id': context['session_id'],
        'occurred_at': capture['session_started_at'],
        'attributes': {
            'step': 'curation',
            'tool': 'phy',
            'sort_event_id': context['sort_event_id'],
        },
        'detail': {
            'pipeline_name': 'phy',
            'code_version': capture['code_version'],
            'started_at': capture['session_started_at'],
            'finished_at': capture['saved_at'],
            'status': 'succeeded',
        },
        'inputs': inputs,
        'outputs': outputs,
    }
    if capture.get('work_key'):
        record['work_key'] = capture['work_key']
    return record, record_digest(record)


def record_digest(record):
    """The SHA-256 of a record's canonical JSON text (sorted keys, no spaces)."""
    text = json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(text.encode('ascii')).hexdigest()


def parse_time(text):
    """A time written as ISO text with its offset, as an aware datetime."""
    # Python 3.10 does not read a UTC offset written as `Z`.
    when = datetime.fromisoformat(str(text).replace('Z', '+00:00'))
    if when.tzinfo is None:
        raise ValueError(f'{text} has no offset from UTC')
    return when


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


# -----------------------------------------------------------------------------
# Saves that are not in the database yet
# -----------------------------------------------------------------------------


def pending_folder():
    """Where the saves of this computer wait: `~/.phy/labdb/pending`."""
    from phylib.utils._misc import phy_config_dir

    return Path(phy_config_dir()) / 'labdb' / 'pending'


def write_json_atomically(path, value):
    """Write VALUE as JSON to PATH, whole or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{uuid4().hex}.tmp')
    try:
        with open(str(temp), 'w', encoding='utf8', newline='\n') as f:
            json.dump(value, f, indent=1, sort_keys=True)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


class Pending:
    """The saves of this computer that the database does not have yet, one JSON file each.

    An entry is `{format, event_id, captured_at, state, reason, capture, record, digest}`:

    - `state` is `'waiting'` (not sent yet, or the database could not be reached: it is
      tried again) or `'failed'` (the database refused it: it stays, with the database's
      reason, until a person decides);
    - `capture` is what the save left (`new_capture`);
    - `record` and `digest` are set once the record was built against the database's
      present files, and are sent unchanged from then on, however often.

    Nothing about the connection is ever stored.
    """

    def __init__(self, folder=None):
        self.folder = Path(folder) if folder is not None else pending_folder()

    def path(self, event_id):
        return self.folder / f'{event_id}.json'

    def add(self, capture):
        entry = {
            'format': PENDING_FORMAT,
            'event_id': capture['event_id'],
            'captured_at': _now(),
            'state': 'waiting',
            'reason': '',
            'capture': capture,
            'record': None,
            'digest': None,
        }
        write_json_atomically(self.path(entry['event_id']), entry)
        return entry

    def save(self, entry):
        write_json_atomically(self.path(entry['event_id']), entry)

    def remove(self, event_id):
        with contextlib.suppress(FileNotFoundError):
            self.path(event_id).unlink()

    def entries(self):
        """Every entry, oldest first. A file that is no entry is left alone and skipped."""
        found = []
        if not self.folder.is_dir():
            return found
        for path in self.folder.glob('*.json'):
            try:
                with open(str(path), encoding='utf8') as f:
                    entry = json.load(f)
                if entry.get('format') != PENDING_FORMAT or 'capture' not in entry:
                    raise ValueError('not a pending save')
            except (OSError, ValueError, AttributeError) as e:
                logger.warning('Lab database: %s is not a pending save (%s).', path, e)
                continue
            found.append(entry)
        return sorted(found, key=lambda e: (str(e.get('captured_at')), str(e.get('event_id'))))

    def counts(self):
        """(waiting, failed, reasons of the failed ones)."""
        entries = self.entries()
        failed = [e for e in entries if e.get('state') == 'failed']
        return len(entries) - len(failed), len(failed), [str(e.get('reason')) for e in failed]

    def summary(self):
        """One line on what waits here, or '' when nothing does."""
        waiting, failed, reasons = self.counts()
        parts = []
        if waiting:
            parts.append(f'{waiting} save(s) of this computer are not in the lab database yet')
        if failed:
            parts.append(
                f'{failed} save(s) were refused by the lab database and wait for a person ('
                + '; '.join(reasons)
                + ')'
            )
        return '; '.join(parts)
