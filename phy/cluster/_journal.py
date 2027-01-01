"""Journal of the curation: every action of a session, as it happens, in a file of the dataset.

The dataset's `phy.log` is written for people, and leaves out what an automation of the
curation needs to learn from or to be measured against: which spikes a split took, which
action an undo cancelled, the clusters that phy selected by itself, and what the cluster
table showed of the clusters that were looked at. The journal records them, one JSON object
per line of `phy_curation_journal.jsonl`.

`CurationJournal` writes the file and `JournalRecorder` listens to a supervisor. No Qt.

Rules, each with a regression test:

- The journal never changes the curation: with and without it, the same actions save the
  same files.
- A failure of the journal disables it for the session, with one warning. It cannot make an
  action or a save fail.
- Nothing is computed for the journal but what it writes: the values it records are those
  that the cluster table already holds, and its cost for a split is proportional to the
  spikes of the clusters concerned, as the split itself is.
- Every event says who acted (`actor`). Only the events of a person are ground truth.

"""

import base64
import dataclasses
import json
import logging
import math
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from phylib.utils import connect, unconnect

logger = logging.getLogger(__name__)

JOURNAL_FILENAME = 'phy_curation_journal.jsonl'
JOURNAL_SCHEMA_VERSION = 1
USER = 'user'
# The spikes that a split took are left out of its event above this size, once encoded.
MAX_SPIKES_CHARS = 1_000_000
# The rows of the cluster table are copied for at most this many clusters of a selection, and
# the suggestions of the unit classifier for at most this many clusters of a change of group.
MAX_ROWS = 8
MAX_SUGGESTIONS = 50
# A longer list among the arguments of an action is recorded as its length: the spikes of a
# split are in the event of the split.
MAX_ARGUMENT_LENGTH = 20
# Most points of a lasso that are recorded.
MAX_POLYGON_POINTS = 200


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def _plain(value):
    """A value as JSON can hold it: no NumPy types, and no number that is not finite."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray)):
        return [_plain(item) for item in value]
    return str(value)


def _brief(value):
    """An argument of an action, or the length of a long list."""
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) > MAX_ARGUMENT_LENGTH:
        return {'n': len(value)}
    return value


def split_origin(view):
    """Return how a view would split the selected clusters, or None if it holds no selection
    of spikes: the boxes of the waveform view, the threshold of the amplitude view, the seeds
    of the feature view, or the lasso of any view.

    The views are read, not asked: the attributes used are checked by a test.

    """
    try:
        boxes = getattr(view, 'split_boxes', None)
        if boxes:
            boxes = [dataclasses.asdict(b) if dataclasses.is_dataclass(b) else b for b in boxes]
            return {'view': view.name, 'method': 'waveform_box', 'boxes': boxes}
        threshold = getattr(view, 'split_threshold', None)
        if threshold is not None:
            return {'view': view.name, 'method': 'amplitude_threshold', 'threshold': threshold}
        seeds = getattr(view, '_seeds', None)
        if seeds:
            return {'view': view.name, 'method': 'seeds', 'n_seeds': len(seeds)}
        lasso = getattr(getattr(view, 'canvas', None), 'lasso', None)
        if lasso is not None and lasso.count >= 3:
            polygon = np.round(np.asarray(lasso.polygon, dtype=np.float64), 4)
            return {
                'view': view.name,
                'method': 'lasso',
                'n_points': int(lasso.count),
                'polygon': polygon[:MAX_POLYGON_POINTS].tolist(),
            }
    except (AttributeError, RuntimeError, TypeError, ValueError):
        # A view that is being closed, or one that is not made as the views of phy are.
        pass
    return None


# ------------------------------------------------------------------------------
# Spikes of a split
# ------------------------------------------------------------------------------


def encode_spike_ids(spike_ids):
    """Return sorted spike ids as a short JSON object: their differences, compressed."""
    spike_ids = np.unique(np.asarray(spike_ids, dtype=np.int64))
    deltas = np.diff(spike_ids, prepend=0)
    dtype = '<u4' if (not len(deltas) or deltas.max() < 2**32) else '<u8'
    data = base64.b64encode(zlib.compress(deltas.astype(dtype).tobytes(), 6)).decode('ascii')
    return {'n': int(len(spike_ids)), 'dtype': dtype, 'data': data}


def decode_spike_ids(encoded):
    """Return the spike ids that `encode_spike_ids` encoded."""
    if encoded['dtype'] not in ('<u4', '<u8'):
        raise ValueError(f'Unknown encoding of spike ids: {encoded["dtype"]!r}.')
    raw = zlib.decompress(base64.b64decode(encoded['data']))
    spike_ids = np.cumsum(np.frombuffer(raw, dtype=encoded['dtype']).astype(np.int64))
    if len(spike_ids) != encoded['n']:
        raise ValueError('The spike ids of a split are damaged.')
    return spike_ids


def split_parts(spike_ids, spike_clusters, descendants):
    """Describe the clusters that a split made.

    A split gives a new id to every cluster that it takes spikes from: the spikes taken make
    new clusters, and what is left of each old cluster is a new cluster too. Recording the
    spikes of the clusters that are left would cost as much as the clusters are large, so
    the largest new cluster that comes from one old cluster only is left out: its spikes are
    those of the old cluster that no other new cluster has.

    Parameters
    ----------
    spike_ids, spike_clusters : arrays
        The spikes of the clusters concerned, and the new cluster of each.
    descendants : list
        Pairs `(old cluster, new cluster)`.

    Returns
    -------
    sizes : dict
        The number of spikes of every new cluster.
    stored : dict
        The spikes of every new cluster but those left out.

    """
    spike_ids = np.asarray(spike_ids, dtype=np.int64)
    spike_clusters = np.asarray(spike_clusters, dtype=np.int64)
    order = np.argsort(spike_clusters, kind='stable')
    new_ids, starts, counts = np.unique(
        spike_clusters[order], return_index=True, return_counts=True
    )
    sizes = dict(zip(new_ids.tolist(), counts.tolist()))
    parents = {}
    for old, new in descendants:
        parents.setdefault(int(new), set()).add(int(old))
    rest = {}
    for new, count in sizes.items():
        if len(parents.get(new, ())) == 1:
            (old,) = parents[new]
            if count > rest.get(old, (None, -1))[1]:
                rest[old] = (new, count)
    left_out = {new for new, _ in rest.values()}
    stored = {
        new: np.sort(spike_ids[order[start : start + count]])
        for new, start, count in zip(new_ids.tolist(), starts.tolist(), counts.tolist())
        if new not in left_out
    }
    return sizes, stored


# ------------------------------------------------------------------------------
# File
# ------------------------------------------------------------------------------


class CurationJournal:
    """Append the events of one curation session to the journal of a dataset.

    Parameters
    ----------
    path : str or Path
        The journal file.
    session : dict
        The session record of `phy._provenance._new_session()`: the journal and the curation
        history (`phy_curation_history.jsonl`) share its `session_id`.

    The file is opened for each event and closed again: nothing is held open in the dataset
    directory, and a line is on the disk when the action that it records has been made.

    """

    def __init__(self, path, session=None):
        self.path = Path(path)
        self.session = dict(session or {})
        self.session_id = self.session.get('session_id')
        self.actor = USER
        self.enabled = True
        self._seq = 0

    @property
    def n_events(self):
        return self._seq

    def write(self, event_type, **fields):
        """Append one event and return its `seq`, or None if the journal is disabled."""
        if not self.enabled:
            return None
        seq = self._seq
        event = {
            'schema_version': JOURNAL_SCHEMA_VERSION,
            'session_id': self.session_id,
            'seq': seq,
            't': _timestamp(),
            'actor': self.actor,
            'type': event_type,
        }
        event.update(_plain(fields))
        line = json.dumps(event, separators=(',', ':'), allow_nan=False)
        if not seq and self._ends_with_half_a_line():
            # Keep this event apart from what a session that was killed left: it would be
            # lost with it.
            line = '\n' + line
        with self.path.open('a', encoding='utf8') as stream:
            stream.write(line + '\n')
        self._seq += 1
        return seq

    def _ends_with_half_a_line(self):
        """Whether the last line of the file was not written to its end."""
        if not self.path.exists() or not self.path.stat().st_size:
            return False
        with self.path.open('rb') as stream:
            stream.seek(-1, 2)
            return stream.read(1) != b'\n'

    def disable(self, error):
        """Stop writing for the rest of the session, and say so once."""
        if self.enabled:
            self.enabled = False
            logger.warning(
                'Curation journal disabled for this session (%s: %s). The curation itself is '
                'not affected.',
                type(error).__name__,
                error,
                exc_info=True,
            )

    @contextmanager
    def acting_as(self, actor):
        """Mark the events written meanwhile as those of an automation, not of a person."""
        previous, self.actor = self.actor, actor
        try:
            yield
        finally:
            self.actor = previous


def read_journal(path):
    """Return the events of a journal file. A line that cannot be read is left out: a session
    that was killed may have left half a line."""
    path = Path(path)
    events = []
    if not path.exists():
        return events
    with path.open(encoding='utf8', errors='replace') as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if (
                isinstance(event, dict)
                and event.get('schema_version') == JOURNAL_SCHEMA_VERSION
                and 'type' in event
            ):
                events.append(event)
    return events


def _apply_assignment(spike_clusters, event):
    """Apply one merge or split of a journal to the cluster of every spike, in place."""
    deleted = [int(c) for c in event['deleted']]
    if event['type'] == 'merge':
        spike_clusters[np.isin(spike_clusters, deleted)] = event['added'][0]['id']
        return
    if 'spikes' not in event:
        raise ValueError(
            f'The spikes of the split {event["seq"]} are not in the journal: they were too many.'
        )
    stored = {int(new): decode_spike_ids(encoded) for new, encoded in event['spikes'].items()}
    members = {old: np.flatnonzero(spike_clusters == old) for old in deleted}
    for new, spike_ids in stored.items():
        spike_clusters[spike_ids] = new
    for old, spike_ids in members.items():
        left = spike_ids[spike_clusters[spike_ids] == old]
        if not len(left):
            continue
        # What is left of a cluster is the new cluster whose spikes were not recorded.
        rest = [new for o, new in event['descendants'] if o == old and new not in stored]
        if len(rest) != 1:
            raise ValueError(f'The split {event["seq"]} of the journal cannot be applied.')
        spike_clusters[left] = rest[0]


def replay_journal(spike_clusters, events):
    """Return the cluster of every spike after one session of a journal.

    Parameters
    ----------
    spike_clusters : array
        The cluster of every spike when the session started.
    events : list
        The events of that session, as `read_journal` returns them.

    The merges and the splits are applied in order, without those that were undone and not
    redone. That the result is what the session saved is the test that the journal lacks
    nothing.

    """
    spike_clusters = np.array(spike_clusters, dtype=np.int64).ravel()
    applied, undone = [], {}
    for event in sorted(events, key=lambda event: event['seq']):
        if event['type'] in ('merge', 'split'):
            applied.append(event)
        elif event['type'] in ('undo', 'redo') and event.get('kind') == 'assign':
            target = event.get('target_seq')
            if event['type'] == 'undo':
                for position, action in enumerate(applied):
                    if action['seq'] == target:
                        undone[target] = applied.pop(position)
                        break
            elif target in undone:
                applied.append(undone.pop(target))
    for event in applied:
        _apply_assignment(spike_clusters, event)
    return spike_clusters


# ------------------------------------------------------------------------------
# Supervisor
# ------------------------------------------------------------------------------


def _guarded(method):
    """A journal that fails must not make an action of the curation fail."""

    def wrapped(self, *args, **kwargs):
        if not self.journal.enabled:
            return None
        try:
            return method(self, *args, **kwargs)
        except Exception as e:
            self.journal.disable(e)
            return None

    wrapped.__name__ = method.__name__
    wrapped.__doc__ = method.__doc__
    return wrapped


class JournalRecorder:
    """Write to a journal what happens in a supervisor.

    Create it **before** the supervisor: the event bus calls the handlers in the order in
    which they were connected, and the journal must see an action before what follows from
    it (the selection that the supervisor makes after a merge is written after the merge).
    Then give it the supervisor with `attach`, and call `close` with the controller.

    """

    def __init__(self, journal):
        self.journal = journal
        self.supervisor = None
        self._views = None
        self._handlers = (
            (self._on_action, 'action'),
            (self._on_cluster, 'cluster'),
            (self._on_select, 'select'),
            (self._on_saved, 'curation_saved'),
            (self._on_request_split, 'request_split'),
        )
        for handler, event in self._handlers:
            connect(handler, event=event)
        self._start_state()

    def _start_state(self):
        # The actions that can be undone and redone, most recent last.
        self._applied = {'assign': [], 'meta': []}
        self._undone = {'assign': [], 'meta': []}
        self._groups = {}
        # The last action that was asked for, until a selection answers it.
        self._request = None
        self._last_action = None
        self._last_selection = None
        self._origins = []

    # Session
    # --------------------------------------------------------------------------

    @_guarded
    def attach(self, supervisor, **context):
        """Start recording a supervisor. `context` is written with the start of the session:
        what identifies the dataset and the model that suggests groups."""
        self.supervisor = supervisor
        self._start_state()
        clusters = []
        for cluster_id in supervisor.clustering.cluster_ids:
            cluster_id = int(cluster_id)
            group = supervisor.cluster_meta.get('group', cluster_id)
            self._groups[cluster_id] = group
            clusters.append([cluster_id, int(supervisor.n_spikes(cluster_id)), group])
        self.journal.write(
            'session_start',
            session=self.journal.session,
            # Every cluster with its number of spikes and its group, before any action.
            clusters=clusters,
            **context,
        )

    @_guarded
    def views(self, views):
        """Record the views that a GUI shows, and read from them how a split is made.

        `views` is a function that returns the views of the GUI.

        """
        self._views = views
        self.journal.write('views', names=[view.name for view in views()])

    @_guarded
    def note(self, text):
        """Attach a reason to the last action. Returns the `seq` of the note."""
        text = str(text).strip()
        if not text:
            return None
        return self.journal.write('note', text=text, target_seq=self._last_action)

    def close(self):
        """Stop listening. A handler left connected would write the next session of the
        process to this journal."""
        for handler, _ in self._handlers:
            unconnect(handler)
        self.supervisor = None
        self._views = None

    # Events of the supervisor
    # --------------------------------------------------------------------------

    def _running_action(self, spend=False):
        """The action that is changing the clusters, and the request that started it. An
        action called from code, not from the GUI, has no request."""
        task_logger = getattr(self.supervisor, 'task_logger', None)
        running = getattr(task_logger, '_running', None)
        if not running:
            return {}
        # The outermost action is the one that was asked for.
        fields = {'action': running[0].name}
        request = self._request
        if request is not None and request['name'] == fields['action']:
            fields['request_seq'] = request['seq']
            if spend:
                request['spent'] = True
        return fields

    def _answered_request(self):
        """The action that a selection follows from, if a person did not make it.

        After a merge, a split or a move, the supervisor selects other clusters while the
        action is still running. Going to the next cluster is asked for, and answered by a
        selection while the supervisor works on it. Any other selection is one that a
        person made, in a table or in a view.

        """
        fields = self._running_action()
        if fields:
            return fields
        request, self._request = self._request, None
        task_logger = getattr(self.supervisor, 'task_logger', None)
        if request is None or request['spent'] or not getattr(task_logger, '_processing', False):
            return {}
        return {'action': request['name'], 'request_seq': request['seq']}

    @_guarded
    def _on_action(self, sender, name, *args):
        supervisor = self.supervisor
        if supervisor is None or sender is not getattr(supervisor, 'action_creator', None):
            return
        seq = self.journal.write('action_requested', name=name, args=[_brief(a) for a in args])
        self._request = None if seq is None else {'seq': seq, 'name': name, 'spent': False}

    @_guarded
    def _on_select(self, sender, cluster_ids, **kwargs):
        supervisor = self.supervisor
        if supervisor is None or sender is not supervisor:
            return
        state = supervisor.selection.state
        selected, similar = list(state.cluster_ids), list(state.similar_ids)
        fields = {'cluster_ids': selected, 'similar_ids': similar}
        # In Merge mode, the clusters staged in the Merge View, which are not in `cluster_ids`.
        staged = list(state.merge_ids) if state.merge is not None else []
        if state.merge is not None:
            fields['mode'] = 'merge'
            fields['merge_ids'] = staged
        selection = (tuple(selected), tuple(similar), fields.get('mode'), tuple(staged))
        if selection == self._last_selection:
            # The views were only told again of the same selection.
            return
        self._last_selection = selection
        fields.update(self._answered_request())
        rows = self._rows(supervisor.cluster_view, selected or staged)
        rows += self._rows(supervisor.similarity_view, similar, MAX_ROWS - len(rows))
        if rows:
            fields['rows'] = rows
        self.journal.write('select', **fields)

    @_guarded
    def _on_request_split(self, sender):
        """The supervisor asks the views for the spikes to split: note which views hold a
        selection of spikes, before they give it and clear it. Returns nothing, which the
        supervisor takes as no spikes from this handler."""
        if self.supervisor is None or sender is not self.supervisor or self._views is None:
            return
        origins = (split_origin(view) for view in self._views())
        self._origins = [origin for origin in origins if origin is not None]

    @staticmethod
    def _rows(table, cluster_ids, limit=MAX_ROWS):
        """What a cluster table shows of some clusters: nothing is computed for the journal."""
        model = getattr(table, '_model', None)
        rows = []
        if model is None:
            return rows
        for cluster_id in cluster_ids[: max(limit, 0)]:
            row = model.row_by_id(cluster_id)
            if row is not None:
                rows.append(dict(row))
        return rows

    @_guarded
    def _on_cluster(self, sender, up):
        supervisor = self.supervisor
        if supervisor is None or sender is not supervisor:
            return
        kind = 'meta' if up.description.startswith('metadata_') else 'assign'
        if up.history in ('undo', 'redo'):
            self._history(up, kind)
            return
        # Once the action has changed the clusters, a later selection is not its answer.
        fields = self._running_action(spend=True)
        if up.description == 'merge':
            seq = self.journal.write(
                'merge',
                deleted=list(up.deleted),
                added=self._added(up.added, {int(up.added[0]): len(up.spike_ids)}),
                **fields,
            )
        elif kind == 'assign':
            seq = self._split(up, fields)
        else:
            seq = self._label(up, fields)
        if seq is None:
            return
        self._applied[kind].append(seq)
        for stack in self._undone.values():
            stack.clear()
        self._last_action = seq
        # The supervisor selects again after an action, even the same clusters.
        self._last_selection = None

    def _added(self, cluster_ids, sizes):
        """The new clusters with their size and the group that they inherited."""
        added = []
        for cluster_id in cluster_ids:
            cluster_id = int(cluster_id)
            group = self.supervisor.cluster_meta.get('group', cluster_id)
            self._groups[cluster_id] = group
            added.append({'id': cluster_id, 'n_spikes': sizes.get(cluster_id), 'group': group})
        return added

    def _split(self, up, fields):
        sizes, stored = split_parts(up.spike_ids, up.spike_clusters, up.descendants)
        spikes = {str(cluster_id): encode_spike_ids(ids) for cluster_id, ids in stored.items()}
        if sum(len(entry['data']) for entry in spikes.values()) > MAX_SPIKES_CHARS:
            fields['spikes_left_out'] = True
        else:
            fields['spikes'] = spikes
        origins, self._origins = self._origins, []
        if origins:
            # The views that held a selection of spikes when the split was asked for.
            fields['origins'] = origins
        return self.journal.write(
            'split',
            deleted=list(up.deleted),
            added=self._added(sorted(sizes), sizes),
            descendants=sorted([int(old), int(new)] for old, new in up.descendants),
            **fields,
        )

    def _label(self, up, fields):
        field = up.description[len('metadata_') :]
        cluster_ids = [int(c) for c in up.metadata_changed]
        if field == 'group':
            # The group that each cluster had, for a person or a sorter may have set it.
            fields['previous'] = {str(c): self._groups.get(c) for c in cluster_ids}
            for cluster_id in cluster_ids:
                self._groups[cluster_id] = up.metadata_value
            suggestions = {}
            for cluster_id in cluster_ids[:MAX_SUGGESTIONS]:
                suggestion = self.supervisor.get_label_suggestion(cluster_id)
                if suggestion is not None:
                    suggestions[str(cluster_id)] = list(suggestion)
            if suggestions:
                # What the unit classifier suggested when the group was set.
                fields['suggestions'] = suggestions
        return self.journal.write(
            'label', field=field, cluster_ids=cluster_ids, value=up.metadata_value, **fields
        )

    def _history(self, up, kind):
        source, target = (
            (self._applied, self._undone)
            if up.history == 'undo'
            else (self._undone, self._applied)
        )
        seq = source[kind].pop() if source[kind] else None
        if seq is not None:
            target[kind].append(seq)
        fields = {'kind': kind, 'target_seq': seq, **self._running_action(spend=True)}
        if kind == 'assign':
            # The clusters that are back, and those that are gone again.
            fields['added'] = self._added(up.added, {})
            fields['deleted'] = list(up.deleted)
        else:
            cluster_ids = [int(c) for c in up.metadata_changed]
            groups = {c: self.supervisor.cluster_meta.get('group', c) for c in cluster_ids}
            self._groups.update(groups)
            fields['cluster_ids'] = cluster_ids
            fields['groups'] = {str(c): group for c, group in groups.items()}
        self._last_action = self.journal.write(up.history, **fields)
        self._last_selection = None

    @_guarded
    def _on_saved(self, sender):
        if self.supervisor is None or sender is not self.supervisor:
            return
        self.journal.write('save')
