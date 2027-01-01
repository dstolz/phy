"""What a person did to a sorted dataset, from the files that a curation leaves behind.

Two sources, which `reconcile` compares:

- the saved state: the cluster of every spike before (`spike_templates`) and after
  (`spike_clusters`) the curation, and the group of every cluster. `derive_truth` reads
  merges, splits and labels from them. It needs no log, and cannot tell in which order or how
  the changes were made.
- the dataset's `phy.log`: the actions in order, with their time. `parse_phy_log` reads them.
  The log does not say which spikes a split took.

Pure NumPy and standard library: no Qt and no files. `phy/apps/_curation_replay.py` reads
the datasets and writes the results.

"""

import ast
import re
from datetime import datetime, timezone

import numpy as np

# A final cluster is a merge when it holds at least this fraction of each of several initial
# clusters.
MERGE_FRACTION = 0.9
# An initial cluster is split when several of its parts are each at least this large. Smaller
# parts are spikes trimmed from a cluster that otherwise stays whole.
MIN_PART_SPIKES = 20
MIN_PART_FRACTION = 0.01
# Longest time between two log lines that counts as work, in seconds: a longer gap is a break.
EFFORT_CAP = 120.0
# Largest number of clusters shown together whose pairs count as compared with each other.
MAX_SHOWN = 6

GROUPS = ('good', 'mua', 'noise')
REPLAY_SCHEMA_VERSION = 1

# Thresholds that `truth_sensitivity` tries, to show how much the counts depend on them.
SENSITIVITY_GRID = {
    'merge_fraction': (0.8, 0.9, 0.95),
    'min_part': ((1, 0.0), (20, 0.01), (50, 0.05)),
}


def _group(value):
    """A group as saved, with every way of saying `no group` as None."""
    if value is None:
        return None
    value = str(value)
    return None if value in ('', 'None', 'unsorted') else value


def _as_ids(array):
    return np.ascontiguousarray(np.asarray(array).ravel(), dtype=np.int64)


# ------------------------------------------------------------------------------
# Ground truth from the saved state
# ------------------------------------------------------------------------------


def spike_contingency(initial, final):
    """Count the spikes of every pair (initial cluster, final cluster) that has some.

    Returns
    -------
    initial_ids, final_ids, counts : arrays
        One entry per pair, sorted by initial then final cluster.

    """
    initial, final = _as_ids(initial), _as_ids(final)
    if initial.shape != final.shape:
        raise ValueError(
            f'The initial and final clusters describe {len(initial)} and {len(final)} spikes.'
        )
    if not len(initial):
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    if initial.min() < 0 or final.min() < 0:
        raise ValueError('Cluster ids must not be negative.')
    base = int(final.max()) + 1
    keys, counts = np.unique(initial * base + final, return_counts=True)
    return keys // base, keys % base, counts.astype(np.int64)


def _tables(initial, final):
    """Return the parts of every initial cluster and the sources of every final cluster."""
    parts, sources = {}, {}
    for i, f, n in zip(*(a.tolist() for a in spike_contingency(initial, final))):
        parts.setdefault(i, []).append((f, n))
        sources.setdefault(f, []).append((i, n))
    for table in (parts, sources):
        for rows in table.values():
            # Largest first; ties by id, so that the result does not depend on the order.
            rows.sort(key=lambda row: (-row[1], row[0]))
    return parts, sources


def _classify(parts, sources, merge_fraction, min_part_spikes, min_part_fraction):
    """Return the merge of every merged final cluster, and the initial clusters that were
    split into several large parts."""
    n_initial = {i: sum(n for _, n in rows) for i, rows in parts.items()}
    merges = {}
    for f, rows in sources.items():
        members = [(i, n) for i, n in rows if n >= merge_fraction * n_initial[i]]
        if len(members) >= 2:
            merges[f] = members
    major = set()
    for i, rows in parts.items():
        smallest = max(min_part_spikes, min_part_fraction * n_initial[i])
        if sum(n >= smallest for _, n in rows) >= 2:
            major.add(i)
    return n_initial, merges, major


def derive_truth(
    spike_templates,
    spike_clusters,
    groups=None,
    sorter_labels=None,
    merge_fraction=MERGE_FRACTION,
    min_part_spikes=MIN_PART_SPIKES,
    min_part_fraction=MIN_PART_FRACTION,
):
    """Return what a curation changed, from the cluster of every spike before and after it.

    Parameters
    ----------
    spike_templates : array
        The cluster of every spike as the sorter left it.
    spike_clusters : array
        The cluster of every spike as it was last saved.
    groups : dict
        The saved group of the final clusters.
    sorter_labels : dict
        The sorter's own label of the initial clusters, such as `KSLabel`.

    Returns
    -------
    truth : dict
        `initial_units`, `final_units`, `merges`, `splits` and `counts`, ready for JSON.

        - A merge is a final cluster that holds at least `merge_fraction` of each of two or
          more initial clusters.
        - A split is an initial cluster whose spikes went to several final clusters. It is
          `major` when two or more of the parts are each at least `min_part_spikes` spikes
          and `min_part_fraction` of the cluster; otherwise spikes were only trimmed from it.
    split_spikes : dict
        For every split, the spikes of each part but the largest, under the key
        `<initial id>_<final id>`.

    """
    initial, final = _as_ids(spike_templates), _as_ids(spike_clusters)
    groups = {int(c): _group(v) for c, v in (groups or {}).items()}
    sorter_labels = {int(c): v for c, v in (sorter_labels or {}).items()}
    parts, sources = _tables(initial, final)
    n_initial, merges, major = _classify(
        parts, sources, merge_fraction, min_part_spikes, min_part_fraction
    )
    merged = {i: f for f, members in merges.items() for i, _ in members}

    initial_units = []
    for i in sorted(parts):
        final_id, n_main = parts[i][0]
        label = sorter_labels.get(i)
        initial_units.append(
            {
                'id': i,
                'n_spikes': n_initial[i],
                # The final cluster with most of its spikes, and that cluster's group.
                'final_id': final_id,
                'fraction_in_final': round(n_main / n_initial[i], 6),
                'group': groups.get(final_id),
                'sorter_label': None if label is None else str(label),
                'merged': merged.get(i) == final_id,
                'split': i in major,
                'trimmed': len(parts[i]) > 1 and i not in major,
            }
        )
    final_units = [
        {
            'id': f,
            'n_spikes': sum(n for _, n in sources[f]),
            'group': groups.get(f),
            'sources': [[i, n] for i, n in sources[f]],
        }
        for f in sorted(sources)
    ]
    merge_list = [
        {
            'final_id': f,
            'group': groups.get(f),
            'initial_ids': [i for i, _ in merges[f]],
            'n_spikes': [n for _, n in merges[f]],
        }
        for f in sorted(merges)
    ]
    split_list = [
        {
            'initial_id': i,
            'n_spikes': n_initial[i],
            'major': i in major,
            'parts': [{'final_id': f, 'n_spikes': n, 'group': groups.get(f)} for f, n in parts[i]],
        }
        for i in sorted(parts)
        if len(parts[i]) > 1
    ]

    split_spikes = {}
    if split_list:
        order = np.argsort(initial, kind='stable')
        sorted_initial = initial[order]
        for split in split_list:
            i = split['initial_id']
            lo, hi = np.searchsorted(sorted_initial, [i, i + 1])
            spike_ids = order[lo:hi]
            destinations = final[spike_ids]
            for part in split['parts'][1:]:
                split_spikes[f'{i}_{part["final_id"]}'] = spike_ids[
                    destinations == part['final_id']
                ]

    group_counts = dict.fromkeys((*GROUPS, 'other'), 0)
    for unit in final_units:
        group_counts[unit['group'] if unit['group'] in GROUPS else 'other'] += 1
    truth = {
        'parameters': {
            'merge_fraction': merge_fraction,
            'min_part_spikes': min_part_spikes,
            'min_part_fraction': min_part_fraction,
        },
        'initial_units': initial_units,
        'final_units': final_units,
        'merges': merge_list,
        'splits': split_list,
        'counts': {
            'n_spikes': int(len(initial)),
            'n_initial': len(initial_units),
            'n_final': len(final_units),
            'n_unchanged': sum(
                not (u['merged'] or u['split'] or u['trimmed']) for u in initial_units
            ),
            'n_merge_groups': len(merge_list),
            'n_merged_initial': sum(u['merged'] for u in initial_units),
            'n_major_splits': len(major),
            'n_trims': sum(u['trimmed'] for u in initial_units),
            'groups': group_counts,
        },
    }
    return truth, split_spikes


def truth_sensitivity(spike_templates, spike_clusters):
    """Count the merges and the major splits for other values of the thresholds.

    Returns a list of `{merge_fraction, min_part_spikes, min_part_fraction, n_merge_groups,
    n_major_splits}`: the counts should not hang on the values chosen.

    """
    parts, sources = _tables(_as_ids(spike_templates), _as_ids(spike_clusters))
    rows = []
    for merge_fraction in SENSITIVITY_GRID['merge_fraction']:
        for min_part_spikes, min_part_fraction in SENSITIVITY_GRID['min_part']:
            _, merges, major = _classify(
                parts, sources, merge_fraction, min_part_spikes, min_part_fraction
            )
            rows.append(
                {
                    'merge_fraction': merge_fraction,
                    'min_part_spikes': min_part_spikes,
                    'min_part_fraction': min_part_fraction,
                    'n_merge_groups': len(merges),
                    'n_major_splits': len(major),
                }
            )
    return rows


# ------------------------------------------------------------------------------
# Actions from the log
# ------------------------------------------------------------------------------

# `2026-12-23T18:48:06.385Z [INFO] phy.cluster.supervisor: message`
_DATED_LINE = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\.(\d{3})Z \[(\w+)\] ([\w.]+): (.*)$')
# `15:11:51.200 [D] context:80           message`, inside color codes, as phy wrote its log
# before it dated the lines. Every line is there twice.
_TIMED_LINE = re.compile(
    r'^(?:\x1b\[[0-9;]*m)*(\d\d):(\d\d):(\d\d)\.(\d{3}) \[(\w)\] ([\w.]+):\d+\s+(.*?)'
    r'(?:\x1b\[[0-9;]*m)*\s*$'
)

_MERGE = re.compile(r'^Merge clusters ([\d, ]+) to (\d+)\.')
_ASSIGN = re.compile(r'^Assigned (\d+) spikes\.')
_LABEL = re.compile(r'^Change metadata_(\w+) for clusters ([\d, ]+) to (.*)\.$')
_HISTORY = re.compile(r'^(Undo|Redo) (cluster assign|move)\.')
_SELECT = re.compile(r'^(Similar clusters|Clusters) selected: \[(.*)\] \((.*)\)')
_MOVE = re.compile(r'^Move \[(.*)\] to (\w+)\.')
_BOX_SPLIT = re.compile(
    r'^Waveform box split: (\d+) of (\d+) spikes of cluster (\d+) pass through (\d+) box'
)
_TRIM = re.compile(
    r'^Moved (\d+) spikes? (.*) from (\d+) clusters? to the new noise cluster (\d+)'
)
_ACCEPT = re.compile(r'^Accepted (\d+) suggestions? with confidence >= (\S+)')
_LASSO = re.compile(r'^Lasso has (\d+) points')
_SESSION_ID = re.compile(r"'session_id': '([0-9a-fA-F-]+)'")
# A Python string, as `repr` writes it.
_SESSION_PATH = re.compile(r"""'dataset_path': ('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""")
_NUMPY_INT = re.compile(r'np\.\w+\((-?\d+)\)')

# How long after its hint a split still takes the method of the hint, in seconds.
_HINT_WINDOW = 2.0
_TRIM_WINDOW = 5.0
# A change of group this soon after a split, or an undo this soon after another one, belongs
# to the same action.
_SAME_ACTION = 1.0


def _ids(text):
    """The cluster ids of a logged list, which may hold `np.int32(26)`."""
    return [int(x) for x in re.findall(r'-?\d+', _NUMPY_INT.sub(r'\1', text))]


def _session_path(message):
    """The dataset directory that the line of the start of a session gives, or None."""
    found = _SESSION_PATH.search(message)
    return ast.literal_eval(found.group(1)) if found else None


def _utc_seconds(text, milliseconds):
    moment = datetime.strptime(text, '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc)
    return moment.timestamp() + int(milliseconds) / 1000


class _LogReplay:
    """The state of `parse_phy_log` while it reads a log."""

    def __init__(self, effort_cap):
        self.effort_cap = effort_cap
        self.sessions = []
        self.events = []
        self.session = None
        self._start_session_state()

    def _start_session_state(self):
        self.last_t = None
        self.day_offset = 0.0
        self.since_action = 0.0
        self.applied = {'assign': [], 'meta': []}
        self.undone = {'assign': [], 'meta': []}
        self.selected = []
        self.similar = []
        self.box_hint = None
        self.lasso = False
        self.move_hint = None
        self.last_split = None
        self.last_history = None
        self.last_accept = None

    def start_session(self, dated, session_id=None, dataset_path=None):
        self.session = {
            'index': len(self.sessions),
            'session_id': session_id,
            # Where the session says that its dataset is: see `drop_foreign_sessions`.
            'dataset_path': dataset_path,
            'time_base': 'utc' if dated else 'time_of_day',
            't_start': None,
            't_end': None,
            'n_lines': 0,
            'active_s': 0.0,
            'has_cache': False,
            'n_events': 0,
        }
        self.sessions.append(self.session)
        self._start_session_state()

    def tick(self, t):
        """Count the time since the previous line of the session, and return the time of this
        line. The older lines only have a time of day."""
        session = self.session
        if session['time_base'] == 'time_of_day':
            t += self.day_offset
            if self.last_t is not None and t < self.last_t - 1.0:
                # Past midnight.
                self.day_offset += 86400.0
                t += 86400.0
        if self.last_t is not None and t > self.last_t:
            worked = min(t - self.last_t, self.effort_cap)
            self.since_action += worked
            session['active_s'] += worked
        self.last_t = t if self.last_t is None else max(t, self.last_t)
        if session['t_start'] is None:
            session['t_start'] = t
        session['t_end'] = self.last_t
        session['n_lines'] += 1
        return t

    def add(self, t, event_type, action=False, **fields):
        event = {'seq': len(self.events), 'session': self.session['index'], 't': round(t, 3)}
        event['type'] = event_type
        event.update(fields)
        if action:
            event['effort_s'] = round(self.since_action, 3)
            self.since_action = 0.0
        self.events.append(event)
        self.session['n_events'] += 1
        return event

    def new_action(self, kind, event):
        """A new action can be undone, and nothing undone before it can be redone."""
        self.applied[kind].append(event)
        for stack in self.undone.values():
            stack.clear()


def parse_phy_log(lines, effort_cap=EFFORT_CAP):
    """Return the curation actions that a dataset's `phy.log` records, in order.

    Parameters
    ----------
    lines : iterable of str
        The lines of the log. Both formats that phy has written are read: lines dated in UTC,
        and the older lines with a time of day, which the log holds twice.
    effort_cap : float
        Longest time between two lines that counts as work, in seconds.

    Returns
    -------
    parsed : dict
        `sessions`, `events`, and the numbers of lines read, repeated and not understood.

        An event has `seq`, `session`, `t` (seconds: since 1970 in UTC, or since midnight for
        the older lines) and `type`:

        - `select`, `select_similar`: `cluster_ids`.
        - `label`: `field`, `cluster_ids`, `value`, and `part_of` when a split or an
          acceptance of suggestions made the change.
        - `merge`: `deleted`, `added`.
        - `split`: `n_spikes` of the clusters concerned (not of the spikes taken),
          `cluster_ids` selected then, and `method` when the log shows it.
        - `undo`, `redo`: `kind` (`assign` or `meta`) and `target`, the `seq` of the action.
        - `accept_suggestions`: `n`, `threshold`.

        An action that was undone and not redone has `undone: True`. The actions of a person
        have `effort_s`: the time worked since the previous action, where a gap between two
        lines counts for at most `effort_cap`.

    """
    replay = _LogReplay(effort_cap)
    n_lines = n_repeated = n_unparsed = 0
    previous = None
    for raw in lines:
        raw = raw.rstrip('\r\n')
        if not raw:
            continue
        n_lines += 1
        if raw == previous:
            n_repeated += 1
            continue
        previous = raw

        match = _DATED_LINE.match(raw)
        if match:
            dated = True
            t = _utc_seconds(match.group(1), match.group(2))
            message = match.group(5)
        else:
            match = _TIMED_LINE.match(raw)
            if not match:
                # The following lines of a message, such as a traceback.
                n_unparsed += 1
                continue
            dated = False
            hours, minutes, seconds, milliseconds = map(int, match.group(1, 2, 3, 4))
            t = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000
            message = match.group(7)

        session = replay.session
        base = 'utc' if dated else 'time_of_day'
        if message.startswith('Starting Template GUI'):
            replay.start_session(dated)
        elif message.startswith('Curation session started'):
            found = _SESSION_ID.search(message)
            session_id = found.group(1) if found else None
            dataset_path = _session_path(message)
            if (
                session is not None
                and session['time_base'] == base
                and session['session_id'] is None
                and not session['n_events']
                and not session['has_cache']
            ):
                session['session_id'] = session_id
                session['dataset_path'] = dataset_path
            else:
                replay.start_session(dated, session_id, dataset_path)
        elif message.startswith('Initialize joblib cache dir'):
            # Every curation session creates its cache once, whatever the log format.
            if session is None or session['time_base'] != base or session['has_cache']:
                replay.start_session(dated)
            replay.session['has_cache'] = True
        elif session is None or session['time_base'] != base:
            replay.start_session(dated)

        t = replay.tick(t)
        _read_message(replay, t, message)

    sessions = [
        {
            key: (round(value, 3) if isinstance(value, float) else value)
            for key, value in session.items()
            if key not in ('has_cache',)
        }
        for session in replay.sessions
    ]
    return {
        'sessions': sessions,
        'events': replay.events,
        'n_lines': n_lines,
        'n_repeated_lines': n_repeated,
        'n_unparsed_lines': n_unparsed,
        'effort_cap': effort_cap,
    }


def _read_message(replay, t, message):
    """Add the event of one log message, if it has one."""
    match = _SELECT.match(message)
    if match:
        ids = _ids(match.group(2))
        if match.group(1) == 'Clusters':
            replay.selected, replay.similar = ids, []
            replay.lasso = False
            replay.add(t, 'select', cluster_ids=ids)
        else:
            replay.similar = ids
            replay.add(t, 'select_similar', cluster_ids=ids)
        return

    match = _MOVE.match(message)
    if match:
        # The request of a person, which the change of group follows.
        replay.move_hint = (t, _ids(match.group(1)), match.group(2))
        return

    match = _LABEL.match(message)
    if match:
        ids = _ids(match.group(2))
        value = match.group(3)
        part_of = None
        hint, replay.move_hint = replay.move_hint, None
        requested = hint is not None and t - hint[0] <= _SAME_ACTION and hint[1] == ids
        if not requested:
            if replay.last_accept is not None and abs(t - replay.last_accept) <= _SAME_ACTION:
                part_of = 'accept_suggestions'
            elif replay.last_split is not None and t - replay.last_split['t'] <= _SAME_ACTION:
                part_of = 'split'
        event = replay.add(
            t,
            'label',
            action=part_of is None,
            field=match.group(1),
            cluster_ids=ids,
            value=None if value == 'None' else value,
        )
        if part_of:
            event['part_of'] = part_of
        replay.new_action('meta', event)
        return

    match = _MERGE.match(message)
    if match:
        event = replay.add(
            t, 'merge', action=True, deleted=_ids(match.group(1)), added=int(match.group(2))
        )
        replay.new_action('assign', event)
        return

    match = _BOX_SPLIT.match(message)
    if match:
        n_taken, n_total, cluster_id, n_boxes = map(int, match.groups())
        replay.box_hint = (
            t,
            {
                'method': 'waveform_box',
                'n_taken': n_taken,
                'n_cluster_spikes': n_total,
                'cluster_ids': [cluster_id],
                'n_boxes': n_boxes,
            },
        )
        return

    match = _LASSO.match(message)
    if match:
        replay.lasso = int(match.group(1)) >= 3
        return

    match = _ASSIGN.match(message)
    if match:
        fields = {'cluster_ids': list(dict.fromkeys(replay.selected + replay.similar))}
        hint, replay.box_hint = replay.box_hint, None
        if hint is not None and t - hint[0] <= _HINT_WINDOW:
            fields.update(hint[1])
        elif replay.lasso:
            fields['method'] = 'lasso'
        replay.lasso = False
        event = replay.add(t, 'split', action=True, n_spikes=int(match.group(1)), **fields)
        replay.new_action('assign', event)
        replay.last_split = event
        return

    match = _TRIM.match(message)
    if match:
        split = replay.last_split
        if split is not None and t - split['t'] <= _TRIM_WINDOW:
            split.update(
                method='trim_rule',
                n_taken=int(match.group(1)),
                condition=match.group(2),
                new_cluster=int(match.group(4)),
            )
        return

    match = _ACCEPT.match(message)
    if match:
        replay.last_accept = t
        try:
            threshold = float(match.group(2))
        except ValueError:
            threshold = None
        replay.add(
            t, 'accept_suggestions', action=True, n=int(match.group(1)), threshold=threshold
        )
        return

    match = _HISTORY.match(message)
    if match:
        direction = match.group(1).lower()
        kind = 'assign' if match.group(2) == 'cluster assign' else 'meta'
        source, target = (
            (replay.applied, replay.undone)
            if direction == 'undo'
            else (replay.undone, replay.applied)
        )
        action = source[kind].pop() if source[kind] else None
        if action is not None:
            target[kind].append(action)
            if direction == 'undo':
                action['undone'] = True
            else:
                action.pop('undone', None)
        # One undo of a split that also set a group is logged once for each.
        last = replay.last_history
        same = last is not None and last[1] == direction and t - last[0] <= _SAME_ACTION
        event = replay.add(
            t,
            direction,
            action=not same,
            kind=kind,
            target=None if action is None else action['seq'],
        )
        if same:
            event['part_of'] = direction
        replay.last_history = (t, direction)


# ------------------------------------------------------------------------------
# Actions from the journal
# ------------------------------------------------------------------------------

# The actions of the supervisor that change the group of the cluster that they make.
_SPLIT_ACTIONS_WITH_GROUP = ('split_good', 'split_noise')
_BULK_ACCEPTANCE = 'accept_suggestions_above'


def _iso_seconds(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00')).timestamp()


def _parse_journal_session(index, events, out, effort_cap):
    """Add the events of one session of a journal to `out`, and return the session."""
    events = sorted(events, key=lambda e: e['seq'])
    requests = {e['seq']: e for e in events if e['type'] == 'action_requested'}
    session = {
        'index': index,
        'session_id': events[0].get('session_id'),
        'time_base': 'utc',
        't_start': None,
        't_end': None,
        'n_lines': len(events),
        'active_s': 0.0,
        'n_events': 0,
        'source': 'journal',
        'dataset_id': None,
    }
    seqs = {}
    since_action = 0.0
    last_t = None
    last_split = None
    accepted = set()
    first = len(out)
    # The number of events of the session when it was last saved.
    saved, n_saves = first, 0

    def add(journal_event, t, event_type, by_person=False, **fields):
        nonlocal since_action
        event = {'seq': len(out), 'session': index, 't': round(t, 3), 'type': event_type}
        event.update(fields)
        actor = journal_event.get('actor', 'user')
        if actor != 'user':
            event['actor'] = actor
        elif by_person:
            event['effort_s'] = round(since_action, 3)
            since_action = 0.0
        out.append(event)
        session['n_events'] += 1
        return event

    for journal_event in events:
        t = _iso_seconds(journal_event['t'])
        if last_t is not None and t > last_t:
            worked = min(t - last_t, effort_cap)
            since_action += worked
            session['active_s'] += worked
        last_t = t if last_t is None else max(t, last_t)
        if session['t_start'] is None:
            session['t_start'] = round(t, 3)
        session['t_end'] = round(last_t, 3)

        kind = journal_event['type']
        action_name = journal_event.get('action')
        extra = {'action': action_name} if action_name else {}
        if kind == 'session_start':
            session['dataset_id'] = journal_event.get('dataset_id')
        elif kind == 'save':
            saved, n_saves = len(out), n_saves + 1
        elif kind == 'select':
            # In Merge mode, the clusters shown are those staged in the Merge View.
            cluster_ids = journal_event.get('merge_ids') or journal_event['cluster_ids']
            add(journal_event, t, 'select', cluster_ids=cluster_ids, **extra)
            if journal_event.get('similar_ids'):
                add(
                    journal_event,
                    t,
                    'select_similar',
                    cluster_ids=journal_event['similar_ids'],
                )
        elif kind == 'merge':
            event = add(
                journal_event,
                t,
                'merge',
                by_person=True,
                deleted=journal_event['deleted'],
                added=journal_event['added'][0]['id'],
                **extra,
            )
            seqs[journal_event['seq']] = event
        elif kind == 'split':
            added = journal_event['added']
            fields = {
                'n_spikes': sum(part['n_spikes'] or 0 for part in added),
                'cluster_ids': journal_event['deleted'],
                'added_ids': [part['id'] for part in added],
                # The lowest id that the split used: see `mark_superseded`.
                'new_cluster': min(part['id'] for part in added),
            }
            if action_name:
                fields['method'] = action_name
            last_split = (journal_event, add(journal_event, t, 'split', by_person=True, **fields))
            seqs[journal_event['seq']] = last_split[1]
        elif kind == 'label':
            part_of = None
            if action_name == _BULK_ACCEPTANCE:
                part_of = 'accept_suggestions'
                request_seq = journal_event.get('request_seq')
                if request_seq not in accepted:
                    accepted.add(request_seq)
                    args = requests.get(request_seq, {}).get('args') or [None]
                    add(journal_event, t, 'accept_suggestions', by_person=True, threshold=args[0])
            elif (
                action_name in _SPLIT_ACTIONS_WITH_GROUP
                and last_split is not None
                and last_split[0].get('action') == action_name
                and last_split[0].get('request_seq') == journal_event.get('request_seq')
            ):
                part_of = 'split'
            event = add(
                journal_event,
                t,
                'label',
                by_person=part_of is None,
                field=journal_event['field'],
                cluster_ids=journal_event['cluster_ids'],
                value=journal_event['value'],
                **extra,
            )
            if part_of:
                event['part_of'] = part_of
            seqs[journal_event['seq']] = event
        elif kind in ('undo', 'redo'):
            target = seqs.get(journal_event.get('target_seq'))
            # One undo of a split that also set a group is one event for each.
            previous = out[-1] if out and out[-1]['session'] == index else None
            same = (
                previous is not None
                and previous['type'] == kind
                and previous.get('request_seq') == journal_event.get('request_seq')
                and journal_event.get('request_seq') is not None
            )
            event = add(
                journal_event,
                t,
                kind,
                by_person=not same,
                kind=journal_event['kind'],
                target=None if target is None else target['seq'],
            )
            if journal_event.get('request_seq') is not None:
                event['request_seq'] = journal_event['request_seq']
            if same:
                event['part_of'] = kind
        elif kind == 'note':
            target = seqs.get(journal_event.get('target_seq'))
            if target is not None:
                target['note'] = journal_event.get('text')
    session['active_s'] = round(session['active_s'], 3)
    # The journal has the saves in their place among the actions: no clock is needed to tell
    # what a save kept.
    session['n_saves'] = n_saves
    for event in out[saved:]:
        event['persisted'] = False
    return session


def parse_journal(journal_events, effort_cap=EFFORT_CAP):
    """Return the events of a curation journal (`phy/cluster/_journal.py`) as `parse_phy_log`
    returns those of a log, so that the same functions read both.

    The journal says more than the log, and the events keep it: a split has the clusters
    that it replaced (`cluster_ids`) and made (`added_ids`), a selection that phy made by
    itself after an action has that `action`, and an event that an automation made has its
    `actor` and no `effort_s`. A session has the `dataset_id` that it was made on.

    """
    by_session = {}
    for event in journal_events:
        by_session.setdefault(event.get('session_id'), []).append(event)
    ordered = sorted(
        by_session.values(), key=lambda events: min(_iso_seconds(e['t']) for e in events)
    )

    out = []
    sessions = [
        _parse_journal_session(index, events, out, effort_cap)
        for index, events in enumerate(ordered)
    ]
    for event in out:
        if event['type'] in ('undo', 'redo'):
            event.pop('request_seq', None)
    _mark_undone(out)
    return {
        'sessions': sessions,
        'events': out,
        'n_lines': len(journal_events),
        'n_repeated_lines': 0,
        'n_unparsed_lines': 0,
        'effort_cap': effort_cap,
    }


def _mark_undone(events):
    """Set `undone` on the actions that were undone and not redone, in place.

    An undo or a redo that no save kept changed nothing in the saved dataset: an action that
    was saved, and undone afterwards without saving, is still there. Call this once the events
    that no save kept are marked.

    """
    by_seq = {event['seq']: event for event in events}
    for event in events:
        event.pop('undone', None)
    for event in events:
        if event['type'] not in ('undo', 'redo') or event.get('target') is None:
            continue
        action = by_seq[event['target']]
        if event.get('persisted') is False and action.get('persisted') is not False:
            continue
        if event['type'] == 'undo':
            action['undone'] = True
        else:
            action.pop('undone', None)


def _same_path_key(path):
    return str(path).replace('\\', '/').rstrip('/').casefold()


def drop_foreign_sessions(parsed, dataset_path, own_sessions=(), own_paths=()):
    """Leave out the sessions of other datasets that a log holds.

    phy wrote every dataset that a process opened after this one to the log of this one too.
    Such a session says in which directory its dataset is. The directory of a dataset can be
    moved, renamed or reached by another path, so a session is left out only when nothing
    shows that it is one of this dataset.

    Parameters
    ----------
    parsed : dict
        The result of `parse_phy_log`, which is not changed.
    dataset_path : str or Path
        The directory of the dataset now.
    own_sessions : iterable
        Identifiers of sessions known to be of this dataset: those in its curation history
        and in its journal, which no other dataset writes to.
    own_paths : iterable
        Other directories known to have held this dataset.

    Returns
    -------
    parsed : dict
        The same without the sessions of other datasets, with `n_foreign_sessions`.

    """
    own_sessions = set(own_sessions)
    paths = {_same_path_key(path) for path in (dataset_path, *own_paths)}
    located = [session for session in parsed['sessions'] if session.get('dataset_path')]
    # The dataset itself started its log: the first session that says where it is is its own.
    paths.update(
        _same_path_key(session['dataset_path'])
        for k, session in enumerate(located)
        if k == 0 or session['session_id'] in own_sessions
    )
    foreign = {
        session['index']
        for session in located
        if session['session_id'] not in own_sessions
        and _same_path_key(session['dataset_path']) not in paths
    }
    sessions = [session for session in parsed['sessions'] if session['index'] not in foreign]
    new_index = {session['index']: index for index, session in enumerate(sessions)}
    kept = [event for event in parsed['events'] if event['session'] in new_index]
    new_seq = {event['seq']: seq for seq, event in enumerate(kept)}
    events = [
        {**event, 'seq': new_seq[event['seq']], 'session': new_index[event['session']]}
        for event in kept
    ]
    for event in events:
        if event.get('target') is not None:
            # An action and its undo are in the same session.
            event['target'] = new_seq[event['target']]
    return {
        **parsed,
        'sessions': [{**session, 'index': new_index[session['index']]} for session in sessions],
        'events': events,
        'n_foreign_sessions': len(foreign),
    }


def merge_parsed(from_log, from_journal):
    """Return the sessions of a log and of a journal as one history.

    A session that the journal has is taken from it, and not from the log, which says less of
    the same actions. The sessions of the log that only have a time of day are the oldest.

    """
    in_journal = {session['session_id'] for session in from_journal['sessions']}
    chosen = [
        (parsed, session)
        for parsed in (from_log, from_journal)
        for session in parsed['sessions']
        if parsed is from_journal or session['session_id'] not in in_journal
    ]
    chosen.sort(
        key=lambda item: (
            item[1]['time_base'] == 'utc',
            item[1]['t_start'] if item[1]['time_base'] == 'utc' else item[1]['index'],
        )
    )
    sessions, events = [], []
    for parsed, session in chosen:
        new_seq = {}
        index = len(sessions)
        for event in parsed['events']:
            if event['session'] != session['index']:
                continue
            new_seq[event['seq']] = len(events)
            events.append({**event, 'seq': len(events), 'session': index})
        for event in events[len(events) - len(new_seq) :]:
            if event.get('target') is not None:
                event['target'] = new_seq.get(event['target'])
        sessions.append({**session, 'index': index})
    return {
        'sessions': sessions,
        'events': events,
        'n_lines': from_log['n_lines'] + from_journal['n_lines'],
        'n_repeated_lines': from_log['n_repeated_lines'],
        'n_unparsed_lines': from_log['n_unparsed_lines'],
        'effort_cap': from_log.get('effort_cap', EFFORT_CAP),
    }


def mark_persisted(parsed, saves):
    """Mark the events that no save kept.

    Parameters
    ----------
    parsed : dict
        The result of `parse_phy_log`, changed in place.
    saves : list
        Pairs `(session_id, time)` of the saves of the dataset, the time in seconds since 1970.

    A session that has an identifier wrote every one of its saves to the curation history:
    its events after its last save, or all of them if it never saved, get `persisted: False`.
    Nothing is known about the older sessions, whose events are left as they are, and the
    sessions read from the journal are marked already, by `parse_journal`. An action that a
    save kept is then `undone` only if a save kept its undo too.

    """
    last_save = {}
    n_saves = {}
    for session_id, t in saves:
        last_save[session_id] = max(t, last_save.get(session_id, t))
        n_saves[session_id] = n_saves.get(session_id, 0) + 1
    by_index = {}
    for session in parsed['sessions']:
        session_id = session['session_id']
        if session_id is not None and session.get('source') != 'journal':
            session['n_saves'] = n_saves.get(session_id, 0)
            # The save is recorded a moment after the last action that it holds.
            by_index[session['index']] = last_save.get(session_id)
    for event in parsed['events']:
        if event['session'] in by_index:
            limit = by_index[event['session']]
            if limit is None or event['t'] > limit + 1.0:
                event['persisted'] = False
    _mark_undone(parsed['events'])
    return parsed


def mark_superseded(parsed, dataset_id=None):
    """Mark the events of the sessions that came before the dataset was started over.

    phy never gives the id of a cluster to another one, and remembers the last id between
    sessions. A merge or a trim that makes a cluster with an id that the log already showed
    therefore means that the files of the dataset were replaced in between, by sorting the
    recording again or by restoring the sorter's output: the earlier sessions are about
    clusters that no longer exist. Their events get `persisted: False` and `superseded: True`.

    The last id is remembered in the cache of the dataset, and is the highest id of the saved
    clusters once the cache was cleared. phy then gives again the ids of the clusters that were
    not saved, of actions that were undone or that no save kept: those ids prove nothing.

    A session of the journal says on which dataset it was made: with `dataset_id`, the
    identifier of the dataset as it is now, a session made on another one is superseded too,
    with every session before it.

    Returns the dict given, changed in place, with `n_resets`.

    """
    highest = -1
    # Whether the clusters shown may be those of an action that is not in the saved dataset.
    unsaved = False
    resets = []
    session_index = None
    for event in parsed['events']:
        if event['session'] != session_index:
            # A new session shows the saved clusters.
            session_index, unsaved = event['session'], False
        made = event.get('added') if event['type'] == 'merge' else event.get('new_cluster')
        if made is not None and made <= highest:
            resets.append(event['session'])
            highest, unsaved = -1, False
        kind, kept = event['type'], _kept(event)
        if not unsaved or (kept and kind in ('label', 'merge', 'split')):
            highest = max([highest, *event.get('cluster_ids', ()), *event.get('deleted', ())])
        if kind in ('merge', 'split'):
            # A saved one replaces what was shown of an action that is not.
            unsaved = not kept
        if kept and made is not None:
            # Every id given before is lower.
            highest = max(highest, made)
    first_live = max(resets, default=0)
    if dataset_id is not None:
        for session in parsed['sessions']:
            if session.get('dataset_id') not in (None, dataset_id):
                resets.append(session['index'] + 1)
                first_live = max(first_live, session['index'] + 1)
    for session in parsed['sessions']:
        session['superseded'] = session['index'] < first_live
    for event in parsed['events']:
        if event['session'] < first_live:
            event['persisted'] = False
            event['superseded'] = True
    parsed['n_resets'] = len(resets)
    return parsed


def _kept(event):
    """Whether the saved dataset should show the action."""
    return not event.get('undone') and event.get('persisted') is not False


# ------------------------------------------------------------------------------
# Comparison of the two
# ------------------------------------------------------------------------------


def confirm_groups(parsed, truth):
    """Mark the clusters whose saved group a person set, as far as the actions show.

    A sorter gives every cluster a group before anyone looks at it, and a cluster that nobody
    touched keeps it: its saved group is then no decision of a person, and an automation that
    disagrees with it is not shown to be wrong. A saved group is confirmed when the last
    action that a save kept set it: a change of group by a person, a merge of clusters that
    had the same confirmed group, or, where the journal says which clusters a split made, a
    split of a cluster whose group was confirmed. Groups accepted in bulk from the unit
    classifier, or set by an automation, are not confirmed.

    Sets `group_confirmed` on every initial and final unit of `truth`, in place, and
    `n_groups_confirmed` in its counts. Returns `truth`.

    """
    confirmed = {}
    for event in parsed['events']:
        if not _kept(event):
            continue
        kind = event['type']
        if kind == 'label' and event['field'] == 'group':
            by_person = 'actor' not in event and event.get('part_of') != 'accept_suggestions'
            for cluster_id in event['cluster_ids']:
                if by_person:
                    confirmed[cluster_id] = _group(event['value'])
                else:
                    confirmed.pop(cluster_id, None)
        elif kind == 'merge':
            if all(cluster_id in confirmed for cluster_id in event['deleted']):
                values = {confirmed[cluster_id] for cluster_id in event['deleted']}
                if len(values) == 1:
                    confirmed[event['added']] = values.pop()
        elif kind == 'split' and 'added_ids' in event:
            parents = event['cluster_ids']
            if len(parents) == 1 and parents[0] in confirmed:
                for cluster_id in event['added_ids']:
                    confirmed[cluster_id] = confirmed[parents[0]]
    final = {}
    for unit in truth['final_units']:
        unit['group_confirmed'] = (
            unit['id'] in confirmed
            and unit['group'] is not None
            and confirmed[unit['id']] == unit['group']
        )
        final[unit['id']] = unit
    for unit in truth['initial_units']:
        unit['group_confirmed'] = final[unit['final_id']]['group_confirmed']
    truth['counts']['n_groups_confirmed'] = sum(u['group_confirmed'] for u in truth['final_units'])
    return truth


class _Units:
    """The initial clusters that a cluster id of the log stands for.

    A split gives new ids to every cluster that it takes spikes from, and the log does not say
    which. An id of the log is understood when it is an initial cluster, or a final cluster
    made of whole initial clusters; the ids that only existed in between are not.

    """

    def __init__(self, truth):
        merge_fraction = truth['parameters']['merge_fraction']
        self.initial = {unit['id']: unit for unit in truth['initial_units']}
        self.members = {}
        for unit in truth['initial_units']:
            if not unit['split'] and unit['fraction_in_final'] >= merge_fraction:
                self.members.setdefault(unit['final_id'], []).append(unit['id'])

    def resolve(self, cluster_id):
        """Return `(initial ids, final id)`, or None for a cluster that is not understood."""
        unit = self.initial.get(cluster_id)
        if unit is not None:
            return None if unit['split'] else ((cluster_id,), unit['final_id'])
        members = self.members.get(cluster_id)
        return (tuple(members), cluster_id) if members else None


def reconcile(parsed, truth, min_label_agreement=0.95):
    """Compare the actions of the log with the saved state.

    A log may not be the story of the saved state: a session was closed without saving, part
    of the log is missing, or the dataset was started over in a way that `mark_superseded`
    did not see. The saved state stays valid then, but the actions of the log cannot be
    attached to its clusters.

    Returns a dict with:

    - `labels_checked`, `labels_agree`: the final clusters whose group the log set last, and
      those whose saved group is that one.
    - `merges_truth`, `merges_logged`, `merges_confirmed`: the merges of the saved state,
      those of the log, and the saved ones that the log explains by its cluster ids. A merge
      whose clusters a split renamed before or after it cannot be confirmed.
    - `splits_truth`, `splits_logged`: the clusters that lost spikes, and the splits of the
      log. One split can take spikes from many clusters.
    - `reconciled` and, when it is False, `reasons`.

    """
    kept = [event for event in parsed['events'] if _kept(event)]
    actions = [event for event in kept if event['type'] in ('label', 'merge', 'split')]

    last_group = {}
    for event in kept:
        if event['type'] == 'label' and event['field'] == 'group':
            for cluster_id in event['cluster_ids']:
                last_group[cluster_id] = _group(event['value'])
    checked = [unit for unit in truth['final_units'] if unit['id'] in last_group]
    agree = sum(last_group[unit['id']] == unit['group'] for unit in checked)

    # The clusters that every cluster made by a merge holds.
    merge_events = [event for event in kept if event['type'] == 'merge']
    lineage = {}
    for event in merge_events:
        members = set()
        for cluster_id in event['deleted']:
            members |= lineage.get(cluster_id, {cluster_id})
        lineage[event['added']] = members
    confirmed = sum(
        merge['final_id'] in lineage
        or any(set(merge['initial_ids']) <= members for members in lineage.values())
        for merge in truth['merges']
    )

    n_split_events = sum(event['type'] == 'split' for event in kept)
    n_merges = len(truth['merges'])
    reasons = []
    if not actions:
        reasons.append('the log has no curation action that a save kept')
    if checked and agree < min_label_agreement * len(checked):
        reasons.append(
            f'the saved group differs from the last logged one for {len(checked) - agree} of '
            f'{len(checked)} clusters'
        )
    if actions and len(merge_events) < n_merges:
        reasons.append(f'the log shows {len(merge_events)} merges, and {n_merges} were saved')
    if actions and truth['splits'] and not n_split_events:
        reasons.append(f'the log shows no split, and {len(truth["splits"])} clusters lost spikes')
    return {
        'labels_checked': len(checked),
        'labels_agree': agree,
        'merges_truth': n_merges,
        'merges_logged': len(merge_events),
        'merges_confirmed': confirmed,
        'splits_truth': len(truth['splits']),
        'splits_logged': n_split_events,
        'reconciled': not reasons,
        'reasons': reasons,
    }


def compared_pairs(parsed, truth, max_shown=MAX_SHOWN):
    """Return the pairs of initial clusters that were shown together, and what became of them.

    Clusters selected together, in the cluster view and the similarity view, were compared. A
    pair that was compared and ended in two final clusters is a decision not to merge, which
    the saved state alone does not record: every pair of clusters is unmerged there, whether
    someone looked at it or not.

    Only the selections that a save kept are read, among at most `max_shown` clusters shown at
    once, and only the clusters that `_Units` understands. A final cluster made of several
    initial clusters stands for each of them. The log has the selections of a person, not the
    clusters that phy selects by itself after an action: the pairs are fewer than those seen.

    Returns
    -------
    pairs : list
        `{unit_ids, n_shown, shown_s, merged}`, longest shown first, in initial cluster ids.

    """
    cap = parsed.get('effort_cap', EFFORT_CAP)
    units = _Units(truth)
    shown = {}

    def close(pair_set, since, until):
        seconds = 0.0 if since is None else min(max(until - since, 0.0), cap)
        for pair in pair_set:
            entry = shown.setdefault(pair, [0, 0.0])
            entry[0] += 1
            entry[1] += seconds

    def pairs_of(cluster_ids):
        resolved = [units.resolve(c) for c in dict.fromkeys(cluster_ids)]
        resolved = [r for r in resolved if r is not None]
        out = set()
        for k, (members_a, final_a) in enumerate(resolved):
            for members_b, final_b in resolved[k + 1 :]:
                if final_a == final_b and (len(members_a) > 1 or len(members_b) > 1):
                    # The same merged cluster, shown after its merge.
                    continue
                for a in members_a:
                    for b in members_b:
                        if a != b:
                            out.add((min(a, b), max(a, b), final_a == final_b))
        return out

    session = None
    selected, similar, current, since = [], [], (), None
    for event in parsed['events']:
        if event.get('persisted') is False:
            continue
        if event['session'] != session:
            close(current, since, since if since is not None else 0.0)
            session, selected, similar, current, since = event['session'], [], [], (), None
        if event['type'] == 'select':
            selected, similar = event['cluster_ids'], []
        elif event['type'] == 'select_similar':
            similar = event['cluster_ids']
        elif 'effort_s' in event:
            # phy selects other clusters after an action, and the log does not say which.
            close(current, since, event['t'])
            selected, similar, current, since = [], [], (), None
            continue
        else:
            continue
        close(current, since, event['t'])
        ids = list(dict.fromkeys([*selected, *similar]))
        current = pairs_of(ids) if 2 <= len(ids) <= max_shown else ()
        since = event['t']
    close(current, since, since if since is not None else 0.0)

    pairs = [
        {'unit_ids': [a, b], 'n_shown': n_shown, 'shown_s': round(seconds, 3), 'merged': merged}
        for (a, b, merged), (n_shown, seconds) in shown.items()
    ]
    pairs.sort(key=lambda pair: (-pair['shown_s'], pair['unit_ids']))
    return pairs


def effort_summary(parsed):
    """Return the number of actions of a person and the time worked on them, by category.

    The categories are the groups (`noise`, `good`, `mua`, `unsorted`), `label` for another
    label, `merge`, `split`, `undo` (with redo) and `accept_suggestions`. The time of an
    action is the time worked since the previous one. `n_undone` counts the actions that
    were undone, as saved, which are part of the work all the same.

    """
    categories = {}

    def entry(name):
        return categories.setdefault(name, {'n': 0, 'seconds': 0.0, 'n_undone': 0})

    for event in parsed['events']:
        if 'effort_s' not in event:
            continue
        kind = event['type']
        if kind == 'label':
            name = (_group(event['value']) or 'unsorted') if event['field'] == 'group' else 'label'
        elif kind in ('undo', 'redo'):
            name = 'undo'
        else:
            name = kind
        row = entry(name)
        row['n'] += 1
        row['seconds'] += event['effort_s']
        row['n_undone'] += bool(event.get('undone'))
    for row in categories.values():
        row['seconds'] = round(row['seconds'], 3)
    active = sum(session['active_s'] for session in parsed['sessions'])
    attributed = sum(row['seconds'] for row in categories.values())
    return {
        'categories': dict(sorted(categories.items())),
        'n_sessions': len(parsed['sessions']),
        'active_s': round(active, 3),
        # Time worked after the last action of a session: looking, with no decision logged.
        'unattributed_s': round(max(active - attributed, 0.0), 3),
    }
