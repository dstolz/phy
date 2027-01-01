"""Regression tests of the clustering, its caches, the undo stacks and the curation journal."""

import numpy as np
from numpy.testing import assert_array_equal as ae
from phylib.utils import Bunch, connect, unconnect
from pytest import fixture, mark, raises

from phy.utils.context import Context

from .._curation_replay import parse_journal
from .._history import GlobalHistory, History
from .._journal import CurationJournal, JournalRecorder, read_journal, replay_journal
from .._propositions import PropositionStatus
from ..clustering import Clustering
from ..supervisor import Supervisor
from .test_supervisor import (
    _proposition_supervisor,
    _select,
    gui,  # noqa: F401
    supervisor,  # noqa: F401
)

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


def _assert_coherent(clustering):
    """`spikes_per_cluster` and `cluster_ids` are those of `spike_clusters`."""
    spike_clusters = clustering.spike_clusters
    ae(clustering.cluster_ids, np.unique(spike_clusters))
    assert set(clustering.spikes_per_cluster) == set(np.unique(spike_clusters).tolist())
    for cluster_id, spike_ids in clustering.spikes_per_cluster.items():
        ae(spike_ids, np.flatnonzero(spike_clusters == cluster_id))


def _groups(supervisor):  # noqa: F811
    meta, clustering = supervisor.cluster_meta, supervisor.clustering
    return {int(c): meta.get('group', c) for c in clustering.cluster_ids}


@fixture
def fail_once():
    """Return a function that makes the next handler of an event raise, once."""
    handlers = []

    def connect_failure(event, sender):
        failures = ['a view failed']

        def on_event(sender, *args, **kwargs):
            if failures:
                raise RuntimeError(failures.pop())

        connect(on_event, event=event, sender=sender)
        handlers.append(on_event)

    yield connect_failure
    for handler in handlers:
        unconnect(handler)


# ------------------------------------------------------------------------------
# Cached spikes per cluster and new cluster id
# ------------------------------------------------------------------------------


@mark.parametrize(
    'stale',
    [
        # Another sorting, with the same clusters or with more.
        [1, 1, 0, 0, 2, 2, 1, 0],
        [0, 1, 2, 3, 4, 3, 2, 1],
        # Another number of spikes.
        [0, 0, 1, 1, 2, 2],
        [0, 0, 1, 1, 2, 2, 0, 1, 2, 2],
    ],
)
def test_clustering_recomputes_stale_spikes_per_cluster(stale):
    cache = Clustering(np.array(stale)).spikes_per_cluster
    spike_clusters = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    clustering = Clustering(spike_clusters.copy(), spikes_per_cluster=cache)
    _assert_coherent(clustering)

    clustering.merge([0, 1])
    ae(clustering.spike_clusters, np.where(spike_clusters == 2, 2, 3))
    _assert_coherent(clustering)


def test_clustering_recomputes_damaged_spikes_per_cluster():
    spike_clusters = np.array([0, 0, 1, 1, 2, 2])
    good = Clustering(spike_clusters).spikes_per_cluster
    for damaged in (
        {**good, 1: np.array([2, 3, 3])},
        {**good, 1: np.array([2])},
        {**good, 1: np.array([2.0, 3.0])},
        {**good, 3: np.array([], dtype=np.int64)},
        {**good, 2: np.array([4, 6])},
        {**good, 2: np.array([-1, 4])},
    ):
        _assert_coherent(Clustering(spike_clusters, spikes_per_cluster=damaged))


def test_clustering_keeps_valid_spikes_per_cluster():
    """A cache that is right is used as it is. It has no entry for unclustered spikes."""
    spike_clusters = np.array([0, -1, 1, 1, 0, -1])
    cache = {0: np.array([0, 4]), 1: np.array([2, 3])}
    clustering = Clustering(spike_clusters, spikes_per_cluster=cache)
    assert clustering.spikes_per_cluster.keys() == cache.keys()
    for cluster_id, spike_ids in cache.items():
        assert clustering.spikes_per_cluster[cluster_id] is spike_ids


def test_clustering_new_cluster_id_of_another_sorting():
    spike_clusters = np.array([0, 5, 9])
    assert Clustering(spike_clusters, new_cluster_id=4).new_cluster_id() == 10
    assert Clustering(spike_clusters, new_cluster_id=9).new_cluster_id() == 10
    # The ids already used in an earlier session are still not used again.
    assert Clustering(spike_clusters, new_cluster_id=20).new_cluster_id() == 20


def test_supervisor_after_sorting_again(tempdir):
    """A dataset sorted again in the same directory finds the caches of the first sorting."""
    first = Supervisor(np.repeat(np.arange(6), 4), context=Context(tempdir))
    first.clustering.merge([4, 5])

    spike_clusters = np.tile(np.arange(12), 3)
    second = Supervisor(
        spike_clusters.copy(),
        context=Context(tempdir),
        new_cluster_id=Context(tempdir).load('new_cluster_id')['new_cluster_id'],
    )
    _assert_coherent(second.clustering)
    assert second.n_spikes(3) == 3
    assert second.clustering.merge([3, 4]).added == [12]
    expected = np.where(np.isin(spike_clusters, [3, 4]), 12, spike_clusters)
    ae(second.clustering.spike_clusters, expected)


# ------------------------------------------------------------------------------
# Repeated clusters and spikes
# ------------------------------------------------------------------------------


def test_clustering_merge_repeated_cluster():
    clustering = Clustering(np.array([0, 1, 2, 0, 1, 2]))
    up = clustering.merge([1, 0, 1])
    assert up.deleted == [0, 1]
    assert up.spike_ids == [0, 1, 3, 4]
    _assert_coherent(clustering)
    clustering.undo()
    _assert_coherent(clustering)
    clustering.redo()
    _assert_coherent(clustering)


def test_clustering_split_repeated_spikes():
    """Two views may request the same spikes."""
    clustering = Clustering(np.array([0, 0, 0, 0, 1, 1]))
    up = clustering.split([2, 1, 2, 1])
    assert sorted(up.spike_ids) == [0, 1, 2, 3]
    ae(clustering.spike_clusters, [3, 2, 2, 3, 1, 1])
    _assert_coherent(clustering)

    # A spike given to two clusters goes to the last one.
    clustering = Clustering(np.array([0, 0, 0, 0, 1, 1]))
    clustering.split([0, 1, 1, 2, 3], [0, 0, 1, 1, 1])
    ae(clustering.spike_clusters, [2, 3, 3, 3, 1, 1])
    _assert_coherent(clustering)
    clustering.undo()
    ae(clustering.spike_clusters, [0, 0, 0, 0, 1, 1])
    clustering.redo()
    ae(clustering.spike_clusters, [2, 3, 3, 3, 1, 1])


def test_supervisor_merge_repeated_cluster(qtbot, supervisor):  # noqa: F811
    supervisor.actions.merge([30, 30])
    supervisor.block()
    assert supervisor._global_history.current_position == 0

    supervisor.actions.merge([30, 20, 30])
    supervisor.block()
    assert supervisor.n_spikes(31) == 4
    (row,) = [row for row in supervisor.cluster_info if row['id'] == 31]
    assert row['n_spikes'] == 4
    _assert_coherent(supervisor.clustering)


# ------------------------------------------------------------------------------
# Metadata of clusters without spikes
# ------------------------------------------------------------------------------


def test_new_cluster_ignores_stale_metadata():
    """A label file may have a row of the id that the next new cluster gets."""
    supervisor = Supervisor(  # noqa: F811
        np.repeat([1, 11, 20, 30], 2),
        cluster_groups={1: 'mua', 15: 'mua', 20: 'good', 30: 'good', 31: 'noise', 32: 'noise'},
        cluster_labels={'note': {1: 'kept', 31: 'stale'}, 'only_stale': {31: 'stale'}},
    )
    assert supervisor.clustering.merge([20, 30]).added == [31]
    assert supervisor.cluster_meta.get('group', 31) == 'good'
    assert supervisor.cluster_meta.get('note', 31) is None
    assert 'only_stale' in supervisor.cluster_meta.fields
    # The other rows are left as they are.
    assert supervisor.cluster_meta.get('group', 1) == 'mua'
    assert supervisor.cluster_meta.get('note', 1) == 'kept'
    assert supervisor.cluster_meta.get('group', 15) == 'mua'

    supervisor.clustering.undo()
    assert supervisor.clustering.merge([1, 11]).added == [32]
    assert supervisor.cluster_meta.get('group', 32) == 'mua'


# ------------------------------------------------------------------------------
# Undo after the failure of a handler
# ------------------------------------------------------------------------------


@mark.parametrize(
    'event, action',
    [
        (event, action)
        for event in ('cluster', 'select')
        for action in ('merge', 'split', 'label', 'split_noise', 'move_spikes', 'bulk')
        # A bulk change leaves the selection as it is.
        if (event, action) != ('select', 'bulk')
    ],
)
def test_undo_after_failed_handler(qtbot, supervisor, fail_once, action, event):  # noqa: F811
    """A view that fails to show an action leaves it in the undo history."""
    _select(supervisor, [2])
    supervisor.actions.split([4])
    supervisor.block()
    _select(supervisor, [30, 20])
    clusters, groups = supervisor.clustering.spike_clusters.copy(), _groups(supervisor)

    fail_once(event, supervisor)
    with raises(RuntimeError, match='a view failed'):
        if action == 'merge':
            supervisor.actions.merge()
        elif action == 'split':
            supervisor.actions.split([12])
        elif action == 'label':
            supervisor.actions.move('good', 'all')
        elif action == 'split_noise':
            supervisor.actions.split_noise([12])
        elif action == 'move_spikes':
            supervisor.move_spikes_to_noise([10, 12])
        elif action == 'bulk':
            supervisor._set_cluster_meta([('group', [30], 'mua'), ('x', [30], 1)], 'bulk')
    supervisor.block()
    after, groups_after = supervisor.clustering.spike_clusters.copy(), _groups(supervisor)
    assert (after.tolist(), groups_after) != (clusters.tolist(), groups)
    assert supervisor._global_history.current_position == 2
    assert supervisor.is_dirty()

    supervisor.actions.undo()
    supervisor.block()
    ae(supervisor.clustering.spike_clusters, clusters)
    assert _groups(supervisor) == groups
    assert supervisor.selected == [30, 20]

    supervisor.actions.redo()
    supervisor.block()
    ae(supervisor.clustering.spike_clusters, after)
    assert _groups(supervisor) == groups_after

    supervisor.actions.undo()
    supervisor.block()
    supervisor.actions.undo()
    supervisor.block()
    ae(supervisor.clustering.spike_clusters, np.repeat([0, 1, 2, 10, 11, 20, 30], 2))
    assert supervisor.clustering._undo_stack.current_position == 0
    assert supervisor.cluster_meta._undo_stack.current_position == 0


def test_undo_split_noise_after_failed_label(qtbot, supervisor, fail_once):  # noqa: F811
    """The split is done and its group is set, but a handler of the group fails."""
    _select(supervisor, [30])
    groups = _groups(supervisor)
    fail_once('cluster', supervisor.cluster_meta)
    with raises(RuntimeError, match='a view failed'):
        supervisor.actions.split_noise([12])
    supervisor.block()
    assert supervisor.cluster_meta.get('group', 31) == 'noise'

    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == groups
    assert supervisor.cluster_meta._undo_stack.current_position == 0
    supervisor.actions.redo()
    supervisor.block()
    assert supervisor.cluster_meta.get('group', 31) == 'noise'


@mark.parametrize('direction', ['undo', 'redo'])
def test_failed_handler_during_undo(qtbot, supervisor, fail_once, direction):  # noqa: F811
    """The clusters and the groups of one action are undone together even if a view fails."""
    _select(supervisor, [30])
    groups = _groups(supervisor)
    supervisor.actions.split_noise([12])
    supervisor.block()
    groups_after = _groups(supervisor)
    if direction == 'redo':
        supervisor.actions.undo()
        supervisor.block()

    fail_once('cluster', supervisor.clustering)
    with raises(RuntimeError, match='a view failed'):
        getattr(supervisor.actions, direction)()
    supervisor.block()
    position = 0 if direction == 'undo' else 1
    assert supervisor._global_history.current_position == position
    assert supervisor.clustering._undo_stack.current_position == position
    assert supervisor.cluster_meta._undo_stack.current_position == position
    assert _groups(supervisor) == (groups if direction == 'undo' else groups_after)


@mark.parametrize('action', ['merge', 'reject'])
def test_undo_proposition_after_failed_handler(
    qtbot,
    gui,  # noqa: F811
    cluster_ids,
    cluster_groups,
    cluster_labels,
    similarity,
    tempdir,
    fail_once,
    action,
):
    supervisor = _proposition_supervisor(  # noqa: F811
        gui,
        cluster_ids,
        cluster_groups,
        cluster_labels,
        similarity,
        tempdir,
        merges=[{'unit_ids': [30, 20]}, {'unit_ids': [10, 11]}],
    )
    catalog = supervisor.merge_propositions.catalog
    first, second = (entry.key for entry in catalog.entries)
    supervisor._activate_merge_proposition(supervisor.merge_propositions_view, first)
    supervisor.block()

    fail_once('select', supervisor)
    with raises(RuntimeError, match='a view failed'):
        if action == 'merge':
            supervisor.actions.merge()
        else:
            supervisor.reject_merge_proposition()
    supervisor.block()
    assert supervisor._global_history.current_position == 1

    supervisor.actions.undo()
    supervisor.block()
    assert set(supervisor.clustering.cluster_ids) == set(cluster_ids)
    assert supervisor.merge_propositions.catalog.status_for(first) is PropositionStatus.PENDING
    assert supervisor.selection.state.merge_ids == (30, 20)
    assert supervisor.merge_propositions._history.current_position == 0
    supervisor._cancel_merge_mode()
    supervisor.block()


@mark.parametrize('action', ['merge', 'split_noise'])
def test_new_cluster_id_not_saved(qtbot, supervisor, monkeypatch, action):  # noqa: F811
    """An action is complete even if another program locks the file of the new cluster id."""
    save = supervisor.context.save

    def locked(name, *args, **kwargs):
        if name == 'new_cluster_id':
            raise PermissionError(name)
        return save(name, *args, **kwargs)

    def rows():
        return sorted(map(int, supervisor.cluster_view.get_ids()))

    monkeypatch.setattr(supervisor.context, 'save', locked)
    _select(supervisor, [30, 20])
    before, groups = rows(), _groups(supervisor)
    if action == 'merge':
        supervisor.actions.merge()
    else:
        supervisor.actions.split_noise([12])
    supervisor.block()
    assert supervisor.selected[0] == 31
    if action == 'split_noise':
        assert supervisor.cluster_meta.get('group', 31) == 'noise'
    assert rows() == supervisor.clustering.cluster_ids.tolist()
    supervisor.actions.undo()
    supervisor.block()
    assert rows() == supervisor.clustering.cluster_ids.tolist() == before
    assert _groups(supervisor) == groups


def test_register_on_error():
    first, second = History(), History()
    history = GlobalHistory()

    def fail(*changed, **kwargs):
        with raises(ValueError), history.register_on_error(first, second, **kwargs):
            for k, controller in enumerate(changed):
                controller.add(k)
            raise ValueError

    # Only the controllers that changed are registered, as often as they did.
    fail()
    assert len(history) == 1
    fail(second)
    assert history.current_item.controllers == (second,)
    fail(first, second, first, description='three')
    assert history.current_item.controllers == (first, first, second)
    assert history.current_item.description == 'three'
    fail(second, to_current_action=True)
    assert history.current_item.controllers == (first, first, second, second)
    assert history.current_position == 2

    # An action that a handler started has registered its own change.
    with raises(ValueError), history.register_on_error(first, second):
        first.add('outer')
        second.add('inner')
        history.action(second)
        raise ValueError
    assert [entry.controllers for entry in history.iter(3)] == [(second,), (first,)]

    # Nothing is registered without an exception: the caller does.
    with history.register_on_error(first):
        first.add('fine')
    assert history.current_position == 4


# ------------------------------------------------------------------------------
# Memory of the task log
# ------------------------------------------------------------------------------


def test_task_log_keeps_no_spikes(qtbot, supervisor):  # noqa: F811
    """The task log lasts as long as the session: it must not hold the spikes of every
    cluster that was changed. The handlers of the event still get them."""
    received = []

    @connect(sender=supervisor)
    def on_cluster(sender, up):
        received.append((up.description, up.history, sorted(up.spike_ids)))

    _select(supervisor, [30, 20])
    supervisor.actions.merge()
    supervisor.block()
    # As the plugins and the dialogs give the spikes.
    supervisor.actions.split(np.array([12]), np.array([0]))
    supervisor.block()
    supervisor.actions.undo()
    supervisor.block()
    supervisor.actions.redo()
    supervisor.block()
    unconnect(on_cluster)

    spikes = [10, 11, 12, 13]
    assert received == [
        ('merge', None, spikes),
        ('assign', None, spikes),
        ('merge', 'undo', spikes),
        ('assign', 'redo', spikes),
    ]
    logged = {
        name: output
        for _, name, _, _, output in supervisor.task_logger._history
        if name in ('merge', 'split', 'undo', 'redo')
    }
    assert set(logged) == {'merge', 'split', 'undo', 'redo'}
    (split_args,) = [
        args for _, name, args, _, _ in supervisor.task_logger._history if name == 'split'
    ]
    assert not any(isinstance(arg, (list, np.ndarray)) for arg in split_args)
    for output in logged.values():
        assert output.spike_ids == [] and 'spike_clusters' not in output
    assert logged['merge'].deleted == [20, 30] and logged['merge'].added == [31]
    assert sorted(logged['split'].descendants) == [(31, 32), (31, 33)]


def test_split_descendants():
    clustering = Clustering(np.array([7, 3, 3, 7, 5, 5], dtype=np.int32))
    up = clustering.split([0, 1, 4, 5], [1, 1, 0, 0])
    assert up.descendants == [(3, 9), (3, 10), (5, 8), (7, 9), (7, 11)]
    assert dict(zip(up.spike_ids, up.spike_clusters)) == {0: 9, 1: 9, 2: 10, 3: 11, 4: 8, 5: 8}


# ------------------------------------------------------------------------------
# Journal
# ------------------------------------------------------------------------------


def test_journal_after_half_a_line(tempdir):
    path = tempdir / 'journal.jsonl'
    first = CurationJournal(path, {'session_id': 'A'})
    first.write('session_start', dataset_id='x')
    with path.open('a', encoding='utf8') as stream:
        stream.write('{"schema_version":1,"session_id":"A","seq":1,"type":"spl')

    for session_id in 'BC':
        journal = CurationJournal(path, {'session_id': session_id})
        journal.write('session_start', dataset_id='x')
        journal.write('save')
    assert [(e['session_id'], e['seq'], e['type']) for e in read_journal(path)] == [
        ('A', 0, 'session_start'),
        ('B', 0, 'session_start'),
        ('B', 1, 'save'),
        ('C', 0, 'session_start'),
        ('C', 1, 'save'),
    ]
    # Only the half line is ended: no empty line between two sessions.
    assert len(path.read_text(encoding='utf8').splitlines()) == 6


def test_journal_of_merge_mode(qtbot, tempdir, supervisor):  # noqa: F811
    """The clusters staged in the Merge View are recorded, with their rows, at each change."""
    path = tempdir / 'journal.jsonl'
    recorder = JournalRecorder(CurationJournal(path, {'session_id': 'A'}))
    initial = supervisor.clustering.spike_clusters.copy()
    try:
        recorder.attach(supervisor)
        _select(supervisor, [30])
        supervisor.select_actions.toggle_merge_mode()
        supervisor.block()
        supervisor.add_to_merge([20])
        supervisor.block()
        supervisor.add_to_merge([11])
        supervisor.block()
        supervisor.remove_from_merge([20])
        supervisor.block()
        # The views are only told again of the same selection.
        recorder._on_select(supervisor, [30, 11])
        supervisor.actions.merge()
        supervisor.block()
    finally:
        recorder.close()

    events = [Bunch(event) for event in read_journal(path)]
    staged = [e for e in events if e.type == 'select' and e.get('mode') == 'merge']
    assert [e.merge_ids for e in staged] == [[30, 20], [30, 20, 11], [30, 11]]
    assert all(e.cluster_ids == [] for e in staged)
    assert [[row['id'] for row in e.rows][: len(e.merge_ids)] for e in staged] == [
        e.merge_ids for e in staged
    ]
    # In Normal mode, the event is as it was.
    normal = [e for e in events if e.type == 'select' and 'mode' not in e]
    assert normal[0].cluster_ids == [30] and 'merge_ids' not in normal[0]
    ae(replay_journal(initial, events), supervisor.clustering.spike_clusters)
    # The replay knows which clusters were shown together.
    shown = [e['cluster_ids'] for e in parse_journal(events)['events'] if e['type'] == 'select']
    assert [30, 20, 11] in shown and [] not in shown
