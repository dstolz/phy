"""Test the selection of the supervisor against its tables, and what it saves."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import connect, emit, unconnect
from pytest import fixture, mark

from phy.gui import GUI
from phy.gui.widgets import Barrier
from phy.utils.context import Context

from .._propositions import MergePropositionController, decode_curation_mapping
from ..supervisor import Supervisor

CLUSTER_IDS = list(range(10, 22))
UNCLASSIFIED = "group == null || group == 'unsorted'"

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


def _similarity(cluster_id):
    """Only the nearby clusters are candidates, as in the Template GUI."""
    return [
        (other, 1.0 / (1 + abs(other - cluster_id)))
        for other in CLUSTER_IDS
        if other != cluster_id and abs(other - cluster_id) <= 3
    ]


@fixture
def make(tempdir, qtbot):
    """Function that returns a GUI with a supervisor attached to it."""
    guis = []

    def _make(state=None, **kwargs):
        gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
        gui.set_default_actions()
        gui.state.update(state or {})
        with qtbot.waitExposed(gui):
            gui.show()
        guis.append(gui)
        kwargs = {'similarity': _similarity, 'sort': ('id', 'asc'), **kwargs}
        s = Supervisor(np.repeat(CLUSTER_IDS, 4), context=Context(tempdir), **kwargs)
        s.attach(gui)
        b = Barrier()
        connect(b('cluster_view'), event='ready', sender=s.cluster_view)
        connect(b('similarity_view'), event='ready', sender=s.similarity_view)
        b.wait()
        s.block()
        return s

    yield _make
    qtbot.wait(5)
    for gui in guis:
        gui.close()
    qtbot.wait(5)


def _record_selections(supervisor):
    out = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids, **kwargs):
        out.append(list(cluster_ids))

    return out


def _click(supervisor, view, cluster_id):
    # As a click without a modifier: the modifiers of the last key events of another test may stay.
    assert cluster_id in view.get_ids()
    view.select([cluster_id])
    supervisor.block()


def _assert_consistent(supervisor, selections):
    """The tables, the selection and the views have the same clusters."""
    state = supervisor.selection.state
    assert supervisor.similarity_view._selected_ids == list(state.similar_ids)
    if not state.is_merge_mode:
        assert supervisor.cluster_view._selected_ids == list(state.cluster_ids)
    assert selections[-1] == supervisor.selected


# ------------------------------------------------------------------------------
# Transfers to the Similarity View
# ------------------------------------------------------------------------------


def test_transfer_cluster_that_is_not_similar(make):
    supervisor = make(similarity_columns=['extra'])
    selections = _record_selections(supervisor)
    similarity_view = supervisor.similarity_view
    supervisor.select([10])
    supervisor.block()
    assert 20 not in similarity_view.get_ids()

    emit('row_right_click', supervisor.cluster_view, 20)
    supervisor.block()
    assert supervisor.selected == [10, 20]
    # The cluster has a row, without a similarity.
    assert similarity_view.get_selected_ids() == [20]
    row = similarity_view.get(20)
    assert row['similarity'] is None
    assert row['extra'] is None
    assert row['n_spikes'] == 4
    _assert_consistent(supervisor, selections)

    _click(supervisor, similarity_view, 11)
    assert supervisor.selected == [10, 11]
    _assert_consistent(supervisor, selections)

    # The merge is that of the highlighted clusters.
    supervisor.actions.merge()
    supervisor.block()
    assert {10, 11}.isdisjoint(supervisor.clustering.cluster_ids)
    assert 20 in supervisor.clustering.cluster_ids

    # Undo restores the selection with the clusters that have been merged.
    supervisor.actions.undo()
    supervisor.block()
    assert supervisor.selected == [10, 11]
    _assert_consistent(supervisor, selections)


def test_undo_merge_with_cluster_that_is_not_similar(make):
    supervisor = make()
    selections = _record_selections(supervisor)
    supervisor.select([10])
    supervisor.block()
    emit('row_right_click', supervisor.cluster_view, 20)
    supervisor.block()
    supervisor.actions.merge()
    supervisor.block()
    supervisor.actions.undo()
    supervisor.block()
    assert supervisor.selected == [10, 20]
    _assert_consistent(supervisor, selections)
    _click(supervisor, supervisor.similarity_view, 12)
    assert supervisor.selected == [10, 12]


def test_remove_cluster_that_is_not_similar_from_merge(make):
    supervisor = make()
    selections = _record_selections(supervisor)
    supervisor.select([10, 20])
    supervisor.block()
    supervisor.select_actions.toggle_merge_mode()
    supervisor.block()

    emit('row_right_click', supervisor.merge_view, 20)
    supervisor.block()
    assert supervisor.selected_merge == [10]
    assert supervisor.selected_similar == [20]
    _assert_consistent(supervisor, selections)

    _click(supervisor, supervisor.similarity_view, 11)
    assert supervisor.selected == [10, 11]
    _assert_consistent(supervisor, selections)


# ------------------------------------------------------------------------------
# Labels under a filter
# ------------------------------------------------------------------------------


def test_label_that_hides_the_selected_cluster(make):
    supervisor = make(label_suggestions=lambda c: ('good' if c % 2 == 0 else 'mua', c / 20))
    selections = _record_selections(supervisor)
    supervisor.cluster_view.filter(UNCLASSIFIED)
    supervisor.select([12])
    supervisor.block()

    supervisor.actions.accept_suggestions_above(0.55)
    supervisor.block()
    assert supervisor.cluster_view.get_ids() == [10]
    # A filter does not deselect the rows that it hides: the views still show the cluster.
    assert supervisor.selected == [12]
    _assert_consistent(supervisor, selections)

    supervisor.cluster_view.select_toggle(10)
    supervisor.block()
    assert supervisor.selected_clusters == [12, 10]
    _assert_consistent(supervisor, selections)


def test_split_noise_under_a_filter(make):
    supervisor = make(cluster_groups={12: 'good', 14: 'good'})
    selections = _record_selections(supervisor)
    supervisor.cluster_view.filter("group == 'good'")
    supervisor.select([12])
    supervisor.block()

    spike_ids = supervisor.clustering.spikes_per_cluster[12][:2]
    supervisor.actions.split_noise(spike_ids)
    supervisor.block()
    assert sorted(supervisor.selected) == [22, 23]
    _assert_consistent(supervisor, selections)

    # Both clusters are highlighted without the filter, and merged.
    supervisor.cluster_view.filter('')
    assert sorted(supervisor.cluster_view.get_selected_ids()) == [22, 23]
    supervisor.actions.merge()
    supervisor.block()
    assert {22, 23}.isdisjoint(supervisor.clustering.cluster_ids)


def test_label_that_hides_the_selected_similar_cluster(make):
    supervisor = make()
    selections = _record_selections(supervisor)
    similarity_view = supervisor.similarity_view
    supervisor.select([12])
    supervisor.block()
    similarity_view.filter("group != 'noise'")
    _click(supervisor, similarity_view, 15)
    assert supervisor.selected == [12, 15]

    supervisor.actions.label('group', 'noise')
    supervisor.block()
    assert 15 not in similarity_view.get_ids()
    assert supervisor.selected == [12, 15]
    _assert_consistent(supervisor, selections)

    _click(supervisor, similarity_view, 13)
    assert supervisor.selected == [12, 13]
    _assert_consistent(supervisor, selections)


def test_move_that_hides_the_selected_cluster(make):
    supervisor = make()
    supervisor.cluster_view.filter(UNCLASSIFIED)
    supervisor.select([15])
    supervisor.block()

    for next_cluster in (16, 17):
        supervisor.actions.move_best_to_good()
        supervisor.block()
        # Not cluster 10, which the user has left unclassified.
        assert supervisor.selected == [next_cluster]

    # At the end of the table, go on with the clusters that are left above.
    supervisor.select([21])
    supervisor.block()
    supervisor.actions.move_best_to_good()
    supervisor.block()
    assert supervisor.selected == [10]


def test_move_that_hides_the_selected_similar_cluster(make):
    supervisor = make()
    supervisor.select([12])
    supervisor.block()
    similarity_view = supervisor.similarity_view
    similarity_view.filter(UNCLASSIFIED)
    similar = similarity_view.get_ids()
    _click(supervisor, similarity_view, similar[2])

    supervisor.actions.move_similar_to_noise()
    supervisor.block()
    assert supervisor.selected == [12, similar[3]]


# ------------------------------------------------------------------------------
# Labels
# ------------------------------------------------------------------------------


@mark.parametrize('name', ['id', 'similarity', 'is_masked'])
def test_label_with_a_reserved_name(make, name):
    supervisor = make()
    supervisor.select([12])
    supervisor.block()
    columns = list(supervisor.columns)
    supervisor.actions.label(name, 5)
    supervisor.block()
    assert supervisor.cluster_view.get_ids() == CLUSTER_IDS
    assert name not in supervisor.cluster_meta.fields
    assert supervisor.columns == columns
    assert not supervisor.is_dirty()


def test_open_dataset_with_a_label_named_id(make):
    supervisor = make(cluster_labels={'id': {12: 5}, 'quality': {12: 1}})
    assert supervisor.cluster_view.get_ids() == CLUSTER_IDS
    assert supervisor.fields == ('quality',)


def test_new_label_keeps_the_selection(make):
    # The selection saved in the last session is restored when the GUI opens, and only then.
    supervisor = make(state={'ClusterView': {'selected': [17]}})
    assert supervisor.selected == [17]
    selections = _record_selections(supervisor)
    supervisor.select([20])
    supervisor.block()

    supervisor.actions.label('celltype', 'pv')
    supervisor.block()
    assert 'celltype' in supervisor.cluster_view.columns
    assert supervisor.cluster_meta.get('celltype', 20) == 'pv'
    assert supervisor.selected == [20]
    _assert_consistent(supervisor, selections)


@mark.parametrize('name', ['x', 'n', 'cluster', 'next'])
def test_save_every_label(make, name):
    supervisor = make()
    supervisor.label(name, 1, cluster_ids=[12])
    saved = {}

    @connect(sender=supervisor)
    def on_save_clustering(sender, spike_clusters, groups, *labels):
        saved.update(labels)

    supervisor.save()
    assert saved[name][12] == 1


# ------------------------------------------------------------------------------
# Spikes moved to noise
# ------------------------------------------------------------------------------


def _move_to_noise(supervisor, *spike_ids):
    # As the spike cleanup does.
    emit('action', supervisor.action_creator, 'move_spikes_to_noise', np.concatenate(spike_ids))
    supervisor.block()
    assert set(supervisor.selected) <= set(supervisor.clustering.cluster_ids)


def test_move_all_spikes_of_a_selected_cluster_to_noise(make):
    supervisor = make()
    selections = _record_selections(supervisor)
    spikes = supervisor.clustering.spikes_per_cluster
    supervisor.select([12, 13])
    supervisor.block()
    _move_to_noise(supervisor, spikes[12][:1], spikes[13])
    # The rest of cluster 12.
    (rest,) = supervisor.selected
    assert supervisor.cluster_meta.get('group', rest) != 'noise'
    assert supervisor.n_spikes(rest) == 3
    _assert_consistent(supervisor, selections)

    supervisor.actions.undo()
    supervisor.block()
    assert supervisor.selected == [12, 13]


def test_views_are_told_of_deleted_clusters(make):
    supervisor = make()
    selections = _record_selections(supervisor)
    spikes = supervisor.clustering.spikes_per_cluster
    # The other selected cluster does not change.
    supervisor.select([12, 13])
    supervisor.block()
    _move_to_noise(supervisor, spikes[13])
    assert supervisor.selected == [12]
    _assert_consistent(supervisor, selections)

    # Undo deletes the noise cluster, and restores the selection of cluster 12 alone.
    supervisor.select([12])
    supervisor.block()
    spike_ids = spikes[15][:2]
    _move_to_noise(supervisor, spike_ids)
    noise = int(supervisor.clustering.spike_clusters[spike_ids[0]])
    supervisor.select([noise, 12])
    supervisor.block()
    supervisor.actions.undo()
    supervisor.block()
    assert supervisor.selected == [12]
    _assert_consistent(supervisor, selections)


def test_move_all_spikes_of_the_only_selected_cluster_to_noise(make):
    supervisor = make()
    selections = _record_selections(supervisor)
    spikes = supervisor.clustering.spikes_per_cluster

    # A similar cluster that is left becomes the selected cluster.
    supervisor.select([12])
    supervisor.block()
    _click(supervisor, supervisor.similarity_view, 13)
    _move_to_noise(supervisor, spikes[12])
    assert supervisor.selected_clusters == [13]
    assert supervisor.selected_similar == []
    _assert_consistent(supervisor, selections)

    # Otherwise, this is the noise cluster.
    _move_to_noise(supervisor, spikes[13])
    (noise,) = supervisor.selected
    assert supervisor.cluster_meta.get('group', noise) == 'noise'
    _assert_consistent(supervisor, selections)


# ------------------------------------------------------------------------------
# Merge propositions
# ------------------------------------------------------------------------------


@fixture
def proposition_supervisor(make):
    catalog = decode_curation_mapping(
        {
            'format_version': '2',
            'unit_ids': CLUSTER_IDS,
            'merges': [{'unit_ids': [10, 11]}, {'unit_ids': [13, 14]}],
        }
    )
    return make(merge_propositions=MergePropositionController(catalog))


def _statuses(supervisor):
    view = supervisor.merge_propositions_view
    return [view._model.row_by_id(row_id)['status'] for row_id in sorted(view.get_ids())]


def test_undo_saved_proposition_review_enables_save(proposition_supervisor):
    supervisor = proposition_supervisor
    save = supervisor.gui.file_actions.get('save')
    supervisor.select_actions.next_merge_proposition()
    supervisor.block()
    supervisor.select_actions.reject_merge_proposition()
    supervisor.block()
    supervisor.save()
    assert not save.isEnabled()

    supervisor.actions.undo()
    supervisor.block()
    assert supervisor.is_dirty()
    assert save.isEnabled()

    # Redo gives the saved reviews again.
    supervisor.actions.redo()
    supervisor.block()
    assert save.isEnabled() == supervisor.is_dirty()

    supervisor.actions.undo()
    supervisor.block()
    supervisor.save()
    assert not save.isEnabled()
    supervisor.actions.redo()
    supervisor.block()
    assert supervisor.is_dirty()
    assert save.isEnabled()


def test_proposition_statuses_after_merge_mode(proposition_supervisor):
    supervisor = proposition_supervisor
    view = supervisor.merge_propositions_view
    first, second = view.visible_keys()
    supervisor._activate_merge_proposition(view, first)
    supervisor.block()
    assert _statuses(supervisor) == ['active', 'pending']

    supervisor.select_actions.toggle_merge_mode()
    supervisor.block()
    assert _statuses(supervisor) == ['pending', 'pending']
    # The row that was reviewed is still the current one.
    assert view.current_key == first

    supervisor._activate_merge_proposition(view, second)
    supervisor.block()
    assert _statuses(supervisor) == ['pending', 'active']


def test_proposition_statuses_after_the_last_review(proposition_supervisor):
    supervisor = proposition_supervisor
    supervisor.select_actions.next_merge_proposition()
    supervisor.block()
    for _ in range(2):
        supervisor.select_actions.reject_merge_proposition()
        supervisor.block()
    assert not supervisor.selection.state.is_merge_mode
    assert _statuses(supervisor) == ['rejected', 'rejected']


@mark.parametrize('reviewed', [False, True])
def test_save_clusters_without_the_proposition_reviews(proposition_supervisor, caplog, reviewed):
    supervisor = proposition_supervisor
    save = supervisor.gui.file_actions.get('save')
    saved = []

    def on_save(sender, *args):
        # What the controller answers when `curation.json` has changed.
        return False

    def on_saved(sender):
        saved.append(sender)

    connect(on_save, event='save_proposition_reviews', sender=supervisor)
    connect(on_saved, event='curation_saved', sender=supervisor)
    try:
        supervisor.actions.move('good', [20])
        supervisor.block()
        if reviewed:
            supervisor.select_actions.next_merge_proposition()
            supervisor.block()
            supervisor.select_actions.reject_merge_proposition()
            supervisor.block()
        supervisor.save()
    finally:
        unconnect(on_save, on_saved)
    assert saved == [supervisor]
    # Only the reviews are left to save, and the user is told.
    assert supervisor.is_dirty() == reviewed
    assert save.isEnabled() == reviewed
    assert ('not the reviews of the merge propositions' in caplog.text) == reviewed
