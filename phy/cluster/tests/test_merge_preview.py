"""Test the merge preview: the selected clusters shown as merged until it is toggled off."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from numpy.testing import assert_array_equal as ae
from phylib.utils import connect, emit, unconnect
from pytest import fixture, raises

from ..clustering import Clustering
from .test_supervisor import _select, gui, supervisor  # noqa: F401

# ------------------------------------------------------------------------------
# Clustering
# ------------------------------------------------------------------------------


@fixture
def clustering():
    return Clustering(np.array([2, 5, 3, 2, 7, 5, 2]))


def test_clustering_merge_preview_restores_everything(clustering):
    spike_clusters = clustering.spike_clusters.copy()
    spikes_per_cluster = dict(clustering.spikes_per_cluster)
    cluster_ids = clustering.cluster_ids.copy()
    events = []

    @connect(sender=clustering)
    def on_cluster(sender, up):
        events.append(up)  # pragma: no cover

    try:
        to = clustering.preview_merge([5, 2])
        assert to == 8
        assert clustering.merge_preview.cluster_ids == [2, 5]
        assert clustering.merge_preview.to == 8
        ae(clustering.spike_clusters, [8, 8, 3, 8, 7, 8, 8])
        ae(clustering.spikes_per_cluster[8], [0, 1, 3, 5, 6])
        assert 2 not in clustering.spikes_per_cluster
        assert 5 not in clustering.spikes_per_cluster
        ae(clustering.cluster_ids, [3, 7, 8])
        ae(clustering.spikes_in_clusters([8]), [0, 1, 3, 5, 6])
        # The preview uses up no cluster id and records no action.
        assert clustering.new_cluster_id() == 8
        assert clustering._undo_stack.back() is None

        assert clustering.end_merge_preview()
        assert not clustering.end_merge_preview()
    finally:
        unconnect(on_cluster)

    assert clustering.merge_preview is None
    ae(clustering.spike_clusters, spike_clusters)
    ae(clustering.cluster_ids, cluster_ids)
    assert clustering.spikes_per_cluster.keys() == spikes_per_cluster.keys()
    for cluster_id, spike_ids in spikes_per_cluster.items():
        assert clustering.spikes_per_cluster[cluster_id] is spike_ids
    assert not events


def test_clustering_merge_preview_invalid(clustering):
    with raises(ValueError):
        clustering.preview_merge([2])
    with raises(ValueError):
        clustering.preview_merge([2, 2])
    with raises(ValueError):
        clustering.preview_merge([2, 4])
    assert clustering.merge_preview is None
    ae(clustering.spike_clusters, [2, 5, 3, 2, 7, 5, 2])


def test_clustering_actions_end_merge_preview(clustering):
    clustering.preview_merge([2, 5])
    up = clustering.merge([3, 7])
    assert clustering.merge_preview is None
    assert up.added == [8]
    assert up.deleted == [3, 7]
    ae(clustering.spike_clusters, [2, 5, 8, 2, 8, 5, 2])

    clustering.preview_merge([2, 5])
    clustering.undo()
    assert clustering.merge_preview is None
    ae(clustering.spike_clusters, [2, 5, 3, 2, 7, 5, 2])

    clustering.preview_merge([2, 5])
    clustering.redo()
    assert clustering.merge_preview is None
    ae(clustering.spike_clusters, [2, 5, 8, 2, 8, 5, 2])

    clustering.preview_merge([2, 8])
    up = clustering.split([0, 1])
    assert clustering.merge_preview is None
    # The split takes all the spikes of clusters 2 and 5, not those of the preview.
    assert sorted(up.deleted) == [2, 5]

    clustering.preview_merge(clustering.cluster_ids[:2])
    clustering.reset()
    assert clustering.merge_preview is None
    ae(clustering.spike_clusters, [2, 5, 3, 2, 7, 5, 2])


# ------------------------------------------------------------------------------
# Supervisor
# ------------------------------------------------------------------------------


@fixture
def selections():
    """Record the clusters of every `select` event of the Supervisor."""
    out = []

    @connect
    def on_select(sender, cluster_ids, **kwargs):
        if sender.__class__.__name__ == 'Supervisor':
            out.append(list(cluster_ids))

    yield out
    unconnect(on_select)


def _enabled(s):
    """The names of the enabled curation and selection actions."""
    return {
        name
        for actions in (s.actions, s.select_actions)
        for name in actions._actions_dict
        if actions.get(name).isEnabled()
    }


def test_supervisor_merge_preview_toggle(qtbot, gui, supervisor, selections):  # noqa: F811
    _select(supervisor, [30], [20])
    spike_clusters = supervisor.clustering.spike_clusters.copy()
    to = supervisor.clustering.new_cluster_id()
    action = supervisor.actions.get('preview_merge')
    assert action.shortcut().toString().lower() == 'p'
    assert action.isCheckable()
    assert not action.autoRepeat()
    enabled = _enabled(supervisor)
    selections.clear()

    action.trigger()
    assert action.isChecked()
    assert selections == [[to]]
    assert supervisor.selection_color_indices == {to: 0}
    assert supervisor.clustering.merge_preview.cluster_ids == [20, 30]
    assert supervisor.n_spikes(to) == 4
    # The curation and the tables did not change.
    assert supervisor.selected == [30, 20]
    assert not supervisor._is_dirty

    # The preview says so, and how to leave it.
    indicator = supervisor.merge_preview._indicator
    assert indicator.isVisible()
    assert 'MERGE PREVIEW' in indicator.text()
    assert 'Press P to leave' in indicator.text()
    for table in (supervisor.cluster_view, supervisor.similarity_view):
        assert table._interaction_blocked
        assert 'Press P to leave the preview, G to merge.' in table._interaction_overlay.text()
    # Only leaving the preview and merging are available.
    assert _enabled(supervisor) == {'preview_merge', 'merge'}
    assert not gui.file_actions.get('save').isEnabled()

    # A disabled action triggered otherwise, as by a command, does nothing.
    emit('action', supervisor.action_creator, 'next_best')
    supervisor.block()
    assert supervisor.clustering.merge_preview is not None
    assert supervisor.selected == [30, 20]
    assert 'press P to leave it' in gui.status_message

    action.trigger()
    assert not action.isChecked()
    assert supervisor.clustering.merge_preview is None
    assert selections == [[to], [30, 20]]
    assert supervisor.selection_color_indices == supervisor.selection.state.color_indices
    ae(supervisor.clustering.spike_clusters, spike_clusters)
    assert supervisor.clustering.new_cluster_id() == to
    assert not supervisor._is_dirty
    assert supervisor.merge_preview._indicator is None
    assert not supervisor.cluster_view._interaction_blocked
    assert not supervisor.similarity_view._interaction_blocked
    assert _enabled(supervisor) == enabled


def test_supervisor_merge_preview_needs_two_clusters(qtbot, gui, supervisor, selections):  # noqa: F811
    _select(supervisor, [30])
    selections.clear()
    action = supervisor.actions.get('preview_merge')
    action.trigger()
    assert not action.isChecked()
    assert supervisor.clustering.merge_preview is None
    assert not selections
    assert 'at least two clusters' in gui.status_message


def test_supervisor_merge_during_merge_preview(qtbot, gui, supervisor):  # noqa: F811
    _select(supervisor, [30], [20])
    spike_clusters = supervisor.clustering.spike_clusters.copy()
    to = supervisor.clustering.new_cluster_id()
    supervisor.merge_preview.toggle()

    supervisor.actions.merge()
    supervisor.block()
    assert supervisor.clustering.merge_preview is None
    assert not supervisor.actions.get('preview_merge').isChecked()
    assert supervisor.selected_clusters == [to]
    assert supervisor.n_spikes(to) == 4
    assert supervisor.clustering.new_cluster_id() == to + 1
    assert supervisor.actions.get('undo').isEnabled()

    supervisor.actions.undo()
    supervisor.block()
    ae(supervisor.clustering.spike_clusters, spike_clusters)
    assert supervisor.selected == [30, 20]


def test_supervisor_split_during_merge_preview(qtbot, gui, supervisor):  # noqa: F811
    _select(supervisor, [30], [20])
    supervisor.merge_preview.toggle()
    # A split called directly ends the preview first: spike 13 is in cluster 30, not in the
    # merged cluster.
    supervisor.split([13])
    supervisor.block()
    assert supervisor.clustering.merge_preview is None
    assert supervisor.merge_preview._indicator is None
    assert 30 not in supervisor.clustering.cluster_ids
    assert 20 in supervisor.clustering.cluster_ids


def test_supervisor_save_during_merge_preview(qtbot, gui, supervisor):  # noqa: F811
    _select(supervisor, [30], [20])
    spike_clusters = supervisor.clustering.spike_clusters.copy()
    saved = []

    @connect(sender=supervisor)
    def on_save_clustering(sender, spike_clusters, groups, *labels):
        saved.append((spike_clusters.copy(), groups))

    try:
        supervisor.merge_preview.toggle()
        supervisor.save()
    finally:
        unconnect(on_save_clustering)

    assert supervisor.clustering.merge_preview is None
    ((saved_clusters, groups),) = saved
    ae(saved_clusters, spike_clusters)
    assert sorted(groups) == [0, 1, 2, 10, 11, 20, 30]


def test_supervisor_selection_during_merge_preview(qtbot, gui, supervisor, selections):  # noqa: F811
    _select(supervisor, [30], [20])
    supervisor.merge_preview.toggle()
    selections.clear()
    # A selection made by other means, as by a plugin, ends the preview without selecting
    # the old clusters again.
    _select(supervisor, [11], [10])
    assert supervisor.clustering.merge_preview is None
    assert selections[-1] == [11, 10]
    assert [30, 20] not in selections
    assert supervisor.selection_color_indices == supervisor.selection.state.color_indices
    assert not supervisor.cluster_view._interaction_blocked


def test_supervisor_merge_preview_in_merge_mode(qtbot, gui, supervisor, selections):  # noqa: F811
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    supervisor.block()
    assert supervisor.selection.state.is_merge_mode
    enabled = _enabled(supervisor)
    assert 'preview_merge' in enabled
    overlay = supervisor.cluster_view._interaction_overlay.text()

    supervisor.actions.get('preview_merge').trigger()
    assert supervisor.clustering.merge_preview is not None
    assert 'MERGE PREVIEW' in supervisor.cluster_view._interaction_overlay.text()

    supervisor.actions.get('preview_merge').trigger()
    assert supervisor.clustering.merge_preview is None
    # Merge mode is as it was.
    assert supervisor.selection.state.is_merge_mode
    assert supervisor.cluster_view._interaction_overlay.text() == overlay
    assert _enabled(supervisor) == enabled
