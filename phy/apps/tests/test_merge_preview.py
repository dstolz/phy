"""Test the merge preview in a controller's GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from numpy.testing import assert_array_equal as ae
from phylib.utils import Bunch, emit
from pytest import mark, raises

from phy.cluster.clustering import Clustering
from phy.cluster.views import (
    AmplitudeView,
    ClusterScatterView,
    CorrelogramView,
    TraceView,
    WaveformView,
)

from .._classifier import UnitClassifierSession
from .test_base import MyControllerFull, _mock_controller


class MyController(MyControllerFull):
    """Best channels from the templates of a cluster's spikes, as in the Template GUI: they
    exist only for a cluster that has spikes."""

    def get_best_channels(self, cluster_id):
        # Called only when the result is not cached.
        self.best_channels_computed.append(cluster_id)
        template = self.model.get_template(self.get_template_for_cluster(cluster_id))
        return template.channel_ids

    @property
    def best_channels_computed(self):
        if '_best_channels_computed' not in self.__dict__:
            self._best_channels_computed = []
        return self._best_channels_computed


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _memcached_cluster_ids(controller):
    """The cluster ids that are a first argument in the controller's memory cache."""
    return {
        key[0]
        for cache in controller.context._memcache.values()
        for key in cache
        if key and isinstance(key[0], int)
    }


def test_merge_preview_in_every_view(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyController)
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        for name in controller.view_creator:
            if name != 'IPythonView':
                gui.create_and_add_view(name)
        # Its controller replots this view on its previous clusters at every selection.
        gui.get_view(AmplitudeView).amplitudes_type = 'feature'
        supervisor.select([1, 2])
        supervisor.block()
        n_spikes = supervisor.n_spikes(1) + supervisor.n_spikes(2)
        to = supervisor.clustering.new_cluster_id()
        waveform_view = gui.get_view(WaveformView)
        correlogram_view = gui.get_view(CorrelogramView)
        assert waveform_view.cluster_ids == [1, 2]

        controller.best_channels_computed.clear()
        supervisor.merge_preview.toggle()
        # The views that go through every cluster, like the Amplitude View, use the cached
        # best channels of the other clusters: only the merged cluster's are computed.
        assert set(controller.best_channels_computed) == {to}
        assert waveform_view.cluster_ids == [to]
        assert correlogram_view.cluster_ids == [to]
        assert controller.get_mean_firing_rate(to) == n_spikes / controller.model.duration
        # Nothing computed for the merged cluster is cached under its id.
        assert to not in _memcached_cluster_ids(controller)

        supervisor.merge_preview.toggle()
        # The views, which showed the merged cluster, did not ask for it once it was gone.
        with raises(KeyError):
            controller.get_best_channels(to)
        assert waveform_view.cluster_ids == [1, 2]
        assert correlogram_view.cluster_ids == [1, 2]
        assert to not in _memcached_cluster_ids(controller)
        assert not supervisor._is_dirty

        # A real action may now give the id to other spikes.
        supervisor.split(supervisor.clustering.spikes_per_cluster[3][:10])
        supervisor.block()
        assert to in supervisor.clustering.cluster_ids
        assert controller.get_mean_firing_rate(to) == (
            supervisor.n_spikes(to) / controller.model.duration
        )
        assert supervisor.n_spikes(to) != n_spikes
    finally:
        gui.close()
        controller.close()


def test_trace_view_during_merge_preview(qtbot, tempdir):
    # The selection still lists the clusters that the preview hides, which have no spikes.
    controller = _mock_controller(tempdir, MyController)
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        trace = gui.list_views(TraceView)[0]
        waveform = gui.list_views(WaveformView)[0]
        scatter = gui.list_views(ClusterScatterView)[0]
        trace._dock_visible = True
        trace.zoom_to_hovered_channels = True
        trace.zoom_to_hovered_channels_delay = trace.zoom_back_delay = 0
        supervisor.select([1, 2])
        supervisor.block()
        spike_ids = np.sort(
            np.concatenate([supervisor.clustering.spikes_per_cluster[c] for c in (1, 2)])
        )
        interval = (0, controller.model.duration)

        def selected_spikes():
            return [w.spike_id for w in controller._get_traces(interval).waveforms]

        shown = selected_spikes()
        assert shown

        supervisor.merge_preview.toggle()
        to = supervisor.clustering.merge_preview.to
        channels = (int(controller.get_best_channel(to)),)

        # The mouse enters a view, or rests on the marker of a hidden cluster.
        emit('view_hovered', waveform, hovered=True)
        assert trace._hovered_channels == channels
        emit('view_hovered', waveform, hovered=False)
        assert trace._hovered_channels is None
        emit('view_hovered', scatter, hovered=True, cluster_id=1)
        assert trace._hovered_channels == channels
        emit('view_hovered', scatter, hovered=False)

        # The same spikes are drawn, as the first selected cluster, and the view goes through
        # the spikes of the merged cluster.
        assert selected_spikes() == shown
        waveforms = controller._get_traces(interval).waveforms
        assert {(w.spike_cluster, w.select_index) for w in waveforms} == {(to, 0)}
        ae(controller._trace_spike_times(), controller.model.spike_times[spike_ids])
        trace.go_to_next_spike()

        # The Waveform View keeps showing the merged cluster with another filter.
        gui.view_actions.get('switch_raw_data_filter').trigger()
        assert waveform.cluster_ids == [to]

        supervisor.merge_preview.toggle()
        emit('view_hovered', waveform, hovered=True)
        assert trace._hovered_channels == tuple(
            int(controller.get_best_channel(c)) for c in (1, 2)
        )
    finally:
        gui.close()
        controller.close()


@mark.parametrize('hidden', [False, True])
def test_merge_preview_with_primary_channels(qtbot, tempdir, hidden):
    # At every selection, the controller clears the highlighted spikes of the Waveform View. This
    # draws again the previous clusters, which the preview hides, before the view loads the new
    # ones. A view in a hidden dock keeps them until it is shown.
    controller = _mock_controller(tempdir, MyController)
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        view = gui.list_views(WaveformView)[0]
        view._dock_visible = True
        view.toggle_show_primary_channel(True)
        supervisor.select([1, 2])
        supervisor.block()
        marks = view._primary_channel_colors()
        assert set(marks) == {controller.get_best_channel(c) for c in (1, 2)}

        if hidden:
            view.defer_hidden_updates = True
            view._dock_visible = False
        supervisor.merge_preview.toggle()
        assert supervisor.merge_preview.is_active
        to = supervisor.clustering.merge_preview.to
        assert view.cluster_ids == [to]
        if not hidden:
            assert set(view._primary_channel_colors()) == {controller.get_best_channel(to)}

        # The merged cluster is gone when the views show the clusters again.
        supervisor.merge_preview.toggle()
        assert not supervisor.merge_preview.is_active
        assert view.cluster_ids == [1, 2]
        assert view._primary_channel_colors() == marks

        # Merging removes the clusters too.
        supervisor.merge_preview.toggle()
        supervisor.actions.merge()
        supervisor.block()
        assert supervisor.clustering.merge_preview is None
        assert view.cluster_ids[0] == to
        supervisor.actions.undo()
        supervisor.block()
        assert view.cluster_ids == [1, 2]
    finally:
        gui.close()
        controller.close()


def test_unit_classifier_waits_for_merge_preview():
    # The clusters of a merge preview have no spikes until the key is released: a suggestion
    # computed then would be kept.
    session = object.__new__(UnitClassifierSession)
    clustering = Clustering(np.array([0, 0, 1, 2]))
    session.supervisor = Bunch(_is_busy=False, task_logger=None, clustering=clustering)
    assert not session._is_gui_busy()
    clustering.preview_merge([0, 1])
    assert session._is_gui_busy()
    clustering.end_merge_preview()
    assert not session._is_gui_busy()
