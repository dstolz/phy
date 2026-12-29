"""Test that the trace view emphasizes the spike hovered in another view of the GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect

from phy.cluster.views import ClusterScatterView, FeatureView, TraceView, WaveformView
from phy.cluster.views.tests import _subplot_point_to_window
from phy.gui.qt import QApplication, QEvent
from phy.plot import NDC
from phy.plot.tests import mouse_move
from phy.plot.transform import Range

from .test_base import MyControllerFull, _mock_controller

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _isolated_feature_point(feature, cluster_id):
    """Window position and spike id of the most isolated spike of a cluster in a subplot of two
    features, away from the edges, so that no other spike is nearer to the mouse cursor.

    The spikes of the other selected clusters count too, and the distances are in pixels: the
    subplots may be small, and the mouse is moved to a whole pixel.

    """
    box = (0, 1)
    # The background spikes are left out: the view looks for them last.
    entries = [p for p in feature._hover_points if p.box == box and p.cluster_id is not None]
    points = np.concatenate([Range(p.data_bounds, NDC).apply(np.c_[p.x, p.y]) for p in entries])
    spike_ids = np.concatenate([p.spike_ids for p in entries])
    cluster_ids = np.concatenate([np.full(len(p.spike_ids), p.cluster_id) for p in entries])
    # The position in the window is linear in the position in the subplot.
    origin, corner = (_subplot_point_to_window(feature, box, p, NDC) for p in ((0, 0), (1, 1)))
    pixels = points * np.abs(np.subtract(corner, origin))
    candidates = np.flatnonzero((cluster_ids == cluster_id) & (np.abs(points).max(axis=1) <= 0.8))
    distances = np.linalg.norm(pixels[candidates, np.newaxis] - pixels[np.newaxis], axis=-1)
    distances[np.arange(len(candidates)), candidates] = np.inf
    k = candidates[np.argmax(distances.min(axis=1))]
    return _subplot_point_to_window(feature, box, points[k], NDC), int(spike_ids[k])


def test_trace_view_emphasizes_the_spike_hovered_in_another_view(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        trace = gui.list_views(TraceView)[0]
        feature = gui.list_views(FeatureView)[0]
        waveform = gui.list_views(WaveformView)[0]
        assert trace.hover_linked
        assert trace.hovered_waveform_duration == 1e-3 * controller.waveform_duration
        action = trace.actions.get('toggle_go_to_hovered_spike')
        assert action is not None and action.isChecked()
        trace.go_to_hovered_spike_delay = 0
        feature.hover_delay = 0
        model = controller.model
        spike_clusters = controller.supervisor.clustering.spike_clusters

        cluster_id = 2
        controller.supervisor.select([cluster_id])
        controller.supervisor.block()
        qtbot.wait(50)

        # Resting the mouse on a point of the Feature View: the trace view goes to the spike
        # and draws its waveform on the channels of its cluster.
        pos, spike_id = _isolated_feature_point(feature, cluster_id)
        assert spike_clusters[spike_id] == cluster_id
        mouse_move(qtbot, feature.canvas, pos)
        assert feature._hovered_spike_id == spike_id
        h = trace._hovered_spike
        assert (h.spike_id, h.cluster_id) == (spike_id, cluster_id)
        assert h.spike_time == model.spike_times[spike_id]
        assert h.channel_ids.tolist() == list(controller.get_channel_amplitudes(cluster_id)[0])
        assert trace._in_interval(h.spike_time)
        assert not trace.hover_visual._hidden and not trace.hover_band_visual._hidden
        assert trace.status.endswith(f' Spike {spike_id:,} (cluster {cluster_id}).')

        # Leaving the Feature View ends the emphasis, and the trace view stays.
        interval = trace.interval
        QApplication.sendEvent(feature.canvas, QEvent(QEvent.Leave))
        assert trace._hovered_spike is None
        assert trace.hover_visual._hidden and trace.hover_band_visual._hidden
        assert trace.interval == interval

        # A waveform hovered in the Waveform View, of a spike of a cluster that is not
        # selected and whose waveform the trace view therefore does not draw.
        others = np.flatnonzero(spike_clusters == 5)
        other = int(others[len(others) // 2])
        emit('spike_hovered', waveform, spike_id=other)
        h = trace._hovered_spike
        assert (h.spike_id, h.cluster_id) == (other, 5)
        assert trace._in_interval(model.spike_times[other])
        assert not trace.hover_visual._hidden

        # The trace view itself and the views of another GUI do not change it.
        emit('spike_hovered', trace, spike_id=None)
        emit('spike_hovered', object(), spike_id=None)
        assert trace._hovered_spike.spike_id == other

        # The cluster comes from the live clustering.
        merged = controller.supervisor.clustering.merge([5, 6]).added[0]
        emit('spike_hovered', waveform, spike_id=other)
        assert trace._hovered_spike.cluster_id == merged
        assert trace._hovered_spike.channel_ids.tolist() == list(
            controller.get_channel_amplitudes(merged)[0]
        )
        emit('spike_hovered', waveform, spike_id=None)
        assert trace._hovered_spike is None

        # Closed, the trace view no longer listens.
        trace.dock.close()
        qtbot.wait(10)
        emit('spike_hovered', waveform, spike_id=other)
        assert trace._hovered_spike is None
    finally:
        gui.close()
        controller.close()


def test_trace_view_zooms_to_the_clusters_hovered_in_another_view(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        trace = gui.list_views(TraceView)[0]
        feature = gui.list_views(FeatureView)[0]
        waveform = gui.list_views(WaveformView)[0]
        scatter = gui.list_views(ClusterScatterView)[0]
        trace._dock_visible = True
        trace.go_to_hovered_spike = False
        trace.zoom_to_hovered_channels_delay = trace.zoom_back_delay = 0
        feature.hover_delay = 0
        panzoom = trace.canvas.panzoom

        def channels(*cluster_ids):
            return tuple(int(controller.get_best_channel(c)) for c in cluster_ids)

        def leave(view):
            QApplication.sendEvent(view.canvas, QEvent(QEvent.Leave))

        controller.supervisor.select([2, 5])
        controller.supervisor.block()
        qtbot.wait(50)

        # Off by default.
        center = (waveform.canvas.width() // 2, waveform.canvas.height() // 2)
        mouse_move(qtbot, waveform.canvas, center)
        assert trace._hovered_channels is None
        leave(waveform)
        trace.actions.get('toggle_zoom_to_hovered_channels').trigger()

        # Anywhere over the Waveform View, although it does not highlight the waveforms.
        assert not waveform.highlight_waveform_on_hover
        mouse_move(qtbot, waveform.canvas, center)
        assert trace._hovered_channels == channels(2, 5)
        assert trace._hover_zoom is not None

        # The selection changes under the mouse.
        controller.supervisor.select([2])
        controller.supervisor.block()
        assert trace._hovered_channels == channels(2)
        leave(waveform)
        assert trace._hovered_channels is None and trace._hover_zoom is None
        assert panzoom.zoom[1] == 1

        # A spike in the Feature View narrows the zoom to its cluster until the mouse leaves.
        controller.supervisor.select([2, 5])
        controller.supervisor.block()
        qtbot.wait(50)
        pos, _ = _isolated_feature_point(feature, 5)
        mouse_move(qtbot, feature.canvas, pos)
        assert trace._hovered_channels == channels(5)
        emit('spike_hovered', feature, spike_id=None)
        assert trace._hovered_channels == channels(5)
        leave(feature)
        assert trace._hovered_channels is None

        # A cluster in the Cluster Scatter View, whether or not it is selected.
        QApplication.sendEvent(scatter.canvas, QEvent(QEvent.Enter))
        assert trace._hovered_channels is None
        scatter._set_view_hovered(True, 7)
        assert trace._hovered_channels == channels(7)
        leave(scatter)
        assert trace._hovered_channels is None

        # Views of another GUI do not change it, and closing the hovered view zooms back out.
        emit('view_hovered', object(), hovered=True)
        assert trace._hovered_channels is None
        mouse_move(qtbot, waveform.canvas, center)
        assert trace._hovered_channels == channels(2, 5)
        waveform.dock.close()
        qtbot.wait(10)
        assert trace._hovered_channels is None

        # Closed, the trace view no longer listens.
        trace.dock.close()
        qtbot.wait(10)
        emit('view_hovered', feature, hovered=True)
        assert trace._hovered_channels is None
    finally:
        gui.close()
        controller.close()


def test_cluster_scatter_view_sends_the_hovered_cluster(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        scatter = gui.list_views(ClusterScatterView)[0]
        targets = {(10, 10): (7, 'cluster 7', None)}
        scatter._hover_target = targets.get
        scatter.show_waveform_on_hover = False
        received = []

        @connect(event='view_hovered', sender=scatter)
        def on_view_hovered(sender, hovered=False, cluster_id=None):
            received.append((hovered, cluster_id))

        try:
            # Beside a marker, the last cluster stays hovered until the mouse leaves.
            for pos in ((5, 5), (10, 10), (12, 12)):
                scatter.on_mouse_move(Bunch(pos=pos, button=None))
            assert received == [(True, 7)]
            QApplication.sendEvent(scatter.canvas, QEvent(QEvent.Leave))
            assert received == [(True, 7), (False, None)]
        finally:
            unconnect(on_view_hovered)
    finally:
        gui.close()
        controller.close()
