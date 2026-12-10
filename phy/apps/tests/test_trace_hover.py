"""Test that the trace view emphasizes the spike hovered in another view of the GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import emit

from phy.cluster.views import FeatureView, TraceView, WaveformView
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
    features, away from the edges, so that no other spike is nearer to the mouse cursor."""
    entry = next(
        p for p in feature._hover_points if p.cluster_id == cluster_id and p.box == (0, 1)
    )
    points = Range(entry.data_bounds, NDC).apply(np.c_[entry.x, entry.y])
    distances = np.sqrt(((points[:, np.newaxis] - points[np.newaxis]) ** 2).sum(axis=-1))
    np.fill_diagonal(distances, np.inf)
    isolation = distances.min(axis=1)
    isolation[np.abs(points).max(axis=1) > 0.8] = -1
    k = int(np.argmax(isolation))
    pos = _subplot_point_to_window(feature, (0, 1), points[k], NDC)
    return pos, int(entry.spike_ids[k])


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
