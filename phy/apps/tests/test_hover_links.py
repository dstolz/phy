"""Test the spike under the mouse cursor shared by the views of a GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import emit

from phy.cluster.views import FeatureView, WaveformView

from .test_base import MyControllerFull, _mock_controller

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_waveform_under_the_cursor_is_highlighted_in_the_feature_view(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    # The mock model draws new random features at every call: make them stable, as a spike can be
    # both in the cluster and among the background spikes.
    features = controller.model.features
    controller.model.get_features = lambda spike_ids, channel_ids: features[np.asarray(spike_ids)][
        :, np.asarray(channel_ids), :
    ].copy()
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        feature = gui.list_views(FeatureView)[0]
        waveform = gui.list_views(WaveformView)[0]
        controller.supervisor.select([2])
        controller.supervisor.block()
        qtbot.wait(50)
        waveform.waveforms_type = 'waveforms'
        waveform.plot()
        waveform.toggle_highlight_waveform_on_hover(True)

        # A waveform under the cursor in the Waveform View.
        traces = waveform._hoverable_traces()[0]
        spike_id = int(traces.spike_ids[3])
        waveform._set_hovered_trace((0, 3))
        assert feature._linked_hover_spike_id == spike_id
        assert not feature.hover_visual._hidden
        points = feature._spike_subplot_points(spike_id)
        assert len(points) == feature.n_rows * feature.n_cols
        # The Waveform View does not take its own spike for one hovered in another view.
        assert waveform._linked_hover is None

        # Its position in every subplot is the one of the spike's features.
        displayed = [p for p in feature._hover_points if p.cluster_id == 2]
        for entry in displayed:
            found = np.flatnonzero(entry.spike_ids == spike_id)
            if len(found):
                point = next(p for p in points if p.box == entry.box)
                assert (point.x, point.y) == (entry.x[found[0]], entry.y[found[0]])

        # Away from every waveform, the Feature View stops highlighting it.
        waveform._set_hovered_trace(None)
        assert feature._linked_hover_spike_id is None
        assert feature.hover_visual._hidden

        # A view of another GUI does not change it.
        waveform._set_hovered_trace((0, 3))
        emit('spike_hovered', object(), spike_id=None)
        assert feature._linked_hover_spike_id == spike_id

        # The Feature View's own hover goes to the Waveform View, not back to itself.
        waveform._set_hovered_trace(None)
        emit('spike_hovered', feature, spike_id=spike_id)
        assert feature._linked_hover_spike_id is None
        assert waveform._linked_hover.spike_id == spike_id
    finally:
        gui.close()
        controller.close()
