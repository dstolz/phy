"""Test the Missed Spikes View in a controller's GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import emit

from phy.cluster.views import AmplitudeView, MissedSpikesView

from .test_base import MyControllerFull, MyControllerW, _mock_controller

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_missed_spikes_view_samples_the_cluster(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    controller.n_spikes_detection = 100
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        view = gui.create_and_add_view('MissedSpikesView')
        assert isinstance(view, MissedSpikesView)
        assert view.amplitudes_type == 'template'
        assert 'raw' not in view.amplitudes
        supervisor.select([0])
        supervisor.block()

        bunch = view._bunchs[0]
        cluster_spikes = supervisor.clustering.spikes_per_cluster[0]
        assert bunch.n_spikes == len(cluster_spikes)
        assert len(bunch.spike_ids) == 100
        assert np.isin(bunch.spike_ids, cluster_spikes).all()
        np.testing.assert_array_equal(bunch.values, controller.model.amplitudes[bunch.spike_ids])
        assert bunch.estimate.n_detected == len(cluster_spikes)
        assert bunch.estimate.fraction is not None
    finally:
        gui.close()
        controller.close()


def test_missed_spikes_view_previews_the_amplitude_view_threshold(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        view = gui.create_and_add_view('MissedSpikesView')
        supervisor.select([0])
        supervisor.block()
        amplitude = gui.list_views(AmplitudeView)[0]
        amplitude.amplitudes_type = 'template'
        amplitude.plot()

        # Place the threshold as the Alt+right drag does.
        threshold = float(np.median(view._bunchs[0].values))
        amplitude.split_threshold = threshold
        amplitude.activate_split_selection()
        amplitude._replot_displayed_amplitudes()
        emit(
            'amplitude_split_preview_changed',
            amplitude,
            cluster_id=0,
            amplitudes_type='template',
            threshold=threshold,
        )
        bunch = view._bunchs[0]
        below = bunch.spike_ids[controller.model.amplitudes[bunch.spike_ids] < threshold]
        np.testing.assert_array_equal(view._split_preview_spike_ids, below)
        kept = bunch.preview[1]
        assert kept.threshold >= threshold
        assert kept.fraction > bunch.estimate.fraction

        # Clearing the threshold in the Amplitude View stops the preview.
        amplitude.clear_amplitude_split_threshold()
        assert view._split_preview is None
        assert view._bunchs[0].preview is None
    finally:
        gui.close()
        controller.close()


def test_missed_spikes_view_needs_a_fast_amplitude_type(tempdir):
    # Raw amplitudes only: the view would load the raw data of every sampled spike.
    controller = _mock_controller(tempdir, MyControllerW)
    try:
        assert controller.create_missed_spikes_view() is None
    finally:
        controller.close()
