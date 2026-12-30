"""Test the time axis of the Feature View in a GUI."""

import numpy as np
import pytest

from phy.cluster.views import FeatureView

from .test_base import MyControllerF, _mock_controller

_CLUSTER = 0
_N_SPIKES = 100


@pytest.mark.parametrize('joint_pcs', [False, True])
def test_time_axis_is_that_of_the_displayed_spikes(qtbot, tempdir, joint_pcs):
    """The controller takes random spikes of a large cluster: the times and the features must be
    those of the same spikes."""
    controller = _mock_controller(tempdir, MyControllerF)
    model, supervisor = controller.model, controller.supervisor
    controller.n_spikes_features = _N_SPIKES
    assert np.count_nonzero(model.spike_clusters == _CLUSTER) > 2 * _N_SPIKES

    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([_CLUSTER])
        supervisor.block()
        view = gui.list_views(FeatureView)[0]
        qtbot.waitUntil(lambda: view.cluster_ids == [_CLUSTER])
        view.joint_pcs = joint_pcs

        def check(times):
            time_boxes = {(i, j) for i, j, dim_x, _ in view._iter_subplots() if dim_x == 'time'}
            assert time_boxes
            points = [p for p in view._hover_points if p.box in time_boxes]
            # The selected cluster and the background.
            assert len(points) == 2 * len(time_boxes)
            for p in points:
                np.testing.assert_allclose(p.x, times[p.spike_ids])
                assert p.data_bounds[0] == 0
                assert p.data_bounds[2] == pytest.approx(model.duration)
                if p.cluster_id is not None:
                    assert len(p.spike_ids) == _N_SPIKES

        check(model.spike_times)
        # The times of the reordered spikes.
        model.spike_times_reordered = model.spike_times[::-1].copy()
        gui.view_actions.toggle_spike_reorder(True)
        check(model.spike_times_reordered)
        gui.view_actions.toggle_spike_reorder(False)
        check(model.spike_times)
    finally:
        gui.close()
        controller.close()
