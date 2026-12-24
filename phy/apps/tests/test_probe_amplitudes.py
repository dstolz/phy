"""Test the spike amplitudes on channels that the controller gives to the probe view."""

import numpy as np
from phylib.utils import Bunch

from phy.cluster.views import ProbeView

from .test_base import MyController, MyControllerW, _mock_controller


def test_channel_spike_amplitudes(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    try:
        # Two spikes, three samples, two channels: the largest value may be negative.
        data = np.array(
            [[[1, 0], [-5, 2], [3, 0]], [[7, 0], [0, -4], [0, 1]]],
            dtype=np.float32,
        )
        controller._get_waveforms = lambda cluster_id: Bunch(data=data, channel_ids=[4, 6])
        channel_ids, amplitudes = controller._get_channel_spike_amplitudes(0)
        assert channel_ids == [4, 6]
        assert amplitudes.tolist() == [6, 3]

        controller._get_waveforms = lambda cluster_id: Bunch(data=data[:0], channel_ids=[4, 6])
        assert controller._get_channel_spike_amplitudes(0) is None

        # As in the Template GUI without raw data nor stored waveforms.
        controller._get_waveforms_dict = dict
        assert controller._get_channel_spike_amplitudes(0) is None
    finally:
        controller.close()


def test_probe_view_amplitudes(qtbot, tempdir):
    for cls in (MyController, MyControllerW):
        controller = _mock_controller(tempdir, cls)
        try:
            view = controller.create_probe_view()
            view.on_select(cluster_ids=[0, 1])
            sizes = view._get_clu_sizes([0, 1])
            if cls is MyController:
                assert set(sizes) == {view.selected_marker_size}
            else:
                assert sizes.max() == view.max_amplitude_marker_size
            view.canvas.close()
        finally:
            controller.close()


def test_raw_data_filter_updates_probe_view(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    gui = controller.create_gui(do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()
    try:
        controller.supervisor.select([0])
        controller.supervisor.block()
        (view,) = gui.list_views(ProbeView)
        filters = []
        view.channel_amplitudes = lambda cluster_id: filters.append(
            controller.raw_data_filter.current
        )
        gui.view_actions.switch_raw_data_filter()
        assert filters == [controller.raw_data_filter.current]
    finally:
        gui.close()
        controller.close()
