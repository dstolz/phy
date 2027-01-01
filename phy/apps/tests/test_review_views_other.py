"""Regression tests of the views that follow the channel, component and settings of a dataset."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import emit
from phylib.utils.event import _EVENT

from phy.cluster.views import AmplitudeView, FeatureView

from .test_base import MyControllerFull, MyModel
from .test_separability_view import _controller

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _feature_amplitudes(controller, spike_ids, cluster_id):
    return np.asarray(controller._resolve_spike_amplitudes(spike_ids, 'feature', cluster_id))


def _n_feature_handlers():
    events = ('selected_feature_changed', 'selected_channel_changed')
    return sum(callback[0] in events for callback in _EVENT._callbacks)


def test_missed_spikes_view_follows_the_feature_view(qtbot, tempdir):
    controller, features = _controller(tempdir)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        n_handlers = _n_feature_handlers()
        view = gui.create_and_add_view('MissedSpikesView')
        controller.supervisor.select([0])
        controller.supervisor.block()
        channel_id = int(controller.get_best_channels(0)[1])
        feature_view = gui.list_views(FeatureView)[0]

        # Template amplitudes do not depend on the feature.
        bunch = view._bunchs[0]
        emit('select_feature', feature_view, dim='x', channel_id=channel_id, pc=1)
        assert view._bunchs[0] is bunch

        # The Amplitude View shows the feature clicked in the Feature View, and so does this view.
        view.amplitudes_type = 'feature'
        for pc in (1, 2):
            emit('select_feature', feature_view, dim='x', channel_id=channel_id, pc=pc)
            bunch = view._bunchs[0]
            expected = features[bunch.spike_ids, channel_id, pc]
            np.testing.assert_allclose(bunch.sign * bunch.values, expected)

        view.dock.close()
        qtbot.wait(10)
        assert _n_feature_handlers() == n_handlers
    finally:
        gui.close()
        controller.close()


def test_threshold_previews_use_the_clicked_channel(qtbot, tempdir):
    controller, features = _controller(tempdir)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        views = [gui.create_and_add_view(n) for n in ('SeparabilityView', 'MissedSpikesView')]
        controller.supervisor.select([0])
        controller.supervisor.block()
        amplitude = gui.list_views(AmplitudeView)[0]
        feature_view = gui.list_views(FeatureView)[0]
        amplitude.amplitudes_type = 'feature'
        amplitude.plot()

        def sampled(view):
            own = dict(view._displayed_spikes_by_cluster())
            return np.asarray(own[0])

        def check(threshold):
            # What the Alt+right drag in the Amplitude View does.
            amplitude.split_threshold = threshold
            emit(
                'amplitude_split_preview_changed',
                amplitude,
                cluster_id=0,
                amplitudes_type='feature',
                threshold=threshold,
            )
            for view in views:
                ids = sampled(view)
                # The split takes the spikes below the threshold on the selected channel.
                below = ids[_feature_amplitudes(controller, ids, 0) < threshold]
                assert 0 < len(below) < len(ids)
                np.testing.assert_array_equal(np.sort(view._split_preview_spike_ids), below)

        check(0.0)
        channel_id = int(controller.get_best_channels(0)[1])
        emit('select_feature', feature_view, dim='x', channel_id=channel_id, pc=1)
        assert amplitude.split_threshold is None
        check(0.0)
    finally:
        gui.close()
        controller.close()


def test_detection_thresholds_are_restored(qtbot, tempdir):
    for session in range(2):
        controller = MyControllerFull(
            dir_path=tempdir,
            config_dir=tempdir / 'config',
            model=MyModel(),
            clear_cache=session == 0,
            enable_threading=False,
        )
        gui = controller.create_gui(do_prompt_save=False)
        try:
            with qtbot.waitExposed(gui):
                gui.show()
            views = [v for v in gui.views if v.name == 'MissedSpikesView']
            view = views[0] if views else gui.create_and_add_view('MissedSpikesView')
            controller.supervisor.select([0])
            controller.supervisor.block()
            if session == 0:
                view.set_detection_threshold(0.9)
            assert view.detection_thresholds == {'template': 0.9}
            assert view._bunchs[0].estimate.threshold == 0.9
        finally:
            gui.close()
            controller.close()
