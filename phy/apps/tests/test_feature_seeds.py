"""Test the k-means seeds of the Feature View in a GUI."""

import numpy as np

from phy.cluster.views import FeatureView, WaveformView
from phy.plot import NDC
from phy.plot.tests import mouse_click

from ...cluster.views.tests import _subplot_point_to_window
from .test_base import MyControllerF, MyControllerFull, MyModel, _mock_controller

_CLUSTER = 0


def _two_units(model, p=0.5):
    """Make two units in every cluster, on either side of zero on every feature. Return the unit of
    every spike, which is 1 with the probability `p`."""
    unit = (np.random.default_rng(0).random(MyModel.n_spikes) < p).astype(np.int64)
    # The mock model draws new random features at every call: make them stable.
    features = np.random.default_rng(1).normal(size=MyModel.features.shape)
    features += 4 * (2 * unit - 1)[:, np.newaxis, np.newaxis]
    model.get_features = lambda spike_ids, channel_ids: features[np.asarray(spike_ids)][
        :, np.asarray(channel_ids), :
    ].copy()
    return unit


def _place_seeds(qtbot, view):
    """Place a seed on each of the two units."""
    for sign in (-1, 1):
        pos = _subplot_point_to_window(view, (0, 1), np.array([4, 4]) * sign / view._lim, NDC)
        mouse_click(qtbot, view.canvas, pos, modifiers=('Shift',))


def test_split_with_seeds(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerF)
    model, supervisor = controller.model, controller.supervisor
    cluster_spikes = np.flatnonzero(model.spike_clusters == _CLUSTER)
    unit = _two_units(model)
    # The view displays some of the spikes only.
    controller.n_spikes_features = 100
    assert len(cluster_spikes) > 200

    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([_CLUSTER])
        supervisor.block()
        view = gui.list_views(FeatureView)[0]
        qtbot.waitUntil(lambda: view.cluster_ids == [_CLUSTER])
        _place_seeds(qtbot, view)
        assert view._seed_groups.counts.sum() == 100

        before = supervisor.clustering.spike_clusters.copy()
        # A split with a label is for one new cluster.
        supervisor.actions.split_good()
        supervisor.block()
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)
        assert view.n_seeds == 2

        # Every spike of the cluster goes to the cluster of its unit.
        supervisor.actions.split()
        supervisor.block()
        after = supervisor.clustering.spike_clusters.copy()
        new = [np.unique(after[cluster_spikes[unit[cluster_spikes] == k]]) for k in (0, 1)]
        assert len(new[0]) == len(new[1]) == 1 and new[0] != new[1]
        assert set(supervisor.selected) == {int(new[0][0]), int(new[1][0])}
        others = np.setdiff1d(np.arange(MyModel.n_spikes), cluster_spikes)
        np.testing.assert_array_equal(after[others], before[others])
        # The seeds were for the old cluster.
        assert not view.n_seeds

        supervisor.actions.undo()
        supervisor.block()
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)
        assert supervisor.selected == [_CLUSTER]
        assert not view.n_seeds
    finally:
        gui.close()
        controller.close()


def test_seed_groups_in_the_waveform_view(qtbot, tempdir):
    """The waveforms have the colors of the clusters that the split makes."""
    controller = _mock_controller(tempdir, MyControllerFull)
    supervisor = controller.supervisor
    unit = _two_units(controller.model, p=0.2)
    controller.n_spikes_waveforms = 20

    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        feature_view = gui.list_views(FeatureView)[0]
        view = gui.list_views(WaveformView)[0]
        supervisor.select([_CLUSTER])
        supervisor.block()
        qtbot.waitUntil(lambda: feature_view.cluster_ids == view.cluster_ids == [_CLUSTER])
        _place_seeds(qtbot, feature_view)
        # The status bar of the view tells what to do to see the groups.
        assert view.waveforms_type == 'templates'
        assert 'show the individual waveforms' in view.dock.status
        view.waveforms_type = 'waveforms'
        view.plot()
        qtbot.waitUntil(lambda: view.dock.status.startswith('seed groups: 20 + 20 waveforms'))
        (bunch,) = view._displayed_bunchs
        np.testing.assert_array_equal(bunch.split_groups, unit[bunch.spike_ids])
        assert not view.split_group_waveform_visual._hidden

        supervisor.actions.split()
        supervisor.block()
        qtbot.waitUntil(lambda: len(view.cluster_ids) == 2)
        assert view.split_group_waveform_visual._hidden
        assert 'seed groups' not in view.dock.status
    finally:
        gui.close()
        controller.close()
