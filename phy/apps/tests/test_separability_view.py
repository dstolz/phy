"""Test the Separability View in a controller's GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import emit
from phylib.utils.event import _EVENT
from pytest import approx

from phy.cluster.views import AmplitudeView, SeparabilityView

from .test_base import MyController, MyControllerFull, MyModel, _mock_controller

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


def _features(model):
    """Features that depend on the spike, unlike those of the mock model: unit Gaussians, with
    cluster 1 at 5 standard deviations from the others on the first component of channel 1."""
    features = np.random.default_rng(0).normal(
        size=(model.n_spikes, model.n_channels, model.n_pcs)
    )
    features[model.spike_clusters == 1, 1, 0] += 5
    return features


def _controller(tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    model = controller.model
    features = _features(model)
    model.get_features = lambda spike_ids, channel_ids: features[spike_ids][:, channel_ids]
    return controller, features


def _open(qtbot, controller):
    gui = controller.create_gui(do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()
    view = gui.create_and_add_view('SeparabilityView')
    assert isinstance(view, SeparabilityView)
    return gui, view


def _n_handlers():
    return len(_EVENT._callbacks)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_separability_view_compares_the_selected_clusters(qtbot, tempdir):
    controller, features = _controller(tempdir)
    supervisor = controller.supervisor
    gui, view = _open(qtbot, controller)
    try:
        view.set_n_spikes(300)
        supervisor.select([0, 1, 2])
        supervisor.block()

        # A sample of each cluster, with the features of the model.
        loaded = view._loaded
        assert [c.cluster_id for c in loaded.clusters] == [0, 1, 2]
        spikes_per_cluster = supervisor.clustering.spikes_per_cluster
        for cluster in loaded.clusters:
            cluster_spikes = spikes_per_cluster[cluster.cluster_id]
            assert cluster.n_spikes == len(cluster_spikes)
            assert len(cluster.spike_ids) == 300
            assert np.isin(cluster.spike_ids, cluster_spikes).all()
            np.testing.assert_array_equal(
                cluster.data, features[cluster.spike_ids][:, loaded.channel_ids]
            )
        # The best channels of the three clusters, those of the first one first.
        assert list(loaded.channel_ids[:5]) == list(controller.get_best_channels(0))
        assert set(loaded.channel_ids) == {
            int(c) for i in (0, 1, 2) for c in controller.get_best_channels(i)
        }

        assert [p.kind for p in view._panels] == ['pair', 'pair']
        first, second = (p.separability for p in view._panels)
        # Cluster 1 is 5 standard deviations away on channel 1, which is among the 4 compared.
        assert view._panels[0].lines[0].startswith("0 vs 1: d' ")
        assert 4 < first.d_prime < 6
        assert first.misclassified < 0.03
        assert second.d_prime < 0.5
        assert (first.n_a, first.n_b, first.n_dims) == (300, 300, 4 * MyModel.n_pcs)

        # Hovering the histogram of a cluster highlights its row in the cluster tables.
        view._set_hover((0, 1, 0))
        assert view.hovered_cluster_ids == [1]
        assert supervisor.cluster_view._highlighted_ids == {1}
        view._set_hover(None)
        assert not supervisor.cluster_view._highlighted_ids

        # Closing the view while hovering clears the highlight and removes its handlers.
        view._set_hover((0, 0, 0))
        assert supervisor.cluster_view._highlighted_ids == {0}
        n_handlers = _n_handlers()
        view.dock.close()
        qtbot.wait(50)
        assert not supervisor.cluster_view._highlighted_ids
        assert _n_handlers() < n_handlers
        emit('highlight_clusters', view, cluster_ids=[2])
        assert not supervisor.cluster_view._highlighted_ids
    finally:
        gui.close()
        controller.close()


def test_separability_view_isolation_and_previews(qtbot, tempdir):
    controller, features = _controller(tempdir)
    supervisor = controller.supervisor
    gui, view = _open(qtbot, controller)
    try:
        view.set_n_spikes(400)
        supervisor.select([1])
        supervisor.block()

        panel = view._panels[0]
        assert panel.kind == 'isolation'
        isolation = panel.isolation
        n_own = len(supervisor.clustering.spikes_per_cluster[1])
        assert (isolation.n_own, isolation.n_own_total) == (400, n_own)
        # The other spikes are those of the clusters with one of the compared channels among
        # their best channels: every such cluster gives the same fraction of its spikes.
        channels = set(np.asarray(view._loaded.channel_ids)[view._loaded.clusters[0].channels])
        neighbors = [
            c
            for c in supervisor.clustering.cluster_ids
            if c != 1 and channels.intersection(controller.get_best_channels(c))
        ]
        n_other = sum(len(supervisor.clustering.spikes_per_cluster[c]) for c in neighbors)
        assert isolation.n_other_total == n_other
        assert isolation.n_other == approx(10 * 400, abs=len(neighbors))
        assert f'in {len(neighbors)} clusters' in panel.lines[1]
        # Well isolated: 5 standard deviations away from every other cluster.
        assert isolation.nn_hit_rate > 0.7
        assert isolation.l_ratio is not None
        assert n_own < n_other and isolation.isolation_distance > MyModel.n_pcs * 4

        # The Amplitude View threshold: the spikes it would split off against the others.
        amplitude = gui.list_views(AmplitudeView)[0]
        amplitude.amplitudes_type = 'template'
        amplitude.plot()
        sampled = view._loaded.clusters[0].spike_ids
        threshold = float(np.median(controller.model.amplitudes[sampled]))
        amplitude.split_threshold = threshold
        amplitude.activate_split_selection()
        amplitude._replot_displayed_amplitudes()
        emit(
            'amplitude_split_preview_changed',
            amplitude,
            cluster_id=1,
            amplitudes_type='template',
            threshold=threshold,
        )
        below = sampled[controller.model.amplitudes[sampled] < threshold]
        np.testing.assert_array_equal(view._split_preview_spike_ids, below)
        panel = view._panels[0]
        assert panel.kind == 'pair'
        assert panel.lines[0].startswith("1: split off vs kept: d' ")
        assert panel.separability.n_b == len(below)
        # The amplitudes are unrelated to the features: one lump.
        assert panel.separability.d_prime < 0.6
        amplitude.clear_amplitude_split_threshold()
        assert view._split_preview is None
        assert view._panels[0].kind == 'isolation'

        # A merge preview shows the isolation of the cluster that the merge would create.
        supervisor.select([1, 2])
        supervisor.block()
        assert [p.kind for p in view._panels] == ['pair']
        spike_clusters = supervisor.clustering.spike_clusters.copy()
        supervisor.merge_preview.toggle()
        supervisor.block()
        assert len(view.cluster_ids) == 1 and view.cluster_ids[0] not in (1, 2)
        merged = view._panels[0]
        assert merged.kind == 'isolation'
        assert merged.isolation.n_own_total == sum(
            len(supervisor.clustering.spikes_per_cluster[c]) for c in view.cluster_ids
        )
        supervisor.merge_preview.toggle()
        supervisor.block()
        assert list(view.cluster_ids) == [1, 2]
        assert [p.kind for p in view._panels] == ['pair']
        # The view changed nothing.
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, spike_clusters)
    finally:
        gui.close()
        controller.close()


def test_separability_view_of_a_cluster_that_lost_its_spikes(qtbot, tempdir):
    controller, _ = _controller(tempdir)
    supervisor = controller.supervisor
    gui, view = _open(qtbot, controller)
    try:
        supervisor.select([0, 1])
        supervisor.block()
        assert view._panels[0].kind == 'pair'
        supervisor.move_spikes_to_noise(supervisor.clustering.spikes_per_cluster[1])
        supervisor.block()
        assert 1 not in supervisor.clustering.cluster_ids

        # A view can still be asked for the clusters selected before: it says why it is empty.
        for cluster_ids in ([0, 1], [1, 0], [1]):
            view.on_select(cluster_ids=cluster_ids)
            assert [panel.kind for panel in view._panels] == ['message']
    finally:
        gui.close()
        controller.close()


def test_separability_view_needs_saved_features(tempdir):
    # No features.
    controller = _mock_controller(tempdir, MyController)
    try:
        assert 'SeparabilityView' not in controller.view_creator
    finally:
        controller.close()
    # Features computed from a subset of waveforms.
    controller = _mock_controller(tempdir, MyControllerFull)
    try:
        controller.model.features = None
        assert controller.create_separability_view() is None
    finally:
        controller.close()
