"""Test the d' similarity in a controller, its GUI and the Similarity Matrix View."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import approx, fixture

from phy.cluster._separability import d_prime_overlap
from phy.cluster.views import SeparabilityView, SimilarityMatrixView

from .test_base import MyControllerFull, MyControllerTmp, _mock_controller

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

_CLUSTERS = [0, 1, 2]


@fixture
def controller(tempdir):
    """The features are unit Gaussians, with cluster 1 at 5 standard deviations from the others on
    channel 1. Clusters 0 and 3 have no channel with features in common."""
    controller = _mock_controller(tempdir, MyControllerFull)
    model = controller.model
    rng = np.random.default_rng(0)
    features = rng.normal(size=(model.n_spikes, model.n_channels, model.n_pcs))
    features[model.spike_clusters == 1, 1, 0] += 5
    features[model.spike_clusters == 0, 4:] = np.nan
    features[model.spike_clusters == 3, :4] = np.nan
    controller.n_loads = 0

    def get_features(spike_ids, channel_ids):
        controller.n_loads += 1
        return features[spike_ids][:, channel_ids]

    model.get_features = get_features
    yield controller
    controller.close()


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_d_prime_between_clusters(controller):
    assert controller.get_d_prime(0, 1) == approx(5, abs=0.5)
    assert controller.get_d_prime(0, 2) < 0.5
    # The order of the clusters does not matter, and nothing is loaded again.
    n_loads = controller.n_loads
    assert controller.get_d_prime(1, 0) == controller.get_d_prime(0, 1)
    assert controller.n_loads == n_loads
    # No shared channel with features.
    assert controller.get_d_prime(0, 3) is None
    # The settings are not ignored once a value is in the cache.
    controller.d_prime_n_spikes = 100
    assert controller.get_d_prime(0, 1) == approx(5, abs=1.5)
    assert controller.n_loads > n_loads


def test_d_prime_does_not_depend_on_the_order(controller):
    """Clusters 1 and 2 have different best channels."""
    d = controller.get_d_prime(1, 2)
    controller._d_primes.clear()
    assert controller.get_d_prime(2, 1) == d


def test_d_prime_similarity_ranking(controller):
    assert controller.similarity != 'd_prime'
    assert controller.similarity_columns['d_prime'] == ('d_prime',)
    similar = controller.d_prime_similarity(0)
    ids = [c for c, _, _ in similar]
    scores = [s for _, s, _ in similar]
    d = [info['d_prime'] for _, _, info in similar]
    assert 0 not in ids and 3 not in ids and {1, 2} <= set(ids)
    assert scores == sorted(scores, reverse=True) and d == sorted(d)
    assert all(0 <= s <= 1 for s in scores)
    # The most separable cluster is the last one.
    assert ids[-1] == 1
    assert scores[-1] == approx(d_prime_overlap(d[-1]), abs=0.01)


def test_d_prime_similarity_needs_features(tempdir):
    controller = _mock_controller(tempdir, MyControllerTmp)
    assert 'd_prime' not in controller.similarity_functions
    controller.close()


def test_d_prime_follows_the_clustering(controller):
    """Neither a merge preview nor the clusters it hides leave a wrong value in the cache."""
    clustering = controller.supervisor.clustering
    to = clustering.preview_merge([1, 2])
    preview = controller.get_d_prime(0, to)
    assert preview is not None
    assert controller.get_d_prime(0, 1) is None
    clustering.end_merge_preview()
    assert controller.get_d_prime(0, 1) == approx(5, abs=0.5)

    # The same id, for other spikes.
    assert clustering.merge([2, 4]).added == [to]
    merged = controller.get_d_prime(0, to)
    assert merged < 0.5 and merged != preview

    # Two random halves of a cluster are not separable.
    spike_ids = clustering.spikes_per_cluster[1]
    labels = np.random.default_rng(1).integers(0, 2, size=len(spike_ids))
    a, b = clustering.split(spike_ids, labels).added[:2]
    assert controller.get_d_prime(a, b) < 0.6
    assert controller.get_d_prime(0, a) == approx(5, abs=0.7)


def test_d_prime_in_the_gui(qtbot, controller):
    gui = controller.create_gui(do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()
    supervisor = controller.supervisor
    try:
        assert controller._similarity_actions['d_prime'].text() == "d'"
        view = gui.create_and_add_view(SimilarityMatrixView.__name__)
        supervisor.select([*_CLUSTERS, 3])
        supervisor.block()

        # The view alone.
        while view.similarity_name != 'd_prime':
            view.next_similarity_metric()
        matrix = view.matrices[0]
        # The rows follow the order of the cluster table.
        row = {c: i for i, c in enumerate(matrix.cluster_ids)}
        assert set(row) == {*_CLUSTERS, 3}
        for a in _CLUSTERS:
            for b in _CLUSTERS:
                if a != b:
                    i, j = row[a], row[b]
                    d = controller.get_d_prime(a, b)
                    assert matrix.shown[i, j] == d
                    # The color is that of the similarity: brighter for less separable clusters.
                    assert matrix.values[i, j] == approx(d_prime_overlap(d))
        assert matrix.values[row[0], row[2]] > matrix.values[row[0], row[1]]
        np.testing.assert_array_equal(matrix.values, matrix.values.T)
        assert np.isnan(matrix.shown[row[0], row[3]])
        assert np.isnan(matrix.values[row[0], row[3]])
        view._set_hover((0, row[0], row[1]))
        assert view.status == f"0 vs 1: {controller.get_d_prime(0, 1):.3f} (d')"
        view._set_hover((0, row[0], row[3]))
        assert view.status == "0 vs 3: no value (d')"
        view._set_hover(None)
        view.canvas.grab()

        # Sorting moves the numbers with the clusters.
        view.toggle_sort_by_similarity(True)
        matrix = view.matrices[0]
        for i, a in enumerate(matrix.cluster_ids):
            for j, b in enumerate(matrix.cluster_ids):
                if i != j:
                    d = controller.get_d_prime(a, b)
                    np.testing.assert_equal(matrix.shown[i, j], np.nan if d is None else d)

        # The similarity view.
        controller.set_similarity('d_prime')
        supervisor.select([0])
        supervisor.block()
        assert 'd_prime' in supervisor.similarity_view.columns
        ids = supervisor.similarity_view.get_ids()
        assert ids[-1] == 1 and 3 not in ids
    finally:
        gui.close()


def test_separability_view_gives_the_same_d_prime(qtbot, controller):
    """Whichever cluster is selected first, and with other clusters selected."""
    # The features of a spike differ between channels, so that d' depends on the channels.
    get_features = controller.model.get_features
    spike_clusters = controller.model.spike_clusters.copy()

    def shifted(spike_ids, channel_ids):
        features = get_features(spike_ids, channel_ids).copy()
        rows = spike_clusters[spike_ids] == 2
        features[np.ix_(rows, np.arange(len(channel_ids)), [0])] += np.asarray(channel_ids)[
            np.newaxis, :, np.newaxis
        ]
        return features

    controller.model.get_features = shifted
    gui = controller.create_gui(do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()
    try:
        view = gui.create_and_add_view(SeparabilityView.__name__)
        for cluster_ids in ([1, 2], [2, 1], [4, 2, 1], [2, 1, 6, 5]):
            view.on_select(cluster_ids=cluster_ids)
            assert len(view._panels) == len(cluster_ids) - 1
            for other, panel in zip(cluster_ids[1:], view._panels):
                expected = controller.get_d_prime(cluster_ids[0], other)
                assert panel.separability.d_prime == approx(expected, rel=1e-4)
    finally:
        gui.close()
