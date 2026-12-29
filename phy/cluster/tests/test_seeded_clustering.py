"""Test the groups around seeds, and the split into several groups in the Supervisor."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch, connect, unconnect
from pytest import mark

from .._seeded_clustering import nearest_centers, refine_centers, seed_center
from .test_supervisor import _assert_selected, _select, gui, supervisor  # noqa: F401

# ------------------------------------------------------------------------------
# Seeded clustering
# ------------------------------------------------------------------------------


def _blobs(n=200, n_dims=6, distance=8.0, n_blobs=3):
    rng = np.random.default_rng(0)
    centers = distance * np.eye(n_blobs, n_dims)
    labels = np.repeat(np.arange(n_blobs), n)
    return centers[labels] + rng.normal(size=(len(labels), n_dims)), labels, centers


def test_nearest_centers():
    x = np.array([[0.0, 0.0], [1.0, 0.9], [4.0, 4.0], [np.nan, 5.0], [np.nan, np.nan]])
    centers = np.array([[0.0, 0.0], [4.0, 4.0]])
    # The features that a point does not have are ignored, and a point without any has no group.
    np.testing.assert_array_equal(nearest_centers(x, centers), [0, 0, 1, 1, -1])
    np.testing.assert_array_equal(nearest_centers(x[:3], centers), [0, 0, 1])
    assert not len(nearest_centers(x[:0], centers))
    np.testing.assert_array_equal(nearest_centers(np.zeros((2, 0)), np.zeros((2, 0))), [-1, -1])


def test_nearest_centers_is_the_smallest_distance():
    x, _, centers = _blobs(distance=1.0)
    x[::7, 2] = np.nan
    x[::5, :2] = np.nan
    distances = np.nansum((x[:, np.newaxis] - centers) ** 2, axis=2)
    np.testing.assert_array_equal(nearest_centers(x, centers), distances.argmin(axis=1))


@mark.parametrize('missing', [False, True])
def test_refine_centers(missing):
    x, labels, centers = _blobs()
    if missing:
        x[::4, 0] = np.nan
        x[1::4, 3:] = np.nan
    # The seeds are one point of each group: the groups keep the order of the seeds.
    seeds = np.nan_to_num(x[[410, 10, 210]])
    refined = refine_centers(x, seeds)
    found = nearest_centers(x, refined)
    assert np.mean(found == np.array([1, 2, 0])[labels]) > 0.99
    # Every center is the mean of its group.
    for k in range(3):
        np.testing.assert_allclose(refined[k], np.nanmean(x[found == k], axis=0))
    np.testing.assert_allclose(refined, centers[[2, 0, 1]], atol=0.4)
    # The seeds are not changed.
    np.testing.assert_array_equal(seeds, np.nan_to_num(x[[410, 10, 210]]))


def test_refine_centers_without_points():
    x, _, centers = _blobs()
    # A center that no point is nearest to stays where it is.
    far = np.full((1, x.shape[1]), 1e3)
    np.testing.assert_array_equal(refine_centers(x, np.r_[centers, far])[-1], far[0])
    np.testing.assert_array_equal(refine_centers(x[:0], centers), centers)


def test_seed_center():
    x = np.array([[0, 1, np.nan], [2, np.nan, np.nan], [10, 3, np.nan], [50, 50, 4], [60, 60, 6]])
    rows = np.array([True, True, True, False, False])
    # None of these points has the last value: the median of all the points is used.
    np.testing.assert_array_equal(seed_center(x, rows), [2, 2, 5])
    np.testing.assert_array_equal(seed_center(x, [0, 1, 2]), [2, 2, 5])
    np.testing.assert_array_equal(seed_center(x[:3], [0]), [0, 1, 0])


# ------------------------------------------------------------------------------
# Split into several groups
# ------------------------------------------------------------------------------


def _respond(sender, *responses):
    """Answer the split requests of a supervisor like views would."""
    handlers = []
    for response in responses:

        def on_request_split(sender, response=response):
            return response

        connect(on_request_split, event='request_split', sender=sender)
        handlers.append(on_request_split)
    return handlers


def test_split_requested_in_groups(qtbot, supervisor):  # noqa: F811
    # Clusters 1 and 2 have spikes 2, 3 and 4, 5.
    _select(supervisor, [1, 2])
    before = supervisor.clustering.spike_clusters.copy()
    # Another view that has nothing to split does not change the groups.
    handlers = _respond(
        supervisor,
        np.array([], dtype=np.int64),
        Bunch(spike_ids=np.array([2, 3, 4]), spike_clusters_rel=np.array([1, 0, 1])),
        None,
    )
    supervisor.actions.split()
    supervisor.block()

    after = supervisor.clustering.spike_clusters
    # Spikes 2 and 4 make a cluster, spike 3 another one, and spike 5 is what is left of cluster 2.
    assert after[2] == after[4]
    assert len({after[2], after[3], after[5]}) == 3
    assert min(after[2:6]) > before.max()
    np.testing.assert_array_equal(np.delete(after, [2, 3, 4, 5]), np.delete(before, [2, 3, 4, 5]))
    assert set(supervisor.selected) == set(after[2:6])

    # It is one undo step.
    split = after.copy()
    supervisor.actions.undo()
    supervisor.block()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)
    _assert_selected(supervisor, [1, 2])
    supervisor.actions.redo()
    supervisor.block()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, split)
    unconnect(*handlers)


def test_split_requested_with_and_without_groups(qtbot, supervisor):  # noqa: F811
    _select(supervisor, [1, 2])
    groups = Bunch(spike_ids=np.array([4, 5]), spike_clusters_rel=np.array([3, 8]))
    handlers = _respond(supervisor, np.array([2, 3]), groups)
    spike_ids, rel = supervisor._requested_split()
    np.testing.assert_array_equal(spike_ids, [2, 3, 4, 5])
    # The spikes without groups are not mixed with those of a group.
    assert rel[0] == rel[1]
    assert len(set(rel.tolist())) == 3
    unconnect(*handlers)

    # Without groups, all the spikes make one cluster.
    handlers = _respond(supervisor, np.array([2, 3]), [4])
    spike_ids, rel = supervisor._requested_split()
    np.testing.assert_array_equal(spike_ids, [2, 3, 4])
    assert rel == 0
    unconnect(*handlers)
    assert not len(supervisor._requested_split()[0])


@mark.parametrize('action', ['split_good', 'split_noise'])
def test_split_and_label_refuses_groups(qtbot, supervisor, action):  # noqa: F811
    """The group would be for all the new clusters: nothing changes, and a message tells why."""
    _select(supervisor, [1, 2])
    before = supervisor.clustering.spike_clusters.copy()
    groups = Bunch(spike_ids=np.array([2, 3]), spike_clusters_rel=np.array([0, 1]))
    handlers = _respond(supervisor, groups)
    getattr(supervisor.actions, action)()
    supervisor.block()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)
    _assert_selected(supervisor, [1, 2])
    assert 'several clusters' in supervisor.gui.status_message
    unconnect(*handlers)
