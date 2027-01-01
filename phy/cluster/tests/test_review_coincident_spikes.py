"""Test which spikes the search of double-counted spikes takes when one spike has several
detections in one cluster and one in another cluster."""

import numpy as np

from .._coincident_spikes import find_double_counted

MS = 1e-3
_WINDOW = 0.25 * MS


def _find(trains, amplitudes, window=_WINDOW, pairs=None):
    """Search spike trains given by cluster, with every pair included."""
    clusters = np.repeat(list(trains), [len(t) for t in trains.values()])
    times = np.concatenate([np.asarray(t, dtype=np.float64) for t in trains.values()])
    order = np.argsort(times, kind='stable')
    times, clusters = times[order], clusters[order]
    spikes_per_cluster = {c: np.flatnonzero(clusters == c) for c in trains}
    if pairs is None:
        ids = list(trains)
        pairs = [(c, c) for c in ids]
        pairs += [(a, b) for i, a in enumerate(ids) for b in ids[i + 1 :]]
    found = find_double_counted(
        times,
        spikes_per_cluster,
        pairs,
        window,
        amplitudes=amplitudes,
        included=lambda pair: True,
    )
    return times, clusters, found


def _pair(found, a, b):
    return next(p for p in found.pairs if (p.cluster_a, p.cluster_b) == (a, b))


def test_repeated_spike_stays_when_its_first_detection_is_taken():
    # The first spike of cluster 2 is a duplicate of the spike of cluster 1. The second one is
    # 0.4 ms from that spike, further than the window: nothing that stays is near it.
    times, _, found = _find({1: [9.9998], 2: [10.0, 10.0002]}, {1: 2.0, 2: 1.0})
    np.testing.assert_allclose(times[found.spike_ids], [10.0])
    np.testing.assert_array_equal(_pair(found, 1, 2).spike_ids, found.spike_ids)
    assert not len(_pair(found, 2, 2).spike_ids)


def test_later_spikes_of_a_group_whose_first_spike_is_taken():
    # Without its first spike, the two other spikes of the group are a repeated spike.
    times, _, found = _find({1: [9.9998], 2: [10.0, 10.0002, 10.00024]}, {1: 2.0, 2: 1.0})
    np.testing.assert_allclose(times[found.spike_ids], [10.0, 10.00024])
    np.testing.assert_allclose(times[_pair(found, 2, 2).spike_ids], [10.00024])


def test_three_detections_of_one_spike_leave_one():
    # Both spikes of cluster 2 are near the spike of cluster 1, which stays.
    times, clusters, found = _find({1: [10.0], 2: [10.0001, 10.0002]}, {1: 2.0, 2: 1.0})
    np.testing.assert_array_equal(clusters[found.spike_ids], [2, 2])
    assert len(_pair(found, 1, 2).spike_ids) == len(_pair(found, 2, 2).spike_ids) == 1


def test_every_spike_taken_is_near_a_spike_that_stays():
    window = 2 * MS
    n_taken = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        # Dense trains, where groups of close spikes of all clusters are common.
        trains = {c: np.sort(rng.uniform(0, 0.3, 60)) for c in (1, 2, 3)}
        times, clusters, found = _find(trains, {1: 1.0, 2: 3.0, 3: 2.0}, window)
        kept = np.setdiff1d(np.arange(len(times)), found.spike_ids)
        distance = np.abs(times[found.spike_ids][:, None] - times[kept][None, :])
        # Never a spike of a cluster that ranks lower: it is the one that should move.
        rank = np.array([0, 2, 0, 1])[clusters]
        distance[rank[kept][None, :] > rank[found.spike_ids][:, None]] = np.inf
        assert np.all(distance.min(axis=1) <= window + 1e-7)
        # The spikes of the pairs are those taken, each once.
        by_pair = np.concatenate([p.spike_ids for p in found.pairs])
        np.testing.assert_array_equal(np.sort(by_pair), found.spike_ids)
        n_taken += len(found.spike_ids)
    assert n_taken > 1000
