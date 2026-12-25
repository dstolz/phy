"""Test the search of double-counted and synchronous spikes."""

import numpy as np
from pytest import raises

from .._coincident_spikes import (
    chance_synchrony,
    cluster_ranking,
    coincidence_statistic,
    coincident_pairs,
    count_synchrony,
    find_double_counted,
    find_synchrony,
    group_events,
    neighbour_clusters,
    probe_parts,
    repeated_spikes,
    synchronous_spikes,
)
from .._spike_cleanup import PARAMETERS

MS = 1e-3


def _train(rng, n, duration=1000.0):
    """Sorted spike times on a 0.1 ms grid, without two spikes at the same time."""
    return np.sort(rng.choice(int(duration * 1e4), n, replace=False)) * 1e-4


def test_coincident_pairs_known():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([0.5, 1.0002, 2.0003, 3.00020, 3.00024, 5.0])
    index_a, index_b = coincident_pairs(a, b, 0.25 * MS)
    # 2.0003 is too far; 3.0 is paired with the nearest of its two close spikes only.
    np.testing.assert_array_equal(index_a, [0, 2])
    np.testing.assert_array_equal(index_b, [1, 3])
    # The window is inclusive, and wider windows take more.
    index_a, index_b = coincident_pairs(a, b, 0.3 * MS)
    np.testing.assert_array_equal(index_a, [0, 1, 2])
    np.testing.assert_array_equal(index_b, [1, 2, 3])
    for x, y in (([], b), (a, [])):
        assert not len(coincident_pairs(x, y, MS)[0])


def test_coincident_pairs_one_to_one():
    # Two spikes of the first train near one spike of the second: the closest keeps it.
    a = np.array([1.0, 1.0002, 2.0])
    b = np.array([1.00015, 2.0001])
    index_a, index_b = coincident_pairs(a, b, 0.25 * MS)
    np.testing.assert_array_equal(index_a, [1, 2])
    np.testing.assert_array_equal(index_b, [0, 1])


def test_repeated_spikes():
    times = np.array([0.0, 0.1, 0.1001, 0.1002, 0.1004, 0.5, 0.5001, 0.9])
    # 0.1004 is more than the window after 0.1, the last spike kept: it stays.
    np.testing.assert_array_equal(repeated_spikes(times, 0.25 * MS), [2, 3, 6])
    assert not len(repeated_spikes(times, 0.05 * MS))
    assert not len(repeated_spikes([1.0], MS))


def test_coincidence_statistic_independent_trains():
    rng = np.random.default_rng(0)
    a, b = _train(rng, 20000), _train(rng, 30000)
    s = coincidence_statistic(a, b, window=0.25 * MS)
    # Rate product: 2 * 0.25 ms (5 lags of the grid) * 20000 * 30000 / 1000 s.
    assert abs(s.expected - 300.0) < 30.0
    assert 0.8 < s.ratio < 1.25
    assert s.p_value > 1e-3
    # Brute-force count of the central bin.
    lags = (a[:, None] - b[None, :1000]).ravel()
    n = np.sum(np.abs(lags) <= 0.25 * MS + 1e-7)
    assert coincidence_statistic(a, b[:1000], window=0.25 * MS).n_within == n


def test_coincidence_statistic_double_counted():
    rng = np.random.default_rng(1)
    a = _train(rng, 20000)
    extra = a[rng.choice(len(a), 500, replace=False)] + 0.1 * MS
    b = np.sort(np.r_[_train(rng, 5000), extra])
    s = coincidence_statistic(a, b, window=0.25 * MS)
    assert s.n_within >= 500
    assert s.ratio > 5
    assert s.p_value < 1e-6
    # One train: no repeated spike on the grid, then 300 of them.
    assert coincidence_statistic(a, window=0.05 * MS).n_within == 0
    twice = np.sort(np.r_[a, a[:300] + 0.05 * MS])
    s = coincidence_statistic(twice, window=0.07 * MS)
    assert s.n_within == 300
    assert s.p_value < 1e-6
    # Without spikes, nothing is expected and nothing is significant.
    s = coincidence_statistic([], [], window=MS)
    assert (s.n_within, s.expected, s.ratio, s.p_value) == (0, 0, None, 1.0)


def _two_clusters(n_double=200, seed=2):
    """Clusters 5 and 7, with spikes of 5 detected again in 7, and cluster 9 alone."""
    rng = np.random.default_rng(seed)
    a = _train(rng, 4000)
    doubled = np.sort(rng.choice(len(a), n_double, replace=False))
    b = np.r_[_train(rng, 3000), a[doubled] + 0.1 * MS]
    c = _train(rng, 3000)
    times = np.r_[a, b, c]
    clusters = np.r_[np.full(len(a), 5), np.full(len(b), 7), np.full(len(c), 9)]
    order = np.argsort(times, kind='stable')
    times, clusters = times[order], clusters[order]
    spikes_per_cluster = {k: np.flatnonzero(clusters == k) for k in (5, 7, 9)}
    # The spike ids of the second detections.
    second = np.flatnonzero(np.isin(order, len(a) + 3000 + np.arange(n_double)))
    first = np.flatnonzero(np.isin(order, doubled))
    return times, clusters, spikes_per_cluster, first, second


def test_find_double_counted():
    times, clusters, spc, first, second = _two_clusters()
    pairs = [(5, 5), (7, 7), (9, 9), (5, 7), (5, 9), (7, 9)]
    found = find_double_counted(
        times, spc, pairs, 0.25 * MS, amplitudes={5: 80.0, 7: 30.0, 9: 50.0}
    )
    assert found.rule == 'amplitude'
    by_pair = {(p.cluster_a, p.cluster_b): p for p in found.pairs}
    pair = by_pair[5, 7]
    assert pair.exceeds_chance and pair.included
    assert pair.loser == 7
    assert pair.n_coincident >= 200
    assert pair.expected < 20
    assert abs(pair.percent_a - 100 * pair.n_coincident / 4000) < 1e-9
    assert abs(pair.percent_b - 100 * pair.n_coincident / 3200) < 1e-9
    # The other pairs have chance coincidences only: they are counted, and left.
    for key in ((5, 9), (7, 9), (5, 5), (9, 9)):
        assert not by_pair[key].exceeds_chance and not by_pair[key].included
        assert not len(by_pair[key].spike_ids)
    # The duplicates are the detections in the cluster with the smaller amplitude.
    assert np.all(clusters[found.spike_ids] == 7)
    assert np.all(np.isin(second, found.spike_ids))
    assert not np.any(np.isin(first, found.spike_ids))
    assert len(found.spike_ids) == pair.n_coincident
    np.testing.assert_array_equal(found.by_cluster[7], found.spike_ids)

    # With the amplitudes the other way round, the first detections go.
    found = find_double_counted(times, spc, [(5, 7)], 0.25 * MS, amplitudes={5: 10.0, 7: 30.0})
    assert found.pairs[0].loser == 5
    assert np.all(clusters[found.spike_ids] == 5)
    assert np.all(np.isin(first, found.spike_ids))
    # Without an amplitude, the cluster with fewer spikes loses its duplicates.
    found = find_double_counted(times, spc, [(7, 5)], 0.25 * MS, amplitudes={5: None, 7: 3.0})
    assert found.rule == 'n_spikes'
    assert found.pairs[0].loser == 7
    # A narrower window than the delay of the second detection finds nothing.
    found = find_double_counted(times, spc, [(5, 7)], 0.05 * MS)
    assert not len(found.spike_ids)


def test_find_double_counted_never_takes_both_spikes():
    # Three clusters with the same 300 spikes, 0.1 ms apart, and every pair included.
    rng = np.random.default_rng(3)
    base = _train(rng, 300, duration=100.0)
    times = np.r_[base, base + 0.1 * MS, base + 0.2 * MS]
    clusters = np.repeat([1, 2, 3], 300)
    order = np.argsort(times, kind='stable')
    times, clusters = times[order], clusters[order]
    spc = {k: np.flatnonzero(clusters == k) for k in (1, 2, 3)}
    pairs = [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]
    found = find_double_counted(
        times,
        spc,
        pairs,
        0.25 * MS,
        amplitudes={1: 1.0, 2: 3.0, 3: 2.0},
        included=lambda pair: True,
    )
    # Cluster 2 has the largest amplitude and keeps everything; one spike of three stays.
    kept = np.setdiff1d(np.arange(900), found.spike_ids)
    np.testing.assert_array_equal(kept, spc[2])
    assert set(found.by_cluster) == {1, 3}
    # Every spike taken has a spike kept within the window.
    nearest = np.abs(times[found.spike_ids][:, None] - times[kept][None, :]).min(axis=1)
    assert np.all(nearest <= 0.25 * MS + 1e-9)
    # Leaving the pairs with cluster 2 out, cluster 3 keeps its spikes and 1 loses them.
    found = find_double_counted(
        times,
        spc,
        pairs,
        0.25 * MS,
        amplitudes={1: 1.0, 2: 3.0, 3: 2.0},
        included=lambda pair: (pair.cluster_a, pair.cluster_b) == (1, 3),
    )
    np.testing.assert_array_equal(found.spike_ids, spc[1])


def test_cluster_ranking_and_neighbours():
    assert cluster_ranking([1, 2, 3], {1: 5, 2: 9, 3: 7}, {1: 2.0, 2: 1.0, 3: 2.0}) == (
        [3, 1, 2],
        'amplitude',
    )
    assert cluster_ranking([1, 2, 3], {1: 5, 2: 9, 3: 9}, {1: 2.0, 2: np.nan}) == (
        [2, 3, 1],
        'n_spikes',
    )
    positions = {1: (0, 0), 2: (0, 30), 3: (40, 30), 4: (250, 0), 5: (0, -20)}
    assert neighbour_clusters(1, positions, 50) == [(5, 20.0), (2, 30.0), (3, 50.0)]
    assert neighbour_clusters(4, positions, 50) == []


def test_probe_parts():
    # Four shanks 250 µm apart, each with two columns of eight sites.
    x = np.repeat([0, 250, 500, 750], 16) + np.tile([0, 20], 32)
    y = np.tile(np.repeat(np.arange(8) * 25.0, 2), 4)
    positions = np.c_[x, y]
    rng = np.random.default_rng(0)
    order = rng.permutation(64)
    parts = probe_parts(positions[order], 150)
    np.testing.assert_array_equal(parts, np.repeat([0, 1, 2, 3], 16)[order])
    # Whatever the shank numbers say, a far site is its own part.
    far = np.r_[positions, [[0.0, 600.0]]]
    parts = probe_parts(far, 150)
    assert len(np.unique(parts)) == 5 and np.sum(parts == parts[-1]) == 1
    # Below the site spacing every channel is a part; above the shank spacing there is one.
    assert len(np.unique(probe_parts(positions, 10))) == 64
    assert len(np.unique(probe_parts(positions, 300))) == 1
    assert not len(probe_parts(np.zeros((0, 2)), 150))


def test_probe_parts_default_separation():
    # Four shanks only 150 µm apart, each with two staggered columns of sites 20 µm apart and
    # two sites far above them: the default separation tells the shanks and the far sites apart.
    shank = np.array([(17.0 * (i % 2), 10.0 * i) for i in range(14)] + [(0, 290), (0, 450)])
    positions = np.concatenate([shank + (150.0 * i, 0) for i in range(4)])
    parts = probe_parts(positions, PARAMETERS['min_separation'][0])
    assert sorted(np.bincount(parts)) == [1] * 8 + [14] * 4
    assert [len(np.unique(parts[16 * i : 16 * i + 14])) for i in range(4)] == [1] * 4


def _brute_force_synchrony(times, parts, window, min_parts, min_spikes):
    n = len(times)
    centre = np.zeros(n, dtype=bool)
    for i in range(n):
        near = (np.abs(times - times[i]) <= window + 1e-7) & (parts >= 0)
        centre[i] = (
            parts[i] >= 0 and len(np.unique(parts[near])) >= min_parts and near.sum() >= min_spikes
        )
    flagged = np.zeros(n, dtype=bool)
    for i in range(n):
        near = np.abs(times - times[i]) <= window + 1e-7
        flagged[i] = parts[i] >= 0 and centre[near].any()
    return flagged


def test_synchronous_spikes_known():
    #                 event on 3 parts        2 parts only   chain: centre in the middle
    times = np.array([1.0, 1.0002, 1.0004, 2.0, 2.0001, 3.0, 3.0004, 3.0008, 4.0])
    parts = np.array([0, 1, 2, 0, 1, 0, 1, 2, 3])
    flagged = synchronous_spikes(times, parts, 0.5 * MS, 3)
    np.testing.assert_array_equal(flagged, [1, 1, 1, 0, 0, 1, 1, 1, 0])
    np.testing.assert_array_equal(group_events(times[flagged], 0.5 * MS), [0, 0, 0, 1, 1, 1])
    assert count_synchrony(times, flagged, 0.5 * MS) == (2, 6)
    assert count_synchrony(times, flagged, 0.5 * MS, counted=parts != 1) == (2, 4)
    # With a narrower window, no spike of the chain has three parts around it.
    np.testing.assert_array_equal(
        synchronous_spikes(times, parts, 0.3 * MS, 3), [1, 1, 1, 0, 0, 0, 0, 0, 0]
    )
    # Two parts are enough for every group; four parts or four spikes for none.
    assert synchronous_spikes(times, parts, 0.5 * MS, 2).sum() == 8
    assert not synchronous_spikes(times, parts, 0.5 * MS, 4).any()
    assert not synchronous_spikes(times, parts, 0.5 * MS, 3, min_spikes=4).any()
    # A spike without a part neither counts nor is flagged.
    parts[1] = -1
    np.testing.assert_array_equal(
        synchronous_spikes(times, parts, 0.5 * MS, 3), [0, 0, 0, 0, 0, 1, 1, 1, 0]
    )


def test_synchronous_spikes_matches_brute_force():
    rng = np.random.default_rng(4)
    times = np.sort(rng.integers(0, 20000, 1500)) * 1e-4
    parts = rng.integers(-1, 5, 1500)
    for window, min_parts, min_spikes in ((0.5 * MS, 3, 0), (0.3 * MS, 2, 4), (1 * MS, 4, 6)):
        flagged = synchronous_spikes(times, parts, window, min_parts, min_spikes)
        expected = _brute_force_synchrony(times, parts, window, min_parts, min_spikes)
        assert expected.any()
        np.testing.assert_array_equal(flagged, expected)


def test_chance_synchrony():
    rng = np.random.default_rng(5)
    # Four parts firing independently, and 200 events on all of them.
    n = 40000
    times = _train(rng, n, duration=400.0)
    parts = rng.integers(0, 4, n)
    events = rng.uniform(1, 399, 200)
    times = np.r_[times, np.repeat(events, 4) + np.tile(np.arange(4) * 1e-4, 200)]
    parts = np.r_[parts, np.tile(np.arange(4), 200)]
    order = np.argsort(times, kind='stable')
    times, parts = times[order], parts[order]

    flagged = synchronous_spikes(times, parts, 0.5 * MS, 4)
    n_events, n_spikes = count_synchrony(times, flagged, 0.5 * MS)
    assert 195 <= n_events < 215
    chance = [chance_synchrony(times, parts, 0.5 * MS, 4, seed=seed) for seed in range(3)]
    # The shifts break the events, and leave the chance coincidences of the four parts.
    assert max(e for e, _ in chance) < 15
    # The same seed gives the same count; only the counted spikes are counted.
    assert chance_synchrony(times, parts, 0.5 * MS, 4, seed=1) == chance[1]
    counted = parts == 0
    assert (
        chance_synchrony(times, parts, 0.5 * MS, 2, counted=counted, seed=1)[1]
        <= (chance_synchrony(times, parts, 0.5 * MS, 2, seed=1)[1])
    )
    # Without the events, shifting changes little: chance is what is found.
    keep = ~np.isin(times, np.repeat(events, 4) + np.tile(np.arange(4) * 1e-4, 200))
    found = count_synchrony(
        times[keep], synchronous_spikes(times[keep], parts[keep], 0.5 * MS, 2), 0.5 * MS
    )[0]
    shifted = np.mean(
        [chance_synchrony(times[keep], parts[keep], 0.5 * MS, 2, seed=s)[0] for s in range(3)]
    )
    assert found > 50
    assert 0.7 < found / shifted < 1.4
    assert chance_synchrony([], [], MS, 2) == (0, 0)


def test_find_synchrony():
    # Two events: of the clusters 1, 2 and 3, and of the clusters 1, 2 and 4. The clusters 1
    # to 4 are on the parts 0 to 2 of the probe, and cluster 7 is nowhere.
    times = np.array([1.0, 1.0001, 1.0002, 2.0, 3.0, 3.0001, 3.0002, 3.0003])
    clusters = np.array([1, 2, 3, 1, 1, 7, 2, 4])
    parts = {1: 0, 2: 1, 3: 2, 4: 2}
    found = find_synchrony(times, clusters, parts, 0.5 * MS, 3)
    np.testing.assert_array_equal(found.spike_ids, [0, 1, 2, 4, 6, 7])
    np.testing.assert_array_equal(found.events, [0, 0, 0, 1, 1, 1])
    assert found.n_events == 2 and found.n_spikes == len(times)
    # The clusters with the most spikes first.
    assert found.clusters.tolist() == [1, 2, 3, 4] and found.counts.tolist() == [2, 2, 1, 1]
    assert found.counted.all() and found.spike_parts.tolist() == [0, 1, 2, 0, 0, -1, 1, 2]

    # The spikes of a noise cluster take part in the events, and are not returned.
    found = find_synchrony(times, clusters, parts, 0.5 * MS, 3, noise_clusters=[2])
    np.testing.assert_array_equal(found.spike_ids, [0, 2, 4, 7])
    assert found.n_events == 2
    # An event of noise spikes only is not an event to show.
    found = find_synchrony(times, clusters, parts, 0.5 * MS, 3, noise_clusters=[1, 2, 3])
    np.testing.assert_array_equal(found.spike_ids, [7])
    assert found.n_events == 1 and found.events.tolist() == [0]

    # Nothing to find.
    for args in ((times, clusters, {}), (times[:0], clusters[:0], parts)):
        found = find_synchrony(*args, 0.5 * MS, 3)
        assert not len(found.spike_ids) and found.n_events == 0 and not len(found.clusters)


def test_searches_can_be_stopped():
    rng = np.random.default_rng(0)
    times = np.sort(rng.uniform(0, 10, 3000))
    clusters = rng.integers(0, 3, len(times))
    spikes = {c: np.flatnonzero(clusters == c) for c in range(3)}
    parts = {0: 0, 1: 1, 2: 2}
    n_calls = [0]

    def stop():
        n_calls[0] += 1
        if n_calls[0] == 2:
            raise InterruptedError()

    searches = (
        lambda: find_double_counted(times, spikes, [(0, 1), (0, 2)], 2 * MS, check=stop),
        lambda: find_synchrony(times, clusters, parts, 2 * MS, 3, check=stop),
        lambda: chance_synchrony(times, clusters, 2 * MS, 3, check=stop),
    )
    for search in searches:
        n_calls[0] = 0
        with raises(InterruptedError):
            search()
        assert n_calls[0] == 2
