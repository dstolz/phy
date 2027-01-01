"""Coincident spikes: spikes that the sorter counted twice, and spikes that occur at once on
distant parts of the probe.

Pure NumPy and SciPy computations on sorted spike times, in seconds. Nothing here changes a
cluster: the functions return the spikes that a tool may show and move.

"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from dataclasses import dataclass, field

import numpy as np
from phylib.utils import Bunch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import poisson

# A spike at exactly the window from another one is coincident with it, whatever the rounding
# of the times in seconds: a hundredth of a sample at 100 kHz.
_EPSILON = 1e-7

_NO_SPIKES = np.array([], dtype=np.int64)

# The flanks of the cross-correlogram that give the chance level of the coincidences: the lags
# from `FLANK[0]` to `FLANK[1]` windows, on both sides.
FLANK = (4.0, 24.0)

# A pair has more coincidences than chance below this probability, with at least this many.
EXCESS_P_VALUE = 1e-3
EXCESS_MIN_COUNT = 5


# ------------------------------------------------------------------------------
# Coincidences of two spike trains
# ------------------------------------------------------------------------------


def _no_check():
    """The default `check` of the long searches: they are never stopped."""


def _as_times(times):
    return np.asarray(times, dtype=np.float64).ravel()


def _n_pairs_within(times_a, times_b, lag):
    """Number of pairs `(a, b)` with `|a - b| <= lag`, for sorted times."""
    if not len(times_a) or not len(times_b):
        return 0
    first = np.searchsorted(times_b, times_a - lag - _EPSILON, side='left')
    last = np.searchsorted(times_b, times_a + lag + _EPSILON, side='right')
    return int(np.sum(last - first))


def _n_pairs_within_train(times, lag):
    """Number of pairs of spikes of one sorted train that are at most `lag` apart."""
    if len(times) < 2:
        return 0
    last = np.searchsorted(times, times + lag + _EPSILON, side='right')
    return int(np.sum(last - np.arange(1, len(times) + 1)))


def _is_within(times_a, times_b, lag):
    """Whether every spike of `times_a` has a spike of `times_b` at most `lag` apart, for sorted
    times."""
    first = np.searchsorted(times_b, times_a - lag - _EPSILON, side='left')
    last = np.searchsorted(times_b, times_a + lag + _EPSILON, side='right')
    return last > first


def coincident_pairs(times_a, times_b, window):
    """Find the spikes of two sorted spike trains that are within `window` of each other.

    Every spike is in one pair at most: a spike of the first train is paired with the nearest
    spike of the second train, and when several spikes have the same nearest spike, the
    closest one keeps it.

    Parameters
    ----------

    times_a, times_b : array-like
        Sorted spike times, in seconds.
    window : float
        Largest time between the two spikes of a pair, in seconds.

    Returns
    -------

    index_a, index_b : arrays
        Indices of the paired spikes in each train, sorted, one row per pair.

    """
    times_a, times_b = _as_times(times_a), _as_times(times_b)
    if not len(times_a) or not len(times_b):
        return _NO_SPIKES, _NO_SPIKES
    after = np.searchsorted(times_b, times_a)
    before = np.clip(after - 1, 0, len(times_b) - 1)
    after = np.clip(after, 0, len(times_b) - 1)
    d_before = np.abs(times_a - times_b[before])
    d_after = np.abs(times_b[after] - times_a)
    nearest = np.where(d_before <= d_after, before, after)
    distance = np.minimum(d_before, d_after)
    index_a = np.flatnonzero(distance <= window + _EPSILON)
    index_b = nearest[index_a]
    # One spike of the first train per spike of the second one: the closest.
    order = np.lexsort((distance[index_a], index_b))
    index_a, index_b = index_a[order], index_b[order]
    first = np.ones(len(index_b), dtype=bool)
    first[1:] = index_b[1:] != index_b[:-1]
    index_a, index_b = index_a[first], index_b[first]
    order = np.argsort(index_a, kind='stable')
    return index_a[order].astype(np.int64), index_b[order].astype(np.int64)


def repeated_spikes(times, window):
    """Find the spikes of one sorted spike train that follow another spike of the train by
    `window` at most: the second detections of spikes counted twice in one cluster.

    The first spike of every group is kept. A spike further than `window` from the last spike
    kept is kept too, so that the spikes of a long burst are not all taken.

    Returns
    -------

    index : array
        Indices of the repeated spikes, sorted.

    """
    times = _as_times(times)
    if len(times) < 2:
        return _NO_SPIKES
    close = np.diff(times) <= window + _EPSILON
    repeated = np.zeros(len(times), dtype=bool)
    repeated[1:] = close
    # In a run of several close spikes, a spike may be far enough from the last one kept.
    edges = np.diff(np.r_[False, close, False].astype(np.int8))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if stop - start < 2:
            continue
        kept = times[start]
        for i in range(start + 1, stop + 1):
            repeated[i] = times[i] - kept <= window + _EPSILON
            if not repeated[i]:
                kept = times[i]
    return np.flatnonzero(repeated).astype(np.int64)


def coincidence_statistic(times_a, times_b=None, window=0.00025, flank=FLANK):
    """Compare the number of coincidences of two spike trains with the number expected from
    the flanks of their cross-correlogram.

    The coincidences are the pairs of spikes at lags within `±window`: the central bin of the
    cross-correlogram. The chance level is the mean count in bins of the same width at lags
    between `flank[0]` and `flank[1]` windows, on both sides: it follows the firing rates of
    the two trains and their slow common changes, but not a sharp peak at zero.

    Without `times_b`, the pairs are those of the spikes of one train: its auto-correlogram.

    Parameters
    ----------

    times_a, times_b : array-like
        Sorted spike times, in seconds.
    window : float
        Largest lag of a coincidence, in seconds.
    flank : tuple
        The two lags that bound the flanks, in windows.

    Returns
    -------

    statistic : Bunch
        `n_within` (number of pairs within the window), `n_flank` (number of pairs in the
        flanks), `expected` (number of pairs expected within the window), `ratio`
        (`n_within / expected`, None when no pair is expected) and `p_value`: the probability
        of at least `n_within` pairs for a Poisson count. The probability is computed with
        one more pair in the flanks, so that it is never 0 for lack of spikes.

    """
    times_a = _as_times(times_a)
    low, high = (float(f) * window for f in flank)
    if times_b is None:
        count = lambda lag: _n_pairs_within_train(times_a, lag)  # noqa: E731
    else:
        times_b = _as_times(times_b)
        count = lambda lag: _n_pairs_within(times_a, times_b, lag)  # noqa: E731
    n_within = count(window)
    n_flank = count(high) - count(low)
    # The flanks are `(high - low) / window` times wider than the window, on both sides.
    width = (high - low) / window
    expected = n_flank / width
    p_value = float(poisson.sf(n_within - 1, (n_flank + 1) / width)) if n_within else 1.0
    return Bunch(
        n_within=n_within,
        n_flank=n_flank,
        expected=expected,
        ratio=n_within / expected if expected > 0 else None,
        p_value=p_value,
    )


# ------------------------------------------------------------------------------
# Double-counted spikes of several clusters
# ------------------------------------------------------------------------------


@dataclass
class PairCoincidences:
    """The coincidences of two clusters, or of one cluster with itself."""

    cluster_a: int
    cluster_b: int
    n_a: int
    n_b: int
    # Pairs of spikes within the window, every spike in one pair at most.
    n_coincident: int
    # Number of pairs expected by chance, from the flanks of the cross-correlogram.
    expected: float
    # `n_within / expected` for all the pairs of the central bin, None if none is expected.
    ratio: float | None
    p_value: float
    # The cluster whose spikes are the duplicates: the one that would lose them.
    loser: int
    # Whether the pair is used, and the spikes it takes from the loser, by spike id.
    included: bool = False
    spike_ids: np.ndarray = field(default_factory=lambda: _NO_SPIKES)

    @property
    def is_within(self):
        """Whether these are the repeated spikes of one cluster."""
        return self.cluster_a == self.cluster_b

    @property
    def exceeds_chance(self):
        """Whether there are more coincidences than the flanks explain."""
        return self.n_coincident >= EXCESS_MIN_COUNT and self.p_value < EXCESS_P_VALUE

    @property
    def percent_a(self):
        return 100.0 * self.n_coincident / self.n_a if self.n_a else None

    @property
    def percent_b(self):
        return 100.0 * self.n_coincident / self.n_b if self.n_b else None


def cluster_ranking(cluster_ids, n_spikes, amplitudes=None):
    """Order clusters from the one that keeps its spikes to the one that loses its duplicates.

    Returns
    -------

    order : list
        The cluster ids, the cluster that keeps all its spikes first.
    rule : str
        `amplitude` when every cluster has an amplitude: the larger one keeps its spikes.
        Otherwise `n_spikes`: the cluster with more spikes keeps them. Ties go to the other
        criterion, then to the smaller cluster id.

    """
    cluster_ids = [int(c) for c in cluster_ids]
    amplitudes = amplitudes or {}
    values = {c: amplitudes.get(c) for c in cluster_ids}
    known = all(v is not None and np.isfinite(v) for v in values.values())
    if known and cluster_ids:
        key = lambda c: (-float(values[c]), -int(n_spikes[c]), c)  # noqa: E731
        rule = 'amplitude'
    else:
        key = lambda c: (-int(n_spikes[c]), c)  # noqa: E731
        rule = 'n_spikes'
    return sorted(cluster_ids, key=key), rule


def find_double_counted(
    spike_times,
    spikes_per_cluster,
    pairs,
    window,
    amplitudes=None,
    included=None,
    check=_no_check,
):
    """Find the spikes counted twice in pairs of clusters.

    For every pair, the spikes of the two clusters within `window` of each other are counted
    and compared with the chance level (`coincidence_statistic`). Of the two spikes of a
    coincident pair, the duplicate is the one of the cluster that comes last in
    `cluster_ranking`: by default the cluster with the smaller amplitude. A pair of a cluster
    with itself gives its repeated spikes (`repeated_spikes`): the later one is the duplicate.

    The duplicates are found from the cluster ranked first down: a spike is a duplicate only
    of a spike that is itself kept, so the two spikes of a pair are never both taken. The
    repeated spikes of a cluster are compared with the spikes that the other pairs leave.

    Parameters
    ----------

    spike_times : array-like
        Time of every spike of the recording, in seconds, sorted.
    spikes_per_cluster : dict
        Maps the cluster ids to their sorted spike ids.
    pairs : list
        Tuples `(cluster_a, cluster_b)`; `(c, c)` stands for the repeated spikes of `c`.
    window : float
        Largest time between two coincident spikes, in seconds.
    amplitudes : dict
        Maps the cluster ids to an amplitude, optional.
    included : function
        `included(pair)` tells whether the duplicates of a `PairCoincidences` are taken. By
        default, they are when the pair has more coincidences than chance.
    check : function
        `check()` is called before every pair. An exception that it raises stops the search.

    Returns
    -------

    found : Bunch
        `pairs` (a list of `PairCoincidences`, in the order given), `rule` (see
        `cluster_ranking`), `spike_ids` (the duplicates of the included pairs, sorted) and
        `by_cluster` (the same by cluster).

    """
    spike_times = np.asarray(spike_times)
    if included is None:
        included = lambda pair: pair.exceeds_chance  # noqa: E731
    pairs = [(int(a), int(b)) for a, b in pairs]
    cluster_ids = list(dict.fromkeys(c for pair in pairs for c in pair))
    ids = {c: np.asarray(spikes_per_cluster[c], dtype=np.int64) for c in cluster_ids}
    times = {c: _as_times(spike_times[ids[c]]) for c in cluster_ids}
    n_spikes = {c: len(ids[c]) for c in cluster_ids}
    order, rule = cluster_ranking(cluster_ids, n_spikes, amplitudes)
    rank = {c: i for i, c in enumerate(order)}

    results = {}
    for a, b in pairs:
        if (a, b) in results or (b, a) in results:
            continue
        check()
        if a == b:
            statistic = coincidence_statistic(times[a], window=window)
            n_coincident = len(repeated_spikes(times[a], window))
        else:
            statistic = coincidence_statistic(times[a], times[b], window=window)
            n_coincident = len(coincident_pairs(times[a], times[b], window)[0])
        result = PairCoincidences(
            cluster_a=a,
            cluster_b=b,
            n_a=n_spikes[a],
            n_b=n_spikes[b],
            n_coincident=n_coincident,
            expected=statistic.expected,
            ratio=statistic.ratio,
            p_value=statistic.p_value,
            loser=a if rank[a] > rank[b] else b,
        )
        result.included = bool(included(result))
        results[a, b] = result

    # The spikes that every cluster keeps, as a mask over its spikes.
    kept = {c: np.ones(n_spikes[c], dtype=bool) for c in cluster_ids}
    for loser in order:
        within = results.get((loser, loser))
        repeated = _NO_SPIKES
        if within is not None and within.included:
            # Of several detections in this cluster, the first one is compared with the others.
            repeated = repeated_spikes(times[loser], window)
            kept[loser][repeated] = False
        keepers = []
        for (a, b), result in results.items():
            if a == b or not result.included or result.loser != loser:
                continue
            check()
            keeper = a if b == loser else b
            # The keeper ranks higher: the spikes it keeps are final.
            keeper_index = np.flatnonzero(kept[keeper])
            loser_index = np.flatnonzero(kept[loser])
            _, taken = coincident_pairs(
                times[keeper][keeper_index], times[loser][loser_index], window
            )
            taken = loser_index[taken]
            kept[loser][taken] = False
            result.spike_ids = ids[loser][taken]
            keepers.append(times[keeper][keeper_index])
        if not len(repeated):
            continue
        # The first spike of a group may have been taken above. A later spike of the group is a
        # duplicate only if it is near another spike that stays, of this cluster or of one that
        # it was compared with. Without one, the first of these later spikes stays.
        keepers.append(times[loser][kept[loser]])
        alone = np.ones(len(repeated), dtype=bool)
        for keeper_times in keepers:
            alone &= ~_is_within(times[loser][repeated], keeper_times, window)
        alone = repeated[alone]
        stays = np.setdiff1d(alone, alone[repeated_spikes(times[loser][alone], window)])
        kept[loser][stays] = True
        within.spike_ids = ids[loser][np.setdiff1d(repeated, stays)]

    by_cluster = {c: ids[c][~kept[c]] for c in cluster_ids if not kept[c].all()}
    spike_ids = np.sort(np.concatenate(list(by_cluster.values()))) if by_cluster else _NO_SPIKES
    return Bunch(
        pairs=list(results.values()),
        rule=rule,
        spike_ids=spike_ids,
        by_cluster=by_cluster,
    )


def neighbour_clusters(cluster_id, positions, max_distance):
    """Return the clusters whose position is within `max_distance` of that of a cluster, with
    their distance, nearest first.

    Parameters
    ----------

    cluster_id : int
    positions : dict
        Maps the cluster ids to the position of their best channel, in µm.
    max_distance : float

    Returns
    -------

    neighbours : list
        Tuples `(cluster_id, distance)`.

    """
    reference = np.asarray(positions[cluster_id], dtype=np.float64)
    out = []
    for other, position in positions.items():
        if other == cluster_id:
            continue
        distance = float(np.linalg.norm(np.asarray(position, dtype=np.float64) - reference))
        if distance <= max_distance:
            out.append((int(other), distance))
    return sorted(out, key=lambda item: (item[1], item[0]))


# ------------------------------------------------------------------------------
# Synchronous spikes on distant parts of the probe
# ------------------------------------------------------------------------------


def probe_parts(channel_positions, min_separation):
    """Group the channels of a probe into parts that are more than `min_separation` apart.

    Two channels at `min_separation` or less are in the same part, and so are the channels
    they are each close to: the parts are the groups that remain. Any two channels of
    different parts are thus more than `min_separation` apart. On a probe with several
    shanks, a separation between the site spacing and the shank spacing gives the shanks.

    Parameters
    ----------

    channel_positions : array-like
        `(n_channels, n_dims)` positions, in µm.
    min_separation : float

    Returns
    -------

    parts : array
        The part of every channel, from 0, numbered by the position of their first channel
        (by x, then by y).

    """
    positions = np.asarray(channel_positions, dtype=np.float64)
    n = len(positions)
    if not n:
        return np.zeros(0, dtype=np.int64)
    positions = positions.reshape((n, -1))
    close = cKDTree(positions).query_pairs(float(min_separation), output_type='ndarray')
    graph = coo_matrix((np.ones(len(close)), (close[:, 0], close[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    # Number the parts by their first channel along the probe.
    order = np.lexsort(positions.T[::-1])
    _, first = np.unique(labels[order], return_index=True)
    renumber = np.argsort(np.argsort(first))
    return renumber[labels]


def synchronous_spikes(spike_times, spike_parts, window, min_parts, min_spikes=0, check=_no_check):
    """Find the spikes that occur at once on several parts of the probe.

    A synchronous event has a central spike with spikes of at least `min_parts` parts of the
    probe within `±window` of it, its own part included, and at least `min_spikes` spikes,
    itself included. All the spikes within `±window` of a central spike are flagged.

    The work is a few passes over the spikes for every part of the probe.

    Parameters
    ----------

    spike_times : array-like
        Sorted spike times, in seconds.
    spike_parts : array-like
        The part of the probe of every spike, from 0; a negative part is left out.
    window : float
        In seconds.
    min_parts : int
    min_spikes : int
    check : function
        `check()` is called before every pass over the spikes. An exception that it raises
        stops the search.

    Returns
    -------

    flagged : array
        A boolean for every spike.

    """
    times = _as_times(spike_times)
    parts = np.asarray(spike_parts).ravel()
    n = len(times)
    flagged = np.zeros(n, dtype=bool)
    present = np.unique(parts[parts >= 0]) if n else ()
    if len(present) < min_parts or min_parts < 1:
        return flagged
    first = np.searchsorted(times, times - window - _EPSILON, side='left')
    last = np.searchsorted(times, times + window + _EPSILON, side='right')
    # A centre needs as many spikes around it as parts: few spikes pass.
    in_parts = np.r_[0, np.cumsum(parts >= 0)]
    n_around = in_parts[last] - in_parts[first]
    candidates = np.flatnonzero((n_around >= max(min_parts, min_spikes)) & (parts >= 0))
    if not len(candidates):
        return flagged
    first_c, last_c = first[candidates], last[candidates]
    n_parts = np.zeros(len(candidates), dtype=np.int32)
    cumulated = np.zeros(n + 1, dtype=np.int32)
    for part in present:
        check()
        np.cumsum(parts == part, dtype=np.int32, out=cumulated[1:])
        n_parts += cumulated[last_c] > cumulated[first_c]
    centre = np.zeros(n, dtype=bool)
    centre[candidates[n_parts >= min_parts]] = True
    np.cumsum(centre, dtype=np.int32, out=cumulated[1:])
    flagged = (cumulated[last] > cumulated[first]) & (parts >= 0)
    return flagged


def group_events(times, window):
    """Number the events of flagged spikes: a spike more than `window` after the previous
    flagged spike starts a new event.

    Returns
    -------

    events : array
        The event of every spike, from 0.

    """
    times = _as_times(times)
    if not len(times):
        return np.zeros(0, dtype=np.int64)
    return np.r_[0, np.cumsum(np.diff(times) > window + _EPSILON)].astype(np.int64)


def shifted_spike_times(spike_times, spike_parts, n_parts, window, rng):
    """Shift the spikes of every part of the probe by a different time, to break the
    synchrony between the parts while keeping the spike trains of each part.

    The shifts are spread over about 50 ms, at least 5 windows from each other: slow common
    changes of the firing rates remain.

    Returns
    -------

    times, parts : arrays
        The shifted spike times, sorted, and the part of each.

    """
    times = _as_times(spike_times)
    parts = np.asarray(spike_parts).ravel()
    step = max(10.0 * window, 0.05 / max(n_parts, 1))
    shifts = (rng.permutation(n_parts) + rng.uniform(0.0, 0.5, n_parts)) * step
    shifted = times + np.where(parts >= 0, shifts[np.clip(parts, 0, n_parts - 1)], 0.0)
    order = np.argsort(shifted, kind='stable')
    return shifted[order], parts[order], order


def count_synchrony(spike_times, flagged, window, counted=None):
    """Return the number of events and of flagged spikes. With `counted`, a boolean for every
    spike, only these spikes are counted, and the events that have one of them."""
    flagged = np.asarray(flagged, dtype=bool)
    events = group_events(_as_times(spike_times)[flagged], window)
    if counted is not None:
        events = events[np.asarray(counted, dtype=bool)[flagged]]
    return len(np.unique(events)), len(events)


def find_synchrony(
    spike_times,
    spike_clusters,
    cluster_parts,
    window,
    min_parts,
    min_spikes=0,
    noise_clusters=(),
    check=_no_check,
):
    """Find the synchronous events of the spikes of all clusters (see `synchronous_spikes`).

    The spikes of the noise clusters take part in the events, but are not returned: they are
    in noise already.

    Parameters
    ----------

    spike_times : array-like
        Sorted spike times, in seconds.
    spike_clusters : array-like
        The cluster of every spike.
    cluster_parts : dict
        Maps the cluster ids to their part of the probe, from 0. The spikes of the other
        clusters are left out.
    window, min_parts, min_spikes, check
        As in `synchronous_spikes`.
    noise_clusters : list

    Returns
    -------

    found : Bunch
        `spike_ids` (sorted), `events` (the event of each of these spikes, from 0), `n_events`,
        `clusters` and `counts` (the clusters of these spikes and how many each has, the
        largest number first), `n_spikes` (the number of spikes searched), and `spike_parts`
        and `counted`, the arguments of `chance_synchrony`.

    """
    times = _as_times(spike_times)
    spike_clusters = np.asarray(spike_clusters)
    size = int(max([-1, *cluster_parts, *noise_clusters, spike_clusters.max(initial=-1)])) + 1
    part_of_cluster = np.full(size, -1, dtype=np.int64)
    for cluster_id, part in cluster_parts.items():
        part_of_cluster[cluster_id] = part
    is_noise = np.zeros(size, dtype=bool)
    is_noise[np.asarray(list(noise_clusters), dtype=np.int64)] = True
    spike_parts = part_of_cluster[spike_clusters]
    counted = ~is_noise[spike_clusters]

    flagged = synchronous_spikes(times, spike_parts, window, min_parts, min_spikes, check=check)
    # The events are those of all the flagged spikes: one with noise spikes in the middle is
    # still one event.
    ids = np.flatnonzero(flagged).astype(np.int64)
    events = group_events(times[ids], window)
    ids, events = ids[counted[ids]], events[counted[ids]]
    events = np.unique(events, return_inverse=True)[1] if len(events) else events
    clusters, counts = np.unique(spike_clusters[ids], return_counts=True)
    order = np.lexsort((clusters, -counts))
    return Bunch(
        spike_ids=ids,
        events=events,
        n_events=int(events[-1]) + 1 if len(events) else 0,
        clusters=clusters[order],
        counts=counts[order],
        n_spikes=len(times),
        spike_parts=spike_parts,
        counted=counted,
    )


def chance_synchrony(
    spike_times,
    spike_parts,
    window,
    min_parts,
    min_spikes=0,
    counted=None,
    seed=0,
    check=_no_check,
):
    """Count the synchronous events of spike trains shifted between the parts of the probe:
    one draw of what chance gives.

    Parameters
    ----------

    spike_times, spike_parts, window, min_parts, min_spikes, check
        As in `synchronous_spikes`.
    counted : array-like
        A boolean for every spike: only these spikes are counted, though all take part.
    seed : int
        The shifts depend on the seed only.

    Returns
    -------

    n_events, n_spikes : int

    """
    parts = np.asarray(spike_parts).ravel()
    n_parts = int(parts.max()) + 1 if len(parts) else 0
    if n_parts < 1:
        return 0, 0
    rng = np.random.default_rng(seed)
    times, shifted_parts, order = shifted_spike_times(spike_times, parts, n_parts, window, rng)
    check()
    flagged = synchronous_spikes(times, shifted_parts, window, min_parts, min_spikes, check=check)
    counted = np.asarray(counted, dtype=bool)[order] if counted is not None else None
    return count_synchrony(times, flagged, window, counted=counted)
