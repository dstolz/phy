"""Cluster metrics and waveform similarity computed from a cluster's own spikes.

Kilosort writes per-cluster metrics, such as `cluster_ContamPct.tsv` and
`cluster_KSLabel.tsv`, for the clusters it found. The refractoriness functions below reproduce
Kilosort 4's definitions (`kilosort/CCG.py`), so that phy can compute the same metrics for the
clusters that manual splits and merges create.

"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from phylib.utils import Bunch

# ------------------------------------------------------------------------------
# Kilosort refractoriness
# ------------------------------------------------------------------------------


def _sorted_spike_times(spike_times):
    """Return spike times as a sorted float64 array.

    Spike times usually come sorted, and checking that they are costs much less than sorting
    them again: a million spikes take less than 1 ms to check and about 10 ms to sort.

    """
    st = np.asarray(spike_times, dtype=np.float64)
    if len(st) > 1 and not np.all(st[1:] >= st[:-1]):
        st = np.sort(st)
    return st


def _count_pair_bins(st, start, n_pairs, tbin, block_size=1 << 16, ref=None, offset=0):
    """Count the time differences between pairs of spikes, by bins of `tbin`.

    Each spike `i` of `ref` is paired with the `n_pairs[i]` spikes of `st` from `start[i]` on.
    The difference `st[j] - ref[i]` falls in the bin `np.round((st[j] - ref[i]) / tbin)`.

    Parameters
    ----------
    st : ndarray
        Sorted spike times.
    start : ndarray
        Index of each spike's first partner.
    n_pairs : ndarray
        Number of partners of each spike.
    tbin : float
        Bin width.
    block_size : int
        Number of differences computed at once, which bounds the memory.
    ref : ndarray
        Times of the spikes that have the partners, `st` by default.
    offset : int
        Added to the bins, which must not be negative once it is added.

    Returns
    -------
    counts : ndarray
        Number of differences in the bins `-offset`, `1 - offset`, ...

    """
    ref = st if ref is None else ref
    out = np.zeros(1, dtype=np.int64)
    spikes = np.flatnonzero(n_pairs)
    if not len(spikes):
        return out
    # Spikes with the same number of partners make a 2-D block of differences, one row per
    # spike, which takes few NumPy operations and no padding. The smallest integer type sorts
    # fastest (NumPy sorts 8 and 16-bit integers by radix).
    sizes = n_pairs[spikes]
    key = sizes.astype(np.min_scalar_type(int(sizes.max())))
    spikes = spikes[np.argsort(key, kind='stable')]
    sizes = n_pairs[spikes]
    bounds = np.r_[0, np.flatnonzero(np.diff(sizes)) + 1, len(spikes)]
    for group_start, group_end in zip(bounds[:-1], bounds[1:]):
        size = int(sizes[group_start])
        partners = sliding_window_view(st, size)
        step = max(1, block_size // size)
        for block_start in range(group_start, group_end, step):
            rows = spikes[block_start : min(group_end, block_start + step)]
            d = partners[start[rows]]
            d -= ref[rows, None]
            d /= tbin
            np.rint(d, out=d)
            bins = d.astype(np.int64).ravel()
            if offset:
                # Added after rounding: `np.rint` rounds halves to even, so adding an odd
                # offset first would change the bin of a half-bin difference.
                bins += offset
            counts = np.bincount(bins)
            if len(counts) > len(out):
                counts[: len(out)] += out
                out = counts
            else:
                out[: len(counts)] += counts
    return out


def kilosort_autocorrelogram(spike_times, nbins=500, tbin=1 / 1000):
    """Return Kilosort 4's autocorrelogram of a spike train.

    This reproduces `kilosort.CCG.compute_CCG(st, st)`: `K[nbins + k]` counts the ordered pairs
    of spikes whose time difference rounds to `k` bins of `tbin` seconds, for
    `-nbins <= k <= nbins`. The center bin includes every spike paired with itself.

    Parameters
    ----------
    spike_times : array-like
        Spike times in seconds.
    nbins : int
        Number of bins on each side of the center bin.
    tbin : float
        Bin width in seconds.

    Returns
    -------
    K : ndarray
        Pair counts, shape `(2 * nbins + 1,)`.
    T : float
        Time between the first and the last spike, in seconds.

    """
    st = _sorted_spike_times(spike_times)
    K = np.zeros(2 * nbins + 1)
    if not len(st):
        return K, 0.0
    T = st[-1] - st[0]
    dt = nbins * tbin
    K[nbins] += len(st)
    # Kilosort's window tests, written the same way so that they round the same way: for an
    # earlier and a later spike, the pair counts when the earlier spike is after
    # `later - dt`, and the reversed pair when the later spike is at most `earlier + dt`.
    # Later spikes are further away, so the partners of spike `i` that pass a test are the
    # spikes from `i + 1` up to a bound, which a binary search finds. The work is then
    # proportional to the number of pairs in the window.
    after = np.arange(1, len(st) + 1)
    forward_end = np.maximum(np.searchsorted(st - dt, st, side='left'), after)
    backward_end = np.maximum(np.searchsorted(st, st + dt, side='right'), after)
    both_end = np.minimum(forward_end, backward_end)
    # The reversed pair has the opposite difference, which rounds to the opposite bin
    # (`np.round` rounds halves to even), so the pairs that pass both tests are counted once
    # for both directions.
    both = _count_pair_bins(st, after, both_end - after, tbin)
    K[nbins:][: len(both)] += both
    K[nbins::-1][: len(both)] += both
    # Pairs on the edge of the window may pass one test only.
    forward = _count_pair_bins(st, both_end, forward_end - both_end, tbin)
    K[nbins:][: len(forward)] += forward
    backward = _count_pair_bins(st, both_end, backward_end - both_end, tbin)
    K[nbins::-1][: len(backward)] += backward
    return K, T


def kilosort_crosscorrelogram(spike_times_1, spike_times_2, nbins=500, tbin=1 / 1000):
    """Return Kilosort 4's cross-correlogram of two spike trains.

    `K[nbins + k]` counts the pairs of a spike `a` of the first train and a spike `b` of the
    second one with `a > b - nbins * tbin` and `a <= b + nbins * tbin`, whose difference
    `b - a` rounds to `k` bins of `tbin` seconds (halves to even). With twice the same train,
    this is `kilosort_autocorrelogram()`, bin for bin. The work is proportional to the number
    of pairs in the window.

    Parameters
    ----------
    spike_times_1 : array-like
        Spike times of the first train, in seconds.
    spike_times_2 : array-like
        Spike times of the second train, in seconds.
    nbins : int
        Number of bins on each side of the center bin.
    tbin : float
        Bin width in seconds.

    Returns
    -------
    K : ndarray
        Pair counts, shape `(2 * nbins + 1,)`.
    T : float
        Time between the first and the last spike of both trains, in seconds. 0 if a train is
        empty.

    """
    st1 = _sorted_spike_times(spike_times_1)
    st2 = _sorted_spike_times(spike_times_2)
    K = np.zeros(2 * nbins + 1)
    if not len(st1) or not len(st2):
        return K, 0.0
    T = max(st1[-1], st2[-1]) - min(st1[0], st2[0])
    dt = nbins * tbin
    # Kilosort's window tests, written the same way so that they round the same way. Each
    # holds for a contiguous range of either sorted train, which a binary search finds, so the
    # work is proportional to the number of pairs in the window. The pairs are found from the
    # spikes of the shorter train, which takes fewer searches and longer rows of differences.
    if len(st1) <= len(st2):
        # The spikes `b` with `a > b - dt` and `a <= b + dt`, for each spike `a`.
        start = np.searchsorted(st2 + dt, st1, side='left')
        end = np.searchsorted(st2 - dt, st1, side='left')
        counts = _count_pair_bins(st2, start, end - start, tbin, ref=st1, offset=nbins)
        K[: len(counts)] += counts
    else:
        # The spikes `a` with `b - dt < a <= b + dt`, for each spike `b`. Their difference
        # `a - b` is the opposite of `b - a`, which rounds to the opposite bin (`np.round`
        # rounds halves to even).
        start = np.searchsorted(st1, st2 - dt, side='right')
        end = np.searchsorted(st1, st2 + dt, side='right')
        counts = _count_pair_bins(st1, start, end - start, tbin, ref=st2, offset=nbins)
        K[::-1][: len(counts)] += counts
    return K, T


def _kilosort_shoulders(nbins):
    """Return the bins of the far shoulders and of the near left and right shoulders of a
    correlogram, as `kilosort.CCG.CCG_metrics()` chooses them."""
    irange1 = np.hstack((np.arange(1, nbins // 2), np.arange(3 * nbins // 2, 2 * nbins)))
    irange2 = np.arange(nbins - 50, nbins - 10)
    irange3 = np.arange(nbins + 10, nbins + 50)
    return irange1, irange2, irange3


def _kilosort_ccg_metrics(K, n1, n2, T, nbins=500, tbin=1 / 1000):
    """Return `(R12, Q12)` from a correlogram, as `kilosort.CCG.CCG_metrics()` computes them."""
    K = np.array(K, dtype=np.float64)
    irange1, irange2, irange3 = _kilosort_shoulders(nbins)

    # Rates in the shoulders, relative to the rate expected from the mean firing rates.
    R00 = K[irange1].sum() / (len(irange1) * tbin * n1 * n2 / T)
    R1 = K[irange2].sum() / (len(irange2) * tbin * n1 * n2 / T)
    R2 = K[irange3].sum() / (len(irange3) * tbin * n1 * n2 / T)
    R01 = max(R1, R2)

    # Mean count per bin in the fullest shoulder.
    Q00 = max(K[irange2].mean(), K[irange3].mean(), K[irange1].mean())

    # Ignore the center bin, which holds every spike paired with itself. Kilosort ignores it
    # in a cross-correlogram too, where it holds the pairs less than half a bin apart.
    K[nbins] = 0

    # Test increasingly wide central windows of the correlogram.
    Ri = np.zeros(10)
    Qi = np.zeros(10)
    for i in range(1, 11):
        n_pairs = K[nbins - i : nbins + i + 1].sum()
        Ri[i - 1] = n_pairs / (2 * i * tbin * n1 * n2 / T)
        n = n_pairs / 2
        lam = Q00 * i
        # Probability of at most `n` pairs in the window when `lam` are expected, using a
        # Gaussian approximation of the Poisson distribution.
        Qi[i - 1] = 1 / 2 * (1 + math.erf((n - lam) / (1e-10 + 2 * lam) ** 0.5))

    R12 = np.min(Ri) / (1e-10 + max(R00, R01))
    Q12 = np.min(Qi)
    return float(R12), float(Q12)


def kilosort_refractoriness(spike_times, nbins=500, tbin=1 / 1000):
    """Return Kilosort 4's refractoriness metrics `(R12, Q12)` of a spike train.

    `R12` is the rate of spike pairs within a few milliseconds, relative to the rate in the
    shoulders of the autocorrelogram: Kilosort writes `100 * R12` to `cluster_ContamPct.tsv`.
    `Q12` is the probability of seeing so few pairs near the center if the cluster had no
    refractory period. Kilosort labels a cluster `good` when `R12 < acg_threshold` (0.2 by
    default) and `Q12 < 0.2`.

    Like Kilosort, return None for 10 spikes or fewer, or when all spikes occur at the same
    time. Kilosort writes a contamination of 0 and the label `mua` for such clusters.

    Parameters
    ----------
    spike_times : array-like
        Spike times in seconds.

    Returns
    -------
    metrics : tuple or None
        `(R12, Q12)`.

    """
    spike_times = np.asarray(spike_times, dtype=np.float64)
    if len(spike_times) <= 10 or spike_times.max() - spike_times.min() == 0:
        return None
    K, T = kilosort_autocorrelogram(spike_times, nbins=nbins, tbin=tbin)
    n = len(spike_times)
    return _kilosort_ccg_metrics(K, n, n, T, nbins=nbins, tbin=tbin)


# ------------------------------------------------------------------------------
# Refractoriness of a pair of spike trains
# ------------------------------------------------------------------------------

# Largest probability, in each central window, that a pair of trains whose ratio is the
# threshold shows the pairs that make the verdict 'different' (see `pair_refractoriness()`).
_DIFFERENT_PROBABILITY = 0.01
# Fewest pairs per bin in the shoulders of the cross-correlogram for the verdict 'different'.
_DIFFERENT_MIN_RATE = 1.0
# Fewest spikes that thinning keeps in a train.
_THINNED_MIN_SPIKES = 11


def _poisson_tail_bound(k, mu):
    """Return an upper bound on the probability of at least `k` events when `mu` are expected.

    This is the Chernoff bound of the Poisson distribution, `exp(-mu) (e mu / k)^k` for
    `k > mu`, which needs no special function and never underestimates the probability.

    """
    if k <= mu:
        return 1.0
    if mu <= 0:
        return 0.0
    return math.exp(k - mu - k * math.log(k / mu))


def _significantly_above(K, ratio, nbins):
    """Return whether every central window of a cross-correlogram holds significantly more
    pairs than trains with the refractoriness ratio `ratio` would give."""
    irange1, irange2, irange3 = _kilosort_shoulders(nbins)
    # The denominator of Kilosort's ratio: the mean count per bin in the fullest shoulder.
    rate = max(K[irange1].mean(), K[irange2].mean(), K[irange3].mean())
    if rate < _DIFFERENT_MIN_RATE:
        return False
    for i in range(1, 11):
        # The window of the ratio `Ri`, without the center bin.
        n_pairs = K[nbins - i : nbins + i + 1].sum() - K[nbins]
        if _poisson_tail_bound(n_pairs, ratio * 2 * i * rate) >= _DIFFERENT_PROBABILITY:
            return False
    return True


def _window_pairs(st1, st2, dt, n_samples=1000):
    """Estimate the number of pairs of a spike of `st1` and a spike of `st2` at most `dt` apart.

    Only the partners of a regular sample of the spikes of `st1` are counted, so that the cost
    hardly grows with the number of spikes. The sample follows changes of the firing rate.

    """
    sample = st1[:: max(1, len(st1) // n_samples)]
    partners = np.searchsorted(st2, sample + dt, side='right')
    partners -= np.searchsorted(st2, sample - dt, side='left')
    return partners.sum() * len(st1) / len(sample)


def _kept_pairs(n1, n2, m1, m2):
    """Return the probabilities that a pair of spikes within the first train, within the second
    one, and across, is kept when random subsets of `m1` and `m2` spikes are kept."""
    return m1 * (m1 - 1) / (n1 * (n1 - 1)), m2 * (m2 - 1) / (n2 * (n2 - 1)), m1 * m2 / (n1 * n2)


def _largest_size(n_pairs, max_pairs, n):
    """Return the largest number of spikes `m`, at least 11, such that `n_pairs(m)` is at most
    `max_pairs`, or None when `n_pairs(n)` is. `n_pairs` must increase with `m`."""
    lo, hi = _THINNED_MIN_SPIKES, n
    if n_pairs(hi) <= max_pairs:
        return None
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if n_pairs(mid) <= max_pairs:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _thinned_size(st1, st2, dt, max_pairs, within=True):
    """Return the largest number of spikes `m` such that keeping at most `m` spikes of each
    train keeps at most `max_pairs` pairs closer than `dt` in expectation, within the trains
    and across (across only if `within` is False), or None when all spikes can be kept."""
    n1, n2 = len(st1), len(st2)
    within1 = (_window_pairs(st1, st1, dt) - n1) / 2 if within else 0
    within2 = (_window_pairs(st2, st2, dt) - n2) / 2 if within else 0
    across = _window_pairs(st1, st2, dt)

    def n_pairs(m):
        p11, p22, p12 = _kept_pairs(n1, n2, min(n1, m), min(n2, m))
        return p11 * within1 + p22 * within2 + p12 * across

    return _largest_size(n_pairs, max_pairs, max(n1, n2))


def estimated_autocorrelogram(spike_times, max_pairs=None, seed=0, nbins=500, tbin=1 / 1000):
    """Return Kilosort 4's autocorrelogram of a spike train, estimated from a random subset of
    its spikes when it has more than `max_pairs` pairs of spikes closer than `nbins * tbin`.

    The subset is as large as the bound allows, and at least 11 spikes. Its counts are divided
    by the probability `m (m - 1) / (n (n - 1))` that a pair of spikes of the train is kept
    with `m` of its `n` spikes, which makes every bin an unbiased estimate of the bin of the
    whole train; the center bin, which also counts each spike paired with itself, counts the
    `n` spikes of the whole train. Without thinning, the autocorrelogram is exactly
    `kilosort_autocorrelogram()`. The subset depends only on the spike times, `max_pairs` and
    `seed`.

    `pair_refractoriness()` takes the autocorrelograms of the two trains of a pair, so that a
    train compared with several others has its autocorrelogram computed once.

    Parameters
    ----------
    spike_times : array-like
        Spike times in seconds.
    max_pairs : int
        Largest expected number of pairs to count, or None to count all.
    seed : int
        Seed of the random subset that `max_pairs` may require.
    nbins : int
        Number of bins on each side of the center bin.
    tbin : float
        Bin width in seconds.

    Returns
    -------
    autocorrelogram : Bunch
        * `K`: estimated pair counts, shape `(2 * nbins + 1,)`.
        * `n_spikes`: number of spikes of the train.
        * `thinned`: whether `max_pairs` required a random subset.

    """
    st = _sorted_spike_times(spike_times)
    n = len(st)
    m = None
    if max_pairs is not None and n > _THINNED_MIN_SPIKES:
        within = (_window_pairs(st, st, nbins * tbin) - n) / 2
        m = _largest_size(lambda m: m * (m - 1) / (n * (n - 1)) * within, max_pairs, n)
    if m is None:
        K, _ = kilosort_autocorrelogram(st, nbins=nbins, tbin=tbin)
        return Bunch(K=K, n_spikes=n, thinned=False)
    rng = np.random.default_rng(seed)
    K, _ = kilosort_autocorrelogram(
        st[np.sort(rng.choice(n, m, replace=False, shuffle=False))], nbins=nbins, tbin=tbin
    )
    K[nbins] -= m
    K /= m * (m - 1) / (n * (n - 1))
    K[nbins] += n
    return Bunch(K=K, n_spikes=n, thinned=True)


def pair_refractoriness(
    spike_times_1,
    spike_times_2,
    max_pairs=None,
    seed=0,
    ccg_threshold=0.25,
    nbins=500,
    tbin=1 / 1000,
    autocorrelograms=None,
):
    """Return Kilosort 4's refractoriness metrics of a pair of spike trains, and a verdict.

    The metrics are those of `kilosort_refractoriness()`, on the cross-correlogram of the two
    trains (`kilosort_crosscorrelogram()`): the ratio is the rate of pairs of a spike of each
    train within a few milliseconds, relative to the rate in the shoulders. It is near 0 when
    the two trains can be one neuron, whose spikes are never that close, and near 1 for two
    independent neurons. Like Kilosort, the metrics ignore the pairs less than half a bin
    apart (the center bin).

    The verdict is:

    * `'same'` when Kilosort's merge test passes: `ccg_ratio < ccg_threshold` and
      `ccg_probability < 0.05`.
    * `'different'` when the cross-correlogram is clearly not refractory: `ccg_ratio >=
      ccg_threshold`, the shoulders hold at least 1 pair per bin, and each of the ten central
      windows that `ccg_ratio` is the minimum over holds so many pairs that trains whose true
      ratio is `ccg_threshold` would show as many with a probability below 0.01. That
      probability is the Chernoff bound of the Poisson distribution, whose mean is
      `ccg_threshold` times the count that the shoulders predict; the bound never
      underestimates it. In simulations, two independent neurons were 'different' half the
      time when the shoulders held 4 pairs per bin (about `n1 * n2 * tbin / T`, with `T` the
      recording time), 93% of the time with 10 and always with 20, whatever the ratio of
      their firing rates. The two random halves of one neuron with a 2 ms refractory period
      were never 'different', even with enough noise spikes to bring their true ratio to the
      threshold. Halves of a cluster that is itself not refractory, and trains whose spikes
      coincide, such as the same spikes found twice, can be 'different': merging them would
      not give a refractory cluster.
    * None otherwise: not enough pairs to tell.

    `max_pairs` bounds the work, which is proportional to the number of pairs of spikes closer
    than `nbins * tbin`, within the trains and across (estimated from the partners of a regular
    sample of 1000 to 2000 spikes of each train). When there are more, each train is reduced to a random
    subset of the same number of spikes, as large as the bound allows; a train with fewer
    spikes is kept whole, and a train keeps at least 11 spikes whatever `max_pairs`. Random
    deletion keeps each pair with a probability that does not depend on its time difference,
    so the expected counts of a correlogram keep their proportions: the ratios estimate the
    same values, and only the probability and the verdict lose power. Pairs within a train and
    pairs across trains are kept with different probabilities when the two trains lose
    different fractions of their spikes, so each part of the merged autocorrelogram (pairs
    within each train, pairs across) is divided by the probability that its pairs were kept,
    which keeps every bin of it an unbiased estimate. The subsets depend only on the spike
    times, `max_pairs` and `seed`.

    `autocorrelograms` gives the autocorrelograms of the two trains, as
    `estimated_autocorrelogram()` returns them, for a train that is compared with several
    others. A pair then costs one cross-correlogram: `max_pairs` bounds the pairs across the
    trains only, and the merged autocorrelogram adds the given estimates of the pairs within
    each train to the pairs across, divided by the probability that they were kept. Without
    thinning, the metrics are those computed without `autocorrelograms`.

    Parameters
    ----------
    spike_times_1 : array-like
        Spike times of the first train, in seconds.
    spike_times_2 : array-like
        Spike times of the second train, in seconds.
    max_pairs : int
        Largest expected number of pairs to count, or None to count all.
    seed : int
        Seed of the random subsets that `max_pairs` may require.
    ccg_threshold : float
        Kilosort's `ccg_threshold`, the largest ratio of two trains that it merges.
    nbins : int
        Number of bins on each side of the center bin of the correlograms.
    tbin : float
        Bin width in seconds.
    autocorrelograms : tuple
        The autocorrelograms of the first and the second train, from
        `estimated_autocorrelogram()` with the same `nbins` and `tbin`, or None to compute
        them.

    Returns
    -------
    metrics : Bunch or None
        None, as Kilosort skips such trains, when either train has 10 spikes or fewer or all
        spikes occur at the same time. Otherwise:

        * `ccg_ratio`: `R12` of the cross-correlogram.
        * `ccg_probability`: `Q12` of the cross-correlogram.
        * `verdict`: `'same'`, `'different'` or None, as above.
        * `merged_ratio`: `R12` of the autocorrelogram of both trains together, as
          `kilosort_refractoriness()` gives it: Kilosort's contamination of the merged
          cluster, as a fraction.
        * `thinned`: whether `max_pairs` required random subsets, here or in the given
          autocorrelograms.

    """
    st1 = _sorted_spike_times(spike_times_1)
    st2 = _sorted_spike_times(spike_times_2)
    n1, n2 = len(st1), len(st2)
    if n1 <= 10 or n2 <= 10:
        return None
    T = max(st1[-1], st2[-1]) - min(st1[0], st2[0])
    if T == 0:
        return None
    if autocorrelograms is not None:
        acg1, acg2 = autocorrelograms
        if (acg1.n_spikes, acg2.n_spikes) != (n1, n2):
            raise ValueError('The autocorrelograms are not those of these spike trains.')

    m1, m2 = n1, n2
    m = None
    if max_pairs is not None:
        within = autocorrelograms is None
        m = _thinned_size(st1, st2, nbins * tbin, max_pairs, within=within)
    if m is not None:
        rng = np.random.default_rng(seed)
        m1, m2 = min(n1, m), min(n2, m)
        if m1 < n1:
            st1 = st1[np.sort(rng.choice(n1, m1, replace=False, shuffle=False))]
        if m2 < n2:
            st2 = st2[np.sort(rng.choice(n2, m2, replace=False, shuffle=False))]

    K12, _ = kilosort_crosscorrelogram(st1, st2, nbins=nbins, tbin=tbin)
    # As in Kilosort's merge test, the metrics ignore the center bin, which here holds the
    # pairs of spikes less than half a bin apart rather than each spike paired with itself.
    ccg_ratio, ccg_probability = _kilosort_ccg_metrics(K12, m1, m2, T, nbins=nbins, tbin=tbin)

    # The autocorrelogram of both trains together counts the pairs within each train, and the
    # pairs across in both directions. The pairs from the second train to the first are those
    # from the first to the second, mirrored, except in the outermost bins, where the window
    # tests decide and which the metrics do not use. Each part is divided by the probability
    # that thinning kept its pairs, which keeps each bin an unbiased estimate when the two
    # trains are thinned by different fractions.
    p11, p22, p12 = _kept_pairs(n1, n2, m1, m2)
    thinned = m is not None
    if autocorrelograms is None:
        K11, _ = kilosort_autocorrelogram(st1, nbins=nbins, tbin=tbin)
        K22, _ = kilosort_autocorrelogram(st2, nbins=nbins, tbin=tbin)
        K11, K22 = K11 / p11, K22 / p22
    else:
        # Estimates of the whole trains already.
        K11, K22 = acg1.K, acg2.K
        thinned = thinned or acg1.thinned or acg2.thinned
    merged = K11 + K22 + (K12 + K12[::-1]) / p12
    merged_ratio, _ = _kilosort_ccg_metrics(merged, n1 + n2, n1 + n2, T, nbins=nbins, tbin=tbin)

    if ccg_ratio < ccg_threshold and ccg_probability < 0.05:
        verdict = 'same'
    elif ccg_ratio >= ccg_threshold and _significantly_above(K12, ccg_threshold, nbins):
        verdict = 'different'
    else:
        verdict = None
    return Bunch(
        ccg_ratio=ccg_ratio,
        ccg_probability=ccg_probability,
        verdict=verdict,
        merged_ratio=merged_ratio,
        thinned=thinned,
    )


# ------------------------------------------------------------------------------
# Waveform similarity
# ------------------------------------------------------------------------------


def waveform_similarity(a, b, max_lag=0):
    """Return the similarity of two waveforms on the same channels.

    The similarity is `2 <a, b> / (|a|^2 + |b|^2)`, maximized over shifts of `b` by up to
    `max_lag` samples in either direction. It is 1 for identical waveforms and decreases with
    differences in shape and in size: a waveform twice as large as another one scores at most
    0.8 against it. Waveforms of opposite polarity score below 0.

    Parameters
    ----------
    a : array-like
        Waveform, shape `(n_samples, n_channels)`.
    b : array-like
        Waveform on the same channels as `a`, shape `(n_samples, n_channels)`.
    max_lag : int
        Largest time shift, in samples.

    Returns
    -------
    similarity : float
        Between -1 and 1. 0 if both waveforms are zero.

    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    norm = np.sum(a**2) + np.sum(b**2)
    if norm <= 0:
        return 0.0
    max_lag = max(0, min(int(max_lag), n - 1))
    best = -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            dot = np.sum(a[lag:] * b[: n - lag])
        else:
            dot = np.sum(a[: n + lag] * b[-lag:])
        best = max(best, dot)
    return float(2 * best / norm)


def waveform_shape_similarity(a, b, max_lag=0):
    """Return the similarity in shape, and the relative size, of two waveforms on the same
    channels.

    The shape similarity is the cosine similarity `<a, b> / (|a| |b|)`, maximized over shifts
    of `b` by up to `max_lag` samples in either direction. As in `waveform_similarity()`, the
    product at a shift covers the samples where the shifted waveforms overlap, and the norms
    cover the whole waveforms: the part of a waveform that a shift pushes out of the overlap
    counts as a difference, so that a large shift cannot match the tails of two waveforms
    alone. The similarity is 1 for waveforms of the same shape, whatever their sizes, and -1
    for opposite polarities.

    Parameters
    ----------
    a : array-like
        Waveform, shape `(n_samples, n_channels)`.
    b : array-like
        Waveform on the same channels as `a`, shape `(n_samples, n_channels)`.
    max_lag : int
        Largest time shift, in samples.

    Returns
    -------
    shape : float
        Between -1 and 1. 0 if either waveform is zero.
    size : float
        `|b| / |a|`. 0 if `a` is zero.

    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    norm_a = np.sqrt(np.sum(a**2))
    norm_b = np.sqrt(np.sum(b**2))
    size = float(norm_b / norm_a) if norm_a > 0 else 0.0
    if norm_a <= 0 or norm_b <= 0:
        return 0.0, size
    a = a / norm_a
    b = b / norm_b
    max_lag = max(0, min(int(max_lag), n - 1))
    # For waveforms of norm 1, `<a, b> = 1 - |a - b|^2 / 2`, which is never above 1 and is
    # exactly 1 for waveforms of the same shape, whose normalized differences are rounding
    # errors. At a shift, the samples out of the overlap are differences with zeros.
    best = np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            d = np.sum((a[lag:] - b[: n - lag]) ** 2)
            d += np.sum(a[:lag] ** 2) + np.sum(b[n - lag :] ** 2)
        else:
            d = np.sum((a[: n + lag] - b[-lag:]) ** 2)
            d += np.sum(a[n + lag :] ** 2) + np.sum(b[:-lag] ** 2)
        best = min(best, d)
    return float(max(-1.0, 1 - best / 2)), size
