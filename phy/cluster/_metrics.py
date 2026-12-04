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

# ------------------------------------------------------------------------------
# Kilosort refractoriness
# ------------------------------------------------------------------------------


def _count_pair_bins(st, start, n_pairs, tbin, block_size=1 << 16):
    """Count the time differences between pairs of spikes, by bins of `tbin`.

    Each spike `i` is paired with the `n_pairs[i]` spikes from `start[i]` on. The difference
    `st[j] - st[i]` falls in the bin `np.round((st[j] - st[i]) / tbin)`.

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

    Returns
    -------
    counts : ndarray
        Number of differences in the bins 0, 1, ...

    """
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
            d -= st[rows, None]
            d /= tbin
            np.rint(d, out=d)
            counts = np.bincount(d.astype(np.int64).ravel())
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
    st = np.sort(np.asarray(spike_times, dtype=np.float64))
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


def _kilosort_ccg_metrics(K, n1, n2, T, nbins=500, tbin=1 / 1000):
    """Return `(R12, Q12)` from a correlogram, as `kilosort.CCG.CCG_metrics()` computes them."""
    K = np.array(K, dtype=np.float64)
    irange1 = np.hstack((np.arange(1, nbins // 2), np.arange(3 * nbins // 2, 2 * nbins)))
    irange2 = np.arange(nbins - 50, nbins - 10)
    irange3 = np.arange(nbins + 10, nbins + 50)

    # Rates in the shoulders, relative to the rate expected from the mean firing rates.
    R00 = K[irange1].sum() / (len(irange1) * tbin * n1 * n2 / T)
    R1 = K[irange2].sum() / (len(irange2) * tbin * n1 * n2 / T)
    R2 = K[irange3].sum() / (len(irange3) * tbin * n1 * n2 / T)
    R01 = max(R1, R2)

    # Mean count per bin in the fullest shoulder.
    Q00 = max(K[irange2].mean(), K[irange3].mean(), K[irange1].mean())

    # Ignore the center bin, which holds every spike paired with itself.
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
