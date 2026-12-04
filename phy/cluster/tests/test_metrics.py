"""Test cluster metrics and waveform similarity."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import approx

from .._metrics import (
    _count_pair_bins,
    kilosort_autocorrelogram,
    kilosort_refractoriness,
    waveform_similarity,
)

# ------------------------------------------------------------------------------
# Utils
# ------------------------------------------------------------------------------


def _naive_autocorrelogram(spike_times, nbins=500, tbin=1 / 1000):
    """Count every ordered pair of spikes, including each spike with itself."""
    d = np.subtract.outer(spike_times, spike_times).ravel()
    d = d[(d >= -nbins * tbin) & (d < nbins * tbin)]
    return np.bincount(np.round(d / tbin).astype(np.int64) + nbins, minlength=2 * nbins + 1)


def _reference_autocorrelogram(spike_times, nbins=500, tbin=1 / 1000):
    """The first implementation of `kilosort_autocorrelogram()`, a transcription of Kilosort's
    loop over lags, whose cost is the number of spikes times the largest number of spikes in
    the window."""
    st = np.sort(np.asarray(spike_times, dtype=np.float64))
    K = np.zeros(2 * nbins + 1)
    if not len(st):
        return K, 0.0
    T = st[-1] - st[0]
    dt = nbins * tbin
    K[nbins] += len(st)
    for lag in range(1, len(st)):
        earlier, later = st[:-lag], st[lag:]
        forward = earlier > later - dt
        backward = later <= earlier + dt
        if not forward.any() and not backward.any():
            break
        d = later[forward] - earlier[forward]
        K += np.bincount(np.round(d / tbin).astype(np.int64) + nbins, minlength=len(K))
        d = earlier[backward] - later[backward]
        K += np.bincount(np.round(d / tbin).astype(np.int64) + nbins, minlength=len(K))
    return K, T


def _golden_train(contaminate=False):
    """Deterministic spike train, in seconds, with intervals of at least 2 ms at 30 kHz."""
    k = np.arange(3000)
    intervals = 60 + np.floor(3000 * ((k * 0.6180339887498949) % 1)).astype(np.int64)
    samples = np.cumsum(intervals)
    if contaminate:
        # Every 7th spike has a second spike 0.5 ms later.
        samples = np.sort(np.r_[samples, samples[::7] + 15])
    return samples / 30000


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_kilosort_autocorrelogram_counts_every_pair():
    rng = np.random.default_rng(0)
    for _ in range(10):
        samples = np.sort(rng.integers(0, 30000 * 20, size=rng.integers(2, 300)))
        # Ties and half-bin intervals round like Kilosort's.
        samples[1] = samples[0]
        samples[2] = samples[0] + 15
        spike_times = samples / 30000
        K, T = kilosort_autocorrelogram(spike_times)
        expected = _naive_autocorrelogram(spike_times)
        # The outermost bins depend on how the window edge rounds; the metrics never use them.
        assert np.array_equal(K[1:-1], expected[1:-1])
        assert K.sum() == expected.sum()
        assert spike_times[-1] - spike_times[0] == T


def test_kilosort_autocorrelogram_window_edge():
    # Kilosort counts a pair exactly `nbins * tbin` apart in one direction only.
    K, T = kilosort_autocorrelogram([0.0, 0.5])
    assert K[500] == 2
    assert K[0] == 1
    assert K[1000] == 0
    assert T == 0.5


def test_kilosort_autocorrelogram_empty():
    K, T = kilosort_autocorrelogram([])
    assert K.shape == (1001,)
    assert not K.any()
    assert T == 0


def _reference_trains():
    """Spike trains that exercise the window, rounding and tie cases, by name."""
    rng = np.random.default_rng(2)
    trains = {
        'one spike': np.array([3.0]),
        'two spikes': np.array([1.0, 1.25]),
        'random': np.sort(rng.uniform(0, 20, size=3000)),
        'random samples': np.sort(rng.integers(0, 30000 * 60, size=4000)) / 30000,
        'late random': 7000 + np.sort(rng.uniform(0, 30, size=3000)),
    }
    # Bursts of 5 to 60 spikes within 20 ms, over a sparse background.
    starts = np.sort(rng.uniform(0, 60, size=60))
    bursts = [s + rng.uniform(0, 0.02, size=rng.integers(5, 60)) for s in starts]
    trains['bursty'] = np.sort(np.concatenate(bursts + [rng.uniform(0, 60, size=300)]))
    # Spikes at the same time, alone and within a train.
    trains['all tied'] = np.zeros(20)
    samples = rng.integers(0, 30000 * 10, size=500)
    trains['tied samples'] = np.sort(np.r_[samples, samples[::3], samples[::7]]) / 30000
    # Pairs whose difference is the window size, a half bin, or within a few units in the
    # last place of the window size: the window tests and the rounding decide these.
    base = np.sort(rng.uniform(0, 100, size=300))
    edges = [base, base + 0.5, base + 0.0005, base + 0.0015]
    for direction in (np.inf, -np.inf):
        shifted = base + 0.5
        for _ in range(3):
            shifted = np.nextafter(shifted, direction)
            edges.append(shifted)
    trains['window edge'] = np.sort(np.concatenate(edges))
    trains['late window edge'] = 7200 + trains['window edge']
    trains['grid'] = np.arange(0, 3, 0.0005)
    return trains


def test_kilosort_autocorrelogram_matches_reference():
    for name, spike_times in _reference_trains().items():
        for nbins, tbin in ((50, 2 / 1000), (500, 1 / 1000)):
            K, T = kilosort_autocorrelogram(spike_times, nbins=nbins, tbin=tbin)
            K_ref, T_ref = _reference_autocorrelogram(spike_times, nbins=nbins, tbin=tbin)
            assert K.dtype == K_ref.dtype
            assert np.array_equal(K, K_ref), name
            assert T_ref == T, name
        # The input order does not matter.
        shuffled = np.random.default_rng(3).permutation(spike_times)
        assert np.array_equal(kilosort_autocorrelogram(shuffled)[0], K_ref), name


def test_kilosort_autocorrelogram_bounded_blocks():
    # Small blocks give the same counts as one block.
    spike_times = _reference_trains()['bursty']
    st = np.sort(spike_times)
    start = np.arange(1, len(st) + 1)
    n_pairs = np.searchsorted(st, st + 0.5, side='right') - start
    counts = _count_pair_bins(st, start, n_pairs, 1 / 1000)
    assert counts.sum() == n_pairs.sum()
    for block_size in (1, 7, 1000):
        assert np.array_equal(
            _count_pair_bins(st, start, n_pairs, 1 / 1000, block_size=block_size), counts
        )


def test_kilosort_refractoriness_matches_kilosort():
    # Expected values computed with kilosort/CCG.py (Kilosort 4) on the same spike trains.
    assert kilosort_refractoriness(_golden_train()) == (0.0, 0.0)
    contamination, probability = kilosort_refractoriness(_golden_train(contaminate=True))
    assert contamination == approx(0.785743725153067, rel=1e-12)
    assert probability == approx(1.8079231445256028e-09, rel=1e-9)


def test_kilosort_refractoriness_poisson():
    rng = np.random.default_rng(1)
    poisson = np.sort(rng.uniform(0, 1000, size=20000))
    # A Poisson spike train has as many pairs near zero lag as elsewhere.
    contamination, probability = kilosort_refractoriness(poisson)
    assert 0.6 < contamination < 1.2
    assert probability > 0.01

    # Remove the spikes that follow another one within 3 ms: no pair within 2.5 ms remains.
    refractory = poisson[np.r_[True, np.diff(poisson) > 3e-3]]
    contamination, probability = kilosort_refractoriness(refractory)
    assert contamination == 0
    assert probability < 1e-6


def test_kilosort_refractoriness_few_spikes():
    # Kilosort gives no metrics, and writes 0 and `mua`, for 10 spikes or fewer.
    assert kilosort_refractoriness(np.arange(10) * 0.1) is None
    assert kilosort_refractoriness(np.zeros(20)) is None
    assert kilosort_refractoriness(np.arange(11) * 0.1) is not None


def test_waveform_similarity():
    t = np.linspace(-1, 1, 40)
    a = np.zeros((60, 2))
    a[10:50, 0] = -np.exp(-(t**2) / 0.05)
    a[10:50, 1] = 0.5 * a[10:50, 0]

    assert waveform_similarity(a, a) == approx(1)
    assert waveform_similarity(a, 2 * a) == approx(0.8)
    assert waveform_similarity(2 * a, a) == approx(0.8)
    assert waveform_similarity(a, -a) == approx(-1)
    assert waveform_similarity(np.zeros_like(a), np.zeros_like(a)) == 0

    # The same waveform on swapped channels is less similar.
    swapped = a[:, ::-1]
    assert waveform_similarity(a, swapped) < 0.9

    # A shifted copy matches when the shift is allowed.
    shifted = np.roll(a, 3, axis=0)
    assert waveform_similarity(a, shifted) < 0.9
    assert waveform_similarity(a, shifted, max_lag=3) == approx(1)
    assert waveform_similarity(shifted, a, max_lag=3) == approx(1)
    # A larger lag than the waveform is harmless.
    assert waveform_similarity(a, shifted, max_lag=1000) == approx(1)
