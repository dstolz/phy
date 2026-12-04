"""Test cluster metrics and waveform similarity."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import approx

from .._metrics import kilosort_autocorrelogram, kilosort_refractoriness, waveform_similarity

# ------------------------------------------------------------------------------
# Utils
# ------------------------------------------------------------------------------


def _naive_autocorrelogram(spike_times, nbins=500, tbin=1 / 1000):
    """Count every ordered pair of spikes, including each spike with itself."""
    d = np.subtract.outer(spike_times, spike_times).ravel()
    d = d[(d >= -nbins * tbin) & (d < nbins * tbin)]
    return np.bincount(np.round(d / tbin).astype(np.int64) + nbins, minlength=2 * nbins + 1)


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
