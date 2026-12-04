"""Test cluster metrics and waveform similarity."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import approx, raises

from .. import _metrics
from .._metrics import (
    _count_pair_bins,
    _kilosort_ccg_metrics,
    _kilosort_shoulders,
    _sorted_spike_times,
    _thinned_size,
    estimated_autocorrelogram,
    kilosort_autocorrelogram,
    kilosort_crosscorrelogram,
    kilosort_refractoriness,
    pair_refractoriness,
    waveform_shape_similarity,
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


def _naive_crosscorrelogram(spike_times_1, spike_times_2, nbins=500, tbin=1 / 1000):
    """Count every pair of a spike `a` of the first train and a spike `b` of the second one,
    with Kilosort's window tests written literally."""
    a = np.asarray(spike_times_1, dtype=np.float64)[:, None]
    b = np.asarray(spike_times_2, dtype=np.float64)[None, :]
    dt = nbins * tbin
    counted = (a > b - dt) & (a <= b + dt)
    d = (b - a)[counted]
    return np.bincount(np.round(d / tbin).astype(np.int64) + nbins, minlength=2 * nbins + 1)


def _refractory_train(rate, duration, rng, refractory=0.002, contamination=0.0):
    """A renewal process with an absolute refractory period, and a fraction `contamination` of
    its spikes from Poisson noise."""
    intervals = refractory + rng.exponential(
        1 / rate - refractory, size=int(rate * duration * 1.2) + 50
    )
    spike_times = np.cumsum(intervals)
    spike_times = spike_times[spike_times < duration]
    n_noise = rng.poisson(len(spike_times) * contamination / (1 - contamination))
    return np.sort(np.r_[spike_times, rng.uniform(0, duration, n_noise)])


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


def _reference_pairs(nbins, tbin):
    """Pairs of spike trains that exercise the window, rounding and tie cases, by name."""
    rng = np.random.default_rng(5)
    dt = nbins * tbin
    pairs = {
        'one spike each': (np.array([3.0]), np.array([3.0 + dt / 3])),
        'one spike each, window apart': (np.array([3.0]), np.array([3.0 - dt])),
        'random': (rng.uniform(0, 20, size=1500), rng.uniform(5, 30, size=400)),
        'late random': (
            7000 + rng.uniform(0, 30, size=1000),
            7000 + rng.uniform(0, 30, size=1200),
        ),
    }
    # Spikes at the same sample in both trains.
    samples = rng.integers(0, 30000 * 20, size=2000)
    pairs['tied samples'] = (
        samples[:1200] / 30000,
        np.r_[samples[900:], samples[:1200:7]] / 30000,
    )

    def edges(base):
        # Differences of the window size, of half bins, and within a few units in the last
        # place of the window size on either side: the window tests and the rounding decide.
        shifted = [base, base + dt, base - dt, base + tbin / 2, base - tbin / 2]
        shifted += [base + 3 * tbin / 2, base - 5 * tbin / 2]
        for direction in (np.inf, -np.inf):
            for edge in (base + dt, base - dt):
                for _ in range(3):
                    edge = np.nextafter(edge, direction)
                    shifted.append(edge)
        return base, np.concatenate(shifted)

    base = rng.uniform(0, 100, size=300)
    pairs['window edge'] = edges(base)
    pairs['late window edge'] = edges(7200 + base)
    return pairs


def test_kilosort_crosscorrelogram_matches_naive():
    for nbins, tbin in ((500, 1 / 1000), (50, 2 / 1000), (7, 3 / 1000)):
        for name, (st1, st2) in _reference_pairs(nbins, tbin).items():
            # Both orders, so that either train is the shorter one.
            for x, y in ((st1, st2), (st2, st1)):
                K, T = kilosort_crosscorrelogram(x, y, nbins=nbins, tbin=tbin)
                K_naive = _naive_crosscorrelogram(x, y, nbins=nbins, tbin=tbin)
                assert np.array_equal(K, K_naive), (name, nbins)
                assert max(x.max(), y.max()) - min(x.min(), y.min()) == T
            # The input order does not matter.
            rng = np.random.default_rng(6)
            K, _ = kilosort_crosscorrelogram(
                rng.permutation(st1), rng.permutation(st2), nbins=nbins, tbin=tbin
            )
            assert np.array_equal(K, _naive_crosscorrelogram(st1, st2, nbins=nbins, tbin=tbin))


def test_kilosort_crosscorrelogram_window_edge():
    # Spikes `a` of the first train and `b` of the second one exactly `nbins * tbin` apart
    # count when `a` is the later one only.
    K, T = kilosort_crosscorrelogram([0.5], [0.0])
    assert K[0] == 1
    assert K.sum() == 1
    assert T == 0.5
    K, T = kilosort_crosscorrelogram([0.0], [0.5])
    assert not K.any()
    assert T == 0.5


def test_kilosort_crosscorrelogram_dtypes():
    rng = np.random.default_rng(7)
    samples_1 = rng.integers(0, 30000 * 5, size=500)
    samples_2 = rng.integers(0, 30000 * 5, size=300)
    # Integer times, here in samples at 30 kHz, with bins of 1 ms.
    K, T = kilosort_crosscorrelogram(samples_1, samples_2, tbin=30)
    assert np.array_equal(K, _naive_crosscorrelogram(samples_1, samples_2, tbin=30))
    assert max(samples_1.max(), samples_2.max()) - min(samples_1.min(), samples_2.min()) == T
    # Single precision times are converted to double precision.
    st1 = (samples_1 / 30000).astype(np.float32)
    st2 = (samples_2 / 30000).astype(np.float32)
    K, _ = kilosort_crosscorrelogram(st1, st2)
    expected = _naive_crosscorrelogram(st1.astype(np.float64), st2.astype(np.float64))
    assert np.array_equal(K, expected)


def test_kilosort_crosscorrelogram_of_a_train_with_itself():
    for name, spike_times in _reference_trains().items():
        for nbins, tbin in ((50, 2 / 1000), (500, 1 / 1000)):
            K, T = kilosort_crosscorrelogram(spike_times, spike_times, nbins=nbins, tbin=tbin)
            K_auto, T_auto = kilosort_autocorrelogram(spike_times, nbins=nbins, tbin=tbin)
            assert np.array_equal(K, K_auto), name
            assert T_auto == T


def test_kilosort_crosscorrelogram_empty():
    for st1, st2 in (([], [1.0, 2.0]), ([1.0], []), ([], [])):
        K, T = kilosort_crosscorrelogram(st1, st2)
        assert K.shape == (1001,)
        assert not K.any()
        assert T == 0


def test_pair_refractoriness_few_spikes():
    # Like Kilosort, no metrics for trains of 10 spikes or fewer.
    st = np.arange(11) * 0.1
    assert pair_refractoriness(st[:10], st + 0.05) is None
    assert pair_refractoriness(st + 0.05, st[:10]) is None
    metrics = pair_refractoriness(st, st + 0.05)
    assert set(metrics) == {'ccg_ratio', 'ccg_probability', 'verdict', 'merged_ratio', 'thinned'}
    # Nor when all spikes occur at the same time.
    assert pair_refractoriness(np.zeros(20), np.zeros(30)) is None
    assert pair_refractoriness(np.zeros(20), np.ones(30)) is not None


def test_pair_refractoriness_metrics():
    rng = np.random.default_rng(8)
    neuron = _refractory_train(20, 600, rng)
    first = rng.random(len(neuron)) < 0.7
    halves = neuron[first], neuron[~first]
    other = _refractory_train(5, 600, rng)
    edge = _reference_pairs(500, 1 / 1000)['window edge']
    tied = _reference_pairs(500, 1 / 1000)['tied samples']
    for st1, st2 in (halves, (neuron, other), (other, halves[0]), edge, tied):
        metrics = pair_refractoriness(st1, st2)
        K, T = kilosort_crosscorrelogram(st1, st2)
        ccg = _kilosort_ccg_metrics(K, len(st1), len(st2), T)
        assert (metrics.ccg_ratio, metrics.ccg_probability) == ccg
        # Kilosort's contamination of the two trains merged, exactly.
        assert metrics.merged_ratio == kilosort_refractoriness(np.r_[st1, st2])[0]
        assert metrics.thinned is False
    assert pair_refractoriness(*halves).verdict == 'same'
    assert pair_refractoriness(neuron, other).verdict == 'different'


def test_pair_refractoriness_simulated_neurons():
    # `s` is the number of pairs per bin that the shoulders of the cross-correlogram hold on
    # average: the verdict depends on it, more than on the numbers of spikes.
    rng = np.random.default_rng(12)
    checked = set()
    for rate in (0.5, 5, 50):
        for duration in (600, 7200):
            # One neuron, alone or with 10% of its spikes from noise, split at random.
            for contamination in (0, 0.1):
                neuron = _refractory_train(rate, duration, rng, contamination=contamination)
                for fraction in (0.5, 0.8, 0.95):
                    first = rng.random(len(neuron)) < fraction
                    st1, st2 = neuron[first], neuron[~first]
                    metrics = pair_refractoriness(st1, st2, max_pairs=2_000_000)
                    verdict = metrics.verdict if metrics else None
                    s = len(st1) * len(st2) / 1000 / duration
                    assert verdict != 'different', (rate, duration, contamination, fraction)
                    if contamination == 0 and s >= 10:
                        assert verdict == 'same', (rate, duration, fraction)
                        checked.add('same')
                    if s < 0.1:
                        assert verdict is None
                        checked.add('sparse same')
            # Two independent neurons, with the same rate or 20 times less.
            for ratio in (1, 20):
                st1 = _refractory_train(rate, duration, rng)
                st2 = _refractory_train(rate / ratio, duration, rng)
                metrics = pair_refractoriness(st1, st2, max_pairs=2_000_000)
                verdict = metrics.verdict if metrics else None
                s = len(st1) * len(st2) / 1000 / duration
                if s >= 5:
                    assert verdict != 'same', (rate, duration, ratio)
                if s >= 20:
                    assert verdict == 'different', (rate, duration, ratio)
                    checked.add(f'different {ratio}')
                if s < 0.1:
                    assert verdict is None
                    checked.add('sparse different')
    assert checked == {'same', 'different 1', 'different 20', 'sparse same', 'sparse different'}


def test_thinned_size():
    rng = np.random.default_rng(10)
    large = np.sort(rng.uniform(0, 3600, size=72000))
    small = np.sort(rng.uniform(0, 3600, size=7200))
    assert _thinned_size(large, small, 0.5, 10**9) is None
    # The large train is thinned first.
    assert len(small) < _thinned_size(large, small, 0.5, 100_000) < len(large)
    # Two trains of 72000 spikes over an hour have about 72000^2 / 3600 pairs within 0.5 s
    # of each other across, and half as many within each.
    expected = 72000 * (100_000 / (2 * 72000**2 / 3600)) ** 0.5
    assert _thinned_size(large, large, 0.5, 100_000) == approx(expected, rel=0.05)
    # At least 11 spikes are kept, whatever the bound.
    assert _thinned_size(large, small, 0.5, 0) == 11
    metrics = pair_refractoriness(large, small, max_pairs=0)
    assert metrics.thinned
    assert metrics.verdict is None


def test_pair_refractoriness_thinning(monkeypatch):
    rng = np.random.default_rng(9)
    duration = 3600
    neuron = _refractory_train(40, duration, rng)
    first = rng.random(len(neuron)) < 0.5
    pairs = {
        'halves': (neuron[first], neuron[~first], 300_000),
        'independent': (
            _refractory_train(30, duration, rng),
            _refractory_train(30, duration, rng),
            300_000,
        ),
        # A small Poisson train with a large refractory one: the pairs within the large train
        # and the pairs across are kept with different probabilities.
        'unequal': (_refractory_train(20, duration, rng), rng.uniform(0, duration, 7200), 100_000),
    }

    # Count the time differences that are computed.
    n_pairs = []
    count_pair_bins = _metrics._count_pair_bins

    def _counting(st, start, n, tbin, **kwargs):
        n_pairs.append(n.sum())
        return count_pair_bins(st, start, n, tbin, **kwargs)

    monkeypatch.setattr(_metrics, '_count_pair_bins', _counting)

    for name, (st1, st2, max_pairs) in pairs.items():
        n_pairs.clear()
        full = pair_refractoriness(st1, st2)
        work = sum(n_pairs)
        n_pairs.clear()
        thinned = pair_refractoriness(st1, st2, max_pairs=max_pairs)
        thinned_work = sum(n_pairs)
        assert thinned.thinned and not full.thinned
        assert thinned_work < 1.2 * max_pairs < work / 2, name
        assert thinned.verdict == full.verdict, name
        # Over 40 seeds, the thinned ratio of the independent trains is 0.02 lower on average
        # (a minimum over windows is lower with fewer pairs), with a standard deviation of
        # 0.03.
        assert thinned.ccg_ratio == approx(full.ccg_ratio, abs=0.1), name
        # Without dividing each part by the probability that its pairs were kept, the
        # thinned merged ratio of the unequal trains would be 0.46 instead of 0.17.
        assert thinned.merged_ratio == approx(full.merged_ratio, abs=0.05), name
        # The same subsets for the same spike times and seed, in any order.
        assert pair_refractoriness(rng.permutation(st1), st2, max_pairs=max_pairs) == thinned
        if name != 'halves':  # whose ratios are 0 with any subsets
            assert pair_refractoriness(st1, st2, max_pairs=max_pairs, seed=1) != thinned


def test_sorted_spike_times():
    st = np.sort(np.random.default_rng(13).uniform(0, 10, size=100))
    # Sorted times are used as they are, without a copy.
    assert _sorted_spike_times(st) is st
    shuffled = np.random.default_rng(14).permutation(st)
    assert np.array_equal(_sorted_spike_times(shuffled), st)
    assert np.array_equal(_sorted_spike_times(np.array([3, 1, 2])), [1.0, 2.0, 3.0])
    assert _sorted_spike_times(np.array([3, 1, 2])).dtype == np.float64
    assert _sorted_spike_times([]).shape == (0,)


def _counting_pair_bins(monkeypatch):
    """Record the number of time differences that `_count_pair_bins()` computes per call."""
    n_pairs = []
    count_pair_bins = _metrics._count_pair_bins

    def _counting(st, start, n, tbin, **kwargs):
        n_pairs.append(n.sum())
        return count_pair_bins(st, start, n, tbin, **kwargs)

    monkeypatch.setattr(_metrics, '_count_pair_bins', _counting)
    return n_pairs


def test_estimated_autocorrelogram(monkeypatch):
    rng = np.random.default_rng(15)
    st = _refractory_train(40, 600, rng, contamination=0.2)
    n = len(st)
    K, T = kilosort_autocorrelogram(st)

    # Without thinning, Kilosort's autocorrelogram.
    for max_pairs in (None, 10**9):
        acg = estimated_autocorrelogram(st, max_pairs=max_pairs)
        assert np.array_equal(acg.K, K)
        assert acg.n_spikes == n
        assert acg.thinned is False
    for st_small in ([], st[:1], st[:11]):
        acg = estimated_autocorrelogram(st_small, max_pairs=0)
        assert np.array_equal(acg.K, kilosort_autocorrelogram(st_small)[0])
        assert acg.n_spikes == len(st_small) and not acg.thinned

    # With thinning, the work is bounded, and each bin is an unbiased estimate.
    max_pairs = 40_000
    n_pairs = _counting_pair_bins(monkeypatch)
    estimates = []
    for seed in range(20):
        n_pairs.clear()
        acg = estimated_autocorrelogram(st, max_pairs=max_pairs, seed=seed)
        assert acg.thinned and acg.n_spikes == n
        assert sum(n_pairs) < 1.2 * max_pairs < np.sum(K) / 4
        estimates.append(acg.K)
    mean = np.mean(estimates, axis=0)
    irange1, _, _ = _kilosort_shoulders(500)
    center = slice(490, 511)
    for bins in (irange1, center, [500]):
        assert np.sum(mean[bins]) == approx(np.sum(K[bins]), rel=0.03)
    # The metrics of a single estimate are close to the exact ones.
    contamination = _kilosort_ccg_metrics(estimates[0], n, n, T)[0]
    assert contamination == approx(kilosort_refractoriness(st)[0], abs=0.05)

    # The subset depends on the spike times and the seed only.
    acg = estimated_autocorrelogram(rng.permutation(st), max_pairs=max_pairs, seed=0)
    assert np.array_equal(acg.K, estimates[0])
    assert not np.array_equal(estimates[1], estimates[0])


def test_pair_refractoriness_with_autocorrelograms(monkeypatch):
    rng = np.random.default_rng(16)
    neuron = _refractory_train(20, 600, rng)
    first = rng.random(len(neuron)) < 0.7
    pairs = [
        (neuron[first], neuron[~first]),
        (neuron, _refractory_train(5, 600, rng)),
        _reference_pairs(500, 1 / 1000)['window edge'],
        _reference_pairs(500, 1 / 1000)['tied samples'],
    ]
    # Without thinning, the metrics of the trains alone.
    for st1, st2 in pairs:
        acgs = [estimated_autocorrelogram(st) for st in (st1, st2)]
        expected = pair_refractoriness(st1, st2)
        for max_pairs in (None, 10**9):
            assert pair_refractoriness(st1, st2, max_pairs, autocorrelograms=acgs) == expected
        if len(st1) != len(st2):
            with raises(ValueError):
                pair_refractoriness(st1, st2, autocorrelograms=acgs[::-1])
    acgs = [estimated_autocorrelogram(st) for st in (neuron[:10], neuron)]
    assert pair_refractoriness(neuron[:10], neuron, autocorrelograms=acgs) is None

    # A thinned autocorrelogram makes the metrics thinned.
    st1, st2 = neuron, neuron[:500] + 0.001
    acgs = [estimated_autocorrelogram(st1, max_pairs=1000), estimated_autocorrelogram(st2)]
    assert pair_refractoriness(st1, st2, autocorrelograms=acgs).thinned

    # With thinning, a pair costs one cross-correlogram of at most about `max_pairs` pairs.
    duration = 3600
    neuron = _refractory_train(40, duration, rng)
    first = rng.random(len(neuron)) < 0.5
    pairs = {
        'halves': (neuron[first], neuron[~first], 100_000),
        'independent': (
            _refractory_train(30, duration, rng),
            _refractory_train(30, duration, rng),
            100_000,
        ),
        # A small Poisson train with a large refractory one: only the large one is thinned.
        'unequal': (_refractory_train(20, duration, rng), rng.uniform(0, duration, 7200), 100_000),
    }
    for name, (st1, st2, max_pairs) in pairs.items():
        full = pair_refractoriness(st1, st2)
        acgs = [estimated_autocorrelogram(st, max_pairs=max_pairs) for st in (st1, st2)]
        n_pairs = _counting_pair_bins(monkeypatch)
        thinned = pair_refractoriness(st1, st2, max_pairs=max_pairs, autocorrelograms=acgs)
        monkeypatch.undo()
        assert len(n_pairs) == 1 and n_pairs[0] < 1.2 * max_pairs, name
        assert thinned.thinned and not full.thinned
        assert thinned.verdict == full.verdict, name
        assert thinned.ccg_ratio == approx(full.ccg_ratio, abs=0.1), name
        # The pairs across the trains are divided by the probability that they were kept, and
        # the estimates of the pairs within each train are unbiased: so is the merged
        # autocorrelogram.
        assert thinned.merged_ratio == approx(full.merged_ratio, abs=0.05), name
        # The same subsets for the same spike times and seed.
        again = pair_refractoriness(
            rng.permutation(st1), st2, max_pairs=max_pairs, autocorrelograms=acgs
        )
        assert again == thinned


def test_waveform_shape_similarity():
    t = np.linspace(-1, 1, 40)
    a = np.zeros((60, 2))
    a[10:50, 0] = -np.exp(-(t**2) / 0.05)
    a[10:50, 1] = 0.5 * a[10:50, 0]

    # The same shape at any size.
    for c in (1, 2, 0.3, 1e-3, 123.4):
        shape, size = waveform_shape_similarity(a, c * a)
        assert shape == 1.0
        assert size == approx(c)
    rng = np.random.default_rng(11)
    for _ in range(100):
        w = rng.normal(size=(rng.integers(1, 90), rng.integers(1, 40)))
        c = rng.uniform(0.01, 100)
        assert waveform_shape_similarity(w, c * w, max_lag=rng.integers(0, 5))[0] == 1.0

    shape, size = waveform_shape_similarity(a, -a)
    assert -1 <= shape == approx(-1)
    assert size == approx(1)

    # The same waveform on swapped channels has another shape.
    assert waveform_shape_similarity(a, a[:, ::-1])[0] < 0.9

    # A shifted copy matches when the shift is allowed, with the lags of
    # `waveform_similarity()`.
    for shift in (3, -3):
        shifted = np.roll(a, shift, axis=0)
        assert waveform_similarity(a, shifted, max_lag=3) == approx(1)
        assert waveform_shape_similarity(a, 2 * shifted)[0] < 0.9
        assert waveform_shape_similarity(a, 2 * shifted, max_lag=2)[0] < 0.99
        assert waveform_shape_similarity(a, 2 * shifted, max_lag=3)[0] == approx(1)
        assert waveform_shape_similarity(2 * shifted, a, max_lag=3)[0] == approx(1)
        assert waveform_shape_similarity(a, 2 * shifted, max_lag=1000)[0] == approx(1)

    # The cosine similarity, with the norms of the whole waveforms, maximized over the lags.
    for _ in range(20):
        w1, w2 = rng.normal(size=(2, 30, 4))
        dots = [np.sum(w1[lag:] * w2[: 30 - lag]) for lag in range(4)]
        dots += [np.sum(w1[: 30 - lag] * w2[lag:]) for lag in range(1, 4)]
        norms = np.linalg.norm(w1) * np.linalg.norm(w2)
        shape, size = waveform_shape_similarity(w1, w2, max_lag=3)
        assert shape == approx(max(dots) / norms)
        assert size == approx(np.linalg.norm(w2) / np.linalg.norm(w1))

    # Zero waveforms.
    zero = np.zeros_like(a)
    assert waveform_shape_similarity(zero, a) == (0.0, 0.0)
    assert waveform_shape_similarity(a, zero) == (0.0, 0.0)
    assert waveform_shape_similarity(zero, zero) == (0.0, 0.0)

    # Waveforms of different lengths are compared on their first samples.
    for b in (2 * a[:50], 2 * np.r_[a, a[:7]]):
        shape, size = waveform_shape_similarity(a, b)
        assert shape == 1.0
        assert size == approx(2)
