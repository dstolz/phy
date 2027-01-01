"""Test the sliding refractory period metric and the dip test."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import approx, mark

from .._dip_table import DIP_NULL_PROBABILITIES, DIP_NULL_QUANTILES, DIP_NULL_SIZES
from .._quality_metrics import (
    RP_FAIL,
    RP_PASS,
    RP_TOO_FEW,
    bimodality_test,
    dip_pvalue,
    dip_pvalue_floor,
    dip_statistic,
    dip_test,
    refractory_violations,
    regular_subset,
    simulate_dip_null,
    sliding_refractory,
)

SAMPLE_RATE = 30000.0

# ------------------------------------------------------------------------------
# Utils
# ------------------------------------------------------------------------------


def _spike_train(rate, duration, refractory_period, contamination, seed):
    """Simulate a neuron with an absolute refractory period, firing at
    `rate * (1 - contamination)`, plus Poisson spikes of other neurons at
    `rate * contamination`. Times are multiples of the sampling period."""
    rng = np.random.default_rng(seed)
    neuron_rate = rate * (1 - contamination)
    n = int(1.5 * neuron_rate * duration) + 100
    intervals = refractory_period + rng.exponential(1 / neuron_rate - refractory_period, n)
    neuron = np.cumsum(intervals)
    neuron = neuron[neuron < duration]
    others = rng.random(rng.poisson(rate * contamination * duration)) * duration
    return np.round(np.sort(np.r_[neuron, others]) * SAMPLE_RATE) / SAMPLE_RATE


# ------------------------------------------------------------------------------
# Sliding refractory period
# ------------------------------------------------------------------------------


def test_refractory_violations_count_every_close_pair_once():
    st = _spike_train(30, 60, 0.001, 0.3, seed=0)
    durations, violations = refractory_violations(st, SAMPLE_RATE)

    assert len(durations) == 300
    assert durations[0] == approx(1 / SAMPLE_RATE)
    assert durations[-1] == approx(0.010)
    samples = np.round(st * SAMPLE_RATE).astype(np.int64)
    close = np.abs(samples[:, None] - samples[None, :])
    for k in (1, 2, 15, 60, 300):
        # Pairs that differ by fewer than k samples.
        assert violations[k - 1] == np.triu(close < k, 1).sum()


def test_refractory_violations_of_few_spikes():
    for st in ([], [1.0]):
        durations, violations = refractory_violations(st, SAMPLE_RATE)
        assert len(durations) == 300
        assert not violations.any()
    # Two spikes in the same sample are a pair at every delay.
    _, violations = refractory_violations([1.0, 1.0, 5.0], SAMPLE_RATE)
    assert (violations == 1).all()


def test_sliding_refractory_passes_a_clean_neuron():
    st = _spike_train(10, 3600, 0.002, 0.0, seed=1)
    r = sliding_refractory(st, SAMPLE_RATE)

    assert r.status == RP_PASS
    assert r.min_contamination == 0.5
    assert r.confidence > 99.9
    assert r.violations == 0
    # The most confident refractory period is the real one.
    assert r.rp == approx(0.002, abs=2e-4)
    assert r.n_spikes == r.n_spikes_used == len(st)
    assert r.firing_rate == approx(10, rel=0.05)
    assert r.confidence_matrix.shape == (len(r.contamination_levels), len(r.durations))
    # Refractory periods from 0.5 to 10 ms are tested.
    assert r.durations[0] == approx(0.0005)
    assert r.durations[-1] == approx(0.010)


@mark.parametrize('contamination', [0.02, 0.05])
def test_sliding_refractory_bounds_a_small_contamination(contamination):
    for seed in range(5):
        st = _spike_train(10, 3600, 0.002, contamination, seed=seed)
        r = sliding_refractory(st, SAMPLE_RATE)
        assert r.status == RP_PASS
        # A bound of the real contamination with 90 % confidence, and not a loose one.
        assert 100 * contamination - 1.5 <= r.min_contamination <= 100 * contamination + 3
        assert r.violations <= r.max_violations
        assert r.max_violations < r.expected_violations


@mark.parametrize('contamination', [0.2, 0.3])
def test_sliding_refractory_fails_a_contaminated_neuron(contamination):
    for seed in range(5):
        st = _spike_train(10, 3600, 0.002, contamination, seed=seed)
        r = sliding_refractory(st, SAMPLE_RATE)
        assert r.status == RP_FAIL
        assert r.confidence < 10
        assert r.violations > r.max_violations
        # The bound is close to the real contamination.
        assert abs(r.min_contamination - 100 * contamination) <= 5


def test_sliding_refractory_fails_without_bound_for_multi_unit_activity():
    st = _spike_train(50, 1800, 0.002, 0.6, seed=2)
    r = sliding_refractory(st, SAMPLE_RATE)
    assert r.status == RP_FAIL
    # No contamination up to 35 % can be excluded.
    assert r.min_contamination is None
    assert r.rp_min_contamination is None


def test_sliding_refractory_cannot_tell_with_few_spikes():
    # 0.3 spikes/s for 20 minutes: no pair is expected within 10 ms with 10 % contamination.
    st = _spike_train(0.3, 1200, 0.002, 0.0, seed=3)
    r = sliding_refractory(st, SAMPLE_RATE)
    assert r.status == RP_TOO_FEW
    # Not even 35 % of contamination can be excluded.
    assert r.min_contamination is None
    assert r.violations == 0
    assert r.max_violations == -1
    assert r.confidence < 90

    for st in ([], [1.0], [2.0, 2.0]):
        r = sliding_refractory(st, SAMPLE_RATE)
        assert r.status == RP_TOO_FEW
        assert r.min_contamination is None
        assert r.confidence is None
        assert r.n_spikes == len(st)


def test_sliding_refractory_does_not_fail_a_clean_neuron_for_lack_of_spikes():
    # 6 spikes/s for 2 minutes: 2 pairs at most are expected at 10 % contamination within the
    # 2 ms refractory period, so that no train of this size can pass at this period.
    statuses = []
    for seed in range(10):
        st = _spike_train(6, 120, 0.002, 0.0, seed=seed)
        r = sliding_refractory(st, SAMPLE_RATE)
        statuses.append(r.status)
        if r.status == RP_TOO_FEW:
            assert r.violations == 0 and r.confidence <= 90
            # The bound is that of the metric: above the threshold, or none.
            assert r.min_contamination is None or r.min_contamination >= 10
    assert RP_TOO_FEW in statuses and RP_FAIL not in statuses
    # A contaminated one of the same size is still told apart.
    st = _spike_train(6, 120, 0.002, 0.6, seed=0)
    assert sliding_refractory(st, SAMPLE_RATE).status == RP_FAIL


def test_sliding_refractory_pass_criterion():
    """A train passes when it has at most the number of pairs that leaves a Poisson count of
    the expected mean larger with more than 90 % probability."""
    from scipy.stats import poisson

    st = _spike_train(5, 3600, 0.002, 0.06, seed=4)
    r = sliding_refractory(st, SAMPLE_RATE)
    n, rate = len(st), r.firing_rate
    # The rate of a steady train is its number of spikes over its duration.
    assert rate == approx(n / (st[-1] - st[0]), rel=0.01)
    expected = 2 * 0.10 * rate * r.rp * n
    assert r.expected_violations == approx(expected)
    assert r.confidence == approx(100 * poisson.sf(r.violations, expected))
    assert poisson.sf(r.max_violations, expected) > 0.9
    assert poisson.sf(r.max_violations + 1, expected) <= 0.9
    assert (r.status == RP_PASS) == (r.confidence > 90)
    # The duration can be given.
    longer = sliding_refractory(st, SAMPLE_RATE, duration=7200)
    assert longer.firing_rate == approx(n / 7200)
    assert longer.expected_violations < r.expected_violations


def test_sliding_refractory_thins_long_trains_deterministically():
    st = _spike_train(40, 600, 0.002, 0.04, seed=5)
    full = sliding_refractory(st, SAMPLE_RATE)
    a = sliding_refractory(st, SAMPLE_RATE, max_spikes=8000)
    b = sliding_refractory(st[::-1], SAMPLE_RATE, max_spikes=8000)

    assert full.n_spikes_used == len(st)
    assert a.n_spikes == len(st)
    assert a.n_spikes_used == 8000
    for name in ('status', 'min_contamination', 'confidence', 'violations', 'rp'):
        assert a[name] == b[name]
    # Thinning keeps the fraction of contaminating spikes: same verdict, looser bound.
    assert a.status == full.status == RP_PASS
    assert full.min_contamination <= a.min_contamination <= full.min_contamination + 4
    assert sliding_refractory(st, SAMPLE_RATE, max_spikes=8000, seed=1).violations is not None


# ------------------------------------------------------------------------------
# Dip statistic
# ------------------------------------------------------------------------------


def test_dip_statistic_reference_values():
    """Values of the `diptest` package (0.12), which wraps Maechler's C code."""
    k = np.arange(200)
    x = np.sin(k * 0.37) + 0.01 * k
    assert dip_statistic(x) == approx(0.01519341467950449, abs=1e-12)
    x = np.r_[np.sin(k[:100]) * 0.5, 3 + np.cos(k[:100] * 1.3) * 0.5]
    assert dip_statistic(x) == approx(0.1667474644934741, abs=1e-12)
    # With ties.
    x = (k * 7 % 13).astype(float)
    assert dip_statistic(x) == approx(0.04166666666666668, abs=1e-12)
    # The order of the values does not matter.
    assert dip_statistic(x[::-1]) == dip_statistic(x)


def test_dip_statistic_known_cases():
    # Evenly spaced values are as uniform as a sample can be: the smallest dip.
    for n in (4, 10, 101):
        assert dip_statistic(np.arange(n)) == approx(1 / (2 * n))
    # Two distant tight groups of equal size: the largest dip, 1/4, for large samples.
    n = 500
    x = np.r_[np.linspace(0, 1e-6, n), np.linspace(1, 1 + 1e-6, n)]
    assert dip_statistic(x) == approx(0.25, abs=2e-3)
    assert np.isnan(dip_statistic([]))
    assert dip_statistic([3.0, 3.0, 3.0]) == 0


def test_dip_statistic_bounds():
    rng = np.random.default_rng(0)
    for i in range(200):
        n = int(rng.integers(4, 300))
        x = rng.normal(size=n) if i % 2 else np.round(rng.exponential(size=n), 1)
        if x.min() == x.max():
            continue
        assert 1 / (2 * n) - 1e-12 <= dip_statistic(x) <= 0.25


# ------------------------------------------------------------------------------
# Dip test
# ------------------------------------------------------------------------------


def test_dip_table_is_reproducible():
    assert len(DIP_NULL_QUANTILES) == len(DIP_NULL_SIZES)
    probabilities = np.array(DIP_NULL_PROBABILITIES)
    assert (np.diff(probabilities) < 0).all()
    for row in DIP_NULL_QUANTILES:
        assert len(row) == len(probabilities)
        assert (np.diff(row) > 0).all()

    # A smaller simulation of the first row, with the same seed and so the same first
    # samples, gives the same quantiles within its sampling error.
    n = DIP_NULL_SIZES[0]
    values = np.sqrt(n) * simulate_dip_null(n, 4000, seed=0)
    assert (np.diff(values) >= 0).all()
    for p in (0.5, 0.1, 0.05):
        expected = DIP_NULL_QUANTILES[0][DIP_NULL_PROBABILITIES.index(p)]
        assert np.quantile(values, 1 - p) == approx(expected, rel=0.03)
    assert (simulate_dip_null(n, 5, seed=0) == simulate_dip_null(n, 5, seed=0)).all()


def test_dip_pvalue():
    floor = dip_pvalue_floor()
    assert floor == 1e-4
    for n in (50, 137, 2000, 100000, 10):
        # Decreasing with the dip, between the floor and 1.
        dips = np.linspace(0.5 / n, 0.25, 200)
        p = np.array([dip_pvalue(d, n) for d in dips])
        assert (np.diff(p) <= 1e-15).all()
        assert p[0] == approx(1)
        assert p[-1] == approx(floor)
    # At a tabulated size, a tabulated quantile has its probability.
    i, j = 2, DIP_NULL_PROBABILITIES.index(0.01)
    n = DIP_NULL_SIZES[i]
    assert dip_pvalue(DIP_NULL_QUANTILES[i][j] / np.sqrt(n), n) == approx(0.01)
    assert np.isnan(dip_pvalue(np.nan, 100))
    assert np.isnan(dip_pvalue(0.1, 0))


def test_dip_test_is_calibrated_between_tabulated_sizes():
    n = 150
    p = np.array([dip_test(np.random.default_rng([7, i]).random(n))[1] for i in range(2000)])
    assert (p < 0.05).mean() == approx(0.05, abs=0.02)
    assert (p < 0.5).mean() == approx(0.5, abs=0.05)


def test_dip_test_tells_unimodal_from_bimodal():
    rng = np.random.default_rng(1)
    for n in (200, 2000):
        unimodal = rng.normal(size=n)
        bimodal = np.r_[rng.normal(size=n // 2), rng.normal(4, 1, n // 2)]
        assert dip_test(unimodal)[1] > 0.05
        dip, p = dip_test(bimodal)
        assert p < 0.001
        assert dip > dip_test(unimodal)[0]


# ------------------------------------------------------------------------------
# Bimodality of a cluster
# ------------------------------------------------------------------------------


def test_regular_subset():
    assert regular_subset(5, 10).tolist() == [0, 1, 2, 3, 4]
    assert regular_subset(0, 10).tolist() == []
    subset = regular_subset(100000, 2000)
    assert len(subset) == 2000
    assert subset[0] == 0 and subset[-1] == 99999
    assert (np.diff(subset) > 0).all()
    assert np.diff(subset).max() - np.diff(subset).min() <= 1


def test_bimodality_test():
    rng = np.random.default_rng(2)
    # More values than are tested: a bounded, deterministic sample.
    values = np.r_[rng.normal(10, 1, 30000), rng.normal(16, 1, 30000)]
    rng.shuffle(values)
    r = bimodality_test(values)
    assert r.n == 2000
    assert r.p == dip_pvalue_floor()
    assert r.p_is_floor
    assert r.reason is None
    again = bimodality_test(values.copy())
    assert (again.dip, again.p) == (r.dip, r.p)

    r = bimodality_test(rng.normal(10, 1, 30000))
    assert r.p > 0.05
    assert not r.p_is_floor

    # Values that are not finite are left out.
    values = rng.normal(size=300)
    values[::3] = np.nan
    r = bimodality_test(values)
    assert r.n == 200
    assert r.p is not None


def test_bimodality_test_not_computable():
    r = bimodality_test(None)
    assert (r.dip, r.p, r.n, r.reason) == (None, None, 0, 'not available')
    r = bimodality_test(np.arange(49.0))
    assert (r.dip, r.p, r.n) == (None, None, 49)
    assert 'fewer than 50' in r.reason
    r = bimodality_test(np.full(100, np.nan))
    assert r.p is None and r.n == 0
    r = bimodality_test(np.ones(100))
    assert r.p is None and r.reason == 'all values are equal'
