"""Test the separability of clusters in feature space, on Gaussians with known answers."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import approx
from scipy.integrate import quad
from scipy.stats import chi2, ncx2, norm

from .._separability import (
    cluster_isolation,
    complete_features,
    d_prime,
    d_prime_overlap,
    fisher_axis,
    fisher_separability,
    isolation_distance,
    l_ratio,
    mahalanobis_squared,
    nearest_neighbor_rates,
    pair_channel_order,
    pair_d_prime,
    select_shared_channels,
)

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


def _gaussian(n, mean, seed, covariance=None):
    mean = np.asarray(mean, dtype=np.float64)
    x = np.random.default_rng(seed).normal(size=(n, len(mean)))
    if covariance is not None:
        x = x @ np.linalg.cholesky(covariance).T
    return x + mean


def _covariance(n_dims, seed=0):
    m = np.random.default_rng(seed).normal(size=(n_dims, n_dims))
    return m @ m.T + n_dims * np.eye(n_dims)


# ------------------------------------------------------------------------------
# Channels
# ------------------------------------------------------------------------------


def test_select_shared_channels():
    a = np.zeros((100, 5, 3))
    b = np.zeros((50, 5, 3))
    # Channel 0: a only. Channel 4: b only. Channel 2: 80% of a.
    a[:, 4] = np.nan
    b[:, 0] = np.nan
    a[:20, 2] = np.nan
    np.testing.assert_array_equal(select_shared_channels([a, b]), [1, 2, 3])
    # The channel that the most spikes have comes first.
    np.testing.assert_array_equal(select_shared_channels([a, b], max_channels=2), [1, 3])
    np.testing.assert_array_equal(select_shared_channels([a]), [0, 1, 2, 3])
    np.testing.assert_array_equal(select_shared_channels([a, b], min_fraction=0.9), [1, 3])

    x, rows = complete_features(a, [1, 2, 3])
    assert x.shape == (80, 9)
    assert rows.sum() == 80 and not rows[:20].any()
    x, rows = complete_features(a, [])
    assert x.shape == (0, 0) and not rows.any()


def test_select_shared_channels_keeps_most_spikes_complete():
    # Half of the spikes have channels 0 and 1, the other half channels 1 and 2: taking all
    # three would leave no spike with all its features.
    a = np.zeros((100, 3, 2))
    a[:50, 2] = np.nan
    a[50:, 0] = np.nan
    channels = select_shared_channels([a])
    assert 1 in channels and len(channels) == 2
    assert complete_features(a, channels)[1].mean() == 0.5


def test_complete_features_of_a_cluster_without_spikes():
    # As right after all the spikes of a selected cluster moved to another one.
    x, rows = complete_features(np.zeros((0, 4, 3)), np.array([0, 2]))
    assert x.shape == (0, 6) and rows.shape == (0,)


def test_select_shared_channels_without_shared_channels():
    a = np.zeros((10, 2, 3))
    b = np.zeros((10, 2, 3))
    a[:, 1] = np.nan
    b[:, 0] = np.nan
    assert len(select_shared_channels([a, b])) == 0
    assert len(select_shared_channels([])) == 0
    assert len(select_shared_channels([a[:0]])) == 0


# ------------------------------------------------------------------------------
# Fisher discriminant
# ------------------------------------------------------------------------------


def test_fisher_separability_recovers_d_prime():
    n_dims = 6
    covariance = _covariance(n_dims)
    delta = np.random.default_rng(1).normal(size=n_dims)
    for expected in (1.0, 3.0, 5.0):
        # Scale the difference of the means to a Mahalanobis distance of `expected`.
        distance = np.sqrt(delta @ np.linalg.solve(covariance, delta))
        mean = delta * expected / distance
        a = _gaussian(4000, np.zeros(n_dims), 2, covariance)
        b = _gaussian(3000, mean, 3, covariance)
        s = fisher_separability(a, b)
        assert s.cross_validated
        assert s.d_prime == approx(expected, abs=0.12)
        assert s.misclassified == approx(norm.cdf(-expected / 2), abs=0.015)
        assert (s.n_a, s.n_b, s.n_dims) == (4000, 3000, n_dims)
        # In units of the pooled standard deviation, a on the negative side.
        assert s.projection_a.mean() == approx(-expected / 2, abs=0.1)
        assert s.projection_b.mean() == approx(expected / 2, abs=0.1)
        assert s.projection_a.std() == approx(1, abs=0.06)
        assert np.isfinite(s.projection_a).all() and np.isfinite(s.projection_b).all()


def test_fisher_separability_of_one_cluster_is_cross_validated():
    # Two halves of one cluster, in many dimensions and with few spikes.
    x = _gaussian(120, np.zeros(30), 0)
    a, b = x[:60], x[60:]
    held_out = fisher_separability(a, b)
    in_sample = fisher_separability(a, b, cross_validate=False)
    assert not in_sample.cross_validated
    # The discriminant separates the spikes it was fitted on, not the others.
    assert in_sample.d_prime > 0.9
    assert held_out.d_prime < 0.4
    assert held_out.misclassified > 0.35


def test_fisher_separability_without_enough_spikes():
    a = _gaussian(100, [0, 0], 0)
    assert fisher_separability(a, a[:5] + 3) is None
    assert fisher_separability(a[:, :0], a[:, :0]) is None
    # No spread.
    assert fisher_separability(np.ones((20, 2)), np.ones((20, 2))) is None
    assert fisher_axis(a[:1], a) is None
    assert np.isnan(d_prime([1.0], [2.0, 3.0]))
    assert np.isnan(d_prime([1.0, 1.0], [1.0, 1.0]))


def test_fisher_axis_is_scaled_to_the_pooled_sd():
    covariance = _covariance(4)
    a = _gaussian(5000, np.zeros(4), 0, covariance)
    b = _gaussian(5000, [3, 0, 0, 0], 1, covariance)
    w, offset = fisher_axis(a, b)
    pa, pb = a @ w - offset, b @ w - offset
    assert pa.mean() == approx(-pb.mean(), abs=1e-9)
    pooled = np.sqrt(0.5 * (pa.var(ddof=1) + pb.var(ddof=1)))
    assert pooled == approx(1, abs=1e-6)
    assert d_prime(pa, pb) == approx(pb.mean() - pa.mean(), rel=1e-6)


def test_fisher_axis_is_that_of_hill_2011():
    # H = (cov_n + cov_m)^-1 (mean_n - mean_m), Hill et al. (2011), figure 3, with groups of very
    # different sizes and covariances.
    n_dims = 5
    cov_a = 0.1 * _covariance(n_dims, 1) + np.diag([10, 1, 1, 1, 1])
    cov_b = 0.1 * _covariance(n_dims, 2) + np.diag([1, 1, 1, 1, 10])
    a = _gaussian(4000, np.zeros(n_dims), 0, cov_a)
    b = _gaussian(60, np.ones(n_dims), 1, cov_b)
    delta = a.mean(axis=0) - b.mean(axis=0)
    hill = np.linalg.inv(np.cov(a.T) + np.cov(b.T)) @ delta
    w, _ = fisher_axis(a, b)
    # The same axis, with another length and sign.
    np.testing.assert_allclose(w / np.linalg.norm(w), -hill / np.linalg.norm(hill), atol=1e-7)
    # d′ does not depend on them.
    s = fisher_separability(a, b, cross_validate=False)
    assert s.d_prime == approx(d_prime(a @ hill, b @ hill), rel=1e-7)
    np.testing.assert_allclose(
        np.corrcoef(s.projection_a, a @ hill), [[1, -1], [-1, 1]], atol=1e-7
    )

    # Not the axis of the scatter matrices, where the larger group counts more.
    scatter = 3999 * np.cov(a.T) + 59 * np.cov(b.T)
    weighted = np.linalg.solve(scatter, delta)
    cosine = abs(w @ weighted) / (np.linalg.norm(w) * np.linalg.norm(weighted))
    assert cosine < 0.99


def test_fisher_axis_does_not_depend_on_the_numbers_of_spikes():
    a = _gaussian(500, np.zeros(3), 0, _covariance(3, 1))
    b = _gaussian(500, [2, 1, 0], 1, 0.1 * _covariance(3, 2))
    w, offset = fisher_axis(a, b)
    # The same distribution of `a`, with 20 times as many spikes.
    w_more, offset_more = fisher_axis(np.tile(a, (20, 1)), b)
    np.testing.assert_allclose(w_more, w, rtol=0.005)
    assert offset_more == approx(offset, rel=0.005)


def test_fisher_axis_does_not_depend_on_the_scale_of_the_features():
    # A feature that hardly varies can be the one that separates the clusters.
    a = _gaussian(2000, [0, 0], 0) * [1000, 1]
    b = _gaussian(2000, [0, 4], 1) * [1000, 1]
    assert fisher_separability(a, b).d_prime == approx(4, abs=0.15)


def test_fisher_separability_with_a_constant_feature_and_few_spikes():
    a = np.c_[_gaussian(100, [0, 0], 0), np.ones(100)]
    b = np.c_[_gaussian(100, [3, 0], 1), np.ones(100)]
    assert fisher_separability(a, b).d_prime == approx(3, abs=0.4)
    # Fewer spikes than features.
    s = fisher_separability(_gaussian(10, np.zeros(32), 0), _gaussian(10, np.zeros(32), 1))
    assert np.isfinite(s.d_prime) and s.d_prime < 2


# ------------------------------------------------------------------------------
# Isolation
# ------------------------------------------------------------------------------


def test_mahalanobis_squared():
    covariance = _covariance(5)
    own = _gaussian(20000, np.arange(5.0), 0, covariance)
    d2 = mahalanobis_squared(own, own)
    # Chi-square with 5 degrees of freedom.
    assert d2.mean() == approx(5, abs=0.1)
    assert np.quantile(d2, 0.5) == approx(chi2.ppf(0.5, 5), abs=0.1)
    point = np.arange(5.0) + [2, 0, 0, 0, 0]
    expected = np.array([2, 0, 0, 0, 0]) @ np.linalg.solve(covariance, [2, 0, 0, 0, 0])
    assert mahalanobis_squared(point[np.newaxis], own)[0] == approx(expected, rel=0.05)
    # Too few spikes for the covariance, or no spread.
    assert mahalanobis_squared(own, own[:6]) is None
    assert mahalanobis_squared(own, np.ones((50, 5))) is None


def test_isolation_distance_and_l_ratio_definitions():
    # Exact values on distances given by hand.
    other = np.array([9.0, 1.0, 4.0, 16.0, 25.0])
    # The distance of the n-th closest other spike.
    assert isolation_distance(other, 1) == 1.0
    assert isolation_distance(other, 3) == 9.0
    assert isolation_distance(other, 5) == 25.0
    # Not defined with fewer other spikes than own spikes.
    assert isolation_distance(other, 6) is None
    assert isolation_distance([], 3) is None
    # A sample of half of 10 other spikes: the 4th of 10 is the 2nd of the sample.
    assert isolation_distance(other, 4, n_other=10) == 4.0
    assert isolation_distance(other, 11, n_other=10) is None

    expected = chi2.sf(other, 3).sum() / 7
    assert l_ratio(other, 3, 7) == approx(expected)
    # A sample of a fifth of the other spikes stands for all of them.
    assert l_ratio(other, 3, 7, n_other=25) == approx(5 * expected)
    assert l_ratio([], 3, 7) is None
    assert l_ratio(other, 3, 0) is None


def test_cluster_isolation_matches_the_gaussian_values():
    n_dims = 4
    n_own, n_other = 5000, 20000
    shift = 4.0
    own = _gaussian(n_own, np.zeros(n_dims), 0)
    other = _gaussian(n_other, [shift, 0, 0, 0], 1)
    isolation = cluster_isolation(own, other)

    # The squared distances of the other spikes follow a noncentral chi-square.
    distribution = ncx2(n_dims, shift**2)
    assert isolation.isolation_distance == approx(distribution.ppf(n_own / n_other), rel=0.06)
    expected_l = (
        n_other * quad(lambda d: chi2.sf(d, n_dims) * distribution.pdf(d), 0, np.inf)[0] / n_own
    )
    assert isolation.l_ratio == approx(expected_l, rel=0.1)
    assert (isolation.n_own, isolation.n_other, isolation.n_dims) == (n_own, n_other, n_dims)
    assert (isolation.n_own_total, isolation.n_other_total) == (n_own, n_other)
    assert isolation.own_distances.mean() == approx(n_dims, abs=0.2)

    # Samples of a fifth of the own spikes and a tenth of the others estimate the same values.
    sampled = cluster_isolation(own[::5], other[::10], n_own=n_own, n_other=n_other)
    assert (sampled.n_own, sampled.n_other) == (n_own // 5, n_other // 10)
    assert sampled.isolation_distance == approx(isolation.isolation_distance, rel=0.15)
    assert sampled.l_ratio == approx(isolation.l_ratio, rel=0.3)
    # Both samples are thinned to a tenth of their spikes for the nearest neighbours.
    assert (sampled.n_nn_own, sampled.n_nn_other) == (n_own // 10, n_other // 10)
    assert sampled.nn_hit_rate == approx(isolation.nn_hit_rate, abs=0.06)


def test_cluster_isolation_of_overlapping_and_distant_clusters():
    n_dims = 3
    own = _gaussian(2000, np.zeros(n_dims), 0)
    # Other spikes from the same distribution: half of them are as close as an own spike.
    same = _gaussian(2000, np.zeros(n_dims), 1)
    isolation = cluster_isolation(own, same)
    assert isolation.l_ratio == approx(0.5, abs=0.03)
    assert isolation.nn_hit_rate == approx(0.5, abs=0.04)
    assert isolation.nn_miss_rate == approx(0.5, abs=0.04)
    # The farthest of the other spikes.
    assert isolation.isolation_distance == approx(isolation.other_distances.max())

    far = _gaussian(2000, [30, 0, 0], 2)
    isolation = cluster_isolation(own, far)
    assert isolation.l_ratio < 1e-12
    assert isolation.isolation_distance > 500
    assert isolation.nn_hit_rate == 1.0
    assert isolation.nn_miss_rate == 0.0


def test_cluster_isolation_without_enough_spikes():
    own = _gaussian(200, np.zeros(3), 0)
    assert cluster_isolation(own[:5], own) is None
    # Fewer spikes than features + 2.
    assert (
        cluster_isolation(_gaussian(12, np.zeros(20), 0), _gaussian(50, np.zeros(20), 1)) is None
    )

    # No other spikes: the distances of the own spikes only.
    alone = cluster_isolation(own, np.zeros((0, 3)))
    assert alone.n_other == 0
    assert alone.isolation_distance is None
    assert alone.l_ratio is None
    assert alone.nn_hit_rate is None and alone.nn_miss_rate is None

    # More own spikes than other spikes: no isolation distance, but an L-ratio.
    few = cluster_isolation(own, own[:50] + 3)
    assert few.isolation_distance is None
    assert few.l_ratio is not None


def test_nearest_neighbor_rates_density_matching():
    own = _gaussian(1000, [0, 0], 0)
    other = _gaussian(1000, [0, 0], 1)
    # `own` is all of the cluster, `other` a sample of a tenth of the other spikes: a tenth of
    # the own spikes are compared, and most of their neighbours are other spikes.
    hit, miss, k_own, k_other = nearest_neighbor_rates(own, other, n_own=1000, n_other=10000)
    assert (k_own, k_other) == (100, 1000)
    assert hit == approx(1 / 11, abs=0.04)
    assert miss == approx(1 / 11, abs=0.04)
    # Too few own spikes left.
    hit, miss, k_own, k_other = nearest_neighbor_rates(own[:50], other, n_own=50, n_other=10**6)
    assert hit is None and miss is None
    # No more than `max_spikes` spikes are compared.
    hit, miss, k_own, k_other = nearest_neighbor_rates(own, other, max_spikes=500)
    assert (k_own, k_other) == (250, 250)
    assert hit == approx(0.5, abs=0.08)


def test_d_prime_overlap():
    assert d_prime_overlap(0) == 1
    # Twice the fraction of a Gaussian beyond half of d'.
    assert d_prime_overlap(2) == approx(2 * 0.158655, abs=1e-5)
    values = [d_prime_overlap(d) for d in (0, 0.5, 1, 2, 4, 8, 100)]
    assert values == sorted(values, reverse=True) and values[-1] >= 0


def test_pair_d_prime():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 1000, 3, 2))
    b[:, 1, 0] += 3
    assert pair_d_prime(a, b) == approx(3, abs=0.2)
    # Only the channels where both have features count.
    a[:, 1] = np.nan
    assert pair_d_prime(a, b) < 0.3
    a[:, [0, 2]] = np.nan
    assert pair_d_prime(a, b) is None
    assert pair_d_prime(b[:5], b) is None


def test_pair_channel_order():
    best = {7: [4, 5, 6], 3: [5, 8]}
    # The best channels in turn, those of the smallest cluster id first, without duplicates.
    assert pair_channel_order(best) == [5, 4, 8, 6]
    assert pair_channel_order(dict(reversed(best.items()))) == [5, 4, 8, 6]
    assert pair_channel_order({3: [], 7: [1, 0]}) == [1, 0]


def test_select_shared_channels_order():
    groups = [np.zeros((20, 5, 1)) for _ in range(2)]
    assert select_shared_channels(groups, max_channels=2).tolist() == [0, 1]
    # Only among the given channels, the first ones when as many spikes have them.
    assert select_shared_channels(groups, max_channels=2, order=[4, 2, 0]).tolist() == [2, 4]
    # A channel with more spikes still comes first.
    groups[0][:5, 4] = np.nan
    assert select_shared_channels(groups, max_channels=2, order=[4, 2, 0]).tolist() == [0, 2]
