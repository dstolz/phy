"""Test the PCA distance of the spikes whose features were saved on a part of the channels."""

import numpy as np
from pytest import mark

from .._noise_rules import feature_distances, feature_reference

_N, _N_CHANNELS, _N_PCS = 6000, 10, 3
# The channels that some spikes lack, and the spikes that lack them.
_PARTIAL = np.random.default_rng(1).random(_N) < 0.3


def _features(amplitude_cv):
    """Features of one unit with a noise SD of 1, and an amplitude that varies between spikes:
    the features of the channels are correlated."""
    rng = np.random.default_rng(0)
    amplitude = rng.normal(1.0, amplitude_cv, _N)
    profile = 20 * np.exp(-0.5 * ((np.arange(_N_CHANNELS) - 4.5) / 2.0) ** 2)
    x = rng.normal(size=(_N, _N_CHANNELS, _N_PCS))
    x[:, :, 0] += amplitude[:, None] * profile
    return x


def _distances(x):
    return feature_distances(x, feature_reference(x[np.arange(1000) * _N // 1000]))


@mark.parametrize('amplitude_cv', [0.0, 0.3])
def test_spikes_without_some_features_are_not_outliers(amplitude_cv):
    # All the spikes come from one distribution: none is an outlier, whatever it lacks.
    x = _features(amplitude_cv)
    x[np.ix_(_PARTIAL, [0, 1, 2, 3])] = np.nan
    distance = _distances(x)
    for threshold in (5, 10, 20):
        assert np.mean(distance[~_PARTIAL] > threshold) < 0.005
        assert np.mean(distance[_PARTIAL] > threshold) < 0.005


def test_partial_distance_is_the_marginal_distance():
    x = _features(0.3)
    complete = _distances(x)
    reference = feature_reference(x[np.arange(1000) * _N // 1000])
    # Two patterns of missing channels, an outlier in each, and a spike without any feature.
    y = x.copy()
    y[:50, :4] = np.nan
    y[50:100, 7:] = np.nan
    y[10, 5] += 30
    y[60, 5] += 30
    y[100] = np.nan
    distance = feature_distances(y, reference)
    covariance = np.linalg.inv(reference.precision)
    flat = y.reshape((_N, -1)) - reference.center
    for i in range(100):
        has = np.isfinite(flat[i])
        inverse = np.linalg.inv(covariance[np.ix_(has, has)])
        expected = np.sqrt(flat[i, has] @ inverse @ flat[i, has] * len(has) / has.sum())
        expected = (expected - reference.distance_median) / reference.distance_sd
        np.testing.assert_allclose(distance[i], expected, rtol=1e-6)
    assert np.flatnonzero(distance > 20).tolist() == [10, 60]
    assert distance[100] == 0
    # The spikes with all the features keep their distance.
    np.testing.assert_array_equal(distance[101:], complete[101:])
