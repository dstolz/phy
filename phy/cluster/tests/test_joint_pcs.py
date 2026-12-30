"""Test the joint principal components of several channels."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest

from .._joint_pcs import fit_joint_pcs

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _features(n_spikes=500, n_channels=4, n_pcs=3, seed=0):
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.5, 3, size=(n_channels, n_pcs))
    return 5 + scale * rng.normal(size=(n_spikes, n_channels, n_pcs))


def test_joint_pcs_match_svd():
    x = _features()
    joint = fit_joint_pcs([x[:200], x[200:]])
    flat = x.reshape((len(x), -1))
    _, s, vt = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)
    np.testing.assert_allclose(np.abs(joint.components @ vt[:4].T), np.eye(4), atol=1e-8)
    np.testing.assert_allclose(joint.variance_ratio, (s**2 / (s**2).sum())[:4])
    scores = joint.transform(x)
    np.testing.assert_allclose(scores.mean(axis=0), 0, atol=1e-8)
    np.testing.assert_allclose(np.abs(scores), np.abs((flat - flat.mean(axis=0)) @ vt[:4].T))


def test_joint_pcs_equal_those_of_the_concatenated_waveforms():
    """With components that hold all of the waveforms of single channels, the joint components are
    those of the waveforms put end to end."""
    rng = np.random.default_rng(1)
    n_spikes, n_channels, n_samples, n_pcs = 300, 3, 20, 3
    basis = np.linalg.qr(rng.normal(size=(n_samples, n_pcs)))[0].T
    features = _features(n_spikes, n_channels, n_pcs, seed=1)
    waveforms = (features @ basis).reshape((n_spikes, n_channels * n_samples))
    waveforms -= waveforms.mean(axis=0)
    _, _, vt = np.linalg.svd(waveforms, full_matrices=False)
    expected = waveforms @ vt[:4].T
    scores = fit_joint_pcs([features]).transform(features)
    np.testing.assert_allclose(np.abs(scores), np.abs(expected), atol=1e-8)


def test_joint_pcs_separate_units_that_overlap_on_every_channel():
    rng = np.random.default_rng(2)
    unit = np.repeat([-1, 1], 500)
    x = rng.normal(size=(1000, 8, 3)) + unit[:, np.newaxis, np.newaxis]
    single = np.mean((x[:, 0, 0] > 0) == (unit > 0))
    joint = np.mean((fit_joint_pcs([x]).transform(x)[:, 0] > 0) == (unit > 0))
    assert single < 0.9
    assert max(joint, 1 - joint) > 0.999


def test_joint_pcs_sign_does_not_depend_on_the_order_of_the_spikes():
    x = _features()
    a, b = fit_joint_pcs([x]), fit_joint_pcs([x[::-1]])
    np.testing.assert_allclose(a.components, b.components, atol=1e-8)


def test_joint_pcs_missing_features():
    a, b = _features(100, seed=3), _features(100, seed=4)
    # Channel 1 is not among those of the second group, and channel 2 lacks for 30% of its spikes.
    b[:, 1] = np.nan
    b[:30, 2] = np.nan
    b[95:, 0] = np.nan
    joint = fit_joint_pcs([a, b])
    assert joint.channels.tolist() == [0, 3]
    scores = joint.transform(b[:, joint.channels])
    np.testing.assert_array_equal(np.isnan(scores).all(axis=1), np.arange(100) >= 95)
    np.testing.assert_array_equal(np.isnan(scores).any(axis=1), np.arange(100) >= 95)

    # Rather a channel that most spikes have than none.
    b[:, [0, 3]] = np.nan
    assert fit_joint_pcs([a, b]).channels.tolist() == [2]

    b[:] = np.nan
    assert fit_joint_pcs([a, b]) is None


@pytest.mark.parametrize('max_channels', [1, 2, 10])
def test_joint_pcs_max_channels(max_channels):
    joint = fit_joint_pcs([_features()], max_channels=max_channels)
    # The first channels are the best ones.
    assert joint.channels.tolist() == list(range(min(max_channels, 4)))


def test_joint_pcs_few_dimensions():
    # Two features only.
    x = _features(n_channels=1, n_pcs=2)
    joint = fit_joint_pcs([x])
    assert np.isfinite(joint.variance_ratio).tolist() == [True, True, False, False]
    assert np.isfinite(joint.transform(x)).all(axis=0).tolist() == [True, True, False, False]
    assert np.nansum(joint.variance_ratio) == pytest.approx(1)

    # One spike has no variance, two spikes have one component.
    assert fit_joint_pcs([x[:1]]) is None
    assert fit_joint_pcs([x[:0]]) is None
    assert np.isfinite(fit_joint_pcs([x[:2]]).variance_ratio).sum() == 1
