"""Regression tests of unit matching: probe shifts between sites, the assignment, and the
autocorrelogram shape."""

import numpy as np
from pytest import approx, mark

from .. import _unit_match as um
from .test_unit_match import _check, _neurons, _probe, _session


def _neuropixels(n_channels=96):
    """Neuropixels 1.0: four staggered columns, 20 µm between rows."""
    x = np.tile([43.0, 11.0, 59.0, 27.0], n_channels // 4)
    return np.c_[x, 20.0 * (np.arange(n_channels) // 2)]


def _shifted_sessions(positions, drift, n=20):
    neurons = _neurons(n, y_min=80.0, y_max=positions[:, 1].max() - 100)
    for neuron in neurons:
        neuron['center'][0] += 20 * (positions[:, 0].max() > 30)
    a = _session(neurons, np.arange(n), positions, 'A', noise=1.0, seed=1)
    b = _session(neurons, 100 + np.arange(n), positions, 'B', drift=drift, noise=1.0, seed=2)
    return a, b, {k: 100 + k for k in range(n)}


# ------------------------------------------------------------------------------
# Probe shift between sites
# ------------------------------------------------------------------------------


@mark.parametrize('layout, shift', [(_neuropixels, (0, 20)), (_probe, (3, 10)), (_probe, (5, 30))])
def test_match_channels_when_the_shift_falls_between_sites(layout, shift):
    positions = layout()
    a_to_b = um.match_channels(positions, positions, shift=shift)
    matched = a_to_b >= 0
    # Only the channels shifted out of the probe can stay without a match.
    assert matched.sum() >= len(positions) - 4
    assert len(np.unique(a_to_b[matched])) == matched.sum()
    distance = np.linalg.norm(positions[a_to_b[matched]] - positions[matched] - shift, axis=1)
    assert distance.max() <= np.linalg.norm(shift) + 1e-6
    # The channels of another probe are not matched, whatever the shift.
    assert (um.match_channels(positions, positions + 1000, shift=shift) == -1).all()


def test_match_channels_without_shift_needs_the_same_positions():
    positions = _probe()
    assert (um.match_channels(positions, positions + (8, 12)) == -1).all()


def test_match_channels_shifted_by_whole_rows_is_exact():
    """A channel missing from the second session gets no other channel instead, also when the
    channel next to it has no counterpart either."""
    positions = _probe()
    missing_a, missing_b = 21, 22
    keep_a = np.setdiff1d(np.arange(60), [missing_a])
    keep_b = np.setdiff1d(np.arange(60), [missing_b])
    a_to_b = um.match_channels(positions[keep_a], positions[keep_b], shift=(0, 20))
    for i, j in enumerate(a_to_b):
        expected = positions[keep_a[i]] + (0, 20)
        if j >= 0:
            assert tuple(positions[keep_b[j]]) == tuple(expected)
        else:
            assert keep_a[i] + 2 == missing_b or keep_a[i] >= 58


@mark.parametrize(
    'layout, drift',
    [(_neuropixels, (0.0, y)) for y in (0.0, 12.0, 16.0, 20.0, 24.0, 30.0, 40.0)]
    + [(_probe, (3.0, 10.0)), (_probe, (5.0, 30.0)), (_probe, (0.0, 20.0))],
)
def test_match_sessions_at_any_shift(layout, drift):
    """The true pairs are found for shifts on the sites and between them."""
    a, b, truth = _shifted_sessions(layout(), drift)
    result = um.match_sessions(a, b)
    assert result.shift_n_pairs >= 5
    _check(result, truth, n_missed=2)


# ------------------------------------------------------------------------------
# Assignment
# ------------------------------------------------------------------------------


def test_assign_keeps_a_perfect_pair():
    """Two pairs just above the threshold do not take the place of a near-perfect one."""
    score = np.array([[1.0, 0.822], [0.822, 0.506]])
    candidates = np.ones((2, 2), dtype=bool)
    assert um.assign(score, candidates, 0.8) == [(0, 0)]
    # When the remaining pair is a match too, both are kept.
    score[1, 1] = 0.85
    assert um.assign(score, candidates, 0.8) == [(0, 0), (1, 1)]


def test_assign_two_perfect_pairs():
    """Each of two near-perfect pairs is kept, and the units left are matched together."""
    score = np.array(
        [
            [1.0, 0.82, 0.0, 0.0],
            [0.82, 0.3, 0.82, 0.0],
            [0.0, 0.82, 1.0, 0.0],
            [0.0, 0.0, 0.81, 0.9],
        ]
    )
    assert um.assign(score, score > 0, 0.8) == [(0, 0), (2, 2), (3, 3)]


def test_assign_keeps_a_complete_assignment():
    """A chain of slightly better pairs does not take the place of a complete assignment."""
    n = 5
    score = np.eye(n) * 0.9 + np.eye(n, k=1) * 0.93
    score[0, 0] = score[-1, -1] = 0.82
    assert um.assign(score, score > 0, 0.8) == [(k, k) for k in range(n)]


def test_assign_keeps_two_pairs_against_a_middling_one():
    """Only a near-perfect pair is matched first: otherwise the best total decides."""
    score = np.array([[0.89, 0.82], [0.81, 0.5]])
    assert um.assign(score, score > 0, 0.8) == [(0, 1), (1, 0)]
    score = np.array([[0.95, 0.9], [0.9, 0.5]])
    assert um.assign(score, score > 0, 0.8) == [(0, 1), (1, 0)]


def test_assign_at_the_threshold():
    """A pair exactly at the threshold is a match; a score of 0 never is."""
    score = np.array([[0.8, 0.0], [0.0, 0.0]])
    candidates = np.ones((2, 2), dtype=bool)
    assert um.assign(score, candidates, 0.8) == [(0, 0)]
    assert um.assign(score, candidates, 0.0) == [(0, 0)]


def test_match_sessions_keeps_the_neuron_present_in_both():
    """One neuron is in both sessions, and each session has a look-alike of its own on
    another side of it."""
    positions = _probe()

    def neuron(y):
        return {
            'center': np.array([10.0, y]),
            'amplitude': 100.0,
            'width': 3.0,
            'asymmetry': 0.3,
            'rate': 10.0,
            'refractory': 0.005,
        }

    a = _session([neuron(300), neuron(312)], [1, 2], positions, 'A', seed=1)
    b = _session([neuron(300), neuron(288)], [1, 3], positions, 'B', seed=2)
    result = um.match_sessions(a, b, um.MatchParams(threshold=0.8))
    # The two wrong pairs could be accepted together.
    assert result.score[0, 0] > 0.95
    assert min(result.score[0, 1], result.score[1, 0]) > 0.8 > result.score[1, 1]
    assert [(m['unit_a'], m['unit_b']) for m in result.matches] == [(1, 1)]


# ------------------------------------------------------------------------------
# Autocorrelogram shape
# ------------------------------------------------------------------------------


def test_acg_shape_counts_the_last_bin_whole():
    rng = np.random.default_rng(0)
    shapes = []
    for _ in range(6):
        times = np.sort(rng.uniform(0, 1800, 20 * 1800))
        shape = um.acg_shape(times)
        assert shape.shape == (um.ACG_N_BINS,)
        # A Poisson train has a flat autocorrelogram, up to 100 ms.
        assert shape[-1] == approx(1, abs=0.12)
        shapes.append(shape)
    # Unrelated trains do not look alike.
    similarity = um._acg_matrix(np.array(shapes[:3]), np.array(shapes[3:]))
    assert similarity.mean() < 0.3
