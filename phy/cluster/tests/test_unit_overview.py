"""Test the computations of the Unit Map View and the cell-type scatter."""

import sys

import numpy as np
from pytest import approx, raises

from .._unit_features import CANONICAL_STEP_MS
from .._unit_overview import (
    WAVEFORM_SHAPE_METRICS,
    channel_amplitudes,
    gap_compaction,
    spread_coincident,
    template_unit_position,
    unit_position,
    waveform_shape_metrics,
)

# ------------------------------------------------------------------------------
# Unit position
# ------------------------------------------------------------------------------


def test_unit_position_is_the_amplitude_weighted_center_of_mass():
    positions = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 40.0]])
    # A single channel: the unit is at that channel.
    np.testing.assert_allclose(unit_position([0, 5, 0], positions), [20, 0])
    # Equal amplitudes on two channels: halfway.
    np.testing.assert_allclose(unit_position([3, 3, 0], positions), [10, 0])
    # Weights 1, 1, 2.
    np.testing.assert_allclose(unit_position([1, 1, 2], positions), [5, 20])
    # The scale of the amplitudes does not matter.
    np.testing.assert_allclose(unit_position([10, 10, 20], positions), [5, 20])


def test_unit_position_ignores_small_and_invalid_channels():
    positions = np.array([[0.0, 0.0], [20.0, 0.0], [1000.0, 1000.0], [0.0, 40.0]])
    amplitudes = np.array([10.0, 10.0, 0.5, np.nan])
    # The far channel at the noise level pulls the plain center of mass.
    assert unit_position(amplitudes, positions)[0] > 30
    np.testing.assert_allclose(unit_position(amplitudes, positions, min_fraction=0.1), [10, 0])
    # Negative amplitudes count as 0.
    np.testing.assert_allclose(unit_position([-4, 2, 0, 0], positions), [20, 0])
    # A channel without a position is left out.
    positions[0] = np.nan
    np.testing.assert_allclose(unit_position([10, 10, 0, 0], positions), [20, 0])


def test_unit_position_is_nan_without_amplitude():
    positions = np.zeros((3, 2))
    assert np.isnan(unit_position([0, 0, 0], positions)).all()
    assert np.isnan(unit_position([np.nan, 0, -1], positions)).all()
    assert np.isnan(unit_position([], np.zeros((0, 2)))).all()
    with raises(ValueError):
        unit_position([1, 2], positions)


def test_template_unit_position_uses_peak_to_peak_amplitudes():
    t = np.linspace(0, 2 * np.pi, 40)
    wave = np.sin(t)
    # Peak-to-peak amplitudes 2, 6 and 0, whatever the sign and the offset.
    template = np.c_[wave + 3, -3 * wave, np.zeros_like(wave) + 7]
    np.testing.assert_allclose(channel_amplitudes(template), [2, 6, 0], atol=0.05)
    positions = np.array([[0.0, 0.0], [0.0, 40.0], [500.0, 500.0]])
    np.testing.assert_allclose(template_unit_position(template, positions), [0, 30], atol=1e-6)
    assert np.isnan(template_unit_position(np.zeros((0, 0)), np.zeros((0, 2)))).all()


# ------------------------------------------------------------------------------
# Layout
# ------------------------------------------------------------------------------


def _four_shank_probe():
    """Four shanks 150 um apart, each with two columns of 8 sites, and one far site above."""
    sites = []
    for shank in range(4):
        for i in range(16):
            sites.append((150.0 * shank + 20.0 * (i % 2), 25.0 * i))
        sites.append((150.0 * shank, 900.0))
    return np.array(sites)


def test_gap_compaction_shortens_the_gaps_between_shanks():
    sites = _four_shank_probe()
    source, target = gap_compaction(sites[:, 0])
    np.testing.assert_allclose(source, [0, 20, 150, 170, 300, 320, 450, 470])
    # The columns of a shank stay 20 um apart, and the 130 um gaps become 30 um.
    np.testing.assert_allclose(np.diff(target), [20, 30, 20, 30, 20, 30, 20])
    # The map is monotonic and can be inverted.
    x = np.array([0.0, 10.0, 85.0, 160.0, 470.0])
    shown = np.interp(x, source, target)
    assert np.all(np.diff(shown) > 0)
    np.testing.assert_allclose(np.interp(shown, target, source), x)

    # Along the shanks, only the gap to the far sites is shortened.
    source, target = gap_compaction(sites[:, 1])
    np.testing.assert_allclose(np.diff(target)[:-1], 25)
    assert np.diff(target)[-1] == approx(1.5 * 25)
    assert np.diff(source)[-1] == approx(900 - 375)


def test_gap_compaction_keeps_a_regular_probe():
    y = np.arange(0, 3840, 20.0)
    source, target = gap_compaction(y)
    np.testing.assert_allclose(source, target)
    for coordinates in ([], [5.0], [5.0, 5.0, 900.0], [np.nan, 1.0]):
        source, target = gap_compaction(coordinates)
        np.testing.assert_allclose(source, target)


def test_spread_coincident_is_deterministic_and_leaves_single_points():
    positions = np.array([[0.0, 0.0], [5.0, 5.0], [0.0, 0.0], [np.nan, 1.0], [0.0, 0.0]])
    spread, moved = spread_coincident(positions, radius=(1.0, 2.0))
    np.testing.assert_array_equal(moved, [True, False, True, False, True])
    np.testing.assert_allclose(spread[1], [5, 5])
    assert np.isnan(spread[3, 0])
    # On an ellipse of the given radii around the shared position, at distinct places.
    group = spread[[0, 2, 4]]
    np.testing.assert_allclose((group[:, 0] / 1.0) ** 2 + (group[:, 1] / 2.0) ** 2, 1)
    assert len(np.unique(np.round(group, 6), axis=0)) == 3
    np.testing.assert_allclose(group.mean(axis=0), [0, 0], atol=1e-12)
    # The first point of a group is straight above the shared position.
    np.testing.assert_allclose(group[0], [0, 2], atol=1e-12)
    # Same input, same output; the input is not modified.
    again, _ = spread_coincident(positions, radius=(1.0, 2.0))
    np.testing.assert_array_equal(spread, again)
    np.testing.assert_array_equal(positions[0], [0, 0])


# ------------------------------------------------------------------------------
# Waveform shape
# ------------------------------------------------------------------------------


def _spike(sample_rate, trough_ms, peak_ms, n_samples=90, trough_width_ms=0.08):
    """A trough at `trough_ms` followed by a smaller, wider peak at `peak_ms`."""
    t = np.arange(n_samples) * 1000.0 / sample_rate
    trough = -np.exp(-0.5 * ((t - trough_ms) / trough_width_ms) ** 2)
    peak = 0.3 * np.exp(-0.5 * ((t - peak_ms) / 0.15) ** 2)
    return trough + peak


def test_waveform_shape_metrics_of_known_waveforms():
    sample_rate = 30000.0
    for duration in (0.25, 0.4, 0.7):
        wave = _spike(sample_rate, 1.0, 1.0 + duration)
        # The peak channel is the second one; the other channels are smaller copies.
        template = np.c_[0.2 * wave, 50 * wave, 0.1 * wave]
        metrics = waveform_shape_metrics(template, sample_rate)
        assert set(metrics) == set(WAVEFORM_SHAPE_METRICS)
        assert metrics['trough_to_peak_ms'] == approx(duration, abs=2 * CANONICAL_STEP_MS)
        # Full width at half maximum of a Gaussian trough: 2.355 standard deviations.
        assert metrics['half_width_ms'] == approx(2.355 * 0.08, abs=0.03)
        # A positive-going spike has the same shape.
        flipped = waveform_shape_metrics(-template, sample_rate)
        assert flipped['trough_to_peak_ms'] == approx(metrics['trough_to_peak_ms'])

    narrow = waveform_shape_metrics(_spike(sample_rate, 1.0, 1.3)[:, np.newaxis], sample_rate)
    wide = waveform_shape_metrics(
        _spike(sample_rate, 1.0, 1.3, trough_width_ms=0.16)[:, np.newaxis], sample_rate
    )
    assert wide['half_width_ms'] > 1.5 * narrow['half_width_ms']


def test_waveform_shape_metrics_are_nan_without_a_usable_template():
    for template in (
        np.zeros((60, 3)),
        np.zeros((0, 0)),
        np.full((60, 2), np.nan),
        np.zeros(60),
    ):
        metrics = waveform_shape_metrics(template, 30000.0)
        assert all(np.isnan(value) for value in metrics.values())
    wave = _spike(30000.0, 1.0, 1.4)[:, np.newaxis]
    assert all(np.isnan(value) for value in waveform_shape_metrics(wave, 0).values())


def test_unit_overview_does_not_need_scikit_learn():
    """The waveform-shape metrics come with the core package, without the classifier extra."""
    import subprocess

    code = (
        'import sys; import phy.cluster._unit_overview; '
        "sys.exit(any(m == 'sklearn' or m.startswith('sklearn.') for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, '-c', code]).returncode == 0
