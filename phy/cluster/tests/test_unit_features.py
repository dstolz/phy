"""Tests of the unit classifier features."""

import numpy as np
from pytest import approx, raises

from .._unit_features import (
    CANONICAL_TIMES_MS,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    N_CANONICAL_SAMPLES,
    N_FEATURES,
    canonical_waveform,
    compute_unit_features,
    feature_mask,
)

SAMPLE_RATE = 30000.0


def _spike(n_samples=82, trough_sample=41.0, trough_to_peak_ms=0.5, peak_ratio=0.4, width_ms=0.1):
    """A trough of depth 1 followed by a smaller peak."""
    t = (np.arange(n_samples) - trough_sample) / SAMPLE_RATE * 1000.0
    trough = -np.exp(-0.5 * (t / width_ms) ** 2)
    peak = peak_ratio * np.exp(-0.5 * ((t - trough_to_peak_ms) / (2 * width_ms)) ** 2)
    return trough + peak


def _template(n_channels=8, pitch=20.0, decay=40.0, peak_channel=3, **kwargs):
    """A spike whose amplitude decays exponentially with the distance to the peak channel."""
    positions = np.c_[np.zeros(n_channels), np.arange(n_channels) * pitch]
    distances = np.abs(positions[:, 1] - positions[peak_channel, 1])
    template = _spike(**kwargs)[:, np.newaxis] * np.exp(-distances / decay)[np.newaxis, :]
    return template, positions


def _values(features):
    return dict(zip(FEATURE_NAMES, features.values))


def test_feature_schema():
    assert len(FEATURE_NAMES) == N_FEATURES == len(set(FEATURE_NAMES))
    assert sum(feature_mask(FEATURE_GROUPS)) == N_FEATURES
    mask = feature_mask(['shape', 'raw'])
    selected = [name for name, keep in zip(FEATURE_NAMES, mask) if keep]
    assert selected == list(FEATURE_GROUPS['shape'] + FEATURE_GROUPS['raw'])
    with raises(ValueError):
        feature_mask(['unknown'])


def test_canonical_waveform_alignment_and_scale():
    waveform, polarity, amplitude = canonical_waveform(3.0 * _spike(), SAMPLE_RATE)
    assert waveform.shape == (N_CANONICAL_SAMPLES,)
    assert polarity == -1
    # The peak component is 0.4 * exp(-0.5 * 2.5 ** 2) at the trough.
    assert amplitude == approx(3.0 * (1 - 0.4 * np.exp(-3.125)), rel=1e-3)
    trough = int(np.argmin(waveform))
    assert CANONICAL_TIMES_MS[trough] == approx(0)
    assert waveform[trough] == approx(-1)


def test_canonical_waveform_is_independent_of_sampling():
    # The same spike, with its trough between two samples, at another rate and window.
    reference, _, _ = canonical_waveform(_spike(), SAMPLE_RATE)
    shifted, _, _ = canonical_waveform(_spike(trough_sample=40.4), SAMPLE_RATE)
    assert np.max(np.abs(reference - shifted)) < 0.02

    t = (np.arange(61) - 20) / 25000.0 * 1000.0
    other = -np.exp(-0.5 * (t / 0.1) ** 2) + 0.4 * np.exp(-0.5 * ((t - 0.5) / 0.2) ** 2)
    resampled, _, _ = canonical_waveform(other, 25000.0)
    # The 25 kHz window starts 0.8 ms before the trough and ends 1.6 ms after: it covers
    # the canonical time base.
    assert np.max(np.abs(reference - resampled)) < 0.02


def test_canonical_waveform_positive_spike():
    waveform, polarity, _ = canonical_waveform(-_spike(), SAMPLE_RATE)
    reference, _, _ = canonical_waveform(_spike(), SAMPLE_RATE)
    assert polarity == 1
    assert np.allclose(waveform, reference)


def test_canonical_waveform_degenerate():
    assert canonical_waveform(np.zeros(82), SAMPLE_RATE)[0] is None
    assert canonical_waveform(np.ones(3), SAMPLE_RATE)[0] is None
    assert canonical_waveform(np.full(82, np.nan), SAMPLE_RATE)[0] is None


def test_shape_features_known_values():
    template, positions = _template(trough_to_peak_ms=0.5, peak_ratio=0.4, width_ms=0.1)
    v = _values(compute_unit_features(template, positions, SAMPLE_RATE))
    assert v['polarity'] == -1
    # The trough's tail shifts the peak of the sum slightly later than the peak component.
    assert v['trough_to_peak_ms'] == approx(0.5, abs=0.05)
    assert v['peak_trough_ratio'] == approx(0.4, abs=0.02)
    # Full width at half maximum of a Gaussian: 2.355 sigma.
    assert v['half_width_ms'] == approx(0.2355, abs=0.02)
    assert abs(v['trough_asymmetry']) < 0.1
    assert v['n_extrema'] == 2
    assert v['baseline_rms'] < 1e-3
    assert v['pre_peak_ratio'] < 1e-3
    assert v['central_energy'] > 0.9
    assert v['repolarization_slope'] > 0
    assert v['recovery_slope'] < 0

    wide = _values(compute_unit_features(*_template(trough_to_peak_ms=0.8), SAMPLE_RATE))
    assert wide['trough_to_peak_ms'] == approx(0.8, abs=0.05)


def test_footprint_features_known_values():
    template, positions = _template(n_channels=8, pitch=20.0, decay=40.0, peak_channel=3)
    v = _values(compute_unit_features(template, positions, SAMPLE_RATE))
    assert v['n_channels'] == 8
    # exp(-d / 40) >= 0.5 for d <= 27.7 um: the peak channel and its two neighbors.
    assert v['n_channels_half'] == 3
    # exp(-d / 40) >= 0.2 for d <= 64.4 um: three channels on each side, where they exist.
    assert v['n_channels_fifth'] == 7
    assert v['fraction_channels_fifth'] == approx(7 / 8)
    assert v['second_channel_ratio'] == approx(np.exp(-0.5))
    assert v['spatial_decay'] == approx(1 / 40.0)
    assert v['neighbor_shape_corr'] == approx(1)
    assert v['trough_lag_spread_ms'] == approx(0)

    # The same waveform on every channel, like a common-mode artifact.
    flat = np.repeat(_spike()[:, np.newaxis], 8, axis=1)
    v = _values(compute_unit_features(flat, positions, SAMPLE_RATE))
    assert v['n_channels_half'] == 8
    assert v['fraction_channels_fifth'] == 1
    assert v['spatial_decay'] == approx(0, abs=1e-9)

    # A single channel has no footprint.
    v = _values(compute_unit_features(template[:, [3]], positions[[3]], SAMPLE_RATE))
    assert v['n_channels'] == 1
    assert np.isnan(v['second_channel_ratio'])
    assert np.isnan(v['spatial_decay'])
    assert np.isnan(v['neighbor_shape_corr'])
    assert v['trough_to_peak_ms'] == approx(0.5, abs=0.05)


def test_raw_features():
    rng = np.random.default_rng(0)
    template, positions = _template()
    noise_sd = 0.05
    raw = 100.0 * template[np.newaxis] + rng.normal(0, 100.0 * noise_sd, (200,) + template.shape)

    without = _values(compute_unit_features(template, positions, SAMPLE_RATE))
    assert without['raw_n_spikes'] == 0
    assert all(np.isnan(without[name]) for name in FEATURE_GROUPS['raw'][1:])

    v = _values(compute_unit_features(template, positions, SAMPLE_RATE, raw_waveforms=raw))
    assert v['raw_n_spikes'] == 200
    assert v['raw_amplitude'] == approx(100.0 * np.ptp(template[:, 3]), rel=0.05)
    assert v['raw_snr'] == approx(1 / noise_sd, rel=0.15)
    assert v['raw_amplitude_cv'] == approx(noise_sd, rel=0.25)
    assert v['raw_sd_ratio'] == approx(1, abs=0.15)
    assert v['raw_template_corr'] > 0.99
    assert v['raw_trough_to_peak_ms'] == approx(v['trough_to_peak_ms'], abs=0.05)
    assert v['raw_footprint_corr'] > 0.99
    # The raw data do not change the template features.
    for group in ('shape', 'footprint', 'scalar', 'isolation'):
        for name in FEATURE_GROUPS[group]:
            assert v[name] == approx(without[name], nan_ok=True)

    # Raw waveforms of the opposite sign disagree with the template.
    v = _values(compute_unit_features(template, positions, SAMPLE_RATE, raw_waveforms=-raw))
    assert v['raw_template_corr'] < -0.99

    # Spikes with missing samples are dropped; unusable raw data leave the group empty.
    raw_nan = raw.copy()
    raw_nan[:150] = np.nan
    v = _values(compute_unit_features(template, positions, SAMPLE_RATE, raw_waveforms=raw_nan))
    assert v['raw_n_spikes'] == 50
    bad = raw[:, :, :3]
    v = _values(compute_unit_features(template, positions, SAMPLE_RATE, raw_waveforms=bad))
    assert v['raw_n_spikes'] == 0
    assert np.isnan(v['raw_snr'])


def test_scalar_and_isolation_features():
    template, positions = _template()
    duration = 100.0
    # 1000 spikes, 100 ms apart, in the first half of the recording, and 10 spikes 1 ms after
    # another spike.
    regular = np.arange(500) * 0.1
    spike_times = np.sort(np.r_[regular, regular[:10] + 0.001])
    amplitudes = np.r_[np.full(255, 9.0), np.full(255, 11.0)]
    v = _values(
        compute_unit_features(
            template,
            positions,
            SAMPLE_RATE,
            spike_times=spike_times,
            duration=duration,
            spike_amplitudes=amplitudes,
            n_templates=2,
        )
    )
    assert v['template_amplitude'] == approx(np.ptp(template[:, 3]))
    assert v['log10_n_spikes'] == approx(np.log10(510))
    assert v['firing_rate'] == approx(5.1)
    assert v['n_templates'] == 2
    assert v['amplitude_cv'] == approx(0.1)
    assert v['amplitude_skew'] == approx(0, abs=1e-9)
    assert v['presence_ratio'] == approx(0.5)
    assert v['isi_violation_fraction'] == approx(10 / 509)
    # 10 violations in 2 * 510 * 1.5 ms, relative to 5.1 spikes per second.
    assert v['isi_contamination'] == approx((10 / (2 * 510 * 0.0015)) / 5.1)

    v = _values(compute_unit_features(template, positions, SAMPLE_RATE))
    for name in FEATURE_GROUPS['isolation'] + FEATURE_GROUPS['scalar'][1:]:
        assert np.isnan(v[name])


def test_degenerate_template():
    positions = np.zeros((4, 2))
    for template in (np.zeros((82, 4)), np.full((82, 4), np.nan), np.zeros((82, 0))):
        features = compute_unit_features(template, positions[: template.shape[1]], SAMPLE_RATE)
        assert features.values.shape == (N_FEATURES,)
        assert features.waveform.shape == (N_CANONICAL_SAMPLES,)
        assert np.all(features.waveform == 0)
        for group in ('shape', 'footprint', 'raw'):
            assert all(np.isnan(_values(features)[name]) for name in FEATURE_GROUPS[group])


def test_features_are_deterministic():
    rng = np.random.default_rng(1)
    template, positions = _template()
    raw = template[np.newaxis] + rng.normal(0, 0.1, (50,) + template.shape)
    a = compute_unit_features(template, positions, SAMPLE_RATE, raw_waveforms=raw)
    b = compute_unit_features(template.copy(), positions, SAMPLE_RATE, raw_waveforms=raw.copy())
    assert np.array_equal(a.values, b.values, equal_nan=True)
    assert np.array_equal(a.waveform, b.waveform)
