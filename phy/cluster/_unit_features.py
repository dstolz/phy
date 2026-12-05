"""Features describing one cluster for the unit classifier.

Pure functions of arrays: no Qt, no files, no controller. The same code runs in the GUI, on
the live clusters, and headless, on curated datasets, so that a model is trained and applied
on identical features.

A feature that cannot be computed is NaN. Raw-derived features are NaN without raw data.

"""

from collections import namedtuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

# Increment whenever a feature is added, removed, reordered, or computed differently. A model
# trained with another version is never applied, and stored features are recomputed.
FEATURE_SCHEMA_VERSION = 1

# Time base of the canonical waveform, in milliseconds relative to the trough.
CANONICAL_STEP_MS = 0.025
CANONICAL_BEFORE_MS = 0.75
CANONICAL_AFTER_MS = 1.5
_N_BEFORE = int(round(CANONICAL_BEFORE_MS / CANONICAL_STEP_MS))
_N_AFTER = int(round(CANONICAL_AFTER_MS / CANONICAL_STEP_MS))
CANONICAL_TIMES_MS = np.arange(-_N_BEFORE, _N_AFTER + 1) * CANONICAL_STEP_MS
N_CANONICAL_SAMPLES = len(CANONICAL_TIMES_MS)

# Inter-spike intervals below this duration count as refractory period violations.
ISI_THRESHOLD_MS = 1.5
# Number of time bins of the recording used for the presence ratio.
N_PRESENCE_BINS = 50

# Feature groups, in the order of the feature vector.
FEATURE_GROUPS = {
    'shape': (
        'polarity',
        'trough_to_peak_ms',
        'half_width_ms',
        'peak_trough_ratio',
        'pre_peak_ratio',
        'repolarization_slope',
        'recovery_slope',
        'trough_asymmetry',
        'n_extrema',
        'baseline_rms',
        'tail_rms',
        'central_energy',
    ),
    'footprint': (
        'n_channels',
        'n_channels_half',
        'n_channels_fifth',
        'fraction_channels_fifth',
        'second_channel_ratio',
        'spatial_spread',
        'spatial_decay',
        'neighbor_shape_corr',
        'trough_lag_spread_ms',
    ),
    'raw': (
        'raw_n_spikes',
        'raw_amplitude',
        'raw_snr',
        'raw_amplitude_cv',
        'raw_sd_ratio',
        'raw_template_corr',
        'raw_trough_to_peak_ms',
        'raw_half_width_ms',
        'raw_footprint_corr',
    ),
    'scalar': (
        'template_amplitude',
        'log10_n_spikes',
        'firing_rate',
        'n_templates',
        'amplitude_cv',
        'amplitude_skew',
        'presence_ratio',
    ),
    'isolation': (
        'isi_violation_fraction',
        'isi_contamination',
    ),
}

FEATURE_NAMES = tuple(name for names in FEATURE_GROUPS.values() for name in names)
N_FEATURES = len(FEATURE_NAMES)

UnitFeatures = namedtuple('UnitFeatures', ('values', 'waveform'))


def feature_mask(groups):
    """Return a boolean mask over the feature vector selecting some feature groups."""
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f'Unknown feature groups: {sorted(unknown)}.')
    selected = {name for group in groups for name in FEATURE_GROUPS[group]}
    return np.array([name in selected for name in FEATURE_NAMES], dtype=bool)


# ------------------------------------------------------------------------------
# Canonical waveform
# ------------------------------------------------------------------------------


def canonical_waveform(waveform, sample_rate):
    """Resample a single-channel waveform on the canonical time base.

    The waveform is flipped if needed so that its largest deflection is a trough, aligned on
    this trough, and divided by the trough's depth: the result is -1 at 0 ms. Samples outside
    the input's time range hold the input's first or last value.

    Returns
    -------
    waveform : array, shape `(N_CANONICAL_SAMPLES,)`, or None
        None if the input has fewer than 4 samples, is not finite, or is flat.
    polarity : float
        1 if the largest deflection of the input is positive, else -1.
    amplitude : float
        Absolute value of the largest deflection, in the units of the input.

    """
    waveform = np.asarray(waveform, dtype=np.float64)
    if waveform.ndim != 1 or len(waveform) < 4 or not np.all(np.isfinite(waveform)):
        return None, np.nan, np.nan
    extremum = int(np.argmax(np.abs(waveform)))
    if waveform[extremum] == 0:
        return None, np.nan, np.nan
    polarity = 1.0 if waveform[extremum] > 0 else -1.0
    oriented = -polarity * waveform

    # Find the trough with sub-sample precision on the spline through the samples.
    times_ms = np.arange(len(oriented)) * (1000.0 / sample_rate)
    spline = CubicSpline(times_ms, oriented)
    low = times_ms[max(extremum - 1, 0)]
    high = times_ms[min(extremum + 1, len(oriented) - 1)]
    fine = np.linspace(low, high, 81)
    trough_time = fine[int(np.argmin(spline(fine)))]
    amplitude = -float(spline(trough_time))
    if not amplitude > 0:  # pragma: no cover
        return None, np.nan, np.nan

    query = np.clip(trough_time + CANONICAL_TIMES_MS, times_ms[0], times_ms[-1])
    return spline(query) / amplitude, polarity, amplitude


def _crossing(values, start, step, level):
    """Return the fractional number of samples from `start`, moving by `step`, to the first
    crossing of `level` from below, or the distance to the edge if there is none."""
    i = start
    n = len(values)
    while 0 <= i + step < n:
        j = i + step
        if values[j] >= level:
            span = values[j] - values[i]
            fraction = (level - values[i]) / span if span > 0 else 0.0
            return abs(i - start) + fraction
        i = j
    return float(abs(i - start))


def _shape_features(canonical):
    """Shape of a canonical waveform: `(trough_to_peak_ms, half_width_ms, peak_trough_ratio,
    pre_peak_ratio, repolarization_slope, recovery_slope, trough_asymmetry, n_extrema,
    baseline_rms, tail_rms, central_energy)`."""
    step = CANONICAL_STEP_MS
    trough = _N_BEFORE
    after = canonical[trough:]
    peak = int(np.argmax(after))
    trough_to_peak = peak * step
    peak_value = float(after[peak])

    left = _crossing(canonical, trough, -1, -0.5) * step
    right = _crossing(canonical, trough, 1, -0.5) * step
    half_width = left + right
    asymmetry = (right - left) / half_width if half_width > 0 else np.nan

    pre_peak = float(np.max(canonical[:trough]))
    repolarization = float(np.max(np.diff(after[: peak + 1])) / step) if peak >= 1 else np.nan

    stop = min(trough + peak + int(round(0.5 / step)), len(canonical) - 1)
    segment = canonical[trough + peak : stop + 1]
    if len(segment) >= 3:
        recovery = float(np.polyfit(np.arange(len(segment)) * step, segment, 1)[0])
    else:
        recovery = np.nan

    n_extrema = sum(len(find_peaks(sign * canonical, prominence=0.1)[0]) for sign in (1, -1))

    baseline = canonical[CANONICAL_TIMES_MS <= -0.5]
    tail = canonical[CANONICAL_TIMES_MS >= 1.25]
    central = (CANONICAL_TIMES_MS >= -0.25) & (CANONICAL_TIMES_MS <= 0.75)
    energy = float(np.sum(canonical**2))
    return (
        trough_to_peak,
        half_width,
        peak_value,
        pre_peak,
        repolarization,
        recovery,
        asymmetry,
        float(n_extrema),
        float(np.sqrt(np.mean(baseline**2))),
        float(np.sqrt(np.mean(tail**2))),
        float(np.sum(canonical[central] ** 2) / energy) if energy > 0 else np.nan,
    )


# ------------------------------------------------------------------------------
# Feature groups
# ------------------------------------------------------------------------------


def _correlation(x, y):
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    y = np.asarray(y, dtype=np.float64) - np.mean(y)
    norm = np.sqrt(np.sum(x**2) * np.sum(y**2))
    return float(np.sum(x * y) / norm) if norm > 0 else np.nan


def _footprint_features(template, channel_positions, peak, polarity, sample_rate):
    amplitudes = template.max(axis=0) - template.min(axis=0)
    n_channels = len(amplitudes)
    relative = amplitudes / amplitudes[peak]
    positions = np.asarray(channel_positions, dtype=np.float64)
    distances = np.sqrt(np.sum((positions - positions[peak]) ** 2, axis=1))

    others = np.delete(relative, peak)
    second = float(np.max(others)) if len(others) else np.nan
    spread = float(np.sqrt(np.sum(relative * distances**2) / np.sum(relative)))

    # Exponential decay of the amplitude with the distance to the peak channel.
    decay = np.nan
    fitted = (distances > 0) & (relative > 0.02)
    if np.sum(fitted) >= 3 and np.ptp(distances[fitted]) > 0:
        decay = -float(np.polyfit(distances[fitted], np.log(relative[fitted]), 1)[0])

    # Channels where the unit is clearly visible, other than the peak channel.
    visible = np.flatnonzero(relative >= 0.2)
    visible = visible[visible != peak]
    shape_corr = lag_spread = np.nan
    if len(visible):
        shape_corr = float(
            np.nanmean([_correlation(template[:, peak], template[:, c]) for c in visible])
        )
        oriented = -polarity * template
        lags = (np.argmin(oriented[:, visible], axis=0) - np.argmin(oriented[:, peak])) * (
            1000.0 / sample_rate
        )
        lag_spread = float(np.sqrt(np.mean(lags**2)))
    return (
        float(n_channels),
        float(np.sum(relative >= 0.5)),
        float(np.sum(relative >= 0.2)),
        float(np.sum(relative >= 0.2) / n_channels),
        second,
        spread,
        decay,
        shape_corr,
        lag_spread,
    )


def _raw_features(raw_waveforms, template, peak, canonical, polarity, sample_rate):
    """Features of the raw waveforms of sampled spikes, shape `(n_spikes, n_samples,
    n_channels)`, on the channels of the template."""
    nan = (np.nan,) * (len(FEATURE_GROUPS['raw']) - 1)
    if raw_waveforms is None:
        return (0.0,) + nan
    raw = np.asarray(raw_waveforms, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[2] != template.shape[1] or raw.shape[1] < 8:
        return (0.0,) + nan
    raw = raw[np.all(np.isfinite(raw), axis=(1, 2))]
    n_spikes = len(raw)
    if n_spikes < 2:
        return (float(n_spikes),) + nan

    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    extremum = int(np.argmax(np.abs(mean[:, peak])))
    trough_value = abs(mean[extremum, peak])
    amplitude = float(np.ptp(mean[:, peak]))

    # The first samples of the extraction window precede the spike.
    n_baseline = max(3, raw.shape[1] // 6)
    baseline = raw[:, :n_baseline, peak]
    noise = 1.4826 * float(np.median(np.abs(baseline - np.median(baseline))))
    snr = trough_value / noise if noise > 0 else np.nan
    amplitude_cv = float(np.std(raw[:, extremum, peak]) / trough_value) if trough_value else np.nan
    baseline_sd = float(np.mean(std[:n_baseline, peak]))
    window = slice(max(extremum - 2, 0), extremum + 3)
    sd_ratio = float(np.mean(std[window, peak]) / baseline_sd) if baseline_sd > 0 else np.nan

    raw_canonical, raw_polarity, _ = canonical_waveform(mean[:, peak], sample_rate)
    template_corr = trough_to_peak = half_width = np.nan
    if raw_canonical is not None:
        template_corr = _correlation(polarity * canonical, raw_polarity * raw_canonical)
        trough_to_peak, half_width = _shape_features(raw_canonical)[:2]

    footprint_corr = np.nan
    if template.shape[1] >= 3:
        footprint_corr = _correlation(np.ptp(mean, axis=0), np.ptp(template, axis=0))
    return (
        float(n_spikes),
        amplitude,
        snr,
        amplitude_cv,
        sd_ratio,
        template_corr,
        trough_to_peak,
        half_width,
        footprint_corr,
    )


def _scalar_features(amplitude, spike_times, duration, spike_amplitudes, n_templates):
    n_spikes = len(spike_times) if spike_times is not None else 0
    has_duration = duration is not None and duration > 0
    amplitude_cv = amplitude_skew = np.nan
    if spike_amplitudes is not None and len(spike_amplitudes) >= 3:
        a = np.asarray(spike_amplitudes, dtype=np.float64)
        mean, std = np.mean(a), np.std(a)
        if mean != 0:
            amplitude_cv = float(std / abs(mean))
        if std > 0:
            amplitude_skew = float(np.mean(((a - mean) / std) ** 3))
    presence = np.nan
    if n_spikes and has_duration:
        counts, _ = np.histogram(spike_times, bins=N_PRESENCE_BINS, range=(0, duration))
        presence = float(np.mean(counts > 0))
    return (
        float(amplitude),
        float(np.log10(n_spikes)) if n_spikes else np.nan,
        float(n_spikes / duration) if has_duration else np.nan,
        float(n_templates) if n_templates is not None else np.nan,
        amplitude_cv,
        amplitude_skew,
        presence,
    )


def _isolation_features(spike_times, duration):
    """Fraction of inter-spike intervals shorter than the refractory period, and the estimated
    contamination rate relative to the firing rate (Hill et al., 2011)."""
    if spike_times is None or len(spike_times) < 2 or not duration or duration <= 0:
        return np.nan, np.nan
    threshold = ISI_THRESHOLD_MS * 1e-3
    intervals = np.diff(np.sort(np.asarray(spike_times, dtype=np.float64)))
    n_violations = int(np.sum(intervals < threshold))
    n_spikes = len(spike_times)
    violation_time = 2 * n_spikes * threshold
    contamination = (n_violations / violation_time) / (n_spikes / duration)
    return float(n_violations / len(intervals)), float(contamination)


# ------------------------------------------------------------------------------
# Public function
# ------------------------------------------------------------------------------


def compute_unit_features(
    template,
    channel_positions,
    sample_rate,
    *,
    raw_waveforms=None,
    spike_times=None,
    duration=None,
    spike_amplitudes=None,
    n_templates=None,
):
    """Compute the feature vector and the canonical waveform of one cluster.

    Parameters
    ----------
    template : array, shape `(n_samples, n_channels)`
        Waveform of the cluster on its channels, estimated from its templates.
    channel_positions : array, shape `(n_channels, 2)`
        Positions of these channels.
    sample_rate : float
    raw_waveforms : array, shape `(n_spikes, n_samples_raw, n_channels)`, optional
        Raw waveforms of sampled spikes on the same channels.
    spike_times : array, optional
        Times of all the cluster's spikes, in seconds.
    duration : float, optional
        Duration of the recording, in seconds.
    spike_amplitudes : array, optional
        Sorter amplitudes of all the cluster's spikes.
    n_templates : int, optional
        Number of templates that the cluster's spikes come from.

    Returns
    -------
    features : UnitFeatures
        `values`, shape `(N_FEATURES,)`, in the order of `FEATURE_NAMES`, with NaN where a
        feature is not available. `waveform`, shape `(N_CANONICAL_SAMPLES,)`: the canonical
        waveform on the peak channel (zeros if the template is degenerate).

    """
    values = dict.fromkeys(FEATURE_NAMES, np.nan)
    waveform = np.zeros(N_CANONICAL_SAMPLES, dtype=np.float32)

    template = np.asarray(template, dtype=np.float64)
    usable = template.ndim == 2 and template.shape[1] >= 1 and np.all(np.isfinite(template))
    amplitude = np.nan
    if usable:
        peak = int(np.argmax(template.max(axis=0) - template.min(axis=0)))
        canonical, polarity, _ = canonical_waveform(template[:, peak], sample_rate)
        usable = canonical is not None
    if usable:
        amplitude = float(np.ptp(template[:, peak]))
        waveform = canonical.astype(np.float32)
        shape = (polarity,) + _shape_features(canonical)
        values.update(zip(FEATURE_GROUPS['shape'], shape))
        values.update(
            zip(
                FEATURE_GROUPS['footprint'],
                _footprint_features(template, channel_positions, peak, polarity, sample_rate),
            )
        )
        values.update(
            zip(
                FEATURE_GROUPS['raw'],
                _raw_features(raw_waveforms, template, peak, canonical, polarity, sample_rate),
            )
        )
    values.update(
        zip(
            FEATURE_GROUPS['scalar'],
            _scalar_features(amplitude, spike_times, duration, spike_amplitudes, n_templates),
        )
    )
    values.update(zip(FEATURE_GROUPS['isolation'], _isolation_features(spike_times, duration)))
    return UnitFeatures(
        values=np.array([values[name] for name in FEATURE_NAMES], dtype=np.float64),
        waveform=waveform,
    )
