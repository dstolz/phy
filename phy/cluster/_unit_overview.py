"""Computations for the whole-dataset overviews: the Unit Map View and the cell-type scatter.

Pure functions of arrays: no Qt, no files, no controller, and no scikit-learn.

"""

import numpy as np

from ._unit_features import FEATURE_NAMES, compute_unit_features

# Waveform-shape metrics offered as axes of the Cluster Scatter View, {name: axis label}.
WAVEFORM_SHAPE_METRICS = {
    'trough_to_peak_ms': 'trough-to-peak (ms)',
    'half_width_ms': 'half-width (ms)',
}


# ------------------------------------------------------------------------------
# Unit position
# ------------------------------------------------------------------------------


def channel_amplitudes(template):
    """Return the peak-to-peak amplitude of a template `(n_samples, n_channels)` on each of
    its channels."""
    template = np.asarray(template, dtype=np.float64)
    if template.ndim != 2 or not template.size:
        return np.zeros(0)
    return template.max(axis=0) - template.min(axis=0)


def unit_position(amplitudes, channel_positions, min_fraction=0.0):
    """Estimate where a unit is on the probe: the center of mass of its channels, weighted by
    its amplitude on each.

    `position = sum(a_i * p_i) / sum(a_i)` over the channels `i` whose amplitude `a_i` is at
    least `min_fraction` times the largest one. The estimate is always inside the convex hull
    of these channels: it interpolates between recording sites, and cannot place a unit beyond
    the edge of the probe. A unit seen on a single channel is at that channel.

    Parameters
    ----------
    amplitudes : array, shape `(n_channels,)`
        Peak-to-peak amplitude of the unit's waveform on each channel. Negative and non-finite
        values count as 0.
    channel_positions : array, shape `(n_channels, 2)`
        Positions of the same channels, in µm.
    min_fraction : float
        Channels with an amplitude below this fraction of the largest amplitude are left out,
        so that many channels at the noise level do not pull the estimate to the middle of the
        channels. 0 keeps every channel.

    Returns
    -------
    position : array, shape `(2,)`
        `(x, y)` in µm, or NaN when no channel has a positive amplitude.

    """
    amplitudes = np.asarray(amplitudes, dtype=np.float64).ravel()
    positions = np.asarray(channel_positions, dtype=np.float64).reshape((-1, 2))
    if len(amplitudes) != len(positions):
        raise ValueError('There must be one amplitude per channel position.')
    weights = np.where(np.isfinite(amplitudes) & (amplitudes > 0), amplitudes, 0.0)
    weights[~np.all(np.isfinite(positions), axis=1)] = 0.0
    largest = weights.max() if len(weights) else 0.0
    if not largest > 0:
        return np.full(2, np.nan)
    weights[weights < min_fraction * largest] = 0.0
    used = weights > 0
    return weights[used] @ positions[used] / weights[used].sum()


def template_unit_position(template, channel_positions, min_fraction=0.0):
    """Estimate the position of a unit from its template `(n_samples, n_channels)` and the
    positions of the template's channels. See `unit_position()`."""
    return unit_position(channel_amplitudes(template), channel_positions, min_fraction)


# ------------------------------------------------------------------------------
# Layout of the probe
# ------------------------------------------------------------------------------


def gap_compaction(coordinates, factor=3.0, gap=3.0):
    """Return a piecewise-linear map of one probe axis that shrinks its empty stretches.

    Shanks hundreds of µm apart, with sites tens of µm apart, leave most of a to-scale plot
    empty. The map keeps every distance within a group of sites, and shrinks the gaps between
    groups. They stay clearly wider than the site spacing, so that the groups can be told
    apart.

    The typical site spacing is the lower quartile of the distances between consecutive
    distinct coordinates. A gap longer than `factor` times this spacing becomes `gap` times
    this spacing.

    Parameters
    ----------
    coordinates : array
        Coordinate of every channel along one axis, in µm.
    factor : float
    gap : float

    Returns
    -------
    source, target : arrays
        Breakpoints for `np.interp(x, source, target)`, and `np.interp(x, target, source)`
        for the inverse. Both are increasing. Without a long gap they are equal.

    """
    values = np.asarray(coordinates, dtype=np.float64).ravel()
    source = np.unique(values[np.isfinite(values)])
    if len(source) < 3:
        return source, source.copy()
    steps = np.diff(source)
    spacing = np.percentile(steps, 25)
    long = steps > factor * spacing
    steps = np.where(long, gap * spacing, steps)
    target = source[0] + np.concatenate(([0.0], np.cumsum(steps)))
    return source, target


def spread_coincident(positions, radius, decimals=3):
    """Move the points that share one position onto a small circle around it.

    Several units seen on one isolated site get the same estimated position, and would hide
    each other. The points of such a group are placed at equal angles on a circle, in the
    order they are given, so the result is the same every time. Points alone at their position
    do not move.

    Parameters
    ----------
    positions : array, shape `(n, 2)`
    radius : float or pair of floats
        Radius of the circle along x and y, in the units of the positions.
    decimals : int
        Positions equal once rounded to this number of decimals coincide.

    Returns
    -------
    positions : array, shape `(n, 2)`
    moved : array of bool, shape `(n,)`

    """
    positions = np.array(positions, dtype=np.float64).reshape((-1, 2))
    moved = np.zeros(len(positions), dtype=bool)
    valid = np.flatnonzero(np.all(np.isfinite(positions), axis=1))
    if len(valid) < 2:
        return positions, moved
    radius = np.broadcast_to(np.asarray(radius, dtype=np.float64), (2,))
    _, group, counts = np.unique(
        np.round(positions[valid], decimals), axis=0, return_inverse=True, return_counts=True
    )
    group = np.asarray(group).ravel()
    for g in np.flatnonzero(counts > 1):
        members = valid[group == g]  # in the order given
        angles = 0.5 * np.pi + 2 * np.pi * np.arange(len(members)) / len(members)
        positions[members] += np.c_[np.cos(angles), np.sin(angles)] * radius
        moved[members] = True
    return positions, moved


# ------------------------------------------------------------------------------
# Waveform shape
# ------------------------------------------------------------------------------


def waveform_shape_metrics(template, sample_rate):
    """Return the waveform-shape metrics of a unit, from its template.

    The values are those of the unit classifier's features (`compute_unit_features()`),
    measured on the template's channel of largest peak-to-peak amplitude, after resampling at
    0.025 ms and flipping the waveform if needed so that its largest deflection is a trough:

    - `trough_to_peak_ms`: time from the trough to the largest value after it.
    - `half_width_ms`: width of the trough at half its depth.

    Parameters
    ----------
    template : array, shape `(n_samples, n_channels)`
    sample_rate : float

    Returns
    -------
    metrics : dict
        `{name: value}` for the names of `WAVEFORM_SHAPE_METRICS`. A value is NaN when the
        template is missing, flat or not finite.

    """
    out = dict.fromkeys(WAVEFORM_SHAPE_METRICS, np.nan)
    template = np.asarray(template, dtype=np.float64)
    if template.ndim != 2 or not template.size or not sample_rate or sample_rate <= 0:
        return out
    if not np.all(np.isfinite(template)):
        return out
    # The shape features only use the peak channel.
    peak = int(np.argmax(channel_amplitudes(template)))
    features = compute_unit_features(template[:, [peak]], np.zeros((1, 2)), sample_rate)
    for name in out:
        out[name] = float(features.values[FEATURE_NAMES.index(name)])
    return out
