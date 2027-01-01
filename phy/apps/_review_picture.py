"""Pictures of a cluster, or of a pair of clusters, drawn without a window.

The OpenGL views draw nothing without a window, so a reviewer that is a program gets these
pictures instead, made by Matplotlib from a `ReviewDataset`. They hold no name, path or group:
only the numbers of the clusters and what was recorded.

"""

import io

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from phy.cluster._metrics import kilosort_autocorrelogram, kilosort_crosscorrelogram

from ._cluster_data import sample_spikes_evenly

# Part of the identity of a review: change it when the pictures change.
PICTURE_VERSION = 1

# First and second cluster of a pair.
COLORS = ('#257de0', '#f47230')
_INK = '#333333'
_MUTED = '#8a8a8a'
_GRID = '#e4e4e4'

# In pixels. Claude counts an image in squares of 28 pixels.
DPI = 100
UNIT_SIZE = (1288, 840)
PAIR_SIZE = (1400, 952)
_PATCH = 28

N_CHANNELS = 12
# The templates of a small cluster can be on one channel only: its neighbors are drawn too.
MIN_CHANNELS = 8
N_WAVEFORMS = 150
N_WAVEFORMS_PER_CHANNEL = 40
N_POINTS = 4000
_CCG_BINS = 50  # of 1 ms, on each side
_REFRACTORY_MS = 2


def picture_tokens(size):
    """Return the number of tokens that Claude counts for a picture."""
    return int(np.ceil(size[0] / _PATCH) * np.ceil(size[1] / _PATCH))


# ------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------


def _picture_channels(dataset, unit_ids):
    """The channels on which the clusters are largest, as channel ids, the largest first, with
    the nearest ones on the probe when there are few."""
    largest = {}
    for unit_id in unit_ids:
        waveform = dataset.waveform(unit_id)
        if waveform is None:
            continue
        amplitude = np.ptp(waveform.data, axis=0)
        # Each cluster counts the same, whatever its size.
        amplitude = amplitude / max(amplitude.max(), 1e-12)
        for channel, value in zip(waveform.channel_ids.tolist(), amplitude.tolist()):
            largest[channel] = max(largest.get(channel, 0.0), value)
    channels = sorted(largest, key=lambda c: (-largest[c], c))[:N_CHANNELS]
    if channels:
        positions = np.asarray(dataset.model.channel_positions)
        distances = np.linalg.norm(positions - positions[channels[0]], axis=1)
        nearest = np.argsort(distances, kind='stable').tolist()
        missing = max(0, MIN_CHANNELS - len(channels))
        channels += [c for c in nearest if c not in channels][:missing]
    return np.array(channels, dtype=np.int64)


def _waveforms(dataset, unit_id, channel_ids):
    """Return the filtered waveforms of some spikes `(n_spikes, n_samples, n_channels)`, or
    None without raw data, and the mean waveform `(n_samples, n_channels)`."""
    raw = None
    if dataset.source.has_raw:
        raw = dataset.source.raw_waveforms(dataset.clusters[unit_id], channel_ids, N_WAVEFORMS)
    if raw is not None:
        return raw, raw.mean(axis=0)
    waveform = dataset.waveform(unit_id)
    if waveform is None:
        return None, None
    mean = np.zeros((waveform.data.shape[0], len(channel_ids)))
    for column, channel in enumerate(channel_ids):
        mean[:, column] = waveform.data[:, waveform.channel_ids == channel].sum(axis=1)
    return None, mean


def _features(dataset, unit_id, channel_ids):
    """The first principal component of some spikes on some channels, or None. Spikes without
    features on one of the channels are left out."""
    spike_ids = sample_spikes_evenly(dataset.clusters[unit_id], N_POINTS)
    try:
        features = dataset.model.get_features(spike_ids, channel_ids)
    except Exception:
        return None
    if features is None:
        return None
    features = np.asarray(features)[:, :, 0]
    # phylib gives 0 for a channel on which a spike has no features.
    known = np.all(np.isfinite(features) & (features != 0), axis=1)
    return features[known] if known.any() else None


# ------------------------------------------------------------------------------
# Panels
# ------------------------------------------------------------------------------


def _style(ax, title, xlabel='', ylabel=''):
    ax.set_title(title, fontsize=10, color=_INK, loc='left')
    ax.set_xlabel(xlabel, fontsize=9, color=_INK)
    ax.set_ylabel(ylabel, fontsize=9, color=_INK)
    ax.tick_params(labelsize=8, colors=_MUTED)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(_GRID)


def _missing(ax, text):
    ax.text(0.5, 0.5, text, ha='center', va='center', color=_MUTED, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(_GRID)


def _ranks(values):
    """The rank of every value among the distinct values: a layout that is compact whatever the
    spacing of the channels."""
    _, ranks = np.unique(np.round(values, 1), return_inverse=True)
    return ranks.ravel()


def _plot_on_probe(ax, dataset, channel_ids, waveforms):
    """Draw the waveforms where their channels are on the probe, in rows and columns."""
    positions = np.asarray(dataset.model.channel_positions)[channel_ids]
    columns, rows = _ranks(positions[:, 0]), _ranks(positions[:, 1])
    means = [mean for _, mean in waveforms if mean is not None]
    if not means:
        return _missing(ax, 'no waveform')
    scale = max(np.ptp(mean, axis=0).max() for mean in means) or 1.0
    # Rows one unit apart; the largest waveform spans a little more than one.
    gain = 1.2 / scale
    for (raw, mean), color in zip(waveforms, COLORS):
        if mean is None:
            continue
        t = np.linspace(-0.42, 0.42, len(mean))
        for k in range(len(channel_ids)):
            if raw is not None:
                few = raw[:: max(1, len(raw) // N_WAVEFORMS_PER_CHANNEL), :, k]
                ax.plot(columns[k] + t, rows[k] + gain * few.T, color=color, lw=0.4, alpha=0.15)
            ax.plot(columns[k] + t, rows[k] + gain * mean[:, k], color=color, lw=1.8)
    for k, channel in enumerate(channel_ids):
        ax.text(columns[k] - 0.46, rows[k] + 0.12, str(channel), fontsize=7, color=_MUTED)
    _style(ax, 'Waveforms, channels in probe order')
    ax.set_xlim(-0.55, columns.max() + 0.55)
    ax.set_ylim(-1.4, rows.max() + 1.1)
    ax.set_xticks([])
    ax.set_yticks([])


def _plot_peak_channel(ax, dataset, channel_ids, waveforms):
    """Draw every sampled spike on the largest channel, where outliers show."""
    n_drawn = 0
    for (raw, mean), color in zip(waveforms, COLORS):
        if mean is None:
            continue
        t = np.arange(len(mean)) / dataset.model.sample_rate * 1000
        if raw is not None:
            ax.plot(t, raw[:, :, 0].T, color=color, lw=0.5, alpha=0.25)
            n_drawn = max(n_drawn, len(raw))
        ax.plot(t, mean[:, 0], color=_INK if len(waveforms) == 1 else color, lw=2)
    title = f'Channel {channel_ids[0]}' if len(channel_ids) else 'Peak channel'
    title += f', {n_drawn} spikes and mean' if n_drawn else ', template (no raw data)'
    _style(ax, title, 'time (ms)')


def _plot_correlogram(ax, counts, color, title):
    lags = np.arange(-_CCG_BINS, _CCG_BINS + 1)
    counts = np.array(counts, dtype=np.float64)
    ax.bar(lags, counts, width=1.0, color=color, linewidth=0)
    for edge in (-_REFRACTORY_MS, _REFRACTORY_MS):
        ax.axvline(edge, color=_INK, lw=0.8, ls=':')
    _style(ax, title, 'lag (ms), dotted at ±2', 'pairs of spikes')
    # The bins at the edge of the window are half empty.
    ax.set_xlim(-_CCG_BINS + 0.5, _CCG_BINS - 0.5)


def _autocorrelogram(spike_times):
    counts, _ = kilosort_autocorrelogram(spike_times, nbins=_CCG_BINS)
    # Every spike paired with itself.
    counts[_CCG_BINS] = 0
    return counts


def _plot_amplitudes(ax, dataset, unit_ids, side_width=0.16):
    """Draw the amplitudes over the recording, and their distribution at the right. A few
    extreme spikes do not set the scale: the title says how many are out of it."""
    values = getattr(dataset.model, 'amplitudes', None)
    if values is None:
        return _missing(ax, 'no amplitudes')
    values = [np.asarray(values[dataset.clusters[c]], dtype=np.float64) for c in unit_ids]
    lo = min(np.percentile(v, 0.2) for v in values)
    hi = max(np.percentile(v, 99.8) for v in values)
    margin = 0.15 * (hi - lo) or 1.0
    lo, hi = lo - margin, hi + margin
    side = ax.inset_axes([1.01, 0, side_width, 1], sharey=ax)
    n_out = 0
    for unit_id, amplitudes, color in zip(unit_ids, values, COLORS):
        n_out += int(np.sum((amplitudes < lo) | (amplitudes > hi)))
        index = sample_spikes_evenly(np.arange(len(amplitudes)), N_POINTS)
        times = dataset.spike_times(unit_id)[index] / 60
        ax.plot(times, amplitudes[index], '.', color=color, ms=3, alpha=0.5, mew=0)
        side.hist(
            amplitudes,
            bins=60,
            range=(lo, hi),
            orientation='horizontal',
            color=color,
            alpha=0.6,
            density=True,
        )
    side.axis('off')
    title = 'Amplitude of the spikes over the recording'
    if n_out:
        title += f' ({n_out} off scale)'
    _style(ax, title, 'time (min)', 'amplitude')
    ax.set_xlim(0, dataset.duration / 60)
    ax.set_ylim(lo, hi)


def _plot_features(ax, dataset, unit_ids, channel_ids):
    """Draw the first principal component on the two largest channels."""
    if len(channel_ids) < 2:
        return _missing(ax, 'one channel only')
    drawn = False
    for unit_id, color in zip(unit_ids, COLORS):
        features = _features(dataset, unit_id, channel_ids[:2])
        if features is None:
            continue
        ax.plot(features[:, 0], features[:, 1], '.', color=color, ms=2.5, alpha=0.4, mew=0)
        drawn = True
    if not drawn:
        return _missing(ax, 'no features')
    _style(
        ax,
        'First principal component on two channels',
        f'channel {channel_ids[0]}',
        f'channel {channel_ids[1]}',
    )


# ------------------------------------------------------------------------------
# Pictures
# ------------------------------------------------------------------------------


def _figure(size):
    figure = Figure(figsize=(size[0] / DPI, size[1] / DPI), dpi=DPI, facecolor='white')
    FigureCanvasAgg(figure)
    return figure


def draw_picture(dataset, unit_ids):
    """Return the picture of one cluster, or of two clusters to compare, as PNG bytes."""
    unit_ids = [int(c) for c in unit_ids]
    if len(unit_ids) not in (1, 2) or len(set(unit_ids)) != len(unit_ids):
        raise ValueError('A picture shows one cluster, or two different ones.')
    dataset.check_unit_ids(unit_ids)
    pair = len(unit_ids) == 2
    figure = _figure(PAIR_SIZE if pair else UNIT_SIZE)
    grid = figure.add_gridspec(
        3 if pair else 2,
        4 if pair else 3,
        left=0.03,
        right=0.95,
        top=0.91,
        bottom=0.07,
        wspace=0.32,
        hspace=0.42,
    )
    channel_ids = _picture_channels(dataset, unit_ids)
    waveforms = [_waveforms(dataset, c, channel_ids) for c in unit_ids]
    times = [dataset.spike_times(c) for c in unit_ids]

    _plot_on_probe(figure.add_subplot(grid[:, 0]), dataset, channel_ids, waveforms)
    if pair:
        figure.text(0.03, 0.955, '●', color=COLORS[0], fontsize=13)
        figure.text(0.045, 0.957, f'cluster {unit_ids[0]}', color=_INK, fontsize=12)
        figure.text(0.15, 0.955, '●', color=COLORS[1], fontsize=13)
        figure.text(0.165, 0.957, f'cluster {unit_ids[1]}', color=_INK, fontsize=12)
        for column, (unit_id, st) in enumerate(zip(unit_ids, times)):
            _plot_correlogram(
                figure.add_subplot(grid[0, 1 + 2 * column]),
                _autocorrelogram(st),
                COLORS[column],
                f'Autocorrelogram of {unit_id}',
            )
        counts, _ = kilosort_crosscorrelogram(*times, nbins=_CCG_BINS)
        _plot_correlogram(
            figure.add_subplot(grid[0, 2]), counts, _MUTED, 'Cross-correlogram of the two'
        )
        _plot_peak_channel(figure.add_subplot(grid[1, 1:3]), dataset, channel_ids, waveforms)
        _plot_features(figure.add_subplot(grid[1, 3]), dataset, unit_ids, channel_ids)
        _plot_amplitudes(figure.add_subplot(grid[2, 1:]), dataset, unit_ids, side_width=0.05)
    else:
        figure.text(0.03, 0.957, f'cluster {unit_ids[0]}', color=_INK, fontsize=12)
        _plot_peak_channel(figure.add_subplot(grid[0, 1]), dataset, channel_ids, waveforms)
        _plot_correlogram(
            figure.add_subplot(grid[0, 2]),
            _autocorrelogram(times[0]),
            COLORS[0],
            'Autocorrelogram',
        )
        _plot_amplitudes(figure.add_subplot(grid[1, 1]), dataset, unit_ids)
        _plot_features(figure.add_subplot(grid[1, 2]), dataset, unit_ids, channel_ids)
    stream = io.BytesIO()
    figure.savefig(stream, format='png', dpi=DPI)
    return stream.getvalue()
