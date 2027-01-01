"""Trace view."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
from functools import partial

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect

from phy.gui.qt import QTimer
from phy.plot.interact import Stacked
from phy.plot.transform import NDC, Range, _fix_coordinate_in_visual
from phy.plot.visuals import (
    ImageVisual,
    PatchVisual,
    PlotVisual,
    TextVisual,
    UniformPlotVisual,
)
from phy.utils.color import (
    _categorical_colormap,
    _continuous_colormap,
    add_alpha,
    colormaps,
    selected_cluster_color,
)

from ._hover import HoverSpikeMixin
from .base import BaseColorView, ManualClusteringView, ScalingMixin, SplitSelectionMixin

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Trace view
# -----------------------------------------------------------------------------


# Orders of the channels in the trace views, `{channel_sort: menu text}`.
CHANNEL_SORTS = {
    'shank_depth': 'Order channels by shank and depth',
    'depth': 'Order channels by depth',
    'original': 'Original channel order',
}


def _channel_y_ranks(
    channel_positions, channel_sort='shank_depth', channel_shanks=None, channel_probes=None
):
    """Return the box of every channel in a trace view, an `(n_channels,)` array.

    * `shank_depth`: the channels of each shank are together, the shanks in the order of their
      probe and shank indices, and the channels of a shank in the order of their depth, the y
      coordinate. Without shank and probe indices this is the same order as `depth`.
    * `depth`: the channels in the order of their depth, whatever their shank.
    * `original`: the channels in the order of the data, by channel index.

    Channels at the same depth are in the order of their x coordinate, then of their index.

    """
    pos = np.asarray(channel_positions, dtype=np.float64)
    n_channels = len(pos)
    if channel_sort not in CHANNEL_SORTS:
        raise ValueError(f'Unknown channel sort {channel_sort!r}.')
    if channel_sort == 'original' or n_channels == 0:
        order = np.arange(n_channels)
    else:
        # `np.lexsort()` sorts by the last key first.
        keys = [np.arange(n_channels), pos[:, 0], pos[:, 1]]
        if channel_sort == 'shank_depth':
            for groups in (channel_shanks, channel_probes):
                if groups is not None:
                    groups = np.asarray(groups)
                    assert groups.shape == (n_channels,)
                    keys.append(groups)
        order = np.lexsort(keys)
    ranks = np.empty(n_channels, dtype=np.int64)
    ranks[order] = np.arange(n_channels)
    return ranks


# Color schemes of the traces in the trace view, `{trace_color_scheme: menu text}`.
TRACE_COLOR_SCHEMES = {
    'depth': 'Color traces by depth',
    'shank': 'Color traces by shank',
    'probe': 'Color traces by probe',
    'alternating': 'Alternate trace shades',
    'grey': 'Grey traces',
    'white': 'White traces',
}


def _trace_colors(
    channel_positions,
    trace_color_scheme='depth',
    channel_shanks=None,
    channel_probes=None,
    channel_y_ranks=None,
    brightness=1.0,
):
    """Return the RGB color of every channel in a trace view, an `(n_channels, 3)` array.

    * `depth`: a gradient along the depth of the channels, the y coordinate, from blue for the
      deepest channels (smallest y) to red for the most superficial ones.
    * `shank`: one color per shank, a shank being a pair of probe and shank indices.
    * `probe`: one color per probe.
    * `alternating`: two shades of grey, alternating from one displayed channel to the next,
      in the order of `channel_y_ranks`.
    * `grey` and `white`: the same color for every channel.

    `shank` and `probe` give every channel the same color when the indices are not given. The
    colors of the gradients and categories are multiplied by `brightness`.

    """
    pos = np.asarray(channel_positions, dtype=np.float64)
    n_channels = len(pos)
    if trace_color_scheme not in TRACE_COLOR_SCHEMES:
        raise ValueError(f'Unknown trace color scheme {trace_color_scheme!r}.')
    if n_channels == 0:
        return np.zeros((0, 3))

    def _groups(*arrays):
        """Index of the unique combination of the given per-channel indices of every channel,
        in the order of the combinations."""
        keys = [np.asarray(a) for a in arrays if a is not None]
        if not keys:
            return np.zeros(n_channels, dtype=np.int64)
        for k in keys:
            assert k.shape == (n_channels,)
        _, inverse = np.unique(np.c_[tuple(keys)], axis=0, return_inverse=True)
        return inverse.ravel().astype(np.int64)

    if trace_color_scheme == 'depth':
        colors = _continuous_colormap(colormaps.rainbow, pos[:, 1]) * brightness
    elif trace_color_scheme == 'shank':
        groups = _groups(channel_probes, channel_shanks)
        colors = _categorical_colormap(colormaps.categorical, groups, categorize=False)
        colors = colors * brightness
    elif trace_color_scheme == 'probe':
        groups = _groups(channel_probes)
        colors = _categorical_colormap(colormaps.categorical, groups, categorize=False)
        colors = colors * brightness
    elif trace_color_scheme == 'alternating':
        ranks = channel_y_ranks if channel_y_ranks is not None else np.arange(n_channels)
        shades = np.array([[0.45, 0.45, 0.45], [0.75, 0.75, 0.75]])
        colors = shades[np.asarray(ranks) % 2]
    elif trace_color_scheme == 'grey':
        colors = np.tile([0.5, 0.5, 0.5], (n_channels, 1))
    else:
        assert trace_color_scheme == 'white'
        colors = np.ones((n_channels, 3))
    assert colors.shape == (n_channels, 3)
    return colors


def _dim_color(color, luminance):
    """Return a RGB color darkened to a relative luminance, between 0 and 1, with the same hue
    and saturation. A color that is already darker does not change."""
    rgb = np.asarray(color[:3], dtype=np.float64)
    # With a power law, scaling the color scales its luminance.
    gamma = 2.2
    current = np.dot((0.2126, 0.7152, 0.0722), rgb**gamma)
    return rgb * (luminance / current) ** (1 / gamma) if current > luminance else rgb


def _channel_groups(channel_y_ranks, channel_shanks=None, channel_probes=None):
    """Return the groups of channels of a trace view, one per pair of probe and shank indices,
    in the order of their boxes.

    Every group is a `Bunch(index, probe, shank, first_box, n_boxes)`, `index` being its
    position in the sorted list of pairs, as in the `shank` trace color scheme. The list is
    empty when there is nothing to show: fewer than two groups, or a channel order that
    separates the channels of a group.

    """
    ranks = np.asarray(channel_y_ranks)
    n_channels = len(ranks)
    if n_channels == 0:
        return []
    probes, shanks = (
        np.zeros(n_channels) if a is None else np.asarray(a)
        for a in (channel_probes, channel_shanks)
    )
    assert probes.shape == shanks.shape == (n_channels,)
    pairs, inverse = np.unique(np.c_[probes, shanks], axis=0, return_inverse=True)
    if len(pairs) < 2:
        return []
    # The group of every box.
    boxes = np.empty(n_channels, dtype=np.int64)
    boxes[ranks] = inverse.ravel()
    starts = np.r_[0, np.flatnonzero(np.diff(boxes)) + 1]
    if len(starts) != len(pairs):
        return []
    return [
        Bunch(
            index=int(boxes[start]),
            probe=pairs[boxes[start], 0],
            shank=pairs[boxes[start], 1],
            first_box=int(start),
            n_boxes=int(stop - start),
        )
        for start, stop in zip(starts, np.r_[starts[1:], n_channels])
    ]


def _channel_group_labels(groups):
    """Return the labels of the groups of `_channel_groups()`, as a list of
    `(text, first_box, n_boxes)`.

    Groups are named after their shank, after their probe when every probe has a single shank,
    or after both. Consecutive groups of a single channel share one label, as theirs would
    overlap.

    """
    if not groups:
        return []
    n_probes = len({g.probe for g in groups})
    if n_probes == 1:
        prefix, attr = 'Sh', 'shank'
    elif n_probes == len(groups):
        prefix, attr = 'Probe', 'probe'
    else:
        prefix, attr = None, 'shank'

    runs = []
    for g in groups:
        previous = runs[-1][-1] if runs else None
        if (
            previous is not None
            and g.n_boxes == previous.n_boxes == 1
            and (prefix == 'Probe' or g.probe == previous.probe)
        ):
            runs[-1].append(g)
        else:
            runs.append([g])

    out = []
    for run in runs:
        numbers = sorted(int(getattr(g, attr)) for g in run)
        number = str(numbers[0])
        if len(run) > 1:
            number += f'-{numbers[-1]}'
        if prefix is None:
            text = f'P{int(run[0].probe)} S{number}'
        else:
            text = f'{prefix} {number}'
        out.append((text, run[0].first_box, sum(g.n_boxes for g in run)))
    return out


def _next_short_isi(spike_times, time, refractory_period, sample_rate, block_size=10000):
    """Return the leading spike time of the next short-ISI pair, wrapping once.

    Spike times must be sorted. Scan in bounded blocks rather than allocating
    interspike intervals for the full cluster on each navigation action. Compare
    sample gaps to avoid cancellation errors at the refractory-period boundary.
    """
    if spike_times is None or len(spike_times) < 2:
        return
    if not np.isfinite(refractory_period) or refractory_period <= 0:
        return
    sample_limit = refractory_period * sample_rate
    nearest_sample = np.rint(sample_limit)
    # Converting a millisecond threshold to seconds can put an integral sample
    # boundary a few ulps above the integer (e.g. 1.3 ms at 30 kHz).
    if np.isclose(sample_limit, nearest_sample, rtol=0, atol=2 * np.spacing(sample_limit)):
        sample_limit = nearest_sample
    n_pairs = len(spike_times) - 1
    start = min(np.searchsorted(spike_times, time, side='right'), n_pairs)
    for first, stop in ((start, n_pairs), (0, start)):
        for lo in range(first, stop, block_size):
            hi = min(lo + block_size, stop)
            samples = np.rint(spike_times[lo : hi + 1] * sample_rate)
            intervals = np.diff(samples)
            matches = np.flatnonzero(intervals < sample_limit)
            if matches.size:
                return spike_times[lo + matches[0]]


def select_traces(traces, interval, sample_rate=None):
    """Load traces in an interval (in seconds)."""
    start, end = interval
    i, j = round(sample_rate * start), round(sample_rate * end)
    i, j = int(i), int(j)
    traces = traces[i:j]
    traces = traces - np.median(traces, axis=0)
    return traces


def _iter_spike_waveforms(
    interval=None,
    traces_interval=None,
    model=None,
    supervisor=None,
    n_samples_waveforms=None,
    get_best_channels=None,
    show_all_spikes=False,
    selected=None,
    get_spike_clusters=None,
):
    """Iterate through the spike waveforms belonging in the current trace view.

    `selected` are the clusters shown as selected, by default those of the supervisor.
    `get_spike_clusters` gives the clusters of an array of spikes, by default those of the model.

    """
    m = model
    selected = supervisor.selected if selected is None else selected
    sr = m.sample_rate
    a, b = m.spike_times.searchsorted(interval)
    spike_clusters = m.spike_clusters[a:b]
    if get_spike_clusters is not None:
        spike_clusters = get_spike_clusters(np.arange(a, b))
    s0, s1 = int(round(interval[0] * sr)), int(round(interval[1] * sr))
    ns = n_samples_waveforms
    k = ns // 2
    for show_selected in (False, True):
        for i in range(a, b):
            t = m.spike_times[i]
            c = spike_clusters[i - a]
            is_selected = c in selected
            # Show non selected spikes first, then selected spikes so that they appear on top.
            if is_selected is not show_selected:
                continue
            # Skip non-selected spikes if requested.
            if not show_all_spikes and not is_selected:
                continue
            channel_ids, channel_amps = get_best_channels(c)
            s = int(round(t * sr)) - s0
            # Skip partial spikes.
            if s - k < 0 or s + k >= (s1 - s0):  # pragma: no cover
                continue
            # Extract the waveform.
            wave = Bunch(
                data=traces_interval[s - k : s + ns - k, channel_ids],
                channel_ids=channel_ids,
                start_time=(s + s0 - k) / sr,
                spike_id=i,
                spike_time=t,
                spike_cluster=c,
                channel_amps=channel_amps,  # for each of the channel_ids, the relative amp
                select_index=selected.index(c) if is_selected else None,
            )
            assert wave.data.shape == (ns, len(channel_ids))
            yield wave


def _polyline_distance(x, y):
    """Return the distance from the origin to each of several polylines, given the coordinates
    `x`, `(n_points,)`, and `y`, `(n_points, n_lines)`, of their points."""
    dx, dy = np.diff(x)[:, np.newaxis], np.diff(y, axis=0)
    x, y = x[:-1, np.newaxis], y[:-1]
    # Position of the nearest point along every segment, from 0 to 1.
    with np.errstate(all='ignore'):
        u = np.nan_to_num(-(x * dx + y * dy) / (dx**2 + dy**2))
    u = np.clip(u, 0, 1)
    return np.sqrt(((x + u * dx) ** 2 + (y + u * dy) ** 2).min(axis=0))


class TraceView(
    HoverSpikeMixin, ScalingMixin, BaseColorView, SplitSelectionMixin, ManualClusteringView
):
    """This view shows the raw traces along with spike waveforms.

    With several shanks or probes, the channels of each are grouped: a label and a colored bar
    in the left margin mark every group, and the background of every other group is lighter.
    The groups show when the channel order keeps the channels of each together, and
    `toggle_show_groups` in the view menu hides them.

    With `toggle_spike_blocks` checked in the view menu, a block in a dimmed version of the
    color of its cluster is drawn behind the traces at every spike, on the channels of its
    waveform, instead of drawing the waveform in color over the traces. It is off by default,
    and the choice is remembered across sessions.

    The split selection of another view, such as the split boxes of the Waveform View or the
    lasso of the Feature View, is previewed here: the waveforms of the displayed spikes that the
    split action (`K`) would split off are drawn in `split_preview_color`, over the others (see
    `SplitSelectionMixin`). A faint band of the same color across every channel marks the time
    of each of these spikes.

    `set_hovered_spike()` emphasizes a spike hovered in another view, such as a point of the
    Feature View or a waveform of the Waveform View: its waveform is drawn over the traces in
    `hovered_spike_color`, in front of a band of `hovered_spike_band_color` across every
    channel at its time, and the status bar names the spike. When its waveform is not entirely
    on screen along the time axis, at the current pan and zoom, the view centers on it once it
    has stayed hovered for `go_to_hovered_spike_delay` seconds; `toggle_go_to_hovered_spike` in
    the view menu, shown when the GUI sets `hover_linked`, switches this off.

    With `toggle_zoom_to_hovered_channels` checked in the view menu, the view pans vertically,
    at the current zoom, to center the channels of the clusters hovered in another view, the
    Waveform, Feature or Cluster Scatter View, while the mouse is over that view (see
    `set_hovered_channels()`). It is off by default.

    The spike under the mouse cursor in this view is highlighted, and the other views highlight
    it too (see `HoverSpikeMixin`). Clicking a spike emits `select_spike`: the GUI selects its
    cluster, and the spike stays highlighted in every view until another selection or a click
    beside the spikes. `Ctrl+Shift+click` emits `select_more` instead, to add the cluster to the
    selection. `Ctrl+drag` draws a temporary box and emits `request_select` with the clusters
    that have a spike in it, or `select_more` with `Ctrl+Shift+drag`. A spike is in the box when
    its time is, and its waveform on the best channel of its cluster passes through the box.
    With `all_spikes`, this works for every spike of the interval, including those that the view
    does not color. While the view shows all spikes with a color scheme that highlights some of
    the clusters only, the other spikes are not colored, and `Ctrl` selects these clusters only.

    Constructor
    -----------

    traces : function
        Maps a time interval `(t0, t1)` to a `Bunch(data, color, waveforms)` where
        * `data` is an `(n_samples, n_channels)` array
        * `waveforms` is a list of bunchs with the following attributes:
            * `data`
            * `color`
            * `channel_ids`
            * `start_time`
            * `spike_id`
            * `spike_cluster`

    spike_times : function
        Teturns the list of relevant spike times.
    sample_rate : float
    duration : float
    n_channels : int
    channel_positions : array-like
        Positions of the channels, used for displaying the channels in the right y order
    channel_labels : list
        Labels of all shown channels. By default, this is just the channel ids.
    channel_shanks : array-like (optional)
        The shank index of every channel, relative to its probe.
    channel_probes : array-like (optional)
        The probe index of every channel.
    all_spikes : function (optional)
        Maps two times `t0, t1` to a `Bunch(spike_ids, spike_times, spike_clusters)` with the
        spikes of every cluster between them, which can be hovered and selected. By default,
        only the displayed spikes can.
    cluster_channels : function (optional)
        Maps a cluster id to `(channel_ids, amplitudes)`, its best channels and their relative
        amplitudes. Required with `all_spikes`.
    displayed_cluster : function (optional)
        Maps a spike id to the cluster to name with the hovered or clicked spike in the status
        bar: during a preview, the views show clusters that do not exist yet and cannot be
        selected. By default, the cluster of `all_spikes`.

    `channel_sort` orders the channels: `shank_depth` (the default) groups them by probe and
    shank and orders each shank by depth, `depth` orders every channel by depth, and `original`
    keeps the order of the data. The **Channel order** submenu of the view menu changes it, and
    the choice is remembered across sessions.

    `trace_color_scheme` colors the traces: `depth` (the default) with a gradient along the
    depth of the channels, `shank` and `probe` with one color per shank or probe, `alternating`
    with two shades of grey alternating from one channel to the next, or `grey` or `white`. The
    **Trace colors** submenu of the view menu changes it, offering `shank` and `probe` only when
    the shank or probe indices are known, and the choice is remembered across sessions.

    """

    _default_position = 'left'
    auto_update = True
    auto_scale = True
    interval_duration = 0.25  # default duration of the interval
    shift_amount = 0.1
    scaling_coeff_x = 1.25
    # Largest number of values (samples x channels) in an interval. An interval is loaded and
    # plotted in one go on the Qt thread, which takes about 0.2 s and 200 bytes of memory per
    # million values: this is about 3 s, or 1.4 s of a 384-channel recording at 30 kHz. The
    # default duration is allowed on any number of channels.
    max_interval_values = 2**24
    # Smallest number of samples in an interval. With a few samples only, widening and
    # scrolling by a fraction of the interval are lost in the rounding to samples.
    min_interval_samples = 20
    trace_quantile = 0.01  # quantile for auto-scaling
    # The alpha value of this color is the opacity of the traces, whose colors come from
    # `trace_color_scheme`.
    default_trace_color = (0.5, 0.5, 0.5, 1)
    # Factor of the colors of the `depth`, `shank` and `probe` trace color schemes, which are
    # dimmed so that the spike waveforms drawn over the traces stand out.
    trace_color_brightness = 0.7

    # Relative luminance of the blocks drawn behind the traces at the spikes, see
    # `do_show_spike_blocks`: dark enough for the traces to stand out against them, whatever
    # the color of the cluster.
    spike_block_luminance = 0.025
    # Minimum width of a block in pixels, so that none falls between two pixels.
    spike_block_min_width = 2

    # The spike hovered in another view, see `set_hovered_spike()`.
    hovered_spike_color = (1.0, 1.0, 1.0, 1.0)
    hovered_spike_band_color = (1.0, 1.0, 1.0, 0.15)
    # Minimum width of the band in pixels.
    hovered_spike_band_width = 8
    # Opacity of the bands marking the spikes of the split preview of another view.
    split_preview_band_alpha = 0.25
    # Background of every other group of channels, one group per shank or probe.
    group_band_color = (1.0, 1.0, 1.0, 0.09)
    # Background of the left margin with the group labels, over the traces.
    group_margin_color = (0.0, 0.0, 0.0, 0.6)
    group_label_color = (0.9, 0.9, 0.9, 1.0)
    # Width in pixels of the colored bar of a group.
    group_bar_width = 4
    # Duration in seconds of the hovered spike's waveform, set by the GUI to the duration of
    # the spike waveforms drawn over the traces.
    hovered_waveform_duration = 1e-3
    # Whether to go to a hovered spike that is off screen, and after how many seconds of
    # hovering it.
    go_to_hovered_spike = True
    go_to_hovered_spike_delay = 0.3
    # Whether to center the channels of the clusters hovered in another view, see
    # `set_hovered_channels()`.
    zoom_to_hovered_channels = False
    # Seconds before centering, so that crossing a view does nothing, and before going back, so
    # that going from one view to another does not.
    zoom_to_hovered_channels_delay = 0.2
    zoom_back_delay = 0.5
    # Whether the GUI sends the spikes hovered in its other views, set before attaching the
    # view, which then shows `toggle_go_to_hovered_spike` and `toggle_zoom_to_hovered_channels`
    # in its menu.
    hover_linked = False

    # The spikes under the mouse cursor and in the selection box, see `_spike_at()` and
    # `_spikes_in_box()`. A spike is a few pixels wide in an interval of a quarter second.
    hover_distance = 5
    # Maximum number of spikes near the mouse cursor among which to find the hovered one.
    max_hover_candidates = 200
    # Movement in pixels from which a click becomes a drag, and `Ctrl+drag` draws a box.
    selection_box_min_drag = 4
    selection_box_color = (1.0, 1.0, 1.0, 0.9)
    selection_box_fill_color = (1.0, 1.0, 1.0, 0.12)
    # Maximum number of waveforms highlighted in the box. All the spikes count.
    selection_box_max_waveforms = 300

    default_shortcuts = {
        'change_trace_size': 'ctrl+wheel',
        'switch_color_scheme': 'shift+wheel',
        'navigate': 'alt+wheel',
        'decrease': 'ctrl+alt+down',
        'increase': 'ctrl+alt+up',
        'go_left': 'alt+left',
        'go_right': 'alt+right',
        'jump_left': 'shift+alt+left',
        'jump_right': 'shift+alt+right',
        'go_to_start': 'alt+home',
        'go_to_end': 'alt+end',
        'go_to': 'alt+t',
        'go_to_next_spike': 'alt+pgdown',
        'go_to_previous_spike': 'alt+pgup',
        'go_to_next_short_isi': 'shift+alt+pgdown',
        'narrow': 'alt++',
        'select_cluster': 'click',
        'select_more': 'ctrl+shift+click',
        'select_spike': 'ctrl+click',
        'select_in_box': 'ctrl+drag',
        'select_more_in_box': 'ctrl+shift+drag',
        'select_channel_pcA': 'shift+left click',
        'select_channel_pcB': 'shift+right click',
        'switch_origin': 'alt+o',
        'toggle_highlighted_spikes': 'alt+s',
        'toggle_show_labels': 'alt+l',
        'widen': 'alt+-',
    }
    default_snippets = {
        'go_to': 'tg',
        'shift': 'ts',
    }

    def __init__(
        self,
        traces=None,
        sample_rate=None,
        spike_times=None,
        duration=None,
        n_channels=None,
        channel_positions=None,
        channel_labels=None,
        channel_shanks=None,
        channel_probes=None,
        all_spikes=None,
        cluster_channels=None,
        displayed_cluster=None,
        **kwargs,
    ):
        self.do_show_labels = True
        self._do_show_groups = True
        self._do_show_spike_blocks = False
        self.show_all_spikes = False
        # Worker-thread access is explicit permission for this view and this session only.
        self.background_prefetch = False
        self._prefetch_available = False
        self._navigation_serial = 0

        self.get_spike_times = spike_times
        self._short_isi_time = None
        self._short_isi_period = None
        # The spike last jumped to with next or previous spike.
        self._jump_spike_time = None

        # The spike hovered in another view, see `set_hovered_spike()`, the displayed traces
        # from which its waveform is taken, and the timer to go to it.
        self._hovered_spike = None
        self._traces_data = None
        self._go_to_hovered_timer = None
        # The channels hovered in another view, see `set_hovered_channels()`, the vertical pan
        # and zoom before and after zooming to them, and the timer to do so.
        self._hovered_channels = None
        self._hover_zoom = None
        self._hover_zoom_timer = None
        # The spike waveforms drawn over the traces.
        self._displayed_waveforms = []
        # Width in pixels of the left margin with the group labels, over the traces.
        self._group_margin_width = 0.0

        # The spikes that can be hovered and selected.
        self.all_spikes = all_spikes
        self.displayed_cluster = displayed_cluster
        self.cluster_channels = cluster_channels
        # The last spike found under the mouse cursor, and the clicked spike, which stays
        # highlighted in every view, with the timer to send it to the other views.
        self._spike_under_mouse = None
        self._clicked_spike = None
        self._clicked_spike_timer = None
        # The position and button of the last mouse press, and the selection box being drawn.
        self._press_pos = None
        self._press_button = None
        self._selection_box = None

        # Sample rate.
        assert sample_rate > 0
        self.sample_rate = float(sample_rate)
        self.dt = 1.0 / self.sample_rate

        # Traces and spikes.
        assert callable(traces)
        self.traces = traces
        # self.waveforms = None

        assert duration >= 0
        self.duration = duration

        assert n_channels >= 0
        self.n_channels = n_channels

        # Channel y ranking.
        self.channel_positions = (
            channel_positions
            if channel_positions is not None
            else np.c_[np.zeros(n_channels), np.arange(n_channels)]
        )
        self.channel_shanks = channel_shanks
        self.channel_probes = channel_probes
        self._channel_sort = 'shank_depth'
        self._trace_color_scheme = 'depth'
        # channel_y_ranks[i] is the position of channel #i in the trace view.
        self.channel_y_ranks = self._compute_channel_y_ranks()
        assert self.channel_y_ranks.shape == (n_channels,)

        # Channel labels.
        self.channel_labels = (
            channel_labels if channel_labels is not None else [f'{ch}' for ch in range(n_channels)]
        )
        assert len(self.channel_labels) == self.n_channels

        # Initialize the view.
        super().__init__(**kwargs)
        self.state_attrs += (
            'origin',
            'do_show_labels',
            'do_show_groups',
            'do_show_spike_blocks',
            'show_all_spikes',
            'auto_scale',
            'go_to_hovered_spike',
            'zoom_to_hovered_channels',
            'channel_sort',
            'trace_color_scheme',
        )
        self.local_state_attrs += (
            'interval',
            'scaling',
        )

        # Visuals.
        self._create_visuals()

        # Initial interval.
        self._interval = None
        self.go_to(duration / 2.0)

        self._waveform_times = []
        self.canvas.panzoom.set_constrain_bounds((-1, -2, +1, +2))

    def _create_visuals(self):
        self.canvas.set_layout('stacked', n_plots=self.n_channels)
        self.canvas.enable_axes(show_y=False)

        # The background of every other group of channels, behind everything else. The groups
        # are outside the channels' layout, but follow the zoom along y.
        self.group_band_visual = PatchVisual(primitive_type='triangles')
        _fix_coordinate_in_visual(self.group_band_visual, 'x')
        self.group_band_visual.hide()
        self.canvas.add_visual(self.group_band_visual, exclude_origins=(self.canvas.stacked,))

        # The blocks at the spikes, on the channels of their waveforms, behind the traces. They
        # are outside the channels' layout, whose boxes overlap when the traces are scaled up.
        self.spike_block_visual = PatchVisual(primitive_type='triangles')
        self.spike_block_visual.hide()
        self.canvas.add_visual(self.spike_block_visual, exclude_origins=(self.canvas.stacked,))

        # The band across every channel at the time of the hovered spike, behind the traces,
        # in the coordinates of the whole canvas rather than of one channel.
        self.hover_band_visual = PatchVisual(primitive_type='triangle_strip')
        self.hover_band_visual.hide()
        self.canvas.add_visual(self.hover_band_visual, exclude_origins=(self.canvas.stacked,))

        # The same kind of band for every spike of the split preview of another view.
        self.preview_band_visual = PatchVisual(primitive_type='triangles')
        self.preview_band_visual.hide()
        self.canvas.add_visual(self.preview_band_visual, exclude_origins=(self.canvas.stacked,))

        self.trace_visual = UniformPlotVisual()
        # The color of every trace, the texel of its channel in a one-row texture, so that the
        # colors take one value per channel rather than per vertex.
        self.trace_visual.inserter.insert_frag(
            'uniform sampler2D u_trace_colors;\nuniform float u_n_trace_colors;', 'header'
        )
        self.trace_visual.inserter.insert_frag(
            'gl_FragColor.rgb = texture2D(u_trace_colors, '
            'vec2((v_signal_index + 0.5) / u_n_trace_colors, 0.5)).rgb;',
            'end',
        )
        self.canvas.add_visual(self.trace_visual)
        self._update_trace_colors()

        self.waveform_visual = PlotVisual()
        self.canvas.add_visual(self.waveform_visual)

        # The waveform of the hovered spike, over the other waveforms.
        self.hover_visual = PlotVisual()
        self.hover_visual.hide()
        self.canvas.add_visual(self.hover_visual)

        # The left margin and the bars of the groups, over the traces, whose x coordinates are
        # in pixels from the left edge of the view.
        self.group_margin_visual = PatchVisual(primitive_type='triangles')
        self.group_margin_visual.inserter.insert_vert(
            'gl_Position.x = -1.0 + 2.0 * pos_orig.x / u_window_size.x;', 'after_transforms'
        )
        self.group_margin_visual.hide()
        self.canvas.add_visual(self.group_margin_visual, exclude_origins=(self.canvas.stacked,))

        self.group_text_visual = TextVisual(color=self.group_label_color)
        self.group_text_visual.inserter.insert_vert(
            'gl_Position.x = -1.0 + 6.0 / u_window_size.x;', 'after_transforms'
        )
        self.group_text_visual.hide()
        self.canvas.add_visual(self.group_text_visual, exclude_origins=(self.canvas.stacked,))

        # The box drawn to select clusters, over everything, in the coordinates of the canvas.
        self.selection_box_visual = PatchVisual(primitive_type='triangles')
        self.selection_box_visual.hide()
        self.canvas.add_visual(self.selection_box_visual, exclude_origins=(self.canvas.stacked,))

        self.text_visual = TextVisual()
        _fix_coordinate_in_visual(self.text_visual, 'x')
        # The channel labels move right of the margin of the groups.
        self.text_visual.inserter.insert_vert('uniform float u_label_offset;', 'header')
        self.text_visual.inserter.insert_vert(
            'gl_Position.x += 2.0 * u_label_offset / u_window_size.x;', 'after_transforms'
        )
        self.text_visual.inserter.add_varying(
            'float',
            'v_discard',
            'float((n_boxes >= 50 * u_zoom.y) && '
            '(mod(int(a_box_index), int(n_boxes / (50 * u_zoom.y))) >= 1))',
        )
        self.text_visual.inserter.insert_frag('if (v_discard > 0) discard;', 'end')
        self.canvas.add_visual(self.text_visual)
        self._update_group_visuals()

    @property
    def stacked(self):
        return self.canvas.stacked

    # Internal methods
    # -------------------------------------------------------------------------

    def _plot_traces(self, traces, color=None):
        traces = traces.T
        n_samples = traces.shape[1]
        n_ch = self.n_channels
        assert traces.shape == (n_ch, n_samples)
        color = color or self.default_trace_color

        t = self._interval[0] + np.arange(n_samples) * self.dt
        t = np.tile(t, (n_ch, 1))

        box_index = self.channel_y_ranks
        box_index = np.repeat(box_index[:, np.newaxis], n_samples, axis=1)

        assert t.shape == (n_ch, n_samples)
        assert traces.shape == (n_ch, n_samples)
        assert box_index.shape == (n_ch, n_samples)

        self.trace_visual.color = color
        self.canvas.update_visual(
            self.trace_visual,
            t,
            traces,
            data_bounds=self.data_bounds,
            box_index=box_index.ravel(),
        )

    def _spike_color(self, bunch):
        """Return the color of a displayed spike, that of its cluster."""
        i = bunch.select_index
        c = bunch.spike_cluster
        if i is not None:
            color = selected_cluster_color(self.cluster_color_index(c, i), alpha=1)
        else:
            color = self.color_schemes.get().get(c, alpha=1)
        return self._highlight_color(c, color)

    # The traces show the spikes of the whole selection: a preview dims the other ones.
    previews_clusters = False

    def _can_ctrl_select(self, cluster_id):
        """Whether `Ctrl+click` and `Ctrl+drag` can select a cluster: those that the color scheme
        highlights, when the view shows the spikes of all clusters in its colors."""
        return not self.show_all_spikes or self.is_cluster_highlighted(cluster_id)

    def _drawn_waveforms(self):
        """Return the loaded spikes that are drawn in color: the selected ones, those of the split
        preview, and the ones of the clusters that the color scheme highlights."""
        previewed = set(self._split_preview_spike_ids.tolist())
        highlighted = {
            c: self.is_cluster_highlighted(c)
            for c in {w.spike_cluster for w in self._displayed_waveforms}
        }
        return [
            w
            for w in self._displayed_waveforms
            if w.get('select_index', None) is not None
            or w.spike_id in previewed
            or highlighted[w.spike_cluster]
        ]

    def on_cluster_filter_changed(self):
        # The loaded spikes are filtered when they are drawn: do not read the data again.
        self._update_cluster_highlight()

    def _update_cluster_highlight(self):
        # Redraw the loaded spikes, as waveforms or as blocks, without reading the data again.
        if self._displayed_waveforms:
            self._draw_waveforms()
            self.canvas.update()

    def _plot_spike(self, bunch, color=None):
        # The spike time corresponds to the first sample of the waveform.
        n_samples, n_channels = bunch.data.shape
        assert len(bunch.channel_ids) == n_channels

        # Generate the x coordinates of the waveform.
        t = bunch.start_time + self.dt * np.arange(n_samples)
        t = np.tile(t, (n_channels, 1))  # (n_unmasked_channels, n_samples)

        # Determine the spike color.
        if color is None:
            color = self._spike_color(bunch)

        # We could tweak the color of each spike waveform depending on the template amplitude
        # on each of its best channels.
        # channel_amps = bunch.get('channel_amps', None)
        # if channel_amps is not None:
        #     color = np.tile(color, (n_channels, 1))
        #     assert color.shape == (n_channels, 4)
        #     color[:, 3] = channel_amps

        # The box index depends on the channel.
        box_index = self.channel_y_ranks[bunch.channel_ids]
        box_index = np.repeat(box_index[:, np.newaxis], n_samples, axis=0)
        self.waveform_visual.add_batch_data(
            box_index=box_index,
            x=t,
            y=bunch.data.T,
            color=color,
            data_bounds=self.data_bounds,
        )

    def _plot_waveforms(self, waveforms, **kwargs):
        """Plot the waveforms."""
        # waveforms = self.waveforms
        assert isinstance(waveforms, list)
        self._displayed_waveforms = waveforms
        # Find which of the spikes now displayed are in the split preview of another view.
        self._update_split_preview(redraw=False)
        # Used for spike click: only the spikes now displayed.
        self._waveform_times = []
        for w in waveforms:
            self._waveform_times.append(
                (
                    w.start_time,
                    w.spike_id,
                    w.spike_cluster,
                    w.get('channel_ids', None),
                )
            )
        self._draw_waveforms()

    def _draw_waveforms(self):
        """Draw the displayed spike waveforms, or the blocks at the spikes, those of the split
        preview in its color."""
        previewed = set(self._split_preview_spike_ids.tolist())
        self._draw_preview_bands(previewed)
        self._draw_spike_blocks(previewed)
        waveforms = self._drawn_waveforms()
        if not waveforms or self._do_show_spike_blocks:
            self.waveform_visual.hide()
            return
        self.waveform_visual.show()
        self.waveform_visual.reset_batch()
        # The spikes of the split preview come last, over the waveforms that overlap them.
        for w in sorted(waveforms, key=lambda w: w.spike_id in previewed):
            self._plot_spike(
                w, color=self.split_preview_color if w.spike_id in previewed else None
            )
        self.canvas.update_visual(self.waveform_visual)

    def _draw_spike_blocks(self, previewed):
        """Draw a block behind the traces at every displayed spike, on the channels of its
        waveform, or hide the blocks.

        The blocks are opaque, in dimmed colors, rather than translucent: overlapping spikes do
        not add up to a brighter block that would hide the traces.
        """
        visual = self.spike_block_visual
        db = getattr(self, 'data_bounds', None)
        waveforms = self._drawn_waveforms() if self._do_show_spike_blocks else []
        if not waveforms or db is None:
            visual.hide()
            return
        pos, colors = [], []
        # The same order as the waveforms, the spikes of the split preview last.
        for w in sorted(waveforms, key=lambda w: w.spike_id in previewed):
            color = self.split_preview_color if w.spike_id in previewed else self._spike_color(w)
            t0, t1 = w.start_time, w.start_time + self.dt * (len(w.data) - 1)
            x0, x1 = self._band_x(t0, t1, 0.5 * (t0 + t1), min_width=self.spike_block_min_width)
            y0, y1 = self._group_extent(self.channel_y_ranks[w.channel_ids], 1)
            x0, x1 = np.full_like(y0, x0), np.full_like(y0, x1)
            # Two triangles per channel.
            x = np.c_[x0, x1, x0, x0, x1, x1].ravel()
            y = np.c_[y0, y0, y1, y1, y0, y1].ravel()
            pos.append(np.c_[x, y])
            rgb = _dim_color(color, self.spike_block_luminance)
            colors.append(np.tile(np.r_[rgb, 1.0], (len(x), 1)))
        # Not `canvas.update_visual()`: the blocks are outside the channels' layout.
        visual.set_data(
            pos=np.concatenate(pos),
            color=np.concatenate(colors),
            data_bounds=(db[0], -1.0, db[2], 1.0),
        )
        visual.show()

    def _band_x(self, x0, x1, center, min_width=None):
        """Widen a band from `x0` to `x1`, in seconds, to at least `min_width` pixels,
        `hovered_spike_band_width` by default, around `center`, at the current zoom."""
        min_width = self.hovered_spike_band_width if min_width is None else min_width
        db = self.data_bounds
        w = self.canvas.get_size()[0]
        panzoom = getattr(self.canvas, 'panzoom', None)
        zoom = float(np.asarray(panzoom._zoom_aspect())[0]) if panzoom is not None else 1.0
        if w > 0 and zoom > 0:
            half = 0.5 * min_width * (db[2] - db[0]) / (w * zoom)
            x0, x1 = min(x0, center - half), max(x1, center + half)
        return x0, x1

    def _draw_preview_bands(self, previewed):
        """Mark the time of every displayed spike of the split preview with a band across every
        channel: the color of a waveform a few pixels wide is hard to see over the traces."""
        band = self.preview_band_visual
        db = getattr(self, 'data_bounds', None)
        pos = []
        if db is not None:
            for w in self._displayed_waveforms:
                if w.spike_id not in previewed:
                    continue
                t0, t1 = w.start_time, w.start_time + self.dt * (len(w.data) - 1)
                x0, x1 = self._band_x(t0, t1, 0.5 * (t0 + t1))
                # Two triangles.
                pos.extend([(x0, -1.0), (x1, -1.0), (x0, 1.0), (x0, 1.0), (x1, -1.0), (x1, 1.0)])
        if not pos:
            band.hide()
            return
        # Not `canvas.update_visual()`: the bands are outside the channels' layout.
        band.set_data(
            pos=np.array(pos),
            color=self.split_preview_color[:3] + (self.split_preview_band_alpha,),
            data_bounds=(db[0], -1.0, db[2], 1.0),
        )
        band.show()

    # Groups of channels
    # -------------------------------------------------------------------------

    def _has_groups(self):
        """Whether there are several groups of channels, whatever the channel order."""
        indices = [a for a in (self.channel_probes, self.channel_shanks) if a is not None]
        return bool(indices) and len(np.unique(np.c_[tuple(indices)], axis=0)) > 1

    def _groups_of_channels(self):
        return _channel_groups(
            self.channel_y_ranks,
            channel_shanks=self.channel_shanks,
            channel_probes=self.channel_probes,
        )

    def _group_extent(self, first_box, n_boxes):
        """Return the bottom and top of consecutive channel boxes, before zoom, as the stacked
        layout places them."""
        n = self.n_channels
        # A single channel takes the whole height.
        step = (2.0 - 2.0 / n + 0.1 / n) / (n - 1) if n > 1 else 2.0
        bottom = -1.0 + 1.9 / (2 * n)  # center of the lowest box
        u = n - first_box - n_boxes if self.origin == 'top' else first_box
        return bottom + (u - 0.5) * step, bottom + (u + n_boxes - 0.5) * step

    @staticmethod
    def _text_width(visual, labels):
        """Return the width in pixels of the longest of some labels drawn by a text visual."""
        # Glyphs are half the size of their texture cell in the shader.
        char_width = visual._tex.shape[1] / 16 * visual.font_size / 24
        return max((len(str(label)) for label in labels), default=0) * char_width

    def _update_group_visuals(self):
        """Draw the background, left margin, bars and labels of the groups of channels."""
        band = getattr(self, 'group_band_visual', None)
        margin = getattr(self, 'group_margin_visual', None)
        text = getattr(self, 'group_text_visual', None)
        if band is None or margin is None or text is None:
            return
        groups = self._groups_of_channels() if self._do_show_groups else []
        if not groups:
            for visual in (band, margin, text):
                visual.hide()
            self._group_margin_width = 0.0
            self.text_visual.program['u_label_offset'] = 0.0
            return

        def _rectangle(x0, x1, y0, y1):
            return [(x0, y0), (x1, y0), (x0, y1), (x0, y1), (x1, y0), (x1, y1)]

        labels = _channel_group_labels(groups)
        extents = [self._group_extent(g.first_box, g.n_boxes) for g in groups]

        pos = [p for y0, y1 in extents[1::2] for p in _rectangle(-1.0, 1.0, y0, y1)]
        band.set_data(pos=np.array(pos), color=self.group_band_color)

        label_width = self._text_width(text, [label for label, _, _ in labels])
        bar_x = 3 + label_width + 3
        margin_width = bar_x + self.group_bar_width + 2

        # The same colors as the `shank` trace color scheme.
        colors = _categorical_colormap(
            colormaps.categorical, np.array([g.index for g in groups]), categorize=False
        )
        pos = _rectangle(0, margin_width, -1.0, 1.0)
        color = [self.group_margin_color] * 6
        # A gap, a fraction of a channel, separates the bars of two consecutive groups.
        gap = 0.3 / self.n_channels
        for (y0, y1), rgb in zip(extents, colors):
            pos.extend(_rectangle(bar_x, bar_x + self.group_bar_width, y0 + gap, y1 - gap))
            color.extend([tuple(rgb) + (1.0,)] * 6)
        margin.set_data(pos=np.array(pos), color=np.array(color))

        text.set_data(
            text=[label for label, _, _ in labels],
            pos=np.array([(0.0, sum(self._group_extent(first, n)) / 2) for _, first, n in labels]),
            anchor=[+1.0, 0],
        )
        self._group_margin_width = float(margin_width)
        self.text_visual.program['u_label_offset'] = self._group_margin_width
        for visual in (band, margin, text):
            visual.show()

    @property
    def do_show_groups(self):
        """Whether to show the groups of channels, one per shank or probe."""
        return self._do_show_groups

    @do_show_groups.setter
    def do_show_groups(self, value):
        if value is None:
            return
        self._do_show_groups = bool(value)
        self._update_group_visuals()

    def toggle_show_groups(self, checked):
        """Toggle the grouping of the channels by shank and probe."""
        logger.debug('Set show groups to %s.', checked)
        self.do_show_groups = checked
        self.canvas.update()

    # Blocks at the spikes
    # -------------------------------------------------------------------------

    @property
    def do_show_spike_blocks(self):
        """Whether to show the spikes as colored blocks behind the traces rather than as
        colored waveforms over them."""
        return self._do_show_spike_blocks

    @do_show_spike_blocks.setter
    def do_show_spike_blocks(self, value):
        if value is None or bool(value) == self._do_show_spike_blocks:
            return
        self._do_show_spike_blocks = bool(value)
        if getattr(self, 'spike_block_visual', None) is None:
            return
        self._update_trace_colors()
        self._draw_waveforms()

    def toggle_spike_blocks(self, checked):
        """Show the spikes as colored blocks behind the traces instead of coloring their
        waveforms."""
        logger.debug('Set show spike blocks to %s.', checked)
        self.do_show_spike_blocks = checked
        self.canvas.update()

    # Split preview of another view
    # -------------------------------------------------------------------------

    def clear_split_selection(self):
        """This view has no split selection of its own to clear."""

    def clear_drawn_selection(self):
        """Cancel the selection box being drawn. Return whether there was one."""
        return self._end_selection_box() is not None

    def _displayed_spikes_by_cluster(self):
        # Only the spikes of the selected clusters can be split off.
        out = {}
        for w in self._displayed_waveforms:
            if w.get('select_index', None) is not None:
                out.setdefault(w.spike_cluster, []).append(w.spike_id)
        return list(out.items())

    def _show_split_preview(self):
        self._draw_waveforms()
        self.canvas.update()

    def _plot_labels(self, traces):
        self.text_visual.reset_batch()
        for ch in range(self.n_channels):
            bi = self.channel_y_ranks[ch]
            ch_label = self.channel_labels[ch]
            self.text_visual.add_batch_data(
                pos=[self.data_bounds[0], 0],
                text=ch_label,
                anchor=[+1.0, 0],
                data_bounds=self.data_bounds,
                box_index=bi,
            )
        self.canvas.update_visual(self.text_visual)

    # Public methods
    # -------------------------------------------------------------------------

    def _restrict_interval(self, interval):
        start, end = interval
        # Round the times to full samples to avoid subsampling shifts
        # in the traces.
        i = int(round(start * self.sample_rate))
        j = int(round(end * self.sample_rate))
        # Restrict the number of samples, around the center of the interval.
        max_samples = max(
            self.max_interval_values // max(self.n_channels, 1),
            int(round(self.interval_duration * self.sample_rate)),
        )
        n_samples = min(max(j - i, self.min_interval_samples), max_samples)
        if n_samples != j - i:
            i += (j - i - n_samples) // 2
            j = i + n_samples
        start, end = i / self.sample_rate, j / self.sample_rate
        # Restrict the interval to the boundaries of the traces.
        if start < 0:
            end += -start
            start = 0
        elif end >= self.duration:
            start -= end - self.duration
            end = self.duration
        start = np.clip(start, 0, end)
        end = np.clip(end, start, self.duration)
        assert 0 <= start < end <= self.duration
        return start, end

    def plot(self, update_traces=True, update_waveforms=True):
        if update_waveforms:
            # Load the traces in the interval.
            traces = self.traces(self._interval)
            # The waveform of a hovered spike is taken from the displayed traces.
            self._traces_data = traces.data

        if update_traces:
            logger.log(5, 'Redraw the entire trace view.')
            start, end = self._interval

            # Find the data bounds.
            if self.auto_scale or getattr(self, 'data_bounds', NDC) == NDC:
                ymin = np.quantile(traces.data, self.trace_quantile)
                ymax = np.quantile(traces.data, 1.0 - self.trace_quantile)
            else:
                ymin, ymax = self.data_bounds[1], self.data_bounds[3]
            self.data_bounds = (start, ymin, end, ymax)

            # Plot the traces.
            self._plot_traces(traces.data, color=traces.get('color', None))

            # Plot the labels.
            if self.do_show_labels:
                self._plot_labels(traces.data)

        if update_waveforms:
            self._plot_waveforms(traces.get('waveforms', []))

        self._update_hovered_spike_visual()
        self._update_axes()
        self.canvas.update()

    def set_interval(self, interval=None, *, navigation=None):
        """Display the traces and spikes in a given interval."""
        requested = interval is not None
        if interval is not None:
            self._short_isi_time = None
            self._jump_spike_time = None
        if interval is None:
            interval = self._interval
        interval = self._restrict_interval(interval)

        # Redraws have no navigation intent. Discrete moves withdraw old lookahead,
        # while continuous navigation can explicitly request a new directional hint.
        navigating = requested and (navigation is None or interval != self._interval)
        if navigating:
            self._navigation_serial += 1
            serial = self._navigation_serial
            emit('trace_navigation', self, interval, navigation, 'before', serial)

        try:
            if interval != self._interval:
                logger.log(5, 'Redraw the entire trace view.')
                # Other spikes come under the mouse cursor.
                self._end_spike_hover()
                self._interval = interval
                emit('is_busy', self, True)
                try:
                    self.plot(update_traces=True, update_waveforms=True)
                finally:
                    emit('is_busy', self, False)
                emit('time_range_selected', self, interval)
                self.update_status()
            else:
                self.plot(update_traces=False, update_waveforms=True)
        except Exception:
            if navigating:
                emit('trace_navigation', self, interval, navigation, 'failed', serial)
            raise
        if navigating:
            emit('trace_navigation', self, interval, navigation, 'after', serial)

    def _add_prefetch_action(self):
        if self._prefetch_available:
            self.actions.add(
                self.toggle_background_prefetch,
                name='Background prefetch',
                checkable=True,
                checked=False,
                show_shortcut=False,
                icon='f019',
                tooltip='Load the neighboring times in the background',
            )

    def _add_navigation_actions(self):
        """Add the actions that change the time interval."""
        # Their buttons come first: they are the most used ones.
        add = partial(self.actions.add, button_order=-1)
        add(
            self.go_to,
            prompt=True,
            prompt_default=lambda: str(self.time),
            icon='f017',
            tooltip='Go to a time…',
        )
        add(self.shift, prompt=True, icon='f362', tooltip='Move by a duration…')
        self.actions.separator()

        add(self.go_to_start, icon='f049', tooltip='Start of the recording')
        add(self.jump_left, icon='f04a', tooltip='Jump back')
        add(self.go_left, icon='f0d9', tooltip='Earlier')
        add(self.go_right, icon='f0da', tooltip='Later')
        add(self.jump_right, icon='f04e', tooltip='Jump forward')
        add(self.go_to_end, icon='f050', tooltip='End of the recording')
        self.actions.separator()

        add(self.widen, icon='f337+f067', tooltip='Show a longer time')
        add(self.narrow, icon='f337+f068', tooltip='Show a shorter time')
        self.actions.separator()

    def toggle_background_prefetch(self, checked):
        """Allow background lookahead for this view until the GUI is closed."""
        self.background_prefetch = bool(checked)
        emit('trace_prefetch_changed', self, self.background_prefetch)

    def on_select(self, cluster_ids=None, **kwargs):
        self._short_isi_time = None
        self._jump_spike_time = None
        # Do not leave the new selection's interval for a spike hovered before it.
        self._cancel_go_to_hovered_spike()
        self._end_spike_hover()
        self.cluster_ids = cluster_ids
        if not cluster_ids:
            return
        # Make sure we call again self.traces() when the cluster selection changes.
        self.set_interval()

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)
        self._add_prefetch_action()

        @connect(event='close_view', sender=self)
        def on_close_view(view, gui):
            # The other views stop highlighting the clicked spike.
            if self._clicked_spike_timer is not None:
                self._clicked_spike_timer.stop()
            if self._clicked_spike is not None:
                self._clicked_spike = None
                emit('spike_hovered', self, spike_id=None)
            unconnect(on_close_view)

        self.actions.add(
            self.toggle_show_labels,
            checkable=True,
            checked=self.do_show_labels,
            icon='f02b',
            tooltip='Show the channel labels',
        )
        if self._has_groups():
            self.actions.add(
                self.toggle_show_groups,
                checkable=True,
                checked=self.do_show_groups,
                show_shortcut=False,
                icon='f247',
                tooltip='Group the channels by shank and probe',
            )
        self.actions.add(
            self.toggle_highlighted_spikes,
            checkable=True,
            checked=self.show_all_spikes,
            icon='f0e7',
            tooltip='Color the spikes of all clusters, not only the selected ones',
        )
        self.actions.add(
            self.toggle_spike_blocks,
            checkable=True,
            checked=self.do_show_spike_blocks,
            show_shortcut=False,
            icon='f009',
            tooltip='Show the spikes as colored blocks behind the traces',
        )
        if self.hover_linked:
            self.actions.add(
                self.toggle_go_to_hovered_spike,
                checkable=True,
                checked=self.go_to_hovered_spike,
                show_shortcut=False,
                icon='f05b',
                tooltip='Go to the spike under the mouse in another view',
            )
            self.actions.add(
                self.toggle_zoom_to_hovered_channels,
                checkable=True,
                checked=self.zoom_to_hovered_channels,
                show_shortcut=False,
                icon='f689',
                tooltip='Center the channels of the cluster under the mouse in another view',
            )
        self.actions.add(
            self.toggle_auto_scale,
            checkable=True,
            checked=self.auto_scale,
            icon='f0d0',
            tooltip='Scale the traces automatically',
        )
        self._add_switch_origin_action()
        self._add_channel_sort_actions()
        self._add_trace_color_scheme_actions()
        self.actions.separator()

        self._add_navigation_actions()

        add = partial(self.actions.add, button_order=-1)
        add(self.go_to_previous_spike, icon='f0e7+f0d9', tooltip='Previous spike')
        add(self.go_to_next_spike, icon='f0e7+f0da', tooltip='Next spike')
        add(
            self.go_to_next_short_isi,
            icon='f7a5+f0da',
            tooltip='Next pair of spikes within the refractory period',
        )
        self.actions.separator()

        self.set_interval()

    @property
    def status(self):
        a, b = self._interval
        status = f'[{a:.2f}s - {b:.2f}s]. Color scheme: {self.color_scheme}.'
        if self._selection_box is not None and self._selection_box.corners is not None:
            cluster_ids = self._selection_box.cluster_ids
            n = len(cluster_ids)
            shown = ', '.join(map(str, cluster_ids[:10])) + (', …' if n > 10 else '')
            status += f' Box: {n} cluster{"" if n == 1 else "s"}{f" ({shown})" if n else ""}.'
            return status
        h = self._highlighted_spike()
        if h is not None and self._in_interval(h.spike_time):
            cluster_id = h.cluster_id
            if self.displayed_cluster is not None:
                # Not kept with the spike: a preview may start or end while it stays clicked.
                cluster_id = self.displayed_cluster(h.spike_id)
            cluster = f' (cluster {cluster_id})' if cluster_id is not None else ''
            status += f' Spike {h.spike_id:,}{cluster}.'
        return status

    # Origin
    # -------------------------------------------------------------------------

    @property
    def origin(self):
        """Whether to show the channels from top to bottom (`top` option, the default), or from
        bottom to top (`bottom`)."""
        return getattr(self.canvas.layout, 'origin', Stacked._origin)

    @origin.setter
    def origin(self, value):
        if value is None:
            return
        if self.canvas.layout:
            self.canvas.layout.origin = value
            self._update_group_visuals()
            if self._do_show_spike_blocks:
                self._draw_waveforms()
            self._refresh_hover_zoom()
        else:  # pragma: no cover
            logger.warning(
                'Could not set origin to %s because the layout instance was not initialized yet.',
                value,
            )

    def switch_origin(self):
        """Switch between top and bottom origin for the channels."""
        self.origin = 'bottom' if self.origin == 'top' else 'top'

    # Channel order
    # -------------------------------------------------------------------------

    def _compute_channel_y_ranks(self):
        return _channel_y_ranks(
            self.channel_positions,
            channel_sort=self._channel_sort,
            channel_shanks=self.channel_shanks,
            channel_probes=self.channel_probes,
        )

    @property
    def channel_sort(self):
        """Order of the channels: `shank_depth` (by probe and shank, then by depth, the default),
        `depth`, or `original` (by channel index)."""
        return self._channel_sort

    @channel_sort.setter
    def channel_sort(self, value):
        if value is None:
            return
        if value not in CHANNEL_SORTS:
            logger.warning(
                'Unknown channel order %r, expected one of %s.', value, ', '.join(CHANNEL_SORTS)
            )
            return
        changed = value != self._channel_sort
        self._channel_sort = value
        self._update_channel_sort_actions()
        if not changed:
            return
        logger.debug('Set channel order to %s.', value)
        self.channel_y_ranks = self._compute_channel_y_ranks()
        # The alternating shades follow the displayed order of the channels.
        self._update_trace_colors()
        self._update_group_visuals()
        self._refresh_hover_zoom()
        if getattr(self, '_interval', None) is not None:
            self.plot()

    def _add_switch_origin_action(self):
        self.actions.add(self.switch_origin, icon='f0dc', tooltip='Flip the channels upside down')

    def _add_channel_sort_actions(self):
        def _make_callback(channel_sort):
            def callback(checked):
                self.channel_sort = channel_sort

            return callback

        docstrings = {
            'shank_depth': 'Show the channels shank by shank, each shank ordered by depth.',
            'depth': 'Show the channels ordered by depth, whatever their shank.',
            'original': 'Show the channels in the order of the data.',
        }
        self.actions.add_view_submenu(
            'Channel order', icon='f0cb', tooltip='Choose the order of the channels'
        )
        for channel_sort, name in CHANNEL_SORTS.items():
            self.actions.add(
                _make_callback(channel_sort),
                name=name,
                alias=f'channel_sort_{channel_sort}',
                docstring=docstrings[channel_sort],
                checkable=True,
                checked=channel_sort == self.channel_sort,
                show_shortcut=False,
                view_submenu='Channel order',
            )

    def _update_channel_sort_actions(self):
        """Check the menu item of the current channel order only."""
        actions = getattr(self, 'actions', None)
        if actions is None:
            return
        for channel_sort, name in CHANNEL_SORTS.items():
            action = actions.get(name)
            if action is not None:
                action.setChecked(channel_sort == self._channel_sort)

    # Trace colors
    # -------------------------------------------------------------------------

    def _trace_color_scheme_available(self, value):
        """Whether the channel information of a trace color scheme is known."""
        if value == 'shank':
            return self.channel_shanks is not None
        if value == 'probe':
            return self.channel_probes is not None
        return value in TRACE_COLOR_SCHEMES

    def _update_trace_colors(self):
        """Upload the color of every channel's trace to the GPU."""
        visual = getattr(self, 'trace_visual', None)
        if visual is None or visual.program is None:  # pragma: no cover
            return
        colors = _trace_colors(
            self.channel_positions,
            trace_color_scheme=self._trace_color_scheme,
            channel_shanks=self.channel_shanks,
            channel_probes=self.channel_probes,
            channel_y_ranks=self.channel_y_ranks,
            # The traces are not dimmed when no waveform is drawn over them.
            brightness=1.0 if self._do_show_spike_blocks else self.trace_color_brightness,
        )
        # A texture needs at least one texel, even without channels.
        if len(colors) == 0:
            colors = np.zeros((1, 3))
        texture = add_alpha(colors, alpha=1.0)[np.newaxis, ...].astype(np.float32)
        visual.program['u_trace_colors'] = texture
        visual.program['u_n_trace_colors'] = float(texture.shape[1])

    @property
    def trace_color_scheme(self):
        """Colors of the traces: `depth` (a gradient along the depth of the channels, the
        default), `shank`, `probe`, `alternating`, `grey` or `white`."""
        return self._trace_color_scheme

    @trace_color_scheme.setter
    def trace_color_scheme(self, value):
        if value is None:
            return
        if not self._trace_color_scheme_available(value):
            # A scheme saved with another dataset may need shank or probe indices that this
            # one does not have.
            logger.debug(
                'Trace color scheme %r is not available, expected one of %s.',
                value,
                ', '.join(s for s in TRACE_COLOR_SCHEMES if self._trace_color_scheme_available(s)),
            )
            return
        changed = value != self._trace_color_scheme
        self._trace_color_scheme = value
        self._update_trace_color_scheme_actions()
        if not changed:
            return
        logger.debug('Set trace color scheme to %s.', value)
        self._update_trace_colors()
        if getattr(self, 'canvas', None) is not None:
            self.canvas.update()

    def _add_trace_color_scheme_actions(self):
        def _make_callback(scheme):
            def callback(checked):
                self.trace_color_scheme = scheme

            return callback

        docstrings = {
            'depth': 'Color the traces with a gradient from the deepest channel to the most '
            'superficial one.',
            'shank': 'Give the traces of every shank their own color.',
            'probe': 'Give the traces of every probe their own color.',
            'alternating': 'Alternate two shades of grey from one channel to the next.',
            'grey': 'Show every trace in grey.',
            'white': 'Show every trace in white.',
        }
        self.actions.add_view_submenu(
            'Trace colors', icon='f1fc', tooltip='Choose the colors of the traces'
        )
        for scheme, name in TRACE_COLOR_SCHEMES.items():
            if not self._trace_color_scheme_available(scheme):
                continue
            self.actions.add(
                _make_callback(scheme),
                name=name,
                alias=f'trace_color_{scheme}',
                docstring=docstrings[scheme],
                checkable=True,
                checked=scheme == self.trace_color_scheme,
                show_shortcut=False,
                view_submenu='Trace colors',
            )

    def _update_trace_color_scheme_actions(self):
        """Check the menu item of the current trace color scheme only."""
        actions = getattr(self, 'actions', None)
        if actions is None:
            return
        for scheme, name in TRACE_COLOR_SCHEMES.items():
            action = actions.get(name)
            if action is not None:
                action.setChecked(scheme == self._trace_color_scheme)

    # Navigation
    # -------------------------------------------------------------------------

    @property
    def time(self):
        """Time at the center of the window."""
        return sum(self._interval) * 0.5

    @property
    def interval(self):
        """Interval as `(tmin, tmax)`."""
        return self._interval

    @interval.setter
    def interval(self, value):
        self.set_interval(value)

    @property
    def half_duration(self):
        """Half of the duration of the current interval."""
        if self._interval is not None:
            a, b = self._interval
            return (b - a) * 0.5
        else:
            return self.interval_duration * 0.5

    def go_to(self, time):
        """Go to a specific time (in seconds)."""
        half_dur = self.half_duration
        self.set_interval((time - half_dur, time + half_dur))

    def shift(self, delay):
        """Shift the interval by a given delay (in seconds)."""
        self.go_to(self.time + delay)

    def go_to_start(self):
        """Go to the start of the recording."""
        self.go_to(0)

    def go_to_end(self):
        """Go to end of the recording."""
        self.go_to(self.duration)

    def go_right(self):
        """Go to right."""
        start, end = self._interval
        delay = (end - start) * 0.1
        self._scroll(delay)

    def go_left(self):
        """Go to left."""
        start, end = self._interval
        delay = (end - start) * 0.1
        self._scroll(-delay)

    def _scroll(self, delay):
        if delay:
            start, end = self._interval
            self.set_interval((start + delay, end + delay), navigation=1 if delay > 0 else -1)

    def jump_right(self):
        """Jump to right."""
        delay = self.duration * 0.1
        self.shift(delay)

    def jump_left(self):
        """Jump to left."""
        delay = self.duration * 0.1
        self.shift(-delay)

    def _jump_to_spike(self, delta=+1):
        """Jump to next or previous spike from the selected clusters."""
        spike_times = self.get_spike_times()
        if spike_times is not None and len(spike_times):
            n = len(spike_times)
            # Near the recording edges the display center is clipped: continue from the
            # spike last jumped to.
            time = self._jump_spike_time
            if time is None:
                time = self.time
                # The ends of the interval are rounded to samples, so a spike at the center
                # can be up to half a sample away from it.
                tolerance = 0.5 * self.dt * (1 + 1e-6)
                k = np.searchsorted(spike_times, time - tolerance)
                if k < n and spike_times[k] <= time + tolerance:
                    time = spike_times[k]
            if delta > 0:
                ind = np.searchsorted(spike_times, time, side='right') + delta - 1
            else:
                ind = np.searchsorted(spike_times, time, side='left') + delta
            time = spike_times[ind % n]
            self.go_to(time)
            self._jump_spike_time = time

    def go_to_next_spike(
        self,
    ):
        """Jump to the next spike from the first selected cluster."""
        self._jump_to_spike(+1)

    def go_to_previous_spike(
        self,
    ):
        """Jump to the previous spike from the first selected cluster."""
        self._jump_to_spike(-1)

    def go_to_next_short_isi(self):
        """Jump to the next short-ISI pair in the first selected cluster.

        Use the first open CorrelogramView's refractory period. Jump to the first
        spike of a pair with a strictly shorter interval, wrapping at the end.
        """
        correlogram = self.gui.get_view('CorrelogramView') if self.gui is not None else None
        if correlogram is None:
            logger.info('Open a CorrelogramView to choose the refractory period.')
            return
        period = correlogram.refractory_period
        # Near the recording edges the display center is clipped. Continue from
        # the requested spike, not that clipped center, to avoid repeating it.
        start = self._short_isi_time if self._short_isi_period == period else None
        spike_times = self.get_spike_times() if self.get_spike_times is not None else None
        time = _next_short_isi(
            spike_times, self.time if start is None else start, period, self.sample_rate
        )
        if time is None:
            logger.info(
                'No spike pair is shorter than the refractory period in the selected cluster.'
            )
            return
        self.go_to(time)
        self._short_isi_time = time
        self._short_isi_period = period

    def toggle_highlighted_spikes(self, checked):
        """Toggle between showing all spikes or selected spikes."""
        self.show_all_spikes = checked
        self.set_interval()

    def widen(self):
        """Increase the interval size."""
        t, h = self.time, self.half_duration
        h *= self.scaling_coeff_x
        # At the longest interval, do not load the same duration again.
        start, end = self._restrict_interval((t - h, t + h))
        if round((end - start) * self.sample_rate) != round(
            2 * self.half_duration * self.sample_rate
        ):
            # Changing the duration does not leave the spike last jumped to.
            spike_time = self._jump_spike_time
            self.set_interval((t - h, t + h))
            self._jump_spike_time = spike_time

    def narrow(self):
        """Decrease the interval size."""
        t, h = self.time, self.half_duration
        h /= self.scaling_coeff_x
        spike_time = self._jump_spike_time
        self.set_interval((t - h, t + h))
        self._jump_spike_time = spike_time

    # Spike hovered in another view
    # -------------------------------------------------------------------------

    def set_hovered_spike(self, spike_id=None, spike_time=None, channel_ids=None, cluster_id=None):
        """Emphasize a spike hovered in another view, such as a point of the Feature View or a
        waveform of the Waveform View, or stop with `spike_id=None`.

        The spike occurs at `spike_time`, in seconds. Its waveform on the channels
        `channel_ids`, taken from the displayed traces, is drawn over them in
        `hovered_spike_color`, in front of a band of `hovered_spike_band_color` across every
        channel, and the status bar names the spike and its cluster `cluster_id`. When its
        waveform is not entirely on screen along the time axis, because the spike is outside
        the loaded interval or because of the pan and zoom, and `go_to_hovered_spike` is on,
        the view centers on it, at the same zoom, once it has stayed hovered for
        `go_to_hovered_spike_delay` seconds. Nothing happens while the view is hidden.

        """
        hovered = None
        if (
            spike_id is not None
            and spike_time is not None
            and not self._closed
            and getattr(self, '_dock_visible', True)
            and getattr(self, 'hover_visual', None) is not None
        ):
            channel_ids = np.asarray(
                channel_ids if channel_ids is not None else (), dtype=np.int64
            ).ravel()
            channel_ids = channel_ids[(channel_ids >= 0) & (channel_ids < self.n_channels)]
            hovered = Bunch(
                spike_id=int(spike_id),
                spike_time=float(spike_time),
                channel_ids=channel_ids,
                cluster_id=None if cluster_id is None else int(cluster_id),
            )
        self._cancel_go_to_hovered_spike()
        if hovered is None and self._hovered_spike is None:
            return
        self._hovered_spike = hovered
        self._update_hovered_spike_visual()
        self.canvas.update()
        self.update_status()
        if (
            hovered is None
            or not self.go_to_hovered_spike
            or self._is_on_screen(hovered.spike_time)
        ):
            return
        if self.go_to_hovered_spike_delay <= 0:
            self._go_to_hovered_spike()
            return
        if self._go_to_hovered_timer is None:
            self._go_to_hovered_timer = QTimer()
            self._go_to_hovered_timer.setSingleShot(True)
            self._go_to_hovered_timer.timeout.connect(self._go_to_hovered_spike)
        self._go_to_hovered_timer.start(int(1000 * self.go_to_hovered_spike_delay))

    def toggle_go_to_hovered_spike(self, checked):
        """Go to the spike hovered in another view when it is off screen."""
        self.go_to_hovered_spike = bool(checked)
        if not checked:
            self._cancel_go_to_hovered_spike()

    def _in_interval(self, time):
        return self._interval is not None and self._interval[0] <= time < self._interval[1]

    def _uncovered_left(self):
        """Return the left edge of the traces that are not behind the margin with the group
        labels nor the channel labels, whose background is opaque, from -1 (left edge of the
        view) to 1 (right edge)."""
        covered = self._group_margin_width
        if self.do_show_labels:
            covered += self._text_width(self.text_visual, self.channel_labels)
        left = -1 + 2 * covered / max(self.canvas.get_size()[0], 1)
        # In a view so narrow that the labels take it all, behind the margin is better.
        return left if left < 0.8 else -1.0

    def _visible_times(self):
        """Return the times at the left and right of the view: the part of the interval on
        screen at the current pan and zoom, right of the labels."""
        x0, _, x1, _ = self.canvas.panzoom.get_range()
        x0 += (self._uncovered_left() + 1) / self.canvas.panzoom.zoom[0]
        a, b = self._interval
        return tuple(a + 0.5 * (np.clip(x, -1, 1) + 1) * (b - a) for x in (x0, x1))

    def _is_on_screen(self, spike_time):
        """Whether the waveform of a spike is entirely on screen along the time axis, or the
        middle of it when the view is zoomed in on less than twice its duration."""
        if self._interval is None:
            return False
        t0, t1 = self._visible_times()
        half = min(0.5 * self.hovered_waveform_duration, 0.25 * (t1 - t0))
        # The waveform is cut at the start and end of the recording.
        first, last = max(spike_time - half, 0), min(spike_time + half, self.duration)
        # Times are rounded to samples.
        eps = 1e-3 * self.dt
        return t0 - eps <= first and last <= t1 + eps

    def _center_on_screen(self, time):
        """Center the view on a time, at the current zoom, loading the traces around it, or as
        near to the center as possible at the start and end of the recording. In a narrow view,
        the center is the one of the part right of the labels."""
        left = self._uncovered_left()
        offset = (0.5 * (left + 1) if left > -0.5 else 0.0) / self.canvas.panzoom.zoom[0]
        half = self.half_duration
        center = time - offset * half
        if self._restrict_interval((center - half, center + half)) != self._interval:
            self.go_to(center)
        # The view may show another part of the interval than its middle.
        a, b = self._interval
        panzoom = self.canvas.panzoom
        panzoom.pan = (offset + 1 - 2 * (time - a) / (b - a), panzoom.pan[1])

    def _cancel_go_to_hovered_spike(self):
        if self._go_to_hovered_timer is not None:
            self._go_to_hovered_timer.stop()

    def _go_to_hovered_spike(self):
        """Center the view on the hovered spike, if it is still hovered and off screen."""
        h = self._hovered_spike
        if (
            h is None
            or self._closed
            or not self.go_to_hovered_spike
            or not getattr(self, '_dock_visible', True)
            or self._is_on_screen(h.spike_time)
        ):
            return
        self._center_on_screen(h.spike_time)

    def _highlighted_spike(self):
        """Return the spike to highlight: the one under the mouse cursor in this view, else the
        one hovered in another view, else the clicked one, or None."""
        if self._hovered_spike_id is not None and self._spike_under_mouse is not None:
            return self._spike_under_mouse
        return self._hovered_spike if self._hovered_spike is not None else self._clicked_spike

    def _n_samples_waveform(self):
        """Number of samples of the waveform of a spike, before and in total."""
        ns = max(2, int(round(self.hovered_waveform_duration * self.sample_rate)))
        return ns // 2, ns

    def _spike_samples(self, spike_times):
        """Return the samples of spikes in the displayed traces, some possibly outside."""
        s0 = int(round(self._interval[0] * self.sample_rate))
        return np.round(np.asarray(spike_times) * self.sample_rate).astype(np.int64) - s0

    def _waveform_samples(self, h):
        """Return the samples `(i0, i1)` of a spike's waveform in the displayed traces, or None.
        The waveform is centered on the spike, as the spike waveforms drawn over the traces, and
        cut at the edges of the interval."""
        data = self._traces_data
        if h is None or data is None or not self._in_interval(h.spike_time):
            return None
        k, ns = self._n_samples_waveform()
        s = int(self._spike_samples(h.spike_time))
        i0, i1 = max(s - k, 0), min(s - k + ns, len(data))
        return (i0, i1) if i1 - i0 >= 2 else None

    def _hovered_spike_samples(self):
        """Return the samples of the waveform of the highlighted spike, or None."""
        return self._waveform_samples(self._highlighted_spike())

    def _update_hovered_spike_visual(self):
        """Draw the waveforms of the spikes in the selection box, or the waveform of the
        highlighted spike and its band, or hide them."""
        band, wave = getattr(self, 'hover_band_visual', None), getattr(self, 'hover_visual', None)
        if band is None or wave is None:
            return
        db = getattr(self, 'data_bounds', None)
        box = self._selection_box
        if box is not None and box.corners is not None:
            band.hide()
            self._draw_highlighted_waveforms(box.spikes)
            return
        h = self._highlighted_spike()
        samples = self._hovered_spike_samples()
        if samples is None or db is None:
            band.hide()
            wave.hide()
            return
        self._draw_highlighted_waveforms([h])
        # The mouse cursor shows where a spike hovered in this view is.
        if h is self._spike_under_mouse and self._hovered_spike_id is not None:
            band.hide()
            return
        i0, i1 = samples
        t0 = self._interval[0]
        x0, x1 = t0 + i0 * self.dt, t0 + (i1 - 1) * self.dt
        # A waveform of a millisecond is a few pixels wide in an interval of a quarter second:
        # the band is at least `hovered_spike_band_width` pixels wide, at the current zoom.
        x0, x1 = self._band_x(x0, x1, h.spike_time)
        # Not `canvas.update_visual()`, which would set the channel of every vertex: the band
        # is outside the channels' layout.
        band.set_data(
            pos=np.array([[x0, -1.0], [x1, -1.0], [x0, 1.0], [x1, 1.0]]),
            color=self.hovered_spike_band_color,
            data_bounds=(db[0], -1.0, db[2], 1.0),
        )
        band.show()

    def _draw_highlighted_waveforms(self, spikes):
        """Draw the waveforms of some spikes, taken from the displayed traces, over the others."""
        wave = self.hover_visual
        wave.reset_batch()
        empty = True
        for h in spikes:
            samples = self._waveform_samples(h)
            if samples is None or not len(h.channel_ids):
                continue
            i0, i1 = samples
            n_samples, n_channels = i1 - i0, len(h.channel_ids)
            t = np.tile(self._interval[0] + self.dt * np.arange(i0, i1), (n_channels, 1))
            y = np.asarray(self._traces_data[i0:i1, h.channel_ids], dtype=np.float64).T
            ranks = self.channel_y_ranks[h.channel_ids]
            wave.add_batch_data(
                box_index=np.repeat(ranks[:, np.newaxis], n_samples, axis=0),
                x=t,
                y=y,
                color=self.hovered_spike_color,
                data_bounds=self.data_bounds,
            )
            empty = False
        if empty:
            wave.hide()
            return
        self.canvas.update_visual(wave)
        wave.show()

    # Spikes under the mouse cursor
    # -------------------------------------------------------------------------

    def _spikes_between(self, t0, t1):
        """Return the spikes that can be hovered and selected between two times, a Bunch with
        `spike_ids`, `spike_times` and `spike_clusters`."""
        t0, t1 = max(t0, self._interval[0]), min(t1, self._interval[1])
        if self.all_spikes is not None:
            return self.all_spikes(t0, t1)
        waves = [
            (w.spike_id, w.start_time + self.dt * (len(w.data) // 2), w.spike_cluster)
            for w in self._displayed_waveforms
        ]
        waves = [w for w in waves if t0 <= w[1] <= t1]
        ids, times, clusters = zip(*waves) if waves else ((), (), ())
        return Bunch(
            spike_ids=np.array(ids, dtype=np.int64),
            spike_times=np.array(times, dtype=np.float64),
            spike_clusters=np.array(clusters, dtype=np.int64),
        )

    def _channels_of_cluster(self, cluster_id):
        """Return the channels of the waveforms of a cluster and their relative amplitudes."""
        channel_ids, amplitudes = (), None
        if self.cluster_channels is not None:
            channel_ids, amplitudes = self.cluster_channels(cluster_id)
        else:
            for w in self._displayed_waveforms:
                if w.spike_cluster == cluster_id:
                    channel_ids, amplitudes = w.channel_ids, w.get('channel_amps', None)
                    break
        channel_ids = np.asarray(channel_ids, dtype=np.int64).ravel()
        if amplitudes is None or len(amplitudes) != len(channel_ids):
            amplitudes = np.ones(len(channel_ids))
        return channel_ids, np.asarray(amplitudes, dtype=np.float64).ravel()

    def _channel_transform(self, channel_ids):
        """Return the center and the half height of the boxes of channels, before zoom, between
        which the traces go from the middle to the top of the data bounds."""
        ranks = self.channel_y_ranks[channel_ids]
        centers = sum(self._group_extent(ranks, 1)) / 2
        return centers, self.scaling * 0.95 / self.n_channels

    def _spike_at(self, pos, cluster_filter=None):
        """Return the spike under a mouse position, a Bunch with `spike_id`, `spike_time`,
        `channel_ids`, `cluster_id` and `channel_id`, the channel under the cursor, or None.

        A spike is under the cursor when its waveform passes within `hover_distance` pixels of
        it, or when the cursor is in its block (see `toggle_spike_blocks`). The displayed spikes
        are found first. Among spikes equally near, such as overlapping ones, the spike of the
        cluster with the highest relative amplitude on that channel is chosen. `cluster_filter`, a
        function `cluster_id => bool`, leaves out the spikes of some clusters.

        """
        data, db = self._traces_data, getattr(self, 'data_bounds', None)
        if data is None or db is None or self._interval is None:
            return None
        mouse = np.asarray(self.canvas.window_to_ndc(pos), dtype=np.float64).ravel()[:2]
        scale = self._hover_pixel_scale()
        if not (scale > 0).all():
            return None
        # Seconds per pixel.
        spp = 0.5 * (db[2] - db[0]) / scale[0]
        time = db[0] + 0.5 * (mouse[0] + 1) * (db[2] - db[0])
        margin = self.hover_distance * spp + self.hovered_waveform_duration
        spikes = self._spikes_between(time - margin, time + margin)
        order = np.argsort(np.abs(spikes.spike_times - time), kind='stable')
        if cluster_filter is not None:
            kept = [c for c in np.unique(spikes.spike_clusters) if cluster_filter(int(c))]
            order = order[np.isin(spikes.spike_clusters[order], kept)]
        displayed = {w.spike_id for w in self._drawn_waveforms()}
        channels = {}
        best = None
        for i in order[: self.max_hover_candidates]:
            spike_id, cluster_id = int(spikes.spike_ids[i]), int(spikes.spike_clusters[i])
            if cluster_id not in channels:
                channel_ids, amplitudes = self._channels_of_cluster(cluster_id)
                channels[cluster_id] = (
                    channel_ids,
                    amplitudes,
                    *self._channel_transform(channel_ids),
                )
            channel_ids, amplitudes, centers, half = channels[cluster_id]
            h = Bunch(
                spike_id=spike_id,
                spike_time=float(spikes.spike_times[i]),
                channel_ids=channel_ids,
                cluster_id=cluster_id,
            )
            samples = self._waveform_samples(h)
            if samples is None or not len(channel_ids):
                continue
            i0, i1 = samples
            # The waveform in pixels, relative to the cursor.
            x = (self._interval[0] + self.dt * np.arange(i0, i1) - time) / spp
            y = np.asarray(data[i0:i1, channel_ids], dtype=np.float64)
            y = centers + half * (2 * (y - db[1]) / ((db[3] - db[1]) or 1.0) - 1)
            distance = _polyline_distance(x, (y - mouse[1]) * scale[1])
            is_displayed = spike_id in displayed
            if is_displayed and self._do_show_spike_blocks:
                t0, t1 = time + x[0] * spp, time + x[-1] * spp
                t0, t1 = self._band_x(t0, t1, 0.5 * (t0 + t1), self.spike_block_min_width)
                low, high = self._group_extent(self.channel_y_ranks[channel_ids], 1)
                if t0 <= time <= t1:
                    distance[(low <= mouse[1]) & (mouse[1] <= high)] = 0
            cost = distance + self.hover_distance * (1 - amplitudes)
            cost[distance > self.hover_distance] = np.inf
            j = int(np.argmin(cost))
            if not np.isfinite(cost[j]):
                continue
            key = (not is_displayed, cost[j])
            if best is None or key < best[0]:
                h.channel_id = int(channel_ids[j])
                best = (key, h)
        return None if best is None else best[1]

    def _hover_target(self, pos):
        h = self._spike_at(pos)
        if h is None:
            return None
        self._spike_under_mouse = h
        return h.spike_id, f'spike {h.spike_id:,}', self.hovered_spike_color

    def _on_own_spike_hovered(self):
        self._update_hovered_spike_visual()
        if not self._closed:
            self.canvas.update()
            self.update_status()

    def _end_spike_hover(self):
        hovered = self._hovered_spike_id is not None
        super()._end_spike_hover()
        # The other views go back to the clicked spike.
        if hovered:
            self.send_clicked_spike()

    # Clicked spike
    # -------------------------------------------------------------------------

    @property
    def clicked_spike_id(self):
        """The clicked spike, which stays highlighted in every view, or None."""
        return None if self._clicked_spike is None else self._clicked_spike.spike_id

    def _set_clicked_spike(self, h):
        if h is None and self._clicked_spike is None:
            return
        self._clicked_spike = h
        self._on_own_spike_hovered()
        if h is not None:
            self.send_clicked_spike()
            return
        if self._clicked_spike_timer is not None:
            self._clicked_spike_timer.stop()
        emit('spike_hovered', self, spike_id=None)

    def clear_clicked_spike(self):
        """Stop highlighting the clicked spike in every view."""
        self._set_clicked_spike(None)

    def send_clicked_spike(self):
        """Highlight the clicked spike, if any, in the other views, once they have handled the
        current event: they stop highlighting spikes when they plot a new selection, or when a
        spike is no longer hovered."""
        if self._clicked_spike is None or self._closed:
            return
        if self._clicked_spike_timer is None:
            self._clicked_spike_timer = QTimer()
            self._clicked_spike_timer.setSingleShot(True)
            self._clicked_spike_timer.timeout.connect(self._send_clicked_spike)
        self._clicked_spike_timer.start(0)

    def _send_clicked_spike(self):
        # A spike hovered meanwhile comes first.
        if (
            self._clicked_spike is not None
            and not self._closed
            and self._hovered_spike_id is None
            and self._hovered_spike is None
        ):
            emit('spike_hovered', self, spike_id=self._clicked_spike.spike_id)

    # Selection box
    # -------------------------------------------------------------------------

    def _spikes_in_box(self, corners):
        """Return the spikes in a box, given two opposite corners in canvas coordinates before
        zoom: a list of Bunch as in `_spike_at()`, and the sorted list of their clusters.

        A spike is in the box when its time is, and when its waveform on the best channel of its
        cluster passes through the box. The waveforms spread over many channels: the other
        channels would add clusters whose spikes are centered outside the box.

        """
        data, db = self._traces_data, getattr(self, 'data_bounds', None)
        if data is None or db is None or not len(data):
            return [], []
        (x0, y0), (x1, y1) = np.min(corners, axis=0), np.max(corners, axis=0)
        t0, t1 = (db[0] + 0.5 * (x + 1) * (db[2] - db[0]) for x in (x0, x1))
        spikes = self._spikes_between(t0, t1)
        k, ns = self._n_samples_waveform()
        offsets = np.arange(-k, ns - k)
        # The samples in the box, and the ones around them.
        first, last = (int(s) for s in self._spike_samples([t0, t1]))
        out, cluster_ids = [], []
        for cluster_id in np.unique(spikes.spike_clusters):
            if not self._can_ctrl_select(int(cluster_id)):
                continue
            channel_ids, amplitudes = self._channels_of_cluster(cluster_id)
            if not len(channel_ids):
                continue
            channel_id = int(channel_ids[np.argmax(amplitudes)])
            center, half = self._channel_transform(channel_id)
            # The bottom and top of the box in the units of the traces.
            low, high = (
                db[1] + 0.5 * ((y - center) / half + 1) * (db[3] - db[1]) for y in (y0, y1)
            )
            index = np.flatnonzero(spikes.spike_clusters == cluster_id)
            samples = self._spike_samples(spikes.spike_times[index])[:, np.newaxis] + offsets
            valid = (samples >= max(first - 1, 0)) & (samples <= min(last + 1, len(data) - 1))
            values = np.asarray(data[:, channel_id])[np.clip(samples, 0, len(data) - 1)]
            bottom = np.where(valid, values, np.inf).min(axis=1)
            top = np.where(valid, values, -np.inf).max(axis=1)
            index = index[(bottom <= high) & (top >= low)]
            if not len(index):
                continue
            cluster_ids.append(int(cluster_id))
            out.extend(
                Bunch(
                    spike_id=int(spikes.spike_ids[i]),
                    spike_time=float(spikes.spike_times[i]),
                    channel_ids=channel_ids,
                    cluster_id=int(cluster_id),
                    channel_id=channel_id,
                )
                for i in index
            )
        return out, cluster_ids

    def _drag_selection_box(self, pos):
        """Draw the selection box up to a mouse position, and highlight the spikes in it."""
        box = self._selection_box
        if np.abs(np.subtract(pos, self._press_pos)).max() < self.selection_box_min_drag:
            # Dragging back to the start cancels the box.
            box.corners, box.spikes, box.cluster_ids = None, [], []
        else:
            end = np.asarray(self.canvas.window_to_ndc(pos), dtype=np.float64).ravel()[:2]
            box.corners = np.array([box.origin, end])
            spikes, box.cluster_ids = self._spikes_in_box(box.corners)
            box.spikes = spikes[: self.selection_box_max_waveforms]
        self._update_selection_box_visual()
        self._update_hovered_spike_visual()
        self.canvas.update()
        self.update_status()

    def _end_selection_box(self):
        """Remove the selection box, and return it if there was one."""
        box, self._selection_box = self._selection_box, None
        if box is None or box.corners is None:
            return None
        self._update_selection_box_visual()
        self._update_hovered_spike_visual()
        self.canvas.update()
        self.update_status()
        return box

    def _update_selection_box_visual(self):
        """Draw the selection box, or hide it."""
        visual, box = self.selection_box_visual, self._selection_box
        if box is None or box.corners is None:
            visual.hide()
            return
        (x0, y0), (x1, y1) = box.corners.min(axis=0), box.corners.max(axis=0)
        # The outline is one pixel wide at the current zoom.
        px, py = 1.0 / self._hover_pixel_scale()
        rectangles = [
            (x0, x1, y0, y1),
            (x0, x1, y0, y0 + py),
            (x0, x1, y1 - py, y1),
            (x0, x0 + px, y0, y1),
            (x1 - px, x1, y0, y1),
        ]
        pos = [
            p
            for a, b, c, d in rectangles
            for p in ((a, c), (b, c), (a, d), (a, d), (b, c), (b, d))
        ]
        color = [self.selection_box_fill_color] * 6 + [self.selection_box_color] * (len(pos) - 6)
        visual.set_data(pos=np.array(pos), color=np.array(color))
        visual.show()

    # Channels hovered in another view
    # -------------------------------------------------------------------------

    def set_hovered_channels(self, channel_ids=None):
        """Center vertically the channels of the clusters hovered in another view, such as
        their best channels, or go back with `channel_ids=None`.

        The zoom does not change. With several channels, the middle of them is centered, or the
        first one when they do not all fit in the view. The view pans after
        `zoom_to_hovered_channels_delay` seconds, and `zoom_back_delay` seconds after the
        channels are no longer hovered it goes back to the previous vertical position, unless
        the user has panned or zoomed vertically meanwhile. The time axis does not change.
        Nothing happens while `zoom_to_hovered_channels` is off or the view is hidden.

        """
        channels = None
        if (
            channel_ids is not None
            and self.zoom_to_hovered_channels
            and not self._closed
            and getattr(self, '_dock_visible', True)
            and getattr(self, 'hover_visual', None) is not None
        ):
            channels = tuple(int(c) for c in channel_ids if 0 <= c < self.n_channels) or None
        if channels == self._hovered_channels:
            return
        self._hovered_channels = channels
        delay = self.zoom_back_delay if channels is None else self.zoom_to_hovered_channels_delay
        if delay <= 0:
            self._update_hover_zoom()
            return
        if self._hover_zoom_timer is None:
            self._hover_zoom_timer = QTimer()
            self._hover_zoom_timer.setSingleShot(True)
            self._hover_zoom_timer.timeout.connect(self._update_hover_zoom)
        self._hover_zoom_timer.start(int(1000 * delay))

    def toggle_zoom_to_hovered_channels(self, checked):
        """Center, at the current zoom, the channels of the clusters hovered in the Waveform,
        Feature or Cluster Scatter View."""
        self.zoom_to_hovered_channels = bool(checked)
        if not checked:
            self._hovered_channels = None
            self._update_hover_zoom()

    def _refresh_hover_zoom(self):
        """Follow the hovered channels after a change of their boxes."""
        if self._hover_zoom is not None and self._hovered_channels is not None:
            self._update_hover_zoom()

    def _update_hover_zoom(self):
        """Center the hovered channels, or go back to the vertical pan and zoom before them."""
        if self._hover_zoom_timer is not None:
            self._hover_zoom_timer.stop()
        if self._closed:
            return
        previous = self._hover_zoom
        current = self._vertical_pan_zoom()
        # A pan or zoom by the user while centered on the hovered channels takes over.
        changed = previous is not None and not np.allclose(current, previous.zoomed)
        if self._hovered_channels is None:
            self._hover_zoom = None
            if previous is not None and not changed:
                self._set_vertical_pan_zoom(*previous.initial)
            return
        ranks = self.channel_y_ranks[list(self._hovered_channels)]
        centers = [sum(self._group_extent(int(rank), 1)) / 2 for rank in ranks]
        zoom = current[1]
        low, high = min(centers), max(centers)
        # The view is 2 / zoom high: channels further apart cannot all be shown.
        center = 0.5 * (low + high) if high - low < 2.0 / zoom else centers[0]
        self._set_vertical_pan_zoom(-center, zoom)
        self._hover_zoom = Bunch(
            initial=current if previous is None or changed else previous.initial,
            zoomed=self._vertical_pan_zoom(),
        )

    def _vertical_pan_zoom(self):
        panzoom = self.canvas.panzoom
        return float(panzoom.pan[1]), float(panzoom.zoom[1])

    def _set_vertical_pan_zoom(self, pan, zoom):
        panzoom = self.canvas.panzoom
        panzoom.set_pan_zoom(
            pan=np.array([panzoom.pan[0], pan], dtype=np.float64),
            zoom=np.array([panzoom.zoom[0], zoom], dtype=np.float64),
        )
        panzoom.emit_update_events()

    # Misc
    # -------------------------------------------------------------------------

    def toggle_show_labels(self, checked):
        """Toggle the display of the channel ids."""
        logger.debug('Set show labels to %s.', checked)
        self.do_show_labels = checked
        self.text_visual.toggle()
        self.canvas.update()

    def toggle_auto_scale(self, checked):
        """Toggle automatic scaling of the traces."""
        logger.debug('Set auto scale to %s.', checked)
        self.auto_scale = checked

    def update_color(self):
        """Update the view when the color scheme changes."""
        self.plot(update_traces=False, update_waveforms=True)

    # Scaling
    # -------------------------------------------------------------------------

    @property
    def scaling(self):
        """Scaling of the channel boxes."""
        return self.stacked._box_scaling[1]

    @scaling.setter
    def scaling(self, value):
        self.stacked._box_scaling = (self.stacked._box_scaling[0], value)

    def _get_scaling_value(self):
        return self.scaling

    def _set_scaling_value(self, value):
        self.scaling = value
        self.stacked.update()

    # Spike selection
    # -------------------------------------------------------------------------

    def _nearest_displayed_spike(self, pos, channel_id):
        """Return the displayed spike nearest in time to a mouse position on a channel, as in
        `_spike_at()`, or None."""
        wt = [
            w
            for w in self._waveform_times
            if w[3] is not None and channel_id in w[3] and self._can_ctrl_select(int(w[2]))
        ]
        if not wt:
            return None
        mouse_pos = self.canvas.panzoom.window_to_ndc(pos)
        mouse_time = Range(NDC, self.data_bounds).apply(mouse_pos)[0][0]
        start_time, spike_id, cluster_id, channel_ids = min(
            wt, key=lambda w: abs(w[0] - mouse_time)
        )
        return Bunch(
            spike_id=int(spike_id),
            spike_time=float(start_time) + self._n_samples_waveform()[0] * self.dt,
            channel_ids=np.asarray(channel_ids, dtype=np.int64),
            cluster_id=int(cluster_id),
            channel_id=channel_id,
        )

    def _channel_at(self, pos):
        """Return the channel whose box is nearest to a mouse position."""
        box_id, _ = self.canvas.stacked.box_map(pos)
        return int(np.nonzero(self.channel_y_ranks == box_id)[0][0])

    def on_mouse_press(self, e):
        """Start drawing a selection box with `Ctrl+left drag`. Any other button cancels it."""
        self._end_selection_box()
        self._press_pos = np.asarray(e.pos, dtype=np.float64)
        self._press_button = e.button
        if e.button == 'Left' and e.modifiers in (('Control',), ('Shift', 'Control')):
            origin = np.asarray(self.canvas.window_to_ndc(e.pos), dtype=np.float64)
            self._selection_box = Bunch(
                origin=origin.ravel()[:2],
                add='Shift' in e.modifiers,
                corners=None,
                spikes=[],
                cluster_ids=[],
            )

    def on_mouse_move(self, e):
        """Draw the selection box, or highlight the spike under the mouse cursor."""
        if self._selection_box is not None and e.button == 'Left':
            self._drag_selection_box(e.pos)
            return
        self._update_spike_hover(e)

    def on_mouse_release(self, e):
        """Select the clusters with spikes in the selection box."""
        if self._selection_box is None or e.button != 'Left':
            return
        if self._selection_box.corners is not None:
            self._drag_selection_box(e.pos)
        box = self._end_selection_box()
        if box is None or not box.cluster_ids:
            return
        self.clear_clicked_spike()
        emit('select_more' if box.add else 'request_select', self, box.cluster_ids)

    def on_key_press(self, e):
        """Cancel the selection box with Escape."""
        if e.key == 'Escape':
            self._end_selection_box()

    def on_mouse_click(self, e):
        """Select the cluster of a spike by clicking on it, or a channel with `Shift+click`."""
        control, shift = 'Control' in e.modifiers, 'Shift' in e.modifiers
        if shift and not control:
            channel_id = self._channel_at(e.pos)
            emit('select_channel', self, channel_id=channel_id, button=e.button)
            return
        # Neither a quick drag (pan, zoom, selection box) nor the release of a button after
        # another one was pressed is a click.
        if self._press_pos is None or e.button != self._press_button:
            return
        if np.abs(np.subtract(e.pos, self._press_pos)).max() >= self.selection_box_min_drag:
            return
        if not control and (e.button != 'Left' or e.modifiers):
            return
        h = self._spike_at(e.pos, cluster_filter=self._can_ctrl_select if control else None)
        if h is None and control and not shift:
            h = self._nearest_displayed_spike(e.pos, self._channel_at(e.pos))
        if h is None:
            if not control:
                self.clear_clicked_spike()
            return
        self._set_clicked_spike(h)
        if shift:
            emit('select_more', self, [h.cluster_id])
            return
        emit(
            'select_spike',
            self,
            channel_id=h.channel_id,
            spike_id=h.spike_id,
            cluster_id=h.cluster_id,
        )

    def on_mouse_wheel(self, e):  # pragma: no cover
        """Scroll through the data with alt+wheel."""
        super().on_mouse_wheel(e)
        if e.modifiers == ('Alt',):
            start, end = self._interval
            delay = e.delta * (end - start) * 0.1
            self._scroll(-delay)


# -----------------------------------------------------------------------------
# Trace Image view
# -----------------------------------------------------------------------------


class TraceImageView(TraceView):
    """This view shows the raw traces as an image

    Constructor
    -----------

    traces : function
        Maps a time interval `(t0, t1)` to a `Bunch(data, color, waveforms)` where
        * `data` is an `(n_samples, n_channels)` array
        * `waveforms` is a list of bunchs with the following attributes:
            * `data`
            * `color`
            * `channel_ids`
            * `start_time`

    sample_rate : float
    duration : float
    n_channels : int
    channel_positions : array-like
        Positions of the channels, used for displaying the channels in the right y order
    channel_labels : list
        Labels of all shown channels. By default, this is just the channel ids.

    """

    default_shortcuts = {
        'change_trace_size': 'ctrl+wheel',
        'decrease': 'ctrl+alt+down',
        'increase': 'ctrl+alt+up',
        'go_left': 'ctrl+alt+left',
        'go_right': 'ctrl+alt+right',
        'jump_left': 'ctrl+shift+alt+left',
        'jump_right': 'ctrl+shift+alt+right',
        'go_to_start': 'ctrl+alt+home',
        'go_to_end': 'ctrl+alt+end',
        'go_to': 'ctrl+alt+t',
        'narrow': 'ctrl+alt+shift++',
        'widen': 'ctrl+alt+shift+-',
        'switch_origin': 'ctrl+alt+o',
    }
    default_snippets = {
        'go_to': 'tig',
        'shift': 'tis',
    }

    def __init__(self, **kwargs):
        self._origin = 'bottom'
        self._scaling = 1
        self.vrange = (0, 1)

        super().__init__(**kwargs)

        # The image has its own colormap, and no groups of channels nor spikes.
        excluded = (
            'trace_color_scheme',
            'do_show_groups',
            'do_show_spike_blocks',
            'highlight_waveform_on_hover',
        )
        self.state_attrs = tuple(a for a in self.state_attrs if a not in excluded)
        self.state_attrs += ('origin', 'auto_scale')
        self.local_state_attrs += (
            'interval',
            'scaling',
        )

    def _create_visuals(self):
        self.trace_visual = ImageVisual()
        self.canvas.add_visual(self.trace_visual)

    def _update_trace_colors(self):
        pass

    # Internal methods
    # -------------------------------------------------------------------------

    def _plot_traces(self, traces, color=None):
        traces = traces.T
        n_samples = traces.shape[1]
        n_ch = self.n_channels
        assert traces.shape == (n_ch, n_samples)

        # Match TraceView's physical channel order before applying the image origin.
        traces = traces[np.argsort(self.channel_y_ranks)]

        if self.origin == 'bottom':
            traces = traces[::-1, ...]

        vmin, vmax = self.vrange
        image = _continuous_colormap(colormaps.diverging, traces, vmin=vmin, vmax=vmax)
        image = add_alpha(image, alpha=1.0)
        self.trace_visual.set_data(image=image)

    # Public methods
    # -------------------------------------------------------------------------

    def plot(self, update_traces=True, **kwargs):
        if update_traces:
            logger.log(5, 'Redraw the entire trace view.')
            traces = self.traces(self._interval)

            # Find the data bounds.
            if self.auto_scale or self.vrange == (0, 1):
                vmin = np.quantile(traces.data, self.trace_quantile)
                vmax = np.quantile(traces.data, 1.0 - self.trace_quantile)
            else:  # pragma: no cover
                vmin, vmax = self.vrange

            self.vrange = (vmin * self.scaling, vmax * self.scaling)

            # Plot the traces.
            self._plot_traces(traces.data, color=traces.get('color', None))

        self.canvas.update()

    def attach(self, gui):
        """Attach the view to the GUI."""
        ManualClusteringView.attach(self, gui)
        self._add_prefetch_action()
        # ScalingMixin.attach(self, gui)

        # self.actions.add(self.toggle_show_labels, checkable=True, checked=self.do_show_labels)
        # self.actions.add(self.toggle_auto_scale, checkable=True, checked=self.auto_scale)
        self._add_switch_origin_action()
        self._add_channel_sort_actions()
        self.actions.separator()

        self._add_navigation_actions()

        self.set_interval()

    # Origin
    # -------------------------------------------------------------------------

    @property
    def origin(self):
        """Whether to show the channels from top to bottom (`top` option, the default), or from
        bottom to top (`bottom`)."""
        return self._origin

    @origin.setter
    def origin(self, value):
        if value is None:
            return
        self._origin = value
        self.plot(update_traces=True)

    # Navigation
    # -------------------------------------------------------------------------

    @property
    def scaling(self):
        """Scaling of the colormap vrange."""
        return self._scaling

    @scaling.setter
    def scaling(self, value):
        self._scaling = value

    def _get_scaling_value(self):
        return self.scaling

    def _set_scaling_value(self, value):
        self.scaling = value
        self.plot(update_traces=True)

    # Mouse
    # -------------------------------------------------------------------------

    # The image shows no spike to hover or select, and has no channel boxes.

    def on_mouse_press(self, e):
        pass

    def on_mouse_move(self, e):
        pass

    def on_mouse_release(self, e):
        pass

    def on_mouse_click(self, e):
        pass
