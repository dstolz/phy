"""Waveform view."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import inspect
import logging
from collections import defaultdict
from dataclasses import dataclass
from html import escape
from timeit import default_timer

import numpy as np
from phylib.io.array import _flatten, _index_of
from phylib.utils import Bunch, connect, emit, unconnect
from scipy.stats import t as student_t

from phy.cluster._utils import RotatingProperty
from phy.gui.qt import QApplication, QProgressDialog, Qt, QTimer
from phy.plot import get_linear_x
from phy.plot.transform import NDC, Range
from phy.plot.visuals import (  # noqa
    LineVisual,
    PatchVisual,
    PlotAggVisual,
    PlotVisual,
    TextVisual,
    UniformPlotVisual,
    UniformScatterVisual,
    _max,
    _min,
)
from phy.utils.color import selected_cluster_color

from ._hover import HoverViewMixin, _HoverEventFilter
from ._seeds import groups_legend
from .base import ManualClusteringView, ScalingMixin, SplitSelectionMixin

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Error bands of the mean waveforms
# -----------------------------------------------------------------------------

# Error band types, in the order of the view's menu and of `next_error_band`, with their labels.
WAVEFORM_ERROR_BANDS = {
    'none': 'none',
    'sd': '±1 SD',
    'sem': '±1 SEM',
    'ci95': '95% CI of the mean',
    'iqr': '25th–75th percentile',
    'p5_p95': '5th–95th percentile',
    'range': 'min–max',
}


def waveform_error_bands(waveforms):
    """Return the edges of every error band of the mean of some waveforms.

    Parameters
    ----------

    waveforms : array
        The `(n_spikes, n_samples, n_channels)` waveforms whose mean is displayed.

    Returns
    -------

    bands : dict
        Maps an error band type (a key of `WAVEFORM_ERROR_BANDS` other than `none`) to a pair
        `(lower, upper)` of `(1, n_samples, n_channels)` arrays, computed independently at
        every sample and channel over the `n_spikes` waveforms:

        * `sd`: the mean ± the sample standard deviation (`ddof=1`),
        * `sem`: the mean ± the standard error of the mean, `sd / sqrt(n_spikes)`,
        * `ci95`: the mean ± `t * sem`, with `t` the 97.5th percentile of Student's t
          distribution with `n_spikes - 1` degrees of freedom: a two-sided 95% confidence
          interval of the mean,
        * `iqr`: the 25th to the 75th percentile,
        * `p5_p95`: the 5th to the 95th percentile,
        * `range`: the minimum to the maximum.

        Percentiles interpolate linearly between the waveforms (`numpy.percentile`). `sd`,
        `sem` and `ci95` need at least two waveforms and are left out with fewer. There is no
        band at all without waveforms.

    """
    waveforms = np.asarray(waveforms)
    assert waveforms.ndim == 3
    n = waveforms.shape[0]
    bands = {}
    if n == 0:
        return bands
    if n >= 2:
        mean = waveforms.mean(axis=0)
        sd = waveforms.std(axis=0, ddof=1)
        sem = sd / np.sqrt(n)
        half_ci = student_t.ppf(0.975, n - 1) * sem
        for name, half_width in (('sd', sd), ('sem', sem), ('ci95', half_ci)):
            bands[name] = (mean - half_width, mean + half_width)
    for name, (q0, q1) in (('iqr', (25, 75)), ('p5_p95', (5, 95))):
        bands[name] = tuple(np.percentile(waveforms, (q0, q1), axis=0))
    bands['range'] = (waveforms.min(axis=0), waveforms.max(axis=0))
    return {
        name: (lower[np.newaxis, ...], upper[np.newaxis, ...])
        for name, (lower, upper) in bands.items()
    }


# -----------------------------------------------------------------------------
# Waveform split boxes
# -----------------------------------------------------------------------------


def _shuffling_key(spike_ids):
    """Return integers in [0, 2**32) that sort spikes in an order that looks random, but is always
    the same."""
    return (np.asarray(spike_ids, dtype=np.int64) * 2654435761) % 2**32


@dataclass(frozen=True)
class WaveformSplitBox:
    """A voltage/time window drawn on one channel of the waveform view.

    `x0 <= x1` use the waveform view's time coordinates, where -1 and +1 are the first and
    last samples of the waveform window. `y0 <= y1` are in waveform data units.

    """

    channel_id: int
    x0: float
    x1: float
    y0: float
    y1: float

    @classmethod
    def from_corners(cls, channel_id, p0, p1):
        """Create a box from two opposite corners `(x, y)`, in any order."""
        (xa, ya), (xb, yb) = p0, p1
        return cls(
            int(channel_id),
            float(min(xa, xb)),
            float(max(xa, xb)),
            float(min(ya, yb)),
            float(max(ya, yb)),
        )


def _traces_enter_box(traces, box):
    """Return which traces touch a box.

    `traces` is a `(n_traces, n_samples)` array. A trace is a polyline through its samples,
    so a steep edge passing through a box narrower than one sample period still counts.
    Box edges are inclusive and non-finite samples never touch a box.

    """
    traces = np.asarray(traces)
    n_traces, n_samples = traces.shape
    out = np.zeros(n_traces, dtype=bool)
    if not n_traces or not n_samples:
        return out
    last = n_samples - 1
    # Fractional sample indices of the box edges, restricted to the waveform window.
    s0 = max((box.x0 + 1.0) * 0.5 * last, 0.0)
    s1 = min((box.x1 + 1.0) * 0.5 * last, float(last))
    if s0 > s1:
        return out
    if last == 0:
        y = traces[:, 0].astype(np.float64)
        return (y >= box.y0) & (y <= box.y1)
    # Segment i joins samples i and i + 1. Clip every segment to the box's time span; on
    # that interval a segment is linear, so its extreme values are at the clipped ends.
    i_start = min(int(np.floor(s0)), last - 1)
    i_end = max(min(int(np.ceil(s1)) - 1, last - 1), i_start)
    segments = np.arange(i_start, i_end + 1)
    fa = np.maximum(segments, s0) - segments
    fb = np.minimum(segments + 1, s1) - segments
    window = np.asarray(traces[:, i_start : i_end + 2], dtype=np.float64)
    left, right = window[:, :-1], window[:, 1:]
    ya = left + (right - left) * fa
    yb = left + (right - left) * fb
    lo, hi = np.minimum(ya, yb), np.maximum(ya, yb)
    return np.any((hi >= box.y0) & (lo <= box.y1), axis=1)


def waveforms_pass_boxes(data, channel_ids, boxes):
    """Return which waveforms pass through every box.

    Parameters
    ----------

    data : array-like
        A `(n_spikes, n_samples, n_channels)` array of waveforms.
    channel_ids : array-like
        The channel ids corresponding to the third dimension of `data`.
    boxes : list
        `WaveformSplitBox` instances. A waveform must touch all of them.

    Returns
    -------

    passed : array
        A boolean array with one value per spike. It is all `False` when there are no boxes,
        or when a box is on a channel missing from `channel_ids`.

    """
    n_spikes = len(data)
    passed = np.zeros(n_spikes, dtype=bool)
    if not boxes or not n_spikes:
        return passed
    channel_index = {int(channel_id): i for i, channel_id in enumerate(channel_ids)}
    if any(int(box.channel_id) not in channel_index for box in boxes):
        return passed
    passed[:] = True
    for box in boxes:
        candidates = np.flatnonzero(passed)
        if not len(candidates):
            break
        traces = data[candidates, :, channel_index[int(box.channel_id)]]
        passed[candidates] = _traces_enter_box(traces, box)
    return passed


def _accepts_channel_ids(split_waveforms):
    """Return whether a `split_waveforms` function has a `channel_ids` parameter."""
    try:
        return 'channel_ids' in inspect.signature(split_waveforms).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False


class _SplitProgress:
    """Progress and cancellation of an action that loads the waveforms of whole clusters: a
    box split, or trimming artifact spikes.

    The waveforms are loaded on the GUI thread, because a split needs the selected spikes
    as the return value of the synchronous `request_split` event. Nothing is shown for short
    loads, nor without a parent window. Once a load has lasted `delay` seconds, a window-modal
    progress dialog with a Cancel button appears, and Qt events are processed after every
    batch. The dialog blocks input to the parent window meanwhile, so that no other action
    can start during the split.

    """

    def __init__(self, parent, title, delay):
        self.parent = parent
        self.title = title
        self.delay = delay
        self.dialog = None
        self._start = default_timer()

    def update(self, text, n_done, n_total=None):
        """Show the progress after a batch. Return False if the user has cancelled."""
        if self.dialog is None:
            if self.parent is None or default_timer() - self._start < self.delay:
                return True
            self.dialog = self._create_dialog()
        # After a cancellation, setting a value would show the dialog again.
        if self.dialog.wasCanceled():
            return False
        self.dialog.setLabelText(text)
        if n_total:
            self.dialog.setRange(0, int(n_total))
            self.dialog.setValue(int(min(n_done, n_total)))
        else:
            # A busy indicator.
            self.dialog.setRange(0, 0)
        QApplication.processEvents()
        return not self.dialog.wasCanceled()

    def _create_dialog(self):
        dialog = QProgressDialog(self.parent)
        dialog.setWindowTitle(self.title)
        dialog.setWindowModality(Qt.WindowModal)
        # Reaching the maximum must neither hide the dialog nor clear a cancellation.
        dialog.setAutoReset(False)
        dialog.setAutoClose(False)
        dialog.setMinimumDuration(0)
        dialog.show()
        # A curation action may have set a busy cursor: Cancel must look clickable.
        QApplication.setOverrideCursor(Qt.ArrowCursor)
        return dialog

    def close(self):
        """Hide and delete the dialog, if it was shown."""
        if self.dialog is None:
            return
        QApplication.restoreOverrideCursor()
        self.dialog.hide()
        self.dialog.deleteLater()
        self.dialog = None


# -----------------------------------------------------------------------------
# Waveform view
# -----------------------------------------------------------------------------


def _get_box_pos(bunchs, channel_ids):
    cp = {}
    for d in bunchs:
        cp.update({cid: pos for cid, pos in zip(d.channel_ids, d.channel_positions)})
    # Use float64 positions so phylib's box-size search cannot get stuck on float32
    # midpoint rounding in older installs.
    return np.asarray(np.stack([cp[cid] for cid in channel_ids]), dtype=np.float64)


def _get_clu_offsets(bunchs):
    # Count the number of clusters per channel to determine the x offset
    # of clusters when overlap=False.
    n_clu_per_channel = defaultdict(int)
    offsets = []

    # Determine the offset.
    for bunch in bunchs:
        # For every cluster, find the largest existing offset of its channels.
        offset = max(n_clu_per_channel[ch] for ch in bunch.channel_ids)
        offsets.append(offset)
        # Increase the offsets of all channels in the cluster.
        for ch in bunch.channel_ids:
            n_clu_per_channel[ch] += 1

    return offsets


def _overlap_transform(t, offset=0, n=1, overlap=None):
    if overlap:
        return t
    k = 8  # the waveform size is k times the margin between the margins
    t = -1 + (2 * offset * (k + 1) + (t + 1) * k) / (n * (k + 1) - 1)
    return t


def _inverse_overlap_transform(x, offset=0, n=1, overlap=None):
    """Return the waveform time coordinate, and the time units per unit of `x`, of a
    position `x` in a channel subplot (the inverse of `_overlap_transform()`)."""
    if overlap:
        return x, 1.0
    k = 8
    scale = (n * (k + 1) - 1) / k
    return (x + 1) * scale - 2 * offset * (k + 1) / k - 1, scale


def _evenly_spaced(values, n):
    """Return at most `n` values evenly spaced in an array."""
    values = np.asarray(values)
    if len(values) <= n:
        return values
    return values[np.linspace(0, len(values) - 1, n).round().astype(np.int64)]


def _shank_labels(channel_shanks=None, channel_probes=None):
    """Return the label of the shank of every channel, as in the Similarity Matrix View, or None
    when the recording has a single shank or when the shanks are not known.

    Shanks are named after their probe too when there are several probes, or after their probe
    only when every probe has a single shank.

    """
    indices = [a for a in (channel_probes, channel_shanks) if a is not None]
    if not indices:
        return None
    n_channels = len(indices[0])
    probes, shanks = (
        np.zeros(n_channels, dtype=np.int64) if a is None else np.asarray(a).ravel().astype(int)
        for a in (channel_probes, channel_shanks)
    )
    assert probes.shape == shanks.shape == (n_channels,)
    n_probes = len(np.unique(probes))
    n_shanks = len(np.unique(np.c_[probes, shanks], axis=0))
    if n_shanks < 2:
        return None
    if n_probes == 1:
        return [f'Shank {shank}' for shank in shanks]
    if n_probes == n_shanks:
        return [f'Probe {probe}' for probe in probes]
    return [f'Probe {probe}, shank {shank}' for probe, shank in zip(probes, shanks)]


def _channel_columns(x, tolerance):
    """Return the index of the column of every channel, from left to right, given their x
    coordinates. A column ends where the next channel is more than `tolerance` away."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind='stable')
    columns = np.empty(len(x), dtype=np.int64)
    columns[order] = np.cumsum(np.diff(x[order], prepend=x[order[:1]]) > tolerance)
    return columns


def _stack_label(rect, placed, gap=0.0):
    """Return the lowest bottom, from that of the rectangle `(x0, y0, x1, y1)` up, at which it
    overlaps none of the `placed` rectangles, which are at least `gap` away horizontally."""
    x0, y0, x1, y1 = rect
    if not len(placed):
        return y0
    placed = np.asarray(placed, dtype=np.float64)
    placed = placed[(placed[:, 0] < x1 + gap) & (placed[:, 2] > x0 - gap)]
    height = y1 - y0
    # Ignore the rounding errors of labels that touch.
    eps = 1e-6 * height
    while True:
        hit = (placed[:, 1] < y0 + height - eps) & (placed[:, 3] > y0 + eps)
        if not hit.any():
            return y0
        y0 = placed[hit, 3].min()


class WaveformView(HoverViewMixin, SplitSelectionMixin, ScalingMixin, ManualClusteringView):
    """This view shows the waveforms of the selected clusters, on relevant channels,
    following the probe geometry.

    The number of every cluster is written in its color above its waveforms, at the top of every
    column of channels of every shank that it is displayed on. Numbers too wide for the space
    between the waveforms of neighboring clusters are stacked. With several shanks, the label of
    every displayed shank is written above its waveforms. `toggle_show_labels` hides these labels
    together with the channel labels.

    With one cluster selected, voltage/time boxes drawn on the individual waveforms
    (`Alt`+left-drag by default) select the spikes whose waveforms pass through every box,
    and the split action (`K`) moves those spikes to a new cluster. A box applies to the
    waveforms of one channel. Waveforms can be drawn outside their channel subplot, over other
    subplots or between them: the y axis is kept across selections, so the waveforms of a
    larger cluster overflow their subplot, and subplots overlap when the waveforms are scaled
    up. A box drawn, moved or resized applies to the channel with the most displayed waveforms
    passing through it, wherever they are drawn. On a tie, it keeps its channel, or else takes
    the channel whose zero line is nearest. The displayed waveforms
    that pass through every box turn orange at once, in front of the others. Shortly after the boxes last change, the
    view tests every spike of the cluster in the background, shows how many pass (the
    captured spikes) and what proportion of the cluster they are, and draws the captured
    waveforms over the others, at most `split_preview_max_spikes` of them. The split then
    uses this count without loading the waveforms again. The other views of the GUI, such as
    the feature and amplitude views, draw the spikes of the count that they display in the
    split color, as the count finds them: see `spikes_in_split_boxes()`.

    Conversely, a lasso drawn in another view, such as the feature or amplitude view, is
    previewed here: the displayed waveforms of the spikes inside the lasso are drawn in the
    split color, in front of the others, and so are the waveforms of the spikes inside the lasso
    that the other view shows and this view does not, at most `split_preview_max_spikes` of
    them, loaded with `spike_waveforms` in batches of `split_preview_batch_size`. A tool that
    previews the spikes it detects, such as the outlier preview, can have more of them drawn with
    its attribute `max_preview_waveforms`.

    The groups that the k-means seeds of the Feature View make are drawn in their colors: every
    displayed waveform in the color of its group, and the waveforms of more spikes of the groups that
    have fewer waveforms than the view shows for a cluster, so that a small group is seen as well as
    the others. The waveforms of the groups are mixed, so that none hides the others where they have
    the same shape. The status bar gives the number of waveforms of every group. The groups come with
    the event `split_groups_changed`, see `SeededSplitMixin`.

    With `toggle_show_primary_channel` checked in the view menu, the primary channel of every
    displayed cluster, as given by `best_channel`, is marked with a `*` in the cluster's color
    above the channel label. A label that is the primary channel of one cluster only takes
    that color too. The marks are hidden with the channel labels.

    With `toggle_highlight_waveform_on_hover` checked in the view menu, the individual
    waveform under the mouse cursor is drawn in white and its spike is shown in the status bar.
    The view then emits `spike_hovered` with the keyword argument `spike_id`, the spike of that
    waveform or None, and the GUI highlights the spike in the Feature View.
    `set_hovered_spike()` does the same for a spike hovered in another view, such as the
    Feature View.

    The class attribute `split_box_modifier` sets the modifier key of the box gestures:
    `'Alt'` (default), `'Shift'` or `'Meta'`. Set it before the view is created, for example
    in a plugin, when the window manager takes `Alt`+drag to move windows (many Linux
    desktops). Any other value, `'Control'` included, raises a `ValueError` when the view is
    created. **Help > Show shortcuts and commands** lists the box gestures with this key.

    Constructor
    -----------

    waveforms : dict of functions
        Every function maps a cluster id to a Bunch with the following attributes:

        * `data` : a 3D array `(n_spikes, n_samples, n_channels_loc)`
        * `channel_ids` : the channel ids corresponding to the third dimension in `data`
        * `channel_labels` : a list of channel labels for every channel in `channel_ids`
        * `channel_positions` : a 2D array with the coordinates of the channels on the probe
        * `masks` : a 2D array `(n_spikes, n_channels)` with the waveforms masks
        * `alpha` : the alpha transparency channel
        * `error_bands` : optional, a dict mapping error band types to pairs
          `(lower, upper)` of arrays with the shape of `data`, as returned by
          `waveform_error_bands()`. The band of the current `error_band` type, if the dict
          has it, is drawn from `lower` to `upper` behind every waveform, in the waveform's
          color with the opacity `error_band_alpha`. The controllers give them with the mean
          waveforms.
        * `spike_sample` : optional, a pair `(index, count)`: which sample of the spikes of the
          cluster the waveforms come from, and how many different ones there are. See
          `refresh_waveform_sample()`.

        The keys of the dictionary are called **waveform types**. The `next_waveforms_type`
        action cycles through all available waveform types. The key `waveforms` is mandatory.
    waveforms_type : str
        Default key of the waveforms dictionary to plot initially.
    split_waveforms : function
        Maps a cluster id to an iterable of Bunch instances with attributes `spike_ids`,
        `data` and `channel_ids`, together covering **every** spike of the cluster and
        preprocessed exactly like the displayed `waveforms`, or to `None` when they are not
        available. Splitting with boxes is disabled without this function. If the function
        has a `channel_ids` parameter, it is called with the keyword argument `channel_ids`,
        the channels of the boxes, and the batches may then have only these channels. A
        batch's `channel_ids` must be among the cluster's displayed channels: a box on a
        channel missing from them rejects the split. A batch may also have `n_spikes_total`,
        the number of spikes in all batches, to show the progress of long loads.
    split_is_eligible : function
        Optional function returning whether box splitting is currently allowed, in addition
        to the view's own requirement of exactly one displayed cluster.
    spike_waveforms : function
        Optional function `(spike_ids, channel_ids) => array (n_spikes, n_samples,
        n_channels)`, the waveforms of any spikes preprocessed like the displayed `waveforms`,
        or None. The captured spikes of the split boxes are drawn only with this function.
    split_cache_key : function
        Optional function returning a value that changes whenever `split_waveforms` would
        return different waveforms for the same spikes, such as the name of the raw data
        filter. The view keeps the waveforms it has tested on the box channels while this
        value and the cluster stay the same, up to `split_preview_cache_bytes`.
    channel_shanks : array-like (optional)
        The shank index of every channel of the recording, relative to its probe.
    channel_probes : array-like (optional)
        The probe index of every channel of the recording.
    best_channel : function (optional)
        Maps a cluster id to the id of its primary (best) channel. No channel is marked
        without this function.
    set_spike_sample : function (optional)
        Called with the index of a sample of spikes, it makes the functions of `waveforms`
        return the waveforms of that sample from then on. `refresh_waveform_sample` is
        unavailable without this function.

    """

    # Do not show too many clusters.
    max_n_clusters = 32
    defer_hidden_updates = True

    _default_position = 'right'
    ax_color = (0.75, 0.75, 0.75, 1.0)
    shank_label_color = (0.9, 0.9, 0.9, 1.0)
    highlighted_spike_color = (1.0, 1.0, 0.0, 1.0)
    # Same color as the amplitude threshold preview: spikes that would be split off.
    split_preview_color = (1.0, 0.4, 0.1, 1.0)
    # The boxes are drawn over waveforms of any color, including the split color: a white outline
    # on a black halo contrasts with all of them, and with the background.
    split_box_color = (1.0, 1.0, 1.0, 1.0)
    split_box_halo_color = (0.0, 0.0, 0.0, 1.0)
    split_box_fill_color = (1.0, 1.0, 1.0, 0.15)
    # Widths in pixels of the outline and of the halo, which extends on both sides of it.
    split_box_line_width = 2.0
    split_box_halo_width = 6.0
    # Opacity of the error band behind the mean waveforms, which keeps the band fainter than
    # the opaque mean line of the same color.
    error_band_alpha = 0.3
    # Default error band type: a key of `WAVEFORM_ERROR_BANDS`.
    default_error_band = 'sd'
    # Distance in pixels within which an edge of a box can be grabbed.
    split_box_grab_distance = 5
    # Smaller drags do not create a box.
    split_box_min_drag = 3
    # Keyboard modifier of the split box gestures: one of `split_box_modifiers`. Control is not
    # allowed: Control+click selects a channel in this view and starts the lasso in others.
    split_box_modifier = 'Alt'
    split_box_modifiers = ('Alt', 'Shift', 'Meta')
    tick_size = 5.0
    cluster_ids = ()
    # Seconds after which a box split still loading waveforms shows a progress dialog.
    split_progress_delay = 1.0
    # Captured spikes of the split boxes, drawn over the displayed waveforms.
    split_capture_color = (1.0, 0.4, 0.1, 0.5)
    # At most this many captured waveforms are drawn, evenly spread among the captured spikes.
    # The same limit holds for the waveforms of the split preview of another view, unless the
    # source of the preview has its own limit, `max_preview_waveforms`.
    split_preview_max_spikes = 1000
    # Color of the waveforms that are in no group of the k-means seeds of the Feature View: those of
    # the spikes without features on the channels of the groups.
    no_split_group_color = (0.5, 0.5, 0.5, 1.0)
    # Seconds after the last change of the boxes before every spike of the cluster is tested.
    split_preview_delay = 0.25
    # Most memory used to keep the tested waveforms, so that moving the boxes on the same
    # channels does not load them again.
    split_preview_cache_bytes = 256 * 1024 * 1024
    # Number of captured waveforms loaded at once, between which the GUI stays responsive.
    split_preview_batch_size = 100
    # Seconds between two updates of the captured spikes in the other views while they are
    # counted. The other views are updated at once when the count ends.
    split_preview_publish_interval = 0.25
    # Mark the primary channel of every displayed cluster.
    show_primary_channel = False
    # Waveform under the mouse cursor.
    highlight_waveform_on_hover = False
    hovered_waveform_color = (1.0, 1.0, 1.0, 1.0)
    # Distance in pixels within which a waveform is under the mouse cursor.
    hover_distance = 4

    default_shortcuts = {
        'toggle_waveform_overlap': 'o',
        'toggle_show_labels': 'ctrl+l',
        'next_waveforms_type': 'w',
        'previous_waveforms_type': 'shift+w',
        'toggle_mean_waveforms': 'm',
        'next_error_band': 'e',
        'previous_error_band': 'shift+e',
        # NOTE: R alone resets the pan and zoom of every view.
        'refresh_waveform_sample': 'shift+r',
        # Box scaling.
        'widen': 'ctrl+right',
        'narrow': 'ctrl+left',
        'increase': 'ctrl+up',
        'decrease': 'ctrl+down',
        'change_box_size': 'ctrl+wheel',
        # Probe scaling.
        'extend_horizontally': 'shift+right',
        'shrink_horizontally': 'shift+left',
        'extend_vertically': 'shift+up',
        'shrink_vertically': 'shift+down',
    }
    default_snippets = {
        'change_n_spikes_waveforms': 'wn',
    }

    def __init__(
        self,
        waveforms=None,
        waveforms_type=None,
        sample_rate=None,
        split_waveforms=None,
        split_is_eligible=None,
        spike_waveforms=None,
        split_cache_key=None,
        channel_shanks=None,
        channel_probes=None,
        best_channel=None,
        set_spike_sample=None,
        **kwargs,
    ):
        self._overlap = False
        self._best_channel = best_channel
        # The clusters of `_displayed_bunchs`, and the primary channels of those marked. Drawing
        # the waveforms again must not depend on the current clusters: `cluster_ids` changes
        # without a new plot while the view is hidden, and a merge or its preview removes clusters
        # before the view shows the new ones.
        self._displayed_cluster_ids = ()
        self._primary_channels = {}
        self._set_spike_sample = set_spike_sample
        self._error_band = self.default_error_band
        self.do_show_labels = True
        # The label of the shank of every channel, or None.
        self._shank_labels = _shank_labels(channel_shanks, channel_probes)
        # The cluster and shank labels drawn above the waveforms, see `_layout_header_labels()`.
        self._header_labels = ()
        self.channel_ids = None
        self.filtered_tags = ()
        self.wave_duration = 0.0  # updated in the plotting method
        self.data_bounds = None
        self.sample_rate = sample_rate
        self._status_suffix = ''
        self._displayed_bunchs = ()
        self._highlighted_spike_ids = np.array([], dtype=np.int64)
        self._highlighted_spike_color = self.highlighted_spike_color
        # Split boxes are transient: they are never saved in the view state.
        self.split_boxes = ()
        # The cluster whose waveforms the boxes were drawn on.
        self._split_cluster_id = None
        self._split_waveforms = split_waveforms
        self._split_is_eligible = split_is_eligible
        self._split_box_drag = None
        self._preview_key = None
        self._preview_counts = (0, 0)
        self._spike_waveforms = spike_waveforms
        self._split_cache_key = split_cache_key
        # The count of the spikes captured by the boxes, and the tested waveforms it keeps.
        self._capture = None
        self._capture_cache = None
        self._capture_timer = QTimer()
        self._capture_timer.setSingleShot(True)
        self._capture_timer.timeout.connect(self._capture_step)
        self._capture_drawn = None
        # The count whose captured spikes the other views preview, these spikes, sorted, and
        # when they were sent, see `_publish_capture()`.
        self._published_capture = None
        self._published_capture_ids = None
        self._published_capture_time = 0.0
        # The waveforms of the spikes of the split preview of another view, such as a lasso,
        # that this view does not display: the spikes to draw, by cluster, the waveforms
        # loaded, by cluster and channels, and the drawn ones, see `_draw_preview_waveforms()`.
        self._preview_targets = ()
        self._preview_wave_cache = {}
        self._preview_waves = ()
        # What the visual of these waveforms holds, not to upload the same ones again.
        self._preview_waves_key = None
        self._preview_wave_timer = QTimer()
        self._preview_wave_timer.setSingleShot(True)
        self._preview_wave_timer.timeout.connect(self._preview_waves_step)
        # The groups of the seeds of the Feature View, or None, and the groups of the displayed
        # waveforms, by cluster and spikes, see `_on_split_groups_changed()`.
        self._split_groups = None
        self._split_group_labels = {}
        self._split_groups_key = None
        # `(trace set index, trace index)` of the waveform under the mouse cursor.
        self._hovered_trace = None
        # The spike of the waveform under the mouse cursor sent to the other views.
        self._sent_hover_spike_id = None
        # The waveform of the spike hovered in another view, see `set_hovered_spike()`.
        self._linked_hover = None
        # Fail when the view is created rather than on the first mouse event.
        self._split_box_modifier_name()
        assert sample_rate > 0.0, 'The sample rate must be provided to the waveform view.'

        # Initialize the view.
        super().__init__(**kwargs)
        self.state_attrs += (
            'waveforms_type',
            'overlap',
            'do_show_labels',
            'show_primary_channel',
            'highlight_waveform_on_hover',
            'error_band',
        )
        self.local_state_attrs += ('box_scaling', 'probe_scaling')

        # Box and probe scaling.
        self.canvas.set_layout('boxed', box_pos=np.zeros((1, 2)))

        # Ensure waveforms is a dictionary, even if there is a single waveforms type.
        waveforms = waveforms or {}
        waveforms = waveforms if isinstance(waveforms, dict) else {'waveforms': waveforms}
        self.waveforms = waveforms

        # Rotating property waveforms types.
        self.waveforms_types = RotatingProperty()
        for name, value in self.waveforms.items():
            self.waveforms_types.add(name, value)
        # Current waveforms type.
        self.waveforms_types.set(waveforms_type)
        assert self.waveforms_type in self.waveforms

        self.text_visual = TextVisual()
        self.canvas.add_visual(self.text_visual)

        # Error bands. Visuals are drawn in the order they are added, so the bands are behind
        # the axes and the waveforms.
        self.error_band_visual = PatchVisual(primitive_type='triangle_strip')
        self.error_band_visual.hide()
        self.canvas.add_visual(self.error_band_visual)

        self.line_visual = LineVisual()
        self.canvas.add_visual(self.line_visual)

        self.tick_visual = UniformScatterVisual(
            marker='vbar', color=self.ax_color, size=self.tick_size
        )
        self.canvas.add_visual(self.tick_visual)

        # Two types of visuals: thin raw line visual for normal waveforms, thick antialiased
        # agg plot visual for mean and template waveforms.
        self.waveform_agg_visual = PlotAggVisual()
        self.waveform_visual = PlotVisual()
        self.canvas.add_visual(self.waveform_agg_visual)
        self.canvas.add_visual(self.waveform_visual)

        # Waveforms of the spikes captured by the split boxes, over the displayed ones.
        self.split_capture_visual = PlotVisual()
        self.split_capture_visual.hide()
        self.canvas.add_visual(self.split_capture_visual)
        # Waveforms of the spikes of the split preview of another view, such as the spikes
        # inside a lasso, that are not displayed, over the displayed ones.
        # There may be thousands of them, all in one color: this visual needs half the memory.
        self.split_preview_waveform_visual = UniformPlotVisual()
        self.split_preview_waveform_visual.hide()
        self.canvas.add_visual(self.split_preview_waveform_visual)
        # The same for the groups of the seeds of the Feature View, which have several colors.
        self.split_group_waveform_visual = PlotVisual()
        self.split_group_waveform_visual.hide()
        self.canvas.add_visual(self.split_group_waveform_visual)

        # The waveform under the mouse cursor, over all the others.
        self.hover_visual = PlotAggVisual(line_width=2.0)
        self.hover_visual.hide()
        self.canvas.add_visual(self.hover_visual)

        # Split boxes, drawn above the waveforms, in box-local coordinates.
        self.split_box_fill_visual = PatchVisual(primitive_type='triangles')
        self.split_box_fill_visual.hide()
        self.canvas.add_visual(self.split_box_fill_visual)
        self.split_box_halo_visual = PlotAggVisual(
            line_width=self.split_box_halo_width, closed=True
        )
        self.split_box_halo_visual.hide()
        self.canvas.add_visual(self.split_box_halo_visual)
        self.split_box_visual = PlotAggVisual(line_width=self.split_box_line_width, closed=True)
        self.split_box_visual.hide()
        self.canvas.add_visual(self.split_box_visual)

        # Marks of the primary channels, above the waveforms.
        self.primary_channel_visual = TextVisual()
        self.primary_channel_visual.hide()
        self.canvas.add_visual(self.primary_channel_visual)

        # Cluster and shank labels, above the waveforms.
        self.header_text_visual = TextVisual()
        self.header_text_visual.hide()
        self.canvas.add_visual(self.header_text_visual)

        # Number of captured spikes, in the top left corner, outside the channel subplots.
        self.split_capture_text_visual = TextVisual(color=self.split_preview_color)
        self.split_capture_text_visual.hide()
        self.canvas.add_visual(
            self.split_capture_text_visual,
            exclude_origins=(self.canvas.boxed, self.canvas.panzoom),
        )

        # Forget the waveform under the mouse cursor when the mouse leaves or acts.
        self._hover_filter = _HoverEventFilter(lambda: self._set_hovered_trace(None))
        self.canvas.installEventFilter(self._hover_filter)

    # Internal methods
    # -------------------------------------------------------------------------

    @property
    def _current_visual(self):
        if self.waveforms_type == 'waveforms':
            return self.waveform_visual
        else:
            return self.waveform_agg_visual

    def _error_band_edges(self, bunch):
        """Return the lower and upper edges of a bunch's current error band, or None."""
        bands = bunch.get('error_bands', None)
        data = bunch.data
        if not bands or data is None or not data.size:
            return None
        band = bands.get(self.error_band, None)
        if band is None:
            return None
        lower, upper = (np.asarray(e) for e in band)
        assert lower.shape == upper.shape == data.shape
        return lower, upper

    def _get_data_bounds(self, bunchs):
        # Error bands must fit in the boxes too.
        extents = []
        for b in bunchs:
            band = self._error_band_edges(b)
            extents.append(band if band is not None else (b.data, b.data))
        m = min(_min(lower) for lower, _ in extents)
        M = max(_max(upper) for _, upper in extents)
        # Symmetrize on the y axis.
        M = max(abs(m), abs(M))
        return [-1, -M, +1, M]

    def get_clusters_data(self):
        if self.waveforms_type not in self.waveforms:
            return
        bunchs = [self.waveforms_types.get()(cluster_id) for cluster_id in self.cluster_ids]
        clu_offsets = _get_clu_offsets(bunchs)
        n_clu = max(clu_offsets) + 1
        # Offset depending on the overlap.
        for i, (bunch, offset) in enumerate(zip(bunchs, clu_offsets)):
            color_index = self.cluster_color_index(self.cluster_ids[i], i)
            bunch.index = i
            bunch.offset = offset
            bunch.n_clu = n_clu
            bunch.color = selected_cluster_color(color_index, bunch.get('alpha', 0.75))
            bunch.base_color = bunch.color
        return bunchs

    def _trace_preview_mask(self, bunch):
        """Return which displayed traces of a bunch get a preview color, or None.

        Split boxes take precedence over the split preview of another view, such as a lasso,
        which takes precedence over spike highlights set by other views; all are transient
        previews and are made mutually exclusive by the split selection mixin.

        """
        if self.waveforms_type != 'waveforms' or bunch.data is None or not len(bunch.data):
            return None
        if self.split_boxes:
            if not self._split_boxes_visible():
                return None
            return waveforms_pass_boxes(bunch.data, bunch.channel_ids, self.split_boxes)
        highlighted = (
            self._split_preview_spike_ids
            if self._split_preview is not None
            else self._highlighted_spike_ids
        )
        spike_ids = bunch.get('spike_ids', None)
        if spike_ids is None or len(spike_ids) != len(bunch.data) or not len(highlighted):
            return None
        return np.isin(spike_ids, highlighted)

    def _update_highlight_colors(self):
        """Apply transient per-spike colors to the already displayed bunches, and tell which
        waveforms `_render_bunchs()` draws in front of the others, those in `bunch.foreground`.

        Return True if the colors changed since the last call.

        """
        masks = [self._trace_preview_mask(bunch) for bunch in self._displayed_bunchs]
        groups = self._shown_split_groups()
        group_labels = [self._split_group_labels_of(bunch) for bunch in self._displayed_bunchs]
        preview_color = (
            self.split_preview_color
            if self.split_boxes or self._split_preview is not None
            else self._highlighted_spike_color
        )
        for bunch, mask, labels in zip(self._displayed_bunchs, masks, group_labels):
            # `_draw_split_group_waveforms()` draws the waveforms in the colors of the groups.
            bunch.split_groups = labels
            cluster_id = None
            if self._highlighted_cluster_ids and bunch.index < len(self.cluster_ids or ()):
                cluster_id = self.cluster_ids[bunch.index]
            color = self._highlight_color(cluster_id, bunch.base_color)
            if mask is not None and mask.any():
                colors = np.tile(color, (len(mask), 1))
                colors[mask] = preview_color
                # `_plot_cluster()` flattens waveforms in spike-major,
                # channel-major order after its transpose.
                color = np.repeat(colors, len(bunch.channel_ids), axis=0)
                bunch.foreground = mask
            else:
                bunch.foreground = None
            bunch.color = color
        evaluated = [mask for mask in masks if mask is not None]
        self._preview_counts = (
            int(sum(mask.sum() for mask in evaluated)),
            int(sum(len(mask) for mask in evaluated)),
        )
        key = (
            self._highlighted_cluster_ids,
            tuple(preview_color),
            tuple(None if mask is None else np.packbits(mask).tobytes() for mask in masks),
            None if groups is None else np.asarray(groups.colors).tobytes(),
            tuple(None if labels is None else labels.tobytes() for labels in group_labels),
        )
        changed = key != self._preview_key
        self._preview_key = key
        return changed

    def _update_cluster_highlight(self):
        if self._displayed_bunchs and self._update_highlight_colors():
            self._render_bunchs()

    def set_highlighted_spike_ids(self, spike_ids=None, color=None):
        """Highlight displayed individual waveform traces by spike id.

        This rerenders the cached displayed data only; it never invokes a
        waveform provider.  Providers without per-trace ``spike_ids`` simply
        retain their ordinary cluster color.
        """
        if self.waveforms_type != 'waveforms' or spike_ids is None:
            spike_ids = ()
        self._highlighted_spike_color = color or self.highlighted_spike_color
        self._highlighted_spike_ids = np.unique(np.asarray(spike_ids, dtype=np.int64))
        if self._displayed_bunchs:
            self._update_highlight_colors()
            self._render_bunchs()

    def _split_preview_candidates(self):
        """The ids of the displayed individual waveforms, which the split preview of another
        view can draw."""
        if self.waveforms_type != 'waveforms':
            return None
        spike_ids = [
            np.asarray(bunch.spike_ids)
            for bunch in self._displayed_bunchs
            if bunch.get('spike_ids', None) is not None
            and bunch.data is not None
            and len(bunch.spike_ids) == len(bunch.data)
        ]
        return np.unique(np.concatenate(spike_ids)) if spike_ids else None

    def _show_split_preview(self):
        """Draw the displayed waveforms of the split preview of another view in the preview
        color."""
        if self._displayed_bunchs and self._update_highlight_colors():
            self._render_bunchs()

    def _update_split_preview(self, redraw=True):
        """Recolor the displayed waveforms of the split preview of another view, and draw the
        waveforms of its spikes that are not displayed."""
        changed = super()._update_split_preview(redraw=redraw)
        self._update_preview_waveforms(redraw=redraw)
        return changed

    # Waveforms of the split preview of another view
    # -------------------------------------------------------------------------

    def _preview_waveform_targets(self):
        """Return the spikes of the split selection of another view, such as the spikes
        inside a lasso, that the other view displays and this view does not, for every
        displayed cluster: a list of `Bunch(index, key, channel_ids, spike_ids)`.

        There are at most `split_preview_max_spikes` spikes in all, or `max_preview_waveforms`
        if the source of the preview has this attribute, evenly spread.

        """
        groups = self._shown_split_groups()
        if groups is not None:
            return self._split_group_targets(groups)
        preview = self._split_preview
        if (
            preview is None
            or preview[0] is self
            or self._spike_waveforms is None
            or self.waveforms_type != 'waveforms'
            or not self._displayed_bunchs
        ):
            return []
        spikes = preview[0]._own_split_preview_spikes()
        out = []
        for bunch in self._displayed_bunchs:
            if bunch.data is None or bunch.index >= len(self.cluster_ids or ()):
                continue
            cluster_id = self.cluster_ids[bunch.index]
            spike_ids = spikes.get(cluster_id)
            if spike_ids is None:
                continue
            shown = bunch.get('spike_ids', None)
            if shown is not None:
                spike_ids = np.setdiff1d(spike_ids, shown)
            if not len(spike_ids):
                continue
            channel_ids = tuple(int(c) for c in bunch.channel_ids)
            out.append(
                Bunch(
                    index=bunch.index,
                    key=(cluster_id, channel_ids, self._capture_key()),
                    channel_ids=channel_ids,
                    spike_ids=spike_ids,
                )
            )
        n_spikes = sum(len(t.spike_ids) for t in out)
        max_spikes = getattr(preview[0], 'max_preview_waveforms', self.split_preview_max_spikes)
        if n_spikes > max_spikes:
            for t in out:
                n = int(max_spikes * len(t.spike_ids) / n_spikes)
                t.spike_ids = _evenly_spaced(t.spike_ids, max(n, 1))
        return out

    def _missing_preview_waveforms(self, target):
        """The spikes of a target whose waveforms are not loaded yet."""
        cache = self._preview_wave_cache.get(target.key, {})
        return [int(s) for s in target.spike_ids if int(s) not in cache]

    def _update_preview_waveforms(self, redraw=True):
        """Choose the waveforms of the split preview of another view to draw, draw those
        already loaded, and load the others in the background."""
        self._preview_targets = tuple(self._preview_waveform_targets())
        # Keep the loaded waveforms of the displayed clusters only.
        keys = {t.key for t in self._preview_targets}
        self._preview_wave_cache = {
            key: cache for key, cache in self._preview_wave_cache.items() if key in keys
        }
        if any(self._missing_preview_waveforms(t) for t in self._preview_targets):
            self._preview_wave_timer.start(0)
        else:
            self._preview_wave_timer.stop()
        if redraw:
            self._draw_preview_waveforms()
            self.canvas.update()

    def _preview_waves_step(self):
        """Load the next batch of waveforms of the split preview of another view, draw the
        loaded ones, and schedule the next batch."""
        if self._closed:
            return
        for target in self._preview_targets:
            missing = self._missing_preview_waveforms(target)
            if not missing:
                continue
            spike_ids = np.asarray(missing[: self.split_preview_batch_size], dtype=np.int64)
            data = self._spike_waveforms(spike_ids, list(target.channel_ids))
            if data is None or len(data) != len(spike_ids):
                # Draw the waveforms already loaded only.
                logger.debug('Could not load the waveforms of the split preview.')
                target.spike_ids = np.setdiff1d(target.spike_ids, missing)
                continue
            cache = self._preview_wave_cache.setdefault(target.key, {})
            for spike_id, wave in zip(spike_ids, np.asarray(data, dtype=np.float32)):
                cache[int(spike_id)] = wave
            # Every drawing uploads all the waveforms again: draw them each time that their
            # number has doubled, and at the end, not after every batch.
            n_missing = sum(len(self._missing_preview_waveforms(t)) for t in self._preview_targets)
            n_loaded = sum(len(t.spike_ids) for t in self._preview_targets) - n_missing
            n_drawn = sum(len(w.spike_ids) for w in self._preview_waves)
            if not n_missing or n_loaded >= 2 * n_drawn:
                self._draw_preview_waveforms()
                self.canvas.update()
                if self._split_groups is not None:
                    self.update_status()
            self._preview_wave_timer.start(0)
            return

    def _draw_preview_waveforms(self):
        """Draw the loaded waveforms of the split preview of another view that are not
        displayed, in `split_preview_color` like the displayed ones, or hide them."""
        groups = self._shown_split_groups()
        if groups is not None:
            self.split_preview_waveform_visual.hide()
            self._draw_split_group_waveforms(groups)
            return
        self.split_group_waveform_visual.hide()
        self._split_groups_key = None
        visual = self.split_preview_waveform_visual
        bunchs = {bunch.index: bunch for bunch in self._displayed_bunchs}
        to_draw = []
        for target in self._preview_targets:
            bunch = bunchs.get(target.index)
            cache = self._preview_wave_cache.get(target.key, {})
            spike_ids = [int(s) for s in target.spike_ids if int(s) in cache]
            if bunch is None or not spike_ids or self.data_bounds is None:
                continue
            to_draw.append((target, bunch, cache, spike_ids))
        if not to_draw:
            self._preview_waves = ()
            visual.hide()
            return
        key = (
            tuple(self.channel_ids),
            tuple(self.data_bounds),
            tuple(self.split_preview_color),
            self.overlap,
            tuple(
                (target.index, target.key, bunch.offset, bunch.n_clu, tuple(spike_ids))
                for target, bunch, _, spike_ids in to_draw
            ),
        )
        visual.show()
        if key == self._preview_waves_key and self._preview_waves:
            return
        drawn = []
        visual.reset_batch()
        visual.color = self.split_preview_color
        _, y0, _, y1 = self.data_bounds
        for target, bunch, cache, spike_ids in to_draw:
            wave = np.stack([cache[s] for s in spike_ids])
            n_spikes, n_samples, _ = wave.shape
            t = get_linear_x(1, n_samples).ravel()
            t = _overlap_transform(t, offset=bunch.offset, n=bunch.n_clu, overlap=self.overlap)
            box_index = np.tile(
                _index_of(np.asarray(target.channel_ids), self.channel_ids), n_spikes
            )
            y = np.transpose(wave, (0, 2, 1)).reshape((-1, n_samples))
            # Normalized here: the visual would repeat the bounds for every point.
            visual.add_batch_data(
                x=[t] * len(y),
                y=2 * (y - y0) / (y1 - y0) - 1,
                box_index=np.repeat(box_index, n_samples),
            )
            drawn.append(Bunch(index=target.index, spike_ids=np.asarray(spike_ids), data=wave))
        self._preview_waves = tuple(drawn)
        self._preview_waves_key = key
        # Moving a threshold slider replaces the waveforms many times.
        self.canvas.free_visual_data(visual)
        self.canvas.update_visual(visual)
        # The data is uploaded: do not keep it twice.
        visual.reset_batch()

    # Groups of the seeds of the Feature View
    # -------------------------------------------------------------------------

    def _on_split_groups_changed(self, sender, groups=None):
        """Draw the waveforms in the colors of the groups that the seeds of the Feature View make,
        or in the colors of their clusters again."""
        if getattr(sender, 'gui', None) is not self.gui:
            return
        if groups is None and self._split_groups is None:
            return
        self._split_groups = groups
        self._split_group_labels = {}
        if not self._displayed_bunchs:
            return
        self._update_preview_waveforms(redraw=False)
        if self._update_highlight_colors():
            self._render_bunchs()
        else:
            self._draw_preview_waveforms()
            self.canvas.update()
            self.update_status()

    def _shown_split_groups(self):
        """Return the groups of the seeds of the Feature View if this view draws them, or None.
        They are drawn on the individual waveforms only."""
        if (
            self._split_groups is None
            or self.waveforms_type != 'waveforms'
            or self.split_boxes
            or self._split_preview is not None
        ):
            return None
        return self._split_groups

    def _split_group_labels_of(self, bunch):
        """Return the groups of the displayed waveforms of a cluster, -1 for those in no group, or
        None if they are not known."""
        groups = self._shown_split_groups()
        spike_ids = bunch.get('spike_ids', None)
        if (
            groups is None
            or spike_ids is None
            or bunch.data is None
            or not len(bunch.data)
            or len(spike_ids) != len(bunch.data)
            or bunch.index >= len(self._displayed_cluster_ids)
        ):
            return None
        cluster_id = self._displayed_cluster_ids[bunch.index]
        if cluster_id not in groups.displayed:
            return None
        # The features of these spikes are loaded once for the same groups.
        key = (cluster_id, np.asarray(spike_ids).tobytes())
        if key not in self._split_group_labels:
            self._split_group_labels[key] = groups.get_labels(spike_ids)
        return self._split_group_labels[key]

    @staticmethod
    def _displayed_split_groups(groups, cluster_id, spike_ids):
        """Return the groups of spikes that the Feature View displays."""
        displayed, labels = groups.displayed[cluster_id]
        return labels[np.searchsorted(displayed, spike_ids)]

    def _split_group_colors(self, groups, cluster_id, alpha):
        """Return the color of every group, and in the last row that of the waveforms in no
        group."""
        colors = [*groups.colors, self.no_split_group_color]
        return np.array([self._highlight_color(cluster_id, (*c[:3], alpha)) for c in colors])

    def _split_group_targets(self, groups):
        """Return the spikes whose waveforms are drawn besides the displayed ones, like
        `_preview_waveform_targets()`, so that every group has as many waveforms as the view shows
        for a cluster, if the Feature View displays enough spikes of the group."""
        if self._spike_waveforms is None:
            return []
        n_groups = len(groups.colors)
        n_shown, n_max = np.zeros(n_groups, dtype=np.int64), 0
        bunchs, spikes = [], []
        for bunch in self._displayed_bunchs:
            shown = self._split_group_labels_of(bunch)
            if shown is None:
                continue
            n_shown += np.bincount(shown[shown >= 0], minlength=n_groups)
            n_max = max(n_max, len(shown))
            spike_ids, labels = groups.displayed[self._displayed_cluster_ids[bunch.index]]
            keep = (labels >= 0) & ~np.isin(spike_ids, bunch.spike_ids)
            spikes.append(np.c_[np.full(keep.sum(), len(bunchs)), spike_ids[keep], labels[keep]])
            bunchs.append(bunch)
        if not bunchs:
            return []
        spikes = np.concatenate(spikes)
        # The choice does not depend on the groups, so that most of the waveforms stay the same, and
        # are not loaded again, when a seed is added or removed.
        spikes = spikes[np.argsort(_shuffling_key(spikes[:, 1]), kind='stable')]
        chosen = np.concatenate(
            [
                np.flatnonzero(spikes[:, 2] == k)[: max(0, n_max - n_shown[k])]
                for k in range(n_groups)
            ]
        )
        out = []
        for i, bunch in enumerate(bunchs):
            spike_ids = np.sort(spikes[chosen][spikes[chosen, 0] == i, 1])
            if not len(spike_ids):
                continue
            channel_ids = tuple(int(c) for c in bunch.channel_ids)
            cluster_id = self._displayed_cluster_ids[bunch.index]
            out.append(
                Bunch(
                    index=bunch.index,
                    key=(cluster_id, channel_ids, self._capture_key()),
                    channel_ids=channel_ids,
                    spike_ids=spike_ids,
                )
            )
        return out

    def _draw_split_group_waveforms(self, groups):
        """Draw the displayed waveforms and the loaded ones of `_split_group_targets()` in the
        colors of the groups. The waveforms of all the groups are mixed: a group drawn over the
        others would hide them where they have the same shape."""
        visual = self.split_group_waveform_visual
        waves = []
        for bunch in self._displayed_bunchs:
            if bunch.split_groups is not None:
                waves.append((bunch, bunch.channel_ids, bunch.spike_ids, bunch.data))
        n_displayed = len(waves)
        bunchs = {bunch.index: bunch for bunch in self._displayed_bunchs}
        for target in self._preview_targets:
            cache = self._preview_wave_cache.get(target.key, {})
            spike_ids = np.array([s for s in target.spike_ids if int(s) in cache], dtype=np.int64)
            if target.index in bunchs and len(spike_ids):
                data = np.stack([cache[int(s)] for s in spike_ids])
                waves.append((bunchs[target.index], target.channel_ids, spike_ids, data))
        self._preview_waves = tuple(
            Bunch(index=bunch.index, spike_ids=spike_ids, data=data)
            for bunch, _, spike_ids, data in waves[n_displayed:]
        )
        if not waves or self.data_bounds is None:
            self._split_groups_key = None
            visual.hide()
            return
        visual.show()
        # The colors and the groups of the displayed waveforms are in `_preview_key`.
        key = (
            self._preview_key,
            tuple(self.channel_ids),
            tuple(self.data_bounds),
            self.overlap,
            tuple((wave.index, wave.spike_ids.tobytes()) for wave in self._preview_waves),
        )
        drawn_bunchs, drawn_key = self._split_groups_key or (None, None)
        if drawn_bunchs is self._displayed_bunchs and drawn_key == key:
            return
        self._split_groups_key = (self._displayed_bunchs, key)

        _, y0, _, y1 = self.data_bounds
        x, y, box_index, color, order = [], [], [], [], []
        for bunch, channel_ids, spike_ids, data in waves:
            cluster_id = self._displayed_cluster_ids[bunch.index]
            if data is bunch.data:
                labels = bunch.split_groups
            else:
                labels = self._displayed_split_groups(groups, cluster_id, spike_ids)
            n_spikes, n_samples, n_channels = data.shape
            t = get_linear_x(1, n_samples).ravel()
            t = _overlap_transform(t, offset=bunch.offset, n=bunch.n_clu, overlap=self.overlap)
            x.extend([t] * (n_spikes * n_channels))
            # Normalized here: the visual would repeat the bounds for every point.
            traces = np.transpose(data, (0, 2, 1)).reshape((-1, n_samples))
            y.extend(2 * (traces - y0) / (y1 - y0) - 1)
            box_index.append(
                np.tile(_index_of(np.asarray(channel_ids), self.channel_ids), n_spikes)
            )
            colors = self._split_group_colors(
                groups, cluster_id if self._highlighted_cluster_ids else None, bunch.base_color[3]
            )
            color.append(np.repeat(colors[labels], n_channels, axis=0))
            # The waveforms in no group are behind the others.
            rank = np.where(labels < 0, -1, _shuffling_key(spike_ids))
            order.append(np.repeat(rank, n_channels))
        order = np.argsort(np.concatenate(order), kind='stable')
        x, y = [x[i] for i in order], [y[i] for i in order]
        visual.reset_batch()
        visual.add_batch_data(
            x=x,
            y=y,
            color=np.concatenate(color)[order],
            box_index=np.repeat(np.concatenate(box_index)[order], [len(t) for t in x]),
        )
        self.canvas.free_visual_data(visual)
        self.canvas.update_visual(visual)
        # The data is uploaded: do not keep it twice.
        visual.reset_batch()

    def _split_groups_status(self, rich=False):
        """Describe the groups in the status bar: how many waveforms have the color of every group,
        with these colors if `rich` is True."""
        if self._split_groups is None or not self._displayed_bunchs:
            return ''
        if self.waveforms_type != 'waveforms':
            return 'show the individual waveforms to see the seed groups'
        groups = self._shown_split_groups()
        labels = [self._split_group_labels_of(bunch) for bunch in self._displayed_bunchs]
        labels = [group for group in labels if group is not None]
        if not labels:
            return ''
        for wave in self._preview_waves:
            cluster_id = self._displayed_cluster_ids[wave.index]
            labels.append(self._displayed_split_groups(groups, cluster_id, wave.spike_ids))
        labels = np.concatenate(labels)
        counts = np.bincount(labels[labels >= 0], minlength=len(groups.colors))
        status = f'seed groups: {groups_legend(groups.colors, counts, rich=rich)} waveforms'
        n_missing = np.count_nonzero(labels < 0)
        if n_missing:
            status += f', {n_missing:,} without features'
        return status

    def update_status(self):
        """Show the status of the view, with the colors of the groups of the seeds of the Feature
        View."""
        text = self._split_groups_status()
        if not text or not hasattr(self, 'dock'):
            return super().update_status()
        rest = f'{self.status} {self.ex_status}'.strip()
        self.dock.set_status(
            f'{text} · {rest}',
            rich_text=f'{self._split_groups_status(rich=True)} · {escape(rest)}',
        )

    def _refresh_split_boxes(self):
        """Redraw the boxes, and recolor the waveforms only if the passing set changed."""
        self._schedule_capture()
        if self._displayed_bunchs and self._update_highlight_colors():
            self._render_bunchs()
            return
        self._update_split_box_visuals()
        self._update_capture_visuals()
        self.canvas.update()
        self.update_status()

    def _render_bunchs(self):
        """Render cached waveform bunches without reloading their providers."""
        bunchs = self._displayed_bunchs
        if not bunchs:
            return

        self._current_visual.reset_batch()
        self.error_band_visual.reset_batch()
        self.line_visual.reset_batch()
        self.tick_visual.reset_batch()
        for bunch in bunchs:
            self._plot_cluster(bunch)
        # Waveforms are drawn in the order they are added: the highlighted ones of all clusters
        # come last, in front of the others.
        for bunch in bunchs:
            if bunch.get('foreground', None) is not None and bunch.split_groups is None:
                self._plot_traces(bunch, bunch.foreground)
        self.canvas.update_visual(self.tick_visual)
        self.canvas.update_visual(self.line_visual)
        # The groups of the seeds of the Feature View are drawn by another visual.
        has_traces = bool(self._current_visual._acc.items)
        if has_traces:
            self.canvas.update_visual(self._current_visual)
        if self.error_band_visual._acc.items:
            self.canvas.update_visual(self.error_band_visual)
            self.error_band_visual.show()
        else:
            self.error_band_visual.hide()

        self._plot_labels(self.channel_ids, len(self.cluster_ids), self._channel_labels)

        # Only show the current waveform visual.
        if self._current_visual == self.waveform_visual:
            self.waveform_visual.show()
            self.waveform_agg_visual.hide()
        elif self._current_visual == self.waveform_agg_visual:
            self.waveform_agg_visual.show()
            self.waveform_visual.hide()
        if not has_traces:
            self._current_visual.hide()

        self._update_split_box_visuals()
        self._update_capture_visuals()
        self._draw_preview_waveforms()
        self.canvas.update()
        self.update_status()

    def _plot_traces(self, bunch, which=None):
        """Add the waveforms of a bunch to the current visual, or only those in the boolean
        array `which`, with one value per waveform."""
        wave = bunch.data
        channel_ids_loc = bunch.channel_ids

        n_channels = len(channel_ids_loc)
        masks = bunch.get('masks', np.ones((wave.shape[0], n_channels)))
        # By default, this is 0, 1, 2 for the first 3 clusters.
        # But it can be customized when displaying several sets
        # of waveforms per cluster.

        n_spikes_clu, n_samples = wave.shape[:2]
        assert wave.shape[2] == n_channels
        assert masks.shape == (n_spikes_clu, n_channels)

        color = bunch.color
        if which is not None:
            if not which.any():
                return
            wave, masks = wave[which], masks[which]
            # One color per waveform and channel, see `_update_highlight_colors()`.
            color = np.reshape(color, (n_spikes_clu, n_channels, 4))[which].reshape((-1, 4))
            n_spikes_clu = len(wave)

        # Raw waveform traces within this cluster all share one time axis.
        # PlotVisual can retain that single row until it assembles the final
        # vertex buffer, avoiding a full tiled x array. PlotAggVisual still
        # requires the historical two-dimensional input.
        if self._current_visual == self.waveform_visual:
            t = get_linear_x(1, n_samples).ravel()
        else:
            t = get_linear_x(n_spikes_clu * n_channels, n_samples)
        t = _overlap_transform(t, offset=bunch.offset, n=bunch.n_clu, overlap=self.overlap)
        # HACK: on the GPU, we get the actual masks with fract(masks)
        # since we add the relative cluster index. We need to ensure
        # that the masks is never 1.0, otherwise it is interpreted as
        # 0.
        eps = 0.001
        masks = eps + (1 - 2 * eps) * masks
        # NOTE: we add the cluster index which is used for the
        # computation of the depth on the GPU.
        masks += bunch.index

        # Generate the box index (one number per channel).
        box_index = _index_of(channel_ids_loc, self.channel_ids)
        box_index = np.tile(box_index, n_spikes_clu)

        # Find the correct number of vertices depending on the current waveform visual.
        if self._current_visual == self.waveform_visual:
            # PlotVisual
            box_index = np.repeat(box_index, n_samples)
            assert box_index.size == n_spikes_clu * n_channels * n_samples
        else:
            # PlotAggVisual
            box_index = np.repeat(box_index, 2 * (n_samples + 2))
            assert box_index.size == n_spikes_clu * n_channels * 2 * (n_samples + 2)

        # Generate the waveform array.
        wave = np.transpose(wave, (0, 2, 1))
        nw = n_spikes_clu * n_channels
        wave = wave.reshape((nw, n_samples))

        assert self.data_bounds is not None
        self._current_visual.add_batch_data(
            x=t,
            y=wave,
            color=color,
            masks=masks,
            box_index=box_index,
            data_bounds=self.data_bounds,
        )

    def _plot_cluster(self, bunch):
        """Add the waveforms of a bunch, without those drawn later in front of the others, and
        its error bands and axes."""
        wave = bunch.data
        if wave is None or not wave.size:
            return
        foreground = bunch.get('foreground', None)
        if bunch.get('split_groups', None) is None:
            self._plot_traces(bunch, ~foreground if foreground is not None else None)
        channel_ids_loc = bunch.channel_ids
        n_channels = len(channel_ids_loc)
        self._plot_error_band(bunch)

        # Waveform axes.
        # --------------

        # Horizontal y=0 lines.
        ax_db = self.data_bounds
        a, b = _overlap_transform(
            np.array([-1, 1]), offset=bunch.offset, n=bunch.n_clu, overlap=self.overlap
        )
        box_index = _index_of(channel_ids_loc, self.channel_ids)
        box_index = np.repeat(box_index, 2)
        # The zero axis is shared by all waveforms in a channel. Drawing it once
        # per spike only overdraws identical opaque lines and makes multi-cluster
        # selections generate up to hundreds of times more geometry than needed.
        hpos = np.tile([[a, 0, b, 0]], (n_channels, 1))
        assert box_index.size == hpos.shape[0] * 2
        self.line_visual.add_batch_data(
            pos=hpos,
            color=self.ax_color,
            data_bounds=ax_db,
            box_index=box_index,
        )

        # Vertical ticks every millisecond.
        steps = np.arange(np.round(self.wave_duration * 1000))
        # A vline every millisecond.
        x = 0.001 * steps
        # Scale to [-1, 1], same coordinates as the waveform points.
        x = -1 + 2 * x / self.wave_duration
        # Take overlap into account.
        x = _overlap_transform(x, offset=bunch.offset, n=bunch.n_clu, overlap=self.overlap)
        x = np.tile(x, len(channel_ids_loc))
        # Generate the box index.
        box_index = _index_of(channel_ids_loc, self.channel_ids)
        box_index = np.repeat(box_index, x.size // len(box_index))
        assert x.size == box_index.size
        self.tick_visual.add_batch_data(
            x=x,
            y=np.zeros_like(x),
            data_bounds=ax_db,
            box_index=box_index,
        )

    def _plot_error_band(self, bunch):
        """Add the current error bands of a bunch, if it has any, to the band visual."""
        band = self._error_band_edges(bunch)
        if band is None:
            return
        n_traces, n_samples, n_channels = bunch.data.shape
        if n_samples < 2:
            return
        # One band per trace and channel, in the order of `_plot_cluster()`.
        lower, upper = (np.transpose(e, (0, 2, 1)).reshape((-1, n_samples)) for e in band)
        n_bands = lower.shape[0]
        # Every band is a triangle strip zigzagging between its lower and upper edges. Its
        # first and last vertices are repeated, so that the triangles joining consecutive
        # bands in the batch are degenerate and not drawn.
        n_vertices = 2 * n_samples + 2
        y = np.empty((n_bands, n_vertices))
        y[:, 1:-1:2] = lower
        y[:, 2:-1:2] = upper
        y[:, 0] = lower[:, 0]
        y[:, -1] = upper[:, -1]
        t = get_linear_x(1, n_samples).ravel()
        t = _overlap_transform(t, offset=bunch.offset, n=bunch.n_clu, overlap=self.overlap)
        x = np.repeat(t, 2)
        x = np.r_[x[0], x, x[-1]]
        pos = np.c_[np.tile(x, n_bands), y.ravel()]
        box_index = _index_of(bunch.channel_ids, self.channel_ids)
        box_index = np.repeat(np.tile(box_index, n_traces), n_vertices)
        color = tuple(bunch.base_color[:3]) + (self.error_band_alpha,)
        self.error_band_visual.add_batch_data(
            pos=Range(self.data_bounds, NDC).apply(pos),
            color=color,
            box_index=box_index,
        )

    def _plot_labels(self, channel_ids, n_clusters, channel_labels):
        self._update_header_labels()
        # Add channel labels.
        if not self.do_show_labels:
            return
        self.text_visual.reset_batch()
        primary = self._primary_channel_colors()
        marks = self.primary_channel_visual
        marks.reset_batch()
        for i, ch in enumerate(channel_ids):
            label = str(channel_labels[ch])
            colors = primary.get(ch, [])
            self.text_visual.add_batch_data(
                pos=[-1, 0],
                text=label,
                anchor=[-1.25, 0],
                color=colors[0] if len(colors) == 1 else None,
                box_index=i,
            )
            # One mark per cluster above the label, from left to right, starting at its right
            # edge: there is no room left of the labels at the left edge of the view. The anchor
            # is in units of the size of the string, here a single character.
            for k, color in enumerate(colors):
                marks.add_batch_data(
                    pos=[-1, 0],
                    text='*',
                    anchor=[-0.25 * len(label) - 1 + 2 * k, 1.8],
                    color=color,
                    box_index=i,
                )
        self.canvas.update_visual(self.text_visual)
        if primary:
            self.canvas.update_visual(marks)
            marks.show()
        else:
            marks.hide()

    def _primary_channel_colors(self):
        """Return the colors of the displayed clusters that every channel is the primary
        channel of, as a dict `{channel_id: [color, ...]}`."""
        out = {}
        if not self.show_primary_channel or self._best_channel is None:
            return out
        for bunch in self._displayed_bunchs:
            cluster_id = self._displayed_cluster_ids[bunch.index]
            if cluster_id not in self._primary_channels:
                self._primary_channels[cluster_id] = self._best_channel(cluster_id)
            color = self._highlight_color(cluster_id, tuple(bunch.base_color[:3]) + (1.0,))
            colors = out.setdefault(self._primary_channels[cluster_id], [])
            # A cluster may have several sets of waveforms.
            if color not in colors:
                colors.append(color)
        return out

    # Cluster and shank labels
    # -------------------------------------------------------------------------

    def _label_size(self, text):
        """Return the width and height, in pixels, of a cluster or shank label."""
        visual = self.header_text_visual
        # The shader draws glyphs at half the size of their cell in the texture.
        scale = visual.font_size / 24
        n_rows, n_cols = visual._tex.shape[:2]
        return len(text) * (n_cols // 16) * scale, (n_rows // 6) * scale

    def _layout_header_labels(self, zoom=(1.0, 1.0), probe_scaling=(1.0, 1.0)):
        """Place the labels of the clusters and of the shanks above the waveforms.

        Return a list of `Bunch(text, color, box_index, rect, origin)`. `rect` is the rectangle
        `(x0, y0, x1, y1)` of the label and `origin` the point `(x, y)` that it follows, the
        middle of the top edge of the channel subplot of index `box_index`. They are in pixels
        from the bottom left corner of the canvas, at the given zoom level and probe scaling,
        and before panning.

        """
        bunchs = [b for b in self._displayed_bunchs if b.data is not None and b.data.size]
        if not self.do_show_labels or not bunchs or not self.channel_ids:
            return []
        size = np.asarray(self.canvas.get_size(), dtype=np.float64)
        zoom = np.asarray(zoom, dtype=np.float64)

        def _to_pixels(ndc):
            return (np.asarray(ndc) * zoom + 1.0) * 0.5 * size

        boxed = self.canvas.boxed
        center = np.asarray(boxed.box_pos, dtype=np.float64) * np.asarray(probe_scaling)
        half_width = boxed.box_size[0] * boxed._box_scaling[0]
        # The top of the channel subplots does not move when the waveforms are scaled up, or the
        # labels would leave the view.
        top = _to_pixels(np.c_[center[:, 0], center[:, 1] + boxed.box_size[1]])
        # Horizontal extent of all channels: labels inside it stay inside it.
        left, right = _to_pixels([[-1.0, -1.0], [1.0, 1.0]])[:, 0]

        channel_ids = np.asarray(self.channel_ids)
        shanks = (
            np.array([self._shank_labels[c] for c in channel_ids])
            if self._shank_labels is not None
            else np.full(len(channel_ids), '')
        )
        columns = _channel_columns(boxed.box_pos[:, 0], boxed.box_size[0])

        # The labels of every cluster, at the top of every column of channels of every shank.
        labels = []
        for bunch in bunchs:
            cluster_id = self._displayed_cluster_ids[bunch.index]
            text = str(cluster_id)
            color = self._highlight_color(cluster_id, tuple(bunch.base_color[:3]) + (1.0,))
            # When the waveforms of all clusters overlap, their labels are still side by side.
            slot = float(_overlap_transform(0.0, offset=bunch.offset, n=bunch.n_clu))
            highest = {}
            for i in np.unique(_index_of(np.asarray(bunch.channel_ids), channel_ids)):
                key = (shanks[i], columns[i])
                if key not in highest or center[i, 1] > center[highest[key], 1]:
                    highest[key] = i
            for i in highest.values():
                x = center[i, 0] + slot * half_width
                labels.append((top[i, 1], _to_pixels([x, 0.0])[0], text, color, i))
        # Stack the labels from the bottom up, and from left to right.
        labels.sort(key=lambda label: label[:2])

        out = []

        def _add(text, color, i, x, y, gap):
            w, h = self._label_size(text)
            x0 = x - 0.5 * w
            if left <= x <= right:
                x0 = max(min(x0, right - w), left)
            y0 = _stack_label((x0, y, x0 + w, y + h), [label.rect for label in out], gap)
            out.append(
                Bunch(
                    text=text,
                    color=color,
                    box_index=int(i),
                    rect=(x0, y0, x0 + w, y0 + h),
                    origin=tuple(top[i]),
                )
            )

        for y, x, text, color, i in labels:
            _add(text, color, i, x, y, gap=0.5 * self._label_size(' ')[0])

        if self._shank_labels is None:
            return out
        # The labels of the shanks, above those of their clusters.
        highest = {}
        for label in out:
            shank = shanks[label.box_index]
            if shank not in highest or label.rect[3] > highest[shank].rect[3]:
                highest[shank] = label
        for shank, label in sorted(highest.items(), key=lambda item: item[1].rect[3]):
            x = top[shanks == shank, 0]
            # Follow the same channel as the cluster label just below. The box positions are
            # rounded on the GPU, so labels following different channels shift when zoomed in.
            _add(
                str(shank),
                self.shank_label_color,
                label.box_index,
                0.5 * (x.min() + x.max()),
                label.rect[3],
                gap=self._label_size(' ')[0],
            )
        return out

    def _update_header_labels(self):
        """Draw the labels of the clusters and of the shanks above the waveforms."""
        labels = self._layout_header_labels(
            zoom=self.canvas.panzoom._zoom_aspect(),
            probe_scaling=self.canvas.boxed._layout_scaling,
        )
        self._header_labels = tuple(labels)
        visual = self.header_text_visual
        if not labels:
            visual.hide()
            return
        # The labels follow the top of a channel subplot, whose height is scaled with the
        # waveforms, with an offset in pixels given in units of the size of the label.
        y = 1.0 / self.canvas.boxed._box_scaling[1]
        rects = np.array([label.rect for label in labels])
        origins = np.array([label.origin for label in labels])
        self.canvas.update_visual(
            visual,
            pos=np.tile([[0.0, y]], (len(labels), 1)),
            text=[label.text for label in labels],
            anchor=1.0 + 2.0 * (rects[:, :2] - origins) / (rects[:, 2:] - rects[:, :2]),
            color=np.array([label.color for label in labels]),
            # The text visual has six vertices per character.
            box_index=np.repeat(
                [label.box_index for label in labels], [6 * len(label.text) for label in labels]
            ),
        )
        visual.show()

    def _update_boxes(self):
        """Update the positions of the channel subplots as a function of the displayed channels,
        leaving room for the cluster and shank labels at the top of the view.

        The room does not depend on the zoom level and on the probe scaling, so that the
        waveforms do not move when the view is resized slightly.

        """
        if not self.channel_ids:
            return
        boxed = self.canvas.boxed
        boxed.update_boxes(_get_box_pos(self._displayed_bunchs, self.channel_ids))
        height = self.canvas.get_size()[1]
        # The vertical scaling that brings the top of every label below the top of the view,
        # keeping the bottom of the view fixed.
        scale = 1.0
        for label in self._layout_header_labels():
            above = label.rect[3] - label.origin[1]
            if label.origin[1] > 0:
                scale = min(scale, (height - above) / label.origin[1])
        # Keep at least half of the view for the waveforms.
        scale = max(scale, 0.5)
        boxed.box_pos[:, 1] = (boxed.box_pos[:, 1] + 1.0) * scale - 1.0
        boxed.box_size = (boxed.box_size[0], boxed.box_size[1] * scale)

    def _on_layout_updated(self, sender=None, *args):
        """Place the cluster and shank labels again after a zoom or a change of scaling."""
        if self._displayed_bunchs:
            self._update_header_labels()
            self.canvas.update()

    def _on_canvas_resize(self, sender, width, height):
        """The room for the labels, whose size is fixed, depends on the height of the view."""
        if self._displayed_bunchs:
            self._update_boxes()
            # This places the labels too.
            self.canvas.boxed.update()

    def plot(self, **kwargs):
        """Update the view with the current cluster selection."""
        if not self.cluster_ids:
            return
        bunchs = self.get_clusters_data()
        if not bunchs:
            return
        self._clear_hover()
        self._displayed_cluster_ids = tuple(self.cluster_ids)
        self._primary_channels = {}
        self._displayed_bunchs = bunchs
        if self.waveforms_type != 'waveforms':
            self._highlighted_spike_ids = np.array([], dtype=np.int64)

        # All channel ids appearing in all selected clusters.
        channel_ids = sorted(set(_flatten([d.channel_ids for d in bunchs])))
        self.channel_ids = channel_ids
        if bunchs[0].data is not None:
            self.wave_duration = bunchs[0].data.shape[1] / float(self.sample_rate)
        else:  # pragma: no cover
            self.wave_duration = 1.0

        # Channel labels.
        channel_labels = {}
        for d in bunchs:
            chl = d.get('channel_labels', [f'{ch}' for ch in d.channel_ids])
            channel_labels.update(
                {channel_id: chl[i] for i, channel_id in enumerate(d.channel_ids)}
            )
        self._channel_labels = channel_labels

        # Update the Boxed box positions as a function of the selected channels.
        self._update_boxes()

        self.data_bounds = self.data_bounds or self._get_data_bounds(bunchs)

        # The waveforms of the split preview of another view, among those now displayed.
        self._update_split_preview(redraw=False)
        self._update_highlight_colors()
        # Count the captured spikes again if the waveforms have changed, after a change of the
        # raw data filter for example.
        self._schedule_capture()
        self._render_bunchs()

    def _has_split_selection(self):
        return bool(self.split_boxes) or super()._has_split_selection()

    def on_select(self, sender=None, cluster_ids=None, **kwargs):
        """Clear transient highlighting when the displayed selection changes."""
        self._highlighted_spike_ids = np.array([], dtype=np.int64)
        if list(cluster_ids or ()) != [self._split_cluster_id]:
            # Boxes belong to the waveforms of one cluster. The new selection is plotted
            # just below, so there is nothing to redraw here. Compare with the boxes' own
            # cluster: a hidden view updates `cluster_ids` without calling this method.
            self._reset_split_boxes()
        if self._split_groups is not None and (
            frozenset(cluster_ids or ()) != self._split_groups.cluster_ids
        ):
            # A hidden Feature View does not know yet that its seeds are for other clusters.
            self._split_groups = None
        self._split_group_labels = {}
        self._clear_hover()
        self._displayed_bunchs = ()
        super().on_select(cluster_ids=cluster_ids, **kwargs)

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)

        self.actions.add(
            self.toggle_waveform_overlap,
            checkable=True,
            checked=self.overlap,
            icon='f5fd',
            tooltip='Overlap the waveforms of the clusters',
        )
        self.actions.add(
            self.toggle_show_labels,
            checkable=True,
            checked=self.do_show_labels,
            icon='f02b',
            tooltip='Show the labels',
        )
        self.actions.add(
            self.previous_waveforms_type, icon='f83e+f0d9', tooltip='Previous type of waveforms'
        )
        self.actions.add(
            self.next_waveforms_type, icon='f83e+f0da', tooltip='Next type of waveforms'
        )
        self.actions.add(
            self.toggle_mean_waveforms,
            checkable=True,
            checked=self.waveforms_type == 'mean_waveforms',
            icon='f55b',
            tooltip='Show the mean waveforms',
        )
        if self._set_spike_sample is not None:
            self.actions.add(
                self.refresh_waveform_sample,
                set_busy=True,
                icon='f074',
                tooltip='Show the waveforms of a different sample of spikes',
            )
            button = self.dock.add_button(
                callback=lambda checked: self.actions.get('refresh_waveform_sample').trigger(),
                name='refresh_waveform_sample',
                icon='f074',
            )
            shortcut = self.shortcuts.get('refresh_waveform_sample')
            label = 'Show the waveforms of a different sample of spikes'
            button.setToolTip(f'{label} ({shortcut})' if shortcut else label)

        # Error band actions.
        def _make_error_band_action(name):
            def callback():
                self.error_band = name

            return callback

        self.actions.add_view_submenu(
            'Error band of the mean waveforms',
            icon='f1fe',
            tooltip='Choose the error band of the mean waveforms',
        )
        for name, label in WAVEFORM_ERROR_BANDS.items():
            self.actions.add(
                _make_error_band_action(name),
                show_shortcut=False,
                name=f'Show error band: {label}',
                alias=f'error_band_{name}',
                docstring=f'Draw the {label} error band behind the mean waveforms.'
                if name != 'none'
                else 'Draw no error band behind the mean waveforms.',
                view_submenu='Error band of the mean waveforms',
            )
        self.actions.add(
            self.previous_error_band, icon='f1fe+f0d9', tooltip='Previous type of error band'
        )
        self.actions.add(self.next_error_band, icon='f1fe+f0da', tooltip='Next type of error band')
        self.actions.add(
            self.toggle_show_primary_channel,
            checkable=True,
            checked=self.show_primary_channel,
            show_shortcut=False,
            icon='f069',
            tooltip='Mark the best channel of every cluster',
        )
        self.actions.add(
            self.toggle_highlight_waveform_on_hover,
            checkable=True,
            checked=self.highlight_waveform_on_hover,
            show_shortcut=False,
            icon='f245',
            tooltip='Highlight the waveform under the mouse',
        )
        self.actions.add(
            self.clear_waveform_split_boxes,
            show_shortcut=False,
            icon='f12d',
            tooltip='Clear the split boxes',
        )
        self.actions.separator()
        self._add_split_box_gestures()

        connect(self.on_request_split)
        connect(self._on_split_groups_changed, event='split_groups_changed')
        # The seeds may have been placed before this view was added.
        emit('request_split_groups', self)
        connect(self._on_layout_updated, event='layout_updated', sender=self.canvas.boxed)
        connect(self._on_layout_updated, event='zoom', sender=self.canvas.panzoom)
        connect(self._on_canvas_resize, event='resize', sender=self.canvas)

        @connect(event='close_view', sender=self)
        def on_close_view(view, gui):
            self._capture_timer.stop()
            self._preview_wave_timer.stop()
            self._preview_wave_cache = {}
            self._capture = None
            self._capture_cache = None
            # The other views stop highlighting the spike of the waveform under the cursor.
            self._hovered_trace = None
            self._send_hovered_trace()
            unconnect(self.on_request_split)
            unconnect(self._on_split_groups_changed)
            unconnect(self._on_layout_updated)
            unconnect(self._on_canvas_resize)
            unconnect(on_close_view)

        # Box scaling.
        self.actions.add(self.widen, icon='f337+f067', tooltip='Wider waveforms')
        self.actions.add(self.narrow, icon='f337+f068', tooltip='Narrower waveforms')
        self.actions.separator()

        # Probe scaling.
        self.actions.add(
            self.extend_horizontally, icon='f0db+f067', tooltip='Move the channels apart sideways'
        )
        self.actions.add(
            self.shrink_horizontally, icon='f0db+f068', tooltip='Move the channels closer sideways'
        )
        self.actions.separator()

        self.actions.add(
            self.extend_vertically, icon='f338+f067', tooltip='Move the channels apart vertically'
        )
        self.actions.add(
            self.shrink_vertically, icon='f338+f068', tooltip='Move the channels closer vertically'
        )
        self.actions.separator()

    @property
    def boxed(self):
        """Layout instance."""
        return self.canvas.boxed

    @property
    def status(self):
        parts = [self.waveforms_type]
        if self._displayed_bunchs and any(
            b.get('error_bands', None) for b in self._displayed_bunchs
        ):
            parts.append(f'error band: {WAVEFORM_ERROR_BANDS[self.error_band]}')
        sample, n_samples = self._displayed_spike_sample() or (0, 1)
        if n_samples > 1:
            parts.append(f'sample {sample + 1}/{n_samples}')
        if self.split_boxes and self._split_boxes_visible():
            n_boxes = len(self.split_boxes)
            n_pass, n_shown = self._preview_counts
            text = (
                f'{n_boxes} split box{"es" if n_boxes > 1 else ""}: {n_pass}/{n_shown} shown pass'
            )
            capture = self._capture_text()
            if capture:
                text += f'; {capture}'
            parts.append(text)
        hovered = self._hovered_spike()
        if hovered is not None:
            spike_id, cluster_id = hovered
            cluster = f' (cluster {cluster_id})' if cluster_id is not None else ''
            parts.append(f'spike {spike_id:,}{cluster}')
        return ' · '.join(parts)

    # Sample of spikes
    # -------------------------------------------------------------------------

    def _displayed_spike_sample(self):
        """Return `(index, count)` for the displayed sample of spikes, of the cluster that has
        the most samples, or None if the waveforms do not tell."""
        samples = [b.get('spike_sample', None) for b in self._displayed_bunchs]
        return max((s for s in samples if s is not None), key=lambda s: s[1], default=None)

    def refresh_waveform_sample(self):
        """Show the waveforms of other spikes of the selected clusters, to see how consistent
        the waveforms are. After the last sample of spikes, the first one is shown again."""
        if self._set_spike_sample is None or not self._can_replot_spike_sample():
            return
        if self._waveforms_units(self.waveforms_type) != self._waveforms_units('waveforms'):
            self.dock.set_status('Show the individual or mean waveforms to refresh the spikes.')
            return
        sample, n_samples = self._displayed_spike_sample() or (0, None)
        if n_samples == 1:
            self.dock.set_status('No other spikes to show: all the sampled spikes are displayed.')
            return
        # Without a number of samples, the waveforms function draws other spikes by itself.
        if n_samples is not None:
            self._set_spike_sample((sample + 1) % n_samples)
        self.replot_spike_sample()
        emit('waveform_sample_changed', self)

    def _can_replot_spike_sample(self):
        # A hidden view loads the waveforms of its pending selection when it is shown.
        return (
            not self._closed
            and bool(self._displayed_bunchs)
            and getattr(self, '_pending_selection', None) is None
        )

    def replot_spike_sample(self):
        """Load and draw the current sample of spikes, on the same axes."""
        if self._can_replot_spike_sample():
            self.plot()
            self.update_status()

    # Error band
    # -------------------------------------------------------------------------

    @property
    def error_band(self):
        """Type of the error band drawn behind the mean waveforms, a key of
        `WAVEFORM_ERROR_BANDS`."""
        return self._error_band

    @error_band.setter
    def error_band(self, value):
        if value not in WAVEFORM_ERROR_BANDS:
            # A state saved by another version of phy may hold an unknown type.
            logger.warning(
                'Unknown waveform error band %r, use one of %s.',
                value,
                ', '.join(WAVEFORM_ERROR_BANDS),
            )
            return
        self._error_band = value
        logger.debug('Set the waveform error band to %s.', value)
        # Redraw the displayed waveforms with the band they already hold: the y axis is kept.
        if self._displayed_bunchs:
            self._render_bunchs()

    def _neighbor_error_band(self, step):
        names = list(WAVEFORM_ERROR_BANDS)
        self.error_band = names[(names.index(self.error_band) + step) % len(names)]

    def next_error_band(self):
        """Switch to the next type of error band behind the mean waveforms."""
        self._neighbor_error_band(+1)

    def previous_error_band(self):
        """Switch to the previous type of error band behind the mean waveforms."""
        self._neighbor_error_band(-1)

    # Overlap
    # -------------------------------------------------------------------------

    @property
    def overlap(self):
        """Whether to overlap the waveforms belonging to different clusters."""
        return self._overlap

    @overlap.setter
    def overlap(self, value):
        self._overlap = value
        self.plot()

    def toggle_waveform_overlap(self, checked):
        """Toggle the overlap of the waveforms."""
        self.overlap = checked

    # Box scaling
    # -------------------------------------------------------------------------

    def widen(self):
        """Increase the horizontal scaling of the waveforms."""
        self.boxed.expand_box_width()

    def narrow(self):
        """Decrease the horizontal scaling of the waveforms."""
        self.boxed.shrink_box_width()

    @property
    def box_scaling(self):
        return self.boxed._box_scaling

    @box_scaling.setter
    def box_scaling(self, value):
        self.boxed._box_scaling = value

    def _get_scaling_value(self):
        return self.boxed._box_scaling[1]

    def _set_scaling_value(self, value):
        w, h = self.boxed._box_scaling
        self.boxed._box_scaling = (w, value)
        self.boxed.update()

    # Probe scaling
    # -------------------------------------------------------------------------

    @property
    def probe_scaling(self):
        return self.boxed._layout_scaling

    @probe_scaling.setter
    def probe_scaling(self, value):
        self.boxed._layout_scaling = value

    def extend_horizontally(self):
        """Increase the horizontal scaling of the probe."""
        self.boxed.expand_layout_width()

    def shrink_horizontally(self):
        """Decrease the horizontal scaling of the waveforms."""
        self.boxed.shrink_layout_width()

    def extend_vertically(self):
        """Increase the vertical scaling of the waveforms."""
        self.boxed.expand_layout_height()

    def shrink_vertically(self):
        """Decrease the vertical scaling of the waveforms."""
        self.boxed.shrink_layout_height()

    # Navigation
    # -------------------------------------------------------------------------

    def toggle_show_labels(self, checked):
        """Whether to show the channel ids, the cluster numbers and the shank labels or not."""
        self.do_show_labels = checked
        self.text_visual.show() if checked else self.text_visual.hide()
        if not checked:
            self.primary_channel_visual.hide()
        if self._displayed_bunchs:
            # The cluster and shank labels take room at the top of the view.
            self._update_boxes()
            self.canvas.boxed.update()
            self._render_bunchs()
        self.canvas.update()

    def toggle_show_primary_channel(self, checked):
        """Mark the primary channel of every displayed cluster."""
        self.show_primary_channel = bool(checked)
        if self._displayed_bunchs:
            self._render_bunchs()

    def on_mouse_click(self, e):
        """Select a channel by clicking on a box in the waveform view, or delete a split box
        with `Alt`+right-click (the `split_box_modifier` key)."""
        b = e.button
        if b == 'Right' and self._split_box_modifier_name() in e.modifiers:
            hit = self._split_box_at(e.pos)
            if hit is not None:
                self.remove_split_box(hit[0])
            return
        nums = tuple(f'{i}' for i in range(10))
        if 'Control' in e.modifiers or e.key in nums:
            key = int(e.key) if e.key in nums else None
            # Get mouse position in NDC.
            channel_idx, _ = self.canvas.boxed.box_map(e.pos)
            channel_id = self.channel_ids[channel_idx]
            logger.debug('Click on channel_id %d with key %s and button %s.', channel_id, key, b)
            emit('select_channel', self, channel_id=channel_id, key=key, button=b)

    # Split boxes
    # -------------------------------------------------------------------------

    def _split_box_modifier_name(self):
        """Return the validated modifier key of the split box gestures."""
        modifier = self.split_box_modifier
        if modifier not in self.split_box_modifiers:
            raise ValueError(
                f'WaveformView.split_box_modifier must be one of {self.split_box_modifiers}, '
                f'not {modifier!r}.'
            )
        return modifier

    def _add_split_box_gestures(self):
        """List the split box gestures, with their modifier key, in the GUI's reference of
        shortcuts and commands, when the view can split."""
        if self._split_waveforms is None:
            return
        key = self._split_box_modifier_name().lower()
        self.actions.add_mouse_gesture(
            'draw_split_box',
            f'{key}+left drag',
            'Draw a voltage/time box on a channel, with one cluster shown as individual '
            'waveforms. The split action (K by default) splits off the spikes whose waveforms '
            'pass through every box.',
        )
        self.actions.add_mouse_gesture(
            'move_or_resize_split_box',
            f'{key}+left drag on a box',
            'Move a split box by dragging inside it, or resize it by dragging an edge or a '
            'corner.',
        )
        self.actions.add_mouse_gesture(
            'delete_split_box', f'{key}+right click on a box', 'Delete a split box.'
        )

    def _split_boxes_visible(self):
        """Whether split boxes apply to what is displayed: the individual waveforms of the one
        cluster they were drawn on."""
        cluster_ids = list(self.cluster_ids or ())
        return (
            self.waveforms_type == 'waveforms'
            and len(cluster_ids) == 1
            and (not self.split_boxes or cluster_ids[0] == self._split_cluster_id)
        )

    def _show_split_status(self, message):
        logger.warning(message)
        if hasattr(self, 'dock'):
            self.dock.set_status(message)

    def _can_edit_split_boxes(self):
        eligible = (
            self._split_boxes_visible()
            and bool(self._displayed_bunchs)
            and self._displayed_bunchs[0].data is not None
            and self.data_bounds is not None
        )
        if eligible and self._split_is_eligible is not None:
            eligible = bool(self._split_is_eligible())
        if not eligible:
            self._show_split_status(
                'Waveform box splitting requires one selected cluster, individual waveforms, '
                'and inactive Merge mode.'
            )
        return eligible

    def _channel_box_bounds(self):
        """Return the `(n_channels, 4)` NDC bounds of the channel subplots, before pan and zoom.

        This mirrors the GLSL of the Boxed layout, including box and probe scaling, which
        `Boxed.box_bounds` leaves out.

        """
        boxed = self.canvas.boxed
        center = np.asarray(boxed.box_pos, dtype=np.float64) * np.asarray(
            boxed._layout_scaling, dtype=np.float64
        )
        half = np.asarray(boxed.box_size, dtype=np.float64) * np.asarray(
            boxed._box_scaling, dtype=np.float64
        )
        return np.c_[center - half, center + half]

    def _window_to_ndc(self, pos):
        return np.asarray(self.canvas.window_to_ndc(pos), dtype=np.float64).ravel()[:2]

    def _channel_index(self, channel_id):
        """Index of a channel's subplot, or None if the channel is not displayed."""
        channel_ids = list(self.channel_ids or ())
        return channel_ids.index(channel_id) if channel_id in channel_ids else None

    def _ndc_per_pixel(self):
        """Width and height of a window pixel in NDC, through pan and zoom."""
        return np.abs(self._window_to_ndc((1.0, 1.0)) - self._window_to_ndc((0.0, 0.0)))

    def _channels_under(self, ndc0, ndc1=None, any_height=False):
        """Return the indices of the channel subplots that contain a position in NDC, or that
        overlap the rectangle with corners `ndc0` and `ndc1`, nearest first.

        Subplots overlap when the waveforms are scaled up. With `any_height`, only the
        horizontal extents count: a subplot qualifies when its time window spans the position
        or part of the rectangle, at any height. These are the channels whose waveforms can be
        drawn there, since a waveform never leaves the time window of its subplot but can be
        drawn far above or below it.

        The distance is in pixels, from the position or the rectangle center to the center of
        the subplot, on its zero line.

        """
        if not self.channel_ids:
            return []
        ndc0 = np.asarray(ndc0, dtype=np.float64)
        ndc1 = ndc0 if ndc1 is None else np.asarray(ndc1, dtype=np.float64)
        lo, hi = np.minimum(ndc0, ndc1), np.maximum(ndc0, ndc1)
        bounds = self._channel_box_bounds()
        overlap = (bounds[:, :2] <= hi) & (bounds[:, 2:] >= lo)
        under = np.flatnonzero(overlap[:, 0] if any_height else np.all(overlap, axis=1))
        offset = 0.5 * (bounds[under, :2] + bounds[under, 2:]) - 0.5 * (lo + hi)
        distance = np.hypot(*(offset / self._ndc_per_pixel()).T)
        return [int(i) for i in under[np.argsort(distance, kind='stable')]]

    def _channel_index_at(self, ndc):
        """Index of the channel subplot containing a position in NDC, or None. Among
        overlapping subplots, this is the one whose zero line is nearest."""
        under = self._channels_under(ndc)
        return under[0] if under else None

    def _ndc_to_data(self, ndc, channel_index):
        """Convert a position in NDC into data coordinates in a channel subplot."""
        x0, y0, x1, y1 = self._channel_box_bounds()[channel_index]
        local = 2 * (np.asarray(ndc) - (x0, y0)) / (x1 - x0, y1 - y0) - 1
        return Range(NDC, self.data_bounds).apply(local[np.newaxis, :])[0]

    def _data_to_ndc(self, point, channel_index):
        """Convert data coordinates in a channel subplot into a position in NDC."""
        x0, y0, x1, y1 = self._channel_box_bounds()[channel_index]
        local = Range(self.data_bounds, NDC).apply(np.atleast_2d(point).astype(np.float64))[0]
        return (x0, y0) + (local + 1) * 0.5 * (x1 - x0, y1 - y0)

    def _box_ndc(self, box):
        """Return the corners `[[x0, y0], [x1, y1]]` in NDC of a split box, in its channel
        subplot."""
        channel_index = self._channel_index(box.channel_id)
        return np.array(
            [
                self._data_to_ndc((box.x0, box.y0), channel_index),
                self._data_to_ndc((box.x1, box.y1), channel_index),
            ]
        )

    def _n_displayed_in_box(self, box):
        """Number of displayed waveforms that pass through a split box."""
        bunch = self._displayed_bunchs[0] if self._displayed_bunchs else None
        if bunch is None or bunch.data is None:
            return 0
        return int(waveforms_pass_boxes(bunch.data, bunch.channel_ids, [box]).sum())

    def _split_box_from_ndc(self, corners, current):
        """Return `(channel_index, box)`, the split box drawn on a rectangle in NDC, or None if
        the rectangle is beside the time window of every channel.

        `corners` holds two opposite corners of the rectangle, and `current` the index of the
        channel that the box has, or that the drawing started on, or None. The rectangle may be
        on the waveforms of several channels, which can be drawn outside their own subplot. The
        box goes to the channel with the most displayed waveforms passing through it, then to
        `current`, then to the channel whose zero line is nearest.

        """
        ndc0, ndc1 = corners
        best = None
        for rank, index in enumerate(self._channels_under(ndc0, ndc1, any_height=True)):
            box = WaveformSplitBox.from_corners(
                self.channel_ids[index],
                self._ndc_to_data(ndc0, index),
                self._ndc_to_data(ndc1, index),
            )
            key = (self._n_displayed_in_box(box), index == current, -rank)
            if best is None or key > best[0]:
                best = (key, index, box)
        return None if best is None else best[1:]

    def _split_box_at(self, pos):
        """Return `(index, edges)` for the topmost split box at a mouse position, or None.

        `edges` is the set of grabbed edges among `left`, `right`, `bottom` and `top`; it is
        empty when the position is inside the box, away from its edges.

        """
        if not self.split_boxes or not self._split_boxes_visible() or self.data_bounds is None:
            return None
        ndc = self._window_to_ndc(pos)
        grab = np.asarray(pos, dtype=np.float64) + self.split_box_grab_distance
        tol_x, tol_y = np.abs(self._window_to_ndc(grab) - ndc)
        x, y = ndc
        for index in reversed(range(len(self.split_boxes))):
            box = self.split_boxes[index]
            if self._channel_index(box.channel_id) is None:
                continue
            (bx0, by0), (bx1, by1) = self._box_ndc(box)
            if not (bx0 - tol_x <= x <= bx1 + tol_x and by0 - tol_y <= y <= by1 + tol_y):
                continue
            edges = set()
            if abs(x - bx0) <= tol_x:
                edges.add('left')
            elif abs(x - bx1) <= tol_x:
                edges.add('right')
            if abs(y - by0) <= tol_y:
                edges.add('bottom')
            elif abs(y - by1) <= tol_y:
                edges.add('top')
            return index, frozenset(edges)
        return None

    def _update_split_box_visuals(self):
        """Draw the split boxes in their channel subplots, or hide them."""
        boxes = []
        if self._split_boxes_visible() and self.data_bounds is not None:
            for box in self.split_boxes:
                channel_index = self._channel_index(box.channel_id)
                if channel_index is not None:
                    boxes.append((box, channel_index))
        visuals = (self.split_box_fill_visual, self.split_box_halo_visual, self.split_box_visual)
        if not boxes:
            for visual in visuals:
                visual.hide()
            return
        to_ndc = Range(self.data_bounds, NDC)
        for visual in visuals:
            visual.reset_batch()
        for box, channel_index in boxes:
            corners = np.array([[box.x0, box.y0], [box.x1, box.y1]], dtype=np.float64)
            corners = to_ndc.apply(corners)
            # The outline has no direction where two corners coincide: draw a box without width
            # or height as a very thin one.
            center, half_size = corners.mean(axis=0), np.diff(corners, axis=0)[0] / 2
            half_size = np.maximum(half_size, 5e-4)
            (x0, y0), (x1, y1) = center - half_size, center + half_size
            for visual, color in (
                (self.split_box_halo_visual, self.split_box_halo_color),
                (self.split_box_visual, self.split_box_color),
            ):
                visual.add_batch_data(
                    x=np.array([[x0, x1, x1, x0]]),
                    y=np.array([[y0, y0, y1, y1]]),
                    color=color,
                    # A closed line of n points has 2 * (n + 3) vertices.
                    box_index=np.full(2 * (4 + 3), channel_index),
                    data_bounds=NDC,
                )
            triangles = np.array(
                [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]], dtype=np.float64
            )
            self.split_box_fill_visual.add_batch_data(
                pos=triangles,
                color=self.split_box_fill_color,
                box_index=np.full(len(triangles), channel_index),
            )
        for visual in visuals:
            self.canvas.update_visual(visual)
            visual.show()

    @staticmethod
    def _clipped_box(box):
        """Normalize a box and restrict its time span to the waveform window."""
        box = WaveformSplitBox.from_corners(box.channel_id, (box.x0, box.y0), (box.x1, box.y1))
        x0, x1 = np.clip((box.x0, box.x1), -1.0, 1.0)
        return WaveformSplitBox(box.channel_id, float(x0), float(x1), box.y0, box.y1)

    def add_split_box(self, box):
        """Add a split box, a `WaveformSplitBox` on one of the displayed channels.

        The spikes whose waveforms pass through every box are previewed in the split color
        and split off by the split action (`K`). Return the index of the new box.

        """
        cluster_ids = list(self.cluster_ids or ())
        if len(cluster_ids) != 1:
            raise ValueError('Split boxes require exactly one displayed cluster.')
        if self._channel_index(box.channel_id) is None:
            raise ValueError(f'Channel {box.channel_id} is not displayed.')
        if self.split_boxes and cluster_ids[0] != self._split_cluster_id:
            self._reset_split_boxes()
        if not self.split_boxes:
            # Starting a box selection clears the lassos and thresholds of other views.
            self.activate_split_selection()
        self._split_cluster_id = cluster_ids[0]
        self.split_boxes = tuple(self.split_boxes) + (self._clipped_box(box),)
        self._refresh_split_boxes()
        return len(self.split_boxes) - 1

    def _replace_split_box(self, index, box):
        boxes = list(self.split_boxes)
        boxes[index] = self._clipped_box(box)
        self.split_boxes = tuple(boxes)
        self._refresh_split_boxes()

    def remove_split_box(self, index):
        """Remove the split box with the given index."""
        boxes = list(self.split_boxes)
        del boxes[index]
        self.split_boxes = tuple(boxes)
        self._split_box_drag = None
        self._refresh_split_boxes()

    def _reset_split_boxes(self):
        self.split_boxes = ()
        self._split_cluster_id = None
        self._split_box_drag = None
        self._stop_capture()
        # The tested waveforms belong to the cluster, which may have changed.
        self._capture_cache = None
        self._update_split_box_visuals()

    def clear_waveform_split_boxes(self):
        """Clear the waveform split boxes."""
        if not self.split_boxes:
            return
        self._reset_split_boxes()
        self._refresh_split_boxes()

    def clear_split_selection(self):
        """Clear the split boxes when another view starts a split selection."""
        self.clear_waveform_split_boxes()

    def on_cluster(self, up):
        """Clear the split boxes after any clustering change, including undo and redo."""
        self.clear_waveform_split_boxes()

    def on_mouse_press(self, e):
        """Start drawing, moving or resizing a split box with `Alt`+left-drag (the
        `split_box_modifier` key)."""
        if e.button != 'Left' or self._split_box_modifier_name() not in e.modifiers:
            return
        if not self._can_edit_split_boxes():
            return
        ndc = self._window_to_ndc(e.pos)
        hit = self._split_box_at(e.pos)
        if hit is not None:
            index, edges = hit
            box = self.split_boxes[index]
            channel_index = self._channel_index(box.channel_id)
            mode = 'resize' if edges else 'move'
            corners = self._box_ndc(box)
        else:
            # Waveforms can be drawn outside every subplot, so a box can start there. The
            # subplot under the cursor, if any, only breaks ties between channels.
            channel_index = self._channel_index_at(ndc)
            index, edges, corners, mode = None, frozenset(), None, 'create'
        # The box is dragged in NDC, as drawn: its channel is chosen again at every step.
        self._split_box_drag = Bunch(
            mode=mode,
            index=index,
            edges=edges,
            corners=corners,
            channel_index=channel_index,
            origin=ndc,
            press_pos=np.asarray(e.pos, dtype=np.float64),
        )

    def _drag_split_box(self, pos):
        drag = self._split_box_drag
        ndc = self._window_to_ndc(pos)
        if drag.mode == 'create':
            if drag.index is None:
                distance = np.abs(np.asarray(pos, dtype=np.float64) - drag.press_pos).max()
                if distance < self.split_box_min_drag:
                    return
            corners = np.array([drag.origin, ndc])
        elif drag.mode == 'move':
            corners = drag.corners + (ndc - drag.origin)
        else:
            # The first corner is the bottom left one, the second the top right one.
            corners = drag.corners.copy()
            x, y = ndc
            if 'left' in drag.edges:
                corners[0, 0] = x
            if 'right' in drag.edges:
                corners[1, 0] = x
            if 'bottom' in drag.edges:
                corners[0, 1] = y
            if 'top' in drag.edges:
                corners[1, 1] = y
        found = self._split_box_from_ndc(corners, drag.channel_index)
        if found is None:
            # Beside every channel's time window: nothing to select there.
            return
        drag.channel_index, box = found
        if drag.mode == 'move':
            # Keep the whole box inside the waveform window without changing its width.
            width = box.x1 - box.x0
            x0 = float(np.clip(box.x0, -1.0, 1.0 - width))
            box = WaveformSplitBox(box.channel_id, x0, x0 + width, box.y0, box.y1)
        if drag.index is None:
            drag.index = self.add_split_box(box)
        else:
            self._replace_split_box(drag.index, box)

    def on_mouse_move(self, e):
        """Draw, move or resize the split box being dragged, or highlight the waveform under
        the mouse cursor."""
        if self._split_box_drag is None:
            self._update_hovered_trace(e)
            return
        if e.button != 'Left' or self._split_box_modifier_name() not in (
            e.mouse_press_modifiers or ()
        ):
            return
        if self._split_box_drag.index is not None and self._split_box_drag.index >= len(
            self.split_boxes
        ):  # pragma: no cover
            self._split_box_drag = None
            return
        self._drag_split_box(e.pos)

    def on_mouse_release(self, e):
        """Finish dragging a split box."""
        if self._split_box_drag is None:
            return
        drag = self._split_box_drag
        if e.button == 'Left' and drag.index is not None and drag.index < len(self.split_boxes):
            self._drag_split_box(e.pos)
        self._split_box_drag = None

    # Waveform under the mouse cursor
    # -------------------------------------------------------------------------

    def toggle_highlight_waveform_on_hover(self, checked):
        """Highlight the individual waveform under the mouse cursor."""
        self.highlight_waveform_on_hover = bool(checked)
        if not checked:
            self._set_hovered_trace(None)

    def _hoverable_traces(self):
        """Return the sets of individual waveforms that can be under the mouse cursor, in the
        order in which they are drawn: the displayed clusters, then the other waveforms of the
        groups of the seeds of the Feature View, or the captured spikes."""
        if self.waveforms_type != 'waveforms':
            return []
        out = []
        for bunch in self._displayed_bunchs:
            if bunch.data is None or not len(bunch.data):
                continue
            out.append(
                Bunch(
                    data=bunch.data,
                    channel_ids=bunch.channel_ids,
                    spike_ids=bunch.get('spike_ids', None),
                    cluster_id=self.cluster_ids[bunch.index],
                    offset=bunch.offset,
                    n_clu=bunch.n_clu,
                )
            )
        if self._shown_split_groups() is not None:
            bunchs = {bunch.index: bunch for bunch in self._displayed_bunchs}
            for wave in self._preview_waves:
                bunch = bunchs[wave.index]
                out.append(
                    Bunch(
                        data=wave.data,
                        channel_ids=bunch.channel_ids,
                        spike_ids=wave.spike_ids,
                        cluster_id=self.cluster_ids[bunch.index],
                        offset=bunch.offset,
                        n_clu=bunch.n_clu,
                    )
                )
        c = self._shown_capture()
        if c is not None and out:
            out.append(
                Bunch(
                    data=c.data,
                    channel_ids=c.channel_ids,
                    spike_ids=c.shown_ids,
                    cluster_id=c.cluster_id,
                    offset=out[0].offset,
                    n_clu=out[0].n_clu,
                )
            )
        return out

    def _trace_at(self, pos):
        """Return `(trace set index, trace index)` of the individual waveform under a mouse
        position, or None.

        A waveform is under the cursor when it passes within `hover_distance` pixels of it, on
        any channel whose time window spans the cursor: waveforms can be drawn outside their
        channel subplot, over other subplots or between them. Among those, the nearest one at
        the cursor's time is chosen, and the one drawn last when they are equally near.

        """
        if self.waveforms_type != 'waveforms' or self.data_bounds is None or not self.channel_ids:
            return None
        ndc = self._window_to_ndc(pos)
        corner = self._window_to_ndc(np.asarray(pos, dtype=np.float64) + self.hover_distance)
        sets = self._hoverable_traces()
        best = None
        # The subplots are sorted nearest first, and keep an exact tie.
        for channel_index in self._channels_under(ndc, any_height=True):
            hit = self._trace_at_channel(sets, ndc, corner, channel_index)
            if hit is not None and (best is None or hit[0] < best[0]):
                best = hit
        return None if best is None else best[1:]

    def _trace_at_channel(self, sets, ndc, corner, channel_index):
        """Return `(distance, trace set index, trace index)` of the individual waveform under
        the cursor in one channel subplot, or None. `corner` is the cursor position moved by
        `hover_distance` pixels, in NDC like the cursor position `ndc`."""
        channel_id = int(self.channel_ids[channel_index])
        x, y = self._ndc_to_data(ndc, channel_index)
        x2, y2 = self._ndc_to_data(corner, channel_index)
        tol_x, tol_y = abs(x2 - x), abs(y2 - y)
        best = None
        for k, traces in enumerate(sets):
            channels = [int(c) for c in traces.channel_ids]
            if channel_id not in channels:
                continue
            data = traces.data[:, :, channels.index(channel_id)]
            t, scale = _inverse_overlap_transform(x, traces.offset, traces.n_clu, self.overlap)
            tol_t = tol_x * scale
            if not -1 - tol_t <= t <= 1 + tol_t:
                continue
            box = WaveformSplitBox(channel_id, t - tol_t, t + tol_t, y - tol_y, y + tol_y)
            hit = np.flatnonzero(_traces_enter_box(data, box))
            if not len(hit):
                continue
            # The value of every waveform at the cursor's time.
            n_samples = data.shape[1]
            s = float(np.clip((t + 1) * 0.5 * (n_samples - 1), 0, n_samples - 1))
            i0 = min(int(np.floor(s)), max(n_samples - 2, 0))
            i1 = min(i0 + 1, n_samples - 1)
            f = s - i0
            values = data[hit, i0] * (1 - f) + data[hit, i1] * f
            distance = np.abs(values - y)
            j = len(distance) - 1 - int(np.argmin(distance[::-1]))
            if best is None or distance[j] <= best[0]:
                best = (distance[j], k, int(hit[j]))
        return best

    def _update_hovered_trace(self, e):
        if not self.highlight_waveform_on_hover:
            return
        if e.get('button', None) is not None:
            self._set_hovered_trace(None)
            return
        self._set_hovered_trace(self._trace_at(e.pos))

    def _hovered_spike(self):
        """Return `(spike_id, cluster_id)` of the waveform under the mouse cursor, or else of
        the spike hovered in another view, or None."""
        if self._hovered_trace is not None:
            k, i = self._hovered_trace
            sets = self._hoverable_traces()
            if k >= len(sets) or sets[k].spike_ids is None or i >= len(sets[k].spike_ids):
                return None
            return int(sets[k].spike_ids[i]), sets[k].cluster_id
        if self._linked_hover is not None:
            return self._linked_hover.spike_id, self._linked_hover.cluster_id
        return None

    def _set_hovered_trace(self, hit, redraw=True):
        """Draw the waveform `(trace set index, trace index)` over the others, or else the
        spike hovered in another view, or nothing."""
        if hit == self._hovered_trace:
            return
        self._hovered_trace = hit
        self._update_hover_visual()
        self._send_hovered_trace()
        if redraw:
            self.canvas.update()
            self.update_status()

    def _send_hovered_trace(self):
        """Emit `spike_hovered` with the spike of the waveform under the mouse cursor when it
        changes, or with `spike_id=None` when there is none, so that the other views of the GUI,
        such as the Feature View, highlight that spike."""
        spike_id = None
        if self._hovered_trace is not None and not self._closed:
            k, i = self._hovered_trace
            sets = self._hoverable_traces()
            if k < len(sets) and sets[k].spike_ids is not None and i < len(sets[k].spike_ids):
                spike_id = int(sets[k].spike_ids[i])
        if spike_id == self._sent_hover_spike_id:
            return
        self._sent_hover_spike_id = spike_id
        emit('spike_hovered', self, spike_id=spike_id)

    def _clear_hover(self):
        """Forget the waveform under the mouse cursor and the spike hovered in another view,
        when the displayed waveforms change."""
        self._hovered_trace = None
        self._linked_hover = None
        self.hover_visual.hide()
        self._send_hovered_trace()

    def _update_hover_visual(self):
        """Draw the waveform under the mouse cursor, or else the waveform of the spike hovered
        in another view, over the others, or nothing."""
        hover = None
        if self._hovered_trace is not None:
            k, i = self._hovered_trace
            sets = self._hoverable_traces()
            if k < len(sets) and i < len(sets[k].data):
                traces = sets[k]
                hover = Bunch(
                    wave=traces.data[i],
                    channel_ids=traces.channel_ids,
                    offset=traces.offset,
                    n_clu=traces.n_clu,
                )
            else:
                self._hovered_trace = None
        if hover is None:
            hover = self._linked_hover
        if hover is None or self.data_bounds is None:
            self.hover_visual.hide()
            return
        wave = np.asarray(hover.wave, dtype=np.float64)
        n_samples, n_channels = wave.shape
        t = get_linear_x(n_channels, n_samples)
        t = _overlap_transform(t, offset=hover.offset, n=hover.n_clu, overlap=self.overlap)
        box_index = _index_of(hover.channel_ids, self.channel_ids)
        self.hover_visual.reset_batch()
        self.hover_visual.add_batch_data(
            x=t,
            y=wave.T,
            color=self.hovered_waveform_color,
            box_index=np.repeat(box_index, 2 * (n_samples + 2)),
            data_bounds=self.data_bounds,
        )
        self.canvas.update_visual(self.hover_visual)
        self.hover_visual.show()

    def set_hovered_spike(self, spike_id=None, cluster_id=None):
        """Draw the waveform of a spike hovered in another view over the others, in white, or
        stop drawing it with `spike_id=None`.

        The waveform is one of the displayed individual waveforms, or else it is loaded with
        `spike_waveforms` on every displayed channel. It is drawn over the individual and mean
        waveforms, which are in the same units, but not over templates. The status bar names
        the spike and its cluster `cluster_id`. The waveform under the mouse cursor in this view
        takes precedence. Nothing is loaded while the view is hidden.

        """
        hover = None
        if spike_id is not None:
            hover = self._linked_hover_waveform(int(spike_id), cluster_id)
        if hover is None and self._linked_hover is None:
            return
        self._linked_hover = hover
        self._update_hover_visual()
        self.canvas.update()
        self.update_status()

    def _linked_hover_waveform(self, spike_id, cluster_id=None):
        """Return the waveform of a spike to draw for `set_hovered_spike()`, or None."""
        if (
            self._closed
            or not getattr(self, '_dock_visible', True)
            or getattr(self, '_pending_selection', None) is not None
            or not self._displayed_bunchs
            or self.data_bounds is None
            or not self.channel_ids
            or self._waveforms_units(self.waveforms_type) != self._waveforms_units('waveforms')
        ):
            return None
        # One of the displayed waveforms.
        for traces in self._hoverable_traces():
            if traces.spike_ids is None:
                continue
            found = np.flatnonzero(np.asarray(traces.spike_ids) == spike_id)
            if len(found):
                return Bunch(
                    spike_id=spike_id,
                    cluster_id=cluster_id if cluster_id is not None else traces.cluster_id,
                    wave=traces.data[found[0]],
                    channel_ids=traces.channel_ids,
                    offset=traces.offset,
                    n_clu=traces.n_clu,
                )
        if self._spike_waveforms is None:
            return None
        # Load it on every displayed channel, at the place of its cluster if it is displayed.
        channel_ids = [int(c) for c in self.channel_ids]
        try:
            data = self._spike_waveforms(np.array([spike_id], dtype=np.int64), channel_ids)
        except Exception as e:  # pragma: no cover
            logger.warning('Could not load the waveform of spike %d: %s', spike_id, e)
            return None
        if data is None or not len(data):
            return None
        bunch = next(
            (b for b in self._displayed_bunchs if self.cluster_ids[b.index] == cluster_id),
            self._displayed_bunchs[0],
        )
        return Bunch(
            spike_id=spike_id,
            cluster_id=cluster_id,
            wave=np.asarray(data[0]),
            channel_ids=channel_ids,
            offset=bunch.offset,
            n_clu=bunch.n_clu,
        )

    # Spikes captured by the split boxes
    # -------------------------------------------------------------------------

    def _capture_key(self):
        return self._split_cache_key() if self._split_cache_key is not None else None

    def _capture_is_current(self, c):
        """Whether a capture count is for the current boxes, cluster and waveforms."""
        return (
            c is not None
            and bool(self.split_boxes)
            and c.boxes == tuple(self.split_boxes)
            and c.cluster_id == self._split_cluster_id
            and c.key == self._capture_key()
            and self._split_boxes_visible()
        )

    def _schedule_capture(self):
        """Count every spike of the cluster that passes through the boxes, shortly after the
        boxes last changed, unless this count is already done or under way."""
        if (
            not self.split_boxes
            or self._split_waveforms is None
            or not self._displayed_bunchs
            or not self._split_boxes_visible()
        ):
            self._stop_capture()
            return
        c = self._capture
        if self._capture_is_current(c):
            return
        self._capture_timer.stop()
        self._capture = Bunch(
            cluster_id=self._split_cluster_id,
            boxes=tuple(self.split_boxes),
            key=self._capture_key(),
            state='pending',
            message='',
            batches=None,
            caching=False,
            n_tested=0,
            n_total=None,
            tested=[],
            passed=[],
            spike_ids=None,
            n_spikes=0,
            channel_ids=None,
            shown_ids=None,
            loaded=[],
            data=None,
        )
        self._capture_timer.start(int(1000 * self.split_preview_delay))
        # The spikes of the previous count no longer pass through the boxes.
        self._publish_capture()

    def _stop_capture(self):
        """Stop counting the captured spikes and hide them."""
        self._capture_timer.stop()
        if self._capture is None:
            return
        self._capture = None
        self._update_capture_visuals()
        self._publish_capture()

    def _cached_split_batches(self, cluster_id, boxes):
        """Return the tested waveforms kept for the cluster if they cover the boxes' channels,
        or None."""
        cache = self._capture_cache
        if (
            cache is None
            or not cache.complete
            or cache.cluster_id != cluster_id
            or cache.key != self._capture_key()
            or not {int(box.channel_id) for box in boxes}.issubset(cache.channel_ids)
        ):
            return None
        return [
            Bunch(spike_ids=spike_ids, data=data, channel_ids=cache.channel_ids)
            for spike_ids, data in zip(cache.spike_ids, cache.data)
        ]

    def _capture_step(self):
        """Do the next step of the capture count, then schedule the following one."""
        c = self._capture
        if c is None or self._closed:
            return
        if not self._capture_is_current(c):
            self._schedule_capture()
            return
        try:
            more = self._advance_capture(c)
        except Exception as e:  # pragma: no cover
            logger.warning('Could not count the spikes captured by the split boxes: %s', e)
            c.state, c.message, more = 'failed', 'Could not count the captured spikes.', False
        if self._capture is not c:
            return
        self._update_capture_visuals()
        self._publish_capture()
        self.canvas.update()
        self.update_status()
        if more:
            self._capture_timer.start(0)

    def _advance_capture(self, c):
        """Test the next batch of waveforms, or load the next captured waveforms to draw.

        Return whether there is more to do.

        """
        if c.state == 'pending':
            cached = self._cached_split_batches(c.cluster_id, c.boxes)
            if cached is not None:
                for batch in cached:
                    self._test_capture_batch(c, batch)
                return self._finish_capture_count(c)
            batches = self._get_split_batches(c.cluster_id, c.boxes)
            if batches is None:
                c.state, c.message = 'failed', 'Cannot count the captured spikes: no raw data.'
                return False
            c.batches = iter(batches)
            c.state = 'scanning'
            c.caching = True
            self._capture_cache = Bunch(
                cluster_id=c.cluster_id,
                key=c.key,
                channel_ids=tuple(sorted({int(box.channel_id) for box in c.boxes})),
                spike_ids=[],
                data=[],
                nbytes=0,
                complete=False,
            )
            return True

        if c.state == 'scanning':
            batch = next(c.batches, None)
            if batch is None:
                if c.caching and self._capture_cache is not None:
                    self._capture_cache.complete = True
                return self._finish_capture_count(c)
            spike_ids = np.asarray(batch.spike_ids, dtype=np.int64)
            if batch.data is None or len(batch.data) != len(spike_ids):
                c.state = 'failed'
                c.message = 'Cannot count the captured spikes: some waveforms are missing.'
                return False
            batch_channels = [int(ch) for ch in batch.channel_ids]
            box_channels = sorted({int(box.channel_id) for box in c.boxes})
            if not set(box_channels).issubset(batch_channels):
                c.state = 'failed'
                c.message = 'Cannot count: a box is on a channel that is not displayed.'
                return False
            self._test_capture_batch(c, batch)
            n_total = getattr(batch, 'n_spikes_total', None)
            c.n_total = int(n_total) if n_total else None
            cache = self._capture_cache
            if c.caching and cache is not None:
                # Keep the box channels only.
                index = [batch_channels.index(ch) for ch in cache.channel_ids]
                data = np.asarray(batch.data)[..., index]
                cache.nbytes += data.nbytes
                if cache.nbytes > self.split_preview_cache_bytes:
                    c.caching = False
                    self._capture_cache = None
                else:
                    cache.spike_ids.append(spike_ids)
                    cache.data.append(data)
            return True

        if c.state == 'loading':
            n_loaded = sum(len(data) for data in c.loaded)
            ids = c.shown_ids[n_loaded : n_loaded + self.split_preview_batch_size]
            data = self._spike_waveforms(ids, c.channel_ids)
            if data is None or len(data) != len(ids):
                # The count stands; only the drawing of the captured waveforms is missing.
                c.state = 'done'
                return False
            c.loaded.append(np.asarray(data, dtype=np.float32))
            if n_loaded + len(ids) >= len(c.shown_ids):
                c.data = np.concatenate(c.loaded)
                c.loaded = []
                c.state = 'done'
                return False
            return True
        return False

    def _finish_capture_count(self, c):
        """Sum up a count whose every spike is tested, and choose the captured waveforms to
        draw. Return whether there are waveforms to load."""
        empty = np.array([], dtype=np.int64)
        c.spike_ids = np.unique(np.concatenate(c.passed)) if c.passed else empty
        c.n_spikes = len(np.unique(np.concatenate(c.tested))) if c.tested else 0
        c.tested = c.passed = []
        c.batches = None
        bunch = self._displayed_bunchs[0] if self._displayed_bunchs else None
        if self._spike_waveforms is None or not len(c.spike_ids) or bunch is None:
            c.state = 'done'
            return False
        c.channel_ids = np.asarray(bunch.channel_ids)
        c.shown_ids = _evenly_spaced(c.spike_ids, self.split_preview_max_spikes)
        c.state = 'loading'
        return True

    @staticmethod
    def _test_capture_batch(c, batch):
        spike_ids = np.asarray(batch.spike_ids, dtype=np.int64)
        passed = waveforms_pass_boxes(batch.data, batch.channel_ids, c.boxes)
        c.tested.append(spike_ids)
        c.passed.append(spike_ids[passed])
        c.n_tested += len(spike_ids)

    def _shown_capture(self):
        """Return the capture count whose waveforms are drawn, or None."""
        c = self._capture
        if (
            c is None
            or c.state != 'done'
            or c.data is None
            or not len(c.data)
            or not self._capture_is_current(c)
            or self.data_bounds is None
            or not {int(ch) for ch in c.channel_ids}.issubset(
                int(ch) for ch in self.channel_ids or ()
            )
        ):
            return None
        return c

    def _capture_text(self):
        """Describe the count of the spikes captured by the boxes, in plain ASCII."""
        c = self._capture
        if c is None or not self._capture_is_current(c):
            return ''
        if c.state == 'pending':
            return ''
        if c.state == 'failed':
            return c.message
        if c.state == 'scanning':
            n_passed = sum(len(passed) for passed in c.passed)
            total = f' of {c.n_total:,}' if c.n_total else ''
            return f'Counting: {n_passed:,} captured in {c.n_tested:,}{total} spikes'
        n, total = len(c.spike_ids), c.n_spikes
        percent = 100.0 * n / total if total else 0.0
        text = f'{n:,} of {total:,} spikes captured ({percent:.1f}%)'
        if c.state == 'loading':
            text += ', loading their waveforms'
        elif c.data is not None and len(c.data) < n:
            text += f', {len(c.data):,} drawn'
        return text

    def _update_capture_visuals(self):
        """Draw the captured waveforms and their count, or hide them."""
        c = self._shown_capture()
        if c is None:
            self.split_capture_visual.hide()
        else:
            wave = c.data
            n_spikes, n_samples, n_channels = wave.shape
            bunch = self._displayed_bunchs[0]
            t = get_linear_x(1, n_samples).ravel()
            t = _overlap_transform(t, offset=bunch.offset, n=bunch.n_clu, overlap=self.overlap)
            box_index = np.tile(_index_of(c.channel_ids, self.channel_ids), n_spikes)
            self.split_capture_visual.reset_batch()
            self.split_capture_visual.add_batch_data(
                x=t,
                y=np.transpose(wave, (0, 2, 1)).reshape((-1, n_samples)),
                color=self.split_capture_color,
                box_index=np.repeat(box_index, n_samples),
                data_bounds=self.data_bounds,
            )
            self.canvas.update_visual(self.split_capture_visual)
            self.split_capture_visual.show()
        shown = c.data if c is not None else None
        if shown is not getattr(self, '_capture_drawn', None):
            # The captured waveforms are among those that can be under the mouse cursor.
            self._capture_drawn = shown
            self._set_hovered_trace(None, redraw=False)
        text = self._capture_text()
        if text:
            self.canvas.update_visual(
                self.split_capture_text_visual,
                pos=[[-1.0, 1.0]],
                text=[text],
                anchor=[[1.02, -1.5]],
            )
            self.split_capture_text_visual.show()
        else:
            self.split_capture_text_visual.hide()

    def _captured_so_far(self):
        """Return the spikes that the current count has found so far to pass through every
        box, or None before it has tested any spike or if it has failed."""
        c = self._capture
        if not self._capture_is_current(c) or c.state == 'failed':
            return None
        if c.spike_ids is not None:
            return c.spike_ids
        return np.concatenate(c.passed) if c.passed else None

    def _publish_capture(self):
        """Let the other views of the GUI preview the spikes found so far to pass through every
        box, or stop previewing them.

        While the count runs, the other views are updated at most every
        `split_preview_publish_interval` seconds, and at once when it ends.

        """
        c = self._capture
        captured = self._captured_so_far()
        if captured is None:
            self._published_capture = self._published_capture_ids = None
            if self._owns_split_preview():
                self._split_preview = None
                self._emit_split_preview()
            return
        if self._owns_split_preview() and self._published_capture is c:
            # A count only finds more spikes.
            if len(captured) == len(self._published_capture_ids):
                return
            elapsed = default_timer() - self._published_capture_time
            if c.spike_ids is None and elapsed < self.split_preview_publish_interval:
                return
        captured = np.asarray(captured, dtype=np.int64)
        if len(captured) > 1 and np.any(captured[1:] < captured[:-1]):
            captured = np.sort(captured)
        self._published_capture = c
        self._published_capture_ids = captured
        self._published_capture_time = default_timer()
        self._split_preview = (self, self.spikes_in_split_boxes)
        self._emit_split_preview()

    def spikes_in_split_boxes(self, spike_ids):
        """Return a boolean array telling which of these spikes pass through every split box,
        or None if the view cannot tell yet.

        The other views of the GUI call it on the spikes they display, to preview the split.
        The answer comes from the count of the spikes passing through the boxes, which tests
        every spike of the cluster in the background shortly after the boxes last change, and
        whose spikes the split takes. While the count runs, only the spikes it has found so
        far pass.

        """
        ids = self._published_capture_ids
        if ids is None or not self._capture_is_current(self._published_capture):
            return None
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        if not len(ids):
            return np.zeros(len(spike_ids), dtype=bool)
        index = np.minimum(np.searchsorted(ids, spike_ids), len(ids) - 1)
        return ids[index] == spike_ids

    def _counted_capture(self, cluster_id, boxes):
        """Return `(spike_ids, n_spikes)` of a finished capture count of these boxes, or None."""
        c = self._capture
        if (
            not self._capture_is_current(c)
            or c.spike_ids is None
            or c.cluster_id != cluster_id
            or c.boxes != boxes
        ):
            return None
        return c.spike_ids, c.n_spikes

    def on_request_split(self, sender=None):
        """Return the spikes of the selected cluster whose waveforms pass through every box.

        Every spike of the cluster is tested, not only the displayed ones. A selection with
        no spike or with the whole cluster is rejected and the boxes stay in place, as when
        the user cancels a long load in its progress dialog.

        """
        empty = np.array([], dtype=np.int64)
        if not self.split_boxes:
            return empty
        if list(self.cluster_ids or ()) != [self._split_cluster_id]:
            # The selection changed while the view was hidden: these boxes were drawn on
            # another cluster's waveforms.
            self.clear_waveform_split_boxes()
            return empty
        if not self._split_boxes_visible() or (
            self._split_is_eligible is not None and not self._split_is_eligible()
        ):
            self._show_split_status(
                'Waveform box split requires one selected cluster shown as individual '
                'waveforms, and inactive Merge mode.'
            )
            return empty
        if self._split_waveforms is None:
            self._show_split_status('Waveform box splitting is not available in this view.')
            return empty
        cluster_id = self.cluster_ids[0]
        boxes = tuple(self.split_boxes)
        # A finished capture count of these boxes has already tested every spike.
        tested = self._counted_capture(cluster_id, boxes)
        if tested is None:
            # The split tests every spike now, so the background count stops. After a
            # cancelled split, it does not load the waveforms again until the boxes change.
            self._stop_capture()
            tested = self._test_split_spikes(cluster_id, boxes)
            if tested is None:
                return empty
        out, n_spikes = tested
        if not len(out):
            self._show_split_status(
                'Waveform box split rejected: no spike passes through every box.'
            )
            return empty
        if len(out) == n_spikes:
            self._show_split_status(
                'Waveform box split rejected: every spike passes through every box.'
            )
            return empty
        logger.info(
            'Waveform box split: %d of %d spikes of cluster %s pass through %d box%s.',
            len(out),
            n_spikes,
            cluster_id,
            len(boxes),
            'es' if len(boxes) > 1 else '',
        )
        self.clear_waveform_split_boxes()
        return out.astype(np.int64, copy=False)

    def _test_split_spikes(self, cluster_id, boxes):
        """Test every spike of the cluster against the boxes, from the waveforms kept by the
        capture count if they cover the boxes, otherwise loading them.

        Return the passing spikes and the number of tested spikes, or None.

        """
        batches = self._cached_split_batches(cluster_id, boxes)
        if batches is None:
            batches = self._get_split_batches(cluster_id, boxes)
        if batches is None:
            self._show_split_status(
                'Waveform box split rejected: the waveforms of every spike in the cluster are '
                'needed, and the raw data is not available.'
            )
            return None
        return self._select_split_spikes(cluster_id, boxes, batches)

    def _get_split_batches(self, cluster_id, boxes):
        """Return the waveforms of every spike of a cluster, in batches, on the channels of the
        boxes if the `split_waveforms` function accepts them."""
        if _accepts_channel_ids(self._split_waveforms):
            channel_ids = sorted({int(box.channel_id) for box in boxes})
            return self._split_waveforms(cluster_id, channel_ids=channel_ids)
        return self._split_waveforms(cluster_id)

    def _select_split_spikes(self, cluster_id, boxes, batches):
        """Test the waveforms of every spike of a cluster against the boxes, batch by batch.

        Return the passing spikes and the number of tested spikes, or None, after showing the
        reason in the status bar, when the split is rejected or cancelled.

        """
        box_channels = {int(box.channel_id) for box in boxes}
        progress = _SplitProgress(self.gui, 'Waveform box split', self.split_progress_delay)
        all_ids, selected = [], []
        n_tested = 0
        try:
            for batch in batches:
                spike_ids = np.asarray(batch.spike_ids, dtype=np.int64)
                if batch.data is None or len(batch.data) != len(spike_ids):
                    self._show_split_status(
                        'Waveform box split rejected: the waveforms of some spikes could not be '
                        'loaded. Is the raw data available?'
                    )
                    return None
                if not box_channels.issubset(int(c) for c in batch.channel_ids):
                    self._show_split_status(
                        'Waveform box split rejected: a box is on a channel that is no longer '
                        'displayed for this cluster.'
                    )
                    return None
                all_ids.append(spike_ids)
                passed = waveforms_pass_boxes(batch.data, batch.channel_ids, boxes)
                selected.append(spike_ids[passed])
                n_tested += len(spike_ids)
                n_total = getattr(batch, 'n_spikes_total', None)
                text = f'Testing the waveforms of cluster {cluster_id}: {n_tested:,}'
                text += f' of {n_total:,} spikes' if n_total else ' spikes'
                if not progress.update(text, n_tested, n_total):
                    self._show_split_status(
                        f'Waveform box split cancelled: cluster {cluster_id} is unchanged.'
                    )
                    return None
        finally:
            progress.close()
        if (
            self._closed
            or self.split_boxes != boxes
            or list(self.cluster_ids or ()) != [cluster_id]
        ):
            # Qt events processed while the progress dialog was shown changed the boxes, the
            # selection or the clustering (which clears the boxes).
            self._show_split_status(
                'Waveform box split cancelled: the boxes or the selection changed while the '
                'waveforms were loading.'
            )
            return None
        empty = np.array([], dtype=np.int64)
        n_spikes = len(np.unique(np.concatenate(all_ids))) if all_ids else 0
        out = np.unique(np.concatenate(selected)) if selected else empty
        return out, n_spikes

    @property
    def waveforms_type(self):
        return self.waveforms_types.current

    @waveforms_type.setter
    def waveforms_type(self, value):
        previous_type = self.waveforms_type
        self.waveforms_types.set(value)
        if value != 'waveforms' and hasattr(self, '_highlighted_spike_ids'):
            self._highlighted_spike_ids = np.array([], dtype=np.int64)
        self._rescale_if_waveforms_type_changed(previous_type)
        self._check_mean_waveforms_action()

    def _check_mean_waveforms_action(self):
        """Check the menu item and the button of the mean waveforms when they are displayed."""
        actions = getattr(self, 'actions', None)
        action = actions.get('toggle_mean_waveforms') if actions is not None else None
        if action is not None:
            action.setChecked(self.waveforms_type == 'mean_waveforms')

    # Waveforms types drawn in the same units, which share the y axis bounds.
    _waveforms_type_units = {'waveforms': 'raw', 'mean_waveforms': 'raw'}

    def _waveforms_units(self, waveforms_type):
        return self._waveforms_type_units.get(waveforms_type, waveforms_type)

    def _rescale_if_waveforms_type_changed(self, previous_type):
        """Discard the cached y axis bounds when the new waveforms type has other units.

        Raw and mean waveforms are in the same units, so switching between them keeps
        the y axis: the mean is then drawn at the scale of the raw waveforms it averages.
        Templates have a very different amplitude scale, so bounds computed for raw data
        make them unreadable, either as flat lines or as traces overflowing their box.
        Dropping the bounds makes the next plot recompute them for the type now displayed.

        """
        if self._waveforms_units(self.waveforms_type) != self._waveforms_units(previous_type):
            self.data_bounds = None

    def next_waveforms_type(self):
        """Switch to the next waveforms type."""
        previous_type = self.waveforms_type
        self.waveforms_types.next()
        if self.waveforms_type != 'waveforms':
            self._highlighted_spike_ids = np.array([], dtype=np.int64)
        self._rescale_if_waveforms_type_changed(previous_type)
        self._check_mean_waveforms_action()
        logger.debug('Switch to waveforms type %s.', self.waveforms_type)
        self.plot()

    def previous_waveforms_type(self):
        """Switch to the previous waveforms type."""
        previous_type = self.waveforms_type
        self.waveforms_types.previous()
        if self.waveforms_type != 'waveforms':
            self._highlighted_spike_ids = np.array([], dtype=np.int64)
        self._rescale_if_waveforms_type_changed(previous_type)
        self._check_mean_waveforms_action()
        logger.debug('Switch to waveforms type %s.', self.waveforms_type)
        self.plot()

    def toggle_mean_waveforms(self, checked):
        """Switch to the `mean_waveforms` type, if it is available."""
        if self.waveforms_type == 'mean_waveforms' and 'waveforms' in self.waveforms:
            self.waveforms_type = 'waveforms'
            logger.debug('Switch to raw waveforms.')
            self.plot()
        elif 'mean_waveforms' in self.waveforms:
            self.waveforms_type = 'mean_waveforms'
            logger.debug('Switch to mean waveforms.')
            self.plot()
        else:
            # The click has checked the action, but there are no mean waveforms to show.
            self._check_mean_waveforms_action()
