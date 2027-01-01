"""Separability view: are two clusters separable in feature space, and how well isolated is
one cluster?

The computations are in `phy.cluster._separability`.

"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect

from phy.gui.widgets import view_settings_dialog
from phy.plot.visuals import HistogramVisual, LineVisual, TextVisual
from phy.utils.color import selected_cluster_color

from .._separability import (
    MIN_SPIKES,
    cluster_isolation,
    complete_features,
    fisher_separability,
    pair_channel_order,
    select_shared_channels,
)
from ._hover import _MouseOverFilter
from ._text import (
    SUBPLOT_FONT_SIZE,
    SUBPLOT_TEXT_COLOR,
    cut_line,
    fit_stacked_text,
    stacked_data_bounds,
    wrap_lines,
)
from .base import ManualClusteringView, SplitSelectionMixin

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Formatting
# -----------------------------------------------------------------------------


def _format_value(value, fmt='{:.3g}'):
    """Format a measure, `n/a` when it could not be computed."""
    if value is None or not np.isfinite(value):
        return 'n/a'
    return fmt.format(value)


def _format_percent(value):
    if value is None or not np.isfinite(value):
        return 'n/a'
    percent = 100 * value
    return f'{percent:.0f}%' if percent >= 10 else f'{percent:.1f}%'


def _format_channels(labels):
    labels = [str(label) for label in labels]
    n = len(labels)
    return f'{n} channel{"s" if n != 1 else ""}: {", ".join(labels)}'


# -----------------------------------------------------------------------------
# Separability view
# -----------------------------------------------------------------------------


class SeparabilityView(SplitSelectionMixin, ManualClusteringView):
    """This view tells whether the selected clusters are separable in feature space, and how
    well one cluster is isolated from the other spikes on its channels.

    The features are the principal components that the sorter saved for every spike. All
    numbers come from a sample of the spikes of each cluster, always the same one, and compare
    clusters of one recording with each other: they are relative, not absolute, measures.

    With two or more clusters selected, each subplot compares the first cluster with one of
    the others, on the channels where both have features: the spikes of the two clusters are
    projected on their Fisher linear discriminant, the axis that separates them best, and the
    two histograms are drawn over each other in the colors of the clusters. Two separate
    humps are two separable clusters; one lump is a candidate for merging. The text gives d′,
    the distance between the two humps in standard deviations, and the percentage of spikes on
    the wrong side of the midpoint, both measured on spikes that were not used to find the axis
    (see `phy.cluster._separability.fisher_separability()`).

    With one cluster selected, the view shows the histograms of the Mahalanobis distances to
    the center of the cluster of its own spikes and of the spikes of the neighbouring clusters
    that have features on its channels, and gives the isolation distance, the L-ratio and
    the nearest-neighbour hit rate of the cluster (see
    `phy.cluster._separability.cluster_isolation()`).

    The view previews the split selection of the other views of the GUI (see
    `SplitSelectionMixin`): with one cluster selected and a lasso, the split boxes of the
    Waveform View, or the amplitude threshold of the Amplitude View, it compares the spikes
    that the split would split off, in `split_preview_color`, with the spikes that the cluster
    would keep. During a merge preview it shows the isolation of the merged cluster.

    The text is above the histograms. Where the subplots are small, it is shortened to the main
    numbers: enlarge the view to see all of it.

    Hovering a histogram names its cluster in the status bar and emits `highlight_clusters`
    with the keyword argument `cluster_ids`.

    Constructor
    -----------

    features : function
        Maps `(cluster_ids, n_spikes)` to a `Bunch(channel_ids, channel_labels, clusters)`,
        where `clusters` is a list with, for every cluster, a `Bunch(cluster_id, spike_ids,
        data, n_spikes)`: a sample of at most `n_spikes` spikes of the cluster, their features
        `(n, n_channels, n_pcs)` on `channel_ids` with NaN where a spike has no features, and
        the number of spikes of the cluster. The Bunch of a cluster can also have
        `best_channels`, the indices of its channels in `channel_ids`, the best first: two
        clusters are then compared on their best channels taken in turn, whichever was selected
        first. Or to None without features.
    other_features : function
        Maps `(cluster_id, channel_ids, n_spikes)` to a `Bunch(data, n_spikes, n_clusters)`: the
        features on `channel_ids` of a sample of at most `n_spikes` spikes of the neighbouring
        clusters, the number of spikes of these clusters, and their number. Or to None.
    spike_amplitudes : function
        Optional function `(spike_ids, amplitudes_type, cluster_id) => amplitudes`, the
        amplitudes of any spikes as the Amplitude View shows them when `cluster_id` is selected,
        or None. It previews the threshold of the Amplitude View.

    """

    # The first cluster is compared with at most 4 others.
    max_n_clusters = 5
    defer_hidden_updates = True
    _default_position = 'right'

    # Number of spikes sampled in every cluster.
    n_spikes = 1000
    # The sample of the spikes of the neighbouring clusters is this many times larger.
    other_spikes_factor = 10
    # Number of bins of the histograms.
    n_bins = 60
    # Whether every histogram has an area of 1, rather than the estimated number of spikes of
    # the cluster in every bin.
    normalize = True
    # Largest number of channels whose features are compared.
    n_channels = 4

    histogram_alpha = 0.6
    line_color = (1.0, 1.0, 1.0, 0.6)
    other_color = (0.55, 0.55, 0.55, 1.0)
    split_preview_color = (1.0, 0.4, 0.1, 1.0)
    text_color = SUBPLOT_TEXT_COLOR

    _no_channel_message = 'no channel with features for most spikes'

    # What the numbers are, at the end of the status bar.
    caveat = 'sampled spikes; relative values (sorter PC features)'

    default_shortcuts = {}

    default_snippets = {
        'Set number of sampled spikes per cluster': 'sepn',
        'Set number of histogram bins': 'sepb',
        'Set number of channels compared': 'sepc',
    }

    def __init__(self, features=None, other_features=None, spike_amplitudes=None, **kwargs):
        super().__init__(**kwargs)
        self.state_attrs += ('n_spikes', 'n_bins', 'normalize', 'n_channels')

        assert features is not None
        self.features = features
        self.other_features = other_features
        self._spike_amplitudes = spike_amplitudes
        # The amplitude threshold of the Amplitude View, `(sender, amplitudes_type, threshold,
        # contains)`, while it is previewed.
        self._amplitude_threshold = None
        self._threshold_amplitudes_cache = {}

        self.cluster_ids = ()
        # What was loaded for the selection: see `_load()`.
        self._loaded = None
        # The subplots: see `_pair_panel()`, `_isolation_panel()` and `_message_panel()`.
        self._panels = ()
        # The histogram under the mouse cursor, `(panel index, histogram index, bin)`.
        self._hover = None
        self._ylim = 1.0
        # The lines of text of every subplot.
        self._shown_text = []
        self.data_bounds = None

        self.canvas.set_layout(layout='stacked', origin='top', n_plots=1)
        self.canvas.enable_axes()

        # The second histogram of a subplot is drawn over the first one.
        self.hist_visuals = (HistogramVisual(), HistogramVisual())
        for visual in self.hist_visuals:
            self.canvas.add_visual(visual)
        self.line_visual = LineVisual()
        self.canvas.add_visual(self.line_visual)
        self.text_visual = TextVisual(color=self.text_color, font_size=SUBPLOT_FONT_SIZE)
        self.canvas.add_visual(self.text_visual)

        self._mouse_over_filter = _MouseOverFilter(self._on_mouse_over)
        self.canvas.installEventFilter(self._mouse_over_filter)

    # Settings
    # -------------------------------------------------------------------------

    def set_n_spikes(self, n_spikes):
        """Set the number of spikes sampled in every cluster (spikes)."""
        self.n_spikes = int(np.clip(int(n_spikes), 2 * MIN_SPIKES, 20000))
        logger.debug('Sample %d spikes per cluster in %s.', self.n_spikes, self.name)
        self.plot()

    def set_n_bins(self, n_bins):
        """Set the number of bins of the histograms (bins)."""
        self.n_bins = int(np.clip(int(n_bins), 2, 1000))
        self._draw()
        self.update_status()

    def set_n_channels(self, n_channels):
        """Set the largest number of channels whose features are compared (channels)."""
        self.n_channels = int(np.clip(int(n_channels), 1, 32))
        self.plot()

    def toggle_normalize(self, checked):
        """Give every histogram the same area, instead of the estimated number of spikes of
        the cluster in every bin."""
        self.normalize = bool(checked)
        self._draw()
        self.update_status()

    def edit_view_settings(self):
        """Edit the number of sampled spikes, of bins and of channels."""
        values = view_settings_dialog(
            f'{self.name} settings',
            [
                {
                    'name': 'n_spikes',
                    'label': 'Sampled spikes per cluster',
                    'default': self.n_spikes,
                    'vtype': 'int',
                    'minimum': 2 * MIN_SPIKES,
                    'maximum': 20000,
                    'suffix': ' spikes',
                    'tooltip': 'How many spikes of each cluster to compare, spread evenly over '
                    'the cluster. More spikes give steadier numbers but take longer to load.',
                },
                {
                    'name': 'n_bins',
                    'label': 'Histogram bins',
                    'default': self.n_bins,
                    'vtype': 'int',
                    'minimum': 2,
                    'maximum': 1000,
                    'suffix': ' bins',
                    'tooltip': 'Number of bars in each histogram.',
                },
                {
                    'name': 'n_channels',
                    'label': 'Channels compared, at most',
                    'default': self.n_channels,
                    'vtype': 'int',
                    'minimum': 1,
                    'maximum': 32,
                    'suffix': ' channels',
                    'tooltip': 'Largest number of channels to compare. Only channels where most '
                    'spikes of each cluster have features are used.',
                },
            ],
            parent=self.gui,
        )
        if values is None:
            return
        self.n_bins = int(values['n_bins'])
        self.n_channels = int(values['n_channels'])
        self.set_n_spikes(values['n_spikes'])

    # Status
    # -------------------------------------------------------------------------

    @property
    def status(self):
        panels = self._panels
        if not panels:
            return ''
        parts = [panels[0].summary]
        if len(panels) > 1:
            parts.append(f'+{len(panels) - 1} more')
        hover = self._hover_text()
        if hover:
            parts.append(hover)
        parts.append(self.caveat)
        return ' | '.join(parts)

    # Data
    # -------------------------------------------------------------------------

    def _color(self, cluster_id, alpha=None):
        alpha = self.histogram_alpha if alpha is None else alpha
        index = list(self.cluster_ids).index(cluster_id) if cluster_id in self.cluster_ids else 0
        color = selected_cluster_color(self.cluster_color_index(cluster_id, index))
        return tuple(color[:3]) + (alpha,)

    def _load(self):
        """Load the features of a sample of the spikes of every selected cluster."""
        cluster_ids = list(self.cluster_ids)
        self._loaded = None
        if not cluster_ids:
            return
        bunch = self.features(cluster_ids, self.n_spikes)
        if bunch is None or not bunch.get('clusters', None):
            return
        self._loaded = bunch

    def _message_panel(self, title, message):
        return Bunch(
            kind='message',
            lines=[f'{title}: {message}'],
            summary=f'{title}: {message}',
            histograms=(),
            vlines=(),
            x_label='',
        )

    def _pair_panel(self, title, a, b, labels, colors, cluster_ids, n_totals, channel_labels):
        """Return the subplot comparing two groups of spikes on their discriminant.

        `a` and `b` are the features `(n, n_features)` of the two groups, `n_totals` the
        numbers of spikes they are samples of.

        """
        separability = None
        if min(len(a), len(b)) >= MIN_SPIKES:
            separability = fisher_separability(a, b)
        if separability is None:
            return self._message_panel(
                title,
                f'too few spikes with features ({len(a):,} and {len(b):,}, '
                f'at least {MIN_SPIKES} each)',
            )
        headline = (
            f"{title}: d' {_format_value(separability.d_prime, '{:.2f}')}, "
            f'{_format_percent(separability.misclassified)} misclassified'
        )
        sample = f'{len(a):,} + {len(b):,} sampled spikes'
        return Bunch(
            kind='pair',
            separability=separability,
            lines=[headline, f'{sample}, {_format_channels(channel_labels)}'],
            short=(
                f"{title}: d' {_format_value(separability.d_prime, '{:.2f}')}, "
                f'{_format_percent(separability.misclassified)}'
            ),
            summary=f'{headline} ({sample})',
            histograms=(
                Bunch(
                    values=separability.projection_a,
                    label=labels[0],
                    color=colors[0],
                    cluster_id=cluster_ids[0],
                    n_total=n_totals[0],
                ),
                Bunch(
                    values=separability.projection_b,
                    label=labels[1],
                    color=colors[1],
                    cluster_id=cluster_ids[1],
                    n_total=n_totals[1],
                ),
            ),
            # Halfway between the two means.
            vlines=(0.0,),
            x_label='discriminant axis (pooled SD)',
        )

    def _cluster_pair_panel(self, loaded, first, other):
        title = f'{first.cluster_id} vs {other.cluster_id}'
        order = None
        if 'best_channels' in first and 'best_channels' in other:
            order = pair_channel_order({c.cluster_id: c.best_channels for c in (first, other)})
        channels = select_shared_channels(
            [first.data, other.data], max_channels=self.n_channels, order=order
        )
        if not len(channels):
            return self._message_panel(title, 'no shared channels with features')
        a, _ = complete_features(first.data, channels)
        b, _ = complete_features(other.data, channels)
        return self._pair_panel(
            title,
            a,
            b,
            labels=(f'cluster {first.cluster_id}', f'cluster {other.cluster_id}'),
            colors=(self._color(first.cluster_id), self._color(other.cluster_id)),
            cluster_ids=(first.cluster_id, other.cluster_id),
            n_totals=(first.n_spikes, other.n_spikes),
            channel_labels=[loaded.channel_labels[i] for i in channels],
        )

    def _single_channels(self, cluster):
        """The channels on which one cluster is compared, kept until the next selection."""
        if cluster.get('channels', None) is None:
            cluster.channels = select_shared_channels([cluster.data], max_channels=self.n_channels)
        return cluster.channels

    def _isolation_panel(self, loaded, cluster):
        title = f'{cluster.cluster_id}'
        if cluster.get('isolation_panel', None) is not None:
            return cluster.isolation_panel
        channels = self._single_channels(cluster)
        if not len(channels):
            return self._message_panel(title, self._no_channel_message)
        own, _ = complete_features(cluster.data, channels)
        other = np.zeros((0, own.shape[1]))
        n_other = n_clusters = 0
        fraction = 1.0
        if self.other_features is not None:
            bunch = self.other_features(
                cluster.cluster_id,
                np.asarray(loaded.channel_ids)[channels],
                self.other_spikes_factor * self.n_spikes,
            )
            if bunch is not None and len(bunch.data):
                other, rows = complete_features(bunch.data, np.arange(len(channels)))
                fraction = float(rows.mean())
                # The other spikes that have features on these channels.
                n_other = int(round(bunch.n_spikes * fraction))
                n_clusters = int(bunch.get('n_clusters', 0))
        n_own = int(round(cluster.n_spikes * len(own) / max(1, len(cluster.data))))
        isolation = cluster_isolation(own, other, n_own=n_own, n_other=n_other)
        if isolation is None:
            return self._message_panel(
                title,
                f'too few spikes with features ({len(own):,}, at least '
                f'{max(MIN_SPIKES, own.shape[1] + 2)})',
            )
        headline = (
            f'{title}: isolation distance {_format_value(isolation.isolation_distance)}, '
            f'L-ratio {_format_value(isolation.l_ratio)}, '
            f'NN hit rate {_format_percent(isolation.nn_hit_rate)}'
        )
        sample = (
            f'{isolation.n_own:,} of {cluster.n_spikes:,} own and {isolation.n_other:,} of '
            f'{isolation.n_other_total:,} other spikes'
        )
        if not isolation.n_other:
            sample = f'{isolation.n_own:,} of {cluster.n_spikes:,} own spikes, no other spikes'
        lines = [
            headline,
            f'{sample} in {n_clusters} cluster{"s" if n_clusters != 1 else ""}',
            _format_channels([loaded.channel_labels[i] for i in channels]),
        ]
        if isolation.isolation_distance is None and isolation.n_other:
            lines.append('isolation distance: n/a, fewer other spikes than own spikes')
        if isolation.nn_hit_rate is not None:
            lines[2] += (
                f'; NN from {isolation.n_nn_own:,} own, {isolation.n_nn_other:,} other spikes'
            )
        elif isolation.n_other:
            lines.append(
                f'NN hit rate: n/a, {isolation.n_nn_own} own spikes at the sampling rate of '
                f'the other spikes (at least {MIN_SPIKES})'
            )

        def log_distance(d):
            return np.log10(np.maximum(d, 1e-3))

        vlines = ()
        if isolation.isolation_distance is not None:
            vlines = (float(log_distance(isolation.isolation_distance)),)
        panel = Bunch(
            kind='isolation',
            isolation=isolation,
            lines=lines,
            short=(
                f'{title}: ID {_format_value(isolation.isolation_distance)}, '
                f'L {_format_value(isolation.l_ratio)}, '
                f'NN {_format_percent(isolation.nn_hit_rate)}'
            ),
            summary=f'{headline} ({sample})',
            histograms=(
                Bunch(
                    values=log_distance(isolation.other_distances),
                    label=f'other spikes near cluster {cluster.cluster_id}',
                    color=tuple(self.other_color[:3]) + (self.histogram_alpha,),
                    cluster_id=None,
                    n_total=isolation.n_other_total,
                ),
                Bunch(
                    values=log_distance(isolation.own_distances),
                    label=f'cluster {cluster.cluster_id}',
                    color=self._color(cluster.cluster_id),
                    cluster_id=cluster.cluster_id,
                    n_total=isolation.n_own_total,
                ),
            ),
            vlines=vlines,
            x_label='log10 squared Mahalanobis distance to the cluster',
        )
        cluster.isolation_panel = panel
        return panel

    def _split_panel(self, loaded, cluster):
        """Return the subplot comparing the spikes that the previewed split would split off
        with those that the cluster would keep, or None without such a preview."""
        previewed = self._split_preview_spike_ids
        if not len(previewed) or not len(cluster.spike_ids):
            return None
        split_off = np.isin(cluster.spike_ids, previewed)
        if not split_off.any():
            return None
        title = f'{cluster.cluster_id}: split off vs kept'
        channels = self._single_channels(cluster)
        if not len(channels):
            return self._message_panel(title, self._no_channel_message)
        x, rows = complete_features(cluster.data, channels)
        split_off = split_off[rows]
        scale = cluster.n_spikes / max(1, len(cluster.data))
        return self._pair_panel(
            title,
            x[~split_off],
            x[split_off],
            labels=(f'kept in cluster {cluster.cluster_id}', 'split off'),
            colors=(
                self._color(cluster.cluster_id),
                tuple(self.split_preview_color[:3]) + (self.histogram_alpha,),
            ),
            cluster_ids=(cluster.cluster_id, None),
            n_totals=(
                int(round(scale * (~split_off).sum())),
                int(round(scale * split_off.sum())),
            ),
            channel_labels=[loaded.channel_labels[i] for i in channels],
        )

    def _make_panels(self):
        """Return the subplots for the loaded clusters and the split preview."""
        loaded = self._loaded
        if loaded is None:
            if not len(self.cluster_ids):
                return ()
            return (self._message_panel(f'{self.cluster_ids[0]}', 'no features'),)
        clusters = loaded.clusters
        if len(clusters) == 1:
            panel = self._split_panel(loaded, clusters[0])
            if panel is None:
                panel = self._isolation_panel(loaded, clusters[0])
            return (panel,)
        return tuple(self._cluster_pair_panel(loaded, clusters[0], c) for c in clusters[1:])

    # Split preview
    # -------------------------------------------------------------------------

    def _displayed_spikes_by_cluster(self):
        if self._loaded is None:
            return ()
        return [(c.cluster_id, c.spike_ids) for c in self._loaded.clusters]

    def _show_split_preview(self):
        """Compare again with the new split preview."""
        self._panels = self._make_panels()
        self._draw()
        self.update_status()

    def clear_split_selection(self):
        """This view has no split selection of its own."""

    def _threshold_contains(self, amplitudes_type, cluster_id, threshold):
        """Return the function telling which spikes the amplitude threshold of the Amplitude
        View would split off, or None if their amplitudes cannot be computed."""
        if self._spike_amplitudes is None:
            return None
        cache = self._threshold_amplitudes_cache

        def contains(spike_ids):
            spike_ids = np.asarray(spike_ids, dtype=np.int64)
            key = (amplitudes_type, cluster_id, spike_ids.tobytes())
            amplitudes = cache.get(key, None)
            if amplitudes is None:
                amplitudes = self._spike_amplitudes(spike_ids, amplitudes_type, cluster_id)
                if amplitudes is None:
                    return None
                amplitudes = np.asarray(amplitudes, dtype=np.float64).ravel()
                if amplitudes.shape != spike_ids.shape:
                    return None
                cache.clear()
                cache[key] = amplitudes
            inside = np.isfinite(amplitudes) & (amplitudes < threshold)
            # The threshold splits only the cluster selected in the Amplitude View.
            own = [ids for c, ids in self._displayed_spikes_by_cluster() if c == cluster_id]
            return inside & np.isin(spike_ids, own[0] if own else ())

        return contains

    def on_amplitude_split_preview_changed(
        self, sender, cluster_id=None, amplitudes_type=None, threshold=None
    ):
        """Preview the amplitude threshold of the Amplitude View, or stop previewing it."""
        if sender is self or getattr(sender, 'gui', None) is not self.gui:
            return
        current = self._amplitude_threshold
        if threshold is None:
            # The amplitudes may change before the next threshold: those of features depend on
            # the channel and component that the user selects in other views.
            self._threshold_amplitudes_cache.clear()
            if current is None:
                return
            self._amplitude_threshold = None
            # Stop only this threshold's preview: the lasso of the same view may have
            # replaced it.
            if self._split_preview is not None and self._split_preview[1] is current[3]:
                self._split_preview = None
        else:
            contains = self._threshold_contains(amplitudes_type, cluster_id, threshold)
            if contains is None:
                return
            self._amplitude_threshold = (sender, amplitudes_type, threshold, contains)
            self._split_preview = (sender, contains)
        self._update_split_preview()

    # Plotting
    # -------------------------------------------------------------------------

    def _x_range(self, panels):
        """Return the common range of the histograms: nearly all values, the rest being counted
        in the first and last bins."""
        values = [h.values for panel in panels for h in panel.histograms if len(h.values)]
        if not values:
            return -1.0, 1.0
        lo = min(float(np.quantile(v, 0.002)) for v in values)
        hi = max(float(np.quantile(v, 0.998)) for v in values)
        for panel in panels:
            for x in panel.vlines:
                lo, hi = min(lo, x), max(hi, x)
        if not hi > lo:
            lo, hi = lo - 0.5, hi + 0.5
        margin = 0.05 * (hi - lo)
        return lo - margin, hi + margin

    def _histogram(self, histogram, x_min, x_max):
        """Return the histogram of some values: densities with `normalize`, or else the
        estimated numbers of spikes of the whole cluster in every bin."""
        values = np.clip(histogram.values, x_min, x_max)
        counts, _ = np.histogram(values, bins=self.n_bins, range=(x_min, x_max))
        n = max(1, len(values))
        if self.normalize:
            bin_size = (x_max - x_min) / self.n_bins
            return counts / (n * bin_size)
        return counts * (max(histogram.n_total, len(values)) / n)

    @property
    def y_label(self):
        """What the heights of the histograms are."""
        return 'density' if self.normalize else 'spikes per bin (estimated)'

    def _choose_text(self, panels, text):
        """Return the lines of text of every subplot: as many as leave enough room for the
        histograms, with a `StackedText`."""
        # A message has its subplot for itself.
        n_lines = max(1, int(text.box_height / text.text_height(1)))
        messages = {
            box: wrap_lines(panel.lines, text.n_chars)[:n_lines]
            for box, panel in enumerate(panels)
            if not panel.histograms
        }
        shown = [box for box in range(len(panels)) if box not in messages]
        full = [list(panels[box].lines) for box in shown]
        candidates = []
        if shown:
            # The subplots share their axes: label them once.
            axes = f'x: {panels[shown[0]].x_label}; y: {self.y_label}'
            candidates.append([full[0] + [axes], *full[1:]])
        for n in range(max(map(len, full), default=0), 0, -1):
            candidates.append([lines[:n] for lines in full])
        candidates = [[wrap_lines(ls, text.n_chars) for ls in lines] for lines in candidates]
        candidates.append([[panels[box].short] for box in shown])
        chosen = dict(zip(shown, text.choose(candidates)))
        return [
            chosen[box]
            if box in chosen
            else [cut_line(line, text.n_chars) for line in messages[box]]
            for box in range(len(panels))
        ], text.ylim_factor(list(chosen.values()))

    def on_resize(self, e):
        """The room for the text, whose size is fixed, depends on the size of the view."""
        if self._panels:
            self._draw()

    def _draw(self):
        """Draw the histograms, lines and text of the subplots."""
        panels = self._panels
        # The bins under the mouse cursor change.
        self._set_hover(None)
        n_boxes = max(1, len(panels))
        self.canvas.stacked.n_boxes = n_boxes
        x_min, x_max = self._x_range(panels)
        ymax = 0.0
        for panel in panels:
            for histogram in panel.histograms:
                histogram.hist = self._histogram(histogram, x_min, x_max)
                ymax = max(ymax, float(histogram.hist.max()))
        ymax = ymax or 1.0
        # The y axis is that of the histograms with one subplot only.
        show_y = n_boxes == 1
        text, self._shown_text, ylim = fit_stacked_text(
            self.canvas,
            self.text_visual,
            ymax,
            lambda text: self._choose_text(panels, text),
            y_ticks=show_y,
        )
        self._ylim = ylim
        self._x_bounds = (x_min, x_max)
        data_bounds = (x_min, 0, x_max, ylim)

        visuals = (*self.hist_visuals, self.line_visual, self.text_visual)
        for visual in visuals:
            visual.reset_batch()
        drawn = set()

        def add(visual, **kwargs):
            visual.add_batch_data(**kwargs)
            drawn.add(visual)

        for box, panel in enumerate(panels):
            for visual, histogram in zip(self.hist_visuals, panel.histograms):
                add(visual, hist=histogram.hist, ylim=ylim, color=histogram.color, box_index=box)
            for x in panel.vlines:
                add(
                    self.line_visual,
                    pos=[[x, 0, x, ymax]],
                    color=self.line_color,
                    data_bounds=data_bounds,
                    box_index=box,
                )
            add(
                self.text_visual,
                color=self.text_color,
                box_index=box,
                **text.batch_data(self._shown_text[box]),
            )

        for visual in visuals:
            if visual in drawn:
                self.canvas.update_visual(visual)
                visual.show()
            else:
                visual.hide()

        self.data_bounds = stacked_data_bounds(self.canvas.stacked, x_min, x_max, ylim)
        self._update_axes()
        axes = getattr(self.canvas, 'axes', None)
        for name in ('yvisual', 'tyvisual'):
            visual = getattr(axes, name, None)
            if visual is None:
                continue
            if show_y:
                visual.show()
            else:
                visual.hide()
        self.canvas.update()

    def plot(self, **kwargs):
        """Update the view with the current cluster selection."""
        self._set_hover(None)
        if not len(self.cluster_ids):
            return
        self._threshold_amplitudes_cache.clear()
        self._load()
        # Find the spikes of the split preview among the new spikes before comparing them.
        self._update_split_preview(redraw=False)
        self._panels = self._make_panels()
        self._draw()
        self.update_status()

    def on_select(self, cluster_ids=None, **kwargs):
        """Compare the selected clusters, or show the isolation of the selected cluster."""
        self.cluster_ids = cluster_ids
        if not cluster_ids:
            self._set_hover(None)
            self._loaded = None
            self._panels = ()
            self._draw()
            self.update_status()
            return
        self.plot(**kwargs)

    # Hover
    # -------------------------------------------------------------------------

    def _hover_target(self, pos):
        """Return `(panel index, histogram index, bin)` of the histogram bar at a mouse
        position, or None. Where two bars overlap, it is the lower one."""
        panels = self._panels
        if not panels or self.data_bounds is None:
            return None
        ndc = np.asarray(self.canvas.window_to_ndc(pos), dtype=np.float64).ravel()[:2]
        stacked = self.canvas.stacked
        box = int(np.ravel(stacked.get_closest_box(ndc))[0])
        if not 0 <= box < len(panels):
            return None
        x, y = np.asarray(stacked.imap(ndc[np.newaxis, :], box), dtype=np.float64).ravel()[:2]
        if not (-1 <= x <= 1 and -1 <= y <= 1):
            return None
        i = min(self.n_bins - 1, int((x + 1) / 2 * self.n_bins))
        height = (y + 1) / 2 * self._ylim
        under = [
            (histogram.hist[i], k)
            for k, histogram in enumerate(panels[box].histograms)
            if len(histogram.hist) > i and 0 < height <= histogram.hist[i]
        ]
        if not under:
            return None
        return box, min(under)[1], i

    def _hover_text(self):
        """Describe the hovered bin: its position, and what every histogram has there."""
        if self._hover is None:
            return ''
        box, k, i = self._hover
        if box >= len(self._panels) or k >= len(self._panels[box].histograms):
            return ''
        panel = self._panels[box]
        x_min, x_max = self._x_bounds
        x = x_min + (i + 0.5) * (x_max - x_min) / self.n_bins
        fmt = '{:.3g}' if self.normalize else '{:,.0f}'
        values = ', '.join(
            f'{h.label} {fmt.format(h.hist[i])}' for h in panel.histograms if len(h.hist) > i
        )
        return f'{panel.histograms[k].label} at {x:.2f}: {values} ({self.y_label})'

    @property
    def hovered_cluster_ids(self):
        """The cluster of the histogram under the mouse cursor, in a list, if it is a
        cluster."""
        if self._hover is None:
            return []
        box, k, _ = self._hover
        if box >= len(self._panels) or k >= len(self._panels[box].histograms):
            return []
        cluster_id = self._panels[box].histograms[k].cluster_id
        return [] if cluster_id is None else [cluster_id]

    def _set_hover(self, hover):
        if hover == self._hover:
            return
        previous = self.hovered_cluster_ids
        self._hover = hover
        self.update_status()
        cluster_ids = self.hovered_cluster_ids
        if cluster_ids != previous and self.gui is not None:
            emit('highlight_clusters', self, cluster_ids=cluster_ids)

    def _on_mouse_over(self, hovered):
        if not hovered and not self._closed:
            self._set_hover(None)

    def on_mouse_move(self, e):
        """Name the histogram under the mouse cursor in the status bar, and highlight its
        cluster in the cluster tables."""
        if self._closed:
            return
        target = self._hover_target(e.pos) if e.get('button', None) is None else None
        self._set_hover(target)

    # Attach
    # -------------------------------------------------------------------------

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)

        self.actions.add(
            self.set_n_spikes,
            name='Set number of sampled spikes per cluster',
            alias='sepn',
            prompt=True,
            prompt_default=lambda: self.n_spikes,
            show_shortcut=False,
            icon='f0e7+f292',
            tooltip='Set the number of spikes sampled per cluster…',
        )
        self.actions.add(
            self.set_n_bins,
            name='Set number of histogram bins',
            alias='sepb',
            prompt=True,
            prompt_default=lambda: self.n_bins,
            show_shortcut=False,
            icon='f080+f292',
            tooltip='Set the number of bins…',
        )
        self.actions.add(
            self.set_n_channels,
            name='Set number of channels compared',
            alias='sepc',
            prompt=True,
            prompt_default=lambda: self.n_channels,
            show_shortcut=False,
            icon='f2db+f292',
            tooltip='Set the number of channels compared…',
        )
        self.actions.add(
            self.toggle_normalize,
            name='Normalize histograms',
            checkable=True,
            checked=self.normalize,
            show_shortcut=False,
            icon='f24e',
            tooltip='Give every histogram the same area',
        )
        self.actions.add(
            self.edit_view_settings,
            name='View settings',
            show_shortcut=False,
            icon='f013',
            tooltip='View settings…',
        )
        self.actions.separator()

        @connect(event='amplitude_split_preview_changed')
        def on_amplitude_split_preview_changed(sender, **kwargs):
            self.on_amplitude_split_preview_changed(sender, **kwargs)

        @connect(event='close_view', sender=self)
        def on_close_view(view, gui):
            self._set_hover(None)
            unconnect(on_amplitude_split_preview_changed)
            unconnect(on_close_view)
