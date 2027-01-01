"""Probe view."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
from collections import defaultdict

import numpy as np
from phylib.utils.geometry import get_non_overlapping_boxes

from phy.plot.visuals import OutlinedScatterVisual, ScatterVisual, TextVisual
from phy.utils.color import selected_cluster_color

from .base import ManualClusteringView, MarkerSizeMixin

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Probe view
# -----------------------------------------------------------------------------


def _get_pos_data_bounds(positions):
    positions, _ = get_non_overlapping_boxes(positions)
    x, y = positions.T
    xmin, ymin, xmax, ymax = x.min(), y.min(), x.max(), y.max()
    # The visuals widen empty bounds like this. The distances between the markers of clusters that
    # are close together are fractions of the bounds, and must not be 0 on a probe with one column.
    if xmin == xmax:
        xmin, xmax = xmin - 1, xmax + 1
    if ymin == ymax:
        ymin, ymax = ymin - 1, ymax + 1
    w = xmax - xmin
    h = ymax - ymin
    k = 0.05
    data_bounds = (xmin - w * k, ymin - h * k, xmax + w * k, ymax + h * k)
    return positions, data_bounds


def _separate_close_points(positions, step, tolerance):
    """Put points that nearly coincide side by side, a step apart along x, without changing y.

    Points closer than `step` along x and than `tolerance` along y, directly or through other
    points, form a group, which stays centered on its mean x. In a group, the points keep their
    order along x, and the points with the same x the order in which they are given. The other
    points do not move.

    """
    positions = np.array(positions, dtype=np.float64).reshape((-1, 2))
    n = len(positions)
    close = np.all(np.abs(positions[:, np.newaxis] - positions) < (step, tolerance), axis=2)
    group = np.arange(n)
    for i, j in zip(*np.nonzero(np.triu(close, 1))):
        group[group == group[j]] = group[i]
    x = positions[:, 0].copy()
    for g in np.unique(group):
        members = np.flatnonzero(group == g)
        if len(members) < 2:
            continue
        members = members[np.argsort(x[members], kind='stable')]
        offsets = step * (np.arange(len(members)) - 0.5 * (len(members) - 1))
        positions[members, 0] = x[members].mean() + offsets
    return positions


class ProbeView(MarkerSizeMixin, ManualClusteringView):
    """This view displays the positions of all channels on the probe, highlighting channels
    where the selected clusters belong.

    The size of a cluster's marker on a channel shows the amplitude of its spikes on that channel,
    relative to the largest amplitude among the selected clusters. The markers have a solid
    outline and a translucent fill, so that those that overlap can be told apart.

    The view can also show a single marker per cluster, at the estimated position of the cluster
    on the probe (`toggle_show_unit_positions()`).

    Constructor
    -----------

    positions : array-like
        An `(n_channels, 2)` array with the channel positions
    best_channels : function
        Maps `cluster_id` to the list of the best_channel_ids.
    channel_labels : list
        List of channel label strings.
    dead_channels : list
        List of dead channel ids.
    channel_amplitudes : function
        Maps `cluster_id` to a tuple `(channel_ids, amplitudes)` with the amplitude of the
        cluster's spikes on some channels, or to None if it is unknown. By default, all markers
        have the same size.
    cluster_position : function
        Maps `cluster_id` to the estimated position `(x, y)` of the cluster, in the units of
        `positions`, or to None or NaN if it is unknown. Without this function, the view does
        not offer to show the clusters at their estimated positions.

    """

    # Do not show too many clusters.
    max_n_clusters = 20

    _default_position = 'right'

    # Marker size of channels without selected clusters.
    unselected_marker_size = 10

    # Marker size of channels with selected clusters, when the spike amplitudes are unknown.
    selected_marker_size = 15

    # Range of the marker size of channels with selected clusters. The diameter is proportional to
    # the spike amplitude, up to the maximum for the largest one, but not less than the minimum.
    min_amplitude_marker_size = 4
    max_amplitude_marker_size = 20

    # Alpha value of the dead channels.
    dead_channel_alpha = 0.25

    # Minimum size of the marker of a cluster at its estimated position: there is only one.
    min_unit_marker_size = 8

    # Scale of the cluster markers, set by the user.
    _marker_size = 1.0
    _default_marker_size = 1.0
    _marker_size_min = 0.2
    _marker_size_max = 10.0

    # Distance along x between the markers of clusters on the same channel, or at nearly the same
    # estimated position, as a fraction of the width of the probe.
    marker_step = 0.025
    # Clusters whose estimated depths differ by less than this fraction of the height of the
    # probe are put side by side if they are also less than `marker_step` apart.
    position_tolerance = 0.01

    do_show_labels = False
    show_unit_positions = False

    default_shortcuts = {
        'change_marker_size': 'alt+wheel',
    }

    def __init__(
        self,
        positions=None,
        best_channels=None,
        channel_labels=None,
        dead_channels=None,
        channel_amplitudes=None,
        cluster_position=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.state_attrs += ('do_show_labels', 'show_unit_positions')

        # Normalize positions.
        assert positions.ndim == 2
        assert positions.shape[1] == 2
        # `get_non_overlapping_boxes()` can fail to converge on float32 inputs for larger
        # probes; keep float64 through the layout computation.
        positions = positions.astype(np.float64)
        self.channel_positions = positions
        self.positions, self.data_bounds = _get_pos_data_bounds(positions)

        self.n_channels = positions.shape[0]
        self.best_channels = best_channels
        self.channel_amplitudes = channel_amplitudes
        self.cluster_position = cluster_position
        # Sizes of the cluster markers, in the order they are drawn, before the user's scale.
        self._cluster_sizes = np.zeros(0)
        # Displayed clusters without an estimated position.
        self._unplaced_cluster_ids = []

        self.channel_labels = channel_labels or [str(ch) for ch in range(self.n_channels)]
        self.dead_channels = dead_channels if dead_channels is not None else ()

        self.probe_visual = ScatterVisual()
        self.canvas.add_visual(self.probe_visual)

        # Probe visual.
        color = np.ones((self.n_channels, 4))
        color[:, :3] = 0.5
        # Change alpha value for dead channels.
        if len(self.dead_channels):
            color[self.dead_channels, 3] = self.dead_channel_alpha
        self.probe_visual.set_data(
            pos=self.positions,
            data_bounds=self.data_bounds,
            color=color,
            size=self.unselected_marker_size,
        )

        # Cluster visual.
        self.cluster_visual = OutlinedScatterVisual()
        self.canvas.add_visual(self.cluster_visual)

        # Text visual
        color[:] = 1
        color[self.dead_channels, :3] = self.dead_channel_alpha * 2
        self.text_visual = TextVisual()
        self.text_visual.inserter.insert_vert('uniform float n_channels;', 'header')
        self.text_visual.inserter.add_varying(
            'float',
            'v_discard',
            'float((n_channels >= 200 * u_zoom.y) && '
            '(mod(int(a_string_index), int(n_channels / (200 * u_zoom.y))) >= 1))',
        )
        self.text_visual.inserter.insert_frag('if (v_discard > 0) discard;', 'end')
        self.canvas.add_visual(self.text_visual)
        self.text_visual.set_data(
            pos=self.positions,
            text=self.channel_labels,
            anchor=[0, -1],
            data_bounds=self.data_bounds,
            color=color,
        )
        self.text_visual.program['n_channels'] = self.n_channels
        self.canvas.update()

    def _get_clusters_per_channel(self, cluster_ids):
        """Return the indices, in `cluster_ids`, of the clusters on each channel."""

        # List of channels per cluster.
        cluster_channels = {i: self.best_channels(cl) for i, cl in enumerate(cluster_ids)}

        # List of clusters per channel.
        clusters_per_channel = defaultdict(list)
        for clu_idx, channels in cluster_channels.items():
            for channel in channels:
                clusters_per_channel[channel].append(clu_idx)
        return clusters_per_channel

    def _get_clu_positions(self, cluster_ids):
        """Get the positions of the channels containing selected clusters."""
        clusters_per_channel = self._get_clusters_per_channel(cluster_ids)

        # Enumerate the discs for each channel.
        w = self.data_bounds[2] - self.data_bounds[0]
        clu_pos = []
        clu_colors = []
        for channel_id, (x, y) in enumerate(self.positions):
            for i, clu_idx in enumerate(clusters_per_channel[channel_id]):
                n = len(clusters_per_channel[channel_id])
                # Translation.
                t = self.marker_step * w * (i - 0.5 * (n - 1))
                alpha = 1.0 if channel_id not in self.dead_channels else self.dead_channel_alpha
                clu_pos.append((x + t, y))
                cluster_id = cluster_ids[clu_idx]
                color_index = self.cluster_color_index(cluster_id, clu_idx)
                color = selected_cluster_color(color_index, alpha=alpha)
                clu_colors.append(self._highlight_color(cluster_id, color))
        return np.array(clu_pos), np.array(clu_colors)

    def _get_clu_amplitudes(self, cluster_ids):
        """Return the spike amplitudes of the clusters, `{cluster_id: {channel_id: amplitude}}`,
        without the clusters whose amplitudes are unknown, and the largest one."""
        # While some of the selected clusters are previewed, keep the scale of the selection, so
        # that the markers do not change size.
        scale_ids = dict.fromkeys((*cluster_ids, *(self._preview_restore or ())))
        amplitudes = {}
        for cluster_id in list(scale_ids)[: self.max_n_clusters or None]:
            out = self.channel_amplitudes(cluster_id) if self.channel_amplitudes else None
            if out is not None:
                amplitudes[cluster_id] = {
                    int(ch): float(amp) for ch, amp in zip(*out) if np.isfinite(amp)
                }
        largest = max((amp for amps in amplitudes.values() for amp in amps.values()), default=0)
        return amplitudes, largest

    def _amplitude_marker_size(self, amplitude, largest, smallest_size):
        """Return the marker size of an amplitude, given the largest amplitude."""
        return max(smallest_size, amplitude / largest * self.max_amplitude_marker_size)

    def _get_clu_sizes(self, cluster_ids):
        """Get the marker sizes, in the order of `_get_clu_positions()`."""
        amplitudes, largest = self._get_clu_amplitudes(cluster_ids)

        def size(cluster_id, channel_id):
            if cluster_id not in amplitudes or largest <= 0:
                return self.selected_marker_size
            amplitude = amplitudes[cluster_id].get(channel_id, 0)
            return self._amplitude_marker_size(amplitude, largest, self.min_amplitude_marker_size)

        clusters_per_channel = self._get_clusters_per_channel(cluster_ids)
        return np.array(
            [
                size(cluster_ids[clu_idx], channel_id)
                for channel_id in range(self.n_channels)
                for clu_idx in clusters_per_channel[channel_id]
            ],
            dtype=np.float32,
        )

    # Estimated positions
    # -------------------------------------------------------------------------

    @property
    def _is_showing_unit_positions(self):
        return bool(self.show_unit_positions and self.cluster_position is not None)

    def _to_display(self, positions):
        """Map positions in the units of the channel positions to those of the plot, where x and y
        are scaled separately."""
        source, target = self.channel_positions, self.positions
        extent = np.ptp(source, axis=0)
        # Without extent, all channels have the same coordinate: only a translation is needed.
        scale = np.where(extent > 0, np.ptp(target, axis=0) / np.where(extent > 0, extent, 1), 1)
        return target.min(axis=0) + (np.asarray(positions) - source.min(axis=0)) * scale

    def _get_unit_markers(self, cluster_ids):
        """Return the positions, colors, and sizes of the markers of the clusters at their
        estimated positions, and the clusters whose position is unknown."""
        amplitudes, largest = self._get_clu_amplitudes(cluster_ids)
        pos, colors, sizes, unplaced = [], [], [], []
        for clu_idx, cluster_id in enumerate(cluster_ids):
            position = self.cluster_position(cluster_id)
            if position is None or not np.all(np.isfinite(position)):
                unplaced.append(cluster_id)
                continue
            pos.append(position)
            color = selected_cluster_color(self.cluster_color_index(cluster_id, clu_idx))
            colors.append(self._highlight_color(cluster_id, color))
            # The amplitude of the largest marker that the cluster has on the channels.
            peak = max(amplitudes.get(cluster_id, {}).values(), default=None)
            size = self.selected_marker_size
            if peak is not None and largest > 0:
                size = self._amplitude_marker_size(peak, largest, self.min_unit_marker_size)
            sizes.append(size)
        xmin, ymin, xmax, ymax = self.data_bounds
        pos = _separate_close_points(
            self._to_display(np.reshape(pos, (-1, 2))),
            self.marker_step * (xmax - xmin),
            self.position_tolerance * (ymax - ymin),
        )
        return pos, np.array(colors), np.array(sizes, dtype=np.float32), unplaced

    # Plotting
    # -------------------------------------------------------------------------

    def on_select(self, cluster_ids=(), **kwargs):
        """Update the view with the selected clusters."""
        self.cluster_ids = cluster_ids
        if not cluster_ids:
            return
        self._unplaced_cluster_ids = []
        if self._is_showing_unit_positions:
            pos, colors, sizes, self._unplaced_cluster_ids = self._get_unit_markers(cluster_ids)
        else:
            pos, colors = self._get_clu_positions(cluster_ids)
            sizes = self._get_clu_sizes(cluster_ids)
        # Draw the largest markers first, so that they do not hide smaller ones they overlap.
        order = np.argsort(-sizes, kind='stable')
        self._cluster_sizes = sizes[order]
        if len(order):
            self.cluster_visual.set_data(
                pos=pos[order],
                color=colors[order],
                size=self._cluster_sizes * self.marker_size,
                data_bounds=self.data_bounds,
            )
            self.cluster_visual.show()
        else:
            self.cluster_visual.hide()
        self.canvas.update()

    @property
    def marker_size(self):
        """Scale of the markers of the clusters, 1 by default. The markers of the channels shrink
        with them, but do not grow, as they would cover each other."""
        return self._marker_size

    @marker_size.setter
    def marker_size(self, val):
        assert val > 0
        self._marker_size = val
        self.probe_visual.set_marker_size(self.unselected_marker_size * min(val, 1.0))
        if len(self._cluster_sizes):
            self.cluster_visual.set_marker_size(self._cluster_sizes * val)
        self.canvas.update()

    @property
    def status(self):
        if not self._is_showing_unit_positions:
            return ''
        status = 'estimated cluster positions'
        if self._unplaced_cluster_ids:
            status += f' (unknown for {", ".join(map(str, self._unplaced_cluster_ids))})'
        return status

    def _update_cluster_highlight(self):
        if self.cluster_ids:
            self.on_select(cluster_ids=self.cluster_ids)

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)
        self.actions.add(
            self.toggle_show_labels,
            checkable=True,
            checked=self.do_show_labels,
            icon='f02b',
            tooltip='Show the channel labels',
        )
        if self.cluster_position is not None:
            self.actions.add(
                self.toggle_show_unit_positions,
                checkable=True,
                checked=self.show_unit_positions,
                icon='f3c5',
                tooltip='Show one circle per cluster, at its estimated position',
            )

        if not self.do_show_labels:
            self.text_visual.hide()

    def toggle_show_labels(self, checked):
        """Toggle the display of the channel ids."""
        logger.debug('Set show labels to %s.', checked)
        self.do_show_labels = checked
        self.text_visual._hidden = not checked
        self.canvas.update()

    def toggle_show_unit_positions(self, checked):
        """Show one circle per selected cluster, at its estimated position on the probe, instead
        of one on each of its channels."""
        logger.debug('Set show unit positions to %s.', checked)
        self.show_unit_positions = checked
        self.on_select(cluster_ids=self.cluster_ids)
        self.update_status()
