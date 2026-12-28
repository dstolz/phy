"""Unit map view: every cluster at its estimated position on the probe."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

import numpy as np

from phy.gui.qt import QActionGroup
from phy.plot.visuals import ScatterVisual
from phy.utils.color import selected_cluster_color

from .._unit_overview import gap_compaction, spread_coincident
from .cluscatter import ClusterScatterView, _format_value

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Unit map view
# -----------------------------------------------------------------------------

# Layouts of the probe, {name: (menu item, description for the status bar)}.
UNIT_MAP_LAYOUTS = {
    'compact': ('Compact: shorten the empty gaps between groups of sites', 'gaps shortened'),
    'stretch': ('Stretch: fill the view, x and y scaled separately', 'x and y scaled separately'),
    'true': ('True proportions: same scale on x and y', 'same scale on x and y'),
}


def _format_ticks(values):
    return [f'{value:.4g}' for value in values]


class UnitMapView(ClusterScatterView):
    """This view shows every cluster at its estimated position on the probe, over the
    recording sites.

    The size of a marker follows the cluster's amplitude by default (view menu: Change size),
    and its color follows the color scheme: the cluster group by default. The selected clusters
    are circled in their selection colors. Clicking a marker selects its cluster, Shift+click
    adds it to the selection, and Ctrl+click draws a lasso that selects the clusters in it.
    The status bar describes the cluster under the mouse cursor.

    The view menu chooses how the probe is laid out (`set_layout()`):

    - `compact`: the empty gaps between groups of sites, such as shanks, are shortened, so
      that the sites of every group stay readable. The axis ticks are still labelled with
      true positions, so they are not evenly spaced across a shortened gap.
    - `stretch`: x and y are each scaled to fill the view.
    - `true`: x and y have the same scale.

    Clusters with the same position, such as several units seen on one isolated site, are
    spread on a small circle around it (`toggle_spread_coincident_units`).

    Constructor
    -----------

    cluster_ids : array-like
    cluster_info : function
        Maps cluster_id => Bunch() with attributes.
    cluster_position : function
        Maps cluster_id => `(x, y)` in um, or None or NaN when the position is unknown. Such
        clusters are not drawn, and the status bar counts them.
    channel_positions : array-like
        An `(n_channels, 2)` array with the positions of the recording sites, in um.
    bindings : dict
        May bind `size` to another cluster attribute than `amp`.

    """

    _default_position = 'right'
    _binding_dims = ('size',)
    _min_marker_size = 6.0
    _max_marker_size = 26.0

    # Markers of the recording sites.
    site_marker_size = 7.0
    site_color = (0.6, 0.6, 0.6, 0.4)
    # Width in pixels added around a marker by the circle of a selected cluster.
    ring_margin = 9.0
    # Radius of the circle on which coinciding clusters are spread, as a fraction of the view.
    spread_radius = 0.018
    # Margin around the sites, as a fraction of the view.
    margin = 0.06

    size = 'amp'
    layout = 'compact'
    spread_coincident_units = True
    show_sites = True

    default_shortcuts = {
        'change_marker_size': 'alt+wheel',
        'switch_color_scheme': 'shift+wheel',
        'select_cluster': 'click',
        'select_more': 'shift+click',
        'add_to_lasso': 'control+left click',
        'clear_lasso': 'control+right click',
    }

    default_snippets = {
        'set_size': 'ums',
        'set_layout': 'uml',
    }

    def __init__(
        self,
        cluster_ids=None,
        cluster_info=None,
        cluster_position=None,
        channel_positions=None,
        bindings=None,
        **kwargs,
    ):
        super().__init__(
            cluster_ids=cluster_ids, cluster_info=cluster_info, bindings=bindings, **kwargs
        )
        self.state_attrs += ('layout', 'spread_coincident_units', 'show_sites')
        self.cluster_position = cluster_position
        positions = np.asarray(channel_positions, dtype=np.float64).reshape((-1, 2))
        self.channel_positions = positions[np.all(np.isfinite(positions), axis=1)]
        # True positions of the clusters of `all_cluster_ids`, in um, before the layout.
        self.unit_positions = None
        self.n_spread_units = 0
        self._compaction = None

        # The sites are drawn under the clusters.
        self.site_visual = ScatterVisual()
        self.canvas.add_visual(self.site_visual)
        visuals = self.canvas.visuals
        index = next(i for i, v in enumerate(visuals) if v.visual is self.visual)
        visuals.insert(index, visuals.pop())

        # Circles around the selected clusters.
        self.ring_visual = ScatterVisual(marker='ring')
        self.canvas.add_visual(self.ring_visual)
        self.ring_visual.hide()

    # Layout
    # -------------------------------------------------------------------------

    def _get_compaction(self):
        """Return the maps of the x and y axes that shorten the gaps between sites."""
        if self._compaction is None:
            self._compaction = tuple(
                gap_compaction(self.channel_positions[:, i]) for i in range(2)
            )
        return self._compaction

    def to_display(self, positions):
        """Map positions in um to the coordinates of the plot, with the current layout."""
        positions = np.array(positions, dtype=np.float64).reshape((-1, 2))
        if self.layout != 'compact' or not len(self.channel_positions):
            return positions
        for i, (source, target) in enumerate(self._get_compaction()):
            if len(source) >= 2:
                valid = np.isfinite(positions[:, i])
                positions[valid, i] = np.interp(positions[valid, i], source, target)
        return positions

    def _to_um(self, values, axis):
        """Map plot coordinates along one axis back to um."""
        values = np.asarray(values, dtype=np.float64)
        if self.layout != 'compact' or not len(self.channel_positions):
            return values
        source, target = self._get_compaction()[axis]
        if len(source) < 2:
            return values
        # Beyond the first and last sites, the map is a translation.
        out = np.interp(values, target, source)
        out = np.where(values < target[0], source[0] + values - target[0], out)
        return np.where(values > target[-1], source[-1] + values - target[-1], out)

    @property
    def is_compacted(self):
        """Whether the current layout shortens a gap of this probe."""
        if self.layout != 'compact' or not len(self.channel_positions):
            return False
        return any(not np.allclose(s, t) for s, t in self._get_compaction())

    def _layout_bounds(self):
        """Return the bounds of the plot: the sites and the clusters, with a margin."""
        points = self.to_display(self.channel_positions)
        if self.marker_positions is not None and self.marker_valid is not None:
            points = np.r_[points, self.marker_positions[self.marker_valid]]
        if not len(points):
            return (-1.0, -1.0, 1.0, 1.0)
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        w, h = (x1 - x0) or 1.0, (y1 - y0) or 1.0
        if self.layout == 'true':
            # A square in um, shown as a square in pixels by the pan and zoom.
            w = h = max(w, h)
        xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        k = 0.5 + self.margin
        return (xc - k * w, yc - k * h, xc + k * w, yc + k * h)

    # Data preparation
    # -------------------------------------------------------------------------

    def axis_label(self, dim):
        """Return the label of an axis."""
        label = {'x_axis': 'x (um)', 'y_axis': 'y (um)'}.get(dim, '')
        return label

    def _get_unit_position(self, cluster_id):
        position = self.cluster_position(cluster_id) if self.cluster_position else None
        if position is None:
            return (np.nan, np.nan)
        return np.asarray(position, dtype=np.float64).ravel()[:2]

    def prepare_position(self):
        """Compute the marker positions from the positions of the clusters on the probe."""
        self.cluster_data = self.get_clusters_data(self.all_cluster_ids)
        self.set_fields()
        positions = np.array(
            [self._get_unit_position(cluster_id) for cluster_id in self.all_cluster_ids],
            dtype=np.float64,
        ).reshape((-1, 2))
        self.unit_positions = positions
        self._set_marker_positions(self.to_display(positions))
        self.data_bounds = bounds = self._layout_bounds()
        self.n_spread_units = 0
        if self.spread_coincident_units:
            radius = (
                self.spread_radius * (bounds[2] - bounds[0]),
                self.spread_radius * (bounds[3] - bounds[1]),
            )
            display = np.where(self.marker_valid[:, np.newaxis], self.marker_positions, np.nan)
            # In the order of the cluster ids, whatever the order of the cluster view.
            order = np.argsort(np.asarray(self.all_cluster_ids), kind='stable')
            spread, moved = spread_coincident(display[order], radius)
            display[order] = spread
            self.n_spread_units = int(moved.sum())
            self.marker_positions[self.marker_valid] = display[self.marker_valid]

    # Plotting
    # -------------------------------------------------------------------------

    def _plot_sites(self):
        if not len(self.channel_positions):
            self.site_visual.hide()
            return
        self.site_visual.set_data(
            pos=self.to_display(self.channel_positions),
            color=self.site_color,
            size=self.site_marker_size,
            data_bounds=self.data_bounds,
        )
        if self.show_sites:
            self.site_visual.show()
        else:
            self.site_visual.hide()

    def _plot_rings(self):
        """Circle the selected clusters in their selection colors."""
        selected = list(self.cluster_ids or ())
        if self.marker_positions is None or self.marker_sizes is None:
            return
        index = {int(c): i for i, c in enumerate(self.all_cluster_ids)}
        rows = [
            (index[int(c)], k)
            for k, c in enumerate(selected)
            if int(c) in index and self.marker_valid[index[int(c)]]
        ]
        if not rows:
            self.ring_visual.hide()
            return
        ind = np.array([i for i, _ in rows])
        colors = np.array(
            [selected_cluster_color(self.cluster_color_index(selected[k], k)) for _, k in rows]
        )
        self.ring_visual.set_data(
            pos=self.marker_positions[ind],
            color=colors,
            size=self.marker_sizes[ind] * self._marker_size + self.ring_margin,
            data_bounds=self.data_bounds,
        )
        self.ring_visual.show()

    def update_select_color(self):
        """Circle the selected clusters. The markers keep the colors of the color scheme."""
        self._plot_rings()
        self.canvas.update()

    def _set_marker_size(self):
        super()._set_marker_size()
        self._plot_rings()

    def plot(self, **kwargs):
        """Draw the sites, the clusters, and the circles of the selected clusters."""
        if self.marker_positions is None:
            self.prepare_data()
        axes = self.canvas.axes
        # The ticks are labelled with true positions in every layout.
        axes.format_x = lambda values: _format_ticks(self._to_um(values, 0))
        axes.format_y = lambda values: _format_ticks(self._to_um(values, 1))
        self.canvas.panzoom.aspect = 1.0 if self.layout == 'true' else None
        self._plot_sites()
        self._plot_rings()
        super().plot(**kwargs)
        self.update_status()

    # Actions
    # -------------------------------------------------------------------------

    def set_layout(self, layout):
        """Set the layout of the probe: `compact`, `stretch` or `true`."""
        if layout not in UNIT_MAP_LAYOUTS:
            logger.warning(
                'Unknown unit map layout `%s`: use one of %s.', layout, ', '.join(UNIT_MAP_LAYOUTS)
            )
            return
        self.layout = layout
        action = getattr(self, '_layout_actions', {}).get(layout)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        self.canvas.panzoom.aspect = 1.0 if layout == 'true' else None
        self.canvas.panzoom.reset()
        self.prepare_data()
        self.plot()

    def toggle_spread_coincident_units(self, checked):
        """Spread the clusters that have the same position on a small circle around it."""
        self.spread_coincident_units = checked
        self.prepare_data()
        self.plot()

    def toggle_show_sites(self, checked):
        """Show or hide the recording sites."""
        self.show_sites = checked
        self._plot_sites()
        self.canvas.update()

    def attach(self, gui):
        """Attach the view to the GUI."""
        if self.layout not in UNIT_MAP_LAYOUTS:
            self.layout = UnitMapView.layout
        super().attach(gui)

        self._layout_actions = {}
        self._layout_action_group = QActionGroup(gui)
        self._layout_action_group.setExclusive(True)

        def _make_layout_action(layout):
            def callback(checked):
                if checked and self.layout != layout:
                    self.set_layout(layout)

            return callback

        self.actions.add_view_submenu(
            'Layout', icon='f279', tooltip='Choose the layout of the probe'
        )
        for layout, (title, _) in UNIT_MAP_LAYOUTS.items():
            self.actions.add(
                _make_layout_action(layout),
                name=title,
                alias=f'layout_{layout}',
                docstring=f'Lay out the probe: {title[0].lower()}{title[1:]}.',
                view_submenu='Layout',
                checkable=True,
                checked=self.layout == layout,
                show_shortcut=False,
            )
            action = self.actions.get(title)
            self._layout_action_group.addAction(action)
            self._layout_actions[layout] = action
        self.actions.add(
            self.set_layout, prompt=True, prompt_default=lambda: self.layout, view_button=False
        )
        self.actions.add(
            self.toggle_spread_coincident_units,
            checkable=True,
            checked=self.spread_coincident_units,
            icon='f31e',
            tooltip='Spread the clusters that are at the same position',
        )
        self.actions.add(
            self.toggle_show_sites,
            checkable=True,
            checked=self.show_sites,
            icon='f00a',
            tooltip='Show the recording sites',
        )

    # Status
    # -------------------------------------------------------------------------

    @property
    def status(self):
        n = 0 if self.marker_valid is None else int(self.marker_valid.sum())
        layout = self.layout
        if layout == 'compact':
            layout += ' (gaps shortened)' if self.is_compacted else ' (no gap to shorten)'
        status = (
            f'{n} units on {len(self.channel_positions)} sites. Layout: {layout}. '
            f'Size: {self.size}. Color: {self.color_scheme}.'
        )
        if self.n_spread_units:
            status += f' {self.n_spread_units} units at shared positions are spread apart.'
        n_hidden = self.n_hidden_clusters
        if n_hidden:
            status += f' {n_hidden} clusters without a position are not shown.'
        return status + self._hover_status()

    def hover_text(self, cluster_id):
        """Describe a cluster: id, group, amplitude, number of spikes and position."""
        text = super().hover_text(cluster_id)
        ids = [int(c) for c in self.all_cluster_ids]
        if self.unit_positions is not None and int(cluster_id) in ids:
            x, y = (_format_value(v) for v in self.unit_positions[ids.index(int(cluster_id))])
            if x is not None and y is not None:
                text += f', x {x} um, y {y} um'
        return text
