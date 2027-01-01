"""Cluster scatter view."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

import numpy as np
from phylib.utils import connect, emit, unconnect

from phy.gui.actions import _action_text
from phy.plot.transform import NDC, range_transform
from phy.plot.visuals import ScatterVisual, TextVisual
from phy.utils.color import _add_selected_clusters_colors

from ._hover import HoverViewMixin, HoverWaveformMixin
from ._text import SUBPLOT_FONT_SIZE, SUBPLOT_TEXT_COLOR, TEXT_MARGIN, char_size, line_anchor
from .base import BaseColorView, BaseGlobalView, ManualClusteringView, MarkerSizeMixin

logger = logging.getLogger(__name__)


def _as_float(value):
    """Return a cluster value as a float, NaN when there is none."""
    if value is None or isinstance(value, (str, bytes)):
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _format_value(value):
    """Return a cluster value as short text, or None when there is none."""
    if isinstance(value, str):
        return value or None
    value = _as_float(value)
    if not np.isfinite(value):
        return None
    return f'{int(value):,}' if float(value).is_integer() else f'{value:.4g}'


# -----------------------------------------------------------------------------
# Template view
# -----------------------------------------------------------------------------


class ClusterScatterView(
    HoverViewMixin,
    HoverWaveformMixin,
    MarkerSizeMixin,
    BaseColorView,
    BaseGlobalView,
    ManualClusteringView,
):
    """This view shows all clusters in a customizable scatter plot.

    A popup shows the waveform of the cluster under the mouse cursor. It is on by default, and
    `toggle_waveform_on_hover` in the view menu turns it off. The GUI sets `hover_waveform`, a
    function mapping a cluster id to its waveform (see `HoverWaveformMixin`).

    Constructor
    -----------

    cluster_ids : array-like
    cluster_info: function
        Maps cluster_id => Bunch() with attributes.
    bindings: dict
        Maps plot dimension to cluster attributes.
    extra_metrics : dict
        Maps the names of more cluster attributes to functions `cluster_id => value`. They are
        only computed for the dimensions they are bound to, so they may be slower than the
        columns of the cluster view.
    field_labels : dict
        Maps the names of cluster attributes to axis labels, such as `'depth (um)'`.

    The status bar describes the cluster under the mouse cursor, and the view emits
    `highlight_clusters` with the keyword argument `cluster_ids`, a list with this cluster or
    an empty list, for the GUI to outline it in the cluster tables.

    A cluster without a value on the x or y axis (None or NaN) is not drawn, and the status bar
    counts these clusters. With a logarithmic scale, an axis shows `log10` of the values when
    they are all positive, and `log(1 + value - smallest value)` otherwise; the axis label says
    which.

    """

    _default_position = 'right'
    _scaling = 1.0
    _default_alpha = 0.75
    _min_marker_size = 5.0
    _max_marker_size = 30.0
    _dims = ('x_axis', 'y_axis', 'size')

    # NOTE: this is not the actual marker size, but a scaling factor for the normal marker size.
    _marker_size = 1.0
    _default_marker_size = 1.0

    x_axis = ''
    y_axis = ''
    size = ''
    x_axis_log_scale = False
    y_axis_log_scale = False
    size_log_scale = False

    # A cluster's template is cheap to load, so its popup is on until the user turns it off.
    show_waveform_on_hover = True
    # The view shows every cluster: only the one under the mouse cursor is sent to the GUI.
    _hover_selected_clusters = False
    # Names of the cluster attributes that the dimensions can be bound to.
    fields = ()
    # Margin around the markers, as a fraction of the range of each axis.
    bounds_margin = 0.05
    # Whether the view updates itself after a merge or a split. A GUI that updates the view
    # itself, with the clusters to show, turns it off.
    follow_cluster_events = True
    # The cluster under the mouse cursor, if any.
    hovered_cluster_id = None

    default_shortcuts = {
        'change_marker_size': 'alt+wheel',
        'switch_color_scheme': 'shift+wheel',
        'select_cluster': 'click',
        'select_more': 'shift+click',
        'add_to_lasso': 'control+left click',
        'clear_lasso': 'control+right click',
    }

    default_snippets = {
        'set_x_axis': 'csx',
        'set_y_axis': 'csy',
        'set_size': 'css',
    }

    # Dimensions that the view menu lets the user bind to another cluster attribute.
    _binding_dims = _dims
    # Icon and tooltip of the button that opens the submenu of every binding.
    _binding_buttons = {
        'x_axis': ('f337', 'Choose the x axis'),
        'y_axis': ('f338', 'Choose the y axis'),
        'size': ('f192', 'Choose what the size of the points shows'),
    }

    def __init__(
        self,
        cluster_ids=None,
        cluster_info=None,
        bindings=None,
        extra_metrics=None,
        field_labels=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.state_attrs += (
            'scaling',
            'x_axis',
            'y_axis',
            'size',
            'x_axis_log_scale',
            'y_axis_log_scale',
            'size_log_scale',
        )
        self.local_state_attrs += ()

        self.canvas.enable_axes()
        self.canvas.enable_lasso()

        bindings = bindings or {}
        self.cluster_info = cluster_info
        self.extra_metrics = dict(extra_metrics or {})
        self.field_labels = dict(field_labels or {})
        # update self.x_axis, y_axis, size
        self.__dict__.update({(k, v) for k, v in bindings.items() if k in self._dims})

        # Size range computed initially so that it doesn't change during the course of the session.
        self._size_min = self._size_max = None

        # Full list of clusters.
        self.all_cluster_ids = cluster_ids

        # The labels of the axes, under the markers so that they never hide a cluster.
        self.label_visual = TextVisual(font_size=SUBPLOT_FONT_SIZE)
        self.canvas.add_visual(self.label_visual, exclude_origins=(self.canvas.panzoom,))

        self.visual = ScatterVisual()
        self.canvas.add_visual(self.visual)

        self.marker_positions = self.marker_colors = self.marker_sizes = None
        # Clusters that have a position, among `all_cluster_ids`. The others are not drawn.
        self.marker_valid = None
        # How each axis is scaled: '', 'log10' or 'log1p'.
        self._axis_scales = {'x_axis': '', 'y_axis': ''}

    def axis_label(self, dim):
        """Return the label of a dimension: its attribute, with its unit if known, and its
        scale if it is logarithmic."""
        field = getattr(self, dim)
        label = self.field_labels.get(field, field)
        scale = self._axis_scales.get(dim, '')
        if scale == 'log10':
            return f'log10 {label}'
        if scale == 'log1p':
            return f'log(1 + {label} - min)'
        return label

    def _update_labels(self):
        """Write the labels of the axes on the left, where they are not cut: the y axis at the
        top, and the x axis at the bottom, above the ticks."""
        visual = self.label_visual
        x_label = f'x: {self.axis_label("x_axis")}'
        y_label = f'y: {self.axis_label("y_axis")}'
        above_ticks = char_size(self.canvas.axes.txvisual)[1] + TEXT_MARGIN
        visual.set_data(
            pos=[[-1, -1], [-1, 1]],
            text=[x_label, y_label],
            anchor=[
                line_anchor(x_label, visual, y_margin=above_ticks, top=False),
                line_anchor(y_label, visual),
            ],
            color=SUBPLOT_TEXT_COLOR,
        )

    # Data access
    # -------------------------------------------------------------------------

    @property
    def bindings(self):
        return {k: getattr(self, k) for k in self._dims}

    def get_cluster_data(self, cluster_id):
        """Return the data of one cluster."""
        data = self.cluster_info(cluster_id)
        return {
            k: self.extra_metrics[v](cluster_id) if v in self.extra_metrics else data.get(v, 0.0)
            for k, v in self.bindings.items()
        }

    def get_clusters_data(self, cluster_ids):
        """Return the data of a set of clusters, as a dictionary {cluster_id: Bunch}."""
        return {cluster_id: self.get_cluster_data(cluster_id) for cluster_id in cluster_ids}

    def set_cluster_ids(self, all_cluster_ids):
        """Update the cluster data by specifying the list of all cluster ids."""
        self.all_cluster_ids = all_cluster_ids
        if len(all_cluster_ids) == 0:
            return
        self.prepare_position()
        self.prepare_size()
        self.prepare_color()

    # Data preparation
    # -------------------------------------------------------------------------

    def set_fields(self):
        data = self.cluster_info(self.all_cluster_ids[0])
        self.fields = sorted(data.keys())
        self.fields = [f for f in self.fields if not isinstance(data[f], str)]
        self.fields += [f for f in self.extra_metrics if f not in self.fields]

    def prepare_data(self):
        """Prepare the marker position, size, and color from the cluster information."""
        self.prepare_position()
        self.prepare_size()
        self.prepare_color()

    def prepare_position(self):
        """Compute the marker positions."""
        self.cluster_data = self.get_clusters_data(self.all_cluster_ids)

        # Get the list of fields returned by cluster_info.
        self.set_fields()

        # Create the x and y arrays. A cluster without a value is NaN, and is not drawn.
        x = self._axis_values('x_axis')
        y = self._axis_values('y_axis')
        self._set_marker_positions(np.c_[x, y])

    def _axis_values(self, dim):
        """Return the values of all clusters along the x or y axis, scaled, NaN if missing."""
        values = np.array(
            [_as_float(self.cluster_data[cluster_id][dim]) for cluster_id in self.all_cluster_ids],
            dtype=np.float64,
        )
        self._axis_scales[dim] = ''
        finite = np.isfinite(values)
        if getattr(self, f'{dim}_log_scale') and finite.any():
            with np.errstate(all='ignore'):
                if values[finite].min() > 0:
                    values = np.log10(values)
                    self._axis_scales[dim] = 'log10'
                else:
                    values = np.log(1.0 + values - values[finite].min())
                    self._axis_scales[dim] = 'log1p'
        return values

    def _set_marker_positions(self, positions):
        """Set the marker positions and the data bounds. Clusters with a NaN coordinate are
        hidden: their marker is transparent, in the middle of the view."""
        positions = np.array(positions, dtype=np.float64).reshape((-1, 2))
        valid = np.all(np.isfinite(positions), axis=1)
        self.marker_valid = valid
        if valid.any():
            x0, y0 = positions[valid].min(axis=0)
            x1, y1 = positions[valid].max(axis=0)
        else:
            x0, y0, x1, y1 = NDC
        # A single value along an axis still needs a range.
        if x0 == x1:
            x0, x1 = x0 - 0.5, x1 + 0.5
        if y0 == y1:
            y0, y1 = y0 - 0.5, y1 + 0.5
        # A margin keeps the markers at the edges whole.
        mx, my = self.bounds_margin * (x1 - x0), self.bounds_margin * (y1 - y0)
        self.data_bounds = (x0 - mx, y0 - my, x1 + mx, y1 + my)
        positions[~valid] = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        self.marker_positions = positions

    @property
    def n_hidden_clusters(self):
        """Number of clusters that are not drawn because they have no position."""
        return 0 if self.marker_valid is None else int(np.sum(~self.marker_valid))

    def _hide_invalid(self, colors):
        """Make the markers of the clusters without a position transparent."""
        if self.marker_valid is not None and len(colors) == len(self.marker_valid):
            colors[~self.marker_valid, 3] = 0.0
        return colors

    def prepare_size(self):
        """Compute the marker sizes."""
        size = np.array(
            [
                _as_float(self.cluster_data[cluster_id]['size'] or 1.0)
                for cluster_id in self.all_cluster_ids
            ]
        )
        # A cluster without a value gets the smallest marker.
        finite = np.isfinite(size)
        size[~finite] = size[finite].min() if finite.any() else 1.0
        # Log scale for the size.
        if self.size_log_scale:
            size = np.log(1.0 + size - size.min())
        # Find the size range.
        if self._size_min is None:
            self._size_min, self._size_max = size.min(), size.max()
        m, M = self._size_min, self._size_max
        # Normalize the marker size.
        size = np.clip((size - m) / ((M - m) or 1.0), 0, 1)  # size is in [0, 1]
        ms, Ms = self._min_marker_size, self._max_marker_size
        size = ms + size * (Ms - ms)  # now, size is in [ms, Ms]
        self.marker_sizes = size

    def prepare_color(self):
        """Compute the marker colors."""
        colors = self.get_cluster_colors(self.all_cluster_ids, self._default_alpha)
        self.marker_colors = self._hide_invalid(colors)

    # Marker size
    # -------------------------------------------------------------------------

    @property
    def marker_size(self):
        """Size of the spike markers, in pixels."""
        return self._marker_size

    @marker_size.setter
    def marker_size(self, val):
        # We override this method so as to use self._marker_size as a scaling factor, not
        # as an actual fixed marker size.
        self._marker_size = val
        self._set_marker_size()
        self.canvas.update()

    def _set_marker_size(self):
        if self.marker_sizes is not None:
            self.visual.set_marker_size(self.marker_sizes * self._marker_size)

    # Plotting functions
    # -------------------------------------------------------------------------

    def update_color(self):
        """Update the cluster colors depending on the current color scheme."""
        self.prepare_color()
        self.visual.set_color(self.marker_colors)
        self.canvas.update()

    def update_select_color(self):
        """Update the cluster colors after the cluster selection changes."""
        if self.marker_colors is None:
            return
        selected_clusters = self.cluster_ids
        if selected_clusters is not None and len(selected_clusters) > 0:
            colors = _add_selected_clusters_colors(
                selected_clusters,
                self.all_cluster_ids,
                self.marker_colors.copy(),
                self._cluster_color_index_by_id,
            )
            self.visual.set_color(self._hide_invalid(colors))
            self.canvas.update()

    def plot(self, **kwargs):
        """Make the scatter plot."""
        if self.marker_positions is None:
            self.prepare_data()
        self.visual.set_data(
            pos=self.marker_positions,
            color=self.marker_colors,
            size=self.marker_sizes * self._marker_size,  # marker size scaling factor
            data_bounds=self.data_bounds,
        )
        self.canvas.axes.reset_data_bounds(self.data_bounds)
        # The axis labels say how the axes are scaled, which depends on the values.
        self._update_labels()
        self.canvas.update()

    def change_bindings(self, **kwargs):
        """Change the bindings."""
        # Ensure the specified fields are valid.
        kwargs = {k: v for k, v in kwargs.items() if v in self.fields}
        assert set(kwargs.keys()) <= set(self._dims)
        # Reset the size scaling.
        if 'size' in kwargs:
            self._size_min = self._size_max = None
        self.__dict__.update(kwargs)
        self.prepare_data()
        self._update_labels()
        self.update_status()
        self.plot()

    def toggle_log_scale(self, dim, checked):
        """Toggle logarithmic scaling for one of the dimensions."""
        self._size_min = None
        setattr(self, f'{dim}_log_scale', checked)
        self.prepare_data()
        self._update_labels()
        self.plot()
        self.canvas.update()

    def set_x_axis(self, field):
        """Set the dimension for the x axis."""
        self.change_bindings(x_axis=field)

    def set_y_axis(self, field):
        """Set the dimension for the y axis."""
        self.change_bindings(y_axis=field)

    def set_size(self, field):
        """Set the dimension for the marker size."""
        self.change_bindings(size=field)

    # Misc functions
    # -------------------------------------------------------------------------

    def attach(self, gui):
        """Attach the GUI."""
        super().attach(gui)

        def _make_action(dim, name):
            def callback():
                self.change_bindings(**{dim: name})

            return callback

        def _make_log_toggle(dim):
            def callback(checked):
                self.toggle_log_scale(dim, checked)

            return callback

        # The cluster attributes, if the view has not been plotted yet.
        if not self.fields and self.all_cluster_ids is not None and len(self.all_cluster_ids):
            self.set_fields()

        # Change the bindings.
        for dim in self._binding_dims:
            view_submenu = f'Change {dim}'
            icon, tooltip = self._binding_buttons[dim]
            self.actions.add_view_submenu(view_submenu, icon=icon, tooltip=tooltip)

            # Change to every cluster info.
            for name in self.fields:
                self.actions.add(
                    _make_action(dim, name),
                    show_shortcut=False,
                    name=f'Change {dim} to {name}',
                    view_submenu=view_submenu,
                )
                # The submenu already says what its items change.
                self.actions.get(f'Change {dim} to {name}').setText(_action_text(name))

            # Toggle logarithmic scale.
            self.actions.separator(view_submenu=view_submenu)
            self.actions.add(
                _make_log_toggle(dim),
                checkable=True,
                view_submenu=view_submenu,
                name=f'Toggle log scale for {dim}',
                show_shortcut=False,
                checked=getattr(self, f'{dim}_log_scale'),
            )
            self.actions.get(f'Toggle log scale for {dim}').setText('Toggle log scale')

        self.actions.separator()
        # Typed equivalents of the submenus, which have the buttons.
        if 'x_axis' in self._binding_dims:
            self.actions.add(
                self.set_x_axis,
                prompt=True,
                prompt_default=lambda: self.x_axis,
                view_button=False,
            )
        if 'y_axis' in self._binding_dims:
            self.actions.add(
                self.set_y_axis,
                prompt=True,
                prompt_default=lambda: self.y_axis,
                view_button=False,
            )
        if 'size' in self._binding_dims:
            self.actions.add(
                self.set_size, prompt=True, prompt_default=lambda: self.size, view_button=False
            )

        connect(self.on_select)
        connect(self.on_cluster)

        @connect(sender=self.canvas)
        def on_lasso_updated(sender, polygon):
            if len(polygon) < 3:
                return
            pos = range_transform([self.data_bounds], [NDC], self.marker_positions)
            ind = self.canvas.lasso.in_polygon(pos)
            if self.marker_valid is not None:
                ind = ind & self.marker_valid
            cluster_ids = [int(c) for c in np.asarray(self.all_cluster_ids)[ind]]
            cluster_ids = [c for c in cluster_ids if self.is_cluster_highlighted(c)]
            if cluster_ids:
                emit('request_select', self, cluster_ids)

        @connect(sender=self)
        def on_close_view(view_, gui):
            """Unconnect all events when closing the view."""
            self._set_hovered_cluster(None)
            unconnect(self.on_select)
            unconnect(self.on_cluster)
            unconnect(on_lasso_updated)
            unconnect(on_close_view)

        if self.all_cluster_ids is not None:
            self.set_cluster_ids(self.all_cluster_ids)
        self._update_labels()

    def on_select(self, *args, **kwargs):
        super().on_select(*args, **kwargs)
        self.update_select_color()

    def on_cluster(self, sender, up):
        if self.follow_cluster_events and 'all_cluster_ids' in up:
            self.set_cluster_ids(up.all_cluster_ids)
            self.plot()

    @property
    def status(self):
        status = f'Size: {self.size}. Color scheme: {self.color_scheme}.'
        return status + self._hidden_status() + self._hover_status()

    def _hidden_status(self):
        n = self.n_hidden_clusters
        if not n:
            return ''
        return f' {n} of {len(self.all_cluster_ids)} clusters have no value: not shown.'

    def _hover_status(self):
        if self.hovered_cluster_id is None:
            return ''
        return f' | {self.hover_text(self.hovered_cluster_id)}'

    def hover_text(self, cluster_id):
        """Describe a cluster for the status bar: its id, group, amplitude and number of
        spikes when the GUI has them, and its values on the axes."""
        data = dict(self.cluster_info(cluster_id))
        parts = [str(data.get('group') or 'unsorted')] if 'group' in data else []
        shown = {'amp': 'amp', 'n_spikes': 'spikes'}
        for dim in self._binding_dims:
            field = getattr(self, dim)
            if field and field not in shown:
                shown[field] = self.field_labels.get(field, field)
        for field, label in shown.items():
            if field in self.extra_metrics:
                value = self.extra_metrics[field](cluster_id)
            else:
                value = data.get(field)
            value = _format_value(value)
            if value is not None:
                parts.append(f'{label} {value}')
        return f'cluster {cluster_id}: ' + ', '.join(parts)

    # Interactivity
    # -------------------------------------------------------------------------

    def _hover_target(self, pos):
        """Return the cluster whose marker is under a mouse position, or None."""
        if self.marker_positions is None or self.all_cluster_ids is None:
            return None
        if not len(self.all_cluster_ids) or self.marker_sizes is None:
            return None
        mouse = np.asarray(self.canvas.window_to_ndc(pos), dtype=np.float64).ravel()[:2]
        with np.errstate(all='ignore'):
            marker_pos = range_transform([self.data_bounds], [NDC], self.marker_positions)
            distance = np.sqrt(
                (((marker_pos - mouse) * self._hover_pixel_scale()) ** 2).sum(axis=1)
            )
        radius = 0.5 * np.asarray(self.marker_sizes) * self._marker_size + self.hover_distance
        inside = np.isfinite(distance) & (distance <= radius)
        if self.marker_valid is not None:
            inside &= self.marker_valid
        inside = np.flatnonzero(inside)
        if not len(inside):
            return None
        i = int(inside[np.argmin(distance[inside])])
        cluster_id = int(self.all_cluster_ids[i])
        color = (1.0, 1.0, 1.0, 1.0)
        if self.marker_colors is not None:
            color = tuple(np.asarray(self.marker_colors[i], dtype=np.float64)[:3]) + (1.0,)
        return cluster_id, f'cluster {cluster_id}', color

    def _set_hovered_cluster(self, cluster_id):
        """Describe the cluster under the mouse cursor in the status bar, and tell the GUI."""
        if cluster_id == self.hovered_cluster_id:
            return
        self.hovered_cluster_id = cluster_id
        emit('highlight_clusters', self, cluster_ids=[] if cluster_id is None else [cluster_id])
        self.update_status()

    def _on_mouse_over(self, hovered):
        super()._on_mouse_over(hovered)
        if not hovered:
            self._set_hovered_cluster(None)

    def on_mouse_move(self, e):
        """Show the waveform of the hovered cluster, if enabled, and tell the GUI about it."""
        self._update_hover(e)
        target = self._hover_target(e.pos) if e.get('button', None) is None else None
        # Between two markers, the last cluster stays the hovered one.
        if target is not None and not self._closed:
            self._set_view_hovered(True, target[0])
        if not self._closed:
            self._set_hovered_cluster(None if target is None else target[0])

    def on_mouse_click(self, e):
        """Select a cluster by clicking on its template waveform."""
        if 'Control' in e.modifiers:
            return
        b = e.button
        # The marker under the cursor, the one that the status bar names.
        target = self._hover_target(e.pos)
        if target is not None:
            cluster_id = target[0]
        else:
            # Beside the markers, the nearest center, in pixels.
            pos = self.canvas.window_to_ndc(e.pos)
            marker_pos = range_transform([self.data_bounds], [NDC], self.marker_positions)
            distance = (((marker_pos - pos) * self._hover_pixel_scale()) ** 2).sum(axis=1)
            if self.marker_valid is not None:
                distance = np.where(self.marker_valid, distance, np.inf)
            if not len(distance) or not np.isfinite(distance).any():
                return
            cluster_id = self.all_cluster_ids[np.argmin(distance)]
        logger.debug('Click on cluster %d with button %s.', cluster_id, b)
        if 'Shift' in e.modifiers:
            emit('select_more', self, [cluster_id])
        else:
            emit('request_select', self, [cluster_id])
