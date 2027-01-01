"""Manual clustering views."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import gc
import logging
from collections.abc import Mapping
from functools import partial
from html import escape
from types import MappingProxyType

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect
from phylib.utils.geometry import range_transform

from phy.cluster._unit_preview import units_legend
from phy.cluster._utils import RotatingProperty
from phy.gui import Actions
from phy.gui.actions import _action_text
from phy.gui.qt import AsyncCaller, Worker, screenshot, screenshot_default_path, thread_pool
from phy.plot import NDC, PlotCanvas, extend_bounds
from phy.plot.axes import format_time_ticks
from phy.utils.color import ClusterColorSelector

logger = logging.getLogger(__name__)


class RecordingTimeAxisMixin:
    """Mixin for views whose x axis represents elapsed recording time."""

    recording_time_unit = 's'
    recording_time_decimals = 2

    def _set_recording_time_format(self, unit, decimals):
        """Set the displayed format for the elapsed recording-time x axis."""
        self.recording_time_unit = unit
        self.recording_time_decimals = decimals
        self.canvas.axes.set_x_formatter(
            lambda values: format_time_ticks(values, unit=unit, decimals=decimals)
        )


# -----------------------------------------------------------------------------
# Manual clustering view
# -----------------------------------------------------------------------------


def _get_bunch_bounds(bunch):
    """Return the data bounds of a bunch."""
    if 'data_bounds' in bunch and bunch.data_bounds is not None:
        return bunch.data_bounds
    xmin, ymin = bunch.pos.min(axis=0)
    xmax, ymax = bunch.pos.max(axis=0)
    return (xmin, ymin, xmax, ymax)


class ManualClusteringView:
    """Base class for clustering views.

    Typical property objects:

    - `self.canvas`: a `PlotCanvas` instance by default (can also be a `PlotCanvasMpl` instance).
    - `self.default_shortcuts`: a dictionary with the default keyboard shortcuts for the view
    - `self.shortcuts`: a dictionary with the actual keyboard shortcuts for the view (can be passed
      to the view's constructor).
    - `self.state_attrs`: a tuple with all attributes that should be automatically saved in the
      view's global GUI state.
    - `self.local_state_attrs`: like above, but for the local GUI state (dataset-dependent).

    Events raised:

    - `view_attached(view, gui)`: this is the event to connect to if you write a plugin that
      needs to modify a view.
    - `is_busy(view)`
    - `toggle_auto_update(view)`

    """

    default_shortcuts = {}
    default_snippets = {}
    auto_update = True  # automatically update the view when the cluster selection changes
    _default_position = None
    plot_canvas_class = PlotCanvas
    ex_status = ''  # the GUI can update this to
    max_n_clusters = 0  # By default, show all clusters.
    defer_hidden_updates = False
    # Clusters emphasized over the others, see `set_highlighted_clusters()`.
    _highlighted_cluster_ids = frozenset()
    # Color of the other clusters while some are highlighted. Lowering only their opacity
    # would not show where thousands of points or traces overlap.
    dimmed_color = (0.22, 0.22, 0.22)
    # Whether `preview_clusters()` redraws the view with the previewed clusters only, instead of
    # dimming the other clusters.
    previews_clusters = True
    # The clusters to show again at the end of a preview.
    _preview_restore = None
    # Whether the view shows the units that the seeds of the Feature View propose, instead of the
    # selected clusters, and these units while it does, or None (see `UnitPreview`).
    shows_unit_preview = True
    unit_preview = None

    def __init__(self, shortcuts=None, **kwargs):
        self._lock = None
        self._closed = False
        self._dock_visible = True
        self._pending_selection = None
        self.cluster_ids = ()
        self._cluster_color_index_by_id = MappingProxyType({})

        # Load default shortcuts, and override with any user shortcuts.
        self.shortcuts = self.default_shortcuts.copy()
        self.shortcuts.update(shortcuts or {})

        # Whether to enable threading. Disabled in tests.
        self._enable_threading = kwargs.get('enable_threading', True)

        # List of attributes to save in the GUI view state.
        self.state_attrs = ('auto_update',)

        # List of attributes to save in the local GUI state as well.
        self.local_state_attrs = ()

        # Attached GUI.
        self.gui = None

        self.canvas = self.plot_canvas_class()

        # Attach the Qt events to this class, so that derived class
        # can override on_mouse_click() and so on.
        self.canvas.attach_events(self)

    # -------------------------------------------------------------------------
    # Internal methods
    # -------------------------------------------------------------------------

    def _get_data_bounds(self, bunchs):
        """Compute the data bounds."""
        # Return the extended data_bounds if they
        return extend_bounds([_get_bunch_bounds(bunch) for bunch in bunchs])

    def _plot_cluster(self, bunch):
        """Plot one cluster.

        To override.

        """

    def _update_axes(self):
        """Update the axes."""
        self.canvas.axes.reset_data_bounds(self.data_bounds)

    def get_clusters_data(self, load_all=None):
        """Return a list of Bunch instances, with attributes pos and spike_ids.

        To override.

        """
        return

    def plot(self, **kwargs):  # pragma: no cover
        """Update the view with the current cluster selection."""
        bunchs = self.get_clusters_data()
        self.data_bounds = self._get_data_bounds(bunchs)
        for bunch in bunchs:
            self._plot_cluster(bunch)
        self._update_axes()
        self.canvas.update()

    # -------------------------------------------------------------------------
    # Main public methods
    # -------------------------------------------------------------------------

    def on_select(self, cluster_ids=None, **kwargs):
        """Callback function when clusters are selected. May be overridden."""
        self.cluster_ids = cluster_ids
        if not cluster_ids:
            return
        self.plot(**kwargs)

    def _update_cluster_color_indices(self, sender, cluster_ids):
        """Adopt and validate the authoritative selected-cluster color mapping.

        A Supervisor publishes color slots separately from presentation order.
        Keep its immutable projection intact: plotting code can therefore look up
        a cluster's palette slot without inferring it from the render order.
        Standalone views, which have no Supervisor projection, retain positional
        colors.
        """
        try:
            color_indices = sender.selection_color_indices
        except AttributeError:
            # Standalone views and other non-authoritative senders retain the
            # traditional positional colors.
            self._cluster_color_index_by_id = MappingProxyType({})
            return
        if not isinstance(color_indices, Mapping):
            raise TypeError('selection_color_indices must be a mapping.')
        missing_ids = set(cluster_ids).difference(color_indices)
        if missing_ids:
            raise ValueError(
                'Authoritative selection color mapping is missing active cluster IDs: '
                f'{sorted(missing_ids)}.'
            )
        self._cluster_color_index_by_id = color_indices

    def cluster_color_index(self, cluster_id, fallback):
        """Return the stable selected-color slot for a cluster."""
        return self._cluster_color_index_by_id.get(cluster_id, fallback)

    def on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs):
        # Decide whether the view should react to the select event or not.
        if not self.auto_update or self._closed:
            return
        # Only the Supervisor and some specific views can trigger a proper select event.
        if sender.__class__.__name__ in ('ClusterView', 'SimilarityView'):
            return
        assert isinstance(cluster_ids, list)
        if not cluster_ids:
            return
        self._update_cluster_color_indices(sender, cluster_ids)
        # A new selection replaces any preview.
        self._preview_restore = None
        self._render_selection(cluster_ids, gui, **kwargs)

    def _render_selection(self, cluster_ids, gui=None, **kwargs):
        """Plot some clusters, keeping the current cluster colors."""
        # Limit the number of displayed clusters for performance reasons. Keep the
        # selection order so that a large selection still refreshes the view rather
        # than leaving its previous contents on screen.
        if self.max_n_clusters and len(cluster_ids) > self.max_n_clusters:
            cluster_ids = cluster_ids[: self.max_n_clusters]
        if not self._dock_visible and (self.defer_hidden_updates or self._is_dock_hidden()):
            # Keep the public selection state current while retaining only the
            # latest small payload needed to redraw the view when it is shown.
            cluster_ids = list(cluster_ids)
            self._on_selection_deferred(cluster_ids)
            self.cluster_ids = cluster_ids
            self._pending_selection = (cluster_ids, dict(kwargs))
            return
        self._pending_selection = None
        if isinstance(self.canvas, PlotCanvas):
            self.canvas.set_outdated(False)
        # A new selection is plotted without highlighted clusters.
        self._highlighted_cluster_ids = frozenset()

        # The lock is used so that two different background threads do not access the same
        # view simultaneously, which can lead to conflicts, errors in the plotting code,
        # and QTimer thread exceptions that lead to frozen OpenGL views.
        if self._lock:
            return
        self._lock = True

        # The view update occurs in a thread in order not to block the main GUI thread.
        # A complication is that OpenGL updates should only occur in the main GUI thread,
        # whereas the computation of the data buffers to upload to the GPU should happen
        # in a thread. Finally, the select events are throttled (more precisely, debounced)
        # to avoid clogging the GUI when many clusters are successively selected, but this
        # is implemented at the level of the table widget, not here.

        # This function executes in the Qt thread pool.
        def _worker():  # pragma: no cover
            self.on_select(cluster_ids=cluster_ids, **kwargs)

        # We launch this function in the thread pool.
        worker = Worker(_worker)

        # The worker catches the exceptions: without this, the view would go on showing the
        # previous clusters as if they were the selected ones.
        failures = []

        @worker.signals.error.connect
        def error(info):
            _, exception, tb = info
            name = getattr(self, 'name', self.__class__.__name__)
            logger.error('%s could not show clusters %s:\n%s', name, cluster_ids, tb)
            failures.append(str(exception) or type(exception).__name__)
            self._on_plot_failed()

        # Once the worker has finished in the thread, the finished signal is raised,
        # and the callback function below runs on the main GUI thread.
        # All OpenGL updates triggered in the worker (background thread) where recorded
        # instead of being immediately executed (which would have caused errors because
        # OpenGL updates should not be executed from a background thread).
        # Once these updates have been collected in the right order, we execute all of
        # them here, in the main GUI thread.
        @worker.signals.finished.connect
        def finished():
            # HACK: work-around for https://github.com/cortex-lab/phy/issues/1016
            try:
                self
            except NameError as e:  # pragma: no cover
                logger.warning(str(e))
                return
            # When the task has finished in the thread pool, we recover all program
            # updates of the view, and we execute them on the GPU.
            if isinstance(self.canvas, PlotCanvas):
                self.canvas.set_lazy(False)
                # We go through all collected OpenGL updates.
                for program, name, data in self.canvas.iter_update_queue():
                    # We update data buffers in OpenGL programs.
                    program[name] = data
            # Finally, we update the canvas.
            self.canvas.update()
            emit('is_busy', self, False)
            self._lock = None
            if not failures:
                self.update_status()
            elif hasattr(self, 'dock'):
                clusters = ', '.join(map(str, cluster_ids))
                self.dock.set_status(f'Could not show {clusters}: {failures[0]}')
            self._flush_pending_selection()

        # Start the task on the thread pool, and let the OpenGL canvas know that we're
        # starting to record all OpenGL calls instead of executing them immediately.
        # This is what we call the "lazy" mode.
        emit('is_busy', self, True)

        # HACK: disable threading mechanism for now
        # if getattr(gui, '_enable_threading', True):
        if 0:  # pragma: no cover
            # This is only for OpenGL views.
            self.canvas.set_lazy(True)
            thread_pool().start(worker)
        else:
            # This is for OpenGL views, without threading.
            worker.run()
            self._lock = None

    def _on_plot_failed(self):
        """Draw nothing until the next plot: the plotted data are not those of the selection."""
        self._displayed_bunchs = ()
        if isinstance(self.canvas, PlotCanvas):
            self.canvas.set_outdated(True)

    def _on_selection_deferred(self, cluster_ids):
        """Called instead of `on_select()` while the view is hidden, before `self.cluster_ids`
        changes. The views clear here what the user has drawn on the previous clusters."""

    def _is_dock_hidden(self):
        """Whether the dock is hidden, as in a view layout without this view. The dock of an
        inactive tab is not."""
        dock = getattr(self, 'dock', None)
        return dock is not None and dock.isHidden()

    def _flush_pending_selection(self):
        """Render the latest selection deferred while this view was hidden."""
        if not self._pending_selection or not self._dock_visible or self._lock or self._closed:
            return
        cluster_ids, kwargs = self._pending_selection
        self._pending_selection = None
        if self.auto_update:
            self._render_selection(cluster_ids, self.gui, **kwargs)

    def preview_clusters(self, cluster_ids=()):
        """Show only some of the selected clusters for a while, or the selection again with no
        cluster. The selection does not change.

        A view with a split selection in progress, or with `previews_clusters` set to False, dims
        the other clusters instead, as redrawing it would lose what the user is doing.

        """
        cluster_ids = list(cluster_ids or ())
        if not cluster_ids:
            self.set_highlighted_clusters(())
            restore, self._preview_restore = self._preview_restore, None
            if restore is not None and not self._closed:
                self._render_selection(restore, self.gui)
            return
        selected = self._preview_restore
        if selected is None:
            selected = list(self.cluster_ids if self.cluster_ids is not None else ())
        if not self.auto_update or self._closed or not selected:
            return
        if not self.previews_clusters or self._has_split_selection():
            self.set_highlighted_clusters(cluster_ids)
            return
        self._preview_restore = selected
        if list(self.cluster_ids) != cluster_ids:
            self._render_selection(cluster_ids, self.gui)

    def _has_split_selection(self):
        """Whether the user has drawn, in this view, a selection of spikes to split."""
        lasso = getattr(self.canvas, 'lasso', None)
        return lasso is not None and len(lasso.polygon) > 0

    def clear_split_selection(self):
        """Clear the lasso of this view, if it has one."""
        lasso = getattr(self.canvas, 'lasso', None)
        if lasso is not None:
            lasso.clear()

    def clear_drawn_selection(self):
        """Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
        pressed. Return whether there was something to clear."""
        if not self._has_split_selection():
            return False
        self.clear_split_selection()
        return True

    def set_highlighted_clusters(self, cluster_ids=()):
        """Emphasize some of the displayed clusters by dimming the others, or restore them all
        with no cluster."""
        cluster_ids = frozenset(cluster_ids or ())
        if cluster_ids == self._highlighted_cluster_ids:
            return
        self._highlighted_cluster_ids = cluster_ids
        self._update_cluster_highlight()

    def _update_cluster_highlight(self):
        """Redraw the colors after a change of the highlighted clusters. To be overridden by
        the views that support it."""

    def _is_dimmed(self, cluster_id):
        """Whether other displayed clusters are highlighted instead of this one. Background
        spikes, with a cluster id of None, are never dimmed."""
        highlighted = self._highlighted_cluster_ids
        return (
            cluster_id is not None
            and cluster_id not in highlighted
            and bool(highlighted.intersection(self.cluster_ids or ()))
        )

    def _highlight_color(self, cluster_id, color):
        """Return the color of a cluster, dimmed if other displayed clusters are highlighted."""
        if not self._is_dimmed(cluster_id):
            return color
        return (*self.dimmed_color, color[3])

    def _highlight_order(self, cluster_id):
        """Sort key drawing the background first, then the dimmed clusters, then the others."""
        if cluster_id is None:
            return 0
        return 1 if self._is_dimmed(cluster_id) else 2

    def on_cluster(self, up):
        """Callback function when a clustering action occurs. May be overridden.

        Note: this method is called *before* on_select() so as to give a chance to the view
        to update itself before the selection of the new clusters.

        This method is mostly only useful to views that show all clusters and not just the
        selected clusters (template view, raster view).

        """

    def attach(self, gui):
        """Attach the view to the GUI.

        Perform the following:

        - Add the view to the GUI.
        - Update the view's attribute from the GUI state
        - Add the default view actions (auto_update, screenshot)
        - Bind the on_select() method to the select event raised by the supervisor.

        """

        # Add shortcuts only for the first view of any given type.
        shortcuts = self.shortcuts if not gui.list_views(self.__class__) else None

        gui.add_view(self, position=self._default_position)
        self.gui = gui
        self._dock_visible = self.dock.isVisible()

        def on_visibility_changed(visible):
            self._dock_visible = visible
            if visible:
                self._flush_pending_selection()

        self.dock.visibilityChanged.connect(on_visibility_changed)

        local_keys = [f'{self.name}.{key}' for key in self.local_state_attrs]
        gui.state.add_local_keys(local_keys)

        # Set the view state.
        self.set_state(gui.state.get_view_state(self))

        self.actions = Actions(
            gui,
            name=self.name,
            view=self,
            default_shortcuts=shortcuts,
            default_snippets=self.default_snippets,
        )

        # Freeze and unfreeze the view when selecting clusters.
        self.actions.add(
            self.toggle_auto_update,
            checkable=True,
            checked=self.auto_update,
            show_shortcut=False,
            icon='f021',
            tooltip='Update this view when the selected clusters change',
        )
        self.actions.add(self.screenshot, show_shortcut=False)
        self.actions.add(self.close, show_shortcut=False)

        # Subclasses and plugins add their content-specific actions after this
        # method returns. When the menu is first opened, place shared utility
        # actions at the bottom, with a single separator before them.
        self.dock._menu.aboutToShow.connect(self._organize_menu_actions)

        on_select = partial(self.on_select_threaded, gui=gui)
        connect(on_select, event='select')

        def on_preview_clusters(sender, cluster_ids=()):
            if getattr(sender, 'gui', None) is self.gui and not self._closed:
                self.preview_clusters(cluster_ids)

        connect(on_preview_clusters, event='preview_clusters')

        # Save the view state in the GUI state.
        @connect
        def on_close_view(view_, gui):
            if view_ != self:
                return
            logger.debug('Close view %s.', self.name)
            self._closed = True
            self._pending_selection = None
            self.dock.visibilityChanged.disconnect(on_visibility_changed)
            gui.remove_menu(self.name)
            # The shortcuts and snippets of a closed view would conflict with those of the next
            # view of the same type.
            for action in self.actions._actions_dict.values():
                gui.removeAction(action.qaction)
            if self.actions in gui.actions:
                gui.actions.remove(self.actions)
            unconnect(on_select, on_preview_clusters, on_close_view, on_close, on_closed)
            gui.state.update_view_state(self, self.state)
            self.canvas.close()
            gc.collect(0)

        @connect(event='close_accepted', sender=gui)
        def on_close(sender):
            gui.state.update_view_state(self, self.state)

        @connect(sender=gui)
        def on_closed(sender):
            # The GUI then closes its views one by one: until then, they must not react to each
            # other.
            self._closed = True
            unconnect(on_select, on_preview_clusters)

        # HACK: Fix bug on macOS where docked OpenGL widgets were not displayed at startup.
        self._set_floating = AsyncCaller(delay=5)

        @self._set_floating.set
        def _set_floating():
            # The GUI may have just restored a dock that the user had left floating.
            if not self.dock.isFloating():
                self.dock.setFloating(False)

        emit('view_attached', self, gui)

    def _organize_menu_actions(self):
        """Put view utilities in a consistent footer and normalize separators."""
        menu = self.dock._menu
        utilities = [
            self.actions.get(name) for name in ('toggle_auto_update', 'screenshot', 'close')
        ]
        for action in utilities:
            menu.removeAction(action)

        # Remove leading, trailing, and duplicate separators left behind by
        # independently contributed view actions.
        previous_is_separator = True
        for action in list(menu.actions()):
            if action.isSeparator():
                if previous_is_separator:
                    menu.removeAction(action)
                previous_is_separator = True
            else:
                previous_is_separator = False
        if menu.actions() and menu.actions()[-1].isSeparator():
            menu.removeAction(menu.actions()[-1])

        if menu.actions():
            menu.addSeparator()
        for action in utilities:
            menu.addAction(action)

    @property
    def status(self):
        """To be overridden."""
        return ''

    def update_status(self):
        """Show the status of the view, after the proposed units if it shows a unit preview."""
        if not hasattr(self, 'dock'):
            return
        status = f'{self.status} {self.ex_status}'
        units = self.unit_preview
        if units is None:
            self.dock.set_status(status)
            return
        status = status.strip()
        text, rich_text = (units_legend(units, rich=r, with_counts=False) for r in (False, True))
        self.dock.set_status(
            f'split preview: {text}; {status}',
            rich_text=f'split preview: {rich_text} &nbsp; {escape(status)}',
        )

    # -------------------------------------------------------------------------
    # Misc public methods
    # -------------------------------------------------------------------------

    def toggle_auto_update(self, checked):
        """When on, the view is automatically updated when the cluster selection changes."""
        logger.debug('%s auto update for %s.', 'Enable' if checked else 'Disable', self.name)
        self.auto_update = checked
        emit('toggle_auto_update', self, checked)

    def screenshot(self, dir=None):
        """Save a PNG screenshot of the view into a given directory. By default, the screenshots
        are saved in `~/.phy/screenshots/`."""
        path = screenshot_default_path(self, dir=dir)
        return screenshot(self.canvas, path=path)

    @property
    def state(self):
        """View state, a Bunch instance automatically persisted in the GUI state when the
        GUI is closed. To be overridden."""
        attrs = set(self.state_attrs + self.local_state_attrs)
        return Bunch({key: getattr(self, key, None) for key in attrs})

    def set_state(self, state):
        """Set the view state.

        The passed object is the persisted `self.state` bunch.

        May be overridden.

        """
        logger.debug('Set state for %s.', getattr(self, 'name', self.__class__.__name__))
        for k, v in state.items():
            setattr(self, k, v)

    def show(self):
        """Show the underlying canvas."""
        return self.canvas.show()

    def close(self):
        """Close the view."""
        if hasattr(self, 'dock'):
            return self.dock.close()
        self.canvas.close()
        self._closed = True
        unconnect(self)
        gc.collect(0)


# -----------------------------------------------------------------------------
# Mixins for manual clustering views
# -----------------------------------------------------------------------------


class BaseWheelMixin:
    def on_mouse_wheel(self, e):
        pass


class BaseGlobalView:
    """A view that shows all clusters instead of the selected clusters.

    This view shows the clusters in the same order as in the cluster view. It reacts to sorting
    and filtering events.

    The `get_cluster_data()` method (to be overridden) must return a list of Bunch instances
    with each cluster's data, but also the attributes `cluster_rel`, `cluster_idx`, `cluster_id`.

    """

    # All cluster ids, in the order they are shown in the cluster view.
    all_cluster_ids = ()

    # Like all_cluster_ids, but sorted by increasing it. Internal data is stored in this order.
    sorted_cluster_ids = ()

    # For every cluster (sorted by increasing cluster id), its index in all_cluster_ids.
    cluster_idxs = ()

    # The units that the seeds of the Feature View propose are not among all the clusters.
    shows_unit_preview = False

    def _iter_clusters(self):
        """Iterate through all clusters in their natural order (increasing cluster id).

        Yield a tuple (cluster_rel, cluster_idx, cluster_id).

        cluster_rel : int
            Range from 0 to n_clusters - 1.
        cluster_idx : int
            The position of the current cluster in `self.cluster_ids`
        cluster_id : int
            The cluster id.

        """
        for i in range(len(self.all_cluster_ids)):
            yield i, self.cluster_idxs[i], self.sorted_cluster_ids[i]

    def set_cluster_ids(self, cluster_ids):
        pass

    def set_spike_clusters(self, spike_clusters):
        pass

    def update_cluster_sort(self, cluster_ids):
        pass

    def on_select(self, sender=None, cluster_ids=(), **kwargs):
        # Decide whether the view should react to the select event or not.
        if not self.auto_update:
            return
        # Only the Supervisor and some specific views can trigger a proper select event.
        if sender.__class__.__name__ in ('ClusterView', 'SimilarityView'):
            return
        assert isinstance(cluster_ids, list)
        if not cluster_ids:
            return
        # Without a sender, the view plots a selection, or a part of it, whose colors are known.
        if sender is not None:
            self._update_cluster_color_indices(sender, cluster_ids)
        self.cluster_ids = cluster_ids  # selected clusters


class BaseColorView(BaseWheelMixin):
    """Provide facilities to add and select color schemes in the view."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_attrs += ('color_scheme',)

        # Color schemes.
        self.color_schemes = RotatingProperty()
        # The schemes that color some of the clusters only, {name: function cluster_id => bool}.
        self._color_scheme_filters = {}
        # The last color scheme that was chosen. The GUI state is restored before the schemes of
        # the GUI are added: the view takes the saved one when it is added.
        self._requested_color_scheme = None
        self.add_color_scheme(fun=0, name='blank', colormap='blank', categorical=True)

    def add_color_scheme(
        self,
        fun=None,
        name=None,
        cluster_ids=None,
        colormap=None,
        categorical=None,
        logarithmic=None,
        cluster_filter=None,
    ):
        """Add a color scheme to the view. Can be used as follows:

        ```python
        @connect
        def on_view_attached(gui, view):
            view.add_color_scheme(c.get_depth, name='depth', colormap='linear')
        ```

        A scheme that highlights some of the clusters only has a `cluster_filter`, a function
        `cluster_id => bool`. While it is the current scheme, `Ctrl+click` and `Ctrl+drag` in the
        view select these clusters only.

        """
        if fun is None:
            return partial(
                self.add_color_scheme,
                name=name,
                cluster_ids=cluster_ids,
                colormap=colormap,
                categorical=categorical,
                logarithmic=logarithmic,
                cluster_filter=cluster_filter,
            )
        field = name or fun.__name__
        cs = ClusterColorSelector(
            fun,
            cluster_ids=cluster_ids,
            colormap=colormap,
            categorical=categorical,
            logarithmic=logarithmic,
        )
        is_new = field not in self.color_schemes.keys()
        self.color_schemes.add(field, cs)
        self._color_scheme_filters[field] = cluster_filter
        if is_new and field == self._requested_color_scheme:
            self.color_schemes.set(field)

    def is_cluster_highlighted(self, cluster_id):
        """Whether the current color scheme highlights a cluster: every cluster, unless the
        scheme has a `cluster_filter`."""
        cluster_filter = self._color_scheme_filters.get(self.color_scheme, None)
        return cluster_filter is None or bool(cluster_filter(cluster_id))

    def on_cluster_filter_changed(self):
        """Update the colors after the clusters that the color scheme highlights changed."""
        if self._color_scheme_filters.get(self.color_scheme, None) is not None:
            self.update_color()
            self.update_select_color()

    def get_cluster_colors(self, cluster_ids, alpha=1.0):
        """Return the cluster colors depending on the currently-selected color scheme."""
        cs = self.color_schemes.get()
        if cs is None:  # pragma: no cover
            raise RuntimeError('Make sure that at least a color scheme is added.')
        return cs.get_colors(cluster_ids, alpha=alpha)

    def _neighbor_color_scheme(self, dir=+1):
        name = self.color_schemes._neighbor(dir=dir)
        logger.debug('Switch to `%s` color scheme in %s.', name, self.__class__.__name__)
        self._requested_color_scheme = name
        self.update_color()
        self.update_select_color()
        self.update_status()

    def next_color_scheme(self):
        """Switch to the next color scheme."""
        self._neighbor_color_scheme(+1)

    def previous_color_scheme(self):
        """Switch to the previous color scheme."""
        self._neighbor_color_scheme(-1)

    def update_color(self):
        """Update the cluster colors depending on the current color scheme. To be overridden."""

    def update_select_color(self):
        """Update the cluster colors after the cluster selection changes."""

    @property
    def color_scheme(self):
        """Current color scheme."""
        return self.color_schemes.current

    @color_scheme.setter
    def color_scheme(self, color_scheme):
        """Change the current color scheme."""
        logger.debug('Set color scheme to %s.', color_scheme)
        self._requested_color_scheme = color_scheme
        self.color_schemes.set(color_scheme)
        self.update_color()
        self.update_select_color()
        self.update_status()

    def attach(self, gui):
        super().attach(gui)
        # Set the current color scheme to the GUI state color scheme (automatically set
        # in self.color_scheme).
        self.color_schemes.set(self.color_scheme)

        # Color scheme actions.
        def _make_color_scheme_action(cs):
            def callback():
                self.color_scheme = cs

            return callback

        self.actions.add_view_submenu(
            'Change color scheme', icon='f53f', tooltip='Choose the colors of the clusters'
        )
        for cs in self.color_schemes.keys():
            name = f'Change color scheme to {cs}'
            self.actions.add(
                _make_color_scheme_action(cs),
                show_shortcut=False,
                name=name,
                view_submenu='Change color scheme',
            )
            # The submenu already says what its items change.
            self.actions.get(name).setText(_action_text(cs))

        self.actions.add(
            self.previous_color_scheme, icon='f53f+f0d9', tooltip='Previous color scheme'
        )
        self.actions.add(self.next_color_scheme, icon='f53f+f0da', tooltip='Next color scheme')
        self.actions.separator()

    def on_mouse_wheel(self, e):  # pragma: no cover
        """Change the scaling with the wheel."""
        super().on_mouse_wheel(e)
        if e.modifiers == ('Shift',):
            if e.delta > 0:
                self.next_color_scheme()
            elif e.delta < 0:
                self.previous_color_scheme()


class ScalingMixin(BaseWheelMixin):
    """Provide features to change the scaling.

    Implement increase, decrease, reset actions, as well as control+wheel shortcut."""

    _scaling_param_increment = 1.1
    _scaling_param_min = 1e-3
    _scaling_param_max = 1e3
    _scaling_default = 1.0
    _scaling_modifiers = ('Control',)

    def attach(self, gui):
        super().attach(gui)
        self.actions.add(self.increase, icon='f00e', tooltip='Scale up')
        self.actions.add(self.decrease, icon='f010', tooltip='Scale down')
        self.actions.add(self.reset_scaling, icon='f002+f2ea', tooltip='Reset the scale')
        self.actions.separator()

    def on_mouse_wheel(self, e):  # pragma: no cover
        """Change the scaling with the wheel."""
        super().on_mouse_wheel(e)
        if e.modifiers == self._scaling_modifiers:
            if e.delta > 0:
                self.increase()
            else:
                self.decrease()

    def _get_scaling_value(self):  # pragma: no cover
        """Return the scaling parameter. May be overridden."""
        return self.scaling

    def _set_scaling_value(self, value):  # pragma: no cover
        """Set the scaling parameter. May be overridden."""
        self.scaling = value

    def increase(self):
        """Increase the scaling parameter."""
        value = self._get_scaling_value()
        self._set_scaling_value(
            min(self._scaling_param_max, value * self._scaling_param_increment)
        )

    def decrease(self):
        """Decrease the scaling parameter."""
        value = self._get_scaling_value()
        self._set_scaling_value(
            max(self._scaling_param_min, value / self._scaling_param_increment)
        )

    def reset_scaling(self):
        """Reset the scaling to the default value."""
        self._set_scaling_value(self._scaling_default)


class MarkerSizeMixin(BaseWheelMixin):
    _marker_size = 5.0
    _default_marker_size = 5.0
    _marker_size_min = 1e-2
    _marker_size_max = 1e2
    _marker_size_increment = 1.1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_attrs += ('marker_size',)
        self.local_state_attrs += ()

    # Marker size
    # -------------------------------------------------------------------------

    @property
    def marker_size(self):
        """Size of the spike markers, in pixels."""
        return self._marker_size

    @marker_size.setter
    def marker_size(self, val):
        assert val > 0
        self._marker_size = val
        self.visual.set_marker_size(val)
        # The spikes of a split preview are drawn over the others, at the same size.
        if len(getattr(self, '_split_preview_spike_ids', ())):
            self._show_split_preview()
        self.canvas.update()

    def attach(self, gui):
        super().attach(gui)
        self.actions.add(self.increase_marker_size, icon='f111+f067', tooltip='Larger points')
        self.actions.add(self.decrease_marker_size, icon='f111+f068', tooltip='Smaller points')
        self.actions.add(
            self.reset_marker_size, icon='f111+f2ea', tooltip='Reset the size of the points'
        )
        self.actions.separator()

    def increase_marker_size(self):
        """Increase the scaling parameter."""
        self.marker_size = min(
            self._marker_size_max, self.marker_size * self._marker_size_increment
        )

    def decrease_marker_size(self):
        """Decrease the scaling parameter."""
        self.marker_size = max(
            self._marker_size_min, self.marker_size / self._marker_size_increment
        )

    def reset_marker_size(self):
        """Reset the scaling to the default value."""
        self.marker_size = self._default_marker_size

    def on_mouse_wheel(self, e):  # pragma: no cover
        """Change the scaling with the wheel."""
        super().on_mouse_wheel(e)
        if e.modifiers == ('Alt',):
            if e.delta > 0:
                self.increase_marker_size()
            else:
                self.decrease_marker_size()


_NO_SPIKES = np.array([], dtype=np.int64)


class SplitSelectionMixin:
    """Coordinate transient built-in split selections between views in one GUI.

    Split selections are deliberately view-local and transient.  This mixin
    makes them mutually exclusive; it does not participate in the
    ``request_split`` commit event.

    It also previews a split selection in every view of the GUI that has this mixin: every
    view draws the spikes it displays that the split action (`K`) would split off in
    `split_preview_color`, over the other spikes. Each view shows its own sample of spikes, so
    the view of the split selection, the source, publishes a function telling which spikes it
    would split off, and the other views call it on the spikes they display. The source emits
    `split_preview_changed(view, contains)`, where `contains(spike_ids)` returns a boolean
    array or None if the source cannot tell, and emits it again with `contains=None` when the
    preview stops.

    A lasso is previewed from its third point and again after every new point, with the
    `spikes_in_lasso` method of its view, which tests the points it shows itself. The waveform
    view previews its split boxes with `spikes_in_split_boxes`, from its count of the spikes
    passing through every box. A view takes part through the hooks
    `_displayed_spikes_in_lasso()`, `_split_preview_candidates()` and `_show_split_preview()`.

    """

    # Color of the spikes that the split selection would split off, in every view.
    split_preview_color = (1.0, 0.4, 0.1, 1.0)
    # The split selection previewed in this view, `(view, contains)`, of this view or of
    # another view of the GUI, or None.
    _split_preview = None
    # The displayed spikes that the previewed split selection would split off.
    _split_preview_spike_ids = _NO_SPIKES
    # The clusters that the lasso of this view was drawn on, or None without a lasso.
    _lasso_cluster_ids = None

    # Hooks
    # -------------------------------------------------------------------------

    def spikes_in_lasso(self, spike_ids):
        """Return a boolean array telling which of these spikes are inside the lasso of this
        view, or None if the view cannot tell.

        The other views of the GUI call it on the spikes they display, to preview the lasso.
        Views whose lasso selects spikes override it.

        """
        return None

    def _displayed_spikes_in_lasso(self):
        """Return the ids of the spikes this view displays inside its own lasso. To override."""
        return _NO_SPIKES

    def _displayed_spikes_by_cluster(self):
        """Return `(cluster_id, spike_ids)` pairs, the displayed spikes of the selected clusters
        that a split selection can take. To override."""
        return ()

    def _split_preview_candidates(self):
        """Return the ids of the displayed spikes that the split preview of another view can
        draw, or None."""
        spike_ids = [np.asarray(ids) for _, ids in self._displayed_spikes_by_cluster()]
        return np.unique(np.concatenate(spike_ids)) if spike_ids else None

    def _show_split_preview(self):
        """Redraw the displayed spikes, those in `_split_preview_spike_ids` in the preview color.
        To override."""

    def _own_split_preview_spikes(self):
        """Return the displayed spikes that the split selection of this view would split off,
        as a dict `{cluster_id: sorted spike ids}`, or an empty dict if this view does not
        own the split preview.

        The waveform view draws the waveforms of these spikes when it does not display them.

        """
        if not self._owns_split_preview() or not len(self._split_preview_spike_ids):
            return {}
        out = {}
        for cluster_id, spike_ids in self._displayed_spikes_by_cluster():
            spike_ids = np.asarray(spike_ids, dtype=np.int64)
            spike_ids = spike_ids[np.isin(spike_ids, self._split_preview_spike_ids)]
            if len(spike_ids):
                out.setdefault(cluster_id, []).append(spike_ids)
        return {cluster_id: np.unique(np.concatenate(ids)) for cluster_id, ids in out.items()}

    # Split preview
    # -------------------------------------------------------------------------

    def _owns_split_preview(self):
        return self._split_preview is not None and self._split_preview[0] is self

    def _in_lasso(self, pos):
        """Return which positions, in the coordinates of the lasso polygon, are inside the
        lasso of this view; a position with a non-finite coordinate is not."""
        pos = np.asarray(pos, dtype=np.float64).reshape((-1, 2))
        inside = np.zeros(len(pos), dtype=bool)
        finite = np.isfinite(pos).all(axis=1)
        if finite.any():
            inside[finite] = self.canvas.lasso.in_polygon(pos[finite])
        return inside

    def _find_split_preview_spike_ids(self):
        """Return the ids of the displayed spikes that the previewed split selection would
        split off."""
        if self._split_preview is None:
            return _NO_SPIKES
        source, contains = self._split_preview
        if source is self:
            spike_ids = self._displayed_spikes_in_lasso()
        else:
            candidates = self._split_preview_candidates()
            if candidates is None or not len(candidates):
                return _NO_SPIKES
            candidates = np.asarray(candidates, dtype=np.int64)
            inside = contains(candidates)
            if inside is None:
                return _NO_SPIKES
            spike_ids = candidates[np.asarray(inside, dtype=bool)]
        return np.unique(np.asarray(spike_ids, dtype=np.int64))

    def _update_split_preview(self, redraw=True):
        """Find the displayed spikes that the previewed split selection would split off, and
        redraw them if they have changed. Return whether they have changed.

        A view calls it with `redraw=False` while it plots new data, before drawing them.

        """
        spike_ids = self._find_split_preview_spike_ids()
        changed = not np.array_equal(spike_ids, self._split_preview_spike_ids)
        self._split_preview_spike_ids = spike_ids
        if changed and redraw:
            self._show_split_preview()
        return changed

    def _emit_split_preview(self):
        """Let the other views of the GUI preview the split selection of this view, with the
        function in `_split_preview`, or stop previewing it."""
        if self.gui is not None:
            contains = self._split_preview[1] if self._owns_split_preview() else None
            emit('split_preview_changed', self, contains=contains)

    def _on_own_lasso_changed(self):
        """Preview the lasso of this view in every view, from its third point, or stop."""
        lasso = getattr(self.canvas, 'lasso', None)
        if lasso is not None and lasso.count >= 3:
            self._split_preview = (self, self.spikes_in_lasso)
        elif self._owns_split_preview():
            self._split_preview = None
        else:
            return
        self._update_split_preview()
        self._emit_split_preview()

    def _replot_split_preview(self):
        """Find and draw the displayed spikes of the split preview after this view has
        plotted new data. If the preview is the lasso of this view, the other views test their
        spikes again, as the coordinates of the lasso may have changed with the data."""
        self._update_split_preview(redraw=False)
        self._show_split_preview()
        if self._owns_split_preview():
            self._emit_split_preview()

    def _on_split_preview_changed(self, sender, contains=None):
        """Preview the split selection of another view of the GUI, or stop previewing it."""
        if sender is self or getattr(sender, 'gui', None) is not self.gui:
            return
        if contains is not None:
            self._split_preview = (sender, contains)
        elif self._split_preview is not None and self._split_preview[0] is sender:
            self._split_preview = None
        else:
            return
        self._update_split_preview()

    # Split selection
    # -------------------------------------------------------------------------

    def clear_split_selection(self):
        """Clear this view's transient split selection.

        Views with another kind of split preview can override this hook, call
        ``super()``, and clear their own preview state as well.
        """
        self.canvas.lasso.clear()

    def _clear_outdated_lasso(self, cluster_ids):
        """Clear the lasso of this view if it was drawn on other clusters than these: the split
        action would take their spikes, at the scale of the previous plot."""
        if self._lasso_cluster_ids not in (None, frozenset(cluster_ids or ())):
            self.canvas.lasso.clear()

    def on_select(self, cluster_ids=None, **kwargs):
        self._clear_outdated_lasso(cluster_ids)
        super().on_select(cluster_ids=cluster_ids, **kwargs)

    def _on_selection_deferred(self, cluster_ids):
        # Also if only the order of the clusters changes: the axes may depend on it, and the view
        # does not plot the clusters again under the lasso.
        if self._lasso_cluster_ids is not None and cluster_ids != list(self.cluster_ids or ()):
            self.canvas.lasso.clear()
        super()._on_selection_deferred(cluster_ids)

    def _leave_unit_preview(self):
        """Show the selected cluster again if the view shows the units proposed for it, to start a
        split selection that needs one cluster. This clears the seeds of the Feature View, like
        any other split selection."""
        if self.unit_preview is not None and len(self.unit_preview.cluster_ids) == 1:
            self.activate_split_selection()

    def activate_split_selection(self):
        """Make this view's transient split selection the active built-in one."""
        if self.gui is not None:
            emit('split_selection_activated', self)

    def _add_lasso_gestures(self):
        """List the lasso gestures of the canvas (`Lasso.on_mouse_click`) in the GUI's
        reference of shortcuts and commands."""
        self.actions.add_mouse_gesture(
            'add_lasso_point',
            'ctrl+left click',
            'Add a point to the lasso, a polygon around the spikes that the split action '
            '(K by default) splits off. In a view with subplots, the lasso stays in the '
            'subplot of its first point.',
        )
        self.actions.add_mouse_gesture('clear_lasso', 'ctrl+right click', 'Clear the lasso.')

    def attach(self, gui):
        super().attach(gui)

        @connect(event='lasso_updated')
        def on_lasso_updated(sender, polygon):
            if sender != self.canvas:
                return
            # Clear the split selections of the other views before previewing this lasso,
            # so that clearing them cannot clear the preview.
            if len(polygon):
                self.activate_split_selection()
                # After that, as the view may have just left a preview of proposed units.
                if self._lasso_cluster_ids is None:
                    self._lasso_cluster_ids = frozenset(self.cluster_ids or ())
            else:
                self._lasso_cluster_ids = None
            self._on_own_lasso_changed()

        @connect(event='split_selection_activated')
        def on_split_selection_activated(sender):
            if sender is self or getattr(sender, 'gui', None) is not self.gui:
                return
            self.clear_split_selection()

        @connect(event='split_preview_changed')
        def on_split_preview_changed(sender, contains=None):
            self._on_split_preview_changed(sender, contains=contains)

        @connect(event='close_view')
        def on_close_view(view, sender):
            if view is not self:
                return
            if self._owns_split_preview():
                self._split_preview = None
                self._emit_split_preview()
            unconnect(on_lasso_updated)
            unconnect(on_split_selection_activated)
            unconnect(on_split_preview_changed)
            unconnect(on_close_view)


class LassoMixin(SplitSelectionMixin):
    """Lasso split of the spikes of the selected clusters, in a view whose `plot()` keeps the
    plotted Bunch instances, with attributes `pos`, `spike_ids` and `cluster_id` (None for
    background spikes), in `_displayed_bunchs`, and draws them with `self.data_bounds`."""

    _displayed_bunchs = ()

    def _lasso_bunchs(self):
        """The displayed bunches of the selected clusters, with a spike id for every point."""
        out = []
        for bunch in self._displayed_bunchs or ():
            # Skip background points.
            if 'cluster_id' in bunch and bunch.cluster_id is None:
                continue
            spike_ids = bunch.get('spike_ids', None)
            pos = bunch.get('pos', None)
            if spike_ids is None or pos is None or len(spike_ids) != len(pos):
                continue
            out.append(bunch)
        return out

    def _lasso_ndc(self, pos):
        """Normalize data positions like the plot, the lasso polygon is in these coordinates."""
        pos = np.asarray(pos, dtype=np.float64).reshape((-1, 2))
        with np.errstate(all='ignore'):
            return range_transform([self.data_bounds], [NDC], pos)

    def _displayed_spikes_in_lasso(self):
        if self.canvas.lasso.count < 3 or getattr(self, 'data_bounds', None) is None:
            return _NO_SPIKES
        spike_ids = [
            np.asarray(bunch.spike_ids)[self._in_lasso(self._lasso_ndc(bunch.pos))]
            for bunch in self._lasso_bunchs()
        ]
        return np.concatenate(spike_ids) if spike_ids else _NO_SPIKES

    def _displayed_spikes_by_cluster(self):
        return [(bunch.get('cluster_id'), bunch.spike_ids) for bunch in self._lasso_bunchs()]

    def _show_split_preview(self):
        """Draw the displayed spikes of the split preview in the preview color, with
        `self.split_preview_visual`, a scatter visual added after the others."""
        visual = getattr(self, 'split_preview_visual', None)
        if visual is None:
            return
        visual.reset_batch()
        shown = False
        if len(self._split_preview_spike_ids) and getattr(self, 'data_bounds', None) is not None:
            for bunch in self._lasso_bunchs():
                inside = np.isin(bunch.spike_ids, self._split_preview_spike_ids)
                if inside.any():
                    visual.add_batch_data(
                        pos=np.asarray(bunch.pos)[inside],
                        color=self.split_preview_color,
                        size=getattr(self, '_marker_size', 5.0),
                        data_bounds=self.data_bounds,
                    )
                    shown = True
        if shown:
            self.canvas.update_visual(visual)
            visual.show()
        else:
            visual.hide()
        self.canvas.update()

    def on_request_split(self, sender=None):
        """Return the spikes enclosed by the lasso."""
        if self.canvas.lasso.count < 3 or not len(self.cluster_ids):  # pragma: no cover
            return np.array([], dtype=np.int64)

        # Get all points from all clusters.
        pos = []
        spike_ids = []

        # each item is a Bunch with attribute `pos` et `spike_ids`
        bunchs = self.get_clusters_data(load_all=True)
        if bunchs is None:
            return
        for bunch in bunchs:
            # Skip background points.
            # NOTE: we need to make sure that the bunch has a cluster_id key.
            if 'cluster_id' in bunch and bunch.cluster_id is None:
                continue
            # Load all spikes.
            points = np.c_[bunch.pos]
            pos.append(points)
            spike_ids.append(bunch.spike_ids)
        if not pos:  # pragma: no cover
            logger.warning('Empty lasso.')
            return np.array([])
        pos = np.vstack(pos)
        pos = range_transform([self.data_bounds], [NDC], pos)
        spike_ids = np.concatenate(spike_ids)

        # Find lassoed spikes.
        ind = self.canvas.lasso.in_polygon(pos)
        self.canvas.lasso.clear()
        return np.unique(spike_ids[ind])

    def attach(self, gui):
        super().attach(gui)
        self._add_lasso_gestures()
        connect(self.on_request_split)

        @connect(event='close_view', sender=self)
        def on_close_view(view, gui):
            unconnect(self.on_request_split)
            unconnect(on_close_view)
