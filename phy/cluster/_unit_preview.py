"""Unit preview: show the units that the k-means seeds of the Feature View propose in the other
views, before the split."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
from types import MappingProxyType

import numpy as np
from phylib.utils import Bunch, connect, unconnect

from phy.gui.qt import LatestTask, QLabel, QTimer
from phy.utils.color import selected_cluster_color

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Utils
# ------------------------------------------------------------------------------

_INDICATOR_STYLESHEET = (
    'background-color: #202020; color: white; font-weight: bold; padding: 2px 10px; '
    'border: 1px solid #808080;'
)


def color_mark(color):
    """Return a mark in the color of a cluster, as rich text."""
    r, g, b = (int(255 * c) for c in color[:3])
    return f'<span style="color: rgb({r}, {g}, {b});">&#9670;</span>&nbsp;'


def units_legend(units, rich=False, with_counts=True):
    """Return the id of every proposed unit, and its number of spikes if `with_counts` is True, each
    next to a mark in the color of the unit if `rich` is True. `units` is the `unit_preview` of a
    view."""
    texts = [f'{c}: {n:,}' if with_counts else str(c) for c, n in zip(units.to, units.counts)]
    if not rich:
        return ' + '.join(texts)
    return '&nbsp; '.join(f'{color_mark(c)}{text}' for c, text in zip(units.colors, texts))


# ------------------------------------------------------------------------------
# Unit preview
# ------------------------------------------------------------------------------


class UnitPreview:
    """Show the units that a split would make in every view, while the seeds of the Feature View
    divide the selected clusters.

    The Feature View emits `split_groups_changed(view, groups)` when its seeds change (see
    `SeededSplitMixin`). The groups are found for every spike of the selected clusters, on another
    thread, and the views show them as the clusters that the split action (`K`) would make: with
    the same ids and spikes (see `Clustering.preview_units()`), in the colors of the seeds. The
    Feature View and the views of all the clusters keep the selected clusters.

    The curation, the selection and the cluster tables do not change, and every action stays
    available. An indicator in the status bar of the GUI lists the proposed units, and every view
    names them in its own status bar. The views show the selected clusters again when the seeds are
    removed, and a new selection or a change of the clusters ends the preview.

    A view shows the units unless its class attribute `shows_unit_preview` is False. Its attribute
    `unit_preview` is then a Bunch with `cluster_ids`, the clusters that would be split, `to`, the
    ids of the units, and their `counts` and `colors`.

    """

    # Milliseconds without a change of the seeds before the other views are updated: placing several
    # seeds in a row must stay fast.
    delay = 150
    # The groups are found for this many spikes at a time.
    batch_size = 50_000

    def __init__(self, supervisor):
        self.supervisor = supervisor
        # The selected-color slots of the proposed units, while they are shown.
        self.color_indices = None
        # The groups of the seeds, and the view that they come from.
        self._groups = None
        self._source = None
        # The key of the groups that the views show, and these views.
        self._key = None
        self._views = []
        self._units = None
        self._indicator = None
        self._task = LatestTask()
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.update)
        self._handlers = ()

    @property
    def enable_threading(self):
        """Whether the groups may be computed on another thread."""
        return self._task.enable_threading

    @enable_threading.setter
    def enable_threading(self, value):
        self._task.enable_threading = bool(value)

    @property
    def is_active(self):
        """Whether the views show proposed units."""
        return self.supervisor.clustering.unit_preview is not None

    @property
    def gui(self):
        return getattr(self.supervisor, 'gui', None)

    def attach(self, gui):
        """Follow the seeds of the views of the GUI."""

        @connect(event='split_groups_changed')
        def on_split_groups_changed(sender, groups=None):
            if getattr(sender, 'gui', None) is not gui:
                return
            if groups is not None:
                self._source, self._groups = sender, groups
                if groups.key != self._key:
                    self._schedule()
            elif sender is self._source:
                self._source = self._groups = None
                self.exit()

        @connect(event='select', sender=self.supervisor)
        def on_select(sender, cluster_ids, **kwargs):
            # The views show the selected clusters. The seeds are still there if these are the same.
            self._key = None
            if self._groups is not None:
                self._schedule(0)

        @connect(event='cluster', sender=self.supervisor)
        def on_cluster(sender, up):
            # An action has ended the preview of the clustering, but the views still show it.
            if self._views and not self.is_active:
                self._key = None
                self._schedule(0)

        @connect(event='view_attached')
        def on_view_attached(view, gui_):
            if gui_ is gui and self.is_active:
                self._schedule(0)

        @connect(event='close_view')
        def on_close_view(view, gui_):
            self._views = [v for v in self._views if v is not view]

        @connect(event='close_accepted', sender=gui)
        def on_close(sender):
            # The controller may outlive the GUI.
            self._stop()
            for handler in (*self._handlers, on_close):
                unconnect(handler)
            self._handlers = ()
            self._groups = self._source = self._indicator = None

        self._handlers = (
            on_split_groups_changed,
            on_select,
            on_cluster,
            on_view_attached,
            on_close_view,
        )

    # Preview
    # -------------------------------------------------------------------------

    def _schedule(self, delay=None):
        """Update the views after the events being handled, which may be a new selection."""
        delay = self.delay if delay is None else delay
        self._timer.start(delay if self.enable_threading else 0)

    def _can_preview(self):
        """Whether the split action would divide the selected clusters into the current groups."""
        supervisor, groups = self.supervisor, self._groups
        return (
            groups is not None
            and np.count_nonzero(groups.counts) >= 2
            and groups.cluster_ids <= set(supervisor.selected)
            and groups.cluster_ids <= set(supervisor.clustering.spikes_per_cluster)
            and not supervisor.selection.state.is_merge_mode
            and not supervisor.merge_preview.is_active
        )

    def update(self):
        """Show the units that the seeds propose, or the selected clusters if there are none."""
        self._timer.stop()
        if not self._can_preview():
            self.exit()
            return
        groups = self._groups
        if self.is_active and groups.key == self._key:
            # A view was added.
            self._show_units(only_new=True)
            return
        spikes_per_cluster = self.supervisor.clustering.spikes_per_cluster
        spike_ids = np.sort(np.concatenate([spikes_per_cluster[c] for c in groups.cluster_ids]))

        def find_groups(check):
            labels = []
            for i in range(0, len(spike_ids), self.batch_size):
                check()
                batch = groups.get_labels(spike_ids[i : i + self.batch_size])
                if batch is None:
                    return None
                labels.append(batch)
            return np.concatenate(labels)

        def on_error(error):
            logger.warning('The proposed units could not be computed: %s.', error)
            self.exit()

        self._task.submit(
            find_groups, lambda labels: self._on_groups(groups, spike_ids, labels), on_error
        )

    def _on_groups(self, groups, spike_ids, labels):
        """Show the units, once the group of every spike of the selected clusters is known."""
        if groups is not self._groups or not self._can_preview():
            return
        present = np.unique(labels[labels >= 0]) if labels is not None else ()
        if len(present) < 2:
            self.exit()
            return
        # As the view of the seeds requests the split: the spikes without features are left out.
        kept = labels >= 0
        clustering = self.supervisor.clustering
        clustering.preview_units(spike_ids[kept], np.searchsorted(present, labels[kept]))
        units = clustering.unit_preview
        # The units have the colors of the seeds. The spikes left in a cluster take the next one.
        used = set(groups.color_indices)
        free = (i for i in range(len(used) + len(units.to)) if i not in used)
        color_indices = {
            c: groups.color_indices[present[k]] if k >= 0 else next(free)
            for c, k in zip(units.to, units.groups)
        }
        self.color_indices = MappingProxyType(color_indices)
        self._key = groups.key
        self._units = Bunch(
            cluster_ids=units.cluster_ids,
            to=units.to,
            counts=[len(clustering.spikes_per_cluster[c]) for c in units.to],
            colors=[selected_cluster_color(color_indices[c], 1.0) for c in units.to],
        )
        logger.debug('Preview of the split of %s: %s.', units.cluster_ids, units.to)
        self._show_indicator()
        self._show_units()

    def _shows_units(self, view):
        return (
            getattr(view, 'shows_unit_preview', False)
            and view is not self._source
            and view.auto_update
            and not view._closed
        )

    def _show_units(self, only_new=False):
        """Show the units in the views, or only in those that do not show them yet."""
        supervisor = self.supervisor
        cluster_ids = supervisor.clustering.displayed_clusters(supervisor.selected)
        shown = list(self._views)
        self._views = [view for view in self.gui.views if self._shows_units(view)]
        # The view may have stopped its automatic updates since the last seed.
        for view in shown:
            if view not in self._views:
                view.unit_preview = None
        for view in self._views:
            if only_new and view in shown:
                continue
            view.unit_preview = self._units
            self._update_view(view, cluster_ids)

    def _update_view(self, view, cluster_ids):
        try:
            view.on_select_threaded(self.supervisor, list(cluster_ids), gui=self.gui)
        except Exception as e:
            # One view, for example of a plugin, must not prevent the update of the others.
            logger.warning('%s could not show clusters %s: %s.', view.name, cluster_ids, e)
            logger.debug('Traceback:', exc_info=True)

    def _stop(self):
        """Forget the units. Return the views that show them."""
        self._timer.stop()
        self._task.cancel()
        self.supervisor.clustering.end_unit_preview()
        self.color_indices = self._key = self._units = None
        views, self._views = self._views, []
        for view in views:
            view.unit_preview = None
        return views

    def exit(self, restore_views=True):
        """End the preview, and show the selected clusters in the views again if `restore_views`:
        a new selection does it anyway."""
        views = self._stop()
        if self._indicator is not None:
            self.gui.statusBar().removeWidget(self._indicator)
            self._indicator.deleteLater()
            self._indicator = None
        cluster_ids = self.supervisor.selected
        # After an action, the selected clusters may be gone: the new ones are about to be selected.
        if restore_views and set(cluster_ids) <= set(self.supervisor.clustering.cluster_ids):
            for view in views:
                self._update_view(view, cluster_ids)

    # User interface
    # -------------------------------------------------------------------------

    def _show_indicator(self):
        """Tell in the status bar of the GUI which units the views show."""
        if self._indicator is None:
            self._indicator = QLabel(self.gui)
            self._indicator.setStyleSheet(_INDICATOR_STYLESHEET)
            self.gui.statusBar().addPermanentWidget(self._indicator)
        units = self._units
        what = 'cluster' if len(units.cluster_ids) == 1 else 'clusters'
        clusters = ' + '.join(map(str, units.cluster_ids))
        self._indicator.setText(
            f'SPLIT PREVIEW: {what} {clusters} as &nbsp;{units_legend(units, rich=True)} spikes'
        )
        self._indicator.setToolTip(
            'The views show the units that the split would make, in the colors of the seeds of the '
            'Feature View. Nothing has changed yet.'
        )
        self._indicator.show()
