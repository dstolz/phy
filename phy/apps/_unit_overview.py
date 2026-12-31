"""Whole-dataset overviews for controllers with templates: the Unit Map View and the
cell-type scatter."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

import numpy as np
from phylib.utils import connect, unconnect

from phy.cluster._unit_overview import (
    WAVEFORM_SHAPE_METRICS,
    template_unit_position,
    waveform_shape_metrics,
)
from phy.cluster.views.celltype import CellTypeScatterView
from phy.cluster.views.unit_map import UnitMapView
from phy.gui import Actions

logger = logging.getLogger(__name__)


# Axis labels of the cluster attributes, with their units.
SCATTER_FIELD_LABELS = {
    'fr': 'firing rate (spk/s)',
    'depth': 'depth (um)',
    'amp': 'template amplitude',
    'n_spikes': 'number of spikes',
    **WAVEFORM_SHAPE_METRICS,
}

# Colors of the cluster groups in the overviews, those of the rows of the cluster view:
# noise, MUA, good, and unsorted or any other group.
_GROUP_ORDER = ('noise', 'mua', 'good')
_GROUP_COLORS = {'noise': '#777777', 'mua': '#afafaf', 'good': '#86d16d'}
_OTHER_GROUP_COLOR = '#ffffff'

# Cluster view columns offered as color schemes in the overviews, {column: logarithmic}.
_COLOR_COLUMNS = {'amp': False, 'n_spikes': True}


# -----------------------------------------------------------------------------
# Mixin
# -----------------------------------------------------------------------------


class UnitOverviewMixin:
    """Add the Unit Map View and the Cell Type Scatter View to a controller with templates,
    and the waveform-shape metrics to its Cluster Scatter Views.

    The positions and waveform shapes are computed from the templates of the clusters when a
    view first needs them, then kept for the session: they add no column to the cluster view
    and no work at startup.

    """

    # Channels below this fraction of a cluster's largest amplitude are left out of its
    # position, so that channels at the noise level do not pull it to the middle of its
    # channels. See `phy.cluster._unit_overview.unit_position()`.
    unit_position_min_amplitude = 0.1

    def _set_view_creator(self):
        super()._set_view_creator()
        self.view_creator['UnitMapView'] = self.create_unit_map_view
        self.view_creator['CellTypeScatterView'] = self.create_cell_type_scatter_view

    # Cluster values
    # -------------------------------------------------------------------------

    def _unit_overview_value(self, name, cluster_id, compute):
        """Return `compute(cluster_id)`, computed once per cluster and kept for the session.

        The id of a cluster always stands for the same spikes, so its values never change. The
        exceptions are not kept: the merged cluster of a merge preview, whose id goes to the
        next cluster created, maybe with other spikes, and the clusters without spikes, which
        a preview hides or which an undo may bring back.

        """
        caches = self.__dict__.setdefault('_unit_overview_caches', {})
        cache = caches.setdefault(name, {})
        cluster_id = int(cluster_id)
        if cluster_id in cache:
            return cache[cluster_id]
        value = compute(cluster_id)
        clustering = self.supervisor.clustering
        if self._cluster_exists(cluster_id) and cluster_id < clustering.new_cluster_id():
            cache[cluster_id] = value
        return value

    def _cluster_exists(self, cluster_id):
        return cluster_id in self.supervisor.clustering.spikes_per_cluster

    def _get_cluster_template_waveform(self, cluster_id):
        """Return the waveform of a cluster estimated from its templates, or None."""
        if not self._cluster_exists(cluster_id):
            return None
        try:
            return self._get_similarity_waveform(cluster_id)
        except Exception as e:  # pragma: no cover
            logger.debug('No template waveform for cluster %s: %s', cluster_id, e)
            return None

    def get_cluster_position(self, cluster_id):
        """Return the estimated position `(x, y)` of a cluster on the probe, in the units of
        the channel positions, or NaN if the cluster has no template or does not exist.

        This is the center of mass of the cluster's channels, weighted by the peak-to-peak
        amplitude of its waveform on each: `sum(a_i * p_i) / sum(a_i)`, over the channels
        whose amplitude is at least `unit_position_min_amplitude` (10%) of the largest. The
        waveform is that of the cluster's templates, averaged over the cluster's spikes as
        for the similarities, on the channels of these templates: the channels closest to a
        template's peak channel, in the same channel group.

        """

        def compute(cluster_id):
            waveform = self._get_cluster_template_waveform(cluster_id)
            if waveform is None:
                return np.full(2, np.nan)
            return template_unit_position(
                waveform.data,
                np.asarray(self.model.channel_positions)[waveform.channel_ids],
                min_fraction=self.unit_position_min_amplitude,
            )

        return self._unit_overview_value('position', cluster_id, compute)

    def get_waveform_shape(self, cluster_id):
        """Return the waveform-shape metrics of a cluster, `{name: value}`, measured on its
        template's peak channel as for the unit classifier. NaN without a template."""

        def compute(cluster_id):
            waveform = self._get_cluster_template_waveform(cluster_id)
            template = None if waveform is None else waveform.data
            if template is None:
                return dict.fromkeys(WAVEFORM_SHAPE_METRICS, np.nan)
            return waveform_shape_metrics(template, self.model.sample_rate)

        return self._unit_overview_value('shape', cluster_id, compute)

    def _get_scatter_extra_metrics(self):
        """Return the cluster values that the scatter views compute when an axis needs them."""

        def _metric(name):
            return lambda cluster_id: self.get_waveform_shape(cluster_id)[name]

        return {name: _metric(name) for name in WAVEFORM_SHAPE_METRICS}

    # Views
    # -------------------------------------------------------------------------

    def create_cluster_scatter_view(self):
        """Create a cluster scatter view, with the waveform-shape metrics among its axes."""
        view = super().create_cluster_scatter_view()
        view.extra_metrics.update(self._get_scatter_extra_metrics())
        view.field_labels.update(SCATTER_FIELD_LABELS)
        self._link_hovered_cluster(view)
        return view

    def _highlight_cluster_rows(self, cluster_ids):
        for table in (self.supervisor.cluster_view, self.supervisor.similarity_view):
            table.set_highlighted_ids(cluster_ids)

    def _link_hovered_cluster(self, view):
        """Outline in the cluster tables the cluster under the mouse cursor in a view."""

        @connect(sender=view)
        def on_highlight_clusters(sender, cluster_ids=()):
            self._highlight_cluster_rows(cluster_ids)

        @connect(event='close_view', sender=view)
        def on_close_view(view_, gui):
            self._highlight_cluster_rows(())
            unconnect(on_highlight_clusters)
            unconnect(on_close_view)

    def _group_colormap(self):
        """Return the colors of noise, MUA, good and other clusters, as in the cluster view."""
        table = getattr(self.supervisor.cluster_view, '_group_colors', None) or {}
        colors = []
        for group in _GROUP_ORDER:
            color = table.get(group, None)
            name = color.name() if hasattr(color, 'name') else _GROUP_COLORS[group]
            colors.append(name)
        colors.append(_OTHER_GROUP_COLOR)
        return np.array([[int(name[i : i + 2], 16) / 255.0 for i in (1, 3, 5)] for name in colors])

    def _group_color_index(self, cluster_id):
        group = self.supervisor.cluster_meta.get('group', cluster_id)
        return _GROUP_ORDER.index(group) if group in _GROUP_ORDER else len(_GROUP_ORDER)

    def _shown_cluster_ids(self, added=()):
        """Return the clusters that the cluster view shows, with its filter, sorted by id."""
        cluster_ids = [int(c) for c in self.supervisor.clustering.cluster_ids]
        cluster_view = self.supervisor.cluster_view
        if cluster_view.is_ready():
            shown = {int(c) for c in self.supervisor.shown_cluster_ids}
            shown.update(int(c) for c in added)
            cluster_ids = [c for c in cluster_ids if c in shown] or cluster_ids
        return np.array(sorted(cluster_ids), dtype=np.int64)

    def _attach_overview_view(self, view, default_color_scheme='cluster_group'):
        """Keep a view of all clusters up to date with the cluster view filter and with
        merges, splits, and changes of groups and labels, and link it to the cluster tables."""
        supervisor = self.supervisor
        # This method updates the view, with the clusters that the cluster view shows.
        view.follow_cluster_events = False

        functions = dict(self._concatenated_waveform_functions())
        if 'templates' in functions or 'mean_waveforms' in functions:
            view.hover_waveform = self._get_hover_cluster_waveform

        def refresh(cluster_ids=None, added=()):
            if cluster_ids is None:
                cluster_ids = self._shown_cluster_ids(added)
            view.set_cluster_ids(np.sort(np.asarray(cluster_ids, dtype=np.int64)))
            view.plot()
            view.update_select_color()

        @connect(sender=supervisor.cluster_view)
        def on_table_filter(sender, cluster_ids):
            """Show the clusters that pass the filter of the cluster view."""
            if not view.auto_update or cluster_ids is None or not len(cluster_ids):
                return
            refresh(cluster_ids)

        @connect(sender=supervisor)
        def on_cluster(sender, up):
            """Follow merges, splits, undo and redo, and changes of groups and labels."""
            if view.auto_update:
                refresh(added=getattr(up, 'added', None) or ())

        @connect(sender=view)
        def on_view_attached(view_, gui):
            # The GUI has just added its color schemes to the view. The groups get the colors
            # that they have in the cluster view.
            view.add_color_scheme(
                fun=self._group_color_index,
                name='cluster_group',
                cluster_ids=supervisor.clustering.cluster_ids,
                colormap=self._group_colormap(),
                categorical=True,
            )
            for name, logarithmic in _COLOR_COLUMNS.items():
                metric = supervisor.cluster_metrics.get(name, None)
                if metric is not None and name not in view.color_schemes.keys():
                    view.add_color_scheme(
                        fun=metric,
                        name=name,
                        cluster_ids=supervisor.clustering.cluster_ids,
                        colormap='linear',
                        categorical=False,
                        logarithmic=logarithmic,
                    )
            # The color scheme of the last session, else the default one.
            saved = (gui.state.get(view.name, None) or {}).get('color_scheme', None)
            for name in (saved, default_color_scheme):
                if name in view.color_schemes.keys():
                    view.color_schemes.set(name)
                    break
            refresh()

        @connect(sender=supervisor.cluster_view)
        def on_ready(sender):
            """Populate the view at startup, as soon as the cluster view has been loaded."""
            refresh()

        @connect(sender=view)
        def on_highlight_clusters(sender, cluster_ids=()):
            self._highlight_cluster_rows(cluster_ids)

        @connect(event='close_view', sender=view)
        def on_close_view(view_, gui):
            """Unconnect all events when closing the view."""
            self._highlight_cluster_rows(())
            unconnect(on_table_filter)
            unconnect(on_cluster)
            unconnect(on_view_attached)
            unconnect(on_ready)
            unconnect(on_highlight_clusters)
            unconnect(on_close_view)

        return view

    def _concatenated_waveform_functions(self):
        functions = []
        for cls in type(self).__mro__:
            functions.extend(cls.__dict__.get('_waveform_functions', ()))
        return functions

    def create_unit_map_view(self):
        """Create a view of all clusters at their estimated positions on the probe."""
        view = UnitMapView(
            cluster_ids=self.supervisor.clustering.cluster_ids,
            cluster_info=self.supervisor.get_cluster_info,
            cluster_position=self.get_cluster_position,
            channel_positions=self.model.channel_positions,
            field_labels=SCATTER_FIELD_LABELS,
        )
        return self._attach_overview_view(view)

    def create_cell_type_scatter_view(self):
        """Create a scatter plot of trough-to-peak duration against firing rate."""
        view = CellTypeScatterView(
            cluster_ids=self.supervisor.clustering.cluster_ids,
            cluster_info=self.supervisor.get_cluster_info,
            extra_metrics=self._get_scatter_extra_metrics(),
            field_labels=SCATTER_FIELD_LABELS,
        )
        return self._attach_overview_view(view)

    # Actions
    # -------------------------------------------------------------------------

    def _show_overview_view(self, gui, view_name):
        """Show the first view of a class, creating it if there is none."""
        views = gui.list_views(view_name)
        if not views:
            return gui.create_and_add_view(view_name)
        view = views[0]
        view.dock.show()
        view.dock.raise_()
        return view

    def create_misc_actions(self, gui):
        """Add the overviews to the Quality menu."""
        super().create_misc_actions(gui)
        self.quality_overview_actions = actions = Actions(
            gui,
            name='Quality overviews',
            menu='&Quality',
            insert_menu_before='&View',
        )
        actions.separator()

        @actions.add(
            name='Unit map (clusters on the probe)',
            alias='unit_map',
            icon='unit_map',
            tooltip='Show where every cluster is on the probe',
        )
        def show_unit_map():
            """Show every cluster at its estimated position on the probe, sized by amplitude
            and colored by group (opens the Unit Map View)."""
            self._show_overview_view(gui, 'UnitMapView')

        @actions.add(
            name='Cell-type scatter (trough-to-peak vs firing rate)',
            alias='cell_type_scatter',
            icon='cell_types',
            tooltip='Compare cell types by spike width and firing rate',
        )
        def show_cell_type_scatter():
            """Plot the trough-to-peak duration (ms) of every cluster against its firing rate
            (log scale), colored by group. No cluster is labelled."""
            view = self._show_overview_view(gui, 'CellTypeScatterView')
            if view is not None:
                view.reset_to_cell_type_preset()

        if self.model.features is not None:

            @actions.add(
                name='Separability of the selected clusters',
                alias='separability',
                icon='separability',
                tooltip='Show how well the selected clusters separate',
            )
            def show_separability():
                """Show whether the selected clusters are separable in feature space, or how
                well isolated the selected cluster is (opens the Separability View)."""
                self._show_overview_view(gui, 'SeparabilityView')
