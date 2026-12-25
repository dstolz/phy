"""Test the Unit Map View and the cell-type scatter in the Template GUI."""

import unittest

import numpy as np
from phylib.utils import connect, unconnect

from phy.apps.tests.test_base import MinimalControllerTests
from phy.cluster._unit_overview import channel_amplitudes
from phy.cluster.views import CellTypeScatterView, ClusterScatterView, UnitMapView
from phy.cluster.views.tests import _point_to_window
from phy.plot.tests import mouse_click, mouse_move

from .test_gui import _make_dataset, _template_controller


class UnitOverviewTests(MinimalControllerTests, unittest.TestCase):
    @classmethod
    def get_controller(cls, tempdir):
        dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
        return _template_controller(tempdir, dataset.parent)

    def _add(self, name):
        view = self.gui.create_and_add_view(name)
        view.show_waveform_on_hover = False
        self.qtbot.wait(10)
        return view

    def _close(self, view):
        view.close()
        self.qtbot.wait(10)

    def test_00_overviews_are_offered_but_cost_nothing_at_startup(self):
        controller = self.controller
        assert 'UnitMapView' in controller.view_creator
        assert 'CellTypeScatterView' in controller.view_creator
        assert not self.gui.list_views(UnitMapView)
        assert not self.gui.list_views(CellTypeScatterView)
        # No column in the cluster view, and nothing computed yet.
        assert 'trough_to_peak_ms' not in self.supervisor.cluster_metrics
        assert 'half_width_ms' not in self.supervisor.cluster_metrics
        assert not controller.__dict__.get('_unit_overview_caches')
        # Both are in View > Add view and in the Quality menu.
        add = [a.text() for a in self.gui.get_submenu('&View', 'Add view').actions()]
        assert 'Add UnitMapView' in add and 'Add CellTypeScatterView' in add
        quality = [a.text() for a in self.gui.get_menu('&Quality').actions()]
        assert 'Unit map (clusters on the probe)' in quality
        assert 'Cell-type scatter (trough-to-peak vs firing rate)' in quality
        # The Separability View is there too, when there are features.
        has_features = self.model.features is not None
        assert ('Separability of the selected clusters' in quality) == has_features

    def test_cluster_position_and_waveform_shape(self):
        controller = self.controller
        model = self.model
        for cluster_id in self.cluster_ids[:5]:
            waveform = controller._get_similarity_waveform(cluster_id)
            amplitudes = channel_amplitudes(waveform.data)
            positions = model.channel_positions[waveform.channel_ids]
            kept = amplitudes >= controller.unit_position_min_amplitude * amplitudes.max()
            expected = amplitudes[kept] @ positions[kept] / amplitudes[kept].sum()
            position = controller.get_cluster_position(cluster_id)
            np.testing.assert_allclose(position, expected)
            # Inside the channels of the template, near the peak channel.
            assert positions[:, 0].min() <= position[0] <= positions[:, 0].max()
            assert positions[:, 1].min() <= position[1] <= positions[:, 1].max()
            best = model.channel_positions[waveform.primary_channel]
            assert np.abs(position - best).max() <= np.ptp(positions, axis=0).max()

            shape = controller.get_waveform_shape(cluster_id)
            assert 0 < shape['trough_to_peak_ms'] <= 1.5
            assert 0 < shape['half_width_ms'] <= 1.5
            # Computed once.
            assert controller.get_waveform_shape(cluster_id) is shape
            assert controller.get_cluster_position(cluster_id) is position

    def test_unit_map_view(self):
        view = self._add('UnitMapView')
        s = self.supervisor
        try:
            assert isinstance(view, UnitMapView)
            assert list(view.all_cluster_ids) == sorted(self.cluster_ids)
            assert view.n_hidden_clusters == 0
            assert view.color_scheme == 'cluster_group'
            assert {'cluster_group', 'firing_rate', 'depth', 'amp', 'n_spikes'} <= set(
                view.color_schemes.keys()
            )
            assert view.actions.get('Change color scheme to firing_rate') is not None
            cluster_id = int(self.cluster_ids[3])
            i = list(view.all_cluster_ids).index(cluster_id)
            np.testing.assert_allclose(
                view.unit_positions[i], self.controller.get_cluster_position(cluster_id)
            )
            assert f'{len(self.cluster_ids)} units on {self.model.n_channels} sites' in view.status

            # Clicking a marker selects its cluster in the GUI. Coinciding markers are spread,
            # so every marker can be reached.
            view.set_layout('stretch')
            pos = _point_to_window(view, view.marker_positions[i])
            mouse_move(self.qtbot, view.canvas, pos)
            hovered = view.hovered_cluster_id
            assert hovered is not None
            assert self.cluster_view._highlighted_ids == {hovered}
            assert self.similarity_view._highlighted_ids == {hovered}
            assert f'cluster {hovered}: ' in view.status
            mouse_click(self.qtbot, view.canvas, pos=pos, button='Left', modifiers=())
            s.block()
            assert len(self.selected) == 1
            clicked = self.selected[0]
            np.testing.assert_allclose(
                view.marker_positions[list(view.all_cluster_ids).index(clicked)],
                view.marker_positions[list(view.all_cluster_ids).index(hovered)],
                atol=np.ptp(view.marker_positions, axis=0).max() * 0.1,
            )
            assert view.cluster_ids == [clicked]
            assert view.ring_visual.n_vertices == 1 and not view.ring_visual._hidden

            # A group change recolors the marker. Undo brings the color back.
            j = list(view.all_cluster_ids).index(clicked)
            before = view.marker_colors[j].copy()
            self.move('best_to_good')
            assert s.cluster_meta.get('group', clicked) == 'good'
            good = view.marker_colors[list(view.all_cluster_ids).index(clicked)].copy()
            assert not np.allclose(good, before)
            # The colors of the groups are those of the rows of the cluster view.
            table_color = self.cluster_view._group_colors['good']
            np.testing.assert_allclose(good[:3], table_color.getRgbF()[:3], atol=1e-6)
            self.undo()
            np.testing.assert_allclose(
                view.marker_colors[list(view.all_cluster_ids).index(clicked)], before
            )

            # The view follows the filter of the cluster view, and its removal.
            kept = sorted(int(c) for c in self.cluster_ids if c < 10)
            s.filter('id < 10')
            s.block()
            assert list(view.all_cluster_ids) == kept
            assert f'{len(kept)} units' in view.status
            s.filter('')
            s.block()
            assert list(view.all_cluster_ids) == sorted(self.cluster_ids)

            # A merge replaces two markers by one, and undo restores them.
            a, b = (int(c) for c in self.cluster_ids[:2])
            n = len(self.cluster_ids)
            s.select([a, b])
            s.block()
            self.merge()
            merged = int(max(self.cluster_ids))
            shown = list(view.all_cluster_ids)
            assert merged in shown and a not in shown and b not in shown
            assert len(shown) == n - 1
            k = shown.index(merged)
            assert view.marker_valid[k]
            np.testing.assert_allclose(
                view.unit_positions[k], self.controller.get_cluster_position(merged)
            )
            self.undo()
            shown = list(view.all_cluster_ids)
            assert a in shown and b in shown and merged not in shown
        finally:
            self._close(view)
        assert not self.cluster_view._highlighted_ids
        self._assert_closed(view)

    def _assert_closed(self, view):
        """A closed view no longer follows the GUI."""
        calls = []
        view.set_cluster_ids = lambda *args, **kwargs: calls.append(args)
        view.plot = lambda *args, **kwargs: calls.append(args)
        s = self.supervisor
        s.filter('id < 5')
        s.block()
        s.filter('')
        s.block()
        a, b = (int(c) for c in self.cluster_ids[:2])
        s.select([a, b])
        s.block()
        self.merge()
        self.undo()
        assert not calls

    def test_unit_map_view_leaves_the_data_alone(self):
        s = self.supervisor
        spike_clusters = s.clustering.spike_clusters.copy()
        groups = {c: s.cluster_meta.get('group', c) for c in self.cluster_ids}
        view = self._add('UnitMapView')
        try:
            for layout in ('true', 'stretch', 'compact'):
                view.set_layout(layout)
            view.toggle_spread_coincident_units(False)
            view.toggle_spread_coincident_units(True)
            self.lasso(view)
            s.block()
        finally:
            self._close(view)
        np.testing.assert_array_equal(s.clustering.spike_clusters, spike_clusters)
        assert groups == {c: s.cluster_meta.get('group', c) for c in self.cluster_ids}

    def test_cell_type_scatter_action(self):
        gui = self.gui
        controller = self.controller
        action = controller.quality_overview_actions.get(
            'Cell-type scatter (trough-to-peak vs firing rate)'
        )
        assert 'No cluster is labelled' in action.statusTip() or action.toolTip()
        labels = {name: dict(self.supervisor.get_labels(name)) for name in self.supervisor.fields}
        groups = {c: self.supervisor.cluster_meta.get('group', c) for c in self.cluster_ids}
        action.trigger()
        self.qtbot.wait(10)
        views = gui.list_views(CellTypeScatterView)
        assert len(views) == 1
        view = views[0]
        try:
            assert (view.x_axis, view.y_axis) == ('trough_to_peak_ms', 'fr')
            assert view.y_axis_log_scale
            assert view.color_scheme == 'cluster_group'
            assert view.axis_label('x_axis') == 'trough-to-peak (ms)'
            assert view.axis_label('y_axis') == 'log10 firing rate (spk/s)'
            ids = list(view.all_cluster_ids)
            assert ids == sorted(self.cluster_ids)
            for i in (0, 7, len(ids) - 1):
                shape = controller.get_waveform_shape(ids[i])
                rate = controller.get_mean_firing_rate(ids[i])
                np.testing.assert_allclose(
                    view.marker_positions[i], [shape['trough_to_peak_ms'], np.log10(rate)]
                )
            assert view.n_hidden_clusters == 0

            # The action shows the same view again, with the preset.
            view.set_x_axis('half_width_ms')
            assert view.x_axis == 'half_width_ms'
            action.trigger()
            self.qtbot.wait(10)
            assert gui.list_views(CellTypeScatterView) == [view]
            assert view.x_axis == 'trough_to_peak_ms'

            self.supervisor.filter('id < 10')
            self.supervisor.block()
            assert list(view.all_cluster_ids) == sorted(c for c in self.cluster_ids if c < 10)
            self.supervisor.filter('')
            self.supervisor.block()
        finally:
            self._close(view)
        # Nothing was labelled.
        assert groups == {
            c: self.supervisor.cluster_meta.get('group', c) for c in self.cluster_ids
        }
        assert labels == {
            name: dict(self.supervisor.get_labels(name)) for name in self.supervisor.fields
        }
        self._assert_closed(view)

    def test_unit_map_action(self):
        action = self.controller.quality_overview_actions.get('Unit map (clusters on the probe)')
        action.trigger()
        self.qtbot.wait(10)
        views = self.gui.list_views(UnitMapView)
        assert len(views) == 1
        action.trigger()
        self.qtbot.wait(10)
        assert self.gui.list_views(UnitMapView) == views
        self._close(views[0])

    def test_cluster_scatter_view_has_the_waveform_shape_axes(self):
        view = self._add('ClusterScatterView')
        highlighted = []

        @connect(sender=view)
        def on_highlight_clusters(sender, cluster_ids=()):
            highlighted.append(list(cluster_ids))

        try:
            assert type(view) is ClusterScatterView
            assert 'trough_to_peak_ms' in view.fields and 'half_width_ms' in view.fields
            view.actions.get('Change x_axis to trough_to_peak_ms').trigger()
            view.actions.get('Change y_axis to half_width_ms').trigger()
            assert view.axis_label('x_axis') == 'trough-to-peak (ms)'
            assert view.axis_label('y_axis') == 'half-width (ms)'
            i = 4
            shape = self.controller.get_waveform_shape(view.all_cluster_ids[i])
            np.testing.assert_allclose(
                view.marker_positions[i], [shape['trough_to_peak_ms'], shape['half_width_ms']]
            )
            view._set_hovered_cluster(int(view.all_cluster_ids[i]))
            assert self.cluster_view._highlighted_ids == {int(view.all_cluster_ids[i])}
        finally:
            unconnect(on_highlight_clusters)
            self._close(view)
        assert not self.cluster_view._highlighted_ids
