"""Test the estimated positions of the clusters in the Probe View of the Template GUI."""

import unittest

import numpy as np

from phy.apps.tests.test_base import MinimalControllerTests
from phy.cluster.views import ProbeView

from .test_gui import _make_dataset, _template_controller


class ProbePositionTests(MinimalControllerTests, unittest.TestCase):
    @classmethod
    def get_controller(cls, tempdir):
        dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
        return _template_controller(tempdir, dataset.parent)

    @property
    def probe_view(self):
        return self.gui.list_views(ProbeView)[0]

    def _select(self, *cluster_ids):
        self.supervisor.select(list(cluster_ids))
        self.supervisor.block()

    def test_probe_view_shows_unit_positions(self):
        view = self.probe_view
        a, b = (int(c) for c in self.cluster_ids[:2])
        self._select(a, b)
        n = view.cluster_visual.n_vertices
        assert n > 2
        view.actions.get('toggle_show_unit_positions').trigger()
        try:
            assert view.cluster_visual.n_vertices == 2
            assert 'estimated cluster positions' in view.status
            pos, _, _, unplaced = view._get_unit_markers([a])
            assert not unplaced
            np.testing.assert_allclose(
                pos[0], view._to_display(self.controller.get_cluster_position(a))
            )
        finally:
            view.actions.get('toggle_show_unit_positions').trigger()
        assert view.cluster_visual.n_vertices == n

    def test_merge_preview_position_is_not_kept(self):
        """The id of the merged cluster of a preview may go to other spikes afterwards."""
        controller, supervisor = self.controller, self.supervisor
        clustering = supervisor.clustering
        view = self.probe_view
        # Two clusters far from each other, whose positions are not known yet.
        ids = [int(c) for c in self.cluster_ids[2:]]
        depths = [controller.get_probe_depth(c) for c in ids]
        a, b = ids[int(np.argmin(depths))], ids[int(np.argmax(depths))]
        controller.__dict__.pop('_unit_overview_caches', None)
        view.actions.get('toggle_show_unit_positions').trigger()
        try:
            self._select(a, b)
            to = clustering.new_cluster_id()
            supervisor.merge_preview.toggle()
            assert view.cluster_ids == [to]
            assert view.cluster_visual.n_vertices == 1
            merged = np.array(controller.get_cluster_position(to))
            assert np.all(np.isfinite(merged))
            # The hidden clusters have no spikes in the meantime.
            controller.__dict__.pop('_unit_overview_caches', None)
            assert np.all(np.isnan(controller.get_cluster_position(a)))
            assert np.all(np.isnan(list(controller.get_waveform_shape(a).values())))
            supervisor.merge_preview.toggle()
            assert view.cluster_ids == [a, b]

            before = np.array(controller.get_cluster_position(a))
            assert np.all(np.isfinite(before))
            assert np.all(np.isfinite(list(controller.get_waveform_shape(a).values())))
            assert not np.allclose(before, merged)

            # An actual cluster takes the id of the preview.
            spike_ids = clustering.spikes_per_cluster[a][:20]
            supervisor.split(spike_ids)
            supervisor.block()
            assert to in clustering.cluster_ids
            position = controller.get_cluster_position(to)
            assert not np.allclose(position, merged)
            assert controller.get_cluster_position(to) is position
            # A cluster that the split removed keeps its position for the undo.
            self.undo()
            np.testing.assert_allclose(controller.get_cluster_position(a), before)
        finally:
            if clustering.merge_preview is not None:
                supervisor.merge_preview.toggle()
            view.actions.get('toggle_show_unit_positions').trigger()

    def test_position_of_a_missing_cluster(self):
        controller = self.controller
        missing = int(max(self.cluster_ids)) + 1000
        assert np.all(np.isnan(controller.get_cluster_position(missing)))
        assert missing not in controller._unit_overview_caches.get('position', {})

    def test_split_preview_positions_are_not_kept(self):
        """The ids of the units of a split preview may go to other spikes afterwards."""
        controller, supervisor = self.controller, self.supervisor
        clustering = supervisor.clustering
        view = self.probe_view
        # The spikes of two clusters far from each other.
        ids = [int(c) for c in self.cluster_ids]
        depths = [controller.get_probe_depth(c) for c in ids]
        a, b = ids[int(np.argmin(depths))], ids[int(np.argmax(depths))]
        spikes = {c: clustering.spikes_per_cluster[c] for c in (a, b)}
        spike_ids = np.concatenate([spikes[a], spikes[b]])
        groups = np.repeat([0, 1], [len(spikes[a]), len(spikes[b])])
        expected = [np.array(controller.get_cluster_position(c)) for c in (a, b)]
        assert not np.allclose(*expected)
        view.actions.get('toggle_show_unit_positions').trigger()
        try:
            self._select(a, b)
            # The second preview, then the split, swap the two groups.
            for swap in (False, True):
                to = clustering.preview_units(spike_ids, 1 - groups if swap else groups)
                assert not set(to) & set(clustering.cluster_ids.tolist())
                view.on_select(cluster_ids=to)
                assert view.cluster_visual.n_vertices == 2
                assert 'unknown' not in view.status
                positions = [controller.get_cluster_position(c) for c in to]
                np.testing.assert_allclose(positions, expected[::-1] if swap else expected)
                assert not set(to) & set(controller._unit_overview_caches['position'])
            clustering.end_unit_preview()
            # The clusters that were previewed keep their positions.
            np.testing.assert_allclose(controller.get_cluster_position(a), expected[0])
            supervisor.split(spike_ids, 1 - groups)
            supervisor.block()
            assert set(to) <= set(clustering.cluster_ids.tolist())
            np.testing.assert_allclose(
                [controller.get_cluster_position(c) for c in to], expected[::-1]
            )
            self.undo()
        finally:
            clustering.end_unit_preview()
            view.actions.get('toggle_show_unit_positions').trigger()
