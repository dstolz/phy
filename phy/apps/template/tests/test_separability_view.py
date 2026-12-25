"""Test the Separability View in the Template GUI."""

import unittest

import numpy as np

from phy.apps.tests.test_base import MinimalControllerTests
from phy.cluster.views import SeparabilityView

from .test_gui import _make_dataset, _template_controller


class SeparabilityViewTests(MinimalControllerTests, unittest.TestCase):
    @classmethod
    def get_controller(cls, tempdir):
        dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
        return _template_controller(tempdir, dataset.parent)

    def test_separability_view(self):
        controller, supervisor = self.controller, self.supervisor
        assert 'Add SeparabilityView' in self.gui.view_actions._actions_dict
        view = self.gui.create_and_add_view(SeparabilityView.__name__)
        assert isinstance(view, SeparabilityView)
        cluster_ids = [int(c) for c in self.cluster_ids[:3]]
        supervisor.select(cluster_ids)
        supervisor.block()
        self.qtbot.wait(100)

        # The view loads the features that the sorter saved for the sampled spikes, with NaN
        # on the channels where a spike has none.
        loaded = view._loaded
        selected = list(self.selected)
        assert [c.cluster_id for c in loaded.clusters] == selected
        model = controller.model
        for cluster in loaded.clusters:
            spike_ids = supervisor.clustering.spikes_per_cluster[cluster.cluster_id]
            np.testing.assert_array_equal(cluster.spike_ids, spike_ids)
            assert cluster.n_spikes == len(spike_ids)
            expected = controller._get_spike_features(cluster.spike_ids, loaded.channel_ids)
            assert expected.missing.any()
            np.testing.assert_array_equal(np.isnan(cluster.data).all(axis=2), expected.missing)
            np.testing.assert_allclose(
                cluster.data[~expected.missing], expected.data[~expected.missing]
            )
        assert model.features is not None

        # The clusters of the mock dataset have a few spikes each: no number is made up.
        assert len(view._panels) == len(selected) - 1
        for panel in view._panels:
            assert panel.kind == 'message'
            assert not panel.histograms
        assert view.status.endswith('sampled spikes; relative values (sorter PC features)')

        supervisor.select(cluster_ids[:1])
        supervisor.block()
        self.qtbot.wait(100)
        assert len(view._panels) == 1
        assert view._panels[0].kind in ('message', 'isolation')

        view.dock.close()
        self.qtbot.wait(100)
