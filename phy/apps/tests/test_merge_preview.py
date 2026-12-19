"""Test the merge preview in a controller's GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch
from pytest import raises

from phy.cluster.clustering import Clustering
from phy.cluster.views import AmplitudeView, CorrelogramView, WaveformView

from .._classifier import UnitClassifierSession
from .test_base import MyControllerFull, _mock_controller


class MyController(MyControllerFull):
    """Best channels from the templates of a cluster's spikes, as in the Template GUI: they
    exist only for a cluster that has spikes."""

    def get_best_channels(self, cluster_id):
        # Called only when the result is not cached.
        self.best_channels_computed.append(cluster_id)
        template = self.model.get_template(self.get_template_for_cluster(cluster_id))
        return template.channel_ids

    @property
    def best_channels_computed(self):
        if '_best_channels_computed' not in self.__dict__:
            self._best_channels_computed = []
        return self._best_channels_computed


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _memcached_cluster_ids(controller):
    """The cluster ids that are a first argument in the controller's memory cache."""
    return {
        key[0]
        for cache in controller.context._memcache.values()
        for key in cache
        if key and isinstance(key[0], int)
    }


def test_merge_preview_in_every_view(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyController)
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        for name in controller.view_creator:
            if name != 'IPythonView':
                gui.create_and_add_view(name)
        # Its controller replots this view on its previous clusters at every selection.
        gui.get_view(AmplitudeView).amplitudes_type = 'feature'
        supervisor.select([1, 2])
        supervisor.block()
        n_spikes = supervisor.n_spikes(1) + supervisor.n_spikes(2)
        to = supervisor.clustering.new_cluster_id()
        waveform_view = gui.get_view(WaveformView)
        correlogram_view = gui.get_view(CorrelogramView)
        assert waveform_view.cluster_ids == [1, 2]

        controller.best_channels_computed.clear()
        supervisor.merge_preview.toggle()
        # The views that go through every cluster, like the Amplitude View, use the cached
        # best channels of the other clusters: only the merged cluster's are computed.
        assert set(controller.best_channels_computed) == {to}
        assert waveform_view.cluster_ids == [to]
        assert correlogram_view.cluster_ids == [to]
        assert controller.get_mean_firing_rate(to) == n_spikes / controller.model.duration
        # Nothing computed for the merged cluster is cached under its id.
        assert to not in _memcached_cluster_ids(controller)

        supervisor.merge_preview.toggle()
        # The views, which showed the merged cluster, did not ask for it once it was gone.
        with raises(KeyError):
            controller.get_best_channels(to)
        assert waveform_view.cluster_ids == [1, 2]
        assert correlogram_view.cluster_ids == [1, 2]
        assert to not in _memcached_cluster_ids(controller)
        assert not supervisor._is_dirty

        # A real action may now give the id to other spikes.
        supervisor.split(supervisor.clustering.spikes_per_cluster[3][:10])
        supervisor.block()
        assert to in supervisor.clustering.cluster_ids
        assert controller.get_mean_firing_rate(to) == (
            supervisor.n_spikes(to) / controller.model.duration
        )
        assert supervisor.n_spikes(to) != n_spikes
    finally:
        gui.close()
        controller.close()


def test_unit_classifier_waits_for_merge_preview():
    # The clusters of a merge preview have no spikes until the key is released: a suggestion
    # computed then would be kept.
    session = object.__new__(UnitClassifierSession)
    clustering = Clustering(np.array([0, 0, 1, 2]))
    session.supervisor = Bunch(_is_busy=False, task_logger=None, clustering=clustering)
    assert not session._is_gui_busy()
    clustering.preview_merge([0, 1])
    assert session._is_gui_busy()
    clustering.end_merge_preview()
    assert not session._is_gui_busy()
