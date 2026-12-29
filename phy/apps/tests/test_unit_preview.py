"""Test the preview, in every view, of the units that the seeds of the Feature View propose."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from numpy.testing import assert_array_equal as ae
from phylib.utils import Bunch, emit

from phy.cluster.views import (
    AmplitudeView,
    ClusterScatterView,
    CorrelogramView,
    FeatureView,
    FiringRateView,
    ISIView,
    MissedSpikesView,
    ProbeView,
    SeparabilityView,
    SimilarityMatrixView,
    TemplateView,
    TraceView,
    WaveformView,
)
from phy.plot.tests import mouse_click, mouse_move

from .test_base import MyModel, _mock_controller
from .test_feature_seeds import _place_seeds, _two_units
from .test_merge_preview import MyController

_CLUSTER = 0
_N = MyModel.n_spikes
_VIEWS = (
    'FeatureView',
    'WaveformView',
    'AmplitudeView',
    'CorrelogramView',
    'ISIView',
    'FiringRateView',
    'ProbeView',
    'TraceView',
    'MissedSpikesView',
    'SeparabilityView',
    'SimilarityMatrixView',
    'ClusterScatterView',
    'TemplateView',
)

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


class Session:
    """A GUI with a cluster made of two units, and a seed on each."""

    def __init__(self, qtbot, tempdir, views=_VIEWS):
        self.qtbot = qtbot
        self.controller = _mock_controller(tempdir, MyController)
        self.supervisor = self.controller.supervisor
        self.clustering = self.supervisor.clustering
        self.preview = self.supervisor.unit_preview
        self.unit = _two_units(self.controller.model, p=0.2)
        self.gui = self.controller.create_gui(default_views=views, do_prompt_save=False)
        with qtbot.waitExposed(self.gui):
            self.gui.show()
        self.feature_view = self.view(FeatureView)

    def view(self, cls):
        return self.gui.list_views(cls)[0]

    def select(self, *cluster_ids):
        self.supervisor.select(list(cluster_ids))
        self.supervisor.block()
        self.qtbot.waitUntil(lambda: self.feature_view.cluster_ids == list(cluster_ids))

    def place_seeds(self):
        _place_seeds(self.qtbot, self.feature_view)
        assert self.feature_view.n_seeds == 2
        self.wait()
        return self.clustering.unit_preview.to

    def wait(self):
        """Wait until the views show the units of the current seeds, or the selected clusters."""
        p = self.preview
        self.qtbot.waitUntil(lambda: not p._timer.isActive() and not p._task.is_busy)

    def previewed(self):
        """The types of the views that show the units."""
        views = [v for v in self.gui.views if getattr(v, 'unit_preview', None) is not None]
        assert views == self.preview._views or set(views) == set(self.preview._views)
        assert (self.preview._indicator is not None) == self.preview.is_active == bool(views)
        return {type(v) for v in views}

    def close(self):
        self.gui.close()
        self.controller.close()


@pytest.fixture
def session(qtbot, tempdir):
    s = Session(qtbot, tempdir)
    s.select(_CLUSTER)
    yield s
    s.close()


@pytest.fixture
def small_session(qtbot, tempdir):
    s = Session(qtbot, tempdir, ('FeatureView', 'WaveformView', 'AmplitudeView'))
    s.select(_CLUSTER)
    yield s
    s.close()


def _shown_ids(view):
    return [int(c) for c in view.cluster_ids]


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------

_PREVIEWED = {
    WaveformView,
    AmplitudeView,
    CorrelogramView,
    ISIView,
    FiringRateView,
    ProbeView,
    TraceView,
    MissedSpikesView,
    SeparabilityView,
    SimilarityMatrixView,
}


def test_units_in_every_view(session):
    """The views show the clusters that the split makes, and nothing else changes."""
    s = session
    supervisor, clustering, controller = s.supervisor, s.clustering, s.controller
    before = clustering.spike_clusters.copy()
    cluster_ids = list(clustering.cluster_ids)
    trace_view = s.view(TraceView)
    to = s.place_seeds()
    assert to == [MyModel.n_clusters, MyModel.n_clusters + 1]

    assert s.previewed() == _PREVIEWED
    for cls in _PREVIEWED:
        assert _shown_ids(s.view(cls)) == to
        assert [s.view(cls).cluster_color_index(c, None) for c in to] == [0, 1]
    # These views show the clusters that are divided, or all the clusters.
    for cls in (FeatureView, ClusterScatterView, TemplateView):
        assert _shown_ids(s.view(cls)) == [_CLUSTER]
    for cls in (AmplitudeView, ProbeView):
        assert s.view(cls).dock.status.startswith('split preview: 32 + 33; ')
    text = s.preview._indicator.text()
    n = [np.count_nonzero((before == _CLUSTER) & (s.unit == k)) for k in (0, 1)]
    assert text.startswith('SPLIT PREVIEW: cluster 0 as') and f'32: {n[0]}' in text

    # Nothing has changed.
    ae(clustering.spike_clusters, before)
    assert list(clustering.cluster_ids) == cluster_ids
    assert supervisor.selected == [_CLUSTER] and not supervisor.is_dirty()
    assert sorted(supervisor.shown_cluster_ids) == cluster_ids

    def data():
        """What the views show."""
        waveforms = [controller._get_waveforms(c).spike_ids for c in to]
        amplitudes = controller._amplitude_getter([*to, None], name='template')
        spikes = trace_view.traces(trace_view.interval).waveforms
        return Bunch(
            waveforms=waveforms,
            amplitudes=[b.spike_ids for b in amplitudes],
            isi=[controller._get_isi(c).data for c in to],
            rate=[controller._get_firing_rate(c).data for c in to],
            correlograms=[controller._get_correlograms(to, 0.001, 0.05)],
            trace=[
                np.array([(w.spike_id, w.spike_cluster, w.select_index is not None)])
                for w in spikes
            ],
            channels=[np.array(controller.get_best_channels(c)) for c in to],
        )

    np.random.seed(0)
    shown = data()
    for k, spike_ids in enumerate(shown.waveforms):
        assert len(spike_ids) and (s.unit[spike_ids] == k).all()
        assert (before[spike_ids] == _CLUSTER).all()
    # The spikes of the units are not also in the background.
    assert not np.isin(shown.amplitudes[2], np.concatenate(shown.amplitudes[:2])).any()
    assert not (before[shown.amplitudes[2]] == _CLUSTER).any()
    assert shown.correlograms[0].sum() > 0
    assert {c for row in shown.trace for _, c, selected in row if selected} <= set(to)

    # The split makes these units, and the views keep showing them.
    units = [clustering.spikes_per_cluster[c].copy() for c in to]
    supervisor.actions.split()
    supervisor.block()
    s.wait()
    assert supervisor.selected == to and not s.feature_view.n_seeds
    assert s.previewed() == set()
    for c, spike_ids in zip(to, units):
        ae(clustering.spikes_per_cluster[c], spike_ids)
    for v in s.gui.views:
        if isinstance(v, (*_PREVIEWED, FeatureView)):
            assert _shown_ids(v) == to and [v.cluster_color_index(c, None) for c in to] == [0, 1]
    np.random.seed(0)
    after = data()
    for name in shown:
        assert len(shown[name]) == len(after[name]), name
        for a, b in zip(shown[name], after[name]):
            ae(a, b, err_msg=name)

    supervisor.actions.undo()
    supervisor.block()
    s.wait()
    ae(clustering.spike_clusters, before)
    assert supervisor.selected == [_CLUSTER] and s.previewed() == set()


def test_units_follow_the_seeds(session):
    """The ids of the units stay the same, not their spikes: nothing must be kept for them."""
    s = session
    controller, supervisor = s.controller, s.supervisor
    # The merge evidence has its own caches.
    controller.similarity = 'merge_evidence'
    to = s.place_seeds()

    def results():
        return (
            controller.get_template_counts(to[0]).sum(),
            controller._get_merge_evidence(*to),
            controller._get_merge_evidence_spike_times(to[0]).shape,
            controller._get_waveforms(to[1]).spike_ids,
        )

    first = results()
    assert first[0] == len(s.clustering.spikes_per_cluster[to[0]]) == first[2][0]
    # Seeds inside the first unit only: the groups are other ones.
    s.feature_view.toggle_refine_seeds(False)
    s.feature_view.remove_seed((0, 1), np.array([4, 4]) / s.feature_view._lim)
    s.wait()
    assert s.previewed() == set() and _shown_ids(s.view(WaveformView)) == [_CLUSTER]
    points = np.concatenate([p.pos for p in s.feature_view._seed_subplot_points((0, 1))])
    s.feature_view.add_seed((0, 1), points[np.argmin(points.sum(axis=1))])
    s.wait()
    assert s.clustering.unit_preview.to == to and s.previewed() == _PREVIEWED
    second = results()
    assert second[0] == len(s.clustering.spikes_per_cluster[to[0]]) == second[2][0] != first[0]
    assert not np.array_equal(first[3], second[3])
    supervisor.actions.split()
    supervisor.block()
    third = results()
    assert third[0] == second[0] and third[1] == second[1]
    ae(third[3], second[3])
    # Only clusters are in the caches.
    supervisor.actions.undo()
    supervisor.block()


def test_seeds_removed(session):
    s = session
    s.place_seeds()
    s.feature_view.clear_seeds()
    s.wait()
    assert s.previewed() == set() and not s.preview.is_active
    for cls in _PREVIEWED:
        assert _shown_ids(s.view(cls)) == [_CLUSTER]
        assert 'split preview' not in s.view(cls).dock.status
    assert s.supervisor.selection_color_indices == {_CLUSTER: 0}


def test_compare_with_the_cluster(small_session):
    """The action of the Feature View shows the cluster, then the units again."""
    s = small_session
    to = s.place_seeds()
    action = s.feature_view.actions.get('Preview the split in the other views')
    for shown in ([_CLUSTER], to):
        action.trigger()
        s.wait()
        assert _shown_ids(s.view(WaveformView)) == _shown_ids(s.view(AmplitudeView)) == shown
        assert s.feature_view.n_seeds == 2 and bool(s.previewed()) == (shown == to)
    # The mouse over the row of the cluster shows it too.
    emit('preview_clusters', s.supervisor.cluster_view, cluster_ids=[_CLUSTER])
    assert _shown_ids(s.view(WaveformView)) in ([_CLUSTER], to)


def test_selection_ends_the_preview(small_session):
    s = small_session
    s.place_seeds()
    s.select(3)
    s.wait()
    assert s.previewed() == set() and not s.feature_view.n_seeds
    assert _shown_ids(s.view(WaveformView)) == _shown_ids(s.view(AmplitudeView)) == [3]

    # The same cluster selected again: the seeds stay, and the views show the units again.
    s.select(_CLUSTER)
    to = s.place_seeds()
    emit('select', s.supervisor, [_CLUSTER])
    s.wait()
    assert s.feature_view.n_seeds == 2 and s.previewed() == {WaveformView, AmplitudeView}
    assert _shown_ids(s.view(WaveformView)) == _shown_ids(s.view(AmplitudeView)) == to


def test_other_clusters_change_during_the_preview(small_session):
    """The units take the next ids."""
    s = small_session
    to = s.place_seeds()
    s.clustering.merge([4, 5])
    assert s.clustering.unit_preview is None
    s.wait()
    assert s.supervisor.selected == [_CLUSTER]
    assert _shown_ids(s.view(WaveformView)) == [c + 1 for c in to]
    assert s.previewed() == {WaveformView, AmplitudeView}


def test_label_during_the_preview(small_session):
    s = small_session
    s.place_seeds()
    s.supervisor.actions.move('good', 'all')
    s.supervisor.block()
    s.wait()
    assert s.supervisor.cluster_meta.get('group', _CLUSTER) == 'good'
    assert _CLUSTER not in s.supervisor.selected and s.previewed() == set()


def test_merge_preview_replaces_the_units(small_session):
    s = small_session
    s.select(_CLUSTER, 1)
    to = s.place_seeds()
    assert s.clustering.unit_preview.cluster_ids == [_CLUSTER, 1]
    assert _shown_ids(s.view(WaveformView)) == to
    s.supervisor.merge_preview.toggle()
    s.wait()
    assert s.previewed() == set() and s.supervisor.merge_preview.is_active
    assert _shown_ids(s.view(WaveformView)) == [MyModel.n_clusters]
    s.supervisor.merge_preview.toggle()
    s.wait()
    assert _shown_ids(s.view(WaveformView)) == [_CLUSTER, 1]


def test_spikes_without_features(small_session):
    """They make one more unit, in the next color."""
    s = small_session
    model = s.controller.model
    get_features = model.get_features
    without = np.arange(0, _N, 3)

    def features(spike_ids, channel_ids):
        data = get_features(spike_ids, channel_ids)
        data[np.isin(spike_ids, without)] = 0
        return data

    model.get_features = features
    s.select(2)
    s.place_seeds()
    units = s.clustering.unit_preview
    assert len(units.to) == 3 and units.groups == [0, 1, -1]
    spikes = s.clustering.spikes_per_cluster
    ae(spikes[units.to[2]], np.intersect1d(spikes[2], without))
    assert [s.view(WaveformView).cluster_color_index(c, None) for c in units.to] == [0, 1, 2]
    assert 'cluster of their own' in s.gui.status_message
    colors = {c: s.supervisor.selection_color_indices[c] for c in units.to}
    s.supervisor.actions.split()
    s.supervisor.block()
    # The new clusters are in the order of the table, in the same colors.
    assert sorted(s.supervisor.selected) == units.to
    assert s.supervisor.selection_color_indices == colors


def test_other_split_selections_during_the_preview(small_session):
    """They are for one cluster: the views show it again, with the new selection."""
    s = small_session
    waveform_view, amplitude_view = s.view(WaveformView), s.view(AmplitudeView)
    s.place_seeds()
    # A threshold.
    w, h = amplitude_view.canvas.get_size()
    event = Bunch(button='Right', modifiers=('Alt',), pos=(w / 3, h / 2))
    amplitude_view.on_mouse_press(event)
    s.wait()
    assert amplitude_view.split_threshold is not None
    assert _shown_ids(amplitude_view) == _shown_ids(waveform_view) == [_CLUSTER]
    assert not s.feature_view.n_seeds and s.previewed() == set()
    # A lasso.
    s.place_seeds()
    assert amplitude_view.split_threshold is None
    for x, y in ((0.2, 0.2), (0.2, 0.8), (0.6, 0.8), (0.6, 0.2)):
        mouse_click(s.qtbot, amplitude_view.canvas, (x * w, y * h), modifiers=('Control',))
    s.wait()
    assert amplitude_view.canvas.lasso.count == 4 and not s.feature_view.n_seeds
    assert _shown_ids(amplitude_view) == _shown_ids(waveform_view) == [_CLUSTER]
    spike_ids = amplitude_view.on_request_split()
    assert len(spike_ids) > 0 and (s.clustering.spike_clusters[spike_ids] == _CLUSTER).all()


def test_outlier_preview_and_seeds(small_session):
    """Both color the spikes of the selected clusters: one replaces the other."""
    s = small_session
    outliers = s.supervisor.outlier_preview
    s.place_seeds()
    assert outliers.enter()
    s.wait()
    assert not s.feature_view.n_seeds and s.previewed() == set()
    assert _shown_ids(s.view(WaveformView)) == _shown_ids(s.view(AmplitudeView)) == [_CLUSTER]
    to = s.place_seeds()
    assert not outliers.is_active and _shown_ids(s.view(WaveformView)) == to


def test_units_are_not_selected(session):
    """The user cannot act on a unit before the split."""
    s = session
    to = s.place_seeds()
    emit('request_select', s.view(SimilarityMatrixView), list(to))
    emit('select_more', s.view(ClusterScatterView), [to[0]])
    emit(
        'request_correlogram_transfer',
        s.view(CorrelogramView),
        row_cluster_id=to[0],
        column_cluster_id=to[1],
    )
    s.supervisor.block()
    assert s.supervisor.selected == [_CLUSTER] and s.previewed() == _PREVIEWED
    # A click on a spike of a unit in the traces selects its cluster.
    s.select(_CLUSTER, 1)
    s.place_seeds()
    spike_id = int(s.clustering.spikes_per_cluster[_CLUSTER][0])
    emit('select_spike', s.view(TraceView), spike_id=spike_id, cluster_id=to[0])
    s.supervisor.block()
    assert s.supervisor.selected == [_CLUSTER]


def test_hovered_spike_of_a_unit(session):
    s = session
    # Not over the templates.
    s.view(WaveformView).waveforms_type = 'waveforms'
    to = s.place_seeds()
    spike_id = int(s.clustering.spikes_per_cluster[to[1]][3])
    emit('spike_hovered', s.view(AmplitudeView), spike_id=spike_id)
    assert s.view(WaveformView)._linked_hover.cluster_id == to[1]
    assert s.controller._get_hover_spike_waveform(spike_id).cluster_id == to[1]
    emit('spike_hovered', s.view(AmplitudeView), spike_id=None)


def test_spike_hovered_in_the_trace_view(session):
    """The Trace View names the unit of the spike like the other views, but a click selects its
    cluster, as the unit does not exist yet."""
    s = session
    trace, waveform_view = s.view(TraceView), s.view(WaveformView)
    trace.hover_delay = 0
    waveform_view.waveforms_type = 'waveforms'
    w, h = trace.canvas.get_size()

    def find_spike():
        for x in range(5, w - 5, 3):
            for y in range(5, h - 5, 3):
                found = trace._spike_at((x, y))
                if found is not None and s.clustering.spike_clusters[found.spike_id] == _CLUSTER:
                    return (x, y), found.spike_id
        raise AssertionError('No spike of the cluster in the Trace View.')

    pos, spike_id = find_spike()
    to = s.place_seeds()
    unit = int(s.clustering.displayed_spike_clusters([spike_id])[0])
    assert unit in to
    mouse_move(s.qtbot, trace.canvas, pos)
    s.qtbot.waitUntil(lambda: trace._hovered_spike_id == spike_id)
    assert f'Spike {spike_id:,} (cluster {unit}).' in trace.status
    assert waveform_view._linked_hover.cluster_id == unit
    assert trace._spike_at(pos).cluster_id == _CLUSTER

    # The clicked spike stays highlighted: its name follows the preview.
    mouse_click(s.qtbot, trace.canvas, pos)
    s.supervisor.block()
    s.wait()
    assert s.supervisor.selected == [_CLUSTER] and trace.clicked_spike_id == spike_id
    assert s.previewed() == _PREVIEWED and f'(cluster {unit})' in trace.status
    action = s.feature_view.actions.get('Preview the split in the other views')
    action.trigger()
    s.wait()
    assert f'Spike {spike_id:,} (cluster {_CLUSTER}).' in trace.status
    action.trigger()
    s.wait()
    assert f'(cluster {unit})' in trace.dock.status
    s.supervisor.actions.split()
    s.supervisor.block()
    assert s.clustering.spike_clusters[spike_id] == unit and f'(cluster {unit})' in trace.status


def test_views_during_the_preview(small_session):
    s = small_session
    to = s.place_seeds()
    # A view added during the preview.
    view = s.gui.create_and_add_view('ISIView')
    s.qtbot.waitUntil(lambda: _shown_ids(view) == to)
    s.wait()
    assert s.previewed() == {WaveformView, AmplitudeView, ISIView}
    # A closed view, and one without automatic updates.
    view.close()
    s.view(AmplitudeView).toggle_auto_update(False)
    s.feature_view.toggle_refine_seeds(False)
    s.feature_view.remove_seed((0, 1), np.array([4, 4]) / s.feature_view._lim)
    s.wait()
    assert _shown_ids(s.view(WaveformView)) == [_CLUSTER] and s.previewed() == set()
    # Without the view of the seeds.
    s.feature_view.clear_seeds()
    s.place_seeds()
    assert s.previewed() == {WaveformView}
    s.feature_view.close()
    s.wait()
    assert _shown_ids(s.view(WaveformView)) == [_CLUSTER] and s.previewed() == set()


def test_view_that_fails(small_session, monkeypatch):
    """The other views show the units."""
    s = small_session

    def fail(*args, **kwargs):
        raise RuntimeError('No data.')

    monkeypatch.setattr(s.view(WaveformView), 'plot', fail)
    to = s.place_seeds()
    assert _shown_ids(s.view(AmplitudeView)) == to
    monkeypatch.undo()
    s.feature_view.clear_seeds()
    s.wait()
    assert _shown_ids(s.view(WaveformView)) == [_CLUSTER]


def test_save_and_close_during_the_preview(qtbot, tempdir):
    s = Session(qtbot, tempdir, ('FeatureView', 'WaveformView'))
    try:
        s.select(_CLUSTER)
        to = s.place_seeds()
        saved = []
        s.controller.model.save_spike_clusters = lambda sc: saved.append(np.array(sc))
        s.supervisor.save()
        ae(saved[0], MyModel.spike_clusters)
        spikes = s.controller.context.load('spikes_per_cluster')
        assert set(spikes) == set(s.clustering.cluster_ids) and not set(to) & set(spikes)
        assert s.preview.is_active
    finally:
        s.gui.close()
        assert not s.preview.is_active and s.preview._indicator is None
        assert not s.preview._timer.isActive()
        s.controller.close()


def test_groups_found_on_another_thread(small_session):
    """The groups of old seeds are dropped, and nothing is shown once the seeds are gone."""
    s = small_session
    s.preview.enable_threading = True
    s.preview.delay = 1
    s.preview.batch_size = 100
    to = s.place_seeds()
    s.qtbot.waitUntil(lambda: s.preview.is_active)
    assert _shown_ids(s.view(WaveformView)) == to
    key = s.preview._key
    for _ in range(4):
        # Two changes in a row: the views show the last one.
        s.feature_view.toggle_refine_seeds(False)
        s.preview.update()
        s.feature_view.toggle_refine_seeds(True)
        s.preview.update()
        s.wait()
        assert s.preview._key == key and s.preview.is_active
    s.feature_view.toggle_refine_seeds(False)
    s.preview.update()
    s.feature_view.clear_seeds()
    s.qtbot.wait(50)
    assert not s.preview.is_active and _shown_ids(s.view(WaveformView)) == [_CLUSTER]
