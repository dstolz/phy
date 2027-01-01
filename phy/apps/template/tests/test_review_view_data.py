"""Test the data that the Template GUI gives to the views: for the clusters of a merge preview, for
merged clusters, and on the channels of a cluster."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from contextlib import contextmanager

import numpy as np
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as ae
from pytest import fixture, mark

from phy.cluster.views import (
    AmplitudeView,
    ClusterScatterView,
    CorrelogramView,
    FeatureView,
    ProbeView,
    TraceView,
    WaveformView,
)

from ..gui import TemplateFeatureView
from .test_gui import _make_dataset, _template_controller

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


@contextmanager
def _open_controller(tempdir, param='dense', prepare=None):
    dataset = _make_dataset(tempdir, param=param, has_spike_attributes=False)
    if prepare is not None:
        prepare(tempdir)
    controller = _template_controller(tempdir, dataset.parent)
    try:
        yield controller
    finally:
        controller.close()


@contextmanager
def _open_gui(qtbot, controller):
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        controller.supervisor.block()
        yield gui
    finally:
        gui.close()


@fixture
def controller(qtbot, tempdir):
    with _open_controller(tempdir) as controller:
        yield controller


@fixture
def gui(qtbot, controller):
    with _open_gui(qtbot, controller) as gui:
        yield gui


def _largest_clusters(controller, n=2):
    spc = controller.supervisor.clustering.spikes_per_cluster
    return [int(c) for c in sorted(spc, key=lambda c: -len(spc[c]))[:n]]


def _select(supervisor, cluster_ids, similar=()):
    supervisor.select(list(cluster_ids))
    supervisor.block()
    if similar:
        supervisor.similarity_view.select(list(similar))
        supervisor.block()


# ------------------------------------------------------------------------------
# Clusters that a merge preview hides
# ------------------------------------------------------------------------------


def _metrics(controller, cluster_id):
    return {
        'info': controller.supervisor.get_cluster_info(cluster_id),
        'n_spikes': controller.supervisor.n_spikes(cluster_id),
        'fr': controller.get_mean_firing_rate(cluster_id),
        'channels': list(controller.get_best_channels(cluster_id)),
        'amplitude': controller.get_cluster_amplitude(cluster_id),
        'templates': controller._get_template_waveforms(cluster_id).data.tolist(),
        'refractoriness': controller._get_kilosort_refractoriness(cluster_id),
    }


@mark.parametrize('cached', [False, True])
def test_hidden_clusters_keep_their_values_in_merge_preview(controller, gui, cached):
    """The ids of the clusters that a merge preview hides still designate the same spikes."""
    supervisor = controller.supervisor
    clustering = supervisor.clustering
    cluster_ids = _largest_clusters(controller)
    expected = {c: _metrics(controller, c) for c in cluster_ids}
    assert all(e['n_spikes'] > 0 and e['fr'] > 0 for e in expected.values())
    memcache = controller.context._memcache
    if not cached:
        for cache in memcache.values():
            cache.clear()

    _select(supervisor, cluster_ids)
    supervisor.merge_preview.toggle()
    to = clustering.merge_preview.to
    assert not set(cluster_ids) & set(clustering.spikes_per_cluster)
    n_cached = {name: len(cache) for name, cache in memcache.items()}
    for c in cluster_ids:
        assert _metrics(controller, c) == expected[c]
    # Nothing is cached for them during the preview, nor for the merged cluster.
    assert n_cached == {name: len(cache) for name, cache in memcache.items()}
    merged = supervisor.n_spikes(to)
    assert merged == sum(expected[c]['n_spikes'] for c in cluster_ids)
    supervisor.merge_preview.toggle()

    assert not supervisor.merge_preview.is_active
    assert supervisor.n_spikes(to) == 0
    for c in cluster_ids:
        assert _metrics(controller, c) == expected[c]


def test_filter_during_merge_preview_updates_every_view(controller, gui):
    """Filtering the cluster view during a merge preview updates the views of all the clusters,
    which keep the clusters of the table, at the same place as before the preview."""
    supervisor = controller.supervisor
    for name in ('RasterView', 'TemplateView', 'UnitMapView', 'CellTypeScatterView'):
        assert gui.create_and_add_view(name) is not None
    scatter = gui.get_view(ClusterScatterView)
    cluster_ids = _largest_clusters(controller)
    _select(supervisor, cluster_ids)
    before = scatter.get_clusters_data(cluster_ids)

    supervisor.merge_preview.toggle()
    supervisor.filter('n_spikes > 2')
    supervisor.block()
    assert supervisor.merge_preview.is_active
    shown = sorted(supervisor.cluster_view.get_ids())
    assert set(cluster_ids) <= set(shown)
    assert len(shown) < len(supervisor.clustering.cluster_ids)
    assert list(scatter.all_cluster_ids) == shown
    assert {c: scatter.cluster_data[c] for c in cluster_ids} == before
    supervisor.merge_preview.toggle()
    assert supervisor.clustering.merge_preview is None
    assert list(scatter.all_cluster_ids) == shown


# ------------------------------------------------------------------------------
# Views added from the View menu
# ------------------------------------------------------------------------------


_ADDED_VIEWS = (WaveformView, CorrelogramView, AmplitudeView, FeatureView, ProbeView, TraceView)


def _check_added_views(gui, expected):
    for cls in _ADDED_VIEWS:
        old = gui.list_views(cls)
        new = gui.create_and_add_view(cls.__name__)
        assert list(new.cluster_ids) == expected, cls.__name__
        for view in old:
            assert list(view.cluster_ids) == expected, cls.__name__
            colors = [view.cluster_color_index(c, i) for i, c in enumerate(expected)]
            assert colors == [new.cluster_color_index(c, i) for i, c in enumerate(expected)]


def test_added_view_shows_similar_clusters(controller, gui):
    """A new view shows the clusters selected in both cluster tables, as the other views do."""
    supervisor = controller.supervisor
    (best,) = _largest_clusters(controller, 1)
    _select(supervisor, [best])
    similar = [int(c) for c in supervisor.similarity_view.get_ids()[:2]]
    _select(supervisor, [best], similar)
    assert supervisor.selected == [best, *similar]
    _check_added_views(gui, [best, *similar])

    # The clusters keep their colors when another one is deselected.
    supervisor.similarity_view.select(similar[1:])
    supervisor.block()
    assert supervisor.selected == [best, similar[1]]
    _check_added_views(gui, [best, similar[1]])


def test_added_global_view_takes_the_selection_colors(controller, gui):
    """A new view of all clusters colors the selected clusters as the cluster tables do."""
    supervisor = controller.supervisor
    (best,) = _largest_clusters(controller, 1)
    _select(supervisor, [best])
    similar = [int(c) for c in supervisor.similarity_view.get_ids()[:2]]
    _select(supervisor, [best], similar)
    # Sorting the table reorders the clusters, which keep their colors.
    supervisor.similarity_view.sort_by('id', 'asc')
    supervisor.block()
    expected = supervisor.selected
    colors = [supervisor.selection_color_indices[c] for c in expected]
    assert colors != list(range(len(colors)))
    view = gui.create_and_add_view('TemplateView')
    assert list(view.cluster_ids) == expected
    assert [view.cluster_color_index(c, i) for i, c in enumerate(expected)] == colors


def test_added_view_shows_no_more_clusters_than_its_limit(controller, gui, monkeypatch):
    """A new view shows at most `max_n_clusters` clusters, as the other views do."""
    supervisor = controller.supervisor
    (best,) = _largest_clusters(controller, 1)
    _select(supervisor, [best])
    similar = [int(c) for c in supervisor.similarity_view.get_ids()[:2]]
    _select(supervisor, [best], similar)
    monkeypatch.setattr(CorrelogramView, 'max_n_clusters', 2)
    view = gui.create_and_add_view('CorrelogramView')
    assert list(view.cluster_ids) == [best, similar[0]]


def test_added_view_in_merge_preview(controller, gui):
    """A view added during a merge preview shows the merged cluster, then the clusters again."""
    supervisor = controller.supervisor
    cluster_ids = _largest_clusters(controller)
    _select(supervisor, cluster_ids)
    supervisor.merge_preview.toggle()
    _check_added_views(gui, [supervisor.clustering.merge_preview.to])
    supervisor.merge_preview.toggle()
    for cls in _ADDED_VIEWS:
        assert all(list(view.cluster_ids) == cluster_ids for view in gui.list_views(cls))


def test_added_view_in_unit_preview(controller, gui):
    """While the seeds of the Feature View propose units, the views that do not show units, such
    as the Feature View, show the selected clusters: the unit preview updates the others."""
    supervisor = controller.supervisor
    clustering = supervisor.clustering
    (cluster_id,) = _largest_clusters(controller, 1)
    _select(supervisor, [cluster_id])
    spike_ids = clustering.spikes_per_cluster[cluster_id]
    units = clustering.preview_units(spike_ids, np.arange(len(spike_ids)) % 2)
    assert clustering.displayed_clusters([cluster_id]) == units
    view = gui.create_and_add_view('FeatureView')
    assert list(view.cluster_ids) == [cluster_id]
    clustering.end_unit_preview()


# ------------------------------------------------------------------------------
# Template View
# ------------------------------------------------------------------------------


def test_template_view_shows_dominant_template(controller):
    """The Template View draws the template of most spikes of a merged cluster, on its channels."""
    supervisor = controller.supervisor
    model = controller.model
    spc = supervisor.clustering.spikes_per_cluster
    # A large cluster, and a smaller one with a lower template.
    large = max(spc, key=lambda c: (len(spc[c]), c))
    template_id = controller.get_template_for_cluster(large)
    small = next(
        c
        for c in sorted(spc)
        if controller.get_template_for_cluster(c) < template_id and len(spc[c]) < len(spc[large])
    )
    single = controller._get_all_templates([large])[large]
    up = supervisor.clustering.merge([small, large])
    (merged,) = up.added
    counts = controller.get_template_counts(merged)
    assert np.flatnonzero(counts)[0] < np.argmax(counts) == template_id

    shown = controller._get_all_templates([merged])[merged]
    template = model.get_template(template_id)
    ae(shown.channel_ids, template.channel_ids)
    assert_allclose(shown.template, template.template)
    # The cluster had this template before the merge.
    ae(shown.channel_ids, single.channel_ids)
    ae(shown.template, single.template)


# ------------------------------------------------------------------------------
# Channel amplitudes
# ------------------------------------------------------------------------------


@mark.parametrize('param', ['dense', 'sparse'])
def test_channel_amplitudes_follow_their_channels(qtbot, tempdir, param):
    """The amplitudes of a cluster are those of the channels returned with them."""
    with _open_controller(tempdir, param) as controller:
        model = controller.model
        # phylib loads these templates in two different ways.
        assert (model.sparse_templates.cols is None) == (param == 'sparse')
        for cluster_id in controller.supervisor.clustering.cluster_ids:
            channel_ids, amplitudes = controller.get_channel_amplitudes(cluster_id)
            assert len(channel_ids) == len(amplitudes)
            template_id = controller.get_template_for_cluster(cluster_id)
            full = np.zeros((model.n_samples_waveforms, model.n_channels))
            b = model.get_template(template_id, amplitude_threshold=0)
            full[:, b.channel_ids] = b.template
            expected = np.ptp(full, axis=0)[channel_ids]
            m, M = expected.min(), expected.max()
            assert_allclose(amplitudes, (expected - m) / ((M - m) or 1), atol=1e-5)
            if len(channel_ids) > 1:
                assert amplitudes.min() == 0 and amplitudes.max() == 1
                assert channel_ids[np.argmax(amplitudes)] == controller.get_best_channel(
                    cluster_id
                )


@mark.parametrize('param', ['dense', 'sparse'])
def test_trace_view_box_selects_spike_on_best_channel(qtbot, tempdir, param):
    """A box drawn in the Trace View around a spike, on the best channel of its cluster, selects
    this cluster."""
    with _open_controller(tempdir, param) as controller, _open_gui(qtbot, controller) as gui:
        supervisor = controller.supervisor
        view = gui.get_view(TraceView)
        view._dock_visible = True
        _select(supervisor, [int(supervisor.clustering.cluster_ids[0])])
        spike_times = controller.model.spike_times
        view.go_to(float(spike_times[len(spike_times) // 2]))
        t0, _, t1, _ = view.data_bounds
        spikes = view._spikes_between(t0, t1)
        assert len(spikes.spike_times) >= 5
        for time, cluster_id in zip(spikes.spike_times, spikes.spike_clusters):
            center, half = view._channel_transform(int(controller.get_best_channel(cluster_id)))
            x0, x1 = (2 * (time + dt - t0) / (t1 - t0) - 1 for dt in (-0.0005, 0.0005))
            # The whole height of the channel: the box crosses the waveform of the spike.
            box = np.array([[x0, center - abs(half)], [x1, center + abs(half)]])
            assert int(cluster_id) in view._spikes_in_box(box)[1]


# ------------------------------------------------------------------------------
# Template Feature View
# ------------------------------------------------------------------------------


def _remove_features(path):
    for name in ('pc_features.npy', 'pc_feature_ind.npy', 'pc_feature_spike_ids.npy'):
        (path / name).unlink(missing_ok=True)


def _remove_features_and_some_template_features(path):
    _remove_features(path)
    data = np.load(path / 'template_features.npy')
    rows = np.arange(0, len(data), 2)
    np.save(path / 'template_features.npy', data[rows])
    np.save(path / 'template_feature_spike_ids.npy', rows)


@mark.parametrize('subset', [False, True])
def test_template_feature_view_without_pc_features(qtbot, tempdir, subset):
    """The Template Feature View needs the template features only, which a dataset may have for
    some of the spikes."""
    prepare = _remove_features_and_some_template_features if subset else _remove_features
    with (
        _open_controller(tempdir, prepare=prepare) as controller,
        _open_gui(qtbot, controller) as gui,
    ):
        assert controller.model.features is None
        assert controller.model.spike_waveforms is None
        view = gui.get_view(TemplateFeatureView)
        view._dock_visible = True
        cluster_ids = _largest_clusters(controller)
        _select(controller.supervisor, cluster_ids)
        assert list(view.cluster_ids) == cluster_ids
        spc = controller.supervisor.clustering.spikes_per_cluster
        for load_all in (False, True):
            bunchs = view.get_clusters_data(load_all=load_all)
            assert len(bunchs) == 2
            for cluster_id, bunch in zip(cluster_ids, bunchs):
                expected = spc[cluster_id]
                expected = expected[expected % 2 == 0] if subset else expected
                assert len(expected)
                ae(bunch.spike_ids, expected)
                assert len(bunch.x) == len(bunch.y) == len(expected)
                assert np.isfinite(bunch.x).all() and np.isfinite(bunch.y).all()

        # The sample is bounded.
        controller.n_spikes_features = 3
        for bunch in controller._get_template_features(cluster_ids):
            assert len(bunch.spike_ids) <= 3


def test_template_feature_view_with_a_cluster_without_template_features(qtbot, tempdir):
    """A cluster none of whose spikes has template features leaves the other one shown."""
    kept = []

    def prepare(path):
        _remove_features(path)
        data = np.load(path / 'template_features.npy')
        spike_clusters = np.load(path / 'spike_clusters.npy').ravel()
        # Keep the spikes of the second largest cluster only.
        ids, counts = np.unique(spike_clusters, return_counts=True)
        kept.append(int(ids[np.argsort(-counts, kind='stable')[1]]))
        rows = np.flatnonzero(spike_clusters == kept[0])
        np.save(path / 'template_features.npy', data[rows])
        np.save(path / 'template_feature_spike_ids.npy', rows)

    with (
        _open_controller(tempdir, prepare=prepare) as controller,
        _open_gui(qtbot, controller) as gui,
    ):
        view = gui.get_view(TemplateFeatureView)
        view._dock_visible = True
        spc = controller.supervisor.clustering.spikes_per_cluster
        other = max((c for c in spc if c != kept[0]), key=lambda c: len(spc[c]))
        _select(controller.supervisor, [int(other), kept[0]])
        bunchs = view.get_clusters_data()
        assert [len(b.spike_ids) > 0 for b in bunchs] == [False, True]
        view.plot()
        assert_allclose(view.data_bounds, view._get_data_bounds(bunchs[1:]))

        # Neither cluster has template features: nothing to show.
        features = controller.model.sparse_template_features
        features.rows, features.data = features.rows[:0], features.data[:0]
        view.plot()
        assert not view._displayed_bunchs
