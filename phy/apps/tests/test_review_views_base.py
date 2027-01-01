"""Test what the views of a GUI share with the selection and with the saved state: the colors of
the clusters, the split selections, and the bunches of the Amplitude View."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from contextlib import contextmanager

import numpy as np
import pytest
from phylib.utils import emit

from phy.cluster.views import (
    AmplitudeView,
    ClusterScatterView,
    FeatureView,
    RasterView,
    TemplateView,
    WaveformView,
)
from phy.plot.tests import mouse_click, mouse_press

from .test_base import _mock_controller
from .test_merge_preview import MyController

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


@contextmanager
def _session(qtbot, tempdir, *views):
    """A GUI with some views, in the same configuration directory every time."""
    controller = _mock_controller(tempdir, MyController)
    gui = controller.create_gui(
        default_views=[cls.__name__ for cls in views], do_prompt_save=False
    )
    with qtbot.waitExposed(gui):
        gui.show()
    try:
        yield controller, gui
    finally:
        gui.close()
        controller.close()


def _view(gui, cls):
    return gui.list_views(cls)[0]


def _select(controller, *cluster_ids):
    controller.supervisor.select(list(cluster_ids))
    controller.supervisor.block()
    assert controller.supervisor.selected[0] == cluster_ids[0]
    assert set(controller.supervisor.selected) == set(cluster_ids)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


@pytest.mark.parametrize('tabbed', [True, False])
def test_split_ignores_the_threshold_of_another_cluster(qtbot, tempdir, tabbed):
    """K does nothing if the threshold was placed on a cluster that is no longer selected, in an
    Amplitude View behind another tab, or hidden as in another view layout."""
    with _session(qtbot, tempdir, AmplitudeView, FeatureView) as (controller, gui):
        supervisor = controller.supervisor
        view, other = _view(gui, AmplitudeView), _view(gui, FeatureView)
        _select(controller, 2)
        w, h = view.canvas.get_size()
        mouse_press(qtbot, view.canvas, (w / 2, h / 2), button='Right', modifiers=('Alt',))
        assert view.split_threshold is not None

        if tabbed:
            gui.tabifyDockWidget(view.dock, other.dock)
            other.dock.raise_()
        else:
            view.dock.hide()
        qtbot.waitUntil(lambda: not view._dock_visible)
        _select(controller, 5)
        before = supervisor.clustering.spike_clusters.copy()
        supervisor.split()
        supervisor.block()
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)
        assert view.split_threshold is None


@pytest.mark.parametrize('kind', ['threshold', 'lasso'])
def test_split_ignores_what_was_drawn_on_another_channel(qtbot, tempdir, kind):
    """The channel clicked for a selection ends with it, even if the same cluster is selected again:
    a hidden Amplitude View would apply to one channel what was drawn on another."""
    with _session(qtbot, tempdir, AmplitudeView, FeatureView) as (controller, gui):
        supervisor = controller.supervisor
        view = _view(gui, AmplitudeView)
        _select(controller, 2)
        view.amplitudes_type = 'feature'
        controller.selection.channel_id = controller.get_best_channels(2)[-1]
        emit('selected_channel_changed', view)

        w, h = view.canvas.get_size()
        if kind == 'threshold':
            mouse_press(qtbot, view.canvas, (w / 2, h / 2), button='Right', modifiers=('Alt',))
        else:
            for x, y in ((0.01, 0.5), (0.01, 0.99), (0.99, 0.99), (0.99, 0.5)):
                mouse_click(qtbot, view.canvas, (x * w, y * h), modifiers=('Control',))
        assert view._has_split_selection()
        view.dock.hide()
        qtbot.waitUntil(lambda: not view._dock_visible)
        _select(controller, 2)
        assert controller.selection.get('channel_id', None) is None
        before = supervisor.clustering.spike_clusters.copy()
        supervisor.split()
        supervisor.block()
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)


def test_every_view_uses_the_color_slots(qtbot, tempdir):
    views = (WaveformView, RasterView, TemplateView, ClusterScatterView)
    with _session(qtbot, tempdir, *views) as (controller, gui):
        supervisor = controller.supervisor
        _select(controller, 2)
        # Ctrl+click two similar clusters, and the first one again to deselect it.
        other, last = supervisor.similarity_view._visible_ids()[:2]
        for cluster_id in (other, last, other):
            supervisor.similarity_view.select_toggle(cluster_id)
            supervisor.block()
        assert supervisor.selected == [2, last]
        slots = {c: supervisor.selection_color_indices[c] for c in (2, last)}
        assert slots == {2: 0, last: 2}

        def check():
            for cls in views:
                view = _view(gui, cls)
                assert {c: view.cluster_color_index(c, None) for c in slots} == slots, cls

        check()
        # The pointer rests on a cell of the Similarity Matrix, and leaves it.
        sender = _view(gui, WaveformView)
        emit('preview_clusters', sender, cluster_ids=[last])
        check()
        emit('preview_clusters', sender, cluster_ids=[])
        check()


@pytest.mark.parametrize('unavailable', [False, True])
def test_feature_amplitudes_without_background(qtbot, tempdir, unavailable):
    """The bunches stay those of their cluster if there is no background spike, as for units alone
    on a shank."""
    with _session(qtbot, tempdir, AmplitudeView) as (controller, gui):
        controller.get_clusters_on_channel = lambda channel_id: [2, 5]
        if unavailable:
            # A function of a plugin may return None without spikes.
            function = controller.get_spike_feature_amplitudes
            controller.get_spike_feature_amplitudes = lambda spike_ids, **kwargs: (
                function(spike_ids, **kwargs) if len(spike_ids) else None
            )
        view = _view(gui, AmplitudeView)
        _select(controller, 2, 5)
        spike_clusters = controller.supervisor.clustering.spike_clusters
        for amplitudes_type in ('template', 'feature'):
            view.amplitudes_type = amplitudes_type
            view.plot()
            assert [b.cluster_id for b in view._displayed_bunchs] == [None, 2, 5]
            background, *selected = view._displayed_bunchs
            assert not len(background.spike_ids)
            for bunch in selected:
                assert len(bunch.spike_ids)
                assert np.all(spike_clusters[bunch.spike_ids] == bunch.cluster_id)

        # The preview of a lasso shows the spikes of both clusters, as the split takes them.
        w, h = view.canvas.get_size()
        for x, y in ((0.01, 0.01), (0.01, 0.99), (0.99, 0.99), (0.99, 0.01)):
            mouse_click(qtbot, view.canvas, (x * w, y * h), modifiers=('Control',))
        previewed = np.unique(spike_clusters[view._split_preview_spike_ids])
        split = np.unique(spike_clusters[view.on_request_split()])
        np.testing.assert_array_equal(previewed, [2, 5])
        np.testing.assert_array_equal(split, [2, 5])


def test_color_scheme_is_restored(qtbot, tempdir):
    views = (ClusterScatterView, RasterView, TemplateView)
    with _session(qtbot, tempdir, *views) as (controller, gui):
        for cls in views:
            assert _view(gui, cls).color_scheme == 'random'
            _view(gui, cls).color_scheme = 'depth'
    with _session(qtbot, tempdir, *views) as (controller, gui):
        for cls in views:
            assert _view(gui, cls).color_scheme == 'depth'
        # Also when it was chosen with the shortcut.
        _view(gui, RasterView).next_color_scheme()
        chosen = _view(gui, RasterView).color_scheme
        assert chosen != 'depth'
    with _session(qtbot, tempdir, *views) as (controller, gui):
        assert _view(gui, RasterView).color_scheme == chosen


def test_unknown_saved_color_scheme(qtbot, tempdir):
    """The scheme of a plugin that is gone is replaced by the default one."""
    with _session(qtbot, tempdir, RasterView) as (controller, gui):
        view = _view(gui, RasterView)
        view.add_color_scheme(lambda c: c, name='plugin', cluster_ids=[0, 1])
        view.color_scheme = 'plugin'
    with _session(qtbot, tempdir, RasterView) as (controller, gui):
        assert _view(gui, RasterView).color_scheme == 'random'
