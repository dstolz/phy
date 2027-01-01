"""Test what the spike cleanup and the outlier preview show against what they would move."""

from contextlib import contextmanager

import numpy as np

from phy.cluster._spike_cleanup import SELECTED, SYNCHRONY
from phy.cluster.views import AmplitudeView
from phy.gui.qt import Qt

from .test_base import MyControllerFull, _mock_controller
from .test_outlier_preview import _get_waveforms
from .test_spike_cleanup import _ARTIFACT, _FIRST, _SECOND, MS, _controller


@contextmanager
def _gui(controller, **kwargs):
    gui = controller.create_gui(do_prompt_save=False, **kwargs)
    try:
        yield gui
    finally:
        gui.close()
        controller.close()


def _find_pair(cleanup, a, b):
    return next(p for p in cleanup.duplicates.pairs if {p.cluster_a, p.cluster_b} == {a, b})


def _wait(qtbot, supervisor, cleanup):
    supervisor.block()
    qtbot.waitUntil(lambda: not cleanup._is_searching)


def test_unchecked_pair_stays_unchecked_after_a_change_of_other_clusters(qtbot, tempdir):
    controller, _, _ = _controller(tempdir)
    supervisor = controller.supervisor
    with _gui(controller, default_views=()):
        cleanup = controller.spike_cleanup
        supervisor.select([_FIRST, _SECOND])
        supervisor.block()
        assert cleanup.enter(SELECTED)
        n = len(cleanup.spike_ids)
        assert n >= 40
        cleanup.set_pair_included(_FIRST, _SECOND, False)
        before = supervisor.clustering.spike_clusters.copy()

        def check():
            _wait(qtbot, supervisor, cleanup)
            assert set(supervisor.selected) == {_FIRST, _SECOND}
            pair = _find_pair(cleanup, _FIRST, _SECOND)
            assert pair.exceeds_chance and not pair.included
            assert not len(cleanup.spike_ids)
            assert not cleanup.panel.apply.isEnabled()
            assert cleanup.move_to_noise() == 0

        # A label of a cluster that is not compared, and its undo.
        supervisor.label('comment', 'x', cluster_ids=[20])
        check()
        supervisor.undo()
        check()
        # The group of one of the two clusters.
        supervisor.label('group', 'good', cluster_ids=[_FIRST])
        check()
        # Spikes of another cluster.
        supervisor.clustering.split(supervisor.clustering.spikes_per_cluster[20][:10])
        check()
        supervisor.clustering.undo()
        check()
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)

        # The pair is that of these two clusters: it has the same choice when they come back.
        up = supervisor.clustering.split(supervisor.clustering.spikes_per_cluster[_SECOND][:1])
        _wait(qtbot, supervisor, cleanup)
        assert _SECOND in up.deleted
        supervisor.clustering.undo()
        supervisor.select([_FIRST, _SECOND])
        check()

        # Another kind of search starts with the automatic choices.
        cleanup.enter(SYNCHRONY)
        cleanup.enter(SELECTED)
        assert _find_pair(cleanup, _FIRST, _SECOND).included
        assert len(cleanup.spike_ids) == n


def test_every_pair_compared_has_a_row(qtbot, tempdir):
    controller, _, _ = _controller(tempdir)
    supervisor = controller.supervisor
    with _gui(controller, default_views=()):
        cleanup = controller.spike_cleanup
        supervisor.select(list(range(12)))
        supervisor.block()
        # Every spike of the last cluster that follows one of the cluster before is a second
        # detection of it.
        a, b = (int(c) for c in supervisor.selected[-2:])
        clusters = supervisor.clustering.spike_clusters
        times = cleanup.spike_times
        first = np.flatnonzero((clusters[:-1] == a) & (clusters[1:] == b))
        times[first + 1] = times[first] + 0.1 * MS
        assert np.all(np.diff(times) >= 0)
        assert cleanup.enter(SELECTED)

        table = cleanup.panel.duplicate_table
        pairs = [(p.cluster_a, p.cluster_b) for p in cleanup.duplicates.pairs]
        rows = [tuple(table.item(i, 0).data(Qt.UserRole)) for i in range(table.rowCount())]
        assert len(pairs) == 12 + 66
        assert rows == pairs
        pair = _find_pair(cleanup, a, b)
        assert pair.included and len(pair.spike_ids)
        assert np.all(np.isin(pair.spike_ids, cleanup.spike_ids))
        # The user can leave it out.
        taken = pair.spike_ids
        table.item(rows.index((pair.cluster_a, pair.cluster_b)), 0).setCheckState(Qt.Unchecked)
        assert not np.any(np.isin(taken, cleanup.spike_ids))


_VIEWS = ('AmplitudeView', 'FeatureView', 'WaveformView', 'TraceView')


def _add_views(qtbot, supervisor, gui):
    views = [gui.create_and_add_view(name) for name in _VIEWS]
    supervisor.block()
    for view in views:
        view.plot()
    return views


def _check_orange(views, tool):
    """Every view draws the spikes of the tool among those it displays."""
    n = 0
    for view in views:
        candidates = view._split_preview_candidates()
        candidates = np.unique(candidates) if candidates is not None else np.array([], int)
        expected = candidates[tool.contains(candidates)]
        np.testing.assert_array_equal(view._split_preview_spike_ids, expected)
        n += len(expected)
    assert n


def test_view_added_during_a_synchrony_search(qtbot, tempdir):
    controller, _, _ = _controller(tempdir)
    supervisor = controller.supervisor
    with _gui(controller) as gui:
        cleanup = controller.spike_cleanup
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([_ARTIFACT[0]])
        supervisor.block()
        assert cleanup.enter(SYNCHRONY)
        views = _add_views(qtbot, supervisor, gui)
        assert len(gui.list_views(AmplitudeView)) == 2
        _check_orange(views, cleanup)
        supervisor.select([_ARTIFACT[2], _ARTIFACT[3]])
        supervisor.block()
        _check_orange(views, cleanup)
        # The preview ends in these views too, and a view added later draws nothing.
        cleanup.exit()
        views.append(gui.create_and_add_view('AmplitudeView'))
        for view in views:
            assert view._split_preview is None
            assert not len(view._split_preview_spike_ids)


def test_view_added_during_the_outlier_preview(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    spikes = np.flatnonzero(controller.model.spike_clusters == 0)
    missing = spikes[[3, 50, 51, 200, 333, 400, 520]]
    controller.model.get_waveforms = _get_waveforms(set(missing.tolist()))
    supervisor = controller.supervisor
    with _gui(controller, default_views=()) as gui:
        gui.show()
        supervisor.select([0])
        supervisor.block()
        preview = supervisor.outlier_preview
        assert preview.enter()
        qtbot.waitUntil(lambda: preview.is_scored)
        np.testing.assert_array_equal(preview.spike_ids, missing)
        # Nothing makes the preview tell the views again.
        view = gui.create_and_add_view('AmplitudeView')
        supervisor.block()
        view.amplitudes_type = 'template'
        view.plot()
        np.testing.assert_array_equal(view._split_preview_spike_ids, missing)


def test_panel_names_the_column_that_ranks_the_clusters(qtbot, tempdir):
    controller, _, _ = _controller(tempdir)
    supervisor = controller.supervisor
    with _gui(controller, default_views=()):
        cleanup = controller.spike_cleanup
        supervisor.select([_FIRST, _SECOND])
        supervisor.block()
        assert cleanup.enter(SELECTED)
        assert cleanup.duplicates.rule == 'amplitude'
        text = cleanup.panel.duplicate_help.text()
        name = text.split(' column of the Cluster View')[0].split()[-1]
        amplitudes = supervisor.cluster_metrics[name]
        loser = min((_FIRST, _SECOND), key=amplitudes)
        assert _find_pair(cleanup, _FIRST, _SECOND).loser == loser
