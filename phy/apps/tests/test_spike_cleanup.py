"""Test the spike cleanup, the search of double-counted and synchronous spikes, in a GUI."""

import threading

import numpy as np
from phylib.utils import connect, unconnect

from phy.cluster import _spike_cleanup
from phy.cluster._spike_cleanup import NEIGHBOURS, SELECTED, SYNCHRONY
from phy.cluster.views import AmplitudeView, FeatureView, TraceView, WaveformView

from .test_base import MyControllerFull, MyModel

MS = 1e-3
# Four parts of the probe, 250 µm apart, of two channels each. The best channel of a cluster
# of the mock controller is its id modulo 8.
_POSITIONS = np.c_[np.repeat([0.0, 250.0, 500.0, 750.0], 2), np.tile([0.0, 25.0], 4)]
# Cluster 8 is on the channel of cluster 0, and holds second detections of its spikes.
_FIRST, _SECOND = 0, 8
# The clusters of the spikes of a synchronous artifact: on channels 1, 2, 4, 1 and 2, in the
# parts 0, 1, 2, 0 and 1.
_ARTIFACT = (1, 2, 4, 9, 10)


def _controller(tempdir):
    """A controller whose model has 40 spikes of cluster 0 counted again in cluster 8,
    0.1 ms later, and 25 artifacts of five spikes at the same time on three parts."""
    model = MyModel()
    times = MyModel.spike_times.copy()
    clusters = model.spike_clusters
    doubled = 100 + 400 * np.arange(40)
    clusters[doubled] = _FIRST
    clusters[doubled + 1] = _SECOND
    times[doubled + 1] = times[doubled] + 0.1 * MS
    artifacts = 250 + 600 * np.arange(25)
    for i, cluster_id in enumerate(_ARTIFACT):
        clusters[artifacts + i] = cluster_id
        times[artifacts + i] = times[artifacts]
    assert np.all(np.diff(times) >= 0)
    model.spike_times = times
    model.spike_templates = clusters.copy()
    model.channel_positions = _POSITIONS
    controller = MyControllerFull(
        dir_path=tempdir,
        config_dir=tempdir / 'config',
        model=model,
        clear_cache=True,
        enable_threading=False,
    )
    artifact_ids = np.sort((artifacts[:, None] + np.arange(len(_ARTIFACT))).ravel())
    return controller, doubled, artifact_ids


def _undo_count(supervisor):
    """The number of undo steps that bring the clusters back."""
    return supervisor._global_history.current_position


def test_spike_cleanup_menu(qtbot, tempdir):
    controller, _, _ = _controller(tempdir)
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    try:
        cleanup = controller.spike_cleanup
        menu = gui.get_menu('&Quality')
        names = [action.text() for action in menu.actions() if action.text()]
        for name in (
            'Find double-counted spikes',
            'Find double-counted spikes with neighbours',
            'Find synchronous artifacts',
            'Next synchronous event',
            'Previous synchronous event',
            'Move coincident spikes to noise',
        ):
            assert name in names
            assert cleanup.actions.get(name).statusTip()
        # Nothing moves without a search.
        before = controller.supervisor.clustering.spike_clusters.copy()
        assert cleanup.move_to_noise() == 0
        np.testing.assert_array_equal(controller.supervisor.clustering.spike_clusters, before)
    finally:
        gui.close()
        controller.close()


def test_double_counted_spikes_in_the_views(qtbot, tempdir):
    controller, doubled, _ = _controller(tempdir)
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    cleanup = controller.spike_cleanup
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([_FIRST, _SECOND])
        supervisor.block()
        amplitude = gui.list_views(AmplitudeView)[0]
        amplitude.amplitudes_type = 'template'
        amplitude.plot()
        before = supervisor.clustering.spike_clusters.copy()

        cleanup.actions.get('Find double-counted spikes').trigger()
        assert cleanup.is_active and cleanup.mode == SELECTED
        panel = cleanup.panel
        assert panel.isVisible() and panel.tabs.currentIndex() == 0
        found = cleanup.duplicates
        pairs = {(p.cluster_a, p.cluster_b): p for p in found.pairs}
        assert set(pairs) == {(_FIRST, _FIRST), (_SECOND, _SECOND), (_FIRST, _SECOND)}
        pair = pairs[_FIRST, _SECOND]
        assert pair.n_coincident >= 40 and pair.exceeds_chance and pair.included
        assert pair.expected < 10
        # The duplicate of a pair is in the cluster that the rule names, and only there.
        loser = pair.loser
        keeper = _FIRST if loser == _SECOND else _SECOND
        expected = doubled + 1 if loser == _SECOND else doubled
        assert np.all(np.isin(expected, cleanup.spike_ids))
        assert np.all(before[cleanup.spike_ids] == loser)
        rule = 'smaller amplitude' if found.rule == 'amplitude' else 'fewer spikes'
        assert rule in panel.duplicate_help.text()
        assert 'always stays' in panel.duplicate_help.text()
        # The table gives the numbers of every pair, and the button what it would move.
        table = panel.duplicate_table
        assert table.rowCount() == 3
        row = [table.item(2, j).text() for j in range(table.columnCount())]
        assert row[1] == f'{_FIRST} and {_SECOND}'
        assert row[2] == '0 µm'
        assert row[3] == f'{pair.n_coincident:,}'
        assert row[8] == f'{loser}: {len(pair.spike_ids):,}'
        assert table.item(2, 0).checkState() == 2
        n = len(cleanup.spike_ids)
        assert panel.apply.text() == f'Move {n} spikes of 1 cluster to noise'
        assert f'{n} duplicates' in panel.duplicate_summary.text()

        # The views draw the duplicates among the spikes they show in the split color.
        for view in gui.list_views(FeatureView) + gui.list_views(WaveformView) + [amplitude]:
            assert view._split_preview[0] is cleanup
            assert np.all(np.isin(view._split_preview_spike_ids, cleanup.spike_ids))
        assert len(amplitude._split_preview_spike_ids) == n
        np.testing.assert_array_equal(
            cleanup._own_split_preview_spikes()[loser], cleanup.spike_ids
        )

        # A window shorter than the delay of the second detection finds none, at once in
        # the views; the slider of the panel searches again after a short delay.
        cleanup.set_parameter('duplicate_window', 0.05)
        assert not len(cleanup.spike_ids)
        assert not len(amplitude._split_preview_spike_ids)
        assert not panel.apply.isEnabled()
        slider = panel.sliders['duplicate_window']
        assert slider.text.text() == '0.05 ms'
        slider.slider.setValue(slider.slider.value() + 4)
        assert slider.text.text() == '0.25 ms'
        qtbot.waitUntil(lambda: len(cleanup.spike_ids) == n)
        assert len(amplitude._split_preview_spike_ids) == n

        # Unchecking the pair leaves its spikes; nothing has changed in the clusters so far.
        table.item(2, 0).setCheckState(0)
        assert not len(cleanup.spike_ids)
        cleanup.set_pair_included(_FIRST, _SECOND, True)
        assert len(cleanup.spike_ids) == n
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)

        # The move is one undo step, to one new noise cluster; the other spike stays.
        moved = cleanup.spike_ids.copy()
        n_undo = _undo_count(supervisor)
        panel.apply.click()
        supervisor.block()
        after = supervisor.clustering.spike_clusters.copy()
        noise_id = int(after[moved[0]])
        np.testing.assert_array_equal(np.flatnonzero(after == noise_id), moved)
        assert supervisor.cluster_meta.get('group', noise_id) == 'noise'
        assert _undo_count(supervisor) == n_undo + 1
        partner = doubled if loser == _SECOND else doubled + 1
        assert np.all(after[partner] == keeper)
        # Only the cluster that lost spikes changed, and the same units stay selected.
        changed = np.flatnonzero(after != before)
        assert np.all(before[changed] == loser)
        rest = int(after[np.flatnonzero(before == loser)[-1]])
        assert set(supervisor.selected) == {keeper, rest}
        assert f'Moved {n} spikes' in gui.status_message
        # The search follows the new clusters: the duplicates are gone.
        cleanup.update()
        assert cleanup.is_active
        assert not np.any(np.isin(expected, cleanup.spike_ids))

        supervisor.undo()
        supervisor.block()
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)
        assert _undo_count(supervisor) == n_undo

        # Closing the panel leaves the preview.
        panel.close()
        assert not cleanup.is_active
        for view in gui.list_views(FeatureView) + [amplitude]:
            assert view._split_preview is None
            assert not len(view._split_preview_spike_ids)
    finally:
        gui.close()
        controller.close()
    assert not cleanup._handlers and cleanup.panel is None


def test_double_counted_spikes_with_neighbours(qtbot, tempdir):
    controller, doubled, _ = _controller(tempdir)
    supervisor = controller.supervisor
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    cleanup = controller.spike_cleanup
    try:
        supervisor.select([_FIRST])
        supervisor.block()
        cleanup.actions.get('Find double-counted spikes with neighbours').trigger()
        assert cleanup.mode == NEIGHBOURS
        assert cleanup.panel.scope.currentData() == NEIGHBOURS
        found = cleanup.duplicates
        # The neighbours are the clusters on the two channels of the part of cluster 0,
        # except the noise cluster.
        noise = [c for c in supervisor.clustering.cluster_ids if cleanup._is_noise(c)]
        expected = {
            int(c)
            for c in supervisor.clustering.cluster_ids
            if c % 8 in (0, 1) and c != _FIRST and c not in noise
        }
        neighbours = {p.cluster_b for p in found.pairs if not p.is_within}
        assert neighbours == expected and _SECOND in neighbours
        assert found.pairs[0].is_within and found.pairs[0].cluster_a == _FIRST
        distances = set(found.distances.values())
        assert distances == {0.0, 25.0}
        included = [p for p in found.pairs if p.included]
        assert [(p.cluster_a, p.cluster_b) for p in included] == [(_FIRST, _SECOND)]
        assert f'Cluster {_FIRST} and its {len(expected)} neighbours' in (
            cleanup.panel.duplicate_summary.text()
        )
        # Clicking a pair selects it, with the reference first: the list stays.
        row = [(p.cluster_a, p.cluster_b) for p in found.pairs].index((_FIRST, _SECOND))
        cleanup.panel.duplicate_table.cellClicked.emit(row, 1)
        supervisor.block()
        assert supervisor.selected == [_FIRST, _SECOND]
        assert len(cleanup.duplicates.pairs) == len(found.pairs)
        # A shorter distance leaves the clusters of the next channel out.
        cleanup.set_parameter('neighbour_distance', 10)
        assert set(cleanup.duplicates.distances.values()) == {0.0}
        # Switching the comparison in the panel compares the selected clusters.
        cleanup.panel.scope.setCurrentIndex(0)
        assert cleanup.mode == SELECTED
        assert len(cleanup.duplicates.pairs) == 3
    finally:
        gui.close()
        controller.close()


def test_synchronous_artifacts(qtbot, tempdir):
    controller, _, artifact_ids = _controller(tempdir)
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    cleanup = controller.spike_cleanup
    times = []

    @connect
    def on_select_time(sender, time):
        times.append(time)

    try:
        with qtbot.waitExposed(gui):
            gui.show()
        assert gui.list_views(TraceView)
        supervisor.select([_ARTIFACT[0]])
        supervisor.block()
        before = supervisor.clustering.spike_clusters.copy()
        amplitude = gui.list_views(AmplitudeView)[0]
        amplitude.amplitudes_type = 'template'
        amplitude.plot()

        cleanup.actions.get('Find synchronous artifacts').trigger()
        assert cleanup.is_active and cleanup.mode == SYNCHRONY
        panel = cleanup.panel
        assert panel.tabs.currentIndex() == 1
        found = cleanup.synchrony
        # The parts come from the channel positions, not from the shank numbers.
        assert found.n_parts == 4
        assert 'The probe has 4 parts more than 100 µm apart (2, 2, 2, 2 channels)' in (
            panel.synchrony_summary.text()
        )
        # All the spikes of the artifacts are flagged, with few others, and none of noise.
        flagged = cleanup.spike_ids
        assert np.all(np.isin(artifact_ids, flagged))
        assert len(flagged) < 2 * len(artifact_ids)
        groups = [supervisor.cluster_meta.get('group', c) for c in np.unique(before[flagged])]
        assert 'noise' not in groups
        assert 25 <= found.n_events < 50
        # The chance level is computed after the search, in the background.
        assert 'By chance: computing' in panel.synchrony_summary.text()
        qtbot.waitUntil(lambda: cleanup.expected_synchrony() is not None)
        n_events, n_spikes = cleanup.expected_synchrony()
        assert n_events < found.n_events / 2
        assert 'By chance: about' in panel.synchrony_summary.text()
        # The table lists the clusters with the most flagged spikes first.
        table = panel.synchrony_table
        counts = [int(table.item(i, 2).text()) for i in range(table.rowCount())]
        assert counts == sorted(counts, reverse=True) and counts[0] >= 25
        assert {int(table.item(i, 0).text()) for i in range(5)} == set(_ARTIFACT)
        assert sum(counts) == len(flagged)

        # The views draw the flagged spikes of the selected cluster.
        in_cluster = flagged[before[flagged] == _ARTIFACT[0]]
        np.testing.assert_array_equal(amplitude._split_preview_spike_ids, in_cluster)

        # Clicking a cluster of the table selects it.
        table.cellClicked.emit(1, 0)
        supervisor.block()
        assert supervisor.selected == [int(table.item(1, 0).text())]

        # The next event is shown in the Trace View, and its clusters are selected.
        panel.next_event.click()
        supervisor.block()
        first = flagged[found.events == 0]
        assert abs(times[-1] - np.mean(controller.model.spike_times[first])) < 1e-9
        assert set(supervisor.selected) == set(before[first].tolist())
        assert panel.event_label.text() == f'Event 1 of {found.n_events}'
        cleanup.actions.get('Next synchronous event').trigger()
        assert panel.event_label.text() == f'Event 2 of {found.n_events}'
        cleanup.actions.get('Previous synchronous event').trigger()
        cleanup.actions.get('Previous synchronous event').trigger()
        assert panel.event_label.text() == f'Event {found.n_events} of {found.n_events}'
        supervisor.block()

        # More parts than the artifacts span, or more spikes, find none of them.
        cleanup.set_parameter('min_parts', 4)
        assert np.mean(np.isin(artifact_ids, cleanup.spike_ids)) < 0.2
        cleanup.set_parameter('min_parts', 3)
        cleanup.set_parameter('min_spikes', 12)
        assert not len(cleanup.spike_ids)
        cleanup.set_parameter('min_spikes', 5)
        np.testing.assert_array_equal(cleanup.spike_ids, flagged)
        # With one part only, no event can span three.
        cleanup.set_parameter('min_separation', 1000)
        assert cleanup.synchrony.n_parts == 1
        assert not len(cleanup.spike_ids)
        assert 'No event can span 3 parts' in panel.synchrony_summary.text()
        cleanup.set_parameter('min_separation', 100)

        # With the box checked, only the spikes of the selected clusters would move.
        supervisor.select([_ARTIFACT[1]])
        supervisor.block()
        panel.selected_only.setChecked(True)
        in_cluster = flagged[before[flagged] == _ARTIFACT[1]]
        np.testing.assert_array_equal(cleanup.spike_ids, in_cluster)
        assert panel.apply.text() == f'Move {len(in_cluster)} spikes of 1 cluster to noise'
        panel.selected_only.setChecked(False)
        np.testing.assert_array_equal(cleanup.spike_ids, flagged)
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)

        # The flagged spikes of all clusters move to one noise cluster, as one undo step.
        n_undo = _undo_count(supervisor)
        cleanup.actions.get('Move coincident spikes to noise').trigger()
        supervisor.block()
        after = supervisor.clustering.spike_clusters.copy()
        noise_id = int(after[flagged[0]])
        np.testing.assert_array_equal(np.flatnonzero(after == noise_id), flagged)
        assert supervisor.cluster_meta.get('group', noise_id) == 'noise'
        assert _undo_count(supervisor) == n_undo + 1
        # The spikes of the new noise cluster are not flagged again.
        cleanup.update()
        assert not np.any(np.isin(flagged, cleanup.spike_ids))
        supervisor.undo()
        supervisor.block()
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)
        cleanup.update()
        np.testing.assert_array_equal(cleanup.spike_ids, flagged)

        # The outlier preview and the cleanup do not run together.
        supervisor.outlier_preview.enter()
        assert not cleanup.is_active
        if supervisor.outlier_preview.is_active:
            cleanup.find_synchronous_artifacts()
            assert cleanup.is_active and not supervisor.outlier_preview.is_active
    finally:
        unconnect(on_select_time)
        gui.close()
        controller.close()
    assert not cleanup.is_active and not cleanup._handlers


def test_spike_cleanup_state_and_limits(qtbot, tempdir):
    controller, _, _ = _controller(tempdir)
    supervisor = controller.supervisor
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    cleanup = controller.spike_cleanup
    try:
        assert cleanup.parameters['duplicate_window'] == 0.25
        assert cleanup.parameters['synchrony_window'] == 0.5
        # Values out of range are brought back to it.
        cleanup.set_parameter('duplicate_window', 100)
        assert cleanup.parameters['duplicate_window'] == 2.0
        cleanup.set_parameter('duplicate_window', 0.4)
        cleanup.set_parameter('min_parts', 4)
        # Without a selection there is nothing to compare, and nothing to move.
        supervisor.select([])
        supervisor.block()
        assert cleanup.find_double_counted_spikes()
        assert 'Select a cluster' in cleanup.panel.duplicate_summary.text()
        assert cleanup.move_to_noise() == 0
        cleanup.exit()
    finally:
        gui.close()
    assert gui.state['spike_cleanup']['duplicate_window'] == 0.4
    assert gui.state['spike_cleanup']['min_parts'] == 4

    # The parameters come back in the next session.
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    try:
        assert controller.spike_cleanup is not cleanup
        assert controller.spike_cleanup.parameters['duplicate_window'] == 0.4
        assert controller.spike_cleanup.parameters['min_parts'] == 4
    finally:
        gui.close()
        controller.close()


# ------------------------------------------------------------------------------
# Searches on another thread
# ------------------------------------------------------------------------------


class _Gate:
    """Make a function of the spike cleanup wait on its thread until `open()`."""

    def __init__(self, monkeypatch, name):
        self.n_calls = 0
        self._event = threading.Event()
        function = getattr(_spike_cleanup, name)

        def wait(*args, **kwargs):
            assert threading.current_thread() is not threading.main_thread()
            self.n_calls += 1
            self._event.wait(10)
            return function(*args, **kwargs)

        monkeypatch.setattr(_spike_cleanup, name, wait)

    def open(self):
        self._event.set()

    def close(self):
        self._event.clear()


def test_spike_cleanup_searches_in_the_background(qtbot, tempdir, monkeypatch):
    controller, _, _ = _controller(tempdir)
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    cleanup = controller.spike_cleanup
    gate = None
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([_FIRST, _SECOND])
        supervisor.block()
        amplitude = gui.list_views(AmplitudeView)[0]
        amplitude.amplitudes_type = 'template'
        amplitude.plot()
        before = supervisor.clustering.spike_clusters.copy()

        # The controller does not use other threads: these are the results to find.
        assert not cleanup._task.enable_threading
        assert cleanup.find_double_counted_spikes() and not cleanup.is_searching
        expected = cleanup.spike_ids.copy()
        n_pairs = len(cleanup.duplicates.pairs)
        cleanup.set_parameter('duplicate_window', 1.0)
        expected_1ms = cleanup.spike_ids.copy()
        assert len(expected) and not np.array_equal(expected, expected_1ms)
        cleanup.exit()

        cleanup._task.enable_threading = True
        gate = _Gate(monkeypatch, 'find_double_counted')
        assert cleanup.find_double_counted_spikes()
        panel = cleanup.panel
        qtbot.waitUntil(lambda: gate.n_calls == 1)

        def check_searching():
            # The panel says so and holds no number of an earlier search, and nothing is
            # orange, so there is nothing to move.
            assert cleanup.is_searching and cleanup.is_active
            assert panel.duplicate_summary.text() == 'Comparing the spikes of the clusters…'
            assert not panel.duplicate_table.isEnabled()
            assert panel.apply.text() == 'Searching…' and not panel.apply.isEnabled()
            assert cleanup.duplicates is None and not len(cleanup.spike_ids)
            assert not len(amplitude._split_preview_spike_ids)
            assert cleanup.move_to_noise() == 0
            assert 'still running' in gui.status_message
            np.testing.assert_array_equal(supervisor.clustering.spike_clusters, before)

        check_searching()
        assert panel.duplicate_table.rowCount() == 0
        assert 'smaller amplitude' in panel.duplicate_help.text()

        # A change of the window during the search replaces it: only the spikes of the last
        # window are ever shown.
        shown = []

        @connect(event='split_preview_changed', sender=cleanup)
        def on_split_preview_changed(sender, contains=None):
            shown.append(cleanup.spike_ids.copy())

        cleanup.set_parameter('duplicate_window', 0.25)
        gate.open()
        qtbot.waitUntil(lambda: not cleanup.is_searching)
        unconnect(on_split_preview_changed)
        assert gate.n_calls == 2
        np.testing.assert_array_equal(cleanup.spike_ids, expected)
        assert all(not len(ids) or np.array_equal(ids, expected) for ids in shown)
        np.testing.assert_array_equal(amplitude._split_preview_spike_ids, expected)
        assert panel.duplicate_table.isEnabled()
        assert panel.duplicate_table.rowCount() == n_pairs
        assert panel.apply.isEnabled() and f'{len(expected)} spikes' in panel.apply.text()

        # As soon as a slider moves, the spikes shown are not those of its window.
        gate.close()
        cleanup.set_parameter('duplicate_window', 1.0, delay=True)
        assert cleanup.is_searching and not panel.apply.isEnabled()
        assert cleanup.move_to_noise() == 0
        qtbot.waitUntil(lambda: gate.n_calls == 3)
        # The previous spikes do not stay in the views during a long search.
        qtbot.waitUntil(lambda: not len(amplitude._split_preview_spike_ids))
        check_searching()
        gate.open()
        qtbot.waitUntil(lambda: not cleanup.is_searching)
        np.testing.assert_array_equal(cleanup.spike_ids, expected_1ms)

        # Unchecking a pair keeps the pairs listed during the search, disabled.
        row = [p.is_within for p in cleanup.duplicates.pairs].index(False)
        assert panel.duplicate_table.item(row, 0).checkState() == 2
        gate.close()
        panel.duplicate_table.item(row, 0).setCheckState(0)
        qtbot.waitUntil(lambda: not panel.duplicate_table.isEnabled())
        assert panel.duplicate_table.rowCount() == n_pairs
        check_searching()
        gate.open()
        qtbot.waitUntil(lambda: not cleanup.is_searching)
        assert panel.duplicate_table.item(row, 0).checkState() == 0
        assert len(cleanup.spike_ids) < len(expected_1ms)

        # The clusters change during the search: its result, of clusters that do not exist
        # any more, is dropped, and the new clusters are searched.
        gate.close()
        n_calls = gate.n_calls
        cleanup.update()
        qtbot.waitUntil(lambda: gate.n_calls == n_calls + 1)
        supervisor.merge([_FIRST, _SECOND])
        supervisor.block()
        merged = supervisor.clustering.spike_clusters[expected[0]]
        assert cleanup.is_searching
        gate.open()
        qtbot.waitUntil(lambda: not cleanup.is_searching)
        clusters = {c for p in cleanup.duplicates.pairs for c in (p.cluster_a, p.cluster_b)}
        assert merged in clusters and clusters == set(supervisor.selected)
        # What is shown is what moves.
        moved = cleanup.spike_ids.copy()
        assert len(moved) and cleanup.move_to_noise() == len(moved)
        supervisor.block()
        after = supervisor.clustering.spike_clusters
        np.testing.assert_array_equal(np.flatnonzero(after == after[moved[0]]), moved)
        qtbot.waitUntil(lambda: not cleanup.is_searching)

        # Leaving during a search drops it.
        gate.close()
        n_calls = gate.n_calls
        cleanup.update()
        qtbot.waitUntil(lambda: gate.n_calls == n_calls + 1)
        cleanup.exit()
        assert not cleanup.is_searching
        gate.open()
        qtbot.waitUntil(lambda: cleanup._task._worker is None)
        assert cleanup.duplicates is None and not len(cleanup.spike_ids)
        assert not cleanup.is_active and not panel.isVisible()

        # Closing the GUI during a search too.
        gate.close()
        n_calls = gate.n_calls
        cleanup.find_double_counted_spikes()
        qtbot.waitUntil(lambda: gate.n_calls == n_calls + 1)
    finally:
        gui.close()
        if gate is not None:
            gate.open()
        qtbot.waitUntil(lambda: cleanup._task._worker is None)
        controller.close()
    assert cleanup.duplicates is None and cleanup.panel is None and not cleanup._handlers


def test_synchronous_artifacts_in_the_background(qtbot, tempdir, monkeypatch):
    controller, _, _ = _controller(tempdir)
    supervisor = controller.supervisor
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    cleanup = controller.spike_cleanup
    search = None
    try:
        supervisor.select([_ARTIFACT[0]])
        supervisor.block()
        cleanup.find_synchronous_artifacts()
        expected, events = cleanup.spike_ids.copy(), cleanup.synchrony.events.copy()
        qtbot.waitUntil(lambda: cleanup.expected_synchrony() is not None)
        chance = cleanup.expected_synchrony()
        first = expected[events == 0]
        clusters = set(supervisor.clustering.spike_clusters[first].tolist())
        cleanup.exit()

        cleanup._task.enable_threading = True
        search = _Gate(monkeypatch, 'find_synchrony')
        count = _Gate(monkeypatch, 'chance_synchrony')
        # The next event is shown when the search that it needs is done.
        cleanup.actions.get('Next synchronous event').trigger()
        panel = cleanup.panel
        assert cleanup.is_searching and cleanup.synchrony is None
        assert 'Searching the' in panel.synchrony_summary.text()
        assert not panel.next_event.isEnabled() and not panel.synchrony_table.isEnabled()
        assert supervisor.selected == [_ARTIFACT[0]]
        # The search covers all clusters: another selection does not start it again.
        qtbot.waitUntil(lambda: search.n_calls == 1)
        supervisor.select([_ARTIFACT[1]])
        supervisor.block()
        assert cleanup.is_searching
        search.open()
        qtbot.waitUntil(lambda: not cleanup.is_searching)
        assert search.n_calls == 1
        np.testing.assert_array_equal(cleanup.spike_ids, expected)
        supervisor.block()
        assert set(supervisor.selected) == clusters
        assert panel.event_label.text().startswith('Event 1 of')
        assert panel.next_event.isEnabled() and panel.synchrony_table.isEnabled()

        # The chance level is counted on the other thread as well. The spikes found can be
        # moved meanwhile.
        qtbot.waitUntil(lambda: count.n_calls == 1)
        assert not cleanup.is_searching and panel.apply.isEnabled()
        assert 'By chance: computing' in panel.synchrony_summary.text()
        # A new search stops the count, whose result is not added to the new one.
        cleanup.set_parameter('synchrony_window', 0.5)
        count.open()
        qtbot.waitUntil(lambda: cleanup.expected_synchrony() is not None)
        assert len(cleanup.synchrony.chance) == _spike_cleanup.N_SHUFFLES
        assert cleanup.expected_synchrony() == chance
        np.testing.assert_array_equal(cleanup.spike_ids, expected)

        # The merge preview shows clusters that do not exist: the spike cleanup leaves.
        supervisor.select([_ARTIFACT[0], _ARTIFACT[1]])
        supervisor.block()
        supervisor.merge_preview.enter()
        assert supervisor.merge_preview.is_active and not cleanup.is_active
        supervisor.merge_preview.exit()

        # A search that fails says so, and leaves nothing to move.
        def fail(*args, **kwargs):
            raise RuntimeError('no memory')

        monkeypatch.setattr(_spike_cleanup, 'find_synchrony', fail)
        cleanup.find_synchronous_artifacts()
        qtbot.waitUntil(lambda: not cleanup.is_searching)
        assert 'failed: no memory' in panel.synchrony_summary.text()
        assert cleanup.synchrony is None and not panel.apply.isEnabled()
        assert cleanup.move_to_noise() == 0
    finally:
        if search is not None:
            search.open()
            count.open()
        gui.close()
        controller.close()
