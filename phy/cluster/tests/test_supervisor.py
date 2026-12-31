"""Test GUI component."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

# from contextlib import contextmanager

import sys
from timeit import default_timer

import numpy as np
from numpy.testing import assert_array_equal as ae
from phylib.utils import Bunch, connect, emit, unconnect
from phylib.utils.event import _EVENT
from pytest import fixture, mark, raises

from phy.gui import GUI
from phy.gui.actions import _get_shortcut_string
from phy.gui.qt import (
    QAbstractItemView,
    QHeaderView,
    QKeySequence,
    QLabel,
    QStyle,
    Qt,
    QWidget,
    qInstallMessageHandler,
)
from phy.gui.tests.test_widgets import _assert, _wait_until_table_ready
from phy.gui.widgets import Barrier
from phy.utils.color import selected_cluster_color
from phy.utils.context import Context

from .. import supervisor as _supervisor
from .._propositions import (
    MergePropositionController,
    PropositionStatus,
    decode_curation_mapping,
)
from ..supervisor import (
    ActionCreator,
    ClusterView,
    MergeView,
    SimilarityView,
    Supervisor,
    TaskLogger,
)


def handler(msg_type, msg_log_context, msg_string):
    pass


qInstallMessageHandler(handler)


# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


@fixture
def gui(tempdir, qtbot):
    # NOTE: mock patch show box exec_
    _supervisor._show_box = lambda _: _

    gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
    gui.set_default_actions()
    with qtbot.waitExposed(gui):
        gui.show()
    yield gui
    qtbot.wait(5)
    gui.close()
    del gui
    qtbot.wait(5)


@fixture
def supervisor(qtbot, gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir):
    spike_clusters = np.repeat(cluster_ids, 2)

    s = Supervisor(
        spike_clusters,
        cluster_groups=cluster_groups,
        cluster_labels=cluster_labels,
        similarity=similarity,
        context=Context(tempdir),
        sort=('id', 'desc'),
    )
    s.attach(gui)
    b = Barrier()
    connect(b('cluster_view'), event='ready', sender=s.cluster_view)
    connect(b('similarity_view'), event='ready', sender=s.similarity_view)
    b.wait()
    return s


# ------------------------------------------------------------------------------
# Test tasks
# ------------------------------------------------------------------------------


@fixture
def tl():
    class MockClusterView:
        _selected = [0]

        def select(self, cl, callback=None, **kwargs):
            self._selected = cl
            callback({'selected': cl, 'next': cl[-1] + 1})

        def next(self, callback=None):
            callback({'selected': [self._selected[-1] + 1], 'next': self._selected[-1] + 2})

        def previous(self, callback=None):  # pragma: no cover
            callback({'selected': [self._selected[-1] - 1], 'next': self._selected[-1]})

    class MockSimilarityView(MockClusterView):
        pass

    class MockSupervisor:
        post_actions = None

        def merge(self, cluster_ids, to, callback=None):
            callback(Bunch(deleted=cluster_ids, added=[to]))

        def split(self, old_cluster_ids, new_cluster_ids, callback=None):
            callback(Bunch(deleted=old_cluster_ids, added=new_cluster_ids))

        def move(self, which, group, callback=None):
            callback(Bunch(metadata_changed=which, metadata_value=group))

        def undo(self, callback=None):
            callback(Bunch())

        def redo(self, callback=None):
            callback(Bunch())

        def fail(self):
            raise RuntimeError('task failed')

        def _select_after_merge(self, output, selection_before, **kwargs):
            self.post_actions = ('merge', output, selection_before, kwargs)

        def _select_after_split(self, output):
            self.post_actions = ('split', output)

        def _select_after_move(self, selection_before, cluster_ids, below_batch=None):
            self.post_actions = ('move', selection_before, cluster_ids)

    out = TaskLogger(MockClusterView(), MockSimilarityView(), MockSupervisor())

    return out


def test_task_logger_runs_callback_compatible_table_task(tl):
    tl.enqueue(tl.cluster_view, 'select', [0])
    tl.process()
    assert tl._history[-1][1] == 'select'
    assert tl._history[-1][-1] == {'selected': [0], 'next': 1}


def test_task_logger_delegates_merge_follow_up(tl):
    tl.enqueue(tl.supervisor, 'merge', [0, 100], 1000)
    tl.process()

    name, output, selection_before, kwargs = tl.supervisor.post_actions
    assert name == 'merge'
    assert output.added == [1000]
    assert selection_before is None
    assert kwargs['auto_select'] is False


def test_task_logger_delegates_split_follow_up(tl):
    tl.enqueue(tl.supervisor, 'split', [0, 100], [1000, 1001])
    tl.process()

    name, output = tl.supervisor.post_actions
    assert name == 'split'
    assert output.added == [1000, 1001]


def test_task_logger_delegates_move_follow_up(tl):
    tl.enqueue(tl.supervisor, 'move', [0], 'good')
    tl.process()

    assert tl.supervisor.post_actions == ('move', None, [0])


def test_task_logger_cleans_temporary_callback_and_queue_after_failure(tl):
    tl.enqueue(tl.supervisor, 'fail')
    with raises(RuntimeError, match='task failed'):
        tl.process()

    assert not tl._processing
    assert tl._queue == []
    history = list(tl._history)
    emit('cluster', tl.supervisor, Bunch())
    assert tl._history == history


def test_task_logger_completes_callback_task_once(tl):
    """A second call of the completion callback is ignored."""

    def merge(cluster_ids, to, callback=None):
        callback(Bunch(deleted=cluster_ids, added=[to]))
        callback(Bunch(deleted=cluster_ids, added=[to + 1]))

    tl.supervisor.merge = merge
    tl.enqueue(tl.supervisor, 'merge', [0, 100], 1000)
    tl.process()

    assert [task[1] for task in tl._history] == ['merge']
    assert tl.supervisor.post_actions[1].added == [1000]
    assert tl.has_finished()


def test_task_logger_completes_on_first_cluster_event_once(tl):
    """An action without callback completes on its first `cluster` event, and only once."""

    def move(which, group):
        emit('cluster', tl.supervisor, Bunch(metadata_changed=which, metadata_value=group))
        emit('cluster', tl.supervisor, Bunch(metadata_changed=[1], metadata_value=group))

    tl.supervisor.move = move
    tl.enqueue(tl.supervisor, 'move', [0], 'good')
    tl.process()

    assert [task[1] for task in tl._history] == ['move']
    assert tl.supervisor.post_actions == ('move', None, [0])
    assert tl.has_finished()


# ------------------------------------------------------------------------------
# Test cluster and similarity views
# ------------------------------------------------------------------------------


@fixture
def data():
    _data = [
        {
            'id': i,
            'n_spikes': 100 - 10 * i,
            'group': {2: 'noise', 3: 'noise', 5: 'mua', 8: 'good'}.get(i),
            'is_masked': i in (2, 3, 5),
        }
        for i in range(10)
    ]
    return _data


def test_cluster_view_filter_count(qtbot, gui):
    cv = ClusterView(gui, data=[{'id': i, 'n_spikes': i} for i in range(3)])
    _wait_until_table_ready(qtbot, cv)
    assert cv._count_label.text() == '3 of 3 clusters'
    cv.filter('n_spikes > 0')
    assert cv._count_label.text() == '2 of 3 clusters'
    cv.select([1])
    assert cv._count_label.text() == '2 of 3 clusters'
    cv.filter('n_spikes > 3')
    assert cv._count_label.text() == '0 of 3 clusters'
    cv.add([{'id': 4, 'n_spikes': 4}])
    assert cv._count_label.text() == '1 of 4 clusters'
    cv.add([{'id': 5, 'n_spikes': 1}])
    assert cv._count_label.text() == '1 of 5 clusters'
    cv.filter('')
    assert cv._count_label.text() == '5 of 5 clusters'
    cv.filter('n_spikes > 3')
    cv.change([{'id': 5, 'n_spikes': 6}])
    assert cv._count_label.text() == '2 of 5 clusters'
    cv.change([{'id': 5, 'n_spikes': 1}])
    assert cv._count_label.text() == '1 of 5 clusters'
    cv.remove([4])
    assert cv._count_label.text() == '0 of 4 clusters'
    cv.remove([0])
    assert cv._count_label.text() == '0 of 3 clusters'
    cv.remove_all()
    assert cv._count_label.text() == '0 of 0 clusters'


def test_cluster_view_1(qtbot, gui, data):
    cv = ClusterView(gui, data=data)
    _wait_until_table_ready(qtbot, cv)
    assert cv.debouncer.delay == 50

    cv.sort_by('n_spikes', 'asc')
    cv.select([1])
    qtbot.wait(10)
    assert cv.state == {
        'current_sort': ('n_spikes', 'asc'),
        'sort_keys': [('n_spikes', 'asc')],
        'selected': [1],
        'column_order': ['id', 'n_spikes'],
    }

    cv.set_state({'current_sort': ('id', 'desc'), 'selected': [2]})
    assert cv.state == {
        'current_sort': ('id', 'desc'),
        'sort_keys': [('id', 'desc')],
        'selected': [2],
        'column_order': ['id', 'n_spikes'],
    }


def test_cluster_view_state_holds_every_sort_key(qtbot, gui):
    # Spike counts tie in pairs, so the order within a pair comes from the shank.
    data = [
        {'id': i, 'n_spikes': n_spikes, 'shank': shank}
        for i, (n_spikes, shank) in enumerate([(5, 1), (5, 0), (3, 0), (3, 1)])
    ]
    cv = ClusterView(gui, data=data, columns=['n_spikes', 'shank'])
    _wait_until_table_ready(qtbot, cv)

    cv.sort_by('shank', 'asc')
    cv.sort_by('n_spikes', 'desc')
    assert cv.state['current_sort'] == ('n_spikes', 'desc')
    assert cv.state['sort_keys'] == [('n_spikes', 'desc'), ('shank', 'asc')]
    _assert(cv.get_ids, [1, 0, 2, 3])

    # State reloaded from JSON holds lists.
    cv.set_state(
        {'current_sort': ['shank', 'desc'], 'sort_keys': [['shank', 'desc'], ['id', 'asc']]}
    )
    assert cv.sort_keys == [('shank', 'desc'), ('id', 'asc')]
    _assert(cv.get_ids, [0, 3, 1, 2])

    # An older phy version updates only `current_sort` and leaves `sort_keys` stale.
    cv.set_state({'current_sort': ['n_spikes', 'asc'], 'sort_keys': [['shank', 'desc']]})
    assert cv.sort_keys == [('n_spikes', 'asc')]

    cv.close()


def test_cluster_view_plain_right_click_reports_unselected_row_without_selecting_it(
    qtbot, gui, data
):
    cv = ClusterView(gui, data=data)
    _wait_until_table_ready(qtbot, cv)
    cv.select([1])
    qtbot.wait(10)

    clicked = []

    @connect(sender=cv)
    def on_row_right_click(sender, cluster_id):
        clicked.append(cluster_id)

    index = cv._proxy_index_for_id(2)
    pos = cv.table_view.visualRect(index).center()
    qtbot.mouseClick(cv.table_view.viewport(), Qt.RightButton, pos=pos)

    assert clicked == [2]
    assert cv.get_selected_ids() == [1]

    unconnect(on_row_right_click)


def test_cluster_view_formats_spike_counts(qtbot, gui):
    cv = ClusterView(gui, data=[{'id': 1, 'n_spikes': 1234567}])
    _wait_until_table_ready(qtbot, cv)

    index = cv._proxy.index(0, cv.columns.index('n_spikes'))
    assert index.data(Qt.DisplayRole) == '1,234,567'
    assert index.data(Qt.EditRole) == 1234567


def test_cluster_view_formats_multiple_values(qtbot, gui):
    cv = ClusterView(
        gui,
        data=[{'id': 1, 'n_spikes': 10, 'tags': ['tag_a', 'tag_b']}],
        columns=['tags'],
    )
    _wait_until_table_ready(qtbot, cv)

    index = cv._proxy.index(0, cv.columns.index('tags'))
    assert index.data(Qt.DisplayRole) == 'tag_a, tag_b'


def test_similarity_view_1(qtbot, gui):
    sv = SimilarityView(gui)
    _wait_until_table_ready(qtbot, sv)
    assert sv.debouncer.delay == 50

    @connect(sender=sv)
    def on_request_similar_clusters(sender, cluster_id):
        if cluster_id == 5:
            return [
                {'id': 105, 'n_spikes': int('9' * 100), 'similarity': 0.9},
                {'id': 115, 'n_spikes': int('8' * 90), 'similarity': 0.8},
                {'id': 107, 'n_spikes': int('7' * 80), 'similarity': 0.7},
            ]
        return [
            {'id': id, 'n_spikes': n_spikes, 'similarity': similarity}
            for id, n_spikes, similarity in (
                (106, 3, 0.3),
                (116, 2, 0.2),
                (108, 1, 0.1),
            )
        ]

    header = sv.table_view.horizontalHeader()
    vertical_header = sv.table_view.verticalHeader()
    header_only_widths = [header.sectionSize(i) for i in range(header.count())]

    sv.reset([5])
    qtbot.wait(1)
    _assert(sv.get_ids, [105, 115, 107])
    fitted_widths = [header.sectionSize(i) for i in range(header.count())]
    resize_modes = [header.sectionResizeMode(i) for i in range(header.count())]
    row_heights = [vertical_header.sectionSize(i) for i in range(3)]
    assert any(after > before for before, after in zip(header_only_widths, fitted_widths))
    assert resize_modes == [QHeaderView.Interactive] * header.count()

    sv.reset([6])
    qtbot.wait(1)
    _assert(sv.get_ids, [106, 116, 108])
    assert [header.sectionSize(i) for i in range(header.count())] == fitted_widths
    assert [header.sectionResizeMode(i) for i in range(header.count())] == resize_modes
    assert [vertical_header.sectionSize(i) for i in range(3)] == row_heights

    unconnect(on_request_similar_clusters)
    sv.reset([7])
    qtbot.wait(1)
    _assert(sv.get_ids, [])
    assert [header.sectionSize(i) for i in range(header.count())] == fitted_widths
    assert [header.sectionResizeMode(i) for i in range(header.count())] == resize_modes


def test_cluster_view_extra_columns(qtbot, gui, data):
    for cl in data:
        cl['my_metrics'] = cl['id'] * 1000

    cv = ClusterView(gui, data=data, columns=['id', 'n_spikes', 'my_metrics'])
    _wait_until_table_ready(qtbot, cv)


# ------------------------------------------------------------------------------
# Test ActionCreator
# ------------------------------------------------------------------------------


def test_action_creator_1(qtbot, gui):
    ac = ActionCreator()
    ac.attach(gui)
    gui.show()


# ------------------------------------------------------------------------------
# Test GUI component
# ------------------------------------------------------------------------------


def _select(supervisor, cluster_ids, similar=None):
    supervisor.task_logger.enqueue(supervisor.cluster_view, 'select', cluster_ids)
    if similar is not None:
        supervisor.task_logger.enqueue(supervisor.similarity_view, 'select', similar)
    supervisor.task_logger.process()
    supervisor.block()
    supervisor.task_logger.show_history()
    assert supervisor.selected_clusters == cluster_ids
    assert supervisor.selected_similar == (similar or [])


def _assert_selected(supervisor, sel):
    assert supervisor.selected == sel


def test_select(qtbot, supervisor):
    _select(supervisor, [30], [20])
    _assert_selected(supervisor, [30, 20])
    assert supervisor.selection.state.cluster_ids == (30,)
    assert supervisor.selection.state.similar_ids == (20,)
    assert supervisor.selection.state.reference_id == 30
    assert supervisor.selection.state.presentation_order == (30, 20)


def test_supervisor_selection_is_independent_from_task_log(supervisor):
    _select(supervisor, [30], [20])

    supervisor.task_logger._history.clear()

    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == [20]
    assert supervisor.selected == [30, 20]


def test_supervisor_merge_mode_lifecycle_restores_entry_state(supervisor):
    _select(supervisor, [10, 30], [20, 11])
    entry = supervisor.selection.snapshot()
    supervisor.cluster_view.filter('id >= 10')
    supervisor.similarity_view.filter('id >= 1')
    context = supervisor._workflow_context()
    events = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids):
        events.append(cluster_ids)

    state = supervisor.toggle_merge_mode()

    assert state.is_merge_mode
    assert supervisor.selected_merge == [10, 30, 20, 11]
    assert supervisor.selected_clusters == []
    assert supervisor.selected_similar == []
    assert supervisor.selected == [10, 30, 20, 11]
    assert isinstance(supervisor.merge_view, MergeView)
    assert supervisor.merge_view.get_ids() == [10, 30, 20, 11]
    assert supervisor.merge_view.dock.get_widget('cancel_merge_mode') is not None
    assert supervisor.cluster_view.isEnabled()
    assert supervisor.cluster_view._interaction_blocked
    assert supervisor.cluster_view._interaction_overlay.isVisible()
    assert 'Press V' in supervisor.cluster_view._interaction_overlay.text()
    assert events == []

    supervisor.similarity_view.filter('id < 20')
    merge_view = supervisor.merge_view
    supervisor.toggle_merge_mode()

    assert supervisor.selection.state == entry
    assert supervisor.merge_view is merge_view
    assert merge_view in supervisor.gui.views
    assert merge_view.dock.isHidden()
    assert supervisor.cluster_view.isEnabled()
    assert not supervisor.cluster_view._interaction_blocked
    assert supervisor._workflow_context() == context
    assert events == []
    unconnect(on_select)


def test_closing_merge_view_restores_original_table_rows(qtbot, supervisor):
    _select(supervisor, [10, 30], [20, 11])
    cluster_rows = supervisor.cluster_view.get_ids()
    similarity_rows = supervisor.similarity_view.get_ids()

    supervisor.toggle_merge_mode()
    assert 20 not in supervisor.similarity_view.get_ids()
    assert 11 not in supervisor.similarity_view.get_ids()
    merge_view = supervisor.merge_view

    supervisor.merge_view.dock.close()
    qtbot.wait(10)

    assert not supervisor.selection.state.is_merge_mode
    assert supervisor.merge_view is merge_view
    assert merge_view in supervisor.gui.views
    assert merge_view.dock.isHidden()
    assert supervisor.cluster_view.get_ids() == cluster_rows
    assert supervisor.similarity_view.get_ids() == similarity_rows
    assert supervisor.cluster_view.get_selected_ids() == [10, 30]
    assert supervisor.similarity_view.get_selected_ids() == [20, 11]


def test_supervisor_merge_view_opens_below_cluster_and_restores_position(qtbot, supervisor):
    _select(supervisor, [30], [20])

    supervisor.toggle_merge_mode()
    qtbot.wait(10)
    merge_view = supervisor.merge_view
    merge_dock = merge_view.dock
    cluster_rect = supervisor.cluster_view.dock.geometry()
    merge_rect = merge_dock.geometry()
    assert merge_rect.top() >= cluster_rect.bottom()

    supervisor.merge_view.dock.setFloating(True)
    supervisor.merge_view.dock.move(70, 80)
    supervisor.merge_view.dock.resize(240, 180)
    qtbot.wait(10)
    floating_position = supervisor.merge_view.dock.pos()
    floating_size = supervisor.merge_view.dock.size()

    supervisor.toggle_merge_mode()
    supervisor.toggle_merge_mode()
    qtbot.wait(10)

    assert supervisor.merge_view is merge_view
    assert supervisor.merge_view.dock is merge_dock
    assert supervisor.merge_view.dock.isFloating()
    assert supervisor.merge_view.dock.pos() == floating_position
    assert supervisor.merge_view.dock.size() == floating_size


def test_supervisor_merge_view_restores_docked_extent(qtbot, supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    dock = supervisor.merge_view.dock
    supervisor.gui.resizeDocks((dock,), (210,), Qt.Horizontal)
    supervisor.gui.resizeDocks((dock,), (160,), Qt.Vertical)
    qtbot.wait(10)
    docked_size = dock.size()

    supervisor.toggle_merge_mode()
    supervisor.toggle_merge_mode()
    qtbot.wait(10)

    assert not dock.isFloating()
    assert dock.size() == docked_size


def test_supervisor_merge_view_does_not_widen_its_column(qtbot, supervisor):
    # Cluster View and Similarity View share the left area side by side, so a wider
    # Cluster View column would shrink Similarity View. The column is narrower than the
    # full Cancel Merge Mode button.
    gui = supervisor.gui
    # Tall enough for both toolbar rows above Cluster View and Merge View, so that the
    # window keeps its size when Merge View opens.
    gui.resize(gui.width(), 600)
    cluster_dock, similarity_dock = supervisor.cluster_view.dock, supervisor.similarity_view.dock
    # The space between two docks depends on the style of the platform.
    separator = gui.style().pixelMetric(QStyle.PM_DockWidgetSeparatorExtent, None, gui)
    widths = (200, gui.width() - 200 - separator)
    gui.resizeDocks((cluster_dock, similarity_dock), widths, Qt.Horizontal)
    _select(supervisor, [30], [20])
    qtbot.wait(10)
    cluster_rect = cluster_dock.geometry()
    assert cluster_rect.width() == 200
    similarity_rect = supervisor.similarity_view.dock.geometry()

    supervisor.toggle_merge_mode()
    qtbot.wait(10)

    merge_rect = supervisor.merge_view.dock.geometry()
    assert merge_rect.top() > cluster_rect.top()
    assert (merge_rect.left(), merge_rect.width()) == (cluster_rect.left(), cluster_rect.width())
    assert supervisor.cluster_view.dock.width() == cluster_rect.width()
    assert supervisor.similarity_view.dock.geometry() == similarity_rect


def test_supervisor_merge_view_cancel_restores_column_heights(qtbot, supervisor):
    class ColumnView(QWidget):
        pass

    gui = supervisor.gui
    gui.resize(500, 800)
    extra = ColumnView()
    gui.add_view(extra, position='left')
    gui.splitDockWidget(supervisor.cluster_view.dock, extra.dock, Qt.Vertical)
    qtbot.wait(10)
    # A short dock that Merge View squeezes to its minimum height, so that Qt alone would
    # not give it back its height.
    gui.resizeDocks((extra.dock,), (extra.dock.minimumSizeHint().height() + 20,), Qt.Vertical)
    _select(supervisor, [30], [20])
    qtbot.wait(10)
    heights = (supervisor.cluster_view.dock.height(), extra.dock.height())

    for _ in range(2):
        supervisor.toggle_merge_mode()
        qtbot.wait(10)
        assert supervisor.cluster_view.dock.height() < heights[0]
        supervisor.toggle_merge_mode()
        qtbot.wait(10)
        assert (supervisor.cluster_view.dock.height(), extra.dock.height()) == heights


def test_supervisor_merge_view_keeps_column_width_set_in_normal_mode(qtbot, supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    qtbot.wait(10)
    supervisor.toggle_merge_mode()
    qtbot.wait(10)
    # Widen Similarity View, and so narrow the Cluster View column, while Merge View is hidden.
    similarity_dock = supervisor.similarity_view.dock
    supervisor.gui.resizeDocks((similarity_dock,), (similarity_dock.width() + 40,), Qt.Horizontal)
    qtbot.wait(10)
    cluster_width = supervisor.cluster_view.dock.width()
    similarity_rect = similarity_dock.geometry()

    supervisor.toggle_merge_mode()
    qtbot.wait(10)

    assert supervisor.merge_view.dock.width() == cluster_width
    assert supervisor.cluster_view.dock.width() == cluster_width
    assert similarity_dock.geometry() == similarity_rect


def test_merge_view_header_has_no_sort_affordance(supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    view = supervisor.merge_view
    header = view.table_view.horizontalHeader()
    ids = view.get_ids()

    assert not header.isSortIndicatorShown()
    assert not header.sectionsClickable()
    assert header.sectionsMovable()
    view._on_header_clicked(0)

    assert view.get_ids() == ids
    assert view._current_sort is None


def test_supervisor_merge_candidate_interactions_follow_visible_role_order(supervisor):
    _select(supervisor, [10, 30], [20])
    supervisor.toggle_merge_mode()
    candidate = supervisor.similarity_view.get_ids()[0]
    events = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids):
        events.append(cluster_ids)

    supervisor.similarity_view.select([candidate])
    supervisor.block()
    assert events == [[10, 30, 20, candidate]]
    colors_before = {
        cluster_id: supervisor.merge_view._selected_color_index(cluster_id)
        for cluster_id in supervisor.selected
    }
    events.clear()

    supervisor.add_to_merge((candidate,))
    assert supervisor.selected_merge == [10, 30, 20, candidate]
    assert supervisor.selected_similar == []
    assert events == []

    supervisor.remove_from_merge(30)
    assert supervisor.selected_merge == [10, 20, candidate]
    assert supervisor.selected_similar == [30]
    assert supervisor.selected == [10, 20, candidate, 30]
    assert events == [[10, 20, candidate, 30]]
    assert supervisor.similarity_view._selected_color_index(30) == colors_before[30]
    events.clear()

    supervisor.reorder_merge((candidate,), 1)
    assert supervisor.selected_merge == [10, candidate, 20]
    assert supervisor.selected == [10, candidate, 20, 30]
    assert events == [[10, candidate, 20, 30]]
    assert {
        cluster_id: (
            supervisor.merge_view._selected_color_index(cluster_id)
            if cluster_id in supervisor.selected_merge
            else supervisor.similarity_view._selected_color_index(cluster_id)
        )
        for cluster_id in supervisor.selected
    } == colors_before
    unconnect(on_select)


def test_merge_reference_drag_preserves_identity_palette_and_candidate_context(supervisor):
    _select(supervisor, [30], [20, 11])
    entry = supervisor.selection.snapshot()
    supervisor.toggle_merge_mode()
    view = supervisor.merge_view
    similarity = supervisor.similarity_view
    colors = dict(supervisor.selection_color_indices)
    candidates = similarity.get_ids()
    rows = similarity._model._rows
    assert view._drag_ids_for_index(view._proxy_index_for_id(30)) == (30,)

    view.emit_cluster_drop(view, (30,), 3)

    assert supervisor.selected_merge == [20, 11, 30]
    assert supervisor.selected == [20, 11, 30]
    assert supervisor.selection.state.reference_id == 30
    assert dict(supervisor.selection_color_indices) == colors
    assert similarity.get_ids() == candidates
    assert similarity._model._rows is rows
    candidate = similarity.get_navigable_ids()[0]
    view.emit_cluster_drop(similarity, (candidate,), 0)
    assert supervisor.selected_merge == [candidate, 20, 11, 30]
    assert supervisor.selection.state.reference_id == 30
    assert supervisor.selection_color_indices[30] == 0
    supervisor.remove_from_merge(20)
    assert supervisor.selection.state.reference_id == 30
    supervisor.deselect_from_merge((11,))
    assert supervisor.selection.state.reference_id == 30
    supervisor.toggle_merge_mode()
    assert supervisor.selection.state is entry


def test_moved_blue_reference_merge_undo_restores_row_order_and_palette(supervisor):
    _select(supervisor, [30], [20, 11])
    before = supervisor.clustering.spike_clusters.copy()
    supervisor.toggle_merge_mode()
    supervisor.merge_view.emit_cluster_drop(supervisor.merge_view, (30,), 3)
    staged = supervisor.selection.snapshot()
    assert staged.merge_ids == (20, 11, 30)
    supervisor.actions.merge()
    supervisor.block()
    merged = supervisor.clustering.spike_clusters.copy()
    supervisor.undo()
    supervisor.block()
    ae(supervisor.clustering.spike_clusters, before)
    assert supervisor.selection.state == staged
    assert supervisor.merge_view.get_ids() == [20, 11, 30]
    assert supervisor.selection_color_indices[30] == 0
    supervisor.redo()
    supervisor.block()
    ae(supervisor.clustering.spike_clusters, merged)
    assert not supervisor.selection.state.is_merge_mode


def test_merge_backspace_removes_similarity_tail_without_recoloring_merge(supervisor):
    _select(supervisor, [10, 30], [20])
    supervisor.toggle_merge_mode()
    candidate = supervisor.similarity_view.get_ids()[0]
    supervisor.similarity_view.select([candidate])
    supervisor.block()
    colors_before = {
        cluster_id: supervisor.merge_view._selected_color_index(cluster_id)
        for cluster_id in supervisor.selected_merge
    }

    supervisor.select_actions.unselect_similar()
    supervisor.block()

    assert supervisor.selected == supervisor.selected_merge
    assert supervisor.selected_similar == []
    assert {
        cluster_id: supervisor.merge_view._selected_color_index(cluster_id)
        for cluster_id in supervisor.selected_merge
    } == colors_before


def test_supervisor_merge_drag_drop_intents(supervisor):
    _select(supervisor, [10, 30], [20])
    supervisor.toggle_merge_mode()
    candidate = supervisor.similarity_view.get_ids()[0]
    assert supervisor.merge_view.table_view.acceptDrops()
    assert supervisor.similarity_view.table_view.acceptDrops()
    assert not supervisor.cluster_view.table_view.acceptDrops()
    assert supervisor.merge_view.table_view.selectionMode() == QAbstractItemView.SingleSelection
    movable = supervisor.merge_view._proxy_index_for_id(30)
    supervisor.merge_view.table_view.setCurrentIndex(movable)
    assert supervisor.merge_view._drag_ids_for_index(movable) == (30,)
    reference = supervisor.merge_view._proxy_index_for_id(10)
    assert supervisor.merge_view._drag_ids_for_index(reference) == (10,)

    supervisor.merge_view.emit_cluster_drop(supervisor.similarity_view, (candidate,), 1)
    assert supervisor.selected_merge == [10, candidate, 30, 20]

    supervisor.merge_view.emit_cluster_drop(supervisor.merge_view, (20,), 1)
    assert supervisor.selected_merge == [10, 20, candidate, 30]

    supervisor.similarity_view.emit_cluster_drop(supervisor.merge_view, (candidate,), 0)
    assert supervisor.selected_merge == [10, 20, 30]
    assert supervisor.selected_similar == [candidate]

    supervisor.toggle_merge_mode()
    assert not supervisor.similarity_view.table_view.dragEnabled()


def test_supervisor_plain_right_click_transfers_in_both_modes(qtbot, supervisor):
    _select(supervisor, [10, 30], [20])
    candidate = next(
        cluster_id
        for cluster_id in supervisor.similarity_view.get_ids()
        if cluster_id not in supervisor.selected_similar
    )
    index = supervisor.similarity_view._proxy_index_for_id(candidate)
    pos = supervisor.similarity_view.table_view.visualRect(index).center()
    qtbot.mouseClick(
        supervisor.similarity_view.table_view.viewport(),
        Qt.RightButton,
        pos=pos,
    )
    supervisor.block()
    assert candidate in supervisor.selected_clusters
    assert candidate not in supervisor.selected_similar

    cluster_candidate = next(
        cluster_id
        for cluster_id in supervisor.cluster_view.get_ids()
        if cluster_id not in supervisor.selected
    )
    index = supervisor.cluster_view._proxy_index_for_id(cluster_candidate)
    pos = supervisor.cluster_view.table_view.visualRect(index).center()
    qtbot.mouseClick(supervisor.cluster_view.table_view.viewport(), Qt.RightButton, pos=pos)
    supervisor.block()
    assert cluster_candidate in supervisor.selected_similar

    supervisor.toggle_merge_mode()
    next_candidate = next(
        cluster_id
        for cluster_id in supervisor.similarity_view.get_ids()
        if cluster_id not in supervisor.selected_similar
    )
    index = supervisor.similarity_view._proxy_index_for_id(next_candidate)
    pos = supervisor.similarity_view.table_view.visualRect(index).center()

    qtbot.mouseClick(
        supervisor.similarity_view.table_view.viewport(),
        Qt.RightButton,
        pos=pos,
    )
    supervisor.block()
    assert next_candidate in supervisor.selected_merge

    supervisor._transfer_row_on_right_click(supervisor.merge_view, next_candidate)
    supervisor.block()
    assert next_candidate not in supervisor.selected_merge
    assert next_candidate in supervisor.selected_similar


def test_supervisor_reference_transfer_promotes_and_recomputes(qtbot, supervisor):
    _select(supervisor, [10, 30], [20])
    supervisor.toggle_merge_mode()

    index = supervisor.merge_view._proxy_index_for_id(10)
    pos = supervisor.merge_view.table_view.visualRect(index).center()
    qtbot.mouseClick(supervisor.merge_view.table_view.viewport(), Qt.RightButton, pos=pos)
    supervisor.block()

    assert supervisor.selected_merge == [30, 20]
    assert supervisor.selected_similar == [10]
    assert supervisor.selection.state.reference_id == 30
    assert supervisor.merge_view._selected_color_index(30) == 0
    assert 10 in supervisor.similarity_view.get_ids()


def test_closing_merge_view_cancels_mode(supervisor):
    _select(supervisor, [30], [20])
    entry = supervisor.selection.snapshot()
    supervisor.toggle_merge_mode()
    merge_view = supervisor.merge_view

    merge_view.dock.close()

    assert supervisor.selection.state == entry
    assert supervisor.merge_view is merge_view
    assert merge_view in supervisor.gui.views
    assert merge_view.dock.isHidden()
    assert supervisor.cluster_view.isEnabled()


def test_merge_mode_action_and_cancel_control(supervisor):
    _select(supervisor, [30], [20])

    supervisor.select_actions.toggle_merge_mode()
    supervisor.block()
    assert supervisor.selection.state.is_merge_mode
    merge_view = supervisor.merge_view

    supervisor.merge_view.dock.get_widget('cancel_merge_mode').click()
    supervisor.block()
    assert not supervisor.selection.state.is_merge_mode
    assert supervisor.merge_view is merge_view
    assert merge_view.dock.isHidden()


def test_merge_mode_rejects_cluster_mutations(supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    state = supervisor.selection.state

    supervisor.select([10])
    supervisor.split([0, 1])
    supervisor.label('group', 'noise', [30])
    supervisor.sort('id')
    supervisor.filter('id > 0')
    supervisor.first()
    supervisor.next_best()
    supervisor.merge([30, 20, 10])

    assert supervisor.selection.state is state
    assert set(supervisor.clustering.cluster_ids) >= {30, 20}


def test_merge_mode_next_navigates_similarity_not_cluster(supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    before = supervisor.selection.state

    supervisor.next()
    supervisor.block()

    assert supervisor.selection.state.is_merge_mode
    assert supervisor.selection.state.merge is before.merge
    assert supervisor.selected_clusters == []
    assert len(supervisor.selected_similar) == 1
    first_candidate = supervisor.selected_similar[0]
    first_colors = dict(supervisor.selection_color_indices)

    supervisor.next()
    supervisor.block()

    assert {
        cluster_id: supervisor.selection_color_indices[cluster_id] for cluster_id in first_colors
    } == first_colors
    assert supervisor.selected_similar != [first_candidate]


def test_merge_mode_merge_undo_redo_restores_workspace(supervisor):
    _select(supervisor, [30], [20])
    assignments_before = supervisor.clustering.spike_clusters.copy()
    supervisor.toggle_merge_mode()
    candidate = supervisor.similarity_view.get_ids()[0]
    supervisor.similarity_view.select([candidate])
    supervisor.block()
    merge_before = supervisor.selection.snapshot()
    colors_before = {
        cluster_id: (
            supervisor.merge_view._selected_color_index(cluster_id)
            if cluster_id in supervisor.selected_merge
            else supervisor.similarity_view._selected_color_index(cluster_id)
        )
        for cluster_id in supervisor.selected
    }

    up = supervisor.merge()
    supervisor.block()

    merged_id = up.added[0]
    assert not supervisor.selection.state.is_merge_mode
    assert supervisor.selected_merge == []
    assert supervisor.selected_clusters == [merged_id]
    assert supervisor.selected_similar == []
    assert supervisor.selected == [merged_id]
    merge_view = supervisor.merge_view
    assert merge_view is not None
    assert merge_view.dock.isHidden()
    assert supervisor.actions.get('undo').isEnabled()
    assert set(up.deleted) == {30, 20, candidate}
    assignments_after = supervisor.clustering.spike_clusters.copy()
    events = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids):
        events.append(cluster_ids)

    supervisor.undo()
    supervisor.block()

    ae(supervisor.clustering.spike_clusters, assignments_before)
    assert supervisor.selection.state == merge_before
    assert supervisor.selected_merge == [30, 20]
    assert supervisor.selected_similar == [candidate]
    assert supervisor.merge_view is merge_view
    assert not merge_view.dock.isHidden()
    assert merge_view.dock.get_widget('cancel_merge_mode').text() == 'Cancel Merge Mode'
    assert supervisor.actions.get('redo').isEnabled()
    assert events[-1] == list(merge_before.presentation_order)
    assert dict(supervisor.selection_color_indices) == dict(merge_before.color_indices)
    assert {
        cluster_id: (
            supervisor.merge_view._selected_color_index(cluster_id)
            if cluster_id in supervisor.selected_merge
            else supervisor.similarity_view._selected_color_index(cluster_id)
        )
        for cluster_id in supervisor.selected
    } == colors_before

    supervisor.redo()
    supervisor.block()

    ae(supervisor.clustering.spike_clusters, assignments_after)
    assert not supervisor.selection.state.is_merge_mode
    assert supervisor.selected_merge == []
    assert supervisor.selected_clusters == [merged_id]
    assert supervisor.selected == [merged_id]
    assert supervisor.merge_view is merge_view
    assert merge_view.dock.isHidden()
    assert supervisor.actions.get('undo').isEnabled()
    assert events[-1] == [merged_id]
    unconnect(on_select)


def test_merge_mode_merge_includes_filtered_selected_similarity(supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    candidate = supervisor.similarity_view.get_ids()[0]
    supervisor.similarity_view.select([candidate])
    supervisor.block()
    supervisor.similarity_view.filter(f'id != {candidate}')

    assert supervisor.selected_similar == [candidate]
    assert candidate not in supervisor.similarity_view.get_selected_ids()

    up = supervisor.merge()
    supervisor.block()

    assert set(up.deleted) == {30, 20, candidate}


def test_manual_merge_returns_to_visible_cluster_for_quality_assignment(monkeypatch, supervisor):
    _select(supervisor, [30], [20])
    supervisor.cluster_view.sort_by('id', 'asc')
    supervisor.cluster_view.filter('id >= 0')
    scrolled = []
    monkeypatch.setattr(
        supervisor.cluster_view,
        'scroll_to',
        lambda cluster_id, center: scrolled.append((cluster_id, center)),
    )
    supervisor.toggle_merge_mode()
    merged_id = supervisor.merge().added[0]
    supervisor.block()

    assert supervisor.cluster_view.filter_edit.text() == ''
    assert supervisor.cluster_view._current_sort == ('id', 'asc')
    assert scrolled == [(merged_id, True)]
    supervisor.move('good', 'all')

    assert not supervisor.selection.state.is_merge_mode
    assert supervisor.selected == [merged_id]
    assert supervisor.cluster_meta.get('group', merged_id) == 'good'


def test_merge_and_split_keep_the_cluster_view_order_of_tied_rows(supervisor):
    view = supervisor.cluster_view
    view.set_sort_keys([('id', 'desc')])
    # Every cluster has two spikes, so the rows tie and keep the order of the id sort.
    view.set_sort_keys([('n_spikes', 'asc')])
    assert view.get_ids() == [30, 20, 11, 10, 2, 1, 0]

    _select(supervisor, [11], [2])
    merged = supervisor.merge().added[0]
    supervisor.block()
    assert view.get_ids() == [30, 20, 10, 1, 0, merged]

    _select(supervisor, [30])
    up = supervisor.split([12])
    supervisor.block()
    ids = view.get_ids()
    assert sorted(ids[:2]) == sorted(up.added)
    assert ids[2:] == [20, 10, 1, 0, merged]
    assert view.sort_keys == [('n_spikes', 'asc')]


def test_manual_merge_supports_explicit_chained_merge_and_direct_undo(supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    first_id = supervisor.merge().added[0]
    supervisor.block()
    candidate = supervisor.similarity_view.get_ids()[0]
    supervisor.toggle_merge_mode()
    supervisor.similarity_view.select([candidate])
    supervisor.block()
    before_second = supervisor.selection.snapshot()

    second = supervisor.merge()
    supervisor.block()

    second_id = second.added[0]
    assert set(second.deleted) == {first_id, candidate}
    assert supervisor.selected_clusters == [second_id]
    assert supervisor.selected_merge == []

    supervisor.undo()
    supervisor.block()

    assert supervisor.selection.state == before_second
    assert supervisor.selected_merge == [first_id]
    assert supervisor.selected_similar == [candidate]


def test_manual_merge_supports_action_dragged_explicit_chained_merge(supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    supervisor.action_creator.edit_actions.get('merge').trigger()
    supervisor.block()
    first_id = supervisor.selected_clusters[0]
    assert not supervisor.selection.state.is_merge_mode
    supervisor.toggle_merge_mode()
    candidate = supervisor.similarity_view.get_ids()[0]

    supervisor.merge_view.emit_cluster_drop(supervisor.similarity_view, (candidate,), 1)

    assert supervisor.selected_merge == [first_id, candidate]
    assert supervisor.selected_similar == []

    supervisor.action_creator.edit_actions.get('merge').trigger()
    supervisor.block()

    assert first_id not in supervisor.clustering.cluster_ids
    assert candidate not in supervisor.clustering.cluster_ids
    assert len(supervisor.selected_clusters) == 1
    assert supervisor.selected_merge == []


def test_uncommitted_merge_workspace_does_not_undo_prior_action(supervisor):
    _select(supervisor, [30], [20])
    supervisor.merge()
    supervisor.block()
    merged_selection = supervisor.selection.snapshot()
    supervisor.toggle_merge_mode()

    supervisor.undo()

    assert supervisor.selection.state.is_merge_mode
    assert supervisor.selection.state.merge.entry_snapshot.selection == merged_selection


def test_failed_merge_preserves_complete_merge_workspace(monkeypatch, supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    state = supervisor.selection.state
    rows = supervisor.merge_view.get_ids()

    def fail(*args, **kwargs):
        raise RuntimeError('merge failed')

    monkeypatch.setattr(supervisor.clustering, 'merge', fail)
    with raises(RuntimeError, match='merge failed'):
        supervisor.merge()

    assert supervisor.selection.state is state
    assert supervisor.merge_view.get_ids() == rows
    assert supervisor.cluster_view._interaction_blocked


def _proposition_supervisor(
    gui,
    cluster_ids,
    cluster_groups,
    cluster_labels,
    similarity,
    tempdir,
    merges=None,
):
    merges = merges or [
        {'unit_ids': [30, 20]},
        {'unit_ids': [20, 10]},
        {'unit_ids': [11, 1]},
    ]
    catalog = decode_curation_mapping(
        {
            'format_version': '2',
            'unit_ids': cluster_ids,
            'merges': merges,
        }
    )
    supervisor = Supervisor(
        np.repeat(cluster_ids, 2),
        cluster_groups=cluster_groups,
        cluster_labels=cluster_labels,
        similarity=similarity,
        context=Context(tempdir),
        merge_propositions=MergePropositionController(catalog),
    )
    supervisor.attach(gui)
    barrier = Barrier()
    connect(barrier('cluster_view'), event='ready', sender=supervisor.cluster_view)
    connect(barrier('similarity_view'), event='ready', sender=supervisor.similarity_view)
    barrier.wait()
    return supervisor


def test_merge_proposition_review_cancel_restores_exact_entry(
    gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    _select(supervisor, [11], [10])
    entry = supervisor.selection.snapshot()
    key = supervisor.merge_propositions.catalog.propositions[0].key
    view = supervisor.merge_propositions_view

    assert view.columns == ['proposition']
    assert not hasattr(view, 'action_buttons')
    assert [view._model.row_by_id(i)['display_id'] for i in range(3)] == ['P1', 'P2', 'P3']
    assert view.select_key(key)
    assert supervisor.selection.snapshot() is entry
    supervisor.toggle_merge_mode()
    assert supervisor.selection.state.is_merge_mode
    assert supervisor.selection.state.merge.proposition_id is None
    merge_view = supervisor.merge_view
    merge_dock = merge_view.dock
    events = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids):
        events.append(cluster_ids)

    view._on_row_clicked(view._proxy_index_for_id(view._id_by_key[key]))

    assert supervisor.merge_view is merge_view
    assert supervisor.merge_view.dock is merge_dock
    assert not merge_dock.isHidden()
    assert events == [[30, 20]]
    assert supervisor.selected_merge == [30, 20]
    assert supervisor.selection.state.reference_id == 30
    assert supervisor.selection.state.color_indices[30] == 0
    assert supervisor.selection.state.merge.proposition_id == key
    assert 'PROPOSITION merge:' in supervisor.merge_view.dock.status

    replacement = supervisor.merge_propositions.catalog.propositions[2]
    cluster_geometry = supervisor.cluster_view.dock.geometry()
    proposition_geometry = supervisor.merge_propositions_view.dock.geometry()
    view._on_row_clicked(view._proxy_index_for_id(view._id_by_key[replacement.key]))
    assert supervisor.merge_view is merge_view
    assert supervisor.merge_view.dock is merge_dock
    assert not merge_dock.isHidden()
    assert events == [[30, 20], [11, 1]]
    assert supervisor.cluster_view.dock.geometry() == cluster_geometry
    assert supervisor.merge_propositions_view.dock.geometry() == proposition_geometry
    assert supervisor.selected_merge == [11, 1]
    assert supervisor.selection.state.merge.proposition_id == replacement.key

    supervisor.toggle_merge_mode()
    assert supervisor.selection.state == entry
    assert supervisor.merge_propositions.catalog.status_for(key) is PropositionStatus.PENDING
    unconnect(on_select)


def test_merge_proposition_navigation_shortcuts_and_text_focus(
    gui, qtbot, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    first, second, third = supervisor.merge_propositions.catalog.propositions
    shortcuts = {
        name: _get_shortcut_string(supervisor.select_actions.get(name).shortcut())
        for name in (
            'next_merge_proposition',
            'previous_merge_proposition',
            'reject_merge_proposition',
            'reset_merge_proposition',
        )
    }
    assert shortcuts == {
        'next_merge_proposition': 'alt+down',
        'previous_merge_proposition': 'alt+up',
        'reject_merge_proposition': 'alt+backspace',
        'reset_merge_proposition': 'alt+shift+backspace',
    }

    supervisor._activate_merge_proposition(supervisor.merge_propositions_view, first.key)
    merge_view = supervisor.merge_view
    merge_dock = merge_view.dock
    supervisor.next_merge_proposition()
    assert supervisor.merge_view is merge_view
    assert supervisor.merge_view.dock is merge_dock
    assert not merge_dock.isHidden()
    assert supervisor.selection.state.merge.proposition_id == second.key
    assert supervisor.merge_propositions_view._model.row_by_id(0)['status'] == 'pending'
    assert supervisor.merge_propositions_view._model.row_by_id(1)['status'] == 'active'
    supervisor.previous_merge_proposition()
    assert supervisor.merge_view is merge_view
    assert supervisor.merge_view.dock is merge_dock
    assert supervisor.selection.state.merge.proposition_id == first.key

    supervisor.merge_propositions_view.filter_edit.setFocus()
    qtbot.wait(1)
    supervisor.next_merge_proposition()
    assert supervisor.selection.state.merge.proposition_id == first.key
    assert third.key in supervisor.merge_propositions_view.actionable_keys()


def test_clicking_nonactionable_proposition_cancels_active_workspace(
    gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    first, _, third = supervisor.merge_propositions.catalog.propositions
    supervisor._activate_merge_proposition(supervisor.merge_propositions_view, first.key)
    supervisor.reject_merge_proposition()
    assert supervisor.selection.state.is_merge_mode

    view = supervisor.merge_propositions_view
    view._on_row_clicked(view._proxy_index_for_id(view._id_by_key[first.key]))

    assert not supervisor.selection.state.is_merge_mode
    assert view.current_key == first.key
    assert (
        supervisor.merge_propositions.catalog.status_for(first.key) is PropositionStatus.REJECTED
    )
    assert third.key in view.actionable_keys()


def test_reordered_blue_proposition_accept_undo_redo_and_reset(
    gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    first = supervisor.merge_propositions.catalog.propositions[0]
    supervisor._activate_merge_proposition(supervisor.merge_propositions_view, first.key)
    original = supervisor.selection.snapshot()
    reference = original.reference_id
    view = supervisor.merge_view
    view.emit_cluster_drop(view, (reference,), len(original.merge_ids))
    moved = supervisor.selection.snapshot()
    assert moved.merge_ids == original.merge_ids[1:] + (reference,)
    assert moved.reference_id == reference
    assert moved.color_slots == original.color_slots

    supervisor.actions.merge()
    supervisor.block()
    assignments = supervisor.clustering.spike_clusters.copy()
    assert (
        supervisor.merge_propositions.catalog.status_for(first.key)
        is PropositionStatus.ACCEPTED_MODIFIED
    )
    supervisor.undo()
    supervisor.block()
    assert supervisor.selection.state == moved
    assert supervisor.merge_propositions.catalog.status_for(first.key) is PropositionStatus.PENDING
    supervisor.redo()
    supervisor.block()
    ae(supervisor.clustering.spike_clusters, assignments)
    supervisor.undo()
    supervisor.block()
    supervisor._reset_merge_proposition(supervisor.merge_propositions_view, first.key)
    supervisor.block()
    assert supervisor.selection.state.merge_ids == original.merge_ids
    assert supervisor.selection.state.reference_id == reference
    assert supervisor.selection.state.color_slots == original.color_slots


def test_merge_proposition_accept_returns_to_cluster_then_navigates_explicitly(
    monkeypatch, gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    first, overlap, next_proposition = supervisor.merge_propositions.catalog.propositions
    assignments_before = supervisor.clustering.spike_clusters.copy()
    supervisor._review_merge_proposition(supervisor.merge_propositions_view, first.key)
    workspace = supervisor.selection.snapshot()
    merge_view = supervisor.merge_view
    merge_dock = merge_view.dock
    supervisor.cluster_view.sort_by('id', 'asc')
    supervisor.cluster_view.filter('id >= 0')
    scrolled = []
    monkeypatch.setattr(
        supervisor.cluster_view,
        'scroll_to',
        lambda cluster_id, center: scrolled.append((cluster_id, center)),
    )

    merged_id = supervisor.merge().added[0]
    supervisor.block()

    assert (
        supervisor.merge_propositions.catalog.status_for(first.key) is PropositionStatus.ACCEPTED
    )
    assert supervisor.merge_propositions.catalog.status_for(overlap.key) is PropositionStatus.STALE
    assert supervisor.merge_propositions.catalog.reviews[first.key].applied_unit_ids == (30, 20)
    assert not supervisor.selection.state.is_merge_mode
    assert supervisor.selected_clusters == [merged_id]
    assert supervisor.selected_merge == []
    assert supervisor.merge_view is merge_view
    assert supervisor.merge_view.dock is merge_dock
    assert merge_dock.isHidden()
    assert supervisor.merge_propositions_view.current_key == first.key
    assert supervisor.cluster_view.filter_edit.text() == ''
    assert supervisor.cluster_view._current_sort == ('id', 'asc')
    assert scrolled == [(merged_id, True)]
    assert supervisor.actions.get('undo').isEnabled()
    assert supervisor.merge_propositions_view.select_key(overlap.key)
    assert not supervisor.merge_propositions_view.can_trigger('review')
    assignments_after = supervisor.clustering.spike_clusters.copy()

    supervisor.undo()
    supervisor.block()
    ae(supervisor.clustering.spike_clusters, assignments_before)
    assert supervisor.selection.state == workspace
    assert supervisor.merge_propositions.catalog.status_for(first.key) is PropositionStatus.PENDING
    assert (
        supervisor.merge_propositions.catalog.status_for(overlap.key) is PropositionStatus.PENDING
    )
    assert supervisor.cluster_view.filter_edit.text() == 'id >= 0'

    supervisor.redo()
    supervisor.block()
    ae(supervisor.clustering.spike_clusters, assignments_after)
    assert (
        supervisor.merge_propositions.catalog.status_for(first.key) is PropositionStatus.ACCEPTED
    )
    assert supervisor.merge_propositions.catalog.status_for(overlap.key) is PropositionStatus.STALE
    assert not supervisor.selection.state.is_merge_mode
    assert supervisor.selected_clusters == [merged_id]
    assert supervisor.selected_merge == []
    assert supervisor.merge_view.dock.isHidden()
    assert supervisor.cluster_view.filter_edit.text() == ''
    assert scrolled[-1] == (merged_id, True)

    supervisor.next_merge_proposition()

    assert supervisor.selection.state.merge.proposition_id == next_proposition.key
    assert supervisor.selected_merge == [11, 1]
    assert not supervisor.merge_view.dock.isHidden()


def test_final_merge_proposition_returns_to_quality_assignment(
    gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui,
        cluster_ids,
        cluster_groups,
        cluster_labels,
        similarity,
        tempdir,
        merges=[{'unit_ids': [30, 20]}],
    )
    proposition = supervisor.merge_propositions.catalog.propositions[0]
    supervisor._review_merge_proposition(supervisor.merge_propositions_view, proposition.key)

    merged_id = supervisor.merge().added[0]
    supervisor.block()
    supervisor.move('good', 'all')

    assert not supervisor.selection.state.is_merge_mode
    assert supervisor.selected == [merged_id]
    assert supervisor.cluster_meta.get('group', merged_id) == 'good'
    assert supervisor.merge_propositions_view.current_key == proposition.key

    supervisor.next_merge_proposition()

    assert not supervisor.selection.state.is_merge_mode
    assert supervisor.selected == [merged_id]
    assert supervisor.merge_view.dock.isHidden()


def test_modified_proposition_accepts_numpy_candidate_and_restores_similarity_on_undo(
    gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    proposition = supervisor.merge_propositions.catalog.propositions[0]
    supervisor._review_merge_proposition(supervisor.merge_propositions_view, proposition.key)
    candidate = np.int64(supervisor.similarity_view.get_ids()[0])
    supervisor.add_to_merge((candidate,))
    workspace = supervisor.selection.snapshot()

    supervisor.merge()
    supervisor.block()
    review = supervisor.merge_propositions.catalog.reviews[proposition.key]
    assert all(type(cluster_id) is int for cluster_id in review.applied_unit_ids)

    supervisor.undo()
    supervisor.block()

    assert supervisor.selection.state == workspace
    assert set(supervisor.selected_merge).isdisjoint(supervisor.similarity_view.get_ids())
    supervisor.next()
    supervisor.block()
    assert set(supervisor.selected_merge).isdisjoint(supervisor.selected_similar)


def test_proposition_acceptance_preflight_failure_is_atomic(
    monkeypatch, gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    proposition = supervisor.merge_propositions.catalog.propositions[0]
    supervisor._review_merge_proposition(supervisor.merge_propositions_view, proposition.key)
    assignments = supervisor.clustering.spike_clusters.copy()
    workspace = supervisor.selection.snapshot()
    history_position = supervisor._global_history.current_position

    def fail(*args, **kwargs):
        raise RuntimeError('review preflight failed')

    monkeypatch.setattr(supervisor.merge_propositions, 'prepare_accept', fail)
    with raises(RuntimeError, match='review preflight failed'):
        supervisor.merge()

    ae(supervisor.clustering.spike_clusters, assignments)
    assert supervisor.selection.state is workspace
    assert supervisor._global_history.current_position == history_position
    assert (
        supervisor.merge_propositions.catalog.status_for(proposition.key)
        is PropositionStatus.PENDING
    )


def test_failed_proposition_merge_and_reject_history(
    monkeypatch, gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    key = supervisor.merge_propositions.catalog.propositions[0].key
    supervisor._review_merge_proposition(supervisor.merge_propositions_view, key)
    workspace = supervisor.selection.snapshot()
    merge_view = supervisor.merge_view

    def fail(*args, **kwargs):
        raise RuntimeError('merge failed')

    monkeypatch.setattr(supervisor.clustering, 'merge', fail)
    with raises(RuntimeError, match='merge failed'):
        supervisor.merge()
    assert supervisor.selection.state is workspace
    assert supervisor.merge_propositions.catalog.status_for(key) is PropositionStatus.PENDING

    supervisor.reject_merge_proposition()
    assert supervisor.merge_propositions.catalog.status_for(key) is PropositionStatus.REJECTED
    next_key = supervisor.merge_propositions.catalog.propositions[1].key
    assert supervisor.selection.state.merge.proposition_id == next_key
    assert supervisor.merge_view is merge_view
    assert not merge_view.dock.isHidden()
    assert supervisor.actions.get('undo').isEnabled()
    supervisor.undo()
    assert supervisor.merge_propositions.catalog.status_for(key) is PropositionStatus.PENDING
    assert supervisor.selection.state == workspace
    supervisor.redo()
    assert supervisor.merge_propositions.catalog.status_for(key) is PropositionStatus.REJECTED
    assert supervisor.selection.state.merge.proposition_id == next_key

    supervisor._activate_merge_proposition(supervisor.merge_propositions_view, key)
    assert not supervisor.selection.state.is_merge_mode
    supervisor.reset_merge_proposition()
    assert supervisor.merge_propositions.catalog.status_for(key) is PropositionStatus.PENDING
    assert supervisor.selection.state.merge.proposition_id == key


def test_supervisor_close_releases_owned_event_callbacks(
    gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    key = supervisor.merge_propositions.catalog.propositions[0].key
    supervisor._review_merge_proposition(supervisor.merge_propositions_view, key)
    views = (
        supervisor.cluster_view,
        supervisor.similarity_view,
        supervisor.merge_view,
        supervisor.merge_propositions_view,
    )
    owned = {
        gui,
        supervisor,
        supervisor.action_creator,
        supervisor.clustering,
        supervisor.cluster_meta,
        supervisor.merge_propositions,
        *views,
        *(view.dock for view in views),
    }

    gui.close()

    assert supervisor._merge_close_callback is None
    assert not any(
        sender in owned or getattr(callback, '__self__', None) in owned
        for _, sender, callback, _ in _EVENT._callbacks
    )


def test_saving_gui_state_cancels_transient_merge_selection(supervisor):
    _select(supervisor, [30], [20])
    entry = supervisor.selection.snapshot()
    supervisor.toggle_merge_mode()

    supervisor._save_gui_state(supervisor.gui)

    assert supervisor.selection.state == entry
    assert supervisor.merge_view is None


def test_stale_table_selection_revision_is_ignored(supervisor):
    _select(supervisor, [10], [20])
    state = supervisor.selection.state

    supervisor._clusters_selected(
        supervisor.cluster_view,
        {
            'selected': [30],
            'next': None,
            'kwargs': {},
            'revision': supervisor.cluster_view._selection_revision - 1,
        },
    )

    assert supervisor.selection.state is state


def test_block_flushes_pending_selections(qtbot, supervisor):
    supervisor.cluster_view.debouncer.delay = 60_000
    supervisor.similarity_view.debouncer.delay = 60_000

    supervisor.select([30])
    supervisor.block()
    assert supervisor.selected_clusters == [30]

    # This selection falls inside the debounce interval and remains pending until block().
    supervisor.select([20])
    assert supervisor.selected_clusters == [30]
    supervisor.block()
    assert supervisor.selected_clusters == [20]

    similar_cluster_id = supervisor.similarity_view.get_ids()[0]
    supervisor.similarity_view.select([similar_cluster_id])
    supervisor.block()
    assert supervisor.selected_similar == [similar_cluster_id]

    next_similar_cluster_id = supervisor.similarity_view.get_ids()[1]
    supervisor.similarity_view.select([next_similar_cluster_id])
    assert supervisor.selected_similar == [similar_cluster_id]
    supervisor.block()
    assert supervisor.selected_similar == [next_similar_cluster_id]


def test_supervisor_busy(qtbot, supervisor):
    _select(supervisor, [30], [20])

    o = object()

    emit('is_busy', o, True)
    assert supervisor._is_busy

    # The action fails while the supervisor is busy.
    emit('action', supervisor.action_creator, 'merge')

    emit('is_busy', o, False)
    assert not supervisor._is_busy

    # The action succeeds because the supervisor is no longer busy.
    emit('action', supervisor.action_creator, 'merge')
    supervisor.block()
    assert not supervisor._is_busy


def test_supervisor_cluster_metrics(qtbot, gui, cluster_ids, cluster_groups, similarity, tempdir):
    spike_clusters = np.repeat(cluster_ids, 2)

    def my_metrics(cluster_id):
        return cluster_id**2

    cluster_metrics = {'my_metrics': my_metrics}

    mc = Supervisor(
        spike_clusters,
        cluster_groups=cluster_groups,
        cluster_metrics=cluster_metrics,
        similarity=similarity,
        context=Context(tempdir),
    )
    mc.attach(gui)
    b = Barrier()
    connect(b('cluster_view'), event='ready', sender=mc.cluster_view)
    connect(b('similarity_view'), event='ready', sender=mc.similarity_view)
    b.wait()

    assert 'my_metrics' in mc.columns


def test_supervisor_select_1(qtbot, supervisor):
    # WARNING: always use actions in tests, because this doesn't call
    # the supervisor method directly, but raises an event, enqueue the task,
    # and call TaskLogger.process() which handles the cascade of callbacks.
    supervisor.select_actions.select([0])
    supervisor.block()
    _assert_selected(supervisor, [0])
    supervisor.task_logger.show_history()


def test_supervisor_select_2(qtbot, supervisor):
    supervisor.select_actions.next_best()
    supervisor.block()
    _assert_selected(supervisor, [30])


def test_supervisor_select_order(qtbot, supervisor):
    _select(supervisor, [1, 0])
    _assert_selected(supervisor, [1, 0])
    _select(supervisor, [0, 1])
    _assert_selected(supervisor, [0, 1])


def test_supervisor_multi_cluster_reference_is_explicit_and_blue(supervisor):
    requested = []

    @connect(sender=supervisor.similarity_view)
    def on_request_similar_clusters(sender, cluster_id):
        requested.append(cluster_id)

    _select(supervisor, [10, 30], [20])

    # The first Cluster View row is the explicit Similarity reference and owns
    # the blue positional color slot.
    assert requested == [10]
    assert supervisor.selected == [10, 30, 20]

    def rgb(color):
        return tuple(channel / 255 for channel in color.getRgb()[:3])

    def expected_rgb(index):
        return tuple(int(channel * 255) / 255 for channel in selected_cluster_color(index)[:3])

    assert rgb(supervisor.cluster_view._selection_background(10)) == expected_rgb(0)
    assert rgb(supervisor.cluster_view._selection_background(30)) == expected_rgb(1)
    assert rgb(supervisor.similarity_view._selection_background(20)) == expected_rgb(2)

    unconnect(on_request_similar_clusters)


def test_normal_presentation_follows_table_order_and_resorting(supervisor):
    _select(supervisor, [30])
    similarity_view = supervisor.similarity_view
    similarity_view.sort_by('id', 'asc')

    # Select out of row order: presentation and positional colors still follow the table.
    similarity_view.select([20, 1, 11])
    supervisor.block()
    assert supervisor.selected_similar == [20, 1, 11]
    assert supervisor.selected == [30, 1, 11, 20]
    assert similarity_view._selected_color_index(1) == 1
    assert similarity_view._selected_color_index(11) == 2
    assert similarity_view._selected_color_index(20) == 3

    events = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids):
        events.append(cluster_ids)

    similarity_view.sort_by('id', 'desc')

    assert supervisor.selected == [30, 20, 11, 1]
    assert events == [[30, 20, 11, 1]]
    assert similarity_view._selected_color_index(20) == 3
    assert similarity_view._selected_color_index(11) == 2
    assert similarity_view._selected_color_index(1) == 1
    unconnect(on_select)


def test_normal_similarity_insertion_does_not_recolor_existing_rows(supervisor):
    _select(supervisor, [30])
    similarity_view = supervisor.similarity_view
    similarity_view.sort_by('id', 'asc')

    similarity_view.select([1])
    supervisor.block()
    similarity_view.select_toggle(20)
    supervisor.block()
    color_before = similarity_view._selected_color_index(20)

    # Insert 11 before 20 in visible row order without changing 20's color slot.
    similarity_view.select_toggle(11)
    supervisor.block()

    assert supervisor.selected == [30, 1, 11, 20]
    assert similarity_view._selected_color_index(20) == color_before
    assert similarity_view._selected_color_index(11) > color_before


def test_direct_similarity_replacements_reuse_first_candidate_color(supervisor):
    _select(supervisor, [30])
    similarity_view = supervisor.similarity_view

    for candidate in (20, 1, 11):
        similarity_view.select([candidate])
        supervisor.block()

        assert supervisor.selected_similar == [candidate]
        assert similarity_view._selected_color_index(candidate) == 1


def test_normal_similarity_deselection_and_reselection_preserve_color_slots(supervisor):
    _select(supervisor, [30])
    similarity_view = supervisor.similarity_view
    similarity_view.sort_by('id', 'asc')
    similarity_view.select([1, 11, 20])
    supervisor.block()
    colors_before = {
        cluster_id: similarity_view._selected_color_index(cluster_id) for cluster_id in (1, 11, 20)
    }

    similarity_view.select_toggle(11)
    supervisor.block()
    assert {
        cluster_id: similarity_view._selected_color_index(cluster_id) for cluster_id in (1, 20)
    } == {cluster_id: colors_before[cluster_id] for cluster_id in (1, 20)}

    similarity_view.select_toggle(11)
    supervisor.block()
    assert {
        cluster_id: similarity_view._selected_color_index(cluster_id) for cluster_id in (1, 11, 20)
    } == colors_before


def test_merge_presentation_keeps_merge_order_before_similarity_table_order(supervisor):
    _select(supervisor, [30])
    supervisor.toggle_merge_mode()
    similarity_view = supervisor.similarity_view
    similarity_view.sort_by('id', 'asc')

    similarity_view.select([20, 1, 11])
    supervisor.block()
    assert supervisor.selected == [30, 1, 11, 20]

    supervisor.add_to_merge((11,), insertion=1)
    assert supervisor.selected_merge == [30, 11]
    assert supervisor.selected == [30, 11, 1, 20]

    similarity_view.sort_by('id', 'desc')
    assert supervisor.selected_merge == [30, 11]
    assert supervisor.selected == [30, 11, 20, 1]


def test_table_filter_reorders_normal_presentation_without_recoloring(supervisor):
    _select(supervisor, [30])
    similarity_view = supervisor.similarity_view
    similarity_view.sort_by('id', 'asc')
    # Click A, C, B, while table order establishes A, B, C presentation.
    similarity_view.select([1, 20, 11])
    supervisor.block()
    assert supervisor.selected == [30, 1, 11, 20]
    colors = dict(supervisor.selection_color_indices)
    roles = (supervisor.selected_clusters, supervisor.selected_similar)
    events = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids):
        events.append(cluster_ids)

    # Retain only A. Hidden B/C must use the prior presentation order, not
    # the Similarity role's click order (A, C, B).
    similarity_view.filter('id < 2')

    assert supervisor.selected == [30, 1, 11, 20]
    assert dict(supervisor.selection_color_indices) == colors
    assert (supervisor.selected_clusters, supervisor.selected_similar) == roles
    assert events == []
    unconnect(on_select)


def test_filtered_ctrl_toggle_preserves_hidden_selection_and_colors(supervisor):
    _select(supervisor, [30])
    similarity_view = supervisor.similarity_view
    similarity_view.sort_by('id', 'asc')
    similarity_view.select([1, 11, 20])
    supervisor.block()
    colors = dict(supervisor.selection_color_indices)
    similarity_view.filter('id < 2')

    similarity_view.select_toggle(1)
    supervisor.block()

    assert supervisor.selected_similar == [11, 20]
    assert {
        cluster_id: supervisor.selection_color_indices[cluster_id] for cluster_id in colors
    } == colors

    similarity_view.select_toggle(1)
    supervisor.block()

    assert set(supervisor.selected_similar) == {1, 11, 20}
    assert dict(supervisor.selection_color_indices) == colors


def test_table_filter_reorders_merge_similarity_tail_without_recoloring(supervisor):
    _select(supervisor, [30])
    supervisor.toggle_merge_mode()
    similarity_view = supervisor.similarity_view
    similarity_view.sort_by('id', 'asc')
    similarity_view.select([1, 20, 11])
    supervisor.block()
    assert supervisor.selected == [30, 1, 11, 20]
    colors = dict(supervisor.selection_color_indices)
    roles = (supervisor.selected_merge, supervisor.selected_similar)
    events = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids):
        events.append(cluster_ids)

    similarity_view.filter('id < 2')

    assert supervisor.selected == [30, 1, 11, 20]
    assert dict(supervisor.selection_color_indices) == colors
    assert (supervisor.selected_merge, supervisor.selected_similar) == roles
    assert events == []
    unconnect(on_select)


def test_supervisor_select_event_has_legacy_payload_and_suppression(supervisor):
    events = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids, **kwargs):
        events.append((sender, cluster_ids, kwargs))

    supervisor.cluster_view.select([10, 30], marker='legacy')
    supervisor.block()

    assert events == [(supervisor, [10, 30], {'marker': 'legacy'})]

    # ``update_views`` is an internal suppression flag: it neither reaches
    # public listeners nor changes the selected rows.
    supervisor.cluster_view.select([20], update_views=False)
    supervisor.block()
    assert events == [(supervisor, [10, 30], {'marker': 'legacy'})]
    assert supervisor.selected_clusters == [20]

    unconnect(on_select)


def test_supervisor_select_first_similar(qtbot, supervisor, gui):
    _select(supervisor, [30])
    similarity_view = supervisor.similarity_view

    similarity_view.sort_by('id', 'asc')
    similarity_view.filter('id >= 10')
    navigable_ids = similarity_view.get_navigable_ids()

    # The prompted variant updates the preference and selects eligible rows in visible order.
    supervisor.select_actions.select_n_similar(2)
    supervisor.block()
    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == navigable_ids[:2]
    assert supervisor.n_similar_clusters_to_select == 2

    # The shortcut variant uses the saved preference and advances past the current selection.
    similarity_view.sort_by('id', 'desc')
    navigable_ids = similarity_view.get_navigable_ids()
    previous_last = navigable_ids.index(similarity_view.get_selected_ids()[-1])
    control_modifier = Qt.MetaModifier if sys.platform == 'darwin' else Qt.ControlModifier
    qtbot.keyClick(gui, Qt.Key_Space, control_modifier)
    supervisor.block()
    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == navigable_ids[previous_last + 1 : previous_last + 3]

    # Selecting more rows than are available is safe.
    supervisor.select_actions.select_n_similar(100)
    supervisor.block()
    assert supervisor.selected_similar == navigable_ids

    # The preference is stored in global GUI state.
    supervisor._save_gui_state(gui)
    assert gui.state['n_similar_clusters_to_select'] == 100


def test_select_first_similar_settles_pending_mutations_in_merge_mode(qtbot, supervisor):
    _select(supervisor, [30])
    supervisor.toggle_merge_mode()
    view = supervisor.similarity_view
    candidate = view.get_navigable_ids()[0]

    view.debouncer._last_submission_time = default_timer()
    view.select([candidate])
    assert view.debouncer.has_pending
    supervisor.select_first_similar()
    supervisor.select_first_similar()
    qtbot.wait(1)
    supervisor.block()

    assert tuple(view.get_selected_ids()) == supervisor.selection.state.similar_ids
    assert set(supervisor.selected_merge).isdisjoint(supervisor.selected_similar)


def test_supervisor_select_all(qtbot, supervisor, gui):
    _select(supervisor, [30], [20])
    gui.show()
    qtbot.waitExposed(gui)

    # The tables have their own Ctrl+A: the shortcut must win with the focus on either.
    for view in (supervisor.cluster_view, supervisor.similarity_view):
        _select(supervisor, [30], [20])
        view.table_view.setFocus()
        qtbot.keyClick(view.table_view, Qt.Key_A, Qt.ControlModifier)
        supervisor.block()
        assert supervisor.selected_clusters == [30, 20, 11, 10, 2, 1, 0]
        assert supervisor.selected_similar == []
        assert gui.status_message == 'Selected 7 clusters.'


def test_supervisor_select_all_respects_filter(qtbot, supervisor, gui):
    _select(supervisor, [30])
    supervisor.filter('id > 5')
    supervisor.select_actions.select_all()
    supervisor.block()
    assert supervisor.selected_clusters == [30, 20, 11, 10]
    assert gui.status_message == (
        'Selected 4 clusters. Not selected, hidden by the Cluster View filter: 3.'
    )

    # With no cluster shown, the selection stays and the action queue is not left waiting.
    supervisor.filter('id > 100')
    supervisor.select_actions.select_all()
    supervisor.block()
    assert supervisor.task_logger.has_finished()
    assert gui.status_message.startswith('No cluster to select.')


def test_supervisor_select_all_is_unavailable_in_merge_mode(qtbot, supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    state = supervisor.selection.state
    assert not supervisor.select_actions.get('select_all').isEnabled()
    supervisor.select_actions.select_all()
    supervisor.select_all()
    supervisor.block()
    assert supervisor.selection.state is state


def test_supervisor_select_all_good(qtbot, supervisor, gui):
    # Good clusters are 1 and 11; the Cluster View is sorted by decreasing id.
    _select(supervisor, [30], [20])

    # The shortcut replaces the whole selection with the good clusters, in table order.
    qtbot.keyClick(gui, Qt.Key_G, Qt.ShiftModifier)
    supervisor.block()
    assert supervisor.selected_clusters == [11, 1]
    assert supervisor.selected_similar == []
    # The first good cluster in the table is the blue reference of Similarity View.
    assert supervisor.selection.state.reference_id == 11
    assert gui.status_message == 'Selected 2 good clusters.'

    supervisor.cluster_view.sort_by('id', 'asc')
    supervisor.select_actions.select_all_good()
    supervisor.block()
    assert supervisor.selected_clusters == [1, 11]


def test_supervisor_select_all_good_follows_live_groups(qtbot, supervisor):
    supervisor.cluster_view.sort_by('id', 'asc')
    _select(supervisor, [30])

    # Groups changed in this session count, not the groups loaded with the dataset.
    supervisor.actions.move('good', [20])
    supervisor.block()
    supervisor.actions.move('noise', [1])
    supervisor.block()

    supervisor.select_actions.select_all_good()
    supervisor.block()
    assert supervisor.selected_clusters == [11, 20]

    # Undoing the relabeling restores the original good clusters.
    supervisor.actions.undo()
    supervisor.block()
    supervisor.actions.undo()
    supervisor.block()
    supervisor.select_actions.select_all_good()
    supervisor.block()
    assert supervisor.selected_clusters == [1, 11]


def test_supervisor_select_all_good_respects_filter(qtbot, supervisor, gui):
    _select(supervisor, [30])

    # Hidden rows cannot be selected, so the filter decides which good clusters are selected,
    # and the status bar reports the good clusters left out.
    supervisor.filter('id > 5')
    supervisor.select_actions.select_all_good()
    supervisor.block()
    assert supervisor.selected_clusters == [11]
    assert gui.status_message == (
        'Selected 1 good cluster. Not selected, hidden by the Cluster View filter: 1.'
    )

    # With no good cluster shown, the selection stays and the action queue is not left
    # waiting, so the next action still runs.
    _select(supervisor, [30])
    supervisor.filter('id > 20')
    supervisor.select_actions.select_all_good()
    supervisor.block()
    assert supervisor.selected_clusters == [30]
    assert supervisor.task_logger.has_finished()
    assert gui.status_message == (
        'No good cluster to select. Not selected, hidden by the Cluster View filter: 2.'
    )
    supervisor.clear_filter()
    supervisor.select_actions.next_best()
    supervisor.block()
    assert supervisor.selected_clusters == [20]


def test_supervisor_select_all_good_is_unavailable_in_merge_mode(qtbot, supervisor):
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    state = supervisor.selection.state
    assert not supervisor.select_actions.get('select_all_good').isEnabled()

    supervisor.select_actions.select_all_good()
    supervisor.select_all_good()
    supervisor.block()
    assert supervisor.selection.state is state

    supervisor.toggle_merge_mode()
    assert supervisor.select_actions.get('select_all_good').isEnabled()


@mark.parametrize('filtered', [False, True])
@mark.parametrize('which', ['best', 'all'])
def test_batch_selection_after_moving_last_primary_is_empty(supervisor, filtered, which):
    supervisor.cluster_view.sort_by('id', 'asc')
    last = supervisor.cluster_view.get_navigable_ids()[-1]
    _select(supervisor, [last])
    if filtered:
        supervisor.cluster_view.filter(f'id == {last} and group != "good"')
    assert supervisor.similarity_view.get_navigable_ids()
    if which == 'all':
        supervisor.similarity_view.select(supervisor.similarity_view.get_navigable_ids()[:1])
        supervisor.block()

    getattr(supervisor.actions, f'move_{which}_to_good')()
    supervisor.block()

    assert supervisor.selection.state.reference_id is None
    assert supervisor.similarity_view.get_ids() == []
    supervisor.select_actions.select_first_similar()
    supervisor.block()
    assert supervisor.selected == []
    assert supervisor.similarity_view.get_selected_ids() == []
    assert not supervisor.task_logger._processing


@mark.parametrize('context', ['reference', 'clear', 'filter', 'model', 'merge_mode', 'close'])
@mark.parametrize('backwards', [False, True])
def test_batch_selection_has_no_deferred_context_mutation(
    supervisor, monkeypatch, context, backwards
):
    _select(supervisor, [30])
    view = supervisor.similarity_view
    eligible = view.get_navigable_ids()
    n = supervisor.n_similar_clusters_to_select
    expected = eligible[-n:] if backwards else eligible[:n]
    scheduled, completed = [], []

    def schedule(callback, *args):
        if callback is not None:
            scheduled.append((callback, args))

    monkeypatch.setattr(view, '_schedule_callback', schedule)
    select_batch = (
        supervisor.select_previous_similar if backwards else supervisor.select_first_similar
    )
    select_batch(callback=completed.append)
    view.debouncer.flush()
    # Only completion is deferred. No callback may create a selection from old rows.
    assert supervisor.selected_similar == expected
    assert not completed
    assert len(scheduled) == 1
    if context == 'reference':
        supervisor.select([20])
        supervisor.cluster_view.debouncer.flush()
    elif context == 'clear':
        supervisor.select([])
        supervisor.cluster_view.debouncer.flush()
    elif context == 'filter':
        view.filter('id < 2')
    elif context == 'model':
        supervisor.actions.merge()
    elif context == 'merge_mode':
        supervisor.toggle_merge_mode()
    else:
        supervisor.gui.close()
    settled = supervisor.selection.snapshot()
    for callback, args in scheduled:
        callback(*args)
    assert supervisor.selection.state == settled
    assert len(completed) == 1


def test_similarity_reset_without_primary_clears_candidates(supervisor):
    _select(supervisor, [30], [20])
    view = supervisor.similarity_view
    view.reset(())
    assert view.get_ids() == []
    assert view.get_selected_ids() == []


@mark.parametrize('merge_mode', [False, True])
def test_reverse_batch_shortcut_and_rapid_direction_changes(qtbot, supervisor, gui, merge_mode):
    _select(supervisor, [30])
    if merge_mode:
        supervisor.toggle_merge_mode()
    view = supervisor.similarity_view
    view.sort_by('id', 'asc')
    supervisor.n_similar_clusters_to_select = 2
    eligible = view.get_navigable_ids()
    assert len(eligible) >= 4
    modifier = Qt.MetaModifier if sys.platform == 'darwin' else Qt.ControlModifier
    qtbot.keyClick(gui, Qt.Key_Space, modifier | Qt.ShiftModifier)
    supervisor.block()
    assert supervisor.selected_similar == eligible[-2:]
    # Multiple directions before a Qt turn must still reduce in input order.
    supervisor.select_actions.select_previous_similar()
    supervisor.select_actions.select_first_similar()
    supervisor.select_actions.select_previous_similar()
    supervisor.block()
    assert supervisor.selected_similar == eligible[-4:-2]
    assert supervisor.n_similar_clusters_to_select == 2
    assert tuple(view._selected_ids) == supervisor.selection.state.similar_ids
    assert not supervisor.task_logger._processing


def test_reverse_batch_obeys_visible_order_masks_and_clipped_start(supervisor):
    _select(supervisor, [30])
    view = supervisor.similarity_view
    view.sort_by('id', 'asc')
    view.filter('id != 11')
    supervisor.n_similar_clusters_to_select = 2
    eligible = view.get_navigable_ids()
    # A directly selected masked row is not an eligible batch anchor.
    view.select([10])
    supervisor.select_previous_similar()
    supervisor.block()
    assert supervisor.selected_similar == eligible[-2:]
    # Anchor at the first row in visible order, irrespective of selection order.
    view.select([eligible[-1], eligible[1]])
    supervisor.select_previous_similar()
    supervisor.block()
    assert supervisor.selected_similar == eligible[:1]
    supervisor.select_previous_similar()
    supervisor.block()
    assert supervisor.selected_similar == []
    view.filter('id > 1000')
    supervisor.select_previous_similar()
    supervisor.block()
    assert supervisor.selected_similar == []


def test_filter_release_restores_space_shortcut(qtbot, supervisor, gui):
    _select(supervisor, [30], [2])
    similarity_view = supervisor.similarity_view
    similarity_view.sort_by('id', 'asc')

    qtbot.mouseClick(similarity_view.filter_edit, Qt.LeftButton)
    assert similarity_view.filter_edit.hasFocus()
    qtbot.keyClick(similarity_view.filter_edit, Qt.Key_Return)
    assert not similarity_view.filter_edit.hasFocus()

    qtbot.keyClick(gui, Qt.Key_Space)
    supervisor.block()
    assert supervisor.selected_similar == [11]


def test_supervisor_skip_masked_navigation_and_selection(supervisor):
    assert supervisor.skip_masked_clusters is True
    assert supervisor.cluster_view.skip_masked is True
    assert supervisor.similarity_view.skip_masked is True

    # Cluster-view traversal skips MUA cluster 10 by default.
    _select(supervisor, [11])
    supervisor.select_actions.next_best()
    supervisor.block()
    assert supervisor.selected_clusters == [2]

    # Similarity-view traversal observes the same policy.
    _select(supervisor, [30], [2])
    supervisor.similarity_view.sort_by('id', 'asc')
    supervisor.select_actions.next()
    supervisor.block()
    assert supervisor.selected_similar == [11]

    # Direct selection remains unrestricted.
    supervisor.select_actions.select([10])
    supervisor.block()
    assert supervisor.selected_clusters == [10]

    supervisor.set_skip_masked_clusters(False)
    assert supervisor.cluster_view.skip_masked is False
    assert supervisor.similarity_view.skip_masked is False

    _select(supervisor, [11])
    supervisor.select_actions.next_best()
    supervisor.block()
    assert supervisor.selected_clusters == [10]

    _select(supervisor, [30], [2])
    supervisor.similarity_view.sort_by('id', 'asc')
    supervisor.select_actions.next()
    supervisor.block()
    assert supervisor.selected_similar == [10]


def test_supervisor_select_first_similar_obeys_skip_masked_policy(supervisor):
    _select(supervisor, [30])
    supervisor.similarity_view.sort_by('id', 'asc')
    visible_ids = supervisor.similarity_view.get_ids()
    assert visible_ids[:2] == [0, 1]

    supervisor.select_actions.select_n_similar(2)
    supervisor.block()
    assert supervisor.selected_similar == [1, 2]

    supervisor.set_skip_masked_clusters(False)
    supervisor.select_actions.select_n_similar(2)
    supervisor.block()
    assert supervisor.selected_similar == [0, 1]


def test_supervisor_select_first_similar_empty(supervisor):
    _select(supervisor, [30])
    supervisor.similarity_view.filter('id > 1000')
    supervisor.select_actions.select_n_similar(3)
    supervisor.block()
    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == []


def test_supervisor_select_first_similar_config(gui, cluster_ids, similarity):
    gui.state['n_similar_clusters_to_select'] = 4
    supervisor = Supervisor(
        np.repeat(cluster_ids, 2),
        similarity=similarity,
        n_similar_clusters_to_select=2,
    )
    supervisor.attach(gui)
    assert supervisor.n_similar_clusters_to_select == 4

    shortcut = supervisor.select_actions.get('select_first_similar').shortcut()
    expected_shortcut = 'meta+space' if sys.platform == 'darwin' else 'ctrl+space'
    assert _get_shortcut_string(shortcut) == expected_shortcut
    assert (
        _get_shortcut_string(supervisor.select_actions.get('toggle_merge_mode').shortcut()) == 'v'
    )
    reset_shortcut = supervisor.select_actions.get('reset_wizard').shortcut()
    assert _get_shortcut_string(reset_shortcut) == 'ctrl+alt+space'
    select_menu = gui.get_menu('Sele&ct')
    navigation_menu = next(
        action.menu() for action in select_menu.actions() if action.text() == 'Navigation'
    )
    navigation_actions = [
        action for action in navigation_menu.actions() if not action.isSeparator()
    ]
    assert navigation_actions == [
        supervisor.select_actions.get(name)
        for name in (
            'first',
            'last',
            'reset_wizard',
            'next',
            'previous',
            'next_best',
            'previous_best',
        )
    ]

    with raises(ValueError, match='positive integer'):
        supervisor.select_first_similar(0)
    with raises(ValueError, match='positive integer'):
        supervisor.select_first_similar(1.5)


def _button_names(view):
    """Name the buttons in the button bar of a view."""
    buttons = view.dock.button_bar.buttons
    return [button.action.objectName() or button.action.text() for button in buttons]


def test_table_button_bars(
    qtbot, gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
):
    """The menus and the button bars of the tables have the actions about each table."""
    supervisor = _proposition_supervisor(
        gui, cluster_ids, cluster_groups, cluster_labels, similarity, tempdir
    )
    select = supervisor.select_actions
    assert _button_names(supervisor.cluster_view) == [
        'reset_wizard',
        'previous_best',
        'next_best',
        'select_all',
        'select_all_good',
        'Select shank',
        'Select next',
        'filter',
        'cycle_group_filter',
        'clear_filter',
        'Sort by',
        'skip_noise_and_mua',
    ]
    assert _button_names(supervisor.similarity_view) == [
        'previous',
        'next',
        'select_previous_similar',
        'select_first_similar',
        'select_n_similar',
        'unselect_similar',
        'skip_noise_and_mua',
    ]
    assert _button_names(supervisor.merge_propositions_view) == [
        'previous_merge_proposition',
        'next_merge_proposition',
        'reject_merge_proposition',
        'reset_merge_proposition',
    ]

    # The buttons are those of the actions in the main menus: they do the same, and are available
    # at the same time.
    bar = supervisor.cluster_view.dock.button_bar
    bar.get_button('next_best').click()
    supervisor.block()
    first = supervisor.selected
    assert len(first) == 1
    bar.get_button('next_best').click()
    supervisor.block()
    assert supervisor.selected != first
    skip = bar.get_button('skip_noise_and_mua')
    was_checked = skip.isChecked()
    select.get('skip_noise_and_mua').trigger()
    other = supervisor.similarity_view.dock.button_bar.get_button('skip_noise_and_mua')
    assert skip.isChecked() == other.isChecked() == (not was_checked)

    # The Merge View gets its buttons when it is created.
    _select(supervisor, [11], [10])
    supervisor.toggle_merge_mode()
    assert supervisor.merge_view.dock.button_bar.get_button('merge') is not None
    assert not bar.get_button('next_best').isEnabled()
    supervisor.toggle_merge_mode()
    assert bar.get_button('next_best').isEnabled()


def _toolbar_items(toolbar):
    """Name the toolbar's buttons, captions and separators, in order."""
    items = []
    for action in toolbar.actions():
        widget = toolbar.widgetForAction(action)
        if action.isSeparator():
            items.append('|')
        elif isinstance(widget, QLabel):
            items.append(f'[{widget.text()}]')
        else:
            items.append(action.iconText())
    return items


@mark.parametrize('default_actions_first', [True, False])
def test_supervisor_toolbars(tempdir, qtbot, cluster_ids, similarity, default_actions_first):
    # The GUI fixture creates its default actions before the supervisor attaches; the
    # controller creates them after.
    gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
    qtbot.addWidget(gui)
    if default_actions_first:
        gui.set_default_actions()
    supervisor = Supervisor(np.repeat(cluster_ids, 2), similarity=similarity)
    supervisor.attach(gui)
    if not default_actions_first:
        gui.set_default_actions()
    with qtbot.waitExposed(gui):
        gui.show()
    creator = supervisor.action_creator
    navigation, curation = gui._toolbar, creator.curation_toolbar

    # Moving through clusters on the first row, changing them on a second row.
    assert gui.toolBarBreak(curation)
    assert navigation.windowTitle() == 'Navigation'
    assert curation.windowTitle() == 'Curation'
    assert _toolbar_items(navigation) == [
        '[Clusters]',
        'Reset wizard',
        'Previous best',
        'Next best',
        '|',
        '[Similar]',
        'Previous',
        'Next',
        'Select previous similar',
        'Select first similar',
        'Unselect similar',
        '|',
        'Select all',
        'Select all good',
        '|',
        'All units',
        '|',
        'Show shortcuts and commands',
    ]
    assert _toolbar_items(curation) == [
        'Merge mode',
        'Merge',
        'Preview merge',
        'Split',
        '|',
        'Good',
        'MUA',
        'Noise',
        'Unsorted',
        'Label…',
        'Noise rules…',
        'Preview outliers',
        '|',
        'Accept predictions…',
        'Unclassify all',
        '|',
        'Undo',
        'Redo',
        '|',
        'Save',
    ]
    for toolbar in (navigation, curation):
        for action in toolbar.actions():
            if not action.isSeparator() and action.icon().isNull():
                assert isinstance(toolbar.widgetForAction(action), QLabel), action.text()

    # Tooltips say what a button does and which keys do the same.
    # Qt names keys as the platform does: the Down key is an arrow on macOS.
    down = QKeySequence('down').toString(QKeySequence.NativeText)
    next_best = creator.select_actions.get('next_best')
    assert next_best.toolTip() == f'Select the next cluster in the Cluster View ({down})'
    reset = creator.select_actions.get('reset_wizard')
    assert reset.toolTip().startswith('Select the first cluster in the Cluster View (')
    assert creator.edit_actions.get('merge').toolTip() == 'Merge the selected clusters (G)'
    good = creator.edit_actions.get('move_best_to_good')
    assert good.toolTip().startswith('Mark the clusters selected in the Cluster View as good (')
    assert curation.widgetForAction(good).toolTip() == good.toolTip()

    # A group button moves the Cluster View selection; its arrow offers the other selections.
    for group in ('good', 'mua', 'noise', 'unsorted'):
        button = curation.widgetForAction(creator.edit_actions.get(f'move_best_to_{group}'))
        assert button.popupMode() == button.MenuButtonPopup
        assert button.menu().actions() == [
            creator.edit_actions.get(f'move_{which}_to_{group}')
            for which in ('best', 'similar', 'all')
        ]
    supervisor.select([30])
    supervisor.block()
    curation.widgetForAction(good).click()
    supervisor.block()
    assert supervisor.cluster_meta.get('group', 30) == 'good'
    gui.close()


def test_supervisor_restores_independent_table_column_orders(gui, cluster_ids, similarity):
    gui.state['table_column_orders'] = {
        'cluster': ['n_spikes', 'id'],
        'similarity': ['similarity', 'id', 'n_spikes'],
        'merge': ['n_spikes', 'id'],
    }
    supervisor = Supervisor(np.repeat(cluster_ids, 2), similarity=similarity)
    supervisor.attach(gui)

    assert supervisor.cluster_view.column_order()[:2] == ['n_spikes', 'id']
    assert supervisor.similarity_view.column_order()[:3] == ['similarity', 'id', 'n_spikes']
    supervisor.select([10, 20])
    supervisor.block()
    supervisor.toggle_merge_mode()
    assert supervisor.merge_view.column_order()[:2] == ['n_spikes', 'id']


def _with_info(similarity, info):
    """Return a similarity function whose candidates carry `info(cluster_id)` as a third
    element, or are pairs when it is None."""

    def f(cluster_id):
        out = []
        for c, s in similarity(cluster_id):
            i = info(c)
            out.append((c, s) if i is None else (c, s, i))
        return out

    return f


def _cells(view, name):
    """Return the displayed values of a table column, by cluster id."""
    column = view.columns.index(name)
    return {
        view._model._rows[row]['id']: view._model.index(row, column).data(Qt.DisplayRole)
        for row in range(view._model.rowCount())
    }


def test_similarity_view_without_similarity_columns(supervisor):
    assert supervisor.similarity_columns == ()
    sv = supervisor.similarity_view
    _select(supervisor, [30])

    assert sv.columns == ['id', 'n_spikes', 'test_label', 'similarity']
    assert sv.get(20) == {
        'id': 20,
        'n_spikes': 2,
        'test_label': None,
        'group': None,
        'is_masked': False,
        'similarity': '50.300',
    }


def test_similarity_columns_show_candidate_info(gui, cluster_ids, cluster_groups, similarity):
    info = {
        20: {'shape': 0.95, 'ccg': 3, 'other': 'not a column'},
        11: {'shape': 0.5},
        10: {'shape': 0.25, 'ccg': None},
        # The other candidates are pairs.
    }
    supervisor = Supervisor(
        np.repeat(cluster_ids, 2),
        cluster_groups=cluster_groups,
        similarity=_with_info(similarity, info.get),
        similarity_columns=['shape', 'ccg'],
    )
    assert supervisor.similarity_columns == ('shape', 'ccg')
    supervisor.attach(gui)
    sv = supervisor.similarity_view
    _select(supervisor, [30])

    assert sv.columns == ['id', 'n_spikes', 'similarity', 'shape', 'ccg']
    assert sv.column_order() == sv.columns
    assert sv.sort_keys == [('similarity', 'desc')]
    assert sv.get_ids() == [20, 11, 10, 2, 1, 0]
    assert _cells(sv, 'similarity')[20] == '50.300'
    assert _cells(sv, 'shape') == {20: 0.95, 11: 0.5, 10: 0.25, 2: '', 1: '', 0: ''}
    assert _cells(sv, 'ccg') == {20: 3, 11: '', 10: '', 2: '', 1: '', 0: ''}
    assert 'other' not in sv.get(20)
    header = sv.table_view.horizontalHeader()
    assert [header.sectionResizeMode(i) for i in range(5)] == [QHeaderView.Interactive] * 5


def test_set_similarity_adds_and_removes_similarity_columns(supervisor, similarity):
    sv = supervisor.similarity_view
    header = sv.table_view.horizontalHeader()
    _select(supervisor, [30], [20])
    ids = sv.get_ids()
    base = ['id', 'n_spikes', 'test_label', 'similarity']
    assert sv.columns == base

    with_info = _with_info(similarity, lambda c: {'shape': c / 100, 'ccg': c})
    supervisor.set_similarity(with_info, columns=('shape', 'ccg'))
    supervisor.block()

    assert supervisor.similarity is with_info
    assert supervisor.similarity_columns == ('shape', 'ccg')
    assert sv.columns == sv.column_order() == base + ['shape', 'ccg']
    assert [sv._model.headerData(i, Qt.Horizontal) for i in range(header.count())] == sv.columns
    assert sv.sort_keys == [('similarity', 'desc')]
    assert sv.get_ids() == ids
    assert supervisor.selected_similar == []
    assert _cells(sv, 'shape')[20] == 0.2
    assert _cells(sv, 'ccg')[20] == 20
    # The new columns are fitted to their values, and then keep their widths.
    assert [header.sectionResizeMode(i) for i in range(6)] == [QHeaderView.Interactive] * 6
    for i in (4, 5):
        assert header.sectionSize(i) >= sv.table_view.sizeHintForColumn(i)

    # Back to a similarity function that returns pairs, with the old two-argument call.
    supervisor.set_similarity(similarity)
    supervisor.block()

    assert supervisor.similarity_columns == ()
    assert sv.columns == sv.column_order() == base
    assert header.count() == 4
    assert sv.sort_keys == [('similarity', 'desc')]
    assert sv.get_ids() == ids
    assert 'shape' not in sv.get(20)


def test_similarity_columns_never_replace_cluster_values(
    monkeypatch, gui, cluster_ids, cluster_groups, cluster_labels, similarity
):
    warnings = []
    monkeypatch.setattr(
        _supervisor.logger, 'warning', lambda msg, *args: warnings.append(msg % args)
    )
    names = ('id', 'similarity', 'n_spikes', 'test_label', 'group', 'is_masked', 'shape')
    with_info = _with_info(similarity, lambda c: dict.fromkeys(names, 'extra'))
    supervisor = Supervisor(
        np.repeat(cluster_ids, 2),
        cluster_groups=cluster_groups,
        cluster_labels=cluster_labels,
    )
    # Assigned before `attach()`, like `similarity`.
    supervisor.similarity = with_info
    supervisor.similarity_columns = list(names)
    assert supervisor.similarity_columns == ('shape',)
    assert len(warnings) == 6
    assert all('is not shown' in warning for warning in warnings)
    supervisor.attach(gui)
    sv = supervisor.similarity_view
    _select(supervisor, [30])

    assert sv.columns == ['id', 'n_spikes', 'test_label', 'similarity', 'shape']
    assert sv.get(10) == {
        'id': 10,
        'n_spikes': 2,
        'test_label': 123,
        'group': 'mua',
        'is_masked': True,
        'similarity': '40.300',
        'shape': 'extra',
    }

    # A label created later keeps its own values.
    supervisor.label('shape', 'label', cluster_ids=[20])
    supervisor.block()
    supervisor.similarity_view.reset([30])
    assert sv.get(20)['shape'] == 'label'
    assert sv.get(10)['shape'] is None

    # Invalid names change nothing.
    for columns in ('shape', ['shape', 1], ['']):
        with raises(ValueError):
            supervisor.set_similarity(similarity, columns=columns)
    assert supervisor.similarity is with_info
    assert supervisor.similarity_columns == ('shape',)


def test_similarity_columns_sort_and_filter(supervisor, similarity):
    sv = supervisor.similarity_view
    ccg = {20: 100, 11: 9, 10: 10.5, 2: None, 1: 50}
    with_info = _with_info(similarity, lambda c: {'ccg': ccg[c]} if c in ccg else None)
    supervisor.set_similarity(with_info, columns=['ccg'])
    _select(supervisor, [30])
    by_similarity = sv.get_ids()
    assert by_similarity == [20, 11, 10, 2, 1, 0]

    # Numbers sort as numbers, and candidates without a value with the empty cells.
    sv.set_sort_keys([('ccg', 'asc')])
    assert sv.get_ids() == [11, 10, 1, 20, 2, 0]
    sv.filter('ccg != null && ccg < 50')
    assert sv._filter_is_active
    assert sv.get_ids() == [11, 10]
    context = Supervisor._table_workflow_state(sv)

    # Without the column, the sort falls back to the similarity, and the filter is ignored.
    supervisor.set_similarity(similarity)
    supervisor.block()
    assert sv.sort_keys == [('similarity', 'desc')]
    assert not sv._filter_is_active
    assert sv.filter_edit.text() == 'ccg != null && ccg < 50'
    assert sv.get_ids() == by_similarity
    # Restoring a table context sorted on the column that has gone keeps the current sort.
    Supervisor._restore_table_workflow_state(sv, context)
    assert sv.sort_keys == [('similarity', 'desc')]
    assert sv.get_ids() == by_similarity

    # The filter applies again when the column comes back.
    supervisor.set_similarity(with_info, columns=['ccg'])
    supervisor.block()
    assert sv._filter_is_active
    assert sv.get_ids() == [11, 10]


def test_similarity_columns_survive_curation(supervisor, similarity):
    sv = supervisor.similarity_view
    supervisor.set_similarity(_with_info(similarity, lambda c: {'shape': c / 100}), ['shape'])
    columns = sv.columns
    assert columns[-2:] == ['similarity', 'shape']

    def assert_shape_shown():
        assert sv.columns == columns
        assert sv.get_ids()
        assert _cells(sv, 'shape') == {c: c / 100 for c in sv.get_ids()}

    _select(supervisor, [30], [20])
    assert_shape_shown()

    supervisor.actions.merge()
    supervisor.block()
    _assert_selected(supervisor, [31])
    assert_shape_shown()

    supervisor.actions.undo()
    supervisor.block()
    _assert_selected(supervisor, [30, 20])
    assert_shape_shown()

    supervisor.actions.redo()
    supervisor.block()
    _assert_selected(supervisor, [31])
    assert_shape_shown()

    supervisor.actions.split([1, 2])
    supervisor.block()
    _assert_selected(supervisor, [32, 34, 33])
    assert_shape_shown()

    supervisor.label('test_label', 7, cluster_ids=[11])
    supervisor.block()
    assert sv.get(11)['test_label'] == 7
    assert_shape_shown()

    # Merge mode keeps the columns in Similarity View, not in Merge View.
    supervisor.toggle_merge_mode()
    assert 'shape' not in supervisor.merge_view.columns
    assert_shape_shown()
    supervisor.toggle_merge_mode()
    assert_shape_shown()


def test_similarity_column_order_across_sessions(qtbot, tempdir, gui, cluster_ids, similarity):
    with_info = _with_info(similarity, lambda c: {'shape': 1, 'ccg': 2})
    columns = ('shape', 'ccg')
    order = ['ccg', 'id', 'n_spikes', 'similarity', 'shape']

    supervisor = Supervisor(
        np.repeat(cluster_ids, 2), similarity=with_info, similarity_columns=columns
    )
    supervisor.attach(gui)
    sv = supervisor.similarity_view
    header = sv.table_view.horizontalHeader()
    header.moveSection(header.visualIndex(sv.columns.index('ccg')), 0)
    assert sv.column_order() == order

    # The extra columns go, and come back where they were.
    supervisor.set_similarity(similarity)
    assert sv.column_order() == ['id', 'n_spikes', 'similarity']
    supervisor.set_similarity(with_info, columns=columns)
    assert sv.column_order() == order

    gui.close()
    # No handler is left for the similarity view, which was rebuilt twice.
    assert not any(
        sender is sv or getattr(callback, '__self__', None) in (sv, supervisor)
        for _, sender, callback, _ in _EVENT._callbacks
    )

    gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
    try:
        gui.set_default_actions()
        with qtbot.waitExposed(gui):
            gui.show()
        # This session starts without the extra columns: the saved order places them.
        supervisor = Supervisor(np.repeat(cluster_ids, 2), similarity=similarity)
        supervisor.attach(gui)
        sv = supervisor.similarity_view
        assert sv.column_order() == ['id', 'n_spikes', 'similarity']
        supervisor.set_similarity(with_info, columns=columns)
        assert sv.column_order() == order
    finally:
        gui.close()


def test_merge_column_order_keeps_hidden_columns_in_place():
    merge = _supervisor._merge_column_order
    remembered = ['ccg', 'id', 'n_spikes', 'similarity', 'shape']
    # Shown columns keep their order; hidden ones follow the column that preceded them.
    assert merge(remembered, ['n_spikes', 'id', 'similarity']) == [
        'ccg',
        'n_spikes',
        'id',
        'similarity',
        'shape',
    ]
    assert merge((), ['id', 'similarity']) == ['id', 'similarity']
    assert merge(remembered, ['label', *remembered]) == ['label', *remembered]


def test_supervisor_skip_masked_config_menu_and_state(gui, cluster_ids, similarity):
    gui.state['skip_masked_clusters'] = False
    supervisor = Supervisor(
        np.repeat(cluster_ids, 2),
        similarity=similarity,
        skip_masked_clusters=True,
    )
    supervisor.attach(gui)

    # Saved GUI state overrides the constructor default and initializes both views and action.
    assert supervisor.skip_masked_clusters is False
    assert supervisor.cluster_view.skip_masked is False
    assert supervisor.similarity_view.skip_masked is False
    action = supervisor.select_actions.get('skip_noise_and_mua')
    assert not action.isChecked()

    action.trigger()
    supervisor.block()
    assert supervisor.skip_masked_clusters is True
    assert supervisor.cluster_view.skip_masked is True
    assert supervisor.similarity_view.skip_masked is True
    assert action.isChecked()

    supervisor._save_gui_state(gui)
    assert gui.state['skip_masked_clusters'] is True


def test_supervisor_skip_masked_constructor_and_invalid_state(gui, cluster_ids, similarity):
    gui.state['skip_masked_clusters'] = 'invalid'
    supervisor = Supervisor(
        np.repeat(cluster_ids, 2),
        similarity=similarity,
        skip_masked_clusters=False,
    )
    supervisor.attach(gui)

    # Invalid saved state is ignored, leaving the constructor preference in force.
    assert supervisor.skip_masked_clusters is False
    assert supervisor.cluster_view.skip_masked is False
    assert supervisor.similarity_view.skip_masked is False
    assert not supervisor.select_actions.get('skip_noise_and_mua').isChecked()


def test_supervisor_control_left_click_toggles_selection_in_each_view(qtbot, supervisor):
    _select(supervisor, [10, 30], [20])
    control_modifier = Qt.MetaModifier if sys.platform == 'darwin' else Qt.ControlModifier

    cluster_view = supervisor.cluster_view
    index = cluster_view._proxy_index_for_id(10)
    pos = cluster_view.table_view.visualRect(index).center()
    qtbot.mouseClick(cluster_view.table_view.viewport(), Qt.LeftButton, control_modifier, pos=pos)
    supervisor.block()

    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == []

    similarity_view = supervisor.similarity_view
    index = similarity_view._proxy_index_for_id(20)
    pos = similarity_view.table_view.visualRect(index).center()
    qtbot.mouseClick(
        similarity_view.table_view.viewport(), Qt.LeftButton, control_modifier, pos=pos
    )
    supervisor.block()

    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == [20]

    qtbot.mouseClick(
        similarity_view.table_view.viewport(), Qt.LeftButton, control_modifier, pos=pos
    )
    supervisor.block()

    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == []


def test_supervisor_edge_cases(supervisor):
    # Empty selection at first.
    ae(supervisor.clustering.cluster_ids, [0, 1, 2, 10, 11, 20, 30])

    _select(supervisor, [0])

    supervisor.undo()
    supervisor.block()

    supervisor.redo()
    supervisor.block()

    # Merge.
    supervisor.merge()
    supervisor.block()
    _assert_selected(supervisor, [0])

    supervisor.merge([])
    supervisor.block()
    _assert_selected(supervisor, [0])

    supervisor.merge([10])
    supervisor.block()
    _assert_selected(supervisor, [0])

    # Split.
    supervisor.split([])
    supervisor.block()
    _assert_selected(supervisor, [0])

    # Move.
    supervisor.move('ignored', [])
    supervisor.block()

    supervisor.save()


def test_supervisor_save(qtbot, gui, supervisor):
    assert not gui.windowTitle().startswith('* ')
    assert not gui.file_actions.get('save').isEnabled()
    supervisor.label('group', 'noise', [30])
    supervisor.block()
    assert gui.windowTitle().startswith('* ')
    assert gui.file_actions.get('save').isEnabled()

    emit('request_save', gui)
    assert gui.status_message == 'Curation changes saved.'
    assert not gui.windowTitle().startswith('* ')
    assert not gui.file_actions.get('save').isEnabled()


def test_supervisor_skip(qtbot, gui, supervisor):
    # yield [0, 1, 2, 10, 11, 20, 30]
    # #      i, g, N,  i,  g,  N, N
    expected = [30, 20, 11, 2, 1]

    for clu in expected:
        supervisor.select_actions.next_best()
        supervisor.block()
        _assert_selected(supervisor, [clu])


def test_supervisor_sort(qtbot, supervisor):
    supervisor.sort('id', 'desc')
    qtbot.wait(50)
    assert supervisor.state.cluster_view.current_sort == ('id', 'desc')

    supervisor.select_actions.sort_by_n_spikes()
    qtbot.wait(50)
    assert supervisor.state.cluster_view.current_sort == ('n_spikes', 'desc')


def test_supervisor_remembers_every_sort_key_across_sessions(qtbot, tempdir, gui, similarity):
    cluster_ids = [0, 1, 2, 10, 11, 20, 30]
    spike_clusters = np.repeat(cluster_ids, [3, 1, 3, 1, 2, 2, 1])
    shanks = {'shank': {0: 1, 1: 0, 2: 0, 10: 1, 11: 0, 20: 1, 30: 0}}
    keys = [('n_spikes', 'desc'), ('shank', 'asc')]
    # Descending by spike count, then ascending by shank.
    expected = [2, 0, 11, 20, 1, 30, 10]

    def open_supervisor(gui):
        supervisor = Supervisor(spike_clusters, cluster_labels=shanks, similarity=similarity)
        supervisor.attach(gui)
        b = Barrier()
        connect(b('cluster_view'), event='ready', sender=supervisor.cluster_view)
        b.wait()
        return supervisor

    supervisor = open_supervisor(gui)
    cv = supervisor.cluster_view
    header = cv.table_view.horizontalHeader()
    # Click `n_spikes` twice (descending), then Ctrl+click `shank` to add it as the tie-breaker.
    for name in ('n_spikes', 'n_spikes', 'shank'):
        cv._header_click_modifiers = Qt.ControlModifier if name == 'shank' else Qt.NoModifier
        header.sectionClicked.emit(cv.columns.index(name))
    assert cv.sort_keys == keys
    assert supervisor.shown_cluster_ids == expected

    # A new label column rebuilds the table without losing the sort.
    supervisor.label('quality', 'ok', cluster_ids=[0])
    supervisor.block()
    assert 'quality' in cv.columns
    assert cv.sort_keys == keys
    assert supervisor.shown_cluster_ids == expected

    # Leaving Merge mode restores every key.
    context = Supervisor._table_workflow_state(cv)
    cv.sort_by('id', 'asc')
    Supervisor._restore_table_workflow_state(cv, context)
    assert cv.sort_keys == keys

    gui.close()

    gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
    try:
        assert gui.state['ClusterView']['current_sort'] == ['n_spikes', 'desc']
        assert gui.state['ClusterView']['sort_keys'] == [['n_spikes', 'desc'], ['shank', 'asc']]
        gui.set_default_actions()
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor = open_supervisor(gui)
        assert supervisor.cluster_view.sort_keys == keys
        assert supervisor.shown_cluster_ids == expected
    finally:
        gui.close()


def test_supervisor_filter(qtbot, supervisor):
    supervisor.filter('5 <= id && id <= 20')
    qtbot.wait(50)
    _cl = []
    supervisor.cluster_view.get_ids(lambda cluster_ids: _cl.extend(cluster_ids))
    qtbot.wait(50)
    assert _cl == [20, 11, 10]
    supervisor.clear_filter()
    qtbot.wait(50)


def test_supervisor_merge_1(qtbot, supervisor):
    _select(supervisor, [30], [20])
    _assert_selected(supervisor, [30, 20])
    selection_before = supervisor.selection.snapshot()

    supervisor.actions.merge()
    supervisor.block()

    _assert_selected(supervisor, [31])
    selection_after = supervisor.selection.snapshot()

    supervisor.actions.undo()
    supervisor.block()
    _assert_selected(supervisor, [30, 20])
    assert supervisor.selection.state == selection_before

    supervisor.actions.redo()
    supervisor.block()
    supervisor.task_logger.show_history()
    _assert_selected(supervisor, [31])
    assert supervisor.selection.state == selection_after

    assert supervisor.is_dirty()


def test_supervisor_merge_event(qtbot, supervisor):
    _select(supervisor, [30], [20])

    _l = []

    @connect(sender=supervisor)
    def on_select(sender, cluster_ids):
        _l.append(cluster_ids)

    supervisor.actions.merge()
    supervisor.block()

    # After a merge, there should be only one select event.
    assert len(_l) == 1


def test_supervisor_redo_preserves_selection_exploration_after_action(supervisor):
    _select(supervisor, [30], [20])
    selection_before = supervisor.selection.snapshot()
    supervisor.actions.merge()
    supervisor.block()

    next_similar = supervisor.similarity_view.get_ids()[0]
    supervisor.similarity_view.select([next_similar])
    supervisor.block()
    selection_at_undo = supervisor.selection.snapshot()

    supervisor.actions.undo()
    supervisor.block()
    assert supervisor.selection.state == selection_before

    supervisor.actions.redo()
    supervisor.block()
    assert supervisor.selection.state == selection_at_undo


def test_supervisor_merge_batches_table_fitting(monkeypatch, supervisor):
    _select(supervisor, [30], [20])
    fit_calls = {'cluster': 0, 'similarity': 0}

    monkeypatch.setattr(
        supervisor.cluster_view,
        '_fit_columns',
        lambda: fit_calls.__setitem__('cluster', fit_calls['cluster'] + 1),
    )
    monkeypatch.setattr(
        supervisor.similarity_view,
        '_fit_columns',
        lambda: fit_calls.__setitem__('similarity', fit_calls['similarity'] + 1),
    )

    supervisor.actions.merge()
    supervisor.block()

    assert fit_calls == {'cluster': 1, 'similarity': 1}


def test_supervisor_merge_move(qtbot, supervisor):
    """Check that merge then move selects the next cluster in the original
    cluster view, not the updated cluster view."""

    _select(supervisor, [20, 11], [])
    _assert_selected(supervisor, [20, 11])

    supervisor.actions.merge()
    supervisor.block()
    _assert_selected(supervisor, [31])

    supervisor.actions.move('good', 'all')
    supervisor.block()
    _assert_selected(supervisor, [30])

    supervisor.actions.move('good', 'all')
    supervisor.block()
    _assert_selected(supervisor, [2])


def _record_completions(monkeypatch, task_logger):
    """Record the name and output of each task completion, which enqueues its follow-ups."""
    completions = []
    enqueue_after = task_logger.enqueue_after

    def recording_enqueue_after(task, output):
        completions.append((task.name, output))
        enqueue_after(task, output)

    monkeypatch.setattr(task_logger, 'enqueue_after', recording_enqueue_after)
    return completions


def _logged(supervisor, name):
    """The tasks of a given name in the task log."""
    return [task for task in supervisor.task_logger._history if task[1] == name]


@mark.parametrize(
    'action',
    ['split', 'undo', 'redo', 'label', 'sort', 'merge', 'move', 'filter', 'clear_filter'],
)
def test_supervisor_action_without_cluster_change_completes(
    qtbot, monkeypatch, supervisor, action
):
    """An action that changes no cluster must complete its task: while the task queue is
    marked as processing, the `next` action is ignored. It completes without output: no undo
    history entry, no task log entry, no follow-up."""
    _select(supervisor, [30], [20])
    history = supervisor._global_history
    n_entries, position = len(history), history.current_position
    n_logged = len(_logged(supervisor, action))
    completions = _record_completions(monkeypatch, supervisor.task_logger)

    if action == 'split':
        # No view has selected spikes.
        supervisor.actions.split()
    elif action == 'label':
        # A computed column cannot be labeled.
        supervisor.actions.label('n_spikes', 5)
    elif action == 'sort':
        supervisor.select_actions.sort('id', 'desc')
    elif action == 'merge':
        # A single cluster cannot be merged.
        supervisor.actions.merge([30])
    elif action == 'move':
        # No cluster to move.
        supervisor.actions.move('good', [])
    elif action == 'filter':
        supervisor.select_actions.filter('id >= 0')
    elif action == 'clear_filter':
        supervisor.select_actions.clear_filter()
    else:
        # Nothing to undo or redo.
        getattr(supervisor.actions, action)()
    supervisor.block()
    assert supervisor.task_logger.has_finished()
    _assert_selected(supervisor, [30, 20])
    assert (len(history), history.current_position) == (n_entries, position)
    assert len(_logged(supervisor, action)) == n_logged
    assert completions == []

    supervisor.select_actions.next()
    supervisor.block()
    _assert_selected(supervisor, [30, 11])


@mark.parametrize(
    'action, description',
    [
        ('merge', 'merge'),
        ('split', 'assign'),
        ('move', 'metadata_group'),
        ('label', 'metadata_test_label'),
        ('undo', 'assign'),
        ('redo', 'merge'),
    ],
)
def test_supervisor_action_completes_once(monkeypatch, supervisor, action, description):
    """An action that changes clusters completes its task once, with the UpdateInfo of its
    change as output: one task log entry, one run of its follow-ups, one undo history step."""
    _select(supervisor, [30], [20])
    if action in ('undo', 'redo'):
        supervisor.actions.merge()
        supervisor.block()
    if action == 'redo':
        supervisor.actions.undo()
        supervisor.block()
    history = supervisor._global_history
    n_entries, position = len(history), history.current_position
    n_logged = len(_logged(supervisor, action))
    completions = _record_completions(monkeypatch, supervisor.task_logger)

    if action == 'split':
        supervisor.actions.split([1, 2])
    elif action == 'move':
        supervisor.actions.move('good', 'similar')
    elif action == 'label':
        supervisor.actions.label('test_label', 'checked')
    else:
        getattr(supervisor.actions, action)()
    supervisor.block()

    assert supervisor.task_logger.has_finished()
    assert [name for name, _ in completions] == [action]
    assert completions[0][1].description == description
    assert len(_logged(supervisor, action)) == n_logged + 1
    if action == 'undo':
        assert (len(history), history.current_position) == (n_entries, position - 1)
    elif action == 'redo':
        assert (len(history), history.current_position) == (n_entries, position + 1)
    else:
        assert (len(history), history.current_position) == (n_entries + 1, position + 1)


@mark.parametrize('nested', ['label', 'undo'])
def test_supervisor_action_started_during_cluster_event_completes_once(
    monkeypatch, supervisor, nested
):
    """An action can start while the `cluster` event of another one is delivered: with the
    Raster or Template View open, the replot after a merge processes pending shortcuts. Each
    action completes once, with its own change. The merge used to complete a second time, with
    the change of the nested action, and fail."""
    _select(supervisor, [30], [20])
    supervisor.actions.label('test_label', 'before', [10])
    supervisor.block()
    completions = _record_completions(monkeypatch, supervisor.task_logger)
    started = []

    @connect(sender=supervisor)
    def on_cluster(sender, up):
        if started:
            return
        started.append(up)
        if nested == 'label':
            supervisor.actions.label('test_label', 'nested', [10])
        else:
            # The merge is not in the undo history yet: this undoes the label.
            supervisor.actions.undo()

    try:
        supervisor.actions.merge()
        supervisor.block()
    finally:
        unconnect(on_cluster)

    assert sorted(name for name, _ in completions) == sorted(['merge', nested])
    outputs = dict(completions)
    assert outputs['merge'].description == 'merge'
    assert outputs['merge'].added == [31]
    assert outputs[nested].description == 'metadata_test_label'
    assert supervisor.task_logger.has_finished()
    assert supervisor.selected == [31]
    label = 'nested' if nested == 'label' else 123
    assert supervisor.cluster_meta.get('test_label', 10) == label

    # The undo history matches the changes.
    supervisor.actions.undo()
    supervisor.block()
    assert {30, 20} <= set(supervisor.clustering.cluster_ids)
    assert 31 not in supervisor.clustering.cluster_ids
    assert supervisor.selected == [30, 20]
    assert supervisor.cluster_meta.get('test_label', 10) == label


@mark.parametrize('action', ['first', 'last', 'toggle_merge_mode'])
def test_supervisor_selection_action_completes(supervisor, action):
    """Home and End, and V without a selected cluster, complete their task. They used to leave
    the task queue marked as processing, so that Space did nothing afterwards."""
    selected = {'first': [30], 'last': [1], 'toggle_merge_mode': []}[action]

    getattr(supervisor.select_actions, action)()
    supervisor.block()
    assert supervisor.task_logger.has_finished()
    assert not supervisor.selection.state.is_merge_mode
    _assert_selected(supervisor, selected)

    supervisor.select_actions.next()
    supervisor.block()
    if selected:
        # The first similar cluster.
        assert supervisor.selected_clusters == selected
        assert len(supervisor.selected_similar) == 1
    else:
        # The first cluster.
        _assert_selected(supervisor, [30])


@mark.parametrize('fails', ['before_event', 'after_event'])
def test_supervisor_failing_action_leaves_queue_idle(monkeypatch, supervisor, fails):
    """An action that raises leaves the task queue idle and its completion listener
    unconnected: the event of a later action does not complete the failed task."""
    _select(supervisor, [30], [20])
    completions = _record_completions(monkeypatch, supervisor.task_logger)

    def fail(*args, **kwargs):
        raise RuntimeError('action failed')

    with monkeypatch.context() as m:
        if fails == 'before_event':
            m.setattr(supervisor.clustering, 'merge', fail)
        else:
            # The merge has changed the clusters and completed when its history is recorded.
            m.setattr(supervisor._global_history, 'action', fail)
        with raises(RuntimeError, match='action failed'):
            supervisor.actions.merge()

    task_logger = supervisor.task_logger
    assert task_logger.has_finished()
    assert task_logger._queue == []
    assert not any(
        getattr(callback, '__name__', None) == '_cluster_callback'
        for _, _, callback, _ in _EVENT._callbacks
    )
    merges = [] if fails == 'before_event' else ['merge']
    assert [name for name, _ in completions] == merges

    supervisor.actions.label('test_label', 'after', [10])
    supervisor.block()
    assert [name for name, _ in completions] == merges + ['label']
    assert task_logger.has_finished()


def test_supervisor_split_0(qtbot, supervisor):
    _select(supervisor, [1, 2])
    _assert_selected(supervisor, [1, 2])
    selection_before = supervisor.selection.snapshot()

    supervisor.actions.split([1, 2])
    supervisor.block()

    _assert_selected(supervisor, [31, 33, 32])
    selection_after = supervisor.selection.snapshot()

    supervisor.actions.undo()
    supervisor.block()
    _assert_selected(supervisor, [1, 2])
    assert supervisor.selection.state == selection_before

    supervisor.actions.redo()
    supervisor.block()
    _assert_selected(supervisor, [31, 33, 32])
    assert supervisor.selection.state == selection_after


@mark.parametrize(('action', 'group'), [('split_good', 'good'), ('split_noise', 'noise')])
def test_supervisor_split_and_label(qtbot, supervisor, action, group):
    _select(supervisor, [1, 2])
    getattr(supervisor.actions, action)([1, 2])
    supervisor.block()
    new_ids = [31, 33, 32]
    _assert_selected(supervisor, new_ids)
    # Only the cluster of the split spikes gets the group, not the remainders.
    split_cluster = int(supervisor.clustering.spike_clusters[[1, 2]][0])
    assert supervisor.cluster_meta.get('group', split_cluster) == group
    parents = {1: 'good', 2: 'noise'}
    for c in new_ids:
        if c != split_cluster:
            assert supervisor.cluster_meta.get('group', c) in parents.values()

    # One undo step reverts both the split and the label.
    supervisor.actions.undo()
    supervisor.block()
    _assert_selected(supervisor, [1, 2])
    assert all(c not in supervisor.clustering.cluster_ids for c in new_ids)

    supervisor.actions.redo()
    supervisor.block()
    assert supervisor.cluster_meta.get('group', split_cluster) == group


def test_supervisor_split_1(supervisor):
    supervisor.select_actions.select([1, 2])
    supervisor.block()

    @connect(sender=supervisor)
    def on_request_split(sender):
        return [1, 2]

    supervisor.actions.split()
    supervisor.block()
    _assert_selected(supervisor, [31, 33, 32])


def test_supervisor_split_2(gui, similarity):
    spike_clusters = np.array([0, 0, 1])

    supervisor = Supervisor(spike_clusters, similarity=similarity)
    supervisor.attach(gui)

    b = Barrier()
    connect(b('cluster_view'), event='ready', sender=supervisor.cluster_view)
    connect(b('similarity_view'), event='ready', sender=supervisor.similarity_view)
    b.wait()

    supervisor.actions.split([0])
    supervisor.block()
    _assert_selected(supervisor, [2, 3])


def test_supervisor_state(tempdir, qtbot, gui, supervisor):
    supervisor.select(1)

    cv = supervisor.cluster_view
    assert supervisor.state.cluster_view.current_sort == ('id', 'desc')
    assert supervisor.state.cluster_view.selected == [1]

    cv.sort_by('id')
    assert supervisor.state.cluster_view.current_sort == ('id', 'asc')

    cv.set_state({'current_sort': ('n_spikes', 'desc')})
    assert supervisor.state.cluster_view.current_sort == ('n_spikes', 'desc')

    cv.sort_by('id', 'desc')
    assert supervisor.shown_cluster_ids == [30, 20, 11, 10, 2, 1, 0]


def test_supervisor_label(supervisor):
    _select(supervisor, [20])
    supervisor.label('my_field', 3.14)
    supervisor.block()

    supervisor.label('my_field', 1.23, cluster_ids=30)
    supervisor.block()

    assert 'my_field' in supervisor.fields
    assert supervisor.get_labels('my_field')[20] == 3.14
    assert supervisor.get_labels('my_field')[30] == 1.23


def test_supervisor_label_rejects_metric_columns(supervisor, gui):
    # A label field replaces the metric of the same name in the cluster view, which would
    # empty the column for every cluster without the label.
    _select(supervisor, [20])
    supervisor.label('n_spikes', 5)
    supervisor.block()

    assert 'n_spikes' not in supervisor.cluster_meta.fields
    assert supervisor.get_cluster_info(20)['n_spikes'] == 2
    assert supervisor.get_cluster_info(30)['n_spikes'] == 2
    assert 'computed column' in gui.status_message

    # Other names are still labels.
    supervisor.label('my_field', 5)
    supervisor.block()
    assert supervisor.get_cluster_info(20)['my_field'] == 5


def test_supervisor_label_cluster_1(supervisor):
    _select(supervisor, [20, 30])
    supervisor.label('my_field', 3.14)
    supervisor.block()

    # Same value for the old clusters.
    l = supervisor.get_labels('my_field')
    assert l[20] == l[30] == 3.14

    up = supervisor.merge()
    supervisor.block()

    assert supervisor.get_labels('my_field')[up.added[0]] == 3.14


def test_supervisor_label_cluster_2(supervisor):
    _select(supervisor, [20])

    supervisor.label('my_field', 3.14)
    supervisor.block()

    # One of the parents.
    l = supervisor.get_labels('my_field')
    assert l[20] == 3.14
    assert l[30] is None

    up = supervisor.merge([20, 30])
    supervisor.block()

    assert supervisor.get_labels('my_field')[up.added[0]] == 3.14


def test_supervisor_label_cluster_3(supervisor):
    # Conflict: largest cluster wins.
    _select(supervisor, [20, 30])
    supervisor.label('my_field', 3.14)
    supervisor.block()

    # Create merged cluster from 20 and 30.
    up = supervisor.merge()
    new = up.added[0]
    supervisor.block()

    # It got the label of its parents.
    assert supervisor.get_labels('my_field')[new] == 3.14

    # Now, we label a smaller cluster.
    supervisor.label('my_field', 2.718, cluster_ids=[10])

    # We merge the large and small cluster together.
    up = supervisor.merge(up.added + [10])
    supervisor.block()

    # The new cluster should have the value of the first, merged big cluster, i.e. 3.14.
    assert supervisor.get_labels('my_field')[up.added[0]] == 3.14


def test_supervisor_move_1(supervisor):
    _select(supervisor, [20])
    _assert_selected(supervisor, [20])
    selection_before = supervisor.selection.snapshot()

    assert not supervisor.move('', '')

    supervisor.actions.move('noise', 'all')
    supervisor.block()
    _assert_selected(supervisor, [11])
    selection_after = supervisor.selection.snapshot()

    supervisor.actions.undo()
    supervisor.block()
    _assert_selected(supervisor, [20])
    assert supervisor.selection.state == selection_before

    supervisor.actions.redo()
    supervisor.block()
    _assert_selected(supervisor, [11])
    assert supervisor.selection.state == selection_after


def test_supervisor_move_undo_restores_table_group(supervisor):
    cluster_id = 0
    original_group = supervisor.cluster_meta.get('group', cluster_id)
    _select(supervisor, [cluster_id])

    supervisor.actions.move('good', cluster_id)
    supervisor.block()
    assert supervisor.cluster_view._model.row_by_id(cluster_id)['group'] == 'good'

    supervisor.actions.undo()
    supervisor.block()
    assert supervisor.cluster_meta.get('group', cluster_id) == original_group
    assert supervisor.cluster_view._model.row_by_id(cluster_id)['group'] == original_group


def test_supervisor_move_2(supervisor):
    _select(supervisor, [20], [10])
    _assert_selected(supervisor, [20, 10])

    supervisor.actions.move('noise', 10)
    supervisor.block()
    _assert_selected(supervisor, [20, 2])

    supervisor.actions.undo()
    supervisor.block()
    _assert_selected(supervisor, [20, 10])

    supervisor.actions.redo()
    supervisor.block()
    _assert_selected(supervisor, [20, 2])


def test_supervisor_move_3(qtbot, supervisor):
    supervisor.select_actions.next()
    supervisor.block()
    _assert_selected(supervisor, [30])

    supervisor.actions.move_best_to_noise()
    supervisor.block()
    _assert_selected(supervisor, [20])

    supervisor.actions.move_best_to_mua()
    supervisor.block()
    _assert_selected(supervisor, [11])

    supervisor.actions.move_best_to_good()
    supervisor.block()
    _assert_selected(supervisor, [2])

    assert supervisor.cluster_meta.get('group', 30) == 'noise'
    assert supervisor.cluster_meta.get('group', 20) == 'mua'
    assert supervisor.cluster_meta.get('group', 11) == 'good'


def test_supervisor_move_4(supervisor):
    _select(supervisor, [30], [20])
    _assert_selected(supervisor, [30, 20])

    supervisor.actions.move_similar_to_noise()
    supervisor.block()
    _assert_selected(supervisor, [30, 11])

    supervisor.actions.move_similar_to_mua()
    supervisor.block()
    _assert_selected(supervisor, [30, 2])

    supervisor.actions.move_similar_to_good()
    supervisor.block()
    _assert_selected(supervisor, [30, 1])

    assert supervisor.cluster_meta.get('group', 20) == 'noise'
    assert supervisor.cluster_meta.get('group', 11) == 'mua'
    assert supervisor.cluster_meta.get('group', 2) == 'good'


def test_supervisor_move_5(supervisor):
    _select(supervisor, [30], [20])
    _assert_selected(supervisor, [30, 20])

    supervisor.actions.move_all_to_noise()
    supervisor.block()
    _assert_selected(supervisor, [11, 2])

    supervisor.select_actions.next()
    supervisor.block()
    _assert_selected(supervisor, [11, 1])

    supervisor.actions.move_all_to_mua()
    supervisor.block()
    _assert_selected(supervisor, [2])

    supervisor.actions.move_all_to_good()
    supervisor.block()
    _assert_selected(supervisor, [])

    assert supervisor.cluster_meta.get('group', 30) == 'noise'
    assert supervisor.cluster_meta.get('group', 20) == 'noise'

    assert supervisor.cluster_meta.get('group', 11) == 'mua'
    assert supervisor.cluster_meta.get('group', 10) == 'mua'

    assert supervisor.cluster_meta.get('group', 2) == 'good'
    assert supervisor.cluster_meta.get('group', 1) == 'mua'


def test_supervisor_reset(qtbot, supervisor):
    supervisor.select_actions.select([10, 11])
    supervisor.block()
    _assert_selected(supervisor, [10, 11])

    supervisor.select_actions.reset_wizard()
    supervisor.block()
    _assert_selected(supervisor, [30])

    supervisor.select_actions.next()
    supervisor.block()
    _assert_selected(supervisor, [30, 20])
    assert supervisor.similarity_view._selected_color_index(20) == 1

    supervisor.select_actions.next()
    supervisor.block()
    _assert_selected(supervisor, [30, 11])
    assert supervisor.similarity_view._selected_color_index(11) == 1

    supervisor.select_actions.previous()
    supervisor.block()
    _assert_selected(supervisor, [30, 20])
    assert supervisor.similarity_view._selected_color_index(20) == 1

    supervisor.select_actions.unselect_similar()
    supervisor.block()
    _assert_selected(supervisor, [30])

    supervisor.select_actions.next()
    supervisor.block()
    assert supervisor.similarity_view._selected_color_index(supervisor.selected_similar[0]) == 1


def test_supervisor_nav(qtbot, supervisor):
    supervisor.select_actions.reset_wizard()
    supervisor.block()
    _assert_selected(supervisor, [30])

    supervisor.select_actions.next_best()
    supervisor.block()
    _assert_selected(supervisor, [20])

    supervisor.select_actions.previous_best()
    supervisor.block()
    _assert_selected(supervisor, [30])

    supervisor.select_actions.first()
    qtbot.wait(100)
    _assert_selected(supervisor, [30])

    supervisor.select_actions.last()
    qtbot.wait(100)
    _assert_selected(supervisor, [1])


def test_supervisor_wizard_primary_navigation_clears_similar(supervisor):
    supervisor.cluster_view.debouncer.delay = 60_000
    supervisor.similarity_view.debouncer.delay = 60_000

    supervisor.select_actions.reset_wizard()
    supervisor.block()
    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == []

    supervisor.select_actions.next()
    supervisor.block()
    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == [20]

    supervisor.select_actions.next_best()
    supervisor.block()
    assert supervisor.selected_clusters == [20]
    assert supervisor.selected_similar == []
    assert supervisor.similarity_view.get_selected_ids() == []

    supervisor.select_actions.previous_best()
    supervisor.block()
    assert supervisor.selected_clusters == [30]
    assert supervisor.selected_similar == []


@mark.parametrize('merge_mode', [False, True])
def test_debounced_similarity_batch_matches_sequential_reduction(supervisor, merge_mode):
    from phy.cluster._selection import CurationSelectionController

    _select(supervisor, [30])
    if merge_mode:
        supervisor.toggle_merge_mode()
    view = supervisor.similarity_view
    view.select([1, 11, 20])
    supervisor.block()
    view.sort_by('id', 'asc')
    initial = supervisor.selection.state
    events = []

    @connect(event='select', sender=supervisor)
    def selected(sender, cluster_ids, **kwargs):
        events.append((cluster_ids, kwargs))

    try:
        view.debouncer.delay = 60_000
        view.debouncer._last_submission_time = default_timer()
        view.select_toggle(11)
        view.next()
        view.select_until(20)
        view.select_toggle(1)
        payload = next(iter(view.debouncer.pending_functions.values()))[1][0]
        operations = payload['kwargs']['_selection_mutations']
        expected = CurationSelectionController(initial)
        expected.apply_similarity_mutations(operations, supervisor._presentation_order_from_tables)
        view.debouncer.flush()
        assert supervisor.selection.state == expected.state
        assert len(events) == 1
        assert events[0][1] == {}
        assert tuple(view._selected_ids) == supervisor.selection.state.similar_ids
    finally:
        unconnect(selected)


def test_pending_similarity_batch_retains_hidden_ids_and_reference_reset(supervisor):
    _select(supervisor, [30], [1, 11, 20])
    view = supervisor.similarity_view
    view.filter('id != 11')
    view.debouncer.delay = 60_000
    view.debouncer._last_submission_time = default_timer()
    view.select_toggle(1)
    view.select_toggle(20)
    view.debouncer.flush()
    assert supervisor.selection.state.similar_ids == (11,)
    assert view.get_selected_ids() == []

    view.select_toggle(1)
    view.select_toggle(20)
    supervisor.cluster_view.select([10])
    supervisor.cluster_view.debouncer.flush()
    view.debouncer.flush()
    assert supervisor.selection.state.cluster_ids == (10,)
    assert supervisor.selection.state.similar_ids == ()
    assert view._pending_selection_mutations == []


def test_rapid_next_actions_keep_ordered_selection_chain(qtbot, supervisor):
    _select(supervisor, [30], [1])
    view = supervisor.similarity_view
    view.sort_by('id', 'asc')
    view.debouncer.delay = 60_000
    view.debouncer._last_submission_time = default_timer()
    for _ in range(3):
        supervisor.select_actions.next()
        qtbot.wait(1)
    assert view.debouncer.has_pending
    assert supervisor.selected_similar == [1]
    view.debouncer.flush()
    assert supervisor.selected_similar == view.get_selected_ids()
    assert not supervisor.task_logger._processing


def test_settle_selection_drains_observer_generated_operations(supervisor):
    _select(supervisor, [30], [1])
    view = supervisor.similarity_view
    view.debouncer.delay = 60_000
    view.debouncer._last_submission_time = default_timer()
    view.select([11])
    calls = []

    @connect(event='select', sender=supervisor)
    def selected(sender, cluster_ids):
        calls.append(cluster_ids)
        if len(calls) == 1:
            view.select([20])

    try:
        supervisor._settle_selection()
        assert supervisor.selected_similar == [20]
        assert not view.debouncer.has_pending
        assert calls == [[30, 11], [30, 20]]
    finally:
        unconnect(selected)


def test_settle_selection_rejects_reentrant_curation(supervisor):
    _select(supervisor, [30], [1])
    view = supervisor.similarity_view
    view.debouncer.delay = 60_000
    view.debouncer._last_submission_time = default_timer()
    view.select([11])
    assignments = supervisor.clustering.spike_clusters.copy()

    @connect(event='select', sender=supervisor)
    def selected(sender, cluster_ids):
        supervisor.merge()

    try:
        with raises(RuntimeError, match='selection observers'):
            supervisor._settle_selection()
        ae(supervisor.clustering.spike_clusters, assignments)
        assert not supervisor._settling_selection
    finally:
        unconnect(selected)


def test_role_transfer_settles_other_pending_similarity_members(supervisor):
    _select(supervisor, [30], [1])
    view = supervisor.similarity_view
    view.debouncer.delay = 60_000
    view.debouncer._last_submission_time = default_timer()
    view.select_toggle(11)
    supervisor.transfer_cluster(1)
    assert supervisor.selection.state.cluster_ids == (30, 1)
    assert supervisor.selection.state.similar_ids == (11,)
    view.debouncer.flush()
    assert supervisor.selection.state.similar_ids == (11,)


def test_never_settling_selection_observer_blocks_curation(supervisor):
    _select(supervisor, [30], [1])
    view = supervisor.similarity_view
    view.debouncer.delay = 60_000
    view.debouncer._last_submission_time = default_timer()
    view.select([11])
    assignments = supervisor.clustering.spike_clusters.copy()

    @connect(event='select', sender=supervisor)
    def selected(sender, cluster_ids):
        view.select([1] if supervisor.selected_similar == [11] else [11])

    try:
        with raises(RuntimeError, match='did not settle'):
            supervisor.merge()
        ae(supervisor.clustering.spike_clusters, assignments)
        assert not supervisor._settling_selection
    finally:
        unconnect(selected)
        view.debouncer.flush()


def test_supervisor_inherited_group_survives_later_label_undo(supervisor):
    # A merged cluster inherits its parents' group outside the undo stack. Undoing a later,
    # unrelated label change must not drop the inherited group.
    _select(supervisor, [1, 11])  # both good
    up = supervisor.merge()
    supervisor.block()
    merged = up.added[0]
    assert supervisor.cluster_meta.get('group', merged) == 'good'

    supervisor.label('group', 'mua', cluster_ids=[30])
    supervisor.block()
    assert supervisor.cluster_meta.get('group', 30) == 'mua'

    supervisor.undo()
    supervisor.block()
    assert supervisor.cluster_meta.get('group', 30) is None
    assert supervisor.cluster_meta.get('group', merged) == 'good'

    supervisor.redo()
    supervisor.block()
    assert supervisor.cluster_meta.get('group', 30) == 'mua'
    assert supervisor.cluster_meta.get('group', merged) == 'good'


def test_supervisor_merge_undo_does_not_label_unlabeled_parent(supervisor):
    # Undoing a merge restores the parents. An unlabeled parent must stay unlabeled rather
    # than inherit the group that the merged cluster took from the other parent.
    _select(supervisor, [1, 30])  # good, unlabeled
    up = supervisor.merge()
    supervisor.block()
    merged = up.added[0]
    assert supervisor.cluster_meta.get('group', merged) == 'good'

    supervisor.undo()
    supervisor.block()
    assert supervisor.cluster_meta.get('group', 1) == 'good'
    assert supervisor.cluster_meta.get('group', 30) is None


# ------------------------------------------------------------------------------
# Unit classifier suggestions
# ------------------------------------------------------------------------------

# Clusters 0 (noise), 1 (good), 10 (mua) and 11 (good) have a group; 2, 20 and 30 have none.
_SUGGESTIONS = {
    0: ('good', 0.99),
    1: ('mua', 0.97),
    2: ('good', 0.99),
    11: ('good', 0.99),
    20: ('noise', 0.96),
    30: ('mua', 0.80),
}


def _groups(supervisor):
    return {c: supervisor.cluster_meta.get('group', c) for c in supervisor.clustering.cluster_ids}


def _bulk_accepted(supervisor):
    if 'bulk_accepted' not in supervisor.cluster_meta.fields:
        return {}
    labels = supervisor.get_labels('bulk_accepted')
    return {c: value for c, value in labels.items() if value is not None}


def test_supervisor_accept_suggestion(supervisor):
    supervisor.label_suggestions = _SUGGESTIONS.get
    assert supervisor.get_label_suggestion(20) == ('noise', 0.96)
    assert supervisor.get_label_suggestion(10) is None
    before = _groups(supervisor)

    _select(supervisor, [20])
    selection_before = supervisor.selection.snapshot()
    supervisor.actions.accept_suggestion()
    supervisor.block()
    assert _groups(supervisor) == {**before, 20: 'noise'}
    assert not _bulk_accepted(supervisor)
    # The wizard moves on, as after a move.
    _assert_selected(supervisor, [11])
    assert supervisor.is_dirty()

    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before
    _assert_selected(supervisor, [20])
    assert supervisor.selection.state == selection_before

    supervisor.actions.redo()
    supervisor.block()
    assert _groups(supervisor) == {**before, 20: 'noise'}


def test_supervisor_accept_suggestion_on_chosen_clusters_overrides_their_group(supervisor):
    supervisor.label_suggestions = _SUGGESTIONS.get
    before = _groups(supervisor)
    # Cluster 1 is good and suggested mua; cluster 10 has no suggestion.
    _select(supervisor, [1, 10, 30])
    supervisor.actions.accept_suggestion()
    supervisor.block()
    assert _groups(supervisor) == {**before, 1: 'mua', 30: 'mua'}

    # One undo step restores every cluster.
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before


def test_supervisor_accept_suggestion_without_suggestion_changes_nothing(supervisor, gui):
    before = _groups(supervisor)
    _select(supervisor, [20])
    supervisor.actions.accept_suggestion()
    supervisor.block()
    assert _groups(supervisor) == before
    assert 'no suggestion' in gui.status_message
    assert not supervisor.is_dirty()

    supervisor.label_suggestions = _SUGGESTIONS.get
    _select(supervisor, [10])
    supervisor.actions.accept_suggestion()
    supervisor.block()
    assert _groups(supervisor) == before
    assert not supervisor.is_dirty()
    # The queue is not left waiting for an event that will never come.
    supervisor.actions.move('good', 'all')
    supervisor.block()
    assert _groups(supervisor)[10] == 'good'


def test_supervisor_accept_suggestions_above(supervisor, gui):
    supervisor.label_suggestions = _SUGGESTIONS.get
    before = _groups(supervisor)
    _select(supervisor, [30])
    selection_before = supervisor.selection.snapshot()

    supervisor.actions.accept_suggestions_above(0.95)
    supervisor.block()
    # Only clusters without a group change, and only above the threshold: clusters 0 and 1
    # keep the group that a person gave them although the suggestion differs.
    assert _groups(supervisor) == {**before, 2: 'good', 20: 'noise'}
    assert _bulk_accepted(supervisor) == {2: 'good', 20: 'noise'}
    assert 'bulk_accepted' in supervisor.columns
    assert 'Accepted 2 suggestions' in gui.status_message
    assert '1 good, 0 mua, 1 noise' in gui.status_message
    # The selection is left as it was.
    assert supervisor.selection.state == selection_before
    row = supervisor.cluster_view._model.row_by_id(20)
    assert (row['group'], row['bulk_accepted']) == ('noise', 'noise')

    # One undo step removes the groups and the marks together.
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before
    assert not _bulk_accepted(supervisor)

    supervisor.actions.redo()
    supervisor.block()
    assert _groups(supervisor) == {**before, 2: 'good', 20: 'noise'}
    assert _bulk_accepted(supervisor) == {2: 'good', 20: 'noise'}

    # A lower threshold later only reaches the clusters that still have no group.
    supervisor.actions.accept_suggestions_above('0.5')
    supervisor.block()
    assert _groups(supervisor) == {**before, 2: 'good', 20: 'noise', 30: 'mua'}
    assert _bulk_accepted(supervisor) == {2: 'good', 20: 'noise', 30: 'mua'}


def test_supervisor_accept_suggestions_above_treats_unsorted_as_no_group(supervisor):
    supervisor.label_suggestions = _SUGGESTIONS.get
    supervisor.move('unsorted', [0])
    supervisor.block()
    supervisor.actions.accept_suggestions_above(0.98)
    supervisor.block()
    assert _groups(supervisor)[0] == 'good'
    assert _bulk_accepted(supervisor) == {0: 'good', 2: 'good'}


def test_supervisor_accept_suggestions_above_only_reaches_shown_clusters(supervisor):
    supervisor.label_suggestions = _SUGGESTIONS.get
    before = _groups(supervisor)
    supervisor.filter('id < 10')
    supervisor.block()
    supervisor.actions.accept_suggestions_above(0.5)
    supervisor.block()
    assert _groups(supervisor) == {**before, 2: 'good'}


def test_supervisor_accept_suggestions_above_rejects_invalid_thresholds(supervisor, gui):
    supervisor.label_suggestions = _SUGGESTIONS.get
    before = _groups(supervisor)
    for threshold in ('abc', 0, -1, 1.5, 95):
        gui.status_message = ''
        supervisor.actions.accept_suggestions_above(threshold)
        supervisor.block()
        assert _groups(supervisor) == before
        assert 'between 0 and 1' in gui.status_message
    assert not supervisor.is_dirty()

    supervisor.label_suggestions = None
    supervisor.actions.accept_suggestions_above(0.5)
    supervisor.block()
    assert _groups(supervisor) == before
    assert 'no suggestion' in gui.status_message


def test_supervisor_verifying_a_bulk_accepted_cluster_clears_its_mark(supervisor):
    supervisor.label_suggestions = _SUGGESTIONS.get
    supervisor.actions.accept_suggestions_above(0.95)
    supervisor.block()
    assert _bulk_accepted(supervisor) == {2: 'good', 20: 'noise'}

    # Accepting the suggestion for the selected cluster verifies it.
    _select(supervisor, [2])
    supervisor.actions.accept_suggestion()
    supervisor.block()
    assert supervisor.cluster_meta.get('group', 2) == 'good'
    assert _bulk_accepted(supervisor) == {20: 'noise'}

    supervisor.actions.undo()
    supervisor.block()
    assert _bulk_accepted(supervisor) == {2: 'good', 20: 'noise'}

    # Moving a cluster to another group leaves a mark that no longer equals the group.
    supervisor.move('good', [20])
    supervisor.block()
    assert supervisor.cluster_meta.get('group', 20) == 'good'
    assert supervisor.cluster_meta.get('bulk_accepted', 20) == 'noise'


def test_supervisor_merge_inherits_the_bulk_accepted_mark(supervisor):
    supervisor.label_suggestions = _SUGGESTIONS.get
    supervisor.actions.accept_suggestions_above(0.95)
    supervisor.block()
    # Cluster 2 was accepted in bulk as good; cluster 11 was labelled good by a person.
    _select(supervisor, [2, 11])
    up = supervisor.merge()
    supervisor.block()
    merged = up.added[0]
    assert supervisor.cluster_meta.get('group', merged) == 'good'
    # The merged cluster holds unverified spikes: it stays marked.
    assert supervisor.cluster_meta.get('bulk_accepted', merged) == 'good'

    supervisor.undo()
    supervisor.block()
    assert _bulk_accepted(supervisor) == {2: 'good', 20: 'noise'}
    assert supervisor.cluster_meta.get('bulk_accepted', 11) is None


def test_supervisor_accept_suggestions_are_unavailable_in_merge_mode(supervisor):
    supervisor.label_suggestions = _SUGGESTIONS.get
    before = _groups(supervisor)
    _select(supervisor, [30], [20])
    supervisor.toggle_merge_mode()
    supervisor.block()
    assert supervisor.selection.state.is_merge_mode
    supervisor.actions.accept_suggestion()
    supervisor.actions.accept_suggestions_above(0.5)
    supervisor.block()
    assert supervisor.accept_suggestion([20]) is None
    assert supervisor.accept_suggestions_above(0.5) is None
    assert _groups(supervisor) == before


def test_supervisor_saves_the_bulk_accepted_marks(supervisor):
    supervisor.label_suggestions = _SUGGESTIONS.get
    supervisor.actions.accept_suggestions_above(0.95)
    supervisor.block()
    saved = {}

    @connect(sender=supervisor)
    def on_save_clustering(sender, spike_clusters, groups, *labels):
        saved.update(dict(labels))
        saved['groups'] = groups

    supervisor.save()
    unconnect(on_save_clustering)
    assert saved['groups'][2] == 'good'
    assert saved['groups'][30] == 'unsorted'
    assert {c: v for c, v in saved['bulk_accepted'].items() if v} == {2: 'good', 20: 'noise'}


def test_supervisor_refresh_cluster_metrics(supervisor):
    values = dict.fromkeys(supervisor.clustering.cluster_ids, 2)
    supervisor.cluster_metrics['n_spikes'] = values.get
    values[20] = 7
    values[30] = 9
    # Only the requested clusters and columns are refreshed; unknown clusters are ignored.
    supervisor.refresh_cluster_metrics([20, 12345], ['n_spikes'])
    model = supervisor.cluster_view._model
    assert model.row_by_id(20)['n_spikes'] == 7
    assert model.row_by_id(30)['n_spikes'] == 2
    assert supervisor.similarity_view._model.row_by_id(20) is None or (
        supervisor.similarity_view._model.row_by_id(20)['n_spikes'] == 7
    )


# ------------------------------------------------------------------------------
# Reject low-amplitude clusters
# ------------------------------------------------------------------------------

# 1 is good, 10 mua, 30 unlabeled; 0 is already noise. 11 and 20 have no usable value.
_AMPLITUDES = {0: 1.0, 1: 5.0, 2: 10.0, 10: 9.9, 11: None, 20: float('nan'), 30: 3.0}


def test_supervisor_reject_low_amplitude(supervisor, gui):
    supervisor.cluster_metrics['Amplitude'] = _AMPLITUDES.get
    before = _groups(supervisor)
    _select(supervisor, [20])

    # The default threshold is 10, and the comparison is strict.
    supervisor.actions.reject_low_amplitude()
    supervisor.block()
    assert _groups(supervisor) == {**before, 1: 'noise', 10: 'noise', 30: 'noise'}
    assert 'Moved 3 clusters' in gui.status_message
    assert '1 were good, 1 mua' in gui.status_message

    # One undo step restores every cluster.
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before


def test_supervisor_reject_low_amplitude_threshold(supervisor, gui):
    supervisor.cluster_metrics['Amplitude'] = _AMPLITUDES.get
    before = _groups(supervisor)
    for threshold in (0, -1, 'x', float('nan')):
        supervisor.actions.reject_low_amplitude(threshold)
        supervisor.block()
    assert _groups(supervisor) == before
    assert 'positive number' in gui.status_message

    supervisor.actions.reject_low_amplitude('4')
    supervisor.block()
    assert _groups(supervisor) == {**before, 30: 'noise'}


def test_supervisor_reject_low_amplitude_without_column(supervisor, gui):
    before = _groups(supervisor)
    supervisor.actions.reject_low_amplitude(10)
    supervisor.block()
    assert _groups(supervisor) == before
    assert 'no `Amplitude` column' in gui.status_message
    assert not supervisor.is_dirty()
