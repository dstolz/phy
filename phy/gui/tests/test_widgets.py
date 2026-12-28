"""Test widgets."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import sys
from functools import partial

import numpy as np
from phylib.utils import connect, unconnect
from pytest import fixture, mark, raises

from phy.utils.selection import SelectionIntent, SelectionMutation

from ..qt import QApplication, QEvent, QHeaderView, QMimeData, QMouseEvent, QPoint, Qt
from ..widgets import (
    Barrier,
    IPythonView,
    KeyValueWidget,
    Table,
    ViewSettingsDialog,
    _compare_values,
    _normalize_sort_keys,
)
from . import show_and_wait
from .test_qt import _block

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


def _assert(f, expected):
    _out = []
    f(lambda x: _out.append(x))
    _block(lambda: _out == [expected])


def _wait_until_table_ready(qtbot, table):
    b = Barrier()
    connect(b(1), event='ready', sender=table)

    qtbot.addWidget(table)
    show_and_wait(qtbot, table)
    b.wait()


@fixture
def table(qtbot):
    columns = ['id', 'count']
    data = [
        {
            'id': i,
            'count': 100 - 10 * i,
            'float': float(i),
            'is_masked': i in (2, 3, 5),
        }
        for i in range(10)
    ]
    table = Table(columns=columns, value_names=['id', 'count', {'data': ['is_masked']}], data=data)
    _wait_until_table_ready(qtbot, table)

    yield table

    table.close()


# ------------------------------------------------------------------------------
# Test key value widget
# ------------------------------------------------------------------------------


def test_table_cluster_drag_drop_policy_and_payload(table, qtbot):
    target = Table(columns=['id'], data=[{'id': 10}, {'id': 11}])
    qtbot.addWidget(target)
    table.configure_cluster_drag_drop('similarity', drag_selected_rows=True)
    target.configure_cluster_drag_drop('merge', accepted_roles=('similarity',))
    table.set_selected_ids((1, 2))

    assert table._drag_ids_for_index(table._proxy_index_for_id(1)) == (1, 2)
    assert table._drag_ids_for_index(table._proxy_index_for_id(3)) == (3,)
    count_index = table._proxy_index_for_id(3).sibling(3, table.columns.index('count'))
    assert table.table_view._drag_preview_index(count_index).column() == table.columns.index('id')
    assert table._proxy_index_for_id(1).flags() & Qt.ItemIsDragEnabled
    assert target._proxy_index_for_id(10).flags() & Qt.ItemIsDropEnabled
    unrelated = Table(columns=['id'], data=[{'id': 20}])
    qtbot.addWidget(unrelated)
    assert not unrelated.table_view.acceptDrops()
    assert not unrelated._proxy_index_for_id(20).flags() & Qt.ItemIsDropEnabled

    started = []
    table.table_view.startDrag = lambda actions: started.append(actions)
    index = table._proxy_index_for_id(3)
    pos = table.table_view.visualRect(index).center()
    qtbot.mousePress(table.table_view.viewport(), Qt.LeftButton, pos=pos)
    end = pos + type(pos)(QApplication.startDragDistance() + 1, 0)
    table.table_view.mouseMoveEvent(
        QMouseEvent(QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
    )
    qtbot.mouseRelease(table.table_view.viewport(), Qt.LeftButton, pos=pos)
    assert started

    mime = QMimeData()
    mime.setData('application/x-phy-cluster-ids', b'[1, 2, 2]')
    assert target.cluster_ids_from_mime(mime) == (1, 2)
    assert target.accepts_cluster_drop(table, (1, 2))
    numpy_mime = table._cluster_ids_to_mime((np.int64(1), np.int32(2)))
    assert bytes(numpy_mime.data('application/x-phy-cluster-ids')) == b'[1, 2]'
    with raises(TypeError, match='integer IDs'):
        table._cluster_ids_to_mime((1, 'spikes'))

    drops = []

    @connect(event='cluster_drop', sender=target)
    def on_cluster_drop(sender, payload):
        drops.append(payload)

    class DragEvent:
        def __init__(self):
            self.accepted = False

        def source(self):
            return table.table_view

        def mimeData(self):
            return mime

        def pos(self):
            return target.table_view.visualRect(target._proxy_index_for_id(10)).center()

        def acceptProposedAction(self):
            self.accepted = True

        def ignore(self):
            self.accepted = False

    drag_event = DragEvent()
    target.table_view.dragEnterEvent(drag_event)
    target.table_view.dragMoveEvent(drag_event)
    target.table_view.dropEvent(drag_event)
    assert drag_event.accepted
    assert drops == [{'source': table, 'cluster_ids': (1, 2), 'insertion': 1}]
    unconnect(on_cluster_drop)

    invalid = QMimeData()
    invalid.setData('application/x-phy-cluster-ids', b'[1, "spikes"]')
    assert target.cluster_ids_from_mime(invalid) == ()
    table.configure_cluster_drag_drop(None)
    assert not table.table_view.dragEnabled()


def test_table_drag_preview_marks_an_insertion_boundary_without_reordering(table):
    table.configure_cluster_drag_drop('merge', accepted_roles=('merge',))
    view = table.table_view
    before = table._visible_ids()
    first = view.visualRect(table._proxy_index_for_id(0))
    second = view.visualRect(table._proxy_index_for_id(1))

    view._update_drop_preview(first.topLeft())
    assert view._drop_insertion == 0
    assert view._drop_indicator_y is not None
    assert table._visible_ids() == before

    view._update_drop_preview(second.center())
    assert view._drop_insertion == 2
    assert table._visible_ids() == before

    view._clear_drop_preview()
    assert view._drop_insertion is None
    assert view._drop_indicator_y is None


def test_table_hover_is_row_wide_without_selecting(table):
    assert table.get_selected_ids() == []
    table._set_hovered_row(3)
    assert table._hovered_row_id == 3
    assert table.get_selected_ids() == []

    table._set_hovered_row(None)
    assert table._hovered_row_id is None


def test_key_value_1(qtbot):
    widget = KeyValueWidget()
    qtbot.addWidget(widget)
    show_and_wait(qtbot, widget)

    widget.add_pair('my text', 'some text')
    widget.add_pair('my text multiline', 'some\ntext', 'multiline')
    widget.add_pair('my float', 3.5)
    widget.add_pair('my int', 3)
    widget.add_pair('my bool', True)
    widget.add_pair('my list', [1, 5])

    widget.get_widget('my bool').setChecked(False)
    widget.get_widget('my list[0]').setValue(2)

    assert widget.to_dict() == {
        'my text': 'some text',
        'my text multiline': 'some\ntext',
        'my float': 3.5,
        'my int': 3,
        'my bool': False,
        'my list': [2, 5],
    }

    # qtbot.stop()
    widget.close()


def test_key_value_long_tooltip(qtbot):
    # Qt shows a line of plain text on one line of the screen, however long.
    widget = KeyValueWidget()
    qtbot.addWidget(widget)
    widget.add_pair('n', 1, 'int', tooltip='word ' * 40 + '\nSecond paragraph.')
    lines = widget.get_widget('n').toolTip().splitlines()
    assert max(map(len, lines)) <= 80
    assert lines[-1] == 'Second paragraph.'
    assert ' '.join(lines[:-1]).split() == ['word'] * 40


def test_view_settings_dialog(qtbot):
    fields = [
        {
            'name': 'use_total',
            'label': 'Use shared total budget',
            'default': False,
            'vtype': 'bool',
            'tooltip': 'Bound the work shared by all selected clusters.',
        },
        {
            'name': 'total',
            'label': 'Shared total spikes',
            'default': 400,
            'vtype': 'int',
            'minimum': 1,
            'maximum': 1000,
            'suffix': ' spikes',
            'enabled_by': 'use_total',
        },
    ]
    dialog = ViewSettingsDialog('View settings', fields)
    qtbot.addWidget(dialog)

    total = dialog.form.get_widget('total')
    assert not total.isEnabled()
    dialog.form.get_widget('use_total').setChecked(True)
    total.setValue(600)

    assert total.isEnabled()
    assert dialog.values() == {'total': 600, 'use_total': True}


# ------------------------------------------------------------------------------
# Test IPython view
# ------------------------------------------------------------------------------


@mark.filterwarnings('ignore')
def test_ipython_view_1(qtbot):
    view = IPythonView()
    view.show()
    view.start_kernel()
    kernel = view.kernel
    view.stop()
    assert not kernel.iopub_thread.thread.is_alive()
    qtbot.wait(10)
    view.close()


@mark.filterwarnings('ignore')
def test_ipython_view_2(qtbot, tempdir):
    from ..gui import GUI

    gui = GUI(config_dir=tempdir)
    gui.set_default_actions()

    view = IPythonView()
    view.show()

    view.attach(gui)  # start the kernel and inject the GUI

    gui.show()
    view.dock.close()
    qtbot.wait(10)
    gui.close()
    qtbot.wait(10)


# ------------------------------------------------------------------------------
# Test table
# ------------------------------------------------------------------------------


def test_barrier_1(qtbot, table):
    table.select([1])

    b = Barrier()
    table.get_selected(b(1))
    table.get_next_id(b(2))
    assert not b.have_all_finished()

    @b.after_all_finished
    def after():
        assert b.result(1)[0][0] == [1]
        assert b.result(2)[0][0] == 4

    b.wait()
    assert b.result(1) and b.result(2)


def test_table_empty_1(qtbot):
    table = Table()
    _wait_until_table_ready(qtbot, table)
    assert table.debouncer
    table.close()


def test_table_debounce_delay(qtbot):
    table = Table(debounce_delay=17)
    _wait_until_table_ready(qtbot, table)
    assert table.debouncer.delay == 17
    table.close()


def test_table_invalid_column(qtbot):
    table = Table(data=[{'id': 0, 'a': 'b'}], columns=['id', 'u'])
    qtbot.addWidget(table)
    show_and_wait(qtbot, table)
    table.close()


def test_table_0(qtbot, table):
    assert table.filter_edit.focusPolicy() == Qt.ClickFocus
    table.filter_edit.clearFocus()
    qtbot.mouseClick(table.filter_edit, Qt.LeftButton)
    assert table.filter_edit.hasFocus()


def test_table_filter_double_click_selection_remains_editable(qtbot, table):
    qtbot.mouseClick(table.filter_edit, Qt.LeftButton)
    table.filter_edit.setText('cluster 12')
    qtbot.mouseDClick(table.filter_edit, Qt.LeftButton)
    assert table.filter_edit.hasFocus()
    assert table.filter_edit.hasSelectedText()
    qtbot.keyClicks(table.filter_edit, 'x')
    assert table.filter_edit.text() != 'cluster 12'
    qtbot.keyClick(table.filter_edit, Qt.Key_Backspace)
    assert table.filter_edit.text() != 'x'


def test_table_filter_apply_and_release(qtbot, table):
    qtbot.mouseClick(table.filter_edit, Qt.LeftButton)
    table.filter_edit.setText('id >= 2')
    qtbot.keyClick(table.filter_edit, Qt.Key_Return)
    assert not table.filter_edit.hasFocus()

    qtbot.mouseClick(table.filter_edit, Qt.LeftButton)
    table.filter_edit.setText('id >= 3')
    qtbot.keyClick(table.filter_edit, Qt.Key_Escape)
    assert not table.filter_edit.hasFocus()
    assert table.filter_edit.text() == ''
    _assert(table.get_selected, [])

    qtbot.mouseClick(table.filter_edit, Qt.LeftButton)
    assert table.filter_edit.hasFocus()
    index = table._proxy.index(0, 0)
    qtbot.mouseClick(
        table.table_view.viewport(),
        Qt.LeftButton,
        pos=table.table_view.visualRect(index).center(),
    )
    assert not table.filter_edit.hasFocus()


def test_table_1(qtbot, table):
    assert table.is_ready()

    table.select([1, 2])
    _assert(table.get_selected, [1, 2])


def test_table_set_selected_ids_is_a_silent_projection(table):
    events = []

    @connect(sender=table)
    def on_select(sender, obj):
        events.append(obj)

    payload = table.set_selected_ids([2, 1, 2, 999])

    assert payload['selected'] == [2, 1]
    assert table.get_selected_ids() == [2, 1]
    assert events == []

    unconnect(on_select)


def test_table_selection_events_include_structured_mutations(table):
    events = []

    @connect(event='select', sender=table)
    def on_select(sender, payload):
        events.append(payload)

    table.select([1])
    replace = events[-1]['kwargs']['_selection_mutation']
    assert replace == SelectionMutation(SelectionIntent.REPLACE, (), (1,), (1,), ())

    table.select_toggle(3)
    toggle = events[-1]['kwargs']['_selection_mutation']
    assert toggle == SelectionMutation(SelectionIntent.TOGGLE, (1,), (1, 3), (3,), ())

    table.select_until(5)
    extend = events[-1]['kwargs']['_selection_mutation']
    assert extend == SelectionMutation(SelectionIntent.EXTEND, (1, 3), (1, 3, 4, 5), (4, 5), ())

    table.select([])
    clear = events[-1]['kwargs']['_selection_mutation']
    assert clear == SelectionMutation(SelectionIntent.CLEAR, (1, 3, 4, 5), (), (), (1, 3, 4, 5))

    # Programmatic projection remains intentionally silent.
    table.set_selected_ids([1])
    assert len(events) == 4
    table.next()
    navigate = events[-1]['kwargs']['_selection_mutation']
    assert navigate == SelectionMutation(SelectionIntent.NAVIGATE, (1,), (4,), (4,), (1,))
    unconnect(on_select)


def test_table_uses_explicit_selected_color_mapping(table):
    table.set_selected_ids([1, 3])
    table.set_selected_index_mapping({1: 1, 3: 4})

    assert table._selected_color_index(1) == 1
    assert table._selected_color_index(3) == 4
    with raises(TypeError, match='mapping'):
        table.set_selected_index_mapping([1, 3])
    with raises(ValueError, match='non-negative'):
        table.set_selected_index_mapping({1: -1})


def test_table_mutation_retains_filtered_selected_ids(table):
    payloads = []

    @connect(event='select', sender=table)
    def on_select(sender, payload):
        payloads.append(payload)

    table.select([1, 4])
    table.filter('id < 2')
    table.select_toggle(1)

    mutation = payloads[-1]['kwargs']['_selection_mutation']
    assert mutation == SelectionMutation(SelectionIntent.TOGGLE, (1, 4), (4,), (), (1,))
    assert payloads[-1]['selected'] == []
    unconnect(on_select)


def test_table_batch_update_fits_once(table):
    fit_calls = []
    table._fit_columns = lambda: fit_calls.append(True)

    with table.batch_update():
        table.add({'id': 10, 'count': 10})
        table.change({'id': 10, 'count': 11})
        table.remove([10])

    assert fit_calls == [True]


def test_table_add_remove_and_sparse_change(table):
    table.select([1, 2])
    table.add_remove([{'id': 10, 'count': 10}], [1, 3])

    assert table._model.row_by_id(1) is None
    assert table._model.row_by_id(3) is None
    assert table._model.row_by_id(10)['count'] == 10
    assert table.get_selected_ids() == [2]

    fit_calls = []
    table._fit_columns = lambda: fit_calls.append(True)
    table.change({'id': 10, 'count': 11})
    table.change({'id': 999, 'count': 12})

    assert table._model.row_by_id(10)['count'] == 11
    assert fit_calls == [True]


def test_table_row_height_is_fitted_once(qtbot):
    table = Table()
    _wait_until_table_ready(qtbot, table)
    fit_calls = []
    table.table_view.resizeRowsToContents = lambda: fit_calls.append(True)

    table.add({'id': 1})
    table.add({'id': 2})
    table.remove_all_and_add([{'id': 3}])

    assert fit_calls == [True]
    assert table.table_view.verticalHeader().sectionResizeMode(0) == QHeaderView.Fixed
    table.close()


def test_table_column_texts(qtbot):
    table = Table(columns=['id', 'state'], data=[{'id': i, 'state': None} for i in range(3)])
    _wait_until_table_ready(qtbot, table)
    view = table.table_view
    before = view.columnWidth(1)
    table.set_column_texts({'state': 'a rather long state', 'missing': 'x'})
    width = view.columnWidth(1)
    assert width > before
    # Enough for the text when it comes.
    table.change([{'id': 1, 'state': 'a rather long state'}])
    assert view.columnWidth(1) == width >= view.sizeHintForColumn(1)

    # The width that the user gives is kept, until the table is built again.
    view.setColumnWidth(1, before)
    table.set_column_texts({'state': 'a rather long state'})
    assert view.columnWidth(1) == before
    table.close()


def test_table_row_plain_right_click(qtbot, table):
    clicked = []

    @connect(sender=table)
    def on_row_right_click(sender, row_id):
        clicked.append(row_id)

    table.select([1, 2])
    index = table._proxy.index(4, 0)
    pos = table.table_view.visualRect(index).center()

    qtbot.mouseClick(table.table_view.viewport(), Qt.RightButton, pos=pos)
    _block(lambda: clicked == [4])
    _assert(table.get_selected, [1, 2])

    control_modifier = Qt.MetaModifier if sys.platform == 'darwin' else Qt.ControlModifier
    qtbot.mouseClick(table.table_view.viewport(), Qt.RightButton, control_modifier, pos=pos)
    qtbot.wait(10)
    assert clicked == [4]
    _assert(table.get_selected, [1, 2])
    unconnect(on_row_right_click)


def test_table_exact_id_lookup_reveals_and_selects_hidden_row(qtbot, table):
    table.filter('id < 2')
    table.filter_edit.setText('4')
    qtbot.keyClick(table.filter_edit, Qt.Key_Return)

    assert table._filter_text == ''
    assert table.filter_edit.text() == ''
    assert table.get_selected_ids() == [4]
    assert table._proxy_index_for_id(4).isValid()


def test_table_missing_id_lookup_is_non_mutating(qtbot, table, caplog):
    table.select([1, 2])
    table.filter_edit.setText('999')
    qtbot.keyClick(table.filter_edit, Qt.Key_Return)

    assert table.get_selected_ids() == [1, 2]
    assert 'not present' in caplog.text


def test_table_column_order_is_movable_and_reconciles_names(table):
    assert table.column_order() == ['id', 'count']
    table.set_column_order(['count', 'removed'])
    assert table.column_order() == ['count', 'id']
    assert not table.table_view.isColumnHidden(table.columns.index('id'))


def test_table_scroll(qtbot, table):
    table.add([{'id': 1000 + i, 'count': i} for i in range(1000)])
    qtbot.wait(50)
    table.scroll_to(1400)


def _row_is_shown(table, row_id):
    rect = table.table_view.visualRect(table._proxy_index_for_id(row_id))
    return table.table_view.viewport().rect().contains(rect)


@fixture
def long_table(qtbot):
    table = Table(columns=['id', 'count'], data=[{'id': i, 'count': i} for i in range(200)])
    _wait_until_table_ready(qtbot, table)
    table.resize(240, 180)
    qtbot.wait(1)
    yield table
    table.close()


def test_table_reveals_selection_moved_by_projection_and_navigation(long_table):
    table = long_table
    assert not _row_is_shown(table, 150)

    # A selection set by the supervisor, such as a wizard step or an undo, emits nothing.
    table.set_selected_ids([150])
    assert _row_is_shown(table, 150)

    table.set_selected_ids([3])
    assert _row_is_shown(table, 3)
    for _ in range(40):
        table.next()
        assert _row_is_shown(table, table.get_selected_ids()[-1])


def test_table_reveals_selected_row_moved_by_sort_or_change(long_table):
    table = long_table
    table.set_selected_ids([5])
    assert _row_is_shown(table, 5)

    table.sort_by('count', 'desc')
    assert _row_is_shown(table, 5)

    # Relabelling the selected row moves it to the other end of the sorted table.
    table.change([{'id': 5, 'count': 1000}])
    assert table._visible_ids()[0] == 5
    assert _row_is_shown(table, 5)


def test_table_keeps_user_scroll_when_selected_row_stays(long_table):
    table = long_table
    table.set_selected_ids([2])
    scrollbar = table.table_view.verticalScrollBar()
    scrollbar.setValue(scrollbar.maximum())
    assert not _row_is_shown(table, 2)

    # An update that leaves the selected row in place does not pull the view back to it.
    table.change([{'id': 150, 'count': 151}])
    table.filter('')
    assert scrollbar.value() == scrollbar.maximum()


def test_table_busy(qtbot, table):
    table.select([1, 2])
    table.set_busy(True)
    _l = []

    def callback(out):
        _l.append(out)

    table.eval_js('table.debouncer.isBusy', callback=callback)
    _block(lambda: _l == [True])
    table.set_busy(False)


def test_table_duplicates(qtbot, table):
    table.select([1, 1])
    _assert(table.get_selected, [1])


def test_table_nav_first_1(qtbot, table):
    table.next()
    _assert(table.get_selected, [0])
    _assert(table.get_next_id, 1)


def test_table_nav_first_2(qtbot, table):
    table.first()
    _assert(table.get_selected, [0])
    _assert(table.get_next_id, 1)


def test_table_nav_last(qtbot, table):
    table.previous()
    _assert(table.get_selected, [0])
    _assert(table.get_previous_id, None)

    table.first()
    qtbot.wait(100)

    table.last()
    qtbot.wait(100)


def test_table_nav_0(qtbot, table):
    payloads = []

    @connect(event='select', sender=table)
    def on_select(sender, obj):
        payloads.append(obj)

    table.select([4])
    assert payloads[-1]['kwargs']['_selection_mutation'].intent is SelectionIntent.REPLACE

    table.next()
    _assert(table.get_selected, [6])
    assert payloads[-1]['kwargs']['_selection_mutation'].intent is SelectionIntent.NAVIGATE

    table.previous()
    _assert(table.get_selected, [4])
    assert payloads[-1]['kwargs']['_selection_mutation'].intent is SelectionIntent.NAVIGATE
    unconnect(on_select)


def test_table_navigation_skip_masked_policy(qtbot, table):
    # Masked rows are skipped by default, including by the callback-compatible
    # navigable-ID API. The unfiltered ID API remains unchanged.
    _assert(table.get_ids, list(range(10)))
    _assert(table.get_navigable_ids, [0, 1, 4, 6, 7, 8, 9])

    table.select([1])
    table.next()
    _assert(table.get_selected, [4])
    table.previous()
    _assert(table.get_selected, [1])

    table.first()
    _assert(table.get_selected, [0])
    table.previous()
    _assert(table.get_selected, [0])

    table.last()
    _assert(table.get_selected, [9])
    table.next()
    _assert(table.get_selected, [9])


def test_table_navigation_include_masked_and_runtime_toggle(qtbot, table):
    table.skip_masked = False
    _assert(table.get_navigable_ids, list(range(10)))

    table.select([1])
    table.next()
    _assert(table.get_selected, [2])
    table.next()
    _assert(table.get_selected, [3])

    # Changing the policy takes effect immediately and a manually selected
    # masked row remains a valid anchor for sibling navigation.
    table.skip_masked = True
    table.next()
    _assert(table.get_selected, [4])

    table.skip_masked = False
    table.previous()
    _assert(table.get_selected, [3])


def test_table_navigation_include_masked_from_constructor(qtbot):
    table = Table(
        value_names=['id', {'data': ['is_masked']}],
        data=[{'id': 0}, {'id': 1, 'is_masked': True}, {'id': 2}],
        skip_masked=False,
    )
    _wait_until_table_ready(qtbot, table)

    _assert(table.get_navigable_ids, [0, 1, 2])
    table.select([0])
    table.next()
    _assert(table.get_selected, [1])

    table.close()


def test_table_navigation_respects_visible_sort_and_filter(qtbot, table):
    table.sort_by('count', 'asc')
    table.filter('id >= 2 && id <= 7')
    _assert(table.get_ids, [7, 6, 5, 4, 3, 2])
    _assert(table.get_navigable_ids, [7, 6, 4])

    table.first()
    _assert(table.get_selected, [7])
    table.next()
    _assert(table.get_selected, [6])
    table.next()
    _assert(table.get_selected, [4])
    table.next()
    _assert(table.get_selected, [4])

    table.skip_masked = False
    _assert(table.get_navigable_ids, [7, 6, 5, 4, 3, 2])
    table.next()
    _assert(table.get_selected, [3])
    table.last()
    _assert(table.get_selected, [2])


def test_table_nav_1(qtbot, table):
    _sel = []

    @connect(sender=table)
    def on_some_event(sender, items, **kwargs):
        _sel.append(items)

    table.eval_js('table.emit("some_event", 123);')

    _block(lambda: _sel == [123])

    unconnect(on_some_event)


def test_table_sort(qtbot, table):
    header = table.table_view.horizontalHeader()
    assert header.isSortIndicatorShown()

    table.select([1])
    table.next()
    table.next()
    _assert(table.get_selected, [6])

    _l = []

    @connect(sender=table)
    def on_table_sort(sender, row_ids):
        _l.append(row_ids)

    # Sort by count decreasing, and check that 0 (count 100) comes before
    # 1 (count 90). This checks that sorting works with number).
    table.sort_by('count', 'asc')

    _assert(table.get_current_sort, ['count', 'asc'])
    assert header.sortIndicatorSection() == table.columns.index('count')
    assert header.sortIndicatorOrder() == Qt.DescendingOrder
    _assert(table.get_selected, [6])
    _assert(table.get_ids, list(range(9, -1, -1)))

    table.next()
    _assert(table.get_selected, [4])

    table.sort_by('count', 'desc')
    assert header.sortIndicatorSection() == table.columns.index('count')
    assert header.sortIndicatorOrder() == Qt.AscendingOrder
    _assert(table.get_ids, list(range(10)))

    assert _l == [list(range(9, -1, -1)), list(range(10))]


def test_table_remove_all(qtbot, table):
    table.remove_all()
    _assert(table.get_ids, [])


def test_table_remove_all_and_add_1(qtbot, table):
    table.remove_all_and_add([])
    _assert(table.get_ids, [])


def test_table_remove_all_and_add_keeps_column_width(qtbot, table):
    header = table.table_view.horizontalHeader()
    width = header.sectionSize(1)

    table.remove_all_and_add({'id': 1000, 'count': 'x' * 100})
    qtbot.wait(1)

    _assert(table.get_ids, [1000])
    assert header.sectionSize(1) == width
    assert header.sectionResizeMode(1) == QHeaderView.Interactive


def test_table_remove_all_and_add_without_fitting(qtbot, table, monkeypatch):
    table.sort_by('count', 'asc')
    table.select([1])
    fit_calls = []
    monkeypatch.setattr(table, '_fit_columns', lambda: fit_calls.append(True))

    table.remove_all_and_add(
        [
            {'id': 20, 'count': 'a' * 100},
            {'id': 21, 'count': 'c' * 100},
            {'id': 22, 'count': 'b' * 100},
        ],
        fit_columns=False,
    )
    qtbot.wait(1)

    _assert(table.get_ids, [20, 22, 21])
    _assert(table.get_selected, [])
    _assert(table.get_current_sort, ['count', 'asc'])
    assert fit_calls == []

    table.remove_all_and_add([], fit_columns=False)
    qtbot.wait(1)

    _assert(table.get_ids, [])
    _assert(table.get_current_sort, ['count', 'asc'])
    assert fit_calls == []


def test_table_add_change_remove(qtbot, table):
    _assert(table.get_ids, list(range(10)))

    table.add({'id': 100, 'count': 1000})
    _assert(table.get_ids, list(range(10)) + [100])

    table.remove([0, 1])
    _assert(table.get_ids, list(range(2, 10)) + [100])

    _assert(partial(table.get, 100), {'id': 100, 'count': 1000})
    table.change([{'id': 100, 'count': 2000}])
    _assert(partial(table.get, 100), {'id': 100, 'count': 2000})


def test_table_change_and_sort_1(qtbot, table):
    table.change([{'id': 5, 'count': 1000}])
    _assert(table.get_ids, list(range(10)))


def test_table_change_and_sort_2(qtbot, table):
    table.sort_by('count', 'asc')
    _assert(table.get_ids, list(range(9, -1, -1)))

    # Check that the table is automatically resorted after a change.
    table.change([{'id': 5, 'count': 1000}])
    _assert(table.get_ids, [9, 8, 7, 6, 4, 3, 2, 1, 0, 5])


def test_table_sort_numeric_strings(qtbot):
    # The `ch` column of the cluster view holds channel labels, which are strings.
    # A plain string comparison sorts '10' before '2', so numeric strings have to be
    # compared as numbers.
    data = [{'id': i, 'ch': ch} for i, ch in enumerate(['2', '10', '1', '21', '3'])]
    table = Table(columns=['id', 'ch'], value_names=['id', 'ch'], data=data)
    _wait_until_table_ready(qtbot, table)

    table.sort_by('ch', 'asc')
    _assert(table.get_ids, [2, 0, 4, 1, 3])

    table.sort_by('ch', 'desc')
    _assert(table.get_ids, [3, 1, 4, 0, 2])

    table.close()


def test_table_sort_mixed_strings(qtbot):
    # In a column that mixes numbers and free text, the numbers come first in numeric
    # order and the remaining entries keep their string ordering.
    data = [{'id': i, 'label': label} for i, label in enumerate(['mua', '10', 'good', '2'])]
    table = Table(columns=['id', 'label'], value_names=['id', 'label'], data=data)
    _wait_until_table_ready(qtbot, table)

    table.sort_by('label', 'asc')
    _assert(table.get_ids, [3, 1, 2, 0])

    table.close()


def test_table_change_metadata_preserves_sort(qtbot):
    data = [
        {'id': 0, 'count': 30, 'group': 'noise'},
        {'id': 1, 'count': 10, 'group': 'noise'},
        {'id': 2, 'count': 20, 'group': 'noise'},
    ]
    table = Table(
        columns=['id', 'count'],
        value_names=['id', 'count', {'data': ['group']}],
        data=data,
    )
    _wait_until_table_ready(qtbot, table)

    table.sort_by('count', 'desc')
    _assert(table.get_ids, [0, 2, 1])
    _assert(table.get_current_sort, ['count', 'desc'])

    table.change([{'id': 1, 'group': 'good'}])
    _assert(table.get_ids, [0, 2, 1])
    _assert(table.get_current_sort, ['count', 'desc'])

    table.close()


def test_compare_values():
    assert _compare_values(1, 2) == -1
    assert _compare_values(2.0, 2) == 0
    # NumPy comparisons return numpy booleans, which cannot be subtracted.
    assert _compare_values(np.int64(2), np.int64(1)) == 1
    # Numeric text compares as numbers.
    assert _compare_values('10', '2') == 1
    # Empty cells come after values.
    assert _compare_values(None, 1) == 1
    assert _compare_values(1, None) == -1
    assert _compare_values(None, None) == 0
    # NaN has no order, so it counts as an empty cell.
    assert _compare_values(float('nan'), 1) == 1
    assert _compare_values(1, np.float32('nan')) == -1
    assert _compare_values(np.float64('nan'), None) == 0
    # Values without an order compare as text instead of failing.
    assert _compare_values(np.array([1, 2]), np.array([1, 3])) == -1


def test_table_sort_with_nan(qtbot):
    # A NaN that compared as a value would tie with every row, leaving the rows on either
    # side of it unsorted.
    nan = float('nan')
    values = [3.0, nan, 1.0, 5.0, nan, 2.0, None, 4.0, 0.0]
    shanks = [0, 1, 0, 1, 0, 1, 0, 1, 0]
    data = [{'id': i, 'metric': v, 'shank': s} for i, (v, s) in enumerate(zip(values, shanks))]
    columns = ['id', 'metric', 'shank']
    table = Table(columns=columns, value_names=columns, data=data)
    _wait_until_table_ready(qtbot, table)
    try:
        table.sort_by('metric', 'asc')
        ids = table.get_ids()
        assert ids[:6] == [8, 2, 5, 0, 7, 3]
        assert set(ids[6:]) == {1, 4, 6}

        table.sort_by('metric', 'desc')
        ids = table.get_ids()
        assert set(ids[:3]) == {1, 4, 6}
        assert ids[3:] == [3, 7, 0, 5, 2, 8]

        # NaN and empty cells tie, so the next key orders them.
        table.set_sort_keys([('metric', 'asc'), ('shank', 'desc'), ('id', 'asc')])
        assert table.get_ids() == [8, 2, 5, 0, 7, 3, 1, 4, 6]
    finally:
        table.close()


def test_normalize_sort_keys():
    assert _normalize_sort_keys(None) == []
    assert _normalize_sort_keys((None, None)) == []
    assert _normalize_sort_keys('n_spikes') == []
    assert _normalize_sort_keys(('n_spikes', 'desc')) == [('n_spikes', 'desc')]
    # A GUI state reloaded from JSON holds lists rather than tuples.
    assert _normalize_sort_keys([['n_spikes', 'desc'], ['shank', 'asc']]) == [
        ('n_spikes', 'desc'),
        ('shank', 'asc'),
    ]
    # Malformed and repeated entries are dropped.
    assert _normalize_sort_keys(
        [('n_spikes', 'desc'), ('n_spikes', 'asc'), ('shank', 'up'), 'id', (None, 'asc'), 3]
    ) == [('n_spikes', 'desc')]


@fixture
def shank_table(qtbot):
    # Rows tie on `count`, so their order within a count comes from the later sort keys.
    rows = [(0, 3, 1), (1, 1, 0), (2, 3, 0), (3, 1, 1), (4, 2, 0), (5, 2, 1), (6, 1, 0)]
    data = [{'id': i, 'count': count, 'shank': shank} for i, count, shank in rows]
    columns = ['id', 'count', 'shank']
    table = Table(columns=columns, value_names=columns, data=data)
    _wait_until_table_ready(qtbot, table)

    yield table

    table.close()


def _click_header(table, name, modifier=Qt.NoModifier):
    """Click a column header with the mouse, as a person would."""
    header = table.table_view.horizontalHeader()
    column = table.columns.index(name)
    pos = QPoint(
        header.sectionViewportPosition(column) + header.sectionSize(column) // 2,
        header.height() // 2,
    )
    from PyQt5.QtTest import QTest

    QTest.mouseClick(header.viewport(), Qt.LeftButton, modifier, pos)


def _header_texts(table):
    return [table._model.headerData(i, Qt.Horizontal) for i in range(len(table.columns))]


def test_table_header_shows_rank_and_direction_of_several_keys(qtbot, shank_table):
    table = shank_table
    header = table.table_view.horizontalHeader()
    assert _header_texts(table) == ['id', 'count', 'shank']

    # One key: the bare names, and Qt's own indicator on the primary column.
    table.set_sort_keys([('count', 'desc')])
    assert _header_texts(table) == ['id', 'count', 'shank']
    assert header.sortIndicatorSection() == 1

    table.set_sort_keys([('count', 'desc'), ('shank', 'asc')])
    assert _header_texts(table) == ['id', 'count 1\u25bc', 'shank 2\u25b2']
    table.set_sort_keys([('shank', 'asc'), ('id', 'desc')])
    assert _header_texts(table) == ['id 2\u25bc', 'count', 'shank 1\u25b2']
    # Ids are unique, so the key after `id` is dropped and the marks disappear again.
    table.set_sort_keys([('id', 'asc'), ('count', 'asc')])
    assert _header_texts(table) == ['id', 'count', 'shank']

    # The view is told that the headers changed, and sections are wide enough for the marks.
    changed = []
    table._model.headerDataChanged.connect(lambda *args: changed.append(args))
    table.set_sort_keys([('count', 'desc'), ('shank', 'asc')])
    assert changed
    for name in ('count', 'shank'):
        column = table.columns.index(name)
        assert header.sectionSize(column) >= header.sectionSizeHint(column)

    table.set_sort_keys([])
    assert _header_texts(table) == ['id', 'count', 'shank']

    # Column lookups do not depend on the header text.
    table.set_sort_keys([('count', 'desc'), ('shank', 'asc')])
    table.set_column_order(['shank', 'id', 'count'])
    assert table.column_order() == ['shank', 'id', 'count']
    assert table.sort_keys == [('count', 'desc'), ('shank', 'asc')]
    assert _header_texts(table) == ['id', 'count 1\u25bc', 'shank 2\u25b2']


def test_table_header_click_replaces_keys_and_reverses(qtbot, shank_table):
    table = shank_table
    sorts = []

    @connect(sender=table)
    def on_table_sort(sender, row_ids):
        sorts.append(row_ids)

    try:
        _click_header(table, 'shank')
        assert table.sort_keys == [('shank', 'asc')]
        _click_header(table, 'count')
        assert table.sort_keys == [('count', 'asc')]
        # Ties on `count` are in no particular order once `shank` has been dropped.
        counts = [table._model.row_by_id(i)['count'] for i in table._visible_ids()]
        assert counts == [1, 1, 1, 2, 2, 3, 3]
        _click_header(table, 'count')
        assert table.sort_keys == [('count', 'desc')]
        _click_header(table, 'count')
        assert table.sort_keys == [('count', 'asc')]
        # Reversing the primary key of several keys drops the others.
        table.set_sort_keys([('count', 'asc'), ('shank', 'asc')])
        _click_header(table, 'count')
        assert table.sort_keys == [('count', 'desc')]
    finally:
        unconnect(on_table_sort)

    assert len(sorts) == 6
    _assert(table.get_ids, sorts[-1])


def test_table_header_ctrl_click_adds_and_reverses_in_place(qtbot, shank_table):
    table = shank_table
    sorts = []

    @connect(sender=table)
    def on_table_sort(sender, row_ids):
        sorts.append(row_ids)

    try:
        _click_header(table, 'count')
        _click_header(table, 'count')
        _click_header(table, 'shank', Qt.ControlModifier)
        assert table.sort_keys == [('count', 'desc'), ('shank', 'asc')]
        _assert(table.get_ids, [2, 0, 4, 5, 1, 6, 3])
        assert sorts[-1] == [2, 0, 4, 5, 1, 6, 3]
        assert _header_texts(table) == ['id', 'count 1\u25bc', 'shank 2\u25b2']

        # Ctrl+click on a key reverses it where it is.
        _click_header(table, 'shank', Qt.ControlModifier)
        assert table.sort_keys == [('count', 'desc'), ('shank', 'desc')]
        _assert(table.get_ids, [0, 2, 5, 4, 3, 1, 6])
        _click_header(table, 'count', Qt.ControlModifier)
        assert table.sort_keys == [('count', 'asc'), ('shank', 'desc')]
        assert _header_texts(table) == ['id', 'count 1\u25b2', 'shank 2\u25bc']

        # A plain click drops the tie-breakers again.
        _click_header(table, 'id')
        assert table.sort_keys == [('id', 'asc')]
        _assert(table.get_ids, list(range(7)))
    finally:
        unconnect(on_table_sort)
    assert len(sorts) == 6


def test_table_sort_by_still_keeps_earlier_keys(qtbot, shank_table):
    # Only mouse clicks replace the keys: the programmatic API keeps them as tie-breakers.
    table = shank_table
    table.sort_by('shank', 'asc')
    table.sort_by('count', 'desc')
    assert table.sort_keys == [('count', 'desc'), ('shank', 'asc')]


def test_table_sort_keeps_previous_keys_as_tie_breakers(qtbot, shank_table):
    table = shank_table
    header = table.table_view.horizontalHeader()
    sorts = []

    @connect(sender=table)
    def on_table_sort(sender, row_ids):
        sorts.append(row_ids)

    try:
        # Sort by `shank`, then by `count` twice: descending by count, then ascending by shank.
        table.sort_by('shank')
        table.sort_by('count')
        table.sort_by('count', 'desc')
    finally:
        unconnect(on_table_sort)

    assert table.sort_keys == [('count', 'desc'), ('shank', 'asc')]
    _assert(table.get_current_sort, ['count', 'desc'])
    _assert(table.get_ids, [2, 0, 4, 5, 1, 6, 3])
    assert sorts[-1] == [2, 0, 4, 5, 1, 6, 3]
    assert header.sortIndicatorSection() == table.columns.index('count')
    assert (
        table._model.headerData(0, Qt.Horizontal, Qt.ToolTipRole)
        == 'Sorted by count (descending), then shank (ascending)'
    )

    # Every key survives a model reset, added rows, and changed rows.
    table.remove_all_and_add([dict(table._model.row_by_id(i)) for i in range(7)])
    _assert(table.get_ids, [2, 0, 4, 5, 1, 6, 3])
    table.add({'id': 7, 'count': 3, 'shank': 0})
    _assert(table.get_ids, [2, 7, 0, 4, 5, 1, 6, 3])
    table.change([{'id': 6, 'shank': 2}])
    _assert(table.get_ids, [2, 7, 0, 4, 5, 1, 3, 6])
    table.add_remove([{'id': 8, 'count': 2, 'shank': 0}], [7])
    _assert(table.get_ids, [2, 0, 4, 8, 5, 1, 3, 6])
    assert table.sort_keys == [('count', 'desc'), ('shank', 'asc')]

    # Sorting by a tie-breaking key moves it to the front and keeps the others.
    table.sort_by('shank', 'desc')
    assert table.sort_keys == [('shank', 'desc'), ('count', 'desc')]
    _assert(table.get_ids, [6, 0, 5, 3, 2, 4, 8, 1])


def test_table_updates_keep_the_order_of_tied_rows(qtbot, shank_table):
    """Merges and splits must not reorder the rows that tie on every sort key."""
    table = shank_table
    table.set_sort_keys([('id', 'desc')])
    table.set_sort_keys([('count', 'asc')])
    # Rows that tie on their count keep the order of the previous sort.
    _assert(table.get_ids, [6, 3, 1, 5, 4, 2, 0])

    # A merge: the new row takes the place of the first removed row among its ties.
    table.add_remove([{'id': 7, 'count': 1, 'shank': 0}], [3, 1])
    _assert(table.get_ids, [6, 7, 5, 4, 2, 0])
    # A split.
    table.add_remove([{'id': 8, 'count': 2, 'shank': 0}, {'id': 9, 'count': 2, 'shank': 1}], [4])
    _assert(table.get_ids, [6, 7, 5, 8, 9, 2, 0])
    table.remove([5])
    _assert(table.get_ids, [6, 7, 8, 9, 2, 0])
    table.add({'id': 10, 'count': 3, 'shank': 0})
    _assert(table.get_ids, [6, 7, 8, 9, 2, 0, 10])

    # Rows hidden by a filter keep their place too.
    table.filter('count != 2')
    table.add_remove([{'id': 11, 'count': 3, 'shank': 0}], [2])
    table.filter('')
    _assert(table.get_ids, [6, 7, 8, 9, 11, 0, 10])
    assert table.sort_keys == [('count', 'asc')]


def test_table_set_sort_keys(qtbot, shank_table):
    table = shank_table
    header = table.table_view.horizontalHeader()

    # A descending tie-breaker under an ascending primary key.
    table.set_sort_keys([('count', 'asc'), ('shank', 'desc')])
    _assert(table.get_ids, [3, 1, 6, 5, 4, 0, 2])
    assert header.sortIndicatorSection() == table.columns.index('count')

    # Only the tie-breaker changes, which Qt's own sort() would ignore.
    table.set_sort_keys([['count', 'asc'], ['shank', 'asc']])
    assert table.sort_keys == [('count', 'asc'), ('shank', 'asc')]
    _assert(table.get_ids, [1, 6, 3, 4, 5, 2, 0])

    # Unknown columns are ignored, and ids are unique, so no key after `id` is kept.
    table.set_sort_keys([('depth', 'asc'), ('count', 'desc'), ('id', 'desc'), ('shank', 'asc')])
    assert table.sort_keys == [('count', 'desc'), ('id', 'desc')]
    _assert(table.get_ids, [2, 0, 5, 4, 6, 3, 1])

    # No keys restores the data order.
    table.set_sort_keys([])
    assert table.sort_keys == []
    _assert(table.get_current_sort, None)
    _assert(table.get_ids, list(range(7)))
    assert table._model.headerData(0, Qt.Horizontal, Qt.ToolTipRole) is None


def test_table_filter(qtbot, table):
    table.filter('id == 5')
    _assert(table.get_ids, [5])

    table.filter('count == 80')
    _assert(table.get_ids, [2])

    table.filter()
    _assert(table.get_ids, list(range(10)))


def test_table_filter_comparison_operators(qtbot, table):
    table.filter('count > 80')
    _assert(table.get_ids, [0, 1])

    table.filter('count >= 80')
    _assert(table.get_ids, [0, 1, 2])

    table.filter('count < 80')
    _assert(table.get_ids, list(range(3, 10)))

    table.filter('count <= 80')
    _assert(table.get_ids, list(range(2, 10)))

    table.filter('id != 5')
    _assert(table.get_ids, [i for i in range(10) if i != 5])


def test_table_filter_combined_expression(qtbot, table):
    table.filter('(count >= 50) && id != 3')
    _assert(table.get_ids, [0, 1, 2, 4, 5])


def test_table_filter_or_expression(qtbot, table):
    table.filter('(id == 1) || (id == 3)')
    _assert(table.get_ids, [1, 3])


def test_table_filter_operator_precedence(qtbot, table):
    table.filter('(id == 1 || id == 3) && count < 90')
    _assert(table.get_ids, [3])


def test_table_filter_invalid_expression_shows_all_rows(qtbot, table):
    table.filter('id ===')
    _assert(table.get_ids, list(range(10)))


def test_table_filter_missing_field_shows_all_rows(qtbot, table):
    table.filter('missing == 1')
    _assert(table.get_ids, list(range(10)))


def test_table_filter_string_and_null_values(qtbot):
    data = [
        {'id': 0, 'group': 'good', 'label': None},
        {'id': 1, 'group': 'mua', 'label': 'x'},
        {'id': 2, 'group': 'noise', 'label': None},
    ]
    table = Table(
        columns=['id', 'label'],
        value_names=['id', 'label', {'data': ['group']}],
        data=data,
    )
    _wait_until_table_ready(qtbot, table)

    table.filter("group == 'good'")
    _assert(table.get_ids, [0])

    table.filter("group != 'noise'")
    _assert(table.get_ids, [0, 1])

    table.filter("label == 'x'")
    _assert(table.get_ids, [1])

    table.filter('label == null')
    _assert(table.get_ids, [0, 2])

    table.filter('label != null')
    _assert(table.get_ids, [1])

    table.close()


def test_table_filter_event_emits_visible_ids(qtbot, table):
    emitted = []

    @connect(sender=table)
    def on_table_filter(sender, row_ids):
        emitted.append(row_ids)

    table.filter('count >= 80')
    _assert(table.get_ids, [0, 1, 2])
    _block(lambda: emitted == [[0, 1, 2]])

    unconnect(on_table_filter)


def test_table_interaction_overlay_stays_fixed_while_scrolling(qtbot):
    table = Table(columns=['id'], data=[{'id': i} for i in range(100)])
    _wait_until_table_ready(qtbot, table)
    table.resize(240, 180)
    table._set_interaction_overlay('DISABLED')
    qtbot.wait(1)

    geometry = table._interaction_overlay.geometry()
    scrollbar = table.table_view.verticalScrollBar()
    assert scrollbar.maximum() > 0
    scrollbar.setValue(scrollbar.maximum())
    qtbot.wait(1)

    assert table._interaction_overlay.parent() is table.table_view
    assert table._interaction_overlay.geometry() == geometry
    assert 'rgba(0, 0, 0, 220)' in table._interaction_overlay.styleSheet()
    table.close()


def test_table_debounced_selection_batch_overflow_and_invalidation(table, qtbot):
    from timeit import default_timer

    table._debounce_events.add('select')
    table.debouncer.delay = 60_000
    table.debouncer._last_submission_time = default_timer()
    table._selection_batch_limit = 3
    events = []
    callbacks = []

    @connect(event='select', sender=table)
    def selected(sender, payload):
        events.append(payload)

    try:
        for candidate in (1, 2, 3, 4, 5, 6, 7):
            callback = callbacks.append if candidate == 7 else None
            table.select([candidate], marker=candidate, callback=callback)
        table.debouncer.flush()
        operations = [
            mutation
            for payload in events
            for mutation in payload['kwargs']['_selection_mutations']
        ]
        assert len(events) == 3
        assert [operation.after_ids for operation in operations] == [
            (candidate,) for candidate in range(1, 8)
        ]
        assert all(
            first.after_ids == second.before_ids
            for first, second in zip(operations, operations[1:])
        )
        assert events[-1]['kwargs']['marker'] == 7
        qtbot.wait(1)
        assert callbacks == [events[-1]]

        table.select([8])
        table.set_selected_ids([2])
        table.debouncer.flush()
        assert len(events) == 3
        table.select([4])
        table.debouncer.flush()
        assert events[-1]['kwargs']['_selection_mutations'][0].before_ids == (2,)
        table.select([5])
        table.remove_all_and_add([{'id': 0}, {'id': 1}])
        table.debouncer.flush()
        assert events[-1]['selected'] == [4]
    finally:
        unconnect(selected)


@mark.parametrize('method', ['remove', 'add_remove'])
def test_table_removal_settles_pending_selection_before_model_change(table, method):
    from timeit import default_timer

    table._debounce_events.add('select')
    table.debouncer.delay = 60_000
    table.debouncer._last_submission_time = default_timer()
    events = []

    @connect(event='select', sender=table)
    def selected(sender, payload):
        events.append((payload['selected'], sender.get_ids()))

    try:
        table.select([1])
        table.select([2])
        if method == 'remove':
            table.remove([2])
        else:
            table.add_remove([], [2])
        assert len(events) == 1
        assert events[0][0] == [2]
        assert 2 in events[0][1]
        table.debouncer.flush()
        assert len(events) == 1
        assert table.get_selected_ids() == []
    finally:
        unconnect(selected)


def test_table_rebuild_invalidates_pending_selection_generation(table):
    from timeit import default_timer

    table._debounce_events.add('select')
    table.debouncer.delay = 60_000
    table.debouncer._last_submission_time = default_timer()
    events = []

    @connect(event='select', sender=table)
    def selected(sender, payload):
        events.append(payload)

    try:
        table.select([1])
        generation = table._selection_generation
        table._init_table(columns=['id'], data=[{'id': 10}], sort=('id', 'asc'))
        table.debouncer.flush()
        assert table._selection_generation > generation
        assert not events
        assert not table._pending_selection_mutations
    finally:
        unconnect(selected)


def test_other_debounced_table_events_do_not_replace_selection_batch(table):
    from timeit import default_timer

    table._debounce_events.update(('select', 'custom_event'))
    table.debouncer.delay = 60_000
    table.debouncer._last_submission_time = default_timer()
    selections = []
    other_events = []

    @connect(event='select', sender=table)
    def selected(sender, payload):
        selections.append(payload)

    @connect(event='custom_event', sender=table)
    def custom_event(sender, payload):
        other_events.append(payload)

    try:
        table.select([1])
        table.select_toggle(2)
        table.eval_js('table.emit("custom_event", 3);')
        table.eval_js('table.emit("custom_event", 4);')
        table.debouncer.flush()
        assert len(selections) == 1
        assert selections[0]['selected'] == [1, 2]
        mutations = selections[0]['kwargs']['_selection_mutations']
        assert [mutation.before_ids for mutation in mutations] == [(), (1,)]
        assert [mutation.after_ids for mutation in mutations] == [(1,), (1, 2)]
        assert other_events == [4]
        assert not table._pending_selection_mutations
        assert not table.debouncer.has_pending
    finally:
        unconnect(selected)
        unconnect(custom_event)
