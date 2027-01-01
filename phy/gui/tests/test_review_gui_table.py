"""Test the filter of the tables with missing values, and the cost of a selection."""

from phylib.utils.testing import captured_logging
from pytest import fixture, mark

from ..qt import QEvent, QMouseEvent, QPointF, Qt
from ..widgets import Table
from . import show_and_wait


@fixture
def make_table(qtbot):
    tables = []

    def make(data, columns):
        table = Table(columns=columns, data=data)
        qtbot.addWidget(table)
        show_and_wait(qtbot, table)
        tables.append(table)
        return table

    yield make
    for table in tables:
        table.close()


@mark.parametrize(
    'expression,expected',
    [
        ('x < 10', [0]),
        ('x > 10', [1]),
        ('x >= -5 && x <= 5', [0]),
        ('0 < x < 100', [0, 1]),
        ('x < 10 || g == 1', [0, 2]),
        ('x == null', [2, 4]),
        ('x != null', [0, 1, 3]),
        ('x < 10 || x == null', [0, 2, 4]),
        ('!(x > 10)', [0, 2, 3, 4]),
        ('d > -100', [1, 2]),
        ('d == -200', [0]),
        ('d < +0', [0, 1]),
    ],
)
def test_table_filter_missing_and_negative_values(make_table, expression, expected):
    nan = float('nan')
    data = [
        {'id': 0, 'x': 5, 'g': 0, 'd': -200},
        {'id': 1, 'x': 50, 'g': 0, 'd': -50},
        {'id': 2, 'x': None, 'g': 1, 'd': 10},
        {'id': 3, 'x': nan, 'g': 0, 'd': None},
        {'id': 4, 'g': 0},
    ]
    table = make_table(data, ['id', 'x', 'g', 'd'])
    table.filter(expression)
    assert table.get_ids() == expected
    assert table._filter_is_active


@mark.parametrize('expression', ['x =< 10', 'x > 1 - 2', 'typo > 1', "x > -'a'", 'x > -true'])
def test_table_filter_invalid_expression_is_reported(make_table, expression):
    table = make_table([{'id': 0, 'x': 5}, {'id': 1, 'x': 50}], ['id', 'x'])
    with captured_logging('phy.gui.widgets') as buf:
        table.filter(expression)
    assert expression in buf.getvalue()
    assert table.get_ids() == [0, 1]
    assert not table._filter_is_active


class _CountingList(list):
    """A list that counts the searches in it."""

    n_searches = 0

    def __contains__(self, item):
        self.n_searches += 1
        return super().__contains__(item)

    def index(self, *args):
        self.n_searches += 1
        return super().index(*args)


def test_table_selection_cost(qtbot, make_table, monkeypatch):
    """Painting does not search the selected ids, hovering does not list the rows, and selecting
    rows that follow each other makes a single change."""
    table = make_table([{'id': i, 'x': -i} for i in range(200)], ['id', 'x'])
    changes = []
    table.table_view.selectionModel().selectionChanged.connect(lambda *_: changes.append(1))
    table.select(range(200))
    assert len(changes) == 1
    assert len(table.table_view.selectionModel().selectedRows()) == 200

    table._selected_ids = selected = _CountingList(table._selected_ids)
    table.table_view.viewport().repaint()
    table.table_view.viewport().grab()
    assert selected.n_searches == 0

    def list_rows():
        raise AssertionError('hovering must not list every row')

    monkeypatch.setattr(table, '_visible_ids', list_rows)
    viewport = table.table_view.viewport()
    index = table._proxy_index_for_id(3)
    pos = QPointF(table.table_view.visualRect(index).center())
    event = QMouseEvent(QEvent.MouseMove, pos, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    table.eventFilter(viewport, event)
    assert table._hovered_row_id == 3


def test_table_selection_of_separate_rows(make_table):
    """The rows of a sorted and filtered table, their colors, and the toggles and ranges."""
    table = make_table([{'id': i, 'x': -i} for i in range(20)], ['id', 'x'])
    table.sort_by('x', 'asc')
    table.select([2, 9, 3, 15, 4])

    def selected_rows():
        rows = table.table_view.selectionModel().selectedRows()
        return sorted(table._id_for_proxy_index(row) for row in rows)

    assert selected_rows() == [2, 3, 4, 9, 15]
    assert [table._selected_color_index(i) for i in (2, 9, 3, 15, 4)] == [0, 1, 2, 3, 4]

    table.filter('id < 10')
    assert table.get_selected_ids() == [2, 9, 3, 4]
    assert selected_rows() == [2, 3, 4, 9]

    table.select_toggle(9)
    table.select_toggle(0)
    assert table.get_selected_ids() == [2, 3, 4, 0]
    assert table._selection_background(9) is None
    assert table._selected_color_index(0) == 4

    table.select([8])
    table.select_until(5)
    assert table.get_selected_ids() == [8, 7, 6, 5]
    assert selected_rows() == [5, 6, 7, 8]
