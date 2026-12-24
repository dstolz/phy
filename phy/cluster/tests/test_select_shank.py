"""Test the selection of the clusters of a shank."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import fixture, mark

from phy.gui import GUI
from phy.gui.qt import QLineEdit, Qt

from ..supervisor import Supervisor

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# Shank of every cluster.
SHANKS = {0: 0, 1: 1, 2: 2, 10: 1, 11: 9, 20: 2, 30: 1}


@fixture
def gui(tempdir, qtbot):
    gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
    gui.set_default_actions()
    with qtbot.waitExposed(gui):
        gui.show()
    yield gui
    gui.close()
    qtbot.wait(5)


def _supervisor(gui, cluster_metrics):
    supervisor = Supervisor(
        np.repeat(list(SHANKS), 2),
        cluster_metrics=cluster_metrics,
        similarity=lambda c: [(other, 1.0) for other in SHANKS if other != c],
        sort=('id', 'desc'),
    )
    supervisor.attach(gui)
    return supervisor


@fixture
def supervisor(gui):
    # As in the controller, the shanks are NumPy integers.
    return _supervisor(gui, {'sh': lambda c: np.int32(SHANKS.get(c, 1))})


def _select(supervisor, cluster_ids):
    supervisor.select(cluster_ids)
    supervisor.block()
    assert supervisor.selected_clusters == cluster_ids


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


@mark.parametrize(
    'key,expected,message',
    [
        (Qt.Key_1, [30, 10, 1], 'Selected 3 clusters on shank 1.'),
        (Qt.Key_2, [20, 2], 'Selected 2 clusters on shank 2.'),
        (Qt.Key_9, [11], 'Selected 1 cluster on shank 9.'),
        # No cluster on the shank: the selection stays.
        (Qt.Key_5, [0], 'No cluster to select on shank 5.'),
    ],
)
def test_select_shank_shortcuts(qtbot, gui, supervisor, key, expected, message):
    # The shortcuts work with the focus on either table.
    for view in (supervisor.cluster_view, supervisor.similarity_view):
        _select(supervisor, [0])
        view.table_view.setFocus()
        qtbot.keyClick(view.table_view, key)
        supervisor.block()
        assert supervisor.selected_clusters == expected
        assert supervisor.selected_similar == []
        assert supervisor.task_logger.has_finished()
        assert gui.status_message == message


def test_select_shank_numeric_keypad(qtbot, supervisor):
    _select(supervisor, [0])
    view = supervisor.cluster_view.table_view
    view.setFocus()
    qtbot.keyClick(view, Qt.Key_2, Qt.KeypadModifier)
    supervisor.block()
    assert supervisor.selected_clusters == [20, 2]


def test_select_shank_leaves_typed_digits_alone(qtbot, gui, supervisor):
    _select(supervisor, [0])

    # In a text field, such as the Cluster View filter, digits are text.
    edit = QLineEdit(gui)
    edit.show()
    edit.setFocus()
    qtbot.waitUntil(edit.hasFocus)
    qtbot.keyClicks(edit, 'id > 12')
    supervisor.block()
    assert edit.text() == 'id > 12'
    assert supervisor.selected_clusters == [0]

    # In a snippet, they are part of the command.
    view = supervisor.cluster_view.table_view
    view.setFocus()
    qtbot.keyClicks(view, ':c 20')
    supervisor.block()
    assert gui.snippets.command == ':c 20'
    assert supervisor.selected_clusters == [0]
    qtbot.keyClick(view, Qt.Key_Return)
    supervisor.block()
    assert supervisor.selected_clusters == [20]


def test_select_shank_respects_filter(gui, supervisor):
    supervisor.filter('id > 5')
    supervisor.select_actions.select_shank_1()
    supervisor.block()
    assert supervisor.selected_clusters == [30, 10]
    assert gui.status_message == (
        'Selected 2 clusters on shank 1. Not selected, hidden by the Cluster View filter: 1.'
    )


def test_select_shank_after_merge(supervisor):
    # A merged cluster is on the shank that the metric gives it.
    supervisor.actions.merge([10, 30])
    supervisor.block()
    supervisor.select_actions.select_shank_1()
    supervisor.block()
    assert supervisor.selected_clusters == [31, 1]


def test_select_shank_without_shanks(gui):
    supervisor = _supervisor(gui, {})
    _select(supervisor, [30])
    supervisor.select_actions.select_shank_1()
    supervisor.block()
    assert supervisor.selected_clusters == [30]
    assert supervisor.task_logger.has_finished()
    assert gui.status_message == 'No cluster to select on shank 1.'


def test_select_shank_is_unavailable_in_merge_mode(supervisor):
    _select(supervisor, [30])
    supervisor.toggle_merge_mode()
    state = supervisor.selection.state
    assert not supervisor.select_actions.get('select_shank_1').isEnabled()
    supervisor.select_actions.select_shank_1()
    supervisor.select_shank(1)
    supervisor.block()
    assert supervisor.selection.state is state

    supervisor.toggle_merge_mode()
    assert supervisor.select_actions.get('select_shank_1').isEnabled()
