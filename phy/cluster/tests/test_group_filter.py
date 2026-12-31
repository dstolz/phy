"""Test the action that shows all, good or unclassified units in the cluster view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import connect
from pytest import fixture

from phy.gui import GUI
from phy.gui.qt import Qt
from phy.gui.widgets import Barrier
from phy.utils.context import Context

from ..supervisor import Supervisor

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


@fixture
def gui(tempdir, qtbot):
    gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
    gui.set_default_actions()
    with qtbot.waitExposed(gui):
        gui.show()
    yield gui
    qtbot.wait(5)
    gui.close()
    qtbot.wait(5)


@fixture
def supervisor(gui, cluster_ids, cluster_labels, similarity, tempdir):
    # Clusters 0 noise, 1 good, 10 MUA, 11 good, 20 moved to unsorted; 2 and 30 have no group.
    s = Supervisor(
        np.repeat(cluster_ids, 2),
        cluster_groups={0: 'noise', 1: 'good', 10: 'mua', 11: 'good', 20: 'unsorted'},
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


def _button(supervisor, gui):
    action = supervisor.select_actions.get('cycle_group_filter')
    return action, gui._toolbar.widgetForAction(action)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_toolbar_buttons_without_text(supervisor, gui):
    """Every button that loses its text has an icon and a tooltip left."""
    curation = supervisor.action_creator.curation_toolbar
    actions = [action for action in curation.actions() if not action.isSeparator()]
    group_filter, filter_button = _button(supervisor, gui)
    buttons = [filter_button, *map(curation.widgetForAction, actions)]
    width = curation.sizeHint().width()
    assert {button.toolButtonStyle() for button in buttons} == {Qt.ToolButtonTextBesideIcon}

    gui.set_toolbar_text(False)
    assert {button.toolButtonStyle() for button in buttons} == {Qt.ToolButtonIconOnly}
    assert curation.sizeHint().width() < width / 2
    for button in buttons:
        assert not button.icon().isNull(), button.text()
        assert button.toolTip(), button.text()

    # The icon of the group filter still shows which units are listed.
    icon = filter_button.icon().pixmap(24).toImage()
    supervisor.cycle_group_filter()
    assert filter_button.toolButtonStyle() == Qt.ToolButtonIconOnly
    assert filter_button.icon().pixmap(24).toImage() != icon

    gui.set_toolbar_text(True)
    assert {button.toolButtonStyle() for button in buttons} == {Qt.ToolButtonTextBesideIcon}
    assert curation.sizeHint().width() >= width
    assert filter_button.text() == 'Good only'


def test_cycle_group_filter_key_and_button(qtbot, supervisor, gui):
    action, button = _button(supervisor, gui)
    assert button.toolButtonStyle() == Qt.ToolButtonTextBesideIcon
    assert button.text() == 'All units'
    assert supervisor.shown_cluster_ids == [30, 20, 11, 10, 2, 1, 0]

    # One key steps through good units only, unclassified units only, and all units again.
    qtbot.keyClick(gui, Qt.Key_F)
    assert supervisor.shown_cluster_ids == [11, 1]
    assert button.text() == 'Good only'
    assert gui.status_message == 'Showing good units only.'

    qtbot.keyClick(gui, Qt.Key_F)
    assert supervisor.shown_cluster_ids == [30, 20, 2]
    assert button.text() == 'Unclassified only'
    assert gui.status_message == 'Showing unclassified units only.'

    # The toolbar button does the same as the key.
    button.click()
    assert supervisor.shown_cluster_ids == [30, 20, 11, 10, 2, 1, 0]
    assert button.text() == 'All units'
    assert gui.status_message == 'Showing all units.'
    assert supervisor.cluster_view.filter_edit.text() == ''

    # The menu keeps the action's name; the button alone names the mode.
    assert action.text() == 'Cycle group filter'


def test_cycle_group_filter_follows_other_filters(qtbot, supervisor, gui):
    _, button = _button(supervisor, gui)
    supervisor.cycle_group_filter()
    assert button.text() == 'Good only'

    # Escape clears the filter, which the button follows.
    supervisor.clear_filter()
    assert button.text() == 'All units'

    # A filter typed in the cluster view is named as such, and the next press replaces it.
    view = supervisor.cluster_view
    view.filter_edit.setText('id > 5')
    view._apply_filter_from_editor()
    assert button.text() == 'Custom filter'
    supervisor.cycle_group_filter()
    assert supervisor.shown_cluster_ids == [11, 1]
    assert button.text() == 'Good only'

    # Typing a group filter by hand is the same mode.
    view.filter_edit.setText("group == null || group == 'unsorted'")
    view._apply_filter_from_editor()
    assert button.text() == 'Unclassified only'


def test_cycle_group_filter_key_types_in_filter_field(qtbot, supervisor, gui):
    # While the filter field has the keyboard, F is a letter of the filter, not the shortcut.
    view = supervisor.cluster_view
    qtbot.mouseClick(view.filter_edit, Qt.LeftButton)
    assert view.filter_edit.hasFocus()
    qtbot.keyClicks(view.filter_edit, 'f')
    assert view.filter_edit.text() == 'f'
    assert view._filter_text == ''
    assert supervisor.shown_cluster_ids == [30, 20, 11, 10, 2, 1, 0]


def test_cycle_group_filter_follows_live_groups(qtbot, supervisor):
    supervisor.cycle_group_filter()
    supervisor.cycle_group_filter()
    supervisor.select([30])
    supervisor.block()

    # Labeling an unclassified unit removes it from the unclassified units shown.
    supervisor.move('good', [30])
    supervisor.block()
    assert supervisor.shown_cluster_ids == [20, 2]

    supervisor.cycle_group_filter()
    supervisor.cycle_group_filter()
    assert supervisor.shown_cluster_ids == [30, 11, 1]

    supervisor.undo()
    supervisor.block()
    assert supervisor.shown_cluster_ids == [11, 1]


def test_cycle_group_filter_is_unavailable_in_merge_mode(qtbot, supervisor):
    supervisor.select([30])
    supervisor.block()
    supervisor.toggle_merge_mode()
    assert not supervisor.select_actions.get('cycle_group_filter').isEnabled()

    supervisor.select_actions.cycle_group_filter()
    supervisor.cycle_group_filter()
    supervisor.block()
    assert supervisor.cluster_view._filter_text == ''

    supervisor.toggle_merge_mode()
    assert supervisor.select_actions.get('cycle_group_filter').isEnabled()
