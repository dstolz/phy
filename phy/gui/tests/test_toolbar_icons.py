"""Test the size of the toolbar icons."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from ..gui import GUI
from . import show_and_wait

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _create_gui(tempdir, qtbot):
    gui = GUI(size=(800, 600), config_dir=tempdir)
    qtbot.addWidget(gui)
    gui.set_default_actions()
    second = gui.add_toolbar('SecondToolbar', 'Second')
    second.addAction(gui.file_actions.get('exit'))
    second.show()
    show_and_wait(qtbot, gui)
    return gui


def _icon_sizes(gui):
    """Return the icon sizes of the toolbars and of their buttons."""
    sizes = set()
    for toolbar in gui._toolbars:
        sizes.add(toolbar.iconSize().width())
        sizes.update(
            toolbar.widgetForAction(action).iconSize().width() for action in toolbar.actions()
        )
    return sizes


def test_small_toolbar_icons(tempdir, qtbot):
    """The menu item changes the icons of every toolbar, and the choice is remembered."""
    gui = _create_gui(tempdir, qtbot)
    action = gui.view_actions.get('small_toolbar_icons')
    assert action in gui.get_menu('&View').actions()
    assert action.text() == 'Small toolbar icons'
    assert not action.isChecked() and not gui.small_toolbar_icons
    assert _icon_sizes(gui) == {24}
    height = gui._toolbar.sizeHint().height()

    action.trigger()
    assert action.isChecked() and gui.small_toolbar_icons
    assert _icon_sizes(gui) == {16}
    assert gui._toolbar.sizeHint().height() < height
    gui.close()

    gui = _create_gui(tempdir, qtbot)
    action = gui.view_actions.get('small_toolbar_icons')
    assert action.isChecked() and gui.small_toolbar_icons
    assert _icon_sizes(gui) == {16}

    # The menu item follows a change made in code.
    gui.set_small_toolbar_icons(False)
    assert not action.isChecked()
    assert _icon_sizes(gui) == {24}
    gui.close()

    gui = _create_gui(tempdir, qtbot)
    assert not gui.small_toolbar_icons
    assert _icon_sizes(gui) == {24}
    gui.close()
