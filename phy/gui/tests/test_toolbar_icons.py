"""Test the size of the toolbar icons, and the text of the toolbar buttons."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from ..gui import GUI
from ..qt import Qt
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


def _has_text(gui):
    """Return whether the main toolbar, its first button, and the second toolbar have text."""
    first, second = gui._toolbars
    button = first.widgetForAction(first.actions()[0])
    widgets = (first, button, second, second.widgetForAction(second.actions()[0]))
    return [widget.toolButtonStyle() == Qt.ToolButtonTextBesideIcon for widget in widgets]


def test_toolbar_button_text(tempdir, qtbot):
    """The menu item hides the text of the buttons that have some, and the choice is remembered."""

    def create_gui():
        gui = _create_gui(tempdir, qtbot)
        # One button of the main toolbar, and the whole second toolbar, have text.
        gui.show_text_beside_icons(gui._toolbar.widgetForAction(gui._toolbar.actions()[0]))
        gui.show_text_beside_icons(gui._toolbars[1])
        return gui

    gui = create_gui()
    action = gui.view_actions.get('toolbar_button_text')
    assert action in gui.get_menu('&View').actions()
    assert action.text() == 'Toolbar button text'
    assert action.isChecked() and gui.toolbar_text
    assert _has_text(gui) == [False, True, True, True]

    action.trigger()
    assert not action.isChecked() and not gui.toolbar_text
    assert _has_text(gui) == [False] * 4
    gui.close()

    # Toolbars created in the next session have no text either.
    gui = create_gui()
    action = gui.view_actions.get('toolbar_button_text')
    assert not action.isChecked() and not gui.toolbar_text
    assert _has_text(gui) == [False] * 4

    # The menu item follows a change made in code. Buttons that never had text get none.
    gui.set_toolbar_text(True)
    assert action.isChecked()
    assert _has_text(gui) == [False, True, True, True]
    gui.close()

    gui = create_gui()
    assert gui.toolbar_text
    assert _has_text(gui) == [False, True, True, True]
    gui.close()
