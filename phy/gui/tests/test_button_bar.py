"""Test the button bars of the views."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from PyQt5 import sip
from pytest import fixture, mark, raises

from phy.plot import BaseCanvas

from ..actions import Actions
from ..button_bar import _glyph, set_button
from ..gui import GUI
from ..qt import QApplication, QEvent, Qt, QWidget
from . import show_and_wait

# ------------------------------------------------------------------------------
# Utilities and fixtures
# ------------------------------------------------------------------------------


class MyView(QWidget):
    """A view without a canvas."""


def _add_view(gui, n_actions=0, view=None):
    """Add a view to the GUI, with a number of actions."""
    view = view or MyView()
    gui.add_view(view)
    view.actions = Actions(gui, name=view.name, view=view)
    for i in range(n_actions):
        view.actions.add(lambda: None, name=f'action_{i}', icon='f013')
    QApplication.processEvents()
    return view


def _names(bar):
    return [button.action.objectName() or button.action.text() for button in bar.buttons]


def _shown(bar):
    return [button for button in bar.buttons if not button.isHidden()]


@fixture
def view(gui):
    gui.resize(800, 400)
    return _add_view(gui)


@fixture
def cursor(monkeypatch):
    """The dock where the mouse is."""
    inside = []
    monkeypatch.setattr('phy.gui.gui.DockWidget._contains_cursor', lambda dock: dock in inside)
    monkeypatch.setattr('phy.gui.gui._BUTTON_BAR_HIDE_MS', 1)

    def move_to(dock):
        for left in inside:
            QApplication.sendEvent(left, QEvent(QEvent.Leave))
        inside[:] = [dock] if dock else []
        if dock:
            QApplication.sendEvent(dock, QEvent(QEvent.Enter))

    return move_to


# ------------------------------------------------------------------------------
# Test the buttons
# ------------------------------------------------------------------------------


def test_button_bar_follows_the_menu(qtbot, view):
    bar = view.dock.button_bar
    assert bar.is_empty
    called = []

    view.actions.add(
        lambda: called.append('one'), name='one', icon='f013', tooltip='First', shortcut='ctrl+1'
    )
    view.actions.separator()
    view.actions.add_view_submenu('Choices', icon='f53f', tooltip='Choose')
    assert _names(bar) == ['one']  # A submenu without actions has no button.
    view.actions.add(lambda: called.append('a'), name='a', view_submenu='Choices')
    view.actions.add(lambda: called.append('two'), name='two')
    qtbot.waitUntil(lambda: len(bar.buttons) == 3)

    assert not bar.is_empty
    assert _names(bar) == ['one', 'Choices', 'two']
    one, choices, two = bar.buttons
    assert (one.icon_code, choices.icon_code) == ('f013', 'f53f')
    # A button has no text. Its tooltip has the shortcut of the action.
    assert one.toolTip() == 'First (Ctrl+1)'
    assert choices.toolTip() == 'Choose'
    # An action of a plugin that has neither an icon nor a tooltip still has a button.
    assert _glyph(two.icon_code) is not None
    assert two.toolTip() == 'Two'

    one.click()
    two.click()
    assert called == ['one', 'two']
    assert choices.menu() is view.actions.add_view_submenu('Choices')
    assert bar.get_button('Choices') is choices
    assert bar.get_button('three') is None

    # An action removed from the menu loses its button, and the others keep theirs.
    view.dock._menu.removeAction(view.actions.get('one'))
    qtbot.waitUntil(lambda: _names(bar) == ['Choices', 'two'])
    assert bar.buttons == [choices, two]


def test_button_bar_follows_the_actions(view):
    view.actions.add(lambda checked: None, name='toggle', checkable=True, checked=True)
    view.actions.add(lambda: None, name='plain')
    toggle, plain = view.dock.button_bar.buttons
    action = view.actions.get('toggle')

    assert toggle.isCheckable() and toggle.isChecked()
    assert not plain.isCheckable()
    toggle.click()
    assert not action.isChecked() and not toggle.isChecked()
    action.setChecked(True)
    assert toggle.isChecked()

    view.actions.disable('plain')
    assert not plain.isEnabled() and toggle.isEnabled()
    view.actions.enable('plain')
    assert plain.isEnabled()

    set_button(action, icon='f111+f067')
    action.setShortcut('ctrl+2')
    assert toggle.icon_code == 'f111+f067'
    assert toggle.toolTip() == 'Toggle (Ctrl+2)'


def test_button_bar_does_not_take_the_focus(view):
    """The keyboard shortcuts still work after a click on a button."""
    view.actions.add(lambda: None, name='one')
    for button in (*view.dock.button_bar.buttons, view.dock.get_widget('button_bar')):
        assert button.focusPolicy() == Qt.NoFocus


def test_button_bar_excluded_actions(view):
    """An action that has a button in the title bar does not have a second one."""
    view.dock.add_button(name='refresh', text='R', callback=lambda checked: None)
    view.dock.add_button(name='auto', text='A', checkable=True, callback=lambda checked: None)
    view.actions.add(lambda: None, name='refresh')
    view.actions.add(lambda checked: None, name='toggle_auto', checkable=True)
    view.actions.add(lambda: None, name='typed', view_button=False)
    view.actions.add(lambda: None, name='shown')
    assert _names(view.dock.button_bar) == ['shown']


def test_button_bar_order(view):
    """Actions with a lower order come first, in the order and in the groups of the menu."""
    bar = view.dock.button_bar
    view.actions.add(lambda: None, name='last', button_order=1)
    view.actions.add(lambda: None, name='a')
    view.actions.separator()
    view.actions.add(lambda: None, name='b')
    view.actions.add(lambda: None, name='first', button_order=-1)
    view.actions.add_view_submenu('Choices', button_order=-1)
    view.actions.add(lambda: None, name='c', view_submenu='Choices')
    assert _names(bar) == ['first', 'Choices', 'a', 'b', 'last']
    assert [len(group) for group in bar._groups] == [2, 1, 1, 1]


@mark.parametrize('mode', ('always', 'hover'))
def test_button_bar_overflow(qtbot, gui, cursor, mode):
    """The buttons that do not fit are in the menu of the last button."""
    gui.resize(800, 400)
    gui.set_button_bar_mode(mode)
    view = _add_view(gui, 20)
    cursor(view.dock)
    bar = view.dock.button_bar
    assert bar.isVisible()
    assert len(_shown(bar)) == 20
    assert not bar._more_button.isVisible()

    gui.resize(300, 400)
    qtbot.waitUntil(lambda: view.dock.width() <= 300)
    n = len(_shown(bar))
    assert 0 < n < 20
    assert bar._more_button.isVisible()
    # No button is cut.
    assert all(button.geometry().right() <= bar.width() for button in _shown(bar))
    assert bar._more_button.geometry().right() <= bar.width()
    hidden = [action.objectName() for action in bar._more_menu.actions()]
    assert hidden == [f'action_{i}' for i in range(n, 20)]

    # The bar never prevents the dock from being made narrower.
    assert bar.minimumSizeHint().width() == 0


def test_button_bar_painted_after_grab(qtbot, view):
    """An image taken of the GUI before the bar is shown does not leave its buttons blank."""
    view.actions.add(lambda: None, name='one', icon='f013')
    bar = view.dock.button_bar
    bar._is_stale = True
    view.dock.grab()
    bar.grab()
    view.dock.set_button_bar_mode('always')
    (button,) = bar.buttons
    assert button.isVisible() and button.updatesEnabled()
    image = button.grab().toImage()
    colors = {image.pixel(x, y) for x in range(image.width()) for y in range(image.height())}
    assert len(colors) > 1


# ------------------------------------------------------------------------------
# Test when the bars are shown
# ------------------------------------------------------------------------------


def test_button_bar_modes(qtbot, gui, cursor):
    gui.resize(800, 400)
    view = _add_view(gui, 3)
    other = _add_view(gui, 3, view=BaseCanvas())
    dock, bar = view.dock, view.dock.button_bar
    size = view.size()

    # By default, the bar is visible while the mouse is over the view.
    assert gui.button_bar_mode == 'hover'
    assert not bar.isVisible()
    cursor(dock)
    assert bar.isVisible()
    assert not other.dock.button_bar.isVisible()
    # It is in the title bar, where it neither covers the view nor resizes it.
    assert bar.parent() is dock.titleBarWidget()
    assert view.size() == size
    buttons = dock.titleBarWidget().mapFromGlobal(dock._buttons.mapToGlobal(dock._buttons.pos()))
    assert bar.geometry().right() < buttons.x()

    cursor(other.dock)
    qtbot.waitUntil(lambda: not bar.isVisible())
    assert other.dock.button_bar.isVisible()

    # Always visible, in a row of its own.
    gui.set_button_bar_mode('always')
    assert bar.isVisible() and other.dock.button_bar.isVisible()
    assert bar.parent() is dock.widget()
    qtbot.waitUntil(lambda: view.height() == size.height() - bar.height())
    assert view.width() == size.width()
    cursor(None)
    assert bar.isVisible()

    # Never visible.
    gui.set_button_bar_mode('hidden')
    cursor(dock)
    assert not bar.isVisible() and not other.dock.button_bar.isVisible()
    qtbot.waitUntil(lambda: view.size() == size)

    # The mouse was already over the view.
    gui.set_button_bar_mode('hover')
    assert bar.isVisible()

    with raises(ValueError):
        gui.set_button_bar_mode('sometimes')
    with raises(ValueError):
        dock.set_button_bar_mode('sometimes')


def test_button_bar_hover_over_canvas(qtbot, gui, cursor):
    """An OpenGL canvas is a window of its own: the dock does not get its mouse events."""
    view = _add_view(gui, 3, view=BaseCanvas())
    bar = view.dock.button_bar
    QApplication.sendEvent(view, QEvent(QEvent.Enter))
    assert bar.isVisible()
    QApplication.sendEvent(view, QEvent(QEvent.Leave))
    # The mouse can go from the canvas to a button.
    assert bar.isVisible()
    qtbot.waitUntil(lambda: not bar.isVisible())


def test_button_bar_stays_while_a_menu_is_open(qtbot, view, cursor):
    view.actions.add_view_submenu('Choices')
    view.actions.add(lambda: None, name='a', view_submenu='Choices')
    bar = view.dock.button_bar
    cursor(view.dock)
    menu = bar.get_button('Choices').menu()
    menu.popup(bar.mapToGlobal(bar.rect().bottomLeft()))
    assert bar.is_menu_open
    cursor(None)
    qtbot.wait(30)
    assert bar.isVisible()
    menu.close()
    qtbot.waitUntil(lambda: not bar.isVisible())


def test_button_bar_arrow(qtbot, gui, cursor):
    """The arrow opens and closes the bar of one view, whatever the mode is."""
    gui.resize(800, 400)
    view, other = _add_view(gui, 3), _add_view(gui, 3)
    arrow = view.dock.get_widget('button_bar')
    bar = view.dock.button_bar

    for mode in ('hover', 'hidden'):
        gui.set_button_bar_mode(mode)
        assert arrow.toolTip() == 'Show the buttons of this view'
        text = arrow.text()
        arrow.click()
        assert bar.isVisible() and bar.parent() is view.dock.widget()
        assert not other.dock.button_bar.isVisible()
        assert arrow.toolTip() == 'Hide the buttons of this view'
        assert arrow.text() != text
        assert gui.state['button_bars'] == {'mode': mode, 'toggled': [view.name]}
        arrow.click()
        assert not bar.isVisible()
        assert gui.state['button_bars'] == {'mode': mode, 'toggled': []}

    gui.set_button_bar_mode('always')
    arrow.click()
    assert not bar.isVisible() and other.dock.button_bar.isVisible()

    # Choosing a mode applies to every view.
    gui.set_button_bar_mode('always')
    assert bar.isVisible()
    assert gui.state['button_bars'] == {'mode': 'always', 'toggled': []}


def test_button_bar_view_without_actions(gui):
    """A view without functions has no bar to open."""
    gui.set_button_bar_mode('always')
    view = _add_view(gui)
    arrow = view.dock.get_widget('button_bar')
    assert not arrow.isVisible()
    assert not view.dock.button_bar.isVisible()

    view.actions.add(lambda: None, name='late')
    QApplication.processEvents()
    assert arrow.isVisible()
    assert view.dock.button_bar.isVisible()


def test_button_bar_mode_menu(gui, view, monkeypatch):
    menu = gui.get_submenu('&View', 'Button bars')
    actions = {
        mode: gui.view_actions.get(f'button_bars_{mode}') for mode in ('always', 'hover', 'hidden')
    }
    assert menu.actions() == list(actions.values())
    assert [a.text() for a in menu.actions()] == ['Always visible', 'Show on hover', 'Hidden']
    for mode, action in actions.items():
        action.trigger()
        assert gui.button_bar_mode == view.dock._button_bar_mode == mode
        assert [m for m, a in actions.items() if a.isChecked()] == [mode]
        # Choosing the current mode again keeps it checked.
        action.trigger()
        assert action.isChecked()

    # A right click on the arrow of a view shows the same menu.
    shown = []
    monkeypatch.setattr(type(menu), 'popup', lambda menu, pos: shown.append(menu.title()))
    arrow = view.dock.get_widget('button_bar')
    arrow.customContextMenuRequested.emit(arrow.rect().center())
    assert shown == ['Button bars']


def test_button_bar_state(tempdir, qtbot):
    """The mode, and the views where the bar was opened or closed, are remembered."""

    def create_gui():
        gui = GUI(position=(200, 100), size=(800, 400), config_dir=tempdir)
        gui.set_default_actions()
        qtbot.addWidget(gui)
        show_and_wait(qtbot, gui)
        return gui, [_add_view(gui, 3) for _ in range(2)]

    gui, (view, other) = create_gui()
    gui.set_button_bar_mode('hidden')
    view.dock.toggle_button_bar()
    gui.close()

    gui, (view, other) = create_gui()
    assert gui.button_bar_mode == 'hidden'
    assert gui.view_actions.get('button_bars_hidden').isChecked()
    assert view.dock.button_bar.isVisible()
    assert not other.dock.button_bar.isVisible()

    # A mode that does not exist, for example after an edit of the file.
    gui.state['button_bars'] = {'mode': 'sometimes'}
    gui.close()
    gui, _ = create_gui()
    assert gui.button_bar_mode == 'hover'
    gui.close()


def test_button_bar_events_while_the_gui_is_freed(tempdir, qtbot):
    """Python can clear the attributes of a dock before Qt destroys it, when it frees a closed GUI.
    The events that Qt sends in between raise no error."""
    gui = GUI(position=(200, 100), size=(800, 400), config_dir=tempdir)
    gui.set_default_actions()
    show_and_wait(qtbot, gui)
    views = [_add_view(gui, 3), _add_view(gui, 3, view=BaseCanvas())]
    docks = [view.dock for view in views]
    bars = [dock.button_bar for dock in docks]
    menus = [dock._menu for dock in docks]

    with qtbot.capture_exceptions() as exceptions:
        for widget in (*docks, *bars):
            widget.__dict__.clear()
        for dock, view, menu in zip(docks, views, menus, strict=True):
            for kind in (QEvent.Enter, QEvent.Leave):
                QApplication.sendEvent(dock, QEvent(kind))
                QApplication.sendEvent(view, QEvent(kind))
            menu.addAction('late')
        sip.delete(gui)
        QApplication.processEvents()
    assert exceptions == []


# ------------------------------------------------------------------------------
# Test the title bar
# ------------------------------------------------------------------------------


def test_title_bar_shows_the_name_of_the_view(qtbot, gui, cursor):
    gui.resize(800, 400)
    view = _add_view(gui, 30)
    dock = view.dock
    label = dock._title_label
    assert label.text() == view.name
    assert label.width() >= label.fontMetrics().horizontalAdvance(label.text())

    # A part of the name remains next to the buttons.
    cursor(dock)
    assert dock.button_bar.isVisible()
    assert dock.button_bar.x() > label.x()

    # The name does not prevent the dock from being made narrower.
    assert label.minimumSizeHint().width() == 0 or label.minimumWidth() == 0
    gui.resize(200, 400)
    qtbot.waitUntil(lambda: dock.width() <= 200)
