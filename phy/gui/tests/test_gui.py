"""Test gui."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging

from phylib.utils import connect, emit, unconnect
from pytest import mark, raises

from phy.plot import BaseCanvas

from ..gui import (
    GUI,
    Actions,
    _try_get_matplotlib_canvas,
    _try_get_opengl_canvas,
)
from ..qt import QApplication, QLabel, QMessageBox, QSizePolicy, Qt, QWidget
from ..state import GUIState, _gui_state_path
from . import show_and_wait

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Utilities and fixtures
# ------------------------------------------------------------------------------


def _create_canvas():
    """Create a GL view."""
    c = BaseCanvas()
    return c


# ------------------------------------------------------------------------------
# Test views
# ------------------------------------------------------------------------------


def test_matplotlib_view():
    from matplotlib.pyplot import Figure

    assert isinstance(_try_get_matplotlib_canvas(Figure()), QWidget)
    assert isinstance(_try_get_opengl_canvas(Figure()), Figure)

    class MyFigure:
        figure = Figure()

    assert isinstance(_try_get_matplotlib_canvas(MyFigure()), QWidget)

    class Canvas:
        figure = Figure()

    class MyFigure:
        canvas = Canvas()

    assert isinstance(_try_get_matplotlib_canvas(MyFigure()), QWidget)


def test_opengl_view():
    from phy.plot.base import BaseCanvas

    assert isinstance(_try_get_opengl_canvas(BaseCanvas()), QWidget)
    assert isinstance(_try_get_matplotlib_canvas(BaseCanvas()), BaseCanvas)

    class MyFigure:
        canvas = BaseCanvas()

    assert isinstance(_try_get_opengl_canvas(MyFigure()), QWidget)


# ------------------------------------------------------------------------------
# Test GUI
# ------------------------------------------------------------------------------


def test_gui_noapp(tempdir):
    if not QApplication.instance():
        with raises(RuntimeError):  # pragma: no cover
            GUI(config_dir=tempdir)


def test_gui_1(tempdir, qtbot):
    gui = GUI(position=(200, 100), size=(100, 100), config_dir=tempdir)
    gui.set_default_actions()
    qtbot.addWidget(gui)

    assert gui.name == 'GUI'
    # The title names the phy build: version, and in a checkout its commit and commit date.
    from phy import __build_label__, __version__

    assert __build_label__.startswith(f'phy {__version__}')
    assert gui.windowTitle() == f'GUI - {__build_label__}'

    # Increase coverage.
    @connect(sender=gui)
    def on_show():
        pass

    unconnect(on_show)
    qtbot.keyPress(gui, Qt.Key_Control)
    qtbot.keyRelease(gui, Qt.Key_Control)

    assert isinstance(gui.dialog('Hello'), QMessageBox)

    dock_view = gui.add_view(_create_canvas(), floating=True, closable=True)
    gui.add_view(_create_canvas())
    dock_view.setFloating(False)
    gui.show()

    assert gui.get_view(BaseCanvas)
    assert len(gui.list_views(BaseCanvas)) == 2

    # Check that the close_widget event is fired when the gui widget is
    # closed.
    _close = []

    @connect(sender=dock_view)
    def on_close_dock_widget(sender):
        _close.append(0)

    @connect(sender=dock_view.view)
    def on_close_view(view_, gui):
        _close.append(1)

    dock_view.close()
    assert _close == [1, 0]

    reference = gui.help_actions.show_all_shortcuts()
    assert reference.isVisible()
    assert reference.entries.columnCount() == 5
    assert any(
        reference.entries.item(row, 1).text() == 'About'
        for row in range(reference.entries.rowCount())
    )
    qtbot.keyClick(reference.search, Qt.Key_Escape)
    assert not reference.isVisible()
    assert gui.help_actions.get('show_all_shortcuts').text() == 'Show shortcuts and commands'

    gui.close()

    assert gui.state.geometry_state['geometry']
    assert gui.state.geometry_state['state']

    gui.file_actions.save()
    gui.file_actions.exit()


def test_gui_shortcut_reference_refreshes_plugin_actions(gui, qtbot):
    plugin_actions = Actions(gui, name='Plugin')

    @plugin_actions.add(shortcut='ctrl+alt+p', alias='plugin')
    def plugin_action():
        """Run the plugin action."""

    reference = gui.show_shortcuts_and_commands()
    assert any(
        reference.entries.item(row, 1).text() == 'Plugin action'
        for row in range(reference.entries.rowCount())
    )

    qtbot.keyClicks(reference.search, 'plugin')
    assert reference.entries.rowCount() == 1
    assert reference.entries.item(0, 4).text() == 'Run the plugin action.'


def test_gui_shortcut_reference_lists_mouse_gestures(gui, qtbot):
    plugin_actions = Actions(gui, name='Plugin')
    plugin_actions.add_mouse_gesture('draw_thing', 'alt+left drag', 'Draw a thing.')

    # A mouse gesture is not an action: no QAction, no menu item, no shortcut.
    assert 'draw_thing' not in plugin_actions
    assert plugin_actions.get('draw_thing') is None

    reference = gui.show_shortcuts_and_commands()
    qtbot.keyClicks(reference.search, 'left drag')
    assert reference.entries.rowCount() == 1
    row = [reference.entries.item(0, column).text() for column in range(5)]
    assert row == ['Plugin', 'Draw thing', 'alt+left drag', '-', 'Draw a thing.']

    plugin_actions.remove_all()
    reference.refresh()
    assert reference.entries.item(0, 0).text() == 'No matching shortcuts or commands.'


def test_gui_creator(tempdir, qtbot):
    class MyCanvas(BaseCanvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.actions = Actions(gui, menu='MyCanvas', name='actions')

        def attach(self, gui):
            gui.add_view(self)

    class UnusedClass(BaseCanvas):
        pass

    def _create_my_canvas():
        return MyCanvas()

    # View creator.
    vc = {'BaseCanvas': _create_canvas, 'MyCanvas': _create_my_canvas}

    gui = GUI(position=(200, 100), size=(100, 100), config_dir=tempdir, view_creator=vc)
    gui.set_default_actions()
    qtbot.addWidget(gui)

    # Automatically create the views with the view counts.
    gui._requested_view_count = {'BaseCanvas': 1, 'MyCanvas': 2, 'UnusedClass': 0}
    gui.create_views()
    show_and_wait(qtbot, gui)

    assert gui.view_count == {'BaseCanvas': 1, 'MyCanvas': 2}
    assert len(gui.list_views(BaseCanvas)) == 1

    # Two MyCanvas views.
    views = gui.list_views('MyCanvas')
    assert len(views) == 2

    add_action = gui.view_actions.get('Add MyCanvas')
    view_menu = gui.get_menu('&View')
    add_view_menu = next(
        action.menu() for action in view_menu.actions() if action.text() == 'Add view'
    )
    assert add_action in add_view_menu.actions()

    # Close the first dock widget.
    views[0].dock.toggleViewAction().activate(0)
    gui.remove_menu('&File')

    # One remaining MyCanvas view.
    views = gui.list_views(MyCanvas)
    assert len(views) == 1
    assert views[0].name == 'MyCanvas (1)'
    assert gui.view_count == {'BaseCanvas': 1, 'MyCanvas': 1}

    # Add a new MyCanvas.
    add_action.activate(0)
    views = gui.list_views(MyCanvas)
    assert len(views) == 2
    assert views[0].name == 'MyCanvas (1)'
    assert views[1].name == 'MyCanvas (2)'
    assert gui.view_count == {'BaseCanvas': 1, 'MyCanvas': 2}

    # qtbot.stop()
    gui.close()


def test_gui_dock_widget_1(qtbot, gui):
    gui.show()

    v = _create_canvas()
    gui.add_view(v)

    def callback(checked):
        pass

    # Add 2 buttons.
    b1 = v.dock.add_button(name='b1', text='hello world', callback=callback, tooltip='Say hello')
    assert b1.toolTip() == 'Say hello'

    @v.dock.add_button(
        name='b2', checkable=True, checked=True, icon='f15c', event='button_clicked'
    )
    def callback_1(checked):
        pass

    # Add a checkbox.
    @v.dock.add_checkbox(name='c1', text='checkbox', checked=True)
    def callback_2(checked):
        pass

    # Without a tooltip, a widget shows its name, and never as an identifier.
    assert v.dock.get_widget('c1').toolTip() == 'C1'
    unnamed = v.dock.add_button(name='do_something', text='x', callback=callback)
    assert unnamed.toolTip() == 'Do something'
    for name in ('close', 'screenshot', 'view_menu'):
        assert v.dock.get_widget(name).toolTip().endswith(('this view', '(PNG)'))

    # Make sure the second button reacts to events.
    b2 = v.dock.get_widget('b2')
    assert b2.isChecked()
    emit('button_clicked', v, False)
    assert not b2.isChecked()

    # Set and check the title bar status text.
    v.dock.set_status('this is a status', rich_text='this is a <b>status</b>')
    assert v.dock.status == v.dock._status.toolTip() == 'this is a status'
    assert v.dock._status.text() == 'this is a <b>status</b>'
    v.dock.set_status('this is a status')
    assert v.dock.status == 'this is a status'

    # Set and check the title bar status text.
    full_status = f'---very long---{"------" * 10}'
    v.dock.set_status(full_status)
    assert len(v.dock.status) <= v.dock.max_status_length + 5
    assert v.dock._status.toolTip() == full_status
    assert v.dock._status.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
    title = v.dock.titleBarWidget().findChild(QLabel)
    assert title.toolTip() == v.dock.windowTitle()
    assert title.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored

    b2.click()
    v.dock.get_widget('b1').click()
    v.dock.get_widget('c1').click()


def test_gui_dock_buttons_with_unavailable_font(qtbot, gui, tmp_path, monkeypatch):
    from .. import qt

    monkeypatch.setattr(qt, '_FONTS', {})
    monkeypatch.setattr(qt, '_static_abs_path', lambda name: tmp_path / name)
    view = QWidget()
    gui.add_view(view)
    gui.show()
    calls = []
    button = view.dock.add_button(
        name='custom_action', icon='ffff', checkable=True, callback=calls.append
    )
    named_button = view.dock.add_button(
        name='other_action', text='Run', icon='ffff', callback=calls.append
    )

    assert button.text() == 'custom action'
    assert named_button.text() == 'Run'
    qtbot.mouseClick(button, Qt.LeftButton)
    assert button.isChecked()
    assert calls == [True]
    assert view.dock.get_widget('close').isEnabled()
    view.dock.get_widget('close').click()
    assert gui.list_views() == []


def test_gui_add_view_below(tempdir, qtbot):
    gui = GUI(position=(200, 100), size=(600, 400), config_dir=tempdir)
    qtbot.addWidget(gui)
    top, side, below = QWidget(), QWidget(), QWidget()
    for view in (top, side, below):
        view.setMinimumWidth(200)
    gui.add_view(top, position='left')
    gui.add_view(side, position='right')
    show_and_wait(qtbot, gui)
    qtbot.wait(10)
    top_rect = top.dock.geometry()
    side_rect = side.dock.geometry()

    gui.add_view(below, position='left', below=top)
    qtbot.wait(10)

    # The new dock shares the space of `top` only: placing it beside `top` first would have
    # widened the left area and shrunk `side`.
    assert gui.dockWidgetArea(below.dock) == Qt.LeftDockWidgetArea
    assert below.dock.geometry().top() > top.dock.geometry().bottom()
    assert (below.dock.x(), below.dock.width()) == (top_rect.x(), top_rect.width())
    assert top.dock.width() == top_rect.width()
    assert side.dock.geometry() == side_rect
    gui.close()


def test_gui_view_action(qtbot, gui):
    gui.show()

    v = _create_canvas()
    gui.add_view(v)

    actions = gui.view_actions

    @actions.add(view=v)
    def my_action_1():
        pass

    @actions.add(view=v, view_submenu='view submenu')
    def my_action_2():
        pass

    actions.my_action_1()
    actions.my_action_2()


def test_gui_menu(qtbot, gui):
    gui.get_menu('&File')
    gui.get_submenu('&File', 'Submenu')

    @gui.file_actions.add(menu='Submenu')
    def my_action():
        pass

    gui.get_menu('&Edit', '&File')


def test_gui_status_message(gui):
    assert gui.status_message == ''
    gui.status_message = ':hello world!'
    assert gui.status_message == ':hello world!'

    gui.lock_status()
    gui.status_message = ''
    assert gui.status_message == ':hello world!'
    gui.unlock_status()
    gui.status_message = ''
    assert gui.status_message == ''


def test_gui_toolbar_row_survives_older_states(tempdir, qtbot):
    gui = GUI(size=(800, 600), config_dir=tempdir)
    qtbot.addWidget(gui)
    gui.set_default_actions()
    show_and_wait(qtbot, gui)
    # A state saved before the second toolbar existed, by a phy that listed no toolbars.
    old_state = gui.save_geometry_state()
    assert old_state.pop('toolbars') == ['Toolbar']

    toolbar = gui.add_toolbar('SecondToolbar', 'Second')
    assert toolbar.windowTitle() == 'Second'
    assert toolbar.isHidden()
    toolbar.addAction('Hello')
    toolbar.show()
    assert gui.toolBarBreak(toolbar)

    # Restoring it would append the toolbar to the main toolbar's row.
    gui.restore_geometry_state(old_state)
    assert gui.toolBarBreak(toolbar)

    # A state that knows the toolbar keeps the row the user moved it to.
    gui.removeToolBarBreak(toolbar)
    state = gui.save_geometry_state()
    assert state['toolbars'] == ['Toolbar', 'SecondToolbar']
    gui.insertToolBarBreak(toolbar)
    gui.restore_geometry_state(state)
    assert not gui.toolBarBreak(toolbar)
    gui.close()


def test_gui_geometry_state(tempdir, qtbot):
    _gs = []
    gui = GUI(size=(800, 600), config_dir=tempdir)
    gui.set_default_actions()
    qtbot.addWidget(gui)

    @connect(sender=gui)
    def on_close(sender):
        _gs.append(gui.save_geometry_state())

    gui.add_view(_create_canvas())
    gui.add_view(_create_canvas())
    gui.add_view(_create_canvas())

    assert len(gui.list_views(BaseCanvas)) == 3

    gui.close()

    # Recreate the GUI with the saved state.
    gui = GUI(config_dir=tempdir)
    gui.set_default_actions()

    gui.add_view(_create_canvas())
    gui.add_view(_create_canvas())
    gui.add_view(_create_canvas())

    @connect(sender=gui)
    def on_show(sender):
        gui.restore_geometry_state(_gs[0])

    assert gui.restore_geometry_state(None) is None

    assert len(gui.list_views(BaseCanvas)) == 3

    gui.show()
    gui.close()


@mark.parametrize('saved_size', [True, False])
def test_gui_geometry_state_maximized_dock_sizes(tempdir, qtbot, saved_size):
    # A GUI is shown at its initial size and restores its saved geometry state then. A window
    # restored maximized gets its size from the window system only after the dock layout was
    # restored, and the docks must keep their saved sizes through that resize.

    def create_gui():
        gui = GUI(size=(400, 300), config_dir=tempdir)
        qtbot.addWidget(gui)
        for position in ('left', 'right', 'right'):
            widget = QWidget()
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            gui.add_view(widget, position=position)
        return gui, [view.dock for view in gui.views]

    gui, docks = create_gui()
    show_and_wait(qtbot, gui)
    gui.showMaximized()
    qtbot.waitUntil(lambda: gui.width() > 400)
    gui.resizeDocks(docks, (120, 450, 180), Qt.Horizontal)
    qtbot.wait(10)
    size = gui.size()
    widths = [dock.width() for dock in docks]
    gui.close()

    if not saved_size:
        # A state saved by a phy that did not record the window size.
        state = GUIState(_gui_state_path(gui.name, config_dir=tempdir))
        del state.geometry_state['size']
        state.save()

    gui, docks = create_gui()
    show_and_wait(qtbot, gui)
    qtbot.waitUntil(lambda: gui.size() == size)
    assert gui.isMaximized()
    assert [dock.width() for dock in docks] == widths
    # Once the window has the size the state was saved at, resizing it keeps the dock sizes
    # the user chose instead of restoring the saved ones. Without a saved size, the docks
    # are restored on resize until a timer ends the wait.
    assert (gui._pending_dock_state is None) is saved_size
    gui.close()
