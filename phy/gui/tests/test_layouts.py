"""Test the view layouts."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import json

from phylib.utils import connect, unconnect
from pytest import fixture, mark, raises

from .. import layouts as layouts_module
from ..gui import GUI
from ..layouts import ViewLayouts, _direct_leaf, _iter_leaves, _prune, _view_class_name
from ..qt import QLabel, QSizePolicy, Qt, QWidget, mock_dialogs
from ..state import _gui_state_path
from . import show_and_wait

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


class MyView(QWidget):
    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)


class Table(MyView):
    pass


class A(MyView):
    pass


class B(MyView):
    pass


class C(MyView):
    pass


DEFAULTS = (
    ('First', None),
    ('Second', ('h', (1, 'Table'), (3, ('v', (3, 'B'), (1, 'C'))))),
    ('Third', ('h', (1, 'Table'), (1, 'A'), (1, 'Missing'))),
    ('Fourth', ('h', (1, 'Table'), (1, 'Never'))),
)


def _create_gui(tempdir, qtbot, view_creator=None, **kwargs):
    gui = GUI(
        size=(800, 600),
        config_dir=tempdir,
        view_creator=view_creator or {'A': A, 'B': B, 'C': C, 'Missing': lambda: None},
        default_views=('A', 'B'),
        default_layouts=DEFAULTS,
        **kwargs,
    )
    qtbot.addWidget(gui)
    gui.add_view(Table(), position='left', closable=False)
    gui.set_default_actions()
    gui.create_views()
    show_and_wait(qtbot, gui)
    return gui


@fixture
def gui(tempdir, qtbot):
    gui = _create_gui(tempdir, qtbot)
    yield gui
    gui.close()


def _shown(gui):
    return sorted(view.name for view in gui.views if not view.dock.isHidden())


def _geometry(gui):
    return {view.name: view.dock.geometry() for view in gui.views if not view.dock.isHidden()}


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_layout_arrangements():
    arrangement = ('h', (1, 'A'), (2, ('v', (1, ('h', (1, 'B'), (1, 'C'))), (1, 'D'))))
    assert list(_iter_leaves(arrangement)) == ['A', 'B', 'C', 'D']
    assert _prune(arrangement, {'A', 'C'}) == ('h', (1, 'A'), (2, 'C'))
    assert _prune(arrangement, {'D'}) == 'D'
    assert _prune(arrangement, ()) is None
    # Only D has the width of the second column.
    assert _direct_leaf(arrangement[2][1], 'h') == 'D'
    assert _view_class_name('A (12)') == 'A'
    assert _view_class_name('A') == 'A'


def test_layout_switch(qtbot, gui):
    layouts = gui.layouts
    assert layouts.active == 1
    assert _shown(gui) == ['A', 'B', 'Table']
    gui.resizeDocks([gui.get_view('A').dock], [150], Qt.Horizontal)
    qtbot.wait(10)
    first, b = _geometry(gui), gui.get_view('B')

    # The second layout has never been shown: it is built from its default arrangement.
    layouts.switch(2)
    qtbot.wait(10)
    assert layouts.active == 2
    assert _shown(gui) == ['B', 'C', 'Table']
    second = _geometry(gui)
    assert second['B'].left() == second['C'].left() > second['Table'].right()
    assert second['B'].bottom() < second['C'].top()
    assert second['B'].height() > 2 * second['C'].height()
    assert second['B'].width() > 2 * second['Table'].width()
    # The layouts share the views.
    assert gui.get_view('B') is b

    layouts.switch(1)
    qtbot.wait(10)
    assert _geometry(gui) == first
    layouts.switch(2)
    qtbot.wait(10)
    assert _geometry(gui) == second

    with raises(ValueError):
        layouts.switch(5)


def test_layout_remembers_changes(qtbot, gui):
    layouts = gui.layouts
    layouts.switch(2)
    gui.get_view('B').dock.close()
    # A hidden view is shown again instead of being created twice.
    a = gui.get_view('A')
    gui.view_actions.get('Add A').trigger()
    assert gui.list_views('A') == [a]
    assert _shown(gui) == ['A', 'C', 'Table']
    gui.view_actions.get('Add A').trigger()
    assert _shown(gui) == ['A', 'A (1)', 'C', 'Table']

    # The first layout still has the view that was closed in the second one.
    layouts.switch(1)
    assert _shown(gui) == ['A', 'B', 'Table']
    layouts.switch(2)
    assert _shown(gui) == ['A', 'A (1)', 'C', 'Table']


def test_layout_closed_view_goes_back_to_its_place(qtbot, gui):
    layouts = gui.layouts
    qtbot.wait(10)
    first = _geometry(gui)
    layouts.switch(2)
    gui.get_view('B').dock.close()
    layouts.switch(1)
    qtbot.wait(10)
    assert _geometry(gui) == first


def test_layout_actions(qtbot, gui):
    actions = gui.view_actions
    toolbar = [action.iconText() for action in gui._toolbar.actions()]
    start = toolbar.index('1 First')
    assert toolbar[start : start + 4] == ['1 First', '2 Second', '3 Third', '4 Fourth']
    # The buttons speak for themselves.
    assert 'Layout' not in [label.text() for label in gui._toolbar.findChildren(QLabel)]
    assert actions.get('layout_1').isChecked()
    assert actions.get('layout_2').shortcut().toString() == 'Alt+2'

    actions.get('layout_2').trigger()
    assert gui.layouts.active == 2
    assert [actions.get(f'layout_{i}').isChecked() for i in range(1, 5)] == [0, 1, 0, 0]
    # The active layout stays checked when it is chosen again.
    actions.get('layout_2').trigger()
    assert gui.layouts.active == 2
    assert actions.get('layout_2').isChecked()

    # Snippets.
    gui.snippets.run(':l1')
    assert gui.layouts.active == 1
    gui.snippets.run(':rename_layout My layout')
    assert gui.layouts.name(1) == 'My layout'
    assert actions.get('layout_1').text() == 'Layout 1: My layout'
    gui.layouts.rename('')
    assert gui.layouts.name(1) == 'First'


def test_layout_buttons_without_text(gui):
    """Without toolbar text, the buttons show the number of the layout, and tooltips its name."""
    action = gui.view_actions.get('layout_2')
    gui.view_actions.get('toolbar_button_text').trigger()
    assert action.iconText() == '2'
    assert action.text() == 'Layout 2: Second'
    assert action.toolTip().startswith('Layout 2: Second (')
    gui.layouts.rename('Other', 2)
    assert action.iconText() == '2'
    gui.view_actions.get('toolbar_button_text').trigger()
    assert action.iconText() == '2 Other'


def test_layout_shortcut(qtbot, gui):
    gui.activateWindow()
    qtbot.keyClick(gui, Qt.Key_2, Qt.AltModifier)
    qtbot.waitUntil(lambda: gui.layouts.active == 2)


def test_layout_copy_and_reset(qtbot, gui, monkeypatch):
    layouts = gui.layouts
    gui.get_view('A').dock.close()
    monkeypatch.setattr(ViewLayouts, '_confirm', lambda self, message: False)
    layouts.prompt_copy_to(2)
    layouts.prompt_reset(1)
    assert _shown(gui) == ['B', 'Table']
    assert 'state' not in layouts._entry(2)

    monkeypatch.setattr(ViewLayouts, '_confirm', lambda self, message: True)
    layouts.rename('Mine', 2)
    layouts.prompt_copy_to(2)
    assert layouts.active == 1
    layouts.switch(2)
    assert _shown(gui) == ['B', 'Table']
    assert layouts.name(2) == 'Mine'

    layouts.prompt_reset(2)
    assert _shown(gui) == ['B', 'C', 'Table']
    assert layouts.name(2) == 'Second'

    # This GUI has no default state: the first layout shows the default views.
    layouts.reset(1)
    assert layouts.active == 2
    layouts.switch(1)
    assert _shown(gui) == ['A', 'B', 'Table']


def test_layout_reset_first_layout_to_default_state(tempdir, qtbot):
    gui = _create_gui(tempdir / 'a', qtbot)
    gui.close()
    default_state_path = _gui_state_path('GUI', config_dir=tempdir / 'a')
    state = json.loads(default_state_path.read_text())
    del state['layouts']
    default_state_path.write_text(json.dumps(state))

    gui = _create_gui(tempdir / 'b', qtbot, default_state_path=default_state_path)
    gui.get_view('A').dock.close()
    gui.layouts.reset()
    assert _shown(gui) == ['A', 'B', 'Table']
    gui.close()


def test_layout_dialogs(gui, monkeypatch):
    with mock_dialogs('yes'):
        gui.layouts.prompt_reset(1)
    monkeypatch.setattr(layouts_module, 'input_dialog', lambda *args: ('New & name', True))
    gui.view_actions.rename_layout()
    assert gui.layouts.name(1) == 'New & name'
    assert gui.view_actions.get('layout_1').iconText() == '1 New && name'
    texts = [action.text() for action in gui.layouts._create_button_menu(2).actions()]
    assert texts == ['Rename…', 'Replace with current layout…', 'Reset to default…']
    assert len(gui.layouts._create_button_menu(1).actions()) == 2


def test_layout_unavailable_view(tempdir, qtbot):
    gui = _create_gui(tempdir, qtbot)
    gui.layouts.switch(3)
    assert _shown(gui) == ['A', 'Table']
    gui.layouts.switch(4)
    assert _shown(gui) == ['Table']
    gui.layouts.switch(3)
    assert _shown(gui) == ['A', 'Table']
    gui.close()

    # Another dataset can have the view.
    class Missing(MyView):
        pass

    gui = _create_gui(tempdir, qtbot, view_creator={'A': A, 'Missing': Missing})
    gui.layouts.switch(3)
    assert gui.layouts.active == 3
    gui.close()


def test_layout_saved_state(tempdir, qtbot):
    gui = _create_gui(tempdir, qtbot)
    gui.create_and_add_view('A')
    gui.get_view('A').dock.close()
    gui.resizeDocks([gui.get_view('B').dock], [150], Qt.Horizontal)
    qtbot.wait(10)
    first = _geometry(gui)
    gui.layouts.switch(2)
    gui.create_and_add_view('C')
    gui.get_view('C').dock.close()
    gui.layouts.rename('Renamed')
    qtbot.wait(10)
    second = _geometry(gui)
    assert sorted(second) == ['B', 'C (1)', 'Table']
    gui.close()
    assert gui.state['view_count'] == {'B': 1, 'C': 1, 'Table': 1}

    gui = _create_gui(tempdir, qtbot)
    qtbot.wait(10)
    # The GUI starts with the first layout, whatever the layout it was closed in.
    assert gui.layouts.active == 1
    assert gui.view_actions.get('layout_1').isChecked()
    assert gui.layouts.name(2) == 'Renamed'
    # Only the views of the first layout are created, with the names that the layout knows.
    assert sorted(view.name for view in gui.views) == ['A (1)', 'B', 'Table']
    assert _geometry(gui) == first
    # A new view never gets the name of an existing one.
    assert gui.create_and_add_view('A').name == 'A (2)'
    gui.layouts.switch(2)
    qtbot.wait(10)
    assert _shown(gui) == ['B', 'C (1)', 'Table']
    assert _geometry(gui) == second
    gui.close()


def test_layout_start_after_reset_from_another_layout(tempdir, qtbot):
    gui = _create_gui(tempdir, qtbot)
    gui.get_view('A').dock.close()
    gui.layouts.switch(2)
    gui.layouts.reset(1)
    gui.close()

    # The first layout has no saved arrangement: the GUI starts with its default one.
    gui = _create_gui(tempdir, qtbot)
    assert gui.layouts.active == 1
    assert _shown(gui) == ['A', 'B', 'Table']
    gui.close()


@mark.parametrize('saved', ['invalid', {'active': 12, '2': 'invalid'}])
def test_layout_invalid_state(tempdir, qtbot, saved):
    path = _gui_state_path('GUI', config_dir=tempdir)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'layouts': saved}))
    gui = _create_gui(tempdir, qtbot)
    assert gui.layouts.active == 1
    gui.layouts.switch(2)
    assert _shown(gui) == ['B', 'C', 'Table']
    gui.close()


def test_layout_persistent_view(qtbot, gui):
    # The owner of a persistent view hides it before the switch and shows it afterwards.
    view = MyView()
    gui.add_view(view, below=gui.get_view('Table'), persistent=True)

    @connect(sender=gui)
    def on_layout_will_change(sender):
        view.dock.hide()

    @connect(sender=gui)
    def on_layout_changed(sender, created):
        view.dock.show()

    try:
        for index in (2, 1, 3, 2):
            gui.layouts.switch(index)
            qtbot.wait(10)
            geometry, table = view.dock.geometry(), gui.get_view('Table').dock.geometry()
            assert geometry.top() > table.bottom()
            assert (geometry.left(), geometry.width()) == (table.left(), table.width())
            assert 'MyView' not in gui.layouts.shown_views()
    finally:
        unconnect(on_layout_will_change, on_layout_changed)


def test_gui_without_layouts(tempdir, qtbot):
    gui = GUI(config_dir=tempdir)
    qtbot.addWidget(gui)
    gui.set_default_actions()
    assert gui.layouts is None
    assert gui.view_actions.get('layout_1') is None
    gui.close()
    assert 'layouts' not in gui.state
