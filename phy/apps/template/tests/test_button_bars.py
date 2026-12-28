"""Test the button bars of the views of the Template GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from phylib.io.model import get_template_params
from phylib.io.tests.conftest import _make_dataset
from pytest import fixture

from phy.gui.button_bar import _DEFAULT_ICON, _DEFAULT_MENU_ICON, _glyph

from ..gui import TemplateController

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------

# Actions without a button: another button does the same, with a menu instead of a typed name.
_NO_BUTTON = {'set_x_axis', 'set_y_axis', 'set_size', 'set_layout'}
# Views without functions.
_NO_BAR = {'IPythonView'}


@fixture
def gui(qtbot, tempdir):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controller = TemplateController(
        config_dir=tempdir / 'config',
        clear_cache=True,
        clear_state=True,
        enable_threading=False,
        **get_template_params(dataset.parent / 'params.py'),
    )
    gui = controller.create_gui(do_prompt_save=False)
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui):
        gui.show()
    yield gui
    gui.close()
    controller.close()


def test_every_view_function_has_a_button(gui):
    """Every function in the menu of a view has a button, with an icon that no other button of the
    view has, and a tooltip."""
    for name in gui.view_creator:
        if not gui.list_views(name):
            gui.create_and_add_view(name)
    assert {type(view).__name__ for view in gui.views} >= set(gui.view_creator) - _NO_BAR

    for view in gui.views:
        dock, bar = view.dock, view.dock.button_bar
        if type(view).__name__ in _NO_BAR:
            assert bar.is_empty
            continue
        buttons = {button.action: button for button in bar.buttons}
        assert buttons, view.name

        for action in dock._menu.actions():
            name = action.objectName() or action.text()
            if action.isSeparator() or name in _NO_BUTTON:
                continue
            assert action in buttons or dock._has_title_button(name), (view.name, name)

        icons = [button.icon_code for button in buttons.values()]
        assert len(set(icons)) == len(icons), (view.name, sorted(icons))
        for button in buttons.values():
            name = button.action.text()
            assert button.icon_code not in (_DEFAULT_ICON, _DEFAULT_MENU_ICON), (view.name, name)
            assert all(_glyph(code) for code in button.icon_code.split('+')), (view.name, name)
            assert button.toolTip(), (view.name, name)


def test_button_bars_do_not_change_the_dock_sizes(qtbot, gui):
    """The buttons shown on hover do not move the plots."""
    gui.resize(1600, 900)
    qtbot.wait(50)

    def sizes():
        return {view.name: (view.dock.size(), view.dock.widget().size()) for view in gui.views}

    before = sizes()
    for view in gui.views:
        view.dock._set_hovered(True)
        assert view.dock.button_bar.isVisible() != view.dock.button_bar.is_empty
    qtbot.wait(50)
    assert sizes() == before
