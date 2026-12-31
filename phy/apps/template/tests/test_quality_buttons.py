"""Test the buttons of the Quality menu in the main toolbar of the Template GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from phylib.io.model import get_template_params
from phylib.io.tests.conftest import _make_dataset
from pytest import fixture

from phy.apps._quality import SHOW_ACTION
from phy.gui.qt import QLabel, Qt, QToolBar

from ..gui import TemplateController

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


@fixture
def controller_gui(qtbot, tempdir):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controller = TemplateController(
        config_dir=tempdir / 'config',
        clear_cache=True,
        clear_state=True,
        enable_threading=False,
        **get_template_params(dataset.parent / 'params.py'),
    )
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui):
        gui.show()
    yield controller, gui
    gui.close()
    controller.close()


def _quality_bar(gui):
    return gui._toolbar.findChild(QToolBar, 'QualityButtons')


def test_every_quality_action_has_a_small_button(controller_gui):
    """Every function of the Quality menu has an icon-only button, in the order of the menu, with
    an icon that no other of these buttons has, and a short tooltip."""
    _, gui = controller_gui
    toolbar, bar = gui._toolbar, _quality_bar(gui)
    expected = [a for a in gui.get_menu('&Quality').actions() if not a.isSeparator()]
    assert len(expected) >= 12

    assert [a for a in bar.actions() if not a.isSeparator()] == expected
    # The buttons are after their caption, and Help stays the last button.
    actions = toolbar.actions()
    help_action = gui.help_actions.get('show_all_shortcuts')
    assert actions[-1] is help_action
    widgets = [toolbar.widgetForAction(action) for action in actions]
    caption = widgets[widgets.index(bar) - 1]
    assert isinstance(caption, QLabel) and caption.text() == 'Quality'

    icons = set()
    for action in expected:
        button = bar.widgetForAction(action)
        assert not action.icon().isNull(), action.text()
        assert button.toolButtonStyle() == Qt.ToolButtonIconOnly
        # The size that is drawn, which is not always `button.iconSize()`.
        help_button = toolbar.widgetForAction(help_action)
        assert button.sizeHint().width() < help_button.sizeHint().width()
        assert button.toolTip() and len(button.toolTip()) <= 60, action.text()
        image = action.icon().pixmap(16).toImage()
        icons.add(bytes(image.constBits().asarray(image.byteCount())))
    assert len(icons) == len(expected)


def test_quality_button_runs_the_action(controller_gui):
    """A click does what the menu item does, and an option that is on looks pressed."""
    controller, gui = controller_gui
    session = controller.quality_metrics
    button = _quality_bar(gui).widgetForAction(session.actions.get(SHOW_ACTION))
    assert session.visible and button.isChecked()
    button.click()
    assert not session.visible and not button.isChecked()
    session.actions.run('qcols')
    assert session.visible and button.isChecked()
