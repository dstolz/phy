"""Test the settings that the view layouts remember."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import json

from pytest import fixture, mark

from ..state import _gui_state_path
from .test_layouts import _create_gui

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


class Component:
    """A component with a value that the layouts remember."""

    value = 'default'

    def __init__(self, gui):
        gui.layouts.add_setting('my_setting', lambda: self.value, self.set, default='default')

    def set(self, value):
        self.value = value


@fixture
def gui(tempdir, qtbot):
    gui = _create_gui(tempdir, qtbot)
    yield gui
    gui.close()


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_layout_setting_switch_copy_reset(gui):
    layouts, component = gui.layouts, Component(gui)
    component.value = 'one'
    # Every layout starts with the default value, and keeps its own one afterwards.
    layouts.switch(2)
    assert component.value == 'default'
    component.value = 'two'
    layouts.switch(1)
    assert component.value == 'one'
    layouts.switch(2)
    assert component.value == 'two'

    layouts.copy_to(3)
    assert component.value == 'two'
    layouts.switch(3)
    assert component.value == 'two'
    layouts.reset()
    assert component.value == 'default'
    layouts.switch(1)
    assert component.value == 'one'


def test_layout_setting_saved(tempdir, qtbot):
    gui = _create_gui(tempdir, qtbot)
    component = Component(gui)
    component.value = 'one'
    gui.layouts.switch(2)
    component.value = 'two'
    gui.close()

    # A session without the component keeps the values.
    gui = _create_gui(tempdir, qtbot)
    gui.layouts.switch(2)
    gui.close()

    gui = _create_gui(tempdir, qtbot)
    # The value of the first layout is applied as soon as the component adds its setting.
    component = Component(gui)
    assert component.value == 'one'
    gui.layouts.switch(2)
    assert component.value == 'two'
    gui.close()


@mark.parametrize('settings', [None, 'invalid', {'other': 1}])
def test_layout_setting_invalid_state(tempdir, qtbot, settings):
    gui = _create_gui(tempdir, qtbot)
    gui.close()
    path = _gui_state_path('GUI', config_dir=tempdir)
    state = json.loads(path.read_text())
    state['layouts']['1']['settings'] = settings
    path.write_text(json.dumps(state))

    gui = _create_gui(tempdir, qtbot)
    assert Component(gui).value == 'default'
    gui.close()
