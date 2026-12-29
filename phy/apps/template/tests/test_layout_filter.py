"""Test that the view layouts remember which units the Cluster View shows."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.io.model import get_template_params
from phylib.io.tests.conftest import _make_dataset
from pytest import fixture

from phy.apps.template import TemplateController
from phy.cluster.views import ClusterScatterView
from phy.gui.qt import Qt

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


@fixture
def open_controller(qtbot, tempdir):
    """Open the same dataset, with the same GUI state, as many times as needed."""
    params = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controllers = []

    def _open():
        controller = TemplateController(
            config_dir=tempdir / 'config',
            enable_threading=False,
            **get_template_params(params.parent / 'params.py'),
        )
        gui = controller.create_gui(do_prompt_save=False)
        qtbot.addWidget(gui)
        gui.resize(1200, 800)
        with qtbot.waitExposed(gui):
            gui.show()
        controllers.append(controller)
        return controller

    def _close(controller):
        controllers.remove(controller)
        if controller.supervisor.gui is not None:
            controller.supervisor.gui.close()
        controller.close()

    _open.close = _close
    yield _open
    for controller in list(controllers):
        _close(controller)


def _button_text(supervisor):
    return supervisor.select_actions.get('cycle_group_filter').iconText()


def _mark_good(supervisor, n=2):
    """Move the first clusters of the Cluster View to the good group. Return all good clusters."""
    supervisor.move('good', supervisor.shown_cluster_ids[:n])
    supervisor.block()
    get_group = supervisor.cluster_meta.get
    return [c for c in supervisor.clustering.cluster_ids if get_group('group', c) == 'good']


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_layout_remembers_group_filter(qtbot, open_controller):
    controller = open_controller()
    supervisor, gui = controller.supervisor, controller.supervisor.gui
    everything = set(supervisor.shown_cluster_ids)
    good = set(_mark_good(supervisor))
    supervisor.select(list(everything - good)[:1])
    supervisor.block()
    selected = supervisor.selected

    # A layout shows all units until the user changes this.
    gui.layouts.switch(3)
    assert _button_text(supervisor) == 'All units'
    supervisor.cycle_group_filter()
    assert set(supervisor.shown_cluster_ids) == good

    gui.layouts.switch(1)
    assert _button_text(supervisor) == 'All units'
    assert set(supervisor.shown_cluster_ids) == everything

    # The layout button restores the units, the filter field and the text of the other button.
    # The selection does not change, even when the layout hides the selected cluster.
    gui.view_actions.get('layout_3').trigger()
    assert _button_text(supervisor) == 'Good only'
    assert set(supervisor.shown_cluster_ids) == good
    assert supervisor.cluster_view.filter_edit.text() == "group == 'good'"
    assert supervisor.selected == selected

    # A filter of the user is remembered as well.
    gui.layouts.switch(2)
    supervisor.filter('id > 3')
    gui.layouts.switch(3)
    assert _button_text(supervisor) == 'Good only'
    gui.layouts.switch(2)
    assert _button_text(supervisor) == 'Custom filter'
    assert set(supervisor.shown_cluster_ids) == {c for c in everything if c > 3}

    gui.layouts.reset()
    assert _button_text(supervisor) == 'All units'


def test_layout_filter_next_session(qtbot, open_controller):
    controller = open_controller()
    supervisor = controller.supervisor
    good = _mark_good(supervisor)
    supervisor.save()
    supervisor.cycle_group_filter()
    supervisor.gui.create_and_add_view('ClusterScatterView')
    supervisor.gui.layouts.switch(2)
    supervisor.cycle_group_filter()
    supervisor.cycle_group_filter()
    assert _button_text(supervisor) == 'Unclassified only'
    open_controller.close(controller)

    # phy opens with the first layout, and with its units.
    supervisor = open_controller().supervisor
    assert _button_text(supervisor) == 'Good only'
    assert sorted(supervisor.shown_cluster_ids) == sorted(good)
    # The views of all clusters show the same units.
    qtbot.wait(50)
    scatter = supervisor.gui.list_views(ClusterScatterView)[0]
    np.testing.assert_array_equal(scatter.all_cluster_ids, sorted(good))

    supervisor.gui.layouts.switch(2)
    assert _button_text(supervisor) == 'Unclassified only'
    assert not set(supervisor.shown_cluster_ids) & set(good)


def test_layout_filter_merge_mode(qtbot, open_controller):
    supervisor = open_controller().supervisor
    gui = supervisor.gui
    _mark_good(supervisor)
    gui.layouts.switch(3)
    supervisor.cycle_group_filter()
    gui.layouts.switch(1)
    supervisor.select_actions.next_best()
    supervisor.block()

    # Leaving Merge mode in another layout keeps the units of that layout.
    supervisor.toggle_merge_mode()
    gui.layouts.switch(3)
    assert supervisor.selection.state.is_merge_mode
    assert _button_text(supervisor) == 'Good only'
    supervisor.toggle_merge_mode()
    assert _button_text(supervisor) == 'Good only'
    gui.layouts.switch(1)
    assert _button_text(supervisor) == 'All units'

    # In the same layout, it restores the units shown before.
    gui.layouts.switch(3)
    supervisor.toggle_merge_mode()
    gui.layouts.switch(1)
    assert _button_text(supervisor) == 'All units'
    gui.layouts.switch(3)
    supervisor.toggle_merge_mode()
    assert _button_text(supervisor) == 'Good only'


def test_layout_filter_undo_merge_in_other_layout(qtbot, open_controller):
    supervisor = open_controller().supervisor
    gui = supervisor.gui
    _mark_good(supervisor)
    gui.layouts.switch(3)
    supervisor.cycle_group_filter()
    gui.layouts.switch(1)

    supervisor.select(supervisor.shown_cluster_ids[-2:])
    supervisor.block()
    n_clusters = len(supervisor.clustering.cluster_ids)
    supervisor.toggle_merge_mode()
    supervisor.actions.merge()
    supervisor.block()
    merged = supervisor.selected_clusters[0]
    assert len(supervisor.clustering.cluster_ids) == n_clusters - 1

    # Undo goes back to Merge mode, with the units of the current layout.
    gui.layouts.switch(3)
    supervisor.undo()
    assert supervisor.selection.state.is_merge_mode
    assert len(supervisor.clustering.cluster_ids) == n_clusters
    assert _button_text(supervisor) == 'Good only'

    # Redo goes back to what was shown before undo.
    supervisor.redo()
    assert not supervisor.selection.state.is_merge_mode
    assert len(supervisor.clustering.cluster_ids) == n_clusters - 1
    assert _button_text(supervisor) == 'Good only'

    # Redo in another layout than undo shows the merged cluster, as the merge did.
    gui.layouts.switch(1)
    assert _button_text(supervisor) == 'All units'
    supervisor.undo()
    gui.layouts.switch(3)
    assert _button_text(supervisor) == 'Good only'
    supervisor.redo()
    assert merged in supervisor.shown_cluster_ids


def test_layout_filter_shortcut(qtbot, open_controller):
    supervisor = open_controller().supervisor
    gui = supervisor.gui
    _mark_good(supervisor)
    gui.activateWindow()
    qtbot.keyClick(gui, Qt.Key_F)
    assert _button_text(supervisor) == 'Good only'
    qtbot.keyClick(gui, Qt.Key_2, Qt.AltModifier)
    qtbot.waitUntil(lambda: gui.layouts.active == 2)
    assert _button_text(supervisor) == 'All units'
    qtbot.keyClick(gui, Qt.Key_1, Qt.AltModifier)
    qtbot.waitUntil(lambda: gui.layouts.active == 1)
    assert _button_text(supervisor) == 'Good only'
