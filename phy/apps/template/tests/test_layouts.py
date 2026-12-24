"""Test the view layouts of the Template GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from phylib.io.tests.conftest import _make_dataset
from pytest import fixture

from phy.cluster.views import ManualClusteringView
from phy.gui.qt import Qt

from .test_gui import _template_controller

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


@fixture
def controller(qtbot, tempdir):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controller = _template_controller(tempdir, dataset.parent)
    gui = controller.create_gui(do_prompt_save=False)
    qtbot.addWidget(gui)
    gui.resize(1600, 900)
    with qtbot.waitExposed(gui):
        gui.show()
    yield controller
    gui.close()
    controller.close()


def _select_pair(supervisor):
    """Select a cluster and its most similar cluster."""
    supervisor.select_actions.next_best()
    supervisor.block()
    supervisor.select_actions.next()
    supervisor.block()
    assert len(supervisor.selected) == 2


def _shown(gui):
    return {view.name for view in gui.views if not view.dock.isHidden()}


def test_default_layouts(qtbot, controller):
    gui = controller.supervisor.gui
    supervisor = controller.supervisor
    tables = {'ClusterView', 'SimilarityView'}
    first = _shown(gui)
    _select_pair(supervisor)

    for index, views in {
        2: {
            'WaveformView',
            'CorrelogramView',
            'SimilarityMatrixView',
            'FeatureView',
            'AmplitudeView',
        },
        3: {
            'WaveformView',
            'ProbeView',
            'AmplitudeView',
            'FiringRateView',
            'CorrelogramView',
            'ISIView',
            'MissedSpikesView',
        },
        4: {'TraceView', 'AmplitudeView', 'WaveformView', 'ProbeView'},
    }.items():
        gui.layouts.switch(index)
        qtbot.wait(50)
        assert _shown(gui) == tables | views
        # The views created for the layout also show the similar cluster.
        for view in gui.views:
            if isinstance(view, ManualClusteringView) and not view.dock.isHidden():
                assert list(view.cluster_ids) == supervisor.selected, view.name

    gui.layouts.switch(1)
    assert _shown(gui) == first
    assert controller.supervisor.cluster_view.dock.isVisible()


def test_layout_hidden_views_defer_updates(qtbot, controller):
    gui, supervisor = controller.supervisor.gui, controller.supervisor
    _select_pair(supervisor)
    feature_view = gui.get_view('FeatureView')
    plotted = []
    plot = feature_view.plot
    feature_view.plot = lambda **kwargs: plotted.append(1) or plot(**kwargs)

    gui.layouts.switch(4)
    for _ in range(2):
        selected = supervisor.selected
        supervisor.select_actions.next_best()
        supervisor.block()
        assert supervisor.selected != selected
    assert not plotted

    # Only the latest selection is plotted, when the view is shown again.
    gui.layouts.switch(1)
    qtbot.waitUntil(lambda: len(plotted) == 1)
    assert list(feature_view.cluster_ids) == supervisor.selected


def test_layout_merge_mode(qtbot, controller):
    gui, supervisor = controller.supervisor.gui, controller.supervisor
    _select_pair(supervisor)
    gui.layouts.switch(2)
    gui.layouts.switch(1)
    supervisor.toggle_merge_mode()
    merge_dock = supervisor.merge_view.dock
    assert not merge_dock.isHidden()

    # The Merge View follows the mode to the other layouts, below the Cluster View.
    for index in (2, 3, 1):
        gui.layouts.switch(index)
        qtbot.wait(20)
        assert supervisor.selection.state.is_merge_mode
        assert merge_dock.isVisible()
        cluster_dock = supervisor.cluster_view.dock
        assert merge_dock.x() == cluster_dock.x()
        assert merge_dock.y() > cluster_dock.y()

    supervisor.toggle_merge_mode()
    assert merge_dock.isHidden()
    for index in (2, 3, 1):
        gui.layouts.switch(index)
        assert merge_dock.isHidden()


def test_layout_recreated_view_keeps_its_shortcuts(qtbot, controller):
    gui = controller.supervisor.gui
    gui.layouts.switch(2)
    old = gui.get_view('WaveformView')
    old.close()
    gui.layouts.switch(1)
    view = gui.get_view('WaveformView')
    assert view is not old
    assert view.name == 'WaveformView'

    # The closed view does not compete for the shortcut, nor for the snippets.
    waveforms_type = view.waveforms_type
    gui.activateWindow()
    qtbot.keyClick(gui, Qt.Key_W)
    qtbot.waitUntil(lambda: view.waveforms_type != waveforms_type)
    assert [actions.name for actions in gui.actions].count('WaveformView') == 1
