"""Regression tests: example plugins, and the colors of the global views in a merge preview."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from phylib.io.tests.conftest import _make_dataset
from phylib.utils import connect, unconnect
from pytest import fixture, mark

from .test_gui import _template_controller

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


@fixture
def make_controller(tempdir):
    controllers = []

    def make(plugins=()):
        dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
        controller = _template_controller(tempdir, dataset.parent, plugins=list(plugins))
        controllers.append(controller)
        return controller

    yield make
    for controller in controllers:
        controller.close()


def _close(qtbot, gui):
    gui.close()
    qtbot.wait(10)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_action_plugin_adds_its_actions(qtbot, make_controller):
    controller = make_controller(['ExampleActionPlugin'])
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    try:
        assert gui.file_actions.get('display_message')
        assert controller.supervisor.select_actions.get('select_n_first_clusters')
    finally:
        _close(qtbot, gui)


def test_broken_gui_ready_handler_does_not_stop_the_others(qtbot, make_controller):
    controller = make_controller()
    called = []

    @connect(sender=controller, event='gui_ready')
    def broken(sender, gui):
        raise AttributeError('broken plugin')

    @connect(sender=controller, event='gui_ready')
    def working(sender, gui):
        called.append(gui)

    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    try:
        assert called == [gui]
    finally:
        unconnect(broken, working)
        _close(qtbot, gui)


@mark.parametrize(
    'plugin,view_name',
    [
        ('ExampleOpenGLViewPlugin', 'MyOpenGLView'),
        ('ExampleClusterStatsPlugin', 'FeatureHistogram'),
    ],
)
def test_plugin_view_shows_a_selection(qtbot, make_controller, plugin, view_name):
    controller = make_controller([plugin])
    # The controller alone: the errors of a view in a GUI are only logged.
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    view = controller.view_creator[view_name]()
    try:
        cluster_ids = [int(c) for c in controller.supervisor.clustering.cluster_ids[:2]]
        view.on_select(cluster_ids=cluster_ids)
    finally:
        view.canvas.close()
        _close(qtbot, gui)


@mark.parametrize('view_name', ['RasterView', 'TemplateView'])
@mark.parametrize('scheme', ['depth', 'firing_rate'])
def test_merge_preview_with_metric_color_scheme(qtbot, make_controller, view_name, scheme):
    controller = make_controller()
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()
    try:
        view = gui.create_and_add_view(view_name)
        view.color_schemes.set(scheme)
        view.update_color()
        supervisor = controller.supervisor
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids[:2]]
        supervisor.select(cluster_ids)
        supervisor.block()

        assert supervisor.merge_preview.enter()
        assert supervisor.merge_preview.is_active
        supervisor.merge_preview.exit()
    finally:
        _close(qtbot, gui)
