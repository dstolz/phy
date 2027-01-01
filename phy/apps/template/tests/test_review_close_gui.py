"""Closing the Template GUI: the prompt that saves the changes, and what outlives the window."""

import logging
import threading
from contextlib import contextmanager, suppress

import numpy as np
from phylib.io.model import get_template_params
from phylib.io.tests.conftest import _make_dataset
from phylib.utils import connect, emit, unconnect
from phylib.utils.event import _EVENT
from pytest import fixture, mark

from phy.apps import base
from phy.cluster import _unit_match as um
from phy.cluster.tests.unit_match_data import label_all, make_second_session

from .. import gui as template_gui_module
from ..gui import TemplateController, template_gui


def _dataset(path):
    path.mkdir()
    return _make_dataset(path, param='dense', has_spike_attributes=False)


def _controller(params_path, **kwargs):
    return TemplateController(
        config_dir=params_path.parent / 'config',
        clear_cache=True,
        clear_state=True,
        enable_threading=kwargs.pop('enable_threading', False),
        **kwargs,
        **get_template_params(params_path),
    )


@contextmanager
def _open(qtbot, params_path, views=('WaveformView', 'AmplitudeView'), **kwargs):
    controller = _controller(params_path, **kwargs)
    gui = controller.create_gui(default_views=views)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        controller.supervisor.block()
        yield controller, gui
    finally:
        controller.supervisor._is_dirty = False
        gui.close()
        controller.close()


@fixture
def answers(monkeypatch):
    """The answers to the save prompt, in order. Another prompt is an error."""
    out = []
    monkeypatch.setattr(base, '_prompt_save', lambda: out.pop(0))
    return out


def _merge(supervisor, index=0):
    cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids[index : index + 2]]
    supervisor.select(cluster_ids)
    supervisor.block()
    supervisor.actions.merge()
    supervisor.block()
    assert not set(cluster_ids) & set(supervisor.clustering.cluster_ids.tolist())
    assert supervisor.is_dirty()


def _saved_clusters(params_path):
    return np.load(params_path.parent / 'spike_clusters.npy')


# ------------------------------------------------------------------------------
# Save prompt
# ------------------------------------------------------------------------------


def test_review_save_in_the_close_prompt_writes_the_curation(qtbot, tempdir, answers):
    params = _dataset(tempdir / 'a')
    with _open(qtbot, params) as (controller, gui):
        supervisor = controller.supervisor
        _merge(supervisor)
        cluster_id = int(supervisor.clustering.cluster_ids[0])
        supervisor.label('group', 'good', cluster_ids=[cluster_id])
        supervisor.block()
        expected = supervisor.clustering.spike_clusters.copy()
        assert not np.array_equal(_saved_clusters(params), expected)

        answers.append('save')
        assert gui.close()
        assert not answers
        np.testing.assert_array_equal(_saved_clusters(params), expected)
        groups = (params.parent / 'cluster_group.tsv').read_text()
        assert f'{cluster_id}\tgood' in groups


def test_review_close_in_the_close_prompt_writes_nothing(qtbot, tempdir, answers):
    params = _dataset(tempdir / 'a')
    with _open(qtbot, params) as (controller, gui):
        before = _saved_clusters(params)
        _merge(controller.supervisor)
        closed = []
        connect(closed.append, event='closed', sender=gui)
        answers.append('close')
        assert gui.close()
        assert closed == [gui]
        np.testing.assert_array_equal(_saved_clusters(params), before)


def test_review_cancel_in_the_close_prompt_keeps_the_gui_working(qtbot, tempdir, answers):
    params = _dataset(tempdir / 'a')
    with _open(qtbot, params) as (controller, gui):
        supervisor = controller.supervisor
        _merge(supervisor)
        handlers = list(_EVENT._callbacks)
        answers.append('cancel')
        assert not gui.close()
        assert gui.isVisible()
        assert _EVENT._callbacks == handlers
        assert supervisor.gui is gui and controller.spike_cleanup.gui is gui

        # Curation, and the actions that go through the GUI, still work.
        _merge(supervisor)
        # A status message of phy's log reaches the GUI.
        logging.getLogger('phy.review').info('still open')
        assert gui.status_message == 'still open'
        # The next close asks again.
        answers.append('cancel')
        assert not gui.close()
        assert not answers

        gui.file_actions.save()
        assert not supervisor.is_dirty()
        np.testing.assert_array_equal(
            _saved_clusters(params), supervisor.clustering.spike_clusters
        )
        # Nothing to save: no prompt.
        assert gui.close()


def test_review_failed_save_in_the_close_prompt_keeps_the_gui(
    qtbot, tempdir, answers, monkeypatch
):
    params = _dataset(tempdir / 'a')
    with _open(qtbot, params) as (controller, gui):
        supervisor = controller.supervisor
        _merge(supervisor)

        def fail(*args, **kwargs):
            raise OSError('disk full')

        with monkeypatch.context() as m:
            m.setattr(controller.model, 'save_spike_clusters', fail)
            answers.append('save')
            assert not gui.close()
        assert gui.isVisible() and supervisor.is_dirty()
        answers.append('save')
        assert gui.close()
        np.testing.assert_array_equal(
            _saved_clusters(params), supervisor.clustering.spike_clusters
        )


# ------------------------------------------------------------------------------
# Handlers
# ------------------------------------------------------------------------------


def test_review_closed_gui_leaves_no_handler(qtbot, tempdir):
    before = list(_EVENT._callbacks)
    params = _dataset(tempdir / 'a')
    controller = _controller(params)
    gui = controller.create_gui()
    with qtbot.waitExposed(gui):
        gui.show()
    # The default state of the GUI only opens some of the views.
    for name in set(controller.view_creator) - {view.__class__.__name__ for view in gui.views}:
        if name != 'IPythonView':
            assert gui.create_and_add_view(name) is not None, name
    controller.supervisor.select(
        [int(c) for c in controller.supervisor.clustering.cluster_ids[:2]]
    )
    controller.supervisor.block()
    gui.close()
    controller.close()
    assert _EVENT._callbacks == before


def test_review_second_gui_survives_the_first(qtbot, tempdir):
    """Two datasets open in one process: closing one leaves the other able to save."""
    first, second = _dataset(tempdir / 'a'), _dataset(tempdir / 'b')
    with _open(qtbot, second) as (controller, gui):
        with _open(qtbot, first) as (_, first_gui):
            first_gui.close()
        supervisor = controller.supervisor
        _merge(supervisor)
        view = gui.get_view('WaveformView')
        assert view.cluster_ids == supervisor.selected
        gui.file_actions.save()
        np.testing.assert_array_equal(
            _saved_clusters(second), supervisor.clustering.spike_clusters
        )


def test_review_plugin_handlers_go_with_the_controller(qtbot, tempdir, monkeypatch):
    """The example plugins connect their handlers without a sender: those of a dataset that is
    closed must not act on the GUI of the next one."""
    guis = []

    def attach_plugins(controller, **kwargs):
        @connect
        def on_gui_ready(sender, gui):
            guis.append((controller, gui))

            @connect
            def on_review_event(sender):
                guis.append('nested')

        return ['ReviewPlugin']

    monkeypatch.setattr(base, 'attach_plugins', attach_plugins)
    with _open(qtbot, _dataset(tempdir / 'a')) as first:
        pass
    with _open(qtbot, _dataset(tempdir / 'b')) as second:
        assert guis == [first, second]
        emit('review_event', None)
        assert guis == [first, second, 'nested']


def test_review_closed_controller_keeps_the_handlers_of_others(qtbot, tempdir, monkeypatch):
    """`unconnect()` makes the registry anew: a plugin that calls it must not
    have every handler of the process taken for one of its own."""
    received = []

    @connect
    def on_review_event(sender):
        received.append(sender)

    def attach_plugins(controller, **kwargs):
        @connect(sender=controller)
        def on_gui_ready(sender, gui):
            unconnect(on_gui_ready)

        return ['ReviewPlugin']

    try:
        with _open(qtbot, _dataset(tempdir / 'b')) as (controller, _):
            monkeypatch.setattr(base, 'attach_plugins', attach_plugins)
            before = list(_EVENT._callbacks)
            with _open(qtbot, _dataset(tempdir / 'a')):
                pass
            assert _EVENT._callbacks == before
            emit('review_event', controller)
            assert received == [controller]
    finally:
        unconnect(on_review_event)


# ------------------------------------------------------------------------------
# After the window is closed
# ------------------------------------------------------------------------------


def test_review_template_gui_releases_its_log_file(qtbot, tempdir, monkeypatch):
    """`phy db-browse` opens several datasets in one process: each logs in its own file."""
    create_gui = TemplateController.create_gui
    opened = []

    def record(self, **kwargs):
        opened.append((self, create_gui(self, default_views=(), do_prompt_save=False)))
        return opened[-1][1]

    def curate():
        controller, gui = opened[-1]
        controller.supervisor.block()
        _merge(controller.supervisor)
        controller.supervisor._is_dirty = False

    monkeypatch.setattr(TemplateController, 'create_gui', record)
    monkeypatch.setattr(template_gui_module, 'run_app', curate)
    handlers = list(logging.getLogger('phy').handlers)
    logs = []
    for name in ('a', 'b'):
        params = _dataset(tempdir / name)
        logs.append(params.parent / 'phy.log')
        template_gui(params, config_dir=tempdir / 'config', enable_threading=False)
        assert opened[-1][1]._closed
        assert logging.getLogger('phy').handlers == handlers
        if name == 'a':
            first_log = logs[0].read_text(encoding='utf8')
    assert logs[0].read_text(encoding='utf8') == first_log
    for log in logs:
        assert log.read_text(encoding='utf8').count('Curation session started') == 1

    # Nor is it left behind by an error.
    def fail():
        raise RuntimeError('event loop failed')

    monkeypatch.setattr(template_gui_module, 'run_app', fail)
    with suppress(RuntimeError):
        template_gui(
            _dataset(tempdir / 'c'), config_dir=tempdir / 'config', enable_threading=False
        )
    opened[-1][1].close()
    assert logging.getLogger('phy').handlers == handlers


@mark.parametrize('stage', ['reading', 'control'])
def test_review_controller_close_waits_for_the_unit_matching(qtbot, tempdir, monkeypatch, stage):
    """The matching reads the model on a worker thread: closing the model meanwhile would crash
    the process."""
    params = _dataset(tempdir / 'a')
    label_all(params.parent)
    other_params, _ = make_second_session(params.parent, tempdir / 'b', seed=1, noise=0.05)
    started, go = threading.Event(), threading.Event()
    seen = []

    with _open(qtbot, params, views=(), enable_threading=True) as (c, gui):
        name = 'read_model' if stage == 'reading' else 'split_half_control'
        function = getattr(um, name)

        def slow(*args, **kwargs):
            started.set()
            assert go.wait(30)
            seen.append((name, c._model_closed))
            return function(*args, **kwargs)

        monkeypatch.setattr(um, name, slow)
        if stage == 'reading':
            # The matching must stop before it reads this session again.
            monkeypatch.setattr(
                um, 'split_half_control', lambda *args, **kwargs: seen.append('control')
            )
        view = gui.create_and_add_view('UnitMatchView')
        results = []
        connect(lambda *args: results.append(args), event='unit_matches_computed', sender=view)
        view.match(other_params)
        assert started.wait(30)
        gui.close()
        assert view._closed
        threading.Timer(0.2, go.set).start()
        c.close()
        assert c._model_closed
        assert seen == [(name, False)]
        qtbot.wait(50)
        assert view.result is None and not results
        unconnect(view)
