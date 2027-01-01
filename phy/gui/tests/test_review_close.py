"""Closing a GUI: the question whether it may close, then the release of its handlers."""

from phylib.utils import connect, unconnect
from phylib.utils.event import _EVENT
from pytest import fixture

from ..gui import GUI
from ..qt import QLabel


@fixture
def gui(tempdir, qtbot):
    gui = GUI(config_dir=tempdir)
    gui.set_default_actions()
    gui.show()
    yield gui
    gui.close()


@fixture
def events(gui):
    """The names of the events of the GUI and its views, in the order they are emitted."""
    out = []
    handlers = [
        connect(lambda *args, name=name: out.append(name), event=name)
        for name in ('close', 'close_accepted', 'closed', 'close_view')
    ]
    yield out
    unconnect(*handlers)


def _handlers_of(*senders):
    return [
        (event, func)
        for event, sender, func, _ in _EVENT._callbacks
        if any(sender is s for s in senders)
    ]


def test_review_refused_close_tears_nothing_down(gui, events):
    gui.add_view(QLabel())
    before = list(_EVENT._callbacks)

    @connect(sender=gui)
    def on_close(sender):
        return False

    assert not gui.close()
    assert gui.isVisible()
    assert events == ['close']
    unconnect(on_close)
    assert _EVENT._callbacks == before

    events.clear()
    assert gui.close()
    assert events == ['close', 'close_accepted', 'closed', 'close_view']


def test_review_closed_gui_releases_its_views(gui, events):
    """The cleanup that a view does when the user closes it also runs when the GUI closes."""
    views = [QLabel(), QLabel()]
    closed = []
    for view in views:
        gui.add_view(view)

        @connect(event='close_view', sender=view)
        def on_close_view(view_, gui_):
            closed.append((view_, gui_))
            # An error in the cleanup of a view leaves the others to be cleaned up.
            raise RuntimeError('cleanup failed')

    gui.close()
    assert closed == [(view, gui) for view in views]
    assert not _handlers_of(gui, *views, *(view.dock for view in views))


def test_review_closed_dock_releases_its_view(gui):
    view = QLabel()
    dock = gui.add_view(view)
    connect(lambda *args: None, event='some_event', sender=view)
    assert _handlers_of(view, dock)
    dock.close()
    assert not _handlers_of(view, dock)
