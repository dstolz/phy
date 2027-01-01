"""Closing the GUI of a supervisor leaves the handlers of everything else connected."""

from phylib.utils import connect, emit, unconnect

from phy.gui.tests.conftest import gui  # noqa: F401

from .test_supervisor import supervisor  # noqa: F401


def test_review_close_keeps_unrelated_handlers(qtbot, supervisor):  # noqa: F811
    gui = supervisor.gui  # noqa: F811
    received = []
    closed = []
    other = object()

    # No sender, a plain function, as the handlers of another GUI or of a plugin.
    @connect
    def on_review_event(sender):
        received.append('no sender')

    connect(lambda sender: received.append('sender'), event='review_event', sender=other)

    @connect(sender=gui)
    def on_closed(sender):
        closed.append(sender)

    try:
        gui.close()
        emit('review_event', other)
    finally:
        unconnect(other, on_review_event)
    assert received == ['no sender', 'sender']
    assert closed == [gui]
