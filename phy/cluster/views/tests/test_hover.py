"""Test the waveform popup."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import gc

import numpy as np
from phylib.utils import Bunch
from pytest import mark

from phy.gui.qt import QApplication, QEvent, QPoint, QWindow

from .._hover import WaveformPopup, _HoverEventFilter, _MouseOverFilter, _popup_layout

# ------------------------------------------------------------------------------
# Test waveform popup
# ------------------------------------------------------------------------------


def _n_painted_colors(popup):
    """Number of distinct colors painted in the popup."""
    image = popup.grab().toImage()
    colors = {
        image.pixel(x, y) for x in range(0, image.width(), 2) for y in range(0, image.height(), 2)
    }
    return len(colors)


def test_popup_layout_follows_the_probe():
    # Channels at distinct positions follow the probe geometry: higher is higher.
    centers, size = _popup_layout([[0.0, 0.0], [0.0, 20.0], [16.0, 40.0]])
    assert centers.shape == (3, 2)
    assert np.all(size > 0)
    assert centers[0, 1] < centers[1, 1] < centers[2, 1]
    assert centers[2, 0] > centers[1, 0]
    assert np.all(np.abs(centers) + size <= 1 + 1e-9)

    # One channel, or channels at one position, are stacked from the top.
    for positions in ([[0.0, 0.0]], np.zeros((3, 2))):
        centers, size = _popup_layout(positions)
        assert centers.shape == (len(positions), 2)
        assert np.all(centers[:, 0] == 0)
        assert np.all(np.diff(centers[:, 1]) < 0)
        assert np.all(np.abs(centers) + size <= 1 + 1e-9)


def test_waveform_popup(qtbot):
    popup = WaveformPopup()
    qtbot.addWidget(popup)
    t = np.linspace(0, 2 * np.pi, 30)
    n_channels = 20
    data = np.sin(t)[:, np.newaxis] * np.arange(1, n_channels + 1)
    positions = np.c_[np.zeros(n_channels), 20.0 * np.arange(n_channels)]

    # One waveform, on at most `max_channels` channels.
    popup.set_waveforms(
        Bunch(data=data, channel_positions=positions), title='spike 3', color=(1, 0, 0, 1)
    )
    assert popup.data.shape == (1, 30, WaveformPopup.max_channels)
    assert popup.title == 'spike 3'
    assert popup.color == (1, 0, 0, 1)
    popup.show_at(QPoint(10, 10))
    assert popup.isVisible()
    assert _n_painted_colors(popup) > 2

    # Several waveforms: the less important templates are fainter.
    masks = np.array([[1.0, 0.5], [0.1, 0.0]])
    popup.set_waveforms(
        Bunch(data=np.stack([data[:, :2], -data[:, :2]]), channel_positions=positions, masks=masks)
    )
    assert popup.data.shape == (2, 30, 2)
    np.testing.assert_allclose(popup._alphas, [1.0, 0.25])
    assert popup.color == WaveformPopup.default_color
    assert _n_painted_colors(popup) > 2

    # Flat or missing values are drawn without error.
    popup.set_waveforms(Bunch(data=np.full((30, 1), np.nan)))
    assert popup._scale == 1.0
    popup.grab()

    # The popup stays inside the screen, away from the cursor.
    area = QApplication.primaryScreen().availableGeometry()
    corner = QPoint(area.right() - 2, area.bottom() - 2)
    popup.show_at(corner)
    assert area.contains(popup.geometry())
    assert not popup.geometry().contains(corner)
    popup.close()


# ------------------------------------------------------------------------------
# Test event filters
# ------------------------------------------------------------------------------


class _HoverView:
    """A view reduced to what the event filters need."""

    def __init__(self, filter_class, calls):
        # Deleted before the canvas when the view is garbage collected.
        self.calls = calls
        self.canvas = QWindow()
        self.event_filter = filter_class(self.on_hover)
        self.canvas.installEventFilter(self.event_filter)

    def on_hover(self, *args):
        self.calls.append(args)


@mark.parametrize('filter_class,args', [(_HoverEventFilter, ()), (_MouseOverFilter, (False,))])
def test_event_filter_does_not_call_a_garbage_collected_view(qtbot, filter_class, args):
    calls = []
    view = _HoverView(filter_class, calls)
    view.canvas.show()
    QApplication.sendEvent(view.canvas, QEvent(QEvent.Leave))
    assert calls == [args]

    # The canvas is still shown: it is hidden, which the filter gets, while it is deleted. An
    # exception in the filter makes `qtbot` fail the test.
    del view
    gc.collect()
    assert calls == [args]
