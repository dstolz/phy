"""Test the spikes hovered, clicked and boxed in the trace view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from itertools import product

import numpy as np
from phylib.utils import Bunch, connect, unconnect
from phylib.utils.geometry import linear_positions
from pytest import fixture, skip

from phy.gui.qt import QApplication, QEvent, QMouseEvent, QPoint, Qt
from phy.plot.tests import key_press, mouse_click, mouse_drag, mouse_move

from ..trace import TraceImageView, TraceView, _polyline_distance, select_traces
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

N_CHANNELS = 8
SAMPLE_RATE = 2000.0
DURATION = 4.0

# Spike times, clusters, and the best channel of each cluster. The waveforms are also on the
# channels next to the best one, with a lower amplitude.
SPIKE_TIMES = np.array([0.5, 1.05, 1.10, 1.15, 1.20, 1.20, 3.0])
SPIKE_CLUSTERS = np.array([2, 2, 4, 2, 4, 7, 7])
BEST_CHANNEL = {2: 1, 4: 3, 7: 6}


def _cluster_channels(cluster_id):
    best = BEST_CHANNEL[cluster_id]
    return np.array([best - 1, best, best + 1]), np.array([0.0, 1.0, 0.0])


def _traces():
    traces = np.random.RandomState(0).normal(size=(int(DURATION * SAMPLE_RATE), N_CHANNELS))
    traces *= 0.1
    for t, c in zip(SPIKE_TIMES, SPIKE_CLUSTERS):
        s = int(round(t * SAMPLE_RATE))
        channel_ids, amplitudes = _cluster_channels(c)
        for ch, a in zip(channel_ids, amplitudes):
            traces[s - 2 : s + 3, ch] -= (0.3 + a) * np.array([0.5, 1, 2, 1, 0.5])
    return traces


class _Events:
    def __init__(self, view):
        self.received = []
        self.hovered = []

        @connect(event='select_spike', sender=view)
        def on_select_spike(sender, channel_id=None, spike_id=None, cluster_id=None):
            self.received.append(('select_spike', channel_id, spike_id, cluster_id))

        @connect(event='request_select', sender=view)
        def on_request_select(sender, cluster_ids):
            self.received.append(('request_select', cluster_ids))

        @connect(event='select_more', sender=view)
        def on_select_more(sender, cluster_ids):
            self.received.append(('select_more', cluster_ids))

        @connect(event='spike_hovered', sender=view)
        def on_spike_hovered(sender, spike_id=None):
            self.hovered.append(spike_id)

        self._callbacks = (on_select_spike, on_request_select, on_select_more, on_spike_hovered)

    def close(self):
        unconnect(*self._callbacks)

    def pop(self):
        out, self.received = self.received, []
        return out


def _make_view(all_spikes=True):
    traces = _traces()

    def get_traces(interval):
        data = select_traces(traces, interval, sample_rate=SAMPLE_RATE)
        waveforms = []
        for i, (t, c) in enumerate(zip(SPIKE_TIMES, SPIKE_CLUSTERS)):
            # Only cluster 2 is selected.
            if c != 2 or not interval[0] < t < interval[1]:
                continue
            s = int(round((t - interval[0]) * SAMPLE_RATE))
            channel_ids, amplitudes = _cluster_channels(c)
            waveforms.append(
                Bunch(
                    data=data[s - 5 : s + 5, channel_ids],
                    channel_ids=channel_ids,
                    channel_amps=amplitudes,
                    start_time=t - 5 / SAMPLE_RATE,
                    spike_id=i,
                    spike_cluster=c,
                    select_index=0,
                )
            )
        return Bunch(data=data, waveforms=waveforms)

    def get_spikes(t0, t1):
        a, b = SPIKE_TIMES.searchsorted([t0, t1])
        return Bunch(
            spike_ids=np.arange(a, b),
            spike_times=SPIKE_TIMES[a:b],
            spike_clusters=SPIKE_CLUSTERS[a:b],
        )

    kwargs = {'all_spikes': get_spikes, 'cluster_channels': _cluster_channels}
    v = TraceView(
        traces=get_traces,
        spike_times=lambda: None,
        n_channels=N_CHANNELS,
        sample_rate=SAMPLE_RATE,
        duration=DURATION,
        channel_positions=linear_positions(N_CHANNELS),
        **(kwargs if all_spikes else {}),
    )
    v.hovered_waveform_duration = 10 / SAMPLE_RATE
    v.hover_delay = 0
    return v


@fixture
def view(qtbot, gui):
    v = _make_view()
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.cluster_ids = [2]
    v.set_interval((1.0, 1.25))
    v.events = _Events(v)
    yield v
    v.events.close()
    if not v._closed:
        _stop_and_close(qtbot, v)


def _window(v, time, channel_id, value=None):
    """Pixel position of a time on a channel, at the value of its trace by default."""
    if value is None:
        s = int(round((time - v.interval[0]) * SAMPLE_RATE))
        value = v._traces_data[s, channel_id]
    x0, y0, x1, y1 = v.data_bounds
    center, half = v._channel_transform(channel_id)
    ndc = np.array(
        [
            2 * (time - x0) / (x1 - x0) - 1,
            center + half * (2 * (value - y0) / (y1 - y0) - 1),
        ]
    )
    panzoom = v.canvas.panzoom
    x, y = (ndc + np.asarray(panzoom.pan)) * np.asarray(panzoom._zoom_aspect())
    w, h = v.canvas.get_size()
    return ((x + 1) * w / 2, (1 - y) * h / 2)


def _row(v, channel_id):
    """Bottom and top pixels of the row of a channel."""
    w, h = v.canvas.get_size()
    return sorted((1 - y) * h / 2 for y in v._group_extent(v.channel_y_ranks[channel_id], 1))


def _corners(v, t0, t1, *channel_ids):
    """Window corners of a box around the rows of some channels between two times."""
    y = [y for ch in channel_ids for y in _row(v, ch)]
    return (_window(v, t0, 0, 0)[0], min(y)), (_window(v, t1, 0, 0)[0], max(y))


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_polyline_distance():
    x = np.array([-1.0, 1.0, 3.0])
    y = np.array([[2.0, -1.0], [2.0, 1.0], [0.0, 5.0]])
    np.testing.assert_allclose(_polyline_distance(x, y), [2.0, 0.0])
    # Repeated points.
    np.testing.assert_allclose(_polyline_distance(np.zeros(3), np.full((3, 1), 3.0)), [3.0])


def test_trace_view_waveforms_are_where_they_are_drawn(qtbot):
    """The positions used to find the spikes are those of the traces on the screen."""
    v = _make_view()
    with qtbot.waitExposed(v.canvas):
        v.show()
    try:
        if not hasattr(v.canvas, 'makeCurrent'):
            skip('The offscreen canvas does not render.')
        v.set_interval((1.0, 1.25))
        # Draw a single waveform, in a color that nothing else has.
        v.hovered_spike_color = (0.0, 1.0, 1.0, 1.0)
        v.trace_visual.hide()
        v.waveform_visual.hide()
        h = Bunch(spike_id=2, spike_time=1.1, channel_ids=np.array([3]), cluster_id=4)
        for origin, scaling in product(('top', 'bottom'), (1.0, 3.0)):
            v.origin = origin
            v._set_scaling_value(scaling)
            v._draw_highlighted_waveforms([h])
            v.canvas.makeCurrent()
            v.canvas.paintGL()
            image = v.canvas.grabFramebuffer()
            ratio = image.width() / v.canvas.get_size()[0]
            rows = [
                j / ratio
                for i in range(image.width())
                for j in range(image.height())
                if image.pixelColor(i, j).getRgb()[:3] == (0, 255, 255)
            ]
            assert rows
            # The highest sample: the trough may be below the view.
            i0, i1 = v._waveform_samples(h)
            highest = v._traces_data[i0:i1, 3].max()
            assert abs(min(rows) - _window(v, 1.1, 3, highest)[1]) <= 1.5
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_hover(qtbot, view):
    v, events = view, view.events
    assert v.highlight_waveform_on_hover
    assert v.actions.get('toggle_highlight_waveform_on_hover').isChecked()

    # A displayed spike, then a spike that the view does not color.
    mouse_move(qtbot, v.canvas, _window(v, 1.05, 1))
    assert events.hovered == [1]
    assert not v.hover_visual._hidden and v.hover_band_visual._hidden
    assert v.status.endswith(' Spike 1 (cluster 2).')
    mouse_move(qtbot, v.canvas, _window(v, 1.10, 3))
    assert events.hovered == [1, 2]
    assert v.status.endswith(' Spike 2 (cluster 4).')

    # Two spikes at the same time, on different channels.
    mouse_move(qtbot, v.canvas, _window(v, 1.20, 3))
    mouse_move(qtbot, v.canvas, _window(v, 1.20, 6))
    assert events.hovered == [1, 2, 4, 5]

    # Beside the spikes.
    mouse_move(qtbot, v.canvas, _window(v, 1.125, 6))
    assert events.hovered[-1] is None
    assert v.hover_visual._hidden

    # Moving in time puts other spikes under the mouse cursor.
    mouse_move(qtbot, v.canvas, _window(v, 1.05, 1))
    v.go_right()
    assert events.hovered[-2:] == [1, None]

    v.set_interval((1.0, 1.25))
    v.toggle_highlight_waveform_on_hover(False)
    mouse_move(qtbot, v.canvas, _window(v, 1.05, 1))
    assert events.hovered[-1] is None
    # Hovering and leaving do not select.
    assert events.pop() == []


def test_trace_view_hover_after_zoom_and_scaling(qtbot, view):
    v = view
    v._set_scaling_value(2.0)
    v.canvas.panzoom.set_pan_zoom(pan=np.array([-0.1, 0.1]), zoom=np.array([1.5, 1.5]))
    for spike_id in (2, 3):
        cluster_id = SPIKE_CLUSTERS[spike_id]
        pos = _window(v, SPIKE_TIMES[spike_id], BEST_CHANNEL[cluster_id])
        mouse_move(qtbot, v.canvas, pos)
        assert v._hovered_spike_id == spike_id


def test_trace_view_hover_spike_blocks(qtbot, view):
    """With spike blocks, a spike is under the cursor anywhere in its block."""
    v = view
    low, high = _row(v, 1)
    trough = _window(v, 1.05, 1)
    pos = (trough[0], low + 2)
    assert abs(pos[1] - trough[1]) > 0
    v.toggle_spike_blocks(True)
    assert v._spike_at(pos).spike_id == 1


def test_trace_view_click(qtbot, view):
    v, events = view, view.events
    # A click selects the cluster of the spike, displayed or not.
    mouse_click(qtbot, v.canvas, _window(v, 1.10, 3))
    assert events.pop() == [('select_spike', 3, 2, 4)]
    # The spike stays highlighted, with its band, and is sent to the other views.
    assert v.clicked_spike_id == 2
    assert not v.hover_visual._hidden and not v.hover_band_visual._hidden
    qtbot.waitUntil(lambda: events.hovered[-1:] == [2])

    # Hovering another spike highlights it, then the clicked one again.
    mouse_move(qtbot, v.canvas, _window(v, 1.05, 1))
    assert events.hovered[-1] == 1
    mouse_move(qtbot, v.canvas, _window(v, 1.125, 6))
    qtbot.waitUntil(lambda: events.hovered[-1] == 2)
    assert v._highlighted_spike().spike_id == 2

    # Add a cluster to the selection.
    mouse_click(qtbot, v.canvas, _window(v, 1.20, 6), modifiers=('Control', 'Shift'))
    assert events.pop() == [('select_more', [7])]
    assert v.clicked_spike_id == 5

    # Beside the spikes, Ctrl+click takes the nearest displayed one on the channel.
    mouse_click(qtbot, v.canvas, _window(v, 1.07, 1), modifiers=('Control',))
    assert events.pop() == [('select_spike', 1, 1, 2)]
    # A click there only ends the highlight.
    mouse_click(qtbot, v.canvas, _window(v, 1.125, 6))
    assert events.pop() == []
    assert v.clicked_spike_id is None
    assert events.hovered[-1] is None
    assert v.hover_visual._hidden and v.hover_band_visual._hidden

    # Other buttons and modifiers do not select.
    mouse_click(qtbot, v.canvas, _window(v, 1.10, 3), button='right')
    mouse_click(qtbot, v.canvas, _window(v, 1.10, 3), modifiers=('Shift',))
    mouse_click(qtbot, v.canvas, _window(v, 1.10, 3), modifiers=('Alt',))
    assert events.pop() == []


def test_trace_view_pan_does_not_select(qtbot, view):
    """A quick pan from a spike to another is not a click."""
    v = view
    mouse_drag(qtbot, v.canvas, _window(v, 1.05, 1), _window(v, 1.10, 3))
    assert v.events.pop() == []
    assert v.clicked_spike_id is None
    assert v._selection_box is None


def test_trace_view_box(qtbot, view):
    v, events = view, view.events
    pan = tuple(v.canvas.panzoom.pan)

    # Every spike.
    box = _corners(v, 1.01, 1.24, 0, 7)
    mouse_drag(qtbot, v.canvas, *box, modifiers=('Control',))
    assert events.pop() == [('request_select', [2, 4, 7])]
    # The box is gone, and the view has not moved.
    assert v._selection_box is None and v.selection_box_visual._hidden
    assert v.hover_visual._hidden
    assert tuple(v.canvas.panzoom.pan) == pan

    # From any corner, and restricted in time and in channels.
    mouse_drag(qtbot, v.canvas, *_corners(v, 1.18, 1.22, 3, 6)[::-1], modifiers=('Control',))
    assert events.pop() == [('request_select', [4, 7])]
    mouse_drag(qtbot, v.canvas, *_corners(v, 1.03, 1.17, 3), modifiers=('Control',))
    assert events.pop() == [('request_select', [4])]
    # Cluster 4 has its lowest amplitudes on channel 4: its best channel counts.
    mouse_drag(qtbot, v.canvas, *_corners(v, 1.03, 1.17, 4), modifiers=('Control',))
    assert events.pop() == []

    # Add to the selection.
    box = _corners(v, 1.18, 1.22, 6)
    mouse_drag(qtbot, v.canvas, *box, modifiers=('Control', 'Shift'))
    assert events.pop() == [('select_more', [7])]


def _send(v, event_type, pos, button, buttons):
    p = QPoint(*(int(round(x)) for x in pos))
    QApplication.sendEvent(
        v.canvas, QMouseEvent(event_type, p, p, p, button, buttons, Qt.ControlModifier)
    )


def test_trace_view_box_preview_and_cancel(qtbot, view):
    v, events = view, view.events
    p0, p1 = _corners(v, 1.01, 1.24, 0, 7)

    def start():
        _send(v, QEvent.MouseButtonPress, p0, Qt.LeftButton, Qt.LeftButton)
        _send(v, QEvent.MouseMove, p1, Qt.NoButton, Qt.LeftButton)
        assert not v.selection_box_visual._hidden and not v.hover_visual._hidden
        assert v.status.endswith(' Box: 3 clusters (2, 4, 7).')

    # The number of waveforms drawn is bounded, not the clusters.
    v.selection_box_max_waveforms = 1
    start()
    assert len(v._selection_box.spikes) == 1
    # Back to the start.
    _send(v, QEvent.MouseMove, p0, Qt.NoButton, Qt.LeftButton)
    assert v.selection_box_visual._hidden
    _send(v, QEvent.MouseMove, p1, Qt.NoButton, Qt.LeftButton)
    # Escape.
    key_press(qtbot, v.canvas, 'Escape')
    assert v.selection_box_visual._hidden and v.hover_visual._hidden
    _send(v, QEvent.MouseButtonRelease, p1, Qt.LeftButton, Qt.NoButton)
    assert events.pop() == []

    # Another button.
    start()
    _send(v, QEvent.MouseButtonPress, p1, Qt.RightButton, Qt.LeftButton | Qt.RightButton)
    _send(v, QEvent.MouseButtonRelease, p1, Qt.LeftButton, Qt.RightButton)
    assert v.selection_box_visual._hidden
    assert events.pop() == []


def test_trace_view_without_all_spikes(qtbot, gui):
    """Without the spikes of every cluster, only the displayed ones are found."""
    v = _make_view(all_spikes=False)
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.set_interval((1.0, 1.25))
    try:
        assert v._spike_at(_window(v, 1.05, 1)).spike_id == 1
        assert v._spike_at(_window(v, 1.10, 3)) is None
        spikes, cluster_ids = v._spikes_in_box(np.array([[-1, -1], [1, 1]]))
        assert cluster_ids == [2]
        assert [h.spike_id for h in spikes] == [1, 3]
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_closed_with_a_clicked_spike(qtbot, view):
    v, events = view, view.events
    mouse_click(qtbot, v.canvas, _window(v, 1.10, 3))
    v.dock.close()
    qtbot.wait(20)
    assert events.hovered[-1] is None
    assert v.clicked_spike_id is None


def test_trace_image_view_ignores_the_mouse(qtbot, gui):
    traces = _traces()
    v = TraceImageView(
        traces=lambda interval: Bunch(
            data=select_traces(traces, interval, sample_rate=SAMPLE_RATE)
        ),
        n_channels=N_CHANNELS,
        sample_rate=SAMPLE_RATE,
        duration=DURATION,
        channel_positions=linear_positions(N_CHANNELS),
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    assert 'highlight_waveform_on_hover' not in v.state_attrs
    mouse_move(qtbot, v.canvas, (20, 20))
    for modifiers in ((), ('Control',), ('Shift',)):
        mouse_click(qtbot, v.canvas, (20, 20), modifiers=modifiers)
    mouse_drag(qtbot, v.canvas, (20, 20), (60, 60), modifiers=('Control',))
    _stop_and_close(qtbot, v)
