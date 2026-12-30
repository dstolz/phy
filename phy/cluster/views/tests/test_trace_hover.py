"""Test the spike hovered in another view, emphasized in the trace view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from numpy.testing import assert_allclose as ac
from phylib.utils import Bunch
from phylib.utils.geometry import linear_positions

from ..trace import TraceImageView, TraceView, select_traces
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

N_CHANNELS = 5
SAMPLE_RATE = 2000.0
DURATION = 4.0


def _traces(n_channels=N_CHANNELS):
    rng = np.random.RandomState(0)
    return rng.normal(size=(int(DURATION * SAMPLE_RATE), n_channels))


def _trace_view(qtbot, gui, traces, **kwargs):
    def get_traces(interval):
        return Bunch(data=select_traces(traces, interval, sample_rate=SAMPLE_RATE), waveforms=[])

    v = TraceView(
        traces=get_traces,
        spike_times=lambda: None,
        n_channels=traces.shape[1],
        sample_rate=SAMPLE_RATE,
        duration=DURATION,
        channel_positions=linear_positions(traces.shape[1]),
        **kwargs,
    )
    v.hover_linked = True
    v.hovered_waveform_duration = 10 / SAMPLE_RATE
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.set_interval((1.0, 1.25))
    return v


def _attribute(visual, name):
    """The values of a vertex attribute of a visual, one row per vertex."""
    data = visual.program[name]
    return np.asarray(data.view(np.ndarray)[name]).reshape((len(data), -1))


def _hover_positions(v):
    """Positions in NDC of the hovered waveform's vertices, before the layout."""
    return _attribute(v.hover_visual, 'a_position')[:, :2]


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_trace_view_emphasizes_a_hovered_spike_in_the_interval(qtbot, gui):
    """A spike hovered in another view is drawn over the displayed traces, with a band."""
    traces = _traces()
    v = _trace_view(qtbot, gui, traces)
    assert v.actions.get('toggle_go_to_hovered_spike').isChecked()
    assert v.hover_visual._hidden and v.hover_band_visual._hidden

    # Spike at 1.1 s, on channels 1 and 3, exactly in the middle of a 10-sample waveform.
    v.set_hovered_spike(7, spike_time=1.1, channel_ids=[3, 1, 99], cluster_id=4)
    assert v.interval == (1.0, 1.25)
    assert not v.hover_visual._hidden and not v.hover_band_visual._hidden
    assert v.status.endswith(' Spike 7 (cluster 4).')

    # The waveform is the displayed traces, after their median is removed, around the spike,
    # on the valid channels.
    shown = select_traces(traces, v.interval, sample_rate=SAMPLE_RATE)
    s = int(round((1.1 - 1.0) * SAMPLE_RATE))
    assert v._hovered_spike.channel_ids.tolist() == [3, 1]
    assert v._hovered_spike_samples() == (s - 5, s + 5)
    positions = _hover_positions(v)
    assert positions.shape == (2 * 10, 2)
    db = v.data_bounds
    expected_y = shown[s - 5 : s + 5, [3, 1]].T.ravel()
    ac(positions[:, 1], -1 + 2 * (expected_y - db[1]) / (db[3] - db[1]), rtol=1e-5, atol=1e-5)
    expected_t = 1.0 + np.arange(s - 5, s + 5) / SAMPLE_RATE
    ac(positions[:10, 0], -1 + 2 * (expected_t - db[0]) / (db[2] - db[0]), atol=1e-5)
    box_index = _attribute(v.hover_visual, 'a_box_index').ravel()
    assert box_index.tolist() == [v.channel_y_ranks[3]] * 10 + [v.channel_y_ranks[1]] * 10

    # The band spans the waveform's time over every channel.
    band = _attribute(v.hover_band_visual, 'a_position')[:, :2]
    assert band[:, 0].min() <= positions[:, 0].min() + 1e-6
    assert band[:, 0].max() >= positions[:, 0].max() - 1e-6
    ac(band[:, 1], [-1, -1, 1, 1])

    # Around a waveform narrower than a few pixels, the band is `hovered_spike_band_width`
    # pixels wide, at the current zoom.
    v.hovered_waveform_duration = 2 / SAMPLE_RATE
    w = v.canvas.get_size()[0]

    def ndc(t):
        return -1 + 2 * (t - db[0]) / (db[2] - db[0])

    for zoom in (1.0, 4.0):
        v.canvas.panzoom.zoom = (zoom, 1.0)
        v.set_hovered_spike(7, spike_time=1.1, channel_ids=[3, 1], cluster_id=4)
        band = _attribute(v.hover_band_visual, 'a_position')[:, 0]
        # Half the minimum width in NDC, and the waveform, one sample before the spike.
        half = v.hovered_spike_band_width / (w * zoom)
        c = ndc(1.1)
        ac(band.min(), min(ndc(1.1 - 1 / SAMPLE_RATE), c - half), atol=1e-5)
        ac(band.max(), max(c, c + half), atol=1e-5)
    v.canvas.panzoom.zoom = (1.0, 1.0)
    v.hovered_waveform_duration = 10 / SAMPLE_RATE

    # Stopping the hover hides both.
    v.set_hovered_spike(None)
    assert v._hovered_spike is None
    assert v.hover_visual._hidden and v.hover_band_visual._hidden
    assert 'Spike' not in v.status

    # A spike at the edge of the interval is cut there.
    v.set_hovered_spike(8, spike_time=1.0005, channel_ids=[0])
    assert v._hovered_spike_samples() == (0, 6)
    assert not v.hover_visual._hidden
    assert v.status.endswith(' Spike 8.')

    # Without channels, only the band is drawn.
    v.set_hovered_spike(9, spike_time=1.2, channel_ids=None)
    assert v.hover_visual._hidden and not v.hover_band_visual._hidden

    _stop_and_close(qtbot, v)


def test_trace_view_goes_to_a_hovered_spike_outside_the_interval(qtbot, gui):
    """The view centers on a hovered spike outside its interval once it stays hovered."""
    v = _trace_view(qtbot, gui, _traces())
    v.go_to_hovered_spike_delay = 0.05

    v.set_hovered_spike(5, spike_time=3.0, channel_ids=[2], cluster_id=1)
    # Not yet: nothing is drawn, and the view has not moved.
    assert v.interval == (1.0, 1.25)
    assert v.hover_visual._hidden and v.hover_band_visual._hidden
    assert 'Spike' not in v.status
    qtbot.waitUntil(lambda: v.interval != (1.0, 1.25))
    ac(v.time, 3.0)
    assert not v.hover_visual._hidden and not v.hover_band_visual._hidden
    assert v.status.endswith(' Spike 5 (cluster 1).')

    # A spike hovered only briefly, then another one, or the end of the hover: no move.
    v.set_hovered_spike(6, spike_time=0.5, channel_ids=[2])
    v.set_hovered_spike(5, spike_time=3.0, channel_ids=[2])
    v.set_hovered_spike(7, spike_time=2.0, channel_ids=[2])
    v.set_hovered_spike(None)
    qtbot.wait(150)
    ac(v.time, 3.0)

    # A selection cancels the move.
    v.set_hovered_spike(6, spike_time=0.5, channel_ids=[2])
    v.on_select(cluster_ids=[])
    qtbot.wait(150)
    ac(v.time, 3.0)

    # Switched off, the view stays and draws nothing for a spike outside.
    v.actions.get('toggle_go_to_hovered_spike').trigger()
    assert not v.go_to_hovered_spike
    v.set_hovered_spike(6, spike_time=0.5, channel_ids=[2])
    qtbot.wait(150)
    ac(v.time, 3.0)
    assert v.hover_visual._hidden and v.hover_band_visual._hidden
    # A spike inside is still drawn.
    v.set_hovered_spike(5, spike_time=3.0, channel_ids=[2])
    assert not v.hover_visual._hidden

    # The choice is saved in the view state.
    assert v.state.go_to_hovered_spike is False

    _stop_and_close(qtbot, v)


def _on_screen(v, time):
    """Position of a time in the canvas, from -1 (left edge) to 1 (right edge)."""
    a, b = v.interval
    panzoom = v.canvas.panzoom
    return float(panzoom.zoom[0] * (-1 + 2 * (time - a) / (b - a) + panzoom.pan[0]))


def _pan_zoom_x(v, pan, zoom):
    v.canvas.panzoom.set_pan_zoom(pan=np.array([pan, 0.0]), zoom=np.array([zoom, 1.0]))


def test_trace_view_shows_a_hovered_spike_whatever_the_pan_and_zoom(qtbot, gui):
    """The hovered spike comes on screen, not only in the loaded interval."""
    v = _trace_view(qtbot, gui, _traces())
    v.go_to_hovered_spike_delay = 0
    panzoom = v.canvas.panzoom

    # In the loaded interval or not, with the time axis zoomed in on its start or end.
    for time in (1.02, 1.125, 1.23, 3.0):
        for pan in (-0.8, 0.0, 0.8):
            v.set_hovered_spike(None)
            v.set_interval((1.0, 1.25))
            _pan_zoom_x(v, pan, 5.0)
            v.set_hovered_spike(5, spike_time=time, channel_ids=[2])
            # The whole waveform is on screen, at the same zoom and vertical position.
            for t in (time - 5 / SAMPLE_RATE, time + 5 / SAMPLE_RATE):
                assert abs(_on_screen(v, t)) <= 1
            assert not v.hover_visual._hidden and not v.hover_band_visual._hidden
            ac(panzoom.zoom, (5.0, 1.0))
            assert panzoom.pan[1] == 0

    # At the edges of the recording, the view goes as far as it can.
    for time in (0.0, 0.001, DURATION - 0.001):
        for pan in (-0.8, 0.8):
            v.set_hovered_spike(None)
            v.set_interval((1.0, 1.25))
            _pan_zoom_x(v, pan, 5.0)
            v.set_hovered_spike(5, spike_time=time, channel_ids=[2])
            assert abs(_on_screen(v, time)) <= 1
            assert not v.hover_visual._hidden

    # Zoomed in so much that the waveform is wider than the view, the spike is in the middle.
    v.set_interval((1.0, 1.25))
    _pan_zoom_x(v, 0.5, 200.0)
    v.set_hovered_spike(5, spike_time=1.2, channel_ids=[2])
    ac(_on_screen(v, 1.2), 0, atol=1e-6)
    _stop_and_close(qtbot, v)


def test_trace_view_stays_when_the_hovered_spike_is_on_screen(qtbot, gui):
    v = _trace_view(qtbot, gui, _traces())
    v.go_to_hovered_spike_delay = 0
    panzoom = v.canvas.panzoom
    _pan_zoom_x(v, -0.5, 4.0)

    # The view shows 1.15625 s to 1.21875 s.
    v.set_hovered_spike(5, spike_time=1.2, channel_ids=[2])
    assert v.interval == (1.0, 1.25)
    ac(panzoom.pan, (-0.5, 0.0))

    # A waveform cut by the edge of the view is not entirely on screen.
    v.set_hovered_spike(6, spike_time=1.217, channel_ids=[2])
    ac(_on_screen(v, 1.217), 0, atol=1e-6)

    # Neither is one cut by the edge of the loaded interval.
    v.set_interval((1.0, 1.25))
    _pan_zoom_x(v, 0.0, 1.0)
    v.set_hovered_spike(7, spike_time=1.249, channel_ids=[2])
    i0, i1 = v._hovered_spike_samples()
    assert i1 - i0 == 10
    ac(_on_screen(v, 1.249), 0, atol=1e-6)

    # Switched off, the view stays although the spike is off screen.
    v.toggle_go_to_hovered_spike(False)
    v.set_interval((1.0, 1.25))
    _pan_zoom_x(v, -0.5, 4.0)
    v.set_hovered_spike(8, spike_time=1.05, channel_ids=[2])
    assert v.interval == (1.0, 1.25)
    ac(panzoom.pan, (-0.5, 0.0))
    _stop_and_close(qtbot, v)


def test_trace_view_waits_before_panning_to_a_hovered_spike(qtbot, gui):
    v = _trace_view(qtbot, gui, _traces())
    v.go_to_hovered_spike_delay = 0.05
    _pan_zoom_x(v, 0.8, 5.0)

    # Hovered only briefly: no move.
    v.set_hovered_spike(5, spike_time=1.2, channel_ids=[2])
    assert v.canvas.panzoom.pan[0] == 0.8
    v.set_hovered_spike(None)
    qtbot.wait(150)
    assert v.canvas.panzoom.pan[0] == 0.8

    v.set_hovered_spike(5, spike_time=1.2, channel_ids=[2])
    qtbot.waitUntil(lambda: abs(_on_screen(v, 1.2)) < 1e-6)
    _stop_and_close(qtbot, v)


def test_trace_view_uncovers_a_hovered_spike_behind_the_labels(qtbot, gui):
    """The names of the shanks and of the channels, at the left, hide the traces."""
    v = _trace_view(qtbot, gui, _traces(64), channel_shanks=SHANKS)
    v.go_to_hovered_spike_delay = 0
    v.hovered_waveform_duration = 2 / SAMPLE_RATE
    width = v.canvas.get_size()[0]
    margin = v._group_margin_width
    labels = v._text_width(v.text_visual, v.channel_labels)
    assert margin > 0 and labels > 0

    def hover_at(x):
        """Hover a spike at `x` pixels from the left of the view, and return its time."""
        v.set_hovered_spike(None)
        v.set_interval((1.0, 1.25))
        _pan_zoom_x(v, 0.0, 1.0)
        time = 1.0 + 0.25 * x / width
        v.set_hovered_spike(5, spike_time=time, channel_ids=[2])
        return time

    # Behind the names of the shanks, then those of the channels, then right of them.
    for x in (margin / 2, margin + labels / 2):
        time = hover_at(x)
        assert v.interval != (1.0, 1.25)
        ac(_on_screen(v, time), 0, atol=1e-2)
    hover_at(margin + labels + 10)
    assert v.interval == (1.0, 1.25)

    # What is hidden does not count.
    v.toggle_show_labels(False)
    hover_at(margin + labels / 2)
    assert v.interval == (1.0, 1.25)
    v.do_show_groups = False
    assert v._group_margin_width == 0
    hover_at(margin / 2)
    assert v.interval == (1.0, 1.25)

    # In a view so narrow that the labels reach its center, the spike goes right of them,
    # whatever the zoom, unless they take the whole view.
    for covered, expected in ((0.7, 0.7), (0.95, 0.0)):
        v._group_margin_width = covered * width
        for zoom in (1.0, 1.5, 5.0):
            v.set_hovered_spike(None)
            v.set_interval((1.0, 1.25))
            _pan_zoom_x(v, 0.0, zoom)
            v.set_hovered_spike(5, spike_time=3.0, channel_ids=[2])
            ac(_on_screen(v, 3.0), expected, atol=1e-2)
    _stop_and_close(qtbot, v)


def test_trace_view_ignores_hovered_spikes_while_hidden(qtbot, gui):
    v = _trace_view(qtbot, gui, _traces())
    v.go_to_hovered_spike_delay = 0
    v._dock_visible = False
    v.set_hovered_spike(5, spike_time=3.0, channel_ids=[2])
    assert v._hovered_spike is None
    assert v.interval == (1.0, 1.25)
    assert v.hover_visual._hidden
    _stop_and_close(qtbot, v)


def test_trace_view_redraws_the_hovered_spike_after_moving(qtbot, gui):
    """The hovered spike follows the view: drawn while inside the interval, else hidden."""
    v = _trace_view(qtbot, gui, _traces())
    v.toggle_go_to_hovered_spike(False)
    v.set_hovered_spike(5, spike_time=1.2, channel_ids=[2])
    assert not v.hover_visual._hidden
    v.go_to(3.0)
    assert v.hover_visual._hidden and v.hover_band_visual._hidden
    v.go_to(1.15)
    assert not v.hover_visual._hidden and not v.hover_band_visual._hidden
    _stop_and_close(qtbot, v)


def test_trace_image_view_has_no_hovered_spike(qtbot, gui):
    traces = _traces()

    def get_traces(interval):
        return Bunch(data=select_traces(traces, interval, sample_rate=SAMPLE_RATE))

    v = TraceImageView(
        traces=get_traces,
        n_channels=N_CHANNELS,
        sample_rate=SAMPLE_RATE,
        duration=DURATION,
        channel_positions=linear_positions(N_CHANNELS),
    )
    v.hover_linked = True
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    assert v.actions.get('toggle_go_to_hovered_spike') is None
    time = v.time
    v.go_to_hovered_spike_delay = 0
    v.set_hovered_spike(5, spike_time=0.1, channel_ids=[2])
    assert v._hovered_spike is None
    assert v.time == time
    assert v.actions.get('toggle_zoom_to_hovered_channels') is None
    v.zoom_to_hovered_channels = True
    v.zoom_to_hovered_channels_delay = 0
    v.set_hovered_channels([2])
    assert v.canvas.panzoom.zoom == [1, 1]
    _stop_and_close(qtbot, v)


# Four shanks of 14 channels, then 8 shanks of a single channel.
SHANKS = np.r_[np.repeat(np.arange(4), 14), np.arange(4, 12)]


def _center_y(v, channel_id):
    return sum(v._group_extent(int(v.channel_y_ranks[channel_id]), 1)) / 2


def _view_center(v):
    _, y0, _, y1 = v.canvas.panzoom.get_range()
    return (y0 + y1) / 2


def test_trace_view_centers_the_hovered_channels(qtbot, gui):
    v = _trace_view(qtbot, gui, _traces(64), channel_shanks=SHANKS)
    v.zoom_to_hovered_channels_delay = v.zoom_back_delay = 0
    panzoom = v.canvas.panzoom

    # Off by default.
    action = v.actions.get('toggle_zoom_to_hovered_channels')
    assert not action.isChecked()
    panzoom.set_pan_zoom(pan=np.array([0.1, 0.0]), zoom=np.array([2.0, 4.0]))
    v.set_hovered_channels([20])
    ac(panzoom.pan, (0.1, 0.0))
    action.trigger()
    assert v.zoom_to_hovered_channels

    # The channel is centered at the same zoom, from either origin.
    v.set_hovered_channels([20])
    ac(_view_center(v), _center_y(v, 20), atol=1e-6)
    ac((panzoom.pan[0], *panzoom.zoom), (0.1, 2.0, 4.0))
    v.switch_origin()
    ac(_view_center(v), _center_y(v, 20), atol=1e-6)

    # The middle of channels that fit, else the first one, then back.
    v.set_hovered_channels([20, 24])
    ac(_view_center(v), (_center_y(v, 20) + _center_y(v, 24)) / 2, atol=1e-6)
    v.set_hovered_channels([60, 2])
    ac(_view_center(v), _center_y(v, 60), atol=1e-6)
    v.set_hovered_channels(None)
    ac(panzoom.pan, (0.1, 0.0))
    ac(panzoom.zoom, (2.0, 4.0))

    # The user's own zoom while centered on the channels stays.
    v.set_hovered_channels([20])
    panzoom.set_pan_zoom(pan=np.array([0.0, 0.5]), zoom=np.array([1.0, 3.0]))
    v.set_hovered_channels(None)
    ac(panzoom.pan, (0.0, 0.5))
    ac(panzoom.zoom, (1.0, 3.0))

    # Switching the option off goes back.
    v.set_hovered_channels([20])
    ac(_view_center(v), _center_y(v, 20), atol=1e-6)
    action.trigger()
    ac(panzoom.pan, (0.0, 0.5))
    ac(panzoom.zoom, (1.0, 3.0))
    assert 'zoom_to_hovered_channels' in v.state
    _stop_and_close(qtbot, v)


def test_trace_view_waits_before_centering_the_hovered_channels(qtbot, gui):
    v = _trace_view(qtbot, gui, _traces(64), channel_shanks=SHANKS)
    v.zoom_to_hovered_channels = True
    v.zoom_to_hovered_channels_delay = 0.05
    v.zoom_back_delay = 0.2
    panzoom = v.canvas.panzoom
    panzoom.set_pan_zoom(pan=np.array([0.0, 0.0]), zoom=np.array([1.0, 4.0]))

    def centered(channel_id):
        return abs(_view_center(v) - _center_y(v, channel_id)) < 1e-6

    # Crossing a view does nothing.
    v.set_hovered_channels([20])
    v.set_hovered_channels(None)
    qtbot.wait(300)
    assert panzoom.pan[1] == 0

    # From one view to another, the view goes from one channel to the other.
    v.set_hovered_channels([20])
    qtbot.waitUntil(lambda: centered(20))
    v.set_hovered_channels(None)
    v.set_hovered_channels([2])
    assert panzoom.pan[1] != 0
    qtbot.waitUntil(lambda: centered(2))
    v.set_hovered_channels(None)
    assert panzoom.pan[1] != 0
    qtbot.waitUntil(lambda: panzoom.pan[1] == 0)
    _stop_and_close(qtbot, v)
