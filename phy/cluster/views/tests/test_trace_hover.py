"""Test the spike hovered in another view, emphasized in the trace view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from numpy.testing import assert_allclose as ac
from phylib.utils import Bunch
from phylib.utils.geometry import linear_positions

from ..trace import TraceImageView, TraceView, _local_channel_boxes, select_traces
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


def test_local_channel_boxes():
    ranks = np.arange(64)

    def boxes(channel_ids, shanks=SHANKS, **kwargs):
        return _local_channel_boxes(ranks, channel_ids, channel_shanks=shanks, **kwargs)

    # The whole shank, however far the channel is from its center.
    assert boxes([14]) == boxes([20]) == boxes([27]) == (14, 14)
    # A shank of a single channel: the nearest dozen, inside the view.
    assert boxes([56]) == (51, 12)
    assert boxes([63]) == (52, 12)
    assert boxes([0], min_channels=20) == (0, 20)
    # Several channels: everything between their shanks.
    assert boxes([0, 20]) == (0, 28)
    # The same shank index on two probes.
    probes = np.repeat([0, 1], 32)
    assert boxes([40], shanks=np.zeros(64), channel_probes=probes) == (32, 32)
    # A single shank, or unknown shanks: the nearest dozen channels.
    assert boxes([30], shanks=np.zeros(64)) == boxes([30], shanks=None) == (25, 12)
    # Fewer channels than the minimum.
    assert _local_channel_boxes(np.arange(5), [4]) == (0, 5)
    # The boxes follow the channel order.
    assert _local_channel_boxes(ranks[::-1], [0], channel_shanks=SHANKS) == (50, 14)


def _visible_channels(v):
    """The channels whose center is visible, from the pan and zoom."""
    _, y0, _, y1 = v.canvas.panzoom.get_range()
    centers = [sum(v._group_extent(int(rank), 1)) / 2 for rank in v.channel_y_ranks]
    return [ch for ch, y in enumerate(centers) if y0 < y < y1]


def test_trace_view_zooms_to_the_hovered_channels(qtbot, gui):
    v = _trace_view(qtbot, gui, _traces(64), channel_shanks=SHANKS)
    v.zoom_to_hovered_channels_delay = v.zoom_back_delay = 0
    panzoom = v.canvas.panzoom
    everything = list(range(64))

    # Off by default.
    action = v.actions.get('toggle_zoom_to_hovered_channels')
    assert not action.isChecked()
    v.set_hovered_channels([20])
    assert _visible_channels(v) == everything
    action.trigger()
    assert v.zoom_to_hovered_channels

    # The shank of the channel, with the same time axis, from either origin.
    panzoom.set_pan_zoom(pan=np.array([0.1, 0.0]), zoom=np.array([2.0, 1.0]))
    v.set_hovered_channels([20])
    assert _visible_channels(v) == list(range(14, 28))
    ac((panzoom.pan[0], panzoom.zoom[0]), (0.1, 2.0))
    v.switch_origin()
    assert _visible_channels(v) == list(range(14, 28))

    # Another shank, of a single channel, then back to the first pan and zoom.
    v.set_hovered_channels([60])
    assert _visible_channels(v) == list(range(52, 64))
    v.set_hovered_channels(None)
    ac(panzoom.pan, (0.1, 0.0))
    ac(panzoom.zoom, (2.0, 1.0))

    # The user's own zoom while zoomed to the channels stays.
    v.set_hovered_channels([20])
    panzoom.set_pan_zoom(pan=np.array([0.0, 0.5]), zoom=np.array([1.0, 3.0]))
    v.set_hovered_channels(None)
    ac(panzoom.pan, (0.0, 0.5))
    ac(panzoom.zoom, (1.0, 3.0))

    # Switching the option off zooms back out.
    v.set_hovered_channels([20])
    assert _visible_channels(v) == list(range(14, 28))
    action.trigger()
    ac(panzoom.pan, (0.0, 0.5))
    ac(panzoom.zoom, (1.0, 3.0))
    assert 'zoom_to_hovered_channels' in v.state
    _stop_and_close(qtbot, v)


def test_trace_view_waits_before_zooming_to_the_hovered_channels(qtbot, gui):
    v = _trace_view(qtbot, gui, _traces(64), channel_shanks=SHANKS)
    v.zoom_to_hovered_channels = True
    v.zoom_to_hovered_channels_delay = 0.05
    v.zoom_back_delay = 0.2
    panzoom = v.canvas.panzoom

    # Crossing a view does nothing.
    v.set_hovered_channels([20])
    v.set_hovered_channels(None)
    qtbot.wait(300)
    assert panzoom.zoom[1] == 1

    # From one view to another, the zoom goes from one shank to the other.
    v.set_hovered_channels([20])
    qtbot.waitUntil(lambda: _visible_channels(v) == list(range(14, 28)))
    v.set_hovered_channels(None)
    v.set_hovered_channels([0])
    assert panzoom.zoom[1] > 1
    qtbot.waitUntil(lambda: _visible_channels(v) == list(range(14)))
    v.set_hovered_channels(None)
    assert panzoom.zoom[1] > 1
    qtbot.waitUntil(lambda: panzoom.zoom[1] == 1)
    _stop_and_close(qtbot, v)
