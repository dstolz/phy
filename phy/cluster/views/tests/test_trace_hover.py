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


def _traces():
    rng = np.random.RandomState(0)
    return rng.normal(size=(int(DURATION * SAMPLE_RATE), N_CHANNELS))


def _trace_view(qtbot, gui, traces, **kwargs):
    def get_traces(interval):
        return Bunch(data=select_traces(traces, interval, sample_rate=SAMPLE_RATE), waveforms=[])

    v = TraceView(
        traces=get_traces,
        spike_times=lambda: None,
        n_channels=N_CHANNELS,
        sample_rate=SAMPLE_RATE,
        duration=DURATION,
        channel_positions=linear_positions(N_CHANNELS),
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
    _stop_and_close(qtbot, v)
