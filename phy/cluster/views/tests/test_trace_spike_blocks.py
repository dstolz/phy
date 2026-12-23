"""Test the spikes shown as blocks behind the traces of the trace view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch

from phy.utils.color import selected_cluster_color

from ..trace import TraceImageView, TraceView, _dim_color
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

SAMPLE_RATE = 1000.0
N_CHANNELS = 4
N_SAMPLES = 11
# Start time, cluster, selection index, and channels of every spike.
SPIKES = [(0.41, 2, None, [3]), (0.45, 0, 0, [1, 2]), (0.55, 1, 1, [0])]


def _view(view_class=TraceView, n_channels=N_CHANNELS, spikes=SPIKES):
    def get_traces(interval):
        n = int(round((interval[1] - interval[0]) * SAMPLE_RATE))
        waveforms = [
            Bunch(
                data=np.zeros((N_SAMPLES, len(channel_ids))),
                channel_ids=channel_ids,
                start_time=start_time,
                spike_id=i,
                spike_cluster=cluster_id,
                select_index=select_index,
            )
            for i, (start_time, cluster_id, select_index, channel_ids) in enumerate(spikes)
        ]
        data = np.tile(np.linspace(-1, 1, n)[:, None], (1, n_channels))
        return Bunch(data=data, waveforms=waveforms)

    return view_class(
        traces=get_traces,
        spike_times=lambda: np.array([s[0] for s in spikes]),
        n_channels=n_channels,
        sample_rate=SAMPLE_RATE,
        duration=1,
    )


def _blocks(v):
    """The `(x0, x1, y0, y1)` of every block, in seconds and normalized coordinates, and their
    colors."""
    program = v.spike_block_visual.program
    pos = np.asarray(program['a_position'].tolist()).reshape((-1, 6, 3))
    colors = np.asarray(program['a_color'].tolist()).reshape((-1, 6, 4))
    assert np.all(colors == colors[:, :1])
    start, end = v.interval
    x = start + 0.5 * (pos[..., 0] + 1) * (end - start)
    y = pos[..., 1]
    return np.c_[x.min(axis=1), x.max(axis=1), y.min(axis=1), y.max(axis=1)], colors[:, 0]


def _box_centers(v, channel_ids):
    """The vertical centers of the boxes of some channels, as in the stacked layout."""
    n = v.n_channels
    boxes = v.channel_y_ranks[channel_ids]
    if v.origin == 'top':
        boxes = n - 1 - boxes
    low, high = -1 + 0.95 / n, 1 - 0.95 / n
    return low + boxes * (high - low) / (n - 1)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_dim_color():
    # Bright and dark hues get the same luminance, and keep their hue.
    for color in [(1, 0, 0, 1), (0.6, 1, 0), (0.03, 0.57, 0.99), (1, 1, 1)]:
        dimmed = _dim_color(color, 0.025)
        assert np.isclose(np.dot((0.2126, 0.7152, 0.0722), dimmed**2.2), 0.025)
        np.testing.assert_allclose(dimmed / dimmed.max(), np.array(color[:3]) / max(color[:3]))
    # Darker colors do not change.
    np.testing.assert_array_equal(_dim_color((0, 0, 0), 0.025), 0)
    np.testing.assert_array_equal(_dim_color((0, 0, 0.1), 0.025), (0, 0, 0.1))


def test_trace_view_spike_blocks(qtbot, gui):
    v = _view()
    try:
        v.attach(gui)
        v.set_interval((0.375, 0.625))
        # Colored waveforms by default.
        action = v.actions.get('toggle_spike_blocks')
        assert not action.isChecked()
        assert not v.waveform_visual._hidden
        assert v.spike_block_visual._hidden
        dimmed = np.asarray(v.trace_visual.program['u_trace_colors']).copy()

        # The blocks replace them.
        action.trigger()
        assert v.do_show_spike_blocks
        assert v.waveform_visual._hidden
        assert not v.spike_block_visual._hidden
        # The traces are brighter, as they need not stand back behind waveforms.
        bright = np.asarray(v.trace_visual.program['u_trace_colors'])
        np.testing.assert_allclose(bright[..., :3] * v.trace_color_brightness, dimmed[..., :3])

        # One block per spike and channel, over the duration of the waveform.
        blocks, colors = _blocks(v)
        starts = np.array([0.41, 0.45, 0.45, 0.55])
        np.testing.assert_allclose(blocks[:, 0], starts, atol=1e-5)
        np.testing.assert_allclose(blocks[:, 1], starts + 0.01, atol=1e-5)

        # The colors of the clusters, dimmed and opaque.
        for color, index in zip(colors[1:], (0, 0, 1)):
            expected = _dim_color(selected_cluster_color(index), v.spike_block_luminance)
            np.testing.assert_allclose(color[:3], expected, atol=1e-6)
        np.testing.assert_array_equal(colors[:, 3], 1)

        # The blocks follow the interval.
        v.set_interval((0.4, 0.6))
        np.testing.assert_allclose(_blocks(v)[0][:, 0], starts, atol=1e-5)

        action.trigger()
        assert not v.waveform_visual._hidden
        assert v.spike_block_visual._hidden
        np.testing.assert_array_equal(v.trace_visual.program['u_trace_colors'], dimmed)
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_spike_blocks_channels(qtbot, gui):
    v = _view()
    try:
        v.attach(gui)
        v.do_show_spike_blocks = True
        channel_ids = [3, 1, 2, 0]

        def check():
            blocks, _ = _blocks(v)
            centers = 0.5 * (blocks[:, 2] + blocks[:, 3])
            np.testing.assert_allclose(centers, _box_centers(v, channel_ids), atol=1e-5)
            # The blocks of neighboring channels touch and do not overlap.
            order = np.argsort(blocks[:, 2])
            np.testing.assert_allclose(blocks[order][1:, 2], blocks[order][:-1, 3], atol=1e-5)

        # The blocks follow their channels when these move.
        for origin in ('top', 'bottom', 'top'):
            v.origin = origin
            check()
        v.channel_positions = np.c_[np.zeros(N_CHANNELS), [2, 0, 3, 1]]
        v.channel_sort = 'depth'
        check()
        # They keep their height when the traces are scaled up.
        before = _blocks(v)[0]
        v.increase()
        np.testing.assert_array_equal(_blocks(v)[0], before)
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_spike_blocks_single_channel(qtbot, gui):
    v = _view(n_channels=1, spikes=[(0.5, 0, 0, [0])])
    try:
        v.attach(gui)
        v.do_show_spike_blocks = True
        blocks, _ = _blocks(v)
        # The channel takes the whole height of the view, and so does the block.
        assert blocks[0, 3] - blocks[0, 2] > 1.9
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_spike_blocks_min_width(qtbot, gui):
    v = _view(spikes=[(0.5, 0, 0, [0])])
    try:
        v.attach(gui)
        v.do_show_spike_blocks = True
        v.set_interval((0, 1))
        v.spike_block_min_width = v.canvas.get_size()[0] / 2
        v._draw_waveforms()
        blocks, _ = _blocks(v)
        np.testing.assert_allclose(blocks[0, :2], (0.255, 0.755), atol=1e-5)
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_spike_blocks_empty(qtbot, gui):
    v = _view(spikes=[])
    try:
        v.do_show_spike_blocks = True
        v.set_interval((0.25, 0.75))
        assert v.spike_block_visual._hidden
        assert v.waveform_visual._hidden
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_spike_blocks_split_preview(qtbot, gui):
    v = _view()
    try:
        v.attach(gui)
        v.do_show_spike_blocks = True
        v._draw_spike_blocks({1})
        blocks, colors = _blocks(v)
        # The two channels of the previewed spike come last, in the color of the preview.
        np.testing.assert_allclose(blocks[:, 0], [0.41, 0.55, 0.45, 0.45], atol=1e-5)
        expected = _dim_color(v.split_preview_color, v.spike_block_luminance)
        np.testing.assert_allclose(colors[2:, :3], np.tile(expected, (2, 1)), atol=1e-6)
        assert not np.allclose(colors[1, :3], expected)
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_spike_blocks_state(qtbot, gui):
    v = _view()
    try:
        v.set_state({'do_show_spike_blocks': True})
        v.attach(gui)
        assert v.actions.get('toggle_spike_blocks').isChecked()
        assert v.state.do_show_spike_blocks is True
        assert not v.spike_block_visual._hidden
        assert v.waveform_visual._hidden
    finally:
        _stop_and_close(qtbot, v)


def test_trace_image_view_no_spike_blocks(qtbot, gui):
    v = _view(TraceImageView)
    try:
        v.attach(gui)
        assert 'do_show_spike_blocks' not in v.state_attrs
        assert v.actions.get('toggle_spike_blocks') is None
    finally:
        _stop_and_close(qtbot, v)
