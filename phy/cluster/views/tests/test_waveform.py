"""Test views."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose as ac
from phylib.io.mock import artificial_waveforms
from phylib.utils import Bunch, connect, emit, unconnect
from phylib.utils.geometry import staggered_positions
from pytest import raises

from phy.gui.qt import QApplication, QEvent, QProgressDialog, QPushButton, Qt
from phy.plot.tests import key_press, key_release, mouse_click, mouse_drag, mouse_move
from phy.utils.color import selected_cluster_color

from ..waveform import (
    WAVEFORM_ERROR_BANDS,
    WaveformSplitBox,
    WaveformView,
    _traces_enter_box,
    waveform_error_bands,
    waveforms_pass_boxes,
)
from . import _reference_rows, _stop_and_close

# ------------------------------------------------------------------------------
# Test waveform view
# ------------------------------------------------------------------------------


def test_waveform_view(qtbot, tempdir, gui):
    nc = 5
    ns = 10

    w = 10 + 100 * artificial_waveforms(ns, 20, nc)

    def get_waveforms(cluster_id):
        return Bunch(
            data=w,
            masks=np.random.uniform(low=0.0, high=1.0, size=(ns, nc)),
            channel_ids=np.arange(nc),
            channel_labels=[f'{ch * 10}' for ch in range(nc)],
            channel_positions=staggered_positions(nc),
        )

    v = WaveformView(
        waveforms={'waveforms': get_waveforms, 'mean_waveforms': get_waveforms},
        sample_rate=10000.0,
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)

    v.on_select(cluster_ids=[])
    v.on_select(cluster_ids=[0])
    v.on_select(cluster_ids=[0, 2, 3])
    # Each cluster contributes one zero-axis line per channel, independently
    # of the number of waveform traces displayed.
    assert v.line_visual._acc.pos.shape == (3 * nc, 4)
    # Every raw trace in one cluster shares the same retained time-axis row.
    x_rows = v.waveform_visual._acc.items['x']
    n_rows_per_cluster = ns * nc
    assert len({id(row) for row in x_rows[:n_rows_per_cluster]}) == 1
    v.on_select(cluster_ids=[0, 2])

    v.toggle_waveform_overlap(True)
    v.toggle_waveform_overlap(False)

    v.toggle_show_labels(False)
    v.toggle_show_labels(True)

    v.next_waveforms_type()
    v.previous_waveforms_type()
    v.toggle_mean_waveforms(True)
    v.toggle_mean_waveforms(False)

    # Box scaling.
    bs = v.boxed.box_size
    v.increase()
    v.decrease()
    v.reset_scaling()
    ac(v.boxed.box_size, bs)

    bs = v.boxed.box_size
    v.widen()
    v.narrow()
    ac(v.boxed.box_size, bs)

    # Probe scaling.
    bp = v.boxed.box_pos
    v.extend_horizontally()
    v.shrink_horizontally()
    ac(v.boxed.box_pos, bp)

    bp = v.boxed.box_pos
    v.extend_vertically()
    v.shrink_vertically()
    ac(v.boxed.box_pos, bp)

    a, b = v.probe_scaling
    v.probe_scaling = (a, b * 2)
    ac(v.probe_scaling, (a, b * 2))

    a, b = v.box_scaling
    v.box_scaling = (a * 2, b)
    ac(v.box_scaling, (a * 2, b))

    # Simulate channel selection.
    _clicked = []

    @connect(sender=v)
    def on_select_channel(sender, channel_id=None, button=None, key=None):
        _clicked.append((channel_id, button, key))

    # The labels above the waveforms move the channel subplots down: click in that of channel 2.
    width, height = v.canvas.get_size()
    x, y = v.boxed.box_pos[2]
    pos = ((x + 1) * width / 2, (1 - y) * height / 2)
    key_press(qtbot, v.canvas, '2')
    mouse_click(qtbot, v.canvas, pos=pos, button='Left')
    key_release(qtbot, v.canvas, '2')

    assert _clicked == [(2, 'Left', 2)]

    v.set_state(v.state)

    _stop_and_close(qtbot, v)


def test_waveform_view_highlights_displayed_spike_ids_without_reloading(qtbot, gui):
    n_spikes, n_channels, n_samples = 3, 2, 10
    calls = []

    def get_waveforms(cluster_id):
        calls.append(cluster_id)
        return Bunch(
            data=artificial_waveforms(n_spikes, n_samples, n_channels),
            spike_ids=np.array([10, 11, 12]),
            channel_ids=np.arange(n_channels),
            channel_positions=staggered_positions(n_channels),
        )

    v = WaveformView(
        waveforms={'waveforms': get_waveforms, 'mean_waveforms': get_waveforms},
        sample_rate=10000.0,
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    assert calls == [0]

    base_color = np.asarray(v._displayed_bunchs[0].base_color)
    v.set_highlighted_spike_ids([11, 99])
    assert calls == [0]
    colors = v._displayed_bunchs[0].color
    assert colors.shape == (n_spikes * n_channels, 4)
    np.testing.assert_array_equal(colors[:n_channels], np.tile(base_color, (n_channels, 1)))
    np.testing.assert_array_equal(
        colors[n_channels : 2 * n_channels],
        np.tile(v.highlighted_spike_color, (n_channels, 1)),
    )
    np.testing.assert_array_equal(colors[2 * n_channels :], np.tile(base_color, (n_channels, 1)))

    v.toggle_mean_waveforms(True)
    assert not len(v._highlighted_spike_ids)
    _stop_and_close(qtbot, v)


def test_waveform_view_ignores_highlights_without_spike_identity(qtbot, gui):
    n_channels = 2

    def get_waveforms(cluster_id):
        return Bunch(
            data=artificial_waveforms(2, 10, n_channels),
            channel_ids=np.arange(n_channels),
            channel_positions=staggered_positions(n_channels),
        )

    v = WaveformView(waveforms=get_waveforms, sample_rate=10000.0)
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    v.set_highlighted_spike_ids([10])
    assert v._displayed_bunchs[0].color == v._displayed_bunchs[0].base_color

    _stop_and_close(qtbot, v)


def test_waveform_view_rescale_on_waveforms_type(qtbot, gui):
    nc = 5
    ns = 10

    raw = 100 * artificial_waveforms(ns, 20, nc)
    # The mean of the raw waveforms is smaller than their extremes.
    mean = raw.mean(axis=0)[np.newaxis, ...]
    # Templates are a thousand times smaller here, the way they typically are next
    # to raw traces.
    templates = raw / 1000.0

    def _waveforms(data):
        def get_waveforms(cluster_id):
            return Bunch(
                data=data,
                channel_ids=np.arange(nc),
                channel_positions=staggered_positions(nc),
            )

        return get_waveforms

    v = WaveformView(
        waveforms={
            'waveforms': _waveforms(raw),
            'mean_waveforms': _waveforms(mean),
            'templates': _waveforms(templates),
        },
        sample_rate=10000.0,
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)

    v.on_select(cluster_ids=[0])
    raw_max = v.data_bounds[3]
    assert raw_max > 0
    assert np.abs(mean).max() < 0.9 * raw_max

    # Raw and mean waveforms are in the same units: toggling between them keeps the
    # y axis, so the mean is drawn at the scale of the raw waveforms.
    v.toggle_mean_waveforms(True)
    assert v.waveforms_type == 'mean_waveforms'
    ac(v.data_bounds[3], raw_max, rtol=1e-5)

    v.toggle_mean_waveforms(False)
    assert v.waveforms_type == 'waveforms'
    ac(v.data_bounds[3], raw_max, rtol=1e-5)

    v.next_waveforms_type()
    assert v.waveforms_type == 'mean_waveforms'
    ac(v.data_bounds[3], raw_max, rtol=1e-5)

    # Templates have other units: the y axis follows them, otherwise they are drawn
    # as flat lines.
    v.next_waveforms_type()
    assert v.waveforms_type == 'templates'
    ac(v.data_bounds[3], raw_max / 1000.0, rtol=1e-5)

    v.previous_waveforms_type()
    assert v.waveforms_type == 'mean_waveforms'
    mean_max = v.data_bounds[3]
    ac(mean_max, np.abs(mean).max(), rtol=1e-5)

    # The mean waveforms set the y axis here, and the raw waveforms keep it.
    v.waveforms_type = 'waveforms'
    v.plot()
    ac(v.data_bounds[3], mean_max, rtol=1e-5)

    v.waveforms_type = 'templates'
    v.plot()
    ac(v.data_bounds[3], raw_max / 1000.0, rtol=1e-5)
    _stop_and_close(qtbot, v)


def test_waveform_view_type_shortcuts(qtbot, gui):
    def get_waveforms(cluster_id):
        return Bunch(
            data=artificial_waveforms(2, 10, 2),
            channel_ids=np.arange(2),
            channel_positions=staggered_positions(2),
        )

    v = WaveformView(
        waveforms={
            'waveforms': get_waveforms,
            'mean_waveforms': get_waveforms,
            'templates': get_waveforms,
        },
        sample_rate=10000.0,
    )
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    v.canvas.setFocus()

    qtbot.keyClick(v.canvas, Qt.Key_W)
    assert v.waveforms_type == 'mean_waveforms'

    qtbot.keyClick(v.canvas, Qt.Key_W, modifier=Qt.ShiftModifier)
    assert v.waveforms_type == 'waveforms'

    _stop_and_close(qtbot, v)


def _band_view(qtbot, gui, raw, n_channels):
    mean = raw.mean(axis=0)[np.newaxis, ...]
    bands = waveform_error_bands(raw)

    def get_waveforms(cluster_id):
        return Bunch(
            data=raw,
            channel_ids=np.arange(n_channels),
            channel_positions=staggered_positions(n_channels),
        )

    def get_mean_waveforms(cluster_id):
        return Bunch(
            data=mean,
            error_bands=bands,
            channel_ids=np.arange(n_channels),
            channel_positions=staggered_positions(n_channels),
            alpha=1.0,
        )

    v = WaveformView(
        waveforms={'waveforms': get_waveforms, 'mean_waveforms': get_mean_waveforms},
        sample_rate=10000.0,
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    return v, mean, bands


def _band_edges_drawn(v, n_samples):
    """Return the lower and upper edges of the first drawn band, in data units."""
    y_ndc = v.error_band_visual._acc.pos[: 2 * n_samples + 2, 1]
    M = v.data_bounds[3]
    return y_ndc[1:-1:2] * M, y_ndc[2:-1:2] * M


def test_waveform_error_bands_values():
    rng = np.random.default_rng(1)
    n = 7
    raw = rng.normal(size=(n, 10, 3))
    bands = waveform_error_bands(raw)
    assert set(bands) == set(WAVEFORM_ERROR_BANDS) - {'none'}
    for lower, upper in bands.values():
        assert lower.shape == upper.shape == (1, 10, 3)
        assert np.all(lower <= upper)

    mean = raw.mean(axis=0)
    sd = raw.std(axis=0, ddof=1)
    sem = sd / np.sqrt(n)
    # Two-sided 95% quantile of Student's t distribution with 6 degrees of freedom.
    t = 2.4469118511
    ac(bands['sd'][0][0], mean - sd)
    ac(bands['sd'][1][0], mean + sd)
    ac(bands['sem'][0][0], mean - sem)
    ac(bands['sem'][1][0], mean + sem)
    ac(bands['ci95'][0][0], mean - t * sem)
    ac(bands['ci95'][1][0], mean + t * sem)
    ac(bands['iqr'][0][0], np.percentile(raw, 25, axis=0))
    ac(bands['iqr'][1][0], np.percentile(raw, 75, axis=0))
    ac(bands['p5_p95'][0][0], np.percentile(raw, 5, axis=0))
    ac(bands['p5_p95'][1][0], np.percentile(raw, 95, axis=0))
    ac(bands['range'][0][0], raw.min(axis=0))
    ac(bands['range'][1][0], raw.max(axis=0))


def test_waveform_error_bands_few_waveforms():
    assert waveform_error_bands(np.zeros((0, 10, 3))) == {}
    # The spread of a single waveform around its mean is undefined: no SD, SEM or CI band.
    one = np.arange(30.0).reshape((1, 10, 3))
    bands = waveform_error_bands(one)
    assert set(bands) == {'iqr', 'p5_p95', 'range'}
    for lower, upper in bands.values():
        ac(lower, one)
        ac(upper, one)


def test_waveform_view_mean_waveforms_error_band(qtbot, gui):
    n_channels, n_samples = 3, 10
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(5, n_samples, n_channels))
    v, mean, bands = _band_view(qtbot, gui, raw, n_channels)
    assert v.error_band == 'sd'
    lower, upper = bands['sd']

    visuals = [b.visual for b in v.canvas.visuals]
    # The band is drawn first, behind the axes and the waveforms.
    assert visuals.index(v.error_band_visual) < visuals.index(v.line_visual)
    assert visuals.index(v.error_band_visual) < visuals.index(v.waveform_agg_visual)

    # Individual waveforms have no band.
    v.on_select(cluster_ids=[0, 1])
    assert v.error_band_visual._hidden
    raw_bounds = list(v.data_bounds)

    v.toggle_mean_waveforms(True)
    assert not v.error_band_visual._hidden
    # The mean waveforms keep the y axis of the raw waveforms.
    assert v.data_bounds == raw_bounds
    # When they set the y axis themselves, it fits the bands, not only the mean waveforms.
    v.data_bounds = None
    v.plot()
    ac(v.data_bounds[3], np.abs(np.r_[lower.ravel(), upper.ravel()]).max())

    acc = v.error_band_visual._acc
    n_vertices = 2 * n_samples + 2
    # One band per cluster and channel.
    assert acc.pos.shape == (2 * n_channels * n_vertices, 2)
    # Each band zigzags between the lower and the upper edge of its channel.
    drawn_lower, drawn_upper = _band_edges_drawn(v, n_samples)
    ac(drawn_lower, lower[0, :, 0], atol=1e-6)
    ac(drawn_upper, upper[0, :, 0], atol=1e-6)
    # Its end vertices are repeated: the triangles joining two bands are degenerate.
    ac(acc.pos[0], acc.pos[1])
    ac(acc.pos[n_vertices - 1], acc.pos[n_vertices - 2])
    assert np.all(acc.box_index[:n_vertices] == 0)

    # The band has the cluster color, fainter than the opaque mean line.
    for i, bunch in enumerate(v._displayed_bunchs):
        colors = acc.color[i * n_channels * n_vertices : (i + 1) * n_channels * n_vertices]
        ac(colors[:, :3], np.tile(bunch.base_color[:3], (len(colors), 1)))
        ac(colors[:, 3], v.error_band_alpha)
        assert bunch.base_color[3] == 1.0
    assert v.error_band_alpha < 1.0
    assert 'error band: ±1 SD' in v.status

    # Back to individual waveforms: the band is hidden.
    v.toggle_mean_waveforms(False)
    assert v.error_band_visual._hidden
    assert 'error band' not in v.status

    _stop_and_close(qtbot, v)


def test_waveform_view_mean_waveforms_action_follows_the_type(qtbot, gui):
    """The mean waveforms action and its button are checked when the mean waveforms are shown,
    whatever action has shown them."""
    raw = np.random.default_rng(1).normal(size=(5, 10, 3))
    v, _, _ = _band_view(qtbot, gui, raw, 3)
    action = v.actions.get('toggle_mean_waveforms')
    button = v.dock.button_bar.get_button('toggle_mean_waveforms')
    v.on_select(cluster_ids=[0])
    assert not action.isChecked()

    for change, is_mean in (
        (v.next_waveforms_type, True),
        (v.previous_waveforms_type, False),
        (action.trigger, True),
        (button.click, False),
        (lambda: setattr(v, 'waveforms_type', 'mean_waveforms'), True),
        (button.click, False),
    ):
        change()
        assert (v.waveforms_type == 'mean_waveforms') == is_mean
        assert action.isChecked() == button.isChecked() == is_mean

    _stop_and_close(qtbot, v)


def test_waveform_view_change_error_band(qtbot, gui):
    n_channels, n_samples = 3, 10
    rng = np.random.default_rng(2)
    raw = rng.normal(size=(20, n_samples, n_channels))
    v, mean, bands = _band_view(qtbot, gui, raw, n_channels)
    assert 'error_band' in v.state_attrs
    v.on_select(cluster_ids=[0])
    v.toggle_mean_waveforms(True)
    bounds = list(v.data_bounds)
    calls = []
    v.waveforms['mean_waveforms'] = lambda cluster_id: calls.append(cluster_id)

    for name in WAVEFORM_ERROR_BANDS:
        v.error_band = name
        # Changing the band neither reloads the waveforms nor changes the y axis.
        assert v.data_bounds == bounds
        if name == 'none':
            assert v.error_band_visual._hidden
            assert 'error band: none' in v.status
            continue
        assert not v.error_band_visual._hidden
        lower, upper = _band_edges_drawn(v, n_samples)
        ac(lower, bands[name][0][0, :, 0], atol=1e-6)
        ac(upper, bands[name][1][0, :, 0], atol=1e-6)
        assert f'error band: {WAVEFORM_ERROR_BANDS[name]}' in v.status
    assert calls == []

    # The actions cycle through the band types, in both directions.
    names = list(WAVEFORM_ERROR_BANDS)
    v.error_band = 'sd'
    v.next_error_band()
    assert v.error_band == names[names.index('sd') + 1]
    v.previous_error_band()
    v.previous_error_band()
    assert v.error_band == names[names.index('sd') - 1]
    v.error_band = names[-1]
    v.next_error_band()
    assert v.error_band == names[0]

    # The menu actions select a band type.
    v.actions.get('Show error band: min–max').trigger()
    assert v.error_band == 'range'

    # An unknown type, from a state saved by another phy version, is ignored.
    v.error_band = 'unknown'
    assert v.error_band == 'range'

    _stop_and_close(qtbot, v)


def test_waveform_view_missing_error_band_type(qtbot, gui):
    # With a single waveform, there is no SD band to draw.
    n_channels, n_samples = 2, 8
    raw = np.random.default_rng(3).normal(size=(1, n_samples, n_channels))
    v, mean, bands = _band_view(qtbot, gui, raw, n_channels)
    v.on_select(cluster_ids=[0])
    v.toggle_mean_waveforms(True)
    assert v.error_band == 'sd'
    assert v.error_band_visual._hidden
    v.error_band = 'range'
    assert not v.error_band_visual._hidden

    _stop_and_close(qtbot, v)


# ------------------------------------------------------------------------------
# Test waveform split boxes
# ------------------------------------------------------------------------------


def _box(x0, x1, y0, y1, channel_id=0):
    return WaveformSplitBox(channel_id, x0, x1, y0, y1)


def test_traces_enter_box_follows_the_line_between_samples():
    # Three samples: x = -1, 0, +1 are the sample indices 0, 1, 2.
    traces = np.array([[0.0, 10.0, 0.0]])

    # The rising edge crosses y=5 halfway between samples 0 and 1, where no sample lies.
    assert _traces_enter_box(traces, _box(-0.6, -0.4, 4.0, 6.0))[0]
    # The line stays within [4, 6] on that time span: a box above it is missed...
    assert not _traces_enter_box(traces, _box(-0.6, -0.4, 6.01, 7.0))[0]
    # ...but box edges are inclusive.
    assert _traces_enter_box(traces, _box(-0.6, -0.4, 6.0, 7.0))[0]
    assert _traces_enter_box(traces, _box(-0.1, 0.1, 10.0, 11.0))[0]
    assert not _traces_enter_box(traces, _box(-1.0, 1.0, 10.5, 11.0))[0]

    # Zero-width boxes test one time point, including the last sample.
    assert _traces_enter_box(traces, _box(0.0, 0.0, 9.5, 10.5))[0]
    assert _traces_enter_box(traces, _box(1.0, 1.0, -0.5, 0.5))[0]
    assert not _traces_enter_box(traces, _box(1.0, 1.0, 0.5, 1.0))[0]

    # A box outside the waveform window selects nothing.
    assert not _traces_enter_box(traces, _box(1.5, 2.0, -100.0, 100.0))[0]

    # Missing values never touch a box.
    assert not _traces_enter_box(np.full((1, 3), np.nan), _box(-1, 1, -1e9, 1e9))[0]

    # Integer waveforms are interpolated without overflow.
    int_traces = np.array([[-30000, 30000, 0]], dtype=np.int16)
    assert _traces_enter_box(int_traces, _box(-0.6, -0.4, -1000.0, 1000.0))[0]


def test_waveforms_pass_every_box():
    # 3 spikes, 3 samples, 2 channels with ids 5 and 7.
    data = np.zeros((3, 3, 2))
    data[0, 1, :] = 10  # peaks on both channels
    data[1, 1, 0] = 10  # peaks on channel 5 only
    channel_ids = [5, 7]
    boxes = [_box(-0.1, 0.1, 5, 15, channel_id=5), _box(-0.1, 0.1, 5, 15, channel_id=7)]

    np.testing.assert_array_equal(waveforms_pass_boxes(data, channel_ids, boxes), [1, 0, 0])
    np.testing.assert_array_equal(waveforms_pass_boxes(data, channel_ids, boxes[:1]), [1, 1, 0])
    # No box selects nothing; a box on a channel without data cannot be passed.
    assert not waveforms_pass_boxes(data, channel_ids, []).any()
    assert not waveforms_pass_boxes(data, channel_ids, [_box(-1, 1, -100, 100, 9)]).any()


N_SAMPLES = 21
PEAK = (N_SAMPLES - 1) // 2


def _peak_waveforms(amplitudes, n_channels=3):
    """One spike per amplitude, with a sharp peak at the window center on channel 0."""
    amplitudes = np.asarray(amplitudes, dtype=np.float64)
    data = np.zeros((len(amplitudes), N_SAMPLES, n_channels))
    data[:, PEAK, 0] = amplitudes
    return data


def _box_view(qtbot, gui, split_waveforms=None, split_is_eligible=None, **kwargs):
    n_channels = 3
    spike_ids = np.array([100, 101, 102, 103])
    calls = []

    def get_waveforms(cluster_id):
        calls.append(cluster_id)
        return Bunch(
            data=_peak_waveforms([10, 20, 30, 40], n_channels),
            spike_ids=spike_ids,
            channel_ids=np.arange(n_channels),
            channel_positions=staggered_positions(n_channels),
        )

    def get_mean_waveforms(cluster_id):
        b = get_waveforms(cluster_id)
        b.data = b.data.mean(axis=0)[np.newaxis]
        del b['spike_ids']
        return b

    v = WaveformView(
        waveforms={'waveforms': get_waveforms, 'mean_waveforms': get_mean_waveforms},
        sample_rate=10000.0,
        split_waveforms=split_waveforms,
        split_is_eligible=split_is_eligible,
        **kwargs,
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    v._test_calls = calls
    return v


def _trace_colors(v):
    """Return one color per displayed spike."""
    bunch = v._displayed_bunchs[0]
    n_spikes, n_channels = len(bunch.data), len(bunch.channel_ids)
    return np.broadcast_to(bunch.color, (n_spikes * n_channels, 4))[::n_channels]


def _previewed(v):
    return np.all(_trace_colors(v) == v.split_preview_color, axis=1)


def _hover(v, point, channel_id=0):
    """Move the mouse, without a pressed button, over a data point of a channel subplot."""
    mouse_move(None, v.canvas, _data_to_window(v, point, channel_id))


def _data_to_window(v, point, channel_id=0):
    """Pixel position of a data point in a channel subplot, through pan and zoom."""
    ndc = v._data_to_ndc(point, v._channel_index(channel_id))
    panzoom = v.canvas.panzoom
    position = (ndc + np.asarray(panzoom.pan)) * np.asarray(panzoom._zoom_aspect())
    w, h = v.canvas.get_size()
    return ((position[0] + 1) * w / 2.0, (1 - position[1]) * h / 2.0)


def test_waveform_view_split_box_preview(qtbot, gui):
    v = _box_view(qtbot, gui)
    base = np.asarray(v._displayed_bunchs[0].base_color)

    v.add_split_box(_box(0.0, 0.0, 25, 35))
    np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 0])
    np.testing.assert_array_equal(_trace_colors(v)[0], base)
    assert '1 split box: 1/4 shown pass' in v.status
    assert not v.split_box_visual._hidden
    # Boxes recolor the cached waveforms: the provider is not called again.
    assert v._test_calls == [0]

    # A second box must also be passed: on channel 1, no waveform reaches it.
    index = v.add_split_box(_box(-1, 1, 5, 50, channel_id=1))
    assert not _previewed(v).any()
    v.remove_split_box(index)
    np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 0])

    # The boxes are hidden, but kept, with mean waveforms.
    v.toggle_mean_waveforms(True)
    assert v.split_box_visual._hidden
    assert v.status == 'mean_waveforms'
    assert len(v.on_request_split()) == 0
    v.toggle_mean_waveforms(False)
    assert not v.split_box_visual._hidden
    np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 0])

    v.clear_waveform_split_boxes()
    assert not v.split_boxes
    assert v.split_box_visual._hidden
    assert not _previewed(v).any()
    assert v.status == 'waveforms'

    with np.testing.assert_raises(ValueError):
        v.add_split_box(_box(-0.1, 0.1, 0, 1, channel_id=9))
    v.on_select(cluster_ids=[0, 1])
    with np.testing.assert_raises(ValueError):
        v.add_split_box(_box(-0.1, 0.1, 0, 1))
    _stop_and_close(qtbot, v)


def test_waveform_view_split_box_contrast(qtbot, gui):
    """The boxes stand out from the waveforms under them, including the captured ones."""
    v = _box_view(qtbot, gui)

    def luminance(color):
        rgb = np.asarray(color[:3], dtype=np.float64)
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return rgb @ [0.2126, 0.7152, 0.0722]

    def contrast(color0, color1):
        low, high = sorted((luminance(color0), luminance(color1)))
        return (high + 0.05) / (low + 0.05)

    # The outline or its halo contrasts with whatever is under the box.
    assert contrast(v.split_box_color, v.split_box_halo_color) > 7
    under = [selected_cluster_color(i) for i in range(20)]
    under += [v.split_preview_color, v.split_capture_color, (0, 0, 0, 1), (1, 1, 1, 1)]
    for color in under:
        assert max(contrast(color, c) for c in (v.split_box_color, v.split_box_halo_color)) > 4.5

    # The halo is drawn over the waveforms, and the narrower outline over the halo.
    visuals = [item.visual for item in v.canvas.visuals]
    order = [
        visuals.index(visual)
        for visual in (v.split_capture_visual, v.split_box_halo_visual, v.split_box_visual)
    ]
    assert order == sorted(order)
    assert v.split_box_halo_visual.line_width > v.split_box_visual.line_width

    # One closed line of four corners per box, even for boxes without width or height.
    outlines = (v.split_box_halo_visual, v.split_box_visual)
    assert all(visual._hidden for visual in outlines)
    v.add_split_box(_box(-0.1, 0.1, 25, 35))
    v.add_split_box(_box(0.0, 0.0, 25, 35, channel_id=1))
    v.add_split_box(_box(-0.1, 0.1, 25, 25, channel_id=2))
    for visual in outlines:
        assert not visual._hidden
        assert visual.n_vertices == 3 * 14
    v.clear_waveform_split_boxes()
    assert all(visual._hidden for visual in outlines)
    _stop_and_close(qtbot, v)


def test_waveform_view_split_box_mouse(qtbot, gui):
    v = _box_view(qtbot, gui)

    # Plain left-drag pans and does not draw a box.
    p0, p1 = _data_to_window(v, (-0.5, 15)), _data_to_window(v, (0.5, 25))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left')
    assert not v.split_boxes
    v.canvas.panzoom.reset()

    # Alt+left-drag draws a box in the channel subplot under the cursor.
    p0, p1 = _data_to_window(v, (-0.5, 15)), _data_to_window(v, (0.5, 25))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
    assert len(v.split_boxes) == 1
    box = v.split_boxes[0]
    assert box.channel_id == 0
    ac([box.x0, box.x1], [-0.5, 0.5], atol=0.05)
    ac([box.y0, box.y1], [15, 25], atol=1.0)
    # The box spans the peak time: larger spikes cross it on their rising edge.
    np.testing.assert_array_equal(_previewed(v), [0, 1, 1, 1])

    # Alt+drag from inside the box moves it.
    p0, p1 = _data_to_window(v, (0.0, 20)), _data_to_window(v, (0.0, 30))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
    assert len(v.split_boxes) == 1
    ac([v.split_boxes[0].y0, v.split_boxes[0].y1], [25, 35], atol=1.0)
    ac([v.split_boxes[0].x0, v.split_boxes[0].x1], [-0.5, 0.5], atol=0.05)
    np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 1])

    # Alt+drag on the top edge resizes it.
    box = v.split_boxes[0]
    p0 = _data_to_window(v, (0.0, box.y1))
    p1 = _data_to_window(v, (0.0, 45))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
    assert len(v.split_boxes) == 1
    ac(v.split_boxes[0].y0, box.y0)
    ac(v.split_boxes[0].y1, 45, atol=1.0)
    np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 1])

    # Dragging beyond the subplot clips the box to the waveform window.
    p0, p1 = _data_to_window(v, (0.5, -5)), _data_to_window(v, (3.0, 5))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
    assert len(v.split_boxes) == 2
    ac([v.split_boxes[1].x0, v.split_boxes[1].x1], [0.5, 1.0], atol=0.05)

    # Alt+right-click deletes the box under the cursor.
    mouse_click(qtbot, v.canvas, _data_to_window(v, (0.0, 40)), button='right', modifiers=('Alt',))
    assert len(v.split_boxes) == 1
    ac(v.split_boxes[0].x0, 0.5, atol=0.05)
    _stop_and_close(qtbot, v)


def test_waveform_view_split_box_modifier(qtbot, gui, monkeypatch):
    assert WaveformView.split_box_modifier == 'Alt'
    monkeypatch.setattr(WaveformView, 'split_box_modifier', 'Shift')
    v = _box_view(qtbot, gui)

    # The default modifier does nothing any more.
    p0, p1 = _data_to_window(v, (-0.5, 15)), _data_to_window(v, (0.5, 25))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
    assert not v.split_boxes
    v.canvas.panzoom.reset()

    # The configured modifier draws, moves, resizes and deletes a box.
    p0, p1 = _data_to_window(v, (-0.5, 15)), _data_to_window(v, (0.5, 25))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Shift',))
    assert len(v.split_boxes) == 1
    p0, p1 = _data_to_window(v, (0.0, 20)), _data_to_window(v, (0.0, 30))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Shift',))
    ac([v.split_boxes[0].y0, v.split_boxes[0].y1], [25, 35], atol=1.0)
    p0 = _data_to_window(v, (0.0, v.split_boxes[0].y1))
    p1 = _data_to_window(v, (0.0, 45))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Shift',))
    ac(v.split_boxes[0].y1, 45, atol=1.0)

    pos = _data_to_window(v, (0.0, 40))
    mouse_click(qtbot, v.canvas, pos, button='right', modifiers=('Alt',))
    assert len(v.split_boxes) == 1
    mouse_click(qtbot, v.canvas, pos, button='right', modifiers=('Shift',))
    assert not v.split_boxes
    _stop_and_close(qtbot, v)


def _gesture_rows(gui, v):
    """Rows `(action, shortcut)` of the split box gestures in the GUI's reference of
    shortcuts and commands."""
    return [row[:2] for row in _reference_rows(gui, v.name) if row[0].endswith(' split box')]


def test_waveform_view_split_box_gestures_in_shortcut_reference(qtbot, gui):
    v = _box_view(qtbot, gui, split_waveforms=lambda cluster_id: [])
    assert _gesture_rows(gui, v) == [
        ('Delete split box', 'alt+right click on a box'),
        ('Draw split box', 'alt+left drag'),
        ('Move or resize split box', 'alt+left drag on a box'),
    ]
    _stop_and_close(qtbot, v)


def test_waveform_view_split_box_gestures_follow_modifier(qtbot, gui, monkeypatch):
    monkeypatch.setattr(WaveformView, 'split_box_modifier', 'Shift')
    v = _box_view(qtbot, gui, split_waveforms=lambda cluster_id: [])
    assert [row[1] for row in _gesture_rows(gui, v)] == [
        'shift+right click on a box',
        'shift+left drag',
        'shift+left drag on a box',
    ]
    _stop_and_close(qtbot, v)


def test_waveform_view_split_box_gestures_need_split_waveforms(qtbot, gui):
    # Without `split_waveforms` the view cannot split, so the reference does not list the boxes.
    v = _box_view(qtbot, gui)
    assert _gesture_rows(gui, v) == []
    _stop_and_close(qtbot, v)


def test_waveform_view_split_box_modifier_invalid(qtbot, gui, monkeypatch):
    # Control selects a channel on click, and a typo would silently disable the gestures.
    for value in ('Control', 'alt', None):
        monkeypatch.setattr(WaveformView, 'split_box_modifier', value)
        with np.testing.assert_raises(ValueError):
            _box_view(qtbot, gui)


def test_waveform_view_split_box_mouse_follows_zoom_and_scaling(qtbot, gui):
    v = _box_view(qtbot, gui)
    bounds = v._channel_box_bounds()
    # Without scaling, the bounds are those of the Boxed layout.
    ac(bounds, v.canvas.boxed.box_bounds)

    v.widen()
    v.extend_vertically()
    v.canvas.panzoom.zoom = (1.5, 1.25)
    v.canvas.panzoom.pan = (0.1, -0.05)
    scaled = v._channel_box_bounds()
    ac(scaled[:, 2] - scaled[:, 0], 1.1 * (bounds[:, 2] - bounds[:, 0]))
    point = (0.3, 17.0)
    ac(v._ndc_to_data(v._data_to_ndc(point, 1), 1), point)

    p0, p1 = _data_to_window(v, (-0.2, 25)), _data_to_window(v, (0.2, 35))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
    assert len(v.split_boxes) == 1
    ac([v.split_boxes[0].x0, v.split_boxes[0].x1], [-0.2, 0.2], atol=0.05)
    np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 1])
    _stop_and_close(qtbot, v)


def _overlapping_view(qtbot, gui):
    """A box view with 4 channels in one column, peaks of 10, 20, 30 and 40 on channel 1 and
    flat waveforms elsewhere, and an amplitude scaling so large that the channel subplots
    overlap: the peaks reach above the zero lines of channels 2 and 3."""
    spike_ids = np.array([100, 101, 102, 103])
    data = np.zeros((4, N_SAMPLES, 4))
    data[:, PEAK, 1] = [10, 20, 30, 40]
    channel_positions = np.c_[np.zeros(4), 10.0 * np.arange(4)]

    v = WaveformView(
        waveforms=lambda cluster_id: Bunch(
            data=data,
            spike_ids=spike_ids,
            channel_ids=np.arange(4),
            channel_positions=channel_positions,
        ),
        sample_rate=10000.0,
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    v._set_scaling_value(4.3)
    return v


def _zero_line(v, channel_id, in_channel_id):
    """The height of a channel's zero line in the data coordinates of another channel."""
    bounds = v._channel_box_bounds()[v._channel_index(channel_id)]
    center = 0.5 * (bounds[:2] + bounds[2:])
    return v._ndc_to_data(center, v._channel_index(in_channel_id))[1]


def test_waveform_view_split_box_on_overlapping_channels(qtbot, gui):
    v = _overlapping_view(qtbot, gui)
    try:
        # The tips of the peaks of channel 1 are drawn between the zero lines of channels 2
        # and 3, nearer to that of channel 2 than to their own.
        zero_2, zero_3 = _zero_line(v, 2, 1), _zero_line(v, 3, 1)
        assert 5 < zero_2 < 25
        assert zero_3 > 42
        assert 30 - zero_2 < 30

        # A box drawn around the tips of the peaks applies to channel 1, whose waveforms it
        # encloses.
        p0, p1 = _data_to_window(v, (-0.1, 25), 1), _data_to_window(v, (0.1, 35), 1)
        mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
        assert len(v.split_boxes) == 1
        box = v.split_boxes[0]
        assert box.channel_id == 1
        ac([box.x0, box.x1, box.y0, box.y1], [-0.1, 0.1, 25, 35], atol=1.0)
        np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 1])

        # A box moved within these waveforms stays on their channel.
        p0, p1 = _data_to_window(v, (0.0, 30), 1), _data_to_window(v, (0.0, 37), 1)
        mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
        assert v.split_boxes[0].channel_id == 1
        np.testing.assert_array_equal(_previewed(v), [0, 0, 0, 1])

        # A box moved, after the peaks, onto the zero line of channel 2 applies to channel 2:
        # the waveforms of channel 1 are far below it there.
        y = v.split_boxes[0].y0 + 5
        p0, p1 = _data_to_window(v, (0.0, y), 1), _data_to_window(v, (0.6, zero_2), 1)
        mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
        box = v.split_boxes[0]
        assert box.channel_id == 2
        ac([box.x0, box.x1, box.y0, box.y1], [0.5, 0.7, -5, 5], atol=1.0)
        np.testing.assert_array_equal(_previewed(v), [1, 1, 1, 1])

        # The box is deleted where it is drawn.
        pos = _data_to_window(v, (0.6, 0.0), 2)
        mouse_click(qtbot, v.canvas, pos, button='right', modifiers=('Alt',))
        assert not v.split_boxes
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_highlights_the_waveform_under_the_cursor_on_overlapping_channels(
    qtbot, gui
):
    v = _overlapping_view(qtbot, gui)
    try:
        v.toggle_highlight_waveform_on_hover(True)
        # The tip of the peak of spike 102 is nearer to the zero line of channel 2 than to that
        # of channel 1.
        _hover(v, (0.0, 30), channel_id=1)
        assert v._hovered_spike() == (102, 0)
        # On the zero line of channel 2, the waveform drawn last is under the cursor.
        _hover(v, (-0.5, 0.0), channel_id=2)
        assert v._hovered_spike() == (103, 0)
    finally:
        _stop_and_close(qtbot, v)


def _spilling_view(qtbot, gui):
    """A box view with 4 channels in one column, where the peaks of channel 1 are drawn far
    above their channel subplot.

    The view keeps the y axis of its first selection: cluster 0 has small peaks, up to 10,
    and cluster 1, selected next, peaks of 5, 10, ..., 100 on channel 1, flat elsewhere.

    """
    spike_ids = np.arange(100, 120)
    peaks = {0: np.linspace(1, 10, 20), 1: np.linspace(5, 100, 20)}
    channel_positions = np.c_[np.zeros(4), 10.0 * np.arange(4)]

    def get_waveforms(cluster_id):
        data = np.zeros((20, N_SAMPLES, 4))
        data[:, PEAK, 1] = peaks[cluster_id]
        return Bunch(
            data=data,
            spike_ids=spike_ids,
            channel_ids=np.arange(4),
            channel_positions=channel_positions,
        )

    v = WaveformView(waveforms=get_waveforms, sample_rate=10000.0)
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    v.on_select(cluster_ids=[1])
    return v, peaks[1]


def test_waveform_view_split_box_on_waveforms_drawn_outside_their_channel(qtbot, gui):
    v, peaks = _spilling_view(qtbot, gui)
    try:
        bounds = v._channel_box_bounds()
        # Heights, in the data coordinates of channel 1, of the top of its subplot, and of
        # the bottom and the zero line of the subplot of channel 2 above it.
        top_1 = v._ndc_to_data(bounds[1, 2:], 1)[1]
        bottom_2 = v._ndc_to_data(bounds[2, :2], 1)[1]
        zero_2 = _zero_line(v, 2, 1)
        # The y axis is that of cluster 0.
        ac(top_1, 10)
        assert top_1 < bottom_2 < zero_2 < 60

        def passing(y):
            return peaks >= y

        # A box drawn around the peaks between the subplots of channels 1 and 2 applies to
        # channel 1, although it is in no channel subplot.
        y0, y1 = top_1 + 0.25 * (bottom_2 - top_1), top_1 + 0.75 * (bottom_2 - top_1)
        assert not v._channels_under(v._data_to_ndc((0.0, y0), 1))
        p0, p1 = _data_to_window(v, (-0.1, y0), 1), _data_to_window(v, (0.1, y1), 1)
        mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
        assert len(v.split_boxes) == 1
        box = v.split_boxes[0]
        assert box.channel_id == 1
        ac([box.y0, box.y1], [y0, y1], atol=1.0)
        np.testing.assert_array_equal(_previewed(v), passing(box.y0))

        # A box drawn around the peaks over the subplot of channel 2, above its zero line,
        # applies to channel 1 too: the flat waveforms of channel 2 do not pass through it.
        v.clear_waveform_split_boxes()
        y0, y1 = zero_2 + 5, zero_2 + 15
        assert v._channels_under(v._data_to_ndc((0.0, y0), 1)) == [2]
        p0, p1 = _data_to_window(v, (-0.1, y0), 1), _data_to_window(v, (0.1, y1), 1)
        mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
        assert len(v.split_boxes) == 1
        box = v.split_boxes[0]
        assert box.channel_id == 1
        np.testing.assert_array_equal(_previewed(v), passing(box.y0))

        # A box drawn where no waveform passes goes to the channel whose zero line is nearest.
        v.clear_waveform_split_boxes()
        p0, p1 = _data_to_window(v, (-0.9, -6), 0), _data_to_window(v, (-0.7, -2), 0)
        mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
        assert [b.channel_id for b in v.split_boxes] == [0]
        assert not _previewed(v).any()

        # The waveform under the cursor is found on the peaks drawn over channel 2.
        v.clear_waveform_split_boxes()
        v.toggle_highlight_waveform_on_hover(True)
        _hover(v, (0.0, peaks[-1]), channel_id=1)
        assert v._hovered_spike() == (119, 1)
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_split_box_eligibility(qtbot, gui):
    eligible = [False]
    v = _box_view(qtbot, gui, split_is_eligible=lambda: eligible[0])
    p0, p1 = _data_to_window(v, (-0.5, 15)), _data_to_window(v, (0.5, 25))
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
    assert not v.split_boxes

    eligible[0] = True
    mouse_drag(qtbot, v.canvas, p0, p1, button='left', modifiers=('Alt',))
    assert len(v.split_boxes) == 1

    # A split is refused if the selection becomes ineligible, and the boxes are kept.
    eligible[0] = False
    assert len(v.on_request_split()) == 0
    assert len(v.split_boxes) == 1
    _stop_and_close(qtbot, v)


def test_waveform_view_box_split_tests_every_spike(qtbot, gui):
    # The cluster has 10 spikes, but only 4 are displayed. Spike 109 is not displayed and
    # passes the box: it must be split off too.
    cluster_spikes = np.arange(100, 110)
    amplitudes = np.array([10, 20, 30, 40, 30, 10, 10, 10, 10, 31])
    available = [True]
    requested = []

    def split_waveforms(cluster_id):
        requested.append(cluster_id)
        if not available[0]:
            return None
        # Two batches, as a controller loads a large cluster.
        return (
            Bunch(
                spike_ids=cluster_spikes[i : i + 6],
                data=_peak_waveforms(amplitudes[i : i + 6]),
                channel_ids=np.arange(3),
            )
            for i in (0, 6)
        )

    v = _box_view(qtbot, gui, split_waveforms=split_waveforms)

    # A box that every spike passes is rejected and kept.
    v.add_split_box(_box(-1, 1, -1, 1))
    assert len(v.on_request_split()) == 0
    assert len(v.split_boxes) == 1

    # A box that no spike passes is rejected and kept.
    v.clear_waveform_split_boxes()
    v.add_split_box(_box(-0.1, 0.1, 100, 200))
    assert len(v.on_request_split()) == 0
    assert len(v.split_boxes) == 1

    # Without the waveforms of every spike, the split is refused.
    v.clear_waveform_split_boxes()
    v.add_split_box(_box(0.0, 0.0, 25, 35))
    available[0] = False
    assert len(v.on_request_split()) == 0
    assert len(v.split_boxes) == 1

    available[0] = True
    out = v.on_request_split()
    assert out.dtype == np.int64
    np.testing.assert_array_equal(out, [102, 104, 109])
    assert requested == [0, 0, 0, 0]
    # A successful request clears the boxes.
    assert not v.split_boxes
    assert v.split_box_visual._hidden
    _stop_and_close(qtbot, v)


CLUSTER_SPIKES = np.arange(100, 110)


def _cluster_waveforms():
    """The waveforms of every spike of the cluster shown by `_box_view()`: the peaks of
    `test_waveform_view_box_split_tests_every_spike()` on channel 0, and a peak of 50 on
    channel 2 for even spikes."""
    data = _peak_waveforms([10, 20, 30, 40, 30, 10, 10, 10, 10, 31])
    data[::2, PEAK, 2] = 50
    return data


def _dock_status(v):
    """The full status message of a view, which the dock shortens."""
    return v.dock._status.toolTip()


def test_waveform_view_box_split_asks_only_for_the_box_channels(qtbot, gui):
    data = _cluster_waveforms()
    requested = []

    def split_waveforms(cluster_id, channel_ids=None):
        requested.append(channel_ids)
        channel_ids = np.asarray(channel_ids)
        return [
            Bunch(spike_ids=CLUSTER_SPIKES, data=data[..., channel_ids], channel_ids=channel_ids)
        ]

    def split_waveforms_on_displayed_channels(cluster_id):
        # A function written before `channel_ids` existed returns every displayed channel.
        return [Bunch(spike_ids=CLUSTER_SPIKES, data=data, channel_ids=np.arange(3))]

    def split_waveforms_without_channel_1(cluster_id, channel_ids=None):
        requested.append(channel_ids)
        return [Bunch(spike_ids=CLUSTER_SPIKES, data=data[..., [0]], channel_ids=np.array([0]))]

    boxes = [
        _box(0.0, 0.0, 25, 35),
        _box(-0.1, 0.1, 40, 60, channel_id=2),
        _box(-0.2, 0.2, 25, 50),
    ]
    v = _box_view(qtbot, gui, split_waveforms=split_waveforms)
    # The view stays connected to `request_split` until it is closed.
    try:
        for box in boxes:
            v.add_split_box(box)
        np.testing.assert_array_equal(v.on_request_split(), [102, 104])
        assert requested == [[0, 2]]
        assert not v.split_boxes

        v._split_waveforms = split_waveforms_on_displayed_channels
        for box in boxes:
            v.add_split_box(box)
        np.testing.assert_array_equal(v.on_request_split(), [102, 104])

        # A box on a channel left out of the batches, no longer displayed, is rejected.
        v._split_waveforms = split_waveforms_without_channel_1
        v.add_split_box(boxes[0])
        v.add_split_box(_box(-1, 1, -100, 100, channel_id=1))
        assert not len(v.on_request_split())
        assert requested[-1] == [0, 1]
        assert len(v.split_boxes) == 2
        assert 'no longer displayed' in _dock_status(v)
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_box_split_progress_dialog(qtbot, gui):
    data = _cluster_waveforms()
    ending = [None]
    seen = []

    def split_waveforms(cluster_id, channel_ids=None):
        # Five batches; something happens while the third one loads.
        for i in range(0, 10, 2):
            batch = Bunch(
                spike_ids=CLUSTER_SPIKES[i : i + 2],
                data=data[i : i + 2],
                channel_ids=np.arange(3),
                n_spikes_total=10,
            )
            if i == 4:
                dialog = gui.findChild(QProgressDialog)
                seen.append(dialog)
                assert dialog.isVisible()
                assert dialog.windowModality() == Qt.WindowModal
                assert (dialog.value(), dialog.maximum()) == (4, 10)
                assert dialog.labelText() == 'Testing the waveforms of cluster 0: 4 of 10 spikes'
                assert QApplication.overrideCursor().shape() == Qt.ArrowCursor
                if ending[0] == 'cancel':
                    qtbot.mouseClick(dialog.findChild(QPushButton), Qt.LeftButton)
                elif ending[0] == 'error':
                    raise RuntimeError('The raw data cannot be read.')
                elif ending[0] == 'reject':
                    batch.data = None
                elif ending[0] == 'change':
                    # Like a clustering change processed while the dialog is shown.
                    v.on_cluster(Bunch())
            yield batch

    v = _box_view(qtbot, gui, split_waveforms=split_waveforms)
    # Show the progress from the first batch.
    v.split_progress_delay = 0
    box = _box(0.0, 0.0, 25, 35)

    def split(how):
        ending[0] = how
        if not v.split_boxes:
            v.add_split_box(box)
        try:
            return v.on_request_split()
        finally:
            # The dialog is closed and deleted however the load ends.
            assert not seen[-1].isVisible()
            assert QApplication.overrideCursor() is None
            qtbot.waitUntil(lambda: not gui.findChildren(QProgressDialog))

    try:
        # The user cancels: nothing is split, and the boxes stay in place.
        assert not len(split('cancel'))
        assert v.split_boxes == (box,)
        assert _dock_status(v) == 'Waveform box split cancelled: cluster 0 is unchanged.'

        assert not len(split('reject'))
        assert v.split_boxes == (box,)
        assert 'could not be loaded' in _dock_status(v)

        with raises(RuntimeError):
            split('error')
        assert v.split_boxes == (box,)

        assert not len(split('change'))
        assert 'changed while the waveforms were loading' in _dock_status(v)

        np.testing.assert_array_equal(split(None), [102, 104, 109])
        assert not v.split_boxes
        assert len(seen) == 5
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_box_split_small_loads_show_no_dialog(qtbot, gui):
    data = _cluster_waveforms()

    def split_waveforms(cluster_id, channel_ids=None):
        return [Bunch(spike_ids=CLUSTER_SPIKES, data=data, channel_ids=np.arange(3))]

    # A load shorter than `split_progress_delay` shows no dialog.
    v = _box_view(qtbot, gui, split_waveforms=split_waveforms)
    try:
        v.add_split_box(_box(0.0, 0.0, 25, 35))
        with patch('phy.cluster.views.waveform.QProgressDialog') as dialog:
            np.testing.assert_array_equal(v.on_request_split(), [102, 104, 109])
        assert not dialog.called
    finally:
        _stop_and_close(qtbot, v)

    # Without a GUI, there is no dialog, however long the load.
    v = WaveformView(
        waveforms=lambda cluster_id: Bunch(
            data=_peak_waveforms([10, 20, 30, 40]),
            spike_ids=CLUSTER_SPIKES[:4],
            channel_ids=np.arange(3),
            channel_positions=staggered_positions(3),
        ),
        sample_rate=10000.0,
        split_waveforms=split_waveforms,
    )
    try:
        v.split_progress_delay = 0
        with qtbot.waitExposed(v.canvas):
            v.show()
        v.on_select(cluster_ids=[0])
        v.add_split_box(_box(0.0, 0.0, 25, 35))
        with patch('phy.cluster.views.waveform.QProgressDialog') as dialog:
            np.testing.assert_array_equal(v.on_request_split(), [102, 104, 109])
        assert not dialog.called
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_split_boxes_belong_to_one_cluster(qtbot, gui):
    v = _box_view(qtbot, gui, split_waveforms=lambda cluster_id: [])
    v.add_split_box(_box(0.0, 0.0, 25, 35))

    # Plotting the same cluster again keeps the boxes.
    v.on_select(cluster_ids=[0])
    assert len(v.split_boxes) == 1
    np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 0])

    # A hidden view updates `cluster_ids` without plotting: the boxes must not be applied
    # to the waveforms of another cluster.
    v.cluster_ids = [1]
    assert len(v.on_request_split()) == 0
    assert not v.split_boxes

    v.on_select(cluster_ids=[0])
    v.add_split_box(_box(0.0, 0.0, 25, 35))
    v.on_select(cluster_ids=[2])
    assert not v.split_boxes

    v.on_select(cluster_ids=[0])
    v.add_split_box(_box(0.0, 0.0, 25, 35))
    v.on_cluster(Bunch())
    assert not v.split_boxes
    _stop_and_close(qtbot, v)


def test_waveform_view_split_boxes_are_exclusive_with_other_split_selections(qtbot, gui):
    v = _box_view(qtbot, gui)
    activated = []

    @connect(event='split_selection_activated')
    def on_split_selection_activated(sender):
        activated.append(sender)

    try:
        # Drawing the first box clears the lassos and thresholds of the other views.
        v.add_split_box(_box(0.0, 0.0, 25, 35))
        v.add_split_box(_box(-0.1, 0.1, 0, 50))
        assert activated == [v]

        # Starting a split selection in another view of the same GUI clears the boxes.
        emit('split_selection_activated', Bunch(gui=gui))
        assert not v.split_boxes
        assert not _previewed(v).any()
    finally:
        unconnect(on_split_selection_activated)
    _stop_and_close(qtbot, v)


def test_waveform_view_split_boxes_take_precedence_over_highlights(qtbot, gui):
    v = _box_view(qtbot, gui)
    v.set_highlighted_spike_ids([100], color=(0.0, 1.0, 0.0, 1.0))
    np.testing.assert_array_equal(_trace_colors(v)[0], (0.0, 1.0, 0.0, 1.0))

    v.add_split_box(_box(0.0, 0.0, 25, 35))
    np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 0])
    # Clearing highlights from another view keeps the box preview.
    v.set_highlighted_spike_ids()
    np.testing.assert_array_equal(_previewed(v), [0, 0, 1, 0])
    _stop_and_close(qtbot, v)


def _capture_view(qtbot, gui, available=None, key=None):
    """A box view that counts the spikes captured by the boxes as soon as they change, with
    the waveforms of `_cluster_waveforms()` in two batches. It records the channels asked
    for to test the spikes in `v._test_split_requests`, and the spikes whose waveforms are
    loaded to draw them in `v._test_loads`."""
    data = _cluster_waveforms()
    requested, loaded = [], []

    def split_waveforms(cluster_id, channel_ids=None):
        requested.append(channel_ids)
        if available is not None and not available[0]:
            return None
        channel_ids = np.asarray(channel_ids)
        return (
            Bunch(
                spike_ids=CLUSTER_SPIKES[i : i + 6],
                data=data[i : i + 6][..., channel_ids],
                channel_ids=channel_ids,
                n_spikes_total=10,
            )
            for i in (0, 6)
        )

    def spike_waveforms(spike_ids, channel_ids):
        loaded.append([int(s) for s in spike_ids])
        return data[np.asarray(spike_ids) - 100][..., np.asarray(channel_ids)]

    v = _box_view(
        qtbot,
        gui,
        split_waveforms=split_waveforms,
        spike_waveforms=spike_waveforms,
        split_cache_key=(lambda: key[0]) if key is not None else None,
    )
    v.split_preview_delay = 0
    v.split_preview_batch_size = 2
    v._test_split_requests = requested
    v._test_loads = loaded
    return v


def _counted(qtbot, v):
    """Wait for the capture count to finish, and return it."""
    qtbot.waitUntil(lambda: v._capture is not None and v._capture.state in ('done', 'failed'))
    return v._capture


def test_waveform_view_box_split_counts_the_captured_spikes(qtbot, gui):
    v = _capture_view(qtbot, gui)
    try:
        v.add_split_box(_box(0.0, 0.0, 25, 35))
        # The count starts once the boxes stop changing.
        assert v._capture.state == 'pending'
        assert v.split_capture_visual._hidden
        c = _counted(qtbot, v)
        # Every spike of the cluster is tested, not only the 4 displayed.
        np.testing.assert_array_equal(c.spike_ids, [102, 104, 109])
        assert c.n_spikes == 10
        assert v._capture_text() == '3 of 10 spikes captured (30.0%)'
        assert '1 split box: 1/4 shown pass; 3 of 10 spikes captured (30.0%)' in v.status
        assert not v.split_capture_text_visual._hidden
        # Testing the spikes needs the box channel only. The captured waveforms are drawn on
        # every displayed channel, loaded in batches.
        assert v._test_split_requests == [[0]]
        assert v._test_loads == [[102, 104], [109]]
        np.testing.assert_array_equal(c.shown_ids, [102, 104, 109])
        assert c.data.shape == (3, N_SAMPLES, 3)
        assert not v.split_capture_visual._hidden

        # A second box on the same channel is counted from the waveforms already tested.
        v.add_split_box(_box(-0.1, 0.1, 30.5, 50))
        assert v.split_capture_visual._hidden
        c = _counted(qtbot, v)
        np.testing.assert_array_equal(c.spike_ids, [109])
        assert v._capture_text() == '1 of 10 spikes captured (10.0%)'
        assert v._test_split_requests == [[0]]

        # A box on another channel needs the waveforms of that channel.
        v.remove_split_box(1)
        v.add_split_box(_box(-0.1, 0.1, 40, 60, channel_id=2))
        c = _counted(qtbot, v)
        np.testing.assert_array_equal(c.spike_ids, [102, 104])
        assert v._test_split_requests == [[0], [0, 2]]

        # The captured waveforms are hidden with the boxes, and the count is not repeated
        # when they are shown again.
        v.toggle_mean_waveforms(True)
        assert v._capture is None
        assert v.split_capture_visual._hidden
        assert v.split_capture_text_visual._hidden
        v.toggle_mean_waveforms(False)
        c = _counted(qtbot, v)
        np.testing.assert_array_equal(c.spike_ids, [102, 104])
        assert v._test_split_requests == [[0], [0, 2]]

        # The split takes the spikes of the count, without testing them again.
        n_loads = len(v._test_loads)
        np.testing.assert_array_equal(v.on_request_split(), [102, 104])
        assert v._test_split_requests == [[0], [0, 2]]
        assert len(v._test_loads) == n_loads
        assert not v.split_boxes
        assert v._capture is None
        assert v.split_capture_visual._hidden
        assert v.split_capture_text_visual._hidden

        # The tested waveforms are those of the cluster before the split: they are dropped.
        v.add_split_box(_box(0.0, 0.0, 25, 35))
        _counted(qtbot, v)
        assert v._test_split_requests == [[0], [0, 2], [0]]
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_box_split_count_limits(qtbot, gui):
    v = _capture_view(qtbot, gui)
    try:
        # At most `split_preview_max_spikes` captured waveforms are drawn, evenly spaced, but
        # every spike is counted.
        v.split_preview_max_spikes = 2
        # The tested waveforms are not kept beyond `split_preview_cache_bytes`.
        v.split_preview_cache_bytes = 0
        v.add_split_box(_box(0.0, 0.0, 25, 35))
        c = _counted(qtbot, v)
        assert c.state == 'done'
        np.testing.assert_array_equal(c.spike_ids, [102, 104, 109])
        np.testing.assert_array_equal(c.shown_ids, [102, 109])
        assert v._capture_text() == '3 of 10 spikes captured (30.0%), 2 drawn'
        assert v._capture_cache is None

        # So another box on the same channel is tested from newly loaded waveforms.
        v.add_split_box(_box(-0.1, 0.1, 30.5, 50))
        c = _counted(qtbot, v)
        np.testing.assert_array_equal(c.spike_ids, [109])
        assert v._test_split_requests == [[0], [0]]
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_box_split_count_follows_the_waveforms(qtbot, gui):
    available, key = [True], ['raw']
    v = _capture_view(qtbot, gui, available=available, key=key)
    try:
        v.add_split_box(_box(0.0, 0.0, 25, 35))
        _counted(qtbot, v)
        assert v._capture_text() == '3 of 10 spikes captured (30.0%)'

        # The waveforms change, for example with another raw data filter: the count no longer
        # stands, and the waveforms tested before are not used again.
        key[0] = 'filtered'
        assert v._capture_text() == ''
        assert v._counted_capture(0, tuple(v.split_boxes)) is None
        v.on_select(cluster_ids=[0])
        assert len(v.split_boxes) == 1
        _counted(qtbot, v)
        assert v._capture_text() == '3 of 10 spikes captured (30.0%)'
        assert v._test_split_requests == [[0], [0]]

        # Without raw data, nothing is counted, and the split is refused.
        available[0] = False
        key[0] = 'other'
        v.on_select(cluster_ids=[0])
        c = _counted(qtbot, v)
        assert c.state == 'failed'
        assert v._capture_text() == 'Cannot count the captured spikes: no raw data.'
        assert v.split_capture_visual._hidden
        assert not len(v.on_request_split())
        assert 'raw data is not available' in _dock_status(v)
        assert len(v.split_boxes) == 1
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_highlights_the_waveform_under_the_cursor(qtbot, gui):
    v = _box_view(qtbot, gui)
    try:
        # The option is off by default.
        assert not v.highlight_waveform_on_hover
        assert 'highlight_waveform_on_hover' in v.state_attrs
        _hover(v, (0.0, 30))
        assert v._hovered_trace is None
        assert v.hover_visual._hidden

        v.toggle_highlight_waveform_on_hover(True)
        _hover(v, (0.0, 30))
        assert v._hovered_spike() == (102, 0)
        assert not v.hover_visual._hidden
        assert v.status == 'waveforms · spike 102 (cluster 0)'
        # The nearest waveform at the cursor's time.
        _hover(v, (0.0, 20.5))
        assert v._hovered_spike() == (101, 0)

        # Away from every waveform: on channel 1, every waveform is flat at 0.
        _hover(v, (0.0, 15), channel_id=1)
        assert v._hovered_trace is None
        assert v.hover_visual._hidden
        assert v.status == 'waveforms'

        # Leaving the canvas clears the highlight.
        _hover(v, (0.0, 39.5))
        assert v._hovered_spike() == (103, 0)
        QApplication.sendEvent(v.canvas, QEvent(QEvent.Leave))
        assert v._hovered_trace is None
        assert v.hover_visual._hidden

        # As does any change of the displayed waveforms.
        _hover(v, (0.0, 39.5))
        assert v._hovered_spike() == (103, 0)
        v.on_select(cluster_ids=[0])
        assert v._hovered_trace is None

        # Mean waveforms are not individual waveforms.
        v.toggle_mean_waveforms(True)
        _hover(v, (0.0, 25))
        assert v._hovered_trace is None
        v.toggle_mean_waveforms(False)

        _hover(v, (0.0, 39.5))
        assert v._hovered_spike() == (103, 0)
        v.toggle_highlight_waveform_on_hover(False)
        assert v._hovered_trace is None
        assert v.hover_visual._hidden
        _hover(v, (0.0, 39.5))
        assert v._hovered_trace is None
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_highlights_a_captured_waveform_under_the_cursor(qtbot, gui):
    v = _capture_view(qtbot, gui)
    try:
        v.toggle_highlight_waveform_on_hover(True)
        v.add_split_box(_box(0.0, 0.0, 25, 35))
        _counted(qtbot, v)
        # Spike 109 (peak 31) is captured but not displayed: its drawn waveform is nearer the
        # cursor than that of spike 102 (peak 30).
        _hover(v, (0.0, 31))
        assert v._hovered_spike() == (109, 0)
        assert v.status.endswith(' · spike 109 (cluster 0)')

        # Another count replaces the captured waveforms.
        v.add_split_box(_box(-0.1, 0.1, 30.5, 50))
        assert v._hovered_trace is None
        assert v.hover_visual._hidden
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_highlights_a_spike_hovered_in_another_view(qtbot, gui):
    loaded = []

    def spike_waveforms(spike_ids, channel_ids):
        loaded.append((list(spike_ids), list(channel_ids)))
        if spike_ids[0] == 999:
            # For example, without raw data.
            return None
        return _peak_waveforms([25] * len(spike_ids), len(channel_ids))

    v = _box_view(qtbot, gui, spike_waveforms=spike_waveforms)
    try:
        # A displayed waveform is drawn without loading anything.
        v.set_hovered_spike(102, cluster_id=0)
        assert not loaded
        assert not v.hover_visual._hidden
        np.testing.assert_array_equal(v._linked_hover.wave, v._displayed_bunchs[0].data[2])
        assert v.status == 'waveforms · spike 102 (cluster 0)'

        # Another spike, such as a background spike of the Feature View, is loaded on every
        # displayed channel.
        v.set_hovered_spike(500, cluster_id=3)
        assert loaded == [([500], [0, 1, 2])]
        assert v._linked_hover.wave[PEAK, 0] == 25
        assert v.status == 'waveforms · spike 500 (cluster 3)'
        v.set_hovered_spike(501)
        assert v.status == 'waveforms · spike 501'
        # Without its waveform, nothing is drawn.
        v.set_hovered_spike(999, cluster_id=3)
        assert v._linked_hover is None
        assert v.hover_visual._hidden
        assert v.status == 'waveforms'

        v.set_hovered_spike(102, cluster_id=0)
        v.set_hovered_spike(None)
        assert v.hover_visual._hidden
        assert v.status == 'waveforms'

        # The waveform under the mouse cursor in this view takes precedence.
        v.toggle_highlight_waveform_on_hover(True)
        v.set_hovered_spike(101, cluster_id=0)
        _hover(v, (0.0, 30))
        assert v._hovered_spike() == (102, 0)
        QApplication.sendEvent(v.canvas, QEvent(QEvent.Leave))
        assert v._hovered_spike() == (101, 0)
        assert not v.hover_visual._hidden

        # Over the mean waveforms, which are in the same units, the waveform is loaded.
        n = len(loaded)
        v.toggle_mean_waveforms(True)
        # Other waveforms are displayed: the hovered spike is forgotten.
        assert v._linked_hover is None
        assert v.hover_visual._hidden
        v.set_hovered_spike(102, cluster_id=0)
        assert loaded[n:] == [([102], [0, 1, 2])]
        assert not v.hover_visual._hidden
        assert v.status == 'mean_waveforms · spike 102 (cluster 0)'

        # Not over templates, which are in other units.
        v.waveforms['templates'] = v.waveforms['mean_waveforms']
        v.waveforms_types.add('templates', v.waveforms['templates'])
        v.waveforms_type = 'templates'
        v.plot()
        n = len(loaded)
        v.set_hovered_spike(500, cluster_id=3)
        assert len(loaded) == n
        assert v.hover_visual._hidden

        # Nor while the view is hidden.
        v.waveforms_type = 'waveforms'
        v.plot()
        v._dock_visible = False
        v.set_hovered_spike(500, cluster_id=3)
        assert len(loaded) == n
        assert v.hover_visual._hidden
    finally:
        _stop_and_close(qtbot, v)
