"""Test the cluster and shank labels above the waveforms of the waveform view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from numpy.testing import assert_allclose as ac
from phylib.io.mock import artificial_waveforms
from phylib.utils import Bunch

from ..waveform import WaveformView, _channel_columns, _shank_labels, _stack_label
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# Two shanks, each with two staggered columns of three channels.
_POSITIONS = np.array(
    [(x0 + 100 * (i % 2), 10 * i) for x0 in (0, 200) for i in range(6)], dtype=np.float64
)
_SHANKS = np.repeat([1, 2], 6)


def _view(qtbot, gui, channels=None, positions=_POSITIONS, **kwargs):
    """A waveform view where cluster `c` is on the channels `channels(c)`, all by default."""

    def get_waveforms(cluster_id):
        channel_ids = np.asarray(channels(cluster_id) if channels else np.arange(12))
        return Bunch(
            data=artificial_waveforms(5, 20, len(channel_ids)),
            channel_ids=channel_ids,
            channel_positions=positions[channel_ids],
        )

    kwargs.setdefault('channel_shanks', _SHANKS)
    v = WaveformView(waveforms=get_waveforms, sample_rate=10000.0, **kwargs)
    v.canvas.resize(800, 600)
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    return v


def _on_shank(cluster_id):
    """Even clusters are on the first shank and odd clusters on the second one."""
    return np.arange(6) + 6 * (cluster_id % 2)


def _texts(v):
    return [label.text for label in v._header_labels]


def _rects(v):
    return np.array([label.rect for label in v._header_labels])


def _assert_no_overlap(rects):
    for i, (x0, y0, x1, y1) in enumerate(rects):
        for a0, b0, a1, b1 in rects[i + 1 :]:
            assert x1 <= a0 + 1e-3 or a1 <= x0 + 1e-3 or y1 <= b0 + 1e-3 or b1 <= y0 + 1e-3


# ------------------------------------------------------------------------------
# Test labels
# ------------------------------------------------------------------------------


def test_shank_labels():
    assert _shank_labels() is None
    assert _shank_labels([0, 0, 0]) is None
    assert _shank_labels([0, 0], [0, 0]) is None
    assert _shank_labels([1.0, 5.0], [0, 0]) == ['Shank 1', 'Shank 5']
    assert _shank_labels(None, [0, 1]) == ['Probe 0', 'Probe 1']
    assert _shank_labels([0, 0], [0, 1]) == ['Probe 0', 'Probe 1']
    assert _shank_labels([0, 1, 0], [0, 0, 1]) == [
        'Probe 0, shank 0',
        'Probe 0, shank 1',
        'Probe 1, shank 0',
    ]


def test_channel_columns():
    assert _channel_columns([5, 0, 5.1, 9], tolerance=1).tolist() == [1, 0, 1, 2]
    assert _channel_columns([3], tolerance=1).tolist() == [0]


def test_stack_label():
    placed = [(0, 0, 10, 5), (0, 5, 10, 10), (0, 15, 10, 20)]
    assert _stack_label((0, 0, 10, 5), [], 1) == 0
    # The first free row, between two labels.
    assert _stack_label((5, 0, 15, 5), placed, 1) == 10
    # Too high for that row.
    assert _stack_label((5, 0, 15, 6), placed, 1) == 20
    # Next to the labels, or too close to them.
    assert _stack_label((12, 0, 20, 5), placed, 1) == 0
    assert _stack_label((10.5, 0, 20, 5), placed, 1) == 10


def test_waveform_view_cluster_and_shank_labels(qtbot, gui):
    v = _view(qtbot, gui, channels=_on_shank)
    v.on_select(cluster_ids=[10, 21, 32])

    # Every cluster is labeled above both columns of its shank, in its color.
    assert sorted(_texts(v)) == ['10', '10', '21', '21', '32', '32', 'Shank 1', 'Shank 2']
    bounds = v._channel_box_bounds()
    height = v.canvas.get_size()[1]
    for label in v._header_labels:
        i = label.box_index
        assert label.rect[1] >= (bounds[i, 3] + 1) * height / 2 - 1e-3
        if label.text.startswith('Shank'):
            shank = int(label.text[-1])
            assert _SHANKS[v.channel_ids[i]] == shank
            clusters = [b for b in v._header_labels if (b.box_index < 6) == (shank == 1)]
            assert label.rect[1] >= max(b.rect[3] for b in clusters if b is not label) - 1e-3
        else:
            index = [10, 21, 32].index(int(label.text))
            ac(label.color[:3], v._displayed_bunchs[index].base_color[:3])
            # The two channels at the top of the columns of the shank.
            assert v.channel_ids[i] % 6 in (4, 5)

    # The labels fit in the view, whatever its size.
    for size in ((800, 600), (500, 300)):
        v.canvas.resize(*size)
        qtbot.waitUntil(lambda size=size: v.canvas.get_size() == size)
        rects = _rects(v)
        _assert_no_overlap(rects)
        assert rects.min() >= -1e-3
        assert np.all(rects[:, 2:] <= np.array(size) + 1e-3)

    _stop_and_close(qtbot, v)


def test_waveform_view_resize_keeps_the_scaled_waveforms_in_place(qtbot, gui):
    # The size of a dock can change by a few pixels at any time, such as during a mouse drag.
    v = _view(qtbot, gui)
    v.on_select(cluster_ids=[0, 1])
    v.extend_vertically()
    v.extend_horizontally()
    v.canvas.panzoom.zoom = (1.5, 1.25)
    before = v._channel_box_bounds()
    width, height = v.canvas.get_size()
    v._on_canvas_resize(v.canvas, width, height)
    ac(v._channel_box_bounds(), before)
    _stop_and_close(qtbot, v)


def test_waveform_view_single_shank_has_no_shank_label(qtbot, gui):
    v = _view(qtbot, gui, channel_shanks=np.zeros(12, dtype=np.int64))
    v.on_select(cluster_ids=[3])
    assert set(_texts(v)) == {'3'}
    _stop_and_close(qtbot, v)


def test_waveform_view_labels_stack_and_spread_out(qtbot, gui):
    v = _view(qtbot, gui)
    v.on_select(cluster_ids=list(range(1000, 1012)))

    def n_rows():
        _assert_no_overlap(_rects(v))
        return len({round(y) for y in _rects(v)[:, 1]})

    n = n_rows()
    v.canvas.panzoom.zoom = (8, 1)
    assert n_rows() < n
    v.canvas.panzoom.zoom = (1, 1)
    assert n_rows() == n
    # Narrower waveforms are closer to each other.
    for _ in range(5):
        v.narrow()
    assert n_rows() > n

    # The labels stay at the same height when the waveforms are scaled up.
    before = _rects(v)
    v.increase()
    ac(_rects(v), before, atol=1e-3)

    # The labels remain side by side when the waveforms overlap.
    v.toggle_waveform_overlap(True)
    ac(_rects(v)[:, 0], before[:, 0], atol=1e-3)
    _stop_and_close(qtbot, v)


def test_waveform_view_one_label_above_overlapping_columns(qtbot, gui):
    # The subplots of slightly staggered channels overlap horizontally: they make one column.
    positions = _POSITIONS - [80, 0] * (_POSITIONS[:, :1] % 200 > 0)
    v = _view(qtbot, gui, channels=_on_shank, positions=positions)
    v.on_select(cluster_ids=[4, 5])
    assert sorted(_texts(v)) == ['4', '5', 'Shank 1', 'Shank 2']
    # The highest channel of each shank.
    assert {v.channel_ids[label.box_index] for label in v._header_labels} == {5, 11}
    _stop_and_close(qtbot, v)


def test_waveform_view_toggle_cluster_and_shank_labels(qtbot, gui):
    v = _view(qtbot, gui)
    v.on_select(cluster_ids=[0, 1])
    top = v._channel_box_bounds()[:, 3].max()
    assert not v.header_text_visual._hidden

    v.toggle_show_labels(False)
    assert v.header_text_visual._hidden
    assert _texts(v) == []
    # The waveforms take the room of the labels.
    assert v._channel_box_bounds()[:, 3].max() > top

    v.toggle_show_labels(True)
    assert not v.header_text_visual._hidden
    ac(v._channel_box_bounds()[:, 3].max(), top)
    _stop_and_close(qtbot, v)


def test_waveform_view_labels_of_dimmed_clusters(qtbot, gui):
    v = _view(qtbot, gui)
    v.on_select(cluster_ids=[0, 1])
    v._highlighted_cluster_ids = frozenset([1])
    v._update_cluster_highlight()
    colors = {label.text: label.color[:3] for label in v._header_labels}
    ac(colors['0'], v.dimmed_color[:3])
    ac(colors['1'], v._displayed_bunchs[1].base_color[:3])
    _stop_and_close(qtbot, v)


def test_waveform_view_shows_32_clusters(qtbot, gui):
    v = _view(qtbot, gui, channels=_on_shank)
    v.on_select_threaded(None, list(range(40)))
    qtbot.waitUntil(lambda: len(v._displayed_bunchs) == 32)
    assert v.cluster_ids == list(range(32))
    assert {t for t in _texts(v) if t.isdigit()} == {str(c) for c in range(32)}
    _stop_and_close(qtbot, v)
