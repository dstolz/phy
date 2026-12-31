"""Test that the text of the views leaves room for the data, whatever the size of the view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch
from pytest import approx, mark, skip

from phy.gui.qt import Qt, QWindow
from phy.plot.visuals import TextVisual

from .._text import (
    MAX_TEXT_FRACTION,
    MIN_DATA_FRACTION,
    SUBPLOT_FONT_SIZE,
    StackedText,
    char_size,
    cut_line,
)
from ..cluscatter import ClusterScatterView
from ..histogram import FiringRateView, HistogramView, ISIView
from ..missed_spikes import MissedSpikesView
from ..separability import SeparabilityView
from . import _resize, _stop_and_close

# ------------------------------------------------------------------------------
# Views
# ------------------------------------------------------------------------------

CLUSTER_IDS = [267, 270, 275, 279, 281]
N_SPIKES = 1000
N_CHANNELS = 6


def _amplitudes(cluster_id):
    x = np.random.default_rng(cluster_id).normal(20.0, 4.0, N_SPIKES)
    return Bunch(spike_ids=np.arange(N_SPIKES), amplitudes=x, n_spikes=10 * N_SPIKES)


def _features(cluster_ids, n_spikes):
    """Features of some clusters. Clusters 275 and 281 share no channel with the first one."""
    clusters = []
    for i, cluster_id in enumerate(cluster_ids):
        data = np.random.default_rng(cluster_id).normal(2.0 * i, 1, (N_SPIKES, N_CHANNELS, 3))
        if cluster_id in (275, 281):
            data[:, :3] = np.nan
        else:
            data[:, 3:] = np.nan
        clusters.append(
            Bunch(
                cluster_id=cluster_id,
                spike_ids=np.arange(N_SPIKES),
                data=data,
                n_spikes=10 * N_SPIKES,
            )
        )
    labels = [f'ch{i}' for i in range(N_CHANNELS)]
    return Bunch(channel_ids=np.arange(N_CHANNELS), channel_labels=labels, clusters=clusters)


def _missed_spikes_view():
    return MissedSpikesView(amplitudes={'template': _amplitudes}, amplitudes_type='template')


def _separability_view():
    return SeparabilityView(features=_features)


def _isi_view():
    x = np.random.default_rng(0).uniform(0, 0.05, N_SPIKES)
    return ISIView(cluster_stat=lambda cluster_id: Bunch(data=x, x_min=0.0, x_max=0.05))


def _firing_rate_view():
    x = np.random.default_rng(0).uniform(0, 3000.0, N_SPIKES)
    return FiringRateView(cluster_stat=lambda cluster_id: Bunch(data=x, x_min=0.0, x_max=3000.0))


# The views with histograms above the ticks of the x axis.
HISTOGRAM_VIEWS = [_missed_spikes_view, _separability_view, _isi_view, _firing_rate_view]


def _data_boxes(v):
    """Subplots with data."""
    if isinstance(v, SeparabilityView):
        return [i for i, panel in enumerate(v._panels) if panel.histograms]
    return list(range(len(v._bunchs)))


def _y_ticks_width(v):
    """Width in pixels of the ticks of the y axis, 0 if it is hidden."""
    if v.canvas.stacked.n_boxes > 1 and not isinstance(v, HistogramView):
        return 0
    axes = v.canvas.axes
    ticks = zip(axes.locator.yticks_view, axes.locator.ytext)
    return char_size(axes.tyvisual)[0] * max(len(tick) for y, tick in ticks if -1 <= y <= 1)


def _heights(v):
    """Height in pixels of a subplot, of its data, and of the text above them, at most."""
    _, height = v.canvas.get_size()
    n_boxes = v.canvas.stacked.n_boxes
    margin = v.canvas.stacked.bottom_margin
    box = 0.95 * height * (1 - margin) / n_boxes
    if isinstance(v, SeparabilityView):
        ymax = max(h.hist.max() for panel in v._panels for h in panel.histograms)
    else:
        ymax = max(b.histogram.max() for b in v._bunchs)
    n_lines = max(len(v._shown_text[i]) for i in _data_boxes(v))
    text = StackedText(v.text_visual, v.canvas.get_size(), n_boxes, margin).text_height(n_lines)
    return box, box * ymax / v._ylim, text


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_stacked_text():
    visual = TextVisual(font_size=SUBPLOT_FONT_SIZE)
    char_width, char_height = char_size(visual)
    assert (char_width, char_height) == (approx(7.5), approx(12))

    candidates = [[['a long line of text', 'b']], [['a long line', 'b']], [['a']]]
    assert StackedText(visual, (400, 400), 1).choose(candidates) == candidates[0]
    assert StackedText(visual, (100, 400), 1).choose(candidates) == candidates[1]
    assert StackedText(visual, (400, 400), 8).choose(candidates) == candidates[2]
    # All subplots have the same version.
    both = [[['a'], ['a long line of text']], [['b'], ['c']]]
    assert StackedText(visual, (100, 400), 2).choose(both) == both[1]
    # The last version is cut if nothing fits.
    assert StackedText(visual, (100, 400), 1).choose(candidates[:1]) == [['a long lin..', 'b']]
    assert StackedText(visual, (400, 400), 1).ylim_factor([]) == 1

    assert cut_line('d\N{PRIME} 2', 10) == 'd? 2'


@mark.parametrize('make_view', [_missed_spikes_view, _separability_view])
@mark.parametrize('size', [(330, 320), (250, 320), (900, 900), (330, 150)])
def test_text_is_above_the_data(qtbot, make_view, size):
    v = make_view()
    v.canvas.show()
    _resize(qtbot, v, *size)
    v.on_select(cluster_ids=CLUSTER_IDS)
    box, data, text = _heights(v)
    assert data >= MIN_DATA_FRACTION * box - 1e-6
    assert all(v._shown_text)
    if text <= MIN_DATA_FRACTION * box:
        assert data + text <= box + 1e-6
    # Only a single line can take more than its share.
    if text > MAX_TEXT_FRACTION * box:
        assert max(len(v._shown_text[i]) for i in _data_boxes(v)) == 1
    width = size[0] * (1 - v.canvas.stacked.right_margin)
    n_chars = (width - 6) / char_size(v.text_visual)[0]
    assert all(len(line) <= n_chars for lines in v._shown_text for line in lines)
    _stop_and_close(qtbot, v)


@mark.parametrize('make_view', HISTOGRAM_VIEWS)
@mark.parametrize('cluster_ids', [CLUSTER_IDS[:1], CLUSTER_IDS])
def test_room_for_the_ticks_below_the_data(qtbot, make_view, cluster_ids):
    v = make_view()
    v.canvas.show()
    _resize(qtbot, v, 330, 320)
    v.on_select(cluster_ids=cluster_ids)
    tick_height = char_size(v.canvas.axes.txvisual)[1]
    for height in (320, 600):
        _resize(qtbot, v, 330, height)
        margin = v.canvas.stacked.bottom_margin
        assert tick_height <= margin * height < 2 * tick_height
        # The y axis starts at the bottom of the histogram.
        _, y0, _, y1 = v.data_bounds
        assert -y0 / (y1 - y0) == approx(margin)
    # The ticks do not take a small view.
    _resize(qtbot, v, 330, 40)
    assert v.canvas.stacked.bottom_margin == 0.25
    _stop_and_close(qtbot, v)


@mark.parametrize('make_view', HISTOGRAM_VIEWS)
@mark.parametrize('cluster_ids', [CLUSTER_IDS[:1], CLUSTER_IDS[:2], CLUSTER_IDS])
def test_room_for_the_ticks_on_the_right_of_the_data(qtbot, make_view, cluster_ids):
    v = make_view()
    if isinstance(v.canvas, QWindow):
        # Windows does not make a window with a frame as narrow as below.
        v.canvas.setFlags(v.canvas.flags() | Qt.FramelessWindowHint)
    v.canvas.show()
    _resize(qtbot, v, 330, 320)
    v.on_select(cluster_ids=cluster_ids)
    char_width, _ = char_size(v.canvas.axes.tyvisual)
    # The number of ticks depends on the size of the view, except after a new selection.
    for size in (None, (330, 160), (600, 900), (330, 320)):
        if size is not None:
            _resize(qtbot, v, *size)
        width, _ = v.canvas.get_size()
        margin = v.canvas.stacked.right_margin
        ticks = _y_ticks_width(v)
        assert bool(margin) == bool(ticks)
        assert ticks <= margin * width <= max(ticks + 3 * char_width, 0)
        # The x axis is that of the histograms, which end where the margin starts.
        x_min, x_max = v._x_bounds
        x0, _, x1, _ = v.data_bounds
        assert x0 == x_min
        assert (x_max - x0) / (x1 - x0) == approx(1 - margin)
    if margin:
        _resize(qtbot, v, 40, 320)
        assert v.canvas.stacked.right_margin == 0.25
    _stop_and_close(qtbot, v)


@mark.parametrize('make_view', HISTOGRAM_VIEWS)
@mark.parametrize('cluster_ids', [CLUSTER_IDS[:1], CLUSTER_IDS[:2], CLUSTER_IDS])
def test_nothing_is_drawn_behind_the_ticks(qtbot, make_view, cluster_ids):
    v = make_view()
    if not hasattr(v.canvas, 'makeCurrent'):
        v.close()
        skip('needs an OpenGL canvas: set QT_QPA_PLATFORM=windows or xcb')
    v.canvas.show()
    _resize(qtbot, v, 330, 320)
    v.on_select(cluster_ids=cluster_ids)
    # A late resize would draw the axes again.
    qtbot.wait(100)
    axes = v.canvas.axes
    # The view is smaller than when it was plotted: only its layout follows its size.
    _resize(qtbot, v, 330, 240)
    qtbot.wait(100)
    for visual in (axes.xvisual, axes.txvisual, axes.yvisual, axes.tyvisual, v.text_visual):
        visual.hide()
    v.canvas.makeCurrent()
    v.canvas.paintGL()
    image = v.canvas.grabFramebuffer()
    drawn = np.array(
        [
            [image.pixelColor(x, y).value() > 40 for x in range(image.width())]
            for y in range(image.height())
        ]
    )
    n_rows = int(char_size(axes.txvisual)[1] * image.height() / 240)
    assert drawn.any()
    assert not drawn[-n_rows:].any()
    n_cols = int(_y_ticks_width(v) * image.width() / 330)
    assert not drawn[:, image.width() - n_cols :].any()
    _stop_and_close(qtbot, v)


def test_missed_spikes_text_follows_the_size_of_the_view(qtbot):
    v = _missed_spikes_view()
    v.canvas.show()
    _resize(qtbot, v, 900, 900)
    v.on_select(cluster_ids=CLUSTER_IDS)
    assert v._shown_text[0][0].startswith('267: 10,000 spikes, missed ~')
    assert ' of ' in v._shown_text[0][0]

    # No room for two lines, nor for the long line: the percentage remains.
    _resize(qtbot, v, 330, 320)
    assert [len(lines) for lines in v._shown_text] == [1] * 5
    assert v._shown_text[0][0].startswith('267: 10,000 spikes, missed ')
    assert ' of ' not in v._shown_text[0][0]
    _resize(qtbot, v, 200, 320)
    assert [len(lines) for lines in v._shown_text] == [1] * 5
    assert v._shown_text[0][0].startswith('267: missed ')
    assert v._shown_text[0][0].endswith('%')

    # The text is on two lines in a narrow but tall view.
    _resize(qtbot, v, 250, 900)
    assert v._shown_text[0][0] == '267: 10,000 spikes'
    assert v._shown_text[0][1].startswith('missed ~')
    _stop_and_close(qtbot, v)


def test_separability_text_follows_the_size_of_the_view(qtbot):
    v = _separability_view()
    v.canvas.show()
    _resize(qtbot, v, 900, 900)
    v.on_select(cluster_ids=CLUSTER_IDS)
    assert [bool(p.histograms) for p in v._panels] == [True, False, True, False]
    assert v._shown_text[0][-1] == 'x: discriminant axis (pooled SD); y: density'
    assert 'sampled spikes' in v._shown_text[2][1]

    _resize(qtbot, v, 330, 320)
    # The main numbers remain, and the messages are not cut.
    for i in (0, 2):
        assert len(v._shown_text[i]) == 1
        assert v._shown_text[i][0].startswith(v._panels[i].short)
    assert ' '.join(v._shown_text[1]) == '267 vs 275: no shared channels with features'
    _stop_and_close(qtbot, v)


def test_cluster_scatter_labels_are_inside_the_view(qtbot, gui):
    v = ClusterScatterView(
        cluster_ids=np.arange(3),
        cluster_info=lambda c: Bunch(fr=c + 1.0, amp=c + 1.0),
        bindings={'x_axis': 'amp', 'y_axis': 'fr', 'size': 'amp'},
        field_labels={'fr': 'firing rate (spk/s)'},
    )
    v.add_color_scheme(lambda c: c, name='id', cluster_ids=np.arange(3))
    v.show()
    v.attach(gui)
    labels = []
    set_data = v.label_visual.set_data
    v.label_visual.set_data = lambda **kwargs: labels.append(kwargs) or set_data(**kwargs)
    v.plot()
    data = labels[-1]
    assert data['text'] == ['x: amp', f'y: {v.axis_label("y_axis")}']
    assert 'firing rate (spk/s)' in data['text'][1]
    char_width, _ = char_size(v.label_visual)
    for text, pos, anchor in zip(data['text'], data['pos'], data['anchor']):
        # The labels start at the left edge.
        assert pos[0] == -1
        assert 0 < (anchor[0] - 1) / 2 * char_width * len(text) < 10
    # The markers are drawn over the labels.
    visuals = [b.visual for b in v.canvas.visuals]
    assert visuals.index(v.label_visual) < visuals.index(v.visual)
    _stop_and_close(qtbot, v)


@mark.parametrize('view_class', [ISIView, FiringRateView, HistogramView])
def test_histogram_view_without_data(qtbot, view_class):
    v = view_class(cluster_stat=lambda cluster_id: Bunch(data=np.array([])))
    v.canvas.show()
    # The range of the x axis may be unknown.
    v.on_select(cluster_ids=[1])
    _resize(qtbot, v, 330, 320)
    assert v.data_bounds[0] == v.x_min
    _stop_and_close(qtbot, v)
