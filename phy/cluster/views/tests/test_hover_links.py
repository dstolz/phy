"""Test the spike under the mouse cursor highlighted across the Feature and Waveform views."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch, connect, unconnect

from phy.gui.qt import QApplication, QEvent
from phy.plot.tests import mouse_move

from ..feature import FeatureView
from . import _stop_and_close, _subplot_point_to_window
from .test_waveform import _box_view, _hover

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# Features `(n_spikes, n_channels, n_pcs)` on channels 3 and 4. Subplot (0, 1) is `1A,0A`:
# x is the first PC of channel 4 and y the first PC of channel 3.
SELECTED = {10: [[0.5, 0], [-0.5, 0]], 11: [[-0.5, 1], [0.5, 0]], 12: [[0, 0], [0, -1]]}
BACKGROUND = {1: [[0.25, 0], [0.25, 0]], 2: [[-0.5, 0], [-0.5, 0]]}
# A spike that the view does not display.
HIDDEN = {50: [[-0.25, 0.75], [0.75, -0.25]]}
ALL = {**SELECTED, **BACKGROUND, **HIDDEN}
TIMES = {10: 0.1, 11: 0.5, 12: 0.9, 1: 0.1, 2: 0.9, 50: 0.3}


def _feature_view(qtbot, gui, spike_features=True):
    def get_features(cluster_id=None, channel_ids=None, load_all=None):
        spikes = SELECTED if cluster_id is not None else BACKGROUND
        return Bunch(
            data=np.array(list(spikes.values()), dtype=np.float64),
            spike_ids=np.array(list(spikes), dtype=np.int64),
            channel_ids=np.array([3, 4]) if channel_ids is None else np.asarray(channel_ids),
            channel_labels=['3', '4'],
        )

    def get_time(cluster_id=None, load_all=None):
        spikes = SELECTED if cluster_id is not None else BACKGROUND
        return Bunch(data=np.array([TIMES[s] for s in spikes]), lim=(0.0, 1.0))

    def get_spike_features(spike_ids, channel_ids):
        columns = [[3, 4].index(int(c)) for c in channel_ids]
        return np.array([np.array(ALL[int(s)])[columns] for s in spike_ids], dtype=np.float64)

    def get_spike_times(spike_ids):
        return np.array([TIMES[int(s)] for s in spike_ids])

    kwargs = {}
    if spike_features:
        kwargs = {
            'spike_features': get_spike_features,
            'spike_attributes': {'time': get_spike_times},
        }
    v = FeatureView(features=get_features, attributes={'time': get_time}, **kwargs)
    v.hover_delay = 0
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[7])
    # The GUI lays out its docks, which hides and shows the canvas once.
    qtbot.wait(50)
    return v


def _expected_points(v, spike_id):
    """The position `{box: (x, y)}` of a spike in every subplot, from its features."""
    features = np.array(ALL[spike_id])
    out = {}
    for i, j, dim_x, dim_y in v._iter_subplots():
        values = []
        for dim in (dim_x, dim_y):
            if dim == 'time':
                values.append(TIMES[spike_id])
            else:
                channel_id, pc = v._get_channel_and_pc(dim)
                values.append(features[[3, 4].index(channel_id), pc])
        out[(i, j)] = tuple(values)
    return out


def _drawn_points(v):
    """The position `{box: (x, y)}` of the hovered spike drawn in every subplot."""
    if v.hover_visual._hidden:
        return {}
    spike_id = v._hovered_spike_id
    if spike_id is None:
        spike_id = v._linked_hover_spike_id
    return {p.box: (float(p.x), float(p.y)) for p in v._spike_subplot_points(spike_id)}


def _hover_point(qtbot, v, box, point):
    mouse_move(qtbot, v.canvas, _subplot_point_to_window(v, box, point, (-1, -1, 1, 1)))


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_feature_view_highlights_the_hovered_spike_in_every_subplot(qtbot, gui):
    v = _feature_view(qtbot, gui)
    try:
        assert v.hover_visual._hidden

        # Spike 10 is at (-0.5, 0.5) in subplot (0, 1), and drawn in all 16 subplots.
        _hover_point(qtbot, v, (0, 1), (-0.5, 0.5))
        assert v._hovered_spike_id == 10
        assert not v.hover_visual._hidden
        assert _drawn_points(v) == _expected_points(v, 10)
        assert len(_drawn_points(v)) == 16

        # Another spike replaces it.
        _hover_point(qtbot, v, (0, 1), (0.5, -0.5))
        assert v._hovered_spike_id == 11
        assert _drawn_points(v) == _expected_points(v, 11)

        # A background spike too.
        _hover_point(qtbot, v, (0, 1), (-0.5, -0.5))
        assert v._hovered_spike_id == 2
        assert _drawn_points(v) == _expected_points(v, 2)

        # Away from every spike, and leaving the canvas, remove it.
        _hover_point(qtbot, v, (0, 1), (0.9, 0.9))
        assert v.hover_visual._hidden
        _hover_point(qtbot, v, (0, 1), (-0.5, 0.5))
        assert not v.hover_visual._hidden
        QApplication.sendEvent(v.canvas, QEvent(QEvent.Leave))
        assert v.hover_visual._hidden

        # Turned off, nothing is highlighted.
        v.toggle_highlight_waveform_on_hover(False)
        _hover_point(qtbot, v, (0, 1), (-0.5, 0.5))
        assert v.hover_visual._hidden
    finally:
        _stop_and_close(qtbot, v)


def test_feature_view_highlights_a_spike_hovered_in_another_view(qtbot, gui):
    v = _feature_view(qtbot, gui)
    try:
        # A displayed spike.
        v.set_hovered_spike(12, cluster_id=7)
        assert not v.hover_visual._hidden
        assert _drawn_points(v) == _expected_points(v, 12)

        # A spike that the view does not display is placed with its features and time.
        v.set_hovered_spike(50)
        assert _drawn_points(v) == _expected_points(v, 50)
        assert len(_drawn_points(v)) == 16

        # The spike under the mouse cursor here takes precedence, and the other comes back.
        _hover_point(qtbot, v, (0, 1), (-0.5, 0.5))
        assert _drawn_points(v) == _expected_points(v, 10)
        QApplication.sendEvent(v.canvas, QEvent(QEvent.Leave))
        assert _drawn_points(v) == _expected_points(v, 50)

        # It is placed again when the view is plotted again, here with a feature scaling.
        v.feature_scaling = 2.0
        v.plot(fixed_channels=True)
        assert not v.hover_visual._hidden
        # Subplot (0, 1): x is the first PC of channel 4, 0.75, scaled.
        assert v._spike_subplot_points(50)[1].box == (0, 1)
        assert v._spike_subplot_points(50)[1].x == 1.5

        v.set_hovered_spike(None)
        assert v.hover_visual._hidden
    finally:
        _stop_and_close(qtbot, v)


def test_feature_view_hovered_spike_without_spike_features(qtbot, gui):
    v = _feature_view(qtbot, gui, spike_features=False)
    try:
        # A displayed spike is drawn, another one cannot be placed.
        v.set_hovered_spike(11)
        assert _drawn_points(v) == _expected_points(v, 11)
        v.set_hovered_spike(50)
        assert v.hover_visual._hidden
    finally:
        _stop_and_close(qtbot, v)


def test_waveform_view_sends_the_waveform_under_the_cursor(qtbot, gui):
    v = _box_view(qtbot, gui)
    sent = []

    @connect(event='spike_hovered')
    def on_spike_hovered(sender, spike_id=None):
        if sender is v:
            sent.append(spike_id)

    try:
        # Off by default: nothing is sent.
        _hover(v, (0.0, 30))
        assert sent == []

        v.toggle_highlight_waveform_on_hover(True)
        _hover(v, (0.0, 30))
        assert sent == [102]
        # The same waveform is sent once.
        _hover(v, (0.0, 30.2))
        assert sent == [102]
        _hover(v, (0.0, 20.5))
        assert sent == [102, 101]
        # Away from every waveform.
        _hover(v, (0.0, 15), channel_id=1)
        assert sent == [102, 101, None]

        # Leaving the canvas, a change of the displayed waveforms and turning the option off
        # stop sending the spike.
        _hover(v, (0.0, 39.5))
        QApplication.sendEvent(v.canvas, QEvent(QEvent.Leave))
        _hover(v, (0.0, 39.5))
        v.on_select(cluster_ids=[0])
        _hover(v, (0.0, 39.5))
        v.toggle_highlight_waveform_on_hover(False)
        assert sent == [102, 101, None, 103, None, 103, None, 103, None]

        # Closing the view stops it too.
        v.toggle_highlight_waveform_on_hover(True)
        _hover(v, (0.0, 39.5))
        assert sent[-1] == 103
    finally:
        _stop_and_close(qtbot, v)
        unconnect(on_spike_hovered)
    assert sent[-1] is None
