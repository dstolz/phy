"""Test the grouping of the channels of the trace view by shank and probe."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch

from ..trace import TraceImageView, TraceView, _channel_group_labels, _channel_groups
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# A shank of four channels, a shank of two, and two shanks of a single channel.
_SHANKS = np.array([1, 2, 1, 3, 1, 2, 4, 1])
_POSITIONS = np.c_[_SHANKS * 100.0, np.arange(8) * 10.0]


def _view(view_class=TraceView, **kwargs):
    traces = np.linspace(-1, 1, 20)[:, None] * np.ones(8)
    return view_class(
        traces=lambda interval: Bunch(data=traces),
        n_channels=8,
        sample_rate=80,
        duration=1,
        channel_positions=_POSITIONS,
        **kwargs,
    )


def _visuals(v):
    return v.group_band_visual, v.group_margin_visual, v.group_text_visual


def _hidden(v):
    return [visual._hidden for visual in _visuals(v)]


def _label_offset(v):
    return float(np.ravel(v.text_visual.program['u_label_offset'])[0])


def _assert_extents_match_boxes(v):
    """Every channel of a group is in the box the stacked layout finds in the group's extent."""
    height = v.canvas.get_size()[1]
    for group in v._groups_of_channels():
        bottom, top = v._group_extent(group.first_box, group.n_boxes)
        step = (top - bottom) / group.n_boxes
        boxes = set()
        for i in range(group.n_boxes):
            y = bottom + (i + 0.5) * step
            box, _ = v.canvas.stacked.box_map((10, (1 - y) * 0.5 * height))
            boxes.add(box)
        assert boxes == set(range(group.first_box, group.first_box + group.n_boxes))


# ------------------------------------------------------------------------------
# Test groups
# ------------------------------------------------------------------------------


def test_channel_groups():
    ranks = np.empty(8, dtype=np.int64)
    ranks[np.argsort(_SHANKS, kind='stable')] = np.arange(8)

    groups = _channel_groups(ranks, channel_shanks=_SHANKS)
    assert [(g.shank, g.first_box, g.n_boxes) for g in groups] == [
        (1, 0, 4),
        (2, 4, 2),
        (3, 6, 1),
        (4, 7, 1),
    ]
    assert [g.index for g in groups] == [0, 1, 2, 3]

    # The groups follow the displayed order.
    groups = _channel_groups(7 - ranks, channel_shanks=_SHANKS)
    assert [(g.shank, g.first_box) for g in groups] == [(4, 0), (3, 1), (2, 2), (1, 4)]

    # Nothing to show: an order which separates the channels of a shank, a single group, or no
    # indices at all.
    assert _channel_groups(np.arange(8), channel_shanks=_SHANKS) == []
    assert _channel_groups(ranks, channel_shanks=np.zeros(8)) == []
    assert _channel_groups(ranks) == []
    assert _channel_groups(np.array([], dtype=np.int64)) == []


def test_channel_group_labels():
    def _labels(shanks, probes=None):
        n = len(shanks)
        groups = _channel_groups(np.arange(n), channel_shanks=shanks, channel_probes=probes)
        return _channel_group_labels(groups)

    # Consecutive groups of a single channel share a label.
    assert _labels(np.array([1.0, 1.0, 2.0, 2.0, 5.0, 7.0, 10.0])) == [
        ('Sh 1', 0, 2),
        ('Sh 2', 2, 2),
        ('Sh 5-10', 4, 3),
    ]
    # One shank per probe.
    assert _labels(np.zeros(4), np.array([0, 0, 1, 1])) == [('Probe 0', 0, 2), ('Probe 1', 2, 2)]
    # Several probes with several shanks. A label never spans two probes.
    shanks = np.array([0, 0, 1, 2, 0, 0])
    probes = np.array([0, 0, 0, 0, 1, 1])
    assert _labels(shanks, probes) == [('P0 S0', 0, 2), ('P0 S1-2', 2, 2), ('P1 S0', 4, 2)]
    shanks = np.array([0, 1, 0, 0])
    probes = np.array([0, 0, 1, 1])
    assert [text for text, _, _ in _labels(shanks, probes)] == ['P0 S0-1', 'P1 S0']
    assert _channel_group_labels([]) == []


def test_trace_view_groups(qtbot, gui):
    v = _view(channel_shanks=_SHANKS)
    try:
        v.canvas.resize(400, 400)
        assert _hidden(v) == [False] * 3
        assert _label_offset(v) > 0

        v.attach(gui)
        action = v.actions.get('toggle_show_groups')
        assert action.isChecked()

        for origin in ('top', 'bottom'):
            v.origin = origin
            _assert_extents_match_boxes(v)
        # The first shank is at the top with the top origin.
        first = v._groups_of_channels()[0]
        v.origin = 'top'
        assert v._group_extent(first.first_box, first.n_boxes)[1] > 0.9
        v.origin = 'bottom'
        assert v._group_extent(first.first_box, first.n_boxes)[0] < -0.9

        # An order which mixes the shanks hides the groups, and gives the labels their place
        # back.
        v.channel_sort = 'original'
        assert _hidden(v) == [True] * 3
        assert _label_offset(v) == 0
        v.channel_sort = 'shank_depth'
        assert _hidden(v) == [False] * 3

        action.trigger()
        assert not v.do_show_groups
        assert _hidden(v) == [True] * 3
        assert _label_offset(v) == 0
        assert v.state.do_show_groups is False

        v.set_state({'do_show_groups': True})
        assert _hidden(v) == [False] * 3
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_single_group(qtbot, gui):
    v = _view()
    try:
        v.attach(gui)
        assert v.actions.get('toggle_show_groups') is None
        assert _hidden(v) == [True] * 3
        assert _label_offset(v) == 0
    finally:
        _stop_and_close(qtbot, v)


def test_trace_image_view_no_groups(qtbot, gui):
    v = _view(TraceImageView, channel_shanks=_SHANKS)
    try:
        v.attach(gui)
        assert 'do_show_groups' not in v.state_attrs
        assert v.actions.get('toggle_show_groups') is None
        v.channel_sort = 'depth'
    finally:
        _stop_and_close(qtbot, v)
