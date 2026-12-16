"""Test the trace color schemes of the trace view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from phylib.utils import Bunch

from phy.utils.color import colormaps

from ..trace import (
    CHANNEL_SORTS,
    TRACE_COLOR_SCHEMES,
    TraceImageView,
    TraceView,
    _trace_colors,
)
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# Two probes with two shanks each, two channels per shank, whose depths are not in the order of
# the channel indices.
_POSITIONS = np.array(
    [[0, 20], [0, 0], [200, 10], [200, 30], [0, 25], [0, 5], [200, 15], [200, 35]],
    dtype=np.float64,
)
_SHANKS = np.array([0, 0, 1, 1, 0, 0, 1, 1])
_PROBES = np.array([0, 0, 0, 0, 1, 1, 1, 1])


def _view(view_class=TraceView, **kwargs):
    n_channels = len(_POSITIONS)
    traces = np.linspace(-1, 1, 20)[:, None] * np.ones(n_channels)
    return view_class(
        traces=lambda interval: Bunch(data=traces),
        n_channels=n_channels,
        sample_rate=80,
        duration=1,
        channel_positions=_POSITIONS,
        **kwargs,
    )


def _uploaded_colors(v):
    """The RGB color of every data channel in the texture of the trace visual."""
    texture = np.asarray(v.trace_visual.program['u_trace_colors'])
    assert texture.shape == (1, v.n_channels, 4)
    assert np.ravel(v.trace_visual.program['u_n_trace_colors']).tolist() == [v.n_channels]
    return texture[0, :, :3]


def _checked(v):
    return [
        s
        for s, name in TRACE_COLOR_SCHEMES.items()
        if v.actions.get(name) is not None and v.actions.get(name).isChecked()
    ]


# ------------------------------------------------------------------------------
# Test trace colors
# ------------------------------------------------------------------------------


def test_trace_colors_depth():
    colors = _trace_colors(_POSITIONS, 'depth', brightness=0.5)
    assert colors.shape == (8, 3)
    # The gradient follows the depth of every channel, whatever its index.
    cmap = colormaps.rainbow
    np.testing.assert_allclose(colors[1], cmap[0] * 0.5)
    np.testing.assert_allclose(colors[7], cmap[-1] * 0.5)
    order = np.argsort(_POSITIONS[:, 1])
    index = [int(np.argmin(np.abs(cmap * 0.5 - c).sum(axis=1))) for c in colors[order]]
    assert index == sorted(index)
    assert len(set(index)) == 8


def test_trace_colors_groups():
    # A shank index is relative to its probe: shank 0 of probe 1 is not shank 0 of probe 0.
    colors = _trace_colors(_POSITIONS, 'shank', channel_shanks=_SHANKS, channel_probes=_PROBES)
    groups = [tuple(c) for c in colors]
    assert groups[0] == groups[1] and groups[2] == groups[3]
    assert groups[4] == groups[5] and groups[6] == groups[7]
    assert len({groups[0], groups[2], groups[4], groups[6]}) == 4

    # Without probes, the shank index alone gives the group.
    colors = _trace_colors(_POSITIONS, 'shank', channel_shanks=_SHANKS)
    assert len({tuple(c) for c in colors}) == 2
    np.testing.assert_array_equal(colors[0], colors[4])

    colors = _trace_colors(_POSITIONS, 'probe', channel_probes=_PROBES, brightness=1)
    np.testing.assert_allclose(colors[:4], np.tile(colormaps.categorical[0], (4, 1)))
    np.testing.assert_allclose(colors[4:], np.tile(colormaps.categorical[1], (4, 1)))

    # Without indices, every channel has the same color.
    for scheme in ('shank', 'probe'):
        assert len({tuple(c) for c in _trace_colors(_POSITIONS, scheme)}) == 1


def test_trace_colors_uniform():
    ranks = np.array([3, 0, 1, 2, 7, 6, 5, 4])
    colors = _trace_colors(_POSITIONS, 'alternating', channel_y_ranks=ranks)
    # The shades alternate from one displayed channel to the next.
    displayed = colors[np.argsort(ranks)]
    assert not np.array_equal(displayed[0], displayed[1])
    np.testing.assert_array_equal(displayed[0::2], np.tile(displayed[0], (4, 1)))
    np.testing.assert_array_equal(displayed[1::2], np.tile(displayed[1], (4, 1)))

    np.testing.assert_array_equal(_trace_colors(_POSITIONS, 'white'), np.ones((8, 3)))
    grey = _trace_colors(_POSITIONS, 'grey', brightness=0.1)
    np.testing.assert_array_equal(grey, np.full((8, 3), 0.5))

    assert _trace_colors(np.zeros((0, 2)), 'depth').shape == (0, 3)
    with pytest.raises(ValueError):
        _trace_colors(_POSITIONS, 'unknown')


def test_trace_view_color_scheme(qtbot, gui):
    v = _view(channel_shanks=_SHANKS, channel_probes=_PROBES)
    try:
        # Depth by default, uploaded for every data channel before the view is attached.
        assert v.trace_color_scheme == 'depth'
        expected = _trace_colors(_POSITIONS, 'depth', brightness=v.trace_color_brightness)
        np.testing.assert_allclose(_uploaded_colors(v), expected, rtol=1e-6)

        v.attach(gui)
        assert _checked(v) == ['depth']

        # The menu item uploads the colors of the new scheme.
        for scheme in TRACE_COLOR_SCHEMES:
            v.actions.get(TRACE_COLOR_SCHEMES[scheme]).trigger()
            assert v.trace_color_scheme == scheme
            assert _checked(v) == [scheme]
            expected = _trace_colors(
                _POSITIONS,
                scheme,
                channel_shanks=_SHANKS,
                channel_probes=_PROBES,
                channel_y_ranks=v.channel_y_ranks,
                brightness=v.trace_color_brightness,
            )
            np.testing.assert_allclose(_uploaded_colors(v), expected, rtol=1e-6)

        # The alternating shades follow the displayed order of the channels.
        v.trace_color_scheme = 'alternating'
        v.actions.get(CHANNEL_SORTS['original']).trigger()
        displayed = _uploaded_colors(v)[np.argsort(v.channel_y_ranks)]
        assert not np.array_equal(displayed[0], displayed[1])
        np.testing.assert_array_equal(displayed[0], displayed[2])

        # The scheme is persisted in the view state, and an unknown value is ignored.
        assert v.state.trace_color_scheme == 'alternating'
        v.set_state({'trace_color_scheme': 'white'})
        assert _checked(v) == ['white']
        np.testing.assert_array_equal(_uploaded_colors(v), np.ones((8, 3)))
        v.trace_color_scheme = 'unknown'
        assert v.trace_color_scheme == 'white'
    finally:
        _stop_and_close(qtbot, v)


def test_trace_view_color_scheme_without_groups(qtbot, gui):
    v = _view()
    try:
        v.attach(gui)
        # Shank and probe colors need the shank and probe indices.
        for scheme in ('shank', 'probe'):
            assert v.actions.get(TRACE_COLOR_SCHEMES[scheme]) is None
            v.trace_color_scheme = scheme
            assert v.trace_color_scheme == 'depth'
        assert _checked(v) == ['depth']
        v.actions.get(TRACE_COLOR_SCHEMES['grey']).trigger()
        np.testing.assert_array_equal(_uploaded_colors(v), np.full((8, 3), 0.5))
    finally:
        _stop_and_close(qtbot, v)


def test_trace_image_view_no_trace_colors(qtbot, gui):
    v = _view(TraceImageView, channel_shanks=_SHANKS)
    try:
        v.attach(gui)
        # The image has its own colormap.
        assert 'trace_color_scheme' not in v.state_attrs
        assert all(v.actions.get(name) is None for name in TRACE_COLOR_SCHEMES.values())
    finally:
        _stop_and_close(qtbot, v)
