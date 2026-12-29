"""Test the scale of the markers of the probe view, the clusters at their estimated positions, and
the drawing of markers that overlap."""

import numpy as np
from phylib.utils.geometry import staggered_positions
from pytest import approx, fixture, mark, skip

from ..probe import ProbeView, _separate_close_points

_CHANNELS = staggered_positions(8).astype(np.float64) * 10

# The estimated positions of the clusters, in the units of the channel positions.
_POSITIONS = {
    0: _CHANNELS[2],
    1: 0.5 * (_CHANNELS[4] + _CHANNELS[5]),
    2: np.full(2, np.nan),
    3: None,
    # Two clusters at the same position.
    4: _CHANNELS[6],
    5: _CHANNELS[6],
}
_AMPLITUDES = {
    0: ([1, 2, 3], [50.0, 100.0, 1.0]),
    1: ([4, 5], [200.0, 180.0]),
    4: ([6], [1.0]),
    5: None,
}


@fixture
def make_view(qtbot):
    views = []

    def make(**kwargs):
        kwargs.setdefault('positions', _CHANNELS)
        kwargs.setdefault('cluster_position', _POSITIONS.get)
        view = ProbeView(best_channels=lambda cluster_id: [1, 2, 3], **kwargs)
        views.append(view)
        return view

    yield make
    for view in views:
        view.canvas.close()


def _record(view):
    """Record the data given to the cluster visual."""
    calls = []
    set_data = view.cluster_visual.set_data
    view.cluster_visual.set_data = lambda **kwargs: (calls.append(kwargs), set_data(**kwargs))
    return calls


# ------------------------------------------------------------------------------
# Scale
# ------------------------------------------------------------------------------


def test_probe_marker_scale(make_view):
    view = make_view(channel_amplitudes=_AMPLITUDES.get)
    cluster_sizes, channel_sizes = [], []
    view.cluster_visual.set_marker_size = cluster_sizes.append
    view.probe_visual.set_marker_size = channel_sizes.append

    # Before the first selection.
    view.marker_size = 2.0
    assert not cluster_sizes
    calls = _record(view)
    view.on_select(cluster_ids=[0, 1])
    sizes = np.sort(view._get_clu_sizes([0, 1]))[::-1]
    # A new selection keeps the scale.
    assert calls[-1]['size'].tolist() == approx((2 * sizes).tolist())

    # The scale changes the sizes without loading the clusters again.
    view.channel_amplitudes = view.best_channels = None
    view.marker_size = 0.5
    assert cluster_sizes[-1].tolist() == approx((0.5 * sizes).tolist())

    # The channels shrink with the clusters, and do not grow.
    assert channel_sizes == [view.unselected_marker_size, 0.5 * view.unselected_marker_size]


def test_probe_marker_scale_actions(make_view, gui):
    view = make_view()
    view.attach(gui)
    view.on_select(cluster_ids=[0])
    view.actions.increase_marker_size()
    assert view.marker_size == approx(view._marker_size_increment)
    for _ in range(100):
        view.actions.increase_marker_size()
    assert view.marker_size == view._marker_size_max
    for _ in range(100):
        view.actions.decrease_marker_size()
    assert view.marker_size == view._marker_size_min
    view.actions.reset_marker_size()
    assert view.marker_size == 1.0


def test_probe_state(make_view, gui):
    view = make_view()
    view.attach(gui)
    view.marker_size = 1.5
    view.actions.get('toggle_show_unit_positions').trigger()
    assert view.show_unit_positions
    state = view.state
    assert (state.marker_size, state.show_unit_positions) == (1.5, True)

    other = make_view()
    other.set_state(state)
    assert (other.marker_size, other.show_unit_positions) == (1.5, True)
    calls = _record(other)
    other.on_select(cluster_ids=[0, 1])
    assert len(calls[-1]['pos']) == 2


# ------------------------------------------------------------------------------
# Estimated positions
# ------------------------------------------------------------------------------


def test_probe_unit_positions(make_view):
    view = make_view(channel_amplitudes=_AMPLITUDES.get)
    calls = _record(view)
    view.on_select(cluster_ids=[0, 1])
    assert len(calls[-1]['pos']) == 6
    assert view.status == ''

    # One marker per cluster, the largest one first, drawn relative to the channels.
    view.toggle_show_unit_positions(True)
    drawn = calls[-1]
    expected = [0.5 * (view.positions[4] + view.positions[5]), view.positions[2]]
    np.testing.assert_allclose(drawn['pos'], expected, atol=1e-12)
    largest = view.max_amplitude_marker_size
    assert drawn['size'].tolist() == approx([largest, largest / 2])
    # The clusters keep their colors.
    _, colors = view._get_clu_positions([0, 1])
    np.testing.assert_allclose(drawn['color'], colors[[1, 0]])
    assert view.status == 'estimated cluster positions'

    view.toggle_show_unit_positions(False)
    assert len(calls[-1]['pos']) == 6


def test_probe_unit_positions_sizes(make_view):
    # A small amplitude has a visible marker, and an unknown one the default size.
    view = make_view(channel_amplitudes=_AMPLITUDES.get)
    _, _, sizes, _ = view._get_unit_markers([1, 4, 5])
    assert sizes.tolist() == [
        view.max_amplitude_marker_size,
        view.min_unit_marker_size,
        view.selected_marker_size,
    ]
    _, _, sizes, _ = make_view()._get_unit_markers([0, 1])
    assert set(sizes) == {view.selected_marker_size}


def test_probe_unknown_unit_positions(make_view):
    view = make_view()
    view.show_unit_positions = True
    view.on_select(cluster_ids=[0, 2, 3])
    assert view.cluster_visual.n_vertices == 1
    assert view.status == 'estimated cluster positions (unknown for 2, 3)'

    # Nothing to draw: the marker of the last selection does not stay.
    view.on_select(cluster_ids=[2])
    assert view.cluster_visual._hidden
    view.marker_size = 2.0
    view.on_select(cluster_ids=[0])
    assert not view.cluster_visual._hidden
    assert view.status == 'estimated cluster positions'


def test_probe_without_unit_positions(make_view, gui):
    """Without a function giving the positions, the option is neither offered nor followed."""
    view = make_view(cluster_position=None)
    view.show_unit_positions = True
    view.attach(gui)
    assert 'toggle_show_unit_positions' not in view.actions._actions_dict
    calls = _record(view)
    view.on_select(cluster_ids=[0])
    assert len(calls[-1]['pos']) == 3
    assert view.status == ''


@mark.parametrize('axis', (0, 1))
def test_probe_unit_positions_on_a_line(make_view, axis):
    """The channels may all have the same x or y."""
    positions = np.zeros((5, 2))
    positions[:, axis] = np.arange(5) * 20.0
    positions[:, 1 - axis] = 7.0
    view = make_view(positions=positions)
    np.testing.assert_allclose(view._to_display(positions), view.positions)
    middle = 0.5 * (view.positions[1] + view.positions[2])
    np.testing.assert_allclose(view._to_display(positions[1:3].mean(axis=0)), middle)


def test_probe_coinciding_unit_positions(make_view):
    """Clusters at the same position are side by side, at their true depth."""
    view = make_view()
    pos, _, _, _ = view._get_unit_markers([0, 4, 5])
    np.testing.assert_allclose(pos[0], view.positions[2])
    np.testing.assert_allclose(pos[1:, 1], view.positions[6, 1])
    step = view.marker_step * (view.data_bounds[2] - view.data_bounds[0])
    assert pos[2, 0] - pos[1, 0] == approx(step)
    assert pos[1:, 0].mean() == approx(view.positions[6, 0])


def test_separate_close_points():
    points = np.array([[0.02, 0.0], [0.0, 0.01], [0.5, 0.0], [0.02, 0.5], [0.02, 0.0]])
    out = _separate_close_points(points, 0.1, 0.05)
    # The points in a group keep their order along x, then the order in which they are given.
    x = points[[0, 1, 4], 0].mean()
    np.testing.assert_allclose(out[[1, 0, 4], 0], [x - 0.1, x, x + 0.1])
    # The other points, and all depths, do not change.
    np.testing.assert_allclose(out[[2, 3]], points[[2, 3]])
    np.testing.assert_allclose(out[:, 1], points[:, 1])
    assert _separate_close_points(np.zeros((0, 2)), 0.1, 0.1).shape == (0, 2)


# ------------------------------------------------------------------------------
# Drawing
# ------------------------------------------------------------------------------


def test_probe_overlapping_markers_are_outlined(qtbot, make_view):
    """The outline of a marker is visible under a marker drawn over it."""
    view = make_view()
    if not hasattr(view.canvas, 'makeCurrent'):
        skip('The offscreen canvas does not render.')
    view.canvas.resize(200, 200)
    with qtbot.waitExposed(view.canvas):
        view.show()
    view.probe_visual.hide()
    view.text_visual.hide()
    red, green = (1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)
    # The first marker is 60 pixels wide, and the second one, drawn over it, 40 pixels wide with
    # its center 30 pixels to the right, on the outline of the first one.
    w = view.canvas.width()
    view.cluster_visual.set_data(
        pos=np.array([[0.0, 0.0], [60.0 / w, 0.0]]),
        color=np.array([red, green]),
        size=np.array([60.0, 40.0]) * view.canvas.devicePixelRatio(),
        data_bounds=(-1, -1, 1, 1),
    )
    view.canvas.makeCurrent()
    view.canvas.paintGL()
    image = view.canvas.grabFramebuffer()
    ratio = image.width() / w

    def pixels(x0, x1):
        """The pixels of the middle row, between two distances to the first center."""
        i0, i1 = (round(image.width() / 2 + x * ratio) for x in (x0, x1))
        row = image.height() // 2
        return np.array([image.pixelColor(i, row).getRgb()[:3] for i in range(i0, i1)])

    # The outlines have the full color.
    assert pixels(-32, -26)[:, 0].max() >= 250
    assert pixels(8, 14)[:, 1].max() >= 250
    # The fill is darker, and has only the color of its marker.
    fill = pixels(-20, -10)
    assert fill[:, 0].min() >= 60 and fill[:, 0].max() <= 120 and not fill[:, 1:].any()
    # The outline of the first marker is visible in the second one.
    inside = pixels(16, 44)
    assert inside[:, 0].max() > fill[:, 0].max() * 0.8
    assert inside[-8:, 0].max() == 0 and inside[-8:, 1].min() > 60
