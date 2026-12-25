"""Test the Unit Map View."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch, connect, unconnect

from phy.plot.tests import mouse_click, mouse_move

from ..unit_map import UNIT_MAP_LAYOUTS, UnitMapView
from . import _point_to_window, _stop_and_close

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


def _sites():
    """Two shanks 200 um apart, each with two columns of 4 sites, and one far site."""
    sites = [
        (200.0 * shank + 20.0 * (i % 2), 25.0 * i) for shank in range(2) for i in range(8)
    ]
    sites.append((0.0, 900.0))
    return np.array(sites)


# Cluster 4 has no position. Clusters 5, 6 and 7 share the far site.
POSITIONS = {
    0: (5.0, 20.0),
    1: (15.0, 150.0),
    2: (210.0, 60.0),
    3: (215.0, 170.0),
    4: None,
    5: (0.0, 900.0),
    6: (0.0, 900.0),
    7: (0.0, 900.0),
}
GROUPS = {0: 'good', 1: 'mua', 2: 'noise', 3: None, 4: 'good', 5: 'good', 6: 'mua', 7: None}


def _info(cluster_id):
    return Bunch(
        amp=10.0 * (cluster_id + 1), n_spikes=100 * (cluster_id + 1), group=GROUPS[cluster_id]
    )


def _unit_map_view(qtbot, gui, cluster_ids=None, **kwargs):
    cluster_ids = np.arange(8) if cluster_ids is None else cluster_ids
    v = UnitMapView(
        cluster_ids=cluster_ids,
        cluster_info=_info,
        cluster_position=lambda c: POSITIONS[int(c)],
        channel_positions=_sites(),
        **kwargs,
    )
    group_index = {'noise': 0, 'mua': 1, 'good': 2, None: 3}
    v.add_color_scheme(
        lambda c: group_index[GROUPS[int(c)]],
        name='cluster_group',
        colormap='cluster_group',
        categorical=True,
        cluster_ids=cluster_ids,
    )
    v.show()
    with qtbot.waitExposed(v.canvas):
        v.attach(gui)
    v.color_scheme = 'cluster_group'
    v.plot()
    return v


class _Sender:
    pass


def _index(v, cluster_id):
    return [int(c) for c in v.all_cluster_ids].index(cluster_id)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_unit_map_view_layouts(qtbot, gui):
    v = _unit_map_view(qtbot, gui)
    try:
        assert v.name == 'UnitMapView'
        assert v.layout == 'compact'
        assert v.is_compacted
        np.testing.assert_allclose(v.unit_positions[0], POSITIONS[0])
        assert np.isnan(v.unit_positions[4]).all()

        def shown(cluster_id):
            return v.marker_positions[_index(v, cluster_id)]

        # Compact: within a shank distances are kept, between shanks they are shortened.
        assert shown(1)[0] - shown(0)[0] == 10
        assert shown(1)[1] - shown(0)[1] == 130
        assert 0 < shown(2)[0] - shown(0)[0] < 100
        # The tick labels give true positions.
        x = np.array([shown(0)[0], shown(2)[0], shown(3)[0]])
        np.testing.assert_allclose(v._to_um(x, 0), [5, 210, 215])
        np.testing.assert_allclose(v._to_um(v.to_display(_sites())[:, 1], 1), _sites()[:, 1])
        assert v.canvas.axes.format_x([shown(2)[0]]) == ['210']
        assert v.canvas.panzoom.aspect is None
        assert 'compact (gaps shortened)' in v.status
        assert '7 units on 17 sites' in v.status
        assert '1 clusters without a position are not shown' in v.status

        # Stretch: true positions.
        v.actions.get(UNIT_MAP_LAYOUTS['stretch'][0]).trigger()
        assert v.layout == 'stretch'
        assert not v.is_compacted
        np.testing.assert_allclose(shown(2), POSITIONS[2])
        assert v.canvas.panzoom.aspect is None

        # True proportions: the same number of um along x and y.
        v.set_layout('true')
        assert v.actions.get(UNIT_MAP_LAYOUTS['true'][0]).isChecked()
        assert not v.actions.get(UNIT_MAP_LAYOUTS['stretch'][0]).isChecked()
        x0, y0, x1, y1 = v.data_bounds
        assert x1 - x0 == y1 - y0
        assert v.canvas.panzoom.aspect == 1.0
        np.testing.assert_allclose(shown(2), POSITIONS[2])

        v.set_layout('nope')
        assert v.layout == 'true'

        # The sites are drawn under the clusters, and can be hidden.
        visuals = [b.visual for b in v.canvas.visuals]
        assert visuals.index(v.site_visual) < visuals.index(v.visual)
        assert not v.site_visual._hidden
        v.actions.get('toggle_show_sites').trigger()
        assert v.site_visual._hidden and not v.show_sites
    finally:
        _stop_and_close(qtbot, v)
    # The layout is remembered.
    assert gui.state['UnitMapView'].layout == 'true'
    assert gui.state['UnitMapView'].show_sites is False
    v = _unit_map_view(qtbot, gui)
    try:
        assert v.layout == 'true'
        assert v.actions.get(UNIT_MAP_LAYOUTS['true'][0]).isChecked()
        assert v.site_visual._hidden
    finally:
        _stop_and_close(qtbot, v)


def test_unit_map_view_hides_clusters_without_position_and_spreads_shared_ones(qtbot, gui):
    v = _unit_map_view(qtbot, gui)
    try:
        np.testing.assert_array_equal(v.marker_valid, [1, 1, 1, 1, 0, 1, 1, 1])
        assert v.n_hidden_clusters == 1
        # The hidden cluster is transparent, also once it is selected.
        assert v.marker_colors[4, 3] == 0
        assert np.all(v.marker_colors[v.marker_valid, 3] > 0)

        # The three clusters of the far site are spread around it, in the order of their ids.
        assert v.n_spread_units == 3
        assert '3 units at shared positions are spread apart' in v.status
        shared = v.to_display([POSITIONS[5]])[0]
        spread = v.marker_positions[[5, 6, 7]]
        assert len(np.unique(np.round(spread, 6), axis=0)) == 3
        np.testing.assert_allclose(spread.mean(axis=0), shared, atol=1e-9)
        assert spread[0, 1] > shared[1]
        np.testing.assert_allclose(spread[0, 0], shared[0], atol=1e-9)
        # The other clusters do not move.
        np.testing.assert_allclose(v.marker_positions[0], v.to_display([POSITIONS[0]])[0])
        # The true position is still reported.
        assert 'x 0 um, y 900 um' in v.hover_text(6)

        # The same clusters in another order get the same places.
        before = {c: v.marker_positions[_index(v, c)].copy() for c in (5, 6, 7)}
        v.set_cluster_ids(np.arange(8)[::-1])
        v.plot()
        for c in (5, 6, 7):
            np.testing.assert_allclose(v.marker_positions[_index(v, c)], before[c])
        v.set_cluster_ids(np.arange(8))
        v.plot()

        v.actions.get('toggle_spread_coincident_units').trigger()
        assert not v.spread_coincident_units
        assert v.n_spread_units == 0
        np.testing.assert_allclose(v.marker_positions[[5, 6, 7]], [shared] * 3)
    finally:
        _stop_and_close(qtbot, v)


def test_unit_map_view_selection_and_hover(qtbot, gui):
    v = _unit_map_view(qtbot, gui)
    v.show_waveform_on_hover = False
    selected = []
    more = []
    highlighted = []

    @connect(sender=v)
    def on_request_select(sender, cluster_ids):
        selected.append(list(cluster_ids))

    @connect(sender=v)
    def on_select_more(sender, cluster_ids):
        more.append(list(cluster_ids))

    @connect(sender=v)
    def on_highlight_clusters(sender, cluster_ids=()):
        highlighted.append(list(cluster_ids))

    def window(cluster_id):
        return _point_to_window(v, v.marker_positions[_index(v, cluster_id)])

    try:
        # Clicking a marker selects its cluster, shift+click adds it to the selection.
        mouse_click(qtbot, v.canvas, pos=window(2), button='Left', modifiers=())
        assert selected == [[2]]
        mouse_click(qtbot, v.canvas, pos=window(3), button='Left', modifiers=('Shift',))
        assert more == [[3]]

        # The selected clusters are circled in their selection colors. The markers keep the
        # colors of the color scheme. A cluster without a position has no circle.
        colors = v.marker_colors.copy()
        v.on_select(_Sender(), [2, 4, 0])
        assert not v.ring_visual._hidden
        assert v.ring_visual.n_vertices == 2
        np.testing.assert_array_equal(v.marker_colors, colors)
        # Good clusters and noise clusters have different colors.
        assert not np.allclose(v.marker_colors[0], v.marker_colors[2])
        np.testing.assert_allclose(v.marker_colors[0, :3], v.marker_colors[5, :3])

        # The lasso selects the clusters in it, and not the one without a position, which is
        # in the middle of the view.
        del selected[:]
        w, h = v.canvas.get_size()
        for x, y in ((2, 2), (w - 2, 2), (w - 2, h - 2), (2, h - 2)):
            mouse_click(qtbot, v.canvas, pos=(x, y), button='Left', modifiers=('Control',))
        assert sorted(selected[-1]) == [0, 1, 2, 3, 5, 6, 7]

        # Hovering a marker describes its cluster and tells the GUI.
        mouse_move(qtbot, v.canvas, window(1))
        assert v.hovered_cluster_id == 1
        assert highlighted[-1] == [1]
        text = v.status.split(' | ')[1]
        assert text == 'cluster 1: mua, amp 20, spikes 200, x 15 um, y 150 um'
        mouse_move(qtbot, v.canvas, window(3))
        assert highlighted[-1] == [3]
        assert 'cluster 3: unsorted, amp 40, spikes 400' in v.status
        # Away from the markers.
        x0, y0 = window(0)
        x1, y1 = window(2)
        mouse_move(qtbot, v.canvas, (0.5 * (x0 + x1), 0.5 * (y0 + y1)))
        assert v.hovered_cluster_id is None
        assert highlighted[-1] == []
        assert ' | ' not in v.status

        # The marker size follows the amplitude, and another column on request.
        assert v.size == 'amp'
        assert v.marker_sizes[7] > v.marker_sizes[0]
        assert v.actions.get('Change size to n_spikes') is not None
        assert v.actions.get('Change x_axis to amp') is None
        v.set_size('n_spikes')
        assert v.size == 'n_spikes'
        assert 'Size: n_spikes' in v.status
    finally:
        unconnect(on_request_select)
        unconnect(on_select_more)
        unconnect(on_highlight_clusters)
        _stop_and_close(qtbot, v)
    # Closing the view ends the hover.
    assert highlighted[-1] == []
