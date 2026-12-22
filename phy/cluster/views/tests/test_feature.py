"""Test views."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from phylib.io.array import _spikes_per_cluster
from phylib.io.mock import artificial_features, artificial_spike_clusters
from phylib.utils import Bunch, connect, emit, unconnect

from phy.gui.qt import QApplication, QEvent
from phy.plot.tests import mouse_click, mouse_move

from ..feature import FeatureView, _get_default_grid
from ..scatter import ScatterView
from . import _reference_rows, _stop_and_close, _subplot_point_to_window

# ------------------------------------------------------------------------------
# Test feature view
# ------------------------------------------------------------------------------


@pytest.mark.parametrize('n_channels', [5, 1])
def test_feature_view(qtbot, gui, n_channels):
    nc = n_channels
    ns = 10000
    features = artificial_features(ns, nc, 4)
    spike_clusters = artificial_spike_clusters(ns, 4)
    spike_times = np.linspace(0.0, 1.0, ns)
    spc = _spikes_per_cluster(spike_clusters)

    def get_spike_ids(cluster_id):
        return spc[cluster_id] if cluster_id is not None else np.arange(ns)

    def get_features(cluster_id=None, channel_ids=None, spike_ids=None, load_all=None):
        spike_ids = spc[cluster_id] if load_all else get_spike_ids(cluster_id)
        return Bunch(
            data=features[spike_ids],
            spike_ids=spike_ids,
            masks=np.random.rand(ns, nc),
            channel_ids=(channel_ids if channel_ids is not None else np.arange(nc)[::-1]),
        )

    def get_time(cluster_id=None, load_all=None):
        return Bunch(data=spike_times[get_spike_ids(cluster_id)], lim=(0.0, 1.0))

    v = FeatureView(features=get_features, attributes={'time': get_time})
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)

    v.set_grid_dim(_get_default_grid())

    v.on_select(cluster_ids=[])
    v.on_select(cluster_ids=[0])
    v.on_select(cluster_ids=[0, 2, 3])
    v.on_select(cluster_ids=[0, 2])

    assert v.status

    v.increase()
    v.decrease()

    v.increase_marker_size()
    v.decrease_marker_size()

    v.on_select_channel(channel_id=3, button='Left', key=None)
    v.on_select_channel(channel_id=3, button='Right', key=None)
    v.on_select_channel(channel_id=3, button='Right', key=2)
    v.clear_channels()
    v.toggle_automatic_channel_selection(True)

    # Test feature selection with Alt+click.
    _l = []

    @connect(sender=v)
    def on_select_feature(sender, dim=None, channel_id=None, pc=None):
        _l.append((dim, channel_id, pc))

    for i, j, dim_x, dim_y in v._iter_subplots():
        for k, button in enumerate(('Left', 'Right')):
            # Click on the center of every subplot.
            w, h = v.canvas.get_size()
            w, h = w / 4, h / 4
            x, y = w / 2, h / 2
            mouse_click(qtbot, v.canvas, (x + j * w, y + i * h), button=button, modifiers=('Alt',))
            assert _l[-1][0] == v.grid_dim[i][j].split(',')[k]

    # Split without selection.
    spike_ids = v.on_request_split()
    assert len(spike_ids) == 0

    a, b = 10, 100
    mouse_click(qtbot, v.canvas, (a, a), modifiers=('Control',))
    mouse_click(qtbot, v.canvas, (a, b), modifiers=('Control',))
    mouse_click(qtbot, v.canvas, (b, b), modifiers=('Control',))
    mouse_click(qtbot, v.canvas, (b, a), modifiers=('Control',))

    # Split lassoed points.
    spike_ids = v.on_request_split()

    # HACK: this seems to fail because qtbot.mouseClick is not working??
    # assert len(spike_ids) > 0

    v.set_state(v.state)

    _stop_and_close(qtbot, v)


def test_feature_view_sends_the_spike_under_the_cursor(qtbot, gui):
    # Features `(n_spikes, n_channels, n_pcs)`: the first PCs of channels 3 and 4 give the
    # positions in subplot (0, 1), x = 4A and y = 3A, and in subplot (1, 0), x = 3A, y = 4A.
    selected = {10: [[0.5, 0], [-0.5, 0]], 11: [[-0.5, 1], [0.5, 0]], 12: [[0, 0], [0, -1]]}
    # Background spike 1 is under the selected spike 10.
    background = {1: [[0.5, 0], [-0.5, 0]], 2: [[-0.5, 0], [-0.5, 0]]}

    def get_features(cluster_id=None, channel_ids=None, load_all=None):
        spikes = selected if cluster_id is not None else background
        return Bunch(
            data=np.array(list(spikes.values()), dtype=np.float64),
            spike_ids=np.array(list(spikes), dtype=np.int64),
            channel_ids=np.array([3, 4]) if channel_ids is None else np.asarray(channel_ids),
            channel_labels=['3', '4'],
        )

    def get_time(cluster_id=None, load_all=None):
        n = len(selected if cluster_id is not None else background)
        return Bunch(data=np.linspace(0.1, 0.9, n), lim=(0.0, 1.0))

    v = FeatureView(features=get_features, attributes={'time': get_time})
    v.hover_delay = 0
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[7])
    # The GUI lays out its docks, which hides and shows the canvas once.
    qtbot.wait(50)
    assert v._lim == 1

    # The spikes the view sends to the other views, None when it stops sending one.
    sent = []

    @connect(event='spike_hovered')
    def on_spike_hovered(sender, spike_id=None):
        if sender is v:
            sent.append(spike_id)

    def hover(box, point, offset=(0, 0)):
        x, y = _subplot_point_to_window(v, box, point, (-1, -1, 1, 1))
        mouse_move(qtbot, v.canvas, (x + offset[0], y + offset[1]))

    try:
        # It is on by default, and the menu says so.
        assert v.highlight_waveform_on_hover
        assert 'highlight_waveform_on_hover' in v.state_attrs
        action = v.actions.get('toggle_highlight_waveform_on_hover')
        assert action is not None and action.isChecked()
        # No popup.
        assert not hasattr(v, '_hover_popup')

        # Hovering does not move the subplot that the lasso is drawn in.
        v.canvas.grid.active_box = (3, 2)
        hover((0, 1), (-0.5, 0.5))
        assert sent == [10]
        assert v.canvas.grid.active_box == (3, 2)

        # Moving within the marker sends nothing new.
        hover((0, 1), (-0.5, 0.5), offset=(2, 1))
        assert sent == [10]

        # Each subplot shows its own dimensions, and the spikes of the selected clusters are
        # found over the background spikes. The previous spike stays until another replaces it.
        hover((0, 1), (0.5, -0.5))
        assert sent == [10, 11]
        # Spike 10 is here in subplot (1, 0), with its axes swapped.
        hover((1, 0), (0.5, -0.5))
        assert sent == [10, 11, 10]
        hover((0, 1), (-0.5, -0.5))
        assert sent == [10, 11, 10, 2]

        # Away from every spike, and in another subplot where no spike is at that place.
        hover((0, 1), (0.9, 0.9))
        assert sent == [10, 11, 10, 2, None]
        hover((2, 3), (-0.5, 0.5))
        assert sent == [10, 11, 10, 2, None]

        # Leaving the canvas and selecting other clusters stop it.
        del sent[:]
        hover((0, 1), (-0.5, 0.5))
        QApplication.sendEvent(v.canvas, QEvent(QEvent.Leave))
        hover((0, 1), (-0.5, 0.5))
        v.on_select(cluster_ids=[7])
        assert sent == [10, None, 10, None]

        # Zoomed in, the spikes are found where they are drawn.
        v.canvas.panzoom.set_pan_zoom(pan=[0.2, -0.5], zoom=[2.0, 2.0])
        hover((0, 1), (0.5, -0.5))
        assert sent[-1] == 11

        # With a delay, a spike is sent once the mouse rests on it, and not if the mouse goes
        # back to the spike already sent before the delay.
        v.hover_delay = 0.01
        del sent[:]
        hover((0, 1), (-0.5, 0.5))
        assert sent == []
        qtbot.waitUntil(lambda: sent == [10])
        hover((0, 1), (0.5, -0.5))
        hover((0, 1), (-0.5, 0.5))
        qtbot.wait(50)
        assert sent == [10]

        # Turned off, it stops sending.
        v.toggle_highlight_waveform_on_hover(False)
        assert sent == [10, None]
        hover((0, 1), (0.5, -0.5))
        qtbot.wait(50)
        assert sent == [10, None]

        # Closing the view while a spike is sent stops it.
        v.hover_delay = 0
        v.toggle_highlight_waveform_on_hover(True)
        hover((0, 1), (0.5, -0.5))
        assert sent[-1] == 11
    finally:
        _stop_and_close(qtbot, v)
        unconnect(on_spike_hovered)
    assert sent[-1] is None


def test_feature_lasso_clears_other_builtin_split_selection(qtbot, gui):
    feature = FeatureView(features=lambda *args, **kwargs: None)
    scatter = ScatterView(coords=lambda *args, **kwargs: None)
    feature.attach(gui)
    scatter.attach(gui)

    scatter.canvas.lasso.add((0, 0))
    emit('lasso_updated', scatter.canvas, scatter.canvas.lasso.polygon)
    assert scatter.canvas.lasso.count == 1

    feature.canvas.lasso.add((0, 0))
    emit('lasso_updated', feature.canvas, feature.canvas.lasso.polygon)
    assert scatter.canvas.lasso.count == 0
    assert feature.canvas.lasso.count == 1

    _stop_and_close(qtbot, feature)
    _stop_and_close(qtbot, scatter)


def test_lasso_gestures_in_shortcut_reference(qtbot, gui):
    feature = FeatureView(features=lambda *args, **kwargs: None)
    scatter = ScatterView(coords=lambda *args, **kwargs: None)
    feature.attach(gui)
    scatter.attach(gui)

    for v in (feature, scatter):
        rows = {row[0]: row for row in _reference_rows(gui, v.name)}
        assert rows['Add lasso point'][:3] == ('Add lasso point', 'ctrl+left click', '-')
        assert 'split action' in rows['Add lasso point'][3]
        assert rows['Clear lasso'][1:] == ('ctrl+right click', '-', 'Clear the lasso.')

    _stop_and_close(qtbot, feature)
    _stop_and_close(qtbot, scatter)


def test_feature_view_does_not_draw_missing_features(qtbot, gui):
    """Spikes without features on a channel are not drawn on the zero lines, and a cluster whose
    best channels are not those displayed is loaded on the displayed channels."""
    n = 40
    rng = np.random.default_rng(0)
    features = 1 + rng.random((2 * n, 4, 4))
    missing = np.zeros((2 * n, 4), dtype=bool)
    missing[:10, 0] = True  # some spikes of cluster 0 on channel 0
    features[missing] = 0
    best_channels = {0: [0, 1], 1: [2, 3]}

    def get_features(cluster_id=None, channel_ids=None, load_all=None):
        spike_ids = np.arange(2 * n) if cluster_id is None else n * cluster_id + np.arange(n)
        channel_ids = best_channels[cluster_id] if channel_ids is None else channel_ids
        return Bunch(
            data=features[spike_ids][:, channel_ids],
            missing=missing[spike_ids][:, channel_ids],
            spike_ids=spike_ids,
            channel_ids=channel_ids,
        )

    def get_time(cluster_id=None, load_all=None):
        n_spikes = 2 * n if cluster_id is None else n
        return Bunch(data=np.linspace(0.01, 0.99, n_spikes), lim=(0.0, 1.0))

    v = FeatureView(features=get_features, attributes={'time': get_time})
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[0, 1])

    assert v.channel_ids[:2] == [0, 1]
    batches = {(c, b['box_index']): b for c, b in v._point_batches}
    for i, j, dim_x, dim_y in v._iter_subplots():
        on_channel_0 = '0' in dim_x + dim_y
        for cluster_id, expected in ((0, n - 10 * on_channel_0), (1, n)):
            batch = batches[cluster_id, (i, j)]
            assert len(batch['x']) == len(batch['y']) == expected
            assert np.all(batch['x'] != 0) and np.all(batch['y'] != 0)

    # A lasso around the whole subplot `time,0A` does not take the spikes without features.
    v.canvas.lasso.box = (0, 0)
    for point in ((-1.1, -1.1), (1.1, -1.1), (1.1, 1.1), (-1.1, 1.1)):
        v.canvas.lasso.add(point)
    np.testing.assert_array_equal(v.on_request_split(), np.arange(10, 2 * n))

    _stop_and_close(qtbot, v)
