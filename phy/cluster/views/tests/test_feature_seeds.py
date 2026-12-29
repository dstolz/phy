"""Test the k-means seeds of the Feature View."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from phylib.utils import Bunch, connect, emit, unconnect

from phy.gui.qt import Qt
from phy.plot import NDC
from phy.plot.tests import mouse_click, mouse_drag
from phy.utils.color import selected_cluster_color

from ..feature import FeatureView
from . import _reference_rows, _subplot_point_to_window
from .test_split_preview import SQUARE, _amplitude_lasso, _amplitude_view, _feature_lasso

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# Cluster 0 has three groups of spikes, cluster 1 has one. There are as many spikes as in the views
# of `test_split_preview.py`.
N = 100
GROUPS = np.repeat([0, 1, 2, 3], N)
N_SPIKES = len(GROUPS)
_CLUSTER_SPIKES = {0: np.arange(3 * N), 1: np.arange(3 * N, 4 * N)}
N_CHANNELS, N_PCS = 3, 4
DURATION = 10.0
_rng = np.random.RandomState(0)
# A random order, so that a group is not a range of times.
TIMES = _rng.permutation(np.linspace(0, DURATION, N_SPIKES))
# In the subplot (0, 1), x is the first PC of channel 1 and y the first PC of channel 0. The groups
# overlap there, and are far apart on the third PC, that no subplot shows.
CENTERS = np.zeros((4, N_CHANNELS, N_PCS))
CENTERS[:, 1, 0] = [-1.8, 1.8, 0, 0]
CENTERS[:, 0, 0] = [-1, -1, 2, 0]
CENTERS[:, 0, 2] = [0, 9, 0, 9]
CENTERS[:, 2, 2] = [0, 0, 9, 9]
FEATURES = CENTERS[GROUPS] + _rng.normal(size=(N_SPIKES, N_CHANNELS, N_PCS))
BOX = (0, 1)


def _cluster_spikes(cluster_id, load_all=False):
    """The view shows the even spikes."""
    if cluster_id is None:
        return np.arange(0, N_SPIKES, 10)
    spike_ids = _CLUSTER_SPIKES[cluster_id]
    return spike_ids if load_all else spike_ids[::2]


def _view(features=FEATURES, missing=None):
    def get_features(cluster_id=None, channel_ids=None, load_all=False):
        spike_ids = _cluster_spikes(cluster_id, load_all=load_all)
        # The channels are not always in the same order.
        channel_ids = np.arange(N_CHANNELS) if channel_ids is None else np.array(channel_ids)
        return Bunch(
            data=features[spike_ids][:, channel_ids],
            spike_ids=spike_ids,
            channel_ids=channel_ids,
            channel_labels=[str(c) for c in channel_ids],
            missing=None if missing is None else missing[spike_ids][:, channel_ids],
        )

    def get_time(cluster_id=None, load_all=False):
        spike_ids = _cluster_spikes(cluster_id, load_all=load_all)
        return Bunch(data=TIMES[spike_ids], spike_ids=spike_ids, lim=(0.0, DURATION))

    return FeatureView(features=get_features, attributes={'time': get_time})


@pytest.fixture
def view(qtbot, gui):
    v = _view()
    _show(qtbot, gui, v)
    yield v
    v.close()


def _show(qtbot, gui, v, cluster_ids=(0,)):
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=list(cluster_ids))


def _click(qtbot, v, point, box=BOX, button='Left'):
    """Shift+click a point given in feature units, or in seconds along the x axis of the time."""
    x, y = point
    x = 2 * x / DURATION - 1 if v.grid_dim[box[0]][box[1]].startswith('time') else x / v._lim
    pos = _subplot_point_to_window(v, box, (x, y / v._lim), NDC)
    mouse_click(qtbot, v.canvas, pos, button=button, modifiers=('Shift',))


def _place(qtbot, v, *groups):
    """Place a seed at the center of some groups in the subplot `BOX`."""
    for k in groups:
        _click(qtbot, v, (CENTERS[k, 1, 0], CENTERS[k, 0, 0]))


def _accuracy(spike_ids, labels, *groups):
    """The proportion of the spikes whose label is the rank of their group in `groups`."""
    return np.mean(np.array(groups)[labels] == GROUPS[spike_ids])


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_seeds_divide_the_spikes_with_all_the_features(qtbot, view):
    _place(qtbot, view, 2)
    assert view.n_seeds == 1
    assert view._seed_groups is None
    assert not view.seed_visual._hidden
    assert view.dock.status.startswith('1 seed, place at least 2')
    # One seed does not split.
    assert not len(view.on_request_split())
    assert view.n_seeds == 1

    _place(qtbot, view, 0, 1)
    assert view.n_seeds == 3
    groups = view._seed_groups
    np.testing.assert_array_equal(groups.spike_ids, _cluster_spikes(0))
    # In the subplot of the seeds, the groups overlap: k-means there would be wrong more often.
    assert _accuracy(groups.spike_ids, groups.labels, 2, 0, 1) == 1
    pos = FEATURES[groups.spike_ids][:, [1, 0], 0]
    nearest = ((pos[:, np.newaxis] - CENTERS[[2, 0, 1]][:, [1, 0], 0]) ** 2).sum(axis=2)
    assert _accuracy(groups.spike_ids, nearest.argmin(axis=1), 2, 0, 1) < 0.98
    assert view.dock.status.startswith('k-means: 50 + 50 + 50 spikes shown')

    # The split takes every spike of the cluster, and agrees with what is displayed.
    split = view.on_request_split()
    np.testing.assert_array_equal(np.sort(split.spike_ids), _cluster_spikes(0, load_all=True))
    assert _accuracy(split.spike_ids, split.spike_clusters_rel, 2, 0, 1) == 1
    displayed = np.isin(split.spike_ids, groups.spike_ids)
    np.testing.assert_array_equal(split.spike_clusters_rel[displayed], groups.labels)


def test_seeds_are_drawn_in_every_subplot(qtbot, view):
    n_points = view.visual.n_vertices
    _place(qtbot, view, 0, 1)
    # Every point is still drawn once.
    assert view.visual.n_vertices == n_points
    assert view.seed_visual.n_vertices == 16 * 2 * 3
    positions = {(p.box, p.seed.color_index): p.pos for p in view._seed_positions()}
    # Near the click, and in the middle of the group in a subplot where nothing was clicked: here
    # x is the first PC of channel 0 and y the first PC of channel 1.
    for k in (0, 1):
        x, y = CENTERS[k, 0, 0], CENTERS[k, 1, 0]
        np.testing.assert_allclose(positions[BOX, k] * view._lim, (y, x), atol=0.5)
        np.testing.assert_allclose(positions[(1, 0), k] * view._lim, (x, y), atol=0.5)

    colors = {tuple(b['color'][:3]) for c, b in view._seed_group_batches() if c is not None}
    assert len(colors) == 2
    # The groups stay when the scaling or the marker size changes.
    labels = view._seed_groups.labels.copy()
    view.increase()
    view.increase_marker_size()
    np.testing.assert_array_equal(view._seed_groups.labels, labels)
    assert view.visual.n_vertices == n_points

    view.clear_seeds()
    assert view.seed_visual._hidden
    assert view._seed_groups is None
    assert view.visual.n_vertices == n_points
    assert view.dock.status.startswith('channels')


def test_seed_in_a_time_subplot(qtbot, view):
    # x is the time, which does not count in the groups, and y the first PC of channel 0.
    _click(qtbot, view, (5, 4), box=(0, 0))
    seed = view._seeds[0]
    assert np.mean(GROUPS[seed.spike_ids] == 2) > 0.8
    assert np.abs(TIMES[seed.spike_ids] - 5).max() < 4
    _place(qtbot, view, 0, 1)
    assert _accuracy(view._seed_groups.spike_ids, view._seed_groups.labels, 2, 0, 1) == 1


def test_toggle_refine_seeds(qtbot, view):
    action = view.actions.get('Refine seeds with k-means')
    assert view.refine_seeds and action.isChecked()
    # The seeds are between the groups.
    _click(qtbot, view, (-1, 0))
    _place(qtbot, view, 1, 2)
    refined = view._seed_groups
    action.trigger()
    assert not view.refine_seeds and not action.isChecked()
    fixed = view._seed_groups
    assert view.dock.status.startswith('nearest seed: ')
    # Without refinement, a center is the median of the spikes of its seed.
    for center, seed in zip(fixed.centers, view._seeds):
        x = FEATURES[seed.spike_ids].reshape((len(seed.spike_ids), -1))
        np.testing.assert_allclose(center, np.median(x, axis=0))
    assert np.abs(refined.centers - fixed.centers).max() > 0.1

    action.trigger()
    np.testing.assert_array_equal(view._seed_groups.centers, refined.centers)
    # The choice is remembered.
    assert view.state['refine_seeds'] is True


def test_remove_seeds(qtbot, view):
    _place(qtbot, view, 0, 1, 2)
    _click(qtbot, view, (2, -1), button='Right')
    # The seed of group 1 is removed, and the others keep their colors.
    assert [seed.color_index for seed in view._seeds] == [0, 2]
    assert [GROUPS[seed.spike_ids[0]] for seed in view._seeds] == [0, 2]
    assert len(view._seed_groups.centers) == 2
    # The next seed takes the free color. The new clusters are in the order of the colors, in which
    # the selection gives them the same ones.
    _place(qtbot, view, 1)
    assert [seed.color_index for seed in view._seeds] == [0, 1, 2]
    split = view.on_request_split()
    assert _accuracy(split.spike_ids, split.spike_clusters_rel, 0, 1, 2) == 1
    for _ in range(4):
        _click(qtbot, view, (0, 0), button='Right')
    assert not view.n_seeds
    assert view.seed_visual._hidden

    # There is nothing to clear without seeds.
    clear = view.actions.get('Clear k-means seeds')
    assert not clear.isEnabled()
    for x in np.linspace(-3, 3, 9):
        _click(qtbot, view, (x, x / 3))
    assert view.n_seeds == view.max_seeds == 8
    assert 'At most 8' in view.gui.status_message
    assert clear.isEnabled()
    clear.trigger()
    assert not view.n_seeds and not clear.isEnabled()


def test_place_seeds_with_the_button(qtbot, view):
    """With the button checked, clicks place and remove seeds without a key."""

    def click(k, button='Left', offset=0):
        pos = (CENTERS[k, 1, 0] / view._lim, CENTERS[k, 0, 0] / view._lim)
        x, y = _subplot_point_to_window(view, BOX, pos, NDC)
        if offset:
            mouse_drag(qtbot, view.canvas, (x, y), (x + offset, y), button=button)
        else:
            mouse_click(qtbot, view.canvas, (x, y), button=button)

    click(0)
    assert not view.n_seeds
    action = view.actions.get('Place k-means seeds')
    action.trigger()
    assert action.isChecked()
    assert view.canvas.cursor().shape() == Qt.CrossCursor
    assert 'Click on a group of spikes' in view.gui.status_message

    click(0)
    assert view.n_seeds == 1
    assert 'every other group' in view.gui.status_message
    # A quick move of the view, or a double click, does not place a seed.
    click(1, offset=40)
    assert view.n_seeds == 1
    click(0)
    assert view.n_seeds == 1
    assert 'already a seed' in view.gui.status_message
    click(1)
    assert view.n_seeds == 2
    assert 'Press K to split the selected cluster into 2 clusters' in view.gui.status_message
    assert 'without features' not in view.gui.status_message
    click(1, button='Right')
    assert view.n_seeds == 1

    # The button stays checked for the next cluster, until a lasso starts.
    view.on_select(cluster_ids=[1])
    assert not view.n_seeds and action.isChecked()
    _feature_lasso(qtbot, view, SQUARE[:1])
    assert not action.isChecked()
    assert view.canvas.cursor().shape() != Qt.CrossCursor
    click(3)
    assert not view.n_seeds and view.canvas.lasso.count == 1


def test_legend_of_the_groups(qtbot, view):
    """The status bar of the view gives the number of spikes next to the color of each group."""
    _place(qtbot, view, 0, 1, 2)
    text = view.dock._status.text()
    colors = [tuple(int(255 * c) for c in selected_cluster_color(k)[:3]) for k in range(3)]
    positions = [text.index(f'rgb({r}, {g}, {b})') for r, g, b in colors]
    assert positions == sorted(positions)
    assert text.count('</span>&nbsp;50') == 3
    # The text without colors is in the tooltip.
    assert '50 + 50 + 50' in view.dock._status.toolTip()
    view.clear_seeds()
    assert '<' not in view.dock._status.text()


def test_seeds_need_common_channels(qtbot, gui):
    missing = np.zeros((N_SPIKES, N_CHANNELS), dtype=bool)
    # The two clusters have features on different channels.
    missing[_CLUSTER_SPIKES[0], 1:] = True
    missing[_CLUSTER_SPIKES[1], 0] = True
    v = _view(features=np.where(missing[:, :, np.newaxis], 0, FEATURES), missing=missing)
    _show(qtbot, gui, v, cluster_ids=[0, 1])
    # x is the time and y the first PC of channel 0.
    _click(qtbot, v, (5, 0), box=(0, 0))
    assert not v.n_seeds
    assert 'no features on the same channels' in gui.status_message
    v.close()


def test_seeds_and_lassos_replace_each_other(qtbot, gui, view):
    amplitude = _amplitude_view()
    _show(qtbot, gui, amplitude)

    _feature_lasso(qtbot, view, SQUARE)
    assert view.canvas.lasso.count == 4 and len(view._split_preview_spike_ids)
    _place(qtbot, view, 0, 1)
    assert view.n_seeds == 2
    assert view.canvas.lasso.count == 0 and not len(view._split_preview_spike_ids)

    _feature_lasso(qtbot, view, SQUARE[:1])
    assert not view.n_seeds
    assert view.canvas.lasso.count == 1

    # The same with the lasso of another view.
    _amplitude_lasso(qtbot, amplitude, [(1, 0.2), (5, 0.2), (5, 0.8)])
    assert amplitude.canvas.lasso.count == 3
    _place(qtbot, view, 0, 1)
    assert view.n_seeds == 2
    assert amplitude.canvas.lasso.count == 0
    _amplitude_lasso(qtbot, amplitude, [(1, 0.2)])
    assert not view.n_seeds
    amplitude.close()


def test_seeds_follow_the_selection(qtbot, view):
    _place(qtbot, view, 0, 1)
    labels = view._seed_groups.labels.copy()
    # The same clusters, or a click on a channel in another view, keep the seeds.
    view.on_select(cluster_ids=[0])
    np.testing.assert_array_equal(view._seed_groups.labels, labels)
    view.on_select_channel(channel_id=2, button='Left')
    assert view.channel_ids[0] == 2
    assert view.n_seeds == 2
    assert view._seed_groups is not None
    # Showing only some clusters while the mouse is over a table does not lose them.
    view.preview_clusters([0])
    view.preview_clusters()
    assert view.n_seeds == 2

    assert 'Press K' in view.gui.status_message
    view.on_select(cluster_ids=[0, 1])
    assert not view.n_seeds
    assert view._seed_groups is None
    # The message about the seeds goes with them, but not another message.
    assert not view.gui.status_message
    _place(qtbot, view, 0)
    view.gui.status_message = 'other'
    view.clear_seeds()
    assert view.gui.status_message == 'other'

    # Several clusters are divided again together.
    _place(qtbot, view, 0, 1, 2)
    _click(qtbot, view, (0, 0))
    split = view.on_request_split()
    np.testing.assert_array_equal(np.sort(split.spike_ids), np.arange(N_SPIKES))
    assert len(np.unique(split.spike_clusters_rel)) == 4


def test_seeds_of_old_clusters_do_not_split(qtbot, view):
    # A hidden view knows its new clusters, but is not plotted again.
    _place(qtbot, view, 0, 1)
    view.cluster_ids = [1]
    assert not len(view.on_request_split())
    assert not view.n_seeds

    # Neither is it told of a merge or a split of its clusters.
    view.cluster_ids = [0]
    _place(qtbot, view, 0, 1)
    emit('cluster', object(), Bunch(deleted=[1], added=[4]))
    assert view.n_seeds == 2
    emit('cluster', object(), Bunch(deleted=[0], added=[2, 3]))
    assert not view.n_seeds


def test_seeds_with_missing_features(qtbot, gui):
    missing = np.zeros((N_SPIKES, N_CHANNELS), dtype=bool)
    # Some spikes have no features on one channel, and a few have none at all.
    missing[::9, 2] = True
    missing[[0, 10, 11, 250]] = True
    features = np.where(missing[:, :, np.newaxis], 0, FEATURES)
    v = _view(features=features, missing=missing)
    _show(qtbot, gui, v)
    _place(qtbot, v, 0, 1, 2)
    assert v._seed_groups.counts.sum() == len(_cluster_spikes(0)) - 3
    # The user knows of the spikes that stay out of the new clusters.
    assert v._seed_groups.n_missing == 3
    assert '3 without features' in v.dock._status.toolTip()
    assert 'without features' in gui.status_message
    split = v.on_request_split()
    # The spikes without features are left out, and the zeros are not taken for values.
    left_out = np.setdiff1d(_cluster_spikes(0, load_all=True), split.spike_ids)
    np.testing.assert_array_equal(left_out, [0, 10, 11, 250])
    assert _accuracy(split.spike_ids, split.spike_clusters_rel, 0, 1, 2) > 0.98
    v.close()


def test_seed_gestures_in_shortcut_reference(qtbot, gui, view):
    rows = {row[0]: row for row in _reference_rows(gui, view.name)}
    assert 'Add seed' in rows and 'Remove seed' in rows


def test_groups_for_the_other_views(qtbot, gui):
    """The view sends the groups of the split, for any spikes."""
    missing = np.zeros((N_SPIKES, N_CHANNELS), dtype=bool)
    missing[1:20] = True
    v = _view(missing=missing)

    def spike_features(spike_ids, channel_ids):
        x = FEATURES[spike_ids][:, channel_ids].copy()
        x[missing[spike_ids][:, channel_ids]] = np.nan
        return x

    v.spike_features = spike_features
    sent = []

    def on_split_groups_changed(sender, groups=None):
        assert sender is v
        sent.append(groups)

    connect(on_split_groups_changed)
    try:
        _show(qtbot, gui, v, (0, 1))
        _place(qtbot, v, 0)
        assert not sent
        _place(qtbot, v, 1, 2)
        assert len(sent) == 2
        two, three = sent
        assert three.cluster_ids == {0, 1} and three.color_indices == [0, 1, 2]
        # The groups are those of the split, even if the view displays half of the spikes, and the
        # earlier ones do not change.
        split = v.on_request_split()
        labels = three.get_labels(np.arange(N_SPIKES))
        np.testing.assert_array_equal(np.flatnonzero(labels >= 0), np.sort(split.spike_ids))
        np.testing.assert_array_equal(np.flatnonzero(labels < 0), np.arange(1, 20))
        np.testing.assert_array_equal(labels[split.spike_ids], split.spike_clusters_rel)
        assert set(two.get_labels(split.spike_ids)) == {0, 1}
        # The same groups are recognized when the view is plotted again.
        v.plot()
        assert sent[-1].key == three.key != two.key
        # They have the features of the displayed spikes only if the others are not available.
        v.spike_features = None
        assert three.get_labels(np.arange(N_SPIKES)) is None
        assert (three.get_labels(np.arange(20, N_SPIKES, 2)) >= 0).all()

        # The user stops the preview in the other views, then shows it again.
        n = len(sent)
        action = v.actions.get('Preview the split in the other views')
        assert action.isChecked() and 'preview_split' in v.state_attrs
        action.trigger()
        assert not v.preview_split and sent[n:] == [None]
        v.plot()
        _place(qtbot, v, 3)
        assert v.n_seeds == 4 and sent[n:] == [None]
        action.trigger()
        assert len(sent[-1].color_indices) == 4
        v.clear_seeds()
        assert sent[-1] is None
        n = len(sent)
        _place(qtbot, v, 0, 1)
        assert sent[n] is not None
    finally:
        v.close()
        assert sent[-1] is None
        unconnect(on_split_groups_changed)
