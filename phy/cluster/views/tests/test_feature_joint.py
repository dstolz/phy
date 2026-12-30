"""Test the joint principal components of the Feature View."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from phylib.utils import Bunch, connect, unconnect

from phy.plot.tests import mouse_click

from ..feature import _JOINT_ACTION, FeatureView, _get_default_grid
from . import _subplot_point_to_window
from .test_split_preview import (
    NDC,
    SQUARE,
    _amplitude_view,
    _attach,
    _feature_lasso,
)

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# Clusters 0 and 1 have the spikes of the views of `test_split_preview.py`. Cluster 2 is far away.
N_SPIKES, N_CHANNELS, N_PCS = 600, 6, 3
_CLUSTER_SPIKES = {k: np.arange(200 * k, 200 * (k + 1)) for k in range(3)}
DURATION = 10.0
TIMES = np.linspace(0, DURATION, N_SPIKES)
_rng = np.random.default_rng(0)
# Two units in every cluster, that overlap on every feature.
UNITS = _rng.random(N_SPIKES) < 0.5
FEATURES = _rng.normal(size=(N_SPIKES, N_CHANNELS, N_PCS))
FEATURES[:, :3] += np.where(UNITS, 1.5, -1.5)[:, np.newaxis, np.newaxis]
# The spikes of a cluster have features on some channels only.
FEATURES[_CLUSTER_SPIKES[0], 4:] = np.nan
FEATURES[_CLUSTER_SPIKES[1], 3] = np.nan
FEATURES[_CLUSTER_SPIKES[2], :4] = np.nan
BEST_CHANNELS = {0: [0, 1, 2, 3], 1: [2, 1, 0, 4], 2: [4, 5]}
# The spikes 0 and 1 of cluster 0 have no features on one of its channels.
FEATURES[:2, 0] = np.nan
BOX = (0, 1)


def _spikes(cluster_id, load_all=False):
    """The view shows the even spikes."""
    if cluster_id is None:
        return np.arange(0, N_SPIKES, 10)
    spike_ids = _CLUSTER_SPIKES[cluster_id]
    return spike_ids if load_all else spike_ids[::2]


def _view():
    def get_features(cluster_id=None, channel_ids=None, load_all=False):
        spike_ids = _spikes(cluster_id, load_all=load_all)
        channel_ids = np.array(BEST_CHANNELS[cluster_id] if channel_ids is None else channel_ids)
        data = FEATURES[spike_ids][:, channel_ids]
        missing = np.isnan(data).any(axis=2)
        return Bunch(
            data=np.nan_to_num(data),
            spike_ids=spike_ids,
            channel_ids=channel_ids,
            channel_labels=[f'ch{c}' for c in channel_ids],
            missing=missing,
        )

    def get_time(cluster_id=None, load_all=False):
        spike_ids = _spikes(cluster_id, load_all=load_all)
        return Bunch(data=TIMES[spike_ids], spike_ids=spike_ids, lim=(0.0, DURATION))

    return FeatureView(
        features=get_features,
        attributes={'time': get_time},
        spike_features=lambda spike_ids, channel_ids: FEATURES[spike_ids][:, channel_ids],
        spike_attributes={'time': lambda spike_ids: TIMES[spike_ids]},
    )


@pytest.fixture
def view(qtbot, gui):
    v = _view()
    _attach(qtbot, gui, v)
    v.toggle_joint_pcs(True)
    yield v
    v.close()


def _points(v, box=BOX, cluster_id=0):
    return next(p for p in v._hover_points if p.box == box and p.cluster_id == cluster_id)


def _right_half(v):
    """A lasso around the spikes with a positive first joint component, in the subplot (0, 1)
    whose y axis it is."""
    return [(-0.99, 0), (0.99, 0), (0.99, 0.99), (-0.99, 0.99)]


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_joint_pcs_separate_the_units(view):
    fit = view._joint_fit
    assert fit.channel_ids == [0, 1, 2, 3]
    # In the subplot (0, 1), y is the first joint component.
    p = _points(view)
    known = np.isfinite(p.y)
    side = p.y[known] > 0
    agreement = np.mean(side == UNITS[p.spike_ids[known]])
    assert max(agreement, 1 - agreement) > 0.98

    # The spike 0 is displayed but has no features on a channel.
    assert p.spike_ids[~known].tolist() == [0]
    assert view.status.startswith('joint PCs of 4 channels: ch0, ch1, ch2, ch3; ')
    ratios = ', '.join(f'J{k + 1} {r:.0%}' for k, r in enumerate(fit.pcs.variance_ratio))
    assert view.status.endswith(f'variance: {ratios}; 1 spike without features on them')
    # Short enough for small subplots.
    assert view._get_axis_label('J1') == 'J1'
    assert view._get_axis_label('time') == 'time'

    # Every component fills its subplots.
    for k in range(4):
        y = _points(view, (k, k)).y
        assert np.nanmax(np.abs(y)) == pytest.approx(_points(view, (k, k)).data_bounds[3])


def test_joint_pcs_stay_the_same_until_the_selection_changes(view):
    fit = view._joint_fit
    y = _points(view).y

    view.increase()
    assert view._joint_fit is fit
    np.testing.assert_allclose(_points(view).y, view.feature_scaling * y)
    view.reset_scaling()
    # Another channel selected in the Waveform View.
    view.on_select_channel(channel_id=5, button='Left')
    assert view._joint_fit is fit
    np.testing.assert_array_equal(_points(view).y, y)
    view.clear_channels()
    np.testing.assert_array_equal(_points(view).y, y)

    # Only the channels that the clusters share.
    view.on_select(cluster_ids=[0, 1])
    fit = view._joint_fit
    assert sorted(fit.channel_ids) == [0, 1, 2]
    # The colors of the clusters may change, not their components.
    view.on_select(cluster_ids=[1, 0])
    assert view._joint_fit is fit

    # Clusters without a channel in common.
    view.on_select(cluster_ids=[0, 2])
    assert view._joint_fit.pcs is None
    assert view.status.startswith('joint PCs: none')
    assert not np.isfinite(_points(view).y).any()
    view.on_select(cluster_ids=[2])
    assert view._joint_fit.channel_ids == [4, 5]


@pytest.mark.parametrize('scaling', [1.0, 1.5])
def test_split_with_joint_pcs(qtbot, view, scaling):
    view._set_scaling_value(scaling)
    _feature_lasso(qtbot, view, _right_half(view))
    p = _points(view)
    lim = view._joint_lims
    x, y = p.x / lim[1], p.y / lim[0]
    inside = (np.abs(x) < 0.98) & (y > 0.01) & (y < 0.98)
    outside = ~np.isfinite(y) | (y < -0.01)
    # The displayed spikes that the lasso takes, and those of the other views.
    all_spikes = _CLUSTER_SPIKES[0]
    previewed = view._split_preview_spike_ids
    contained = all_spikes[view.spikes_in_lasso(all_spikes)]
    assert set(p.spike_ids[inside]) <= set(previewed)
    assert not set(p.spike_ids[outside]) & set(previewed)

    split = view.on_request_split()
    # Every spike of the cluster, not only the displayed ones.
    np.testing.assert_array_equal(split, contained)
    np.testing.assert_array_equal(np.intersect1d(split, p.spike_ids), previewed)
    assert len(split) > len(previewed) > 0
    assert not np.isin([0, 1], split).any()
    agreement = np.mean(np.isin(all_spikes[2:], split) == UNITS[all_spikes[2:]])
    if scaling == 1:
        assert max(agreement, 1 - agreement) > 0.95
    assert view.canvas.lasso.count == 0


def test_no_split_on_the_joint_pcs_of_other_clusters(qtbot, view):
    _feature_lasso(qtbot, view, SQUARE)
    # A hidden view knows the new selection, but is not updated.
    view.cluster_ids = [1]
    assert len(view.on_request_split()) == 0
    assert view.canvas.lasso.count == 0


def test_joint_lasso_is_previewed_in_the_other_views(qtbot, gui):
    fv, av = _attach(qtbot, gui, _view(), _amplitude_view())
    fv.toggle_joint_pcs(True)
    _feature_lasso(qtbot, fv, SQUARE)
    shown = np.concatenate([ids for _, ids in av._displayed_spikes_by_cluster()])
    expected = np.sort(shown[fv.spikes_in_lasso(shown)])
    assert 0 < len(expected) < len(shown)
    np.testing.assert_array_equal(av._split_preview_spike_ids, expected)

    # The lasso is for one kind of components.
    fv.toggle_joint_pcs(False)
    assert fv.canvas.lasso.count == 0
    assert not len(av._split_preview_spike_ids)
    fv.close()
    av.close()


def test_hovered_spike_with_joint_pcs(view):
    # Displayed or not.
    p = _points(view)
    k = 5
    points = {q.box: q for q in view._spike_subplot_points(int(p.spike_ids[k]))}
    assert len(points) == 16
    assert (points[BOX].x, points[BOX].y) == (p.x[k], p.y[k])

    points = {q.box: q for q in view._spike_subplot_points(7)}
    assert len(points) == 16
    features = FEATURES[[7]][:, view._joint_fit.channel_ids]
    expected = view._joint_fit.pcs.transform(features)[0]
    assert (points[BOX].x, points[BOX].y) == pytest.approx((expected[1], expected[0]))
    assert not view._spike_subplot_points(1)


def test_seeds_with_joint_pcs(qtbot, view):
    for y in (-0.5, 0.5):
        pos = _subplot_point_to_window(view, BOX, (0, y), NDC)
        mouse_click(qtbot, view.canvas, pos, modifiers=('Shift',))
    assert view.n_seeds == 2
    labels = view._seed_groups.labels.copy()
    # The seeds are spikes, whatever the subplots show.
    view.toggle_joint_pcs(False)
    assert view.n_seeds == 2
    np.testing.assert_array_equal(view._seed_groups.labels, labels)


def test_seeds_with_joint_pcs_and_random_spikes(qtbot, view):
    """The controller takes other random spikes of a large cluster for every set of channels: the
    groups are those of the spikes that are drawn."""
    rng = np.random.default_rng(0)
    load = view.features

    def features(cluster_id=None, channel_ids=None, load_all=False):
        bunch = load(cluster_id, channel_ids=channel_ids, load_all=True)
        if cluster_id is None or load_all:
            return bunch
        rows = np.sort(rng.choice(len(bunch.spike_ids), 100, replace=False))
        for name in ('data', 'missing', 'spike_ids'):
            bunch[name] = bunch[name][rows]
        return bunch

    def check():
        assert view.n_seeds == 2
        displayed = dict(view._displayed_spikes_by_cluster())
        assert sorted(displayed) == sorted(view.cluster_ids)
        np.testing.assert_array_equal(
            view._seed_groups.spike_ids, np.sort(np.concatenate(list(displayed.values())))
        )
        # The groups of the drawn spikes are those of the split.
        split = view._split_with_seeds()
        split_labels = dict(zip(split.spike_ids, split.spike_clusters_rel))
        for spike_ids in displayed.values():
            labels = view._seed_labels(spike_ids)
            known = labels >= 0
            assert known.any()
            assert [split_labels[i] for i in spike_ids[known]] == list(labels[known])

    view.features = features
    for cluster_ids in ([0], [0, 1]):
        view.on_select(cluster_ids=cluster_ids)
        for y in (-0.5, 0.5):
            pos = _subplot_point_to_window(view, BOX, (0, y), NDC)
            mouse_click(qtbot, view.canvas, pos, modifiers=('Shift',))
        check()
        # A displayed channel that is not one of the joint components.
        fit = view._joint_fit
        view.on_select_channel(channel_id=5, button='Left')
        assert view._joint_fit is fit
        assert not set(fit.channel_ids) <= set(view.channel_ids)
        check()
        assert np.isfinite(_points(view).y).any()
        view.clear_seeds()


def test_alt_click_with_joint_pcs(qtbot, view):
    """The joint components are not those of a channel that the Amplitude View could show."""
    selected = []

    @connect(sender=view)
    def on_select_feature(sender, dim=None, channel_id=None, pc=None):
        selected.append(dim)

    try:
        pos = _subplot_point_to_window(view, BOX, (0, 0), NDC)
        mouse_click(qtbot, view.canvas, pos, modifiers=('Alt',))
        assert not selected
        assert _JOINT_ACTION in view.gui.status_message
        view.toggle_joint_pcs(False)
        mouse_click(qtbot, view.canvas, pos, modifiers=('Alt',))
        assert selected == ['1A']
    finally:
        unconnect(on_select_feature)


def test_joint_pcs_state_and_grid(qtbot, gui):
    v = _view()
    # The state is restored before the actions exist, and before any selection.
    v.set_state(Bunch(joint_pcs=True))
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    action = v.actions.get(_JOINT_ACTION)
    assert action.isChecked() and v.state.joint_pcs
    v.on_select(cluster_ids=[0])
    assert v.grid_dim[0][:2] == ['time,J1', 'J2,J1']

    # A plugin changes the grid of the channels.
    v.set_grid_dim([['0A,1A', '0B,1B']])
    assert v.canvas.grid.shape == (4, 4)
    v.joint_pcs = False
    assert not action.isChecked()
    assert v.canvas.grid.shape == (1, 2)
    assert {p.box for p in v._hover_points} == {(0, 0), (0, 1)}
    assert v.status == 'channels: ch0, ch1'
    v.set_grid_dim(_get_default_grid())

    action.trigger()
    assert v.joint_pcs and action.isChecked()
    assert v.grid_dim[0][0] == 'time,J1'
    v.close()
