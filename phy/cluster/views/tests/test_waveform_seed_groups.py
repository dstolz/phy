"""Test the colors of the groups of the k-means seeds of the Feature View in the Waveform View."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from phylib.utils import Bunch
from phylib.utils.geometry import staggered_positions

from phy.utils.color import selected_cluster_color

from ..waveform import WaveformSplitBox, WaveformView
from .test_feature_seeds import (
    _CLUSTER_SPIKES,
    FEATURES,
    GROUPS,
    _click,
    _place,
    _show,
    _view,
)
from .test_split_preview import SQUARE, _feature_lasso

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

N_SAMPLES = 10
N_CHANNELS = 2
N_SHOWN = 20
BLUE, RED, GREEN = (selected_cluster_color(k)[:3] for k in range(3))


def _waveforms(spike_ids):
    """Flat waveforms, whose value is the spike id."""
    data = np.ones((len(spike_ids), N_SAMPLES, N_CHANNELS), dtype=np.float32)
    return data * np.asarray(spike_ids, dtype=np.float32)[:, np.newaxis, np.newaxis]


def _shown(cluster_id):
    """The Waveform View shows few spikes, which are odd: the Feature View shows the even ones.
    None is in the third group of cluster 0."""
    if cluster_id == 1:
        return _CLUSTER_SPIKES[1][1::2][:N_SHOWN]
    # 15 spikes of the first group and 5 of the second one.
    return np.r_[np.arange(1, 31, 2), np.arange(101, 111, 2)]


def _waveform_view(loads):
    def get_waveforms(cluster_id):
        return Bunch(
            data=_waveforms(_shown(cluster_id)),
            spike_ids=_shown(cluster_id),
            channel_ids=np.arange(N_CHANNELS),
            channel_positions=staggered_positions(N_CHANNELS),
        )

    def get_mean_waveforms(cluster_id):
        bunch = get_waveforms(cluster_id)
        bunch.data = bunch.data.mean(axis=0)[np.newaxis]
        bunch.pop('spike_ids')
        return bunch

    def spike_waveforms(spike_ids, channel_ids):
        loads.extend(int(s) for s in spike_ids)
        return _waveforms(spike_ids)

    return WaveformView(
        waveforms={'waveforms': get_waveforms, 'mean_waveforms': get_mean_waveforms},
        sample_rate=10000.0,
        spike_waveforms=spike_waveforms,
    )


def _features_of(spike_ids, channel_ids):
    return FEATURES[np.asarray(spike_ids)][:, np.asarray(channel_ids)]


def _keep_batch(wv):
    """Keep the data of the waveforms of the groups, which the view forgets once drawn."""
    visual = wv.split_group_waveform_visual
    add_batch_data = visual.add_batch_data

    def keep(**kwargs):
        wv.group_batch = kwargs
        add_batch_data(**kwargs)

    visual.add_batch_data = keep


@pytest.fixture
def views(qtbot, gui):
    loads = []
    fv, wv = _view(), _waveform_view(loads)
    fv.spike_features = _features_of
    wv.loads = loads
    _keep_batch(wv)
    for v in (fv, wv):
        _show(qtbot, gui, v)
    yield fv, wv
    for v in (fv, wv):
        if not v._closed:
            v.close()


def _load(wv):
    while wv._preview_wave_timer.isActive():
        wv._preview_wave_timer.stop()
        wv._preview_waves_step()


def _drawn(wv):
    """Return the spikes of the waveforms drawn in the colors of the groups, in the order in which
    they are drawn, and their colors."""
    assert not wv.split_group_waveform_visual._hidden
    assert wv.waveform_visual._hidden and wv.split_preview_waveform_visual._hidden
    _, y0, _, y1 = wv.data_bounds
    values = np.array([y[0] for y in wv.group_batch['y']])
    spike_ids = np.round((values + 1) * (y1 - y0) / 2 + y0).astype(np.int64)
    np.testing.assert_array_equal(spike_ids[::N_CHANNELS], spike_ids[1::N_CHANNELS])
    return spike_ids[::N_CHANNELS], wv.group_batch['color'][::N_CHANNELS]


def _added(wv):
    """Return the spikes whose waveforms are drawn besides the displayed ones."""
    return np.concatenate([w.spike_ids for w in wv._preview_waves] or [np.zeros(0, int)])


def _assert_cluster_colors(wv):
    """The displayed waveforms are in the color of their cluster, in the usual order."""
    assert wv.split_group_waveform_visual._hidden
    assert not wv.waveform_visual._hidden
    acc = wv.waveform_visual._acc
    spike_ids = np.concatenate([bunch.spike_ids for bunch in wv._displayed_bunchs])
    np.testing.assert_array_equal([y[0] for y in acc.items['y'][::N_CHANNELS]], spike_ids)
    for bunch in wv._displayed_bunchs:
        assert bunch.color == bunch.base_color


def _assert_no_groups(wv):
    assert wv._split_groups is None
    assert not wv._preview_waves
    assert wv.split_group_waveform_visual._hidden
    assert 'seed groups' not in wv.dock.status
    _assert_cluster_colors(wv)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_waveforms_in_the_colors_of_the_seed_groups(qtbot, views):
    fv, wv = views
    usual = _shown(0)
    # One seed makes no group.
    _place(qtbot, fv, 0)
    _assert_no_groups(wv)

    # The displayed waveforms are drawn first, then the others when they are loaded.
    _place(qtbot, fv, 1, 2)
    assert set(_drawn(wv)[0]) == set(usual)
    _load(wv)
    spike_ids, colors = _drawn(wv)
    expected = np.array([BLUE, RED, GREEN])[GROUPS[spike_ids]]
    np.testing.assert_allclose(colors[:, :3], expected, atol=1e-6)
    np.testing.assert_allclose(colors[:, 3], wv._displayed_bunchs[0].base_color[3], atol=1e-6)

    # As many waveforms of every group as the view shows for a cluster, with those of spikes that
    # the Feature View shows.
    added = _added(wv)
    assert sorted(spike_ids) == sorted([*usual, *added])
    assert len(set(spike_ids)) == len(spike_ids)
    assert set(added) <= set(fv._seed_groups.spike_ids)
    np.testing.assert_array_equal(np.bincount(GROUPS[spike_ids]), [N_SHOWN] * 3)
    visual = wv.split_group_waveform_visual
    assert visual.n_vertices == len(spike_ids) * N_CHANNELS * N_SAMPLES
    # The groups are mixed: every group is in front of the others somewhere.
    for part in np.split(GROUPS[spike_ids], 4):
        assert set(part) == {0, 1, 2}

    # The status bar has the colors and the number of waveforms of the groups.
    assert wv.dock.status.startswith('seed groups: 20 + 20 + 20 waveforms')
    text = wv.dock._status.text()
    marks = [
        f'rgb({int(255 * r)}, {int(255 * g)}, {int(255 * b)})' for r, g, b in (BLUE, RED, GREEN)
    ]
    positions = [text.index(mark) for mark in marks]
    assert positions == sorted(positions)

    # Without the seeds, the waveforms are as before.
    fv.clear_seeds()
    _assert_no_groups(wv)


def test_seed_groups_agree_with_the_split(qtbot, views):
    fv, wv = views
    for v in views:
        v.on_select(cluster_ids=[0, 1])
    _place(qtbot, fv, 0, 1, 2)
    _click(qtbot, fv, (0, 0))
    _load(wv)
    split = fv.on_request_split()
    order = np.argsort(split.spike_ids)
    labels = split.spike_clusters_rel[order]
    assert len(np.unique(labels)) == 4
    # Both clusters are divided into the same groups.
    for bunch in wv._displayed_bunchs:
        shown = wv._split_group_labels_of(bunch)
        np.testing.assert_array_equal(shown, labels[bunch.spike_ids])
    groups = wv._split_groups
    for wave in wv._preview_waves:
        cluster_id = wv.cluster_ids[wave.index]
        assert set(wave.spike_ids) <= set(_CLUSTER_SPIKES[cluster_id])
        added = wv._displayed_split_groups(groups, cluster_id, wave.spike_ids)
        np.testing.assert_array_equal(added, labels[wave.spike_ids])


def test_loaded_waveforms_are_used_for_other_seeds(qtbot, views):
    fv, wv = views
    _place(qtbot, fv, 0, 1)
    _load(wv)
    before = set(_added(wv))
    wv.loads.clear()
    # The groups of the same seeds after a new plot are the same: nothing is loaded.
    fv.increase()
    fv.plot()
    _load(wv)
    assert set(_added(wv)) == before and not wv.loads
    # The waveforms are loaded once.
    _place(qtbot, fv, 2)
    _load(wv)
    fv.remove_seed((0, 1), np.array([0.0, 2.0]) / fv._lim)
    _load(wv)
    assert len(wv.loads) == len(set(wv.loads)) < 40
    assert not before & set(wv.loads)


def test_seed_groups_drawn_when_they_change(qtbot, views):
    fv, wv = views
    _place(qtbot, fv, 0, 1)
    _load(wv)
    batch = wv.group_batch
    # The same groups after a new plot of the Feature View.
    fv.plot()
    _load(wv)
    assert wv.group_batch is batch
    # Other waveforms, another layout.
    wv.plot()
    _load(wv)
    assert wv.group_batch is not batch
    batch = wv.group_batch
    wv.toggle_waveform_overlap(not wv.overlap)
    _load(wv)
    assert wv.group_batch is not batch


def test_seed_groups_follow_the_views(qtbot, views):
    fv, wv = views
    _place(qtbot, fv, 0, 1, 2)
    _load(wv)

    # The mean waveforms are not divided: the status bar tells how to see the groups.
    wv.toggle_mean_waveforms(True)
    assert wv.split_group_waveform_visual._hidden
    assert 'show the individual waveforms' in wv.dock.status
    wv.toggle_mean_waveforms(False)
    _load(wv)
    assert wv.dock.status.startswith('seed groups: 20 + 20 + 20 waveforms')

    # Other waveforms, on the same clusters.
    wv.replot_spike_sample()
    _load(wv)
    assert wv.dock.status.startswith('seed groups: 20 + 20 + 20 waveforms')

    # The groups end with the selection, even if the Feature View does not know it yet.
    wv.on_select(cluster_ids=[1])
    _assert_no_groups(wv)
    fv.on_select(cluster_ids=[1])
    _assert_no_groups(wv)


def test_seed_groups_dimmed_with_their_cluster(qtbot, views):
    fv, wv = views
    for v in views:
        v.on_select(cluster_ids=[0, 1])
    _place(qtbot, fv, 0, 1)
    _load(wv)
    spike_ids, colors = _drawn(wv)
    dimmed = np.isin(spike_ids, _CLUSTER_SPIKES[1])
    assert 0 < dimmed.sum() < len(dimmed)
    wv.set_highlighted_clusters([0])
    now, dim_colors = _drawn(wv)
    np.testing.assert_array_equal(now, spike_ids)
    np.testing.assert_allclose(dim_colors[~dimmed], colors[~dimmed])
    np.testing.assert_allclose(dim_colors[dimmed, :3], [wv.dimmed_color] * dimmed.sum())
    wv.set_highlighted_clusters()
    np.testing.assert_allclose(_drawn(wv)[1], colors)


def test_waveforms_of_the_seed_groups_under_the_mouse(qtbot, views):
    fv, wv = views
    _place(qtbot, fv, 0, 1, 2)
    _load(wv)
    traces = wv._hoverable_traces()
    spike_ids = np.concatenate([t.spike_ids for t in traces])
    assert sorted(spike_ids) == sorted(_drawn(wv)[0])
    for t in traces:
        assert t.cluster_id == 0
        np.testing.assert_array_equal(t.data[:, 0, 0], t.spike_ids)
    fv.clear_seeds()
    assert len(wv._hoverable_traces()) == 1


def test_seed_groups_replaced_by_other_split_selections(qtbot, views):
    fv, wv = views
    _place(qtbot, fv, 0, 1)
    assert wv._split_groups is not None
    # A lasso in the Feature View.
    _feature_lasso(qtbot, fv, SQUARE)
    assert wv._split_groups is None
    assert wv._split_preview is not None
    assert wv.split_group_waveform_visual._hidden

    _place(qtbot, fv, 0, 1)
    _load(wv)
    assert wv._split_preview is None
    assert wv.split_preview_waveform_visual._hidden
    assert not wv.split_group_waveform_visual._hidden

    # Split boxes in the Waveform View.
    wv.add_split_box(WaveformSplitBox(0, -0.5, 0.5, 0, 10))
    assert not fv.n_seeds
    assert wv._split_groups is None
    assert wv.split_group_waveform_visual._hidden


def test_seed_groups_with_missing_features(qtbot, views):
    fv, wv = views
    shown = _shown(0)

    def features_of(spike_ids, channel_ids):
        out = np.array(_features_of(spike_ids, channel_ids))
        out[np.isin(spike_ids, shown[:3])] = np.nan
        return out

    fv.spike_features = features_of
    _place(qtbot, fv, 0, 1, 2)
    _load(wv)
    # The waveforms of spikes in no group are gray, behind the others.
    assert len(_drawn(wv)[0]) == 63
    spike_ids, colors = _drawn(wv)
    assert set(spike_ids[:3]) == set(shown[:3])
    np.testing.assert_allclose(colors[:3, :3], [wv.no_split_group_color[:3]] * 3)
    assert np.all(np.ptp(colors[3:, :3], axis=1) > 0.1)
    assert '3 without features' in wv.dock._status.toolTip()

    # Without the features of any spike, the waveforms stay in the color of their cluster.
    fv.clear_seeds()
    fv.spike_features = None
    _place(qtbot, fv, 0, 1, 2)
    _load(wv)
    _assert_cluster_colors(wv)
    assert not wv._preview_waves
    assert 'seed groups' not in wv.dock.status


def test_seed_groups_end_with_the_feature_view(qtbot, views):
    fv, wv = views
    _place(qtbot, fv, 0, 1)
    assert wv._split_groups is not None
    fv.close()
    _assert_no_groups(wv)


def test_seed_groups_in_a_new_waveform_view(qtbot, gui, views):
    fv, _ = views
    _place(qtbot, fv, 0, 1, 2)
    new = _waveform_view([])
    new.loads = []
    _show(qtbot, gui, new)
    _load(new)
    assert new.dock.status.startswith('seed groups: 20 + 20 + 20 waveforms')
    new.close()
