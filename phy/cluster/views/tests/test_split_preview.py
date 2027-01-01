"""Test the split preview shared by the Feature, Amplitude, Scatter and Waveform views: the
spikes inside a lasso, or passing through the split boxes of the Waveform View, in every view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch
from phylib.utils.geometry import staggered_positions

from phy.plot import NDC
from phy.plot.tests import mouse_click
from phy.plot.transform import Range
from phy.plot.utils import _in_polygon

from ..amplitude import AmplitudeView
from ..feature import FeatureView
from ..scatter import ScatterView
from ..waveform import WaveformSplitBox, WaveformView, _evenly_spaced
from . import _point_to_window, _subplot_point_to_window

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# Two clusters: spikes 0 to 199 in cluster 0, spikes 200 to 399 in cluster 1.
N_SPIKES = 400
SPIKE_CLUSTERS = np.repeat([0, 1], N_SPIKES // 2)
_CLUSTER_SPIKES = {0: np.arange(N_SPIKES // 2), 1: np.arange(N_SPIKES // 2, N_SPIKES)}
_rng = np.random.RandomState(0)
# `(n_spikes, n_channels, n_pcs)`: the Feature View shows channels 0 and 1. In its subplot
# (0, 1), x is the first PC of channel 1 and y the first PC of channel 0.
FEATURES = _rng.uniform(-1, 1, size=(N_SPIKES, 2, 3))
AMPLITUDES = _rng.uniform(0, 1, size=N_SPIKES)
# The waveforms are flat but for a peak at the center of the window on channel 0.
PEAKS = _rng.uniform(0, 1, size=N_SPIKES)
N_SAMPLES = 11
DURATION = 10.0
TIMES = np.linspace(0, DURATION, N_SPIKES)

# The subplot of the Feature View with two features, and a square in it, in subplot coordinates.
BOX = (0, 1)
SQUARE = [(-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)]


def _cluster_spikes(cluster_id):
    return _CLUSTER_SPIKES[cluster_id]


def _feature_spike_ids(cluster_id, load_all=False):
    """The Feature View shows the even spikes of a cluster."""
    if cluster_id is None:
        return np.arange(0, N_SPIKES, 10)
    spike_ids = _cluster_spikes(cluster_id)
    return spike_ids if load_all else spike_ids[::2]


def _amplitude_spike_ids(cluster_id, load_all=False):
    """The Amplitude View shows the odd spikes of a cluster: none is in the Feature View."""
    if cluster_id is None:
        return np.arange(0, N_SPIKES, 7)
    spike_ids = _cluster_spikes(cluster_id)
    return spike_ids if load_all else spike_ids[1::2]


def _waveform_spike_ids(cluster_id):
    return _cluster_spikes(cluster_id)[1::6]


def _feature_view(spike_functions=True):
    def get_features(cluster_id=None, channel_ids=None, load_all=False):
        spike_ids = _feature_spike_ids(cluster_id, load_all=load_all)
        channel_ids = np.array([0, 1] if channel_ids is None else channel_ids)
        return Bunch(
            data=FEATURES[spike_ids][:, channel_ids, :],
            spike_ids=spike_ids,
            channel_ids=channel_ids,
            channel_labels=[str(c) for c in channel_ids],
        )

    def get_time(cluster_id=None, load_all=False):
        spike_ids = _feature_spike_ids(cluster_id, load_all=load_all)
        return Bunch(data=TIMES[spike_ids], spike_ids=spike_ids, lim=(0.0, DURATION))

    def spike_features(spike_ids, channel_ids):
        return FEATURES[spike_ids][:, channel_ids, :]

    return FeatureView(
        features=get_features,
        attributes={'time': get_time},
        spike_features=spike_features if spike_functions else None,
        spike_attributes={'time': lambda spike_ids: TIMES[spike_ids]} if spike_functions else None,
    )


def _amplitude_view(spike_functions=True):
    def get_amplitudes(cluster_ids, load_all=False):
        out = []
        for cluster_id in cluster_ids:
            spike_ids = _amplitude_spike_ids(cluster_id, load_all=load_all)
            out.append(
                Bunch(
                    amplitudes=AMPLITUDES[spike_ids],
                    spike_ids=spike_ids,
                    spike_times=TIMES[spike_ids],
                )
            )
        return out

    def spike_amplitudes(spike_ids, amplitudes_type):
        return Bunch(spike_times=TIMES[spike_ids], amplitudes=AMPLITUDES[spike_ids])

    return AmplitudeView(
        amplitudes=get_amplitudes,
        duration=DURATION,
        spike_amplitudes=spike_amplitudes if spike_functions else None,
    )


def _spike_waveforms(spike_ids, channel_ids=(0, 1)):
    spike_ids = np.asarray(spike_ids, dtype=np.int64)
    data = np.zeros((len(spike_ids), N_SAMPLES, 2))
    data[:, N_SAMPLES // 2, 0] = PEAKS[spike_ids]
    return data[..., np.asarray(channel_ids)]


def _peak_box(y0, y1):
    """A split box at the center of the window on channel 0: the waveforms whose peak is
    between `y0` and `y1` pass through it."""
    return WaveformSplitBox(0, 0.0, 0.0, y0, y1)


def _captured(cluster_id, *ranges):
    """The spikes of a cluster whose peak is in every range `(y0, y1)`."""
    spike_ids = _cluster_spikes(cluster_id)
    peaks = PEAKS[spike_ids]
    keep = np.ones(len(spike_ids), dtype=bool)
    for y0, y1 in ranges:
        keep &= (peaks >= y0) & (peaks <= y1)
    return spike_ids[keep]


def _waveform_view(batch_size=50, loads=None):
    """A Waveform View showing the spikes `_waveform_spike_ids()`. `spike_waveforms` records
    the spikes it loads in `loads`."""

    def spike_waveforms(spike_ids, channel_ids):
        if loads is not None:
            loads.append([int(s) for s in spike_ids])
        return _spike_waveforms(spike_ids, channel_ids)

    def get_waveforms(cluster_id):
        spike_ids = _waveform_spike_ids(cluster_id)
        return Bunch(
            data=_spike_waveforms(spike_ids),
            spike_ids=spike_ids,
            channel_ids=np.arange(2),
            channel_positions=staggered_positions(2),
        )

    def split_waveforms(cluster_id, channel_ids=None):
        """Every spike of the cluster, in order, in batches of `batch_size`."""
        spike_ids = _cluster_spikes(cluster_id)
        channel_ids = np.arange(2) if channel_ids is None else np.asarray(channel_ids)
        return (
            Bunch(
                spike_ids=spike_ids[i : i + batch_size],
                data=_spike_waveforms(spike_ids[i : i + batch_size], channel_ids),
                channel_ids=channel_ids,
                n_spikes_total=len(spike_ids),
            )
            for i in range(0, len(spike_ids), batch_size)
        )

    v = WaveformView(
        waveforms={'waveforms': get_waveforms},
        sample_rate=10000.0,
        split_waveforms=split_waveforms,
        spike_waveforms=spike_waveforms,
    )
    # Count the spikes passing through the boxes as soon as the boxes change.
    v.split_preview_delay = 0
    return v


def _attach(qtbot, gui, *views, cluster_ids=(0,)):
    for v in views:
        with qtbot.waitExposed(v.canvas):
            v.show()
        v.attach(gui)
    for v in views:
        v.on_select(cluster_ids=list(cluster_ids))
    return views


def _feature_lasso(qtbot, v, points, box=BOX):
    """Ctrl+click lasso points, in subplot coordinates, in a subplot of the Feature View."""
    for point in points:
        pos = _subplot_point_to_window(v, box, point, NDC)
        mouse_click(qtbot, v.canvas, pos, modifiers=('Control',))


def _amplitude_lasso(qtbot, v, points):
    """Ctrl+click lasso points, in data coordinates `(time, amplitude)`, in the Amplitude View."""
    for point in points:
        mouse_click(qtbot, v.canvas, _point_to_window(v, point), modifiers=('Control',))


def _clear_lasso(qtbot, v):
    w, h = v.canvas.get_size()
    mouse_click(qtbot, v.canvas, (w / 2, h / 2), button='Right', modifiers=('Control',))


def _in_feature_lasso(fv, spike_ids):
    """Spikes inside the lasso of the Feature View subplot `BOX`, from their features."""
    spike_ids = np.asarray(spike_ids)
    pos = np.c_[FEATURES[spike_ids, 1, 0], FEATURES[spike_ids, 0, 0]] / fv._lim
    return np.sort(spike_ids[_in_polygon(pos, fv.canvas.lasso.polygon)])


def _in_amplitude_lasso(av, spike_ids):
    """Spikes inside the lasso of the Amplitude View, from their times and amplitudes."""
    spike_ids = np.asarray(spike_ids)
    pos = Range(av.data_bounds, NDC).apply(np.c_[TIMES[spike_ids], AMPLITUDES[spike_ids]])
    return np.sort(spike_ids[_in_polygon(pos, av.canvas.lasso.polygon)])


def _waveform_previewed(wv):
    """Spikes whose waveform is drawn in the preview color."""
    bunch = wv._displayed_bunchs[0]
    n_channels = len(bunch.channel_ids)
    colors = np.broadcast_to(bunch.color, (len(bunch.data) * n_channels, 4))[::n_channels]
    return np.sort(bunch.spike_ids[np.all(colors == wv.split_preview_color, axis=1)])


def _count_step(wv):
    """Do the next step of the count of the spikes passing through the boxes, now and only
    this one."""
    wv._capture_timer.stop()
    wv._capture_step()
    wv._capture_timer.stop()


def _finish_count(wv):
    """Do every remaining step of the count of the spikes passing through the boxes."""
    while wv._capture.state not in ('done', 'failed'):
        _count_step(wv)
    assert wv._capture.state == 'done'


def _load_preview_waveforms(wv):
    """Load now every waveform of the split preview of another view to draw."""
    while wv._preview_wave_timer.isActive():
        wv._preview_wave_timer.stop()
        wv._preview_waves_step()


def _drawn_preview_waveforms(wv):
    """Spikes whose waveform is drawn as a waveform of the split preview of another view."""
    spike_ids = [w.spike_ids for w in wv._preview_waves]
    return np.sort(np.concatenate(spike_ids)) if spike_ids else np.array([], dtype=np.int64)


def _assert_no_preview(*views):
    for v in views:
        assert v._split_preview is None
        assert not len(v._split_preview_spike_ids)
        visual = getattr(v, 'split_preview_visual', None)
        if visual is not None:
            assert visual._hidden


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_feature_lasso_previews_spikes_in_every_view(qtbot, gui):
    fv, av, wv = _attach(qtbot, gui, _feature_view(), _amplitude_view(), _waveform_view())
    # Each view shows its own sample of the cluster.
    feature_ids = _feature_spike_ids(0)
    amplitude_ids = _amplitude_spike_ids(0)
    waveform_ids = _waveform_spike_ids(0)
    assert not np.intersect1d(feature_ids, amplitude_ids).size

    # Two points make no polygon yet.
    _feature_lasso(qtbot, fv, SQUARE[:2])
    assert fv.canvas.lasso.count == 2
    _assert_no_preview(fv, av, wv)

    # Each new point updates every view.
    for n_points in (3, 4):
        _feature_lasso(qtbot, fv, SQUARE[n_points - 1 : n_points])
        assert fv.canvas.lasso.count == n_points
        expected = _in_feature_lasso(fv, feature_ids)
        np.testing.assert_array_equal(fv._split_preview_spike_ids, expected)
        # The spikes of the Amplitude and Waveform views are placed in the lasso from their
        # features, not matched by spike id with the spikes of the Feature View.
        np.testing.assert_array_equal(
            av._split_preview_spike_ids, _in_feature_lasso(fv, amplitude_ids)
        )
        np.testing.assert_array_equal(
            wv._split_preview_spike_ids, _in_feature_lasso(fv, waveform_ids)
        )
        np.testing.assert_array_equal(_waveform_previewed(wv), wv._split_preview_spike_ids)
    assert (
        len(fv._split_preview_spike_ids)
        and len(av._split_preview_spike_ids)
        and len(wv._split_preview_spike_ids)
    )

    # The Feature View draws them over the others in all 16 subplots.
    assert not fv.split_preview_visual._hidden
    assert fv.split_preview_visual.n_vertices == 16 * len(fv._split_preview_spike_ids)
    assert not av.split_preview_visual._hidden
    assert av.split_preview_visual.n_vertices == len(av._split_preview_spike_ids)
    # The marker size applies to them as well.
    fv.increase_marker_size()
    assert fv.split_preview_visual.n_vertices == 16 * len(fv._split_preview_spike_ids)

    # The preview shows the spikes that the split takes.
    expected = _in_feature_lasso(fv, _cluster_spikes(0))
    split = fv.on_request_split()
    np.testing.assert_array_equal(split, expected)
    # The split clears the lasso, and so the preview.
    assert fv.canvas.lasso.count == 0
    _assert_no_preview(fv, av, wv)
    assert not len(_waveform_previewed(wv))

    for v in (fv, av, wv):
        v.close()


def test_feature_split_uses_the_subplot_of_the_lasso(qtbot, gui):
    """Choosing a feature in another subplot (alt+click) after drawing the lasso changes neither
    the preview nor the split, which both use the subplot of the lasso."""
    (fv,) = _attach(qtbot, gui, _feature_view())
    _feature_lasso(qtbot, fv, SQUARE)
    expected = _in_feature_lasso(fv, _cluster_spikes(0))
    previewed = fv._split_preview_spike_ids.copy()
    assert len(previewed)

    pos = _subplot_point_to_window(fv, (2, 2), (0, 0), NDC)
    mouse_click(qtbot, fv.canvas, pos, modifiers=('Alt',))
    assert tuple(fv.canvas.layout.active_box) == (2, 2)
    fv.plot()
    np.testing.assert_array_equal(fv._split_preview_spike_ids, previewed)
    np.testing.assert_array_equal(fv.on_request_split(), expected)
    fv.close()


def test_lasso_preview_cleared_with_the_lasso(qtbot, gui):
    fv, av, wv = _attach(qtbot, gui, _feature_view(), _amplitude_view(), _waveform_view())
    _feature_lasso(qtbot, fv, SQUARE)
    assert len(fv._split_preview_spike_ids) and len(av._split_preview_spike_ids)

    _clear_lasso(qtbot, fv)
    assert fv.canvas.lasso.count == 0
    _assert_no_preview(fv, av, wv)
    assert not len(_waveform_previewed(wv))

    for v in (fv, av, wv):
        v.close()


def test_amplitude_lasso_previews_spikes_in_every_view(qtbot, gui):
    fv, av, wv = _attach(qtbot, gui, _feature_view(), _amplitude_view(), _waveform_view())
    _feature_lasso(qtbot, fv, SQUARE)
    assert len(av._split_preview_spike_ids)

    # The first point of another lasso clears the lasso of the Feature View, and its preview.
    corners = [(2.0, 0.2), (8.0, 0.2), (8.0, 0.8), (2.0, 0.8)]
    _amplitude_lasso(qtbot, av, corners[:1])
    assert fv.canvas.lasso.count == 0
    _assert_no_preview(fv, av, wv)

    _amplitude_lasso(qtbot, av, corners[1:])
    amplitude_ids = _amplitude_spike_ids(0)
    np.testing.assert_array_equal(
        av._split_preview_spike_ids, _in_amplitude_lasso(av, amplitude_ids)
    )
    feature_ids = _feature_spike_ids(0)
    np.testing.assert_array_equal(
        fv._split_preview_spike_ids, _in_amplitude_lasso(av, feature_ids)
    )
    waveform_ids = _waveform_spike_ids(0)
    np.testing.assert_array_equal(
        wv._split_preview_spike_ids, _in_amplitude_lasso(av, waveform_ids)
    )
    np.testing.assert_array_equal(_waveform_previewed(wv), wv._split_preview_spike_ids)
    assert (
        len(fv._split_preview_spike_ids)
        and len(av._split_preview_spike_ids)
        and len(wv._split_preview_spike_ids)
    )
    assert not fv.split_preview_visual._hidden

    # Every previewed spike is split off, and no other displayed spike.
    expected = _in_amplitude_lasso(av, _cluster_spikes(0))
    previewed = [v._split_preview_spike_ids for v in (fv, av, wv)]
    split = av.on_request_split()
    np.testing.assert_array_equal(split, expected)
    for spike_ids, displayed in zip(previewed, (feature_ids, amplitude_ids, waveform_ids)):
        np.testing.assert_array_equal(np.intersect1d(displayed, split), spike_ids)
    _assert_no_preview(fv, av, wv)

    for v in (fv, av, wv):
        v.close()


def test_lasso_preview_follows_the_cluster_selection(qtbot, gui):
    fv, av, wv = _attach(qtbot, gui, _feature_view(), _amplitude_view(), _waveform_view())
    _feature_lasso(qtbot, fv, SQUARE)

    # The lasso belongs to the clusters that it was drawn on.
    for v in (fv, av, wv):
        v.on_select(cluster_ids=[1])
    assert fv.canvas.lasso.count == 0
    _assert_no_preview(fv, av, wv)
    assert not len(_waveform_previewed(wv))

    # It stays when the views plot the same clusters again.
    _feature_lasso(qtbot, fv, SQUARE)
    for v in (fv, av, wv):
        v.on_select(cluster_ids=[1])
    assert fv.canvas.lasso.count == 4
    np.testing.assert_array_equal(
        fv._split_preview_spike_ids, _in_feature_lasso(fv, _feature_spike_ids(1))
    )
    np.testing.assert_array_equal(
        av._split_preview_spike_ids, _in_feature_lasso(fv, _amplitude_spike_ids(1))
    )
    np.testing.assert_array_equal(
        wv._split_preview_spike_ids, _in_feature_lasso(fv, _waveform_spike_ids(1))
    )
    assert np.all(SPIKE_CLUSTERS[av._split_preview_spike_ids] == 1)
    np.testing.assert_array_equal(_waveform_previewed(wv), wv._split_preview_spike_ids)

    for v in (fv, av, wv):
        v.close()


def test_lasso_preview_without_spike_functions(qtbot, gui):
    """Without the functions placing any spike, a lasso is previewed in its own view, and in
    the Waveform View, which draws the waveforms of the spikes inside it, but cannot tell
    which of the waveforms it shows are inside it."""
    fv, av, wv = _attach(
        qtbot,
        gui,
        _feature_view(spike_functions=False),
        _amplitude_view(spike_functions=False),
        _waveform_view(),
    )
    _feature_lasso(qtbot, fv, SQUARE)
    np.testing.assert_array_equal(
        fv._split_preview_spike_ids, _in_feature_lasso(fv, _feature_spike_ids(0))
    )
    assert len(fv._split_preview_spike_ids)
    assert av._split_preview is not None
    assert not len(av._split_preview_spike_ids)
    assert av.split_preview_visual._hidden
    assert not len(wv._split_preview_spike_ids)
    _load_preview_waveforms(wv)
    np.testing.assert_array_equal(_drawn_preview_waveforms(wv), fv._split_preview_spike_ids)

    _amplitude_lasso(qtbot, av, [(2.0, 0.2), (8.0, 0.2), (8.0, 0.8)])
    assert len(av._split_preview_spike_ids)
    assert not len(fv._split_preview_spike_ids)
    _load_preview_waveforms(wv)
    np.testing.assert_array_equal(
        _drawn_preview_waveforms(wv),
        np.setdiff1d(av._split_preview_spike_ids, _waveform_spike_ids(0)),
    )

    for v in (fv, av, wv):
        v.close()


def test_lasso_preview_in_scatter_view(qtbot, gui):
    def coords(cluster_ids, load_all=False):
        return [
            Bunch(
                x=FEATURES[spike_ids, 1, 0],
                y=FEATURES[spike_ids, 0, 0],
                spike_ids=spike_ids,
                data_bounds=(-1, -1, 1, 1),
            )
            for spike_ids in (_cluster_spikes(c)[::3] for c in cluster_ids)
        ]

    fv, sv = _attach(qtbot, gui, _feature_view(), ScatterView(coords=coords))
    scatter_ids = _cluster_spikes(0)[::3]

    # The lasso of the Feature View is previewed in the Scatter View.
    _feature_lasso(qtbot, fv, SQUARE)
    np.testing.assert_array_equal(sv._split_preview_spike_ids, _in_feature_lasso(fv, scatter_ids))
    assert len(sv._split_preview_spike_ids)
    assert sv.split_preview_visual.n_vertices == len(sv._split_preview_spike_ids)

    # The lasso of the Scatter View is previewed in the Scatter View: it cannot place the spikes
    # of other views.
    w, h = sv.canvas.get_size()
    for x, y in ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9)):
        mouse_click(qtbot, sv.canvas, (x * w, y * h), modifiers=('Control',))
    assert fv.canvas.lasso.count == 0
    pos = Range(sv.data_bounds, NDC).apply(sv._displayed_bunchs[0].pos)
    expected = scatter_ids[_in_polygon(pos, sv.canvas.lasso.polygon)]
    assert len(expected)
    np.testing.assert_array_equal(sv._split_preview_spike_ids, expected)
    assert not len(fv._split_preview_spike_ids)

    for v in (fv, sv):
        v.close()


def test_lasso_preview_stops_when_its_view_closes(qtbot, gui):
    fv, av = _attach(qtbot, gui, _feature_view(), _amplitude_view())
    _feature_lasso(qtbot, fv, SQUARE)
    assert len(av._split_preview_spike_ids)
    fv.close()
    _assert_no_preview(av)
    av.close()


def test_split_boxes_preview_the_captured_spikes_in_every_view(qtbot, gui):
    fv, av, wv = _attach(qtbot, gui, _feature_view(), _amplitude_view(), _waveform_view())
    feature_ids = _feature_spike_ids(0)
    amplitude_ids = _amplitude_spike_ids(0)
    waveform_ids = _waveform_spike_ids(0)
    # The Waveform View shows odd spikes only, the Feature View even spikes only.
    assert not np.intersect1d(feature_ids, waveform_ids).size
    wv.split_preview_publish_interval = 0

    wv.add_split_box(_peak_box(0.3, 0.6))
    captured = _captured(0, (0.3, 0.6))
    # The Waveform View previews the waveforms it shows at once.
    np.testing.assert_array_equal(_waveform_previewed(wv), np.intersect1d(waveform_ids, captured))
    # The other views wait for its count of every spike of the cluster.
    assert wv._capture.state == 'pending'
    assert wv.spikes_in_split_boxes(feature_ids) is None
    _assert_no_preview(fv, av)
    _count_step(wv)
    assert wv._capture.state == 'scanning'
    _assert_no_preview(fv, av)

    # The count tests the spikes in batches of 50, in order: the other views show the spikes
    # found so far among those they show.
    for n_batches in range(1, 5):
        _count_step(wv)
        found = captured[captured < 50 * n_batches]
        np.testing.assert_array_equal(
            fv._split_preview_spike_ids, np.intersect1d(feature_ids, found)
        )
        np.testing.assert_array_equal(
            av._split_preview_spike_ids, np.intersect1d(amplitude_ids, found)
        )

    _finish_count(wv)
    np.testing.assert_array_equal(
        fv._split_preview_spike_ids, np.intersect1d(feature_ids, captured)
    )
    np.testing.assert_array_equal(
        av._split_preview_spike_ids, np.intersect1d(amplitude_ids, captured)
    )
    assert len(fv._split_preview_spike_ids) and len(av._split_preview_spike_ids)
    assert not fv.split_preview_visual._hidden
    assert fv.split_preview_visual.n_vertices == 16 * len(fv._split_preview_spike_ids)
    assert not av.split_preview_visual._hidden
    assert av.split_preview_visual.n_vertices == len(av._split_preview_spike_ids)
    # The Waveform View keeps its own preview of the boxes.
    np.testing.assert_array_equal(_waveform_previewed(wv), np.intersect1d(waveform_ids, captured))

    # The preview shows, in every view, the spikes that the split takes.
    previewed = [fv._split_preview_spike_ids, av._split_preview_spike_ids]
    split = wv.on_request_split()
    np.testing.assert_array_equal(split, captured)
    for spike_ids, displayed in zip(previewed, (feature_ids, amplitude_ids)):
        np.testing.assert_array_equal(np.intersect1d(displayed, split), spike_ids)
    # The split clears the boxes, and so the preview.
    assert not wv.split_boxes
    _assert_no_preview(fv, av, wv)

    for v in (fv, av, wv):
        v.close()


def test_split_box_preview_is_sent_at_most_every_interval_while_counting(qtbot, gui):
    fv, wv = _attach(qtbot, gui, _feature_view(), _waveform_view())
    wv.split_preview_publish_interval = 3600
    feature_ids = _feature_spike_ids(0)
    captured = _captured(0, (0.3, 0.6))
    first = np.intersect1d(feature_ids, captured[captured < 50])
    every = np.intersect1d(feature_ids, captured)
    assert 0 < len(first) < len(every)

    wv.add_split_box(_peak_box(0.3, 0.6))
    _count_step(wv)
    # The spikes found in the first batch are shown at once...
    _count_step(wv)
    np.testing.assert_array_equal(fv._split_preview_spike_ids, first)
    # ...but those of the next batches only after the interval...
    _count_step(wv)
    _count_step(wv)
    np.testing.assert_array_equal(fv._split_preview_spike_ids, first)
    # ...or at the end of the count.
    _finish_count(wv)
    np.testing.assert_array_equal(fv._split_preview_spike_ids, every)

    for v in (fv, wv):
        v.close()


def test_split_box_preview_follows_the_boxes(qtbot, gui):
    fv, av, wv = _attach(qtbot, gui, _feature_view(), _amplitude_view(), _waveform_view())
    feature_ids = _feature_spike_ids(0)
    amplitude_ids = _amplitude_spike_ids(0)
    wv.add_split_box(_peak_box(0.3, 0.6))
    _finish_count(wv)
    np.testing.assert_array_equal(
        fv._split_preview_spike_ids, np.intersect1d(feature_ids, _captured(0, (0.3, 0.6)))
    )

    # A change of the boxes stops the preview of the previous count until the next one ends.
    wv.add_split_box(_peak_box(0.4, 1.0))
    _assert_no_preview(fv, av)
    assert wv.spikes_in_split_boxes(feature_ids) is None
    _finish_count(wv)
    both = _captured(0, (0.3, 0.6), (0.4, 1.0))
    assert len(both)
    np.testing.assert_array_equal(fv._split_preview_spike_ids, np.intersect1d(feature_ids, both))
    np.testing.assert_array_equal(
        np.flatnonzero(wv.spikes_in_split_boxes(np.arange(N_SPIKES))), both
    )

    # Without boxes, there is nothing to preview.
    wv.remove_split_box(1)
    _finish_count(wv)
    assert len(fv._split_preview_spike_ids)
    wv.remove_split_box(0)
    _assert_no_preview(fv, av, wv)

    # A lasso clears the boxes and their preview, and a box clears the lasso and its preview.
    wv.add_split_box(_peak_box(0.3, 0.6))
    _finish_count(wv)
    _feature_lasso(qtbot, fv, SQUARE)
    assert not wv.split_boxes
    np.testing.assert_array_equal(
        av._split_preview_spike_ids, _in_feature_lasso(fv, amplitude_ids)
    )
    wv.add_split_box(_peak_box(0.3, 0.6))
    assert fv.canvas.lasso.count == 0
    _assert_no_preview(fv, av)
    _finish_count(wv)
    np.testing.assert_array_equal(
        av._split_preview_spike_ids, np.intersect1d(amplitude_ids, _captured(0, (0.3, 0.6)))
    )

    # A new selection clears the boxes and their preview.
    for v in (fv, av, wv):
        v.on_select(cluster_ids=[1])
    _assert_no_preview(fv, av, wv)
    wv.add_split_box(_peak_box(0.3, 0.6))
    _finish_count(wv)
    np.testing.assert_array_equal(
        fv._split_preview_spike_ids,
        np.intersect1d(_feature_spike_ids(1), _captured(1, (0.3, 0.6))),
    )
    assert len(fv._split_preview_spike_ids)

    # Closing the Waveform View stops its preview.
    wv.close()
    _assert_no_preview(fv, av)
    for v in (fv, av):
        v.close()


def test_lasso_draws_the_waveforms_of_the_encircled_spikes(qtbot, gui):
    """The Waveform View draws the waveforms of the spikes inside the lasso of another view,
    those it does not display included."""
    loads = []
    fv, av, wv = _attach(
        qtbot, gui, _feature_view(), _amplitude_view(), _waveform_view(loads=loads)
    )
    waveform_ids = _waveform_spike_ids(0)
    wv.split_preview_batch_size = 10

    # The Feature View shows even spikes and the Waveform View odd spikes: the waveforms of
    # the spikes inside the lasso of the Feature View are all loaded to be drawn.
    _feature_lasso(qtbot, fv, SQUARE)
    _load_preview_waveforms(wv)
    encircled = _in_feature_lasso(fv, _feature_spike_ids(0))
    assert len(encircled) > 10
    np.testing.assert_array_equal(_drawn_preview_waveforms(wv), encircled)
    for drawn in wv._preview_waves:
        expected = _spike_waveforms(drawn.spike_ids).astype(np.float32)
        np.testing.assert_array_equal(drawn.data, expected)
    visual = wv.split_preview_waveform_visual
    assert not visual._hidden
    assert visual.n_vertices == len(encircled) * 2 * N_SAMPLES
    # They are loaded in batches, and each only once as the lasso grows point by point.
    loaded = sum(loads, [])
    assert max(len(batch) for batch in loads) <= 10
    assert len(loaded) == len(set(loaded))
    assert set(encircled) <= set(loaded)

    # At most `split_preview_max_spikes` are drawn, evenly spread.
    n_loads = len(loads)
    wv.split_preview_max_spikes = 5
    wv._update_split_preview()
    assert not wv._preview_wave_timer.isActive()
    np.testing.assert_array_equal(_drawn_preview_waveforms(wv), _evenly_spaced(encircled, 5))
    assert len(loads) == n_loads
    wv.split_preview_max_spikes = 1000
    wv._update_split_preview()

    # The waveforms follow the selection, which clears the lasso.
    for v in (fv, av, wv):
        v.on_select(cluster_ids=[1])
    assert not wv._preview_waves
    _feature_lasso(qtbot, fv, SQUARE)
    _load_preview_waveforms(wv)
    encircled = _in_feature_lasso(fv, _feature_spike_ids(1))
    np.testing.assert_array_equal(_drawn_preview_waveforms(wv), encircled)
    assert [key[0] for key in wv._preview_wave_cache] == [1]
    for v in (fv, av, wv):
        v.on_select(cluster_ids=[0])

    # A lasso of the Amplitude View: the spikes it shows inside its lasso that the Waveform
    # View does not show are drawn, and the shown ones are recolored.
    _amplitude_lasso(qtbot, av, [(2.0, 0.2), (8.0, 0.2), (8.0, 0.8), (2.0, 0.8)])
    assert fv.canvas.lasso.count == 0
    _load_preview_waveforms(wv)
    encircled = _in_amplitude_lasso(av, _amplitude_spike_ids(0))
    shown = _in_amplitude_lasso(av, waveform_ids)
    assert len(shown)
    np.testing.assert_array_equal(_drawn_preview_waveforms(wv), np.setdiff1d(encircled, shown))
    np.testing.assert_array_equal(_waveform_previewed(wv), shown)

    # The waveforms are hidden with the lasso.
    _clear_lasso(qtbot, av)
    assert not wv._preview_waves
    assert visual._hidden
    assert not wv._preview_wave_timer.isActive()

    for v in (fv, av, wv):
        v.close()
