"""Regression tests for the Trace, Raster, Cluster Scatter and Feature views."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch, connect, unconnect

from phy.plot import NDC
from phy.plot.tests import mouse_click
from phy.plot.transform import Range

from ..cluscatter import ClusterScatterView
from ..feature import FeatureView
from ..raster import RasterView
from ..trace import TraceView
from . import _resize, _stop_and_close

# ------------------------------------------------------------------------------
# Trace view
# ------------------------------------------------------------------------------

SAMPLE_RATE = 30000.0


def _trace_view(spike_times=None, n_channels=2, duration=3600.0, waveforms=None):
    def traces(interval):
        # The samples of the traces are irrelevant here: do not allocate long intervals.
        return Bunch(
            data=np.random.rand(100, n_channels),
            waveforms=waveforms() if waveforms else [],
        )

    return TraceView(
        traces=traces,
        spike_times=lambda: spike_times,
        n_channels=n_channels,
        sample_rate=SAMPLE_RATE,
        duration=duration,
    )


def _n_samples(view):
    start, end = view.interval
    return int(round((end - start) * view.sample_rate))


def test_trace_interval_is_bounded(qtbot, gui):
    v = _trace_view(n_channels=384)

    # What an unbounded view would have saved for the dataset, and restores at the next start.
    start, end = v._restrict_interval((0.0, 3600.0))
    assert (end - start) * SAMPLE_RATE * 384 <= 2**24
    assert end - start >= v.interval_duration
    assert abs((start + end) / 2 - 1800) < 1e-3

    # Widening stops at the bound and does not load the traces again.
    v.max_interval_values = 30000 * 384
    v.attach(gui)
    for _ in range(20):
        v.widen()
    assert _n_samples(v) == 30000
    loads = []
    traces = v.traces
    v.traces = lambda interval: loads.append(interval) or traces(interval)
    v.widen()
    assert not loads
    v.narrow()
    assert _n_samples(v) < 30000

    _stop_and_close(qtbot, v)


def test_trace_interval_can_always_widen_and_scroll(qtbot, gui):
    v = _trace_view()
    v.attach(gui)
    for time in 3000.0 + np.arange(8) / SAMPLE_RATE:
        v.set_interval((time - 0.125, time + 0.125))
        for _ in range(45):
            v.narrow()
        assert _n_samples(v) >= 20
        interval = v.interval
        v.go_right()
        assert v.interval[0] > interval[0]
        v.go_left()
        v.go_left()
        assert v.interval[0] < interval[0]
        n = _n_samples(v)
        v.widen()
        assert _n_samples(v) > n

    # A few samples saved for the dataset by an earlier version.
    v.interval = (3000.0, 3000.0 + 4 / SAMPLE_RATE)
    assert _n_samples(v) == 20

    _stop_and_close(qtbot, v)


def _visit(view, action, n):
    out = []
    for _ in range(n):
        action()
        out.append(view.time)
    return np.array(out)


def test_trace_next_previous_spike(qtbot, gui):
    rng = np.random.default_rng(0)
    samples = np.sort(rng.choice(np.arange(30000, 3000000), 60, replace=False))
    spike_times = samples / SAMPLE_RATE
    v = _trace_view(spike_times=spike_times, duration=101.0)
    v.attach(gui)

    for resize in (None, v.widen, v.narrow, v.narrow):
        if resize:
            resize()
        v.go_to(spike_times[0])
        np.testing.assert_allclose(
            _visit(v, v.go_to_next_spike, 59), spike_times[1:], rtol=0, atol=1e-4
        )
        np.testing.assert_allclose(
            _visit(v, v.go_to_previous_spike, 59), spike_times[-2::-1], rtol=0, atol=1e-4
        )
        # Widening between two jumps does not lose the current spike.
        v.go_to(spike_times[10])
        v.widen()
        v.go_to_next_spike()
        assert abs(v.time - spike_times[11]) < 1e-4
        v.widen()
        v.go_to_previous_spike()
        assert abs(v.time - spike_times[10]) < 1e-4
        v.narrow()
        v.narrow()

    # From a time between two spikes, the next spike is the first one after it.
    v.go_to((spike_times[20] + spike_times[21]) / 2)
    v.go_to_next_spike()
    assert abs(v.time - spike_times[21]) < 1e-4

    _stop_and_close(qtbot, v)


def test_trace_next_previous_spike_at_the_start(qtbot, gui):
    # The display center is clipped: it is after these spikes.
    spike_times = np.array([0.01, 0.02, 0.03, 10.0])
    v = _trace_view(spike_times=spike_times, duration=100.0)
    v.attach(gui)
    v.go_to(spike_times[-1])
    assert _visit(v, v.go_to_next_spike, 4).tolist() == [0.125, 0.125, 0.125, 10.0]
    v.on_select(cluster_ids=[0])
    v.go_to(spike_times[-1])
    for expected in (spike_times[2], spike_times[1], spike_times[0], spike_times[3]):
        v.go_to_previous_spike()
        assert v._jump_spike_time == expected

    # Changing the duration at the start does not lose the current spike either.
    for resize in (v.widen, v.narrow):
        v.go_to(spike_times[-1])
        v.go_to_next_spike()
        resize()
        v.go_to_next_spike()
        assert v._jump_spike_time == spike_times[1]
        resize()
        v.go_to_previous_spike()
        assert v._jump_spike_time == spike_times[0]

    _stop_and_close(qtbot, v)


def test_trace_forgets_spikes_no_longer_displayed(qtbot, gui):
    shown = []

    def waveforms():
        return [
            Bunch(
                data=np.zeros((10, 1)),
                channel_ids=np.array([0]),
                start_time=10.0 + 0.01 * spike_id,
                spike_id=spike_id,
                spike_cluster=cluster_id,
                select_index=0,
            )
            for spike_id, cluster_id in shown
        ]

    v = _trace_view(duration=100.0, waveforms=waveforms)
    v.attach(gui)
    shown[:] = [(1, 5), (2, 5)]
    v.go_to(10.0)
    shown[:] = [(3, 7)]
    v.on_select(cluster_ids=[7])
    assert [w[1] for w in v._waveform_times] == [3]
    v.on_select(cluster_ids=[7])
    assert [w[1] for w in v._waveform_times] == [3]

    _stop_and_close(qtbot, v)


# ------------------------------------------------------------------------------
# Raster view
# ------------------------------------------------------------------------------


class ClusterView:
    pass


class SimilarityView:
    pass


def test_raster_view_recolors_once_per_selection(qtbot, gui):
    spike_times = np.arange(100) / 10.0
    spike_clusters = np.arange(100) % 5
    v = RasterView(spike_times, spike_clusters, cluster_ids=np.arange(5))
    v.attach(gui)
    v.plot()

    uploads = []
    set_color = v.visual.set_color
    v.visual.set_color = lambda color: uploads.append(color) or set_color(color)

    def select(cluster_ids):
        # The senders of the `select` events that reach the view during one selection.
        for sender in (object(), ClusterView(), SimilarityView()):
            v.on_select(sender=sender, cluster_ids=cluster_ids)

    select([2])
    assert len(uploads) == 1
    select([3])
    assert len(uploads) == 2

    # The colors are uploaded again after the clusters are reordered.
    v.update_cluster_sort(np.arange(5)[::-1])
    v.update_color()
    assert len(uploads) == 3
    np.testing.assert_allclose(uploads[-1], v._get_cluster_color_table([3])[v._get_box_index()])

    _stop_and_close(qtbot, v)


# ------------------------------------------------------------------------------
# Feature view
# ------------------------------------------------------------------------------


def test_feature_view_cluster_without_features(qtbot, gui):
    rng = np.random.default_rng(0)

    def features(cluster_id=None, channel_ids=None, load_all=None):
        if cluster_id == 0:
            return Bunch()
        return Bunch(
            data=rng.random((20, 4, 3)),
            spike_ids=np.arange(20),
            channel_ids=channel_ids if channel_ids is not None else np.arange(4),
        )

    def time(cluster_id=None, load_all=None):
        if cluster_id == 0:
            return None
        return Bunch(data=np.linspace(0, 1, 20), lim=(0.0, 1.0))

    v = FeatureView(features=features, attributes={'time': time})
    v.attach(gui)
    v.on_select(cluster_ids=[0, 2])

    assert {cluster_id for cluster_id, _ in v._point_batches} == {None, 2}
    assert {p.cluster_id for p in v._hover_points} == {None, 2}
    # The color of the second selected cluster.
    batch = next(batch for cluster_id, batch in v._point_batches if cluster_id == 2)
    from ..feature import _get_point_color

    np.testing.assert_allclose(batch['color'], _get_point_color(1))

    _stop_and_close(qtbot, v)


# ------------------------------------------------------------------------------
# Cluster scatter view
# ------------------------------------------------------------------------------


def test_cluster_scatter_click_selects_hovered_marker(qtbot, gui):
    info = {0: (0.0, 0.0, 30.0), 1: (1.0, 1.0, 4.0), 2: (-1.0, -1.0, 4.0)}
    v = ClusterScatterView(
        cluster_ids=[0, 1, 2],
        cluster_info=lambda c: dict(zip(('x', 'y', 'size'), info[c])),
        bindings={'x_axis': 'x', 'y_axis': 'y', 'size': 'size'},
    )
    v.attach(gui)
    v.plot()
    _resize(qtbot, v, 200, 800)

    def pixel_of(cluster_id):
        ndc = Range(v.data_bounds, NDC).apply(v.marker_positions[cluster_id : cluster_id + 1])[0]
        w, h = v.canvas.get_size()
        position = (ndc + np.asarray(v.canvas.panzoom.pan)) * np.asarray(
            v.canvas.panzoom._zoom_aspect()
        )
        return np.array([(position[0] + 1) * w / 2, (1 - position[1]) * h / 2])

    # Cluster 1 is to the upper right of cluster 0. In this tall view, it is the nearest one in
    # normalized coordinates to a click on the right side of marker 0, not in pixels.
    center = pixel_of(0)
    radius = 0.5 * v.marker_sizes[0] * v._marker_size
    x0, y0, x1, y1 = v.data_bounds
    w, h = v.canvas.get_size()
    positions = v.marker_positions.copy()
    positions[1] = positions[0] + [
        (x1 - x0) * 0.9 * radius / w,
        (y1 - y0) * (radius + 4) / h,
    ]
    v.marker_positions = positions
    pos = center + [0.9 * radius, 0]
    assert v._hover_target(pos)[0] == 0

    selected = []

    @connect(sender=v)
    def on_request_select(sender, cluster_ids):
        selected.extend(cluster_ids)

    mouse_click(qtbot, v.canvas, pos=tuple(pos), button='Left')
    assert selected == [0]

    unconnect(on_request_select)
    _stop_and_close(qtbot, v)
