"""Regression tests of the views whose mouse positions depend on the layouts of `phy.plot`."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from numpy.testing import assert_allclose as ac
from phylib.io.mock import artificial_waveforms
from phylib.utils import Bunch, connect, unconnect

from phy.plot.tests import mouse_click, mouse_drag

from ..cluscatter import ClusterScatterView
from ..raster import RasterView
from ..separability import SeparabilityView
from ..waveform import WaveformView
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


def _to_window(canvas, x, y):
    """Window position of a point in NDC, before pan and zoom."""
    w, h = canvas.get_size()
    return (x + 1) * w / 2, (1 - y) * h / 2


def _shader_box(program, box):
    """Bottom and top of a box of the `Stacked` vertex shader, with the uniforms of a visual."""
    n = float(np.ravel(program['n_boxes'])[0])
    bottom = float(np.ravel(program['u_bottom_margin'])[0])
    if np.ravel(program['u_top_origin'])[0]:
        box = n - 1 - box
    height = 1.9 / n
    y0 = -1 + box / max(1.0, n - 1) * (2 - height)
    return tuple(y * (1 - bottom) + bottom for y in (y0, y0 + height))


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_raster_click_after_the_clusters_change(qtbot, gui):
    """Ctrl+click selects the cluster drawn there when the number of clusters changes."""
    n_clusters = 40
    spike_clusters = np.repeat(np.arange(n_clusters), 5)
    v = RasterView(np.linspace(0, 10, len(spike_clusters)), spike_clusters)
    v.show()
    v.attach(gui)

    clicked = []

    @connect(sender=v)
    def on_request_select(sender, cluster_ids):
        clicked.extend(cluster_ids)

    try:
        # All clusters, a filter, no filter, and a merge.
        for cluster_ids in (
            np.arange(n_clusters),
            np.arange(0, n_clusters, 4),
            np.arange(n_clusters),
            np.arange(n_clusters - 1),
        ):
            v.set_cluster_ids(cluster_ids)
            v.plot()
            clicked.clear()
            for i in range(len(cluster_ids)):
                y = np.mean(_shader_box(v.visual.program, i))
                pos = _to_window(v.canvas, 0.0, y)
                v.on_mouse_click(Bunch(pos=pos, modifiers=('Control',), button='Left'))
            np.testing.assert_array_equal(clicked, cluster_ids)
    finally:
        unconnect(on_request_select)
    _stop_and_close(qtbot, v)


def test_waveform_click_with_probe_and_waveform_scaling(qtbot, gui):
    """Ctrl+click selects the channel whose waveforms are drawn there."""
    n_channels, n_samples = 8, 20
    data = artificial_waveforms(5, n_samples, n_channels)
    v = WaveformView(
        waveforms=lambda cluster_id: Bunch(
            data=data,
            channel_ids=np.arange(n_channels),
            channel_positions=np.c_[np.arange(n_channels) % 2, np.arange(n_channels)],
        ),
        sample_rate=10000.0,
    )
    v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[0])

    clicked = []

    @connect(sender=v)
    def on_select_channel(sender, channel_id=None, button=None, key=None):
        clicked.append(channel_id)

    def _check():
        # The boxes of the vertex shader.
        program = v.waveform_visual.program
        center = 2 * np.asarray(program['u_box_pos']).reshape((-1, 2)) - 1
        center = center * np.ravel(program['u_layout_scaling'])
        clicked.clear()
        for x, y in center:
            pos = np.asarray(_to_window(v.canvas, x, y))
            v.on_mouse_click(Bunch(pos=pos, modifiers=('Control',), button='Left', key=None))
        assert clicked == list(v.channel_ids)
        half = np.ravel(program['u_box_size'])
        ac(v._channel_box_bounds(), np.c_[center - half, center + half], atol=1e-5)

    try:
        _check()
        for action, n in (
            (v.shrink_vertically, 6),
            (v.extend_vertically, 10),
            (v.increase, 10),
            (v.shrink_horizontally, 3),
        ):
            for _ in range(n):
                action()
            _check()
    finally:
        unconnect(on_select_channel)
    _stop_and_close(qtbot, v)


def test_separability_hover_is_the_bar_under_the_cursor(qtbot, gui):
    rng = np.random.default_rng(0)
    features = {c: rng.normal(loc=2 * c, size=(200, 4, 3)) for c in range(3)}

    def _features(cluster_ids, n_spikes=None, load_all=False, **kwargs):
        return Bunch(
            channel_ids=np.arange(4),
            channel_labels=[f'ch{i}' for i in range(4)],
            clusters=[
                Bunch(
                    cluster_id=c,
                    spike_ids=np.arange(200) + 200 * c,
                    data=features[c],
                    n_spikes=200,
                )
                for c in cluster_ids
            ],
        )

    v = SeparabilityView(features=_features)
    v.show()
    v.attach(gui)
    for cluster_ids in ([0, 1], [0, 1, 2]):
        v.on_select(cluster_ids=cluster_ids)
        assert len(v._panels) == len(cluster_ids) - 1
        program = v.text_visual.program
        right = float(np.ravel(program['u_right_margin'])[0])
        for box, panel in enumerate(v._panels):
            y0, y1 = _shader_box(program, box)
            for i in range(v.n_bins):
                x = -1 + (i + 0.5) / v.n_bins * (2 - 2 * right)
                for height in np.linspace(0.03, 0.97, 9):
                    pos = _to_window(v.canvas, x, y0 + height * (y1 - y0))
                    # The lower bar wins.
                    bars = [
                        (h.hist[i], k)
                        for k, h in enumerate(panel.histograms)
                        if h.hist[i] >= height * v._ylim
                    ]
                    expected = (box, min(bars)[1], i) if bars else None
                    assert v._hover_target(pos) == expected
    _stop_and_close(qtbot, v)


def test_cluster_scatter_quick_pan_does_not_select(qtbot, gui):
    rng = np.random.default_rng(0)
    info = {c: dict(zip(('x', 'y', 's'), rng.uniform(size=3))) for c in range(20)}
    v = ClusterScatterView(
        cluster_info=lambda cluster_id: info[cluster_id],
        bindings={'x_axis': 'x', 'y_axis': 'y', 'size': 's'},
    )
    v.show()
    v.attach(gui)
    v.set_cluster_ids(np.arange(20))
    v.plot()

    selected = []

    @connect(sender=v)
    def on_request_select(sender, cluster_ids):
        selected.append(cluster_ids)

    try:
        w, h = v.canvas.get_size()
        pan = list(v.canvas.panzoom.pan)
        mouse_drag(qtbot, v.canvas, (w * 0.3, h * 0.3), (w * 0.7, h * 0.5))
        assert v.canvas.panzoom.pan != pan
        assert not selected

        mouse_click(qtbot, v.canvas, (w / 2, h / 2))
        assert len(selected) == 1
    finally:
        unconnect(on_request_select)
    _stop_and_close(qtbot, v)


def test_cluster_scatter_field_name_outside_ascii(qtbot, gui):
    name = 'amp_\N{MICRO SIGN}V'
    v = ClusterScatterView(
        cluster_info=lambda cluster_id: {'x': cluster_id, name: 2.0 * cluster_id},
        bindings={'x_axis': 'x', 'y_axis': 'x', 'size': 'x'},
    )
    v.show()
    v.attach(gui)
    v.set_cluster_ids(np.arange(5))
    v.plot()
    v.set_x_axis(name)
    assert v.x_axis == name
    v.plot()
    _stop_and_close(qtbot, v)
