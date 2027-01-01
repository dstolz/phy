"""Test what the base classes of the views show after a failure, and the state that they keep
between selections and sessions."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
from functools import partial
from types import MappingProxyType
from unittest.mock import patch

import numpy as np
import pytest
from phylib.io.mock import artificial_waveforms
from phylib.utils import Bunch, connect, emit, unconnect

from phy.gui import GUI
from phy.gui.qt import QWidget
from phy.plot import base as plot_base
from phy.utils.color import selected_cluster_color

from ..base import ManualClusteringView
from ..cluscatter import ClusterScatterView
from ..raster import RasterView
from ..waveform import WaveformView

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


class Supervisor:
    """A sender of `select` events, which gives the clusters their colors."""

    def __init__(self, **color_indices):
        self.selection_color_indices = MappingProxyType(
            {int(c[1:]): index for c, index in color_indices.items()}
        )


def _drawn(view):
    """The visuals of the view that its canvas draws, without the axes. There is no OpenGL context
    on the offscreen platform: the calls are recorded."""
    drawn = []
    visuals = [v.visual for v in view.canvas.visuals]
    with patch.object(plot_base.gloo, 'clear'):
        for visual in visuals:
            visual.on_draw = partial(drawn.append, visual)
        view.canvas.paintGL()
        for visual in visuals:
            del visual.on_draw
    return [v.visual for v in view.canvas.visuals if v.clearable and v.visual in drawn]


# ------------------------------------------------------------------------------
# Colors of the selected clusters in the views of all clusters
# ------------------------------------------------------------------------------


def _raster_view():
    # Ten spikes in each of five clusters.
    spike_clusters = np.repeat(np.arange(5), 10)
    return RasterView(np.linspace(0, 10, 50), spike_clusters, cluster_ids=np.arange(5))


def test_all_cluster_view_keeps_the_color_slots(qtbot, gui):
    v = _raster_view()
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.plot()
    set_color = v.visual.set_color

    def record(color):
        v.last_color = color
        set_color(color)

    v.visual.set_color = record
    # As the controller does.
    connect(v.on_select)
    try:
        # Cluster 3 was in the middle of the selection, and was deselected.
        supervisor = Supervisor(c1=0, c4=2)
        emit('select', supervisor, [1, 4])

        def check():
            assert v.cluster_color_index(4, None) == 2
            np.testing.assert_allclose(
                v.last_color[v.spike_clusters == 4][0][:3], selected_cluster_color(2)[:3]
            )

        check()
        # The pointer rests on a cell of the Similarity Matrix, and leaves it.
        v.preview_clusters([4])
        check()
        v.preview_clusters([])
        check()
        np.testing.assert_allclose(
            v.last_color[v.spike_clusters == 1][0][:3], selected_cluster_color(0)[:3]
        )
    finally:
        unconnect(v.on_select)
        v.close()


# ------------------------------------------------------------------------------
# Color schemes
# ------------------------------------------------------------------------------


def _scatter_view():
    data = {c: {'fet1': float(c), 'fet2': float(c) ** 2, 'fet3': 1.0} for c in range(4)}
    return ClusterScatterView(
        cluster_ids=np.arange(4),
        cluster_info=lambda cluster_id: data[cluster_id],
        bindings={'x_axis': 'fet1', 'y_axis': 'fet2', 'size': 'fet3'},
    )


def _add_schemes(view):
    for name in ('random', 'depth'):
        view.add_color_scheme(
            lambda c: c, name=name, colormap='categorical', categorical=True, cluster_ids=range(4)
        )


def test_color_scheme_menu_keeps_the_selected_colors(qtbot, gui):
    v = _scatter_view()
    _add_schemes(v)
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.plot()
    colors = []
    set_color = v.visual.set_color
    v.visual.set_color = lambda color: (colors.append(np.array(color)), set_color(color))
    v.on_select_threaded(Supervisor(c2=0), [2])
    selected = colors[-1][2].copy()
    np.testing.assert_allclose(selected[:3], selected_cluster_color(0)[:3])

    v.actions.get('Change color scheme to depth').trigger()
    assert v.color_scheme == 'depth'
    np.testing.assert_allclose(colors[-1][2], selected)
    v.close()


def test_saved_color_scheme_is_set_when_it_is_added(qtbot):
    v = _scatter_view()
    v.set_state({'color_scheme': 'depth'})
    _add_schemes(v)
    assert v.color_scheme == 'depth'

    # A scheme chosen later is not replaced by one that a plugin adds.
    v.set_state({'color_scheme': 'missing'})
    v.next_color_scheme()
    current = v.color_scheme
    v.add_color_scheme(lambda c: c, name='missing', cluster_ids=range(4))
    assert v.color_scheme == current
    v.canvas.close()


# ------------------------------------------------------------------------------
# Waveforms
# ------------------------------------------------------------------------------

_N_CHANNELS = 4
_N_SAMPLES = 20


def _waveforms(n_spikes, scale=1.0):
    if not n_spikes:
        data = np.zeros((0, _N_SAMPLES, _N_CHANNELS))
    else:
        data = scale * artificial_waveforms(n_spikes, _N_SAMPLES, _N_CHANNELS)
    return Bunch(
        data=data,
        spike_ids=np.arange(n_spikes),
        channel_ids=np.arange(_N_CHANNELS),
        channel_positions=np.c_[np.zeros(_N_CHANNELS), 20.0 * np.arange(_N_CHANNELS)],
    )


# Cluster 1 has no spike among those with waveforms: its mean is NaN.
_WAVEFORMS = {0: _waveforms(10, 100.0), 1: _waveforms(0), 2: _waveforms(10, 50.0)}


def _mean_waveforms(cluster_id):
    bunch = Bunch(_WAVEFORMS[cluster_id])
    bunch.pop('spike_ids')
    bunch.data = (
        bunch.data.mean(axis=0, keepdims=True)
        if len(bunch.data)
        else np.full((1, _N_SAMPLES, _N_CHANNELS), np.nan)
    )
    return bunch


def _waveform_view(qtbot, gui, waveforms_type):
    v = WaveformView(
        waveforms={'waveforms': lambda c: Bunch(_WAVEFORMS[c]), 'mean_waveforms': _mean_waveforms},
        waveforms_type=waveforms_type,
        sample_rate=10000.0,
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    return v


@pytest.mark.parametrize('waveforms_type', ['waveforms', 'mean_waveforms'])
def test_cluster_without_waveforms_does_not_set_the_scale(qtbot, gui, waveforms_type):
    v = _waveform_view(qtbot, gui, waveforms_type)
    data = {c: v.waveforms[waveforms_type](c).data for c in _WAVEFORMS}

    v.on_select(cluster_ids=[1])
    assert np.isfinite(v.data_bounds).all()
    # A redraw of the displayed waveforms, as at every new selection.
    v.set_highlighted_spike_ids([0])
    v.set_highlighted_spike_ids()

    # The next cluster sets the scale, which then stays.
    v.on_select(cluster_ids=[0])
    bounds = list(v.data_bounds)
    assert bounds[3] == -bounds[1] == pytest.approx(np.abs(data[0]).max())
    for cluster_ids in ([1], [2], [1, 2]):
        v.on_select(cluster_ids=cluster_ids)
        assert v.data_bounds == bounds

    # A cluster without waveforms does not count in a selection that has some.
    v.data_bounds = None
    v.on_select(cluster_ids=[1, 2])
    assert v.data_bounds[3] == pytest.approx(np.abs(data[2]).max())
    v.close()


def test_cluster_without_waveforms_shows_none(qtbot, gui):
    v = _waveform_view(qtbot, gui, 'waveforms')
    v.on_select(cluster_ids=[0])
    assert v.waveform_visual in _drawn(v)
    # Not the waveforms of cluster 0.
    v.on_select(cluster_ids=[1])
    assert not {v.waveform_visual, v.line_visual, v.tick_visual}.intersection(_drawn(v))
    v.on_select(cluster_ids=[2])
    assert {v.waveform_visual, v.line_visual, v.tick_visual} <= set(_drawn(v))
    v.close()


# ------------------------------------------------------------------------------
# Failures
# ------------------------------------------------------------------------------


def test_failed_plot_is_reported_and_hides_the_previous_cluster(qtbot, gui, caplog):
    failing = {2}

    def get_waveforms(cluster_id):
        if cluster_id in failing:
            raise OSError('raw data file is not available')
        return Bunch(_WAVEFORMS[0])

    v = WaveformView(waveforms={'waveforms': get_waveforms}, sample_rate=10000.0)
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    supervisor = Supervisor(c1=0, c2=0, c3=0)
    emit('select', supervisor, [1])
    assert v.waveform_visual in _drawn(v)
    status = v.dock.status

    with caplog.at_level(logging.ERROR):
        emit('select', supervisor, [2])
    records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(records) == 1
    assert 'raw data file is not available' in records[0].getMessage()
    assert v.cluster_ids == [2]
    # The canvas does not show cluster 1 as if it were cluster 2, and the view says why.
    assert _drawn(v) == []
    assert '2' in v.dock.status and 'raw data file is not available' in v.dock.status

    # The next selection is shown as usual.
    emit('select', supervisor, [3])
    assert v.waveform_visual in _drawn(v)
    assert v.dock.status == status

    # So is the same selection, when the view plots it again itself.
    emit('select', supervisor, [2])
    assert _drawn(v) == []
    failing.clear()
    v.plot()
    assert v.waveform_visual in _drawn(v)
    assert v.dock.status == status
    v.close()


# ------------------------------------------------------------------------------
# Floating docks
# ------------------------------------------------------------------------------


class MyView(ManualClusteringView):
    pass


class PlainView(QWidget):
    pass


def test_floating_view_stays_floating_in_the_next_session(qtbot, tempdir):
    def create():
        gui = GUI(
            size=(800, 600),
            config_dir=tempdir,
            view_creator={'MyView': MyView, 'PlainView': PlainView},
            default_views=('MyView', 'PlainView'),
        )
        gui.set_default_actions()
        gui.create_views()
        gui.show()
        qtbot.wait(50)
        return gui, {v.name: v.dock for v in gui.views}

    gui, docks = create()
    assert not docks['MyView'].isFloating()
    docks['MyView'].setFloating(True)
    gui.close()

    gui, docks = create()
    assert docks['MyView'].isFloating() and not docks['PlainView'].isFloating()
    gui.close()
