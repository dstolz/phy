"""Test the color schemes that highlight some of the clusters only."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect
from pytest import mark

from phy.plot.tests import mouse_click, mouse_drag

from ..cluscatter import ClusterScatterView
from ..raster import RasterView
from ..template import TemplateView
from . import _stop_and_close
from .test_trace_select import SPIKE_CLUSTERS, _window, view  # noqa: F401

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _add_scheme(v, good):
    v.add_color_scheme(
        lambda c: int(c in good),
        name='good_only',
        colormap='cluster_group',
        categorical=True,
        cluster_filter=lambda c: c in good,
    )


def _record_selections(v):
    selected = []

    @connect(event='request_select', sender=v)
    def on_request_select(sender, cluster_ids):
        selected.append(cluster_ids)

    @connect(event='select_more', sender=v)
    def on_select_more(sender, cluster_ids):
        selected.append(cluster_ids)

    return selected, (on_request_select, on_select_more)


def test_color_scheme_menu_text(qtbot, gui):
    v = RasterView(np.arange(5), np.arange(5))
    _add_scheme(v, {1})
    v.show()
    v.attach(gui)
    # The items show the scheme only, but keep their names and snippets.
    menu = v.actions.add_view_submenu('Change color scheme')
    assert [a.text() for a in menu.actions()] == ['Blank', 'Good only']
    action = v.actions.get('Change color scheme to good_only')
    assert action.text() == 'Good only'
    assert v.actions._aliases['change_color_scheme_to_good_only'] == action.objectName()
    action.trigger()
    assert v.color_scheme == 'good_only'
    _stop_and_close(qtbot, v)


def test_trace_view_color_filter(qtbot, view):  # noqa: F811
    v, events = view, view.events
    get_traces = v.traces

    def get_all_traces(interval):
        out = get_traces(interval)
        if v.show_all_spikes:
            w = out.waveforms[0]
            times = {2: 1.10, 4: 1.20, 5: 1.20}
            for spike_id, t in times.items():
                c = int(SPIKE_CLUSTERS[spike_id])
                channel_ids, _ = v.cluster_channels(c)
                start_time = t - 5 * v.dt
                out.waveforms.append(
                    Bunch(
                        w,
                        channel_ids=channel_ids,
                        start_time=start_time,
                        spike_id=spike_id,
                        spike_cluster=c,
                        select_index=None,
                    )
                )
        return out

    v.traces = get_all_traces
    good = {7}
    _add_scheme(v, good)
    box = (_window(v, 1.01, 0), _window(v, 1.24, 7))
    ctrl, ctrl_shift = ('Control',), ('Control', 'Shift')

    # The scheme colors nothing while only the selected spikes are shown.
    v.color_scheme = 'good_only'
    mouse_click(qtbot, v.canvas, _window(v, 1.10, 3), modifiers=ctrl)
    assert events.pop() == [('select_spike', 3, 2, 4)]

    # Only the spikes of the selected cluster 2 and of the good cluster 7 are colored.
    v.toggle_highlighted_spikes(True)
    assert {w.spike_cluster for w in v._displayed_waveforms} == {2, 4, 7}
    assert {w.spike_cluster for w in v._drawn_waveforms()} == {2, 7}

    # The box and Ctrl+click leave out the other clusters, even the selected one.
    mouse_drag(qtbot, v.canvas, *box, modifiers=ctrl)
    assert events.pop() == [('request_select', [7])]
    mouse_drag(qtbot, v.canvas, *box, modifiers=ctrl_shift)
    assert events.pop() == [('select_more', [7])]
    for modifiers in (ctrl, ctrl_shift):
        mouse_click(qtbot, v.canvas, _window(v, 1.10, 3), modifiers=modifiers)
        mouse_click(qtbot, v.canvas, _window(v, 1.05, 1), modifiers=modifiers)
        assert events.pop() == []
    mouse_click(qtbot, v.canvas, _window(v, 1.20, 6), modifiers=ctrl)
    assert events.pop() == [('select_spike', 6, 5, 7)]

    # A click without Ctrl still selects any cluster.
    mouse_click(qtbot, v.canvas, _window(v, 1.10, 3))
    assert events.pop() == [('select_spike', 3, 2, 4)]

    # A cluster becomes good.
    good.add(4)
    v.on_cluster_filter_changed()
    assert {w.spike_cluster for w in v._drawn_waveforms()} == {2, 4, 7}
    mouse_drag(qtbot, v.canvas, *box, modifiers=ctrl)
    assert events.pop() == [('request_select', [4, 7])]

    # No spike to draw, as waveforms and as blocks.
    good.clear()
    for w in v._displayed_waveforms:
        w.select_index = None
    for blocks in (True, False):
        v.toggle_spike_blocks(blocks)
        assert v.waveform_visual._hidden and v.spike_block_visual._hidden
    mouse_drag(qtbot, v.canvas, *box, modifiers=ctrl)
    assert events.pop() == []

    # Another scheme.
    v.color_scheme = 'blank'
    assert not v.waveform_visual._hidden
    mouse_drag(qtbot, v.canvas, *box, modifiers=ctrl)
    assert events.pop() == [('request_select', [2, 4, 7])]


def _raster_view():
    return RasterView(np.arange(4), np.arange(4))


def _template_view():
    def get_templates(cluster_ids):
        t = np.sin(np.linspace(0, 6, 30))[:, np.newaxis]
        return {c: Bunch(template=t, channel_ids=np.array([0])) for c in cluster_ids}

    return TemplateView(templates=get_templates, channel_ids=np.arange(1))


@mark.parametrize('create', [_raster_view, _template_view])
def test_global_view_color_filter(qtbot, gui, create):
    v = create()
    _add_scheme(v, {0})
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.set_cluster_ids(np.arange(4))
    v.plot()
    selected, callbacks = _record_selections(v)
    w, h = v.canvas.get_size()
    # The first and last clusters.
    if create is _raster_view:
        first, last = (w / 2, 1), (w / 2, h - 2)
    else:
        first, last = (1, h / 2), (w - 2, h / 2)

    mouse_click(qtbot, v.canvas, pos=last, modifiers=('Control',))
    assert selected == [[3]]
    v.color_scheme = 'good_only'
    for modifiers in (('Control',), ('Control', 'Shift')):
        selected.clear()
        mouse_click(qtbot, v.canvas, pos=last, modifiers=modifiers)
        assert selected == []
        mouse_click(qtbot, v.canvas, pos=first, modifiers=modifiers)
        assert selected == [[0]]

    unconnect(*callbacks)
    _stop_and_close(qtbot, v)


def test_cluster_scatter_view_color_filter(qtbot, gui):
    info = {c: Bunch(x=float(c), y=float(c), size=1.0) for c in range(5)}
    v = ClusterScatterView(
        cluster_info=lambda c: info[c],
        cluster_ids=np.arange(5),
        bindings=Bunch({'x_axis': 'x', 'y_axis': 'y', 'size': 'size'}),
    )
    good = {1, 3}
    _add_scheme(v, good)
    v.show()
    with qtbot.waitExposed(v.canvas):
        v.plot()
    v.attach(gui)
    selected, callbacks = _record_selections(v)

    def lasso():
        selected.clear()
        v.canvas.lasso.clear()
        for pos in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            v.canvas.lasso.add(pos)
        emit('lasso_updated', v.canvas, v.canvas.lasso.polygon)
        return selected[-1:]

    assert lasso() == [[0, 1, 2, 3, 4]]
    v.color_scheme = 'good_only'
    assert lasso() == [[1, 3]]
    good.clear()
    assert lasso() == []

    unconnect(*callbacks)
    _stop_and_close(qtbot, v)
