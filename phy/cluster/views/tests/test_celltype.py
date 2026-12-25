"""Test the Cell Type Scatter View, and the lazily computed axes of the Cluster Scatter View."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch, connect, unconnect

from phy.plot.tests import mouse_click, mouse_move

from ..celltype import CellTypeScatterView
from ..cluscatter import ClusterScatterView
from . import _point_to_window, _stop_and_close

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# Cluster 3 has no waveform shape.
DURATIONS = {0: 0.25, 1: 0.3, 2: 0.6, 3: np.nan, 4: 0.75}
RATES = {0: 40.0, 1: 0.1, 2: 5.0, 3: 2.0, 4: 1.0}
GROUPS = {0: 'good', 1: 'mua', 2: 'good', 3: 'good', 4: None}
LABELS = {
    'trough_to_peak_ms': 'trough-to-peak (ms)',
    'half_width_ms': 'half-width (ms)',
    'fr': 'firing rate (spk/s)',
}


def _info(cluster_id):
    c = int(cluster_id)
    return Bunch(fr=RATES[c], amp=10.0 * (c + 1), n_spikes=100 * (c + 1), group=GROUPS[c])


class _Metrics:
    """Waveform-shape metrics that count how often they are computed."""

    def __init__(self):
        self.calls = {'trough_to_peak_ms': 0, 'half_width_ms': 0}

    def trough_to_peak_ms(self, cluster_id):
        self.calls['trough_to_peak_ms'] += 1
        return DURATIONS[int(cluster_id)]

    def half_width_ms(self, cluster_id):
        self.calls['half_width_ms'] += 1
        return 0.5 * DURATIONS[int(cluster_id)]

    @property
    def functions(self):
        return {
            'trough_to_peak_ms': self.trough_to_peak_ms,
            'half_width_ms': self.half_width_ms,
        }


def _view(qtbot, gui, cls, metrics, **kwargs):
    cluster_ids = np.arange(5)
    v = cls(
        cluster_ids=cluster_ids,
        cluster_info=_info,
        extra_metrics=metrics.functions,
        field_labels=LABELS,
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
    v.show_waveform_on_hover = False
    v.show()
    with qtbot.waitExposed(v.canvas):
        v.attach(gui)
    v.plot()
    return v


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_cell_type_scatter_view_preset(qtbot, gui):
    metrics = _Metrics()
    v = _view(qtbot, gui, CellTypeScatterView, metrics)
    try:
        assert v.name == 'CellTypeScatterView'
        assert (v.x_axis, v.y_axis) == ('trough_to_peak_ms', 'fr')
        assert v.y_axis_log_scale and not v.x_axis_log_scale
        # Trough-to-peak in ms against log10 of the firing rate.
        valid = np.array([True, True, True, False, True])
        np.testing.assert_array_equal(v.marker_valid, valid)
        np.testing.assert_allclose(v.marker_positions[valid, 0], [0.25, 0.3, 0.6, 0.75])
        np.testing.assert_allclose(
            v.marker_positions[valid, 1], np.log10([40.0, 0.1, 5.0, 1.0])
        )
        assert v.axis_label('x_axis') == 'trough-to-peak (ms)'
        assert v.axis_label('y_axis') == 'log10 firing rate (spk/s)'
        assert 'x: trough-to-peak (ms). y: log10 firing rate (spk/s).' in v.status

        # The cluster without a waveform shape is not drawn, and is counted.
        assert v.n_hidden_clusters == 1
        assert v.marker_colors[3, 3] == 0
        assert '1 of 5 clusters have no value: not shown.' in v.status
        x0, y0, x1, y1 = v.data_bounds
        assert x0 < 0.25 and x1 > 0.75
        assert np.isfinite(v.data_bounds).all()

        # The half-width is offered, and only computed once an axis shows it.
        assert 'half_width_ms' in v.fields
        assert metrics.calls['half_width_ms'] == 0
        v.actions.get('Change y_axis to half_width_ms').trigger()
        assert metrics.calls['half_width_ms'] > 0
        assert v.y_axis == 'half_width_ms'
        assert v.axis_label('y_axis') == 'log10 half-width (ms)'

        # A change of color scheme, then the preset again.
        v.color_scheme = 'blank'
        v.actions.get('Toggle log scale for y_axis').trigger()
        assert not v.y_axis_log_scale
        v.actions.get('reset_to_cell_type_preset').trigger()
        assert (v.x_axis, v.y_axis, v.size) == ('trough_to_peak_ms', 'fr', 'amp')
        assert v.y_axis_log_scale
        assert v.actions.get('Toggle log scale for y_axis').isChecked()
        assert v.color_scheme == 'cluster_group'
        np.testing.assert_allclose(
            v.marker_positions[valid, 1], np.log10([40.0, 0.1, 5.0, 1.0])
        )
    finally:
        _stop_and_close(qtbot, v)


def test_cell_type_scatter_view_guide_line(qtbot, gui):
    v = _view(qtbot, gui, CellTypeScatterView, _Metrics())
    try:
        # No guide line by default, and no cluster is ever labelled.
        assert v.guide_line_ms == 0
        assert v.guide_visual._hidden
        assert 'Guide line' not in v.status

        v.set_guide_line('0.4')
        assert v.guide_line_ms == 0.4
        assert not v.guide_visual._hidden
        assert 'Guide line at 0.4 ms.' in v.status

        # The line is only drawn on a trough-to-peak axis.
        v.set_x_axis('half_width_ms')
        assert v.guide_visual._hidden
        assert 'Guide line' not in v.status
        v.set_x_axis('trough_to_peak_ms')
        assert not v.guide_visual._hidden

        for wrong in ('abc', -1, np.nan):
            v.set_guide_line(wrong)
            assert v.guide_line_ms == 0.4
        v.set_guide_line(0)
        assert v.guide_visual._hidden
        v.set_guide_line(0.35)
    finally:
        _stop_and_close(qtbot, v)
    assert gui.state['CellTypeScatterView'].guide_line_ms == 0.35

    v = _view(qtbot, gui, CellTypeScatterView, _Metrics())
    try:
        assert v.guide_line_ms == 0.35
        assert not v.guide_visual._hidden
    finally:
        _stop_and_close(qtbot, v)


def test_cluster_scatter_view_extra_metrics_and_missing_values(qtbot, gui):
    metrics = _Metrics()
    v = _view(
        qtbot,
        gui,
        ClusterScatterView,
        metrics,
        bindings={'x_axis': 'amp', 'y_axis': 'fr', 'size': 'n_spikes'},
    )
    selected = []
    highlighted = []

    @connect(sender=v)
    def on_request_select(sender, cluster_ids):
        selected.append(list(cluster_ids))

    @connect(sender=v)
    def on_highlight_clusters(sender, cluster_ids=()):
        highlighted.append(list(cluster_ids))

    def window(cluster_id):
        return _point_to_window(v, v.marker_positions[cluster_id])

    try:
        # The metrics are listed with the columns, and not computed until they are shown.
        assert v.fields[-2:] == ['trough_to_peak_ms', 'half_width_ms']
        assert metrics.calls == {'trough_to_peak_ms': 0, 'half_width_ms': 0}
        assert v.n_hidden_clusters == 0
        assert v.axis_label('x_axis') == 'amp'
        assert v.axis_label('y_axis') == 'firing rate (spk/s)'

        v.actions.get('Change x_axis to trough_to_peak_ms').trigger()
        assert metrics.calls['trough_to_peak_ms'] == 5
        assert metrics.calls['half_width_ms'] == 0
        assert v.n_hidden_clusters == 1
        assert v.axis_label('x_axis') == 'trough-to-peak (ms)'

        # The hidden cluster is in the middle of the view: it cannot be clicked, hovered or
        # caught by the lasso.
        hidden = _point_to_window(v, v.marker_positions[3])
        mouse_move(qtbot, v.canvas, hidden)
        assert v.hovered_cluster_id is None
        mouse_click(qtbot, v.canvas, pos=hidden, button='Left', modifiers=())
        assert selected and selected[-1] != [3]
        w, h = v.canvas.get_size()
        for x, y in ((2, 2), (w - 2, 2), (w - 2, h - 2), (2, h - 2)):
            mouse_click(qtbot, v.canvas, pos=(x, y), button='Left', modifiers=('Control',))
        assert sorted(selected[-1]) == [0, 1, 2, 4]

        # Hovering a marker describes the cluster with its values on the axes.
        mouse_move(qtbot, v.canvas, window(2))
        assert highlighted[-1] == [2]
        assert v.status.endswith(
            ' | cluster 2: good, amp 30, spikes 300, trough-to-peak (ms) 0.6, '
            'firing rate (spk/s) 5'
        )

        # A log axis is log10 for positive values, and says so when it is not.
        v.actions.get('Toggle log scale for y_axis').trigger()
        assert v.axis_label('y_axis') == 'log10 firing rate (spk/s)'
        np.testing.assert_allclose(v.marker_positions[0, 1], np.log10(40.0))
        v.cluster_info = lambda c: Bunch(_info(c), fr=RATES[int(c)] - 1.0)
        v.prepare_data()
        assert v.axis_label('y_axis') == 'log(1 + firing rate (spk/s) - min)'
        assert np.isfinite(v.marker_positions).all()

        # Without any value, nothing is drawn and nothing fails.
        v.extra_metrics['trough_to_peak_ms'] = lambda c: None
        v.prepare_data()
        v.plot()
        assert v.n_hidden_clusters == 5
        assert np.isfinite(v.data_bounds).all()
        mouse_click(qtbot, v.canvas, pos=(w / 2, h / 2), button='Left', modifiers=())
        mouse_move(qtbot, v.canvas, (w / 2, h / 2))
        assert v.hovered_cluster_id is None
    finally:
        unconnect(on_request_select)
        unconnect(on_highlight_clusters)
        _stop_and_close(qtbot, v)
