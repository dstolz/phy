"""Test views."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from numpy.random import RandomState
from phylib.utils import Bunch, connect, emit

from phy.plot.tests import mouse_click, mouse_move

from ..cluscatter import ClusterScatterView
from . import _point_to_window, _stop_and_close

# ------------------------------------------------------------------------------
# Test cluster scatter view
# ------------------------------------------------------------------------------


def test_cluster_scatter_view_1(qtbot, tempdir, gui):
    n_clusters = 1000
    cluster_ids = np.arange(n_clusters)[2::3]

    class Supervisor:
        pass

    s = Supervisor()

    def cluster_info(cluster_id):
        np.random.seed(cluster_id)
        return Bunch(
            {
                'fet1': np.random.randn(),
                'fet2': np.random.randn(),
                'fet3': np.random.uniform(low=5, high=20),
            }
        )

    bindings = Bunch({'x_axis': 'fet1', 'y_axis': 'fet2', 'size': 'fet3'})

    v = ClusterScatterView(cluster_info=cluster_info, cluster_ids=cluster_ids, bindings=bindings)
    v.add_color_scheme(
        lambda cluster_id: RandomState(cluster_id).rand(),
        name='depth',
        colormap='linear',
        cluster_ids=cluster_ids,
    )
    v.show()
    with qtbot.waitExposed(v.canvas):
        v.plot()
    v.color_scheme = 'depth'
    v.attach(gui)

    @connect(sender=v)
    def on_request_select(sender, cluster_ids):
        v.on_select(sender, cluster_ids)

    @connect(sender=v)
    def on_select_more(sender, cluster_ids):
        v.on_select(sender, list(np.concatenate((v.cluster_ids, cluster_ids))))

    v.on_select(s, list(cluster_ids[1::50]))

    up = Bunch(all_cluster_ids=cluster_ids[3::20])
    emit('cluster', s, up)

    v.on_select(s, list(cluster_ids[3::40]))

    v.actions.change_x_axis_to_fet1()
    v.set_x_axis('fet1')
    v.set_y_axis('fet2')
    v.set_size('fet3')

    v.actions.get('Toggle log scale for x_axis').trigger()
    v.actions.get('Toggle log scale for y_axis').trigger()
    v.actions.get('Toggle log scale for size').trigger()

    v.increase_marker_size()
    assert v.status

    # Simulate cluster selection.
    _clicked = []

    w, h = v.canvas.get_size()

    @connect(sender=v)  # noqa
    def on_request_select(sender, cluster_ids):  # noqa
        _clicked.append(cluster_ids)

    @connect(sender=v)  # noqa
    def on_select_more(sender, cluster_ids):  # noqa
        _clicked.append(cluster_ids)

    mouse_click(qtbot, v.canvas, pos=(w / 2, h / 2), button='Left', modifiers=())
    assert len(_clicked) == 1

    mouse_click(qtbot, v.canvas, pos=(w / 2, h / 2), button='Left', modifiers=('Shift',))
    assert len(_clicked) == 2

    mouse_click(qtbot, v.canvas, pos=(w * 0.3, h * 0.3), button='Left', modifiers=('Control',))
    mouse_click(qtbot, v.canvas, pos=(w * 0.7, h * 0.3), button='Left', modifiers=('Control',))
    mouse_click(qtbot, v.canvas, pos=(w * 0.7, h * 0.7), button='Left', modifiers=('Control',))
    mouse_click(qtbot, v.canvas, pos=(w * 0.3, h * 0.7), button='Left', modifiers=('Control',))

    assert len(v.cluster_ids) >= 1

    _stop_and_close(qtbot, v)


def test_cluster_scatter_view_shows_the_waveform_under_the_cursor(qtbot, gui):
    # Clusters 0 and 4 set the bounds; 1, 2 and 3 are inside, well apart.
    positions = {0: (0, 0), 1: (1, 1), 2: (2, 3), 3: (3, 2), 4: (4, 4)}
    cluster_ids = np.arange(5)
    info = {c: Bunch(x=float(x), y=float(y), size=1.0) for c, (x, y) in positions.items()}
    requested = []

    def hover_waveform(cluster_id):
        requested.append(cluster_id)
        return Bunch(
            data=np.sin(np.linspace(0, 2 * np.pi, 30))[np.newaxis, :, np.newaxis],
            channel_ids=np.array([5]),
            channel_positions=np.zeros((1, 2)),
            cluster_id=cluster_id,
            label='template',
        )

    v = ClusterScatterView(
        cluster_info=lambda c: info[c],
        cluster_ids=cluster_ids,
        bindings=Bunch({'x_axis': 'x', 'y_axis': 'y', 'size': 'size'}),
    )
    v.hover_waveform = hover_waveform
    v.hover_delay = 0
    v.show()
    with qtbot.waitExposed(v.canvas):
        v.plot()
    v.attach(gui)

    def hover(cluster_id, offset=(0, 0)):
        x, y = _point_to_window(v, positions[cluster_id])
        mouse_move(qtbot, v.canvas, (x + offset[0], y + offset[1]))

    def shown():
        return v._hover_popup is not None and v._hover_popup.isVisible()

    try:
        # The popup is on by default; turned off, hovering loads nothing.
        assert v.show_waveform_on_hover
        v.toggle_waveform_on_hover(False)
        hover(2)
        assert not requested
        assert not shown()

        v.toggle_waveform_on_hover(True)
        hover(2)
        assert requested == [2]
        assert shown()
        # The cluster is not repeated in the title.
        assert v._hover_popup.title == 'cluster 2 · template · ch 5'
        i = list(v.all_cluster_ids).index(2)
        assert v._hover_popup.color == tuple(v.marker_colors[i][:3]) + (1.0,)

        hover(2, offset=(1, -1))
        assert requested == [2]
        hover(3)
        assert requested == [2, 3]
        assert shown()

        # Between the markers.
        x1, y1 = _point_to_window(v, positions[1])
        x2, y2 = _point_to_window(v, positions[2])
        mouse_move(qtbot, v.canvas, (0.5 * (x1 + x2), 0.5 * (y1 + y2)))
        assert not shown()

        # The markers grow with the marker size, and so does the hovered area.
        far = (v.marker_sizes[i] * v.marker_size / 2) + v.hover_distance + 2
        hover(2, offset=(far, 0))
        assert not shown()
        v.marker_size = 3 * v.marker_size
        hover(2, offset=(far, 0))
        assert shown()
    finally:
        _stop_and_close(qtbot, v)


def test_cluster_scatter_view_waveform_on_hover_menu(qtbot, gui):
    """The popup is on by default, its view menu item stands apart, and turning it off is
    remembered when the view is opened again."""
    info = {c: Bunch(x=float(c), y=float(c), size=1.0) for c in range(3)}

    def open_view():
        v = ClusterScatterView(
            cluster_info=lambda c: info[c],
            cluster_ids=np.arange(3),
            bindings=Bunch({'x_axis': 'x', 'y_axis': 'y', 'size': 'size'}),
        )
        v.hover_waveform = lambda cluster_id: None
        v.show()
        with qtbot.waitExposed(v.canvas):
            v.plot()
        v.attach(gui)
        assert v.name == 'ClusterScatterView'
        return v

    v = open_view()
    try:
        action = v.actions.get('toggle_waveform_on_hover')
        assert v.show_waveform_on_hover
        assert action.isCheckable() and action.isChecked()

        # The item is in the view menu, with a separator after it, so that it is not read as
        # one of the axis actions that follow.
        v._organize_menu_actions()
        items = v.dock._menu.actions()
        assert action in items
        assert items[items.index(action) + 1].isSeparator()

        action.trigger()
        assert not v.show_waveform_on_hover
    finally:
        _stop_and_close(qtbot, v)
    assert gui.state['ClusterScatterView'].show_waveform_on_hover is False

    v = open_view()
    try:
        assert not v.show_waveform_on_hover
        assert not v.actions.get('toggle_waveform_on_hover').isChecked()
    finally:
        _stop_and_close(qtbot, v)
