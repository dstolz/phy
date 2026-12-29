"""Test the selection of clusters from the trace view of the GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import emit
from pytest import fixture

from phy.cluster.views import FeatureView, TraceView, WaveformView
from phy.plot.tests import mouse_click, mouse_drag, mouse_move

from .test_base import MyControllerFull, _mock_controller

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


@fixture
def controller(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    gui = controller.create_gui(do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()
    controller.gui = gui
    yield controller
    gui.close()
    controller.close()


def _views(controller):
    views = [controller.gui.list_views(cls)[0] for cls in (TraceView, WaveformView, FeatureView)]
    for view in views:
        view._dock_visible = True
        view.hover_delay = 0
    views[1].waveforms_type = 'waveforms'
    return views


def _select(qtbot, controller, cluster_ids):
    controller.supervisor.select(cluster_ids)
    controller.supervisor.block()
    qtbot.wait(50)


def _find_spike(trace, exclude=()):
    """A mouse position over a spike of a cluster outside `exclude`, and this spike."""
    w, h = trace.canvas.get_size()
    for x in range(5, w - 5, 3):
        for y in range(5, h - 5, 3):
            found = trace._spike_at((x, y))
            if found is not None and found.cluster_id not in exclude:
                return (x, y), found
    raise AssertionError('No spike in the trace view.')


def test_hover_and_click_in_the_trace_view(qtbot, controller):
    trace, waveform, feature = _views(controller)
    supervisor = controller.supervisor
    _select(qtbot, controller, [2])
    trace.go_to(controller.model.spike_times[len(controller.model.spike_times) // 2])

    # Hovering a spike of a cluster that is not selected highlights it in the other views, and
    # does not change the selection.
    pos, h = _find_spike(trace, exclude=[2])
    assert supervisor.clustering.spike_clusters[h.spike_id] == h.cluster_id
    mouse_move(qtbot, trace.canvas, pos)
    assert waveform._linked_hover.spike_id == h.spike_id
    assert feature._linked_hover_spike_id == h.spike_id
    assert supervisor.selected == [2]

    # Clicking it selects its cluster. The spike is still highlighted in the views that have
    # plotted the new selection.
    mouse_click(qtbot, trace.canvas, pos)
    supervisor.block()
    qtbot.waitUntil(lambda: supervisor.selected == [h.cluster_id])
    qtbot.waitUntil(lambda: waveform.cluster_ids == [h.cluster_id])
    qtbot.waitUntil(lambda: getattr(waveform._linked_hover, 'spike_id', None) == h.spike_id)
    assert not waveform.hover_visual._hidden
    assert feature._linked_hover_spike_id == h.spike_id
    assert controller.selection['spike_ids'] == [h.spike_id]

    # After hovering a spike in another view, the clicked one is highlighted again.
    other = int(np.flatnonzero(supervisor.clustering.spike_clusters == 5)[0])
    trace.go_to_hovered_spike = False
    emit('spike_hovered', feature, spike_id=other)
    assert waveform._linked_hover.spike_id == other
    assert trace._highlighted_spike().spike_id == other
    emit('spike_hovered', feature, spike_id=None)
    qtbot.waitUntil(lambda: getattr(waveform._linked_hover, 'spike_id', None) == h.spike_id)
    assert trace._highlighted_spike().spike_id == h.spike_id

    # Another selection ends the highlight.
    _select(qtbot, controller, [next(c for c in (2, 5) if c != h.cluster_id)])
    assert trace.clicked_spike_id is None
    assert waveform._linked_hover is None
    assert feature._linked_hover_spike_id is None


def test_select_several_clusters_in_the_trace_view(qtbot, controller):
    trace, waveform, _ = _views(controller)
    supervisor = controller.supervisor
    _select(qtbot, controller, [2])
    trace.go_to(controller.model.spike_times[len(controller.model.spike_times) // 2])

    pos, h = _find_spike(trace, exclude=[2])
    mouse_click(qtbot, trace.canvas, pos, modifiers=('Control', 'Shift'))
    supervisor.block()
    qtbot.waitUntil(lambda: supervisor.selected == [2, h.cluster_id])
    qtbot.waitUntil(lambda: getattr(waveform._linked_hover, 'spike_id', None) == h.spike_id)

    # A box over the whole view.
    _, expected = trace._spikes_in_box(np.array([[-1.0, -1.0], [1.0, 1.0]]))
    assert len(expected) > 2
    w, height = trace.canvas.get_size()
    mouse_drag(qtbot, trace.canvas, (0, 0), (w, height), modifiers=('Control',))
    supervisor.block()
    qtbot.waitUntil(lambda: sorted(supervisor.selected) == expected)
    assert trace.clicked_spike_id is None


def test_trace_view_selection_during_a_merge_preview(qtbot, controller):
    """The merged cluster of a preview does not exist: its clusters are selected instead."""
    supervisor = controller.supervisor
    to = supervisor.clustering.preview_merge([2, 5])
    assert controller._existing_clusters([to, 6]) == [2, 5, 6]
    supervisor.clustering.end_merge_preview()
    assert controller._existing_clusters([2, 6]) == [2, 6]


def test_trace_view_uses_the_live_clusters(qtbot, controller):
    trace, _, _ = _views(controller)
    merged = controller.supervisor.clustering.merge([5, 6]).added[0]
    spikes = trace.all_spikes(0, controller.model.duration)
    assert merged in spikes.spike_clusters
    assert not np.isin(spikes.spike_clusters, [5, 6]).any()


def test_trace_view_selection_during_a_split_preview(qtbot, controller):
    """The units that a split would make do not exist: their cluster is selected instead."""
    trace, _, _ = _views(controller)
    supervisor = controller.supervisor
    clustering = supervisor.clustering
    trace.go_to(controller.model.spike_times[len(controller.model.spike_times) // 2])
    box = np.array([[-1.0, -1.0], [1.0, 1.0]])
    _, expected = trace._spikes_in_box(box)
    cluster_id = expected[0]
    _select(qtbot, controller, [cluster_id])
    spike_ids = clustering.spikes_per_cluster[cluster_id]
    assert len(spike_ids) >= 2
    units = clustering.preview_units(spike_ids, np.arange(len(spike_ids)) % 2)
    assert clustering.displayed_spike_clusters(spike_ids[:1])[0] in units
    assert trace._spikes_in_box(box)[1] == expected

    w, height = trace.canvas.get_size()
    mouse_drag(qtbot, trace.canvas, (0, 0), (w, height), modifiers=('Control',))
    supervisor.block()
    qtbot.waitUntil(lambda: sorted(supervisor.selected) == expected)
