"""Test how the Waveform View shows the units that the seeds of the Feature View propose."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from phylib.utils import Bunch, connect, unconnect
from phylib.utils.geometry import staggered_positions

from phy.utils.color import selected_cluster_color

from ..waveform import WaveformView

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

N_SPIKES, N_SAMPLES, N_CHANNELS = 30, 10, 2
UNITS = Bunch(
    cluster_ids=[1],
    to=[2, 3],
    counts=[400, 50],
    colors=[selected_cluster_color(k, 1.0) for k in range(2)],
)


def _waveforms(cluster_id):
    """Flat waveforms, whose value is the spike id."""
    spike_ids = np.arange(N_SPIKES) + 100 * cluster_id
    data = np.ones((N_SPIKES, N_SAMPLES, N_CHANNELS)) * spike_ids[:, np.newaxis, np.newaxis]
    return Bunch(
        data=data,
        spike_ids=spike_ids,
        channel_ids=np.arange(N_CHANNELS),
        channel_positions=staggered_positions(N_CHANNELS),
    )


def _one_waveform(cluster_id):
    bunch = _waveforms(cluster_id)
    bunch.data = bunch.data[:1]
    bunch.pop('spike_ids')
    return bunch


@pytest.fixture
def view(qtbot, gui):
    v = WaveformView(
        waveforms={'waveforms': _waveforms, 'mean': _one_waveform, 'templates': _one_waveform},
        sample_rate=10000.0,
    )
    v.show()
    qtbot.waitForWindowShown(v.canvas)
    v.attach(gui)
    # Keep the data of the waveforms.
    v.batches = []
    add_batch_data = v.waveform_visual.add_batch_data

    def keep(**kwargs):
        v.batches.append(kwargs)
        add_batch_data(**kwargs)

    v.waveform_visual.add_batch_data = keep
    yield v
    if not v._closed:
        v.close()


def _show_units(v, units=UNITS):
    v.unit_preview = units
    v.batches.clear()
    v.on_select_threaded(None, list(units.to) if units else [1])


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_overlapping_units_are_mixed(qtbot, view):
    """None of the units hides the other ones."""
    view.overlap = True
    _show_units(view)
    (batch,) = view.batches
    assert len(batch['y']) == 2 * N_SPIKES * N_CHANNELS
    _, y0, _, y1 = view.data_bounds
    spike_ids = np.round([(y[0] + 1) / 2 * (y1 - y0) + y0 for y in batch['y']]).astype(int)
    units = spike_ids // 100
    # Every waveform on every channel, in the color of its unit.
    assert sorted(spike_ids) == sorted(
        N_CHANNELS * [s for c in (2, 3) for s in _waveforms(c).spike_ids]
    )
    for k, c in enumerate((2, 3)):
        colors = np.asarray(batch['color'])[units == c]
        np.testing.assert_allclose(colors[:, :3], [selected_cluster_color(k)[:3]] * len(colors))
    # The last waveforms, drawn over the others, are of both units.
    assert 0.3 < np.mean(units[-30:] == 2) < 0.7
    # The channel of every point.
    np.testing.assert_array_equal(np.bincount(np.asarray(batch['box_index']).ravel()), 600)
    for name in ('mean', 'templates'):
        view.waveforms_type = name
        view.plot()


def test_units_side_by_side_and_clusters_are_not_mixed(qtbot, view):
    view.overlap = False
    _show_units(view)
    assert len(view.batches) == 2
    view.overlap = True
    _show_units(view, None)
    assert len(view.batches) == 1
    view.batches.clear()
    view.on_select_threaded(None, [2, 3])
    assert len(view.batches) == 2


def test_units_in_the_status_bar(qtbot, view):
    _show_units(view)
    assert view.dock.status.startswith('split preview: 2 + 3; waveforms')
    assert 'rgb(7, 145, 251)' in view.dock._status.text()
    view.waveforms_type = 'templates'
    view.update_status()
    assert 'show the mean waveforms' in view.dock._status.toolTip()
    _show_units(view, None)
    assert view.dock.status.startswith('templates')
    assert 'mean' not in view.dock.status


def test_split_box_on_the_cluster_of_the_units(qtbot, view):
    """Starting a box leaves the preview: a box is drawn on the waveforms of one cluster."""
    left = []

    def on_split_selection_activated(sender):
        # Like the Feature View and the supervisor.
        left.append(sender)
        _show_units(view, None)

    connect(on_split_selection_activated)
    try:
        event = Bunch(button='Left', modifiers=('Alt',), pos=(100, 100))
        view.waveforms_type = 'mean'
        _show_units(view)
        view.on_mouse_press(event)
        # There are no boxes on the mean waveforms: the seeds stay.
        assert not left and view._split_box_drag is None
        view.waveforms_type = 'waveforms'
        # The units of several clusters: the box has no cluster to be drawn on.
        _show_units(view, Bunch(UNITS, cluster_ids=[0, 1]))
        view.on_mouse_press(event)
        assert not left and view._split_box_drag is None
        _show_units(view)
        view.on_mouse_press(event)
        assert left == [view] and list(view.cluster_ids) == [1]
        assert view._split_box_drag is not None
    finally:
        unconnect(on_split_selection_activated)
