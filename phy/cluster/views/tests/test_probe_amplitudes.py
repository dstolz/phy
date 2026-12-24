"""Test the marker sizes of the probe view."""

import numpy as np
from phylib.utils.geometry import staggered_positions
from pytest import approx, fixture

from ..probe import ProbeView

_AMPLITUDES = {
    0: ([1, 2, 3], [100.0, 50.0, 1.0]),
    1: ([2, 3], [200.0, 100.0]),
    2: None,
}


@fixture
def make_view(qtbot):
    views = []

    def make(**kwargs):
        view = ProbeView(
            positions=staggered_positions(8),
            best_channels=lambda cluster_id: [1, 2, 3],
            **kwargs,
        )
        views.append(view)
        return view

    yield make
    for view in views:
        view.canvas.close()


def _drawn(view):
    """Return the sizes given to the visual, from a call of `on_select()`."""
    calls = []
    set_data = view.cluster_visual.set_data
    view.cluster_visual.set_data = lambda **kwargs: (calls.append(kwargs), set_data(**kwargs))
    return calls


def test_probe_sizes_follow_amplitudes(make_view):
    view = make_view(channel_amplitudes=_AMPLITUDES.get)
    largest, smallest = view.max_amplitude_marker_size, view.min_amplitude_marker_size

    # Proportional to the amplitude, with a minimum.
    assert view._get_clu_sizes([0]).tolist() == approx([largest, largest / 2, smallest])

    # One scale for all clusters. Channels are in increasing order, then clusters. Cluster 1 has
    # no amplitude on channel 1.
    assert view._get_clu_sizes([0, 1]).tolist() == approx(
        [largest / 2, smallest, largest / 4, largest, smallest, largest / 2]
    )


def test_probe_sizes_without_amplitudes(make_view):
    # No function, a cluster without waveforms, and null or invalid amplitudes.
    assert set(make_view()._get_clu_sizes([0])) == {ProbeView.selected_marker_size}
    view = make_view(channel_amplitudes=_AMPLITUDES.get)
    assert set(view._get_clu_sizes([2])) == {view.selected_marker_size}
    for value in (0, np.nan):
        view = make_view(channel_amplitudes=lambda cluster_id, v=value: ([1, 2, 3], [v] * 3))
        assert set(view._get_clu_sizes([0])) == {view.selected_marker_size}


def test_probe_sizes_keep_scale_in_preview(make_view):
    view = make_view(channel_amplitudes=_AMPLITUDES.get)
    view.on_select(cluster_ids=[0, 1])
    before = view._get_clu_sizes([0, 1])[::2]
    view.preview_clusters([0])
    assert view.cluster_ids == [0]
    assert view._get_clu_sizes([0]).tolist() == approx(before.tolist())


def test_probe_draws_largest_markers_first(make_view):
    view = make_view(channel_amplitudes=_AMPLITUDES.get)
    calls = _drawn(view)
    view.on_select(cluster_ids=[0, 1])
    drawn = calls[-1]
    assert np.all(np.diff(drawn['size']) <= 0)
    # Every marker keeps its own position.
    pos, _ = view._get_clu_positions([0, 1])
    sizes = view._get_clu_sizes([0, 1])
    expected = sorted((*p, s) for p, s in zip(pos.tolist(), sizes.tolist()))
    actual = sorted((*p, s) for p, s in zip(drawn['pos'].tolist(), drawn['size'].tolist()))
    assert actual == expected


def test_probe_clusters_on_channel_are_evenly_spaced(make_view):
    view = make_view()
    pos, _ = view._get_clu_positions([0, 1, 2])
    x = pos[:3, 0]
    assert np.diff(x) == approx(0.025 * (view.data_bounds[2] - view.data_bounds[0]))
    assert x.mean() == approx(view.positions[1, 0])
