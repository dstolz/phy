"""Test the Separability View."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect
from pytest import approx

from phy.plot.tests import mouse_move

from ..separability import SeparabilityView
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Synthetic clusters
# ------------------------------------------------------------------------------

N_PER_CLUSTER = 2000
N_CHANNELS = 6
N_PCS = 3
# Cluster 1 is 4 standard deviations from cluster 0 on one feature; cluster 2 is another sample
# of the distribution of cluster 0; cluster 3 has features on other channels; cluster 4 has 5
# spikes.
SHIFTS = {0: 0.0, 1: 4.0, 2: 0.0, 3: 0.0, 4: 0.0}
CHANNELS = {0: (0, 1, 2, 3), 1: (0, 1, 2, 3), 2: (0, 1, 2, 3), 3: (4, 5), 4: (0, 1, 2, 3)}
N_SPIKES = {0: N_PER_CLUSTER, 1: N_PER_CLUSTER, 2: N_PER_CLUSTER, 3: N_PER_CLUSTER, 4: 5}


def _cluster_features(cluster_id):
    """All the features of a cluster, `(n_spikes, N_CHANNELS, N_PCS)`, NaN on the channels
    without features."""
    rng = np.random.default_rng(cluster_id)
    data = np.full((N_SPIKES[cluster_id], N_CHANNELS, N_PCS), np.nan)
    channels = list(CHANNELS[cluster_id])
    data[:, channels] = rng.normal(size=(N_SPIKES[cluster_id], len(channels), N_PCS))
    data[:, channels[0], 0] += SHIFTS[cluster_id]
    return data


def _spike_ids(cluster_id):
    return np.arange(N_SPIKES[cluster_id]) + N_PER_CLUSTER * cluster_id


def _sample(n_available, n):
    n = min(n, n_available)
    return (np.arange(n) * n_available) // max(1, n)


class _Data:
    """The functions of a controller, counting their calls."""

    def __init__(self, neighbors=(1,)):
        self.neighbors = list(neighbors)
        self.n_calls = 0
        self.n_other_calls = 0

    def features(self, cluster_ids, n_spikes):
        self.n_calls += 1
        clusters = []
        for cluster_id in cluster_ids:
            index = _sample(N_SPIKES[cluster_id], n_spikes)
            clusters.append(
                Bunch(
                    cluster_id=cluster_id,
                    spike_ids=_spike_ids(cluster_id)[index],
                    data=_cluster_features(cluster_id)[index],
                    n_spikes=N_SPIKES[cluster_id],
                )
            )
        return Bunch(
            channel_ids=np.arange(N_CHANNELS),
            channel_labels=[f'ch{i}' for i in range(N_CHANNELS)],
            clusters=clusters,
        )

    def other_features(self, cluster_id, channel_ids, n_spikes):
        self.n_other_calls += 1
        neighbors = [c for c in self.neighbors if c != cluster_id]
        if not neighbors:
            return None
        n_total = sum(N_SPIKES[c] for c in neighbors)
        data = [
            _cluster_features(c)[_sample(N_SPIKES[c], n_spikes * N_SPIKES[c] // n_total)]
            for c in neighbors
        ]
        data = np.concatenate(data)[:, np.asarray(channel_ids)]
        return Bunch(data=data, n_spikes=n_total, n_clusters=len(neighbors))


def _view(gui, data=None, **kwargs):
    data = data or _Data()
    v = SeparabilityView(features=data.features, other_features=data.other_features, **kwargs)
    v.attach(gui)
    return v


class _Source:
    """Another view of the GUI with a split selection."""

    def __init__(self, gui):
        self.gui = gui


def _box_point_to_window(v, box, x, y):
    """Pixel position of the point `(x, y)`, in the coordinates of the histograms, of a
    subplot."""
    x_min, x_max = v._x_bounds
    local = np.array([[2 * (x - x_min) / (x_max - x_min) - 1, 2 * y / v._ylim - 1]])
    ndc = np.asarray(v.canvas.stacked.map(local, box=box), dtype=np.float64).ravel()[:2]
    panzoom = v.canvas.panzoom
    position = (ndc + np.asarray(panzoom.pan)) * np.asarray(panzoom._zoom_aspect())
    w, h = v.canvas.get_size()
    return ((position[0] + 1) * w / 2.0, (1 - position[1]) * h / 2.0)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_separability_view_compares_two_clusters(qtbot, gui):
    v = _view(gui)
    v.on_select(cluster_ids=[])
    assert not v._panels
    assert v.status == ''

    v.on_select(cluster_ids=[0, 1])
    assert len(v._panels) == 1
    panel = v._panels[0]
    assert panel.kind == 'pair'
    s = panel.separability
    assert s.d_prime == approx(4.0, abs=0.3)
    assert s.misclassified == approx(0.023, abs=0.015)
    assert (s.n_a, s.n_b, s.n_dims) == (1000, 1000, 4 * N_PCS)
    assert panel.lines[0].startswith("0 vs 1: d' ")
    assert panel.lines[0].endswith('% misclassified')
    assert panel.lines[1] == '1,000 + 1,000 sampled spikes, 4 channels: ch0, ch1, ch2, ch3'
    assert [h.cluster_id for h in panel.histograms] == [0, 1]
    # Densities: every histogram has an area of 1.
    bin_size = (v._x_bounds[1] - v._x_bounds[0]) / v.n_bins
    for histogram in panel.histograms:
        assert histogram.hist.sum() * bin_size == approx(1)
    # The two humps are on either side of the midpoint.
    centers = v._x_bounds[0] + (np.arange(v.n_bins) + 0.5) * bin_size
    assert (
        centers[np.argmax(panel.histograms[0].hist)]
        < 0
        < centers[np.argmax(panel.histograms[1].hist)]
    )
    assert panel.vlines == (0.0,)
    assert v.canvas.stacked.n_boxes == 1
    assert not any(vis._hidden for vis in (*v.hist_visuals, v.line_visual, v.text_visual))
    status = v.status
    assert status.startswith("0 vs 1: d' ")
    assert '(1,000 + 1,000 sampled spikes)' in status
    assert status.endswith('sampled spikes; relative values (sorter PC features)')

    # Two samples of one distribution are one lump.
    v.on_select(cluster_ids=[0, 2])
    s = v._panels[0].separability
    assert s.d_prime < 0.3
    assert s.misclassified > 0.4

    _stop_and_close(qtbot, v)


def test_separability_view_compares_the_first_cluster_with_the_others(qtbot, gui):
    data = _Data()
    v = _view(gui, data)
    v.on_select(cluster_ids=[0, 1, 2, 3, 4])
    # One call loads all clusters.
    assert data.n_calls == 1
    assert data.n_other_calls == 0
    assert [p.kind for p in v._panels] == ['pair', 'pair', 'message', 'message']
    assert v.canvas.stacked.n_boxes == 4
    # No value is made up when the clusters cannot be compared.
    assert v._panels[2].lines == ['0 vs 3: no shared channels with features']
    assert v._panels[3].lines == [
        '0 vs 4: too few spikes with features (1,000 and 5, at least 10 each)'
    ]
    assert not v._panels[2].histograms
    assert ' | +3 more | ' in v.status

    _stop_and_close(qtbot, v)


def test_separability_view_isolation_of_one_cluster(qtbot, gui):
    data = _Data(neighbors=(1, 2))
    v = _view(gui, data)
    v.on_select(cluster_ids=[1])
    assert data.n_other_calls == 1
    panel = v._panels[0]
    assert panel.kind == 'isolation'
    isolation = panel.isolation
    assert (isolation.n_own, isolation.n_other) == (1000, N_PER_CLUSTER)
    assert (isolation.n_own_total, isolation.n_other_total) == (N_PER_CLUSTER, N_PER_CLUSTER)
    assert isolation.n_dims == 4 * N_PCS
    assert isolation.isolation_distance > 12
    assert 0 < isolation.l_ratio < 0.5
    assert 0.8 < isolation.nn_hit_rate <= 1
    assert panel.lines[0].startswith('1: isolation distance ')
    assert ', L-ratio ' in panel.lines[0] and ', NN hit rate ' in panel.lines[0]
    assert panel.lines[1] == '1,000 of 2,000 own and 2,000 of 2,000 other spikes in 1 cluster'
    assert panel.lines[2] == (
        '4 channels: ch0, ch1, ch2, ch3; NN from 1,000 own, 1,000 other spikes'
    )
    # The other spikes first, the own spikes over them; a line at the isolation distance.
    assert [h.cluster_id for h in panel.histograms] == [None, 1]
    assert panel.vlines == (approx(np.log10(isolation.isolation_distance)),)
    assert 'Mahalanobis' in panel.x_label

    # Counts estimated for all spikes rather than densities.
    v.toggle_normalize(False)
    assert not v.normalize
    own = v._panels[0].histograms[1]
    assert own.hist.sum() == approx(N_PER_CLUSTER)
    assert v.y_label == 'spikes per bin (estimated)'

    _stop_and_close(qtbot, v)


def test_separability_view_isolation_without_other_spikes(qtbot, gui):
    v = _view(gui, _Data(neighbors=()))
    v.on_select(cluster_ids=[0])
    panel = v._panels[0]
    isolation = panel.isolation
    assert isolation.n_other == 0
    assert isolation.isolation_distance is None and isolation.l_ratio is None
    # No number is shown for what could not be computed.
    assert panel.lines[0] == '0: isolation distance n/a, L-ratio n/a, NN hit rate n/a'
    assert 'no other spikes' in panel.lines[1]
    assert panel.vlines == ()

    # Too few spikes.
    v.on_select(cluster_ids=[4])
    assert v._panels[0].kind == 'message'
    assert v._panels[0].lines[0].startswith('4: too few spikes with features (5, at least ')

    _stop_and_close(qtbot, v)


def test_separability_view_settings(qtbot, gui):
    data = _Data()
    v = _view(gui, data)
    v.on_select(cluster_ids=[0, 1])
    assert data.n_calls == 1

    v.set_n_bins(20)
    assert len(v._panels[0].histograms[0].hist) == 20
    # The bins do not load the features again.
    assert data.n_calls == 1

    v.set_n_spikes(200)
    assert data.n_calls == 2
    assert v._panels[0].separability.n_a == 200
    v.set_n_spikes(1)
    assert v.n_spikes == 20

    v.set_n_channels(2)
    assert v._panels[0].separability.n_dims == 2 * N_PCS
    assert v._panels[0].lines[1].endswith('2 channels: ch0, ch1')

    state = v.state
    assert (state.n_spikes, state.n_bins, state.n_channels, state.normalize) == (20, 20, 2, True)
    names = set(v.actions._actions_dict)
    assert {
        'Set number of sampled spikes per cluster',
        'Set number of histogram bins',
        'Set number of channels compared',
        'Normalize histograms',
        'View settings',
    } <= names
    assert v.actions._aliases['sepn'] == 'Set number of sampled spikes per cluster'

    _stop_and_close(qtbot, v)


def test_separability_view_previews_a_split_selection(qtbot, gui):
    data = _Data(neighbors=(1,))
    v = _view(gui, data)
    v.on_select(cluster_ids=[0])
    assert v._panels[0].kind == 'isolation'
    isolation_panel = v._panels[0]
    source = _Source(gui)
    features = _cluster_features(0)

    # The other view would split off the spikes with a large first feature.
    def contains(spike_ids):
        return features[np.asarray(spike_ids) % N_PER_CLUSTER, 0, 0] > 0.5

    emit('split_preview_changed', source, contains=contains)
    sampled = v._loaded.clusters[0].spike_ids
    np.testing.assert_array_equal(v._split_preview_spike_ids, sampled[contains(sampled)])
    panel = v._panels[0]
    assert panel.kind == 'pair'
    assert panel.lines[0].startswith("0: split off vs kept: d' ")
    s = panel.separability
    assert s.n_b == contains(sampled).sum()
    assert s.n_a + s.n_b == len(sampled)
    # Cutting a Gaussian in two gives two groups that hardly overlap on that feature.
    assert s.d_prime > 2
    assert [h.label for h in panel.histograms] == ['kept in cluster 0', 'split off']
    assert panel.histograms[1].color[:3] == v.split_preview_color[:3]
    assert [h.cluster_id for h in panel.histograms] == [0, None]
    # The numbers of spikes of the whole cluster on each side.
    assert sum(h.n_total for h in panel.histograms) == N_PER_CLUSTER
    # The features and the isolation are not computed again.
    assert data.n_calls == 1 and data.n_other_calls == 1

    # A view of another GUI is ignored.
    emit('split_preview_changed', _Source(None), contains=lambda ids: np.ones(len(ids), bool))
    assert v._panels[0].kind == 'pair'

    emit('split_preview_changed', source, contains=None)
    assert not len(v._split_preview_spike_ids)
    assert v._panels[0] is isolation_panel
    assert data.n_other_calls == 1

    # With two clusters, the view keeps comparing them.
    v.on_select(cluster_ids=[0, 1])
    emit('split_preview_changed', source, contains=contains)
    assert v._panels[0].lines[0].startswith('0 vs 1: ')
    emit('split_preview_changed', source, contains=None)

    _stop_and_close(qtbot, v)


def test_separability_view_previews_the_amplitude_threshold(qtbot, gui):
    features = _cluster_features(0)

    def spike_amplitudes(spike_ids, amplitudes_type, cluster_id):
        if amplitudes_type != 'template':
            return None
        return features[np.asarray(spike_ids) % N_PER_CLUSTER, 0, 0]

    v = _view(gui, spike_amplitudes=spike_amplitudes)
    v.on_select(cluster_ids=[0])
    amplitude_view = _Source(gui)

    def threshold(value, amplitudes_type='template'):
        emit(
            'amplitude_split_preview_changed',
            amplitude_view,
            cluster_id=0,
            amplitudes_type=amplitudes_type,
            threshold=value,
        )

    threshold(0.0)
    sampled = v._loaded.clusters[0].spike_ids
    below = features[sampled % N_PER_CLUSTER, 0, 0] < 0
    np.testing.assert_array_equal(v._split_preview_spike_ids, sampled[below])
    assert v._panels[0].kind == 'pair'
    assert v._panels[0].separability.n_b == below.sum()

    # No preview with amplitudes that cannot be computed.
    threshold(1.0, amplitudes_type='raw')
    assert not len(v._split_preview_spike_ids)
    assert v._panels[0].kind == 'isolation'
    threshold(0.0)
    assert v._panels[0].kind == 'pair'

    threshold(None)
    assert v._split_preview is None
    assert v._panels[0].kind == 'isolation'
    threshold(None)

    _stop_and_close(qtbot, v)


def test_separability_view_hover(qtbot, gui):
    v = _view(gui)
    v.canvas.resize(600, 400)
    v.on_select(cluster_ids=[0, 1])
    highlighted = []

    @connect(sender=v)
    def on_highlight_clusters(sender, cluster_ids=()):
        highlighted.append(list(cluster_ids))

    panel = v._panels[0]
    x_min, x_max = v._x_bounds
    bin_size = (x_max - x_min) / v.n_bins
    for k in (0, 1):
        i = int(np.argmax(panel.histograms[k].hist))
        x = x_min + (i + 0.5) * bin_size
        y = 0.5 * panel.histograms[k].hist[i]
        assert v._hover_target(_box_point_to_window(v, 0, x, y)) == (0, k, i)
        mouse_move(qtbot, v.canvas, _box_point_to_window(v, 0, x, y))
        assert v.hovered_cluster_ids == [k]
        assert highlighted[-1] == [k]
        assert f' | cluster {k} at ' in v.status
        assert 'cluster 0 ' in v.status and 'cluster 1 ' in v.status

    # Above the histograms.
    i = int(np.argmax(panel.histograms[0].hist))
    above = _box_point_to_window(v, 0, x_min + (i + 0.5) * bin_size, 0.95 * v._ylim)
    assert v._hover_target(above) is None
    mouse_move(qtbot, v.canvas, above)
    assert v.hovered_cluster_ids == []
    assert highlighted[-1] == []
    assert ' at ' not in v.status

    # A new selection ends the hover.
    v._set_hover((0, 1, 3))
    v.on_select(cluster_ids=[0])
    assert v._hover is None

    unconnect(on_highlight_clusters)
    _stop_and_close(qtbot, v)


def test_separability_view_without_features(qtbot, gui):
    v = SeparabilityView(features=lambda cluster_ids, n_spikes: None)
    v.attach(gui)
    v.on_select(cluster_ids=[0, 1])
    assert [p.lines for p in v._panels] == [['0: no features']]
    assert v.status.startswith('0: no features | ')
    _stop_and_close(qtbot, v)
