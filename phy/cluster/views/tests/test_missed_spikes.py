"""Test the Missed Spikes View and the estimate of spikes missed by the detection threshold."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch, emit
from pytest import approx
from scipy.stats import norm

from ..missed_spikes import MissedSpikesView, estimate_missed_spikes, fit_truncated_gaussian
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Estimate
# ------------------------------------------------------------------------------


def _truncated_sample(mu, sigma, threshold, n=200_000, seed=0):
    x = np.random.default_rng(seed).normal(mu, sigma, n)
    return x[x >= threshold], int((x < threshold).sum())


def test_estimate_missed_spikes_recovers_the_missing_tail():
    detected, n_missed = _truncated_sample(10.0, 2.0, 8.0)
    estimate = estimate_missed_spikes(detected, threshold=8.0)
    assert estimate.fraction == approx(norm.cdf(-1.0), abs=0.005)
    assert estimate.mu == approx(10.0, abs=0.05)
    assert estimate.sigma == approx(2.0, abs=0.05)
    assert estimate.n_detected == len(detected)
    assert estimate.n_missed == approx(n_missed, rel=0.03)
    assert estimate.n_total == approx(estimate.n_detected + estimate.n_missed)
    assert estimate.reliable

    # By default, the threshold is the lowest amplitude.
    auto = estimate_missed_spikes(detected)
    assert auto.threshold == detected.min()
    assert auto.fraction == approx(estimate.fraction, abs=0.005)


def test_estimate_missed_spikes_of_a_sample():
    detected, _ = _truncated_sample(10.0, 2.0, 8.0)
    full = estimate_missed_spikes(detected, threshold=8.0)
    sample = detected[::10]
    estimate = estimate_missed_spikes(sample, threshold=8.0, n_spikes=len(detected))
    assert estimate.n_detected == len(detected)
    assert estimate.fraction == approx(full.fraction, abs=0.02)
    assert estimate.n_missed == approx(full.n_missed, rel=0.15)


def test_estimate_missed_spikes_ignores_amplitudes_below_the_threshold():
    detected, _ = _truncated_sample(10.0, 2.0, 6.0)
    amplitudes = np.r_[detected, np.nan, np.inf * -1]
    estimate = estimate_missed_spikes(amplitudes, threshold=8.0)
    assert estimate.n_detected == (detected >= 8.0).sum()
    assert estimate.fraction == approx(norm.cdf(-1.0), abs=0.005)


def test_estimate_missed_spikes_flags_a_mode_below_the_threshold():
    detected, _ = _truncated_sample(10.0, 3.0, 11.5)
    estimate = estimate_missed_spikes(detected, threshold=11.5)
    assert estimate.fraction > 0.5
    assert not estimate.reliable


def test_estimate_missed_spikes_without_enough_spikes():
    estimate = estimate_missed_spikes(np.arange(10.0))
    assert estimate.fraction is None
    assert estimate.n_missed is None
    assert estimate.n_detected == 10
    # No spread: no fit.
    assert estimate_missed_spikes(np.ones(100)).fraction is None
    assert fit_truncated_gaussian(np.ones(100), 1.0) is None
    assert estimate_missed_spikes([]).fraction is None


# ------------------------------------------------------------------------------
# View
# ------------------------------------------------------------------------------

# Cluster c has spikes 1000 * c to 1000 * c + 999, with amplitudes from a truncated Gaussian.
N_PER_CLUSTER = 1000


def _cluster_amplitudes(cluster_id):
    x = np.random.default_rng(cluster_id).normal(10.0, 2.0, 4 * N_PER_CLUSTER)
    return x[x >= 8.0][:N_PER_CLUSTER]


def _amplitudes(cluster_id):
    spike_ids = np.arange(N_PER_CLUSTER) + N_PER_CLUSTER * cluster_id
    # The view shows every other spike, as a sample of the cluster.
    return Bunch(
        spike_ids=spike_ids[::2],
        amplitudes=_cluster_amplitudes(cluster_id)[::2],
        n_spikes=N_PER_CLUSTER,
    )


def _spike_amplitudes(spike_ids, amplitudes_type, cluster_id):
    spike_ids = np.asarray(spike_ids)
    out = np.empty(len(spike_ids))
    for c in np.unique(spike_ids // N_PER_CLUSTER):
        sel = spike_ids // N_PER_CLUSTER == c
        out[sel] = _cluster_amplitudes(c)[spike_ids[sel] % N_PER_CLUSTER]
    return out


def _view(gui):
    v = MissedSpikesView(
        amplitudes={'template': _amplitudes, 'feature': _amplitudes},
        amplitudes_type='template',
        spike_amplitudes=_spike_amplitudes,
    )
    v.attach(gui)
    return v


class _Source:
    """Another view of the GUI with a split selection."""

    def __init__(self, gui):
        self.gui = gui


def _text(v):
    return [line for bunch in v._bunchs for line in v._text(bunch)]


def test_missed_spikes_view(qtbot, gui):
    v = _view(gui)
    v.on_select(cluster_ids=[])
    assert not v._bunchs
    v.on_select(cluster_ids=[0, 1])

    assert [b.cluster_id for b in v._bunchs] == [0, 1]
    for bunch in v._bunchs:
        assert bunch.n_spikes == N_PER_CLUSTER
        assert bunch.estimate.n_detected == N_PER_CLUSTER
        assert bunch.estimate.fraction == approx(norm.cdf(-1.0), abs=0.06)
        # The histogram counts spikes of the whole cluster.
        assert bunch.histogram.sum() == approx(N_PER_CLUSTER, abs=5)
    text = _text(v)
    assert text[0] == '0: 1,000 spikes'
    assert text[1].startswith('missed ~') and text[1].endswith('%)')
    assert not any(vis._hidden for vis in (v.curve_visual, v.missed_visual, v.line_visual))
    assert v.split_hist_visual._hidden
    assert v.canvas.stacked.n_boxes == 2

    v.set_n_bins(50)
    assert len(v._bunchs[0].histogram) == 50
    assert v.status == 'template, threshold: lowest amplitude'

    _stop_and_close(qtbot, v)


def test_missed_spikes_view_detection_threshold(qtbot, gui):
    v = _view(gui)
    v.on_select(cluster_ids=[0])
    auto = v._bunchs[0].estimate

    v.set_detection_threshold(9.0)
    assert v.detection_threshold == 9.0
    assert v.detection_thresholds == {'template': 9.0}
    estimate = v._bunchs[0].estimate
    assert estimate.threshold == 9.0
    assert estimate.n_detected < auto.n_detected
    assert v.status == 'template, threshold: 9'

    # The threshold belongs to one amplitude type.
    v.next_amplitudes_type()
    assert v.amplitudes_type != 'template'
    assert v.detection_threshold is None
    v.previous_amplitudes_type()
    assert v.detection_threshold == 9.0

    v.set_detection_threshold('auto')
    assert v.detection_threshold is None
    v.set_detection_threshold(2.0)
    v.use_lowest_amplitude_as_threshold()
    assert v.detection_thresholds == {}

    # Saved thresholds are validated.
    v.detection_thresholds = {'template': '7.5', 'feature': 'x', 'other': float('nan')}
    assert v.detection_thresholds == {'template': 7.5}

    _stop_and_close(qtbot, v)


def test_missed_spikes_view_previews_a_split_selection(qtbot, gui):
    v = _view(gui)
    v.on_select(cluster_ids=[0])
    bunch = v._bunchs[0]
    source = _Source(gui)
    # The other view would split off the spikes below 9.
    amplitudes = _cluster_amplitudes(0)

    def contains(spike_ids):
        return amplitudes[np.asarray(spike_ids) % N_PER_CLUSTER] < 9.0

    emit('split_preview_changed', source, contains=contains)
    split_off = bunch.spike_ids[contains(bunch.spike_ids)]
    np.testing.assert_array_equal(v._split_preview_spike_ids, split_off)
    split_off_mask, kept = bunch.preview
    assert split_off_mask.sum() == len(split_off)
    # The spikes the cluster would keep lie above 9: more of them are missing.
    assert kept.threshold >= 9.0
    assert kept.fraction > bunch.estimate.fraction
    assert kept.n_detected == approx(N_PER_CLUSTER * (1 - split_off_mask.mean()), abs=1)
    assert _text(v)[2].startswith('kept: missed ~')
    assert not v.split_hist_visual._hidden
    # The kept histogram is drawn over the histogram of every spike.
    assert bunch.kept_histogram.sum() < bunch.histogram.sum()

    # Another source's end of preview leaves this one.
    emit('split_preview_changed', _Source(gui), contains=None)
    assert len(v._split_preview_spike_ids)
    # A view of another GUI is ignored.
    emit('split_preview_changed', _Source(None), contains=lambda ids: np.ones(len(ids), bool))
    np.testing.assert_array_equal(v._split_preview_spike_ids, split_off)

    emit('split_preview_changed', source, contains=None)
    assert not len(v._split_preview_spike_ids)
    assert v._bunchs[0].preview is None
    assert v.split_hist_visual._hidden
    assert len(_text(v)) == 2

    _stop_and_close(qtbot, v)


def test_missed_spikes_view_previews_the_amplitude_threshold(qtbot, gui):
    v = _view(gui)
    v.on_select(cluster_ids=[0])
    amplitude_view = _Source(gui)
    amplitudes = _cluster_amplitudes(0)

    def threshold(value, amplitudes_type='template'):
        emit(
            'amplitude_split_preview_changed',
            amplitude_view,
            cluster_id=0,
            amplitudes_type=amplitudes_type,
            threshold=value,
        )

    threshold(10.0)
    bunch = v._bunchs[0]
    below = amplitudes[bunch.spike_ids % N_PER_CLUSTER] < 10.0
    np.testing.assert_array_equal(v._split_preview_spike_ids, bunch.spike_ids[below])
    assert bunch.preview[1].threshold >= 10.0
    # The threshold of the Amplitude View is drawn in the preview color with the detection
    # threshold of the kept spikes.
    assert v._amplitude_threshold[2] == 10.0

    # Moving the threshold updates the preview.
    threshold(11.0)
    below = amplitudes[bunch.spike_ids % N_PER_CLUSTER] < 11.0
    np.testing.assert_array_equal(v._split_preview_spike_ids, v._bunchs[0].spike_ids[below])

    # A lasso of the same view replaces the threshold: clearing the threshold afterwards
    # leaves the lasso preview.
    def lasso(spike_ids):
        return np.asarray(spike_ids) % 2 == 0

    emit('split_preview_changed', amplitude_view, contains=lasso)
    threshold(None)
    assert v._amplitude_threshold is None
    assert v._split_preview == (amplitude_view, lasso)
    emit('split_preview_changed', amplitude_view, contains=None)

    # Clearing the threshold stops its preview.
    threshold(10.0)
    assert len(v._split_preview_spike_ids)
    threshold(None)
    assert v._split_preview is None
    assert not len(v._split_preview_spike_ids)

    _stop_and_close(qtbot, v)


def test_missed_spikes_view_preview_follows_the_selection(qtbot, gui):
    v = _view(gui)
    v.on_select(cluster_ids=[0])
    source = _Source(gui)
    # The other view splits off spikes of cluster 1 only.
    emit('split_preview_changed', source, contains=lambda ids: np.asarray(ids) >= N_PER_CLUSTER)
    assert not len(v._split_preview_spike_ids)
    assert v._bunchs[0].preview is None

    v.on_select(cluster_ids=[1])
    assert len(v._split_preview_spike_ids) == len(v._bunchs[0].spike_ids)
    # Everything would be split off: nothing is kept to fit.
    assert v._bunchs[0].preview[1].fraction is None
    assert _text(v)[2] == 'kept: too few spikes to fit (0)'

    _stop_and_close(qtbot, v)


def test_missed_spikes_view_amplitude_threshold_splits_one_cluster(qtbot, gui):
    v = _view(gui)
    v.on_select(cluster_ids=[0, 1])
    emit(
        'amplitude_split_preview_changed',
        _Source(gui),
        cluster_id=1,
        amplitudes_type='template',
        threshold=10.0,
    )
    b0, b1 = v._bunchs
    assert b0.preview is None
    below = _cluster_amplitudes(1)[b1.spike_ids % N_PER_CLUSTER] < 10.0
    np.testing.assert_array_equal(v._split_preview_spike_ids, b1.spike_ids[below])
    assert b1.preview[0].sum() == below.sum()

    _stop_and_close(qtbot, v)
