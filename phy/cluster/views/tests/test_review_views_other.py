"""Regression tests of the quantities shown by the histogram, correlogram and probe views."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.stats import correlograms
from phylib.utils import Bunch
from pytest import approx, fixture, mark

from phy.gui.widgets import ViewSettingsDialog

from ..correlogram import CorrelogramView
from ..histogram import FiringRateView, ISIView
from ..missed_spikes import MissedSpikesView
from ..probe import ProbeView
from ..separability import SeparabilityView
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Histogram views
# ------------------------------------------------------------------------------


def _isi_view():
    return ISIView(cluster_stat=lambda cluster_id: Bunch(data=np.array([0.001, 0.010])))


def _firing_rate_view(duration=3600.0):
    return FiringRateView(
        cluster_stat=lambda cluster_id: Bunch(
            data=np.linspace(0, duration, 100), x_min=0, x_max=duration
        )
    )


@fixture
def accept_settings(monkeypatch):
    """Accept the real settings dialog without changing anything, and return its fields."""
    shown = {}

    def accept(title, fields, parent=None, validate=None):
        shown.update({f['name']: (f['default'], f['suffix']) for f in fields})
        dialog = ViewSettingsDialog(title, fields, parent=parent, validate=validate)
        try:
            return dialog.values()
        finally:
            dialog.close()

    monkeypatch.setattr('phy.cluster.views.histogram.view_settings_dialog', accept)
    return shown


def test_isi_settings_dialog_shows_the_range_in_ms(qtbot, gui, accept_settings):
    v = _isi_view()
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    v.actions.get('View settings').trigger()

    # The view stores seconds, and the fields are in ms: 0.05 s is 50 ms.
    assert accept_settings['x_min'] == (0, ' ms')
    assert accept_settings['x_max'] == (approx(50), ' ms')
    assert accept_settings['bin_size'] == (approx(1), ' ms')
    # Nothing was changed in the dialog, so nothing changes in the view.
    assert (v.x_min, v.x_max, v.n_bins) == (0, approx(0.05), 50)
    _stop_and_close(qtbot, v)


def test_firing_rate_settings_dialog_shows_the_range_in_s(qtbot, gui, accept_settings):
    v = _firing_rate_view()
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    v.actions.get('View settings').trigger()
    assert accept_settings['x_max'] == (3600, ' s')
    assert (v.x_min, v.x_max, v.n_bins) == (0, 3600, 200)
    _stop_and_close(qtbot, v)


def test_isi_range_prompts_are_in_ms(qtbot, gui, monkeypatch):
    v = _isi_view()
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    v.x_min, v.x_max = 0.002, 0.040
    defaults = []

    def accept(title, docstring, default=None, **kwargs):
        defaults.append(default())
        return (defaults[-1],)

    monkeypatch.setattr('phy.gui.actions._prompt_args', accept)
    v.actions.get('set_x_min').trigger()
    v.actions.get('set_x_max').trigger()
    # The values typed are in ms, and so are those proposed: accepting them changes nothing.
    assert defaults == [approx(2), approx(40)]
    assert (v.x_min, v.x_max) == (approx(0.002), approx(0.040))
    _stop_and_close(qtbot, v)


def test_y_axis_is_that_of_the_lowest_histogram(qtbot):
    # 5 spikes/s and 100 spikes/s, in bins of 1 s.
    duration = 10.0
    spikes = {0: np.arange(0.1, duration, 0.2), 1: np.arange(0.005, duration, 0.01), 2: np.ones(0)}
    v = FiringRateView(
        cluster_stat=lambda cluster_id: Bunch(data=spikes[cluster_id], x_min=0, x_max=duration)
    )
    v.n_bins = 10
    drawn = {}
    add_batch_data = v.visual.add_batch_data
    v.visual.add_batch_data = lambda **kw: (
        drawn.update({kw['box_index']: kw}) or add_batch_data(**kw)
    )
    for cluster_ids, rate in (([0, 1], 5), ([1, 0], 100), ([0], 5), ([1], 100)):
        drawn.clear()
        v.on_select(cluster_ids=cluster_ids)
        stacked = v.canvas.stacked
        assert np.argmin(np.asarray(stacked.box_pos)[:, 1]) == 0
        # The top of the lowest subplot is the firing rate of the first cluster, which fills it.
        assert drawn[0]['hist'].max() == drawn[0]['ylim'] == approx(rate)
        # So is the value of the y axis there, one box above the margin for the ticks.
        _, y0, _, y1 = v.data_bounds
        margin = stacked.bottom_margin
        box = 0.95 * (1 - margin) / len(cluster_ids)
        assert y0 + (y1 - y0) * margin == approx(0, abs=1e-9)
        assert y0 + (y1 - y0) * (margin + box) == approx(rate)
    # A cluster without spikes has no scale.
    v.on_select(cluster_ids=[2, 0])
    assert v._ylim == approx(5)
    _stop_and_close(qtbot, v)


def test_y_axis_when_the_first_cluster_is_out_of_range(qtbot):
    intervals = {0: np.array([1.0, 2.0]), 1: np.array([0.010, 0.020])}
    v = ISIView(cluster_stat=lambda cluster_id: Bunch(data=intervals[cluster_id]))
    v.on_select(cluster_ids=[0, 1])
    # No interval of cluster 0 is below 50 ms: the axis cannot have its scale, which is 0.
    assert v._ylim > 0
    assert v.data_bounds[3] > v.data_bounds[1]
    _stop_and_close(qtbot, v)


def test_firing_rate_scaling_keeps_the_recording(qtbot):
    # One hour: the limit of the other views, 1000, would cut the recording.
    v = _firing_rate_view(3600.0)
    v.on_select(cluster_ids=[0])
    assert v.x_max == 3600
    v.increase()
    assert v.x_max == 3600
    v.decrease()
    assert v.x_max == approx(3600 / 1.1)
    v.increase()
    assert v.x_max == approx(3600)
    v.set_x_max(100)
    v.increase()
    assert v.x_max == approx(110)
    # The default of the view is the whole recording.
    v.reset_scaling()
    assert v.x_max == 3600
    # A longer range that the user typed does not shrink.
    v.set_x_max(5000)
    v.increase()
    assert v.x_max == 5000
    _stop_and_close(qtbot, v)


def test_isi_scaling_resets_to_50_ms(qtbot):
    v = _isi_view()
    # Nothing is plotted yet.
    v.reset_scaling()
    assert v.x_max == 0.05
    v.on_select(cluster_ids=[0])
    v.increase()
    assert v.x_max == approx(0.055)
    v.reset_scaling()
    assert (v.x_min, v.x_max, v.n_bins) == (0, 0.05, 50)
    # The range is never empty.
    v.set_x_max(100)
    v.set_x_min(60)
    v.reset_scaling()
    assert (v.x_min, v.x_max) == (0, 0.05)
    _stop_and_close(qtbot, v)


def test_scaling_before_the_range_is_known(qtbot):
    v = _firing_rate_view()
    assert v.x_max is None
    v.increase()
    v.reset_scaling()
    assert v.x_max is None
    _stop_and_close(qtbot, v)


# ------------------------------------------------------------------------------
# Correlogram view
# ------------------------------------------------------------------------------


def _pairs_view(lag, sample_rate=30000.0, **params):
    """A view of the autocorrelogram of pairs of spikes `lag` seconds apart, one per second.

    The calls of the two functions of the view are in `calls`, and the last positions of the
    refractory lines in `lines()`.

    """
    t = np.arange(100) + 0.5
    # In whole samples, from the middle of a sample: phylib truncates the times to samples.
    first = np.round(t * sample_rate) + 0.5
    st = np.sort(np.r_[first, first + np.round(lag * sample_rate)]) / sample_rate
    calls = Bunch(ccg=[], rate=[])

    def get_correlograms(cluster_ids, bin_size, window_size):
        out = correlograms(
            st,
            np.zeros(len(st), dtype=np.int64),
            sample_rate=sample_rate,
            cluster_ids=cluster_ids,
            bin_size=bin_size,
            window_size=window_size,
        )
        calls.ccg.append((bin_size, window_size, out[0, 0]))
        return out

    def get_rate(cluster_ids, bin_size):
        calls.rate.append(bin_size)
        return np.array([[len(st) ** 2 * bin_size / 100]])

    v = CorrelogramView(
        correlograms=get_correlograms, firing_rate=get_rate, sample_rate=sample_rate
    )
    for name, value in params.items():
        # As when the state is restored.
        setattr(v, name, value)
    return v, calls


def _refractory_lines(v):
    # The baseline is the first line, and the two refractory lines follow.
    bounds = v.get_clusters_data()[0].data_bounds
    positions = []
    add_batch_data = v.line_visual.add_batch_data
    v.line_visual.add_batch_data = lambda **kw: positions.append(kw['pos']) or add_batch_data(**kw)
    try:
        v.plot()
    finally:
        v.line_visual.add_batch_data = add_batch_data
    (x0, *_), (x1, *_) = positions[-1]
    return bounds[2], x0, x1


def _n_between_lines(v, calls):
    """Number of spike pairs in the bins that are between the refractory lines, on each side."""
    n_bins, x0, x1 = _refractory_lines(v)
    ccg = calls.ccg[-1][2]
    assert len(ccg) == n_bins
    center = n_bins // 2
    left = [ccg[i] for i in range(center) if i >= x0 - 1e-6]
    right = [ccg[i] for i in range(center + 1, n_bins) if i + 1 <= x1 + 1e-6]
    return sum(left), sum(right)


def test_refractory_lines_enclose_the_violations_only(qtbot):
    # 1 ms bins and a refractory period of 2 ms. The bin `center + k` has the lags from k to
    # k + 1 ms, so the bins of the lags below 2 ms are -1, 0 and 1.
    v, calls = _pairs_view(0.0025)
    v.on_select(cluster_ids=[0])
    assert v.refractory_period == 0.002
    assert _refractory_lines(v) == (51, approx(24), approx(27))
    # Pairs 2.5 ms, and exactly 2 ms, apart are no violations. Those 1.9 ms apart are.
    assert _n_between_lines(v, calls) == (0, 0)
    assert calls.ccg[-1][2].sum() == 200
    _stop_and_close(qtbot, v)
    for lag, n in ((0.002, 0), (0.0019, 100)):
        v, calls = _pairs_view(lag)
        v.on_select(cluster_ids=[0])
        assert _n_between_lines(v, calls) == (n, n)
        _stop_and_close(qtbot, v)


def test_refractory_lines_stay_symmetric_when_the_window_or_bin_changes(qtbot):
    v, calls = _pairs_view(0.0025)
    v.on_select(cluster_ids=[0])

    def check(distance):
        n_bins, x0, x1 = _refractory_lines(v)
        # The middle of the central bin is the middle of the view.
        assert 0.5 * (x0 + x1) == approx(n_bins / 2)
        assert x1 - n_bins // 2 == approx(distance)

    for _ in range(5):
        v.increase()
        check(2)
    # 1.1 ms is 33 samples: the lines are at 2 ms, inside a bin.
    v.set_bin(1.1)
    check(2 / 1.1)
    # The lags shorter than one bin are together in the central bin.
    v.set_bin(5)
    check(1)
    _stop_and_close(qtbot, v)


def test_correlogram_reset_scaling(qtbot):
    v, calls = _pairs_view(0.0025)
    v.on_select(cluster_ids=[0])
    for _ in range(3):
        v.increase()
    v.reset_scaling()
    # The default window is 50 ms, 51 bins of 1 ms.
    assert (v.bin_size, v.window_size) == (0.001, 0.05)
    assert len(calls.ccg[-1][2]) == 51
    # The window stays longer than the bins.
    v.set_window(200)
    v.set_bin(60)
    v.reset_scaling()
    assert (v.bin_size, v.window_size) == (0.001, 0.05)
    _stop_and_close(qtbot, v)


def test_correlogram_bin_has_one_sample_at_least(qtbot, gui):
    # The state of a dataset may have such a bin already.
    v, calls = _pairs_view(0.0025, sample_rate=25000.0, bin_size=2e-5)
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    # One sample at 25 kHz is 0.04 ms.
    assert calls.ccg[-1][0] == approx(4e-5)
    assert v.status == '50.0 ms (0.04 ms)'
    v.set_bin(0.001)
    assert calls.ccg[-1][0] == approx(4e-5)
    assert calls.ccg[-1][2].sum() == 200
    _stop_and_close(qtbot, v)


@mark.parametrize(
    'sample_rate, bin_ms, n_samples',
    [
        # The usual case does not change.
        (30000.0, 1.0, 30),
        (25000.0, 0.2, 5),
        # A calibrated sample rate: 29.99995 samples are 30, not 29.
        (29999.954846, 1.0, 30),
        # 7.5 and 2.5 samples.
        (30000.0, 0.25, 8),
        (25000.0, 0.1, 2),
        # 19.8 samples.
        (18000.0, 1.1, 20),
    ],
)
def test_correlogram_bins_have_the_size_shown(qtbot, sample_rate, bin_ms, n_samples):
    # Pairs of spikes one sample less than 20 bins apart.
    v, calls = _pairs_view((20 * n_samples - 1) / sample_rate, sample_rate=sample_rate)
    v.on_select(cluster_ids=[0])
    v.set_bin(bin_ms)
    bin_size, window_size, ccg = calls.ccg[-1]
    assert bin_size == approx(n_samples / sample_rate)
    if n_samples == bin_ms * sample_rate / 1000:
        assert (bin_size, window_size) == (v.bin_size, v.window_size)
    # The bin 19 has the lags from 19 to 20 bins.
    center = len(ccg) // 2
    assert np.flatnonzero(ccg).tolist() == [center - 19, center + 19]
    # The window has the lags up to half its size, in whole bins.
    assert center == int(0.5 * 0.05 / bin_size + 0.01)
    # The baseline is the number of pairs expected in a bin of this size, and the refractory
    # lines are at the same number of ms.
    assert calls.rate[-1] == bin_size
    n_bins, x0, x1 = _refractory_lines(v)
    assert (x1 - center) * bin_size == approx(0.002)
    assert (center + 1 - x0) * bin_size == approx(0.002)
    _stop_and_close(qtbot, v)


def test_correlogram_sampled_bin_is_what_phylib_uses(qtbot):
    # phylib truncates `sample_rate * bin_size`: rounding errors must not remove a sample.
    v, _ = _pairs_view(0.0025)
    for sample_rate in (20000.0, 24414.0625, 25000.0, 29999.954846, 30000.0, 32000.0):
        v.sample_rate = sample_rate
        for n in range(1, 400):
            v.bin_size = n / sample_rate
            assert int(sample_rate * v._get_sampled_bin_window()[0]) == n
    _stop_and_close(qtbot, v)


# ------------------------------------------------------------------------------
# Preview of the amplitude threshold
# ------------------------------------------------------------------------------


def _preview_views(spike_amplitudes):
    def features(cluster_ids, n_spikes):
        data = np.random.default_rng(0).normal(size=(100, 1, 3))
        cluster = Bunch(cluster_id=0, spike_ids=np.arange(100), data=data, n_spikes=100)
        return Bunch(channel_ids=[0], channel_labels=['0'], clusters=[cluster])

    def amplitudes(cluster_id):
        return Bunch(spike_ids=np.arange(100), amplitudes=np.arange(100) + 1.0, n_spikes=100)

    return (
        SeparabilityView(features=features, spike_amplitudes=spike_amplitudes),
        MissedSpikesView(amplitudes=amplitudes, spike_amplitudes=spike_amplitudes),
    )


@mark.parametrize('i', [0, 1])
def test_threshold_preview_follows_the_amplitudes(qtbot, gui, i):
    values = np.arange(100.0)
    calls = []

    def spike_amplitudes(spike_ids, amplitudes_type, cluster_id):
        calls.append(len(spike_ids))
        return values[spike_ids]

    v = _preview_views(spike_amplitudes)[i]
    v.attach(gui)
    v.on_select(cluster_ids=[0])
    sender = Bunch(gui=gui)

    def set_threshold(threshold):
        v.on_amplitude_split_preview_changed(
            sender, cluster_id=0, amplitudes_type='feature', threshold=threshold
        )

    set_threshold(10)
    set_threshold(20)
    assert sorted(v._split_preview_spike_ids) == list(range(20))
    # The amplitudes are not loaded again during a drag.
    assert len(calls) == 1
    # Another channel is selected: the Amplitude View clears its threshold, and the amplitudes of
    # the next one are those of this channel.
    set_threshold(None)
    values = values[::-1]
    set_threshold(20)
    assert sorted(v._split_preview_spike_ids) == list(range(80, 100))
    _stop_and_close(qtbot, v)


# ------------------------------------------------------------------------------
# Probe view
# ------------------------------------------------------------------------------


@mark.parametrize('n_columns', [1, 2])
def test_probe_view_separates_the_clusters_of_a_channel(qtbot, n_columns):
    n = 16
    positions = np.c_[20.0 * (np.arange(n) % n_columns), 25.0 * (np.arange(n) // n_columns)]
    v = ProbeView(
        positions=positions,
        best_channels=lambda cluster_id: [4],
        cluster_position=lambda cluster_id: positions[4],
    )
    # The same fraction of the width of the view between the markers, whatever the probe.
    width = v.data_bounds[2] - v.data_bounds[0]
    for pos in (v._get_clu_positions([10, 11, 12])[0], v._get_unit_markers([10, 11, 12])[0]):
        assert np.diff(pos[:, 0]) / width == approx(v.marker_step)
        # They are centered on the channel.
        assert pos[1] == approx(v.positions[4])
    # The channels do not move: those of a probe with one column are in the middle.
    if n_columns == 1:
        assert v.positions[:, 0] - v.data_bounds[0] == approx(width / 2)
    _stop_and_close(qtbot, v)


def test_probe_view_separates_the_units_of_a_row(qtbot):
    # A single row: all depths are equal.
    positions = np.c_[20.0 * np.arange(8), np.zeros(8)]
    v = ProbeView(
        positions=positions,
        best_channels=lambda cluster_id: [4],
        cluster_position=lambda cluster_id: positions[4],
    )
    width = v.data_bounds[2] - v.data_bounds[0]
    pos = v._get_unit_markers([10, 11])[0]
    assert np.diff(pos[:, 0]) / width == approx(v.marker_step)
    _stop_and_close(qtbot, v)
