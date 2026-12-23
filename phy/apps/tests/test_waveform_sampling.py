"""Test how the Waveform View chooses the spikes it displays."""

import numpy as np
from phylib.utils import Bunch

from ..base import RawDataFilter, WaveformMixin

_N_SAMPLES = 61
_CHANNELS = np.array([3, 1, 2])


def _controller(peaks, offset=0, filter_=None):
    """Return a controller whose spike `i` has the voltage `peaks[i]` on channel 3, `offset`
    samples after the middle of the window."""
    loaded = []

    def get_waveforms(spike_ids, channel_ids):
        loaded.append((np.asarray(spike_ids), list(channel_ids)))
        data = np.zeros((len(spike_ids), _N_SAMPLES, len(channel_ids)))
        data[:, _N_SAMPLES // 2 + offset, list(channel_ids).index(3)] = peaks[spike_ids]
        return data

    controller = WaveformMixin()
    controller.model = Bunch(get_waveforms=get_waveforms, sample_rate=25000.0)
    controller.raw_data_filter = RawDataFilter()
    if filter_ is not None:
        controller.raw_data_filter.add_filter(filter_, name='combined')
        controller.raw_data_filter.set('combined')
    controller.get_best_channels = lambda cluster_id: _CHANNELS
    return controller, loaded


def _sample(controller, spike_ids, n_spikes):
    return controller._sample_spikes_by_peak_amplitude(0, spike_ids, n_spikes, _CHANNELS)


def test_sample_follows_the_amplitude_distribution():
    # A rare large-amplitude mode and a common small one, in no order.
    rng = np.random.default_rng(0)
    peaks = np.concatenate((rng.normal(-50, 5, 900), rng.normal(-200, 10, 100)))
    rng.shuffle(peaks)
    controller, loaded = _controller(peaks)

    spike_ids = _sample(controller, np.arange(1000), 20)

    assert len(np.unique(spike_ids)) == 20
    np.testing.assert_array_equal(spike_ids, np.sort(spike_ids))
    # Each spike stands for 5% of the cluster: the 10% mode gets two of them.
    assert np.sum(peaks[spike_ids] < -125) == 2
    np.testing.assert_allclose(
        np.sort(peaks[spike_ids]), np.quantile(peaks, (np.arange(20) + 0.5) / 20), atol=2
    )
    # Only the best channel is loaded.
    assert [channel_ids for _, channel_ids in loaded] == [[3]]


def test_sample_uses_a_peak_a_few_samples_off_the_middle():
    peaks = -np.random.default_rng(0).permutation(100).astype(float)
    controller, _ = _controller(peaks, offset=2)

    spike_ids = _sample(controller, np.arange(100), 4)

    np.testing.assert_array_equal(np.sort(peaks[spike_ids]), [-87, -62, -37, -12])


def test_sample_loads_all_channels_for_a_filter_that_combines_them():
    controller, loaded = _controller(-np.arange(10.0), filter_=lambda x, axis=None: x)

    _sample(controller, np.arange(10), 2)

    assert loaded[0][1] == list(_CHANNELS)


def test_small_cluster_keeps_every_spike_without_loading():
    controller, loaded = _controller(np.zeros(5))

    np.testing.assert_array_equal(_sample(controller, np.arange(5), 100), np.arange(5))
    assert not loaded
