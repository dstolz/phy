"""Test the action of the Waveform View that shows the waveforms of other spikes."""

import numpy as np
from phylib.utils import Bunch
from pytest import fixture, mark

from phy.cluster.views import AmplitudeView, WaveformView
from phy.gui.qt import Qt

from ..base import RawDataFilter, WaveformMixin
from .test_base import MyControllerFull, _mock_controller

# ------------------------------------------------------------------------------
# Samples of spikes
# ------------------------------------------------------------------------------


def _sampler(peaks):
    """Return a controller whose spike `i` has the peak amplitude `peaks[i]`, and the list of
    the spikes that it loads."""
    loaded = []

    def get_waveforms(spike_ids, channel_ids):
        loaded.append(np.asarray(spike_ids))
        data = np.zeros((len(spike_ids), 61, len(channel_ids)))
        data[:, 30, 0] = peaks[spike_ids]
        return data

    controller = WaveformMixin()
    controller.model = Bunch(get_waveforms=get_waveforms, sample_rate=25000.0)
    controller.raw_data_filter = RawDataFilter()
    controller.get_best_channels = lambda cluster_id: np.array([3, 1])
    return controller, loaded


@mark.parametrize('n_candidates', [101, 150, 199, 270, 1000, 1999, 2000])
def test_samples_show_every_candidate(n_candidates):
    n_spikes = 100
    peaks = -np.random.default_rng(0).permutation(n_candidates).astype(float)
    controller, loaded = _sampler(peaks)
    candidates = np.arange(n_candidates)
    n_samples = controller._count_waveform_samples(n_candidates, n_spikes)
    assert n_samples == int(np.ceil(n_candidates / n_spikes))

    def sample(i):
        return controller._sample_spikes_by_peak_amplitude(
            0, candidates, n_spikes, np.array([3, 1]), sample=i
        )

    samples = [sample(i) for i in range(n_samples)]
    for spike_ids in samples:
        assert len(np.unique(spike_ids)) == n_spikes
        # Every sample follows the distribution of the amplitudes.
        np.testing.assert_allclose(
            np.sort(peaks[spike_ids]),
            np.quantile(peaks, (np.arange(n_spikes) + 0.5) / n_spikes),
            atol=n_candidates / n_spikes,
        )
    np.testing.assert_array_equal(np.unique(np.concatenate(samples)), candidates)
    if n_candidates % n_spikes == 0:
        # No spike is shown twice.
        assert sum(map(len, samples)) == n_candidates
    np.testing.assert_array_equal(sample(n_samples), samples[0])
    # The candidates are only loaded once.
    assert len(loaded) == 1


# ------------------------------------------------------------------------------
# Action in the GUI
# ------------------------------------------------------------------------------


@fixture
def setup(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    controller.n_spikes_waveforms = 50

    def get_waveforms(spike_ids, channel_ids):
        # The model of the tests returns random waveforms: here, a spike always has the same.
        rng = np.random.default_rng(0)
        scale = rng.normal(size=controller.model.n_spikes)[np.asarray(spike_ids)]
        shape = rng.normal(size=(controller.model.n_samples_waveforms, 8))
        return scale[:, np.newaxis, np.newaxis] * shape[:, np.asarray(channel_ids)]

    controller.model.get_waveforms = get_waveforms
    gui = controller.create_gui(do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()
    view = gui.list_views(WaveformView)[0]
    view.waveforms_type = 'waveforms'
    _select(controller, [0])
    yield controller, gui, view
    gui.close()
    controller.close()


def _select(controller, cluster_ids):
    controller.supervisor.select(cluster_ids)
    controller.supervisor.block()


def _shown(view, i=0):
    return np.asarray(view._displayed_bunchs[i].spike_ids)


def test_refresh_shows_other_spikes_until_the_selection_changes(setup):
    controller, _, view = setup
    first = _shown(view)
    n_samples = view._displayed_bunchs[0].spike_sample[1]
    assert n_samples > 2
    assert f'sample 1/{n_samples}' in view.dock.status
    view.data_bounds = data_bounds = tuple(view.data_bounds)

    view.actions.refresh_waveform_sample()
    second = _shown(view)
    assert len(second) == len(first)
    assert len(np.setdiff1d(second, first)) > 0.9 * len(first)
    assert (controller.supervisor.clustering.spike_clusters[second] == 0).all()
    assert f'sample 2/{n_samples}' in view.dock.status
    # The samples are comparable: the axes do not change.
    assert tuple(view.data_bounds) == data_bounds

    # The mean and its error bands are those of the displayed spikes.
    waveforms = view._displayed_bunchs[0].data
    view.toggle_mean_waveforms(True)
    np.testing.assert_allclose(
        view._displayed_bunchs[0].data[0], waveforms.mean(axis=0), atol=1e-6
    )
    assert f'sample 2/{n_samples}' in view.status
    view.toggle_mean_waveforms(True)
    np.testing.assert_array_equal(_shown(view), second)

    _select(controller, [1])
    assert view._displayed_bunchs[0].spike_sample[0] == 0
    _select(controller, [0])
    np.testing.assert_array_equal(_shown(view), first)


def test_refresh_comes_back_to_the_first_sample(setup):
    _, _, view = setup
    first = _shown(view)
    seen = [first]
    for _ in range(view._displayed_bunchs[0].spike_sample[1] - 1):
        view.refresh_waveform_sample()
        seen.append(_shown(view))
    assert len(np.unique(np.concatenate(seen))) > 0.9 * sum(map(len, seen))
    view.refresh_waveform_sample()
    np.testing.assert_array_equal(_shown(view), first)


def test_refresh_all_selected_clusters(setup):
    controller, _, view = setup
    _select(controller, [0, 1])
    before = [_shown(view, i) for i in range(2)]
    view.refresh_waveform_sample()
    for i in range(2):
        assert not np.array_equal(_shown(view, i), before[i])


def test_refresh_button_and_shortcut(qtbot, setup):
    _, _, view = setup
    button = view.dock.get_widget('refresh_waveform_sample')
    assert 'shift+r' in button.toolTip()
    qtbot.mouseClick(button, Qt.LeftButton)
    assert view._displayed_bunchs[0].spike_sample[0] == 1
    qtbot.keyClick(view.dock, Qt.Key_R, Qt.ShiftModifier)
    assert view._displayed_bunchs[0].spike_sample[0] == 2


def test_refresh_without_other_spikes(setup):
    controller, _, view = setup
    controller.n_spikes_waveforms = 100_000
    view.plot()
    before = _shown(view)
    view.refresh_waveform_sample()
    assert 'No other spikes' in view.dock.status
    np.testing.assert_array_equal(_shown(view), before)
    assert controller._waveform_sample == 0


def test_refresh_does_nothing_with_templates(setup):
    controller, _, view = setup
    view.waveforms_type = 'templates'
    view.plot()
    view.refresh_waveform_sample()
    assert controller._waveform_sample == 0
    assert 'individual or mean' in view.dock.status


def test_refresh_updates_the_amplitude_threshold_preview(setup):
    controller, gui, view = setup
    amplitude = gui.list_views(AmplitudeView)[0]
    controller._resolve_spike_amplitudes = lambda spike_ids, *args: spike_ids.astype(float)
    amplitude.split_threshold = threshold = controller.model.n_spikes / 2
    view.refresh_waveform_sample()
    shown = _shown(view)
    expected = shown[shown < threshold]
    assert 0 < len(expected) < len(shown)
    np.testing.assert_array_equal(view._highlighted_spike_ids, expected)


def test_refresh_updates_every_waveform_view(setup):
    controller, gui, view = setup
    other = gui.create_and_add_view('WaveformView')
    other.on_select(cluster_ids=[0])
    other.waveforms_type = 'waveforms'
    view.refresh_waveform_sample()
    np.testing.assert_array_equal(_shown(other), _shown(view))
    other.close()
    # A closed view leaves the next ones on the first sample.
    assert controller._waveform_sample == 0
