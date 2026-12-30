"""Integration tests for the GUIs."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import json
import logging
import os
import shutil
import tempfile
import unittest
from itertools import cycle, islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
from phylib.io.array import SpikeSelector
from phylib.io.mock import (
    artificial_features,
    artificial_spike_clusters,
    artificial_spike_samples,
    artificial_traces,
    artificial_waveforms,
)
from phylib.utils import Bunch, connect, emit, reset, unconnect
from pytest import approx, mark, raises
from pytestqt.plugin import QtBot

from phy.cluster._metrics import (
    estimated_autocorrelogram,
    kilosort_refractoriness,
    pair_refractoriness,
    waveform_shape_similarity,
)
from phy.cluster._propositions import PropositionStatus
from phy.cluster.clustering import Clustering
from phy.cluster.views import (
    AmplitudeView,
    ClusterScatterView,
    CorrelogramView,
    FeatureView,
    FiringRateView,
    TemplateView,
    TraceView,
    WaveformView,
)
from phy.cluster.views.tests import _subplot_point_to_window
from phy.cluster.views.waveform import (
    WAVEFORM_ERROR_BANDS,
    WaveformSplitBox,
    waveform_error_bands,
    waveforms_pass_boxes,
)
from phy.gui import GUI
from phy.gui.qt import (
    Debouncer,
    QApplication,
    QEvent,
    QProgressDialog,
    QPushButton,
    Qt,
    create_app,
)
from phy.gui.widgets import Barrier
from phy.plot import NDC
from phy.plot.tests import mouse_click, mouse_move
from phy.plot.transform import Range

from ..base import (
    BaseController,
    FeatureMixin,
    TemplateMixin,
    TraceMixin,
    WaveformMixin,
    _allocate_spike_counts,
    _formula_name,
    _metric_values_agree,
    _select_spikes_evenly,
    _spike_budget_fields,
    _spike_budget_values,
    _waveform_on_channels,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Mock models and controller classes
# ------------------------------------------------------------------------------


class MyModel:
    seed = np.random.seed(0)
    n_channels = 8
    n_spikes = 20000
    n_clusters = 32
    n_templates = n_clusters
    n_pcs = 5
    n_samples_waveforms = 100
    channel_positions = np.random.normal(size=(n_channels, 2))
    channel_mapping = np.arange(0, n_channels)
    channel_shanks = np.zeros(n_channels, dtype=np.int32)
    features = artificial_features(n_spikes, n_channels, n_pcs)
    metadata = {'group': {3: 'noise', 4: 'mua', 5: 'good'}}
    sample_rate = 10000
    spike_attributes = {}
    amplitudes = np.random.normal(size=n_spikes, loc=1, scale=0.1)
    spike_clusters = artificial_spike_clusters(n_spikes, n_clusters)
    spike_templates = spike_clusters
    spike_samples = artificial_spike_samples(n_spikes)
    spike_times = spike_samples / sample_rate
    spike_times_reordered = artificial_spike_samples(n_spikes) / sample_rate
    duration = spike_times[-1]
    spike_waveforms = None
    traces = artificial_traces(int(sample_rate * duration), n_channels)

    def __init__(self):
        self.closed = False
        # Clustering mutates this array in place. Keep controller instances independent so
        # actions in one test cannot remove clusters from models created by later tests.
        self.spike_clusters = type(self).spike_clusters.copy()
        self.spike_templates = type(self).spike_templates.copy()

    def _get_some_channels(self, offset, size):
        return list(islice(cycle(range(self.n_channels)), offset, offset + size))

    def get_features(self, spike_ids, channel_ids):
        return artificial_features(len(spike_ids), len(channel_ids), self.n_pcs)

    def get_waveforms(self, spike_ids, channel_ids):
        n_channels = len(channel_ids) if channel_ids is not None else self.n_channels
        return artificial_waveforms(len(spike_ids), self.n_samples_waveforms, n_channels)

    def get_template(self, template_id):
        nc = self.n_channels // 2
        return Bunch(
            template=artificial_waveforms(1, self.n_samples_waveforms, nc)[0, ...],
            channel_ids=self._get_some_channels(template_id, nc),
        )

    def save_spike_clusters(self, spike_clusters):
        pass

    def save_metadata(self, name, values):
        pass

    def close(self):
        self.closed = True


class MyController(BaseController):
    """Default controller."""

    def get_best_channels(self, cluster_id):
        return self.model._get_some_channels(cluster_id, 5)

    def get_channel_amplitudes(self, cluster_id):
        return self.model._get_some_channels(cluster_id, 5), np.ones(5)


class MyControllerW(WaveformMixin, MyController):
    """With waveform view."""


class MyControllerF(FeatureMixin, MyController):
    """With feature view."""


class MyControllerT(TraceMixin, MyController):
    """With trace view."""


class MyControllerTmp(TemplateMixin, MyController):
    """With templates."""


class MyControllerFull(TemplateMixin, WaveformMixin, FeatureMixin, TraceMixin, MyController):
    """With everything."""


class MyPropositionController(MyController):
    enable_merge_propositions = True


def _mock_controller(tempdir, cls):
    model = MyModel()
    return cls(
        dir_path=tempdir,
        config_dir=tempdir / 'config',
        model=model,
        clear_cache=True,
        enable_threading=False,
    )


def test_waveform_view_channel_shanks(qtbot, tempdir):
    # The Waveform View labels the shanks of the model.
    controller = _mock_controller(tempdir, MyControllerW)
    try:
        controller.model.channel_shanks = np.repeat([1, 2], MyModel.n_channels // 2)
        view = controller.create_waveform_view()
        assert view._shank_labels == ['Shank 1'] * 4 + ['Shank 2'] * 4
        assert view.max_n_clusters == 32
        view.close()
    finally:
        controller.close()


def test_correlogram_transfer_request_preserves_effective_selection(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyController)
    gui = controller.create_gui(do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()

    try:
        supervisor = controller.supervisor
        view = gui.list_views(CorrelogramView)[0]

        # Exercise the complete GUI path for the first diagonal cell, which is the
        # current best cluster in the Cluster View.
        supervisor.select([0, 1, 2])
        supervisor.block()
        view.on_select(cluster_ids=[0, 1, 2])
        width, height = view.canvas.get_size()
        first_center = 0.5 * (1 - 0.9 * (1 - 1 / 3))
        mouse_click(
            qtbot,
            view.canvas,
            (first_center * width, first_center * height),
            button='Right',
        )
        supervisor.block()
        assert supervisor.selected_clusters == [1, 2]
        assert supervisor.selected_similar == [0]
        assert set(supervisor.selected) == {0, 1, 2}

        supervisor.select(list(range(22)))
        supervisor.block()

        emit('request_correlogram_transfer', view, 0, 1)
        supervisor.block()
        assert supervisor.selected_clusters == list(range(1, 22))
        assert supervisor.selected_similar == [0]

        emit('request_correlogram_transfer', view, 0, 0)
        supervisor.block()

        assert supervisor.selected_clusters == list(range(1, 22)) + [0]
        assert supervisor.selected_similar == []

        supervisor.similarity_view.select([22])
        supervisor.block()
        assert supervisor.selected_similar == [22]

        emit('request_correlogram_transfer', view, 1, 22)
        supervisor.block()

        assert 1 not in supervisor.selected_clusters
        assert supervisor.selected_similar == [22, 1]
    finally:
        gui.close()
        controller.close()


def test_correlogram_transfers_merge_proposition_reference(qtbot, tempdir):
    source = {
        'format_version': '2',
        'unit_ids': list(range(MyModel.n_clusters)),
        'merges': [{'unit_ids': [0, 1, 2]}],
    }
    (tempdir / 'curation.json').write_text(json.dumps(source), encoding='utf8')
    controller = _mock_controller(tempdir, MyPropositionController)
    gui = controller.create_gui(do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()

    try:
        supervisor = controller.supervisor
        proposition = supervisor.merge_propositions.catalog.propositions[0]
        supervisor._review_merge_proposition(supervisor.merge_propositions_view, proposition.key)
        assert supervisor.selected_merge == [0, 1, 2]

        view = gui.list_views(CorrelogramView)[0]
        emit('request_correlogram_transfer', view, 0, 0)
        supervisor.block()

        assert supervisor.selected_merge == [1, 2]
        assert supervisor.selected_similar == [0]
        assert supervisor.selection.state.reference_id == 1
        assert supervisor.selection.state.merge.proposition_id == proposition.key
        assert supervisor.merge_view._reference_id == 1

        candidate = supervisor.similarity_view.get_ids()[0]
        supervisor.similarity_view.select([candidate])
        supervisor.block()
        emit('request_correlogram_transfer', view, candidate, 1)
        supervisor.block()

        assert supervisor.selected_merge == [1, 2, candidate]
        assert supervisor.selected_similar == []
    finally:
        gui.close()
        controller.close()


@mark.parametrize('failure_stage', ['assignments', 'metadata', 'reviews', 'cache', None])
def test_curation_history_only_after_complete_save(tempdir, monkeypatch, failure_stage):
    (tempdir / 'curation.json').write_text(
        json.dumps(
            {
                'format_version': '2',
                'unit_ids': list(range(MyModel.n_clusters)),
                'merges': [{'unit_ids': [1, 2]}],
            }
        ),
        encoding='utf8',
    )
    controller = _mock_controller(tempdir, MyPropositionController)
    supervisor = controller.supervisor
    history = tempdir / 'phy_curation_history.jsonl'

    def fail(*args, **kwargs):
        raise OSError('save failed')

    def fail_reviews(sender, mapping):
        fail()

    try:
        assert not history.exists()
        supervisor.save()
        first = history.read_text()
        if failure_stage == 'assignments':
            monkeypatch.setattr(controller.model, 'save_spike_clusters', fail)
        elif failure_stage == 'metadata':
            monkeypatch.setattr(controller.model, 'save_metadata', fail)
        elif failure_stage == 'reviews':
            connect(fail_reviews, event='save_proposition_reviews', sender=supervisor, last=True)
        elif failure_stage == 'cache':
            monkeypatch.setattr(supervisor, '_save_spikes_per_cluster', fail)
        if failure_stage:
            with raises(OSError, match='save failed'):
                supervisor.save()
            assert history.read_text() == first
        else:
            supervisor.save()
            records = [json.loads(line) for line in history.read_text().splitlines()]
            assert len(records) == 2
            assert records[0]['session_id'] == records[1]['session_id']
            assert records[0]['dataset_path'] == str(tempdir.resolve())
    finally:
        unconnect(fail_reviews)
        controller.close()


def test_controller_loads_and_reopens_merge_proposition_reviews(tempdir):
    source = {
        'format_version': '2',
        'unit_ids': list(range(MyModel.n_clusters)),
        'merges': [{'unit_ids': [1, 2]}],
    }
    (tempdir / 'curation.json').write_text(json.dumps(source), encoding='utf8')
    controller = _mock_controller(tempdir, MyPropositionController)
    try:
        proposition = controller.supervisor.merge_propositions.catalog.propositions[0]

        controller.supervisor.merge_propositions.reject(proposition.key)
        controller.supervisor.save()

        sidecar = json.loads((tempdir / 'curation_review.json').read_text(encoding='utf8'))
        assert sidecar['source']['filename'] == 'curation.json'
        assert len(sidecar['source']['sha256']) == 64
        assert sidecar['reviews'][proposition.key]['decision'] == 'rejected'
    finally:
        controller.close()

    reopened = _mock_controller(tempdir, MyPropositionController)
    try:
        assert (
            reopened.supervisor.merge_propositions.catalog.status_for(proposition.key)
            is PropositionStatus.REJECTED
        )
    finally:
        reopened.close()


def test_invalid_curation_json_does_not_prevent_ordinary_controller(tempdir, caplog):
    (tempdir / 'curation.json').write_text('{bad', encoding='utf8')

    controller = _mock_controller(tempdir, MyPropositionController)
    try:
        assert controller.supervisor.merge_propositions is None
        assert 'Merge Propositions disabled' in caplog.text
    finally:
        controller.close()


def test_allocate_spike_counts_redistributes_total_budget():
    np.testing.assert_array_equal(
        _allocate_spike_counts([0, 1, 100], per_cluster=10, total=7),
        [0, 1, 6],
    )
    np.testing.assert_array_equal(
        _allocate_spike_counts([100, 100, 100], per_cluster=10, total=8),
        [3, 3, 2],
    )
    np.testing.assert_array_equal(
        _allocate_spike_counts([100, 2], per_cluster=10, total=None),
        [10, 2],
    )
    assert WaveformMixin.n_spikes_waveforms_total is None
    np.testing.assert_array_equal(
        _allocate_spike_counts(
            [100, 100, 100],
            per_cluster=WaveformMixin.n_spikes_waveforms,
            total=WaveformMixin.n_spikes_waveforms_total,
        ),
        [100, 100, 100],
    )
    assert BaseController.n_spikes_amplitudes_total is None
    assert BaseController.n_spikes_correlograms_total is None


def test_spike_budget_dialog_supports_independent_optional_limits():
    fields = _spike_budget_fields(None, 400, max_n_clusters=8)
    defaults = {field['name']: field['default'] for field in fields}
    assert defaults['use_per_cluster'] is False
    assert defaults['use_total'] is True
    assert _spike_budget_values(
        {
            'use_per_cluster': True,
            'per_cluster': 100,
            'use_total': False,
            'total': 400,
        }
    ) == (100, None)


def test_controller_close(tempdir):
    controller = _mock_controller(tempdir, MyController)
    model = controller.model
    handlers = list(controller._log_handlers)

    assert handlers
    assert all(handler in logging.getLogger('phy').handlers for handler in handlers)

    controller.close()
    controller.close()  # Cleanup is idempotent.

    assert model.closed
    assert all(handler not in logging.getLogger('phy').handlers for handler in handlers)
    assert all(handler.stream is None for handler in handlers)


def test_set_selector_supports_released_and_newer_phylib():
    controller = object.__new__(BaseController)
    controller.model = Bunch(spike_samples=np.arange(4))
    controller.supervisor = Bunch(clustering=Clustering(np.array([0, 0, 1, 1])))
    controller.n_chunks_kept = 2

    class ReleasedSpikeSelector:
        def __init__(
            self,
            get_spikes_per_cluster=None,
            spike_times=None,
            chunk_bounds=None,
            n_chunks_kept=None,
        ):
            self.spikes_are_disjoint = None

    with patch('phy.apps.base.SpikeSelector', ReleasedSpikeSelector):
        controller._set_selector()
    assert controller.selector.spikes_are_disjoint is None

    class NewerSpikeSelector(ReleasedSpikeSelector):
        def __init__(self, *args, spikes_are_disjoint=False, **kwargs):
            super().__init__(*args, **kwargs)
            self.spikes_are_disjoint = spikes_are_disjoint

    with patch('phy.apps.base.SpikeSelector', NewerSpikeSelector):
        controller._set_selector()
    assert controller.selector.spikes_are_disjoint is True


def test_select_spikes_evenly_supports_released_and_newer_phylib():
    spikes = {0: np.arange(5), 1: np.arange(5, 10)}

    def released_selector(n_spikes, cluster_ids, subset_chunks=False):
        assert subset_chunks
        assert n_spikes is None
        return np.concatenate([spikes[cluster_id] for cluster_id in cluster_ids])

    np.testing.assert_array_equal(
        _select_spikes_evenly(released_selector, 2, [0, 1], subset_chunks=True),
        [0, 4, 5, 9],
    )

    def newer_selector(n_spikes, cluster_ids, subset_chunks=False, sample_evenly=False):
        assert (n_spikes, cluster_ids, subset_chunks, sample_evenly) == (
            2,
            [0, 1],
            True,
            True,
        )
        return np.array([1, 8])

    np.testing.assert_array_equal(
        _select_spikes_evenly(newer_selector, 2, [0, 1], subset_chunks=True),
        [1, 8],
    )


def test_get_firing_rate_fast_path():
    spike_times = np.array([0.1, 0.2, 0.4, 0.8, 1.6, 3.2])
    clustering = Clustering(np.array([0, 1, 1, 2, 2, 3]))
    controller = object.__new__(BaseController)
    controller.model = Bunch(spike_times=spike_times, duration=4.0)
    controller.supervisor = Bunch(clustering=clustering)

    # Keep a reference selector to compare with the previous implementation.
    reference_selector = SpikeSelector(
        get_spikes_per_cluster=lambda cluster_id: clustering.spikes_per_cluster.get(
            cluster_id, np.array([], dtype=np.int64)
        ),
        spike_times=np.arange(len(spike_times)),
        chunk_bounds=[0, len(spike_times)],
        n_chunks_kept=1,
    )

    def fail_selector(*args, **kwargs):
        raise AssertionError('The firing-rate path must not invoke SpikeSelector.')

    controller.selector = fail_selector

    for cluster_id in (0, 1, 99):
        expected = spike_times[reference_selector(None, [cluster_id])]
        np.testing.assert_array_equal(controller.get_spike_times(cluster_id), expected)
        bunch = controller._get_firing_rate(cluster_id)
        np.testing.assert_array_equal(bunch.data, expected)
        assert bunch.x_min == 0
        assert bunch.x_max == controller.model.duration

    selector_calls = []

    def capped_selector(n, cluster_ids, **kwargs):
        selector_calls.append((n, cluster_ids, kwargs))
        return np.array([2], dtype=np.int64)

    controller.selector = capped_selector
    np.testing.assert_array_equal(controller.get_spike_times(1, n=1), spike_times[[2]])
    assert selector_calls == [(1, [1], {})]

    # The fast path follows live clustering changes rather than stale model assignments.
    controller.selector = fail_selector
    merged = clustering.merge([0, 1])
    expected = spike_times[reference_selector(None, merged.added)]
    bunch = controller._get_firing_rate(merged.added[0])
    np.testing.assert_array_equal(bunch.data, expected)


def test_get_correlograms_rate_fast_path():
    clustering = Clustering(np.array([0, 0, 0, 1, 2, 2]))
    controller = object.__new__(BaseController)
    controller.model = Bunch(duration=4.0)
    controller.supervisor = Bunch(clustering=clustering)
    controller.n_spikes_correlograms = 2
    assert controller.n_spikes_correlograms_total is None

    def fail_selector(*args, **kwargs):
        raise AssertionError('The correlogram-rate path must not invoke SpikeSelector.')

    controller.selector = fail_selector
    actual = controller._get_correlograms_rate([0, 1, 2, 99], bin_size=0.1)
    counts = np.array([2, 1, 2, 0])
    expected = counts * np.c_[counts] * (0.1 / 4.0)
    np.testing.assert_array_equal(actual, expected)

    controller.n_spikes_correlograms = 10
    controller.n_spikes_correlograms_total = 4
    actual = controller._get_correlograms_rate([0, 1, 2], bin_size=0.1)
    counts = np.array([2, 1, 1])
    expected = counts * np.c_[counts] * (0.1 / 4.0)
    np.testing.assert_array_equal(actual, expected)

    controller.n_spikes_correlograms = None
    controller.n_spikes_correlograms_total = None
    actual = controller._get_correlograms_rate([0, 1, 2], bin_size=0.1)
    counts = np.array([3, 1, 2])
    expected = counts * np.c_[counts] * (0.1 / 4.0)
    np.testing.assert_array_equal(actual, expected)


def test_correlogram_cache_key_includes_spike_limit(tempdir):
    controller = _mock_controller(tempdir, MyController)
    selector = controller.selector
    calls = []

    def recording_selector(n, cluster_ids, **kwargs):
        calls.append(n)
        return selector(n, cluster_ids, **kwargs)

    controller.selector = recording_selector
    controller.n_spikes_correlograms = 1
    controller._get_correlograms([0], bin_size=0.001, window_size=0.05)
    controller.n_spikes_correlograms = 2
    controller._get_correlograms([0], bin_size=0.001, window_size=0.05)
    # The identical request at the same limit should use the disk cache.
    controller._get_correlograms([0], bin_size=0.001, window_size=0.05)

    assert calls == [1, 2]

    controller.n_spikes_correlograms = 10
    controller.n_spikes_correlograms_total = 1
    controller._get_correlograms([0], bin_size=0.002, window_size=0.05)
    controller.n_spikes_correlograms_total = 2
    controller._get_correlograms([0], bin_size=0.002, window_size=0.05)
    controller._get_correlograms([0], bin_size=0.002, window_size=0.05)

    # Changing either limit creates a distinct cache entry.
    assert calls == [1, 2, 1, 2]
    controller.close()


def test_correlogram_sampling_preserves_nearby_pairs():
    n_spikes = 100_000
    spike_times = np.arange(n_spikes, dtype=float) / 1000.0
    clustering = Clustering(np.zeros(n_spikes, dtype=np.int32))
    controller = object.__new__(BaseController)
    controller.model = Bunch(
        spike_times=spike_times,
        spike_samples=np.arange(n_spikes, dtype=np.int64),
        sample_rate=1000.0,
        duration=spike_times[-1],
    )
    controller.supervisor = Bunch(clustering=clustering)
    controller.n_spikes_correlograms = 1000
    controller.selector = SpikeSelector(
        get_spikes_per_cluster=lambda cluster_id: clustering.spikes_per_cluster[cluster_id],
        spike_times=controller.model.spike_samples,
        chunk_bounds=[0, n_spikes],
        n_chunks_kept=1,
    )

    np.random.seed(0)
    correlogram = controller._get_correlograms([0], bin_size=0.001, window_size=0.05)
    assert correlogram[0, 0].sum() > 0


def test_sparse_waveform_selection_filters_small_exported_pool(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    subset_spikes = np.arange(0, controller.model.n_spikes, 2, dtype=np.int64)
    controller.model.spike_waveforms = Bunch(spike_ids=subset_spikes)
    selected = []
    get_waveforms = controller.model.get_waveforms

    def fail_selector(*args, **kwargs):
        raise AssertionError('sparse waveform selection scanned a full cluster')

    def capture_waveforms(spike_ids, channel_ids):
        selected.append(spike_ids)
        return get_waveforms(spike_ids, channel_ids)

    controller.selector = fail_selector
    controller.model.get_waveforms = capture_waveforms
    bunch = controller._get_waveforms_with_n_spikes(0, 3)
    assert bunch.data.shape[0] == 3
    eligible = subset_spikes[controller.supervisor.clustering.spike_clusters[subset_spikes] == 0]
    # The candidates whose peak amplitude is measured, then the displayed spikes.
    np.testing.assert_array_equal(selected[0], eligible)
    np.testing.assert_array_equal(bunch.spike_ids, selected[-1])
    assert np.isin(bunch.spike_ids, eligible).all()
    controller.close()


def test_mean_waveforms_do_not_expose_individual_spike_ids(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    bunch = controller._get_mean_waveforms(0)
    assert bunch.data.shape[0] == 1
    assert 'spike_ids' not in bunch
    controller.close()


def test_mean_waveforms_have_the_error_bands_of_the_sampled_waveforms(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    waveforms = controller._get_waveforms(0).data
    assert len(waveforms) > 1
    bunch = controller._get_mean_waveforms(0)
    assert bunch.data.shape == (1,) + waveforms.shape[1:]
    np.testing.assert_allclose(bunch.data[0], waveforms.mean(axis=0))
    expected = waveform_error_bands(waveforms)
    assert set(bunch.error_bands) == set(expected) == set(WAVEFORM_ERROR_BANDS) - {'none'}
    for name, (lower, upper) in expected.items():
        assert bunch.error_bands[name][0].shape == bunch.data.shape
        np.testing.assert_array_equal(bunch.error_bands[name][0], lower)
        np.testing.assert_array_equal(bunch.error_bands[name][1], upper)
    sd = waveforms.std(axis=0, ddof=1)
    assert np.any(sd > 0)
    np.testing.assert_allclose(bunch.error_bands['sd'][1][0], waveforms.mean(axis=0) + sd)
    controller.close()


def test_amplitude_preview_highlights_waveforms_with_cached_resolver(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    amplitude = controller.create_amplitude_view()
    waveform = controller.create_waveform_view()
    gui = GUI(name='AmplitudePreview', config_dir=tempdir)
    amplitude.attach(gui)
    waveform.attach(gui)
    waveform.on_select(cluster_ids=[0])
    spike_ids = waveform._displayed_bunchs[0].spike_ids
    calls = []

    def resolve(ids, name, first_cluster):
        calls.append((ids.copy(), name, first_cluster))
        return np.arange(len(ids), dtype=float)

    controller._resolve_spike_amplitudes = resolve
    emit(
        'amplitude_split_preview_changed',
        amplitude,
        cluster_id=0,
        amplitudes_type='raw',
        threshold=1.5,
    )
    np.testing.assert_array_equal(waveform._highlighted_spike_ids, spike_ids[:2])
    assert waveform._highlighted_spike_color == amplitude.split_preview_color
    assert len(calls) == 1

    # Moving only the threshold must reuse the amplitudes already resolved for
    # the displayed waveform identities.
    emit(
        'amplitude_split_preview_changed',
        amplitude,
        cluster_id=0,
        amplitudes_type='raw',
        threshold=2.5,
    )
    np.testing.assert_array_equal(waveform._highlighted_spike_ids, spike_ids[:3])
    assert len(calls) == 1

    amplitude.split_threshold = 1.5
    emit('selected_channel_changed', waveform)
    assert amplitude.split_threshold is None

    emit(
        'amplitude_split_preview_changed',
        amplitude,
        cluster_id=1,
        amplitudes_type='raw',
        threshold=2.5,
    )
    assert not len(waveform._highlighted_spike_ids)

    amplitude.split_threshold = 0.5
    emit(
        'amplitude_split_preview_changed',
        amplitude,
        cluster_id=0,
        amplitudes_type='raw',
        threshold=amplitude.split_threshold,
    )
    assert len(waveform._highlighted_spike_ids)
    amplitude.dock.close()
    assert not len(waveform._highlighted_spike_ids)
    waveform.dock.close()
    gui.close()
    controller.close()


def test_amplitude_split_data_skips_spike_times(tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    try:
        with patch.object(
            controller,
            '_get_spike_times_reordered',
            side_effect=AssertionError('split data should not load spike times'),
        ):
            bunchs = controller._amplitude_getter(
                [0], name='template', load_all=True, for_split=True
            )
        assert len(bunchs) == 1
        assert bunchs[0].spike_times is None
        assert bunchs[0].spike_ids.shape == bunchs[0].amplitudes.shape
    finally:
        controller.close()


def test_raw_amplitude_threshold_split_is_disabled(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    view = controller.create_amplitude_view()
    try:
        assert view.amplitudes_type == 'raw'
        assert not view._can_set_split_threshold()
    finally:
        view.close()
        controller.close()


def test_amplitude_threshold_split_commits_exact_partition_and_undo_redo(qtbot, tempdir):
    """The sampled preview must commit the exact, all-spike threshold partition."""
    controller = _mock_controller(tempdir, MyControllerFull)
    controller.n_spikes_amplitudes = 3
    controller.n_spikes_waveforms = 8
    supervisor = controller.supervisor
    cluster_id = 0
    original_clusters = controller.model.spike_clusters.copy()
    cluster_spike_ids = np.flatnonzero(original_clusters == cluster_id)
    # The sparse display samples cannot be authoritative: this deterministic
    # pattern gives both sides of the threshold throughout the cluster.
    controller.model.amplitudes = np.full(controller.model.n_spikes, 3.0)
    controller.model.amplitudes[cluster_spike_ids] = np.arange(len(cluster_spike_ids)) % 4
    expected = cluster_spike_ids[controller.model.amplitudes[cluster_spike_ids] < 1.5]
    remaining = np.setdiff1d(cluster_spike_ids, expected)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([cluster_id])
        supervisor.block()
        amplitude = gui.list_views(AmplitudeView)[0]
        waveform = gui.list_views(WaveformView)[0]
        amplitude.amplitudes_type = 'template'
        amplitude.plot()
        waveform.waveforms_type = 'waveforms'
        waveform.plot()

        displayed_amplitudes = next(
            bunch for bunch in amplitude._displayed_bunchs if bunch.cluster_id == cluster_id
        )
        waveform_spike_ids = waveform._displayed_bunchs[0].spike_ids
        missing_from_amplitude = np.setdiff1d(waveform_spike_ids, displayed_amplitudes.spike_ids)
        assert len(missing_from_amplitude)
        assert np.any(np.isin(expected, missing_from_amplitude))

        # Set the transient threshold through the view-level preview contract;
        # waveform classification resolves its own displayed spike identities.
        amplitude.split_threshold = 1.5
        amplitude._replot_displayed_amplitudes()
        emit(
            'amplitude_split_preview_changed',
            amplitude,
            cluster_id=cluster_id,
            amplitudes_type=amplitude.amplitudes_type,
            threshold=amplitude.split_threshold,
        )
        expected_waveform = waveform_spike_ids[
            controller.model.amplitudes[waveform_spike_ids] < amplitude.split_threshold
        ]
        np.testing.assert_array_equal(waveform._highlighted_spike_ids, expected_waveform)

        # This is the same request_split path invoked by the K shortcut.
        supervisor.actions.split()
        supervisor.block()
        after_split = controller.model.spike_clusters.copy()
        split_cluster = after_split[expected]
        remaining_cluster = after_split[remaining]
        assert len(np.unique(split_cluster)) == len(np.unique(remaining_cluster)) == 1
        assert split_cluster[0] != remaining_cluster[0]
        assert not np.any(after_split[cluster_spike_ids] == cluster_id)
        assert amplitude.split_threshold is None
        assert not len(waveform._highlighted_spike_ids)

        supervisor.actions.undo()
        supervisor.block()
        np.testing.assert_array_equal(controller.model.spike_clusters, original_clusters)
        assert amplitude.split_threshold is None

        supervisor.actions.redo()
        supervisor.block()
        redone = controller.model.spike_clusters
        np.testing.assert_array_equal(redone[expected], split_cluster)
        np.testing.assert_array_equal(redone[remaining], remaining_cluster)
    finally:
        gui.close()
        controller.close()


def _ndc_to_window(view, ndc):
    """Pixel position of a point in NDC, through the pan and zoom of a view."""
    panzoom = view.canvas.panzoom
    position = (np.asarray(ndc) + np.asarray(panzoom.pan)) * np.asarray(panzoom._zoom_aspect())
    w, h = view.canvas.get_size()
    return ((position[0] + 1) * w / 2.0, (1 - position[1]) * h / 2.0)


@mark.parametrize('source', ['feature', 'amplitude'])
def test_lasso_preview_shows_in_every_view_the_spikes_the_split_takes(qtbot, tempdir, source):
    """A lasso in the Feature or Amplitude View is previewed in the Feature, Amplitude and
    Waveform views, each on the spikes it shows: these are the shown spikes that the split
    moves to the new cluster."""
    controller = _mock_controller(tempdir, MyControllerFull)
    # The mock model draws new random features at every call: make them stable.
    features = MyModel.features

    def get_features(spike_ids, channel_ids):
        return features[np.asarray(spike_ids)][:, np.asarray(channel_ids), :].copy()

    controller.model.get_features = get_features
    # So do its waveforms.
    controller.model.get_waveforms = _parity_waveforms
    # The Feature View shows a sample of the cluster, the Amplitude View every spike of it.
    controller.n_spikes_features = 100
    supervisor = controller.supervisor
    cluster_id = 0
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([cluster_id])
        supervisor.block()
        feature = gui.list_views(FeatureView)[0]
        amplitude = gui.list_views(AmplitudeView)[0]
        waveform = gui.list_views(WaveformView)[0]
        amplitude.amplitudes_type = 'template'
        amplitude.plot()
        waveform.waveforms_type = 'waveforms'
        waveform.plot()

        if source == 'feature':
            # The lower left half of the subplot of 1A (x) and 0A (y).
            corners = [(-0.95, -0.95), (0.95, -0.95), (-0.95, 0.95)]
            for corner in corners:
                pos = _subplot_point_to_window(feature, (0, 1), corner, NDC)
                mouse_click(qtbot, feature.canvas, pos, modifiers=('Control',))
            assert feature.canvas.lasso.count == 3
        else:
            # The middle half of the recording.
            corners = [(-0.5, -0.95), (0.5, -0.95), (0.5, 0.95), (-0.5, 0.95)]
            for corner in corners:
                pos = _ndc_to_window(amplitude, corner)
                mouse_click(qtbot, amplitude.canvas, pos, modifiers=('Control',))
            assert amplitude.canvas.lasso.count == 4

        displayed = {
            'feature': np.unique(
                np.concatenate(
                    [p.spike_ids for p in feature._hover_points if p.cluster_id == cluster_id]
                )
            ),
            'amplitude': next(
                b.spike_ids for b in amplitude._displayed_bunchs if b.cluster_id == cluster_id
            ),
            'waveform': waveform._displayed_bunchs[0].spike_ids,
        }
        views = {'feature': feature, 'amplitude': amplitude, 'waveform': waveform}
        previewed = {name: v._split_preview_spike_ids.copy() for name, v in views.items()}
        for name, spike_ids in previewed.items():
            # Each view previews some, but not all, of the spikes it shows.
            assert 0 < len(spike_ids) < len(displayed[name]), name
            assert np.all(np.isin(spike_ids, displayed[name]))
        # Each view shows its own sample of the spikes.
        assert len(np.setdiff1d(displayed['amplitude'], displayed['feature']))
        bunch = waveform._displayed_bunchs[0]
        np.testing.assert_array_equal(
            np.sort(bunch.spike_ids[waveform._trace_preview_mask(bunch)]), previewed['waveform']
        )
        # The Waveform View also draws the waveforms of the spikes inside the lasso that the
        # view of the lasso shows and it does not.
        qtbot.waitUntil(lambda: not waveform._preview_wave_timer.isActive())
        (drawn,) = waveform._preview_waves
        not_shown = np.setdiff1d(previewed[source], displayed['waveform'])
        assert len(drawn.spike_ids) == min(len(not_shown), waveform.split_preview_max_spikes)
        assert np.all(np.isin(drawn.spike_ids, not_shown))
        np.testing.assert_array_equal(
            drawn.data, controller._get_spike_waveforms(drawn.spike_ids, bunch.channel_ids)
        )
        assert not waveform.split_preview_waveform_visual._hidden

        supervisor.actions.split()
        supervisor.block()
        after = supervisor.clustering.spike_clusters
        # The spikes of the drawn waveforms are split off with the previewed ones.
        assert len(np.unique(after[np.r_[drawn.spike_ids, previewed[source]]])) == 1
        split_off = np.concatenate(list(previewed.values()))
        kept = np.concatenate(
            [np.setdiff1d(displayed[name], spike_ids) for name, spike_ids in previewed.items()]
        )
        # The previewed spikes of every view are in one new cluster, and the other shown
        # spikes in the other.
        assert len(np.unique(after[split_off])) == 1
        assert len(np.unique(after[kept])) == 1
        assert after[split_off][0] != after[kept][0]
        assert cluster_id not in after[np.concatenate([split_off, kept])]
        # The split clears the lasso and its preview.
        for v in views.values():
            assert v._split_preview is None
            assert not len(v._split_preview_spike_ids)
    finally:
        gui.close()
        controller.close()


def test_waveform_box_preview_shows_in_every_view_the_spikes_the_split_takes(qtbot, tempdir):
    """The spikes passing through the split boxes of the Waveform View are previewed in the
    Feature and Amplitude views, on the spikes each shows, once the Waveform View has counted
    them: these are the shown spikes that the split moves to the new cluster."""
    controller = _mock_controller(tempdir, MyControllerFull)
    controller.model.get_waveforms = _parity_waveforms
    controller.batch_size_split_waveforms = 50
    # The Feature View shows a sample of the cluster.
    controller.n_spikes_features = 100
    supervisor = controller.supervisor
    cluster_id = 0
    cluster_spikes = np.flatnonzero(controller.model.spike_clusters == cluster_id)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([cluster_id])
        supervisor.block()
        feature = gui.list_views(FeatureView)[0]
        amplitude = gui.list_views(AmplitudeView)[0]
        waveform = gui.list_views(WaveformView)[0]
        amplitude.amplitudes_type = 'template'
        amplitude.plot()
        waveform.waveforms_type = 'waveforms'
        waveform.plot()
        waveform.split_preview_delay = 0
        shown_waveforms = waveform._displayed_bunchs[0].spike_ids

        # The large peaks of the even spikes cross this box; the small ones stay below it.
        channel_id = waveform._displayed_bunchs[0].channel_ids[0]
        waveform.add_split_box(WaveformSplitBox(channel_id, -0.05, 0.05, 300.0, 5000.0))
        qtbot.waitUntil(
            lambda: waveform._capture is not None and waveform._capture.state == 'done'
        )

        displayed = {
            'feature': np.unique(
                np.concatenate(
                    [p.spike_ids for p in feature._hover_points if p.cluster_id == cluster_id]
                )
            ),
            'amplitude': next(
                b.spike_ids for b in amplitude._displayed_bunchs if b.cluster_id == cluster_id
            ),
        }
        views = {'feature': feature, 'amplitude': amplitude}
        previewed = {name: v._split_preview_spike_ids.copy() for name, v in views.items()}
        for name, spike_ids in previewed.items():
            np.testing.assert_array_equal(spike_ids, displayed[name][displayed[name] % 2 == 0])
            assert 0 < len(spike_ids) < len(displayed[name]), name
        # The other views preview spikes that the Waveform View does not show.
        assert len(np.setdiff1d(previewed['feature'], shown_waveforms))

        supervisor.actions.split()
        supervisor.block()
        after = supervisor.clustering.spike_clusters
        split_off = np.concatenate(list(previewed.values()))
        kept = np.concatenate(
            [np.setdiff1d(displayed[name], spike_ids) for name, spike_ids in previewed.items()]
        )
        # The previewed spikes of every view are in one new cluster, and the other shown
        # spikes in the other, as every spike of the cluster.
        assert len(np.unique(after[split_off])) == 1
        assert len(np.unique(after[kept])) == 1
        np.testing.assert_array_equal(
            np.unique(after[cluster_spikes[cluster_spikes % 2 == 0]]), after[split_off][:1]
        )
        assert after[split_off][0] != after[kept][0]
        assert not waveform.split_boxes
        for v in (feature, amplitude, waveform):
            assert v._split_preview is None
            assert not len(v._split_preview_spike_ids)
    finally:
        gui.close()
        controller.close()


def _parity_waveforms(spike_ids, channel_ids):
    """Deterministic waveforms: even spikes peak at 1000, odd spikes at 10, on every channel."""
    spike_ids = np.asarray(spike_ids)
    t = np.arange(MyModel.n_samples_waveforms)
    bump = np.exp(-0.5 * ((t - 50) / 1.5) ** 2)
    amplitudes = np.where(spike_ids % 2 == 0, 1000.0, 10.0)
    data = amplitudes[:, np.newaxis, np.newaxis] * bump[np.newaxis, :, np.newaxis]
    return np.repeat(data, len(channel_ids), axis=2)


def test_split_waveforms_cover_every_spike_like_the_display(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    try:
        controller.model.get_waveforms = _parity_waveforms
        controller.batch_size_split_waveforms = 7
        cluster_spikes = np.flatnonzero(controller.model.spike_clusters == 0)

        batches = list(controller._get_split_waveforms(0))
        assert max(len(batch.spike_ids) for batch in batches) <= 7
        spike_ids = np.concatenate([batch.spike_ids for batch in batches])
        np.testing.assert_array_equal(spike_ids, cluster_spikes)
        for batch in batches:
            assert list(batch.channel_ids) == list(controller.get_best_channels(0))

        # Every displayed waveform is classified from exactly the data shown.
        displayed = controller._get_waveforms_with_n_spikes(0, 5)
        data = np.concatenate([batch.data for batch in batches])
        rows = np.searchsorted(spike_ids, displayed.spike_ids)
        np.testing.assert_array_equal(data[rows], displayed.data)
    finally:
        controller.close()


def test_split_waveforms_use_stored_subset_then_raw_data(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    try:
        model = controller.model
        cluster_spikes = np.flatnonzero(model.spike_clusters == 0)
        stored = cluster_spikes[::2]
        unstored = cluster_spikes[1::2]
        model.spike_waveforms = Bunch(spike_ids=stored)
        from_model, from_raw = [], []

        def get_waveforms(spike_ids, channel_ids):
            from_model.append(spike_ids)
            return _parity_waveforms(spike_ids, channel_ids)

        def extract(traces, spike_samples, channel_ids, n_samples_waveforms=None):
            assert traces is model.traces
            from_raw.append(spike_samples)
            return np.zeros((len(spike_samples), n_samples_waveforms, len(channel_ids)))

        model.get_waveforms = get_waveforms
        with patch('phy.apps.base.extract_waveforms', side_effect=extract):
            batches = list(controller._get_split_waveforms(0))
        np.testing.assert_array_equal(np.concatenate(from_model), stored)
        np.testing.assert_array_equal(np.concatenate(from_raw), model.spike_samples[unstored])
        spike_ids = np.sort(np.concatenate([batch.spike_ids for batch in batches]))
        np.testing.assert_array_equal(spike_ids, cluster_spikes)

        # Without raw data, spikes outside the stored subset have no waveform.
        model.traces = None
        assert controller._get_split_waveforms(0) is None
        model.spike_waveforms = Bunch(spike_ids=cluster_spikes)
        assert controller._get_split_waveforms(0) is not None
        # Without a stored subset, the model alone decides whether it can load waveforms.
        model.spike_waveforms = None
        assert controller._get_split_waveforms(0) is not None
    finally:
        controller.close()


def test_spike_waveforms_are_preprocessed_like_the_display(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    try:
        model = controller.model
        model.get_waveforms = _parity_waveforms
        channel_ids = controller.get_best_channels(0)
        spike_ids = np.flatnonzero(model.spike_clusters == 0)[:6]

        # Without a stored subset, the model loads every waveform.
        data = controller._get_spike_waveforms(spike_ids, channel_ids)
        assert data.dtype == np.float32
        assert data.shape == (6, MyModel.n_samples_waveforms, len(channel_ids))
        expected = controller._preprocess_waveforms(_parity_waveforms(spike_ids, channel_ids))
        np.testing.assert_allclose(data, expected, rtol=1e-5)

        # Spikes in a stored subset come from it, the others from the raw data, in the order
        # asked for.
        model.spike_waveforms = Bunch(spike_ids=spike_ids[::2])

        def extract(traces, spike_samples, channel_ids, n_samples_waveforms=None):
            assert traces is model.traces
            return np.zeros((len(spike_samples), n_samples_waveforms, len(channel_ids)))

        with patch('phy.apps.base.extract_waveforms', side_effect=extract):
            data = controller._get_spike_waveforms(spike_ids[::-1], channel_ids)
        stored = np.isin(spike_ids[::-1], spike_ids[::2])
        assert np.all(np.abs(data[stored]).max(axis=(1, 2)) > 0)
        assert np.all(data[~stored] == 0)

        # Without raw data, only the stored waveforms can be loaded.
        model.traces = None
        assert controller._get_spike_waveforms(spike_ids, channel_ids) is None
        assert controller._get_spike_waveforms(spike_ids[::2], channel_ids) is not None
    finally:
        controller.close()


def test_trim_artifact_spikes_of_the_displayed_waveforms(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    supervisor = controller.supervisor
    try:
        spike_ids = supervisor.clustering.spikes_per_cluster[0]
        channel_ids = controller.get_best_channels(0)
        artifact = int(spike_ids[len(spike_ids) // 2])
        rng = np.random.default_rng(0)
        shape = (controller.model.n_spikes, MyModel.n_samples_waveforms)
        noise = rng.normal(size=shape)
        noise[artifact, 40:60] += 500

        def get_waveforms(ids, channels):
            np.testing.assert_array_equal(channels, channel_ids)
            return np.repeat(noise[ids][:, :, np.newaxis], len(channels), axis=2)

        controller.model.get_waveforms = get_waveforms
        controller.get_best_channels = lambda cluster_id: channel_ids
        np.testing.assert_allclose(
            supervisor.spike_waveforms(0, spike_ids[:5]),
            controller._preprocess_waveforms(get_waveforms(spike_ids[:5], channel_ids)),
            rtol=1e-5,
        )
        artifacts, *_ = supervisor._find_artifact_spikes([0], 20)
        assert {c: ids.tolist() for c, ids in artifacts.items()} == {0: [artifact]}
    finally:
        controller.close()


def test_hover_spike_waveform_follows_the_clustering(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    try:
        model = controller.model
        spike_id = int(np.flatnonzero(model.spike_clusters == 3)[0])
        bunch = controller._get_hover_spike_waveform(spike_id)
        channel_ids = controller.get_best_channels(3)
        assert bunch.cluster_id == 3
        assert list(bunch.channel_ids) == list(channel_ids)
        assert bunch.data.shape == (1, MyModel.n_samples_waveforms, len(channel_ids))
        np.testing.assert_array_equal(
            bunch.channel_positions, model.channel_positions[channel_ids]
        )
        assert len(bunch.channel_labels) == len(channel_ids)

        # The live clustering, not the one on disk, gives the spike's cluster.
        controller.supervisor.clustering.split([spike_id])
        new_cluster = int(controller.supervisor.clustering.spike_clusters[spike_id])
        assert new_cluster != 3
        assert controller._get_hover_spike_waveform(spike_id).cluster_id == new_cluster

        # Without waveforms, there is no popup.
        model.get_waveforms = lambda spike_ids, channel_ids: None
        assert controller._get_hover_spike_waveform(spike_id) is None
    finally:
        controller.close()


@mark.parametrize(
    'cls, label',
    [
        (MyControllerTmp, 'template'),
        (MyControllerW, 'mean waveform'),
        (MyControllerFull, 'template'),
        (MyController, None),
    ],
)
def test_hover_waveforms_of_the_views(qtbot, tempdir, cls, label):
    controller = _mock_controller(tempdir, cls)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        scatter = gui.list_views(ClusterScatterView) or [
            gui.create_and_add_view('ClusterScatterView')
        ]
        amplitude = gui.list_views(AmplitudeView) or [gui.create_and_add_view('AmplitudeView')]
        scatter, amplitude = scatter[0], amplitude[0]
        bunch = controller._get_hover_cluster_waveform(2)
        if label is None:
            # Without templates nor waveforms, there is no popup, and no amplitude to show.
            assert bunch is None
            assert scatter.hover_waveform is None
            assert scatter.actions.get('toggle_waveform_on_hover') is None
            assert amplitude is None
            return
        # The spike popup needs the individual waveforms.
        has_waveforms = issubclass(cls, WaveformMixin)
        assert (amplitude.hover_waveform is not None) == has_waveforms
        assert (amplitude.actions.get('toggle_waveform_on_hover') is not None) == has_waveforms
        assert bunch.label == label
        assert bunch.data.shape[-1] == len(bunch.channel_ids)
        assert scatter.hover_waveform == controller._get_hover_cluster_waveform
        assert scatter.actions.get('toggle_waveform_on_hover') is not None
    finally:
        gui.close()
        controller.close()


@mark.parametrize('cls', [MyControllerF, MyControllerFull])
def test_feature_view_highlights_the_hovered_spike_in_the_waveform_view(qtbot, tempdir, cls):
    """Resting the mouse on a point of the Feature View highlights that spike's waveform in
    the Waveform View."""
    controller = _mock_controller(tempdir, cls)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        feature = gui.list_views(FeatureView)[0]
        assert not hasattr(feature, 'hover_waveform')
        action = feature.actions.get('toggle_highlight_waveform_on_hover')
        assert action is not None and action.isChecked()

        cluster_id = 2
        controller.supervisor.select([cluster_id])
        controller.supervisor.block()
        qtbot.wait(50)
        feature.hover_delay = 0
        waveforms = gui.list_views(WaveformView)
        waveform = waveforms[0] if waveforms else None
        if waveform is not None:
            waveform.waveforms_type = 'waveforms'
            waveform.plot()
            assert waveform._dock_visible
        # The most isolated spike of the selected cluster in a subplot of two features, away
        # from the edges, so that no other spike is nearer to the mouse cursor, whose position
        # is rounded to whole pixels.
        entry = next(
            p for p in feature._hover_points if p.cluster_id == cluster_id and p.box == (0, 1)
        )
        points = Range(entry.data_bounds, NDC).apply(np.c_[entry.x, entry.y])
        distances = np.sqrt(((points[:, np.newaxis] - points[np.newaxis]) ** 2).sum(axis=-1))
        np.fill_diagonal(distances, np.inf)
        isolation = distances.min(axis=1)
        isolation[np.abs(points).max(axis=1) > 0.8] = -1
        k = int(np.argmax(isolation))
        spike_id = int(entry.spike_ids[k])
        assert controller.supervisor.clustering.spike_clusters[spike_id] == cluster_id
        pos = _subplot_point_to_window(feature, (0, 1), points[k], NDC)
        mouse_move(qtbot, feature.canvas, pos)
        assert feature._hovered_spike_id == spike_id
        if waveform is None:
            # Without a Waveform View, nothing else happens.
            return

        assert waveform._linked_hover.spike_id == spike_id
        assert not waveform.hover_visual._hidden
        assert waveform.status.endswith(f' · spike {spike_id:,} (cluster {cluster_id})')

        # Leaving the Feature View clears the highlight.
        QApplication.sendEvent(feature.canvas, QEvent(QEvent.Leave))
        assert waveform._linked_hover is None
        assert waveform.hover_visual._hidden

        # A spike of another cluster, such as a background spike, is loaded on the displayed
        # channels, and its cluster comes from the live clustering.
        other = int(np.flatnonzero(controller.supervisor.clustering.spike_clusters == 5)[0])
        emit('spike_hovered', feature, spike_id=other)
        assert waveform._linked_hover.cluster_id == 5
        assert waveform._linked_hover.wave.shape == (
            MyModel.n_samples_waveforms,
            len(waveform.channel_ids),
        )
        assert waveform.status.endswith(f' · spike {other:,} (cluster 5)')

        # A view of another GUI does not change it.
        emit('spike_hovered', object(), spike_id=None)
        assert waveform._linked_hover.spike_id == other
    finally:
        gui.close()
        controller.close()


def test_waveform_box_split_commits_exact_partition_and_undo_redo(qtbot, tempdir):
    """Boxes drawn on a few displayed waveforms must split every matching spike."""
    controller = _mock_controller(tempdir, MyControllerW)
    controller.n_spikes_waveforms = 8
    controller.batch_size_split_waveforms = 50
    controller.model.get_waveforms = _parity_waveforms
    supervisor = controller.supervisor
    cluster_id = 0
    original_clusters = controller.model.spike_clusters.copy()
    cluster_spikes = np.flatnonzero(original_clusters == cluster_id)
    expected = cluster_spikes[cluster_spikes % 2 == 0]
    remaining = cluster_spikes[cluster_spikes % 2 == 1]
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([cluster_id])
        supervisor.block()
        waveform = gui.list_views(WaveformView)[0]
        waveform.waveforms_type = 'waveforms'
        waveform.plot()
        bunch = waveform._displayed_bunchs[0]
        assert len(bunch.spike_ids) < len(cluster_spikes) / 10

        # The large peaks cross this box; the small ones stay below it.
        box = WaveformSplitBox(bunch.channel_ids[0], -0.05, 0.05, 300.0, 5000.0)
        waveform.add_split_box(box)
        n_channels = len(bunch.channel_ids)
        colors = np.broadcast_to(bunch.color, (len(bunch.spike_ids) * n_channels, 4))
        previewed = np.all(colors[::n_channels] == waveform.split_preview_color, axis=1)
        np.testing.assert_array_equal(previewed, bunch.spike_ids % 2 == 0)

        # This is the same request_split path invoked by the K shortcut.
        supervisor.actions.split()
        supervisor.block()
        after_split = controller.model.spike_clusters.copy()
        split_cluster = after_split[expected]
        remaining_cluster = after_split[remaining]
        assert len(np.unique(split_cluster)) == len(np.unique(remaining_cluster)) == 1
        assert split_cluster[0] != remaining_cluster[0]
        assert not np.any(after_split[cluster_spikes] == cluster_id)
        np.testing.assert_array_equal(
            np.flatnonzero(after_split != original_clusters), cluster_spikes
        )
        assert not waveform.split_boxes

        supervisor.actions.undo()
        supervisor.block()
        np.testing.assert_array_equal(controller.model.spike_clusters, original_clusters)
        assert not waveform.split_boxes

        supervisor.actions.redo()
        supervisor.block()
        redone = controller.model.spike_clusters
        np.testing.assert_array_equal(redone[expected], split_cluster)
        np.testing.assert_array_equal(redone[remaining], remaining_cluster)
    finally:
        gui.close()
        controller.close()


def test_waveform_box_split_follows_the_selection(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    controller.n_spikes_waveforms = 8
    controller.model.get_waveforms = _parity_waveforms
    supervisor = controller.supervisor
    original_clusters = controller.model.spike_clusters.copy()
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([0])
        supervisor.block()
        waveform = gui.list_views(WaveformView)[0]
        channel_id = waveform._displayed_bunchs[0].channel_ids[0]
        box = WaveformSplitBox(channel_id, -0.05, 0.05, 300.0, 5000.0)
        waveform.add_split_box(box)

        # Selecting another cluster clears the boxes, even while the view is hidden.
        waveform.dock.hide()
        supervisor.select([1])
        supervisor.block()
        assert not waveform.split_boxes
        waveform.dock.show()
        supervisor.select([0])
        supervisor.block()

        # Two selected clusters cannot be split with boxes.
        supervisor.select([0, 1])
        supervisor.block()
        assert not waveform._can_edit_split_boxes()

        # Without raw data, the split is refused and nothing changes. The refused split still
        # completes its task, as the K shortcut needs.
        supervisor.select([0])
        supervisor.block()
        waveform.add_split_box(box)
        # Like a template model without raw data or stored waveforms.
        controller.model.get_waveforms = lambda spike_ids, channel_ids: None
        supervisor.actions.split()
        supervisor.block()
        assert supervisor.task_logger.has_finished()
        np.testing.assert_array_equal(controller.model.spike_clusters, original_clusters)
        assert len(waveform.split_boxes) == 1
    finally:
        gui.close()
        controller.close()


def _channel_waveforms(spike_ids, channel_ids):
    """Deterministic waveforms whose peak height depends on the spike and on the channel."""
    spike_ids = np.asarray(spike_ids)[:, np.newaxis, np.newaxis]
    channel_ids = np.asarray(channel_ids)[np.newaxis, np.newaxis, :]
    t = np.arange(MyModel.n_samples_waveforms)[np.newaxis, :, np.newaxis]
    bump = np.exp(-0.5 * ((t - 50) / 1.5) ** 2)
    return 100.0 * ((spike_ids * (channel_ids + 3)) % 17) * bump + channel_ids


def test_split_waveforms_load_only_the_box_channels(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    try:
        model = controller.model
        model.get_waveforms = _channel_waveforms
        controller.batch_size_split_waveforms = 50
        cluster_spikes = np.flatnonzero(model.spike_clusters == 0)
        displayed = list(controller.get_best_channels(0))
        assert controller.raw_data_filter.current == 'high_pass'

        everywhere = list(controller._get_split_waveforms(0))
        # Only the channels of the boxes, in the displayed order...
        batches = list(
            controller._get_split_waveforms(0, channel_ids=[displayed[3], displayed[1]])
        )
        assert [len(batch.spike_ids) for batch in batches] == [
            len(batch.spike_ids) for batch in everywhere
        ]
        for batch, full in zip(batches, everywhere):
            assert list(batch.channel_ids) == [displayed[1], displayed[3]]
            assert batch.n_spikes_total == full.n_spikes_total == len(cluster_spikes)
            np.testing.assert_array_equal(batch.spike_ids, full.spike_ids)
            # ...with exactly the filtered values of the displayed channels.
            np.testing.assert_array_equal(batch.data, full.data[..., [1, 3]])

        # Both sources load the channels of the boxes only.
        model.spike_waveforms = Bunch(spike_ids=cluster_spikes[::2])
        loaded = []

        def get_waveforms(spike_ids, channel_ids):
            loaded.append(list(channel_ids))
            return _channel_waveforms(spike_ids, channel_ids)

        def extract(traces, spike_samples, channel_ids, n_samples_waveforms=None):
            loaded.append(list(channel_ids))
            return np.zeros((len(spike_samples), n_samples_waveforms, len(channel_ids)))

        model.get_waveforms = get_waveforms
        with patch('phy.apps.base.extract_waveforms', side_effect=extract):
            list(controller._get_split_waveforms(0, channel_ids=[displayed[2]]))
        assert len(loaded) > 2
        assert all(channels == [displayed[2]] for channels in loaded)

        def channels_of(channel_ids):
            return list(next(controller._get_split_waveforms(0, channel_ids)).channel_ids)

        # A box on a channel that is no longer displayed gets the displayed channels, and
        # the Waveform View rejects the split.
        not_displayed = next(c for c in range(model.n_channels) if c not in displayed)
        assert channels_of([displayed[0], not_displayed]) == displayed
        # A filter that may combine channels, like a common average reference, needs the
        # displayed channels.
        controller.raw_data_filter.add_filter(
            lambda arr, axis=0: arr - arr.mean(axis=-1, keepdims=True), name='car'
        )
        controller.raw_data_filter.set('car')
        assert not controller.raw_data_filter.is_channel_independent()
        assert channels_of([displayed[0]]) == displayed
        controller.raw_data_filter.set('raw')
        assert controller.raw_data_filter.is_channel_independent()
        assert channels_of([displayed[0]]) == [displayed[0]]
    finally:
        controller.close()


def _record_split_waveforms(controller):
    """Record the channels the box split asks for. Call before creating the GUI."""
    requests = []
    get_split_waveforms = controller._get_split_waveforms

    def split_waveforms(cluster_id, channel_ids=None):
        requests.append(channel_ids)
        return get_split_waveforms(cluster_id, channel_ids=channel_ids)

    controller._get_split_waveforms = split_waveforms
    return requests


def test_waveform_box_split_loads_only_the_box_channels(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    controller.n_spikes_waveforms = 8
    controller.batch_size_split_waveforms = 50
    controller.model.get_waveforms = _channel_waveforms
    requests = _record_split_waveforms(controller)
    supervisor = controller.supervisor
    cluster_spikes = np.flatnonzero(controller.model.spike_clusters == 0)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([0])
        supervisor.block()
        waveform = gui.list_views(WaveformView)[0]
        bunch = waveform._displayed_bunchs[0]
        channel_id = bunch.channel_ids[2]
        box = WaveformSplitBox(channel_id, -0.05, 0.05, 700.0, 5000.0)
        waveform.add_split_box(box)

        # The spikes that the boxes select on every displayed channel.
        everywhere = list(controller._get_split_waveforms(0))
        requests.clear()
        expected = np.concatenate(
            [b.spike_ids[waveforms_pass_boxes(b.data, b.channel_ids, [box])] for b in everywhere]
        )
        assert 0 < len(expected) < len(cluster_spikes)
        n_channels = len(bunch.channel_ids)
        colors = np.broadcast_to(bunch.color, (len(bunch.spike_ids) * n_channels, 4))
        previewed = np.all(colors[::n_channels] == waveform.split_preview_color, axis=1)
        np.testing.assert_array_equal(previewed, np.isin(bunch.spike_ids, expected))

        supervisor.actions.split()
        supervisor.block()
        assert requests == [[channel_id]]
        after_split = controller.model.spike_clusters
        remaining = np.setdiff1d(cluster_spikes, expected)
        assert len(np.unique(after_split[expected])) == 1
        assert len(np.unique(after_split[remaining])) == 1
        assert after_split[expected][0] != after_split[remaining][0]
    finally:
        gui.close()
        controller.close()


def test_waveform_box_split_can_be_cancelled(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    controller.n_spikes_waveforms = 8
    controller.batch_size_split_waveforms = 50
    controller.model.get_waveforms = _parity_waveforms
    supervisor = controller.supervisor
    original_clusters = controller.model.spike_clusters.copy()
    cluster_spikes = np.flatnonzero(original_clusters == 0)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([0])
        supervisor.block()
        waveform = gui.list_views(WaveformView)[0]
        # Show the progress from the first batch.
        waveform.split_progress_delay = 0
        channel_id = waveform._displayed_bunchs[0].channel_ids[0]
        box = WaveformSplitBox(channel_id, -0.05, 0.05, 300.0, 5000.0)
        waveform.add_split_box(box)

        # The user clicks Cancel in the progress dialog while the waveforms load.
        cancelled = []

        def get_waveforms(spike_ids, channel_ids):
            dialog = gui.findChild(QProgressDialog)
            if dialog is not None and dialog.isVisible() and not cancelled:
                assert dialog.windowModality() == Qt.WindowModal
                assert dialog.maximum() == len(cluster_spikes)
                cancelled.append(dialog.value())
                qtbot.mouseClick(dialog.findChild(QPushButton), Qt.LeftButton)
            return _parity_waveforms(spike_ids, channel_ids)

        controller.model.get_waveforms = get_waveforms
        assert supervisor.split() is None
        assert cancelled == [50]
        np.testing.assert_array_equal(controller.model.spike_clusters, original_clusters)
        assert waveform.split_boxes == (box,)
        assert 'cancelled' in waveform.dock.status
        qtbot.waitUntil(lambda: not gui.findChildren(QProgressDialog))

        # The boxes can still be committed.
        controller.model.get_waveforms = _parity_waveforms
        supervisor.actions.split()
        supervisor.block()
        after_split = controller.model.spike_clusters
        expected = cluster_spikes[cluster_spikes % 2 == 0]
        assert len(np.unique(after_split[expected])) == 1
        assert not np.any(after_split[cluster_spikes] == 0)
        assert not waveform.split_boxes
    finally:
        gui.close()
        controller.close()


def test_waveform_selected_clusters_share_total_budget(tempdir):
    controller = _mock_controller(tempdir, MyControllerW)
    controller.n_spikes_waveforms = 100
    controller.n_spikes_waveforms_total = 10

    counts = [
        controller._get_waveform_spike_count(cluster_id, cluster_ids=[0, 1, 2])
        for cluster_id in [0, 1, 2]
    ]

    assert counts == [4, 3, 3]
    controller.close()


def test_amplitude_background_has_stable_total_budget(tempdir):
    controller = _mock_controller(tempdir, MyControllerTmp)
    controller.n_spikes_amplitudes = 7
    controller.n_spikes_amplitudes_background = 7
    selected_cluster = 0

    data = controller._amplitude_getter([selected_cluster, None], name='template')
    repeat = controller._amplitude_getter([selected_cluster, None], name='template')
    selected, background = data

    # The selected cluster retains its independent display budget, while all
    # grey background clusters share one fixed budget.
    assert len(selected.spike_ids) == controller.n_spikes_amplitudes
    assert len(background.spike_ids) == controller.n_spikes_amplitudes_background
    np.testing.assert_array_equal(background.spike_ids, repeat[1].spike_ids)
    assert np.all(np.diff(background.spike_ids) >= 0)

    other_clusters = set(controller.get_clusters_on_channel(0)) - {selected_cluster}
    background_clusters = controller.supervisor.clustering.spike_clusters[background.spike_ids]
    assert set(background_clusters).issubset(other_clusters)

    # Lasso/split requests must still retrieve every eligible spike.
    all_data = controller._amplitude_getter(
        [selected_cluster, None], name='template', load_all=True
    )
    expected_background = sum(
        len(controller.supervisor.clustering.spikes_per_cluster[cluster_id])
        for cluster_id in other_clusters
    )
    assert len(all_data[0].spike_ids) == len(
        controller.supervisor.clustering.spikes_per_cluster[selected_cluster]
    )
    assert len(all_data[1].spike_ids) == expected_background
    controller.close()


def test_amplitude_selected_clusters_share_total_budget(tempdir):
    controller = _mock_controller(tempdir, MyControllerTmp)
    controller.n_spikes_amplitudes = 7
    controller.n_spikes_amplitudes_total = 10
    controller.n_spikes_amplitudes_background = 7

    selected_a, selected_b, background = controller._amplitude_getter(
        [0, 1, None], name='template'
    )

    assert len(selected_a.spike_ids) == 5
    assert len(selected_b.spike_ids) == 5
    assert len(background.spike_ids) == 7
    controller.close()


def test_amplitude_background_redistributes_unused_budget():
    # Cluster 0 is empty, cluster 1 has one spike, and cluster 2 has ample
    # capacity. The background budget should be filled while retaining the
    # small nonempty cluster's representation.
    controller = object.__new__(BaseController)
    controller.supervisor = Bunch(clustering=Clustering(np.array([1] + [2] * 100, dtype=np.int64)))

    spike_ids = controller._get_background_amplitude_spike_ids([0, 1, 2], n=5)

    assert len(spike_ids) == 5
    assert len(np.unique(spike_ids)) == 5
    assert np.all(np.diff(spike_ids) >= 0)
    assert 0 in spike_ids


def test_get_firing_rate_honors_get_spike_times_override():
    class OverrideController(BaseController):
        def get_spike_times(self, cluster_id, n=None):
            assert cluster_id == 7
            return np.array([1.25, 2.5])

    controller = object.__new__(OverrideController)
    controller.model = Bunch(duration=3.0)
    bunch = controller._get_firing_rate(7)
    np.testing.assert_array_equal(bunch.data, [1.25, 2.5])
    assert bunch.x_min == 0
    assert bunch.x_max == 3.0


def test_recording_time_unit_updates_compatible_views(qtbot):
    controller = object.__new__(BaseController)
    controller.recording_time_unit = 's'
    controller.recording_time_decimals = 2
    amplitude = AmplitudeView(amplitudes=lambda cluster_ids, load_all=False: None)
    firing_rate = FiringRateView(cluster_stat=lambda cluster_id: Bunch(data=np.array([0.0])))

    class GUI:
        views = [amplitude, firing_rate]

    with (
        patch.object(amplitude.canvas, 'update') as amplitude_update,
        patch.object(firing_rate.canvas, 'update') as firing_rate_update,
    ):
        controller._set_recording_time_unit('hours', GUI())

    assert controller.recording_time_unit == 'h'
    assert amplitude.recording_time_unit == firing_rate.recording_time_unit == 'h'
    assert all(label.endswith(' h') for label in amplitude.canvas.axes.locator.xtext)
    assert all(label.endswith(' h') for label in firing_rate.canvas.axes.locator.xtext)
    amplitude_update.assert_called()
    firing_rate_update.assert_called()

    amplitude.close()
    firing_rate.close()


def test_recording_time_unit_menu(qtbot, tempdir):
    controller = object.__new__(BaseController)
    controller.recording_time_unit = 's'
    controller.recording_time_decimals = 2
    gui = GUI(name='RecordingTimeTest', config_dir=tempdir)
    controller.create_misc_actions(gui)

    seconds = gui.view_actions.get('Seconds')
    minutes = gui.view_actions.get('Minutes')
    hours = gui.view_actions.get('Hours')
    assert seconds.isCheckable() and minutes.isCheckable() and hours.isCheckable()
    assert seconds.isChecked()

    hours.trigger()

    assert controller.recording_time_unit == 'h'
    assert hours.isChecked()
    assert not seconds.isChecked()
    assert not minutes.isChecked()
    assert gui.view_actions.get('2 decimals') is None
    gui.close()


def _kilosort_values(spike_times, acg_threshold=0.2):
    """Return the `ContamPct` and `KSLabel` that Kilosort 4 writes for a spike train."""
    metrics = kilosort_refractoriness(spike_times)
    if metrics is None:
        return 0.0, 'mua'
    contamination, probability = metrics
    label = 'good' if contamination < acg_threshold and probability < 0.2 else 'mua'
    return float(f'{100 * contamination:.1f}'), label


def _sorted_model():
    """Return a mock model as a sorter delivers it, with a refractory cluster 0."""
    model = MyModel()
    clusters = model.spike_clusters
    # Move every spike of cluster 0 within 3 ms of the previous one to cluster 1.
    last = -np.inf
    for spike_id in np.flatnonzero(clusters == 0):
        if model.spike_times[spike_id] - last < 3e-3:
            clusters[spike_id] = 1
        else:
            last = model.spike_times[spike_id]
    model.spike_templates = clusters.copy()
    return model


def test_sorter_metrics_of_split_and_merged_clusters(tempdir):
    model = _sorted_model()
    cluster_ids = np.unique(model.spike_clusters)
    values = {
        c: _kilosort_values(model.spike_times[model.spike_clusters == c]) for c in cluster_ids
    }
    assert values[0][1] == 'good' and values[1][1] == 'mua'
    rng = np.random.default_rng(0)
    next_id = int(cluster_ids.max()) + 1
    model.metadata = {
        'group': {3: 'noise'},
        # A stale value saved for a split cluster by a version that copied a parent's value.
        'ContamPct': {**{c: v[0] for c, v in values.items()}, next_id: 55.5},
        'KSLabel': {c: v[1] for c, v in values.items()},
        # Values that phy cannot reproduce.
        'Amplitude': {c: float(np.round(rng.uniform(10, 100), 1)) for c in cluster_ids},
        # A label that new clusters keep copying from their parent.
        'quality': {0: 'great'},
    }
    saved = {}
    model.save_metadata = lambda name, values: saved.__setitem__(name, dict(values))
    controller = MyControllerTmp(
        dir_path=tempdir,
        config_dir=tempdir / 'config',
        model=model,
        clear_cache=True,
        enable_threading=False,
    )
    supervisor = controller.supervisor
    clustering = supervisor.clustering
    try:
        assert {'ContamPct', 'KSLabel', 'Amplitude', 'quality'} <= set(supervisor.columns)
        assert 'KSLabel' not in supervisor.cluster_meta.fields
        # The sorter's clusters keep the sorter's values.
        assert supervisor.get_cluster_info(5)['Amplitude'] == model.metadata['Amplitude'][5]
        assert supervisor.get_cluster_info(0)['KSLabel'] == 'good'

        # A sorter metric is a computed column: a label cannot replace it for one cluster
        # and empty it for the others.
        supervisor.label('KSLabel', 'mua', cluster_ids=[0])
        assert 'KSLabel' not in supervisor.cluster_meta.fields
        assert supervisor.get_cluster_info(0)['KSLabel'] == 'good'
        assert supervisor.get_cluster_info(1)['KSLabel'] == 'mua'

        def recomputed(cluster_id):
            spike_ids = clustering.spikes_per_cluster[cluster_id]
            return _kilosort_values(model.spike_times[spike_ids])

        # Both halves of the refractory cluster are refractory.
        spike_ids = clustering.spikes_per_cluster[0]
        halves = (np.arange(len(spike_ids)) >= len(spike_ids) // 2).astype(np.int64)
        first, second = clustering.split(spike_ids, halves).added
        assert first == next_id
        for cluster_id in (first, second):
            info = supervisor.get_cluster_info(cluster_id)
            assert (info['ContamPct'], info['KSLabel']) == recomputed(cluster_id)
            assert info['KSLabel'] == 'good'
            assert info['Amplitude'] is None
            assert info['quality'] == 'great'
        assert supervisor.get_cluster_info(first)['ContamPct'] != 55.5

        # Merging a refractory cluster with a contaminated one gives a contaminated cluster.
        merged = clustering.merge([first, 1]).added[0]
        info = supervisor.get_cluster_info(merged)
        assert (info['ContamPct'], info['KSLabel']) == recomputed(merged)
        assert info['KSLabel'] == 'mua'

        # Undoing the merge brings the sorter's clusters and values back.
        clustering.undo()
        clustering.undo()
        assert supervisor.get_cluster_info(0)['KSLabel'] == 'good'
        assert supervisor.get_cluster_info(1)['ContamPct'] == values[1][0]
        clustering.redo()

        # Saving writes the values of every current cluster, recomputed ones included.
        controller.on_save_clustering(
            supervisor,
            clustering.spike_clusters,
            {},
            ('quality', supervisor.get_labels('quality')),
        )
        assert set(saved['ContamPct']) == set(clustering.cluster_ids)
        assert saved['KSLabel'][second] == 'good'
        assert saved['ContamPct'][second] == recomputed(second)[0]
        assert saved['Amplitude'][5] == model.metadata['Amplitude'][5]
        assert saved['Amplitude'][second] is None
        assert saved['quality'][second] == 'great'
    finally:
        controller.close()


def _contaminated_model(keep=0.2):
    """Return a mock model whose clusters are partly refractory.

    Each cluster but the last keeps a fraction `keep` of its spikes that come within 3 ms of
    the previous one, and gives the others to the last cluster. Many clusters then have a
    contamination rate between 0.1 and 0.2, which Kilosort labels differently with its
    `acg_threshold` at 0.1 or 0.2.

    """
    model = MyModel()
    clusters = model.spike_clusters
    rng = np.random.default_rng(0)
    last_cluster = model.n_clusters - 1
    for cluster in range(last_cluster):
        last = -np.inf
        for spike_id in np.flatnonzero(clusters == cluster):
            time = model.spike_times[spike_id]
            if time - last < 3e-3 and rng.random() >= keep:
                clusters[spike_id] = last_cluster
            else:
                last = time
    model.spike_templates = clusters.copy()
    return model


def _halves(spike_ids):
    """Return relative cluster ids that split spikes into their first and second halves."""
    return (np.arange(len(spike_ids)) >= len(spike_ids) // 2).astype(np.int64)


@mark.parametrize('sorter_threshold, configured', [(0.1, 0.2), (0.2, 0.1), (0.1, 0.1)])
def test_kilosort_label_detects_acg_threshold(tempdir, caplog, sorter_threshold, configured):
    model = _contaminated_model()
    other_threshold = 0.3 - sorter_threshold
    cluster_ids = np.unique(model.spike_clusters)
    trains = {c: model.spike_times[model.spike_clusters == c] for c in cluster_ids}
    labels = {c: _kilosort_values(trains[c], sorter_threshold)[1] for c in cluster_ids}
    other = {c: _kilosort_values(trains[c], other_threshold)[1] for c in cluster_ids}
    # The other threshold gives other labels to many of the sorter's clusters.
    assert sum(labels[c] != other[c] for c in cluster_ids) > 0.25 * len(cluster_ids)
    model.metadata = {'KSLabel': labels}
    controller = MyControllerTmp(
        dir_path=tempdir,
        config_dir=tempdir / 'config',
        model=model,
        clear_cache=True,
        enable_threading=False,
    )
    # As a plugin would set it.
    controller.kilosort_acg_threshold = configured
    supervisor = controller.supervisor
    clustering = supervisor.clustering
    try:
        with caplog.at_level(logging.DEBUG, logger='phy'):
            formula = controller._get_sorter_metric_formula('KSLabel')
        assert formula.keywords == {'acg_threshold': sorter_threshold}
        # The detected threshold is logged at the info level when it is not the configured one.
        infos = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.INFO and 'acg_threshold' in r.getMessage()
        ]
        if sorter_threshold == configured:
            assert not infos
        else:
            assert len(infos) == 1 and f'acg_threshold={sorter_threshold}' in infos[0]

        # Clusters created by a split are labeled with the detected threshold. Split a cluster
        # whose halves the two thresholds label differently.
        def half_labels(cluster_id, threshold):
            spike_ids = clustering.spikes_per_cluster[cluster_id]
            halves = _halves(spike_ids)
            return [
                _kilosort_values(model.spike_times[spike_ids[halves == h]], threshold)[1]
                for h in (0, 1)
            ]

        cluster_id = next(
            c
            for c in cluster_ids
            if half_labels(c, sorter_threshold) != half_labels(c, other_threshold)
        )
        expected = half_labels(cluster_id, sorter_threshold)
        spike_ids = clustering.spikes_per_cluster[cluster_id]
        added = clustering.split(spike_ids, _halves(spike_ids)).added
        assert [supervisor.get_cluster_info(c)['KSLabel'] for c in added] == expected
    finally:
        controller.close()


def test_kilosort_label_without_matching_acg_threshold(tempdir):
    model = _contaminated_model()
    cluster_ids = np.unique(model.spike_clusters)
    # Labels that no threshold reproduces.
    model.metadata = {'KSLabel': {c: 'good' if c % 2 else 'mua' for c in cluster_ids}}
    controller = MyControllerTmp(
        dir_path=tempdir,
        config_dir=tempdir / 'config',
        model=model,
        clear_cache=True,
        enable_threading=False,
    )
    clustering = controller.supervisor.clustering
    try:
        assert controller._get_sorter_metric_formula('KSLabel') is None
        spike_ids = clustering.spikes_per_cluster[0]
        added = clustering.split(spike_ids, _halves(spike_ids)).added
        assert all(controller.supervisor.get_cluster_info(c)['KSLabel'] is None for c in added)
    finally:
        controller.close()


def test_sorter_metrics_keep_unreproducible_values_on_disk(tempdir):
    model = _sorted_model()
    clusters = model.spike_clusters
    # An earlier session merged clusters 2 and 3 into cluster 40, whose values the sorter
    # did not compute and phy cannot recompute.
    clusters[np.isin(clusters, (2, 3))] = 40
    loaded_ids = np.unique(clusters)
    first_new = int(loaded_ids.max()) + 1
    computed = {c: _kilosort_values(model.spike_times[clusters == c]) for c in loaded_ids}
    rng = np.random.default_rng(0)
    model.metadata = {
        # Reproducible: computed for clusters that are not the sorter's, even the stale value
        # of cluster 40.
        'ContamPct': {**{c: v[0] for c, v in computed.items()}, 40: 55.5},
        # Not reproducible: the opposite of Kilosort's labels. A stale value is on disk for the
        # id of the first cluster to be created.
        'KSLabel': {
            **{c: 'mua' if v[1] == 'good' else 'good' for c, v in computed.items()},
            first_new: 'good',
        },
        # Not reproducible either.
        'Amplitude': {c: float(np.round(rng.uniform(10, 100), 1)) for c in loaded_ids},
    }
    on_disk = {name: dict(values) for name, values in model.metadata.items()}
    saved = {}
    model.save_metadata = lambda name, values: saved.__setitem__(name, dict(values))
    controller = MyControllerTmp(
        dir_path=tempdir,
        config_dir=tempdir / 'config',
        model=model,
        clear_cache=True,
        enable_threading=False,
    )
    supervisor = controller.supervisor
    clustering = supervisor.clustering
    unreproducible = ('KSLabel', 'Amplitude')

    def recomputed(cluster_id):
        return _kilosort_values(model.spike_times[clustering.spikes_per_cluster[cluster_id]])[0]

    def expected(name):
        """Clusters loaded from disk keep the values on disk, new clusters have none."""
        return {
            c: on_disk[name].get(c) if c in loaded_ids else None for c in clustering.cluster_ids
        }

    def check():
        """Check the displayed values and the values saved for every current cluster."""
        controller.on_save_clustering(supervisor, clustering.spike_clusters, {})
        for name in unreproducible:
            assert saved[name] == expected(name)
            for cluster_id, value in expected(name).items():
                assert supervisor.get_cluster_info(cluster_id)[name] == value
        assert saved['ContamPct'] == {c: recomputed(c) for c in clustering.cluster_ids}

    try:
        assert not controller._is_sorter_cluster(40)
        for name in unreproducible:
            assert controller._get_sorter_metric_formula(name) is None
        assert controller._get_sorter_metric_formula('ContamPct') is not None
        check()
        assert saved['KSLabel'][40] == on_disk['KSLabel'][40]
        assert saved['Amplitude'][40] == on_disk['Amplitude'][40]
        assert saved['ContamPct'][40] == recomputed(40) != 55.5

        # Split the cluster from the earlier session.
        spike_ids = clustering.spikes_per_cluster[40]
        first, second = clustering.split(spike_ids, _halves(spike_ids)).added
        assert first == first_new
        check()
        assert 40 not in saved['KSLabel']
        assert saved['KSLabel'][first] is None
        assert saved['Amplitude'][second] is None

        # Merge a new cluster with a sorter cluster.
        merged = clustering.merge([second, 6]).added[0]
        check()
        assert saved['KSLabel'][merged] is None

        # Undoing brings back the cluster from the earlier session and its values on disk.
        clustering.undo()
        check()
        assert saved['KSLabel'][second] is None
        assert saved['KSLabel'][6] == on_disk['KSLabel'][6]
        clustering.undo()
        check()
        assert saved['KSLabel'][40] == on_disk['KSLabel'][40]
        assert saved['Amplitude'][40] == on_disk['Amplitude'][40]

        # Redoing brings back the clusters without values.
        clustering.redo()
        check()
        assert saved['KSLabel'][first] is None
        clustering.undo()

        # Merge the cluster from the earlier session, then undo.
        merged = clustering.merge([40, 5]).added[0]
        check()
        assert saved['Amplitude'][merged] is None
        clustering.undo()
        check()
        assert saved['Amplitude'][40] == on_disk['Amplitude'][40]
        assert saved['Amplitude'][5] == on_disk['Amplitude'][5]
    finally:
        controller.close()


def test_sorter_metric_formulas_are_cached_per_dataset(tempdir):
    model = _contaminated_model()
    clusters = model.spike_clusters.copy()
    cluster_ids = np.unique(clusters)
    values = {c: _kilosort_values(model.spike_times[clusters == c], 0.1) for c in cluster_ids}
    rng = np.random.default_rng(0)
    metadata = {
        'ContamPct': {c: v[0] for c, v in values.items()},
        'KSLabel': {c: v[1] for c, v in values.items()},
        # Values that phy cannot reproduce.
        'Amplitude': {c: float(np.round(rng.uniform(10, 100), 1)) for c in cluster_ids},
    }
    names = tuple(metadata)
    cache_path = tempdir / '.phy' / 'sorter_metric_formulas.json'

    def open_session(clear_cache=False, **attrs):
        """Open the dataset in a new controller and find the formulas of all sorter metrics.

        Return the name of each metric's formula, and the number of values that each metric
        checked to find it.

        """
        model = MyModel()
        model.spike_clusters = clusters.copy()
        model.spike_templates = clusters.copy()
        model.metadata = {name: dict(values) for name, values in metadata.items()}
        controller = MyControllerTmp(
            dir_path=tempdir,
            config_dir=tempdir / 'config',
            model=model,
            clear_cache=clear_cache,
            enable_threading=False,
        )
        for attr, value in attrs.items():
            setattr(controller, attr, value)
        formulas, n_checked = {}, {}
        try:
            for name in names:
                with patch(
                    'phy.apps.base._metric_values_agree', wraps=_metric_values_agree
                ) as agree:
                    formula = controller._get_sorter_metric_formula(name)
                formulas[name] = None if formula is None else _formula_name(formula)
                n_checked[name] = agree.call_count
            # The formulas, checked or read from the cache, compute the values of new clusters.
            clustering = controller.supervisor.clustering
            spike_ids = clustering.spikes_per_cluster[1]
            halves = _halves(spike_ids)
            for half, cluster_id in enumerate(clustering.split(spike_ids, halves).added):
                info = controller.supervisor.get_cluster_info(cluster_id)
                computed = _kilosort_values(model.spike_times[spike_ids[halves == half]], 0.1)
                assert (info['ContamPct'], info['KSLabel']) == computed
                assert info['Amplitude'] is None
        finally:
            controller.close()
        return formulas, n_checked

    expected = {
        'ContamPct': '_kilosort_contam_pct()',
        'KSLabel': '_kilosort_label(acg_threshold=0.1)',
        'Amplitude': None,
    }
    formulas, n_checked = open_session(clear_cache=True)
    assert formulas == expected
    assert all(n_checked.values())
    assert cache_path.exists()

    # A second session on the same dataset reuses the outcome, with the detected threshold.
    formulas, n_checked = open_session()
    assert formulas == expected
    assert not any(n_checked.values())

    # A changed value on disk invalidates the outcome for this metric only.
    metadata['ContamPct'][0] += 10
    formulas, n_checked = open_session()
    assert formulas == expected
    assert n_checked['ContamPct'] and not n_checked['KSLabel'] and not n_checked['Amplitude']
    formulas, n_checked = open_session()
    assert not any(n_checked.values())

    # So does another configured threshold, which phy tries first.
    formulas, n_checked = open_session(kilosort_acg_threshold=0.1)
    assert formulas == expected
    assert n_checked['KSLabel'] and not n_checked['ContamPct']

    # And a new version of the formulas.
    with patch('phy.apps.base._SORTER_METRIC_FORMULAS_VERSION', -1):
        formulas, n_checked = open_session()
    assert formulas == expected
    assert all(n_checked.values())
    formulas, n_checked = open_session()
    assert all(n_checked.values())

    # A stale or corrupt cache entry falls back to checking the formulas again.
    cache = json.loads(cache_path.read_text())
    cache['KSLabel']['formula'] = '_kilosort_label(acg_threshold=0.3)'
    del cache['Amplitude']['formula']
    cache_path.write_text(json.dumps(cache))
    formulas, n_checked = open_session()
    assert formulas == expected
    assert n_checked['KSLabel'] and n_checked['Amplitude'] and not n_checked['ContamPct']
    cache_path.write_text('{bad')
    formulas, n_checked = open_session()
    assert formulas == expected
    assert all(n_checked.values())

    # Clearing the cache clears the outcome.
    formulas, n_checked = open_session(clear_cache=True)
    assert all(n_checked.values())


def test_cluster_amplitude_follows_splits_and_merges(tempdir):
    controller = _mock_controller(tempdir, MyControllerTmp)
    clustering = controller.supervisor.clustering
    amplitudes = controller.model.amplitudes
    try:
        # A cluster that the sorter made has the amplitude of its template.
        template_amplitude = controller.get_template_amplitude(0)
        assert controller.get_cluster_amplitude(0) == template_amplitude

        # Split cluster 0 into its larger and smaller spikes.
        spike_ids = clustering.spikes_per_cluster[0]
        larger = amplitudes[spike_ids] > np.median(amplitudes[spike_ids])
        up = clustering.split(spike_ids, larger.astype(np.int64))
        large = clustering.spike_clusters[spike_ids[larger][0]]
        small = clustering.spike_clusters[spike_ids[~larger][0]]
        mean = amplitudes[spike_ids].mean()
        assert controller.get_cluster_amplitude(large) == approx(
            template_amplitude * amplitudes[spike_ids[larger]].mean() / mean
        )
        assert controller.get_cluster_amplitude(small) == approx(
            template_amplitude * amplitudes[spike_ids[~larger]].mean() / mean
        )

        # Merging the halves gives the template's amplitude back.
        whole = clustering.merge(up.added).added[0]
        assert controller.get_cluster_amplitude(whole) == approx(template_amplitude)

        # Merging two templates averages their amplitudes over the spikes.
        n0 = len(clustering.spikes_per_cluster[whole])
        n1 = len(clustering.spikes_per_cluster[1])
        merged = clustering.merge([whole, 1]).added[0]
        expected = (n0 * template_amplitude + n1 * controller.get_template_amplitude(1)) / (
            n0 + n1
        )
        assert controller.get_cluster_amplitude(merged) == approx(expected)
    finally:
        controller.close()


def test_amplitude_view_excludes_unavailable_features(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    controller.model.features = None
    try:
        view = controller.create_amplitude_view()
        assert list(view.amplitudes) == ['template']
        view.amplitudes_type = 'feature'
        assert view.amplitudes_type == 'template'
    finally:
        controller.close()


def _merge_evidence_template(template_id):
    """Return a template of `_merge_evidence_model()`: the waveform of a neuron (0), the same
    with noise (1), the same spike with another channel profile (2), the opposite polarity (3),
    or noise. The first channel is the largest."""
    n_samples = MyModel.n_samples_waveforms
    t = np.linspace(-1, 1, n_samples)[:, np.newaxis]
    spike = -np.exp(-(t**2) / 0.01) + 0.3 * np.exp(-((t - 0.2) ** 2) / 0.02)
    profile = np.array([1, 0.6, 0.3, 0.1])
    channel_ids = [3, 2, 4, 1]
    rng = np.random.default_rng(template_id)
    if template_id == 0:
        template = spike * profile
    elif template_id == 1:
        template = spike * profile + 0.05 * rng.normal(size=(n_samples, 4))
    elif template_id == 2:
        template = spike * profile[[1, 0, 2, 3]]
    elif template_id == 3:
        template = -spike * profile
    else:
        template = 0.25 * rng.normal(size=(n_samples, 4))
        channel_ids = [(template_id + i) % MyModel.n_channels for i in range(4)]
    return Bunch(template=template, channel_ids=channel_ids)


def _merge_evidence_model():
    """Return a mock model with a refractory neuron (cluster 0), a neuron of a similar waveform
    (cluster 1), a cluster of 10 spikes whose waveform is less similar (cluster 2), a neuron of
    the opposite polarity (cluster 3), and clusters of other waveforms. Their spike trains are
    unrelated."""
    model = MyModel()
    rng = np.random.default_rng(0)
    duration = 60
    # About 3000 spikes, never closer than 3 ms.
    neuron = np.cumsum(0.003 + rng.exponential(1 / 50 - 0.003, size=4000))
    trains = [neuron[neuron < duration], rng.uniform(0, duration, 1500)]
    trains += [rng.uniform(0, duration, 10), rng.uniform(0, duration, 1200)]
    trains += [rng.uniform(0, duration, 100) for _ in range(4, model.n_clusters)]
    spike_times = np.concatenate(trains)
    order = np.argsort(spike_times, kind='stable')
    model.spike_times = spike_times[order]
    model.spike_samples = np.round(model.spike_times * model.sample_rate).astype(np.int64)
    clusters = np.repeat(np.arange(len(trains)), [len(train) for train in trains])
    model.spike_clusters = clusters[order]
    model.spike_templates = model.spike_clusters.copy()
    model.amplitudes = np.ones(len(spike_times))
    model.metadata = {}
    model.get_template = _merge_evidence_template
    return model


class MyControllerMergeEvidence(MyControllerTmp):
    """With best channels from the templates, as in the Template GUI."""

    def get_best_channels(self, cluster_id):
        template = self.model.get_template(self.get_template_for_cluster(cluster_id))
        return template.channel_ids if template else [0]


def _merge_evidence_controller(tempdir):
    return MyControllerMergeEvidence(
        dir_path=tempdir,
        config_dir=tempdir / 'config',
        model=_merge_evidence_model(),
        clear_cache=True,
        enable_threading=False,
    )


def _merge_evidence_info(similar):
    """Return the ids, similarities and extra values of a ranking, by cluster id."""
    ids = [c for c, _, _ in similar]
    return ids, {c: s for c, s, _ in similar}, {c: info for c, _, info in similar}


def _split_at_random(clustering, cluster_id):
    """Split a cluster's spikes at random in two clusters, and return their ids."""
    spike_ids = clustering.spikes_per_cluster[cluster_id]
    labels = np.random.default_rng(1).integers(0, 2, size=len(spike_ids))
    return clustering.split(spike_ids, labels).added


def test_merge_evidence_similarity_ranking(tempdir):
    controller = _merge_evidence_controller(tempdir)
    clustering = controller.supervisor.clustering
    unrelated, sparse = 1, 2
    try:
        assert controller.similarity == 'primary_channel'
        assert list(controller.similarity_functions) == [
            'primary_channel',
            'merge_evidence',
            'peak_channel',
        ]
        assert controller.similarity_columns == {
            'merge_evidence': ('shape', 'size', 'ccg', 'merged_contam')
        }

        first, second = _split_at_random(clustering, 0)
        similar = controller.merge_evidence_similarity(first)
        ids, similarity, info = _merge_evidence_info(similar)
        assert [s for _, s, _ in similar] == sorted(similarity.values(), reverse=True)
        # The candidates of the primary channel similarity.
        assert set(ids) == {c for c, _ in controller.primary_channel_similarity(first)}
        assert first not in ids

        # The two halves of the refractory neuron have the same shape and a refractory
        # cross-correlogram.
        assert ids[0] == second
        assert similarity[second] == info[second]['shape'] == 1.0
        assert info[second]['size'] == approx(1, abs=0.1)
        assert info[second]['ccg'] == info[second]['merged_contam'] == 0.0

        # The unrelated neuron has a similar shape, and the cross-correlogram of two different
        # neurons: it ranks below a less similar shape without a verdict.
        assert info[unrelated]['shape'] > info[sparse]['shape'] > 0.5
        assert info[unrelated]['ccg'] > 50
        assert similarity[unrelated] == approx(0.5 * info[unrelated]['shape'], abs=1e-3)
        assert ids.index(sparse) < ids.index(unrelated)
        # Too few spikes for a comparison of the spike trains.
        assert info[sparse]['ccg'] is info[sparse]['merged_contam'] is None
        assert similarity[sparse] == approx(info[sparse]['shape'], abs=5e-4)

        # A negative shape keeps its rank, below every positive one, whatever the verdict.
        inverted = 3
        assert info[inverted]['ccg'] is None
        controller.merge_evidence_n_candidates = 100
        _, similarity, info = _merge_evidence_info(controller.merge_evidence_similarity(first))
        assert controller._get_merge_evidence(first, inverted).verdict == 'different'
        assert info[inverted]['shape'] < -0.5
        assert similarity[inverted] == approx(info[inverted]['shape'], abs=5e-4)
        assert info[inverted]['ccg'] > 50

        # The demotion is a setting.
        controller.merge_evidence_demotion = 0.25
        _, demoted, _ = _merge_evidence_info(controller.merge_evidence_similarity(first))
        assert demoted[unrelated] == approx(similarity[unrelated] / 2)
        assert demoted[second] == similarity[second]
        assert demoted[inverted] == similarity[inverted]
    finally:
        controller.close()


def test_merge_evidence_similarity_values(tempdir):
    controller = _merge_evidence_controller(tempdir)
    model = controller.model
    spikes_per_cluster = controller.supervisor.clustering.spikes_per_cluster
    reference = 0
    max_lag = int(round(controller.similarity_max_lag_ms * 1e-3 * model.sample_rate))

    def spike_times(cluster_id):
        return model.spike_times[spikes_per_cluster[cluster_id]]

    try:
        similar = controller.merge_evidence_similarity(reference)
        waveform = controller._get_similarity_waveform(reference)
        shapes = {}
        for c, _, info in similar:
            other = controller._get_similarity_waveform(c)
            channel_ids = np.union1d(waveform.channel_ids, other.channel_ids)
            shape, size = waveform_shape_similarity(
                _waveform_on_channels(waveform, channel_ids),
                _waveform_on_channels(other, channel_ids),
                max_lag=max_lag,
            )
            assert info['shape'] == round(shape, 3)
            assert info['size'] == round(size, 3)
            shapes[c] = shape
        n_candidates = controller.merge_evidence_n_candidates
        assert len(shapes) > n_candidates
        best = sorted(shapes, key=shapes.get, reverse=True)[:n_candidates]

        n_verdicts = Bunch(same=0, different=0)
        for c, s, info in similar:
            if c not in best:
                # Beyond the bound, no spike train comparison.
                assert info['ccg'] is info['merged_contam'] is None
                assert s == shapes[c]
                continue
            # Small clusters, which no correlogram thins: Kilosort's metrics of the pair.
            metrics = pair_refractoriness(spike_times(reference), spike_times(c))
            if metrics is None:
                assert info['ccg'] is info['merged_contam'] is None
                assert len(spike_times(c)) <= 10
                continue
            assert info['ccg'] == float(f'{100 * metrics.ccg_ratio:.1f}')
            assert info['merged_contam'] == float(f'{100 * metrics.merged_ratio:.1f}')
            if metrics.verdict == 'different':
                assert s == min(shapes[c], 0.5 * shapes[c])
                n_verdicts.different += 1
            else:
                assert s == shapes[c]
                n_verdicts.same += metrics.verdict == 'same'
        assert n_verdicts.different >= 1 and n_verdicts.same == 0
    finally:
        controller.close()


def test_merge_evidence_similarity_bound_and_cache(tempdir):
    controller = _merge_evidence_controller(tempdir)
    # Thin the correlograms, so that the subsets, and the values, depend on the order of the
    # two clusters of a pair.
    controller.merge_evidence_max_pairs = 2_000
    clustering = controller.supervisor.clustering
    neuron, unrelated = 0, 1
    times = {c: controller.model.spike_times[clustering.spikes_per_cluster[c]] for c in (0, 1)}
    acgs = {c: estimated_autocorrelogram(times[c], max_pairs=2_000) for c in (0, 1)}
    assert pair_refractoriness(
        times[0], times[1], max_pairs=2_000, autocorrelograms=[acgs[0], acgs[1]]
    ) != pair_refractoriness(
        times[1], times[0], max_pairs=2_000, autocorrelograms=[acgs[1], acgs[0]]
    )

    def compared(calls, cluster_ids):
        """Count the comparisons of the spike trains of two clusters."""
        sizes = [len(times[c]) for c in cluster_ids]
        return sum([len(call.args[0]), len(call.args[1])] == sizes for call in calls)

    try:
        with (
            patch('phy.apps.base.pair_refractoriness', wraps=pair_refractoriness) as compare,
            patch(
                'phy.apps.base.estimated_autocorrelogram', wraps=estimated_autocorrelogram
            ) as acg,
        ):
            # Only the best candidates by shape: the reference's autocorrelogram, and one of
            # each candidate, compared once with the reference.
            controller.merge_evidence_n_candidates = 3
            similar = controller.merge_evidence_similarity(neuron)
            assert (compare.call_count, acg.call_count) == (3, 4)
            _, _, info = _merge_evidence_info(similar)
            assert sum(i['ccg'] is not None for i in info.values()) == 2  # One has 10 spikes.

            # A revisit computes nothing.
            assert controller.merge_evidence_similarity(neuron) == similar
            assert (compare.call_count, acg.call_count) == (3, 4)

            # The other way round, the pair is not compared again, and has the same values.
            _, _, reverse = _merge_evidence_info(controller.merge_evidence_similarity(unrelated))
            assert compared(compare.call_args_list, (neuron, unrelated)) == 1
            assert compared(compare.call_args_list, (unrelated, neuron)) == 0
            for name in ('ccg', 'merged_contam'):
                assert reverse[neuron][name] == info[unrelated][name] is not None

        # The caches are bounded.
        controller._merge_evidence_cache_size = 2
        controller._merge_evidence_autocorrelogram_cache_size = 3
        controller.merge_evidence_n_candidates = 10
        controller.merge_evidence_similarity(5)
        assert len(controller._merge_evidence_pairs) == 2
        assert len(controller._merge_evidence_autocorrelograms) == 3
        assert len(controller._merge_evidence_spike_times) == 2
    finally:
        controller.close()
    # And dropped on close.
    assert not controller._merge_evidence_pairs
    assert not controller._merge_evidence_autocorrelograms
    assert not controller._merge_evidence_spike_times


def test_merge_evidence_similarity_follows_splits_and_merges(tempdir):
    controller = _merge_evidence_controller(tempdir)
    clustering = controller.supervisor.clustering
    try:
        before = controller.merge_evidence_similarity(0)
        first, second = _split_at_random(clustering, 0)

        # The new clusters get values, in their rankings and in the others.
        split = controller.merge_evidence_similarity(first)
        assert split[0][0] == second
        assert split[0][2]['ccg'] == 0.0
        _, _, info = _merge_evidence_info(controller.merge_evidence_similarity(1))
        assert 0 not in info
        assert info[first]['ccg'] > 50 and info[second]['ccg'] > 50

        # The merged cluster has the neuron's spikes and waveform again.
        merged = clustering.merge([first, second]).added[0]
        _, _, info = _merge_evidence_info(controller.merge_evidence_similarity(merged))
        _, _, info_before = _merge_evidence_info(before)
        assert {c: (i['shape'], i['size']) for c, i in info.items()} == {
            c: (i['shape'], i['size']) for c, i in info_before.items()
        }
        assert {c for c, i in info.items() if i['ccg'] is not None} == {
            c for c, i in info_before.items() if i['ccg'] is not None
        }

        # Undo restores the previous rankings.
        clustering.undo()
        assert controller.merge_evidence_similarity(first) == split
        clustering.undo()
        assert controller.merge_evidence_similarity(0) == before
    finally:
        controller.close()


def test_merge_evidence_similarity_without_templates(tempdir):
    controller = _merge_evidence_controller(tempdir)
    # Cluster 4 has no template.
    controller.model.get_template = lambda t: None if t == 4 else _merge_evidence_template(t)
    try:
        assert controller._get_similarity_waveform(4) is None
        # The fallback of the primary channel similarity, without extra values.
        assert controller.merge_evidence_similarity(4) == controller.peak_channel_similarity(4)
        assert controller.merge_evidence_similarity(4)
        # Nor is cluster 4 a candidate, although its best channel is among cluster 5's.
        assert controller.get_best_channels(4)[0] in controller.get_best_channels(5)
        assert 4 not in [c for c, _, _ in controller.merge_evidence_similarity(5)]
    finally:
        controller.close()


# ------------------------------------------------------------------------------
# Base classes
# ------------------------------------------------------------------------------


class MinimalControllerTests:
    # Methods to override
    # --------------------------------------------------------------------------

    @classmethod
    def get_controller(cls, tempdir):
        raise NotImplementedError()

    # Convenient properties
    # --------------------------------------------------------------------------

    @property
    def qtbot(self):
        return self.__class__._qtbot

    @property
    def controller(self):
        return self.__class__._controller

    @property
    def model(self):
        return self.__class__._controller.model

    @property
    def supervisor(self):
        return self.controller.supervisor

    @property
    def cluster_view(self):
        return self.supervisor.cluster_view

    @property
    def similarity_view(self):
        return self.supervisor.similarity_view

    @property
    def cluster_ids(self):
        return self.supervisor.clustering.cluster_ids

    @property
    def gui(self):
        return self.__class__._gui

    @property
    def selected(self):
        return self.supervisor.selected

    @property
    def amplitude_view(self):
        return self.gui.list_views(AmplitudeView)[0]

    # Convenience methods
    # --------------------------------------------------------------------------

    def stop(self):  # pragma: no cover
        """Used for debugging."""
        create_app().exec_()
        self.gui.close()

    def next(self):
        s = self.supervisor
        s.select_actions.next()
        s.block()

    def next_best(self):
        s = self.supervisor
        s.select_actions.next_best()
        s.block()

    def label(self, name, value):
        s = self.supervisor
        s.actions.label(name, value)
        s.block()

    def merge(self):
        s = self.supervisor
        s.actions.merge()
        s.block()

    def split(self):
        s = self.supervisor
        s.actions.split()
        s.block()

    def undo(self):
        s = self.supervisor
        s.actions.undo()
        s.block()

    def redo(self):
        s = self.supervisor
        s.actions.redo()
        s.block()

    def move(self, w):
        s = self.supervisor
        getattr(s.actions, f'move_{w}')()
        s.block()

    def lasso(self, view, scale=1.0):
        w, h = view.canvas.get_size()
        w *= scale
        h *= scale
        mouse_click(self.qtbot, view.canvas, (1, 1), modifiers=('Control',))
        mouse_click(self.qtbot, view.canvas, (w - 1, 1), modifiers=('Control',))
        mouse_click(self.qtbot, view.canvas, (w - 1, h - 1), modifiers=('Control',))
        mouse_click(self.qtbot, view.canvas, (1, h - 1), modifiers=('Control',))

    # Fixtures
    # --------------------------------------------------------------------------

    @classmethod
    def setUpClass(cls):
        Debouncer.delay = 1
        cls._qtbot = QtBot(create_app())
        cls._tempdir_ = tempfile.mkdtemp()
        cls._tempdir = Path(cls._tempdir_)
        cls._controller = cls.get_controller(cls._tempdir)
        cls._create_gui()

    @classmethod
    def tearDownClass(cls):
        if os.environ.get('PHY_TEST_STOP', None):  # pragma: no cover
            cls._qtbot.stop()
        cls._close_gui()
        cls._controller.close()
        shutil.rmtree(cls._tempdir_)

    @classmethod
    def _create_gui(cls):
        cls._gui = cls._controller.create_gui(do_prompt_save=False)
        s = cls._controller.supervisor
        b = Barrier()
        connect(b('cluster_view'), event='ready', sender=s.cluster_view)
        connect(b('similarity_view'), event='ready', sender=s.similarity_view)
        with cls._qtbot.waitExposed(cls._gui):
            cls._gui.show()
        # cls._qtbot.addWidget(cls._gui)
        b.wait()

    @classmethod
    def _close_gui(cls):
        cls._gui.close()
        cls._gui.deleteLater()
        cls._qtbot.wait(100)

        # NOTE: make sure all callback functions are unconnected at the end of the tests
        # to avoid side-effects and spurious dependencies between tests.
        reset()


class BaseControllerTests(MinimalControllerTests):
    # Common test methods
    # --------------------------------------------------------------------------

    def test_common_01(self):
        """Select one cluster."""
        self.supervisor.select_actions.reset_wizard()
        self.supervisor.block()
        self.next_best()
        self.assertEqual(len(self.selected), 1)

    def test_common_02(self):
        """Select one similar cluster."""
        self.next()
        self.assertEqual(len(self.selected), 2)

    def test_common_03(self):
        """Select another similar cluster."""
        self.next()
        self.assertEqual(len(self.selected), 2)

    def test_common_04(self):
        """Merge the selected clusters."""
        self.merge()
        self.assertEqual(len(self.selected), 1)

    def test_common_05(self):
        """Select a similar cluster."""
        self.next()
        self.assertEqual(len(self.selected), 2)

    def test_common_06(self):
        """Undo/redo the merge several times."""
        for _ in range(3):
            self.undo()
            self.assertEqual(len(self.selected), 2)

            self.redo()
            self.assertEqual(len(self.selected), 2)

    def test_common_07(self):
        """Move action."""
        self.move('similar_to_noise')
        self.assertEqual(len(self.selected), 2)

    def test_common_08(self):
        """Move action."""
        self.move('best_to_good')
        self.assertEqual(len(self.selected), 1)

    def test_common_09(self):
        """Label action."""
        self.next()

        @connect(sender=self.supervisor)
        def on_cluster(sender, up):
            cls = self.__class__
            cls._label_name, cls._label_value = 'new_label', up.metadata_value

        self.label('new_label', 3)

        unconnect(on_cluster)

    def test_common_10(self):
        self.supervisor.save()

    def test_common_11(self):
        s = self.controller.selection
        self.assertEqual(s.cluster_ids, self.selected)
        self.gui.view_actions.toggle_spike_reorder(True)
        self.gui.view_actions.switch_raw_data_filter()


class GlobalViewsTests:
    def test_global_filter_1(self):
        self.next()
        cv = self.supervisor.cluster_view
        emit('table_filter', cv, self.cluster_ids[::2])

    def test_global_sort_1(self):
        cv = self.supervisor.cluster_view
        emit('table_sort', cv, self.cluster_ids[::-1])


# ------------------------------------------------------------------------------
# Mock test cases
# ------------------------------------------------------------------------------


class MockControllerTests(MinimalControllerTests, GlobalViewsTests, unittest.TestCase):
    """Empty mock controller."""

    @classmethod
    def get_controller(cls, tempdir):
        return _mock_controller(tempdir, MyController)

    @mark.filterwarnings(
        'ignore:Parsing dates involving a day of month without a year specified is ambiguious:DeprecationWarning'
    )
    def test_create_ipython_view(self):
        view = self.gui.create_and_add_view('IPythonView')
        view.stop()
        view.dock.close()
        self.qtbot.wait(100)

    def test_create_raster_view(self):
        view = self.gui.create_and_add_view('RasterView')
        mouse_click(self.qtbot, view.canvas, (10, 10), modifiers=('Control',))
        view.actions.next_color_scheme()

    def test_correlogram_view_settings(self):
        view = self.gui.list_views(CorrelogramView)[0]
        values = {
            'use_per_cluster': True,
            'per_cluster': 1234,
            'use_total': False,
            'total': 5678,
            'bin_size': 2.0,
            'window_size': 100.0,
            'refractory_period': 3.0,
        }
        with patch('phy.apps.base.view_settings_dialog', return_value=values):
            view.actions.get('View settings').trigger()
        self.assertEqual(self.controller.n_spikes_correlograms, 1234)
        self.assertIsNone(self.controller.n_spikes_correlograms_total)
        self.assertEqual(view.bin_size, 0.002)
        self.assertEqual(view.window_size, 0.1)
        self.assertEqual(view.refractory_period, 0.003)
        self.controller.n_spikes_correlograms = 100000
        self.controller.n_spikes_correlograms_total = None


class MockControllerWTests(MinimalControllerTests, unittest.TestCase):
    """Mock controller with waveforms."""

    @classmethod
    def get_controller(cls, tempdir):
        return _mock_controller(tempdir, MyControllerW)

    @property
    def waveform_view(self):
        return self.gui.list_views(WaveformView)[0]

    def test_waveform_view(self):
        self.waveform_view.actions.toggle_mean_waveforms(True)
        self.waveform_view.actions.next_waveforms_type()
        self.waveform_view.actions.change_n_spikes_waveforms(200)

    def test_waveform_view_settings(self):
        values = {
            'use_per_cluster': True,
            'per_cluster': 321,
            'use_total': True,
            'total': 654,
        }
        with patch('phy.apps.base.view_settings_dialog', return_value=values):
            self.waveform_view.actions.get('View settings').trigger()
        self.assertEqual(self.controller.n_spikes_waveforms, 321)
        self.assertEqual(self.controller.n_spikes_waveforms_total, 654)
        self.controller.n_spikes_waveforms = 100
        self.controller.n_spikes_waveforms_total = None

    def test_mean_amplitudes(self):
        self.next()
        self.assertTrue(self.controller.get_mean_spike_raw_amplitudes(self.selected[0]) >= 0)

    def test_waveform_select_channel(self):
        self.amplitude_view.amplitudes_type = 'raw'

        fv = self.waveform_view
        # Select channel in waveform view.
        w, h = fv.canvas.get_size()
        w, h = w / 2, h / 2
        x, y = w / 2, h / 2
        mouse_click(self.qtbot, fv.canvas, (x, y), button='Left', modifiers=('Control',))


class MockControllerFTests(MinimalControllerTests, unittest.TestCase):
    """Mock controller with features."""

    @classmethod
    def get_controller(cls, tempdir):
        return _mock_controller(tempdir, MyControllerF)

    @property
    def feature_view(self):
        return self.gui.list_views(FeatureView)[0]

    def test_feature_view_split(self):
        self.next()
        n = max(self.cluster_ids)
        self.lasso(self.feature_view, 0.1)
        self.split()
        # Split one cluster => Two new clusters should be selected after the split.
        self.assertEqual(self.selected[:2], [n + 1, n + 2])

    def test_feature_view_toggle_spike_reorder(self):
        self.gui.view_actions.toggle_spike_reorder(True)

    def test_select_feature(self):
        self.next()

        fv = self.feature_view
        # Select feature in feature view.
        w, h = fv.canvas.get_size()
        w, h = w / 4, h / 4
        x, y = w / 2, h / 2
        mouse_click(self.qtbot, fv.canvas, (x, y), button='Right', modifiers=('Alt',))


class MockControllerTTests(GlobalViewsTests, MinimalControllerTests, unittest.TestCase):
    """Mock controller with traces."""

    @classmethod
    def get_controller(cls, tempdir):
        return _mock_controller(tempdir, MyControllerT)

    @property
    def trace_view(self):
        return self.gui.list_views(TraceView)[0]

    def test_trace_view(self):
        self.trace_view.actions.go_to_next_spike()
        self.trace_view.actions.go_to_previous_spike()
        self.trace_view.actions.toggle_highlighted_spikes(True)
        mouse_click(self.qtbot, self.trace_view.canvas, (100, 100), modifiers=('Control',))
        mouse_click(self.qtbot, self.trace_view.canvas, (150, 100), modifiers=('Shift',))
        emit('select_time', self, 0)
        self.trace_view.actions.next_color_scheme()

    def test_trace_view_channel_shanks(self):
        # The trace views order the channels by the model's shanks, shank then depth by default.
        model = self.controller.model
        view = self.trace_view
        assert view.channel_shanks is model.channel_shanks
        assert view.channel_sort == 'shank_depth'
        # The Trace Image View is given the same groups.
        groups = self.controller._trace_channel_groups()
        assert groups['channel_shanks'] is model.channel_shanks
        assert groups['channel_probes'] is None


class MockControllerTmpTests(MinimalControllerTests, unittest.TestCase):
    """Mock controller with templates."""

    @classmethod
    def get_controller(cls, tempdir):
        return _mock_controller(tempdir, MyControllerTmp)

    @property
    def template_view(self):
        return self.gui.list_views(TemplateView)[0]

    def test_template_view_select(self):
        mouse_click(self.qtbot, self.template_view.canvas, (100, 100), modifiers=('Control',))
        mouse_click(self.qtbot, self.template_view.canvas, (150, 100), modifiers=('Shift',))

    def test_mean_amplitudes(self):
        self.next()
        self.assertTrue(self.controller.get_mean_spike_template_amplitudes(self.selected[0]) >= 0)

    def test_amplitude_view_settings(self):
        values = {
            'use_per_cluster': True,
            'per_cluster': 123,
            'use_total': True,
            'total': 456,
            'background': 789,
        }
        with patch('phy.apps.base.view_settings_dialog', return_value=values):
            self.amplitude_view.actions.get('View settings').trigger()
        self.assertEqual(self.controller.n_spikes_amplitudes, 123)
        self.assertEqual(self.controller.n_spikes_amplitudes_total, 456)
        self.assertEqual(self.controller.n_spikes_amplitudes_background, 789)
        self.controller.n_spikes_amplitudes = 10000
        self.controller.n_spikes_amplitudes_total = None
        self.controller.n_spikes_amplitudes_background = 10000

    def test_split_template_amplitude(self):
        self.next()
        self.amplitude_view.amplitudes_type = 'template'
        self.controller.get_amplitudes(self.selected[0], load_all=True)
        self.amplitude_view.plot()
        self.lasso(self.amplitude_view)
        self.split()


class MockControllerFullTests(MinimalControllerTests, unittest.TestCase):
    """Mock controller with all views."""

    @classmethod
    def get_controller(cls, tempdir):
        return _mock_controller(tempdir, MyControllerFull)

    def test_filter(self):
        rdf = self.controller.raw_data_filter

        @rdf.add_filter
        def diff(arr, axis=0):  # pragma: no cover
            out = np.zeros_like(arr)
            if axis == 0:
                out[1:, ...] = np.diff(arr, axis=axis)
            elif axis == 1:
                out[:, 1:, ...] = np.diff(arr, axis=axis)
            return out

        self.gui.view_actions.switch_raw_data_filter()
        self.gui.view_actions.switch_raw_data_filter()

        rdf.set('diff')
        assert rdf.current == 'diff'

    def test_y1_close_view(self):
        s = self.selected
        self.next_best()
        assert s != self.selected
        fv = self.gui.get_view(FeatureView)
        wv = self.gui.get_view(WaveformView)
        assert self.selected == wv.cluster_ids
        fv.dock.close()
        s = self.selected
        self.next_best()
        assert s != self.selected
        assert self.selected == wv.cluster_ids

    def test_z1_close_all_views(self):
        self.next()

        for view in self.gui.views:
            view.dock.close()
            self.qtbot.wait(200)

    def test_z2_open_all_views(self):
        for view_cls in self.controller.view_creator.keys():
            self.gui.create_and_add_view(view_cls)
            self.qtbot.wait(200)

    def test_z3_select(self):
        self.next()
        self.next()

    def test_z4_open_new_views(self):
        for view_cls in self.controller.view_creator.keys():
            self.gui.create_and_add_view(view_cls)
            self.qtbot.wait(200)

    def test_z5_select(self):
        self.next_best()
        self.next()
