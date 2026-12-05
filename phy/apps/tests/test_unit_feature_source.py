"""Tests of the features of the clusters of a dataset."""

import numpy as np
from phylib.io.model import load_model
from phylib.io.tests.conftest import _make_dataset
from phylib.utils import Bunch
from pytest import fixture

from phy.cluster._unit_features import FEATURE_GROUPS, FEATURE_NAMES

from .._unit_feature_source import (
    N_RAW_SPIKES,
    UnitFeatureSource,
    dataset_identity,
    spikes_digest,
)
from .._utils import _close_trace_reader

RAW = [FEATURE_NAMES.index(name) for name in FEATURE_GROUPS['raw']]
OTHERS = [i for i in range(len(FEATURE_NAMES)) if i not in RAW]
RAW_N_SPIKES = FEATURE_NAMES.index('raw_n_spikes')


def _has_no_raw(features):
    """Whether no raw waveform was used: the number of raw spikes is 0, the rest is missing."""
    n_missing = int(np.sum(np.isnan(features.values[RAW])))
    return features.values[RAW_N_SPIKES] == 0 and n_missing == len(RAW) - 1


def _close(model):
    """Close the files of a model, raw data included, so that Windows can delete them."""
    _close_trace_reader(getattr(model, 'traces', None))
    model.close()


@fixture
def model(tempdir):
    model = load_model(_make_dataset(tempdir, param='dense', has_spike_attributes=False))
    yield model
    _close(model)


def _largest_cluster(model):
    cluster_ids, counts = np.unique(model.spike_clusters, return_counts=True)
    return np.flatnonzero(model.spike_clusters == cluster_ids[np.argmax(counts)])


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def test_dataset_identity(model):
    identity = dataset_identity(model)
    assert len(identity) == 16
    assert dataset_identity(model) == identity
    # The identity is that of the sorted spikes, not of the curation.
    spike_clusters = model.spike_clusters.copy()
    model.spike_clusters = spike_clusters + 1
    assert dataset_identity(model) == identity
    model.spike_clusters = spike_clusters
    other = Bunch(spike_samples=model.spike_samples + 1, spike_templates=model.spike_templates)
    assert dataset_identity(other) != identity

    assert spikes_digest([1, 2, 3]) == spikes_digest(np.array([1, 2, 3]))
    assert spikes_digest([1, 2, 3]) != spikes_digest([1, 2, 4])


def test_features(model):
    source = UnitFeatureSource(model)
    assert source.has_raw
    assert source.description == {
        'sample_rate': 25000.0,
        'templates_normalized': source.normalized,
    }
    spike_ids = _largest_cluster(model)
    features = source.features(spike_ids)
    assert np.all(np.isfinite(features.waveform))
    assert features.waveform.min() == -1
    assert not _has_no_raw(features)
    assert features.values[RAW_N_SPIKES] == min(len(spike_ids), N_RAW_SPIKES)
    assert features.values[FEATURE_NAMES.index('log10_n_spikes')] == np.log10(len(spike_ids))

    # The same spikes give the same features, whatever their order of computation.
    source.features(spike_ids[:3])
    again = UnitFeatureSource(model).features(spike_ids)
    assert _same(again.values, features.values)
    assert np.array_equal(again.waveform, features.waveform)

    assert source.features(np.array([], dtype=np.int64)) is None


def test_features_without_raw_data(model, tempdir):
    spike_ids = _largest_cluster(model)
    reference = UnitFeatureSource(model).features(spike_ids)

    def assert_no_raw(features):
        assert _has_no_raw(features)
        assert _same(features.values[OTHERS], reference.values[OTHERS])
        assert np.array_equal(features.waveform, reference.waveform)

    # Not asked for.
    source = UnitFeatureSource(model, use_raw=False)
    assert not source.has_raw
    assert_no_raw(source.features(spike_ids))

    # Unreadable.
    source = UnitFeatureSource(model)
    get_waveforms = model.get_waveforms

    def fail(spike_ids, channel_ids):
        raise OSError('unreadable')

    model.get_waveforms = fail
    assert_no_raw(source.features(spike_ids))

    # Not the waveforms that were asked for.
    model.get_waveforms = lambda spike_ids, channel_ids: None
    assert_no_raw(source.features(spike_ids))
    model.get_waveforms = lambda spike_ids, channel_ids: get_waveforms(spike_ids, channel_ids)[1:]
    assert_no_raw(source.features(spike_ids))

    # A channel without data is not a flat signal.
    def zero_channel(spike_ids, channel_ids):
        data = np.array(get_waveforms(spike_ids, channel_ids))
        data[:, :, -1] = 0
        return data

    model.get_waveforms = zero_channel
    assert_no_raw(source.features(spike_ids))

    model.get_waveforms = get_waveforms
    assert _same(source.features(spike_ids).values, reference.values)


def test_features_with_stored_waveforms_of_some_spikes(model):
    source = UnitFeatureSource(model)
    spike_ids = _largest_cluster(model)
    asked = []
    rng = np.random.default_rng(0)

    def spy(spike_ids, channel_ids):
        asked.append(list(spike_ids))
        return rng.normal(size=(len(spike_ids), model.n_samples_waveforms, len(channel_ids)))

    model.get_waveforms = spy
    # Only the spikes that have stored waveforms are read.
    model.spike_waveforms = Bunch(spike_ids=spike_ids[::2])
    features = source.features(spike_ids)
    assert asked == [list(spike_ids[::2])]
    assert features.values[RAW_N_SPIKES] == len(spike_ids[::2])

    # No stored waveform for this cluster.
    model.spike_waveforms = Bunch(spike_ids=np.array([], dtype=np.int64))
    features = source.features(spike_ids)
    assert len(asked) == 1
    assert _has_no_raw(features)


def test_features_of_dataset_without_raw_data(tempdir):
    model = load_model(_make_dataset(tempdir, param='misc', has_spike_attributes=False))
    try:
        source = UnitFeatureSource(model)
        assert not source.has_raw
        features = source.features(_largest_cluster(model))
        assert _has_no_raw(features)
        assert np.all(np.isfinite(features.waveform))
    finally:
        _close(model)
