"""Test the correction of the channels of the PC features exported by Kilosort 4."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.io.model import from_sparse, load_model
from phylib.io.tests.conftest import _make_dataset
from phylib.utils import Bunch
from pytest import fixture, mark

from phy.apps.base import FeatureMixin

from .._kilosort_features import kilosort_feature_channels

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

N_CHANNELS = 8
N_LOC = 4
N_PCS = 3
# Channels of the features of every detection template when the spikes are extracted.
DETECTION_CHANNELS = np.array([[0, 1, 2, 3], [2, 3, 1, 4], [5, 6, 7, 4]])


def _spikes(shared=True):
    """Clusters and detection templates of spikes. The detection template 1 has spikes in
    clusters 0 and 1 if `shared` is True."""
    templates = np.repeat([0, 1, 1, 2], 50)
    clusters = np.repeat([0, 0, 1, 2] if shared else [0, 1, 1, 2], 50)
    return clusters, templates


def _export(clusters, templates, own_spikes_only=False):
    """Export features like `kilosort.postprocessing.make_pc_features()`.

    Return the features of every spike on every channel, and the `sparse_features` of the model.
    With `own_spikes_only=True`, only the spikes of a cluster are moved for this cluster.

    """
    rng = np.random.default_rng(0)
    gain = np.array([9, 7, 6, 3, 8, 5, 4, 2])[np.newaxis, :, np.newaxis]
    dense = gain + rng.normal(size=(len(clusters), N_CHANNELS, N_PCS))
    data = np.stack([dense[i, DETECTION_CHANNELS[t]] for i, t in enumerate(templates)])
    cols = np.zeros((clusters.max() + 1, N_LOC), dtype=np.int64)
    for cluster in np.unique(clusters):
        found = np.unique(templates[clusters == cluster])
        spikes = np.flatnonzero(np.isin(templates, found))
        if own_spikes_only:
            spikes = spikes[clusters[spikes] == cluster]
        moved = np.zeros((len(spikes), N_CHANNELS, N_PCS))
        for k, spike in enumerate(spikes):
            moved[k, DETECTION_CHANNELS[templates[spike]]] = data[spike]
        # Only the channels of these detection templates are sorted.
        channels = np.unique(DETECTION_CHANNELS[found])
        norm = np.linalg.norm(moved.mean(axis=0)[channels], axis=1)
        order = channels[np.argsort(-norm, kind='stable')[:N_LOC]]
        data[spikes] = moved[:, order]
        cols[cluster] = order
    return dense, Bunch(data=data, cols=cols, rows=None)


def _save(path, templates, version=None):
    # `iCC` has the channels nearest to every channel, `iU` the best channel of the templates.
    channels = np.zeros((N_LOC, N_CHANNELS), dtype=np.int64)
    best = np.array([0, 2, 5])
    channels[:, best] = DETECTION_CHANNELS.T
    np.save(path / 'ops.npy', {'iCC': channels, 'iU': best})
    np.save(path / 'spike_detection_templates.npy', templates)
    if version:
        (path / 'kilosort4.log').write_text(f'INFO     Kilosort version {version}\n')


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_moved_features_are_found_on_their_actual_channels(tmp_path):
    clusters, templates = _spikes()
    dense, sparse = _export(clusters, templates)
    _save(tmp_path, templates)
    channel_ids = np.arange(N_CHANNELS)

    # The channels in the file are wrong for some spikes.
    in_file = from_sparse(sparse.data, sparse.cols[clusters], channel_ids)
    stored = in_file.any(axis=2)
    assert not np.allclose(in_file[stored], dense[stored])

    out = kilosort_feature_channels(tmp_path, clusters, sparse)
    np.testing.assert_array_equal(out.spike_rows, templates)
    actual = from_sparse(sparse.data, out.cols[out.spike_rows], channel_ids)
    stored = actual.any(axis=2)
    np.testing.assert_array_equal(actual[stored], dense[stored])
    # No stored value is lost.
    assert stored.sum() == sparse.data.any(axis=2).sum()


def test_right_channels_are_kept(tmp_path):
    clusters, templates = _spikes(shared=False)
    _, sparse = _export(clusters, templates)
    _save(tmp_path, templates, version='4.1.7')
    assert kilosort_feature_channels(tmp_path, clusters, sparse) is None


@mark.parametrize('version', [None, '4.1.7'])
def test_a_right_export_of_shared_templates_is_not_changed(tmp_path, version):
    """The zeros tell that the features were moved once, whatever the version."""
    clusters, templates = _spikes()
    dense, sparse = _export(clusters, templates, own_spikes_only=True)
    _save(tmp_path, templates, version=version)
    in_file = from_sparse(sparse.data, sparse.cols[clusters], np.arange(N_CHANNELS))
    stored = in_file.any(axis=2)
    np.testing.assert_array_equal(in_file[stored], dense[stored])
    assert kilosort_feature_channels(tmp_path, clusters, sparse) is None


@mark.parametrize('version, corrected', [('4.1.7', True), ('99.0.0', False), (None, False)])
def test_version_decides_when_zeros_cannot_tell(tmp_path, version, corrected):
    """Two detection templates on the same channels, in another order, leave no zeros."""
    detection = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
    clusters = np.repeat([0, 0, 1], 50)
    templates = np.repeat([0, 1, 1], 50)
    data = np.random.default_rng(0).normal(size=(150, N_LOC, N_PCS)) + 5
    sparse = Bunch(data=data, cols=np.array([[1, 0, 2, 3], [0, 1, 2, 3]]), rows=None)
    _save(tmp_path, templates, version=version)
    channels = np.zeros((N_LOC, N_CHANNELS), dtype=np.int64)
    channels[:, [0, 3]] = detection.T
    np.save(tmp_path / 'ops.npy', {'iCC': channels, 'iU': np.array([0, 3])})
    assert (kilosort_feature_channels(tmp_path, clusters, sparse) is not None) is corrected


def test_datasets_without_kilosort_files_are_not_changed(tmp_path):
    clusters, templates = _spikes()
    _, sparse = _export(clusters, templates)
    assert kilosort_feature_channels(tmp_path, clusters, sparse) is None
    assert kilosort_feature_channels(tmp_path, clusters, None) is None


@fixture
def controller(tmp_path):
    """The feature methods of the controller, on a dataset with moved features."""
    clusters, templates = _spikes()
    dense, sparse = _export(clusters, templates)
    _save(tmp_path, templates)

    class Controller(FeatureMixin):
        model = Bunch(
            dir_path=tmp_path,
            spike_templates=clusters,
            sparse_features=sparse,
            features=sparse.data,
        )

        def _get_channel_labels(self, channel_ids):
            return [str(c) for c in channel_ids]

        def get_spike_ids(self, cluster_id, n=None):
            return np.flatnonzero(clusters == cluster_id)

        def get_best_channels(self, cluster_id):
            return np.arange(N_CHANNELS)

    out = Controller()
    out.dense = dense
    return out


def test_controller_uses_actual_channels_and_tells_missing_features(controller):
    channel_ids = np.arange(N_CHANNELS)
    spike_ids = np.arange(len(controller.dense))
    bunch = controller._get_spike_features(spike_ids, channel_ids)
    assert bunch.missing.any() and not bunch.missing.all()
    # Plugins read `data` as finite numbers.
    assert np.all(bunch.data[bunch.missing] == 0)
    np.testing.assert_array_equal(bunch.data[~bunch.missing], controller.dense[~bunch.missing])

    lasso = controller._get_lasso_spike_features(spike_ids, channel_ids)
    np.testing.assert_array_equal(np.isnan(lasso).all(axis=2), bunch.missing)
    for channel_id in channel_ids:
        amplitudes = controller.get_spike_feature_amplitudes(spike_ids, channel_id=channel_id)
        np.testing.assert_array_equal(np.isnan(amplitudes), bunch.missing[:, channel_id])


def test_default_channels_have_features(controller):
    """The channels without features for most spikes of the cluster come last."""
    bunch = controller._get_features(2)
    n_with_features = N_LOC
    assert not bunch.missing[:, :n_with_features].any()
    assert bunch.missing[:, n_with_features:].all()
    assert bunch.channel_ids[:n_with_features].tolist() == [4, 5, 6, 7]
    assert bunch.channel_labels == [str(c) for c in bunch.channel_ids]
    assert controller._get_best_feature_channel(2) == 4


def test_unreadable_kilosort_options_do_not_prevent_loading(tempdir):
    model = load_model(_make_dataset(tempdir, param='dense', has_spike_attributes=False))
    try:
        (model.dir_path / 'ops.npy').write_bytes(b'not a numpy file')
        np.save(model.dir_path / 'spike_detection_templates.npy', model.spike_templates)
        controller = FeatureMixin()
        controller.model = model
        assert controller._get_corrected_feature_channels() is None
    finally:
        model.close()
