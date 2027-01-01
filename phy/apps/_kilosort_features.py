"""Channels of the PC features exported by Kilosort 4.

Kilosort 4 (seen in 4.1.7) stores the features of a spike on the channels nearest to its
detection template. `make_pc_features()` then goes through the clusters, and moves these features
to the channels where the cluster is the largest, written in `pc_feature_ind.npy`. For every
cluster, it does so for all the spikes of the cluster's detection templates, including the spikes
of these templates that belong to other clusters. When a detection template has spikes in several
clusters, its features are thus moved several times, each time as if they were still in their
original order: they end up on other channels than those in `pc_feature_ind.npy`, and some of
them are replaced by zeros.

The channels only depend on the files that Kilosort saves, so `kilosort_feature_channels()` finds
the actual ones by doing the same moves on the channel numbers.
"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
import pickle
import re
from pathlib import Path

import numpy as np
from phylib.utils import Bunch

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Channels of the features
# ------------------------------------------------------------------------------

# Spikes read for every pair of cluster and detection template, to check the channels found.
_N_CHECKED_SPIKES = 3
# Proportion of the checked features that have to be zeros exactly where they are expected.
_MIN_MATCH = 0.99
# Versions of Kilosort whose code is known to move the features several times.
_AFFECTED_VERSIONS = ('4.1.7',)


def _kilosort_version(dir_path):
    """Return the version of Kilosort in the first lines of its log, or None."""
    try:
        with open(Path(dir_path) / 'kilosort4.log', encoding='utf-8', errors='replace') as f:
            match = re.search(r'Kilosort version (\S+)', f.read(2000))
    except OSError:
        return None
    return match.group(1) if match else None


class _Ignored:
    """Stand-in for the objects of `ops.npy` other than containers, numbers, strings and NumPy
    arrays, such as paths and PyTorch devices. It accepts what a pickle does to an object, and
    does nothing."""

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def _ignore(self, *args):
        pass

    __setstate__ = __setitem__ = append = extend = add = _ignore


class _OptionsUnpickler(pickle.Unpickler):
    """Read the options of Kilosort without running the code that a pickle can contain."""

    _ALLOWED = {
        ('_codecs', 'encode'),
        ('collections', 'OrderedDict'),
        ('numpy', 'dtype'),
        ('numpy', 'ndarray'),
        *(
            (f'numpy.{core}.{module}', name)
            for core in ('core', '_core')
            for module, name in (
                ('multiarray', '_reconstruct'),
                ('multiarray', 'scalar'),
                ('numeric', '_frombuffer'),
            )
        ),
    }

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        return _Ignored


def _load_options(path):
    """Return the dictionary in `ops.npy`."""
    with open(path, 'rb') as f:
        version = np.lib.format.read_magic(f)
        read_header = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        _, _, dtype = read_header(f)
        if not dtype.hasobject:
            raise ValueError(f'{Path(path).name} does not contain the options of Kilosort.')
        return _OptionsUnpickler(f).load().item()


def _replay_feature_moves(detection_channels, cluster_channels, pairs):
    """Return the actual channels of the features of every detection template.

    Parameters
    ----------

    detection_channels : array (n_detection_templates, n_channels_loc)
        The channels of the features when the spikes are extracted.
    cluster_channels : array (n_clusters, n_channels_loc)
        The channels in `pc_feature_ind.npy`.
    pairs : array (n_pairs, 2)
        The existing pairs (cluster, detection template), sorted.

    Returns
    -------

    channels : array (n_detection_templates, n_channels_loc)
        The channel of every stored feature, -1 for those replaced by zeros.

    """
    channels = detection_channels.copy()
    for cluster, template in pairs:
        moved = dict(zip(detection_channels[template].tolist(), channels[template].tolist()))
        channels[template] = [moved.get(c, -1) for c in cluster_channels[cluster].tolist()]
    return channels


def kilosort_feature_channels(dir_path, spike_templates, sparse_features):
    """Return the actual channels of the PC features of a Kilosort 4 dataset.

    Return None when `pc_feature_ind.npy` is right, when the dataset does not have the files
    needed to tell, or when nothing shows that the features were moved as described in this
    module. The zeros in the features show it, or else, when they would be the same without
    these moves, the version of Kilosort in its log.

    Parameters
    ----------

    dir_path : str or Path
        The directory of the dataset.
    spike_templates : array (n_spikes,)
        The template of every spike, the row of `pc_feature_ind.npy`.
    sparse_features : Bunch
        The `sparse_features` of the model: `data` (n_spikes, n_channels_loc, n_pcs), `cols`
        and `rows`.

    Returns
    -------

    out : Bunch or None
        `cols`, an `(n_detection_templates, n_channels_loc)` array with the channels, -1 for the
        features that Kilosort replaced by zeros, and `spike_rows`, the row of `cols` of every
        spike.

    """
    ops_path = Path(dir_path) / 'ops.npy'
    detection_path = Path(dir_path) / 'spike_detection_templates.npy'
    if sparse_features is None or sparse_features.cols is None or sparse_features.rows is not None:
        return None
    if not ops_path.exists() or not detection_path.exists():
        return None

    data = sparse_features.data
    cluster_channels = np.asarray(sparse_features.cols).astype(np.int64)
    clusters = np.asarray(spike_templates).ravel().astype(np.int64)
    templates = np.load(detection_path).ravel().astype(np.int64)
    ops = _load_options(ops_path)
    if 'iCC' not in ops or 'iU' not in ops:
        return None
    detection_channels = np.asarray(ops['iCC'])[:, np.asarray(ops['iU'])].T.astype(np.int64)
    n_templates = len(detection_channels)
    if (
        detection_channels.shape[1] != cluster_channels.shape[1]
        or not len(clusters) == len(templates) == len(data)
        or not len(clusters)
        or templates.min() < 0
        or templates.max() >= n_templates
    ):
        return None

    # The pairs (cluster, detection template), sorted, and the first spikes of each.
    keys = clusters * n_templates + templates
    order = np.argsort(keys, kind='stable')
    unique_keys, starts, counts = np.unique(keys[order], return_index=True, return_counts=True)
    pairs = np.c_[unique_keys // n_templates, unique_keys % n_templates]
    channels = _replay_feature_moves(detection_channels, cluster_channels, pairs)

    # Is any feature on another channel than the one in the file?
    found = channels[pairs[:, 1]]
    stored = cluster_channels[pairs[:, 0]]
    if not np.any((found >= 0) & (found != stored)):
        return None

    # Check that the zeros are where these moves put them, and not where they would be if the
    # features of every spike had been moved once, to the channels in the file.
    pair_idx = np.repeat(np.arange(len(pairs)), np.minimum(counts, _N_CHECKED_SPIKES))
    checked = np.concatenate(
        [order[s : s + _N_CHECKED_SPIKES][:n] for s, n in zip(starts, counts)]
    )
    zeros = ~np.any(np.asarray(data[checked]), axis=2)
    expected = found[pair_idx] < 0
    moved_once = ~(stored[:, :, np.newaxis] == detection_channels[pairs[:, 1]][:, np.newaxis, :])
    moved_once = moved_once.all(axis=2)[pair_idx]
    telling = expected != moved_once
    confirmed = np.mean(zeros == expected) >= _MIN_MATCH
    if telling.any():
        confirmed &= np.mean(zeros[telling] == expected[telling]) >= _MIN_MATCH
    else:
        confirmed &= _kilosort_version(dir_path) in _AFFECTED_VERSIONS
    if not confirmed:
        logger.warning(
            'The channels of some PC features may be wrong in pc_feature_ind.npy, but this '
            'could not be confirmed: the channels in the file are used.'
        )
        return None
    wrong = ((found >= 0) & (found != stored)).any(axis=1)
    logger.info(
        'Kilosort stored the PC features of %d of %d spikes on other channels than those in '
        'pc_feature_ind.npy: the actual channels are used.',
        counts[wrong].sum(),
        len(clusters),
    )
    return Bunch(cols=channels, spike_rows=templates)
