"""Joint principal components of several channels, from the features that the sorter saved.

A sorter saves a few principal components of every spike on each channel. `fit_joint_pcs()` finds
the principal components of these features on several channels taken together. When the components
of the sorter hold most of the waveforms, this is close to the principal components of the
waveforms of these channels put end to end, without reading the raw data.

These are pure NumPy computations on feature arrays.

"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

from dataclasses import dataclass

import numpy as np

from ._separability import complete_features, select_shared_channels

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Smallest fraction of the spikes of every group with features on all the channels. A spike without
# them has no joint components: rather fewer channels than many such spikes. The second value is
# for the groups that share no channel with the first one.
_MIN_FRACTIONS = (0.9, 0.5)


# -----------------------------------------------------------------------------
# Joint principal components
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class JointPCs:
    """A projection of the features of spikes on several channels."""

    # Indices of the channels, among those of the features given to `fit_joint_pcs()`.
    channels: np.ndarray
    # The mean of the features that the components were found with, `(n_channels * n_pcs,)`.
    mean: np.ndarray
    # The orthonormal components, `(n_components, n_channels * n_pcs)`, NaN for those that do not
    # exist because there are fewer features or spikes.
    components: np.ndarray
    # The fraction of the variance of the features along every component, NaN likewise.
    variance_ratio: np.ndarray

    def transform(self, features):
        """Return the joint components of some spikes, an array `(n_spikes, n_components)`.

        `features` is an array `(n_spikes, n_channels, n_pcs)` on the channels of the projection
        only, in the same order, with NaN where a spike has no features. The joint components of
        a spike without features on one of these channels are NaN.

        """
        features = np.asarray(features, dtype=np.float64)
        x = features.reshape((len(features), len(self.mean)))
        return (x - self.mean) @ self.components.T


def fit_joint_pcs(groups, n_components=4, max_channels=8):
    """Find the principal components of the features of groups of spikes on several channels.

    Parameters
    ----------

    groups : list of arrays
        The features of the spikes of every cluster, arrays `(n_spikes, n_channels, n_pcs)` on the
        same channels, the best first, with NaN where a spike has no features. The spikes of all
        the groups are taken together.
    n_components : int
        Number of components to return.
    max_channels : int
        Largest number of channels to use: those on which the most spikes have features, and the
        first ones among equals.

    Returns
    -------

    joint : JointPCs or None
        None if the groups share no channel, or if their spikes are all the same.

    """
    groups = [np.asarray(g, dtype=np.float64) for g in groups]
    for min_fraction in _MIN_FRACTIONS:
        channels = select_shared_channels(
            groups, max_channels=max_channels, min_fraction=min_fraction
        )
        if len(channels):
            break
    else:
        return None
    x = np.concatenate([complete_features(g, channels)[0] for g in groups])
    mean = x.mean(axis=0)
    x = x - mean
    # The eigenvectors of the covariance: there are many more spikes than features.
    variances, vectors = np.linalg.eigh(x.T @ x / len(x))
    variances, vectors = np.maximum(variances[::-1], 0), vectors[:, ::-1]
    total = variances.sum()
    # The rank of the data, up to rounding errors.
    n_found = np.count_nonzero(variances > 1e-12 * max(total, np.finfo(np.float64).tiny))
    if not n_found:
        return None
    n_found = min(n_found, n_components)

    components = np.full((n_components, len(mean)), np.nan)
    components[:n_found] = vectors[:, :n_found].T
    # The sign of a component is arbitrary: choose it, so that the plots are always the same.
    largest = np.argmax(np.abs(components[:n_found]), axis=1)
    components[:n_found] *= np.sign(components[np.arange(n_found), largest])[:, np.newaxis]
    variance_ratio = np.full(n_components, np.nan)
    variance_ratio[:n_found] = variances[:n_found] / total
    return JointPCs(
        channels=channels, mean=mean, components=components, variance_ratio=variance_ratio
    )
