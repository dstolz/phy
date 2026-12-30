"""Separability of clusters in feature space: can two clusters be told apart, and how well is
one cluster isolated from the other spikes on its channels?

All functions here are pure NumPy/SciPy computations on feature arrays. The features are
whatever the caller gives, typically the principal components that the sorter saved for every
spike on a few channels. With such features the measures compare clusters of one recording
with each other; they are not absolute, as they depend on the features, on the channels, and on
the spikes that were sampled.

Two clusters
    `fisher_separability()` finds the Fisher linear discriminant between two groups of spikes as
    in Hill, Mehta and Kleinfeld (2011), "Quality metrics to accompany spike sorting of
    extracellular signals", J Neurosci 31(24):8699-8705, figure 3C. It projects the spikes on it,
    and returns d′ and the fraction of misclassified spikes on that axis. Unlike in that paper,
    the spikes are projected on an axis that was found without them (two-fold cross-validation),
    so that the separation does not grow with the number of features.

One cluster
    `cluster_isolation()` returns the isolation distance and the L-ratio of Schmitzer-Torbert,
    Jackson, Henze, Harris and Redish (2005), "Quantitative measures of cluster quality for use
    in extracellular recordings", Neuroscience 131(1):1-11, and the nearest-neighbour hit and
    miss rates used in the Allen Institute and SpikeInterface quality metrics (after Chung et
    al. (2017), "A fully automated approach to spike sorting", Neuron 95(6):1381-1394).

"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

from dataclasses import dataclass
from itertools import zip_longest
from math import erfc, sqrt

import numpy as np
from scipy.stats import chi2

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Fewest spikes of a group with features for any of the measures.
MIN_SPIKES = 10

# Ridge added to the covariance of the discriminant, relative to its mean variance: only large
# enough to invert it with a constant feature or with fewer spikes than features.
DISCRIMINANT_REGULARIZATION = 1e-9

# Ridge added to the covariance of a cluster before inverting it, relative to its mean
# variance: only large enough to invert a covariance with a constant feature.
_COVARIANCE_RIDGE = 1e-9

# Number of nearest neighbours of the hit and miss rates.
N_NEIGHBORS = 4

# Most spikes compared with each other for the nearest neighbours.
MAX_NEIGHBOR_SPIKES = 10000

# Most other spikes whose neighbours are looked for, for the miss rate.
_MAX_MISS_QUERIES = 2000

# Largest number of distances in memory at once when looking for nearest neighbours.
_NEIGHBOR_CHUNK_SIZE = 4_000_000


# -----------------------------------------------------------------------------
# Channels and features
# -----------------------------------------------------------------------------


def _as_3d(features):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim == 2:
        features = features[:, :, np.newaxis]
    assert features.ndim == 3
    return features


def pair_channel_order(best_channels):
    """Return the channels on which to compare two clusters, by decreasing priority: the best
    channels of the two clusters in turn, so that neither cluster decides alone.

    Parameters
    ----------

    best_channels : dict
        Maps the ids of the two clusters to their channels, the best first. The cluster of the
        smallest id gives the first channel, whatever the order of the dictionary: the channels,
        and therefore d′, do not depend on which cluster is selected first.

    Returns
    -------

    channels : list

    """
    in_turn = zip_longest(*(best_channels[c] for c in sorted(best_channels)))
    return list(dict.fromkeys(int(c) for pair in in_turn for c in pair if c is not None))


def select_shared_channels(groups, max_channels=None, min_fraction=0.5, order=None):
    """Return the indices of the channels on which most spikes of every group have features.

    A sorter saves the features of a spike on a few channels, which differ between clusters and
    sometimes between the spikes of one cluster. The channels are taken one by one, the one that
    the most spikes have first, as long as at least `min_fraction` of the spikes of every group
    have features on all the channels taken.

    Parameters
    ----------

    groups : list of arrays
        Arrays `(n_spikes, n_channels, n_pcs)` on the same channels, with NaN where a spike has
        no features.
    max_channels : int
        Largest number of channels to return. By default, no limit.
    min_fraction : float
        Smallest fraction of the spikes of every group with features on all returned channels.
    order : list
        Indices of the channels to choose from, by decreasing priority: among channels that as
        many spikes have, the first one is taken. By default, all the channels, in index order.

    Returns
    -------

    channels : array
        Indices of the channels, in increasing order. Empty if the groups share no channel.

    """
    known = [np.isfinite(_as_3d(g)).all(axis=2) for g in groups]
    known = [k for k in known if len(k)]
    if not known:
        return np.zeros(0, dtype=np.int64)
    n_channels = known[0].shape[1]
    assert all(k.shape[1] == n_channels for k in known)
    limit = n_channels if max_channels is None else min(int(max_channels), n_channels)
    complete = [np.ones(len(k), dtype=bool) for k in known]
    chosen = []
    remaining = list(range(n_channels)) if order is None else [int(c) for c in order]
    while remaining and len(chosen) < limit:
        # The smallest fraction, among the groups, of spikes that would still have all
        # features with this channel.
        coverage = [
            min((c & k[:, channel]).mean() for c, k in zip(complete, known))
            for channel in remaining
        ]
        best = int(np.argmax(coverage))
        if coverage[best] < min_fraction or coverage[best] <= 0:
            break
        channel = remaining.pop(best)
        chosen.append(channel)
        complete = [c & k[:, channel] for c, k in zip(complete, known)]
    return np.array(sorted(chosen), dtype=np.int64)


def complete_features(features, channels):
    """Return the features of the spikes that have them on all of some channels.

    Parameters
    ----------

    features : array
        `(n_spikes, n_channels, n_pcs)`, with NaN where a spike has no features.
    channels : array
        Indices of channels, as given by `select_shared_channels()`.

    Returns
    -------

    x : array
        `(n_complete, len(channels) * n_pcs)`, the features of the spikes that have them all.
    rows : array
        Boolean `(n_spikes,)`: the spikes kept.

    """
    features = _as_3d(features)
    channels = np.asarray(channels, dtype=np.int64)
    n_spikes, _, n_pcs = features.shape
    # Not `-1`: a cluster that has just lost all its spikes has no value to infer it from.
    x = features[:, channels, :].reshape((n_spikes, len(channels) * n_pcs))
    rows = np.isfinite(x).all(axis=1) if x.shape[1] else np.zeros(n_spikes, dtype=bool)
    return x[rows], rows


# -----------------------------------------------------------------------------
# Two clusters: Fisher linear discriminant
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Separability:
    """How well two groups of spikes separate on their Fisher linear discriminant: see
    `fisher_separability()`."""

    # The spikes of each group projected on the discriminant, in units of the root mean square of
    # the standard deviations of the two groups on it, 0 being halfway between their means. The
    # first group is on the negative side.
    projection_a: np.ndarray
    projection_b: np.ndarray
    # Distance between the means of the projections, over the root mean square of their
    # standard deviations.
    d_prime: float
    # Fraction of the spikes of each group on the side of the other group, and their mean.
    misclassified_a: float
    misclassified_b: float
    misclassified: float
    n_dims: int
    cross_validated: bool

    @property
    def n_a(self):
        return len(self.projection_a)

    @property
    def n_b(self):
        return len(self.projection_b)


def fisher_axis(a, b, regularization=DISCRIMINANT_REGULARIZATION):
    """Return the Fisher linear discriminant between two groups of spikes.

    The axis is `w = (cov_a + cov_b)⁻¹ (mean_b - mean_a)`, as in Hill et al. (2011), figure 3.
    Both groups have the same weight, however many spikes they have. Only the length and the sign
    of `w` differ from the paper: it is scaled so that the root mean square of the standard
    deviations of the two projections is 1, which makes the difference of their means d′.

    `regularization` times the mean variance is added to the diagonal of the covariance, only so
    that it can be inverted.

    Parameters
    ----------

    a, b : arrays
        `(n_spikes, n_features)`, without missing values.

    Returns
    -------

    w : array
        `(n_features,)`.
    offset : float
        `x @ w - offset` is 0 halfway between the means of the groups, negative on the side of
        `a`.

    Return None if a group has fewer than 2 spikes or the groups have the same mean.

    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.ndim == b.ndim == 2 and a.shape[1] == b.shape[1]
    n_a, n_b, n_dims = len(a), len(b), a.shape[1]
    if n_a < 2 or n_b < 2 or n_dims == 0:
        return None
    mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
    xa, xb = a - mean_a, b - mean_b
    # The sum of the covariances, not of the scatter matrices, which would give more weight to the
    # group with more spikes.
    covariance = xa.T @ xa / (n_a - 1) + xb.T @ xb / (n_b - 1)
    scale = float(np.mean(np.diag(covariance)))
    if not np.isfinite(scale) or scale <= 0:
        return None
    covariance = covariance + regularization * scale * np.eye(n_dims)
    delta = mean_b - mean_a
    try:
        w = np.linalg.solve(covariance, delta)
    except np.linalg.LinAlgError:  # pragma: no cover
        return None
    # Mean of the variances of the two projections, as in `d_prime()`.
    variance = 0.5 * (np.sum((xa @ w) ** 2) / (n_a - 1) + np.sum((xb @ w) ** 2) / (n_b - 1))
    if not np.isfinite(variance) or variance <= 0:
        return None
    w = w / np.sqrt(variance)
    offset = float(0.5 * (mean_a + mean_b) @ w)
    return w, offset


def d_prime(projection_a, projection_b):
    """Return d′ of two samples on one axis: the distance between their means over the root
    mean square of their standard deviations. NaN with fewer than 2 values in a sample, or
    without any spread."""
    pa = np.asarray(projection_a, dtype=np.float64)
    pb = np.asarray(projection_b, dtype=np.float64)
    if len(pa) < 2 or len(pb) < 2:
        return float('nan')
    spread = np.sqrt(0.5 * (pa.var(ddof=1) + pb.var(ddof=1)))
    if not spread > 0:
        return float('nan')
    return float(abs(pb.mean() - pa.mean()) / spread)


def d_prime_overlap(d):
    """Return a similarity between 0 and 1 from a d′: the overlap of two Gaussian distributions
    of the same width whose means are `d` standard deviations apart, `2 Φ(-d′/2)`.

    It is 1 for a d′ of 0 and decreases to 0. It is twice the fraction of spikes on the wrong side
    of the midpoint: 0.32 for a d′ of 2, 0.05 for a d′ of 4.

    """
    return erfc(d / (2 * sqrt(2)))


def _folds(n):
    """Two halves of `n` spikes in order: the even and the odd ones."""
    index = np.arange(n)
    return index[::2], index[1::2]


def fisher_separability(
    a, b, cross_validate=True, regularization=DISCRIMINANT_REGULARIZATION, min_spikes=MIN_SPIKES
):
    """Return how well two groups of spikes separate on their Fisher linear discriminant, the
    axis of Hill et al. (2011): see `fisher_axis()`.

    d′ is the distance between the means of the two groups on the discriminant, over the root
    mean square of their standard deviations. Two Gaussian clusters of the same covariance have
    a d′ equal to the Mahalanobis distance between their means, and a fraction `Φ(-d′/2)` of
    misclassified spikes. A d′ near 0 means one lump; above about 4, less than 2.5% of the
    spikes fall on the wrong side.

    With `cross_validate`, the discriminant is found on every other spike and applied to the
    remaining spikes, and conversely: every spike is projected on an axis that was found
    without it. Otherwise a discriminant in many dimensions separates even two random halves
    of one cluster.

    Parameters
    ----------

    a, b : arrays
        `(n_spikes, n_features)`, without missing values. The order of the spikes must not
        depend on their features.

    Returns
    -------

    separability : Separability
        Or None with fewer than `min_spikes` spikes in a group, or no difference between the
        groups.

    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.ndim == b.ndim == 2 and a.shape[1] == b.shape[1]
    if len(a) < min_spikes or len(b) < min_spikes or a.shape[1] == 0:
        return None
    pa = np.full(len(a), np.nan)
    pb = np.full(len(b), np.nan)
    if cross_validate and min(len(a), len(b)) >= 4:
        folds_a, folds_b = _folds(len(a)), _folds(len(b))
        for k in (0, 1):
            axis = fisher_axis(a[folds_a[k]], b[folds_b[k]], regularization=regularization)
            if axis is None:
                return None
            w, offset = axis
            pa[folds_a[1 - k]] = a[folds_a[1 - k]] @ w - offset
            pb[folds_b[1 - k]] = b[folds_b[1 - k]] @ w - offset
    else:
        cross_validate = False
        axis = fisher_axis(a, b, regularization=regularization)
        if axis is None:
            return None
        w, offset = axis
        pa, pb = a @ w - offset, b @ w - offset
    misclassified_a = float(np.mean(pa >= 0))
    misclassified_b = float(np.mean(pb < 0))
    return Separability(
        projection_a=pa,
        projection_b=pb,
        d_prime=d_prime(pa, pb),
        misclassified_a=misclassified_a,
        misclassified_b=misclassified_b,
        misclassified=0.5 * (misclassified_a + misclassified_b),
        n_dims=a.shape[1],
        cross_validated=bool(cross_validate),
    )


def pair_d_prime(a, b, max_channels=4, min_spikes=MIN_SPIKES):
    """Return the cross-validated d′ of two clusters on the channels where both have features.

    Parameters
    ----------

    a, b : arrays
        The features `(n_spikes, n_channels, n_pcs)` of the two clusters on the same channels, by
        decreasing priority, with NaN where a spike has no features.
    max_channels : int
        Largest number of channels to compare: see `select_shared_channels()`.
    min_spikes : int
        Fewest spikes of a cluster with features on these channels.

    Returns
    -------

    d : float or None
        See `fisher_separability()`. None if the clusters share no channel or have too few
        spikes.

    """
    channels = select_shared_channels([a, b], max_channels=max_channels)
    if not len(channels):
        return None
    separability = fisher_separability(
        complete_features(a, channels)[0],
        complete_features(b, channels)[0],
        min_spikes=min_spikes,
    )
    if separability is None or not np.isfinite(separability.d_prime):
        return None
    return separability.d_prime


# -----------------------------------------------------------------------------
# One cluster: isolation
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Isolation:
    """How well a cluster is isolated from other spikes: see `cluster_isolation()`.

    A measure that could not be computed is None.

    """

    # Squared Mahalanobis distances to the center of the cluster, with its covariance, of its
    # own spikes and of the other spikes.
    own_distances: np.ndarray
    other_distances: np.ndarray
    isolation_distance: float = None
    l_ratio: float = None
    nn_hit_rate: float = None
    nn_miss_rate: float = None
    # The numbers of spikes of the cluster and of other spikes that the measures stand for.
    n_own_total: int = 0
    n_other_total: int = 0
    n_dims: int = 0
    # The numbers of own and other spikes compared for the nearest neighbours.
    n_nn_own: int = 0
    n_nn_other: int = 0
    n_neighbors: int = N_NEIGHBORS

    @property
    def n_own(self):
        return len(self.own_distances)

    @property
    def n_other(self):
        return len(self.other_distances)


def mahalanobis_squared(x, reference):
    """Return the squared Mahalanobis distance of some spikes to the center of a cluster.

    Parameters
    ----------

    x : array
        `(n_spikes, n_features)`.
    reference : array
        `(n_reference, n_features)`, the spikes of the cluster, whose mean and covariance are
        used.

    Return None if the covariance cannot be estimated: fewer than `n_features + 2` reference
    spikes, or no spread.

    """
    reference = np.asarray(reference, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n, n_dims = reference.shape
    if n_dims == 0 or n < n_dims + 2:
        return None
    center = reference.mean(axis=0)
    covariance = np.atleast_2d(np.cov((reference - center).T))
    scale = float(np.mean(np.diag(covariance)))
    if not np.isfinite(scale) or scale <= 0:
        return None
    covariance = covariance + _COVARIANCE_RIDGE * scale * np.eye(n_dims)
    try:
        solved = np.linalg.solve(covariance, (x - center).T).T
    except np.linalg.LinAlgError:  # pragma: no cover
        return None
    out = np.einsum('ij,ij->i', x - center, solved)
    if not np.isfinite(out).all():  # pragma: no cover
        return None
    return np.maximum(out, 0)


def isolation_distance(other_distances, n_own, n_other=None):
    """Return the isolation distance of a cluster.

    It is the squared Mahalanobis distance, from the center of the cluster, of the `n_own`-th
    closest spike that is not in the cluster, `n_own` being the number of spikes of the
    cluster: the radius of the ellipsoid holding as many other spikes as the cluster has spikes
    (Schmitzer-Torbert et al. 2005). It is not defined, and None is returned, when there are
    fewer other spikes than spikes in the cluster.

    Parameters
    ----------

    other_distances : array
        Squared Mahalanobis distances of the other spikes, or of a sample of them.
    n_own : int
        Number of spikes of the cluster.
    n_other : int
        Number of other spikes that `other_distances` is a sample of. By default, its length.
        With a sample, the distance is the quantile `n_own / n_other` of the sampled distances.

    """
    d = np.sort(np.asarray(other_distances, dtype=np.float64))
    m = len(d)
    n_other = m if n_other is None else n_other
    if m == 0 or n_own < 1 or n_own > n_other:
        return None
    # Rank `n_own` among `n_other` spikes, in the sample.
    rank = n_own * m / n_other
    index = min(m - 1, max(0, int(np.ceil(rank)) - 1))
    return float(d[index])


def l_ratio(other_distances, n_dims, n_own, n_other=None):
    """Return the L-ratio of a cluster.

    `L` is the sum, over the spikes that are not in the cluster, of the probability
    `1 - CDF_χ²(D²)` that a spike of the cluster is as far from its center, with as many degrees
    of freedom as features; the L-ratio is `L` over the number of spikes of the cluster
    (Schmitzer-Torbert et al. 2005). It is near 0 for a well isolated cluster.

    Parameters
    ----------

    other_distances : array
        Squared Mahalanobis distances of the other spikes, or of a sample of them.
    n_dims : int
        Number of features.
    n_own : int
        Number of spikes of the cluster.
    n_other : int
        Number of other spikes that `other_distances` is a sample of. By default, its length.
        With a sample, the sum is scaled to all other spikes.

    Return None without spikes in the cluster or without other spikes.

    """
    d = np.asarray(other_distances, dtype=np.float64)
    m = len(d)
    if n_own < 1 or m == 0:
        return None
    n_other = m if n_other is None else n_other
    return float(chi2.sf(d, n_dims).sum() * (n_other / m) / n_own)


def _evenly(n, k):
    """Indices of `k` items evenly spaced among `n`."""
    k = int(min(n, max(0, k)))
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    return (np.arange(k, dtype=np.int64) * n) // k


def _neighbor_labels(points, labels, n_neighbors, queries):
    """Return the labels `(n_queries, n_neighbors)` of the nearest neighbours, among all points,
    of the points of indices `queries`, themselves excluded, with Euclidean distances."""
    n = len(points)
    points = np.asarray(points, dtype=np.float32)
    norms = np.einsum('ij,ij->i', points, points)
    out = np.empty((len(queries), n_neighbors), dtype=labels.dtype)
    chunk = max(1, _NEIGHBOR_CHUNK_SIZE // max(1, n))
    for start in range(0, len(queries), chunk):
        rows = queries[start : start + chunk]
        distance = norms[rows, np.newaxis] - 2 * points[rows] @ points.T + norms
        distance[np.arange(len(rows)), rows] = np.inf
        nearest = np.argpartition(distance, n_neighbors - 1, axis=1)[:, :n_neighbors]
        out[start : start + len(rows)] = labels[nearest]
    return out


def nearest_neighbor_rates(
    own,
    other,
    n_own=None,
    n_other=None,
    n_neighbors=N_NEIGHBORS,
    max_spikes=MAX_NEIGHBOR_SPIKES,
    min_spikes=MIN_SPIKES,
):
    """Return the nearest-neighbour hit and miss rates of a cluster.

    The hit rate is the fraction of the `n_neighbors` nearest neighbours of the spikes of the
    cluster, in feature space, that are in the cluster; the miss rate is the fraction of the
    nearest neighbours of the other spikes that are in the cluster. A well isolated cluster
    has a hit rate near 1 and a miss rate near 0.

    The rates depend on how many spikes of the cluster there are for every other spike, so
    when `own` and `other` are samples of `n_own` and `n_other` spikes, the larger sample is
    thinned, evenly, until both are the same fraction of their spikes. At most `max_spikes`
    spikes are compared.

    Returns
    -------

    hit_rate, miss_rate, n_own_compared, n_other_compared
        The rates are None when fewer than `min_spikes` spikes of the cluster, or no other
        spike, are left to compare.

    """
    own = np.asarray(own, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    n_own = len(own) if n_own is None else max(int(n_own), len(own))
    n_other = len(other) if n_other is None else max(int(n_other), len(other))
    if not len(own) or not len(other):
        return None, None, len(own), len(other)
    fraction = min(len(own) / n_own, len(other) / n_other)
    fraction = min(fraction, max_spikes / (n_own + n_other))
    k_own = min(len(own), int(round(fraction * n_own)))
    k_other = min(len(other), int(round(fraction * n_other)))
    if k_own < max(min_spikes, n_neighbors + 1) or k_other < 1:
        return None, None, k_own, k_other
    own = own[_evenly(len(own), k_own)]
    other = other[_evenly(len(other), k_other)]
    points = np.concatenate([own, other])
    is_own = np.r_[np.ones(k_own, dtype=bool), np.zeros(k_other, dtype=bool)]
    k = min(n_neighbors, len(points) - 1)
    hit_rate = float(_neighbor_labels(points, is_own, k, np.arange(k_own)).mean())
    # The neighbours of some of the other spikes are enough for the miss rate.
    queries = k_own + _evenly(k_other, _MAX_MISS_QUERIES)
    miss_rate = float(_neighbor_labels(points, is_own, k, queries).mean())
    return hit_rate, miss_rate, k_own, k_other


def cluster_isolation(
    own, other, n_own=None, n_other=None, n_neighbors=N_NEIGHBORS, min_spikes=MIN_SPIKES
):
    """Return how well a cluster is isolated from the other spikes on its channels.

    Parameters
    ----------

    own : array
        `(n_spikes, n_features)`, the features of the spikes of the cluster, or of a sample
        of them, without missing values.
    other : array
        `(n_other_spikes, n_features)`, the features of the other spikes, or of a sample.
    n_own, n_other : int
        The numbers of spikes that `own` and `other` are samples of. By default, their lengths.
        The isolation distance and the L-ratio are then estimates for all the spikes.

    Returns
    -------

    isolation : Isolation
        With the isolation distance, the L-ratio (see `isolation_distance()` and `l_ratio()`),
        the nearest-neighbour hit and miss rates (see `nearest_neighbor_rates()`), and the
        squared Mahalanobis distances of the spikes. Or None when the covariance of the cluster
        cannot be estimated: fewer than `min_spikes` or `n_features + 2` spikes.

    """
    own = np.asarray(own, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    assert own.ndim == 2
    n_dims = own.shape[1]
    other = other.reshape((-1, n_dims))
    n_own = len(own) if n_own is None else max(int(n_own), len(own))
    n_other = len(other) if n_other is None else max(int(n_other), len(other))
    if len(own) < min_spikes:
        return None
    own_distances = mahalanobis_squared(own, own)
    if own_distances is None:
        return None
    other_distances = mahalanobis_squared(other, own)
    hit_rate, miss_rate, n_nn_own, n_nn_other = nearest_neighbor_rates(
        own, other, n_own=n_own, n_other=n_other, n_neighbors=n_neighbors, min_spikes=min_spikes
    )
    return Isolation(
        own_distances=own_distances,
        other_distances=other_distances,
        isolation_distance=isolation_distance(other_distances, n_own, n_other),
        l_ratio=l_ratio(other_distances, n_dims, n_own, n_other),
        nn_hit_rate=hit_rate,
        nn_miss_rate=miss_rate,
        n_own_total=n_own,
        n_other_total=n_other,
        n_dims=n_dims,
        n_nn_own=n_nn_own,
        n_nn_other=n_nn_other,
        n_neighbors=n_neighbors,
    )
