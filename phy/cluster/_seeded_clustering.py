"""Divide points into groups around seeds that the user places: k-means started from the seeds, or
the nearest seed.

A sorter stores the features of a spike on a few channels only. The features that a point does not
have are NaN: its distances to all the centers are then computed on the features it has.
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import numpy as np

# -----------------------------------------------------------------------------
# Seeded clustering
# -----------------------------------------------------------------------------


def _split_missing(x):
    """Return the points with zeros instead of NaN, and where they have values, or None if they
    have them all."""
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 2
    known = np.isfinite(x)
    if known.all():
        return x, None
    return np.where(known, x, 0.0), known.astype(np.float64)


def _nearest(x, known, centers):
    # The squared distance to every center, without the term that is the same for all of them.
    if known is None:
        distances = (centers**2).sum(axis=1) - 2 * (x @ centers.T)
        return np.argmin(distances, axis=1)
    distances = known @ (centers**2).T - 2 * (x @ centers.T)
    labels = np.argmin(distances, axis=1)
    labels[~known.any(axis=1)] = -1
    return labels


def nearest_centers(x, centers):
    """Return the index of the nearest center of every point.

    Parameters
    ----------

    x : array
        `(n_points, n_dims)`, with NaN for the values that a point does not have.
    centers : array
        `(n_centers, n_dims)`, without NaN.

    Returns
    -------

    labels : array
        `(n_points,)`, -1 for the points without any value.

    """
    centers = np.asarray(centers, dtype=np.float64)
    assert centers.ndim == 2 and np.isfinite(centers).all()
    x, known = _split_missing(x)
    if not len(x) or not x.shape[1]:
        return np.full(len(x), -1, dtype=np.int64)
    return _nearest(x, known, centers)


def refine_centers(x, centers, max_iter=100):
    """Move every center to the mean of the points nearest to it until the groups no longer
    change, which is the k-means algorithm started from these centers.

    Parameters
    ----------

    x : array
        `(n_points, n_dims)`, with NaN for the values that a point does not have.
    centers : array
        `(n_centers, n_dims)`, without NaN.
    max_iter : int
        Largest number of times the centers move.

    Returns
    -------

    centers : array
        `(n_centers, n_dims)`, in the same order. A center without points stays where it is.

    """
    centers = np.array(centers, dtype=np.float64)
    assert centers.ndim == 2 and np.isfinite(centers).all()
    x, known = _split_missing(x)
    if not len(x) or not x.shape[1]:
        return centers
    labels = None
    for _ in range(max_iter):
        new = _nearest(x, known, centers)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for k in range(len(centers)):
            inside = labels == k
            if not inside.any():
                continue
            total = x[inside].sum(axis=0)
            if known is None:
                centers[k] = total / inside.sum()
            else:
                n = known[inside].sum(axis=0)
                centers[k] = np.where(n > 0, total / np.maximum(n, 1), centers[k])
    return centers


def seed_center(x, rows):
    """Return the position of a seed: the median of some points.

    Parameters
    ----------

    x : array
        `(n_points, n_dims)`, with NaN for the values that a point does not have.
    rows : array
        The points of the seed: indices, or a boolean array.

    Returns
    -------

    center : array
        `(n_dims,)`. A value that none of the points of the seed has is the median of all the
        points, or zero.

    """

    def median(points):
        out = np.full(x.shape[1], np.nan)
        known = np.isfinite(points).any(axis=0)
        if known.any():
            out[known] = np.nanmedian(points[:, known], axis=0)
        return out

    x = np.asarray(x, dtype=np.float64)
    center = median(x[rows])
    if not np.isfinite(center).all():
        center = np.where(np.isfinite(center), center, median(x))
    return np.nan_to_num(center, nan=0.0)
