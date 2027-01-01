"""Clustering structure."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging

import numpy as np
from phylib.io.array import _spikes_in_clusters, _spikes_per_cluster, _unique
from phylib.utils import Bunch
from phylib.utils._types import _as_array, _is_array_like
from phylib.utils.event import emit

from ._history import History
from ._utils import UpdateInfo

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Clustering class
# ------------------------------------------------------------------------------


def _extend_spikes(spike_ids, spike_clusters):
    """Return all spikes belonging to the clusters containing the specified
    spikes."""
    # We find the spikes belonging to modified clusters.
    # What are the old clusters that are modified by the assignment?
    old_spike_clusters = spike_clusters[spike_ids]
    unique_clusters = _unique(old_spike_clusters)
    # Now we take all spikes from these clusters.
    changed_spike_ids = _spikes_in_clusters(spike_clusters, unique_clusters)
    # These are the new spikes that need to be reassigned.
    extended_spike_ids = np.setdiff1d(changed_spike_ids, spike_ids, assume_unique=True)
    return extended_spike_ids


def _last_assignment_of_each_spike(spike_ids, spike_clusters_rel):
    """Remove the repeated spikes of an assignment. The last cluster given to a spike is kept,
    and the order of the others does not change."""
    if np.all(spike_ids[1:] > spike_ids[:-1]):
        return spike_ids, spike_clusters_rel
    unique, last = np.unique(spike_ids[::-1], return_index=True)
    if len(unique) == len(spike_ids):
        return spike_ids, spike_clusters_rel
    kept = np.sort(len(spike_ids) - 1 - last)
    return spike_ids[kept], _as_array(spike_clusters_rel)[kept]


def _checked_spikes_per_cluster(spikes_per_cluster, spike_clusters):
    """Return a cached `spikes_per_cluster` with the spikes in increasing order, or None if it is
    not that of `spike_clusters`, for example because the dataset was sorted again."""
    checked, n_spikes = {}, 0
    for cluster_id, spike_ids in spikes_per_cluster.items():
        spike_ids = np.asarray(spike_ids)
        if spike_ids.ndim != 1 or not len(spike_ids) or spike_ids.dtype.kind not in 'iu':
            return None
        if not np.all(spike_ids[1:] > spike_ids[:-1]):
            # A cache saved after a split of several clusters in an earlier version may not be
            # in increasing order.
            spike_ids = np.sort(spike_ids)
            if not np.all(spike_ids[1:] > spike_ids[:-1]):
                return None
        if spike_ids[0] < 0 or spike_ids[-1] >= len(spike_clusters):
            return None
        if not np.all(spike_clusters[spike_ids] == cluster_id):
            return None
        checked[cluster_id] = spike_ids
        n_spikes += len(spike_ids) if cluster_id >= 0 else 0
    # Every spike listed is in its cluster, once: the cache is right if none is missing. It may
    # be without the unclustered spikes, whose cluster is -1.
    return checked if n_spikes == np.count_nonzero(spike_clusters >= 0) else None


def _concatenate_spike_clusters(*pairs):
    """Concatenate a list of pairs (spike_ids, spike_clusters)."""
    pairs = [(_as_array(x), _as_array(y)) for (x, y) in pairs]
    concat = np.vstack([np.hstack((x[:, None], y[:, None])) for x, y in pairs])
    reorder = np.argsort(concat[:, 0])
    concat = concat[reorder, :]
    return concat[:, 0].astype(np.int64), concat[:, 1].astype(np.int64)


def _extend_assignment(spike_ids, old_spike_clusters, spike_clusters_rel, new_cluster_id):
    # 1. Add spikes that belong to modified clusters.
    # 2. Find new cluster ids for all changed clusters.

    old_spike_clusters = _as_array(old_spike_clusters)
    spike_ids = _as_array(spike_ids)

    assert isinstance(spike_clusters_rel, (list, np.ndarray))
    spike_clusters_rel = _as_array(spike_clusters_rel)
    assert spike_clusters_rel.min() >= 0

    # We renumber the new cluster indices.
    new_spike_clusters = spike_clusters_rel + (new_cluster_id - spike_clusters_rel.min())

    # We find the spikes belonging to modified clusters.
    extended_spike_ids = _extend_spikes(spike_ids, old_spike_clusters)
    if len(extended_spike_ids) == 0:
        return spike_ids, new_spike_clusters

    # We take their clusters.
    extended_spike_clusters = old_spike_clusters[extended_spike_ids]
    # Use relative numbers in extended_spike_clusters.
    _, extended_spike_clusters = np.unique(extended_spike_clusters, return_inverse=True)
    # Generate new cluster numbers.
    k = new_spike_clusters.max() + 1
    extended_spike_clusters += k - extended_spike_clusters.min()

    # Finally, we concatenate spike_ids and extended_spike_ids.
    return _concatenate_spike_clusters(
        (spike_ids, new_spike_clusters), (extended_spike_ids, extended_spike_clusters)
    )


def _unique_pairs(x, y, x_ids, y_ids):
    """Return the sorted list of the different pairs `(x[i], y[i])`, given the sorted different
    values of `x` and `y`."""
    pairs = np.unique(np.searchsorted(x_ids, x) * len(y_ids) + np.searchsorted(y_ids, y))
    return list(zip(x_ids[pairs // len(y_ids)].tolist(), y_ids[pairs % len(y_ids)].tolist()))


def _assign_update_info(spike_ids, old_spike_clusters, new_spike_clusters):
    old_clusters = _unique(old_spike_clusters)
    new_clusters = _unique(new_spike_clusters)
    largest_old_cluster = np.bincount(old_spike_clusters).argmax()
    descendants = _unique_pairs(old_spike_clusters, new_spike_clusters, old_clusters, new_clusters)
    update_info = UpdateInfo(
        description='assign',
        spike_ids=spike_ids.tolist(),
        spike_clusters=new_spike_clusters.tolist(),
        added=list(new_clusters),
        deleted=list(old_clusters),
        descendants=descendants,
        largest_old_cluster=int(largest_old_cluster),
    )
    return update_info


class Clustering:
    """Handle cluster changes in a set of spikes.

    Constructor
    -----------

    spike_clusters : array-like
        Spike-cluster assignments, giving the cluster id of every spike.
    new_cluster_id : int
        Cluster id that is not used yet (and not used in the cache if there is one). We need to
        ensure that cluster ids are unique and not reused in a given session.
    spikes_per_cluster : dict
        Dictionary mapping each cluster id to the spike ids belonging to it. This is recomputed
        if not given. This object may take a while to compute, so it may be cached and passed
        to the constructor.

    Features
    --------

    * List of clusters appearing in a `spike_clusters` array
    * Dictionary of spikes per cluster
    * Merge
    * Split and assign
    * Undo/redo stack

    Notes
    -----

    The undo stack works by keeping the list of all spike cluster changes
    made successively. Undoing consists of reapplying all changes from the
    original `spike_clusters` array, except the last one.

    UpdateInfo
    ----------

    Most methods of this class return an `UpdateInfo` instance. This object
    contains information about the clustering changes done by the operation.
    This object is used throughout the `phy.cluster.manual` package to let
    different classes know about clustering changes.

    `UpdateInfo` is a dictionary that also supports dot access (`Bunch` class).

    """

    def __init__(self, spike_clusters, new_cluster_id=None, spikes_per_cluster=None):
        super().__init__()
        self._undo_stack = History(base_item=(None, None, None))
        # Spike -> cluster mapping.
        self._spike_clusters = _as_array(spike_clusters)
        self._spikes_per_cluster = {}
        self._n_spikes = len(self._spike_clusters)
        self._spike_ids = np.arange(self._n_spikes).astype(np.int64)
        # We can pass the precomputed spikes_per_cluster dictionary for
        # performance reasons. It is recomputed if it is not that of these spike clusters.
        if spikes_per_cluster:
            spikes_per_cluster = _checked_spikes_per_cluster(
                spikes_per_cluster, self._spike_clusters
            )
            if spikes_per_cluster is None:
                logger.info('The cached spikes of the clusters are out of date: recompute them.')
        self._update_cluster_ids(to_add=spikes_per_cluster)
        # A cached id may be that of an earlier sorting of the dataset, with fewer clusters.
        self._new_cluster_id_0 = int(new_cluster_id or 0)
        if self._n_spikes or not new_cluster_id:
            self._new_cluster_id_0 = max(
                self._new_cluster_id_0, int(self._spike_clusters.max()) + 1
            )
        self._new_cluster_id = self._new_cluster_id_0
        assert self._new_cluster_id >= 0
        # Keep a copy of the original spike clusters assignment.
        self._spike_clusters_base = self._spike_clusters.copy()

    # The temporary merge shown by `preview_merge()`, or None.
    _merge_preview = None
    # The units proposed with `preview_units()`, or None, and how many times it was called.
    _unit_preview = None
    _n_unit_previews = 0

    def reset(self):
        """Reset the clustering to the original clustering.

        All changes are lost.

        """
        self._end_previews()
        self._undo_stack.clear()
        self._spike_clusters = self._spike_clusters_base
        self._new_cluster_id = self._new_cluster_id_0

    @property
    def spike_clusters(self):
        """A n_spikes-long vector containing the cluster ids of all spikes."""
        return self._spike_clusters

    @property
    def spikes_per_cluster(self):
        """A dictionary {cluster_id: spike_ids}. It also has the units of `preview_units()`."""
        if self._unit_preview is not None:
            return self._unit_preview.spikes_per_cluster
        return self._spikes_per_cluster

    @property
    def cluster_ids(self):
        """Ordered list of ids of all non-empty clusters."""
        return self._cluster_ids

    def new_cluster_id(self):
        """Generate a brand new cluster id.

        Note
        ----

        This new id strictly increases after an undo + new action,
        meaning that old cluster ids are *not* reused. This ensures that
        any cluster_id-based cache will always be valid even after undo
        operations (i.e. no need for explicit cache invalidation in this case).

        """
        return self._new_cluster_id

    @property
    def n_clusters(self):
        """Total number of clusters."""
        return len(self.cluster_ids)

    @property
    def n_spikes(self):
        """Number of spikes."""
        return self._n_spikes

    @property
    def spike_ids(self):
        """Array of all spike ids."""
        return self._spike_ids

    def spikes_in_clusters(self, clusters):
        """Return the array of spike ids belonging to a list of clusters."""
        return _spikes_in_clusters(self.spike_clusters, clusters)

    # Merge preview
    # --------------------------------------------------------------------------

    @property
    def merge_preview(self):
        """The merge that `preview_merge()` shows, as a `Bunch(cluster_ids, to)`, or None."""
        preview = self._merge_preview
        return Bunch(cluster_ids=list(preview.spikes), to=preview.to) if preview else None

    def preview_merge(self, cluster_ids):
        """Show some clusters as if they were merged, until `end_merge_preview()`.

        The spikes of the clusters are assigned to the id that a merge of the clusters would
        give them, `new_cluster_id()`, so that everything reading `spike_clusters`,
        `spikes_per_cluster` and `cluster_ids` sees the merged cluster. Nothing else
        happens: the preview records no undo step, emits no `cluster` event and does not
        use up the new id. Every action, `undo()`, `redo()` and `reset()` end it first.

        Return the id of the merged cluster.

        """
        self._end_previews()
        cluster_ids = sorted({int(c) for c in cluster_ids})
        if len(cluster_ids) < 2:
            raise ValueError('A merge preview needs at least two clusters.')
        if not set(cluster_ids) <= set(self._spikes_per_cluster):
            raise ValueError('Some clusters do not exist.')
        to = self.new_cluster_id()
        spikes = {c: self._spikes_per_cluster[c] for c in cluster_ids}
        spike_ids = np.sort(np.concatenate(list(spikes.values())))
        # Keep the objects that the preview replaces, to put them back exactly.
        self._merge_preview = Bunch(to=to, spikes=spikes, cluster_ids=self._cluster_ids)
        self._spike_clusters[spike_ids] = to
        for c in cluster_ids:
            del self._spikes_per_cluster[c]
        self._spikes_per_cluster[to] = spike_ids
        kept = np.setdiff1d(self._cluster_ids, cluster_ids)
        self._cluster_ids = np.append(kept, to).astype(self._cluster_ids.dtype)
        return to

    def end_merge_preview(self):
        """Restore the clusters of the merge preview, if any. Return whether there was one."""
        preview = self._merge_preview
        if preview is None:
            return False
        self._merge_preview = None
        for c, spike_ids in preview.spikes.items():
            self._spike_clusters[spike_ids] = c
            self._spikes_per_cluster[c] = spike_ids
        self._spikes_per_cluster.pop(preview.to, None)
        self._cluster_ids = preview.cluster_ids
        return True

    def cluster_spikes(self, cluster_id):
        """Return the spikes of a cluster, as `spikes_per_cluster[cluster_id]`, but also those of a
        cluster that `preview_merge()` hides: its id still designates the same spikes."""
        if self._merge_preview is not None and cluster_id in self._merge_preview.spikes:
            return self._merge_preview.spikes[cluster_id]
        return self.spikes_per_cluster[cluster_id]

    # Unit preview
    # --------------------------------------------------------------------------

    @property
    def unit_preview(self):
        """The units that `preview_units()` proposes, or None: a `Bunch` with `cluster_ids`, the
        clusters that they come from, `to`, their ids, and `groups`, the group of each unit in
        `spike_clusters_rel`, or -1 for the unit of the spikes left in a cluster."""
        preview = self._unit_preview
        if preview is None:
            return None
        return Bunch({name: list(preview[name]) for name in ('cluster_ids', 'to', 'groups')})

    def preview_units(self, spike_ids, spike_clusters_rel):
        """Propose the units that `split(spike_ids, spike_clusters_rel)` would make, until
        `end_unit_preview()`.

        The units get the ids that the split would give them. They are added to
        `spikes_per_cluster`, and `displayed_spike_clusters()` returns them, so that the views can
        show them like any cluster. Nothing else changes: `spike_clusters` and `cluster_ids` are
        still those of the curation, the clusters that would be split are still there, and no
        `cluster` event is emitted. Every action, `undo()`, `redo()`, `reset()` and
        `preview_merge()` end the preview first.

        Return the ids of the units.

        """
        self._end_previews()
        spike_ids = _as_array(spike_ids).astype(np.int64)
        rel = _as_array(spike_clusters_rel).astype(np.int64)
        if not len(spike_ids) or len(spike_ids) != len(rel):
            raise ValueError('A unit preview needs a group for every spike.')
        order = np.argsort(spike_ids, kind='stable')
        spike_ids, rel = spike_ids[order], rel[order]
        # Work on the spikes of the split clusters only, not on every spike.
        cluster_ids = [int(c) for c in _unique(self._spike_clusters[spike_ids])]
        all_ids = np.sort(np.concatenate([self._spikes_per_cluster[c] for c in cluster_ids]))
        changed, units = _extend_assignment(
            np.searchsorted(all_ids, spike_ids),
            self._spike_clusters[all_ids],
            rel,
            self.new_cluster_id(),
        )
        order = np.argsort(changed, kind='stable')
        changed, units = all_ids[changed[order]], units[order]
        spikes = _spikes_per_cluster(units, changed)
        to = sorted(int(c) for c in spikes)
        # `_extend_assignment()` numbers the groups first, then the spikes left in each cluster.
        n_groups = int(rel.max() - rel.min()) + 1
        first = self.new_cluster_id()
        self._n_unit_previews += 1
        self._unit_preview = Bunch(
            cluster_ids=cluster_ids,
            to=to,
            groups=[int(c - first + rel.min()) if c - first < n_groups else -1 for c in to],
            spike_ids=changed,
            units=units,
            spikes_per_cluster={**self._spikes_per_cluster, **spikes},
        )
        return list(to)

    def end_unit_preview(self):
        """Forget the units of `preview_units()`, if any. Return whether there were some."""
        preview, self._unit_preview = self._unit_preview, None
        return preview is not None

    def displayed_spike_clusters(self, spike_ids):
        """Return the clusters of some spikes as the views show them: the units of
        `preview_units()`, if any, instead of the clusters that they come from."""
        spike_ids = _as_array(spike_ids).astype(np.int64)
        out = np.array(self._spike_clusters[spike_ids])
        preview = self._unit_preview
        if preview is not None and len(spike_ids):
            index = np.searchsorted(preview.spike_ids, spike_ids)
            index = np.minimum(index, len(preview.spike_ids) - 1)
            found = preview.spike_ids[index] == spike_ids
            out[found] = preview.units[index[found]]
        return out

    def displayed_clusters(self, cluster_ids):
        """Return the clusters that the views show for some clusters: a preview replaces them by
        the cluster that merging them would make, or by the units that splitting them would
        make."""
        shown = {}
        if self._merge_preview is not None:
            shown = {c: [self._merge_preview.to] for c in self._merge_preview.spikes}
        elif self._unit_preview is not None:
            shown = dict.fromkeys(self._unit_preview.cluster_ids, self._unit_preview.to)
        return list(dict.fromkeys(d for c in cluster_ids for d in shown.get(c, (c,))))

    def cluster_key(self, cluster_id):
        """Return a key that always designates the same spikes, for a cache: the id of a cluster,
        or the id and the number of the preview for a unit of `preview_units()`, as the next
        preview or split may give its id to other spikes."""
        if self._unit_preview is not None and cluster_id in self._unit_preview.to:
            return (cluster_id, self._n_unit_previews)
        return cluster_id

    def _end_previews(self):
        self.end_merge_preview()
        self.end_unit_preview()

    # Actions
    # --------------------------------------------------------------------------

    def _update_cluster_ids(self, to_remove=None, to_add=None):
        # Rebuild after an external spike-cluster mutation, but update the much
        # smaller cluster-id collection incrementally for normal operations.
        # Merge and assign already provide the complete set of removed and
        # added clusters, so rescanning every spike here is redundant.
        full_rebuild = to_remove is None and to_add is None
        if full_rebuild or not hasattr(self, '_cluster_ids'):
            self._cluster_ids = _unique(self._spike_clusters)
        else:
            cluster_ids = set(self._cluster_ids.tolist())
            if to_remove is not None:
                cluster_ids.difference_update(to_remove)
            if to_add:
                cluster_ids.update(to_add)
            self._cluster_ids = np.asarray(sorted(cluster_ids), dtype=self._spike_clusters.dtype)
        # Clusters to remove.
        if to_remove is not None:
            for clu in to_remove:
                self._spikes_per_cluster.pop(clu, None)
        # Clusters to add.
        if to_add:
            for clu, spk in to_add.items():
                self._spikes_per_cluster[clu] = spk
        if full_rebuild:
            self._spikes_per_cluster = _spikes_per_cluster(self._spike_clusters)
            return
        # If spikes_per_cluster is invalid, recompute the entire
        # spikes_per_cluster array.
        coherent = all(clu in self._spikes_per_cluster for clu in self._cluster_ids)
        if not coherent:
            logger.debug('Recompute spikes_per_cluster manually: this might take a while.')
            sc = self._spike_clusters
            self._spikes_per_cluster = _spikes_per_cluster(sc)

    def _do_assign(self, spike_ids, new_spike_clusters):
        """Make spike-cluster assignments after the spike selection has
        been extended to full clusters."""

        # Ensure spike_clusters has the right shape.
        spike_ids = _as_array(spike_ids)
        if len(new_spike_clusters) == 1 and len(spike_ids) > 1:
            new_spike_clusters = np.ones(len(spike_ids), dtype=np.int64) * new_spike_clusters[0]
        old_spike_clusters = self._spike_clusters[spike_ids]

        assert len(spike_ids) == len(old_spike_clusters)
        assert len(new_spike_clusters) == len(spike_ids)

        # Update the spikes per cluster structure.
        old_clusters = _unique(old_spike_clusters)

        # NOTE: shortcut to a merge if this assignment is effectively a merge
        # i.e. if all spikes are assigned to a single cluster.
        # The fact that spike selection has been previously extended to
        # whole clusters is critical here.
        new_clusters = _unique(new_spike_clusters)
        if len(new_clusters) == 1:
            return self._do_merge(spike_ids, old_clusters, new_clusters[0])

        # We return the UpdateInfo structure.
        up = _assign_update_info(spike_ids, old_spike_clusters, new_spike_clusters)

        # We update the new cluster id (strictly increasing during a session).
        self._new_cluster_id = max(self._new_cluster_id, max(up.added) + 1)

        # We make the assignments.
        self._spike_clusters[spike_ids] = new_spike_clusters
        # OPTIM: we update spikes_per_cluster manually. The spikes of a cluster are in increasing
        # order, whatever the order of the requested spikes: their times are, too.
        order = np.argsort(spike_ids, kind='stable')
        new_spc = _spikes_per_cluster(new_spike_clusters[order], spike_ids[order])
        self._update_cluster_ids(to_remove=old_clusters, to_add=new_spc)
        up.all_cluster_ids = list(self.cluster_ids)
        return up

    def _do_merge(self, spike_ids, cluster_ids, to):
        # Create the UpdateInfo instance here.
        descendants = [(cluster, to) for cluster in cluster_ids]
        largest_old_cluster = np.bincount(self.spike_clusters[spike_ids]).argmax()
        up = UpdateInfo(
            description='merge',
            spike_ids=spike_ids.tolist(),
            added=[to],
            deleted=list(cluster_ids),
            descendants=descendants,
            largest_old_cluster=largest_old_cluster,
        )

        # We update the new cluster id (strictly increasing during a session).
        self._new_cluster_id = max(max(up.added) + 1, self._new_cluster_id)

        # Assign the clusters.
        self.spike_clusters[spike_ids] = to
        # Update the list of non-empty cluster ids.
        # OPTIM: we update spikes_per_cluster manually.
        self._update_cluster_ids(to_remove=cluster_ids, to_add={to: spike_ids})
        up.all_cluster_ids = list(self.cluster_ids)
        return up

    def merge(self, cluster_ids, to=None):
        """Merge several clusters to a new cluster.

        Parameters
        ----------

        cluster_ids : array-like
            List of clusters to merge.
        to : integer
            The id of the new cluster. By default, this is `new_cluster_id()`.

        Returns
        -------

        up : UpdateInfo instance

        """

        if not _is_array_like(cluster_ids):
            raise ValueError('The first argument should be a list or an array.')

        self._end_previews()
        # A repeated cluster would have its spikes twice in `spikes_per_cluster`.
        cluster_ids = sorted(set(cluster_ids))
        if not set(cluster_ids) <= set(self.cluster_ids):
            raise ValueError('Some clusters do not exist.')

        # Find the new cluster number.
        if to is None:
            to = self.new_cluster_id()
        if to < self.new_cluster_id():
            raise ValueError(
                f'The new cluster numbers should be higher than {self.new_cluster_id()}.'
            )

        # NOTE: we could have called self.assign() here, but we don't.
        # We circumvent self.assign() for performance reasons.
        # assign() is a relatively costly operation, whereas merging is a much
        # cheaper operation.

        # The per-cluster spike arrays are already maintained after every
        # operation. Gathering those arrays avoids scanning the complete
        # spike-cluster vector for each merge. Restore the globally increasing
        # ordering returned by _spikes_in_clusters() for exact compatibility.
        spike_ids = np.concatenate(
            [self._spikes_per_cluster[cluster_id] for cluster_id in cluster_ids]
        )
        spike_ids.sort()

        up = self._do_merge(spike_ids, cluster_ids, to)
        undo_state = emit('request_undo_state', self, up)

        # Add to stack.
        self._undo_stack.add((spike_ids, [to], undo_state))

        emit('cluster', self, up)
        return up

    def assign(self, spike_ids, spike_clusters_rel=0):
        """Make new spike cluster assignments.

        Parameters
        ----------

        spike_ids : array-like
            List of spike ids.
        spike_clusters_rel : array-like
            Relative cluster ids of the spikes in `spike_ids`. This
            must have the same size as `spike_ids`.

        Returns
        -------

        up : UpdateInfo instance

        Note
        ----

        `spike_clusters_rel` contain *relative* cluster indices. Their values
        don't matter: what matters is whether two give spikes
        should end up in the same cluster or not. Adding a constant number
        to all elements in `spike_clusters_rel` results in exactly the same
        operation.

        The final cluster ids are automatically generated by the `Clustering`
        class. This is because we must ensure that all modified clusters
        get brand new ids. The whole library is based on the assumption that
        cluster ids are unique and "disposable". Changing a cluster always
        results in a new cluster id being assigned.

        If a spike is assigned to a new cluster, then all other spikes
        belonging to the same cluster are assigned to a brand new cluster,
        even if they were not changed explicitly by the `assign()` method.

        In other words, the list of spikes affected by an `assign()` is almost
        always a strict superset of the `spike_ids` parameter. The only case
        where this is not true is when whole clusters change: this is called
        a merge. It is implemented in a separate `merge()` method because it
        is logically much simpler, and faster to execute.

        """

        assert not isinstance(spike_ids, slice)
        self._end_previews()

        # Ensure `spike_clusters_rel` is an array-like.
        if not hasattr(spike_clusters_rel, '__len__'):
            spike_clusters_rel = spike_clusters_rel * np.ones(len(spike_ids), dtype=np.int64)

        spike_ids = _as_array(spike_ids)
        if len(spike_ids) == 0:
            return UpdateInfo()
        assert len(spike_ids) == len(spike_clusters_rel)
        if spike_ids.min() < 0:
            raise ValueError('Some spikes do not exist.')
        if spike_ids.max() >= self._n_spikes:
            raise ValueError('Some spikes do not exist.')
        # Two views may request the same spikes.
        spike_ids, spike_clusters_rel = _last_assignment_of_each_spike(
            spike_ids, spike_clusters_rel
        )

        # Normalize the spike-cluster assignment such that
        # there are only new or dead clusters, not modified clusters.
        # This implies that spikes not explicitly selected, but that
        # belong to clusters affected by the operation, will be assigned
        # to brand new clusters.
        spike_ids, cluster_ids = _extend_assignment(
            spike_ids, self._spike_clusters, spike_clusters_rel, self.new_cluster_id()
        )

        up = self._do_assign(spike_ids, cluster_ids)
        undo_state = emit('request_undo_state', self, up)

        # Add the assignment to the undo stack.
        self._undo_stack.add((spike_ids, cluster_ids, undo_state))

        emit('cluster', self, up)
        return up

    def split(self, spike_ids, spike_clusters_rel=0):
        """Split a number of spikes into a new cluster.

        This is equivalent to an `assign()` to a single new cluster.

        Parameters
        ----------

        spike_ids : array-like
            Array of spike ids to split.
        spike_clusters_rel : array-like (or None)
            Array of relative spike clusters.

        Returns
        -------

        up : UpdateInfo instance

        Note
        ----

        The note in the `assign()` method applies here as well. The list
        of spikes affected by the split is almost always a strict superset
        of the spike_ids parameter.

        """
        # self.assign() accepts relative numbers as second argument.
        return self.assign(spike_ids, spike_clusters_rel)

    def undo(self):
        """Undo the last cluster assignment operation.

        Returns
        -------

        up : UpdateInfo instance of the changes done by this operation.

        """
        self._end_previews()
        _, _, undo_state = self._undo_stack.back()

        # Retrieve the initial spike_cluster structure.
        spike_clusters_new = self._spike_clusters_base.copy()

        # Loop over the history (except the last item because we undo).
        for spike_ids, cluster_ids, _ in self._undo_stack:
            # We update the spike clusters accordingly.
            if spike_ids is not None:
                spike_clusters_new[spike_ids] = cluster_ids

        # What are the spikes affected by the last changes?
        changed = np.nonzero(self._spike_clusters != spike_clusters_new)[0]
        clusters_changed = spike_clusters_new[changed]

        up = self._do_assign(changed, clusters_changed)
        up.history = 'undo'
        # Add the undo_state object from the undone object.
        up.undo_state = undo_state

        emit('cluster', self, up)
        return up

    def redo(self):
        """Redo the last cluster assignment operation.

        Returns
        -------

        up : UpdateInfo instance of the changes done by this operation.

        """
        self._end_previews()
        # Go forward in the stack, and retrieve the new assignment.
        item = self._undo_stack.forward()
        if item is None:
            # No redo has been performed: abort.
            return

        # NOTE: the undo_state object is only returned when undoing.
        # It represents data associated to the state
        # *before* the action. What might be more useful would be the
        # undo_state object of the next item in the list (if it exists).
        spike_ids, cluster_ids, undo_state = item
        assert spike_ids is not None

        # We apply the new assignment.
        up = self._do_assign(spike_ids, cluster_ids)
        up.history = 'redo'

        emit('cluster', self, up)
        return up
