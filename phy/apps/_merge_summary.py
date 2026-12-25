"""Gather the numbers of the merge summary from a controller."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging

import numpy as np
from phylib.utils import Bunch

from phy.cluster._merge_summary import (
    N_SPIKES_AMPLITUDES,
    merge_summary,
    merged_refractoriness,
    sample_evenly,
)
from phy.cluster._metrics import (
    kilosort_refractoriness,
    pair_refractoriness,
    waveform_shape_similarity,
)

logger = logging.getLogger(__name__)

# Pairs of spikes counted per correlogram when the controller does not say.
_MAX_PAIRS = 100_000


# ------------------------------------------------------------------------------
# Merge summarizer
# ------------------------------------------------------------------------------


class MergeSummarizer:
    """Compute the merge summary of some clusters of a controller.

    Call it with the clusters to merge, the first one being the reference of the comparisons
    of pairs, while the clusters still have their spikes (before the merge preview hides
    them). It changes nothing.

    The values are those of the cluster tables: a cluster's contamination is Kilosort 4's, as
    in the `ContamPct` column when phy computes it; the cross-correlogram ratio `ccg`, its
    verdict, the contamination of two clusters merged, and the waveform `shape` and `size`
    are those of the Merge evidence similarity, from the same per-session caches and with the
    same bound on the pairs of spikes counted. With more than two clusters, the merged
    contamination comes from the autocorrelogram of all their spikes, with the same bound.

    A value that the controller cannot give (no templates, no amplitudes, too few spikes) is
    None in the summary. A failure of one part leaves the others.

    """

    n_spikes_amplitudes = N_SPIKES_AMPLITUDES

    def __init__(self, controller):
        self.controller = controller

    def __call__(self, cluster_ids, to=None):
        controller = self.controller
        cluster_ids = [int(c) for c in cluster_ids]
        spikes_per_cluster = controller.supervisor.clustering.spikes_per_cluster
        spike_ids = {c: spikes_per_cluster[c] for c in cluster_ids}
        max_pairs = getattr(controller, 'merge_evidence_max_pairs', _MAX_PAIRS)

        contamination = self._part(self._contamination, {}, spike_ids)
        pairs = self._part(self._pairs, {}, cluster_ids, spike_ids, max_pairs)
        merged = self._part(self._merged_contamination, None, cluster_ids, spike_ids, pairs)
        amplitudes, name = self._part(self._amplitudes, ({}, None), spike_ids)
        return merge_summary(
            cluster_ids,
            {c: len(s) for c, s in spike_ids.items()},
            to=to,
            contamination=contamination,
            merged_contamination=merged,
            pairs=pairs,
            amplitudes=amplitudes,
            amplitude_name=name,
            max_pairs=max_pairs,
        )

    def _part(self, compute, default, *args):
        try:
            return compute(*args)
        except Exception as e:  # The summary must never prevent the preview.
            logger.warning('Merge summary: %s failed: %s.', compute.__name__.strip('_'), e)
            return default

    def _spike_times(self, spike_ids):
        return np.asarray(self.controller.model.spike_times)[spike_ids]

    def _contamination(self, spike_ids):
        """Kilosort's contamination ratio of each cluster, from all its spikes."""
        cached = getattr(self.controller, '_get_kilosort_refractoriness', None)
        out = {}
        for c, ids in spike_ids.items():
            if cached is not None:
                metrics = cached(c)
            else:
                metrics = kilosort_refractoriness(self._spike_times(ids))
            out[c] = None if metrics is None else metrics[0]
        return out

    def _pairs(self, cluster_ids, spike_ids, max_pairs):
        """Each cluster after the first one, compared with the first one."""
        controller = self.controller
        first = cluster_ids[0]
        evidence = getattr(controller, '_get_merge_evidence', None)
        get_waveform = getattr(controller, '_get_similarity_waveform', None)
        reference = get_waveform(first) if get_waveform is not None else None
        out = {}
        for c in cluster_ids[1:]:
            if evidence is not None:
                metrics = evidence(first, c)
            else:
                metrics = pair_refractoriness(
                    self._spike_times(spike_ids[min(first, c)]),
                    self._spike_times(spike_ids[max(first, c)]),
                    max_pairs=max_pairs,
                )
            pair = Bunch(shape=None, size=None, metrics=metrics)
            if metrics is not None:
                pair.update(
                    ccg_ratio=metrics.ccg_ratio, verdict=metrics.verdict, thinned=metrics.thinned
                )
            waveform = get_waveform(c) if reference is not None else None
            if waveform is not None:
                # As `merge_evidence_similarity()`.
                max_lag = int(
                    round(controller.similarity_max_lag_ms * 1e-3 * controller.model.sample_rate)
                )
                channel_ids = np.union1d(reference.channel_ids, waveform.channel_ids)
                pair.shape, pair.size = waveform_shape_similarity(
                    _on_channels(reference, channel_ids),
                    _on_channels(waveform, channel_ids),
                    max_lag=max_lag,
                )
            out[c] = pair
        return out

    def _merged_contamination(self, cluster_ids, spike_ids, pairs):
        """`(ratio, thinned)` of the merged cluster, or None."""
        if len(cluster_ids) == 2:
            # The value of the Similarity View's `merged_contam` column.
            metrics = getattr(pairs.get(cluster_ids[1]), 'metrics', None)
            if metrics is not None:
                return metrics.merged_ratio, metrics.thinned
        merged = np.concatenate([spike_ids[c] for c in cluster_ids])
        max_pairs = getattr(self.controller, 'merge_evidence_max_pairs', _MAX_PAIRS)
        return merged_refractoriness(self._spike_times(merged), max_pairs=max_pairs)

    def _amplitudes(self, spike_ids):
        """The amplitudes of at most `n_spikes_amplitudes` spikes of each cluster, in the unit of
        the `amp` column: spikes of different templates compare."""
        get = getattr(self.controller, '_get_comparable_spike_amplitudes', None)
        if get is None or getattr(self.controller.model, 'amplitudes', None) is None:
            return {}, None
        out = {
            c: get(np.sort(sample_evenly(ids, self.n_spikes_amplitudes)))
            for c, ids in spike_ids.items()
        }
        return out, 'template'


def _on_channels(waveform, channel_ids):
    """A waveform's data on some channels, with zeros where it is not defined."""
    out = np.zeros((waveform.data.shape[0], len(channel_ids)))
    _, i, j = np.intersect1d(channel_ids, waveform.channel_ids, return_indices=True)
    out[:, i] = waveform.data[:, j]
    return out
