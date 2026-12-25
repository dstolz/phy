"""Gather the numbers of the merge summary from a controller."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from functools import partial

import numpy as np
from phylib.utils import Bunch

from phy.cluster._merge_summary import (
    N_SPIKES_AMPLITUDES,
    merge_summary,
    merged_refractoriness,
    sample_evenly,
)
from phy.cluster._metrics import (
    estimated_autocorrelogram,
    kilosort_refractoriness,
    pair_refractoriness,
    waveform_shape_similarity,
)

# Pairs of spikes counted per correlogram, and Kilosort's threshold on the ratio of a
# cross-correlogram, when the controller does not say.
_MAX_PAIRS = 100_000
_CCG_THRESHOLD = 0.25


# ------------------------------------------------------------------------------
# Merge summarizer
# ------------------------------------------------------------------------------


class MergeSummarizer:
    """Compute the merge summary of some clusters of a controller.

    Call it with the clusters to merge, the first one being the reference of the comparisons
    of pairs, while the clusters still have their spikes (before the merge preview hides
    them). It reads what the summary needs from the controller, and returns a function without
    arguments that computes the summary. That function reads neither the clusters nor the
    caches of the controller, so that it can run on another thread. Nothing changes.

    The values are those of the cluster tables: a cluster's contamination is Kilosort 4's, as
    in the `ContamPct` column when phy computes it; the cross-correlogram ratio `ccg`, its
    verdict, the contamination of two clusters merged, and the waveform `shape` and `size`
    are those of the Merge evidence similarity, computed the same way with the same bound on
    the pairs of spikes counted. With more than two clusters, the merged contamination comes
    from the autocorrelogram of all their spikes, with the same bound.

    A value that the controller cannot give (no templates, no amplitudes, too few spikes) is
    None in the summary. A failure of one part leaves the others, and is told in the notes of
    the summary.

    """

    n_spikes_amplitudes = N_SPIKES_AMPLITUDES

    def __init__(self, controller):
        self.controller = controller

    def __call__(self, cluster_ids, to=None):
        controller = self.controller
        cluster_ids = [int(c) for c in cluster_ids]
        # The arrays of spike ids are replaced when the clusters change, never modified.
        spikes_per_cluster = controller.supervisor.clustering.spikes_per_cluster
        spike_ids = {c: spikes_per_cluster[c] for c in cluster_ids}
        failures = []
        waveforms, max_lag = _part(failures, self._waveforms, ({}, 0), cluster_ids)
        amplitudes, name = _part(failures, self._amplitudes, ({}, None), spike_ids)
        return partial(
            _compute_summary,
            cluster_ids,
            spike_ids,
            np.asarray(controller.model.spike_times),
            to=to,
            max_pairs=getattr(controller, 'merge_evidence_max_pairs', _MAX_PAIRS),
            ccg_threshold=getattr(controller, 'kilosort_ccg_threshold', _CCG_THRESHOLD),
            waveforms=waveforms,
            max_lag=max_lag,
            amplitudes=amplitudes,
            amplitude_name=name,
            failures=failures,
        )

    def _waveforms(self, cluster_ids):
        """The waveforms that the Merge evidence similarity compares, for the clusters that
        have one, and the largest shift between them."""
        controller = self.controller
        get = getattr(controller, '_get_similarity_waveform', None)
        if get is None:
            return {}, 0
        waveforms = {c: get(c) for c in cluster_ids}
        # As `merge_evidence_similarity()`.
        max_lag = int(
            round(controller.similarity_max_lag_ms * 1e-3 * controller.model.sample_rate)
        )
        return {c: w for c, w in waveforms.items() if w is not None}, max_lag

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


# ------------------------------------------------------------------------------
# Computation, on any thread
# ------------------------------------------------------------------------------


def _part(failures, compute, default, *args, **kwargs):
    """Compute a part of the summary. A failure is added to a list: it must never prevent the
    preview. It is not logged, as the log handlers of the GUI need the GUI thread."""
    try:
        return compute(*args, **kwargs)
    except Exception as e:
        failures.append(f'Not computed: {compute.__name__.strip("_").replace("_", " ")} ({e}).')
        return default


def _compute_summary(
    cluster_ids,
    spike_ids,
    spike_times,
    to=None,
    max_pairs=_MAX_PAIRS,
    ccg_threshold=_CCG_THRESHOLD,
    waveforms=None,
    max_lag=0,
    amplitudes=None,
    amplitude_name=None,
    failures=(),
):
    """Return the merge summary of some clusters, from their spikes and waveforms only."""
    failures = list(failures)
    times = {c: spike_times[ids] for c, ids in spike_ids.items()}
    contamination = _part(failures, _contamination, {}, times)
    pairs = _part(
        failures, _pairs, {}, cluster_ids, times, max_pairs, ccg_threshold, waveforms, max_lag
    )
    merged = _part(
        failures,
        _merged_contamination,
        None,
        cluster_ids,
        spike_ids,
        spike_times,
        pairs,
        max_pairs,
    )
    summary = merge_summary(
        cluster_ids,
        {c: len(s) for c, s in spike_ids.items()},
        to=to,
        contamination=contamination,
        merged_contamination=merged,
        pairs=pairs,
        amplitudes=amplitudes,
        amplitude_name=amplitude_name,
        max_pairs=max_pairs,
    )
    summary.notes.extend(failures)
    return summary


def _contamination(times):
    """Kilosort's contamination ratio of each cluster, from all its spikes."""
    out = {}
    for c, t in times.items():
        metrics = kilosort_refractoriness(t)
        out[c] = None if metrics is None else metrics[0]
    return out


def _pairs(cluster_ids, times, max_pairs, ccg_threshold, waveforms, max_lag):
    """Each cluster after the first one, compared with the first one."""
    autocorrelograms = {}

    def autocorrelogram(c):
        if c not in autocorrelograms:
            autocorrelograms[c] = estimated_autocorrelogram(times[c], max_pairs=max_pairs)
        return autocorrelograms[c]

    first = cluster_ids[0]
    out = {}
    for c in cluster_ids[1:]:
        # In increasing id order, as `_get_merge_evidence()` of the controller: the random
        # subsets of large clusters depend on the order.
        pair = (min(first, c), max(first, c))
        metrics = pair_refractoriness(
            *(times[i] for i in pair),
            max_pairs=max_pairs,
            ccg_threshold=ccg_threshold,
            autocorrelograms=[autocorrelogram(i) for i in pair],
        )
        out[c] = Bunch(shape=None, size=None, metrics=metrics)
        if metrics is not None:
            out[c].update(
                ccg_ratio=metrics.ccg_ratio, verdict=metrics.verdict, thinned=metrics.thinned
            )
        if first in waveforms and c in waveforms:
            a, b = waveforms[first], waveforms[c]
            channel_ids = np.union1d(a.channel_ids, b.channel_ids)
            out[c].shape, out[c].size = waveform_shape_similarity(
                _on_channels(a, channel_ids), _on_channels(b, channel_ids), max_lag=max_lag
            )
    return out


def _merged_contamination(cluster_ids, spike_ids, spike_times, pairs, max_pairs):
    """`(ratio, thinned)` of the merged cluster, or None."""
    if len(cluster_ids) == 2:
        # The value of the Similarity View's `merged_contam` column.
        metrics = getattr(pairs.get(cluster_ids[1]), 'metrics', None)
        if metrics is not None:
            return metrics.merged_ratio, metrics.thinned
    merged = np.concatenate([spike_ids[c] for c in cluster_ids])
    return merged_refractoriness(spike_times[merged], max_pairs=max_pairs)


def _on_channels(waveform, channel_ids):
    """A waveform's data on some channels, with zeros where it is not defined."""
    out = np.zeros((waveform.data.shape[0], len(channel_ids)))
    _, i, j = np.intersect1d(channel_ids, waveform.channel_ids, return_indices=True)
    out[:, i] = waveform.data[:, j]
    return out
