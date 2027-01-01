"""More evidence about the clusters of a `ReviewDataset`, for a reviewer to judge by.

The basic metrics of `_review_data` describe a cluster and its waveform. These tell what the
picture of a cluster, or of a pair, does not show well: the spikes that the detection missed, the
contamination that can be ruled out, the other spikes around the cluster, the spikes that do not
fit its waveform, how far apart two clouds of features are, and spikes that were counted twice.

The values come from the functions behind the views and the tools of the GUI, on the clusters of
the sorter, and with their default settings except for the outliers (`OUTLIER_RULE`). What the unit classifier or the sorter call the
cluster is left out: a reviewer would repeat it instead of judging.

"""

import numpy as np

from phy.cluster._coincident_spikes import (
    EXCESS_MIN_COUNT,
    EXCESS_P_VALUE,
    coincidence_statistic,
    coincident_pairs,
)
from phy.cluster._noise_rules import TrimRule, outlier_reference, outlier_scores
from phy.cluster._quality_metrics import sliding_refractory
from phy.cluster._separability import (
    cluster_isolation,
    complete_features,
    pair_channel_order,
    pair_d_prime,
    select_shared_channels,
)
from phy.cluster.views.missed_spikes import _amplitude_sign, estimate_missed_spikes

from ._cluster_data import sample_spikes_evenly
from ._review_data import _rounded

# Part of the identity of a review: change it when a value below changes its meaning.
EVIDENCE_VERSION = 1

# As in the views and the tools of the GUI that show these values.
N_SPIKES_FEATURES = 1000
N_OTHER_SPIKES = 10 * N_SPIKES_FEATURES
N_CHANNELS = 4
N_SPIKES_AMPLITUDES = 10_000
COINCIDENCE_WINDOW = 0.00025  # seconds
# Waveforms compared with their mean, and the channels on which they are.
N_SPIKES_WAVEFORMS = 500
MAX_CHANNELS_WAVEFORMS = 12
# The tool of the GUI takes spikes out of a cluster only beyond 20 SD, to spare overlapping
# spikes. Here, nothing is taken out, and 10 SD tells better which clusters people trim.
OUTLIER_RULE = TrimRule(n_sds=10)


def _best_channels(dataset, unit_id):
    """The channels of the template of a cluster, the largest first."""
    waveform = dataset.waveform(unit_id)
    if waveform is None:
        return []
    order = np.argsort(-np.ptp(waveform.data, axis=0), kind='stable')
    return [int(c) for c in waveform.channel_ids[order]]


def _features(dataset, spike_ids, channel_ids):
    """Return the features `(n_spikes, n_channels, n_pcs)` of some spikes, with NaN where a
    spike has none, or None when the sorter saved none."""
    model = dataset.model
    if getattr(model, 'features', None) is None:
        return None
    data = model.get_features(np.asarray(spike_ids), np.asarray(channel_ids, dtype=np.int64))
    data = np.nan_to_num(np.array(data, dtype=np.float64), nan=0.0)
    # phylib gives 0 for a channel on which a spike has no features.
    data[~np.any(data, axis=2)] = np.nan
    rows = getattr(model, 'features_rows', None)
    if rows is not None:
        data[~np.isin(spike_ids, rows)] = np.nan
    return data


# ------------------------------------------------------------------------------
# One cluster
# ------------------------------------------------------------------------------


def refractory_evidence(dataset, unit_id):
    """The contamination that the sliding refractory period can rule out."""
    result = sliding_refractory(dataset.spike_times(unit_id), dataset.model.sample_rate)
    return {
        'refractory_test': result.status,
        'contamination_below_pct': _rounded(result.min_contamination, 1),
    }


def missed_spikes_evidence(dataset, unit_id):
    """The spikes that the detection threshold missed, from the amplitudes. None when the fit is
    uncertain: it can then give any value up to 100%."""
    out = {'missed_spikes_pct': None}
    amplitudes = getattr(dataset.model, 'amplitudes', None)
    if amplitudes is None:
        return out
    spike_ids = sample_spikes_evenly(dataset.clusters[unit_id], N_SPIKES_AMPLITUDES)
    values = np.asarray(amplitudes[spike_ids], dtype=np.float64)
    estimate = estimate_missed_spikes(values * _amplitude_sign(values))
    if estimate.fraction is not None and estimate.reliable:
        out['missed_spikes_pct'] = _rounded(100 * estimate.fraction, 1)
    return out


def isolation_evidence(dataset, unit_id):
    """How much the features of the cluster mix with those of the other spikes near it."""
    out = {'nn_hit_rate': None, 'nn_miss_rate': None, 'n_clusters_nearby': None}
    channel_ids = _best_channels(dataset, unit_id)
    spike_ids = dataset.clusters[unit_id]
    data = None
    if channel_ids:
        data = _features(dataset, sample_spikes_evenly(spike_ids, N_SPIKES_FEATURES), channel_ids)
    if data is None:
        return out
    channels = select_shared_channels([data], max_channels=N_CHANNELS)
    if not len(channels):
        return out
    own, rows = complete_features(data, channels)
    n_own = round(len(spike_ids) * float(rows.mean()))
    channel_ids = [channel_ids[k] for k in channels]
    others = [
        other_ids
        for other, other_ids in dataset.clusters.items()
        if other != unit_id and not set(channel_ids).isdisjoint(_best_channels(dataset, other))
    ]
    out['n_clusters_nearby'] = len(others)
    if not others:
        return out
    # Every cluster gives the same fraction of its spikes.
    n_total = sum(map(len, others))
    fraction = min(1.0, N_OTHER_SPIKES / n_total)
    sample = [sample_spikes_evenly(ids, round(fraction * len(ids))) for ids in others]
    other, rows = complete_features(
        _features(dataset, np.sort(np.concatenate(sample)), channel_ids),
        np.arange(len(channel_ids)),
    )
    if not len(other):
        return out
    isolation = cluster_isolation(
        own, other, n_own=n_own, n_other=round(n_total * float(rows.mean()))
    )
    if isolation is not None:
        out['nn_hit_rate'] = _rounded(isolation.nn_hit_rate)
        out['nn_miss_rate'] = _rounded(isolation.nn_miss_rate)
    return out


def outlier_evidence(dataset, unit_id):
    """The spikes whose waveform does not fit the mean waveform of the cluster."""
    out = {'outlier_waveforms_pct': None}
    channel_ids = np.array(_best_channels(dataset, unit_id)[:MAX_CHANNELS_WAVEFORMS])
    if not len(channel_ids) or not dataset.source.has_raw:
        return out
    waveforms = dataset.source.raw_waveforms(
        dataset.clusters[unit_id], channel_ids, N_SPIKES_WAVEFORMS
    )
    if waveforms is None or len(waveforms) < 2:
        return out
    peak, amplitude, distance = outlier_scores(waveforms, outlier_reference(waveforms))
    outliers = OUTLIER_RULE.matches(peak=peak, amplitude=amplitude, distance=distance)
    out['outlier_waveforms_pct'] = _rounded(100 * outliers.mean(), 1)
    return out


def unit_evidence(dataset, unit_id):
    """Return more metrics of a cluster as plain numbers and words, None where unknown. This
    reads some raw data: about 0.2 s per cluster."""
    return {
        **refractory_evidence(dataset, unit_id),
        **missed_spikes_evidence(dataset, unit_id),
        **isolation_evidence(dataset, unit_id),
        **outlier_evidence(dataset, unit_id),
    }


# ------------------------------------------------------------------------------
# Two clusters
# ------------------------------------------------------------------------------


def separability_evidence(dataset, a, b):
    """How far apart two clusters are in the space of the features."""
    best = {c: _best_channels(dataset, c) for c in (a, b)}
    order = pair_channel_order(best)
    d = None
    if order:
        data = [
            _features(dataset, sample_spikes_evenly(dataset.clusters[c], N_SPIKES_FEATURES), order)
            for c in sorted(best)
        ]
        if data[0] is not None:
            d = pair_d_prime(*data, max_channels=N_CHANNELS)
    return {'d_prime': _rounded(d, 2)}


def coincidence_evidence(dataset, a, b):
    """The spikes that the two clusters have at the same time, as when one spike was detected
    twice."""
    first, second = dataset.spike_times(a), dataset.spike_times(b)
    statistic = coincidence_statistic(first, second, window=COINCIDENCE_WINDOW)
    n_coincident = len(coincident_pairs(first, second, COINCIDENCE_WINDOW)[0])
    n_smallest = min(len(first), len(second))
    return {
        'coincident_spikes_pct': _rounded(100 * n_coincident / n_smallest, 2),
        'coincident_by_chance_pct': _rounded(100 * statistic.expected / n_smallest, 2),
        'coincident_above_chance': bool(
            n_coincident >= EXCESS_MIN_COUNT and statistic.p_value < EXCESS_P_VALUE
        ),
    }


def member_evidence(dataset, unit_id):
    """Return more metrics of a cluster that is compared with another one: those that tell
    something about a merge."""
    return {**refractory_evidence(dataset, unit_id), **missed_spikes_evidence(dataset, unit_id)}


def pair_evidence(dataset, a, b):
    """Return more metrics of a pair of clusters, None where unknown."""
    return {**separability_evidence(dataset, a, b), **coincidence_evidence(dataset, a, b)}
