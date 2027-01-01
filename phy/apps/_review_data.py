"""What a reviewer needs to know about the clusters of a dataset, without a window.

The shared core of the two ways in which Claude reviews a sorting: a Claude Code session that
runs the `phy review-*` commands, and `phy review-claude`, which calls the Claude API. It lists
the clusters with their metrics, and the candidates: the pairs that could be one neuron and the
clusters whose group is not obvious.

Everything is about the clusters as the sorter left them (`spike_templates.npy`), which are those
of the files of proposals. The groups that a person gave, and the clusters that they made, are
never read here: a reviewer that saw them could not be scored against them.

Nothing is written in the directory of the dataset.

"""

import logging
import math

import numpy as np

from phy.cluster._metrics import (
    estimated_autocorrelogram,
    kilosort_refractoriness,
    pair_refractoriness,
    waveform_shape_similarity,
)
from phy.cluster._unit_overview import (
    channel_amplitudes,
    template_unit_position,
    waveform_shape_metrics,
)

from ._cluster_data import cluster_template_waveform, cluster_templates
from ._unit_feature_source import UnitFeatureSource, dataset_identity
from ._utils import _close_trace_reader

logger = logging.getLogger(__name__)

# Clusters with fewer spikes than this show too little for a review of their own, or of a pair.
MIN_SPIKES = 50
MIN_SPIKES_PAIR = 20
# The least similarity of two templates for their clusters to be a candidate merge.
MIN_SIMILARITY = 0.5
# Two clusters whose cross-correlogram has no refractory period are a candidate only when their
# waveforms have the same shape: people do merge such clusters, when both are contaminated.
MIN_SHAPE_NOT_REFRACTORY = 0.9
# A cluster that the unit classifier calls noise with at least this confidence is not reviewed.
MAX_NOISE_CONFIDENCE = 0.95
# Pairs of spikes counted per correlogram, as in the merge summary.
_MAX_PAIRS = 100_000
# Channels this far below the largest one are left out of the position of a cluster.
_MIN_AMPLITUDE_FRACTION = 0.1
_PRESENCE_BINS = 50


def _rounded(value, digits=3):
    """A plain number for JSON: None when it is not finite."""
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


class ReviewDataset:
    """The clusters of the sorter of one dataset, read only.

    Use it as a context manager: the raw data stay mapped until `close()`.

    """

    def __init__(self, params_path, allow_python_execution=False):
        from ._classifier import _load_model_read_only, spikes_per_cluster

        self.params_path = params_path
        self.model = _load_model_read_only(
            params_path, allow_python_execution=allow_python_execution
        )
        try:
            self.dataset_id = dataset_identity(self.model)
            self.source = UnitFeatureSource(self.model)
            self.clusters = spikes_per_cluster(self.model.spike_templates)
        except BaseException:
            self.close()
            raise
        self._waveforms = {}
        self._autocorrelograms = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        # `model.close()` leaves the raw data mapped, which locks the file on Windows.
        _close_trace_reader(getattr(self.model, 'traces', None))
        self.model.close()

    # Clusters
    # -------------------------------------------------------------------------

    @property
    def unit_ids(self):
        return sorted(self.clusters)

    @property
    def duration(self):
        duration = getattr(self.model, 'duration', None)
        return float(duration) if duration else float(np.max(self.model.spike_times))

    def check_unit_ids(self, unit_ids):
        """Raise ValueError if a cluster is not one of the sorter's."""
        unknown = [c for c in unit_ids if c not in self.clusters]
        if unknown:
            raise ValueError(
                f'The sorter has no cluster {", ".join(map(str, unknown))} in this dataset.'
            )

    def spike_times(self, unit_id):
        return np.asarray(self.model.spike_times)[self.clusters[unit_id]]

    def waveform(self, unit_id):
        """The waveform of a cluster from its templates (`cluster_template_waveform`), or None."""
        if unit_id not in self._waveforms:
            templates = cluster_templates(self.model, self.clusters[unit_id], self.source.totals)
            self._waveforms[unit_id] = cluster_template_waveform(
                self.model, templates, self.source.normalized
            )
        return self._waveforms[unit_id]

    def unit_metrics(self, unit_id):
        """Return the metrics of a cluster as plain numbers, None where unknown."""
        times = self.spike_times(unit_id)
        n_spikes = len(times)
        metrics = {
            'id': int(unit_id),
            'n_spikes': n_spikes,
            'firing_rate_hz': _rounded(n_spikes / self.duration),
        }
        refractoriness = kilosort_refractoriness(times)
        metrics['contamination_pct'] = (
            None if refractoriness is None else _rounded(100 * refractoriness[0], 1)
        )
        counts, _ = np.histogram(times, bins=_PRESENCE_BINS, range=(0, self.duration))
        metrics['presence_ratio'] = _rounded(np.mean(counts > 0), 2)
        waveform = self.waveform(unit_id)
        if waveform is None:
            return metrics
        amplitudes = channel_amplitudes(waveform.data)
        x, y = template_unit_position(
            waveform.data,
            np.asarray(self.model.channel_positions)[waveform.channel_ids],
            min_fraction=_MIN_AMPLITUDE_FRACTION,
        )
        shape = waveform_shape_metrics(waveform.data, self.model.sample_rate)
        metrics.update(
            channel=int(waveform.primary_channel),
            x_um=_rounded(x, 1),
            y_um=_rounded(y, 1),
            template_amplitude=_rounded(amplitudes.max()),
            n_channels_above_half=int(np.sum(amplitudes >= 0.5 * amplitudes.max())),
            **{name: _rounded(value) for name, value in shape.items()},
        )
        return metrics

    # Pairs
    # -------------------------------------------------------------------------

    def _common_waveforms(self, a, b):
        """The waveforms of two clusters on the channels of either, 0 where one has none."""
        first, second = self.waveform(a), self.waveform(b)
        if first is None or second is None:
            return None
        channel_ids = np.union1d(first.channel_ids, second.channel_ids)
        out = []
        for waveform in (first, second):
            data = np.zeros((waveform.data.shape[0], len(channel_ids)))
            data[:, np.searchsorted(channel_ids, waveform.channel_ids)] = waveform.data
            out.append(data)
        return out

    def _autocorrelogram(self, unit_id):
        if unit_id not in self._autocorrelograms:
            self._autocorrelograms[unit_id] = estimated_autocorrelogram(
                self.spike_times(unit_id), max_pairs=_MAX_PAIRS
            )
        return self._autocorrelograms[unit_id]

    def template_similarity(self, a, b):
        """The similarity that the sorter gives to the templates of two clusters, or None."""
        similarity = getattr(self.model, 'similar_templates', None)
        if similarity is None or max(a, b) >= len(similarity):
            return None
        return _rounded(similarity[a, b])

    def pair_metrics(self, a, b):
        """Return what tells whether two clusters are one neuron, None where unknown."""
        metrics = {'unit_ids': [int(a), int(b)], 'similarity': self.template_similarity(a, b)}
        pair = pair_refractoriness(
            self.spike_times(a),
            self.spike_times(b),
            max_pairs=_MAX_PAIRS,
            autocorrelograms=(self._autocorrelogram(a), self._autocorrelogram(b)),
        )
        if pair is not None:
            metrics.update(
                ccg_ratio=_rounded(pair.ccg_ratio),
                ccg_verdict=pair.verdict or 'undecided',
                merged_contamination_pct=_rounded(100 * pair.merged_ratio, 1),
            )
        else:
            metrics.update(ccg_ratio=None, ccg_verdict='undecided', merged_contamination_pct=None)
        waveforms = self._common_waveforms(a, b)
        if waveforms is not None:
            shape, size = waveform_shape_similarity(
                *waveforms, max_lag=round(self.model.sample_rate * 0.0005)
            )
            metrics.update(waveform_shape=_rounded(shape), waveform_size_ratio=_rounded(size))
        return metrics

    # Candidates
    # -------------------------------------------------------------------------

    def merge_candidates(
        self, unit_ids=None, min_similarity=MIN_SIMILARITY, min_spikes=MIN_SPIKES_PAIR
    ):
        """Return the metrics of the pairs of clusters that could be one neuron, the most
        similar first.

        These are the pairs of `unit_ids` (all the clusters by default) whose templates the
        sorter finds similar, without those whose cross-correlogram clearly has no refractory
        period (`pair_refractoriness`) and whose waveforms differ in shape.

        """
        similarity = getattr(self.model, 'similar_templates', None)
        if similarity is None:
            return []
        unit_ids = [
            c
            for c in (self.unit_ids if unit_ids is None else sorted(unit_ids))
            if len(self.clusters[c]) >= min_spikes and c < len(similarity)
        ]
        if len(unit_ids) < 2:
            return []
        block = np.asarray(similarity[np.ix_(unit_ids, unit_ids)], dtype=np.float64)
        # The sorter's matrix need not be exactly symmetric.
        block = np.maximum(block, block.T)
        rows, columns = np.nonzero(np.triu(block >= min_similarity, k=1))
        order = np.argsort(-block[rows, columns], kind='stable')
        pairs = (self.pair_metrics(unit_ids[rows[k]], unit_ids[columns[k]]) for k in order)
        return [
            pair
            for pair in pairs
            if pair['ccg_verdict'] != 'different'
            or (pair.get('waveform_shape') or 0) >= MIN_SHAPE_NOT_REFRACTORY
        ]

    def uncertain_units(
        self, classifier=None, min_spikes=MIN_SPIKES, max_noise_confidence=MAX_NOISE_CONFIDENCE
    ):
        """Return the clusters worth a review: those with enough spikes, without those that
        the unit classifier, if there is one, calls noise with confidence."""
        unit_ids = [c for c in self.unit_ids if len(self.clusters[c]) >= min_spikes]
        if classifier is None:
            return unit_ids
        rows = [(c, self.source.features(self.clusters[c])) for c in unit_ids]
        rows = [(c, features) for c, features in rows if features is not None]
        if not rows:
            return unit_ids
        labels, confidences = classifier.predict(
            np.vstack([features.values for _, features in rows]),
            np.vstack([features.waveform for _, features in rows]),
        )
        noise = {
            c
            for (c, _), label, confidence in zip(rows, labels, confidences)
            if label == 'noise' and confidence >= max_noise_confidence
        }
        return [c for c in unit_ids if c not in noise]


def usable_classifier(dataset, config_dir=None):
    """Return the unit classifier of the user if it applies to a dataset, or None and why."""
    from ._classifier_io import description_mismatch, read_classifier, store_dir

    try:
        classifier, reason = read_classifier(store_dir(config_dir), allow_stale_data=True)
    except ImportError as e:
        return None, str(e)
    if classifier is not None:
        reason = description_mismatch(classifier, dataset.source.description)
    return (classifier, None) if reason is None else (None, reason)
