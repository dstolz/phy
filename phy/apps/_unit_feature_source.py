"""Compute the unit classifier features of clusters from a model.

One implementation for the GUI, on the live clusters, and for headless training, on the
clusters saved on disk. Nothing here depends on the controller, the current selection, the
current raw data filter or the Waveform View's spike budget, so the features of a set of
spikes are always the same.

"""

import hashlib
import logging

import numpy as np

from phy.cluster._unit_features import compute_unit_features

from ._cluster_data import (
    cluster_template_waveform,
    cluster_templates,
    high_pass_filter,
    sample_spikes_evenly,
    template_totals,
    templates_are_normalized,
)

logger = logging.getLogger(__name__)

# Number of channels of a cluster used for the features: the largest ones.
MAX_FEATURE_CHANNELS = 12
# Number of spikes whose raw waveforms are read, evenly spread over the cluster.
N_RAW_SPIKES = 100


def dataset_identity(model):
    """Return an identifier of a recording and its sorting that curation never changes: a
    digest of the spike times and of the template of every spike.

    It survives moving or renaming the dataset directory.

    """
    digest = hashlib.sha256()
    for array in (model.spike_samples, model.spike_templates):
        array = np.ascontiguousarray(array)
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()[:16]


def spikes_digest(spike_ids):
    """Return a digest of the spikes of a cluster."""
    array = np.ascontiguousarray(spike_ids, dtype=np.int64)
    return hashlib.sha256(array.tobytes()).hexdigest()[:16]


class UnitFeatureSource:
    """Compute the features of clusters of one model.

    Parameters
    ----------
    model : TemplateModel
    use_raw : bool
        Whether to read raw waveforms when the model has raw data or a stored subset of
        spike waveforms.

    """

    def __init__(self, model, use_raw=True):
        self.model = model
        self.totals = template_totals(model)
        self.normalized = templates_are_normalized(model, self.totals)
        self._filter = high_pass_filter(model.sample_rate)
        self.has_raw = bool(
            use_raw
            and (
                getattr(model, 'traces', None) is not None
                or getattr(model, 'spike_waveforms', None) is not None
            )
        )

    @property
    def description(self):
        """What a model must match to be applied to this dataset."""
        return {
            'sample_rate': float(self.model.sample_rate),
            'templates_normalized': bool(self.normalized),
        }

    def raw_waveforms(self, spike_ids, channel_ids, n_spikes=N_RAW_SPIKES):
        """Return the raw waveforms of evenly sampled spikes on some channels, with the
        median of every waveform subtracted and the default high-pass filter applied."""
        model = self.model
        stored = getattr(model, 'spike_waveforms', None)
        if stored is not None:
            spike_ids = np.intersect1d(spike_ids, stored.spike_ids)
        sample = sample_spikes_evenly(np.asarray(spike_ids), n_spikes)
        if not len(sample):
            return None
        try:
            data = model.get_waveforms(sample, channel_ids)
        except Exception as e:
            logger.debug('Could not read raw waveforms for the unit classifier: %s', e)
            return None
        if data is None or data.ndim != 3 or data.shape[0] != len(sample):
            return None
        data = np.asarray(data, dtype=np.float64)
        # A stored subset holds every spike on its own channels only. Missing channels are
        # zeros, which must not be taken for a signal.
        if not np.all(np.any(data != 0, axis=(0, 1))):
            return None
        data = data - np.median(data, axis=1)[:, np.newaxis, :]
        return self._filter(data, axis=1)

    def features(self, spike_ids):
        """Return the `UnitFeatures` of a cluster given its spikes, or None if the cluster
        has no template."""
        model = self.model
        spike_ids = np.asarray(spike_ids)
        if not len(spike_ids):
            return None
        templates = cluster_templates(model, spike_ids, self.totals)
        waveform = cluster_template_waveform(model, templates, self.normalized)
        if waveform is None:
            return None

        # Keep the largest channels, in decreasing order of amplitude.
        amplitude = waveform.data.max(axis=0) - waveform.data.min(axis=0)
        order = np.argsort(-amplitude, kind='stable')[:MAX_FEATURE_CHANNELS]
        channel_ids = waveform.channel_ids[order]
        template = waveform.data[:, order]

        raw = self.raw_waveforms(spike_ids, channel_ids) if self.has_raw else None
        amplitudes = getattr(model, 'amplitudes', None)
        return compute_unit_features(
            template,
            np.asarray(model.channel_positions)[channel_ids],
            model.sample_rate,
            raw_waveforms=raw,
            spike_times=np.asarray(model.spike_times)[spike_ids],
            duration=getattr(model, 'duration', None),
            spike_amplitudes=amplitudes[spike_ids] if amplitudes is not None else None,
            n_templates=len(templates.template_ids),
        )
