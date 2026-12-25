"""Per-cluster data computed from a model and a set of spikes.

Functions of `(model, spike_ids)` only: no controller, no cache, no selection. The controller
calls them on the live clusters and headless commands on the clusters saved on disk, so both
get the same values.

"""

import numpy as np
from phylib.utils import Bunch
from scipy.signal import butter, lfilter


def high_pass_filter(sample_rate, cutoff=150.0):
    """Return the default raw data filter: a 3rd-order Butterworth high-pass applied forward
    and backward."""
    b, a = butter(3, cutoff / sample_rate * 2.0, 'high')

    def high_pass(arr, axis=0):
        arr = lfilter(b, a, arr, axis=axis)
        arr = np.flip(arr, axis=axis)
        arr = lfilter(b, a, arr, axis=axis)
        arr = np.flip(arr, axis=axis)
        return arr

    return high_pass


def sample_spikes_evenly(spike_ids, n_spikes):
    """Evenly sample sorted spike IDs without allocating for the full input."""
    n_available = len(spike_ids)
    if n_spikes < 0:
        raise ValueError('n_spikes must be non-negative')
    if not n_available or not n_spikes:
        return np.array([], dtype=np.int64)
    if n_spikes >= n_available:
        return np.asarray(spike_ids, dtype=np.int64)
    if n_spikes == 1:
        return np.asarray(spike_ids[[0]], dtype=np.int64)

    indices = np.arange(n_spikes, dtype=np.int64)
    indices *= n_available - 1
    indices //= n_spikes - 1
    return np.asarray(spike_ids[indices], dtype=np.int64)


def template_totals(model):
    """Return the number of spikes and the mean spike amplitude of every template, over all
    the spikes that the sorter assigned to it."""
    spike_templates = np.asarray(model.spike_templates)
    n_templates = model.n_templates
    counts = np.bincount(spike_templates, minlength=n_templates)
    amplitudes = getattr(model, 'amplitudes', None)
    mean_amplitudes = None
    if amplitudes is not None:
        sums = np.bincount(spike_templates, weights=amplitudes, minlength=n_templates)
        with np.errstate(divide='ignore', invalid='ignore'):
            mean_amplitudes = sums / counts
    return Bunch(counts=counts, mean_amplitudes=mean_amplitudes)


def templates_are_normalized(model, totals):
    """Return whether all templates have the same norm.

    Kilosort 1 to 3 save normalized templates, and a spike is its template scaled by the
    spike's amplitude. The templates alone then do not tell large units from small ones.

    """
    templates = getattr(model, 'sparse_templates', None)
    if templates is None or getattr(model, 'amplitudes', None) is None:
        return False
    used = np.flatnonzero(totals.counts)
    used = used[used < len(templates.data)]
    if not len(used):
        return False
    norms = np.array([np.linalg.norm(templates.data[t]) for t in used])
    median = np.median(norms)
    return bool(median > 0 and np.ptp(norms) <= 1e-2 * median)


def comparable_spike_amplitudes(model, spike_ids, totals, normalized, template_amplitude):
    """Return the amplitude of some spikes on their largest channel, comparable between spikes
    of different templates.

    What `amplitudes.npy` holds depends on the sorter. When the templates are normalized
    (Kilosort 1 to 3), it is the factor that scales a template to a spike. Kilosort 4 saves the
    norm of the spike's features and templates that have the size of the unit: multiplying the
    two would count the size of the unit twice. A spike's amplitude is then that of its template,
    scaled by its value in `amplitudes.npy` relative to the mean of the template's spikes, so
    that the mean over a sorter cluster is its `amp` column.

    Parameters
    ----------
    model : TemplateModel
    spike_ids : array
    totals : Bunch
        The output of `template_totals(model)`.
    normalized : bool
        The output of `templates_are_normalized(model, totals)`.
    template_amplitude : function
        `template_id => amplitude` of a template's waveform, NaN when it has none.

    Returns
    -------
    amplitudes : array
        In the unit of the templates, NaN where unknown; or None without `amplitudes.npy`.

    """
    values = getattr(model, 'amplitudes', None)
    if values is None:
        return None
    values = np.asarray(values[spike_ids], dtype=np.float64)
    templates, index = np.unique(np.asarray(model.spike_templates[spike_ids]), return_inverse=True)
    scale = np.array([template_amplitude(int(t)) for t in templates], dtype=np.float64)
    if not normalized and len(templates):
        with np.errstate(divide='ignore', invalid='ignore'):
            scale = scale / totals.mean_amplitudes[templates]
        scale[~np.isfinite(scale)] = np.nan
    return values * scale[index]


def cluster_templates(model, spike_ids, totals, counts=None):
    """Return the templates of some spikes and the amplitude of these spikes.

    Parameters
    ----------
    model : TemplateModel
    spike_ids : array
        The spikes of one cluster.
    totals : Bunch
        The output of `template_totals(model)`.
    counts : array, optional
        The number of these spikes from every template, if already known.

    Returns
    -------
    templates : Bunch
        `template_ids`, `counts` (the number of the spikes from each template),
        `mean_amplitudes` (the mean amplitude of these spikes, None without
        `amplitudes.npy`) and `relative_amplitudes`: the mean amplitude divided by the
        mean amplitude of all the template's spikes. It is 1 when the spikes are all the
        template's spikes, and follows a split that separates large and small spikes.

    """
    if counts is None:
        counts = np.bincount(model.spike_templates[spike_ids], minlength=model.n_templates)
    template_ids = np.flatnonzero(counts)
    counts = counts[template_ids]
    relative_amplitudes = np.ones(len(template_ids))
    mean_amplitudes = None
    amplitudes = getattr(model, 'amplitudes', None)
    if amplitudes is not None and len(template_ids):
        sums = np.bincount(
            model.spike_templates[spike_ids],
            weights=amplitudes[spike_ids],
            minlength=model.n_templates,
        )
        mean_amplitudes = sums[template_ids] / counts
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = mean_amplitudes / totals.mean_amplitudes[template_ids]
        partial_templates = counts < totals.counts[template_ids]
        valid = partial_templates & np.isfinite(ratio) & (ratio > 0)
        relative_amplitudes[valid] = ratio[valid]
    return Bunch(
        template_ids=template_ids,
        counts=counts,
        mean_amplitudes=mean_amplitudes,
        relative_amplitudes=relative_amplitudes,
    )


def cluster_template_waveform(model, templates, normalized):
    """Return the mean waveform of a cluster, estimated from its templates.

    The templates are averaged, weighted by the number of the cluster's spikes from each,
    and scaled by the amplitude of these spikes: relative to all the template's spikes,
    or absolute when the templates are normalized. The estimate follows splits and merges
    without reading raw data.

    Parameters
    ----------
    model : TemplateModel
    templates : Bunch
        The output of `cluster_templates()`.
    normalized : bool
        The output of `templates_are_normalized()`.

    Returns
    -------
    waveform : Bunch or None
        `data`, shape `(n_samples, n_channels)`, on `channel_ids` (sorted), and
        `primary_channel`, the channel where the waveform's peak-to-peak amplitude is
        largest. None if the cluster has no template.

    """
    b = templates
    if not len(b.template_ids):
        return None
    if normalized and b.mean_amplitudes is not None:
        scales = np.abs(b.mean_amplitudes)
    else:
        scales = b.relative_amplitudes
    weights = b.counts * scales / np.sum(b.counts)
    templates = [model.get_template(template_id) for template_id in b.template_ids]
    if any(not template for template in templates):
        return None
    channels = [np.asarray(template.channel_ids, dtype=np.int64) for template in templates]
    channel_ids = np.unique(np.concatenate(channels))
    n_samples = max(template.template.shape[0] for template in templates)
    data = np.zeros((n_samples, len(channel_ids)), dtype=np.float32)
    for weight, template, template_channels in zip(weights, templates, channels):
        columns = np.searchsorted(channel_ids, template_channels)
        data[: template.template.shape[0], columns] += weight * template.template
    amplitude = data.max(axis=0) - data.min(axis=0)
    return Bunch(
        data=data,
        channel_ids=channel_ids,
        primary_channel=int(channel_ids[np.argmax(amplitude)]),
    )
