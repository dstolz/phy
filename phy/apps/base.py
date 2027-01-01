"""Base controller to make clustering GUIs."""


# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import shutil
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from functools import partial, wraps
from numbers import Integral
from operator import itemgetter
from pathlib import Path

import numpy as np
from phylib.io.array import SpikeSelector, _flatten
from phylib.io.model import from_sparse
from phylib.io.traces import extract_waveforms
from phylib.stats import correlograms
from phylib.utils import Bunch, connect, emit, unconnect
from phylib.utils._misc import write_tsv
from scipy.signal import butter, lfilter

from phy._provenance import _add_log_file, _append_curation_save, _new_session
from phy.cluster._journal import JOURNAL_FILENAME, CurationJournal, JournalRecorder
from phy.cluster._metrics import (
    estimated_autocorrelogram,
    kilosort_refractoriness,
    pair_refractoriness,
    waveform_shape_similarity,
    waveform_similarity,
)
from phy.cluster._propositions import (
    MergePropositionCatalog,
    MergePropositionController,
    decode_curation_mapping,
    decode_review_mapping,
)
from phy.cluster._separability import d_prime_overlap, pair_channel_order, pair_d_prime
from phy.cluster._spike_cleanup import attach_spike_cleanup
from phy.cluster._utils import RotatingProperty
from phy.cluster.supervisor import Supervisor
from phy.cluster.views import (
    AmplitudeView,
    ClusterScatterView,
    CorrelogramView,
    FeatureView,
    FiringRateView,
    ISIView,
    MissedSpikesView,
    ProbeView,
    RasterView,
    ScatterView,
    SeparabilityView,
    SimilarityMatrixView,
    TemplateView,
    TraceImageView,
    TraceView,
    WaveformView,
    select_traces,
    waveform_error_bands,
)
from phy.cluster.views.base import (
    BaseColorView,
    BaseGlobalView,
    ManualClusteringView,
    RecordingTimeAxisMixin,
)
from phy.cluster.views.similarity_matrix import similarity_label
from phy.cluster.views.trace import _iter_spike_waveforms
from phy.gui import GUI
from phy.gui.button_bar import set_button
from phy.gui.gui import _prompt_save
from phy.gui.qt import (
    AsyncCaller,
    QActionGroup,
    QLabel,
    QObject,
    QSize,
    Qt,
    QToolBar,
    input_dialog,
    pyqtSignal,
    pyqtSlot,
)
from phy.gui.state import _gui_state_path
from phy.gui.widgets import IPythonView, view_settings_dialog
from phy.utils._cluster_files import resolve_model_metadata
from phy.utils.color import colormaps
from phy.utils.context import Context, _cache_methods
from phy.utils.plugin import _emit_isolated, attach_plugins

from ._classifier import (
    CONFIDENCE_COLUMN,
    SORTER_LABEL_FIELD,
    SUGGESTION_COLUMN,
    has_unit_classifier,
    load_unit_classifier_session,
)
from ._classifier_dialog import attach_classifier_dialog
from ._cluster_data import (
    cluster_template_waveform,
    cluster_templates,
    comparable_spike_amplitudes,
    high_pass_filter,
    template_totals,
    templates_are_normalized,
)
from ._cluster_data import sample_spikes_evenly as _sample_spikes_evenly
from ._kilosort_features import kilosort_feature_channels
from ._merge_summary import MergeSummarizer
from ._proposition_io import (
    PropositionSourceChangedError,
    load_proposition_documents,
    write_review_document,
)
from ._quality import QUALITY_COLUMNS
from ._unit_feature_source import dataset_identity
from ._utils import (
    _close_trace_reader,
    _label_file_error,
    _restore_files_on_error,
    _TraceNavigationPrefetch,
)

logger = logging.getLogger(__name__)

# Size in pixels of the icons of the Quality buttons, smaller than the others of the main toolbar.
_QUALITY_ICON_SIZE = QSize(16, 16)

# Default view layouts after the first one. The tables are on the left in all of them.
_TABLES = (
    'v',
    (0.5, 'ClusterView'),
    (0.35, 'SimilarityView'),
    (0.15, 'MergePropositionsView'),
)
# Are these clusters the same unit?
_COMPARE_LAYOUT = (
    'h',
    (0.22, _TABLES),
    (0.28, 'WaveformView'),
    (0.25, ('v', (0.55, 'CorrelogramView'), (0.45, 'SimilarityMatrixView'))),
    (0.25, ('v', (0.6, 'FeatureView'), (0.4, 'AmplitudeView'))),
)
# Is this cluster a well-isolated and stable unit?
_QUALITY_LAYOUT = (
    'h',
    (0.22, _TABLES),
    (0.26, ('v', (0.65, 'WaveformView'), (0.35, 'ProbeView'))),
    (
        0.52,
        (
            'v',
            (0.38, 'AmplitudeView'),
            (0.24, 'FiringRateView'),
            (
                0.38,
                (
                    'h',
                    (1, 'CorrelogramView'),
                    (1, 'ISIView'),
                    (1, 'MissedSpikesView'),
                ),
            ),
        ),
    ),
)
# What do the spikes look like in the recording?
_TRACES_LAYOUT = (
    'h',
    (0.2, _TABLES),
    (0.58, ('v', (0.75, 'TraceView'), (0.25, 'AmplitudeView'))),
    (0.22, ('v', (0.65, 'WaveformView'), (0.35, 'ProbeView'))),
)

# Keyword arguments of cached controller methods that hold cluster ids.
_CLUSTER_ID_ARGUMENTS = ('cluster_id', 'cluster_ids', 'first_cluster')

# Columns of the cluster view that phy computes, and exports to `cluster_info.tsv`.
_COMPUTED_COLUMNS = (
    'n_spikes',
    'ch',
    'sh',
    'depth',
    'fr',
    'amp',
    *QUALITY_COLUMNS,
    SUGGESTION_COLUMN,
    CONFIDENCE_COLUMN,
)


# ------------------------------------------------------------------------------
# Utils
# ------------------------------------------------------------------------------


def _writes_saved_files(write):
    """Tell the lab-database context while a save handler writes files of the dataset.

    It may be reading the files of the save before, and Windows does not let an open file
    be replaced (see `phy.apps._labdb.Context.writing`).
    """

    @wraps(write)
    def wrapped(self, *args, **kwargs):
        writing = getattr(getattr(self, '_labdb', None), 'writing', None)
        with writing() if writing is not None else nullcontext():
            return write(self, *args, **kwargs)

    return wrapped


def _concatenate_parents_attributes(cls, name):
    """Return the concatenation of class attributes of a given name among all parents of a
    class."""
    return _flatten([getattr(_, name, ()) for _ in inspect.getmro(cls)])


# Version of the sorter metric formulas, saved in the dataset's cache with the outcome of
# checking them against the sorter's values. Increase it when a formula changes, so that phy
# checks the formulas again instead of reusing an outcome from an earlier session.
_SORTER_METRIC_FORMULAS_VERSION = 1


def _round_like_kilosort(value):
    """Round a metric value to one decimal, as Kilosort writes it."""
    return float(f'{value:.1f}')


def _has_metric_value(value):
    """Return whether a value read from a cluster metric file is present."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return False
    return not (isinstance(value, float) and math.isnan(value))


def _formula_name(formula):
    """Return the name of a sorter metric formula with its fixed arguments, such as
    `_kilosort_label(acg_threshold=0.1)`."""
    keywords = getattr(formula, 'keywords', None) or {}
    name = getattr(formula, 'func', formula).__name__
    args = ', '.join(f'{key}={value!r}' for key, value in sorted(keywords.items()))
    return f'{name}({args})'


def _metric_value_key(value):
    """Return a value read from a cluster metric file in a form that JSON keeps exactly."""
    if isinstance(value, str):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return repr(value)


def _metric_values_agree(computed, expected):
    """Return whether a recomputed metric value matches a value written by the sorter.

    Numbers agree within the sorter's rounding to one decimal plus 5%, which absorbs small
    differences between sorter versions. Labels must be equal.

    """
    if computed is None:
        return False
    if isinstance(computed, str) or isinstance(expected, str):
        return str(computed) == str(expected)
    try:
        computed, expected = float(computed), float(expected)
    except (TypeError, ValueError):
        return False
    return abs(computed - expected) <= 0.05 + 0.05 * abs(expected)


def _waveform_on_channels(waveform, channel_ids):
    """Return a waveform's data on some channels, with zeros where it is not defined."""
    out = np.zeros((waveform.data.shape[0], len(channel_ids)))
    for i, channel_id in enumerate(channel_ids):
        j = np.searchsorted(waveform.channel_ids, channel_id)
        if j < len(waveform.channel_ids) and waveform.channel_ids[j] == channel_id:
            out[:, i] = waveform.data[:, j]
    return out


def _get_cached(cache, key, compute, max_size):
    """Return the value of a key in an `OrderedDict` cache, computed and added if missing.

    The cache keeps the `max_size` keys used last.

    """
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    value = cache[key] = compute()
    while len(cache) > max_size:
        cache.popitem(last=False)
    return value


def _allocate_spike_counts(available, per_cluster=None, total=None):
    """Allocate a bounded spike budget fairly across clusters.

    Small clusters keep all of their available spikes and leave their unused
    share for larger clusters. The returned counts never exceed either limit.
    """
    available = np.asarray(available, dtype=np.int64)
    if not len(available):
        return available.copy()
    available = np.maximum(available, 0)
    capacity = (
        np.minimum(available, max(0, per_cluster)) if per_cluster is not None else available.copy()
    )
    if total is None or capacity.sum() <= max(0, total):
        return capacity

    allocated = np.zeros(len(capacity), dtype=np.int64)
    remaining = min(max(0, total), int(capacity.sum()))
    active = np.flatnonzero(capacity)
    while remaining and len(active):
        share, remainder = divmod(remaining, len(active))
        increment = np.minimum(
            capacity[active] - allocated[active],
            share + (np.arange(len(active)) < remainder),
        )
        allocated[active] += increment
        remaining -= int(increment.sum())
        active = active[allocated[active] < capacity[active]]
    return allocated


def _select_spikes_evenly(selector, n_spikes, cluster_ids, **kwargs):
    """Use phylib's even selector when available, with a 2.7-compatible fallback."""
    # TODO: After phylib releases the even/disjoint selection APIs and phy raises
    # its minimum phylib version, remove this fallback and the constructor check
    # in `_set_selector()`.
    if 'sample_evenly' in inspect.signature(selector).parameters:
        return selector(n_spikes, cluster_ids, sample_evenly=True, **kwargs)

    selected = [
        _sample_spikes_evenly(selector(None, [cluster_id], **kwargs), n_spikes)
        for cluster_id in cluster_ids
    ]
    if not selected:
        return np.array([], dtype=np.int64)
    return np.concatenate(selected)


def _spike_budget_fields(per_cluster, total, max_n_clusters, background=None):
    """Return dialog fields for a per-cluster budget and optional shared cap."""
    per_cluster_default = per_cluster if per_cluster is not None else total or 100000
    total_default = total if total is not None else per_cluster_default * max(1, max_n_clusters)
    fields = [
        {
            'name': 'use_per_cluster',
            'label': 'Use per-cluster budget',
            'default': per_cluster is not None,
            'vtype': 'bool',
            'tooltip': 'Limit how many spikes are used from each selected cluster.',
        },
        {
            'name': 'per_cluster',
            'label': 'Spikes per cluster',
            'default': per_cluster_default,
            'vtype': 'int',
            'minimum': 1,
            'maximum': 10**9,
            'suffix': ' spikes',
            'tooltip': 'Largest number of spikes used from each selected cluster.',
            'enabled_by': 'use_per_cluster',
        },
        {
            'name': 'use_total',
            'label': 'Use shared total budget',
            'default': total is not None,
            'vtype': 'bool',
            'tooltip': 'Limit how many spikes are used from all selected clusters together.',
        },
        {
            'name': 'total',
            'label': 'Shared total spikes',
            'default': total_default,
            'vtype': 'int',
            'minimum': 1,
            'maximum': 10**9,
            'suffix': ' spikes',
            'tooltip': 'Largest number of spikes used from all selected clusters together, '
            'shared evenly. What small clusters do not need goes to the larger ones.',
            'enabled_by': 'use_total',
        },
    ]
    if background is not None:
        fields.append(
            {
                'name': 'background',
                'label': 'Background spikes',
                'default': background,
                'vtype': 'int',
                'minimum': 1,
                'maximum': 10**9,
                'suffix': ' spikes',
                'tooltip': 'Largest number of grey spikes shown from clusters that are not selected.',
            }
        )
    return fields


def _spike_budget_values(values):
    """Return the per-cluster and optional shared budgets from dialog values."""
    per_cluster = values['per_cluster'] if values['use_per_cluster'] else None
    total = values['total'] if values['use_total'] else None
    return per_cluster, total


class Selection(Bunch):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller

    @property
    def cluster_ids(self):
        return self.controller.supervisor.selected


@contextmanager
def _record_handlers(controller, handlers):
    """Add to `handlers` the event handlers connected in this context, by plugins, without a sender
    or to the events of the controller. Those of a GUI or a view are released with it."""
    # phylib does not publish its list of callbacks.
    emitter = connect.__self__

    def key(callback):
        event, sender, func, _ = callback
        # Not the identity of the callback itself: `unconnect()` makes all of them anew.
        return event, id(sender), id(func)

    # This list keeps the callbacks alive, so that no new object takes one of their ids.
    before = list(emitter._callbacks)
    known = set(map(key, before))
    try:
        yield
    finally:
        handlers.extend(
            callback[2]
            for callback in emitter._callbacks
            if key(callback) not in known and (callback[1] is None or callback[1] is controller)
        )


class _StatusRelay(QObject):
    """Set the status message of a GUI on the thread of the GUI, which alone may touch its
    widgets: a message sent from another thread is queued."""

    message = pyqtSignal(str)

    def __init__(self, gui):
        super().__init__()
        self.gui = gui
        self.message.connect(self._show)

    @pyqtSlot(str)
    def _show(self, message):
        # The window may have been deleted after the message was queued.
        with contextlib.suppress(RuntimeError):
            self.gui.status_message = message


class StatusBarHandler(logging.Handler):
    """Logging handler that displays messages in the status bar of a GUI."""

    def __init__(self, gui):
        self.gui = gui
        self._relay = _StatusRelay(gui)
        super().__init__()

    def emit(self, record):
        self._relay.message.emit(self.format(record))


# --------------------------------------------------------------------------
# Raw data filtering
# --------------------------------------------------------------------------


class RawDataFilter(RotatingProperty):
    def __init__(self):
        super().__init__()
        self.add('raw', lambda x, axis=None: x)
        # Filters known to filter every channel on its own, along the filtered axis. A filter
        # added later, by a plugin, may combine channels.
        self._channel_independent = {self.get('raw')}

    def add_default_filter(self, sample_rate):
        self.add_filter(high_pass_filter(sample_rate), name='high_pass')
        self._channel_independent.add(self.get('high_pass'))
        self.set('high_pass')

    def is_channel_independent(self, name=None):
        """Return whether a filter, by default the current one, is known to filter every
        channel on its own, so that filtering some channels gives the same values on them as
        filtering more channels."""
        return self.get(name) in self._channel_independent

    def add_filter(self, fun=None, name=None):
        """Add a raw data filter."""
        if fun is None:  # pragma: no cover
            return partial(self.add_filter, name=name)
        name = name or fun.__name__
        logger.debug('Add filter `%s`.', name)
        self.add(name, fun)

    def apply(self, arr, axis=None, name=None):
        """Filter raw data."""
        self.set(name or self.current)
        fun = self.get()
        if fun:
            logger.log(5, 'Applying filter `%s` to raw data.', self.current)
            arrf = fun(arr, axis=axis)
            assert arrf.shape == arr.shape
            arr = arrf
        return arr


# ------------------------------------------------------------------------------
# View mixins
# ------------------------------------------------------------------------------


class WaveformMixin:
    n_spikes_waveforms = 100
    n_spikes_waveforms_total = None
    # Number of spikes of a cluster whose peak amplitude is measured to choose the displayed
    # waveforms.
    n_spikes_waveforms_pool = 2000
    # Which of the samples of spikes of every cluster is displayed, see
    # `_sample_spikes_by_peak_amplitude()`. Selecting clusters goes back to the first one.
    _waveform_sample = 0
    # Number of clusters whose spikes sorted by peak amplitude are kept in memory.
    _max_waveform_peak_orders = 64
    batch_size_waveforms = 10
    # Number of waveforms loaded at once when testing a whole cluster against split boxes.
    batch_size_split_waveforms = 1000

    _state_params = (
        'n_spikes_waveforms',
        'n_spikes_waveforms_total',
        'batch_size_waveforms',
    )

    _new_views = ('WaveformView',)

    # Map an amplitude type to a method name.
    _amplitude_functions = (('raw', 'get_spike_raw_amplitudes'),)

    _waveform_functions = (
        ('waveforms', '_get_waveforms'),
        ('mean_waveforms', '_get_mean_waveforms'),
    )

    _cached = (
        # 'get_spike_raw_amplitudes',
        '_get_waveforms_with_n_spikes',
    )

    _memcached = ()

    def get_spike_raw_amplitudes(self, spike_ids, channel_id=None, **kwargs):
        """Return the maximum amplitude of the raw waveforms on the best channel of
        the first selected cluster.

        If `channel_id` is not specified, the returned amplitudes may be null.

        """
        # Spikes not kept get an amplitude of zero.
        out = np.zeros(len(spike_ids))
        # The cluster assignments of the requested spikes.
        spike_clusters = self.supervisor.clustering.spike_clusters[spike_ids]
        # Only keep spikes from clusters on the "best" channel.
        to_keep = np.isin(spike_clusters, self.get_clusters_on_channel(channel_id))
        waveforms = self.model.get_waveforms(spike_ids[to_keep], [channel_id])
        if waveforms is not None:
            waveforms = waveforms[..., 0]
            assert waveforms.ndim == 2  # shape: (n_spikes_kept, n_samples)
            # Filter the waveforms.
            waveforms = self.raw_data_filter.apply(waveforms, axis=1)
            # Amplitudes of the kept spikes.
            amplitudes = waveforms.max(axis=1) - waveforms.min(axis=1)
            out[to_keep] = amplitudes
        assert np.all(out >= 0)
        return out

    def get_mean_spike_raw_amplitudes(self, cluster_id):
        """Return the average of the spike raw amplitudes."""
        spike_ids = self._get_amplitude_spike_ids(cluster_id)
        return np.mean(self.get_spike_raw_amplitudes(spike_ids))

    def _preprocess_waveforms(self, data):
        """Subtract each waveform's median and apply the current raw data filter.

        The Waveform View and the waveform box split both use this function, so that a box
        selects the same spikes in the preview and in the committed split.

        """
        if data is None:
            return None
        data = data - np.median(data, axis=1)[:, np.newaxis, :]
        return self.raw_data_filter.apply(data, axis=1)

    def _get_spike_waveforms(self, spike_ids, channel_ids):
        """Return the waveforms of some spikes, preprocessed like in the Waveform View.

        Spikes in a stored waveform subset are loaded from it, and the others from the raw
        data. Return a float32 array `(n_spikes, n_samples, n_channels)`, in the order of
        `spike_ids`, or None if some waveforms cannot be loaded.

        """
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        stored = getattr(self.model, 'spike_waveforms', None)
        in_stored = (
            np.isin(spike_ids, stored.spike_ids)
            if stored is not None
            else np.zeros(len(spike_ids), dtype=bool)
        )
        out = None
        for mask, from_stored in ((in_stored, True), (~in_stored, False)):
            ids = spike_ids[mask]
            if not len(ids):
                continue
            if stored is None or from_stored:
                raw = self.model.get_waveforms(ids, channel_ids)
            elif getattr(self.model, 'traces', None) is None:
                return None
            else:
                # The model would try the stored subset first and warn before falling back to
                # the raw data, as in `_get_split_waveforms()`.
                raw = extract_waveforms(
                    self.model.traces,
                    self.model.spike_samples[ids],
                    channel_ids,
                    n_samples_waveforms=self.model.n_samples_waveforms,
                )
            # Preprocess each source separately, as the Waveform View does.
            data = self._preprocess_waveforms(raw)
            if data is None:
                return None
            if out is None:
                out = np.empty((len(spike_ids),) + data.shape[1:], dtype=np.float32)
            out[mask] = data
        return out

    def _get_cluster_spike_waveforms(self, cluster_id, spike_ids):
        """Return the waveforms of some spikes on the best channels of a cluster, for the rule
        that takes artifact spikes out of clusters. See `_get_spike_waveforms()`."""
        return self._get_spike_waveforms(spike_ids, self.get_best_channels(cluster_id))

    def _get_hover_spike_waveform(self, spike_id):
        """Return the waveform of a spike on the best channels of its cluster, for the
        Amplitude View popup."""
        cluster_id = self._displayed_cluster_of_spike(spike_id)
        channel_ids = self.get_best_channels(cluster_id)
        data = self._get_spike_waveforms([spike_id], channel_ids)
        if data is None:
            return None
        return Bunch(
            data=data,
            channel_ids=channel_ids,
            channel_labels=self._get_channel_labels(channel_ids),
            channel_positions=self.model.channel_positions[channel_ids],
            cluster_id=cluster_id,
        )

    def _get_split_channels(self, cluster_id, channel_ids=None):
        """Return the channels on which to load the waveforms of a box split.

        These are the cluster's displayed channels, or only those that the boxes are on
        (`channel_ids`) when the current raw data filter filters every channel on its own:
        the waveforms on these channels are then the same, and faster to load and filter.
        With a box on a channel that is no longer displayed, these are the displayed
        channels, and the Waveform View rejects the split.

        """
        displayed = self.get_best_channels(cluster_id)
        if channel_ids is None or not self.raw_data_filter.is_channel_independent():
            return displayed
        displayed_array = np.asarray(displayed)
        box_channels = np.unique(np.asarray(channel_ids, dtype=np.int64))
        if not len(box_channels) or not np.isin(box_channels, displayed_array).all():
            return displayed
        # Keep the displayed order.
        return displayed_array[np.isin(displayed_array, box_channels)]

    def _get_split_waveforms(self, cluster_id, channel_ids=None):
        """Return the waveforms of every spike in a cluster, in batches, for a box split.

        Waveforms use the Waveform View preprocessing, on the cluster's displayed channels, or
        on the channels of the boxes only when given (see `_get_split_channels()`).
        Spikes in a stored waveform subset are loaded from it, as in the Waveform View, and
        the others from the raw data. Return None if spikes outside a stored subset have no
        waveform because the raw data is missing. A batch's `data` is None when the model
        cannot load its waveforms. Every batch has `n_spikes_total`, the number of spikes in
        all batches, for the progress of long loads.

        """
        spike_ids = np.asarray(
            self.supervisor.clustering.spikes_per_cluster.get(cluster_id, ()), dtype=np.int64
        )
        channel_ids = self._get_split_channels(cluster_id, channel_ids)
        stored = getattr(self.model, 'spike_waveforms', None)
        stored_mask = (
            np.isin(spike_ids, stored.spike_ids)
            if stored is not None
            else np.zeros(len(spike_ids), dtype=bool)
        )
        # Spikes outside a stored subset need the raw data. Without a stored subset, the
        # model loads every waveform itself and returns None when it cannot.
        if (
            stored is not None
            and not stored_mask.all()
            and getattr(self.model, 'traces', None) is None
        ):
            return None
        batch_size = self.batch_size_split_waveforms

        def load(ids, from_stored):
            if stored is None or from_stored:
                return self.model.get_waveforms(ids, channel_ids)
            # The model would try the stored subset first and warn before falling back to
            # the raw data, so extract spikes outside the subset from the raw data directly.
            return extract_waveforms(
                self.model.traces,
                self.model.spike_samples[ids],
                channel_ids,
                n_samples_waveforms=self.model.n_samples_waveforms,
            )

        def batches():
            for start in range(0, len(spike_ids), batch_size):
                ids = spike_ids[start : start + batch_size]
                in_stored = stored_mask[start : start + batch_size]
                # Preprocess each source separately, in its own dtype, exactly as the
                # Waveform View does, so that a displayed spike is classified identically.
                for group, from_stored in ((ids[in_stored], True), (ids[~in_stored], False)):
                    if len(group):
                        yield Bunch(
                            spike_ids=group,
                            data=self._preprocess_waveforms(load(group, from_stored)),
                            channel_ids=channel_ids,
                            n_spikes_total=len(spike_ids),
                        )

        logger.debug(
            'Load %d waveforms of cluster %s on %d channels for a box split.',
            len(spike_ids),
            cluster_id,
            len(channel_ids),
        )
        return batches()

    @staticmethod
    def _count_waveform_samples(n_candidates, n_spikes):
        """Return how many samples of `n_spikes` spikes it takes to show every candidate."""
        return max(1, -(-n_candidates // max(1, n_spikes)))

    def _sample_spikes_by_peak_amplitude(
        self, cluster_id, spike_ids, n_spikes, channel_ids, sample=0
    ):
        """Return `n_spikes` of the spikes whose peak amplitudes follow the distribution of the
        peak amplitudes of all of them.

        The peak amplitude is the voltage, on the cluster's best channel, at the sample where
        the spikes are aligned. The spikes are sorted by this value and taken at evenly spaced
        quantiles. They are returned in increasing order.

        `sample` shifts the quantiles, for other spikes with the same distribution. The
        `_count_waveform_samples()` first samples contain every spike, with as few spikes in
        common as possible, and the next ones repeat them.

        """
        n_candidates = len(spike_ids)
        if n_candidates <= n_spikes:
            return spike_ids
        order = self._peak_amplitude_order(cluster_id, spike_ids, channel_ids)
        if order is None:
            return _sample_spikes_evenly(spike_ids, n_spikes)
        # The quantiles are (i + phase) / n_spikes, with a phase in [0, 1) that starts at 1/2 and
        # moves by 1 / n_samples. Integers avoid rounding errors, which would repeat spikes.
        n_samples = self._count_waveform_samples(n_candidates, n_spikes)
        phase = (n_samples + 2 * (sample % n_samples)) % (2 * n_samples)
        steps = 2 * n_samples * np.arange(n_spikes, dtype=np.int64) + phase
        return np.sort(spike_ids[order[steps * n_candidates // (2 * n_samples * n_spikes)]])

    def _peak_amplitude_order(self, cluster_id, spike_ids, channel_ids):
        """Return the indices that sort spikes by peak amplitude, or None without waveforms.

        The last results are kept in memory, so that showing another sample of the same spikes
        only loads the waveforms of that sample.

        """
        # Load the best channel only, unless the filter combines channels.
        load_channels = np.asarray(self._get_split_channels(cluster_id, channel_ids[:1]))
        cache = self.__dict__.setdefault('_waveform_peak_orders', OrderedDict())
        key = (
            np.asarray(spike_ids, dtype=np.int64).tobytes(),
            tuple(load_channels.tolist()),
            int(channel_ids[0]),
            self.raw_data_filter.current,
        )
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        data = self._preprocess_waveforms(self.model.get_waveforms(spike_ids, load_channels))
        if data is None:
            return None
        traces = data[..., list(load_channels).index(channel_ids[0])]
        # Spikes are aligned at the middle of the window, give or take a few samples: take the
        # sample near it where the mean waveform is the largest.
        center = traces.shape[1] // 2
        jitter = int(round(0.0002 * self.model.sample_rate))
        start = max(center - jitter, 0)
        window = traces[:, start : center + jitter + 1]
        peaks = window[:, np.argmax(np.abs(window.mean(axis=0)))]
        return _get_cached(
            cache,
            key,
            lambda: np.argsort(peaks, kind='stable'),
            self._max_waveform_peak_orders,
        )

    def _get_waveforms_with_n_spikes(self, cluster_id, n_spikes_waveforms, current_filter=None):
        # HACK: we pass self.raw_data_filter.current_filter so that it is cached properly.
        return self._load_waveform_sample(cluster_id, n_spikes_waveforms)

    def _load_waveform_sample(self, cluster_id, n_spikes_waveforms, sample=0):
        """Return the waveforms of one of the samples of the spikes of a cluster."""
        pos = self.model.channel_positions
        # Candidate spikes, spread over the recording, from which the displayed ones are chosen.
        n_pool = max(n_spikes_waveforms, self.n_spikes_waveforms_pool)

        # Only keep spikes from the spike waveforms selection.
        if self.model.spike_waveforms is not None:
            subset_spikes = self.model.spike_waveforms.spike_ids
            subset_clusters = self.supervisor.clustering.displayed_spike_clusters(subset_spikes)
            eligible_spikes = subset_spikes[subset_clusters == cluster_id]
            pool = _sample_spikes_evenly(eligible_spikes, n_pool)
        # Or keep spikes from a subset of the chunks for performance reasons (decompression will
        # happen on the fly here).
        else:
            pool = _select_spikes_evenly(self.selector, n_pool, [cluster_id], subset_chunks=True)

        # Get the best channels.
        channel_ids = self.get_best_channels(cluster_id)
        channel_labels = self._get_channel_labels(channel_ids)
        spike_ids = self._sample_spikes_by_peak_amplitude(
            cluster_id, pool, n_spikes_waveforms, channel_ids, sample=sample
        )
        n_samples = self._count_waveform_samples(len(pool), n_spikes_waveforms)

        # Load the waveforms, either from the raw data directly, or from the _phy_spikes* files.
        data = self._preprocess_waveforms(self.model.get_waveforms(spike_ids, channel_ids))
        assert data.ndim == 3  # n_spikes, n_samples, n_channels
        return Bunch(
            data=data,
            # Keep the identity of individual waveform traces.  This is used
            # for transient cross-view highlighting; it is deliberately not
            # propagated to aggregate waveform providers.
            spike_ids=spike_ids,
            channel_ids=channel_ids,
            channel_labels=channel_labels,
            channel_positions=pos[channel_ids],
            spike_sample=(sample % n_samples, n_samples),
        )

    def _get_waveforms(self, cluster_id):
        """Return a selection of waveforms for a cluster."""
        n_spikes_waveforms = self._get_waveform_spike_count(cluster_id)
        if self._waveform_sample:
            # Only the first sample, shown when clusters are selected, is cached on disk.
            return self._load_waveform_sample(
                cluster_id, n_spikes_waveforms, sample=self._waveform_sample
            )
        return self._get_waveforms_with_n_spikes(
            cluster_id,
            n_spikes_waveforms,
            current_filter=self.raw_data_filter.current,
        )

    def _get_waveform_spike_count(self, cluster_id, cluster_ids=None):
        """Return this cluster's fair share of the Waveform View budget."""
        if cluster_ids is None:
            cluster_ids = self._displayed_clusters(self.selection.cluster_ids)
            cluster_ids = cluster_ids[: WaveformView.max_n_clusters]
        cluster_ids = list(cluster_ids)
        if cluster_id not in cluster_ids:
            cluster_ids = [cluster_id]
        spikes_per_cluster = self.supervisor.clustering.spikes_per_cluster
        available = [len(spikes_per_cluster.get(cluster_id_, ())) for cluster_id_ in cluster_ids]
        counts = _allocate_spike_counts(
            available,
            per_cluster=self.n_spikes_waveforms,
            total=self.n_spikes_waveforms_total,
        )
        return int(counts[cluster_ids.index(cluster_id)])

    def _get_mean_waveforms(self, cluster_id, current_filter=None):
        """Get the mean waveform of a cluster on its best channels, and its error bands
        (`error_bands`, see `waveform_error_bands()`) across the waveforms the Waveform View
        samples."""
        b = self._get_waveforms(cluster_id)
        if b.data is not None:
            b.error_bands = waveform_error_bands(b.data)
            b.data = b.data.mean(axis=0)[np.newaxis, ...]
        # The mean is one trace synthesized from many spikes, so it has no
        # one-to-one spike identity.
        b.pop('spike_ids', None)
        b['alpha'] = 1.0
        return b

    def _get_channel_spike_amplitudes(self, cluster_id):
        """Return the best channels of a cluster and the mean amplitude of its spikes on each,
        for the Probe View, or None if there are no waveforms.

        The amplitude of a spike on a channel is the maximum absolute value of its waveform. The
        spikes are those that the Waveform View samples, with the same preprocessing.

        """
        if 'waveforms' not in self._get_waveforms_dict():
            return None
        b = self._get_waveforms(cluster_id)
        if b.data is None or not b.data.size:
            return None
        return b.channel_ids, np.abs(b.data).max(axis=1).mean(axis=0)

    def _set_view_creator(self):
        super()._set_view_creator()
        self.view_creator['WaveformView'] = self.create_waveform_view

    def _get_waveforms_dict(self):
        waveform_functions = _concatenate_parents_attributes(self.__class__, '_waveform_functions')
        return {name: getattr(self, method) for name, method in waveform_functions}

    def create_waveform_view(self):
        waveforms_dict = self._get_waveforms_dict()
        if not waveforms_dict:
            return

        def split_is_eligible():
            return (
                len(self.supervisor.selected) == 1
                and not self.supervisor.selection.state.is_merge_mode
            )

        def set_waveform_sample(sample):
            self._waveform_sample = sample

        view = WaveformView(
            waveforms_dict,
            sample_rate=self.model.sample_rate,
            set_spike_sample=set_waveform_sample,
            split_waveforms=self._get_split_waveforms,
            split_is_eligible=split_is_eligible,
            spike_waveforms=self._get_spike_waveforms,
            # The raw data filter changes the waveforms that the split boxes test.
            split_cache_key=lambda: self.raw_data_filter.current,
            channel_shanks=getattr(self.model, 'channel_shanks', None),
            channel_probes=getattr(self.model, 'channel_probes', None),
            best_channel=self.get_best_channel,
        )
        view.ex_status = self.raw_data_filter.current
        preview_amplitude_cache = {}

        def clear_amplitude_split_preview():
            preview_amplitude_cache.clear()
            view.set_highlighted_spike_ids()

        def update_amplitude_split_preview(sender, cluster_id, amplitudes_type, threshold):
            """Classify only the waveform traces currently on screen."""
            if getattr(sender, '_controller', None) is not self:
                return
            if (
                threshold is None
                or view._closed
                or view.waveforms_type != 'waveforms'
                or list(view.cluster_ids) != [cluster_id]
                or not view._displayed_bunchs
            ):
                clear_amplitude_split_preview()
                return
            bunch = view._displayed_bunchs[0]
            spike_ids = bunch.get('spike_ids', None)
            if spike_ids is None:
                clear_amplitude_split_preview()
                return
            spike_ids = np.asarray(spike_ids, dtype=np.int64)
            key = (
                cluster_id,
                amplitudes_type,
                tuple(self.get_best_channels(cluster_id)),
                self.selection.get('channel_id', None),
                self.selection.get('feature_pc', None),
                self.raw_data_filter.current,
                tuple(spike_ids),
            )
            amplitudes = preview_amplitude_cache.get(key)
            if amplitudes is None:
                amplitudes = self._resolve_spike_amplitudes(spike_ids, amplitudes_type, cluster_id)
                if amplitudes is None:
                    clear_amplitude_split_preview()
                    return
                preview_amplitude_cache.clear()
                preview_amplitude_cache[key] = amplitudes
            highlighted = spike_ids[np.isfinite(amplitudes) & (amplitudes < threshold)]
            view.set_highlighted_spike_ids(highlighted, color=sender.split_preview_color)

        @connect(event='amplitude_split_preview_changed')
        def on_amplitude_split_preview_changed(sender, cluster_id, amplitudes_type, threshold):
            update_amplitude_split_preview(sender, cluster_id, amplitudes_type, threshold)

        @connect(event='waveform_sample_changed')
        def on_waveform_sample_changed(sender):
            """Show the new sample of spikes in every Waveform View of this GUI, with the split
            threshold of the Amplitude View, if any."""
            gui = getattr(view, 'gui', None)
            if gui is None or getattr(sender, 'gui', None) is not gui:
                return
            if sender is not view:
                view.replot_spike_sample()
            for amplitude_view in gui.list_views(AmplitudeView):
                if amplitude_view.split_threshold is not None and amplitude_view.cluster_ids:
                    update_amplitude_split_preview(
                        amplitude_view,
                        amplitude_view.cluster_ids[0],
                        amplitude_view.amplitudes_type,
                        amplitude_view.split_threshold,
                    )

        @connect(event='spike_hovered')
        def on_spike_hovered(sender, spike_id=None):
            """Highlight the waveform of the spike under the mouse cursor in another view of
            this GUI, such as the Feature View."""
            gui = getattr(view, 'gui', None)
            if sender is view or gui is None or getattr(sender, 'gui', None) is not gui:
                return
            cluster_id = None
            if spike_id is not None:
                # The live clustering, not the one on disk, gives the spike's cluster.
                cluster_id = self._displayed_cluster_of_spike(spike_id)
            view.set_hovered_spike(spike_id, cluster_id=cluster_id)

        @connect(sender=self.supervisor)
        def on_select(sender, cluster_ids, **kwargs):
            # A new waveform selection has different displayed identities and
            # must not reuse the previous preview cache.
            clear_amplitude_split_preview()
            # This runs before the Waveform Views load the waveforms of the new selection.
            self._waveform_sample = 0
            # Split boxes belong to one cluster's waveforms. Clear them here too, as a
            # hidden Waveform View defers its own selection update.
            if list(cluster_ids) != [view._split_cluster_id] or not split_is_eligible():
                view.clear_waveform_split_boxes()

        @connect(sender=self.supervisor)
        def on_cluster(sender, up):
            # Any clustering change, including undo and redo, invalidates the boxes.
            view.clear_waveform_split_boxes()

        @connect
        def on_selected_channel_changed(sender):
            clear_amplitude_split_preview()

        @connect
        def on_selected_feature_changed(sender):
            clear_amplitude_split_preview()

        @connect(sender=view)
        def on_select_channel(sender, channel_id=None, key=None, button=None):
            # Update the Selection object with the channel id clicked in the waveform view.
            self.selection.channel_id = channel_id
            emit('selected_channel_changed', view)

        # Add extra actions.
        @connect(sender=view)
        def on_view_attached(view_, gui):
            # NOTE: this callback function is called in WaveformView.attach().

            @view.actions.add(
                alias='wn',
                prompt=True,
                prompt_default=lambda: str(self.n_spikes_waveforms),
                icon='f292',
                tooltip='Set the number of waveforms per cluster…',
                button_order=1,
            )
            def change_n_spikes_waveforms(n_spikes_waveforms):
                """Change the number of spikes displayed in the waveform view."""
                self.n_spikes_waveforms = n_spikes_waveforms
                view.plot()

            def edit_view_settings():
                """Edit waveform sampling and performance settings."""
                values = view_settings_dialog(
                    'Waveform view settings',
                    _spike_budget_fields(
                        self.n_spikes_waveforms,
                        self.n_spikes_waveforms_total,
                        view.max_n_clusters,
                    ),
                    parent=gui,
                )
                if values is None:
                    return
                self.n_spikes_waveforms, self.n_spikes_waveforms_total = _spike_budget_values(
                    values
                )
                view.plot()

            view.actions.add(
                edit_view_settings,
                name='View settings',
                show_shortcut=False,
                icon='f013',
                tooltip='View settings…',
                button_order=1,
            )
            view.actions.separator()

        @connect(sender=view)
        def on_close_view(view_, gui):
            unconnect(on_select_channel)
            unconnect(on_view_attached)
            unconnect(on_amplitude_split_preview_changed)
            self._waveform_sample = 0
            unconnect(on_waveform_sample_changed)
            unconnect(on_spike_hovered)
            unconnect(on_select)
            unconnect(on_cluster)
            unconnect(on_selected_channel_changed)
            unconnect(on_selected_feature_changed)

        return view


class FeatureMixin:
    n_spikes_features = 2500
    n_spikes_features_background = 2500

    _state_params = (
        'n_spikes_features',
        'n_spikes_features_background',
    )

    _new_views = ('FeatureView',)

    _amplitude_functions = (('feature', 'get_spike_feature_amplitudes'),)

    _cached = (
        '_get_features_cached',
        'get_spike_feature_amplitudes',
    )

    # d′ similarity: the number of spikes sampled in every cluster, and the largest number of
    # channels on which two clusters are compared. The defaults are those of the Separability
    # View.
    d_prime_n_spikes = 1000
    d_prime_n_channels = 4

    # Numbers of d′ of pairs of clusters, and of samples of the features of a cluster (about
    # 300 kB each), kept in memory.
    _d_prime_cache_size = 20_000
    _d_prime_features_cache_size = 200

    def __init__(self, *args, **kwargs):
        self._d_primes = OrderedDict()
        self._d_prime_features = OrderedDict()
        super().__init__(*args, **kwargs)

    def close(self, close_model=True):
        """Release files owned by the controller, and the d′ caches."""
        self._d_primes.clear()
        self._d_prime_features.clear()
        super().close(close_model=close_model)

    def get_spike_feature_amplitudes(
        self, spike_ids, channel_id=None, channel_ids=None, pc=None, **kwargs
    ):
        """Return the features for the specified channel and PC, NaN for the spikes without
        features on this channel."""
        if self.model.features is None:
            return
        if not len(spike_ids):
            return np.zeros(0)
        channel_id = channel_id if channel_id is not None else channel_ids[0]
        bunch = self._get_spike_features(spike_ids, [channel_id])
        features = bunch.get('data', None)
        if features is None:  # pragma: no cover
            return
        assert features.shape[0] == len(spike_ids)
        logger.log(5, 'Show channel %s and PC %s in amplitude view.', channel_id, pc)
        return np.where(bunch.missing[:, 0], np.nan, features[:, 0, pc or 0])

    def _get_amplitude_functions(self):
        amplitude_functions = super()._get_amplitude_functions()
        if self.model.features is None:
            amplitude_functions.pop('feature', None)
        return amplitude_functions

    def create_amplitude_view(self):
        view = super().create_amplitude_view()
        if self.model.features is None:
            return view

        @connect
        def on_selected_feature_changed(sender):
            # Replot the amplitude view with the selected feature.
            view.clear_amplitude_split_threshold()
            view.amplitudes_type = 'feature'
            view.plot()

        @connect(sender=self.supervisor)
        def on_select(sender, cluster_ids, update_views=True):
            # Update the feature amplitude view when the cluster selection changes,
            # because the best channels change as well.
            # This handler runs before the view's own, on the clusters that the view still
            # shows: a merge, or the end of a merge preview, may have removed them.
            spikes_per_cluster = self.supervisor.clustering.spikes_per_cluster
            if (
                update_views
                and view.amplitudes_type == 'feature'
                and all(c in spikes_per_cluster for c in view.cluster_ids or ())
            ):
                view.plot()

        @connect(sender=view)
        def on_close_view(view_, gui):
            unconnect(on_selected_feature_changed)
            unconnect(on_select)

        return view

    def _get_feature_view_spike_ids(self, cluster_id=None, load_all=False):
        """Return some or all spikes belonging to a given cluster."""
        if cluster_id is None:
            spike_ids = self.get_background_spike_ids(self.n_spikes_features_background)
        # Compute features on the fly from spike waveforms.
        elif self.model.features is None and self.model.spike_waveforms is not None:
            spike_ids = self.get_spike_ids(cluster_id)
            assert len(spike_ids)
            spike_ids = np.intersect1d(spike_ids, self.model.spike_waveforms.spike_ids)
            if len(spike_ids) == 0:
                logger.debug('empty spikes for cluster %s', str(cluster_id))
            return spike_ids
        # Retrieve features from the self.model.features array. Without features, the Template
        # Feature View asks for spikes too.
        else:
            # Load all spikes from the cluster if load_all is True.
            n = self.n_spikes_features if not load_all else None
            spike_ids = self.get_spike_ids(cluster_id, n=n)
        # Remove spike_ids that do not belong to model.features_rows
        if getattr(self.model, 'features_rows', None) is not None:  # pragma: no cover
            spike_ids = np.intersect1d(spike_ids, self.model.features_rows)
        return spike_ids

    def _get_feature_view_spike_times(self, cluster_id=None, load_all=False):
        """Return the times of some or all spikes belonging to a given cluster."""
        spike_ids = self._get_feature_view_spike_ids(cluster_id, load_all=load_all)
        if len(spike_ids) == 0:
            return
        spike_times = self._get_spike_times_reordered(spike_ids)
        return Bunch(data=spike_times, spike_ids=spike_ids, lim=(0.0, self.model.duration))

    def _get_corrected_feature_channels(self):
        """Return the actual channels of the features when those in the dataset are wrong, or
        None. See `phy.apps._kilosort_features`."""
        if not hasattr(self, '_corrected_feature_channels'):
            corrected = None
            dir_path = getattr(self.model, 'dir_path', None)
            sparse_features = getattr(self.model, 'sparse_features', None)
            if dir_path is not None and sparse_features is not None:
                try:
                    corrected = kilosort_feature_channels(
                        dir_path, self.model.spike_templates, sparse_features
                    )
                except Exception as e:
                    # The file of Kilosort options is a pickle: reading it can fail in many ways.
                    logger.warning('Could not check the channels of the PC features: %s', e)
            self._corrected_feature_channels = corrected
        return self._corrected_feature_channels

    def _load_features(self, spike_ids, channel_ids):
        """Return the features of some spikes on some channels, an array `(n_spikes, n_channels,
        n_pcs)`, with zeros or NaN where a spike has no features."""
        corrected = self._get_corrected_feature_channels()
        if corrected is None:
            return self.model.get_features(spike_ids, channel_ids)
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        data = np.asarray(self.model.sparse_features.data[spike_ids], dtype=np.float64)
        return from_sparse(data, corrected.cols[corrected.spike_rows[spike_ids]], channel_ids)

    def _get_spike_features(self, spike_ids, channel_ids):
        """Return the features of some spikes on some channels.

        A sorter stores the features of a spike on a few channels only. In the returned Bunch,
        `missing` is an `(n_spikes, n_channels)` boolean array telling where a spike has no
        features: `data` is zero there, which is not a measured value.

        """
        if len(spike_ids) == 0:  # pragma: no cover
            return Bunch()
        channel_ids = np.asarray(channel_ids, dtype=np.int64)
        data = self._load_features(spike_ids, channel_ids)
        assert data.shape[:2] == (len(spike_ids), len(channel_ids))
        # Replace NaN values by zeros.
        data[np.isnan(data)] = 0
        # The features of a spike are never exactly zero on all the components of a channel.
        missing = ~np.any(data, axis=2)
        assert data.shape[:2] == (len(spike_ids), len(channel_ids))
        assert np.isnan(data).sum() == 0
        channel_labels = self._get_channel_labels(channel_ids)
        return Bunch(
            data=data,
            spike_ids=spike_ids,
            channel_ids=channel_ids,
            channel_labels=channel_labels,
            missing=missing,
        )

    def _get_features(self, cluster_id=None, channel_ids=None, load_all=False):
        """Return the features of a given cluster on specified channels.

        By default, these are the best channels of the cluster, those on which most of its
        spikes have features first.

        """
        # The cached result depends on the number of spikes to sample.
        if cluster_id is None:
            n_spikes = self.n_spikes_features_background
        else:
            n_spikes = self.n_spikes_features if not load_all else None
        return self._get_features_cached(cluster_id, channel_ids, load_all, n_spikes)

    def _get_features_cached(self, cluster_id, channel_ids, load_all, n_spikes):
        """Return the features of a given cluster. `n_spikes` is the current limit on the number
        of spikes: it is only an argument to be part of the cache key."""
        spike_ids = self._get_feature_view_spike_ids(cluster_id, load_all=load_all)
        if len(spike_ids) == 0:  # pragma: no cover
            return Bunch()
        # Use the best channels only if a cluster is specified and
        # channels are not specified.
        if cluster_id is None or channel_ids is not None:
            return self._get_spike_features(spike_ids, channel_ids)
        bunch = self._get_spike_features(spike_ids, self.get_best_channels(cluster_id))
        order = np.argsort(bunch.missing.mean(axis=0) > 0.5, kind='stable')
        bunch.data = bunch.data[:, order]
        bunch.missing = bunch.missing[:, order]
        bunch.channel_ids = bunch.channel_ids[order]
        bunch.channel_labels = [bunch.channel_labels[i] for i in order]
        return bunch

    def _get_best_feature_channel(self, cluster_id):
        """Return the first channel of a cluster in the Feature View."""
        channel_ids = self._get_features(cluster_id).get('channel_ids', None)
        if channel_ids is None or not len(channel_ids):  # pragma: no cover
            return self.get_best_channels(cluster_id)[0]
        return int(channel_ids[0])

    def _get_lasso_spike_features(self, spike_ids, channel_ids):
        """Return the features of any spikes on some channels, as a split with the Feature View
        lasso takes them, with NaN where a spike has no features. This places the spikes shown
        in other views in the lasso preview.

        Return None when the features are computed from the waveforms of a subset of the spikes:
        their principal components depend on the spikes computed together.

        """
        if self.model.features is None:
            return None
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        channel_ids = np.asarray(channel_ids, dtype=np.int64)
        data = np.array(self._load_features(spike_ids, channel_ids), dtype=np.float64)
        # Missing features are not drawn in the Feature View, see `_get_spike_features()`.
        data[np.isnan(data)] = 0
        data[~np.any(data, axis=2)] = np.nan
        rows = getattr(self.model, 'features_rows', None)
        if rows is not None:  # pragma: no cover
            data[~np.isin(spike_ids, rows)] = np.nan
        return data

    def _get_cluster_spike_features(self, cluster_id, spike_ids):
        """Return the features of some spikes on the best channels of a cluster, with NaN
        where a spike has no features, or None, for the rule that takes artifact spikes out of
        clusters. See `_get_lasso_spike_features()`."""
        return self._get_lasso_spike_features(spike_ids, self.get_best_channels(cluster_id))

    def create_feature_view(self):
        if self.model.features is None and getattr(self.model, 'spike_waveforms', None) is None:
            # NOTE: we can still construct the feature view when there are spike waveforms.
            return
        view = FeatureView(
            features=self._get_features,
            attributes={'time': self._get_feature_view_spike_times},
            # Place the spikes shown in other views in the lasso preview.
            spike_features=self._get_lasso_spike_features,
            spike_attributes={'time': self._get_spike_times_reordered},
        )

        @connect
        def on_toggle_spike_reorder(sender, do_reorder):
            """Called when spike reordering is toggled."""
            self.selection.do_reorder = do_reorder
            view.plot()

        @connect(sender=view)
        def on_select_feature(sender, dim=None, channel_id=None, pc=None):
            # Update the Selection object with the channel id and PC clicked in the feature view.
            self.selection.channel_id = channel_id
            self.selection.feature_pc = pc
            emit('selected_feature_changed', view)

        connect(view.on_select_channel)
        connect(view.on_request_split)

        @connect(event='spike_hovered')
        def on_spike_hovered(sender, spike_id=None):
            """Highlight in every subplot the spike under the mouse cursor in another view of
            this GUI, such as a waveform in the Waveform View."""
            gui = getattr(view, 'gui', None)
            if sender is view or gui is None or getattr(sender, 'gui', None) is not gui:
                return
            view.set_hovered_spike(spike_id)

        @connect(sender=view)
        def on_close_view(view_, gui):
            unconnect(on_spike_hovered)
            unconnect(on_toggle_spike_reorder)
            unconnect(on_select_feature)
            unconnect(view.on_select_channel)
            unconnect(view.on_request_split)

        return view

    # Separability view
    # -------------------------------------------------------------------------

    def _get_separability_features(self, cluster_ids, n_spikes):
        """Return the features of an evenly spaced sample of at most `n_spikes` spikes of every
        cluster, on the best channels of all of them, with NaN where a spike has no features.
        See `SeparabilityView`."""
        channel_ids = []
        for cluster_id in cluster_ids:
            channel_ids.extend(
                int(c) for c in self.get_best_channels(cluster_id) if int(c) not in channel_ids
            )
        if not channel_ids:
            return None
        index = {c: i for i, c in enumerate(channel_ids)}
        channel_ids = np.array(channel_ids, dtype=np.int64)
        spikes_per_cluster = self.supervisor.clustering.spikes_per_cluster
        clusters = []
        for cluster_id in cluster_ids:
            all_spike_ids = spikes_per_cluster.get(cluster_id, np.array([], dtype=np.int64))
            spike_ids = _sample_spikes_evenly(all_spike_ids, n_spikes)
            data = None
            if len(spike_ids):
                data = self._get_lasso_spike_features(spike_ids, channel_ids)
            if data is None:
                spike_ids = spike_ids[:0]
                data = np.zeros((0, len(channel_ids), 1))
            clusters.append(
                Bunch(
                    cluster_id=cluster_id,
                    spike_ids=spike_ids,
                    data=data,
                    n_spikes=len(all_spike_ids),
                    best_channels=[index[int(c)] for c in self.get_best_channels(cluster_id)],
                )
            )
        return Bunch(
            channel_ids=channel_ids,
            channel_labels=self._get_channel_labels(channel_ids),
            clusters=clusters,
        )

    def _get_separability_other_features(self, cluster_id, channel_ids, n_spikes):
        """Return the features on some channels of a sample of at most about `n_spikes` spikes
        of the clusters near a cluster: those that have one of these channels among their best
        channels. Every such cluster gives the same fraction of its spikes, evenly spaced.
        See `SeparabilityView`."""
        channel_ids = np.asarray(channel_ids, dtype=np.int64)
        wanted = set(channel_ids.tolist())
        clustering = self.supervisor.clustering
        spikes_per_cluster = clustering.spikes_per_cluster
        neighbors = [
            (other, spikes_per_cluster[other])
            for other in self._other_clusters(cluster_id, clustering.cluster_ids)
            if other != cluster_id
            and len(spikes_per_cluster.get(other, ()))
            and wanted.intersection(int(c) for c in self.get_best_channels(other))
        ]
        n_total = sum(len(spike_ids) for _, spike_ids in neighbors)
        if not n_total:
            return None
        fraction = min(1.0, n_spikes / n_total)
        sample = [
            _sample_spikes_evenly(spike_ids, int(round(fraction * len(spike_ids))))
            for _, spike_ids in neighbors
        ]
        # Read the features in the order of the file.
        spike_ids = np.sort(np.concatenate(sample))
        if not len(spike_ids):  # pragma: no cover
            return None
        data = self._get_lasso_spike_features(spike_ids, channel_ids)
        if data is None:  # pragma: no cover
            return None
        return Bunch(data=data, spike_ids=spike_ids, n_spikes=n_total, n_clusters=len(neighbors))

    def create_separability_view(self):
        """Create the view telling whether the selected clusters are separable in feature
        space, and how well isolated a cluster is."""
        # The features computed from the waveforms of a subset of spikes are not comparable
        # between clusters.
        if self.model.features is None:
            return
        names = [name for name in self._get_amplitude_functions() if name != 'raw']

        def spike_amplitudes(spike_ids, amplitudes_type, cluster_id):
            """The amplitudes of any spikes as the Amplitude View shows them with this cluster
            selected, to preview its threshold."""
            if amplitudes_type not in names:
                return None
            return self._resolve_spike_amplitudes(spike_ids, amplitudes_type, cluster_id)

        view = SeparabilityView(
            features=self._get_separability_features,
            other_features=self._get_separability_other_features,
            spike_amplitudes=spike_amplitudes,
        )

        def highlight_rows(cluster_ids):
            for table in (self.supervisor.cluster_view, self.supervisor.similarity_view):
                table.set_highlighted_ids(cluster_ids)

        @connect(sender=view)
        def on_highlight_clusters(sender, cluster_ids=()):
            highlight_rows(cluster_ids)

        @connect(sender=view)
        def on_close_view(view_, gui):
            highlight_rows(())
            unconnect(on_highlight_clusters)
            unconnect(on_close_view)

        return view

    # d′ similarity
    # -------------------------------------------------------------------------

    def _set_similarity_functions(self):
        """Add the d′ similarity. The default similarity remains the same."""
        super()._set_similarity_functions()
        # The features computed from the waveforms of a subset of spikes are not comparable
        # between clusters.
        if self.model.features is None:
            return
        self.similarity_functions['d_prime'] = self.d_prime_similarity
        self.similarity_columns['d_prime'] = ('d_prime',)

    def _load_d_prime_features(self, cluster_id):
        """Return the features of an evenly spaced sample of the spikes of a cluster, as a Bunch
        with `data`, `(n_spikes, n_channels, n_pcs)` with NaN where a spike has no features, on
        `channel_ids`, the channels where at least half of these spikes have features. None
        without such a channel."""
        spike_ids = self.supervisor.clustering.spikes_per_cluster.get(cluster_id, ())
        spike_ids = _sample_spikes_evenly(spike_ids, self.d_prime_n_spikes)
        if not len(spike_ids):
            return None
        # A few spikes tell which channels to load: a probe can have hundreds of them.
        channel_ids = np.arange(self.model.n_channels)
        data = self._get_lasso_spike_features(_sample_spikes_evenly(spike_ids, 50), channel_ids)
        channel_ids = channel_ids[np.isfinite(data).all(axis=2).any(axis=0)]
        if not len(channel_ids):
            return None
        data = self._get_lasso_spike_features(spike_ids, channel_ids)
        keep = np.isfinite(data).all(axis=2).mean(axis=0) >= 0.5
        if not keep.any():
            return None
        return Bunch(data=data[:, keep].astype(np.float32), channel_ids=channel_ids[keep])

    def _get_d_prime_cache_key(self, cluster_id):
        """Return a key that always designates the spikes of a cluster, or None when nothing must
        be kept for it: for the merged cluster of a merge preview, whose id may go to other
        spikes, and the clusters that the preview hides. See `_uncached_in_merge_preview()`."""
        clustering = self.supervisor.clustering
        key = clustering.cluster_key(cluster_id)
        if isinstance(key, tuple):
            # A unit that the seeds of the Feature View propose.
            return key
        preview = clustering.merge_preview
        hidden = preview.cluster_ids if preview is not None else ()
        if cluster_id >= clustering.new_cluster_id() or cluster_id in hidden:
            return None
        return key

    def _get_d_prime_features(self, cluster_id):
        def load():
            return self._load_d_prime_features(cluster_id)

        key = self._get_d_prime_cache_key(cluster_id)
        if key is None:
            return load()
        key = (key, self.d_prime_n_spikes)
        return _get_cached(self._d_prime_features, key, load, self._d_prime_features_cache_size)

    def get_d_prime(self, cluster_id, other):
        """Return d′ between two clusters in the space of the features that the sorter saved, or
        None.

        This is the distance between the means of the two clusters on their Fisher linear
        discriminant, in standard deviations, measured on spikes that were not used to find the
        discriminant: see `phy.cluster._separability.fisher_separability()`. At most
        `d_prime_n_spikes` spikes of each cluster are compared, on at most `d_prime_n_channels`
        channels where most of these spikes have features. The best channels of both clusters come
        first, in turn, so that the order of the two clusters does not matter.

        Parameters
        ----------
        cluster_id : int
        other : int

        Returns
        -------
        d_prime : float or None
            None if the clusters share no channel with features or have too few spikes.

        """
        pair = (min(cluster_id, other), max(cluster_id, other))

        def compute():
            a, b = (self._get_d_prime_features(c) for c in pair)
            if a is None or b is None:
                return None
            shared = set(np.intersect1d(a.channel_ids, b.channel_ids).tolist())
            order = pair_channel_order({c: self.get_best_channels(c) for c in pair})
            channel_ids = [c for c in order if c in shared]
            return pair_d_prime(
                *(x.data[:, np.searchsorted(x.channel_ids, channel_ids)] for x in (a, b)),
                max_channels=self.d_prime_n_channels,
            )

        keys = [self._get_d_prime_cache_key(c) for c in pair]
        if None in keys:
            return compute()
        # The settings are in the key, in case a plugin or the IPython view changes them.
        key = (*keys, self.d_prime_n_spikes, self.d_prime_n_channels)
        return _get_cached(self._d_primes, key, compute, self._d_prime_cache_size)

    def d_prime_similarity(self, cluster_id):
        """Return the clusters that are the least separable from a given cluster in the space of
        the features that the sorter saved.

        The candidates are the clusters whose best channels include the cluster's best channel, or
        whose best channel is among the cluster's. The similarity is 1 for a d′ of 0 and decreases
        to 0 when d′ increases: the overlap of two Gaussian distributions that far apart, see
        `phy.cluster._separability.d_prime_overlap()`.

        Parameters
        ----------
        cluster_id : int

        Returns
        -------
        similarities : list
            List of tuples `(other_cluster_id, similarity_value, info)` sorted by increasing d′,
            at most 100. `info` holds `d_prime`, rounded to 2 decimals: see `get_d_prime()`.
            Clusters without a d′ are left out.

        """
        nearby = [int(c) for c in self.get_best_channels(cluster_id)]
        clustering = self.supervisor.clustering
        out = []
        for other in self._other_clusters(cluster_id, clustering.cluster_ids):
            if other == cluster_id:
                continue
            channels = [int(c) for c in self.get_best_channels(other)]
            if not nearby or not channels:
                continue
            if nearby[0] not in channels and channels[0] not in nearby:
                continue
            d = self.get_d_prime(cluster_id, other)
            if d is not None:
                out.append((other, d))
        out.sort(key=itemgetter(1))
        return [(other, d_prime_overlap(d), {'d_prime': round(d, 2)}) for other, d in out[:100]]

    def _get_pair_similarity_function(self, function):
        """Compare any pair of clusters with the d′ similarity."""
        if function != self.d_prime_similarity:
            return super()._get_pair_similarity_function(function)

        def pair_similarity(cluster_id, other):
            d = self.get_d_prime(cluster_id, other)
            return None if d is None else d_prime_overlap(d)

        return pair_similarity

    def _get_pair_text_function(self, function):
        """Show d′ in the similarity matrix, rather than the similarity computed from it."""
        if function == self.d_prime_similarity:
            return self.get_d_prime
        return super()._get_pair_text_function(function)

    def _set_view_creator(self):
        super()._set_view_creator()
        self.view_creator['FeatureView'] = self.create_feature_view
        self.view_creator['SeparabilityView'] = self.create_separability_view


class TemplateMixin:
    """Support templates.

    The model needs to implement specific properties and methods.

    amplitudes : array-like
        The template amplitude of every spike (only with TemplateMixin).
    n_templates : int
        Initial number of templates.
    spike_templates : array-like
        The template initial id of every spike.
    get_template(template_id) : int => Bunch(template, channel_ids)
        Return the template data as a `(n_samples, n_channels)` array, the corresponding
        channel ids of the template.

    """

    _new_views = ('TemplateView',)

    _amplitude_functions = (('template', 'get_spike_template_amplitudes'),)

    _waveform_functions = (('templates', '_get_template_waveforms'),)

    _cached = (
        'get_amplitudes',
        'get_spike_template_amplitudes',
        'get_spike_template_features',
    )

    _memcached = (
        '_get_template_waveforms',
        'get_mean_spike_template_amplitudes',
        'get_template_counts',
        'get_template_for_cluster',
        'get_template_amplitude',
        '_get_cluster_template_amplitude',
        '_get_similarity_waveform',
        '_get_kilosort_refractoriness',
    )

    # Kilosort's `acg_threshold` setting, used to label clusters created by splits and merges
    # `good` or `mua` in the `KSLabel` column. phy tries this value first, then the other
    # common values, and uses the one that reproduces the sorter's own labels (this one when
    # several do equally well).
    kilosort_acg_threshold = 0.2

    # Common values of Kilosort's `acg_threshold`: Kilosort 4's default, and the value in the
    # Kilosort 4 paper.
    _kilosort_acg_thresholds = (0.2, 0.1)

    # Kilosort's `ccg_threshold` setting: Kilosort merges two clusters whose cross-correlogram
    # has a refractoriness ratio below it. The merge evidence similarity calls two clusters
    # different neurons when their ratio is clearly above it.
    kilosort_ccg_threshold = 0.25

    # Largest time shift between two waveforms in the primary channel and merge evidence
    # similarities, in ms.
    similarity_max_lag_ms = 0.2

    # Merge evidence similarity: the number of candidates, the most similar in shape, whose
    # spike trains are compared with the cluster's, and the largest expected number of pairs of
    # spikes that one correlogram counts. Larger clusters are compared on random subsets of
    # their spikes. Both bound the work done at each selection. 100,000 pairs put about 100
    # pairs per bin in the shoulders of a cross-correlogram, where 20 suffice for a verdict.
    merge_evidence_n_candidates = 10
    merge_evidence_max_pairs = 100_000

    # Merge evidence similarity: the factor of a positive shape similarity when the
    # cross-correlogram shows that the two clusters are different neurons.
    merge_evidence_demotion = 0.5

    # Numbers of spike train comparisons of pairs of clusters (a few numbers each), and of
    # autocorrelograms of clusters (8 kB each), kept in memory.
    _merge_evidence_cache_size = 10_000
    _merge_evidence_autocorrelogram_cache_size = 1_000

    # Number of the sorter's own clusters on which phy checks that it reproduces the sorter's
    # metric values before computing them for new clusters.
    _n_sorter_metric_checks = 20

    def __init__(self, *args, **kwargs):
        # Spike train comparisons of pairs of clusters, and autocorrelograms and spike times of
        # clusters, for the merge evidence similarity.
        self._merge_evidence_pairs = OrderedDict()
        self._merge_evidence_autocorrelograms = OrderedDict()
        self._merge_evidence_spike_times = OrderedDict()
        super().__init__(*args, **kwargs)

    def close(self, close_model=True):
        """Release files owned by the controller, and the merge evidence caches."""
        self._merge_evidence_pairs.clear()
        self._merge_evidence_autocorrelograms.clear()
        self._merge_evidence_spike_times.clear()
        super().close(close_model=close_model)

    def _get_amplitude_functions(self):
        out = super()._get_amplitude_functions()
        if getattr(self.model, 'template_features', None) is not None:
            out['template_feature'] = self.get_spike_template_features
        return out

    def get_amplitudes(self, cluster_id, load_all=False):
        """Return the spike amplitudes found in `amplitudes.npy`, for a given cluster."""
        spike_ids = self._get_amplitude_spike_ids(cluster_id, load_all=load_all)
        return self.model.amplitudes[spike_ids]

    def get_template_counts(self, cluster_id):
        """Return a histogram of the number of spikes in each template for a given cluster."""
        spike_ids = self.supervisor.clustering.cluster_spikes(cluster_id)
        st = self.model.spike_templates[spike_ids]
        return np.bincount(st, minlength=self.model.n_templates)

    def get_template_for_cluster(self, cluster_id):
        """Return the largest template associated to a cluster."""
        spike_ids = self.supervisor.clustering.cluster_spikes(cluster_id)
        st = self.model.spike_templates[spike_ids]
        template_ids, counts = np.unique(st, return_counts=True)
        ind = np.argmax(counts)
        return template_ids[ind]

    def get_template_amplitude(self, template_id):
        """Return the maximum amplitude of a template's waveforms across all channels."""
        waveforms = self.model.get_template(template_id).template
        assert waveforms.ndim == 2  # shape: (n_samples, n_channels)
        return (waveforms.max(axis=0) - waveforms.min(axis=0)).max()

    def _get_template_totals(self):
        """Return the number of spikes and the mean spike amplitude of every template, over
        all the spikes that the sorter assigned to it."""
        totals = getattr(self, '_template_totals', None)
        if totals is None:
            totals = template_totals(self.model)
            self._template_totals = totals
        return totals

    def _get_cluster_templates(self, cluster_id):
        """Return the templates of a cluster's spikes and the amplitude of these spikes.

        Returns
        -------
        templates : Bunch
            `template_ids`, `counts` (the number of the cluster's spikes from each template),
            `mean_amplitudes` (the mean amplitude of these spikes, None without
            `amplitudes.npy`) and `relative_amplitudes`: the mean amplitude divided by the
            mean amplitude of all the template's spikes. It is 1 when the cluster holds all
            the template's spikes, and follows a split that separates large and small spikes.

        """
        return cluster_templates(
            self.model,
            self.supervisor.clustering.cluster_spikes(cluster_id),
            self._get_template_totals(),
            counts=self.get_template_counts(cluster_id),
        )

    def _get_cluster_template_amplitude(self, cluster_id):
        """Return the amplitude of a cluster's templates, averaged over its spikes."""
        b = self._get_cluster_templates(cluster_id)
        if not len(b.template_ids):
            return 0
        if len(b.template_ids) == 1 and b.relative_amplitudes[0] == 1:
            return self.get_template_amplitude(b.template_ids[0])
        amplitudes = np.array(
            [self.get_template_amplitude(template_id) for template_id in b.template_ids],
            dtype=np.float64,
        )
        return float(np.sum(b.counts * b.relative_amplitudes * amplitudes) / np.sum(b.counts))

    def get_cluster_amplitude(self, cluster_id):
        """Return the amplitude of a cluster's templates, averaged over the cluster's spikes.

        Each template contributes the peak-to-peak amplitude of its waveform on its largest
        channel, scaled by the mean amplitude of the cluster's spikes from this template
        relative to all the template's spikes. A cluster that the sorter made has the
        amplitude of its template. The amplitude of a cluster created by a split or a merge
        follows the spikes it holds.

        """
        return self._get_cluster_template_amplitude(cluster_id)

    def _set_cluster_metrics(self):
        """Add the amplitude and the sorter metric columns in the cluster view."""
        super()._set_cluster_metrics()
        self.cluster_metrics['amp'] = self.get_cluster_amplitude
        # Sorter metric columns become cluster metrics instead of labels, so that clusters
        # created by splits and merges get values computed from their own spikes rather than
        # values copied from a parent cluster.
        metadata = getattr(self.model, 'metadata', None) or {}
        formulas = self._sorter_metric_formulas()
        self._sorter_metrics = {name: metadata[name] for name in metadata if name in formulas}
        self._sorter_metric_formula = {}
        for name in self._sorter_metrics:

            def metric(cluster_id, name=name):
                return self._get_sorter_metric(name, cluster_id)

            self.cluster_metrics[name] = metric

    def _set_supervisor(self):
        """Record which clusters are loaded from disk when creating the Supervisor."""
        super()._set_supervisor()
        # Splits and merges give new clusters ids from this one up, and never reuse an id.
        # Undoing them brings the parent clusters back under their ids, with the same spikes.
        # A cluster with a lower id is therefore a cluster loaded from disk, unchanged.
        self._first_new_cluster_id = self.supervisor.clustering.new_cluster_id()

    # Sorter metrics
    # -------------------------------------------------------------------------

    def _sorter_metric_formulas(self):
        """Return the sorter metric columns that phy can recompute.

        Map the name of a `cluster_<name>.tsv` column to the functions `cluster_id => value`
        that may reproduce the sorter's values, in the order in which phy tries them. Kilosort 4
        and Kilosort 2.5 define `Amplitude` differently, so it has two candidates. `KSLabel`
        has one candidate per value of Kilosort's `acg_threshold`, the configured one first.

        """
        thresholds = dict.fromkeys((self.kilosort_acg_threshold, *self._kilosort_acg_thresholds))
        return {
            'ContamPct': (self._kilosort_contam_pct,),
            'KSLabel': tuple(partial(self._kilosort_label, acg_threshold=t) for t in thresholds),
            'Amplitude': (self._kilosort4_amplitude, self._kilosort2_amplitude),
        }

    def _is_sorter_cluster(self, cluster_id):
        """Return whether a cluster holds exactly the spikes that the sorter assigned to it.

        These are the clusters for which the sorter computed its metrics: all the spikes of a
        template, under the template's id.

        """
        counts = self.get_template_counts(cluster_id)
        totals = self._get_template_totals().counts
        if not 0 <= cluster_id < min(len(counts), len(totals)):
            return False
        n_spikes = counts[cluster_id]
        return bool(n_spikes > 0 and n_spikes == counts.sum() == totals[cluster_id])

    def _get_sorter_metric(self, name, cluster_id):
        """Return the value of a sorter metric for a cluster.

        A cluster that the sorter made has the sorter's value. A cluster created by a split
        or a merge has the value computed from its spikes, provided that phy reproduces the
        sorter's values on the sorter's own clusters. Otherwise, a cluster loaded from disk
        and unchanged in this session keeps its value on disk, and a cluster created in this
        session has no value.

        """
        values = self._sorter_metrics[name]
        if self._is_sorter_cluster(cluster_id):
            return values.get(cluster_id)
        formula = self._get_sorter_metric_formula(name)
        if formula is not None:
            return formula(cluster_id)
        # phy cannot recompute this metric, so it keeps the value on disk of a cluster created
        # in an earlier session, or by the sorter in a way that `_is_sorter_cluster()` does not
        # recognize, while the cluster's spikes are unchanged. Saving then writes the value
        # back instead of deleting it.
        if cluster_id < self._first_new_cluster_id:
            return values.get(cluster_id)
        return None

    def _get_sorter_metric_formula(self, name):
        """Return the formula that reproduces a sorter metric, or None."""
        if name not in self._sorter_metric_formula:
            self._sorter_metric_formula[name] = self._find_sorter_metric_formula(name)
        return self._sorter_metric_formula[name]

    def _find_sorter_metric_formula(self, name):
        """Find the formula that reproduces a sorter metric on a sample of the sorter's
        clusters, or return None.

        A formula reproduces the metric when it agrees with at least 90% of the sorter's
        values. When several do, the one that agrees with the most values wins, the first one
        in case of a tie. The dataset's cache keeps the outcome for later sessions.

        """
        values = self._sorter_metrics[name]
        spikes_per_cluster = self.supervisor.clustering.spikes_per_cluster
        cluster_ids = sorted(
            cluster_id
            for cluster_id, value in values.items()
            if cluster_id in spikes_per_cluster
            and _has_metric_value(value)
            and self._is_sorter_cluster(cluster_id)
        )
        n_checks = self._n_sorter_metric_checks
        if len(cluster_ids) > n_checks:
            indices = np.unique(np.linspace(0, len(cluster_ids) - 1, n_checks).round())
            cluster_ids = [cluster_ids[int(i)] for i in indices]
        formulas = self._sorter_metric_formulas()[name]
        key = self._sorter_metric_check_key(name, formulas, cluster_ids) if cluster_ids else None
        cached, found = self._load_sorter_metric_check(name, key, formulas)
        if cached:
            outcome = 'as checked in an earlier session'
        else:
            found, found_agree = None, 0
            if cluster_ids:
                for formula in formulas:
                    n_agree = sum(
                        _metric_values_agree(formula(cluster_id), values[cluster_id])
                        for cluster_id in cluster_ids
                    )
                    if n_agree >= 0.9 * len(cluster_ids) and n_agree > found_agree:
                        found, found_agree = formula, n_agree
                    if found_agree == len(cluster_ids):
                        break
            outcome = (
                f"which reproduces {found_agree} of {len(cluster_ids)} values from the sorter's "
                'clusters'
            )
            self._save_sorter_metric_check(name, key, found)
        if found is None:
            logger.info(
                'Clusters created by splits and merges have no `%s` value: phy cannot '
                "reproduce the sorter's values of this metric.",
                name,
            )
            return None
        threshold = getattr(found, 'keywords', {}).get('acg_threshold')
        if threshold is not None and threshold != self.kilosort_acg_threshold:
            logger.info(
                "Compute `%s` of new clusters with Kilosort's acg_threshold=%s instead of "
                'kilosort_acg_threshold=%s, %s.',
                name,
                threshold,
                self.kilosort_acg_threshold,
                outcome,
            )
        else:
            logger.debug(
                'Compute `%s` of new clusters with %s, %s.', name, _formula_name(found), outcome
            )
        return found

    def _sorter_metric_check_key(self, name, formulas, cluster_ids):
        """Return a digest of what the check of a sorter metric's formulas depends on: the
        formulas, and the sorter's clusters, spike counts and values they are checked
        against."""
        values = self._sorter_metrics[name]
        counts = self._get_template_totals().counts
        data = {
            'version': _SORTER_METRIC_FORMULAS_VERSION,
            'metric': name,
            'formulas': [_formula_name(formula) for formula in formulas],
            'sample_rate': _metric_value_key(getattr(self.model, 'sample_rate', None)),
            'values': [
                [int(c), int(counts[c]), _metric_value_key(values[c])] for c in cluster_ids
            ],
        }
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode('utf-8')).hexdigest()

    def _load_sorter_metric_check(self, name, key, formulas):
        """Return `(True, formula)` when the dataset's cache holds the outcome of the check
        with this key, the formula being None if none reproduces the metric, and
        `(False, None)` otherwise."""
        if key is None:
            return False, None
        try:
            entry = self.context.load('sorter_metric_formulas').get(name)
        except Exception as e:
            # A corrupt cache entry only costs a new check.
            logger.debug('Cannot read the cached sorter metric formulas: %s.', e)
            return False, None
        if not isinstance(entry, dict) or entry.get('key') != key or 'formula' not in entry:
            return False, None
        if entry['formula'] is None:
            return True, None
        for formula in formulas:
            if _formula_name(formula) == entry['formula']:
                return True, formula
        return False, None

    def _save_sorter_metric_check(self, name, key, formula):
        """Save the outcome of the check of a sorter metric's formulas in the dataset's cache."""
        if key is None:
            return
        try:
            cache = self.context.load('sorter_metric_formulas')
        except Exception:
            cache = {}
        cache = dict(cache) if isinstance(cache, dict) else {}
        cache[name] = {'key': key, 'formula': None if formula is None else _formula_name(formula)}
        try:
            self.context.save('sorter_metric_formulas', cache)
        except OSError as e:
            logger.debug('Cannot save the sorter metric formulas in the cache: %s.', e)

    def _get_kilosort_refractoriness(self, cluster_id):
        """Return Kilosort 4's refractoriness metrics `(R12, Q12)` of a cluster, or None."""
        spike_ids = self.supervisor.clustering.cluster_spikes(cluster_id)
        return kilosort_refractoriness(self.model.spike_times[spike_ids])

    def _kilosort_contam_pct(self, cluster_id):
        """Return Kilosort 4's `ContamPct` of a cluster: the rate of refractory period
        violations, in percent of the rate expected without a refractory period."""
        metrics = self._get_kilosort_refractoriness(cluster_id)
        return 0.0 if metrics is None else _round_like_kilosort(100 * metrics[0])

    def _kilosort_label(self, cluster_id, acg_threshold=None):
        """Return Kilosort 4's `KSLabel` of a cluster: `good` if it is refractory, else `mua`.

        `acg_threshold` is Kilosort's threshold on the contamination rate,
        `kilosort_acg_threshold` by default. The `KSLabel` column passes the value that
        reproduces the sorter's labels.

        """
        if acg_threshold is None:
            acg_threshold = self.kilosort_acg_threshold
        metrics = self._get_kilosort_refractoriness(cluster_id)
        if metrics is None:
            return 'mua'
        contamination, probability = metrics
        refractory = contamination < acg_threshold and probability < 0.2
        return 'good' if refractory else 'mua'

    def _kilosort4_amplitude(self, cluster_id):
        """Return Kilosort 4's `Amplitude` of a cluster: the norm of its template, as saved in
        `templates.npy`.

        The template of a cluster created by a split or a merge is the average of its
        templates, weighted by the number of its spikes from each, and scaled by their
        relative amplitude.

        """
        templates = getattr(self.model, 'sparse_templates', None)
        if templates is None:
            return None
        b = self._get_cluster_templates(cluster_id)
        if not len(b.template_ids):
            return None
        weights = b.counts * b.relative_amplitudes / np.sum(b.counts)
        data = np.asarray(templates.data[b.template_ids], dtype=np.float64)
        if templates.cols is None:
            template = np.tensordot(weights, data, axes=1)
        else:
            template = np.zeros((data.shape[1], self.model.n_channels))
            cols = np.asarray(templates.cols[b.template_ids])
            for weight, waveform, channel_ids in zip(weights, data, cols):
                used = channel_ids >= 0
                template[:, channel_ids[used]] += weight * waveform[:, used]
        return _round_like_kilosort(np.linalg.norm(template))

    def _kilosort2_amplitude(self, cluster_id):
        """Return Kilosort 2.5's `Amplitude` of a cluster: the mean, over its spikes, of the
        peak-to-peak amplitude of the spike's template times the spike's amplitude."""
        b = self._get_cluster_templates(cluster_id)
        if b.mean_amplitudes is None or not len(b.template_ids):
            return None
        template_amplitudes = np.array(
            [self.get_template_amplitude(template_id) for template_id in b.template_ids],
            dtype=np.float64,
        )
        amplitude = np.sum(b.counts * b.mean_amplitudes * template_amplitudes) / np.sum(b.counts)
        return _round_like_kilosort(amplitude)

    # Primary channel similarity
    # -------------------------------------------------------------------------

    def _set_similarity_functions(self):
        """Add the primary channel and merge evidence similarities, and use the primary channel
        similarity by default."""
        super()._set_similarity_functions()
        self.similarity_functions = {
            'primary_channel': self.primary_channel_similarity,
            'merge_evidence': self.merge_evidence_similarity,
            **self.similarity_functions,
        }
        self.similarity_columns['merge_evidence'] = ('shape', 'size', 'ccg', 'merged_contam')
        self.similarity = 'primary_channel'

    def _templates_are_normalized(self):
        """Return whether all templates have the same norm.

        Kilosort 1 to 3 save normalized templates, and a spike is its template scaled by the
        spike's amplitude. The templates alone then do not tell large units from small ones.

        """
        normalized = getattr(self, '_templates_normalized', None)
        if normalized is None:
            normalized = templates_are_normalized(self.model, self._get_template_totals())
            self._templates_normalized = normalized
        return normalized

    def _get_comparable_spike_amplitudes(self, spike_ids):
        """Return the amplitude of some spikes in the unit of the `amp` column, comparable
        between spikes of different templates, or None without `amplitudes.npy`."""
        return comparable_spike_amplitudes(
            self.model,
            spike_ids,
            self._get_template_totals(),
            self._templates_are_normalized(),
            self.get_template_amplitude,
        )

    def _get_similarity_waveform(self, cluster_id):
        """Return the mean waveform of a cluster, estimated from its templates.

        The templates are averaged, weighted by the number of the cluster's spikes from each,
        and scaled by the amplitude of these spikes: relative to all the template's spikes,
        or absolute when the templates are normalized. The estimate follows splits and merges
        without reading raw data.

        Returns
        -------
        waveform : Bunch or None
            `data`, shape `(n_samples, n_channels)`, on `channel_ids` (sorted), and
            `primary_channel`, the channel where the waveform's peak-to-peak amplitude is
            largest. None if the cluster has no template.

        """
        return cluster_template_waveform(
            self.model,
            self._get_cluster_templates(cluster_id),
            self._templates_are_normalized(),
        )

    def primary_channel_similarity(self, cluster_id):
        """Return the clusters similar to a given cluster, compared on their primary channels.

        A cluster's mean waveform is estimated from its templates, and its primary channel is
        the channel where that waveform is largest. The candidates are the clusters whose best
        channels include the cluster's primary channel, or whose primary channel is near the
        cluster. Each candidate is scored with `waveform_similarity()` between the two
        waveforms on both primary channels, shifted by up to `similarity_max_lag_ms`. The
        score is 1 for identical waveforms and decreases with differences in shape, in size,
        and in the ratio between the two channels.

        Parameters
        ----------
        cluster_id : int

        Returns
        -------
        similarities : list
            List of tuples `(other_cluster_id, similarity_value)` sorted by decreasing
            similarity value, at most 100.

        """
        reference = self._get_similarity_waveform(cluster_id)
        if reference is None:
            return self.peak_channel_similarity(cluster_id)
        max_lag = int(round(self.similarity_max_lag_ms * 1e-3 * self.model.sample_rate))
        out = []
        for other, waveform in self._get_similarity_candidates(cluster_id, reference):
            channel_ids = sorted({reference.primary_channel, waveform.primary_channel})
            similarity = waveform_similarity(
                _waveform_on_channels(reference, channel_ids),
                _waveform_on_channels(waveform, channel_ids),
                max_lag=max_lag,
            )
            out.append((other, similarity))
        return sorted(out, key=itemgetter(1), reverse=True)[:100]

    def _get_pair_similarity_function(self, function):
        """Compare any pair of clusters with the primary channel or merge evidence similarity."""
        if function == self.primary_channel_similarity:
            compare = self._primary_channel_pair_similarity
        elif function == self.merge_evidence_similarity:
            compare = self._merge_evidence_pair_similarity
        else:
            return super()._get_pair_similarity_function(function)

        def pair_similarity(cluster_id, other):
            a = self._get_similarity_waveform(cluster_id)
            b = self._get_similarity_waveform(other)
            if a is None or b is None:
                return None
            return compare(cluster_id, other, a, b)

        return pair_similarity

    def _primary_channel_pair_similarity(self, cluster_id, other, a, b):
        max_lag = int(round(self.similarity_max_lag_ms * 1e-3 * self.model.sample_rate))
        channel_ids = sorted({a.primary_channel, b.primary_channel})
        return waveform_similarity(
            _waveform_on_channels(a, channel_ids),
            _waveform_on_channels(b, channel_ids),
            max_lag=max_lag,
        )

    def _merge_evidence_pair_similarity(self, cluster_id, other, a, b):
        max_lag = int(round(self.similarity_max_lag_ms * 1e-3 * self.model.sample_rate))
        channel_ids = np.union1d(a.channel_ids, b.channel_ids)
        shape, _ = waveform_shape_similarity(
            _waveform_on_channels(a, channel_ids),
            _waveform_on_channels(b, channel_ids),
            max_lag=max_lag,
        )
        metrics = self._get_merge_evidence(cluster_id, other)
        if metrics is not None and metrics.verdict == 'different':
            return min(shape, self.merge_evidence_demotion * shape)
        return shape

    def _get_similarity_candidates(self, cluster_id, reference):
        """Return the clusters near a cluster, with their estimated mean waveforms.

        The candidates are the clusters whose best channels include the primary channel of the
        cluster's waveform `reference`, or whose best channel is among the cluster's channels,
        and that have a template.

        Returns
        -------
        candidates : list
            List of tuples `(other_cluster_id, waveform)`, `waveform` as returned by
            `_get_similarity_waveform()`.

        """
        primary_channel = reference.primary_channel
        nearby = set(reference.channel_ids.tolist())
        nearby.update(int(c) for c in self.get_best_channels(cluster_id))
        out = []
        for other in self.supervisor.clustering.cluster_ids:
            if other == cluster_id:
                continue
            best_channels = [int(c) for c in self.get_best_channels(other)]
            if not best_channels or (
                primary_channel not in best_channels and best_channels[0] not in nearby
            ):
                continue
            waveform = self._get_similarity_waveform(other)
            if waveform is None:
                continue
            out.append((other, waveform))
        return out

    # Merge evidence similarity
    # -------------------------------------------------------------------------

    def merge_evidence_similarity(self, cluster_id):
        """Return the clusters of similar shape to a given cluster, with the evidence of their
        spike trains for a merge.

        The candidates are those of `primary_channel_similarity()`. Each candidate's `shape` is
        the `waveform_shape_similarity()` of the two estimated mean waveforms on the channels
        of either, shifted by up to `similarity_max_lag_ms`: 1 for the same shape at any size.
        Its `size` is the size of its waveform relative to the cluster's.

        The spike trains of the `merge_evidence_n_candidates` candidates of most similar shape
        are compared with the cluster's with `pair_refractoriness()`, counting at most
        `merge_evidence_max_pairs` pairs of spikes per correlogram: `ccg` is the
        refractoriness ratio of their cross-correlogram, and `merged_contam` the contamination
        of the two clusters merged, as Kilosort computes `ContamPct`, both in percent. The
        similarity is the shape, multiplied by `merge_evidence_demotion` when the shape is
        positive and the cross-correlogram shows that the clusters are different neurons
        (with Kilosort's `ccg_threshold` at `kilosort_ccg_threshold`).

        Parameters
        ----------
        cluster_id : int

        Returns
        -------
        similarities : list
            List of tuples `(other_cluster_id, similarity_value, info)` sorted by decreasing
            similarity value, at most 100. `info` holds `shape` and `size`, rounded to 3
            decimals, and `ccg` and `merged_contam`, rounded to 1 decimal like `ContamPct`, or
            None when they were not computed.

        """
        reference = self._get_similarity_waveform(cluster_id)
        if reference is None:
            return self.peak_channel_similarity(cluster_id)
        max_lag = int(round(self.similarity_max_lag_ms * 1e-3 * self.model.sample_rate))
        shapes = []
        for other, waveform in self._get_similarity_candidates(cluster_id, reference):
            channel_ids = np.union1d(reference.channel_ids, waveform.channel_ids)
            shape, size = waveform_shape_similarity(
                _waveform_on_channels(reference, channel_ids),
                _waveform_on_channels(waveform, channel_ids),
                max_lag=max_lag,
            )
            shapes.append((other, shape, size))
        shapes.sort(key=itemgetter(1), reverse=True)
        out = []
        for rank, (other, shape, size) in enumerate(shapes):
            info = {
                'shape': round(shape, 3),
                'size': round(size, 3),
                'ccg': None,
                'merged_contam': None,
            }
            similarity = shape
            # Comparing spike trains costs much more than comparing waveforms.
            metrics = None
            if rank < self.merge_evidence_n_candidates:
                metrics = self._get_merge_evidence(cluster_id, other)
            if metrics is not None:
                info['ccg'] = _round_like_kilosort(100 * metrics.ccg_ratio)
                info['merged_contam'] = _round_like_kilosort(100 * metrics.merged_ratio)
                if metrics.verdict == 'different':
                    # Reduces a positive shape, and leaves a negative one, which already ranks
                    # below every positive one: a demoted candidate never ranks higher.
                    similarity = min(shape, self.merge_evidence_demotion * shape)
            out.append((other, similarity, info))
        return sorted(out, key=itemgetter(1), reverse=True)[:100]

    def _get_merge_evidence(self, cluster_id, other):
        """Return `pair_refractoriness()` of the spike trains of two clusters, or None.

        A cluster id always designates the same spikes, so a pair's result holds for the
        session. The clusters are compared in increasing id order, so that the result does not
        depend on which one is the reference: the random subsets of large clusters, and the
        shoulders of the cross-correlogram, depend on the order.

        """
        pair = (min(cluster_id, other), max(cluster_id, other))
        cluster_key = self.supervisor.clustering.cluster_key
        max_pairs = self.merge_evidence_max_pairs

        def compare():
            trains = [self._get_merge_evidence_spike_times(c) for c in pair]
            autocorrelograms = [
                self._get_merge_evidence_autocorrelogram(c, train)
                for c, train in zip(pair, trains)
            ]
            return pair_refractoriness(
                *trains,
                max_pairs=max_pairs,
                ccg_threshold=self.kilosort_ccg_threshold,
                autocorrelograms=autocorrelograms,
            )

        # The settings are in the key, in case a plugin or the IPython view changes them.
        key = (*map(cluster_key, pair), max_pairs, self.kilosort_ccg_threshold)
        return _get_cached(
            self._merge_evidence_pairs, key, compare, self._merge_evidence_cache_size
        )

    def _get_merge_evidence_spike_times(self, cluster_id):
        """Return the times of all the spikes of a cluster."""

        def compute():
            spike_ids = self.supervisor.clustering.spikes_per_cluster[cluster_id]
            return self.model.spike_times[spike_ids]

        # Gathering the times of a large cluster's spikes takes about 1 ms per 100,000 spikes.
        # Keeping the last two gathers the reference's once per ranking.
        key = self.supervisor.clustering.cluster_key(cluster_id)
        return _get_cached(self._merge_evidence_spike_times, key, compute, 2)

    def _get_merge_evidence_autocorrelogram(self, cluster_id, spike_times):
        """Return `estimated_autocorrelogram()` of a cluster's spike train, which the
        comparisons of the cluster with every other one share."""
        max_pairs = self.merge_evidence_max_pairs

        def compute():
            return estimated_autocorrelogram(spike_times, max_pairs=max_pairs)

        return _get_cached(
            self._merge_evidence_autocorrelograms,
            (self.supervisor.clustering.cluster_key(cluster_id), max_pairs),
            compute,
            self._merge_evidence_autocorrelogram_cache_size,
        )

    def get_spike_template_amplitudes(self, spike_ids, **kwargs):
        """Return the spike template amplitudes as stored in `amplitudes.npy`."""
        if self.model.amplitudes is None:
            return np.zeros(len(spike_ids))
        amplitudes = self.model.amplitudes[spike_ids]
        return amplitudes

    def get_spike_template_features(self, spike_ids, first_cluster=None, **kwargs):
        """Return the template features of the requested spikes onto the first selected
        cluster.

        This is "the dot product (projection) of each spike waveform onto the template of the
        first cluster."

        See @mswallac's comment at
        https://github.com/cortex-lab/phy/issues/868#issuecomment-520032905

        """
        assert first_cluster >= 0
        tf = self.model.get_template_features(spike_ids)
        if tf is None:
            return
        template = self.get_template_for_cluster(first_cluster)
        template_amplitudes = tf[:, template]
        assert template_amplitudes.shape == spike_ids.shape
        return template_amplitudes

    def get_mean_spike_template_amplitudes(self, cluster_id):
        """Return the average of the spike template amplitudes."""
        spike_ids = self._get_amplitude_spike_ids(cluster_id)
        return np.mean(self.get_spike_template_amplitudes(spike_ids))

    def _get_template_waveforms(self, cluster_id):
        """Return the waveforms of the templates corresponding to a cluster."""
        pos = self.model.channel_positions
        count = self.get_template_counts(cluster_id)
        template_ids = np.nonzero(count)[0]
        count = count[template_ids]
        # Get local channels.
        channel_ids = self.get_best_channels(cluster_id)
        # Get masks, related to the number of spikes per template which the cluster stems from.
        masks = count / float(count.max())
        masks = np.tile(masks.reshape((-1, 1)), (1, len(channel_ids)))
        # Get all templates from which this cluster stems from.
        templates = [self.model.get_template(template_id) for template_id in template_ids]
        # Construct the waveforms array.
        ns = self.model.n_samples_waveforms
        data = np.zeros((len(template_ids), ns, self.model.n_channels))
        for i, b in enumerate(templates):
            data[i][:, b.channel_ids] = b.template
        waveforms = data[..., channel_ids]
        assert waveforms.shape == (len(template_ids), ns, len(channel_ids))
        return Bunch(
            data=waveforms,
            channel_ids=channel_ids,
            channel_labels=self._get_channel_labels(channel_ids),
            channel_positions=pos[channel_ids],
            masks=masks,
            alpha=1.0,
        )

    def _get_all_templates(self, cluster_ids):
        """Get the template waveforms of a set of clusters: for a cluster with spikes from several
        templates, the template of most of them, as `get_template_for_cluster()`."""
        out = {}
        for cluster_id in cluster_ids:
            waveforms = self._get_template_waveforms(cluster_id)
            # The masks are the number of spikes of every template, relative to the largest one.
            largest = np.argmax(waveforms.masks[:, 0])
            out[cluster_id] = Bunch(
                template=waveforms.data[largest, ...],
                channel_ids=waveforms.channel_ids,
            )
        return out

    def _set_view_creator(self):
        super()._set_view_creator()
        self.view_creator['TemplateView'] = self.create_template_view

    def create_template_view(self):
        """Create a template view."""
        view = TemplateView(
            templates=self._get_all_templates,
            channel_ids=np.arange(self.model.n_channels),
            channel_labels=self._get_channel_labels(),
        )
        self._attach_global_view(view)

        return view


class TraceMixin:
    _new_views = ('TraceView', 'TraceImageView')
    waveform_duration = 1.0  # in milliseconds

    def _get_traces(self, interval, show_all_spikes=False):
        """Get traces and spike waveforms."""
        traces_interval = select_traces(
            self.model.traces, interval, sample_rate=self.model.sample_rate
        )
        # Filter the loaded traces.
        traces_interval = self.raw_data_filter.apply(traces_interval, axis=0)
        out = Bunch(data=traces_interval)
        out.waveforms = list(
            _iter_spike_waveforms(
                interval=interval,
                traces_interval=traces_interval,
                model=self.model,
                supervisor=self.supervisor,
                n_samples_waveforms=int(
                    round(1e-3 * self.waveform_duration * self.model.sample_rate)
                ),
                get_best_channels=self.get_channel_amplitudes,
                show_all_spikes=show_all_spikes,
                selected=self._displayed_clusters(self.supervisor.selected),
                get_spike_clusters=self.supervisor.clustering.displayed_spike_clusters,
            )
        )
        return out

    def _trace_spike_times(self):
        cluster_ids = self._displayed_clusters(self.supervisor.selected)
        if len(cluster_ids) == 0:
            return
        spc = self.supervisor.clustering.spikes_per_cluster
        spike_ids = spc[cluster_ids[0]]
        spike_times = self.model.spike_times[spike_ids]
        return spike_times

    def _trace_all_spikes(self, t0, t1):
        """The spikes of every cluster between two times, which can be hovered and selected in
        the trace view."""
        times = self.model.spike_times
        a, b = np.searchsorted(times, [t0, t1])
        return Bunch(
            spike_ids=np.arange(a, b),
            spike_times=np.asarray(times[a:b]),
            # The live clustering, not the one on disk.
            spike_clusters=np.asarray(self.supervisor.clustering.spike_clusters[a:b]),
        )

    def _trace_channel_groups(self):
        """The shank and probe of every channel, when the model has them, to order the channels
        of the trace views shank by shank."""
        return {
            name: getattr(self.model, name, None) for name in ('channel_shanks', 'channel_probes')
        }

    def create_trace_view(self):
        """Create a trace view."""
        if self.model.traces is None:
            return

        view = TraceView(
            traces=self._get_traces,
            spike_times=self._trace_spike_times,
            sample_rate=self.model.sample_rate,
            duration=self.model.duration,
            n_channels=self.model.n_channels,
            channel_labels=self._get_channel_labels(),
            channel_positions=self.model.channel_positions,
            all_spikes=self._trace_all_spikes,
            cluster_channels=self.get_channel_amplitudes,
            displayed_cluster=self._displayed_cluster_of_spike,
            **self._trace_channel_groups(),
        )

        # Update the get_traces() function with show_all_spikes.
        def _get_traces(interval):
            return self._get_traces(interval, show_all_spikes=view.show_all_spikes)

        view.traces = _get_traces
        view.ex_status = self.raw_data_filter.current
        self._trace_prefetch.register(view)
        # The hovered spike's waveform spans the spike waveforms drawn over the traces.
        view.hovered_waveform_duration = 1e-3 * self.waveform_duration
        view.hover_linked = True

        # The view under the mouse cursor, among those that emit `view_hovered`.
        hovered_view = None

        def _zoom_to_clusters(cluster_ids):
            """Zoom to the channels of the clusters hovered in another view, if enabled."""
            if view.zoom_to_hovered_channels and len(cluster_ids):
                cluster_ids = self._displayed_clusters(cluster_ids)
                view.set_hovered_channels([self.get_best_channel(c) for c in cluster_ids])

        @connect(event='view_hovered')
        def on_view_hovered(sender, hovered=False, cluster_id=None):
            """Zoom to the channels of the selected clusters, or of the cluster under the mouse
            cursor, while the mouse is over the Waveform, Feature or Cluster Scatter View."""
            nonlocal hovered_view
            gui = getattr(view, 'gui', None)
            if gui is None or getattr(sender, 'gui', None) is not gui:
                return
            if hovered:
                hovered_view = sender
                _zoom_to_clusters(self.supervisor.selected if cluster_id is None else [cluster_id])
            elif sender is hovered_view:
                hovered_view = None
                view.set_hovered_channels(None)

        @connect(sender=self.supervisor)
        def on_select(sender, cluster_ids, **kwargs):
            # The selection can change under a mouse that does not move.
            if hovered_view is not None:
                _zoom_to_clusters(cluster_ids)
            # The other views stop highlighting the clicked spike when they plot the selection:
            # highlight it again as long as its cluster is selected.
            spike_id = view.clicked_spike_id
            if spike_id is not None:
                if self.supervisor.clustering.spike_clusters[spike_id] in cluster_ids:
                    view.send_clicked_spike()
                else:
                    view.clear_clicked_spike()

        @connect(event='spike_hovered')
        def on_spike_hovered(sender, spike_id=None):
            """Emphasize the spike under the mouse cursor in another view of this GUI, such as
            the Feature View or the Waveform View."""
            gui = getattr(view, 'gui', None)
            if gui is None or sender is view or getattr(sender, 'gui', None) is not gui:
                return
            if spike_id is None:
                view.set_hovered_spike(None)
                view.send_clicked_spike()
                return
            # The live clustering, not the one on disk, gives the spike's cluster, and the
            # waveform is drawn on the channels of the spike waveforms of that cluster.
            cluster_id = self._displayed_cluster_of_spike(spike_id)
            channel_ids, _ = self.get_channel_amplitudes(cluster_id)
            view.set_hovered_spike(
                spike_id,
                spike_time=float(self.model.spike_times[spike_id]),
                channel_ids=channel_ids,
                cluster_id=cluster_id,
            )
            # Among several selected clusters, zoom to the one of the spike.
            if sender is hovered_view:
                _zoom_to_clusters([cluster_id])

        @connect(sender=view)
        def on_select_spike(sender, channel_id=None, spike_id=None, cluster_id=None):
            # Update the global selection object.
            self.selection['spike_ids'] = [spike_id]
            # Select the corresponding cluster, not a unit that a split would make, nor the merged
            # cluster of a merge preview.
            cluster_id = int(self.supervisor.clustering.spike_clusters[spike_id])
            self.supervisor.select(self._existing_clusters([cluster_id]))

        @connect
        def on_time_range_selected(sender, interval):
            self.selection['selected_time_range'] = interval

        @connect
        def on_select_time(sender, time):
            view.go_to(time)

        @connect(sender=view)
        def on_close_view(view_, gui):
            unconnect(on_view_hovered)
            unconnect(on_select)
            unconnect(on_spike_hovered)
            unconnect(on_select_spike)
            unconnect(on_time_range_selected)
            unconnect(on_select_time)

        return view

    def create_trace_image_view(self):
        """Create a trace image view."""
        if self.model.traces is None:
            return

        view = TraceImageView(
            traces=self._get_traces,
            sample_rate=self.model.sample_rate,
            duration=self.model.duration,
            n_channels=self.model.n_channels,
            channel_labels=self._get_channel_labels(),
            channel_positions=self.model.channel_positions,
            **self._trace_channel_groups(),
        )
        self._trace_prefetch.register(view)

        @connect
        def on_select_time(sender, time):
            view.go_to(time)

        @connect(sender=view)
        def on_close_view(view_, gui):
            unconnect(on_select_time)

        return view

    def _set_view_creator(self):
        super()._set_view_creator()
        self.view_creator['TraceView'] = self.create_trace_view
        self.view_creator['TraceImageView'] = self.create_trace_image_view


# ------------------------------------------------------------------------------
# Base Controller
# ------------------------------------------------------------------------------


class BaseController:
    """Base controller for manual clustering GUI.

    Constructor
    -----------
    dir_path : str or Path
        Path to the data directory
    config_dir : str or Path
        Path to the configuration directory
    model : Model
        Model object, optional (it is automatically created otherwise)
    plugins : list
        List of plugins to manually activate, optional (the plugins are automatically loaded from
        the user configuration directory).
    clear_cache : boolean
        Whether to clear the cache on startup.
    clear_state : boolean
        Whether to clear the GUI state files on startup.
    enable_threading : boolean
        Whether to enable threading in the views when selecting clusters.

    Methods to override
    -------------------

    The main methods that can be overridden when implementing a custom `Controller` are:

    _create_model() : None => object
        Return a Model instance (any object, see below) from the controller constructor's
        parameters.
    _set_view_creator() : None => None
        Populate the `self.view_creator` dictionary with custom views.
    get_best_channels(cluster_id) : int => list
        Return the list of best channels for any given cluster, sorted by decreasing match.

    Model
    -----

    The Model can be any object, but it needs to implement the following properties and methods
    in order to work with the BaseController:

    channel_mapping : array-like
        A `(n_channels,)` array with the column index in the raw data array of every channel.
        The displayed channel label of channel `channel_id` is `channel_mapping[channel_id]`.
    channel_positions : array-like
        A `(n_channels, 2)` array with the x, y coordinates of the electrode sites,
        in any unit (e.g. μm).
    channel_probes : array-like (optional)
        An `(n_channels,)` array with the probe index of every channel.
    channel_shanks : array-like (optional)
        An `(n_channels,)` array with the shank index of every channel (every probe might have
        multiple shanks). The shank index is relative to the probe. The pair (probe, shank)
        identifies uniquely a shank.
    duration : float
        The total duration of the recording, in seconds.
    features : array-like
        The object containing the features. The feature view is shown if this object is not None.
    metadata : dict
        Cluster metadata. Map metadata field names to dictionaries {cluster_id: value}.
        It is only expected to hold information representative of the state of the dataset
        on disk, not during a live clustering session.
        The special metadata field name `group` is reserved to cluster groups.
    n_channels : int
        Total number of channels in the recording (number of columns in the raw data array).
    n_samples_waveforms : int
        Number of time samples to use when extracting raw waveforms.
    sample_rate : float
        The sampling rate of the raw data.
    spike_attributes : dict
        Map attribute names to spike attributes, arrays of shape `(n_spikes,)`.
    spike_clusters : array-like
        Initial spike-cluster assignments, shape `(n_spikes,)`.
    spike_samples : array-like
        Spike samples, in samples, shape `(n_spikes,)`.
    spike_times : array-like
        Spike times, in seconds, shape `(n_spikes,)`.
    spike_waveforms : Bunch
        Extracted raw waveforms for a subset of the spikes.
        Should have attributes spike_ids, spike_channels, waveforms.
    traces : array-like
        Array (can be virtual/memmapped) of shape `(n_samples_total, n_channels)` with the
        raw data. The trace view is shown if this object is not None.

    get_features(spike_ids, channel_ids) : array-like, array-like => array-like
        Return spike features of specified spikes on the specified channels. Optional.
    get_waveforms(spike_ids, channel_ids) : array-like, array-like => array-like
        Return raw spike waveforms of specified spikes on the specified channels. Optional.

    save_spike_clusters(spike_clusters) : array-like => None
        Save spike clusters assignments back to disk.
    save_metadata(name, values) : str, dict => None
        Save cluster metadata, where name is the metadata field name, and values a dictionary
        `{cluster_id: value}`.

    Note
    ----

    The Model represents data as it is stored on disk. When cluster data changes during
    a manual clustering session (like spike-cluster assignments), the data in the model
    is not expected to change (it is rather the responsibility of the controller).

    The model implements saving option for spike cluster assignments and cluster metadata.

    """

    gui_name = 'BaseGUI'
    gui_version = 2
    enable_merge_propositions = False
    # Whether to suggest a group for every cluster with the unit classifier, when a model
    # has been trained (`phy classifier-train`).
    enable_unit_classifier = False
    # Whether to record every curation action in the journal of the dataset
    # (`phy_curation_journal.jsonl`).
    enable_curation_journal = False

    # Default value of the 'show_mapped_channels' param if it is not set in params.py.
    default_show_mapped_channels = True

    # Number of spikes to show in the views.
    n_spikes_amplitudes = 10000
    # Total number of selected spikes to show in the amplitude view.
    n_spikes_amplitudes_total = None
    # Total number of background spikes to show in the amplitude view.
    n_spikes_amplitudes_background = 10000
    # Number of spikes per cluster whose amplitudes the Missed Spikes View fits. As with
    # n_spikes_amplitudes, the evenly spaced sample is the one the Amplitude View shows.
    n_spikes_detection = 10000

    # Pairs (amplitude_type_name, method_name) where amplitude methods return spike amplitudes
    # of a given type.
    _amplitude_functions = ()

    n_spikes_correlograms = 100000
    n_spikes_correlograms_total = None

    # Number of raw data chunks to keep when loading waveforms from raw data (mostly useful
    # when using compressed dataset, as random access triggers expensive decompression).
    n_chunks_kept = 20

    # Unit used to display elapsed recording time in compatible views.
    recording_time_unit = 's'
    recording_time_decimals = 2

    # Controller attributes to load/save in the GUI state.
    _state_params = (
        'n_spikes_amplitudes',
        'n_spikes_amplitudes_total',
        'n_spikes_amplitudes_background',
        'n_spikes_detection',
        'n_spikes_correlograms',
        'n_spikes_correlograms_total',
        'raw_data_filter_name',
        'recording_time_unit',
    )

    # Methods that are cached in memory (and on disk) for performance. Their only argument is
    # a cluster id, and a cluster id always designates the same spikes. Similarity functions
    # are not cached: they list other clusters, which splits and merges replace.
    _memcached = (
        'get_mean_firing_rate',
        'get_best_channel',
        'get_best_channels',
        'get_channel_shank',
        'get_probe_depth',
    )
    # Methods that are cached on disk for performance.
    _cached = ('_get_correlograms_cached',)

    # Views to load by default.
    _new_views = (
        'ClusterScatterView',
        'CorrelogramView',
        'AmplitudeView',
        'ISIView',
        'FiringRateView',
        'ProbeView',
    )

    # Default view layouts, see `phy.gui.layouts.ViewLayouts`. The first one is the GUI as it
    # was left in the last session.
    default_layouts = (
        ('Overview', None),
        ('Compare', _COMPARE_LAYOUT),
        ('Quality', _QUALITY_LAYOUT),
        ('Traces', _TRACES_LAYOUT),
    )

    default_shortcuts = {
        'toggle_spike_reorder': 'ctrl+r',
        'switch_raw_data_filter': 'alt+r',
    }
    default_snippets = {}

    def __init__(
        self,
        dir_path=None,
        config_dir=None,
        model=None,
        clear_cache=None,
        clear_state=None,
        enable_threading=True,
        labdb=None,
        **kwargs,
    ):
        self._enable_threading = enable_threading
        # Set only by `phy db-browse` (phy.apps._labdb.Context): what records a save in
        # the lab database. None, as for every other way to open a dataset, does nothing.
        self._labdb = labdb

        assert dir_path
        self.dir_path = Path(dir_path).resolve()
        assert self.dir_path.exists()

        # Add a log file.
        phy_logger = logging.getLogger('phy')
        existing_handlers = set(phy_logger.handlers)
        _add_log_file(Path(dir_path) / 'phy.log')
        self._log_handlers = [
            handler for handler in phy_logger.handlers if handler not in existing_handlers
        ]

        self._curation_session = {**_new_session(), 'dataset_path': str(self.dir_path)}
        logger.info('Curation session started: %s', self._curation_session)

        # Create or reuse a Model instance (any object)
        self.model = self._create_model(dir_path=dir_path, **kwargs) if model is None else model
        # The label files that phy saved win over the other files with the same columns.
        self._exported_fields = resolve_model_metadata(self.model, computed=_COMPUTED_COLUMNS)
        self._model_closed = False
        self._trace_prefetch = _TraceNavigationPrefetch(getattr(self.model, 'traces', None))

        # Set up the cache.
        self._set_cache(clear_cache)

        # Raw data filter.
        self.raw_data_filter = RawDataFilter()
        self.raw_data_filter.add_default_filter(self.model.sample_rate)

        # Map view names to method creating new views. Other views can be added by plugins.
        self._set_view_creator()

        # Set default cluster metrics. Other metrics can be added by plugins.
        self._set_cluster_metrics()

        # Set the default similarity functions. Other similarity functions can be added by plugins.
        self._set_similarity_functions()

        # The controller.default_views can be set by the child class, otherwise it is computed
        # by concatenating all parents _new_views.
        if getattr(self, 'default_views', None) is None:
            self.default_views = _concatenate_parents_attributes(self.__class__, '_new_views')
        self._async_callers = {}
        self.config_dir = config_dir

        # Clear the GUI state files if needed.
        if clear_state:
            self._clear_state()

        self.selection = Selection(self)  # keep track of selected clusters, spikes, channels, etc.

        # Attach plugins before setting up the supervisor, so that plugins
        # can register callbacks to events raised during setup.
        # For example, 'request_cluster_metrics' to specify custom metrics
        # in the cluster and similarity views.
        self._plugin_handlers = []
        with _record_handlers(self, self._plugin_handlers):
            self.attached_plugins = attach_plugins(
                self,
                config_dir=config_dir,
                plugins=kwargs.get('plugins'),
                dirs=kwargs.get('plugin_dirs'),
            )

        # Cache the methods specified in self._memcached and self._cached. All method names
        # are concatenated from the object's class parents and mixins.
        self._cache_methods()

        # Set up the Supervisor instance, responsible for the clustering process.
        self._set_supervisor()

        # Set up the Selector instance, responsible for selecting the spikes for display.
        self._set_selector()

        with _record_handlers(self, self._plugin_handlers):
            emit('controller_ready', self)

    def close(self, close_model=True):
        """Release files owned by the controller.

        Closing a GUI does not necessarily end a controller's lifetime: callers may
        recreate a GUI around the same model. Resource cleanup is therefore explicit.
        """
        self._trace_prefetch.close()
        # The plugins are attached again to the next controller of this process: the handlers of
        # this one would act on its GUI, with the data of this dataset.
        unconnect(*self._plugin_handlers)
        self._plugin_handlers.clear()
        unit_classifier = getattr(self, 'unit_classifier', None)
        if unit_classifier is not None:
            unit_classifier.close()
        journal = getattr(self, '_journal', None)
        if journal is not None:
            # Its handlers would write the next session of this process to this dataset.
            journal.close()
            self._journal = None
        if close_model and not self._model_closed:
            _close_trace_reader(getattr(self.model, 'traces', None))
            close = getattr(self.model, 'close', None)
            if callable(close):
                close()
            self._model_closed = True

        phy_logger = logging.getLogger('phy')
        for handler in self._log_handlers:
            phy_logger.removeHandler(handler)
            handler.close()
        self._log_handlers.clear()

    # Internal initialization methods
    # -------------------------------------------------------------------------

    def _create_model(self, dir_path=None, **kwargs):
        """Create a model using the constructor parameters. To be overridden."""
        return

    def _clear_cache(self):
        logger.warning('Deleting the cache directory %s.', self.cache_dir)
        shutil.rmtree(self.cache_dir, ignore_errors=True)

    def _clear_state(self):
        """Clear the global and local GUI state files."""
        state_path = _gui_state_path(self.gui_name, config_dir=self.config_dir)
        if state_path.exists():
            logger.warning('Deleting %s.', state_path)
            state_path.unlink()
        local_path = self.cache_dir / 'state.json'
        if local_path.exists():
            local_path.unlink()
            logger.warning('Deleting %s.', local_path)

    def _set_cache(self, clear_cache=None):
        """Set up the cache, clear it if required, and create the Context instance."""
        self.cache_dir = self.dir_path / '.phy'
        if clear_cache:
            self._clear_cache()
        self.context = Context(self.cache_dir)
        self._drop_outdated_cache()

    def _cache_inputs(self):
        """Return the size and modification time of the files of the dataset that the cached
        results are computed from, `{path: [size, mtime]}`.

        The cluster assignments and the labels are not there: phy saves them, and a cluster id
        always designates the same spikes.

        """
        dir_path = Path(getattr(self.model, 'dir_path', None) or self.dir_path)
        paths = [
            path
            for path in (dir_path / 'params.py', *dir_path.glob('*.npy'))
            if not path.name.startswith(('spike_clusters.', 'spikes.clusters'))
        ]
        dat_path = getattr(self.model, 'dat_path', None) or ()
        paths.extend([dat_path] if isinstance(dat_path, (str, Path)) else dat_path)
        inputs = {}
        for path in paths:
            try:
                stat = os.stat(path)
            except (OSError, TypeError, ValueError):
                continue
            path = Path(path)
            # The dataset can be moved with its cache.
            name = path.name if path.parent == dir_path else str(path)
            inputs[name] = [stat.st_size, stat.st_mtime_ns]
        return inputs

    def _drop_outdated_cache(self):
        """Delete the cached results when the files they were computed from have changed."""
        inputs = self._cache_inputs()
        try:
            saved = self.context.load('cache_inputs')
        except Exception as e:
            logger.debug('Could not read the inputs of the cache: %s.', e)
            saved = None
        if saved == inputs:
            return
        try:
            self.context._clear_results()
            self.context.save('cache_inputs', inputs)
        except OSError as e:
            logger.warning('Could not delete the outdated cache of this dataset: %s', e)
            return
        if saved:
            changed = [n for n in {**saved, **inputs} if saved.get(n) != inputs.get(n)]
            logger.info(
                'Deleted the cached results of this dataset, because of changes in: %s.',
                ', '.join(sorted(changed)),
            )

    def _set_view_creator(self):
        """Set the view creator, a dictionary mapping view names to methods creating views.

        May be overridden to add specific views.

        """
        self.view_creator = {
            'ClusterScatterView': self.create_cluster_scatter_view,
            'CorrelogramView': self.create_correlogram_view,
            'ISIView': self._make_histogram_view(ISIView, self._get_isi),
            'FiringRateView': self._make_histogram_view(FiringRateView, self._get_firing_rate),
            'AmplitudeView': self.create_amplitude_view,
            'MissedSpikesView': self.create_missed_spikes_view,
            'ProbeView': self.create_probe_view,
            'RasterView': self.create_raster_view,
            'SimilarityMatrixView': self.create_similarity_matrix_view,
            'IPythonView': self.create_ipython_view,
        }
        # Spike attributes.
        for name, arr in getattr(self.model, 'spike_attributes', {}).items():
            view_name = f'Spike{name.title()}View'
            self.view_creator[view_name] = self._make_spike_attributes_view(view_name, name, arr)

    def _set_cluster_metrics(self):
        """Set the cluster metrics dictionary with some default metrics."""
        self.cluster_metrics = {}  # dictionary {name: function cluster_id => value}, for plugins
        # Metrics read from `cluster_<name>.tsv` files written by the sorter, {name: values}.
        # The controller serves them as cluster metrics rather than labels, and saves them.
        self._sorter_metrics = {}
        self.cluster_metrics['ch'] = self.get_best_channel_label
        if getattr(self.model, 'channel_shanks', None) is not None:
            self.cluster_metrics['sh'] = self.get_channel_shank
        self.cluster_metrics['depth'] = self.get_probe_depth
        self.cluster_metrics['fr'] = self.get_mean_firing_rate

    def _set_similarity_functions(self):
        """Set the `similarity_functions` dictionary that maps similarity names to functions
        `cluster_id => [(other_cluster_id, similarity_value)...]`, and the
        `similarity_columns` dictionary that maps the names of the functions that return
        `(other_cluster_id, similarity_value, info)` to the names of the similarity view
        columns that `info` fills."""
        self.similarity_functions = {
            'peak_channel': self.peak_channel_similarity,
        }
        self.similarity_columns = {}
        # Default similarity function name.
        self.similarity = list(self.similarity_functions.keys())[0]

    def _get_similarity_columns(self, name):
        """Return the names of the extra similarity view columns of a similarity function."""
        return tuple(getattr(self, 'similarity_columns', {}).get(name, ()))

    def _set_supervisor(self):
        """Create the Supervisor instance."""
        # Load the new cluster id.
        new_cluster_id = self.context.load('new_cluster_id').get('new_cluster_id', None)

        # Cluster groups.
        cluster_groups = self.model.metadata.get('group', {})

        merge_propositions = self._load_merge_propositions()

        # The unit classifier adds its columns before the supervisor reads the metrics.
        self.unit_classifier = self._load_unit_classifier()
        label_suggestions = has_label_suggestion_result = None
        if self.unit_classifier is not None:
            self.cluster_metrics[SUGGESTION_COLUMN] = self.unit_classifier.suggested_group
            self.cluster_metrics[CONFIDENCE_COLUMN] = self.unit_classifier.confidence
            label_suggestions = self.unit_classifier.suggestion
            has_label_suggestion_result = self.unit_classifier.has_result

        # Sorter metrics are cluster metrics, not labels that new clusters would copy.
        cluster_labels = {
            name: values
            for name, values in self.model.metadata.items()
            if name not in self._sorter_metrics
            # A copy of cluster_info.tsv also has the metrics of the plugins.
            and not (name in self._exported_fields and name in self.cluster_metrics)
        }

        # The journal is connected before the supervisor exists: it has to see an action
        # before the supervisor's own handlers, which select other clusters after it.
        self._journal = self._create_journal()

        # Create the Supervisor instance.
        supervisor = Supervisor(
            spike_clusters=self.model.spike_clusters,
            cluster_groups=cluster_groups,
            cluster_metrics=self.cluster_metrics,
            cluster_labels=cluster_labels,
            similarity=self.similarity_functions[self.similarity],
            similarity_columns=self._get_similarity_columns(self.similarity),
            new_cluster_id=new_cluster_id,
            context=self.context,
            merge_propositions=merge_propositions,
            label_suggestions=label_suggestions,
            has_label_suggestion_result=has_label_suggestion_result,
            spike_waveforms=getattr(self, '_get_cluster_spike_waveforms', None),
            spike_features=getattr(self, '_get_cluster_spike_features', None),
        )
        if self.unit_classifier is not None:
            self.unit_classifier.attach(supervisor)
        if self._journal is not None:
            self._journal.attach(supervisor, **self._journal_context())
        # Connect the `save_clustering` event raised by the supervisor when saving
        # to the model's saving functions.
        connect(self.on_save_clustering, sender=supervisor)
        connect(self._on_curation_saved, event='curation_saved', sender=supervisor)
        if merge_propositions is not None:
            connect(
                self.on_save_proposition_reviews,
                event='save_proposition_reviews',
                sender=supervisor,
            )

        self.supervisor = supervisor
        # The numbers that the merge preview shows.
        supervisor.merge_preview.summary_function = MergeSummarizer(self)
        supervisor.merge_preview.enable_threading = self._enable_threading
        supervisor.unit_preview.enable_threading = self._enable_threading

    def _create_journal(self):
        """Return the recorder of the curation journal of this dataset, or None if no
        journal is kept. A failure only disables the journal."""
        previous = getattr(self, '_journal', None)
        if previous is not None:
            previous.close()
        if not self.enable_curation_journal:
            return None
        try:
            journal = CurationJournal(
                Path(self.dir_path) / JOURNAL_FILENAME, self._curation_session
            )
            return JournalRecorder(journal)
        except Exception as e:
            logger.warning('Curation journal disabled: %s', e)
            return None

    def _add_journal_note_action(self, gui):
        """Add the action that writes a note in the curation journal to the Edit menu."""
        journal = self._journal

        @self.supervisor.actions.add(name='add_curation_note')
        def add_curation_note(text=None):
            """Add a note on the last action to the curation journal: why it was made."""
            if text is None:  # pragma: no cover
                text, ok = input_dialog(
                    'Note on the last action', 'Why did you make the last action?'
                )
                if not ok:
                    return
            if journal.note(text) is None:
                gui.status_message = 'No note was added to the curation journal.'
            else:
                gui.status_message = 'Note added to the curation journal.'

    def _journal_context(self):
        """What the journal records of the dataset when a session starts."""
        context = {'dataset_path': str(self.dir_path)}
        # A save keeps the labels of the current clusters only: the journal keeps those of the
        # clusters that this session is about to merge or split.
        sorter_labels = self.model.metadata.get(SORTER_LABEL_FIELD)
        if sorter_labels:
            context['sorter_labels'] = sorter_labels
        try:
            unit_classifier = self.unit_classifier
            if unit_classifier is not None:
                context['dataset_id'] = unit_classifier.dataset_id
                context['classifier_model'] = unit_classifier.classifier.model_id
            else:
                # The same identifier as in the training data of the unit classifier.
                context['dataset_id'] = dataset_identity(self.model)
        except Exception:
            logger.debug('Curation journal: the dataset has no identifier.', exc_info=True)
        return context

    def _load_unit_classifier(self):
        """Return the unit classifier session of this dataset, or None if the classifier is
        not used. A failure only disables the classifier."""
        if not self.enable_unit_classifier:
            return None
        try:
            session, reason = load_unit_classifier_session(
                self.model,
                config_dir=self.config_dir,
                cache_dir=self.cache_dir,
                synchronous=not self._enable_threading,
            )
        except Exception as e:
            logger.warning('Unit classifier disabled: %s', e)
            return None
        if session is None:
            # Not having trained a model is the normal case and needs no message.
            level = logging.WARNING if has_unit_classifier(self.config_dir) else logging.DEBUG
            logger.log(level, 'Unit classifier not used: %s.', reason)
            return None
        taken = {SUGGESTION_COLUMN, CONFIDENCE_COLUMN} & set(self.cluster_metrics)
        if taken:
            logger.warning(
                'Unit classifier disabled: there is already a column named `%s`.',
                sorted(taken)[0],
            )
            return None
        logger.info(
            'Unit classifier: suggesting groups with model %s.', session.classifier.model_id
        )
        return session

    def _load_merge_propositions(self):
        """Load optional AIND/SI merge propositions for supported applications."""
        self._merge_proposition_sha256 = None
        if not self.enable_merge_propositions:
            return None
        try:
            documents = load_proposition_documents(self.dir_path)
        except (OSError, ValueError) as e:
            logger.warning('Merge Propositions disabled: %s', e)
            return None
        if documents.curation is None:
            if documents.review is not None:
                logger.warning('Ignoring curation_review.json because curation.json is absent.')
            return None
        try:
            catalog = decode_curation_mapping(documents.curation)
        except (TypeError, ValueError) as e:
            logger.warning('Merge Propositions disabled: %s', e)
            return None
        self._merge_proposition_sha256 = documents.curation_sha256
        reviews = {}
        if documents.review is not None:
            try:
                source, reviews = decode_review_mapping(documents.review)
            except (TypeError, ValueError) as e:
                logger.warning('Merge Propositions disabled: invalid curation_review.json: %s', e)
                return None
            else:
                review_hash = source.get('sha256')
                if review_hash and review_hash != documents.curation_sha256:
                    logger.warning(
                        'curation.json changed since its reviews were saved; matching '
                        'proposition decisions were retained and unmatched reviews are orphaned.'
                    )
        # Supervisor projects live unit IDs from its clustering index. Avoid a
        # second full-array scan of spike_clusters while loading this catalog.
        catalog = MergePropositionCatalog(
            catalog.source_unit_ids,
            catalog.entries,
            reviews=reviews,
            source_mapping=catalog.source_mapping,
        )
        return MergePropositionController(catalog)

    def _set_selector(self):
        """Set the Selector instance."""

        def spikes_per_cluster(cluster_id):
            return self.supervisor.clustering.spikes_per_cluster.get(
                cluster_id, np.array([], dtype=np.int64)
            )

        try:
            chunk_bounds = self.model.traces.chunk_bounds
        except AttributeError:
            chunk_bounds = [0.0, self.model.spike_samples[-1] + 1]

        selector_kwargs = {
            'get_spikes_per_cluster': spikes_per_cluster,
            # NOTE: chunk_bounds is in samples, not seconds.
            'spike_times': self.model.spike_samples,
            'chunk_bounds': chunk_bounds,
            'n_chunks_kept': self.n_chunks_kept,
        }
        # phylib 2.7 does not yet expose this optimization hint. See the release
        # TODO in `_select_spikes_evenly()`.
        if 'spikes_are_disjoint' in inspect.signature(SpikeSelector).parameters:
            selector_kwargs['spikes_are_disjoint'] = True
        self.selector = SpikeSelector(**selector_kwargs)

    def _cache_methods(self):
        """Cache methods as specified in `self._memcached` and `self._cached`."""
        # Environment variable that can be used to disable the cache.
        if not os.environ.get('PHY_DISABLE_CACHE', False):
            memcached = _concatenate_parents_attributes(self.__class__, '_memcached')
            cached = _concatenate_parents_attributes(self.__class__, '_cached')
            uncached = {name: getattr(self, name) for name in (*memcached, *cached)}
            _cache_methods(self, memcached, cached)
            for name, f in uncached.items():
                setattr(self, name, self._uncached_in_merge_preview(getattr(self, name), f))

    def _uncached_in_merge_preview(self, cached, uncached):
        """Return a function calling `cached`, or `uncached` when the result must not be cached.

        The cached methods take cluster ids, and a cluster id must always designate the same
        spikes. A merge preview gives the selected clusters the next new cluster id, and hides
        them, only until it ends, and a view may still ask for that cluster just after. Nothing
        is cached for a cluster id that no action has created yet, since the first action that
        creates it may give it other spikes, nor for a cluster that a preview hides. The other
        clusters are unchanged and keep their cache: views that go through every cluster, such
        as the background of the Amplitude View, stay fast.

        """

        def _is_excluded(value, new_cluster_id, hidden):
            if isinstance(value, (list, tuple)):
                return any(_is_excluded(v, new_cluster_id, hidden) for v in value)
            return isinstance(value, Integral) and (value >= new_cluster_id or value in hidden)

        @wraps(uncached)
        def f(*args, **kwargs):
            clustering = getattr(getattr(self, 'supervisor', None), 'clustering', None)
            if clustering is not None:
                preview = clustering.merge_preview
                hidden = preview.cluster_ids if preview is not None else ()
                # Spike ids are arrays: only cluster ids are compared to the new cluster id.
                new_cluster_id = clustering.new_cluster_id()
                values = (*args[:1], *(kwargs.get(k) for k in _CLUSTER_ID_ARGUMENTS))
                if any(_is_excluded(v, new_cluster_id, hidden) for v in values):
                    return uncached(*args, **kwargs)
            return cached(*args, **kwargs)

        return f

    def _displayed_clusters(self, cluster_ids):
        """Replace some clusters by those that the views show during a preview: the merged cluster,
        or the units that the seeds of the Feature View propose.

        During the preview, `supervisor.selected` still lists the selected clusters. Those of a
        merge preview have no spikes.

        """
        return self.supervisor.clustering.displayed_clusters(cluster_ids)

    def _displayed_cluster_of_spike(self, spike_id):
        """Return the cluster of a spike in the views, which may be a unit of a preview."""
        return int(self.supervisor.clustering.displayed_spike_clusters([spike_id])[0])

    def _other_clusters(self, cluster_id, cluster_ids):
        """Return some clusters to compare a cluster with. For a unit that the seeds of the
        Feature View propose, they include the other units instead of the clusters that these come
        from, which have the same spikes."""
        units = self.supervisor.clustering.unit_preview
        if units is None or cluster_id not in units.to:
            return cluster_ids
        return self._displayed_clusters(cluster_ids)

    def _without_proposed_units(self, cluster_ids):
        """Remove the units that the seeds of the Feature View propose from some clusters to
        select, and tell the user that they do not exist yet."""
        units = self.supervisor.clustering.unit_preview
        proposed = [c for c in cluster_ids if units is not None and c in units.to]
        if proposed:
            logger.warning(
                'Cluster %s is a preview: split the selected clusters first.',
                ', '.join(map(str, proposed)),
            )
        return [c for c in cluster_ids if c not in proposed]

    def _existing_clusters(self, cluster_ids):
        """Replace the merged cluster that a merge preview shows, which cannot be selected, by
        the clusters that it hides."""
        preview = self.supervisor.clustering.merge_preview
        if preview is None:
            return list(cluster_ids)
        out = []
        for c in cluster_ids:
            out.extend(preview.cluster_ids if c == preview.to else [c])
        return out

    def _get_channel_labels(self, channel_ids=None):
        """Return the labels of a list of channels."""
        if channel_ids is None:
            channel_ids = np.arange(self.model.n_channels)
        if hasattr(self.model, 'channel_mapping') and getattr(
            self.model, 'show_mapped_channels', self.default_show_mapped_channels
        ):
            channel_labels = self.model.channel_mapping[channel_ids]
        else:
            channel_labels = channel_ids
        return [f'{ch}' for ch in channel_labels]

    # Internal view methods
    # -------------------------------------------------------------------------

    def _attach_global_view(self, view):
        """Attach a view deriving from BaseGlobalView.

        Make the view react to select, cluster, sort, filter events, color mapping, and make
        sure the view is populated at GUI startup, and when the view is added later.

        """

        # Async caller to avoid blocking cluster view loading when updating the view.
        # NOTE: it needs to be set as a property so as not to be garbage collected, leading
        # to Qt C++ segfaults.
        self._async_callers[view] = ac = AsyncCaller(delay=0)

        def resort(is_async=True, up=None):
            """Replot the view."""

            # Since we use the cluster ids in the order they appear in the cluster view, we
            # need to make sure that the cluster view is fully loaded.
            if not self.supervisor.cluster_view.is_ready():
                return

            def _update_plot():
                # The call to all_cluster_ids blocks until the cluster view JavaScript returns
                # the cluster ids.
                view.set_cluster_ids(self.supervisor.shown_cluster_ids)
                # Replot the view entirely.
                view.plot()

            if is_async:
                ac.set(_update_plot)
            else:
                # NOTE: we need to disable async after a clustering action, so that
                # the view needs to be properly updated *before* the newly created clusters
                # are selected.
                _update_plot()

        @connect(sender=self.supervisor.cluster_view)
        def on_table_sort(sender, cluster_ids):
            """Update the order of the clusters when the sort is changed in the cluster view."""
            if not view.auto_update or cluster_ids is None or not len(cluster_ids):
                return
            view.update_cluster_sort(cluster_ids)

        @connect(sender=self.supervisor.cluster_view)
        def on_table_filter(sender, cluster_ids):
            """Update the order of the clusters when a filtering is applied on the cluster view."""
            if not view.auto_update or cluster_ids is None or not len(cluster_ids):
                return
            view.set_cluster_ids(cluster_ids)
            view.plot()

        @connect(sender=self.supervisor)
        def on_cluster(sender, up):
            """Update the view after a clustering action."""
            if up.added:
                view.set_spike_clusters(self.supervisor.clustering.spike_clusters)
                if view.auto_update:
                    resort(is_async=False, up=up)

        connect(view.on_select)

        @connect(sender=view)
        def on_view_attached(view_, gui):
            # Populate the view when it is added to the GUI.
            resort()

        @connect(sender=self.supervisor.cluster_view)
        def on_ready(sender):
            """Populate the view at startup, as soon as the cluster view has been loaded."""
            resort()

        @connect(sender=view)
        def on_close_view(view_, gui):
            """Unconnect all events when closing the view."""
            unconnect(on_table_sort)
            unconnect(on_table_filter)
            unconnect(on_cluster)
            unconnect(view.on_select)
            unconnect(on_view_attached)
            unconnect(on_ready)

    # Saving methods
    # -------------------------------------------------------------------------

    def _on_curation_saved(self, sender):
        saved = _append_curation_save(self.dir_path, self._curation_session)
        unit_classifier = getattr(self, 'unit_classifier', None)
        if unit_classifier is not None:
            # The curation is saved at this point: the classifier cannot make the save fail.
            try:
                unit_classifier.save_training_entry()
            except Exception:
                logger.warning(
                    'Unit classifier: could not add this dataset to the training data.',
                    exc_info=True,
                )
        if getattr(self, '_labdb', None) is not None:
            # Only queues the save: the lab database is told off this thread, and nothing
            # about it can make the save fail.
            try:
                self._labdb.saved(saved, self._curation_session)
            except Exception:
                logger.warning('Lab database: the save could not be queued.', exc_info=True)

    @_writes_saved_files
    def on_save_clustering(self, sender, spike_clusters, groups, *labels):
        """Save the modified data.

        The cluster assignments and the labels go together: if one of these files cannot be
        written, all of them keep their previous contents. phylib replaces every file at once, so
        that none of them is ever half written. A label that no file can contain does not prevent
        the others from being saved: it is reported after them.

        """
        metadata, problems = [], []
        for name, values in labels:
            values = {c: value for c, value in values.items() if value is not None}
            error = _label_file_error(name, values)
            if error is None:
                metadata.append((name, values))
            elif values:
                problems.append(f'the label `{name}` is not, because {error}')
        # Save the sorter metrics of the current clusters, including recomputed values.
        cluster_ids = self.supervisor.clustering.cluster_ids
        for name in self._sorter_metrics:
            try:
                metadata.append((name, {c: self.cluster_metrics[name](c) for c in cluster_ids}))
            except Exception as e:
                logger.debug('Could not compute `%s`:', name, exc_info=True)
                problems.append(f'the metric `{name}` is not, because it cannot be computed: {e}')
        dir_path = Path(getattr(self.model, 'dir_path', None) or self.dir_path)
        paths = [dir_path / f'cluster_{name}.tsv' for name, _ in metadata]
        with _restore_files_on_error(paths, self.cache_dir):
            # Save cluster metadata.
            for name, values in metadata:
                self.model.save_metadata(name, values)
            # Save the clusters last: this large file needs no copy, since nothing that could fail
            # comes after it.
            self.model.save_spike_clusters(spike_clusters)
        try:
            self._save_cluster_info()
        except Exception as e:
            logger.debug('Could not write `cluster_info.tsv`:', exc_info=True)
            problems.append(f'their export `cluster_info.tsv` is not: {e}')
        if problems:
            raise OSError('the clusters and their labels are saved, but ' + '; '.join(problems))

    @_writes_saved_files
    def on_save_proposition_reviews(self, sender, mapping):
        """Atomically save phy-owned review state after cluster assignments.

        Return False, without saving it, if `curation.json` has changed since it was loaded.

        """
        mapping = dict(mapping)
        source = dict(mapping.get('source', {}))
        source['filename'] = 'curation.json'
        if self._merge_proposition_sha256 is not None:
            source['sha256'] = self._merge_proposition_sha256
        mapping['source'] = source
        try:
            write_review_document(
                self.dir_path,
                mapping,
                expected_curation_sha256=self._merge_proposition_sha256,
            )
        except PropositionSourceChangedError as e:
            # No later save of this session can succeed. The clusters are saved by now: the
            # supervisor has to record this save.
            logger.warning('%s', e)
            return False

    def _save_cluster_info(self):
        """Save all the contents of the cluster view into `cluster_info.tsv`."""
        # HACK: rename id to cluster_id for consistency in the cluster_info.tsv file.
        cluster_info = self.supervisor.cluster_info.copy()
        for d in cluster_info:
            d['cluster_id'] = d.pop('id')
        write_tsv(
            self.dir_path / 'cluster_info.tsv',
            cluster_info,
            first_field='cluster_id',
            exclude_fields=('is_masked',),
            n_significant_figures=8,
        )

    # Model methods
    # -------------------------------------------------------------------------
    # These functions are defined here rather in the model, because they depend on the updated
    # spike-cluster assignments that change during manual clustering, whereas the model only
    # has initial spike-cluster assignments.

    def get_mean_firing_rate(self, cluster_id):
        """Return the mean firing rate of a cluster."""
        return self.supervisor.n_spikes(cluster_id) / max(1, self.model.duration)

    def get_best_channel(self, cluster_id):
        """Return the best channel id of a given cluster. This is the first channel returned
        by `get_best_channels()`."""
        channel_ids = self.get_best_channels(cluster_id)
        assert channel_ids is not None and len(channel_ids)
        return channel_ids[0]

    def get_best_channel_label(self, cluster_id):
        """Return the channel label of the best channel, for display in the cluster view."""
        return self._get_channel_labels([self.get_best_channel(cluster_id)])[0]

    def get_best_channels(self, cluster_id):  # pragma: no cover
        """Return the best channels of a given cluster. To be overridden."""
        logger.warning(
            'This method should be overridden and return a non-empty list of best channels.'
        )
        return []

    def get_channel_amplitudes(self, cluster_id):  # pragma: no cover
        """Return the best channels of a given cluster along with their relative amplitudes.
        To be overridden."""
        logger.warning('This method should be overridden.')
        return []

    def get_channel_shank(self, cluster_id):
        """Return the shank of a cluster's best channel, if the channel_shanks array is available."""
        best_channel_id = self.get_best_channel(cluster_id)
        return self.model.channel_shanks[best_channel_id]

    def get_probe_depth(self, cluster_id):
        """Return the depth of a cluster."""
        channel_id = self.get_best_channel(cluster_id)
        return 0 if channel_id is None else self.model.channel_positions[channel_id, 1]

    def get_clusters_on_channel(self, channel_id):
        """Return all clusters which have the specified channel among their best channels."""
        return [
            cluster_id
            for cluster_id in self.supervisor.clustering.cluster_ids
            if channel_id in self.get_best_channels(cluster_id)
        ]

    # Default similarity functions
    # -------------------------------------------------------------------------

    def peak_channel_similarity(self, cluster_id):
        """Return the list of similar clusters to a given cluster, just on the basis of the
        peak channel.

        Parameters
        ----------
        cluster_id : int

        Returns
        -------
        similarities : list
            List of tuples `(other_cluster_id, similarity_value)` sorted by decreasing
            similarity value.

        """
        ch = self.get_best_channel(cluster_id)
        return [
            (other, 1.0)
            for other in self.supervisor.clustering.cluster_ids
            if ch in self.get_best_channels(other)
        ]

    # Similarities between given clusters
    # -------------------------------------------------------------------------

    def _get_pair_similarity_function(self, function):
        """Return a function `(cluster_id, other_cluster_id) => similarity` computing what a
        similarity function computes, for any pair of clusters, or None."""
        return None

    def _get_pair_text_function(self, function):
        """Return a function `(cluster_id, other_cluster_id) => value` giving the number that the
        similarity matrix view shows for a pair instead of its similarity, or None."""
        return None

    def get_pairwise_similarities(self, cluster_ids, name=None):
        """Return the similarities between some clusters, with a similarity function.

        The built-in similarity functions compare every pair, however far apart. Another
        similarity function gives a pair a value only if it lists the second cluster among the
        clusters similar to the first one.

        Parameters
        ----------
        cluster_ids : list
        name : str (optional)
            A key of `similarity_functions`. By default, the current similarity function.

        Returns
        -------
        similarities : Bunch
            `name`, the name of the similarity function, and `values`, an array of shape
            `(n_clusters, n_clusters)`: the similarity of the cluster of the column to the
            cluster of the row. NaN on the diagonal and for pairs without a value.

        """
        name = name or self.similarity
        function = self.similarity_functions[name]
        pair_similarity = self._get_pair_similarity_function(function)
        values = np.full((len(cluster_ids), len(cluster_ids)), np.nan)
        for i, cluster_id in enumerate(cluster_ids):
            if pair_similarity is None:
                similar = {c[0]: c[1] for c in function(cluster_id) or ()}
            for j, other in enumerate(cluster_ids):
                if i == j:
                    continue
                if pair_similarity is None:
                    value = similar.get(other)
                else:
                    value = pair_similarity(cluster_id, other)
                if value is not None:
                    values[i, j] = value
        return Bunch(name=name, values=values)

    def _get_cluster_shank(self, cluster_id):
        """Return `(probe, shank)`, or `(shank,)`, of the best channel of a cluster."""
        channel_id = self.get_best_channel(cluster_id)
        shank = int(self.model.channel_shanks[channel_id])
        probes = getattr(self.model, 'channel_probes', None)
        if probes is None or len(np.unique(probes)) < 2:
            return (shank,)
        return (int(probes[channel_id]), shank)

    def _get_matrix_similarity_names(self):
        """Return the names of the similarity functions that the similarity matrix view offers.

        The peak channel similarity gives 1 to every cluster that it lists, so a matrix of it
        does not compare the clusters. It is used only when there is no other function, as in
        controllers without templates.

        """
        names = [name for name in self.similarity_functions if name != 'peak_channel']
        return names or list(self.similarity_functions)

    def _get_matrix_similarities(self, cluster_ids, name=None):
        """Return the similarities that the similarity matrix view shows: by default, those of
        the current similarity function, or of the first one that the view offers. `shown` holds
        the numbers to show in the cells, when they are not the similarities."""
        name = name or self.similarity
        names = self._get_matrix_similarity_names()
        name = name if name in names else names[0]
        b = self.get_pairwise_similarities(cluster_ids, name=name)
        pair_text = self._get_pair_text_function(self.similarity_functions[name])
        if pair_text is not None:
            b.shown = np.full(b.values.shape, np.nan)
            for i, j in np.argwhere(np.isfinite(b.values)):
                b.shown[i, j] = pair_text(cluster_ids[i], cluster_ids[j])
        return b

    def create_similarity_matrix_view(self):
        """Create a view of the similarities between the selected clusters."""
        cluster_shank = None
        if getattr(self.model, 'channel_shanks', None) is not None:
            cluster_shank = self._get_cluster_shank
        view = SimilarityMatrixView(
            similarities=self._get_matrix_similarities,
            cluster_shank=cluster_shank,
            similarity_names=self._get_matrix_similarity_names,
        )

        def highlight_rows(cluster_ids):
            for table in (self.supervisor.cluster_view, self.supervisor.similarity_view):
                table.set_highlighted_ids(cluster_ids)

        @connect(sender=view)
        def on_highlight_clusters(sender, cluster_ids=()):
            highlight_rows(cluster_ids)

        @connect(sender=view)
        def on_close_view(view_, gui):
            highlight_rows(())
            unconnect(on_highlight_clusters)
            unconnect(on_close_view)

        return view

    # Public spike methods
    # -------------------------------------------------------------------------

    def get_spike_ids(self, cluster_id, n=None, **kwargs):
        """Return part or all of spike ids belonging to a given cluster."""
        return self.selector(n, [cluster_id], **kwargs)

    def get_spike_times(self, cluster_id, n=None):
        """Return the spike times of spikes returned by `get_spike_ids(cluster_id, n)`."""
        if n is None:
            spike_ids = self.supervisor.clustering.spikes_per_cluster.get(
                cluster_id, np.array([], dtype=np.int64)
            )
        else:
            spike_ids = self.get_spike_ids(cluster_id, n=n)
        return self.model.spike_times[spike_ids]

    def get_background_spike_ids(self, n=None):
        """Return regularly spaced spikes."""
        ns = len(self.model.spike_times)
        k = max(1, ns // n) if n is not None else 1
        return np.arange(0, ns, k)

    # Amplitudes
    # -------------------------------------------------------------------------

    def _get_spike_times_reordered(self, spike_ids):
        """Get spike times, reordered if needed."""
        spike_times = self.model.spike_times
        if (
            self.selection.get('do_reorder', None)
            and getattr(self.model, 'spike_times_reordered', None) is not None
        ):
            spike_times = self.model.spike_times_reordered
        spike_times = spike_times[spike_ids]
        return spike_times

    def _get_amplitude_functions(self):
        """Return a dictionary mapping amplitude names to corresponding methods."""
        # Concatenation of all _amplitude_functions attributes in the class hierarchy.
        amplitude_functions = _concatenate_parents_attributes(
            self.__class__, '_amplitude_functions'
        )
        return {name: getattr(self, method) for name, method in amplitude_functions}

    def _get_amplitude_spike_ids(self, cluster_id, load_all=False):
        """Return the spike ids for the amplitude view."""
        n = self.n_spikes_amplitudes if not load_all else None
        return self.get_spike_ids(cluster_id, n=n)

    def _get_background_amplitude_spike_ids(
        self, cluster_ids, n=None, subset_spikes=None, subset_chunks=False
    ):
        """Return a stable, stratified background selection for the amplitude view.

        Unlike :class:`~phylib.io.array.SpikeSelector`, whose ``n`` applies to
        *each* cluster, ``n`` here is a total display budget.  Keeping a small,
        evenly spaced sample from every cluster gives the background temporal
        coverage without making its size grow with the number of clusters.
        """
        if n is None:
            return self.selector(
                None,
                cluster_ids,
                subset_spikes=subset_spikes,
                subset_chunks=subset_chunks,
            )
        if not cluster_ids or n <= 0:
            return np.array([], dtype=np.int64)

        # The usual template/feature path reads the live cluster arrays directly:
        # calling ``selector(None, ...)`` would flatten and copy every cluster
        # before the small display sample is taken.  Raw amplitudes retain the
        # selector path so its chunk and waveform-subset filtering is unchanged.
        if subset_spikes is None and not subset_chunks:
            spikes_per_cluster = self.supervisor.clustering.spikes_per_cluster
            eligible = [
                spikes_per_cluster.get(cluster_id, np.array([], dtype=np.int64))
                for cluster_id in cluster_ids
            ]
        else:
            eligible = [
                self.selector(
                    None,
                    [cluster_id],
                    subset_spikes=subset_spikes,
                    subset_chunks=subset_chunks,
                )
                for cluster_id in cluster_ids
            ]

        # Allocate the fixed budget evenly, redistributing shares that small
        # or empty clusters cannot use.  The order is stable across refreshes.
        allocated = _allocate_spike_counts(
            [len(spike_ids) for spike_ids in eligible],
            total=n,
        )

        out = [
            _sample_spikes_evenly(spike_ids, n_cluster)
            for spike_ids, n_cluster in zip(eligible, allocated)
            if n_cluster
        ]
        if not out:
            return np.array([], dtype=np.int64)
        return np.sort(np.concatenate(out)).astype(np.int64, copy=False)

    def _get_stable_amplitude_spike_ids(
        self, cluster_id, n, subset_spikes=None, subset_chunks=False
    ):
        """Return a stable display sample from one cluster."""
        if subset_spikes is None and not subset_chunks:
            spike_ids = self.supervisor.clustering.spikes_per_cluster.get(
                cluster_id, np.array([], dtype=np.int64)
            )
        else:
            spike_ids = self.selector(
                None,
                [cluster_id],
                subset_spikes=subset_spikes,
                subset_chunks=subset_chunks,
            )
        if n is None:
            return spike_ids
        return _sample_spikes_evenly(spike_ids, n)

    def _amplitude_getter(self, cluster_ids, name=None, load_all=False, for_split=False):
        """Return the data requested by the amplitude view, which depends on the
        type of amplitude.

        Parameters
        ----------
        cluster_ids : list
            List of clusters.
        name : str
            Amplitude name, see `self._amplitude_functions`.
        load_all : boolean
            Whether to load all spikes from the requested clusters, or a subselection just
            for display.

        """
        out = []
        n = self.n_spikes_amplitudes if not load_all else None
        selected_cluster_ids = [cluster_id for cluster_id in cluster_ids if cluster_id is not None]
        if load_all:
            selected_counts = {}
        else:
            spikes_per_cluster = self.supervisor.clustering.spikes_per_cluster
            allocated = _allocate_spike_counts(
                [
                    len(spikes_per_cluster.get(cluster_id, ()))
                    for cluster_id in selected_cluster_ids
                ],
                per_cluster=n,
                total=self.n_spikes_amplitudes_total,
            )
            selected_counts = dict(zip(selected_cluster_ids, allocated))
        # Find the first cluster, used to determine the best channels.
        first_cluster = next(cluster_id for cluster_id in cluster_ids if cluster_id is not None)
        # Best channels of the first cluster.
        channel_ids = self.get_best_channels(first_cluster)
        # Best channel of the first cluster.
        channel_id = channel_ids[0]
        # All clusters appearing on the first cluster's peak channel.
        other_clusters = self.get_clusters_on_channel(channel_id)
        # Remove selected clusters from other_clusters to prevent them from being included
        #  in both the grey dots and grey histogram
        other_clusters = self._other_clusters(first_cluster, other_clusters)
        other_clusters = [e for e in other_clusters if e not in cluster_ids]
        # Take spikes from the waveform selection if we're loading the raw amplitudes,
        # or by minimizing the number of chunks to load if fetching waveforms directly
        # from the raw data.
        # Otherwise we load the spikes randomly from the whole dataset.
        subset_chunks = subset_spikes = None
        if name == 'raw':
            if self.model.spike_waveforms is not None:
                subset_spikes = self.model.spike_waveforms.spike_ids
            else:
                subset_chunks = True
        # Go through each cluster in order to select spikes from each.
        n_unavailable = 0
        for cluster_id in cluster_ids:
            if cluster_id is not None:
                n_cluster = selected_counts.get(cluster_id, n)
                # Cluster spikes.
                if name == 'raw':
                    spike_ids = self.get_spike_ids(
                        cluster_id,
                        n=n_cluster,
                        subset_spikes=subset_spikes,
                        subset_chunks=subset_chunks,
                    )
                else:
                    spike_ids = self._get_stable_amplitude_spike_ids(cluster_id, n_cluster)
            else:
                # Background spikes.
                spike_ids = self._get_background_amplitude_spike_ids(
                    other_clusters,
                    self.n_spikes_amplitudes_background if not load_all else None,
                    subset_spikes=subset_spikes,
                    subset_chunks=subset_chunks,
                )
            # A threshold split consumes only spike ids and amplitudes. Avoid
            # gathering the full spike-time array for this all-spikes request.
            spike_times = None if for_split else self._get_spike_times_reordered(spike_ids)
            amplitudes = self._resolve_spike_amplitudes(spike_ids, name, first_cluster)
            if amplitudes is None:
                # The view tells the clusters apart by their position in the list: leaving one out
                # would show the spikes of the next ones as those of another cluster.
                n_unavailable += 1
                spike_ids, amplitudes = spike_ids[:0], np.zeros(0)
                spike_times = None if for_split else spike_times[:0]
            assert amplitudes.shape == spike_ids.shape
            if spike_times is not None:
                assert spike_times.shape == spike_ids.shape
            out.append(
                Bunch(
                    amplitudes=amplitudes,
                    spike_ids=spike_ids,
                    spike_times=spike_times,
                )
            )
        # No amplitude of this type in the dataset.
        return out if n_unavailable < len(out) else []

    def _resolve_spike_amplitudes(self, spike_ids, name, first_cluster):
        """Evaluate one amplitude type in the canonical amplitude-view context."""
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        channel_ids = self.get_best_channels(first_cluster)
        channel_id = channel_ids[0]
        if name in ('feature', 'raw'):
            selected = self.selection.get('channel_id', None)
            if selected is not None:
                channel_id = selected
            elif name == 'feature' and self.model.features is not None:
                # The best channel may have no features for this cluster.
                channel_id = self._get_best_feature_channel(first_cluster)
        return self._get_amplitude_functions()[name](
            spike_ids,
            channel_ids=channel_ids,
            channel_id=channel_id,
            pc=self.selection.get('feature_pc', None),
            first_cluster=first_cluster,
        )

    def create_amplitude_view(self):
        """Create the amplitude view."""
        amplitudes_dict = {
            name: partial(self._amplitude_getter, name=name)
            for name in sorted(self._get_amplitude_functions())
        }
        split_amplitudes_dict = {
            name: partial(self._amplitude_getter, name=name, for_split=True)
            for name in sorted(self._get_amplitude_functions())
        }
        if not amplitudes_dict:
            return
        # NOTE: we disable raw amplitudes for now as they're either too slow to load,
        # or they're loaded from a small part of the dataset which is not very useful.
        if len(amplitudes_dict) > 1 and 'raw' in amplitudes_dict:
            del amplitudes_dict['raw']

        def split_is_eligible():
            state = self.supervisor.selection.state
            return (
                len(self.supervisor.selected) == 1
                and not state.is_merge_mode
                and view.amplitudes_type != 'raw'
            )

        def spike_amplitudes(spike_ids, amplitudes_type):
            """Return the times and amplitudes of any spikes as the view shows them, to place
            the spikes shown in other views in the lasso preview."""
            # Raw amplitudes would load the raw data of every spike.
            if amplitudes_type == 'raw' or not len(view.cluster_ids):
                return None
            spike_ids = np.asarray(spike_ids, dtype=np.int64)
            amplitudes = self._resolve_spike_amplitudes(
                spike_ids, amplitudes_type, view.cluster_ids[0]
            )
            if amplitudes is None:
                return None
            return Bunch(
                spike_times=self._get_spike_times_reordered(spike_ids), amplitudes=amplitudes
            )

        view = AmplitudeView(
            amplitudes=amplitudes_dict,
            amplitudes_type=None,  # TODO: GUI state
            duration=self.model.duration,
            split_is_eligible=split_is_eligible,
            split_amplitudes=split_amplitudes_dict,
            split_spike_ids_unique=True,
            spike_amplitudes=spike_amplitudes,
        )
        view._controller = self
        # Only GUIs that load spike waveforms (WaveformMixin) show them in a popup.
        view.hover_waveform = getattr(self, '_get_hover_spike_waveform', None)

        @connect
        def on_toggle_spike_reorder(sender, do_reorder):
            """Called when spike reordering is toggled."""
            self.selection.do_reorder = do_reorder
            view.plot()

        @connect
        def on_selected_channel_changed(sender):
            """Called when a channel is selected in the waveform view."""
            # Do nothing if the displayed amplitude does not depend on the channel.
            if view.amplitudes_type not in ('feature', 'raw'):
                return
            view.clear_amplitude_split_threshold()
            # Otherwise, replot the amplitude view, which will use
            # Selection.selected_channel_id to use the requested channel in the computation of
            # the amplitudes.
            view.plot()

        @connect(sender=self.supervisor)
        def on_select(sender, cluster_ids, update_views=True):
            # A channel or feature dimension clicked in the waveform or feature view applies
            # to the selection it was clicked for, as the feature view's clicked channels do.
            # A new selection starts again on the best channel of its first cluster: another
            # cluster may have no features on the clicked channel, which would show as zero
            # amplitudes. This handler is connected before the view's own, so the view and a
            # threshold split both read the new channel.
            if update_views:
                self.selection.pop('channel_id', None)
                self.selection.pop('feature_pc', None)
            if not split_is_eligible():
                view.clear_amplitude_split_threshold()

        @connect(sender=self.supervisor)
        def on_cluster(sender, up):
            view.clear_amplitude_split_threshold()

        @connect
        def on_time_range_selected(sender, interval):
            # Show the time range in the amplitude view.
            view.show_time_range(interval)

        @connect(sender=view)
        def on_view_attached(view_, gui):
            def edit_view_settings():
                """Edit amplitude sampling and performance settings."""
                values = view_settings_dialog(
                    'Amplitude view settings',
                    _spike_budget_fields(
                        self.n_spikes_amplitudes,
                        self.n_spikes_amplitudes_total,
                        view.max_n_clusters,
                        background=self.n_spikes_amplitudes_background,
                    ),
                    parent=gui,
                )
                if values is None:
                    return
                self.n_spikes_amplitudes, self.n_spikes_amplitudes_total = _spike_budget_values(
                    values
                )
                self.n_spikes_amplitudes_background = values['background']
                view.plot()

            view.actions.add(
                edit_view_settings,
                name='View settings',
                show_shortcut=False,
                icon='f013',
                tooltip='View settings…',
                button_order=1,
            )

        @connect(sender=view)
        def on_close_view(view_, gui):
            view.clear_amplitude_split_threshold()
            unconnect(on_toggle_spike_reorder)
            unconnect(on_selected_channel_changed)
            unconnect(on_select)
            unconnect(on_cluster)
            unconnect(on_time_range_selected)
            unconnect(on_view_attached)

        return view

    # Missed spikes view
    # -------------------------------------------------------------------------

    def _get_missed_spikes_amplitudes(self, cluster_id, name=None):
        """Return an evenly spaced sample of `n_spikes_detection` spikes of a cluster, their
        amplitudes of a given type, and the number of spikes of the cluster."""
        spike_ids = self._get_stable_amplitude_spike_ids(cluster_id, self.n_spikes_detection)
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        amplitudes = self._resolve_spike_amplitudes(spike_ids, name, cluster_id)
        n_spikes = len(self.supervisor.clustering.spikes_per_cluster.get(cluster_id, ()))
        return Bunch(spike_ids=spike_ids, amplitudes=amplitudes, n_spikes=n_spikes)

    def create_missed_spikes_view(self):
        """Create the view estimating the spikes that the detection threshold missed."""
        # Raw amplitudes would load the raw data of every sampled spike.
        names = [name for name in sorted(self._get_amplitude_functions()) if name != 'raw']
        if not names:
            return
        amplitudes = {
            name: partial(self._get_missed_spikes_amplitudes, name=name) for name in names
        }

        def spike_amplitudes(spike_ids, amplitudes_type, cluster_id):
            """The amplitudes of any spikes as the Amplitude View shows them with this cluster
            selected, to preview its threshold."""
            if amplitudes_type not in names:
                return None
            return self._resolve_spike_amplitudes(spike_ids, amplitudes_type, cluster_id)

        view = MissedSpikesView(
            amplitudes=amplitudes,
            amplitudes_type='template' if 'template' in names else names[0],
            spike_amplitudes=spike_amplitudes,
        )

        @connect
        def on_selected_channel_changed(sender):
            # Feature amplitudes depend on the channel clicked in the waveform view.
            if view.amplitudes_type == 'feature':
                view.plot()

        @connect
        def on_selected_feature_changed(sender):
            # They also depend on the channel and component clicked in the feature view.
            on_selected_channel_changed(sender)

        @connect(sender=view)
        def on_close_view(view_, gui):
            unconnect(on_selected_channel_changed)
            unconnect(on_selected_feature_changed)
            unconnect(on_close_view)

        return view

    # Cluster scatter view
    # -------------------------------------------------------------------------

    def _get_hover_cluster_waveform(self, cluster_id):
        """Return the templates of a cluster, or else its mean waveform, for the Cluster
        Scatter View popup. Return None when the GUI has neither."""
        functions = dict(_concatenate_parents_attributes(self.__class__, '_waveform_functions'))
        for name, label in (('templates', 'template'), ('mean_waveforms', 'mean waveform')):
            if name in functions:
                bunch = getattr(self, functions[name])(cluster_id)
                if bunch is None or bunch.get('data', None) is None:
                    return None
                bunch.label = label
                return bunch
        return None

    def create_cluster_scatter_view(self):
        """Create a cluster scatter view."""
        view = ClusterScatterView(
            cluster_ids=self.supervisor.clustering.cluster_ids,
            cluster_info=self.supervisor.get_cluster_info,
            # bindings={'x_axis': 'amp', 'y_axis': 'depth', 'size': 'fr'},
        )
        functions = dict(_concatenate_parents_attributes(self.__class__, '_waveform_functions'))
        if 'templates' in functions or 'mean_waveforms' in functions:
            view.hover_waveform = self._get_hover_cluster_waveform

        # The view shows the clusters of the cluster view, not all of them after an action.
        view.follow_cluster_events = False

        def _update():
            # The cluster view can already have a filter, for example that of the view layout.
            # NOTE: `supervisor.shown_cluster_ids` would run the event loop here, and the cluster
            # view would become ready before the GUI is created.
            shown = self.supervisor.cluster_view.get_ids()
            view.set_cluster_ids(
                np.sort(shown) if len(shown) else self.supervisor.clustering.cluster_ids
            )
            view.plot()

        @connect(sender=self.supervisor.cluster_view)
        def on_table_filter(sender, cluster_ids):
            """Update the order of the clusters when a filtering is applied on the cluster view."""
            if not view.auto_update or cluster_ids is None or not len(cluster_ids):
                return
            view.set_cluster_ids(np.sort(cluster_ids))
            view.plot()

        @connect(sender=self.supervisor)
        def on_cluster(sender, up):
            """Update the view after a merge or a split, keeping the cluster view's filter."""
            if up.added:
                _update()

        @connect(sender=view)
        def on_view_attached(view_, gui):
            # Plot the view when adding it to the existing GUI.
            _update()

        @connect(sender=self.supervisor.cluster_view)
        def on_ready(sender):
            """Populate the view at startup, as soon as the cluster view has been loaded."""
            _update()

        @connect(sender=view)
        def on_close_view(view_, gui):
            """Unconnect all events when closing the view."""
            unconnect(on_table_filter)
            unconnect(on_cluster)
            unconnect(on_view_attached)
            unconnect(on_ready)

        return view

    # Raster view
    # -------------------------------------------------------------------------

    def create_raster_view(self):
        """Create a raster view."""
        view = RasterView(
            self.model.spike_times,
            self.supervisor.clustering.spike_clusters,
            cluster_ids=self.supervisor.clustering.cluster_ids,
        )
        self._attach_global_view(view)

        return view

    # Correlograms
    # -------------------------------------------------------------------------

    def _get_correlograms(self, cluster_ids, bin_size, window_size):
        """Return cached correlograms using the current spike limits."""
        return self._get_correlograms_cached(
            cluster_ids,
            bin_size,
            window_size,
            self.n_spikes_correlograms,
            self.n_spikes_correlograms_total,
        )

    def _get_correlograms_cached(
        self,
        cluster_ids,
        bin_size,
        window_size,
        n_spikes_correlograms,
        n_spikes_correlograms_total,
    ):
        """Return the cross- and auto-correlograms of a set of clusters."""
        # Independent random sampling preserves nearby spike pairs
        # probabilistically. A regular one-spike-at-a-time sample can impose a
        # minimum spacing and make auto- and cross-correlograms appear empty.
        spikes_per_cluster = self.supervisor.clustering.spikes_per_cluster
        available = [len(spikes_per_cluster.get(cluster_id, ())) for cluster_id in cluster_ids]
        capacity = _allocate_spike_counts(
            available,
            per_cluster=n_spikes_correlograms,
        )
        allocated = _allocate_spike_counts(
            available,
            per_cluster=n_spikes_correlograms,
            total=n_spikes_correlograms_total,
        )
        if np.array_equal(allocated, capacity):
            spike_ids = self.selector(n_spikes_correlograms, cluster_ids)
        else:
            selected = [
                self.selector(int(n_cluster), [cluster_id])
                for cluster_id, n_cluster in zip(cluster_ids, allocated)
                if n_cluster
            ]
            spike_ids = (
                np.sort(np.concatenate(selected)) if selected else np.array([], dtype=np.int64)
            )
        st = self.model.spike_times[spike_ids]
        sc = self.supervisor.clustering.displayed_spike_clusters(spike_ids)
        return correlograms(
            st,
            sc,
            sample_rate=self.model.sample_rate,
            cluster_ids=cluster_ids,
            bin_size=bin_size,
            window_size=window_size,
        )

    def _get_correlograms_rate(self, cluster_ids, bin_size):
        """Return the baseline firing rate of the cross- and auto-correlograms of clusters."""
        spikes_per_cluster = self.supervisor.clustering.spikes_per_cluster
        counts = np.asarray(
            [len(spikes_per_cluster.get(cluster_id, ())) for cluster_id in cluster_ids],
            dtype=np.int64,
        )
        counts = _allocate_spike_counts(
            counts,
            per_cluster=self.n_spikes_correlograms,
            total=self.n_spikes_correlograms_total,
        )
        return counts * np.c_[counts] * (bin_size / (self.model.duration or 1.0))

    def create_correlogram_view(self):
        """Create a correlogram view."""
        view = CorrelogramView(
            correlograms=self._get_correlograms,
            firing_rate=self._get_correlograms_rate,
            sample_rate=self.model.sample_rate,
        )

        @connect(sender=view)
        def on_request_correlogram_transfer(sender, row_cluster_id, column_cluster_id):
            # The row determines the target for both diagonal and off-diagonal cells.
            if self._without_proposed_units([row_cluster_id]):
                self.supervisor.transfer_cluster(row_cluster_id)

        @connect(sender=view)
        def on_view_attached(view_, gui):
            def validate(values):
                if values['bin_size'] >= values['window_size']:
                    return 'Bin size must be smaller than window size.'

            def edit_view_settings():
                """Edit correlogram sampling, bin, and window settings."""
                fields = _spike_budget_fields(
                    self.n_spikes_correlograms,
                    self.n_spikes_correlograms_total,
                    view.max_n_clusters,
                )
                fields.extend(
                    [
                        {
                            'name': 'bin_size',
                            'label': 'Bin size',
                            'default': view.bin_size * 1000,
                            'vtype': 'float',
                            'minimum': 0.001,
                            'maximum': 10**6,
                            'decimals': 3,
                            'suffix': ' ms',
                            'tooltip': 'Width of each bar of the correlograms.',
                        },
                        {
                            'name': 'window_size',
                            'label': 'Window size',
                            'default': view.window_size * 1000,
                            'vtype': 'float',
                            'minimum': 0.002,
                            'maximum': 10**6,
                            'decimals': 3,
                            'suffix': ' ms',
                            'tooltip': 'Total time shown, centered on zero: 50 ms shows '
                            '-25 to +25 ms.',
                        },
                        {
                            'name': 'refractory_period',
                            'label': 'Refractory period',
                            'default': view.refractory_period * 1000,
                            'vtype': 'float',
                            'minimum': 0.001,
                            'maximum': 10**6,
                            'decimals': 3,
                            'suffix': ' ms',
                            'tooltip': 'Vertical lines mark this time on both sides of zero. '
                            'A single neuron should have almost no spikes this close together.',
                        },
                    ]
                )
                values = view_settings_dialog(
                    'Correlogram view settings',
                    fields,
                    parent=gui,
                    validate=validate,
                )
                if values is None:
                    return
                (
                    self.n_spikes_correlograms,
                    self.n_spikes_correlograms_total,
                ) = _spike_budget_values(values)
                view._set_bin_window(
                    bin_size=values['bin_size'] * 1e-3,
                    window_size=values['window_size'] * 1e-3,
                )
                view.refractory_period = values['refractory_period'] * 1e-3
                view.plot()

            view.actions.add(
                edit_view_settings,
                name='View settings',
                show_shortcut=False,
                icon='f013',
                tooltip='View settings…',
                button_order=1,
            )

        @connect(sender=view)
        def on_close_view(view_, gui):
            unconnect(on_request_correlogram_transfer)
            unconnect(on_view_attached)

        return view

    # Probe view
    # -------------------------------------------------------------------------

    def create_probe_view(self):
        """Create a probe view."""
        return ProbeView(
            positions=self.model.channel_positions,
            best_channels=self.get_best_channels,
            channel_labels=self._get_channel_labels(),
            # Only the controllers with waveforms know the amplitudes of the spikes.
            channel_amplitudes=getattr(self, '_get_channel_spike_amplitudes', None),
            # Only the controllers with templates estimate the positions of the clusters.
            cluster_position=getattr(self, 'get_cluster_position', None),
        )

    # Histogram views
    # -------------------------------------------------------------------------

    def _make_histogram_view(self, view_cls, method):
        """Return a function that creates a HistogramView of a given class."""

        def _make():
            return view_cls(cluster_stat=method)

        return _make

    def _get_isi(self, cluster_id):
        """Return the ISI data of a cluster."""
        st = self.get_spike_times(cluster_id)
        intervals = np.diff(st)
        return Bunch(data=intervals)

    def _get_firing_rate(self, cluster_id):
        """Return the firing rate data of a cluster."""
        st = self.get_spike_times(cluster_id)
        dur = self.model.duration
        return Bunch(data=st, x_min=0, x_max=dur)

    # Spike attributes views
    # -------------------------------------------------------------------------

    def _make_spike_attributes_view(self, view_name, name, arr):
        """Create a special class deriving from ScatterView for each spike attribute."""

        def coords(cluster_ids, load_all=False):
            n = self.n_spikes_amplitudes if not load_all else None
            bunchs = []
            for cluster_id in cluster_ids:
                spike_ids = self.get_spike_ids(cluster_id, n=n)
                if arr.ndim == 1:
                    x = self.model.spike_times[spike_ids]
                    y = arr[spike_ids]
                    assert x.shape == y.shape == (len(spike_ids),)
                elif arr.ndim >= 2:
                    x, y = arr[spike_ids, :2].T
                bunchs.append(Bunch(x=x, y=y, spike_ids=spike_ids, data_bounds=None))
            return bunchs

        # Dynamic type deriving from ScatterView.
        view_cls = type(view_name, (ScatterView,), {})

        def _make():
            return view_cls(coords=coords)

        return _make

    # IPython View
    # -------------------------------------------------------------------------

    def create_ipython_view(self):
        """Create an IPython View."""
        view = IPythonView()
        view.start_kernel()
        view.inject(
            controller=self,
            c=self,
            m=self.model,
            s=self.supervisor,
            emit=emit,
            connect=connect,
        )
        return view

    # GUI
    # -------------------------------------------------------------------------

    def at_least_one_view(self, view_name):
        """Add a view of a given type if there is not already one.

        To be called before creating a GUI.

        """

        @connect(sender=self)
        def on_gui_ready(sender, gui):
            # Add a view automatically.
            if gui.view_count.get(view_name, 0) == 0:
                gui.create_and_add_view(view_name)

    def create_misc_actions(self, gui):
        self._recording_time_actions = {}
        self._recording_time_action_group = QActionGroup(gui)
        self._recording_time_action_group.setExclusive(True)

        for label, unit in (('Seconds', 's'), ('Minutes', 'min'), ('Hours', 'h')):

            def set_recording_time_unit(checked, unit=unit):
                """Set the unit used for elapsed recording-time labels."""
                if checked:
                    self._set_recording_time_unit(unit, gui)

            gui.view_actions.add(
                set_recording_time_unit,
                name=label,
                alias=f'time_{unit}',
                submenu='Recording time unit',
                checkable=True,
                checked=self.recording_time_unit == unit,
                show_shortcut=False,
            )
            action = gui.view_actions.get(label)
            self._recording_time_action_group.addAction(action)
            self._recording_time_actions[unit] = action

        gui.view_actions.separator()

        # Toggle spike reorder.
        @gui.view_actions.add(
            shortcut=self.default_shortcuts['toggle_spike_reorder'],
            checkable=True,
            checked=False,
        )
        def toggle_spike_reorder(checked):
            """Toggle spike time reordering."""
            logger.debug('%s spike time reordering.', 'Enable' if checked else 'Disable')
            emit('toggle_spike_reorder', self, checked)

        # Action to switch the raw data filter in the trace and waveform views.
        @gui.view_actions.add(shortcut=self.default_shortcuts['switch_raw_data_filter'])
        def switch_raw_data_filter():
            """Switch the raw data filter."""
            filter_name = self.raw_data_filter.next()
            # Saved in the GUI state.
            self.raw_data_filter_name = filter_name
            # The outlier preview compares waveforms loaded with this filter.
            emit('raw_data_filter_changed', self, filter_name)
            # Update the trace view.
            for v in gui.list_views(TraceView):
                if v.auto_update:
                    v.plot()
                    v.ex_status = filter_name
                    v.update_status()
            # Update the waveform view.
            for v in gui.list_views(WaveformView):
                if v.auto_update:
                    cluster_ids = self._displayed_clusters(self.supervisor.selected)
                    v.on_select_threaded(self.supervisor, cluster_ids, gui=gui)
                    v.ex_status = filter_name
                    v.update_status()
            # The markers of the probe view depend on the amplitudes of the filtered waveforms.
            for v in gui.list_views(ProbeView):
                cluster_ids = self._displayed_clusters(self.supervisor.selected)
                v.on_select_threaded(self.supervisor, cluster_ids, gui=gui)

    def _set_recording_time_unit(self, unit, gui):
        """Set the elapsed recording-time display unit in compatible open views."""
        aliases = {
            's': 's',
            'second': 's',
            'seconds': 's',
            'min': 'min',
            'minute': 'min',
            'minutes': 'min',
            'h': 'h',
            'hour': 'h',
            'hours': 'h',
        }
        try:
            unit = aliases[unit.strip().lower()]
        except (AttributeError, KeyError) as e:
            raise ValueError("Recording time unit must be 's', 'min', or 'h'.") from e
        self.recording_time_unit = unit
        for action_unit, action in getattr(self, '_recording_time_actions', {}).items():
            action.setChecked(action_unit == unit)
        for view in gui.views:
            if isinstance(view, RecordingTimeAxisMixin):
                view._set_recording_time_format(unit, self.recording_time_decimals)

    def _create_similarity_actions(self, gui):
        """Add a submenu to choose the similarity function that ranks similar clusters."""
        actions = self.supervisor.select_actions
        actions.separator()
        self._similarity_actions = {}
        self._similarity_action_group = QActionGroup(gui)
        self._similarity_action_group.setExclusive(True)
        for name in self.similarity_functions:
            label = similarity_label(name, capitalize=True)

            def set_similarity(checked, name=name):
                if checked:
                    self.set_similarity(name)

            action_name = f'{name}_similarity'
            actions.add(
                set_similarity,
                name=action_name,
                submenu='Similarity metric',
                checkable=True,
                checked=name == self.similarity,
                show_shortcut=False,
                docstring=f'Rank similar clusters by {label.lower()} similarity.',
            )
            action = actions.get(action_name)
            action.setText(label)
            self._similarity_action_group.addAction(action)
            self._similarity_actions[name] = action
        submenu = gui.get_submenu(actions.menu, 'Similarity metric')
        set_button(submenu, icon='f24e', tooltip='Choose what ranks the similar clusters')
        self.supervisor.similarity_view.dock.add_to_menu(submenu)

    def set_similarity(self, name):
        """Rank the clusters in the similarity view with a function of `similarity_functions`.

        The choice is remembered across sessions.

        """
        if name not in self.similarity_functions:
            available = ', '.join(self.similarity_functions)
            raise ValueError(f'Unknown similarity `{name}`. Available: {available}.')
        self.similarity = name
        for action_name, action in getattr(self, '_similarity_actions', {}).items():
            action.setChecked(action_name == name)
        gui = self.supervisor.gui
        if gui is not None:
            gui.state['similarity'] = name
        logger.info('Rank similar clusters by %s similarity.', similarity_label(name))
        self.supervisor.set_similarity(
            self.similarity_functions[name], columns=self._get_similarity_columns(name)
        )
        emit('similarity_changed', self)

    def _add_default_color_schemes(self, view):
        """Add the default color schemes to every view."""
        group_colors = {
            'noise': 0,
            'mua': 1,
            'good': 2,
            None: 3,
            'unsorted': 3,
        }
        logger.debug('Adding default color schemes to %s.', view.name)

        def group_index(cluster_id):
            group = self.supervisor.cluster_meta.get('group', cluster_id)
            return group_colors.get(group, 0)  # TODO: better handling of colors for custom groups

        def is_good(cluster_id):
            return self.supervisor.cluster_meta.get('group', cluster_id) == 'good'

        # Gray, then the colors of the `random` scheme.
        n_colors = len(colormaps.categorical)
        good_colormap = np.r_[colormaps.cluster_group[:1], colormaps.categorical]

        def good_index(cluster_id):
            return 1 + int(cluster_id) % n_colors if is_good(cluster_id) else 0

        depth = self.supervisor.cluster_metrics['depth']
        fr = self.supervisor.cluster_metrics['fr']
        schemes = [
            # ('blank', 'blank', 0, False, False),
            ('random', 'categorical', lambda cl: cl, True, False),
            ('cluster_group', 'cluster_group', group_index, True, False),
            ('good_only', good_colormap, good_index, True, False),
            ('depth', 'linear', depth, False, False),
            ('firing_rate', 'linear', fr, False, True),
        ]
        for name, colormap, fun, categorical, logarithmic in schemes:
            view.add_color_scheme(
                name=name,
                fun=fun,
                cluster_ids=self.supervisor.clustering.cluster_ids,
                colormap=colormap,
                categorical=categorical,
                logarithmic=logarithmic,
                cluster_filter=is_good if name == 'good_only' else None,
            )
        # Default color scheme, unless the GUI state has another one.
        if view._requested_color_scheme not in view.color_schemes.keys():
            view.color_schemes.set('random')

    def _create_quality_actions(self, gui):
        """Add the last actions of the Quality menu, before its buttons are created."""
        attach_spike_cleanup(self, gui)

    def _add_quality_buttons(self, gui):
        """Add a small button to the main toolbar for every action of the Quality menu that has an
        icon, in the groups of the menu. Help stays the last button."""
        menu = gui._menus.get('&Quality')
        groups = [[]]
        for action in menu.actions() if menu is not None else ():
            if action.isSeparator():
                groups.append([])
            elif not action.icon().isNull():
                groups[-1].append(action)
        groups = [group for group in groups if group]
        if not groups:
            return
        toolbar = gui._toolbar
        help_action = gui.help_actions.get('show_all_shortcuts')
        caption = QLabel('Quality', toolbar)
        caption.setContentsMargins(4, 0, 2, 0)
        toolbar.insertWidget(help_action, caption)
        # Qt draws every button of a toolbar at the icon size of the toolbar: smaller buttons need
        # a bar of their own.
        bar = QToolBar(toolbar)
        bar.setObjectName('QualityButtons')
        bar.setIconSize(_QUALITY_ICON_SIZE)
        bar.setToolButtonStyle(Qt.ToolButtonIconOnly)
        for i, group in enumerate(groups):
            if i > 0:
                bar.addSeparator()
            bar.addActions(group)
        toolbar.insertWidget(help_action, bar)
        toolbar.insertSeparator(help_action)

    def create_gui(self, default_views=None, **kwargs):
        """Create the GUI.

        Constructor
        -----------

        default_views : list
            List of views to add in the GUI, optional. By default, all views from the view
            count are added.

        """
        default_views = self.default_views if default_views is None else default_views
        gui = GUI(
            name=self.gui_name,
            subtitle=str(self.dir_path),
            config_dir=self.config_dir,
            local_path=self.cache_dir / 'state.json',
            default_state_path=Path(inspect.getfile(self.__class__)).parent / 'static/state.json',
            view_creator=self.view_creator,
            default_views=default_views,
            default_layouts=self.default_layouts,
            enable_threading=self._enable_threading,
            **kwargs,
        )

        # Set all state parameters from the GUI state.
        state_params = _concatenate_parents_attributes(self.__class__, '_state_params')
        for param in state_params:
            default = getattr(self, param, None)
            value = gui.state.get(param, default)
            # None is a choice for a parameter that has another value by default, such as a limit
            # on the number of spikes that was turned off.
            if value is None and getattr(type(self), param, None) is None:
                value = default
            setattr(self, param, value)

        # Set the raw data filter from the GUI state.
        self.raw_data_filter.set(self.raw_data_filter_name)

        # Initial actions when creating views.
        @connect
        def on_view_attached(view, gui_):
            if gui_ != gui:
                return

            # Add default color schemes in each view.
            if isinstance(view, BaseColorView):
                self._add_default_color_schemes(view)

            if isinstance(view, ManualClusteringView):
                if isinstance(view, RecordingTimeAxisMixin):
                    view._set_recording_time_format(
                        self.recording_time_unit, self.recording_time_decimals
                    )

                # Add auto update button.
                view.dock.add_button(
                    name='auto_update',
                    icon='f021',
                    checkable=True,
                    checked=view.auto_update,
                    event='toggle_auto_update',
                    callback=view.toggle_auto_update,
                    tooltip='Update this view when the selected clusters change',
                )

                # Show selected clusters when adding new views in the GUI, as in the other views:
                # the clusters selected in both tables, or the merged cluster of a merge preview.
                # The unit preview shows its units itself, in the views that can show them.
                cluster_ids = self.supervisor.selected
                if self.supervisor.clustering.merge_preview is not None:
                    cluster_ids = self._displayed_clusters(cluster_ids)
                if view.max_n_clusters:
                    cluster_ids = cluster_ids[: view.max_n_clusters]
                if isinstance(view, BaseGlobalView):
                    # These views take the colors from the sender of the selection.
                    view.on_select(sender=self.supervisor, cluster_ids=cluster_ids)
                else:
                    view._update_cluster_color_indices(self.supervisor, cluster_ids)
                    view.on_select(cluster_ids=cluster_ids)

        # Rank similar clusters with the similarity chosen in a previous session, if any.
        saved_similarity = gui.state.get('similarity', None)
        if saved_similarity in self.similarity_functions:
            self.similarity = saved_similarity
        elif saved_similarity is not None:
            logger.debug('Ignoring the unavailable saved similarity `%s`.', saved_similarity)
        self.supervisor.similarity = self.similarity_functions[self.similarity]
        self.supervisor.similarity_columns = self._get_similarity_columns(self.similarity)

        # Get the state's current sort, and make sure the cluster view is initialized with it.
        self.supervisor.attach(gui)
        gui.set_default_actions()
        self.create_misc_actions(gui)
        self._create_similarity_actions(gui)
        stop_classifier_dialog = (
            attach_classifier_dialog(self, gui) if self.enable_unit_classifier else None
        )
        self._create_quality_actions(gui)
        self._add_quality_buttons(gui)
        gui.create_views()

        @connect(sender=gui)
        def on_layout_changed(sender, created):
            # Update the views as after a selection, for example to show the units of a preview.
            cluster_ids = self._displayed_clusters(self.supervisor.selected)
            for view in created:
                if isinstance(view, ManualClusteringView):
                    view.on_select_threaded(self.supervisor, cluster_ids, gui=gui)

        @connect(sender=self.supervisor)
        def on_cluster(sender, up):
            # The `good_only` color scheme depends on the groups of the clusters.
            if up.description == 'metadata_group':
                for view in gui.views:
                    if isinstance(view, BaseColorView) and view.auto_update:
                        view.on_cluster_filter_changed()

        # Bind the `select_more` event to add clusters to the existing selection.
        @connect
        def on_select_more(sender, cluster_ids):
            cluster_ids = self._without_proposed_units(self._existing_clusters(cluster_ids))
            if cluster_ids:
                self.supervisor.select(self.supervisor.selected + cluster_ids)

        @connect
        def on_request_select(sender, cluster_ids):
            real = self._without_proposed_units(self._existing_clusters(cluster_ids))
            if real or not cluster_ids:
                self.supervisor.select(real)

        # Prompt save. Every handler must still be connected: this may save the curation, or leave
        # the GUI open.
        @connect(sender=gui)
        def on_close(sender):
            # Show save prompt if an action was done.
            do_prompt_save = kwargs.get('do_prompt_save', True)
            if do_prompt_save and self.supervisor.is_dirty():
                r = _prompt_save()
                if r == 'save':
                    try:
                        self.supervisor.save()
                    except Exception as e:
                        # Keep the GUI open, with the changes that are not saved.
                        logger.error('The changes could not be saved: %s', e, exc_info=True)
                        return False
                elif r == 'cancel':
                    # Prevent closing of the GUI by returning False.
                    return False
                # Otherwise (r is 'close') we do nothing and close as usual.

        # Status bar handler
        handler = StatusBarHandler(gui)
        handler.setLevel(logging.INFO)
        logging.getLogger('phy').addHandler(handler)

        @connect(sender=gui)
        def on_closed(sender):
            unconnect(
                on_view_attached, on_select_more, on_request_select, on_layout_changed, on_cluster
            )

        # Save the memcache when closing the GUI.
        @connect(sender=gui)
        def on_close_accepted(sender):
            # Gather all GUI state attributes from views that are local and thus need
            # to be saved in the data directory.
            for view in list(gui.views):
                try:
                    local_keys = getattr(view, 'local_state_attrs', [])
                    view_name = view.name
                except RuntimeError:
                    continue
                local_keys = [f'{view_name}.{key}' for key in local_keys]
                gui.state.add_local_keys(local_keys)

            # Update the controller params in the GUI state.
            for param in state_params:
                gui.state[param] = getattr(self, param, None)

            # Save the memcache.
            gui.state['GUI_VERSION'] = self.gui_version
            self.context.save_memcache()

            # The tables of this GUI no longer show the suggestions being computed.
            if getattr(self, 'unit_classifier', None) is not None:
                self.unit_classifier.pause()
            if stop_classifier_dialog is not None:
                stop_classifier_dialog()

            # Remove the status bar handler when closing the GUI.
            logging.getLogger('phy').removeHandler(handler)

        if getattr(self, '_journal', None) is not None:
            self._journal.views(lambda: list(gui.views))
            self._add_journal_note_action(gui)

        # A plugin that fails here must not keep the others from setting up.
        with _record_handlers(self, self._plugin_handlers):
            _emit_isolated('gui_ready', self, gui)

        return gui
