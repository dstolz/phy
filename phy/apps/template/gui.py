"""Template GUI."""


# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
from operator import itemgetter
from pathlib import Path

import numpy as np
from phylib.io.model import TemplateModel, get_closest_channels, load_model
from phylib.io.traces import MtscompEphysReader
from phylib.utils import Bunch, connect

from phy._provenance import _add_log_file, _software_info
from phy.cluster.views import ScatterView
from phy.gui import create_app, run_app

from .._classifier import wait_for_refit
from .._config import _config_execution_kwargs
from .._quality import QUALITY_COLUMNS, QualityMetricsSession
from .._unit_match_gui import UnitMatchMixin
from .._unit_overview import UnitOverviewMixin
from ..base import BaseController, FeatureMixin, TemplateMixin, TraceMixin, WaveformMixin

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Custom views
# ------------------------------------------------------------------------------


class TemplateFeatureView(ScatterView):
    """Scatter view showing the template features."""


# ------------------------------------------------------------------------------
# Template Controller
# ------------------------------------------------------------------------------


class TemplateController(
    UnitMatchMixin,
    UnitOverviewMixin,
    WaveformMixin,
    FeatureMixin,
    TemplateMixin,
    TraceMixin,
    BaseController,
):
    """Controller for the Template GUI.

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
    enable_threading : boolean
        Whether to enable threading in the views when selecting clusters.

    """

    gui_name = 'TemplateGUI'
    enable_merge_propositions = True
    enable_unit_classifier = True
    enable_curation_journal = True

    # Specific views implemented in this class.
    _new_views = ('TemplateFeatureView',)

    # Classes to load by default, in that order. The view refresh follows the same order
    # when the cluster selection changes.
    default_views = (
        'WaveformView',
        'CorrelogramView',
        'ISIView',
        'FeatureView',
        'AmplitudeView',
        'FiringRateView',
        'TraceView',
        'ProbeView',
        'TemplateFeatureView',
    )

    # Internal methods
    # -------------------------------------------------------------------------

    def _get_waveforms_dict(self):
        waveforms_dict = super()._get_waveforms_dict()
        # Remove waveforms and mean_waveforms if there is no raw data file.
        if self.model.traces is None and self.model.spike_waveforms is None:
            waveforms_dict.pop('waveforms', None)
            waveforms_dict.pop('mean_waveforms', None)
        return waveforms_dict

    def _create_model(self, dir_path=None, **kwargs):
        return TemplateModel(dir_path=dir_path, **kwargs)

    def _set_cluster_metrics(self):
        super()._set_cluster_metrics()
        # Refractory period and bimodality columns, computed in the background.
        self.quality_metrics = QualityMetricsSession(
            self, cache_dir=self.cache_dir, synchronous=not self._enable_threading
        )
        # A metric or a label of the dataset with the same name keeps its column.
        taken = set(QUALITY_COLUMNS) & (
            set(self.cluster_metrics) | set(getattr(self.model, 'metadata', None) or ())
        )
        if taken:
            logger.warning(
                'Quality metric columns disabled: there is already a column named `%s`.',
                sorted(taken)[0],
            )
            self.quality_metrics = None
        else:
            self.cluster_metrics.update(self.quality_metrics.cluster_metrics)

    def close(self, close_model=True):
        if getattr(self, 'quality_metrics', None) is not None:
            self.quality_metrics.close()
        super().close(close_model=close_model)

    def _set_supervisor(self):
        super()._set_supervisor()

        supervisor = self.supervisor
        if self.quality_metrics is not None:
            self.quality_metrics.attach(supervisor)

        @connect(sender=supervisor)
        def on_attach_gui(sender):
            @supervisor.actions.add(shortcut='shift+ctrl+k', set_busy=True)
            def split_init(cluster_ids=None):
                """Split a cluster according to the original templates."""
                if cluster_ids is None:
                    cluster_ids = supervisor.selected
                s = supervisor.clustering.spikes_in_clusters(cluster_ids)
                supervisor.actions.split(s, self.model.spike_templates[s])

    def _set_similarity_functions(self):
        """Add the template similarity. The primary channel similarity remains the default."""
        super()._set_similarity_functions()
        self.similarity_functions['template'] = self.template_similarity

    def _get_template_features(self, cluster_ids, load_all=False):
        """Get the template features of a pair of clusters."""
        if len(cluster_ids) != 2:
            return
        assert len(cluster_ids) == 2
        clu0, clu1 = cluster_ids

        s0 = self._get_feature_view_spike_ids(clu0, load_all=load_all)
        s1 = self._get_feature_view_spike_ids(clu1, load_all=load_all)
        # The template features may cover some of the spikes only.
        rows = getattr(self.model.sparse_template_features, 'rows', None)
        if rows is not None:
            s0, s1 = np.intersect1d(s0, rows), np.intersect1d(s1, rows)

        n0 = self.get_template_counts(clu0)
        n1 = self.get_template_counts(clu1)

        t0 = self.model.get_template_features(s0)
        t1 = self.model.get_template_features(s1)

        x0 = np.average(t0, weights=n0, axis=1)
        y0 = np.average(t0, weights=n1, axis=1)

        x1 = np.average(t1, weights=n0, axis=1)
        y1 = np.average(t1, weights=n1, axis=1)

        return [
            Bunch(x=x0, y=y0, spike_ids=s0),
            Bunch(x=x1, y=y1, spike_ids=s1),
        ]

    def _set_view_creator(self):
        super()._set_view_creator()
        self.view_creator['TemplateFeatureView'] = self.create_template_feature_view

    # Public methods
    # -------------------------------------------------------------------------

    def _get_stored_waveform_channel_amplitudes(self, cluster_id):
        """Estimate cluster channel amplitudes from an optional stored waveform subset."""
        stored = self.model.spike_waveforms
        if stored is None:
            return None

        clustering = self.supervisor.clustering
        rows_by_cluster = getattr(self, '_stored_waveform_rows_by_cluster', None)
        # The next preview or action may give the id of a preview to other spikes.
        is_preview = cluster_id >= clustering.new_cluster_id()
        if is_preview:
            subset_clusters = clustering.displayed_spike_clusters(stored.spike_ids)
            rows_by_cluster = {cluster_id: np.flatnonzero(subset_clusters == cluster_id)}
        elif rows_by_cluster is None or cluster_id not in rows_by_cluster:
            subset_clusters = clustering.spike_clusters[stored.spike_ids]
            order = np.argsort(subset_clusters, kind='stable')
            cluster_ids, starts = np.unique(subset_clusters[order], return_index=True)
            rows_by_cluster = {
                int(current_cluster): rows
                for current_cluster, rows in zip(cluster_ids, np.split(order, starts[1:]))
            }
            self._stored_waveform_rows_by_cluster = rows_by_cluster

        rows = rows_by_cluster.get(cluster_id)
        if rows is None or len(rows) == 0:
            return None
        waveforms = stored.waveforms[rows]
        channel_ids = stored.spike_channels[rows]
        if waveforms.ndim != 3 or channel_ids.shape != waveforms.shape[::2]:
            logger.warning('Stored spike waveforms have inconsistent waveform/channel shapes.')
            return None

        local_amplitudes = np.ptp(waveforms, axis=1)
        valid = (
            (channel_ids >= 0)
            & (channel_ids < self.model.n_channels)
            & np.isfinite(local_amplitudes)
        )
        if not np.any(valid):
            return None
        sums = np.zeros(self.model.n_channels, dtype=np.float64)
        counts = np.zeros(self.model.n_channels, dtype=np.int64)
        np.add.at(sums, channel_ids[valid], local_amplitudes[valid])
        np.add.at(counts, channel_ids[valid], 1)
        populated = np.flatnonzero(counts)
        amplitudes = np.zeros(self.model.n_channels, dtype=np.float64)
        amplitudes[populated] = sums[populated] / counts[populated]

        best_channel = int(populated[np.argmax(amplitudes[populated])])
        closest = get_closest_channels(
            self.model.channel_positions, best_channel, self.model.n_closest_channels
        )
        selected = np.intersect1d(populated, closest)
        if self.model.channel_shanks is not None:
            selected = selected[
                self.model.channel_shanks[selected] == self.model.channel_shanks[best_channel]
            ]
        selected = selected[np.argsort(amplitudes[selected])[::-1]]
        return selected, amplitudes[selected]

    def get_best_channels(self, cluster_id):
        """Return the best channels of a given cluster."""
        template_id = self.get_template_for_cluster(cluster_id)
        template = self.model.get_template(template_id)
        if not template:
            stored = self._get_stored_waveform_channel_amplitudes(cluster_id)
            if stored is not None:
                return stored[0]
            return [0]
        return template.channel_ids

    def get_channel_amplitudes(self, cluster_id):
        """Return the channel amplitudes of the best channels of a given cluster."""
        template_id = self.get_template_for_cluster(cluster_id)
        template = self.model.get_template(template_id, amplitude_threshold=0.5)
        if not template:
            stored = self._get_stored_waveform_channel_amplitudes(cluster_id)
            if stored is not None:
                channel_ids, amplitude = stored
                m, M = amplitude.min(), amplitude.max()
                d = (M - m) if m < M else 1.0
                return channel_ids, (amplitude - m) / d
            return [0], [0.0]
        # NOTE: phylib 2.7 does not return `template.amplitude` in the order of
        # `template.channel_ids`, unlike the columns of the template.
        amplitude = np.ptp(template.template, axis=0)
        m, M = amplitude.min(), amplitude.max()
        d = (M - m) if m < M else 1.0
        return template.channel_ids, (amplitude - m) / d

    def template_similarity(self, cluster_id):
        """Return the list of similar clusters to a given cluster."""
        # Templates of the cluster.
        temp_i = np.nonzero(self.get_template_counts(cluster_id))[0]
        # The similarity of the cluster with each template.
        sims = np.max(self.model.similar_templates[temp_i, :], axis=0)

        def _sim_ij(cj):
            temp_j = np.nonzero(self.get_template_counts(cj))[0]
            return float(np.max(sims[temp_j]))

        out = [(cj, _sim_ij(cj)) for cj in self.supervisor.clustering.cluster_ids]
        # NOTE: hard-limit to 100 for performance reasons.
        return sorted(out, key=itemgetter(1), reverse=True)[:100]

    def _get_pair_similarity_function(self, function):
        """Compare any pair of clusters with the template similarity."""
        if function != self.template_similarity:
            return super()._get_pair_similarity_function(function)

        def pair_similarity(cluster_id, other):
            temp_i = np.nonzero(self.get_template_counts(cluster_id))[0]
            temp_j = np.nonzero(self.get_template_counts(other))[0]
            return float(np.max(self.model.similar_templates[np.ix_(temp_i, temp_j)]))

        return pair_similarity

    def get_template_amplitude(self, template_id):
        """Return the maximum amplitude of a template's waveforms across all channels."""
        waveforms = self.model.get_template_waveforms(template_id)
        if waveforms is None:  # pragma: no cover
            return 0
        assert waveforms.ndim == 2  # shape: (n_samples, n_channels)
        return (waveforms.max(axis=0) - waveforms.min(axis=0)).max()

    def create_template_feature_view(self):
        if self.model.template_features is None:
            return
        return TemplateFeatureView(coords=self._get_template_features)


# ------------------------------------------------------------------------------
# Template commands
# ------------------------------------------------------------------------------


def template_gui(params_path, *, allow_python_execution=False, **kwargs):  # pragma: no cover
    """Launch the Template GUI."""
    # Create a `phy.log` log file with DEBUG level.
    p = Path(params_path)
    dir_path = p.parent
    handler = _add_log_file(dir_path / 'phy.log')
    try:
        logger.info('Starting Template GUI: %s', _software_info())
        model = load_model(
            params_path, **_config_execution_kwargs(load_model, allow_python_execution)
        )
        # Automatically export spike waveforms when using compressed raw ephys.
        if model.spike_waveforms is None and isinstance(model.traces, MtscompEphysReader):
            # TODO: customizable values below.
            model.save_spikes_subset_waveforms(max_n_spikes_per_template=500, max_n_channels=16)
    finally:
        logging.getLogger('phy').removeHandler(handler)
        handler.close()

    create_app()
    controller = TemplateController(model=model, dir_path=dir_path, **kwargs)
    try:
        gui = controller.create_gui()
        gui.show()
        run_app()
        gui.close()
    finally:
        # In `phy db-browse`, this process goes on with another dataset: release the log file, the
        # journal and the plugins of this one, not only its model.
        controller.close()
    wait_for_refit()


def template_describe(params_path, *, allow_python_execution=False):
    """Describe a template dataset."""
    model = load_model(params_path, **_config_execution_kwargs(load_model, allow_python_execution))
    model.describe()
    model.close()
