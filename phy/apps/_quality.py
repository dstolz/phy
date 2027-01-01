"""Refractory period and bimodality columns of the Cluster View.

`QualityMetricsSession` computes, for the clusters of one open dataset, the sliding refractory
period metric and the dip test of `phy.cluster._quality_metrics`, shows them as cluster
metrics, and explains the numbers behind them. Nothing here changes a cluster or a label.

"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from phylib.utils import connect, unconnect

from phy.cluster._quality_metrics import (
    CONFIDENCE_THRESHOLD,
    CONTAMINATION_LEVELS,
    CONTAMINATION_THRESHOLD,
    DIP_ALPHA,
    DIP_MAX_SAMPLES,
    DIP_MIN_SAMPLES,
    RP_FAIL,
    RP_MAX,
    RP_MAX_SPIKES,
    RP_MIN,
    RP_PASS,
    RP_TOO_FEW,
    bimodality_test,
    dip_pvalue_floor,
    regular_subset,
    sliding_refractory,
)

from ._cluster_data import (
    comparable_spike_amplitudes,
    template_totals,
    templates_are_normalized,
)
from ._unit_feature_source import spikes_digest

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------------------

RP_COLUMN = 'rp'
RP_CONTAMINATION_COLUMN = 'rp_cont'
DIP_P_COLUMN = 'dip_p'
SPLIT_COLUMN = 'split'
QUALITY_COLUMNS = (RP_COLUMN, RP_CONTAMINATION_COLUMN, DIP_P_COLUMN, SPLIT_COLUMN)

SPLIT_FLAG = 'split?'
NO_SPLIT_FLAG = 'no'

# GUI state.
VISIBLE_STATE_KEY = 'quality_columns_visible'
ALPHA_STATE_KEY = 'quality_dip_alpha'
# The columns are shown by default: they cost nothing at startup, and are easier to hide
# than to find.
DEFAULT_VISIBLE = True

MENU = '&Quality'
SHOW_ACTION = 'Show refractory and bimodality columns'
EXPLAIN_ACTION = 'Explain quality metrics for selected cluster'
ALPHA_ACTION = 'Set bimodality alpha'

CACHE_VERSION = 2
# Seconds spent computing before giving control back to the GUI.
_TICK_BUDGET = 0.03
# Milliseconds to wait when the GUI is in the middle of an action.
_BUSY_DELAY_MS = 100


def _cache_key(dataset_id):
    """What cached values depend on, besides the spikes of the cluster."""
    return {
        'version': CACHE_VERSION,
        'dataset_id': dataset_id,
        'rp_min': RP_MIN,
        'rp_max': RP_MAX,
        'rp_max_spikes': RP_MAX_SPIKES,
        'contamination_threshold': CONTAMINATION_THRESHOLD,
        'confidence_threshold': CONFIDENCE_THRESHOLD,
        'dip_max_samples': DIP_MAX_SAMPLES,
        'dip_min_samples': DIP_MIN_SAMPLES,
    }


def dataset_key(model, n_samples=1 << 16):
    """Return a digest that tells the spikes of one sorting from those of another, from the
    number of spikes and a bounded, regularly spaced subset of their times and templates, so
    that it costs the same on a long recording."""
    digest = hashlib.sha256()
    for array in (model.spike_samples, model.spike_templates):
        subset = np.ascontiguousarray(array[regular_subset(len(array), n_samples)])
        digest.update(str((subset.dtype.str, len(array))).encode())
        digest.update(subset.tobytes())
    return digest.hexdigest()[:16]


def _write_json_atomically(path, mapping):
    """Write a JSON file through a temporary sibling, so that readers never see a partial
    file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(handle, 'w') as f:
            json.dump(mapping, f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _plain(value):
    """Return a value of a result as a JSON type."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


# The longest texts of the columns, whose values are computed after the tables are laid out.
_COLUMN_TEXTS = {
    RP_COLUMN: RP_TOO_FEW,
    RP_CONTAMINATION_COLUMN: '00.0',
    DIP_P_COLUMN: '0.0000',
    SPLIT_COLUMN: SPLIT_FLAG,
}


# ------------------------------------------------------------------------------
# Session
# ------------------------------------------------------------------------------


class QualityMetricsSession:
    """Refractory period and bimodality metrics of the clusters of one open dataset.

    A metric is computed the first time the Cluster View asks for it: on the GUI thread, a
    few clusters at a time between GUI events, because the model is not known to be
    thread-safe. Its cell is empty until then. Without an event loop (`synchronous`), it is
    computed when asked for.

    Values are cached in `<cache_dir>/quality_metrics/metrics.json` with a digest of the
    spikes of their cluster, so that only the clusters that a merge or a split creates are
    computed again.

    Parameters
    ----------
    controller : TemplateController
        Gives the model, the best channel of a cluster and the amplitude of a template.
    cache_dir : Path, optional
        Directory of the dataset cache.
    synchronous : bool
        Whether to compute a metric as soon as it is asked for.

    """

    def __init__(self, controller, cache_dir=None, synchronous=False):
        self.controller = controller
        self.model = controller.model
        self.synchronous = synchronous
        self.supervisor = None
        self.gui = None
        self.visible = DEFAULT_VISIBLE
        self.alpha = DIP_ALPHA
        self._cache_path = (
            Path(cache_dir) / 'quality_metrics' / 'metrics.json' if cache_dir else None
        )
        # cluster_id => record, for the clusters as they are now.
        self._records = {}
        # cluster_id => record, as cached: its digest tells whether it is still valid.
        self._cache = None
        self._cache_dirty = False
        self._dataset_id = None
        self._template_amplitudes = {}
        # Spikes and mean amplitude of every template, and whether templates are normalized.
        self._totals = None
        self._normalized = None
        # Clusters to compute, in the order they were asked for.
        self._pending = {}
        self._scheduled = False
        self._closed = False
        self._dialog = None
        self._show_action = None

    # Cache
    # -------------------------------------------------------------------------

    def _key(self):
        if self._dataset_id is None:
            self._dataset_id = dataset_key(self.model)
        return _cache_key(self._dataset_id)

    def _load_cache(self):
        """Read the cache, the first time that a metric is computed and not at startup."""
        if self._cache is not None:
            return
        self._cache = {}
        path = self._cache_path
        if path is None or not path.exists():
            return
        try:
            with open(path) as f:
                data = json.load(f)
            if data.get('key') != self._key():
                return
            self._cache = {int(k): v for k, v in data['clusters'].items()}
        except Exception as e:
            logger.debug('Quality metrics: ignoring the cache (%s).', e)
            self._cache = {}

    def _save_cache(self):
        if self._cache_path is None or not self._cache_dirty:
            return
        data = {'key': self._key(), 'clusters': {str(k): v for k, v in self._cache.items()}}
        try:
            _write_json_atomically(self._cache_path, data)
            self._cache_dirty = False
        except OSError as e:
            logger.debug('Quality metrics: could not save the cache (%s).', e)

    # Computation
    # -------------------------------------------------------------------------

    def _spike_ids(self, cluster_id):
        return self.supervisor.clustering.spikes_per_cluster.get(cluster_id)

    def _template_amplitude(self, template_id):
        """Return the amplitude of a template, NaN if it has none."""
        if template_id not in self._template_amplitudes:
            get = getattr(self.controller, 'get_template_amplitude', None)
            try:
                value = float(get(template_id)) if get else np.nan
            except Exception:
                value = np.nan
            self._template_amplitudes[template_id] = value
        return self._template_amplitudes[template_id]

    def _spike_amplitudes(self, spike_ids):
        """Return the amplitude of some spikes, comparable between spikes of different
        templates. None without `amplitudes.npy`."""
        if getattr(self.model, 'amplitudes', None) is None:
            return None
        if self._totals is None:
            self._totals = template_totals(self.model)
            self._normalized = templates_are_normalized(self.model, self._totals)
        return comparable_spike_amplitudes(
            self.model, spike_ids, self._totals, self._normalized, self._template_amplitude
        )

    def _spike_features(self, cluster_id, spike_ids):
        """Return `(first principal component of some spikes on the best channel of their
        cluster, channel id)`, or `(None, None)` without features."""
        get = getattr(self.controller, '_get_lasso_spike_features', None)
        if get is None or getattr(self.model, 'features', None) is None:
            return None, None
        channel_id = int(self.controller.get_best_channel(cluster_id))
        data = get(spike_ids, [channel_id])
        if data is None:
            return None, None
        return np.asarray(data)[:, 0, 0], channel_id

    def _compute(self, cluster_id):
        """Return the cached or computed record of a cluster, or None if it has no spikes."""
        spike_ids = self._spike_ids(cluster_id)
        if spike_ids is None or not len(spike_ids):
            return None
        self._load_cache()
        digest = spikes_digest(spike_ids)
        cached = self._cache.get(cluster_id)
        if cached is not None and cached.get('digest') == digest:
            return cached

        rp = sliding_refractory(self.model.spike_times[spike_ids], self.model.sample_rate)
        rp = {
            name: _plain(value)
            for name, value in rp.items()
            if name not in ('confidence_matrix', 'durations', 'contamination_levels')
        }

        # A bounded sample, spread over the cluster's spikes in time order.
        sample = np.asarray(spike_ids)[regular_subset(len(spike_ids), DIP_MAX_SAMPLES)]
        amp = bimodality_test(self._spike_amplitudes(sample))
        features, channel_id = self._spike_features(cluster_id, sample)
        pc = bimodality_test(features)
        record = {
            'digest': digest,
            'rp': rp,
            'amp': {name: _plain(value) for name, value in amp.items()},
            'pc': {name: _plain(value) for name, value in pc.items()},
            'pc_channel': channel_id,
            'n_sampled': len(sample),
        }
        self._cache[cluster_id] = record
        self._cache_dirty = True
        return record

    def record(self, cluster_id, compute=False):
        """Return the record of a cluster, or None if it is not computed yet or cannot be.

        `compute` computes it now rather than in the background.

        """
        cluster_id = int(cluster_id)
        if cluster_id not in self._records:
            if self.supervisor is None or self._closed:
                return None
            if self.synchronous or compute:
                self._records[cluster_id] = self._compute(cluster_id)
                self._pending.pop(cluster_id, None)
            else:
                self._pending[cluster_id] = None
                self._schedule()
                return None
        return self._records[cluster_id]

    # Cluster metrics
    # -------------------------------------------------------------------------

    def _shown_record(self, cluster_id):
        # Hidden columns are not computed.
        return self.record(cluster_id) if self.visible else None

    def rp_status(self, cluster_id):
        """Cluster metric `rp`: `pass`, `fail` or `few spikes`."""
        record = self._shown_record(cluster_id)
        return record['rp']['status'] if record else None

    def rp_contamination(self, cluster_id):
        """Cluster metric `rp_cont`: the smallest contamination, in percent, below which the
        cluster is with 90 % confidence. None when it cannot be told."""
        record = self._shown_record(cluster_id)
        return record['rp']['min_contamination'] if record else None

    def min_dip_p(self, cluster_id):
        """Cluster metric `dip_p`: the smallest p-value of the dip tests of the cluster, or
        None when none could be done."""
        record = self._shown_record(cluster_id)
        if not record:
            return None
        values = [record[name]['p'] for name in ('amp', 'pc') if record[name]['p'] is not None]
        return float(f'{min(values):.3g}') if values else None

    def split_flag(self, cluster_id):
        """Cluster metric `split`: `split?` when the smallest p-value is below alpha, `no`
        when it is not, None when no test could be done."""
        p = self.min_dip_p(cluster_id)
        if p is None:
            return None
        return SPLIT_FLAG if p < self.alpha else NO_SPLIT_FLAG

    @property
    def cluster_metrics(self):
        """The columns, as `{name: function}`."""
        return {
            RP_COLUMN: self.rp_status,
            RP_CONTAMINATION_COLUMN: self.rp_contamination,
            DIP_P_COLUMN: self.min_dip_p,
            SPLIT_COLUMN: self.split_flag,
        }

    # Explanation
    # -------------------------------------------------------------------------

    def explain(self, cluster_id):
        """Return, in plain words, the numbers behind the columns of a cluster. Computes them
        if they are not computed yet."""
        if self.supervisor is None:
            return 'No dataset is open.'
        record = self.record(cluster_id, compute=True)
        if record is None:
            return f'Cluster {cluster_id} has no spikes.'
        return '\n'.join(
            [f'Cluster {cluster_id}', '']
            + _explain_refractory(record['rp'])
            + ['']
            + _explain_bimodality(record, self.alpha)
        )

    # Incremental computation
    # -------------------------------------------------------------------------

    def _schedule(self, delay=0):
        if self._scheduled or self._closed:
            return
        from phy.gui.qt import QTimer

        self._scheduled = True
        QTimer.singleShot(delay, self._tick)

    def _is_gui_busy(self):
        supervisor = self.supervisor
        task_logger = getattr(supervisor, 'task_logger', None)
        clustering = getattr(supervisor, 'clustering', None)
        return bool(
            getattr(supervisor, '_is_busy', False)
            or getattr(task_logger, '_processing', False)
            or getattr(clustering, 'merge_preview', None) is not None
        )

    def _tick(self):
        """Compute the metrics of a few pending clusters and show them."""
        self._scheduled = False
        if self._closed or not self._pending:
            return
        if self._is_gui_busy():
            self._schedule(_BUSY_DELAY_MS)
            return
        start = time.monotonic()
        computed = []
        try:
            while self._pending and time.monotonic() - start < _TICK_BUDGET:
                cluster_id = next(iter(self._pending))
                del self._pending[cluster_id]
                self._records[cluster_id] = self._compute(cluster_id)
                computed.append(cluster_id)
            self.supervisor.refresh_cluster_metrics(computed, QUALITY_COLUMNS)
        except Exception:
            # A failure must not come back at every GUI event.
            logger.warning('Quality metrics disabled: could not compute them.', exc_info=1)
            self._pending.clear()
            self._closed = True
            return
        if self._pending:
            self._schedule()
        else:
            self._save_cache()

    # Supervisor and GUI
    # -------------------------------------------------------------------------

    def attach(self, supervisor):
        """Use the live clusters of a supervisor."""
        self.supervisor = supervisor
        connect(self._on_cluster, event='cluster', sender=supervisor)
        connect(self._on_attach_gui, event='attach_gui', sender=supervisor)

    def _on_cluster(self, sender, up):
        """Forget the values of the clusters that an action removed or created: a cluster id
        can come back with other spikes after an undo."""
        changed = [int(c) for c in list(up.get('deleted', ())) + list(up.get('added', ()))]
        for cluster_id in changed:
            self._records.pop(cluster_id, None)
            self._pending.pop(cluster_id, None)
        added = [int(c) for c in up.get('added', ())]
        if added and self.visible and not self._closed:
            # The rows of the new clusters ask for their values, now or when they are added.
            self.supervisor.refresh_cluster_metrics(added, QUALITY_COLUMNS)

    def _tables(self):
        supervisor = self.supervisor
        for name in ('cluster_view', 'similarity_view', 'merge_view'):
            table = getattr(supervisor, name, None)
            if table is not None:
                yield table

    def _apply_visibility(self, *args, **kwargs):
        """Show or hide the columns in the cluster tables."""
        for table in self._tables():
            try:
                for name in QUALITY_COLUMNS:
                    if name in table.columns:
                        column = table.columns.index(name)
                        if table.table_view.isColumnHidden(column) == self.visible:
                            table.table_view.setColumnHidden(column, not self.visible)
                if self.visible:
                    # The columns are laid out before their values are computed.
                    table.set_column_texts(_COLUMN_TEXTS)
            except RuntimeError:  # pragma: no cover
                # The table was deleted with its GUI.
                continue

    def set_visible(self, visible):
        """Show or hide the columns. Hidden columns are not computed."""
        self.visible = bool(visible)
        if self.gui is not None:
            self.gui.state[VISIBLE_STATE_KEY] = self.visible
        if self._show_action is not None and self._show_action.isChecked() != self.visible:
            self._show_action.setChecked(self.visible)
        if not self.visible:
            self._pending.clear()
        self._apply_visibility()
        self._refresh_all(QUALITY_COLUMNS)
        logger.info(
            'Refractory and bimodality columns %s.',
            'shown: values appear as they are computed' if self.visible else 'hidden',
        )

    def set_alpha(self, alpha):
        """Set the p-value below which the `split` column flags a cluster."""
        alpha = float(alpha)
        if not 0 < alpha < 1:
            raise ValueError('The bimodality alpha must be between 0 and 1.')
        self.alpha = alpha
        if self.gui is not None:
            self.gui.state[ALPHA_STATE_KEY] = alpha
        self._refresh_all([SPLIT_COLUMN])
        self._update_dialog()
        floor = dip_pvalue_floor()
        logger.info(
            'Clusters are flagged `%s` when their dip test p-value is below %g%s.',
            SPLIT_FLAG,
            alpha,
            f' (p-values are not smaller than {floor:g})' if alpha <= floor else '',
        )

    def _refresh_all(self, names):
        supervisor = self.supervisor
        if supervisor is None or getattr(supervisor, 'cluster_view', None) is None:
            return
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        supervisor.refresh_cluster_metrics(cluster_ids, list(names))

    def _on_attach_gui(self, sender):
        """Add the actions of the `Quality` menu and restore the settings."""
        from phy.gui import Actions

        supervisor = self.supervisor
        gui = self.gui = supervisor.gui
        self.visible = bool(gui.state.get(VISIBLE_STATE_KEY, DEFAULT_VISIBLE))
        try:
            alpha = float(gui.state.get(ALPHA_STATE_KEY, DIP_ALPHA))
            self.alpha = alpha if 0 < alpha < 1 else DIP_ALPHA
        except (TypeError, ValueError):
            self.alpha = DIP_ALPHA
        if not self.visible:
            # The tables asked for the values before the setting was read.
            self._pending.clear()

        actions = self.actions = Actions(
            gui, name='Quality metrics', menu=MENU, insert_menu_before='&View'
        )

        def show_columns(checked=None):
            """Show the refractory period (rp, rp_cont) and bimodality (dip_p, split) columns
            in the cluster tables. They are computed in the background; hidden columns are
            not computed."""
            # The snippet gives no state: it toggles.
            self.set_visible(not self.visible if checked is None else checked)

        actions.add(
            show_columns,
            name=SHOW_ACTION,
            alias='qcols',
            checkable=True,
            checked=self.visible,
            icon='columns',
            tooltip='Show the quality columns: refractory period and bimodality',
        )
        self._show_action = actions.get(SHOW_ACTION)

        def explain_quality_metrics():
            """Show the numbers behind the rp, rp_cont, dip_p and split columns of the
            selected cluster, in a window that follows the selection."""
            self.show_explanation()

        actions.add(
            explain_quality_metrics,
            name=EXPLAIN_ACTION,
            alias='explain',
            icon='info',
            tooltip='Explain the quality metrics of the selected cluster',
        )

        def set_bimodality_alpha(alpha):
            """Dip test p-value below which the split column flags a cluster (between 0 and
            1, 0.01 by default)."""
            self.set_alpha(alpha)

        actions.add(
            set_bimodality_alpha,
            name=ALPHA_ACTION,
            alias='dipalpha',
            prompt=True,
            n_args=1,
            prompt_default=lambda: f'{self.alpha:g}',
            icon='two_peaks',
            tooltip='Set the p-value that flags a cluster as bimodal…',
        )

        connect(self._on_select, event='select', sender=supervisor)
        connect(self._apply_visibility, event='similarity_changed', sender=self.controller)
        connect(self._on_close, event='close_accepted', sender=gui)
        self._apply_visibility()

    def _on_select(self, sender, cluster_ids, **kwargs):
        # Tables created or rebuilt since the last selection, such as the Merge View.
        self._apply_visibility()
        self._update_dialog()

    # Explanation window
    # -------------------------------------------------------------------------

    def _selected_cluster(self):
        selected = list(getattr(self.supervisor, 'selected', None) or ())
        return int(selected[0]) if selected else None

    def explanation_text(self):
        """Return the explanation of the first selected cluster."""
        cluster_id = self._selected_cluster()
        if cluster_id is None:
            return 'Select a cluster to see the numbers behind its quality metrics.'
        text = self.explain(cluster_id)
        n_selected = len(self.supervisor.selected)
        if n_selected > 1:
            text += f'\n\n({n_selected} clusters are selected: this is the first one.)'
        return text

    def show_explanation(self):
        """Open the window that explains the metrics of the selected cluster."""
        from phy.gui.qt import QDialog, QPlainTextEdit, QVBoxLayout

        if self._dialog is None:
            dialog = QDialog(self.gui)
            dialog.setWindowTitle('Quality metrics explained')
            dialog.setModal(False)
            dialog.resize(560, 420)
            layout = QVBoxLayout(dialog)
            text = QPlainTextEdit(dialog)
            text.setReadOnly(True)
            layout.addWidget(text)
            dialog._text = text
            self._dialog = dialog
        self._update_dialog(force=True)
        self._dialog.show()
        self._dialog.raise_()
        return self._dialog

    def _update_dialog(self, force=False):
        dialog = self._dialog
        if dialog is None:
            return
        try:
            if force or dialog.isVisible():
                dialog._text.setPlainText(self.explanation_text())
        except RuntimeError:  # pragma: no cover
            self._dialog = None

    # Closing
    # -------------------------------------------------------------------------

    def _on_close(self, sender):
        """The tables of this GUI no longer show the values being computed."""
        unconnect(self._on_select)
        unconnect(self._apply_visibility)
        unconnect(self._on_close)
        if self._dialog is not None:
            try:
                self._dialog.close()
                self._dialog.deleteLater()
            except RuntimeError:  # pragma: no cover
                pass
            self._dialog = None
        self._show_action = None
        self.gui = None
        self._pending.clear()
        self._save_cache()

    def close(self):
        """Stop computing for good and save the cache."""
        self._closed = True
        self._pending.clear()
        unconnect(self._on_cluster)
        unconnect(self._on_attach_gui)
        self._save_cache()


# ------------------------------------------------------------------------------
# Explanation text
# ------------------------------------------------------------------------------


def _ms(seconds):
    return f'{1000 * seconds:.2f} ms'


def _explain_refractory(rp):
    """Return the lines that explain the `rp` and `rp_cont` columns."""
    lines = ['Refractory period (sliding refractory period metric)']
    n, used = rp['n_spikes'], rp['n_spikes_used']
    spikes = f'{n:,} spikes'
    if used < n:
        spikes = f'a random subset of {used:,} of the {n:,} spikes'
    if rp['firing_rate'] is None:
        lines.append(f'  rp: {RP_TOO_FEW}. The cluster has {n:,} spikes: nothing to test.')
        return lines
    lines.append(
        f'  Used {spikes} over {rp["duration"]:,.0f} s ({rp["firing_rate"]:.2f} spikes/s around '
        f'its spikes), refractory periods from {_ms(RP_MIN)} to {_ms(RP_MAX)}.'
    )
    threshold = f'{CONTAMINATION_THRESHOLD:g} %'
    confidence = f'{CONFIDENCE_THRESHOLD:g} %'
    status = rp['status']
    pairs = (
        f'{rp["violations"]:,} pairs of spikes are closer than {_ms(rp["rp"])}; '
        f'{rp["expected_violations"]:.1f} are expected with {threshold} contamination'
    )
    allowed = rp['max_violations']
    if status == RP_PASS:
        lines.append(f'  rp: pass. {pairs}, and up to {allowed:,} would pass.')
        lines.append(
            f'  Confidence that the contamination is below {threshold}: '
            f'{rp["confidence"]:.1f} % (more than {confidence} passes).'
        )
    elif status == RP_FAIL:
        limit = (
            f'at most {allowed:,} would pass' if allowed >= 0 else 'no number of pairs would pass'
        )
        lines.append(f'  rp: fail. At the most favorable refractory period, {pairs}; {limit}.')
        lines.append(
            f'  Confidence that the contamination is below {threshold}: '
            f'{rp["confidence"]:.1f} % (more than {confidence} is needed).'
        )
    else:
        lines.append(
            f'  rp: {RP_TOO_FEW}. {pairs}: too few spikes to tell whether the contamination is '
            f'below {threshold}. The metric cannot tell. This is not a failure.'
        )
        lines.append(
            f'  Confidence that the contamination is below {threshold}: '
            f'{rp["confidence"]:.1f} % (more than {confidence} passes).'
        )
    if rp['min_contamination'] is not None:
        lines.append(
            f'  rp_cont: {rp["min_contamination"]:g} %. The contamination is below this with '
            f'{confidence} confidence (at {_ms(rp["rp_min_contamination"])}).'
        )
    else:
        lines.append(
            f'  rp_cont: empty. No contamination up to {CONTAMINATION_LEVELS[-1]:g} % can be '
            f'excluded with {confidence} confidence.'
        )
    return lines


def _explain_dip(label, test):
    if test['p'] is None:
        return f'  {label}: not tested ({test["reason"]}; {test["n"]:,} values).'
    p = f'p <= {test["p"]:.2g}' if test['p_is_floor'] else f'p = {test["p"]:.2g}'
    return f'  {label}: dip = {test["dip"]:.4f}, {p}, from {test["n"]:,} spikes.'


def _explain_bimodality(record, alpha):
    """Return the lines that explain the `dip_p` and `split` columns."""
    lines = ["Bimodality (Hartigan's dip test of unimodality)"]
    n_sampled, n_spikes = record['n_sampled'], record['rp']['n_spikes']
    if n_sampled < n_spikes:
        lines.append(
            f'  Estimated from a sample of {n_sampled:,} of the {n_spikes:,} spikes, regularly '
            'spaced over the spikes of the cluster.'
        )
    else:
        lines.append(f'  Computed from all {n_spikes:,} spikes of the cluster.')
    lines.append(_explain_dip('Amplitude', record['amp']))
    channel = record.get('pc_channel')
    label = 'First principal component' + (f' on channel {channel}' if channel is not None else '')
    lines.append(_explain_dip(label, record['pc']))
    values = [record[name]['p'] for name in ('amp', 'pc') if record[name]['p'] is not None]
    if not values:
        lines.append('  dip_p and split: empty, no test could be done.')
        return lines
    p = min(values)
    if p < alpha:
        lines.append(
            f'  split: {SPLIT_FLAG} The smallest p-value, {p:.2g}, is below alpha = {alpha:g}: '
            'the values are unlikely to have a single mode.'
        )
        lines.append(
            '  Look at the Amplitude and Feature views before splitting: drift also makes '
            'amplitudes bimodal.'
        )
    else:
        lines.append(
            f'  split: {NO_SPLIT_FLAG}. The smallest p-value, {p:.2g}, is not below '
            f'alpha = {alpha:g}: no sign of two modes.'
        )
    return lines
