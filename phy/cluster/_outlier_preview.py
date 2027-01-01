"""Outlier preview: show the spikes that the trim rule would take out of the selected clusters,
while the user changes its thresholds."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
from dataclasses import replace
from functools import partial
from timeit import default_timer

import numpy as np
from phylib.utils import connect, emit, unconnect

from phy.gui.qt import QKeySequence, QLabel, QTimer

from ._noise_rules import DISTANCE_METHODS, ClusterScores, OutlierPreviewPanel, RepeatedScores

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Outlier preview
# ------------------------------------------------------------------------------

_NO_SPIKES = np.array([], dtype=np.int64)
_INDICATOR_STYLESHEET = (
    'background-color: #ff661a; color: black; font-weight: bold; padding: 2px 10px;'
)


def _is_waveform_view(view):
    # By name: the views import the modules of the supervisor.
    return type(view).__name__ == 'WaveformView'


def _method_action_name(method):
    return f'Outlier distance: {DISTANCE_METHODS[method]}'


def _count(n, noun, plural=None):
    return f'{n:,} {noun}' if n == 1 else f'{n:,} {plural or noun + "s"}'


class _WheelGesture:
    """Changes the target threshold of the preview with the mouse wheel in a view, while
    attached to the events of its canvas."""

    def __init__(self, preview):
        self.preview = preview

    def on_mouse_wheel(self, e):
        if tuple(e.modifiers) == tuple(self.preview.wheel_modifiers) and e.delta:
            self.preview.adjust(1 if e.delta > 0 else -1)


class OutlierPreview:
    """Show the spikes of the selected clusters that the trim rule of the Supervisor would
    move to noise, until the preview is toggled off.

    While the preview is on, every spike of the selected clusters gets the values that the
    rule compares (see `ClusterScores`), batch by batch between Qt events, and the spikes that
    the rule takes are drawn in the split color in every view, like the spikes inside a lasso:
    the preview is a split selection (see `SplitSelectionMixin`), and the views that show
    waveforms also draw those of spikes they do not display. A panel shows the thresholds of
    the rule as sliders, which move by dragging or with the mouse wheel, and `wheel_modifiers`
    with the wheel in a Waveform View moves the threshold changed last. The spikes drawn
    follow the thresholds at once, as the values do not depend on them, and follow the
    selection.

    The menu of every Waveform View has the two ways of measuring the distance of a spike to
    its cluster, `DISTANCE_METHODS`: on the waveforms, or on the features saved by the sorter.

    With `repeat`, the rule is applied again to the spikes that it leaves, until it takes none
    (see `RepeatedScores`), and the preview shows the spikes of all the passes.

    Nothing changes in the curation until the user moves the spikes to noise with the
    `move_outliers_to_noise` action, or splits them off with the split action (`K`).
    Starting a lasso or split boxes in a view leaves the preview.

    """

    # Seconds between two updates of the views while the spikes are scored.
    publish_interval = 0.25
    # Seconds after which finishing the scores for an action shows a progress dialog.
    progress_delay = 1.0
    # Seconds without a change of the rule before it is repeated: the passes after the first one
    # compute the values of the spikes again, and must not slow down the sliders.
    repeat_delay = 0.3
    # At most this many waveforms of outliers that a Waveform View does not have in its own
    # sample of spikes are drawn there, instead of `WaveformView.split_preview_max_spikes`.
    max_preview_waveforms = 10000
    # At most this many passes have their number of outliers in the panel.
    max_passes_shown = 8
    # Modifiers of the mouse wheel that changes the target threshold in a Waveform View.
    wheel_modifiers = ('Shift',)

    def __init__(self, supervisor):
        self.supervisor = supervisor
        self.is_active = False
        # Whether the rule is applied again to the spikes left until it takes none.
        self.repeat = False
        self.panel = None
        self._indicator = None
        # The `ClusterScores` of every selected cluster, and the `RepeatedScores` that start
        # from them with `repeat`.
        self._jobs = {}
        self._repeated = {}
        # The spikes that the rule takes, by cluster and all together, sorted.
        self._candidates = {}
        self._ids = _NO_SPIKES
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._step)
        self._published_time = 0.0
        self._handlers = ()
        self._wheel = _WheelGesture(self)
        self._wheel_canvases = []
        # The Waveform Views whose menu has the distance methods.
        self._method_views = []

    @property
    def gui(self):
        """The GUI of the Supervisor: the views preview the split selections of their GUI."""
        return getattr(self.supervisor, 'gui', None)

    @property
    def spike_ids(self):
        """The spikes that the rule takes among those scored so far, sorted."""
        return self._ids

    @property
    def n_passes(self):
        """The number of passes that found the spikes shown, 0 without `repeat`."""
        rule = self.supervisor.trim_rule
        return max((len(job.taken_by_pass(rule)) for job in self._repeated.values()), default=0)

    @property
    def is_scored(self):
        """Whether every spike of the selected clusters has its scores, in all the passes."""
        return not self._pending()

    def attach(self, gui):
        """Add the distance methods to the menu of the Waveform Views, and leave the preview
        when the GUI closes: the controller may outlive it."""

        @connect(event='view_attached')
        def on_view_attached(view, gui_):
            if gui_ is gui:
                self._add_method_actions(view)

        for view in gui.views:
            self._add_method_actions(view)

        @connect(event='close_accepted', sender=gui)
        def on_close(sender):
            unconnect(on_close)
            unconnect(on_view_attached)
            self.exit()
            self._method_views = []
            if self.panel is not None:
                self.panel.deleteLater()
                self.panel = None

    # Distance method
    # -------------------------------------------------------------------------

    def set_distance_method(self, method):
        """Measure the distance of a spike to its cluster on the waveforms (`rms`) or on the
        features saved by the sorter (`pca`), in the trim rule and in the preview."""
        supervisor = self.supervisor
        if method != supervisor.trim_rule.distance_method:
            supervisor._set_trim_rule(replace(supervisor.trim_rule, distance_method=method))
            logger.info('Outlier distance measured with the %s.', DISTANCE_METHODS[method])
        self.show_distance_method()

    def show_distance_method(self):
        """Check the method of the trim rule in the menus of the Waveform Views."""
        method = self.supervisor.trim_rule.distance_method
        for view in self._method_views:
            for name in DISTANCE_METHODS:
                action = view.actions.get(_method_action_name(name))
                if action is not None and action.isChecked() != (name == method):
                    action.setChecked(name == method)

    def _add_method_actions(self, view):
        """Add the choice of the distance method to the menu of a Waveform View."""
        actions = getattr(view, 'actions', None)
        if not _is_waveform_view(view) or actions is None or view in self._method_views:
            return
        method = self.supervisor.trim_rule.distance_method
        actions.add_view_submenu(
            'Outlier distance',
            icon='f545',
            tooltip='Choose how the distance of outlier spikes is measured',
            button_order=1,
        )
        for name, label in DISTANCE_METHODS.items():
            actions.add(
                partial(self._on_method_action, name),
                name=_method_action_name(name),
                alias=f'outlier_distance_{name}',
                checkable=True,
                checked=name == method,
                show_shortcut=False,
                docstring=f'Measure the distance of outlier spikes to their cluster with the '
                f'{label}, in the outlier preview and the trim rule.',
                view_submenu='Outlier distance',
            )
        self._method_views.append(view)

    def _on_method_action(self, method, checked=None):
        self.set_distance_method(method)

    # Actions
    # -------------------------------------------------------------------------

    def toggle(self, checked=None):
        """Draw the spikes that do not fit the mean waveform of the selected clusters in orange
        in every view, with sliders for the thresholds, until pressed again."""
        if self.is_active:
            self.exit()
        else:
            self.enter()
        self._check_action(self.is_active)

    def enter(self):
        """Start the preview. Return whether it is on."""
        supervisor = self.supervisor
        if self.is_active:
            return True
        reason = None
        if supervisor.spike_waveforms is None and supervisor.spike_features is None:
            reason = 'This dataset has no spike waveforms: outlier spikes cannot be previewed.'
        elif supervisor.selection.state.is_merge_mode:
            reason = 'Leave Merge mode to preview outlier spikes.'
        elif supervisor.merge_preview.is_active:
            reason = 'Leave the merge preview to preview outlier spikes.'
        if reason:
            logger.warning(reason)
            self._set_status(reason)
            self._check_action(False)
            return False
        self.is_active = True
        logger.info('Outlier preview with the rule: spikes %s.', supervisor.trim_rule.condition)
        self._connect()
        # A lasso or split boxes are drawn in the same color: they end here.
        emit('split_selection_activated', self)
        self._set_ui(True)
        self._set_status(
            'Outlier preview: the orange spikes would move to noise. Nothing has changed.'
        )
        self._restart()
        return True

    def exit(self, message=''):
        """Stop the preview. Return whether it was on."""
        if not self.is_active:
            return False
        self.is_active = False
        logger.info('End of the outlier preview.')
        self._timer.stop()
        self._disconnect()
        self._jobs = {}
        self._repeated = {}
        self._candidates = {}
        self._ids = _NO_SPIKES
        if self.gui is not None:
            emit('split_preview_changed', self, contains=None)
        self._set_ui(False)
        self._set_status(message)
        return True

    def adjust(self, steps):
        """Move the target threshold, the last one changed in the panel, by a number of steps
        of its slider."""
        if self.is_active and self.panel is not None:
            self.panel.adjust(steps)

    def set_repeat(self, repeat):
        """Choose whether the rule is applied again to the spikes that it leaves, until it takes
        none."""
        repeat = bool(repeat)
        if self.panel is not None:
            self.panel.set_repeat(repeat)
        if repeat != self.repeat:
            self.repeat = repeat
            logger.info('Outlier preview: repeat until no outlier is left: %s.', repeat)
            self._restart()

    def update(self):
        """Find the spikes that the rule takes, after the rule changed."""
        self.show_distance_method()
        if self.is_active:
            if self.panel is not None and self.panel.rule() != self.supervisor.trim_rule:
                self.panel.set_rule(self.supervisor.trim_rule)
            # The rule may need values that it did not need before.
            self._restart()

    # Events
    # -------------------------------------------------------------------------

    def _connect(self):
        supervisor = self.supervisor

        @connect(event='select', sender=supervisor)
        def on_select(sender, cluster_ids, **kwargs):
            self._restart()

        @connect(event='cluster', sender=supervisor)
        def on_cluster(sender, up):
            self._restart()

        @connect(event='split_selection_activated')
        def on_split_selection_activated(sender):
            if sender is not self and getattr(sender, 'gui', None) is self.gui:
                self.exit('Outlier preview left: a view started its own split selection.')

        @connect(event='clear_split_previews', sender=supervisor)
        def on_clear_split_previews(sender):
            return self.exit('Outlier preview left.')

        @connect(event='raw_data_filter_changed')
        def on_raw_data_filter_changed(sender, *args):
            # The waveforms are loaded with the filter of the Waveform View.
            self._jobs = {}
            self._restart()

        @connect(event='request_split')
        def on_request_split(sender):
            return self._on_request_split(sender)

        @connect(event='view_attached')
        def on_view_attached(view, gui):
            if gui is self.gui:
                self._attach_wheel(view)
                # The new view missed the event that told the others what to draw, and is not
                # connected to it yet.
                if hasattr(view, '_on_split_preview_changed'):
                    view._on_split_preview_changed(self, contains=self.contains)

        self._handlers = (
            on_select,
            on_cluster,
            on_split_selection_activated,
            on_clear_split_previews,
            on_raw_data_filter_changed,
            on_request_split,
            on_view_attached,
        )

    def _disconnect(self):
        for handler in self._handlers:
            unconnect(handler)
        self._handlers = ()

    def _on_request_split(self, sender):
        """The split action takes the previewed spikes, once all are scored."""
        if sender is not self.supervisor or not self.is_active:
            return None
        if not self.finish():
            return _NO_SPIKES
        return self._ids.copy()

    # Scores
    # -------------------------------------------------------------------------

    def _new_job(self, cluster_id, spike_ids):
        """Return the values of the spikes of a cluster, yet to compute."""
        supervisor = self.supervisor
        waveforms, features = supervisor.spike_waveforms, supervisor.spike_features
        return ClusterScores(
            cluster_id,
            spike_ids,
            load_waveforms=partial(waveforms, cluster_id) if waveforms is not None else None,
            load_features=partial(features, cluster_id) if features is not None else None,
        )

    def _advance(self, job):
        """Compute the next batch of values of a cluster."""
        try:
            job.advance(self.supervisor.trim_rule)
        except Exception as e:  # pragma: no cover
            logger.warning('Could not score the spikes of cluster %d: %s', job.cluster_id, e)
            job.fail('the spikes could not be loaded')

    def _scores(self):
        """The scores that tell which spikes the rule takes, for every selected cluster."""
        return self._repeated if self.repeat else self._jobs

    def _pending(self):
        rule = self.supervisor.trim_rule
        pending = [job for job in self._scores().values() if job.pending(rule)]
        # The first pass of every cluster comes first, as without `repeat`.
        return sorted(pending, key=lambda job: not self._jobs[job.cluster_id].pending(rule))

    def _restart(self):
        """Score the spikes of the selected clusters, keeping the scores already there."""
        supervisor = self.supervisor
        if not self.is_active:
            return
        if supervisor.selection.state.is_merge_mode or supervisor.merge_preview.is_active:
            self.exit('Outlier preview left.')
            self._check_action(False)
            return
        spikes_per_cluster = supervisor.clustering.spikes_per_cluster
        jobs = {}
        for cluster_id in dict.fromkeys(int(c) for c in supervisor.selected):
            if cluster_id not in spikes_per_cluster:
                continue
            spike_ids = spikes_per_cluster[cluster_id]
            job = self._jobs.get(cluster_id)
            if job is None or job.n_total != len(spike_ids):
                job = self._new_job(cluster_id, spike_ids)
            jobs[cluster_id] = job
        self._jobs = jobs
        repeated = {}
        if self.repeat:
            for cluster_id, job in jobs.items():
                old = self._repeated.get(cluster_id)
                if old is None or old.first is not job:
                    old = RepeatedScores(job, partial(self._new_job, cluster_id))
                repeated[cluster_id] = old
        self._repeated = repeated
        self._update()
        if self._pending():
            rule = supervisor.trim_rule
            is_first_pass = any(job.pending(rule) for job in jobs.values())
            self._timer.start(0 if is_first_pass else int(1000 * self.repeat_delay))
        else:
            self._timer.stop()

    def _step(self):
        """Score one batch of spikes, show what the rule takes so far, and go on."""
        if not self.is_active:
            return
        pending = self._pending()
        if pending:
            self._advance(pending[0])
        pending = self._pending()
        self._update(throttle=bool(pending))
        if pending:
            self._timer.start(0)

    def finish(self):
        """Score the remaining spikes at once, with a progress dialog if it lasts. Return
        False if the user cancels."""
        pending = self._pending()
        if not pending:
            return True
        # Imported here: the views import the supervisor's modules.
        from .views.waveform import _SplitProgress

        self._timer.stop()
        progress = _SplitProgress(self.gui, 'Outlier preview', self.progress_delay)
        rule = self.supervisor.trim_rule
        try:
            for job in pending:
                while job.pending(rule):
                    self._advance(job)
                    scores = self._scores().values()
                    done, total = map(sum, zip(*(j.progress(rule) for j in scores)))
                    text = f'Scoring the spikes of cluster {job.cluster_id}{self._pass_text()}'
                    if not progress.update(text, done, total):
                        self._timer.start(0)
                        return False
        finally:
            progress.close()
        self._update()
        return True

    # Previewed spikes
    # -------------------------------------------------------------------------

    def contains(self, spike_ids):
        """Return a boolean array telling which of these spikes the rule takes. The views call
        it on the spikes they display."""
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        ids = self._ids
        if not len(ids):
            return np.zeros(len(spike_ids), dtype=bool)
        index = np.minimum(np.searchsorted(ids, spike_ids), len(ids) - 1)
        return ids[index] == spike_ids

    def _own_split_preview_spikes(self):
        """The spikes that the rule takes, by cluster: the views that show waveforms draw those
        of the spikes they do not display."""
        return dict(self._candidates)

    def _update(self, throttle=False):
        """Find the spikes that the rule takes among those scored, and show them."""
        rule = self.supervisor.trim_rule
        candidates = {}
        for cluster_id, job in self._scores().items():
            taken = job.taken(rule)
            if len(taken):
                candidates[cluster_id] = np.sort(taken)
        ids = np.sort(np.concatenate(list(candidates.values()))) if candidates else _NO_SPIKES
        changed = not np.array_equal(ids, self._ids)
        self._candidates = candidates
        self._ids = ids
        self._show_summary()
        if throttle and default_timer() - self._published_time < self.publish_interval:
            return
        if changed or not throttle:
            self._published_time = default_timer()
            if self.gui is not None:
                emit('split_preview_changed', self, contains=self.contains)

    def _pass_text(self):
        """Tell the pass that is computed, when the rule is repeated."""
        rule = self.supervisor.trim_rule
        n = self.n_passes
        is_first_pass = any(job.pending(rule) for job in self._jobs.values())
        return f', pass {n + 1}' if n and not is_first_pass else ''

    def _passes_summary(self):
        """Describe the passes, once they are done and if the rule took spikes."""
        rule = self.supervisor.trim_rule
        passes = [job.taken_by_pass(rule) for job in self._repeated.values()]
        n = self.n_passes
        if not n:
            return []
        # The spikes found by the pass of the same rank in every cluster.
        counts = [sum(len(p[i]) for p in passes if len(p) > i) for i in range(n)]
        text = f'Found in {_count(n, "pass", "passes")}'
        if n > 1:
            shown = [f'{count:,}' for count in counts[: self.max_passes_shown]]
            if len(shown) < n:
                shown.append('…')
            text += f' ({" + ".join(shown)})'
        parts = [f'{text}.']
        if not any(job.reasons(rule) for job in self._repeated.values() if not job.too_few):
            parts.append('None is left after that.')
        return parts

    def summary(self):
        """Describe what the rule takes in the selected clusters."""
        jobs = list(self._scores().values())
        rule = self.supervisor.trim_rule
        if not jobs:
            return 'Select a cluster to preview its outlier spikes.'
        if not rule.is_used:
            return 'No criterion is checked.'
        parts = []
        scored = [job for job in jobs if not job.too_few]
        n = len(self._ids)
        if scored:
            done, total = map(sum, zip(*(job.progress(rule) for job in scored)))
            n_spikes = sum(job.n_total for job in scored)
            if len(scored) == 1:
                where = f'cluster {scored[0].cluster_id}'
            else:
                where = f'{len(scored)} clusters'
            if done < total or any(job.pending(rule) for job in scored):
                parts.append(
                    f'Scoring the {n_spikes:,} spikes of {where}{self._pass_text()} '
                    f'({100.0 * done / total:.0f}%): {_count(n, "outlier")} so far.'
                )
            else:
                percent = f' ({100.0 * n / n_spikes:.1f}%)' if n_spikes else ''
                parts.append(
                    f'{_count(n, "outlier")} in the {n_spikes:,} spikes of {where}{percent}.'
                )
                if len(scored) > 1 and n:
                    counts = ', '.join(
                        f'{len(self._candidates.get(job.cluster_id, ()))} in {job.cluster_id}'
                        for job in scored
                    )
                    parts.append(f'By cluster: {counts}.')
                if self.repeat:
                    parts.extend(self._passes_summary())
        for job in jobs:
            for reason in job.reasons(rule):
                parts.append(f'Cluster {job.cluster_id}: {reason}.')
        return ' '.join(parts)

    def _views_hint(self):
        """Tell how to see the outliers when no Waveform View can draw them, or when there are
        too many to draw them all."""
        gui = self.gui
        views = [v for v in (gui.views if gui is not None else ()) if _is_waveform_view(v)]
        if views and all(getattr(v, 'waveforms_type', None) != 'waveforms' for v in views):
            return ' Show the individual waveforms in the Waveform View to see them there.'
        if views and len(self._ids) > self.max_preview_waveforms:
            return f' The Waveform View draws about {self.max_preview_waveforms:,} of them.'
        return ''

    def _show_summary(self):
        text = self.summary() + self._views_hint()
        # The status bar keeps the result of the last action, such as the spikes moved.
        if self.panel is not None:
            self.panel.set_summary(text, len(self._ids), can_apply=bool(len(self._ids)))

    # User interface
    # -------------------------------------------------------------------------

    def _shortcut(self, name, default=''):
        """The keys of an action, as the user sees them."""
        actions = getattr(getattr(self.supervisor, 'action_creator', None), 'edit_actions', None)
        action = actions.get(name) if actions is not None else None
        if action is not None and not action.shortcut().isEmpty():
            return action.shortcut().toString(QKeySequence.NativeText)
        return default

    def _check_action(self, checked):
        actions = getattr(getattr(self.supervisor, 'action_creator', None), 'edit_actions', None)
        action = actions.get('preview_outliers') if actions is not None else None
        if action is not None and action.isChecked() != checked:
            action.setChecked(checked)
        dialog = getattr(self.supervisor, '_noise_rules_dialog', None)
        if dialog is not None:
            dialog.set_preview_checked(checked)

    def _set_status(self, message):
        gui = self.gui
        if gui is not None:
            gui.status_message = message

    def _attach_wheel(self, view):
        """Let the wheel gesture change the target threshold in a Waveform View."""
        canvas = getattr(view, 'canvas', None)
        if _is_waveform_view(view) and canvas is not None and canvas not in self._wheel_canvases:
            canvas.attach_events(self._wheel)
            self._wheel_canvases.append(canvas)

    def _detach_wheel(self):
        for canvas in self._wheel_canvases:
            if self._wheel in canvas._attached:
                canvas._attached.remove(self._wheel)
        self._wheel_canvases = []

    def _create_panel(self):
        supervisor = self.supervisor
        panel = OutlierPreviewPanel(
            supervisor.trim_rule,
            parent=self.gui,
            toggle_key=self._shortcut('preview_outliers'),
            apply_key=self._shortcut('move_outliers_to_noise'),
            wheel_gesture='+'.join((*self.wheel_modifiers, 'mouse wheel')),
        )
        panel.set_repeat(self.repeat)
        panel.rule_changed.connect(supervisor._set_trim_rule)
        panel.repeat_changed.connect(self.set_repeat)
        panel.apply_requested.connect(supervisor._request_move_outliers)
        panel.closed.connect(self._on_panel_closed)
        # At the top right corner of the GUI, away from the tables on the left.
        panel.adjustSize()
        gui = self.gui
        corner = gui.mapToGlobal(gui.rect().topRight())
        panel.move(max(corner.x() - panel.width() - 40, 0), corner.y() + 120)
        return panel

    def _on_panel_closed(self):
        if self.is_active:
            self.exit()
            self._check_action(False)

    def _set_ui(self, active):
        """Show the panel, the indicator and the checked buttons, or remove them."""
        gui = self.gui
        self._check_action(active)
        if gui is None:
            return
        if not active:
            self._detach_wheel()
            if self.panel is not None:
                self.panel.hide()
            if self._indicator is not None:
                gui.statusBar().removeWidget(self._indicator)
                self._indicator.deleteLater()
                self._indicator = None
            return
        if self.panel is None:
            self.panel = self._create_panel()
        self.panel.set_rule(self.supervisor.trim_rule)
        self.panel.show()
        for view in gui.views:
            self._attach_wheel(view)
        key = self._shortcut('preview_outliers')
        leave = f' Press {key} to leave.' if key else ''
        if self._indicator is None:
            self._indicator = QLabel(gui)
            self._indicator.setStyleSheet(_INDICATOR_STYLESHEET)
            gui.statusBar().addPermanentWidget(self._indicator)
        self._indicator.setText(f'OUTLIER PREVIEW: orange spikes would move to noise.{leave}')
        self._indicator.show()
