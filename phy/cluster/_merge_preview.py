"""Merge preview: show the selected clusters as one until the preview is toggled off."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
from html import escape
from types import MappingProxyType

from phylib.utils import connect, emit, unconnect

from phy.gui.qt import LatestTask, QKeySequence, QLabel

from ._merge_summary import (
    format_contamination,
    format_summary_html,
    format_summary_line,
    format_summary_text,
    merge_summary,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Merge preview
# ------------------------------------------------------------------------------

_INDICATOR_STYLESHEET = (
    'background-color: #c0392b; color: white; font-weight: bold; padding: 2px 10px;'
)


class MergePreview:
    """Show the selected clusters as if they were merged, until the preview is toggled off.

    `enter()` makes the Supervisor's clustering show the selected clusters as the cluster that
    merging them would create (see `Clustering.preview_merge()`), and selects that cluster in
    every view. `exit()` restores the clusters and selects them again. The curation does not
    change: the preview records no action.

    While the preview is shown, the cluster tables are covered and blocked, a red indicator
    in the status bar names the preview, and every curation and selection action is disabled
    except leaving the preview and merging. Merging, saving or any change of the curation
    by other means ends the preview first.

    The overlay of the cluster tables also shows the merge summary: the numbers of the
    clusters and of the merged cluster (see `phy/cluster/_merge_summary.py`), with the values
    that cross a threshold in red. `summary_function(cluster_ids, to=to)` gives it, before
    the clusters are hidden: the controller sets it to a `MergeSummarizer`. Without it, the
    summary holds the numbers of spikes. `summary` is the summary of the preview shown.

    `summary_function` may return a function without arguments instead of the summary. That
    function computes the summary on another thread, while the preview is shown, and the
    overlay shows it when it is ready; it must not read the clusters. Leaving the preview or
    merging does not wait for it.

    """

    # The actions available during a merge preview: leaving it, and merging.
    allowed_actions = ('preview_merge', 'merge')

    def __init__(self, supervisor):
        self.supervisor = supervisor
        # The selected-color slots that views use while the preview is shown.
        self.color_indices = None
        # The status bar indicator, while the preview is shown.
        self._indicator = None
        # `cluster_ids, to=None => summary`, and the summary of the preview shown.
        self.summary_function = None
        self.summary = None
        self._summary_task = LatestTask()

    @property
    def enable_threading(self):
        """Whether the summary may be computed on another thread."""
        return self._summary_task.enable_threading

    @enable_threading.setter
    def enable_threading(self, value):
        self._summary_task.enable_threading = bool(value)

    @property
    def is_summarizing(self):
        """Whether the summary of the preview shown is being computed."""
        return self._summary_task.is_busy

    @property
    def is_active(self):
        """Whether the merge preview is shown."""
        return self.supervisor.clustering.merge_preview is not None

    def attach(self, gui):
        """Restore the clusters when the GUI closes: the controller may outlive it."""

        @connect(event='close_accepted', sender=gui)
        def on_close(sender):
            unconnect(on_close)
            self.color_indices = None
            self.supervisor.clustering.end_merge_preview()
            self._indicator = None
            self._summary_task.cancel()
            self.summary = None

    # Actions
    # -------------------------------------------------------------------------

    def toggle(self, checked=None):
        """Show the selected clusters as if they were merged, or as they are again."""
        if self.is_active:
            self.exit()
        else:
            self.enter()
        self._check_action(self.is_active)

    def enter(self):
        """Show the selected clusters as if they were merged. Return whether it did."""
        supervisor = self.supervisor
        if self.is_active:
            return True
        task_logger = getattr(supervisor, 'task_logger', None)
        if getattr(task_logger, '_processing', False) or getattr(supervisor, '_is_busy', False):
            return False
        supervisor._settle_selection()
        cluster_ids = list(dict.fromkeys(supervisor.selected))
        if len(cluster_ids) < 2:
            self._set_status('Select at least two clusters to preview their merge.')
            return False
        # The views are about to show the merged cluster.
        supervisor.unit_preview.exit(restore_views=False)
        # The summary reads the clusters, which the preview hides. A function computes it later.
        summary = self._summarize(cluster_ids, supervisor.clustering.new_cluster_id())
        to = supervisor.clustering.preview_merge(cluster_ids)
        self.summary = None if callable(summary) else summary
        # The merged cluster takes the first color, as the selected cluster after a merge.
        self.color_indices = MappingProxyType({to: 0})
        logger.info('Merge preview of clusters %s as cluster %d.', cluster_ids, to)
        if self.summary is not None:
            logger.info('%s', format_summary_line(self.summary))
        try:
            if callable(summary):
                self._summary_task.submit(
                    lambda check: summary(),
                    lambda out: self._on_summary(out, cluster_ids, to),
                    lambda error: self._on_summary(None, cluster_ids, to, error=error),
                )
            self._set_ui(cluster_ids, to)
            emit('select', supervisor, [to])
        except Exception:
            self.exit()
            raise
        return True

    def exit(self, restore_views=True):
        """Show the clusters as they are again, and the views if `restore_views`.

        Return whether a preview was shown.

        """
        self.color_indices = None
        self._summary_task.cancel()
        self.summary = None
        if not self.supervisor.clustering.end_merge_preview():
            return False
        logger.info('End of the merge preview.')
        self._set_ui(None, None)
        self._check_action(False)
        if restore_views:
            emit('select', self.supervisor, self.supervisor.selected)
        return True

    # User interface
    # -------------------------------------------------------------------------

    def _summarize(self, cluster_ids, to):
        """Return the merge summary of some clusters, or None if it cannot be computed."""
        supervisor = self.supervisor
        try:
            if self.summary_function is not None:
                return self.summary_function(cluster_ids, to=to)
            return merge_summary(
                cluster_ids, {c: supervisor.n_spikes(c) for c in cluster_ids}, to=to
            )
        except Exception as e:  # The summary must never prevent the preview.
            logger.warning('The merge summary could not be computed: %s.', e)
            return None

    def _on_summary(self, summary, cluster_ids, to, error=None):
        """Show the summary that was computed while the preview was shown."""
        self.summary = summary
        if error is not None:
            logger.warning('The merge summary could not be computed: %s.', error)
        if summary is not None:
            logger.info('%s', format_summary_line(summary))
        self._set_text(cluster_ids, to)

    def _shortcut(self, name, default):
        """The keys of an action, as the user sees them."""
        creator = getattr(self.supervisor, 'action_creator', None)
        for which in ('edit_actions', 'select_actions'):
            actions = getattr(creator, which, None)
            action = actions.get(name) if actions is not None else None
            if action is not None and not action.shortcut().isEmpty():
                return action.shortcut().toString(QKeySequence.NativeText)
        return default

    def _check_action(self, checked):
        actions = getattr(getattr(self.supervisor, 'action_creator', None), 'edit_actions', None)
        action = actions.get('preview_merge') if actions is not None else None
        if action is not None and action.isChecked() != checked:
            action.setChecked(checked)

    def _set_status(self, message):
        gui = getattr(self.supervisor, 'gui', None)
        if gui is not None:
            gui.status_message = message

    def _set_ui(self, cluster_ids, to):
        """Show the preview, or remove it when `cluster_ids` is None."""
        supervisor = self.supervisor
        gui = getattr(supervisor, 'gui', None)
        if gui is None:
            return
        if cluster_ids is None:
            for table in self._tables():
                table._set_interaction_overlay(None)
            # Merge mode owns the Cluster View overlay and the action states: restore them.
            supervisor._set_merge_mode_ui(supervisor.selection.state.is_merge_mode)
            supervisor._update_save_feedback()
            if self._indicator is not None:
                gui.statusBar().removeWidget(self._indicator)
                self._indicator.deleteLater()
                self._indicator = None
            self._set_status('')
            return

        for actions in (supervisor.actions, supervisor.select_actions):
            for name in actions._actions_dict if actions is not None else ():
                if name not in self.allowed_actions:
                    actions.disable(name)
        file_actions = getattr(gui, 'file_actions', None)
        save = file_actions.get('save') if file_actions is not None else None
        if save is not None:
            save.setEnabled(False)
        if self._indicator is None:
            self._indicator = QLabel(gui)
            self._indicator.setStyleSheet(_INDICATOR_STYLESHEET)
            gui.statusBar().addPermanentWidget(self._indicator)
        self._set_text(cluster_ids, to)
        self._indicator.show()

    def _tables(self):
        """The cluster tables, which the preview covers."""
        tables = [
            getattr(self.supervisor, name, None)
            for name in ('cluster_view', 'similarity_view', 'merge_view')
        ]
        return [table for table in tables if hasattr(table, '_set_interaction_overlay')]

    def _set_text(self, cluster_ids, to):
        """Show the clusters of the preview and its summary, if it is known, on the overlay of
        the tables and in the status bar."""
        key = self._shortcut('preview_merge', 'P')
        merge_key = self._shortcut('merge', 'G')
        clusters = ' + '.join(map(str, cluster_ids))
        overlay = (
            f'MERGE PREVIEW\nClusters {clusters} shown as cluster {to}.\n\n'
            f'Press {key} to leave the preview, {merge_key} to merge.'
        )
        summary = self.summary
        contamination = tooltip = details = ''
        if summary is not None:
            details = format_summary_html(summary)
            contamination = format_contamination(summary)
            contamination = f' {contamination}.' if contamination else ''
            # The whole summary, for when the cluster tables are hidden or too small.
            tooltip = f'<pre>{escape(format_summary_text(summary))}</pre>'
        elif self.is_summarizing:
            tooltip = 'Computing the merge summary…'
            details = f'<br><i>{tooltip}</i>'
            contamination = ' Computing the summary…'
        if details:
            # Rich text: the summary is a table under the same three lines, smaller and without
            # empty lines, to leave the height of the overlay to the table.
            lines = '<br>'.join(escape(line) for line in overlay.split(chr(10)) if line)
            overlay = f'<div align="center" style="font-size: 14px;">{lines}{details}</div>'
        for table in self._tables():
            table._set_interaction_overlay(overlay)
        if self._indicator is not None:
            self._indicator.setText(
                f'MERGE PREVIEW: clusters {clusters} as {to}.{contamination} Press {key} to leave.'
            )
            self._indicator.setToolTip(tooltip)
        self._set_status(
            f'Merge preview: nothing has changed. Press {key} to leave it, '
            f'{merge_key} to merge clusters {clusters}.'
        )
