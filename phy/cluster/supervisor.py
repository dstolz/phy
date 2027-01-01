"""Manual clustering GUI component."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import inspect
import logging
import re
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from numbers import Integral
from types import MappingProxyType

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect

from phy.gui.actions import Actions, _parse_snippet, parse_text, parse_value
from phy.gui.button_bar import set_button
from phy.gui.icons import get_icon
from phy.gui.qt import (
    QAbstractItemView,
    QApplication,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    Qt,
    QToolButton,
    _block,
    _wait,
    message_box,
    pyqtSignal,
    set_busy,
)
from phy.gui.widgets import Barrier, Table, _normalize_sort_keys, _uniq
from phy.utils.selection import SelectionIntent, SelectionMutation

from ._history import GlobalHistory
from ._merge_preview import MergePreview
from ._noise_rules import (
    DEFAULT_NOISE_RULES,
    MIN_TRIM_SPIKES,
    ClusterScores,
    NoiseRulesDialog,
    RepeatedScores,
    TrimRule,
    default_noise_rule,
    noise_rules_from_state,
    noise_rules_to_state,
    trim_rule_from_state,
    trim_rule_to_state,
)
from ._outlier_preview import OutlierPreview
from ._proposition_view import MergePropositionsView
from ._propositions import PropositionStatus
from ._selection import CurationSelectionController, SelectionChange
from ._suggestion_dialog import (
    DEFAULT_THRESHOLD,
    AcceptPredictionsDialog,
    UnclassifiedPredictions,
    valid_threshold,
)
from ._unit_preview import UnitPreview
from ._utils import UpdateInfo, create_cluster_meta
from .clustering import Clustering
from .views.waveform import _SplitProgress

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


def _process_ups(ups):  # pragma: no cover
    """This function processes the UpdateInfo instances of the two
    undo stacks (clustering and cluster metadata) and concatenates them
    into a single UpdateInfo instance."""
    ups = tuple(up for up in ups if up is not None)
    if len(ups) == 0:
        return
    elif len(ups) == 1:
        return ups[0]
    up = ups[0]
    for other in ups[1:]:
        up.update(other)
    return up


def _count(items, noun):
    """Return the number of items as text, for example `1 spike` or `2 spikes`."""
    return f'{len(items)} {noun}{"" if len(items) == 1 else "s"}'


def _without_new_ids(values, new_cluster_id):
    """Return a dictionary `{cluster_id: value}` without the ids that no cluster has had yet."""
    return {c: v for c, v in values.items() if isinstance(c, str) or c < new_cluster_id}


def _ensure_all_ints(l):
    if l is None or l == []:
        return
    for i in range(len(l)):
        l[i] = int(l[i])


# -----------------------------------------------------------------------------
# Tasks
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class QueuedTask:
    """One callback-compatible action with its explicit pre-action selection."""

    sender: object
    name: str
    args: tuple
    kwargs: dict
    selection_before: object = None
    next_similar_before: int | None = None
    # The clusters below the selected batch, or None: see `Supervisor._clusters_below_batch`.
    below_batch_before: list | None = None
    # The rows below the first selected one in each table: see `Supervisor._rows_below_selection`.
    rows_below_before: dict | None = None

    def __iter__(self):
        # Preserve the long-standing internal four-value task unpacking contract.
        return iter((self.sender, self.name, self.args, self.kwargs))


class TaskLogger:
    """Internal object that handles all clustering actions and the automatic actions that
    should follow as part of the "wizard".

    `process()` runs the oldest queued task. Each task completes exactly once: its completion
    logs the task with its output, runs its follow-ups (`_after_<name>`, which choose the
    selection after a merge, split or move) and processes the queue again.

    * An action with a `callback` argument completes when it calls the callback, with the
      callback argument as output. A second call is ignored.
    * Any other action (merge, split, label, move, undo, redo, sort, filter, clear_filter)
      completes on the first `cluster` event that the supervisor emits while it is the
      innermost running action, with the `UpdateInfo` of that event as output. It completes
      during the emission, before the action method returns: `merge()` and `split()` record
      the selection set by the follow-ups in their undo history entry, for redo to restore.
      The events of an action started meanwhile, from an event handler or a follow-up,
      complete that action instead.
    * Such an action that emits no `cluster` event changed nothing (a split without spikes,
      an undo with nothing to undo, a rejected label, a sort). It completes when it returns,
      without output: it is neither logged nor followed up, and the queue is processed again.

    An action that raises before it completes never completes. Its exception clears the
    queue.

    """

    # Whether to auto select next clusters after a merge.
    auto_select_after_action = False

    def __init__(self, cluster_view=None, similarity_view=None, supervisor=None):
        self.cluster_view = cluster_view
        self.similarity_view = similarity_view
        self.supervisor = supervisor
        self._processing = False
        # List of tasks that have completed.
        self._history = []
        # Tasks that have yet to be performed.
        self._queue = []
        # Running tasks that complete on a `cluster` event, innermost last.
        self._running = []

    def enqueue(self, sender, name, *args, output=None, **kwargs):
        """Enqueue an action, which has a sender, a function name, a list of arguments,
        and an optional output."""
        logger.log(
            5,
            'Enqueue %s %s %s %s (%s)',
            sender.__class__.__name__,
            name,
            args,
            kwargs,
            output,
        )
        selection = getattr(self.supervisor, 'selection', None)
        selection_before = selection.snapshot() if selection is not None else None
        next_similar_before = None
        if self.similarity_view is not None and hasattr(self.similarity_view, '_selected_payload'):
            next_similar_before = self.similarity_view._selected_payload()['next']
        below_batch_before = None
        if hasattr(self.supervisor, '_clusters_below_batch'):
            below_batch_before = self.supervisor._clusters_below_batch()
        rows_below_before = None
        if hasattr(self.supervisor, '_rows_below_selection'):
            rows_below_before = self.supervisor._rows_below_selection()
        self._queue.append(
            QueuedTask(
                sender=sender,
                name=name,
                args=args,
                kwargs=kwargs,
                selection_before=selection_before,
                next_similar_before=next_similar_before,
                below_batch_before=below_batch_before,
                rows_below_before=rows_below_before,
            )
        )

    def dequeue(self):
        """Dequeue the oldest item in the queue."""
        return self._queue.pop(0) if self._queue else None

    def _callback(self, task, output):
        """Called after the execution of an action in the queue.

        Will add the action to the history, with its input, enqueue subsequent actions, and
        ensure these actions are immediately executed.

        """
        # Log the task and its output.
        self._log(task, output)
        if hasattr(self.supervisor, '_selection_task_completed'):
            self.supervisor._selection_task_completed(task, output)
        # Find the post tasks after that task has completed, and enqueue them.
        self.enqueue_after(task, output)
        # Loop.
        self.process()

    def _eval(self, task):
        """Run a task. The class docstring describes when it completes."""
        sender, name, args, kwargs = task
        logger.log(5, 'Calling %s.%s(%s)', sender.__class__.__name__, name, args, kwargs)
        f = getattr(sender, name)
        completed = []

        def callback(output):
            # Completing twice would log the task twice and run its follow-ups twice.
            if completed:
                logger.log(5, 'Task %s has already completed.', name)
                return
            completed.append(True)
            self._callback(task, output)

        argspec = inspect.getfullargspec(f)
        argspec = argspec.args + argspec.kwonlyargs
        if 'callback' in argspec:
            f(*args, **kwargs, callback=callback)
        else:
            # Without a callback, the action completes on its own `cluster` event.

            def _cluster_callback(tsender, up):
                # Leave the event of an action started while this one runs to that action:
                # this listener is still connected, and its output is not this action's.
                if self._running and self._running[-1] is task:
                    callback(up)

            self._running.append(task)
            connect(_cluster_callback, event='cluster', sender=self.supervisor)
            try:
                f(*args, **kwargs)
            finally:
                # An exception after a clustering event must not leave this task's
                # completion callback attached. Otherwise an unrelated later metadata
                # action is replayed as completion of the failed task.
                unconnect(_cluster_callback)
                self._running.pop()
            if not completed:
                # The action changed no cluster: a split without selected spikes, an undo
                # without history, a rejected label, a sort or a filter. No `cluster` event
                # will complete this task, so it completes now, without output: there is
                # nothing to log or follow up. Otherwise the queue would stay marked as
                # processing, and the `next` action would be ignored.
                completed.append(True)
                self.process()

    def process(self):
        """Process all tasks in queue."""
        self._processing = True
        task = self.dequeue()
        if not task:
            self._processing = False
            return
        # Process the first task in queue, or stop if the queue is empty.
        try:
            self._eval(task)
        except Exception:
            self._processing = False
            self._queue.clear()
            raise

    def enqueue_after(self, task, output):
        """Enqueue tasks after a given action."""
        sender, name, args, kwargs = task
        f = lambda *args, **kwargs: logger.log(5, 'No method _after_%s', name)
        getattr(self, f'_after_{name}', f)(task, output)

    def _after_merge(self, task, output):
        """Tasks that should follow a merge."""
        selection_before = task.selection_before
        if selection_before is not None and selection_before.is_merge_mode:
            self.supervisor._finish_merge(output, selection_before)
            return
        self.supervisor._select_after_merge(
            output,
            selection_before,
            auto_select=self.auto_select_after_action,
            next_similar=task.next_similar_before,
        )

    def _after_split(self, task, output):
        """Tasks that should follow a split."""
        self.supervisor._select_after_split(output)

    _after_split_good = _after_split
    _after_split_noise = _after_split

    def _after_move(self, task, output):
        """Tasks that should follow a move."""
        self._select_after_move(task, output)

    def _after_accept_suggestion(self, task, output):
        """Accepting the suggestion of the selected clusters moves on like a move."""
        if output is not None:
            self._select_after_move(task, output)

    def _select_after_move(self, task, output):
        kwargs = {}
        if task.rows_below_before is not None:
            kwargs['rows_below'] = task.rows_below_before
        self.supervisor._select_after_move(
            task.selection_before, output.metadata_changed, task.below_batch_before, **kwargs
        )

    def _after_undo(self, task, output):
        """Selection restoration is owned by contextual GlobalHistory entries."""

    def _after_redo(self, task, output):
        """Selection restoration is owned by contextual GlobalHistory entries."""

    def _log(self, task, output):
        """Add a completed task to the history stack."""
        sender, name, args, kwargs = task
        assert sender
        assert name
        logger.log(
            5,
            'Log %s %s %s %s (%s)',
            sender.__class__.__name__,
            name,
            args,
            kwargs,
            output,
        )
        # This history lasts as long as the session: keep no list of the spikes given to an
        # action, or of every spike of the changed clusters, in it.
        args = [f'<{a.size} values>' if isinstance(a, np.ndarray) else a for a in args]
        if isinstance(output, UpdateInfo):
            output = UpdateInfo(**{**output, 'spike_ids': []})
            output.pop('spike_clusters', None)
        task = (sender, name, args, kwargs, output)
        # Avoid successive duplicates (even if sender is different).
        if not self._history or self._history[-1][1:] != task[1:]:
            self._history.append(task)

    def log(self, sender, name, *args, output=None, **kwargs):
        """Add a completed task to the history stack."""
        self._log((sender, name, args, kwargs), output)

    def last_task(self, name=None, name_not_in=()):
        """Return the last executed task."""
        for sender, name_, args, kwargs, output in reversed(self._history):
            if (name and name_ == name) or (name_not_in and name_ and name_ not in name_not_in):
                assert name_
                return (sender, name_, args, kwargs, output)

    def show_history(self):
        """Show the history stack."""
        print('=== History ===')
        for sender, name, args, kwargs, output in self._history:
            print(f'{sender.__class__.__name__: <24} {name: <8}', *args, output, kwargs)

    def has_finished(self):
        """Return whether the queue has finished being processed."""
        return len(self._queue) == 0 and not self._processing


# -----------------------------------------------------------------------------
# Cluster view and similarity view
# -----------------------------------------------------------------------------

_CLUSTER_VIEW_STYLES = """
table tr[data-group='good'] {
    color: #86D16D;
}

table tr[data-group='mua'] {
    color: #afafaf;
}

table tr[data-group='noise'] {
    color: #777;
}
"""


def _saved_sort_keys(state):
    """Return the sort keys saved in a cluster view state, primary key first.

    `sort_keys` holds every key. Older phy versions save only the primary key, in
    `current_sort`, and leave a `sort_keys` entry in place without updating it, so
    `sort_keys` is used only when it agrees with `current_sort`.

    """
    current = _normalize_sort_keys(state.get('current_sort'))
    keys = _normalize_sort_keys(state.get('sort_keys'))
    if keys and (not current or keys[0] == current[0]):
        return keys
    return current


def _merge_column_order(remembered, shown):
    """Return the shown column order, with each remembered column that is not shown placed
    right after the column that precedes it in the remembered order."""
    order = list(shown)
    previous = None
    for name in remembered:
        if name not in order:
            order.insert(order.index(previous) + 1 if previous is not None else 0, name)
        previous = name
    return order


class ClusterView(Table):
    """Display a table of all clusters with metrics and labels as columns. Derive from Table.

    Constructor
    -----------

    parent : Qt widget
    data : list
        List of dictionaries mapping fields to values.
    columns : list
        List of columns in the table.
    sort : 2-tuple or list
        Initial sort of the table as a pair (column_name, order), where order is
        either `asc` or `desc`, or a list of such pairs, primary key first.
    skip_masked : bool
        Whether navigation should skip noise and MUA rows.

    """

    _required_columns = ('n_spikes',)
    _view_name = 'cluster_view'
    _styles = _CLUSTER_VIEW_STYLES
    _selection_debounce_delay = 50
    # The filter expression, whenever it is set: from the filter field, an action or code.
    filter_changed = pyqtSignal(str)

    def __init__(
        self,
        *args,
        data=None,
        columns=(),
        sort=None,
        skip_masked=True,
        debounce_delay=None,
    ):
        # NOTE: debounce select events.
        if debounce_delay is None:
            debounce_delay = self._selection_debounce_delay
        Table.__init__(
            self,
            *args,
            title=self.__class__.__name__,
            debounce_events=('select',),
            debounce_delay=debounce_delay,
            skip_masked=skip_masked,
        )
        self._set_styles()
        self._reset_table(data=data, columns=columns, sort=sort)
        if self._view_name == 'cluster_view':
            self._count_label = QLabel(self)
            filter_row = QHBoxLayout()
            self.layout().removeWidget(self.filter_edit)
            filter_row.addWidget(self.filter_edit, 1)
            filter_row.addWidget(self._count_label)
            self.layout().insertLayout(0, filter_row)
            for signal in (
                self._proxy.modelReset,
                self._proxy.rowsInserted,
                self._proxy.rowsRemoved,
            ):
                signal.connect(self._update_cluster_count)
            self._update_cluster_count()

    def _set_filter(self, text, update_text_field=True):
        super()._set_filter(text, update_text_field=update_text_field)
        self.filter_changed.emit(self._filter_text)

    def _update_cluster_count(self):
        total = self._model.rowCount()
        noun = 'cluster' if total == 1 else 'clusters'
        self._count_label.setText(f'{self._proxy.rowCount()} of {total} {noun}')

    def _reset_table(self, data=None, columns=(), sort=None):
        """Recreate the table with specified columns, data, and sort."""
        emit(f'{self._view_name}_init', self)
        # Ensure 'id' is the first column.
        if 'id' in columns:
            columns.remove('id')
        columns = ['id'] + list(columns)
        # Add required columns if needed.
        for col in self._required_columns:
            if col not in columns:
                columns += [col]
            assert col in columns
        assert columns[0] == 'id'

        # Keep group metadata available so the table can style rows based on cluster group.
        value_names = columns + [{'data': ['group']}]
        # Default sort, also used when no requested key names a column of this dataset.
        sort = [key for key in _normalize_sort_keys(sort) if key[0] in columns]
        sort = sort or [('n_spikes', 'desc')]
        self._init_table(columns=columns, value_names=value_names, data=data, sort=sort)

    def _set_styles(self):
        self.add_style(self._styles)

    @property
    def state(self):
        """Return the cluster view state, with the current sort and selection.

        `current_sort` is the primary sort key and `sort_keys` lists every key, primary
        key first.

        """

        b = Barrier()
        self.get_current_sort(b('current_sort'))
        self.get_selected(b('selected'))
        b.wait()

        current_sort = tuple(b.result('current_sort')[0][0] or (None, None))
        selected = b.result('selected')[0][0]

        return {
            'current_sort': current_sort,
            'sort_keys': self.sort_keys,
            'selected': selected,
            'column_order': self.column_order(),
        }

    def set_state(self, state):
        """Set the cluster view state, with a specified sort."""
        sort_keys = _saved_sort_keys(state)
        if sort_keys:
            self.set_sort_keys(sort_keys)
        self.set_column_order(state.get('column_order', ()))
        selected = state.get('selected', [])
        if selected:
            self.select(selected)


class SimilarityView(ClusterView):
    """Display a table of clusters with metrics and labels as columns, and an additional
    similarity column.

    This view displays clusters similar to the clusters currently selected
    in the cluster view. The similarity function can add columns, given after `similarity`
    in `columns` (see `Supervisor.similarity_columns`).

    Events
    ------

    * request_similar_clusters(cluster_id)

    """

    _required_columns = ('n_spikes', 'similarity')
    _view_name = 'similarity_view'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._similarity_columns_fitted = False

    def _reset_table(self, data=None, columns=(), sort=None):
        """Recreate the table with specified columns, data, and sort."""
        super()._reset_table(data=data, columns=columns, sort=sort)
        # Fit the column widths again on the next rows, so that new columns fit their values.
        self._similarity_columns_fitted = False
        # Check the filter again: it may name a column that has just come or gone.
        if self._filter_text:
            self._set_filter(self._filter_text, update_text_field=False)

    def set_selected_index_offset(self, n):
        """Set the index of the selected cluster, used for correct coloring in the similarity
        view."""
        Table.set_selected_index_offset(self, n)

    def reset(self, cluster_ids, reference_id=None):
        """Recreate the view for an explicit reference and Cluster-role exclusions."""
        if not len(cluster_ids):
            self.remove_all_and_add([], fit_columns=False)
            return
        reference_id = cluster_ids[-1] if reference_id is None else reference_id
        if reference_id not in cluster_ids:
            raise ValueError('The similarity reference must be selected in the Cluster View.')
        similar = emit('request_similar_clusters', self, reference_id)
        # Clear the table.
        if similar:
            rows = [cl for cl in similar[0] if cl['id'] not in cluster_ids]
            fit_columns = bool(rows) and not self._similarity_columns_fitted
            self.remove_all_and_add(rows, fit_columns=fit_columns)
            if fit_columns:
                # The first real similarity payload establishes stable widths for subsequent
                # populated and empty refreshes.
                self.table_view.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
                self._similarity_columns_fitted = True
        else:  # pragma: no cover
            self.remove_all_and_add([], fit_columns=False)
        return similar


class MergeView(Table):
    """Display the ordered contents of the temporary Merge workspace."""

    def __init__(self, *args, data=None, columns=(), **kwargs):
        super().__init__(*args, title='MERGE MODE', debounce_events=(), **kwargs)
        columns = ['id'] + [column for column in columns if column != 'id']
        self._init_table(
            columns=columns,
            value_names=columns + [{'data': ['group']}],
            data=data,
            sort=None,
        )
        self.filter_edit.hide()
        header = self.table_view.horizontalHeader()
        header.setSortIndicatorShown(False)
        header.setSectionsClickable(False)
        # A current row is required by QAbstractItemView to initiate a drag. The
        # selection is local interaction state only; every Merge row remains part of
        # the scientific selection projected through ``_selected_ids``.
        self.table_view.setSelectionMode(QAbstractItemView.SingleSelection)

    def _on_row_clicked(self, index):
        """Rows are workspace members, not an independent selection."""

    def _on_header_clicked(self, section):
        """Merge order changes only through explicit reorder intents."""

    def set_merge_ids(self, cluster_ids, data, color_indices):
        """Project one complete ordered Merge session."""
        self.remove_all_and_add(data, fit_columns=not self._column_widths_fitted)
        self.set_selected_index_mapping(color_indices)
        self.set_selected_ids(cluster_ids)


# -----------------------------------------------------------------------------
# ActionCreator
# -----------------------------------------------------------------------------

# Keys of a table row that are not labels: a label of one of these names would replace them.
_RESERVED_COLUMNS = ('id', 'similarity', 'is_masked')
# Cluster groups in the order of their toolbar buttons, as tooltips name them.
_GROUP_TITLES = {
    'good': 'good',
    'mua': 'multi-unit activity',
    'noise': 'noise',
    'unsorted': 'unsorted',
}
# Tooltips of the move actions, by the clusters they move.
_MOVED_CLUSTERS = {
    'best': 'Mark the clusters selected in the Cluster View as',
    'similar': 'Mark the clusters selected in the Similarity View as',
    'all': 'Mark every cluster selected in either view as',
}
# Cluster View filters that `cycle_group_filter` steps through, in order, as (button text,
# filter expression, status bar text, button icon). An unclassified cluster has no group, or
# the group `unsorted` once it has been moved there.
_GROUP_FILTERS = (
    ('All units', '', 'Showing all units.', 'filter+groups'),
    ('Good only', "group == 'good'", 'Showing good units only.', 'filter+accept'),
    (
        'Unclassified only',
        "group == null || group == 'unsorted'",
        'Showing unclassified units only.',
        'filter+question',
    ),
)
# Button text and icon while the Cluster View has a filter that is none of the above.
_CUSTOM_FILTER_LABEL = 'Custom filter'
_CUSTOM_FILTER_ICON = 'filter'


def _group_filter_index(text):
    """Return the index in `_GROUP_FILTERS` of a Cluster View filter, or None if the filter is
    none of them."""
    text = (text or '').strip()
    for index, (_, expression, _, _) in enumerate(_GROUP_FILTERS):
        if text == expression:
            return index
    return None


# Toolbar buttons, in groups that separators divide. The main toolbar moves through
# clusters, with icons only and a caption naming the table each group moves through; the
# curation toolbar changes clusters, with text beside the icons.
_NAVIGATION_TOOLBAR = (
    ('Clusters', ('reset_wizard', 'previous_best', 'next_best')),
    (
        'Similar',
        (
            'previous',
            'next',
            'select_previous_similar',
            'select_first_similar',
            'unselect_similar',
        ),
    ),
    (None, ('select_all', 'select_all_good')),
    (None, ('cycle_group_filter',)),
)
_CURATION_TOOLBAR = (
    ('toggle_merge_mode', 'merge', 'preview_merge', 'split'),
    (
        *(f'move_best_to_{group}' for group in _GROUP_TITLES),
        'label',
        'noise_rules',
        'preview_outliers',
    ),
    ('accept_predictions', 'unclassify_all'),
    ('undo', 'redo'),
)
# Functions of the tables: the actions in their view menu and their button bar, with None between
# groups. The submenus of the Select menu are named by their title.
_CLUSTER_VIEW_MENU = (
    ('reset_wizard', 'previous_best', 'next_best'),
    ('select_all', 'select_all_good', 'Select shank', 'Select next'),
    ('filter', 'cycle_group_filter', 'clear_filter', 'Sort by'),
    ('skip_noise_and_mua',),
)
_SIMILARITY_VIEW_MENU = (
    ('previous', 'next'),
    ('select_previous_similar', 'select_first_similar', 'select_n_similar', 'unselect_similar'),
    ('skip_noise_and_mua',),
)
_MERGE_VIEW_MENU = (('merge', 'preview_merge'),)
_PROPOSITIONS_MENU = (
    ('previous_merge_proposition', 'next_merge_proposition'),
    ('reject_merge_proposition', 'reset_merge_proposition'),
)
# Buttons of the actions and submenus above: icon, and tooltip if it is not the one of the action.
# The button bars have Font Awesome icons, and the toolbars the color icons of `phy.gui.icons`.
_TABLE_BUTTONS = {
    'reset_wizard': ('f015', None),
    'previous_best': ('f0aa', None),
    'next_best': ('f0ab', None),
    'select_all': ('f14a', None),
    'select_all_good': ('f560', None),
    'previous': ('f060', None),
    'next': ('f061', None),
    'select_previous_similar': ('f100', None),
    'select_first_similar': ('f101', None),
    'unselect_similar': ('f00d', None),
    'merge': ('f0c1', None),
    'preview_merge': ('f06e', None),
    'Select shank': ('f7a5', 'Select the clusters of a shank'),
    'Select next': ('f103', 'Add the clusters below the selected ones to the selection'),
    'filter': ('f0b0', None),
    'cycle_group_filter': ('f0b0+f0da', None),
    'clear_filter': ('f0b0+f00d', None),
    'Sort by': ('f0dc', 'Choose the column that sorts the clusters'),
    'skip_noise_and_mua': ('f061+f05e', None),
    'select_n_similar': ('f292', None),
    'previous_merge_proposition': ('f0aa', None),
    'next_merge_proposition': ('f0ab', None),
    'reject_merge_proposition': ('f00d', None),
    'reset_merge_proposition': ('f2ea', None),
}
# Button texts that differ from the action names.
_TOOLBAR_LABELS = {
    'toggle_merge_mode': 'Merge mode',
    'preview_merge': 'Preview merge',
    'label': 'Label…',
    'noise_rules': 'Noise rules…',
    'preview_outliers': 'Preview outliers',
    'accept_predictions': 'Accept predictions…',
    'unclassify_all': 'Unclassify all',
    'move_best_to_good': 'Good',
    'move_best_to_mua': 'MUA',
    'move_best_to_noise': 'Noise',
    'move_best_to_unsorted': 'Unsorted',
}


# Groups that the unit classifier suggests.
SUGGESTED_GROUPS = ('good', 'mua', 'noise')
# Label holding the group that a cluster got from a bulk acceptance of suggestions.
BULK_ACCEPTED_FIELD = 'bulk_accepted'


def _parse_label_args(text):
    """Parse `name value`, where the value is stored as it is written, spaces included.

    A third and last word that is an id, a range or a list of ids gives the clusters to label.

    """
    name, _, value = text.strip().partition(' ')
    if not value:
        return (name,)
    words = value.split()
    if len(words) == 2 and re.fullmatch(r'\d+(?:-\d+|(?:,\d+)+)?', words[1]):
        return (name, parse_value(words[0]), *_parse_snippet(words[1]))
    return name, parse_value(value)


def _parse_move_args(text):
    """Parse `group which`, where only the clusters to move can be a range or a list."""
    group, *which = text.strip().split(' ')
    return (parse_value(group), *(arg for word in which for arg in _parse_snippet(word)))


class ActionCreator:
    """Companion class to the Supervisor that manages the related GUI actions."""

    default_shortcuts = {
        # Clustering.
        'merge': 'g',
        # Toggles the merge preview: see `MergePreview`.
        'preview_merge': 'p',
        'split': 'k',
        'split_good': 'shift+k',
        'split_noise': 'ctrl+k',
        'label': 'l',
        # Move.
        'move_best_to_noise': 'alt+n',
        'move_best_to_mua': 'alt+m',
        'move_best_to_good': 'alt+g',
        'move_best_to_unsorted': 'alt+u',
        'move_similar_to_noise': 'ctrl+n',
        'move_similar_to_mua': 'ctrl+m',
        'move_similar_to_good': 'ctrl+g',
        'move_similar_to_unsorted': 'ctrl+u',
        'move_all_to_noise': 'ctrl+alt+n',
        'move_all_to_mua': 'ctrl+alt+m',
        'move_all_to_good': 'ctrl+alt+g',
        'move_all_to_unsorted': 'ctrl+alt+u',
        'noise_rules': 'shift+n',
        'apply_noise_rules': 'ctrl+shift+n',
        # Toggles the outlier preview: see `OutlierPreview`.
        'preview_outliers': 'shift+o',
        'move_outliers_to_noise': 'ctrl+shift+o',
        # Wizard.
        'first': 'home',
        'last': 'end',
        'reset_wizard': 'ctrl+alt+space',
        'next': 'space',
        'previous': 'shift+space',
        # Qt maps Meta to the physical Control key on macOS.
        'select_first_similar': 'meta+space' if sys.platform == 'darwin' else 'ctrl+space',
        'select_previous_similar': (
            'meta+shift+space' if sys.platform == 'darwin' else 'ctrl+shift+space'
        ),
        'unselect_similar': 'backspace',
        'select_all': 'ctrl+a',
        'select_all_good': 'shift+g',
        **{f'select_shank_{shank}': str(shank) for shank in range(1, 10)},
        **{f'select_next_{n}': f'ctrl+{n}' for n in range(1, 10)},
        'cycle_group_filter': 'f',
        'toggle_merge_mode': 'v',
        'next_best': 'down',
        'previous_best': 'up',
        # Merge propositions.
        'next_merge_proposition': 'alt+down',
        'previous_merge_proposition': 'alt+up',
        'reject_merge_proposition': 'alt+backspace',
        'reset_merge_proposition': 'alt+shift+backspace',
        # Unit classifier.
        'accept_suggestion': 'alt+a',
        # Misc.
        'undo': 'ctrl+z',
        'redo': ('ctrl+shift+z', 'ctrl+y'),
        'clear_split_or_filter': 'esc',
    }

    default_snippets = {
        'accept_suggestions_above': 'a',
        'noise_rules': 'nr',
        'reject_low_amplitude': 'na',
        'reject_high_amplitude': 'nh',
        'reject_few_spikes': 'ns',
        'trim_artifact_spikes': 'nt',
        'merge': 'g',
        'split': 'k',
        'split_good': 'kg',
        'split_noise': 'kn',
        'label': 'l',
        'select': 'c',
        'filter': 'f',
        'sort': 's',
    }

    def __init__(self, supervisor=None):
        self.supervisor = supervisor

    def add(self, which, name, **kwargs):
        """Add an action to a given menu."""
        # This special keyword argument lets us use a different name for the
        # action and the event name/method (used for different move flavors).
        method_name = kwargs.pop('method_name', name)
        method_args = kwargs.pop('method_args', ())
        emit_fun = partial(emit, 'action', self, method_name, *method_args)
        f = getattr(self.supervisor, method_name, None)
        docstring = inspect.getdoc(f) if f else name
        if not kwargs.get('docstring'):
            kwargs['docstring'] = docstring
        getattr(self, f'{which}_actions').add(emit_fun, name=name, **kwargs)

    def attach(self, gui):
        """Attach the GUI and create the menus."""
        # Create the menus.
        ds = self.default_shortcuts
        dsp = self.default_snippets
        self.edit_actions = Actions(
            gui,
            name='Edit',
            menu='&Edit',
            insert_menu_before='&View',
            default_shortcuts=ds,
            default_snippets=dsp,
        )
        self.select_actions = Actions(
            gui,
            name='Select',
            menu='Sele&ct',
            insert_menu_before='&View',
            default_shortcuts=ds,
            default_snippets=dsp,
        )

        # Create the actions.
        self._create_edit_actions()
        self._create_select_actions()
        self._create_toolbar(gui)

        @connect(sender=gui)
        def on_default_actions_created(sender):
            self._place_file_actions(gui)

        self._place_file_actions(gui)

    def _create_edit_actions(self):
        w = 'edit'
        self.add(w, 'undo', set_busy=True, icon='undo', tooltip='Undo the last change')
        self.add(w, 'redo', set_busy=True, icon='redo', tooltip='Redo the last change you undid')
        self.edit_actions.separator()

        # Clustering.
        self.add(w, 'merge', set_busy=True, icon='merge', tooltip='Merge the selected clusters')
        if self.supervisor is not None:
            # Not a curation action: it neither goes through the TaskLogger nor waits for one.
            self.edit_actions.add(
                self.supervisor.merge_preview.toggle,
                name='preview_merge',
                checkable=True,
                icon='merge_preview',
                docstring='Show the selected clusters as if they were merged, until pressed again',
                tooltip='Show how the selected clusters would look merged, without merging them.\n'
                'Press again to stop',
            )
            # Holding the key down must not toggle the preview at every repeat.
            self.edit_actions.get('preview_merge').setAutoRepeat(False)
        self.add(
            w,
            'split',
            set_busy=True,
            icon='split',
            tooltip='Move the spikes you selected in a view, with a lasso for example, to a new '
            'cluster',
        )
        self.add(
            w,
            'split_good',
            set_busy=True,
            tooltip='Move the spikes you selected in a view to a new good cluster',
        )
        self.add(
            w,
            'split_noise',
            set_busy=True,
            tooltip='Move the spikes you selected in a view to a new noise cluster',
        )
        self.edit_actions.separator()

        # Move.
        self.add(w, 'move', prompt=True, n_args=2, parser=_parse_move_args)
        for which in ('best', 'similar', 'all'):
            for group in ('noise', 'mua', 'good', 'unsorted'):
                self.add(
                    w,
                    f'move_{which}_to_{group}',
                    method_name='move',
                    method_args=(group, which),
                    submenu=f'Move {which} to',
                    docstring=f'Move {which} to {group}.',
                    icon=group,
                    tooltip=f'{_MOVED_CLUSTERS[which]} {_GROUP_TITLES[group]}',
                )
        if self.supervisor is not None:
            # Opening the dialog changes nothing: it is not a curation action.
            self.edit_actions.add(
                self.supervisor.show_noise_rules,
                name='noise_rules',
                icon='rules+noise',
                tooltip='Choose rules that move clusters or artifact spikes to noise',
            )
            # The button `Apply checked rules` of the dialog, without the dialog.
            self.add(
                w,
                'apply_noise_rules',
                set_busy=True,
                docstring='Move every cluster that matches at least one rule checked in the Noise '
                'rules dialog to the noise group, without opening the dialog.',
                tooltip='Mark every cluster that matches a checked noise rule as noise',
            )
            # Holding the key down must not apply the rules at every repeat.
            self.edit_actions.get('apply_noise_rules').setAutoRepeat(False)
            # Not a curation action: the preview changes nothing.
            self.edit_actions.add(
                self.supervisor.outlier_preview.toggle,
                name='preview_outliers',
                checkable=True,
                icon='outliers',
                docstring='Draw the spikes that do not fit the mean waveform of the selected '
                'clusters in orange in every view, with sliders for the thresholds, until '
                'pressed again',
                tooltip='Show in orange the spikes that do not fit the selected clusters.\n'
                'Press again to stop',
            )
            self.edit_actions.get('preview_outliers').setAutoRepeat(False)
        self.add(
            w,
            'unclassify_all',
            set_busy=True,
            icon='unclassify',
            tooltip='Remove the group of every unit, even those the filter hides.\n'
            'Undo restores them',
        )
        self.add(
            w,
            'move_outliers_to_noise',
            set_busy=True,
            tooltip='Move the spikes that do not fit the selected clusters to a new noise cluster',
        )
        # Holding the key down must not move more spikes at every repeat.
        self.edit_actions.get('move_outliers_to_noise').setAutoRepeat(False)
        # The dialog replaces these in the menu; they remain as commands to type.
        edit_menu = self.edit_actions.gui.get_menu(self.edit_actions.menu)
        for name in (
            'reject_low_amplitude',
            'reject_high_amplitude',
            'reject_few_spikes',
            'trim_artifact_spikes',
        ):
            self.add(w, name, prompt=True, n_args=1)
            edit_menu.removeAction(self.edit_actions.get(name))
        self.edit_actions.separator()

        # Label.
        self.add(
            w,
            'label',
            prompt=True,
            n_args=2,
            parser=_parse_label_args,
            icon='tag',
            tooltip='Label the selected clusters: type a name, then a value',
        )
        self.edit_actions.separator()

        # Unit classifier.
        submenu = 'Classifier suggestions'
        self.add(w, 'accept_suggestion', submenu=submenu)
        self.add(w, 'accept_suggestions_above', prompt=True, n_args=1, submenu=submenu)
        if self.supervisor is not None:
            # Opening the dialog changes nothing: it is not a curation action.
            has_predictions = self.supervisor.label_suggestions is not None
            self.edit_actions.add(
                self.supervisor.show_accept_predictions,
                name='accept_predictions',
                submenu=submenu,
                icon='classifier+accept',
                tooltip='Give the unclassified units the group the classifier predicts, above a '
                'confidence you choose'
                if has_predictions
                else 'Unavailable: no classifier predictions for this dataset',
            )
            if not has_predictions:
                self.edit_actions.disable('accept_predictions')
        self.edit_actions.separator()

    def _create_select_actions(self):
        w = 'select'

        # Selection.
        self.add(w, 'select', prompt=True, n_args=1)
        self.add(
            w,
            'select_first_similar',
            icon='similar_batch_next',
            tooltip='Select the next batch of clusters in the Similarity View',
        )
        self.add(
            w,
            'select_previous_similar',
            icon='similar_batch_previous',
            tooltip='Select the previous batch of clusters in the Similarity View',
        )
        self.add(
            w,
            'select_n_similar',
            method_name='select_first_similar',
            prompt=True,
            n_args=1,
            prompt_default=lambda: self.supervisor.n_similar_clusters_to_select,
            docstring='Select the first N eligible clusters shown in the similarity view.',
            tooltip='Select a number of clusters in the Similarity View…',
        )
        self.add(
            w,
            'unselect_similar',
            icon='similar_rows+cancel',
            tooltip='Deselect the clusters selected in the Similarity View',
        )
        self.add(
            w,
            'select_all',
            icon='select_all',
            tooltip='Select every cluster shown in the Cluster View',
        )
        self.add(
            w,
            'select_all_good',
            icon='select_good',
            tooltip='Select every good cluster shown in the Cluster View',
        )
        for shank in range(1, 10):
            self.add(
                w,
                f'select_shank_{shank}',
                method_name='select_shank',
                method_args=(shank,),
                submenu='Select shank',
                docstring=f'Select every cluster on shank {shank} that the cluster view shows.',
            )
        for n in range(1, 10):
            below = 'cluster' if n == 1 else f'{n} clusters'
            self.add(
                w,
                f'select_next_{n}',
                method_name='select_next_clusters',
                method_args=(n,),
                submenu='Select next',
                docstring=f'Add the {below} below the selected ones in the cluster view to the '
                f'selection, or select the first {below} when none is selected.',
            )
        self.add(
            w,
            'toggle_merge_mode',
            icon='merge_mode',
            tooltip='Collect the clusters to merge in the Merge View.\nPress again to cancel',
        )
        self.add(
            w,
            'skip_noise_and_mua',
            method_name='set_skip_masked_clusters',
            checkable=True,
            checked=getattr(self.supervisor, 'skip_masked_clusters', True),
            docstring='Skip noise and MUA clusters during automatic navigation and selection.',
            tooltip='Skip noise and multi-unit clusters when moving through the clusters',
        )
        self.select_actions.get('skip_noise_and_mua').setText('Skip noise and MUA')
        self.select_actions.separator()

        # Sort and filter
        self.add(
            w,
            'filter',
            prompt=True,
            n_args=1,
            parser=parse_text,
            tooltip='Show only the clusters that match a condition…',
        )
        self.add(w, 'sort', prompt=True, n_args=1)
        self.add(w, 'clear_filter', tooltip='Show all clusters again')
        if self.supervisor is not None:
            # Clearing what is drawn is not a curation action: only the filter goes through the
            # TaskLogger.
            self.select_actions.add(
                self.supervisor.clear_split_or_filter, name='clear_split_or_filter'
            )
            # Holding the key down must not clear the filter after the split selection.
            self.select_actions.get('clear_split_or_filter').setAutoRepeat(False)
        self.add(
            w,
            'cycle_group_filter',
            icon=_GROUP_FILTERS[0][3],
            tooltip='Switch the Cluster View between all units, good units only, and '
            'unclassified units only',
        )

        # Sort by:
        for column in getattr(self.supervisor, 'columns', ()):
            self.add(
                w,
                f'sort_by_{column.lower()}',
                method_name='sort',
                method_args=(column,),
                docstring=f'Sort by {column}',
                submenu='Sort by',
                alias=f's{column.replace("_", "")[:2]}',
            )

        self.select_actions.separator()

        # Navigation. Keep traversal commands together rather than splitting
        # the root menu into several small, related sections.
        submenu = 'Navigation'
        self.add(w, 'first', submenu=submenu)
        self.add(w, 'last', submenu=submenu)
        self.select_actions.separator(submenu=submenu)
        self.add(
            w,
            'reset_wizard',
            icon='cluster_first',
            submenu=submenu,
            tooltip='Select the first cluster in the Cluster View',
        )
        self.select_actions.separator(submenu=submenu)
        self.add(
            w,
            'next',
            icon='similar_next',
            submenu=submenu,
            tooltip='Select the next cluster in the Similarity View',
        )
        self.add(
            w,
            'previous',
            icon='similar_previous',
            submenu=submenu,
            tooltip='Select the previous cluster in the Similarity View',
        )
        self.select_actions.separator(submenu=submenu)
        # Up and down arrows, like the keys that move through the Cluster View.
        self.add(
            w,
            'next_best',
            icon='cluster_next',
            submenu=submenu,
            tooltip='Select the next cluster in the Cluster View',
        )
        self.add(
            w,
            'previous_best',
            icon='cluster_previous',
            submenu=submenu,
            tooltip='Select the previous cluster in the Cluster View',
        )

        proposition_submenu = 'Merge propositions'
        for name, tooltip in (
            ('next_merge_proposition', 'Review the next proposition'),
            ('previous_merge_proposition', 'Review the previous proposition'),
            ('reject_merge_proposition', 'Reject the proposition, and review the next one'),
            ('reset_merge_proposition', 'Review the highlighted proposition again'),
        ):
            self.add(w, name, submenu=proposition_submenu, tooltip=tooltip)

    def _create_toolbar(self, gui):
        """Lay out the toolbars: moving through clusters in the main toolbar, and changing
        them in a second row below it, with text beside the icons."""
        select, edit = self.select_actions, self.edit_actions

        # The object name identifies the main toolbar in saved window states: keep it.
        navigation = gui._toolbar
        navigation.setWindowTitle('Navigation')
        for caption, names in _NAVIGATION_TOOLBAR:
            if caption:
                label = QLabel(caption, navigation)
                label.setContentsMargins(4, 0, 2, 0)
                navigation.addWidget(label)
            for name in names:
                navigation.addAction(select.get(name))
            navigation.addSeparator()
        # The group filter button names the units it shows, as the main toolbar has no text.
        group_filter = select.get('cycle_group_filter')
        gui.show_text_beside_icons(navigation.widgetForAction(group_filter))
        cluster_view = getattr(self.supervisor, 'cluster_view', None)
        self._show_group_filter(getattr(cluster_view, '_filter_text', ''))
        if cluster_view is not None:
            cluster_view.filter_changed.connect(self._show_group_filter)
        navigation.show()

        self.curation_toolbar = curation = gui.add_toolbar('CurationToolbar', 'Curation')
        gui.show_text_beside_icons(curation)
        for names in _CURATION_TOOLBAR:
            if curation.actions():
                curation.addSeparator()
            for name in names:
                action = select.get(name) or edit.get(name)
                if action is None:
                    # Preview merge and the noise rules need a Supervisor.
                    continue
                if name in _TOOLBAR_LABELS:
                    action.setIconText(_TOOLBAR_LABELS[name])
                curation.addAction(action)
        # Each group button moves the Cluster View selection; its arrow lists the
        # Similarity View and whole-selection variants, with their shortcuts.
        for group in _GROUP_TITLES:
            button = curation.widgetForAction(edit.get(f'move_best_to_{group}'))
            menu = QMenu(button)
            for which in ('best', 'similar', 'all'):
                menu.addAction(edit.get(f'move_{which}_to_{group}'))
            button.setMenu(menu)
            button.setPopupMode(QToolButton.MenuButtonPopup)
        curation.show()

    def fill_table_menu(self, view, groups):
        """Add the actions about a table to its view menu, which its button bar shows too."""
        select, edit = self.select_actions, self.edit_actions
        for i, names in enumerate(groups):
            items = [None] if i > 0 else []
            for name in names:
                item = select.get(name) or edit.get(name) or select.gui._menus.get(name)
                if item is None:
                    # Preview merge needs a Supervisor.
                    continue
                if name in _TABLE_BUTTONS:
                    icon, tooltip = _TABLE_BUTTONS[name]
                    set_button(item, icon=icon, tooltip=tooltip)
                items.append(item)
            view.dock.add_to_menu(*items)

    def _show_group_filter(self, text):
        """Show on the group filter button which units the Cluster View filter shows."""
        action = self.select_actions.get('cycle_group_filter')
        index = _group_filter_index(text)
        if index is None:
            label, icon = _CUSTOM_FILTER_LABEL, _CUSTOM_FILTER_ICON
        else:
            label, _, _, icon = _GROUP_FILTERS[index]
        action.setIconText(label)
        action.setIcon(get_icon(icon))

    def _place_file_actions(self, gui):
        """Move Save to the end of the curation toolbar, and keep Help last in the main one.

        The GUI adds both to its main toolbar when it creates its default actions, which can
        happen before or after the supervisor is attached.

        """
        save = gui.file_actions.get('save')
        if save is not None and save not in self.curation_toolbar.actions():
            gui._toolbar.removeAction(save)
            self.curation_toolbar.addSeparator()
            self.curation_toolbar.addAction(save)
        help_action = gui.help_actions.get('show_all_shortcuts')
        if help_action is not None and gui._toolbar.actions()[-1] is not help_action:
            gui._toolbar.removeAction(help_action)
            gui._toolbar.addAction(help_action)


# -----------------------------------------------------------------------------
# Clustering GUI component
# -----------------------------------------------------------------------------


def _is_group_masked(group):
    return group in ('noise', 'mua')


class Supervisor:
    """Component that brings manual clustering facilities to a GUI:

    * `Clustering` instance: merge, split, undo, redo.
    * `ClusterMeta` instance: change cluster metadata (e.g. group).
    * Cluster selection.
    * Many manual clustering-related actions, snippets, shortcuts, etc.
    * Two native Qt tables: `ClusterView` and `SimilarityView`.

    Constructor
    -----------

    spike_clusters : array-like
        Spike-clusters assignments.
    cluster_groups : dict
        Maps a cluster id to a group name (noise, mea, good, None for unsorted).
    cluster_metrics : dict
        Maps a metric name to a function `cluster_id => value`
    similarity : function
        Maps a cluster id to a list of candidates `[(similar_cluster_id, similarity), ...]`.
        A candidate can also be a triple `(similar_cluster_id, similarity, info)`, where
        `info` is a dictionary `{column_name: value}` filling the `similarity_columns`.
    new_cluster_id : function
        Function that takes no argument and returns a brand new cluster id (smallest cluster id
        not used in the cache).
    sort : 2-tuple or list
        Initial sort as a pair `(column_name, order)` where `order` is either `asc` or `desc`,
        or a list of such pairs, primary key first. A sort saved in the GUI state takes
        precedence.
    context : Context
        Handles the cache.
    n_similar_clusters_to_select : int
        Number of rows selected by the select-first-similar action. The default is 15.
    skip_masked_clusters : bool
        Whether automatic navigation and similar-cluster selection skip noise and MUA
        clusters. The default is True.
    similarity_columns : list
        Names of extra similarity view columns, shown right after `similarity` and filled
        from the `info` of each candidate. A candidate without a value shows an empty cell.
        Names already used by the similarity view (`id`, `similarity`, a metric, a label,
        `group`, `is_masked`) are left out with a warning.
    spike_waveforms : function
        Maps `(cluster_id, spike_ids)` to the waveforms of these spikes on the channels of the
        cluster, an array `(n_spikes, n_samples, n_channels)`, or to None when they are not
        available. The trim rule and the outlier preview compare them with the mean waveform
        of the cluster.
    spike_features : function
        Maps `(cluster_id, spike_ids)` to the features of these spikes on the channels of the
        cluster, an array `(n_spikes, n_channels, n_pcs)` with NaN where a spike has no
        features, or to None. The trim rule and the outlier preview use them when the distance
        of a spike to its cluster is measured with the PCA.
    label_suggestions : function
        Maps a cluster id to the `(group, confidence)` that the unit classifier suggests, or to
        None when it has no suggestion, or none yet.
    has_label_suggestion_result : function
        Maps a cluster id to whether the unit classifier is done with it, with or without a
        suggestion. By default, it is done with every cluster.

    Events
    ------

    When this component is attached to a GUI, the following events are emitted:

    * `select(cluster_ids)`
        When clusters are selected in the cluster view or similarity view.
    * `cluster(up)`
        When a clustering action occurs, changing the spike clusters assignment of the cluster
        metadata.
    * `attach_gui(gui)`
        When the Supervisor instance is attached to the GUI.
    * `request_split()`
        When the user requests to split (typically, a lasso has been drawn before).
    * `save_clustering(spike_clusters, cluster_groups, *cluster_labels)`
        When the user wants to save the spike cluster assignments and the cluster metadata.

    """

    default_n_similar_clusters_to_select = 15
    # Seconds after which trimming artifact spikes shows a progress dialog.
    trim_progress_delay = 1.0

    def __init__(
        self,
        spike_clusters=None,
        cluster_groups=None,
        cluster_metrics=None,
        cluster_labels=None,
        similarity=None,
        new_cluster_id=None,
        sort=None,
        context=None,
        n_similar_clusters_to_select=None,
        skip_masked_clusters=True,
        merge_propositions=None,
        similarity_columns=None,
        label_suggestions=None,
        spike_waveforms=None,
        spike_features=None,
        has_label_suggestion_result=None,
    ):
        super().__init__()
        # Function (cluster_id, spike_ids) => array (n_spikes, n_samples, n_channels) or None.
        self.spike_waveforms = spike_waveforms
        # Function (cluster_id, spike_ids) => array (n_spikes, n_channels, n_pcs) with NaN where
        # a spike has no features, or None.
        self.spike_features = spike_features
        # Function cluster_id => (group, confidence) or None: the unit classifier.
        self.label_suggestions = label_suggestions
        # Function cluster_id => whether the unit classifier is done with the cluster.
        self.has_label_suggestion_result = has_label_suggestion_result
        self.context = context
        self.similarity = similarity  # function cluster => [(cl, sim), ...]
        self.actions = None  # will be set when attaching the GUI
        self.gui = None
        self.merge_view = None
        self.merge_propositions_view = None
        self.merge_propositions = merge_propositions
        self._merge_close_callback = None
        self._merge_dock_state = None
        # Dock heights of the Normal layout, recorded before Merge View takes space.
        self._normal_dock_heights = {}
        self._table_column_orders = {}
        self._suspend_presentation_order_sync = False
        self._is_dirty = None
        # Whether clusters of the last `select` event have been deleted since.
        self._views_show_deleted = False
        self._sort = sort  # Initial sort requested in the constructor
        # This is populated alongside the existing TaskLogger-derived selection during the
        # migration to an explicit authoritative curation-selection model.
        self.selection = CurationSelectionController()
        self.n_similar_clusters_to_select = self._validate_n_similar_clusters_to_select(
            n_similar_clusters_to_select
            if n_similar_clusters_to_select is not None
            else self.default_n_similar_clusters_to_select
        )
        self.skip_masked_clusters = self._validate_skip_masked_clusters(skip_masked_clusters)
        # The choices made in the noise rules dialog, and the dialog once it has been opened.
        self.noise_rules = DEFAULT_NOISE_RULES
        self.noise_rules_skip_predicted_good = False
        self.trim_rule = TrimRule()
        self._noise_rules_dialog = None
        # The confidence last applied in the dialog that accepts predictions, whether it shows
        # cumulative distributions, and this dialog once it has been opened.
        self.accept_threshold = DEFAULT_THRESHOLD
        self.accept_cumulative = False
        self._accept_predictions_dialog = None

        # Cluster metrics.
        # This is a dict {name: func cluster_id => value}.
        self.cluster_metrics = cluster_metrics or {}
        self.cluster_metrics['n_spikes'] = self.n_spikes

        # Cluster labels.
        # This is a dict {name: {cl: value}}
        self.cluster_labels = cluster_labels or {}
        if 'id' in self.cluster_labels:
            # Written by a phy that accepted this name: it would replace the ids of all clusters.
            logger.warning('The cluster label `id` is ignored: this name is reserved.')
            self.cluster_labels = {k: v for k, v in self.cluster_labels.items() if k != 'id'}

        self.columns = ['id']  # n_spikes comes from cluster_metrics
        self.columns += list(self.cluster_metrics.keys())
        self.columns += [
            label for label in self.cluster_labels.keys() if label not in self.columns + ['group']
        ]

        # Create Clustering and ClusterMeta.
        # Load the cached spikes_per_cluster array.
        spc = context.load('spikes_per_cluster') if context else None
        self.clustering = Clustering(
            spike_clusters, spikes_per_cluster=spc, new_cluster_id=new_cluster_id
        )
        # Shows the selected clusters as merged while a key is held.
        self.merge_preview = MergePreview(self)
        # Shows the spikes that the trim rule would take out of the selected clusters.
        self.outlier_preview = OutlierPreview(self)
        # Shows the units that the seeds of the Feature View would make.
        self.unit_preview = UnitPreview(self)

        # Cache the spikes_per_cluster array.
        self._save_spikes_per_cluster()

        # Create the ClusterMeta instance.
        # A label file may have rows of clusters without spikes. Those of the ids that new
        # clusters will get are left out: a new cluster would take them for its own.
        new_cluster_id = self.clustering.new_cluster_id()
        self.cluster_meta = create_cluster_meta(
            _without_new_ids(cluster_groups or {}, new_cluster_id),
            {
                name: _without_new_ids(values, new_cluster_id)
                for name, values in self.cluster_labels.items()
            },
        )

        # Checked against the metric and label names, so after the cluster metadata.
        self.similarity_columns = similarity_columns

        # Create the GlobalHistory instance.
        self._global_history = GlobalHistory(
            process_ups=_process_ups,
            restore_context=self._restore_history_context,
        )

        # Create The Action Creator instance.
        self.action_creator = ActionCreator(self)
        connect(self._on_action, event='action', sender=self.action_creator)

        # Log the actions.
        connect(self._log_action, event='cluster', sender=self.clustering)
        connect(self._log_action_meta, event='cluster', sender=self.cluster_meta)

        # Raise supervisor.cluster
        @connect(sender=self.clustering)
        def on_cluster(sender, up):
            # NOTE: update the cluster meta of new clusters, depending on the values of the
            # ancestor clusters. In case of a conflict between the values of the old clusters,
            # the largest cluster wins and its value is set to its descendants.
            # Undoing an action restores clusters that already have their own metadata: they
            # must not inherit from the clusters that the undo removes.
            if up.added and up.history != 'undo':
                self.cluster_meta.set_from_descendants(
                    up.descendants, largest_old_cluster=up.largest_old_cluster
                )
            emit('cluster', self, up)

        @connect(sender=self.cluster_meta)  # noqa
        def on_cluster(sender, up):  # noqa
            emit('cluster', self, up)

        connect(self._save_new_cluster_id, event='cluster', sender=self)

        self._is_busy = False

    # Internal methods
    # -------------------------------------------------------------------------

    @staticmethod
    def _validate_n_similar_clusters_to_select(value):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError('n_similar_clusters_to_select must be a positive integer.')
        value = int(value)
        if value <= 0:
            raise ValueError('n_similar_clusters_to_select must be a positive integer.')
        return value

    @staticmethod
    def _validate_skip_masked_clusters(value):
        if not isinstance(value, bool):
            raise ValueError('skip_masked_clusters must be a boolean.')
        return value

    def _validate_similarity_columns(self, columns):
        """Return the extra similarity view columns as a tuple of names, without the names
        that the similarity view already uses."""
        if columns is None:
            return ()
        if isinstance(columns, str):
            raise ValueError('similarity_columns must be a list of column names.')
        columns = tuple(columns)
        for name in columns:
            if not isinstance(name, str) or not name:
                raise ValueError(f'A similarity column name must be a string, not {name!r}.')
        # An extra value of one of these names would replace the cluster's own value: a
        # column, the group that colors the row, or the mask that navigation skips.
        taken = {
            *_RESERVED_COLUMNS,
            *self.columns,
            *self.cluster_metrics,
            *self.cluster_meta.fields,
        }
        out = []
        for name in dict.fromkeys(columns):
            if name in taken:
                logger.warning(
                    'The similarity column `%s` is not shown: the similarity view already '
                    'has a column or value of that name.',
                    name,
                )
            else:
                out.append(name)
        return tuple(out)

    def _save_spikes_per_cluster(self):
        """Cache on the disk the dictionary with the spikes belonging to each cluster."""
        if not self.context:
            return
        # Without the units of a unit preview, which are not clusters yet.
        spikes_per_cluster = self.clustering.spikes_per_cluster
        spikes_per_cluster = {c: spikes_per_cluster[c] for c in self.clustering.cluster_ids}
        self.context.save('spikes_per_cluster', spikes_per_cluster, kind='pickle')

    def _log_action(self, sender, up):
        """Log the clustering action (merge, split)."""
        if sender != self.clustering:
            return
        if up.history:
            logger.info(f'{up.history.title()} cluster assign.')
        elif up.description == 'merge':
            logger.info('Merge clusters %s to %s.', ', '.join(map(str, up.deleted)), up.added[0])
        else:
            logger.info('Assigned %s spikes.', len(up.spike_ids))

    def _log_action_meta(self, sender, up):
        """Log the cluster meta action (move, label)."""
        if sender != self.cluster_meta:
            return
        if up.history:
            logger.info(f'{up.history.title()} move.')
        else:
            logger.info(
                'Change %s for clusters %s to %s.',
                up.description,
                ', '.join(map(str, up.metadata_changed)),
                up.metadata_value,
            )

        # Skip cluster metadata other than groups.
        if up.description != 'metadata_group':
            return

    def _save_new_cluster_id(self, sender, up):
        """Save the new cluster id on disk, knowing that cluster ids are unique for
        easier cache consistency."""
        new_cluster_id = self.clustering.new_cluster_id()
        if self.context:
            logger.log(5, 'Save the new cluster id: %d.', new_cluster_id)
            try:
                self.context.save('new_cluster_id', {'new_cluster_id': new_cluster_id})
            except OSError as e:
                # The next action saves it again. An exception here would stop the action
                # before the tables know of it: they would keep the clusters that are gone.
                logger.warning('Could not save the new cluster id: %s', e)

    def _save_gui_state(self, gui):
        """Save the GUI state with the cluster view and similarity view."""
        if self.selection.state.is_merge_mode:
            self._cancel_merge_mode()
        gui.state.update_view_state(self.cluster_view, self.cluster_view.state)
        self._table_column_orders = {
            'cluster': self.cluster_view.column_order(),
            'similarity': self.similarity_view.column_order(),
            'merge': self.merge_view.column_order() if self.merge_view is not None else [],
        }
        gui.state['table_column_orders'] = self._table_column_orders
        gui.state['n_similar_clusters_to_select'] = self.n_similar_clusters_to_select
        gui.state['skip_masked_clusters'] = self.skip_masked_clusters
        gui.state['noise_rules'] = noise_rules_to_state(self.noise_rules)
        gui.state['noise_rules_skip_predicted_good'] = self.noise_rules_skip_predicted_good
        gui.state['trim_rule'] = trim_rule_to_state(self.trim_rule)
        gui.state['repeat_outlier_preview'] = self.outlier_preview.repeat
        gui.state['accept_threshold'] = self.accept_threshold
        self.outlier_preview.exit()
        if self._noise_rules_dialog is not None:
            self._noise_rules_dialog.close()
            self._noise_rules_dialog = None
        if self._accept_predictions_dialog is not None:
            self.accept_cumulative = self._accept_predictions_dialog.cumulative
            self._accept_predictions_dialog.close()
            self._accept_predictions_dialog = None
        gui.state['accept_cumulative'] = self.accept_cumulative

        # Compatibility no-op on the native table implementation.
        self.cluster_view.clear_temporary_files()
        self.similarity_view.clear_temporary_files()
        if self._merge_close_callback is not None:
            unconnect(self._merge_close_callback)
            self._merge_close_callback = None
        self._dispose_merge_view()
        # The GUI is closing and Qt will destroy its native QObject. Do not retain the
        # corresponding Python wrapper until interpreter shutdown.
        self.gui = None

    def _get_similar_clusters(self, sender, cluster_id):
        """Return the clusters similar to a given cluster."""
        sim = self.similarity(cluster_id) or []
        # Only keep existing clusters.
        clusters_set = set(self.clustering.cluster_ids)
        columns = self.similarity_columns
        data = []
        for candidate in sim:
            # `(cluster_id, similarity)`, or `(cluster_id, similarity, info)` with the values
            # of the extra similarity columns.
            c, s, info = candidate if len(candidate) == 3 else (*candidate, None)
            if c not in clusters_set:
                continue
            info = info or {}
            row = {name: info.get(name) for name in columns}
            # The cluster's own values come last, so an extra value never replaces them.
            row.update(self.get_cluster_info(c), similarity=f'{s:.3f}')
            data.append(row)
        return data

    @staticmethod
    def _table_workflow_state(view):
        """Capture lightweight native-table context used by Merge cancellation."""
        return {
            'sort': view.sort_keys,
            'filter': view._filter_text,
            'scroll': view.table_view.verticalScrollBar().value(),
        }

    @property
    def _active_layout(self):
        """Index of the active view layout, or None if the GUI has no layouts."""
        layouts = getattr(self.gui, 'layouts', None)
        return layouts.active if layouts else None

    def _workflow_context(self):
        return {
            'layout': self._active_layout,
            'cluster': self._table_workflow_state(self.cluster_view),
            'similarity': self._table_workflow_state(self.similarity_view),
        }

    @staticmethod
    def _restore_table_workflow_state(view, state):
        if not state:
            return
        # A sort only on columns that have gone since, such as extra similarity columns,
        # leaves the current sort in place rather than unsorting the table.
        sort = [key for key in _normalize_sort_keys(state.get('sort')) if key[0] in view.columns]
        if sort:
            view.set_sort_keys(sort)
        view.filter(state.get('filter', ''))
        view.table_view.verticalScrollBar().setValue(state.get('scroll', 0))

    def _with_layout_filter(self, context):
        """Return a context without its Cluster View filter if it comes from another view layout:
        the active layout has its own filter."""
        if not context or context.get('layout') == self._active_layout:
            return context
        cluster = {**(context.get('cluster') or {}), 'filter': self.cluster_view._filter_text}
        return {**context, 'cluster': cluster}

    def _restore_workflow_context(self, context):
        if not context:
            return
        self._suspend_presentation_order_sync = True
        try:
            self._restore_table_workflow_state(self.cluster_view, context.get('cluster'))
            self._restore_table_workflow_state(self.similarity_view, context.get('similarity'))
        finally:
            self._suspend_presentation_order_sync = False

    def get_cluster_info(self, cluster_id, exclude=()):
        """Return the data associated to a given cluster."""
        out = {'id': cluster_id}
        # Cluster metrics.
        for key, func in self.cluster_metrics.items():
            out[key] = func(cluster_id)
        # Cluster meta.
        for key in self.cluster_meta.fields:
            # includes group
            out[key] = self.cluster_meta.get(key, cluster_id)
        out['is_masked'] = _is_group_masked(out.get('group'))
        return {k: v for k, v in out.items() if k not in exclude}

    def _create_views(self, gui=None, sort=None):
        """Create the cluster view and similarity view."""

        sort = sort or self._sort  # comes from either the GUI state or constructor

        # Create the cluster view.
        self.cluster_view = ClusterView(
            gui,
            data=self.cluster_info,
            columns=self.columns,
            sort=sort,
            skip_masked=self.skip_masked_clusters,
        )
        # Update the action flow and similarity view when selection changes.
        connect(self._clusters_selected, event='select', sender=self.cluster_view)
        connect(self._table_order_changed, event='table_sort', sender=self.cluster_view)
        connect(self._table_order_changed, event='table_filter', sender=self.cluster_view)
        connect(
            self._transfer_row_on_right_click,
            event='row_right_click',
            sender=self.cluster_view,
        )

        # Create the similarity view.
        self.similarity_view = SimilarityView(
            gui,
            columns=self.columns + ['similarity'] + list(self.similarity_columns),
            sort=('similarity', 'desc'),
            skip_masked=self.skip_masked_clusters,
        )
        connect(
            self._get_similar_clusters,
            event='request_similar_clusters',
            sender=self.similarity_view,
        )
        connect(self._similar_selected, event='select', sender=self.similarity_view)
        connect(self._table_order_changed, event='table_sort', sender=self.similarity_view)
        connect(self._table_order_changed, event='table_filter', sender=self.similarity_view)
        connect(
            self._transfer_row_on_right_click,
            event='row_right_click',
            sender=self.similarity_view,
        )

        # Change the state after every clustering action, according to the action flow.
        connect(self._after_action, event='cluster', sender=self)

    def _ensure_merge_view(self, state=None):
        """Create and connect the dataset-scoped Merge View at most once."""
        if self.merge_view is not None:
            return self.merge_view
        state = state or self.selection.state
        data = [self.get_cluster_info(cluster_id) for cluster_id in state.merge_ids]
        self.merge_view = MergeView(self.gui, data=data, columns=self.columns)
        self.merge_view.set_column_order(self._table_column_orders.get('merge', ()))
        self.merge_view._reference_id = state.reference_id
        self.merge_view.configure_cluster_drag_drop(
            'merge', accepted_roles=('merge', 'similarity'), drag_selected_rows=False
        )
        self.similarity_view.configure_cluster_drag_drop(
            'similarity', accepted_roles=('merge',), drag_selected_rows=True
        )
        connect(
            self._transfer_row_on_right_click,
            event='row_right_click',
            sender=self.merge_view,
        )
        connect(self._on_cluster_drop, event='cluster_drop', sender=self.merge_view)
        connect(self._on_cluster_drop, event='cluster_drop', sender=self.similarity_view)
        self._remember_normal_dock_heights()
        self.gui.add_view(
            self.merge_view,
            position='left',
            below=self.cluster_view,
            closable=True,
            persistent=True,
        )
        cancel_button = self.merge_view.dock.add_button(
            name='cancel_merge_mode',
            text='Cancel Merge Mode',
            tooltip='Leave Merge mode without merging, and restore the earlier selection',
            callback=lambda checked: self.toggle_merge_mode(),
        )
        # The button keeps its full width when there is room. In a narrower column it shrinks
        # instead of widening the column, which would shrink every dock outside it.
        cancel_button.setMinimumWidth(1)
        self.action_creator.fill_table_menu(self.merge_view, _MERGE_VIEW_MENU)
        return self.merge_view

    def _show_merge_view(self, state=None):
        """Reveal the persistent Merge View for the active workspace."""
        if self.merge_view is not None and self.merge_view.dock.isHidden():
            self._remember_normal_dock_heights()
        view = self._ensure_merge_view(state)
        was_hidden = view.dock.isHidden()
        self.similarity_view.configure_cluster_drag_drop(
            'similarity', accepted_roles=('merge',), drag_selected_rows=True
        )
        view.dock.show()
        if was_hidden and self._merge_dock_state is not None:
            dock_state = self._merge_dock_state
            if dock_state['floating']:
                view.dock.setFloating(True)
                view.dock.restoreGeometry(dock_state['geometry'])
            elif not view.dock.isFloating():
                size = dock_state['size']
                # Below another dock, Merge View is as wide as its column, and the column
                # width belongs to the Normal layout: only the height is Merge View's own.
                if not dock_state['in_column']:
                    self.gui.resizeDocks((view.dock,), (size.width(),), Qt.Horizontal)
                self.gui.resizeDocks((view.dock,), (size.height(),), Qt.Vertical)
        return view

    def _hide_merge_view(self):
        """Hide Merge View without releasing its stable dock identity or callbacks."""
        if self.merge_view is not None and not self.merge_view.dock.isHidden():
            dock = self.merge_view.dock
            column = self._merge_column_docks()
            self._merge_dock_state = {
                'floating': dock.isFloating(),
                'geometry': dock.saveGeometry(),
                'size': dock.size(),
                'in_column': bool(column),
            }
            dock.hide()
            # Give the docks that shared the column back their Normal heights. Otherwise Qt
            # shares out the released height in proportion to their current heights, which
            # Merge View may have squeezed down to their minimum.
            column = [d for d in column if d in self._normal_dock_heights]
            if column:
                heights = [self._normal_dock_heights[d] for d in column]
                self.gui.resizeDocks(column, heights, Qt.Vertical)
        self.similarity_view.configure_cluster_drag_drop(None)

    def _docked_views(self):
        """Return the views other than Merge View whose dock is shown in the main window."""
        return [
            view
            for view in self.gui.views
            if view is not self.merge_view and view.dock.isVisible() and not view.dock.isFloating()
        ]

    def _remember_normal_dock_heights(self):
        """Record the dock heights of the Normal layout before Merge View takes space."""
        self._normal_dock_heights = {
            view.dock: view.dock.height() for view in self._docked_views()
        }

    def _merge_column_docks(self):
        """Return the docks stacked in the same column as the docked Merge View."""
        merge_dock = self.merge_view.dock
        if merge_dock.isFloating():
            return []
        area = self.gui.dockWidgetArea(merge_dock)
        left, right = merge_dock.geometry().left(), merge_dock.geometry().right()
        return [
            view.dock
            for view in self._docked_views()
            if self.gui.dockWidgetArea(view.dock) == area
            and view.dock.geometry().left() <= right
            and left <= view.dock.geometry().right()
        ]

    def _dispose_merge_view(self):
        """Release the persistent Merge View during GUI shutdown."""
        view = self.merge_view
        if view is None:
            return
        self._disconnect_merge_view_events(view)
        unconnect(view.dock)
        if self.gui is not None and view in self.gui.views:
            self.gui._views.remove(view)
        view.dock.close()
        self.similarity_view.configure_cluster_drag_drop(None)
        self._normal_dock_heights = {}
        self.merge_view = None

    def _reset_cluster_view(self):
        """Recreate the cluster view."""
        logger.debug('Reset the cluster view.')
        self.cluster_view._reset_table(
            data=self.cluster_info,
            columns=self.columns,
            sort=self.cluster_view.sort_keys or self._sort,
        )

    def _clusters_added(self, cluster_ids):
        """Update the cluster and similarity views when new clusters are created."""
        logger.log(5, 'Clusters added: %s', cluster_ids)
        data = [self.get_cluster_info(cluster_id) for cluster_id in cluster_ids]
        self.cluster_view.add(data)
        self.similarity_view.add(data)

    def _clusters_removed(self, cluster_ids):
        """Update the cluster and similarity views when clusters are removed."""
        logger.log(5, 'Clusters removed: %s', cluster_ids)
        self.cluster_view.remove(cluster_ids)
        self.similarity_view.remove(cluster_ids)

    def _clusters_added_and_removed(self, added, removed):
        """Apply one atomic table mutation for a clustering update."""
        logger.log(5, 'Clusters added: %s; removed: %s', added, removed)
        data = [self.get_cluster_info(cluster_id) for cluster_id in added]
        self.cluster_view.add_remove(data, removed)
        self.similarity_view.add_remove(data, removed)
        if self.merge_view is not None:
            self.merge_view.add_remove(data, removed)

    def _cluster_metadata_changed(self, field, cluster_ids):
        """Update the cluster and similarity views when clusters metadata is updated."""
        data = []
        for cluster_id in cluster_ids:
            group = self.cluster_meta.get('group', cluster_id)
            data.append(
                {
                    'id': cluster_id,
                    field: self.cluster_meta.get(field, cluster_id),
                    'group': group,
                    'is_masked': _is_group_masked(group),
                }
            )
        self.cluster_view.change(data)
        self.similarity_view.change(data)
        if self.merge_view is not None:
            self.merge_view.change(data)

    def _clusters_selected(self, sender, obj, **kwargs):
        """When clusters are selected in the cluster view, register the action in the history
        stack, update the similarity view, and emit the global supervisor.select event unless
        update_views is False."""
        if sender != self.cluster_view:
            return
        if self.selection.state.is_merge_mode:
            logger.warning('Cluster selection is unavailable in Merge mode.')
            return
        if obj.get('revision') not in (None, sender._selection_revision):
            logger.debug('Ignoring stale Cluster View selection revision.')
            return
        cluster_ids = obj['selected']
        next_cluster = obj['next']
        kwargs = dict(obj.get('kwargs', {}))
        mutation = kwargs.pop('_selection_mutation', None)
        kwargs.pop('_selection_mutations', None)
        if mutation is not None:
            cluster_ids = list(mutation.after_ids)
        logger.debug('Clusters selected: %s (%s)', cluster_ids, next_cluster)
        change = self.selection.set_normal_selection(cluster_ids)
        change = self._set_table_presentation_order(change)
        self.task_logger.log(self.cluster_view, 'select', cluster_ids, output=obj)
        # Reset candidates for the newly selected reference without emitting.
        self.similarity_view.reset(cluster_ids, reference_id=change.after.reference_id)
        self.similarity_view.set_selected_ids(())
        self._update_selection_colors()
        self._project_merge_view()
        # Emit supervisor.select event unless update_views is False. This happens after
        # a merge event, where the views should not be updated after the first cluster_view.select
        # event, but instead after the second similarity_view.select event.
        if kwargs.pop('update_views', True):
            self._end_previews()
            emit('select', self, self.selected, **kwargs)
        if cluster_ids:
            self.cluster_view.scroll_to(cluster_ids[-1])
        self.cluster_view.dock.set_status(f'clusters: {", ".join(map(str, cluster_ids))}')

    def _similar_selected(self, sender, obj):
        """When clusters are selected in the similarity view, register the action in the history
        stack, and emit the global supervisor.select event."""
        if sender != self.similarity_view:
            return
        if obj.get('revision') not in (None, sender._selection_revision):
            logger.debug('Ignoring stale Similarity View selection revision.')
            return
        similar = obj['selected']
        next_similar = obj['next']
        kwargs = dict(obj.get('kwargs', {}))
        mutation = kwargs.pop('_selection_mutation', None)
        mutations = kwargs.pop('_selection_mutations', None)
        if mutation is None:
            intent = SelectionIntent.CLEAR if not similar else SelectionIntent.REPLACE
            mutation = SelectionMutation.create(intent, self.selection.state.similar_ids, similar)
        else:
            similar = list(mutation.after_ids)
        logger.debug('Similar clusters selected: %s (%s)', similar, next_similar)
        self.selection.apply_similarity_mutations(
            mutations or (mutation,), self._presentation_order_from_tables
        )
        self._update_selection_colors()
        self._project_merge_view()
        self.task_logger.log(self.similarity_view, 'select', similar, output=obj)
        self._end_previews()
        emit('select', self, self.selected, **kwargs)
        if similar:
            self.similarity_view.scroll_to(similar[-1])
        self.similarity_view.dock.set_status(f'similar clusters: {", ".join(map(str, similar))}')

    @staticmethod
    def _ids_in_table_order(view, cluster_ids, previous_order=()):
        """Return visible selected IDs followed by hidden IDs in prior presentation order."""
        cluster_ids = tuple(cluster_ids)
        selected = set(cluster_ids)
        visible = [cluster_id for cluster_id in view.get_ids() if cluster_id in selected]
        visible_set = set(visible)
        hidden = [
            cluster_id
            for cluster_id in previous_order
            if cluster_id in selected and cluster_id not in visible_set
        ]
        hidden_set = set(hidden)
        # New role IDs may not yet occur in the previous presentation while a
        # table selection is being applied. They are visible in normal use;
        # retain any exceptional hidden IDs rather than dropping membership.
        hidden.extend(
            cluster_id
            for cluster_id in cluster_ids
            if cluster_id not in visible_set and cluster_id not in hidden_set
        )
        return tuple(visible) + tuple(hidden)

    def _presentation_order_from_tables(self, state, similar_ids=None):
        """Return the active roles in table order without changing their membership."""
        similar_ids = self._ids_in_table_order(
            self.similarity_view,
            state.similar_ids if similar_ids is None else similar_ids,
            state.presentation_order,
        )
        if state.is_merge_mode:
            return state.merge_ids + similar_ids
        cluster_ids = self._ids_in_table_order(
            self.cluster_view, state.cluster_ids, state.presentation_order
        )
        return tuple(
            dict.fromkeys(
                (
                    *((state.reference_id,) if state.reference_id is not None else ()),
                    *cluster_ids,
                    *similar_ids,
                )
            )
        )

    def _set_table_presentation_order(self, change):
        """Apply the current table ordering through the presentation-only transition."""
        presentation_order = self._presentation_order_from_tables(change.after)
        normalized = self.selection.set_presentation_order(presentation_order)
        return SelectionChange.create(change.before, normalized.after)

    def _table_order_changed(self, sender, row_ids):
        """Keep scientific-view order synchronized with selected table rows."""
        if self._suspend_presentation_order_sync:
            return
        if sender is self.cluster_view and self.selection.state.is_merge_mode:
            return
        state = self.selection.state
        change = self._set_table_presentation_order(SelectionChange.create(state, state))
        if not change.presentation_changed:
            return
        self._apply_selection_change(change, refresh_similarity=False)

    def _update_selection_colors(self):
        """Project stable selection-color positions into all workflow tables."""
        state = self.selection.state
        color_indices = state.color_indices
        self.cluster_view.set_selected_index_mapping(color_indices)
        self.similarity_view.set_selected_index_mapping(color_indices)
        if self.merge_view is not None:
            self.merge_view.set_selected_index_mapping(color_indices)

    def _project_merge_view(self):
        state = self.selection.state
        if self.merge_view is None or not state.is_merge_mode:
            return
        self.merge_view._reference_id = state.reference_id
        data = [self.get_cluster_info(cluster_id) for cluster_id in state.merge_ids]
        self.merge_view.set_merge_ids(state.merge_ids, data, state.color_indices)
        self.merge_view.dock.set_status(self._merge_status_text())

    def _merge_status_text(self):
        state = self.selection.state
        staged = len(state.merge_ids)
        similar = len(state.similar_ids)
        source = (
            f' — PROPOSITION {state.merge.proposition_id}'
            if state.merge is not None and state.merge.proposition_id
            else ''
        )
        return (
            f'MERGE MODE{source} — {staged} staged + {similar} selected similar '
            f'= {staged + similar} clusters'
        )

    def _proposition_rows(self):
        """Project durable propositions and current live-cluster validity for the view."""
        if self.merge_propositions is None:
            return []
        self.merge_propositions.project_live_ids(self.clustering.cluster_ids)
        catalog = self.merge_propositions.catalog
        live_ids = set(catalog.live_unit_ids)
        active_key = self._active_merge_proposition_key()
        rows = []
        for entry in catalog.entries:
            proposition = entry.proposition
            key = entry.key or f'invalid:{entry.index}'
            catalog_status = (
                catalog.status_for(key) if entry.key is not None else PropositionStatus.INVALID
            )
            status = 'active' if key == active_key else catalog_status.value
            unit_ids = proposition.unit_ids if proposition is not None else ()
            rows.append(
                {
                    'key': key,
                    'display_id': f'P{entry.index + 1}',
                    'unit_ids': unit_ids,
                    'status': status,
                    'catalog_status': catalog_status.value,
                    'reason': entry.invalid_reason
                    or (catalog.reason_for(key) if entry.key is not None else None),
                    'new_unit_id': proposition.new_unit_id if proposition is not None else None,
                    'can_review': catalog_status is PropositionStatus.PENDING,
                    'can_reject': catalog_status is PropositionStatus.PENDING,
                    'can_skip': catalog_status is PropositionStatus.PENDING,
                    'can_reset': catalog_status
                    in {
                        PropositionStatus.ACCEPTED,
                        PropositionStatus.ACCEPTED_MODIFIED,
                        PropositionStatus.REJECTED,
                    }
                    and set(unit_ids) <= live_ids,
                }
            )
        return rows

    def _active_merge_proposition_key(self):
        state = self.selection.state
        if state.is_merge_mode and state.merge is not None:
            return state.merge.proposition_id
        return None

    def _update_proposition_actions(self):
        """Keep proposition shortcuts aligned with the current queue state."""
        if self.select_actions is None:
            return
        names = {
            'next_merge_proposition',
            'previous_merge_proposition',
            'reject_merge_proposition',
            'reset_merge_proposition',
        }
        if not names <= set(self.select_actions._actions_dict):
            return
        view = self.merge_propositions_view
        current = self._active_merge_proposition_key() or (
            view.current_key if view is not None else None
        )
        actionable = view.actionable_keys() if view is not None else ()
        can_navigate = any(key != current for key in actionable) or (
            current is None and bool(actionable)
        )
        can_reject = bool(
            view is not None
            and current is not None
            and self._active_merge_proposition_key() == current
            and view.can_trigger('reject')
        )
        can_reset = bool(
            view is not None
            and not self.selection.state.is_merge_mode
            and view.can_trigger('reset')
        )
        enabled = {
            'next_merge_proposition': can_navigate,
            'previous_merge_proposition': can_navigate,
            'reject_merge_proposition': can_reject,
            'reset_merge_proposition': can_reset,
        }
        for name, value in enabled.items():
            (self.select_actions.enable if value else self.select_actions.disable)(name)

    def _refresh_propositions(self):
        if self.merge_propositions_view is not None:
            self.merge_propositions_view.set_propositions(self._proposition_rows())
            active_key = self._active_merge_proposition_key()
            if active_key is not None:
                self.merge_propositions_view.select_key(active_key)
        self._update_proposition_actions()

    def _add_similar_rows(self, cluster_ids):
        """Add the rows of selected similar clusters that the similarity function does not list, as
        a transfer to the Similarity View may select any cluster. A cluster selected there without
        a row could not be shown as selected, nor deselected."""
        row_by_id = self.similarity_view._model.row_by_id
        missing = [c for c in cluster_ids if row_by_id(c) is None]
        if missing:
            empty = dict.fromkeys(('similarity', *self.similarity_columns))
            self.similarity_view.add([{**empty, **self.get_cluster_info(c)} for c in missing])

    def _apply_selection_change(
        self, change, callback=None, refresh_similarity=True, publish=True, sync_presentation=True
    ):
        """Project one complete controller transition and publish it atomically."""
        if sync_presentation:
            change = self._set_table_presentation_order(change)
        state = change.after
        cluster_payload = self.cluster_view.set_selected_ids(state.cluster_ids)
        if refresh_similarity or state.reference_id is None:
            self.similarity_view.reset(state.merge_ids, reference_id=state.reference_id)
        self._add_similar_rows(state.similar_ids)
        similar_payload = self.similarity_view.set_selected_ids(state.similar_ids)
        self._update_selection_colors()
        self._project_merge_view()
        self.task_logger.log(
            self.cluster_view,
            'select',
            list(state.cluster_ids),
            output=cluster_payload,
        )
        self.task_logger.log(
            self.similarity_view,
            'select',
            list(state.similar_ids),
            output=similar_payload,
        )
        if publish and (change.render_changed or self._views_show_deleted):
            self._end_previews()
            emit('select', self, list(state.presentation_order))
        if callback:
            self.cluster_view._schedule_callback(callback, state)

    def _set_merge_mode_ui(self, active):
        self.cluster_view._set_interaction_overlay(
            'CLUSTER VIEW DISABLED IN MERGE MODE\nPress V to re-enable it.' if active else None
        )
        if active:
            self.cluster_view.dock.set_status('MERGE MODE — Cluster View disabled')
            # Spikes cannot be split off in Merge mode.
            if self.outlier_preview.exit('Outlier preview left for Merge mode.'):
                self.outlier_preview._check_action(False)
        else:
            ids = self.selection.state.cluster_ids
            self.cluster_view.dock.set_status(f'clusters: {", ".join(map(str, ids))}')
        if self.actions is not None:
            can_redo_merge = False
            can_undo_proposition = False
            if active:
                can_undo_proposition = (
                    self._active_merge_proposition_key() is not None
                    and self._global_history.current_position > 0
                )
                index = self._global_history.current_position + 1
                history = self._global_history._history
                can_redo_merge = index < len(history) and self._is_merge_history_context(
                    history[index].workflow_context
                )
            for name in self.actions._actions_dict:
                enabled = (
                    not active
                    or name in ('merge', 'preview_merge')
                    or (name == 'undo' and can_undo_proposition)
                    or (name == 'redo' and can_redo_merge)
                )
                if name == 'accept_predictions' and self.label_suggestions is None:
                    enabled = False
                (self.actions.enable if enabled else self.actions.disable)(name)
        if self.select_actions is not None:
            allowed = {
                'toggle_merge_mode',
                'select_first_similar',
                'select_previous_similar',
                'select_n_similar',
                'unselect_similar',
                'next',
                'previous',
                'skip_noise_and_mua',
                'clear_split_or_filter',
                'next_merge_proposition',
                'previous_merge_proposition',
                'reject_merge_proposition',
                'reset_merge_proposition',
            }
            for name in self.select_actions._actions_dict:
                (
                    self.select_actions.enable
                    if not active or name in allowed
                    else self.select_actions.disable
                )(name)
        self._update_proposition_actions()

    def _disconnect_merge_view_events(self, view):
        """Release event-registry references owned by the persistent Merge View."""
        unconnect(
            view,
            self._on_cluster_drop,
            self._transfer_row_on_right_click,
        )

    def _on_cluster_drop(self, sender, payload):
        """Translate generic table drops into Merge controller intents."""
        if not self.selection.state.is_merge_mode:
            return
        source = payload['source']
        cluster_ids = payload['cluster_ids']
        insertion = payload['insertion']
        if sender is self.merge_view and source is self.similarity_view:
            insertion = min(max(0, insertion), len(self.selection.state.merge_ids))
            self.add_to_merge(cluster_ids, insertion=insertion)
        elif sender is self.similarity_view and source is self.merge_view:
            self.remove_from_merge(cluster_ids)
        elif sender is self.merge_view and source is self.merge_view:
            current = self.selection.state.merge_ids
            removed_before = sum(
                current.index(cluster_id) < insertion for cluster_id in cluster_ids
            )
            adjusted = min(len(current) - len(cluster_ids), max(0, insertion - removed_before))
            self.reorder_merge(cluster_ids, adjusted)

    def _cancel_merge_mode(self, close_view=True):
        if not self.selection.state.is_merge_mode:
            return
        context = self.selection.state.merge.entry_snapshot.workflow_context
        change = self.selection.cancel_merge_mode()
        self._set_merge_mode_ui(False)
        # Merge mode rebuilds Similarity while excluding every staged row. Rebuild it
        # again from the restored Cluster role so the pre-merge Similarity rows are
        # present before their selection and table context are restored.
        self._apply_selection_change(change, refresh_similarity=True, sync_presentation=False)
        self._restore_workflow_context(self._with_layout_filter(context))
        if close_view:
            self._hide_merge_view()
        # No proposition is being reviewed any more.
        self._refresh_propositions()

    def _restore_history_context(self, selection, workflow_context, direction):
        """Restore a curation snapshot after the associated data undo or redo."""
        if selection.is_merge_mode:
            self._ensure_merge_view(selection)
        change = self.selection.restore(selection)
        # Rebuild Similarity against the restored reference before restoring its
        # filter, sort, selection, and scroll context. Reusing post-action rows can
        # expose staged Merge IDs as candidates after undo.
        self._apply_selection_change(change, refresh_similarity=True, sync_presentation=False)
        if selection.is_merge_mode:
            self._set_merge_mode_ui(True)
            context = (
                workflow_context.get('tables')
                if self._is_merge_history_context(workflow_context)
                else selection.merge.entry_snapshot.workflow_context
            )
            self._restore_workflow_context(self._with_layout_filter(context))
            self._show_merge_view(selection)
        else:
            self._set_merge_mode_ui(False)
            self._hide_merge_view()
            if isinstance(workflow_context, dict) and workflow_context.get('mode') == 'post_merge':
                context = workflow_context.get('tables') or {}
                if (context.get('cluster') or {}).get('filter'):
                    # Without a filter, the merged cluster is visible in any layout.
                    context = self._with_layout_filter(context)
                self._restore_workflow_context(context)
                if selection.cluster_ids:
                    self._reveal_cluster_result(selection.cluster_ids[-1])
        self._refresh_propositions()

    @staticmethod
    def _is_merge_history_context(context):
        return isinstance(context, dict) and context.get('mode') == 'merge'

    def _select_after_merge(
        self,
        up,
        selection_before,
        *,
        auto_select=False,
        next_similar=None,
    ):
        """Apply the settled post-merge selection from an explicit before snapshot."""
        similar_ids = ()
        if auto_select and selection_before is not None:  # pragma: no cover
            similar_ids = selection_before.similar_ids
            if set(up.deleted).intersection(similar_ids) and next_similar is not None:
                similar_ids = (next_similar,)
            reference_id = up.added[0]
            self.similarity_view.reset((reference_id,), reference_id=reference_id)
            visible = set(self.similarity_view.get_ids())
            similar_ids = tuple(cluster_id for cluster_id in similar_ids if cluster_id in visible)
        change = self.selection.set_normal_selection((up.added[0],), similar_ids)
        self._apply_selection_change(change)

    def _finish_merge(self, up, selection_before):
        """Return a committed Merge workspace to its visible Cluster View result."""
        # A successful merge starts the quality-assignment phase. Clear any Cluster View filter
        # that could hide the result, while preserving the user's current sort.
        self.cluster_view.filter('')
        self._select_after_merge(up, selection_before)
        self._set_merge_mode_ui(False)
        self._hide_merge_view()
        self._reveal_cluster_result(up.added[0])

    def _reveal_cluster_result(self, merged_id):
        """Bring a merged Cluster View row into the center of the visible workflow."""
        self.cluster_view.dock.raise_()
        self.cluster_view.scroll_to(merged_id, center=True)

    def _select_after_split(self, up):
        """Select all clusters created by a split as one settled transition."""
        change = self.selection.set_normal_selection(tuple(up.added))
        self._apply_selection_change(change)

    def _clusters_below_batch(self):
        """Return the clusters that the cluster view shows below the selected batch, in table
        order, or None if the selection is not a batch.

        A batch is a selection made by `select_next_clusters`, or by a move of such a batch.

        """
        batch = set(self.selection.state.cluster_ids)
        if not batch or batch not in self._batches:
            return None
        shown = self.cluster_view.get_ids()
        start = max((i + 1 for i, c in enumerate(shown) if c in batch), default=0)
        return shown[start:]

    def _rows_below_selection(self):
        """Return the rows that each table shows below its first selected row, in table order."""
        out = {}
        for name in ('cluster_view', 'similarity_view'):
            view = getattr(self, name)
            shown = view.get_ids()
            selected = view.get_selected_ids()
            out[name] = shown[shown.index(selected[0]) + 1 :] if selected else []
        return out

    def _row_after_move(self, name, rows_below):
        """Return the row to select in a table after a move of its selected row, as a list."""
        view = getattr(self, name)
        if rows_below and not view.get_selected_ids():
            # The move has hidden the selected row: continue from where it was, and not from the
            # top of the filtered table.
            navigable = set(view.get_navigable_ids())
            below = [c for c in rows_below[name] if c in navigable]
            if below:
                return below[:1]
        return view.selection_after_navigation()

    def _clusters_after_move(self, selection_before, below_batch, rows_below=None):
        """Return the clusters to select in the cluster view after a move: as many as in the
        batch that was selected, or one."""
        if below_batch is None:
            # The clusters were selected in another way, which ends the batches.
            self._batches.clear()
            return self._row_after_move('cluster_view', rows_below)
        # The move may have hidden or sorted the batch elsewhere in the table: continue from
        # where it was.
        navigable = set(self.cluster_view.get_navigable_ids())
        below = [c for c in below_batch if c in navigable]
        next_clusters = below[: len(selection_before.cluster_ids)]
        # The previous batches stay known: undo selects them again.
        if next_clusters:
            self._batches.append(set(next_clusters))
        return next_clusters

    def _select_after_move(
        self, selection_before, moved_cluster_ids, below_batch=None, rows_below=None
    ):
        """Apply wizard navigation after metadata changes without task-log reconstruction."""
        if selection_before is None:
            return
        moved = set(moved_cluster_ids)
        cluster_ids = set(selection_before.cluster_ids)
        similar_ids = set(selection_before.similar_ids)

        if moved <= cluster_ids:
            next_clusters = self._clusters_after_move(selection_before, below_batch, rows_below)
            next_similar = ()
        elif moved <= similar_ids:
            next_clusters = selection_before.cluster_ids
            next_similar = self._row_after_move('similarity_view', rows_below)
        else:
            next_clusters = self._clusters_after_move(selection_before, below_batch, rows_below)
            next_similar = ()
            if next_clusters:
                reference_id = next_clusters[0]
                self.similarity_view.reset(next_clusters, reference_id=reference_id)
                next_similar = self.similarity_view.selection_after_navigation()

        change = self.selection.set_normal_selection(next_clusters, next_similar)
        self._apply_selection_change(change)

    def _transfer_row_on_right_click(self, sender, cluster_id):
        """Transfer exactly the secondary-clicked row to the opposite workflow role."""
        if sender in (self.cluster_view, self.merge_view):
            self.transfer_to_similarity((cluster_id,))
        elif sender is self.similarity_view:
            self.transfer_to_primary((cluster_id,))

    def _end_previews(self):
        """End the previews of a merge or a split before the views show a new selection."""
        self._views_show_deleted = False
        self.merge_preview.exit(restore_views=False)
        self.unit_preview.exit(restore_views=False)

    def _settle_selection(self):
        """Deliver table selections before capturing action targets or history."""
        # Action targets and history are real clusters, not those of a merge preview.
        self.merge_preview.exit()
        if getattr(self, '_settling_selection', False):
            raise RuntimeError('Cannot mutate curation while selection observers are running.')
        self._settling_selection = True
        try:
            views = tuple(
                view
                for name in ('cluster_view', 'similarity_view')
                if (view := getattr(self, name, None)) is not None
            )
            for _ in range(32):
                # Primary selection resets invalidate old candidate operations first.
                for view in views:
                    view.debouncer.flush()
                if not any(view.debouncer.has_pending for view in views):
                    return
            raise RuntimeError('Selection observers did not settle before the curation action.')
        finally:
            self._settling_selection = False

    def _on_action(self, sender, name, *args):
        """Called when an action is triggered: enqueue and process the task."""
        assert sender == self.action_creator
        if self.merge_preview.is_active:
            if name not in self.merge_preview.allowed_actions:
                key = self.merge_preview._shortcut('preview_merge', 'P')
                logger.warning('Action `%s` is unavailable in the merge preview.', name)
                if self.gui is not None:
                    self.gui.status_message = (
                        f'`{name}` is unavailable in the merge preview: press {key} to leave it.'
                    )
                return
            # A merge runs on the real clusters, and the views show them again.
            self.merge_preview.exit()
        blocked_in_merge = {
            'split',
            'split_good',
            'split_noise',
            'label',
            'move',
            'accept_suggestion',
            'accept_suggestions_above',
            'unclassify_all',
            'apply_noise_rules',
            'reject_low_amplitude',
            'reject_high_amplitude',
            'reject_few_spikes',
            'trim_artifact_spikes',
            'move_outliers_to_noise',
            'move_spikes_to_noise',
            'select',
            'select_all',
            'select_all_good',
            'select_shank',
            'select_next_clusters',
            'sort',
            'filter',
            'clear_filter',
            'cycle_group_filter',
            'first',
            'last',
            'reset_wizard',
            'next_best',
            'previous_best',
            'undo',
        }
        if name == 'undo' and self._active_merge_proposition_key() is not None:
            blocked_in_merge.remove('undo')
        if self.selection.state.is_merge_mode and name in blocked_in_merge:
            logger.warning('Action `%s` is unavailable in Merge mode.', name)
            return
        # Ignore wizard navigation requests triggered while another selection task is still
        # being processed. This keeps an explicit select followed immediately by next()
        # from advancing two steps in one block cycle.
        if name == 'next' and self.task_logger._processing:
            return
        # The GUI should not be busy when calling a new action.
        if 'select' not in name and self._is_busy:
            logger.log(5, 'The GUI is busy, waiting before calling the action.')
            try:
                _block(lambda: not self._is_busy)
            except Exception:
                logger.warning('The GUI is busy, could not execute `%s`.', name)
                return
        if name in (
            'merge',
            'split',
            'split_good',
            'split_noise',
            'label',
            'move',
            'accept_suggestion',
            'accept_suggestions_above',
            'unclassify_all',
            'apply_noise_rules',
            'reject_low_amplitude',
            'reject_high_amplitude',
            'reject_few_spikes',
            'trim_artifact_spikes',
            'move_outliers_to_noise',
            'move_spikes_to_noise',
            'undo',
            'redo',
            'save',
        ):
            self._settle_selection()
        # Enqueue the requested action.
        self.task_logger.enqueue(self, name, *args)
        # Perform the action (which calls self.<name>(...)).
        self.task_logger.process()

    def _after_action(self, sender, up):
        """Called after an action: update the cluster and similarity views and update
        the selection."""
        # This is called once the action has completed. We update the tables.
        # Update the views with the old and new clusters.
        self._clusters_added_and_removed(up.added, up.deleted)
        self._cluster_metadata_changed(
            up.description.replace('metadata_', ''),
            up.metadata_changed,
        )
        if self.selection.state.is_merge_mode:
            self.task_logger.process()
            return
        # Cluster removal makes projected rows disappear without a selection event. Keep the
        # authoritative role state synchronized before applying the post-action navigation
        # policy. The clusters that a table filter hides, such as those that have just been
        # given another group, stay selected, as in the tables and in the views.
        existing = set(self.clustering.cluster_ids)
        state = self.selection.state
        cluster_ids = tuple(c for c in state.cluster_ids if c in existing)
        similar_ids = tuple(c for c in state.similar_ids if c in existing)
        if (cluster_ids, similar_ids) != (state.cluster_ids, state.similar_ids):
            # No `select` event tells the views: the next selection does, even if it is the same.
            self._views_show_deleted = True
        if cluster_ids != self.selection.state.cluster_ids:
            self.selection.set_cluster_selection(cluster_ids)
        if self.selection.state.reference_id is None:
            self.similarity_view.reset(())
        if (
            self.selection.state.reference_id is not None
            and similar_ids != self.selection.state.similar_ids
        ):
            self.selection.apply_similarity_mutation(
                SelectionMutation.create(
                    SelectionIntent.TOGGLE,
                    self.selection.state.similar_ids,
                    similar_ids,
                )
            )
        # After the action has finished, we process the pending actions,
        # like selection of new clusters in the tables.
        self.task_logger.process()

    def _selection_task_completed(self, task, output):
        """Reconcile navigation results that do not emit a table selection event."""
        sender, name, _, _ = task
        if output is not None or name not in ('next', 'previous'):
            return
        if sender == self.cluster_view:
            change = self.selection.set_normal_selection(())
            self._apply_selection_change(change)
        elif sender == self.similarity_view:
            self.selection.clear_similarity_selection()

    def _set_busy(self, busy):
        # If busy is the same, do nothing.
        if busy is self._is_busy:
            return
        self._is_busy = busy
        # Set the busy cursor.
        logger.log(5, f'GUI is {"" if busy else "not "}busy')
        set_busy(busy)
        # Let the cluster views know that the GUI is busy.
        self.cluster_view.set_busy(busy)
        self.similarity_view.set_busy(busy)
        if self.merge_view is not None:
            self.merge_view.set_busy(busy)
        if self.merge_propositions_view is not None:
            self.merge_propositions_view.set_busy(busy)
        # If the GUI is no longer busy, deliver the latest selection on the next timer tick.
        # Keeping this asynchronous avoids re-entering the task queue during a busy transition.
        if not busy:
            self.cluster_view.debouncer.stop_waiting(delay=0)

    # Selection actions
    # -------------------------------------------------------------------------

    def select(self, *cluster_ids, callback=None):
        """Select a list of clusters."""
        if self.selection.state.is_merge_mode:
            logger.warning('Cluster selection is unavailable in Merge mode.')
            return
        # HACK: allow for `select(1, 2, 3)` in addition to `select([1, 2, 3])`
        # This makes it more convenient to select multiple clusters with
        # the snippet: `:c 1 2 3` instead of `:c 1,2,3`.
        if cluster_ids and isinstance(cluster_ids[0], (tuple, list)):
            cluster_ids = list(cluster_ids[0]) + list(cluster_ids[1:])
        # Remove non-existing clusters from the selection.
        # cluster_ids = self._keep_existing_clusters(cluster_ids)
        # Update the cluster view selection.
        self.cluster_view.select(cluster_ids, callback=callback)

    def select_all(self, callback=None):
        """Select every cluster that the cluster view shows, in table order.

        Clusters hidden by the cluster view filter are left out. When the cluster view shows
        no cluster, the selection is left unchanged.

        """
        if self._reject_cluster_action_in_merge_mode('select_all'):
            return
        self._select_shown(self.clustering.cluster_ids, 'cluster', callback=callback)

    def select_all_good(self, callback=None):
        """Select every cluster labeled good that the cluster view shows, in table order.

        Good clusters hidden by the cluster view filter are left out. When the cluster view
        shows no good cluster, the selection is left unchanged.

        """
        if self._reject_cluster_action_in_merge_mode('select_all_good'):
            return
        # Live labels, including the unsaved changes of this session.
        meta = self.cluster_meta
        good = [c for c in self.clustering.cluster_ids if meta.get('group', c) == 'good']
        self._select_shown(good, 'good cluster', callback=callback)

    def select_shank(self, shank, callback=None):
        """Select every cluster on a shank that the cluster view shows, in table order.

        The shank is the number in the `sh` column: the shank of the best channel of the
        cluster. With several probes, clusters on that shank of any probe are selected.
        Clusters hidden by the cluster view filter are left out. When the cluster view shows
        no cluster on the shank, the selection is left unchanged.

        """
        if self._reject_cluster_action_in_merge_mode('select_shank'):
            return
        get_shank = self.cluster_metrics.get('sh')
        # Without shanks, no cluster matches: the selection stays and the task completes.
        on_shank = [
            c
            for c in self.clustering.cluster_ids
            if get_shank is not None and get_shank(c) == shank
        ]
        self._select_shown(on_shank, 'cluster', where=f' on shank {shank}', callback=callback)

    def select_next_clusters(self, n, callback=None):
        """Add the next `n` clusters of the cluster view, in table order, to its selection.

        They are the ones below the lowest selected row, and the selected clusters stay
        selected. When the cluster view shows no selected cluster, select its first `n`
        clusters. Noise and MUA clusters are passed over when `skip_masked_clusters` is on, as
        in the wizard. When there is no cluster to add, the selection is left unchanged.

        Moving the selected clusters to a group then selects as many clusters below them, and
        so on until clusters are selected in another way.

        """
        if self._reject_cluster_action_in_merge_mode('select_next_clusters'):
            return
        shown = self.cluster_view.get_ids()
        navigable = set(self.cluster_view.get_navigable_ids())
        selected = self.cluster_view.get_selected_ids()
        current = set(selected)
        start = max((i + 1 for i, c in enumerate(shown) if c in current), default=0)
        added = [c for c in shown[start:] if c in navigable][:n]
        if added:
            message = f'Selected {_count(selected + added, "cluster")}.'
        elif selected:
            message = 'No cluster to select below the selected ones.'
        else:
            message = 'No cluster to select.'
        logger.info(message)
        if self.gui is not None:
            self.gui.status_message = message
        if not added:
            # Leave the selection as it is, but complete the task for the TaskLogger.
            if callback:
                callback(None)
            return
        self._batches = [set(selected + added)]
        self.cluster_view.select(selected + added, callback=callback)

    def _select_shown(self, cluster_ids, noun, where='', callback=None):
        """Select those of some clusters that the cluster view shows, in table order, and
        report how many its filter hides. Without any, leave the selection unchanged."""
        cluster_ids = set(cluster_ids)
        shown = [c for c in self.cluster_view.get_ids() if c in cluster_ids]
        n_hidden = len(cluster_ids) - len(shown)
        if shown:
            message = f'Selected {_count(shown, noun)}{where}.'
        else:
            message = f'No {noun} to select{where}.'
        if n_hidden:
            message += f' Not selected, hidden by the Cluster View filter: {n_hidden}.'
        logger.info(message)
        if self.gui is not None:
            self.gui.status_message = message
        if not shown:
            # Leave the selection as it is, but complete the task for the TaskLogger.
            if callback:
                callback(None)
            return
        self.cluster_view.select(shown, callback=callback)

    def _reject_cluster_action_in_merge_mode(self, name):
        if not self.selection.state.is_merge_mode:
            return False
        logger.warning('Action `%s` is unavailable in Merge mode.', name)
        return True

    # Cluster view actions
    # -------------------------------------------------------------------------

    def sort(self, column, sort_dir='desc'):
        """Sort the cluster view by a given column, in a given order (asc or desc)."""
        if self._reject_cluster_action_in_merge_mode('sort'):
            return
        self.cluster_view.sort_by(column, sort_dir=sort_dir)

    def filter(self, text):
        """Filter the clusters using a boolean expression on the column names."""
        if self._reject_cluster_action_in_merge_mode('filter'):
            return
        self.cluster_view.filter(text)

    def clear_filter(self):
        if self._reject_cluster_action_in_merge_mode('clear_filter'):
            return
        self.cluster_view.filter('')

    def clear_split_selections(self):
        """Clear everything drawn in the views to split clusters or select them: the k-means seeds,
        lassos, waveform boxes and amplitude threshold. This also leaves the outlier preview and the
        spike cleanup. Return whether there was something to clear."""
        if self.gui is None:
            return False
        # The previews answer this event while they are on.
        cleared = emit('clear_split_previews', self)
        for view in self.gui.views:
            clear = getattr(view, 'clear_drawn_selection', None)
            if clear is not None:
                cleared.append(clear())
        return any(cleared)

    def clear_split_or_filter(self):
        """Clear everything drawn in the views to split clusters: the k-means seeds, lassos,
        waveform boxes and amplitude threshold, and leave the outlier preview and the spike cleanup.
        If there is nothing to clear, clear the filter of the cluster view instead."""
        if not self.clear_split_selections():
            # Not in Merge mode, where the action is disabled.
            self.select_actions.get('clear_filter').trigger()

    def cycle_group_filter(self):
        """Show all units in the cluster view, then good units only, then unclassified units
        only (no group, or unsorted), and all units again. This replaces any other filter."""
        if self._reject_cluster_action_in_merge_mode('cycle_group_filter'):
            return
        index = _group_filter_index(self.cluster_view._filter_text)
        # From another filter, start with the first group filter.
        index = 1 if index is None else (index + 1) % len(_GROUP_FILTERS)
        _, expression, message, _ = _GROUP_FILTERS[index]
        self.cluster_view.filter(expression)
        logger.info(message)
        if self.gui is not None:
            self.gui.status_message = message

    # Properties
    # -------------------------------------------------------------------------

    @property
    def cluster_info(self):
        """The cluster view table as a list of per-cluster dictionaries."""
        return [self.get_cluster_info(cluster_id) for cluster_id in self.clustering.cluster_ids]

    @property
    def shown_cluster_ids(self):
        """The sorted list of cluster ids as they are currently shown in the cluster view."""
        b = Barrier()
        self.cluster_view.get_ids(callback=b(1))
        b.wait()
        return b.result(1)[0][0]

    @property
    def state(self):
        """GUI state, with the cluster view and similarity view states."""
        sc = self.cluster_view.state
        ss = self.similarity_view.state
        return Bunch({'cluster_view': Bunch(sc), 'similarity_view': Bunch(ss)})

    @property
    def similarity_columns(self):
        """Names of the extra similarity view columns, shown right after `similarity`.

        They are filled from the `info` dictionary of the candidates returned by the
        similarity function. Assign them before `attach()`, like `similarity`; afterwards,
        change them with `set_similarity()`.

        """
        return self._similarity_columns

    @similarity_columns.setter
    def similarity_columns(self, columns):
        self._similarity_columns = self._validate_similarity_columns(columns)

    def attach(self, gui):
        """Attach to the GUI."""

        self.gui = gui
        self._table_column_orders = dict(gui.state.get('table_column_orders', {}))

        saved_n_similar = gui.state.get(
            'n_similar_clusters_to_select', self.n_similar_clusters_to_select
        )
        try:
            self.n_similar_clusters_to_select = self._validate_n_similar_clusters_to_select(
                saved_n_similar
            )
        except ValueError:
            logger.warning(
                'Ignoring invalid saved n_similar_clusters_to_select value: %r.',
                saved_n_similar,
            )

        saved_skip_masked = gui.state.get('skip_masked_clusters', self.skip_masked_clusters)
        try:
            self.skip_masked_clusters = self._validate_skip_masked_clusters(saved_skip_masked)
        except ValueError:
            logger.warning(
                'Ignoring invalid saved skip_masked_clusters value: %r.',
                saved_skip_masked,
            )

        self.noise_rules = noise_rules_from_state(gui.state)
        self.noise_rules_skip_predicted_good = (
            gui.state.get('noise_rules_skip_predicted_good', False) is True
        )
        self.trim_rule = trim_rule_from_state(gui.state)
        self.outlier_preview.repeat = gui.state.get('repeat_outlier_preview', False) is True
        saved_threshold = gui.state.get('accept_threshold')
        if valid_threshold(saved_threshold):
            self.accept_threshold = float(saved_threshold)
        self.accept_cumulative = gui.state.get('accept_cumulative', False) is True

        # Make sure the selected field in cluster and similarity views are saved in the local
        # supervisor state, as this information is dataset-dependent.
        gui.state.add_local_keys(['ClusterView.selected'])

        # Create the cluster view and similarity view, sorted as the user last left them.
        self._create_views(gui=gui, sort=_saved_sort_keys(gui.state.get('ClusterView', {})))
        self.cluster_view.set_column_order(self._table_column_orders.get('cluster', ()))
        self.similarity_view.set_column_order(self._table_column_orders.get('similarity', ()))

        # The selections made by `select_next_clusters`, and those that followed them.
        self._batches = []

        # Create the TaskLogger.
        self.task_logger = TaskLogger(
            cluster_view=self.cluster_view,
            similarity_view=self.similarity_view,
            supervisor=self,
        )

        connect(self._save_gui_state, event='close_accepted', sender=gui)

        @connect(event='close_view')
        def on_close_view(view, sender):
            if view is self.merge_view:
                self._cancel_merge_mode(close_view=False)

        self._merge_close_callback = on_close_view

        # The Merge View follows the mode and not the view layout: take it out of the layout
        # that is left, and show it in the next one.
        merge_view_shown = False

        @connect(sender=gui)
        def on_layout_will_change(sender):
            nonlocal merge_view_shown
            merge_view_shown = self.merge_view is not None and not self.merge_view.dock.isHidden()
            if merge_view_shown:
                self._hide_merge_view()

        @connect(sender=gui)
        def on_layout_changed(sender, created):
            if merge_view_shown:
                self._show_merge_view()

        @connect(sender=self)
        def on_cluster(sender, up):
            self._is_dirty = True
            self._update_save_feedback()
            self._update_accept_predictions()

        @connect(sender=gui)
        def on_default_actions_created(sender):
            self._update_save_feedback()

        self._update_save_feedback()

        gui.add_view(self.cluster_view, position='left', closable=False)
        gui.add_view(self.similarity_view, position='left', closable=False)
        self.cluster_view.filter_changed.connect(self._update_accept_predictions)
        if self.merge_propositions is not None and self.merge_propositions.catalog.entries:
            self.merge_propositions_view = MergePropositionsView(
                gui, data=self._proposition_rows()
            )
            gui.add_view(self.merge_propositions_view, position='left', closable=False)
            connect(
                self._activate_merge_proposition,
                event='activate_merge_proposition',
                sender=self.merge_propositions_view,
            )
            connect(
                self._review_merge_proposition,
                event='review_merge_proposition',
                sender=self.merge_propositions_view,
            )
            connect(
                self._reject_merge_proposition,
                event='reject_merge_proposition',
                sender=self.merge_propositions_view,
            )
            connect(
                self._reset_merge_proposition,
                event='reset_merge_proposition',
                sender=self.merge_propositions_view,
            )

        # Create all supervisor actions (edit and view menu).
        self.action_creator.attach(gui)
        self.action_creator.fill_table_menu(self.cluster_view, _CLUSTER_VIEW_MENU)
        self.action_creator.fill_table_menu(self.similarity_view, _SIMILARITY_VIEW_MENU)
        if self.merge_propositions_view is not None:
            self.action_creator.fill_table_menu(self.merge_propositions_view, _PROPOSITIONS_MENU)
        self.merge_preview.attach(gui)
        self.outlier_preview.attach(gui)
        self.unit_preview.attach(gui)
        self.actions = self.action_creator.edit_actions  # clustering actions
        self.select_actions = self.action_creator.select_actions
        self.view_actions = gui.view_actions
        self._update_proposition_actions()
        if getattr(gui, 'layouts', None):
            self._add_layout_filter(gui.layouts)
        emit('attach_gui', self)

        # Call supervisor.save() when the save/ctrl+s action is triggered in the GUI.
        @connect(sender=gui)
        def on_request_save(sender):
            # The GUI only shows the errors of its actions in the status bar.
            try:
                self.save()
            except Exception as e:
                logger.error('The save failed: %s', e)
                logger.debug('Traceback of the failed save:', exc_info=True)
                message_box(
                    f'The save failed: {e}\n\n'
                    'Your changes are still marked as unsaved. Close the other programs that use '
                    'the files of this dataset, and save again before you close phy.',
                    title='Save failed',
                    level='critical',
                )

        # Set the debouncer.
        self._busy = {}
        self._is_busy = False
        # Collect all busy events from the views, and sets the GUI as busy
        # if at least one view is busy.

        @connect
        def on_is_busy(sender, is_busy):
            self._busy[sender] = is_busy
            self._set_busy(any(self._busy.values()))

        @connect(sender=gui)
        def on_close_accepted(sender):
            # The event registry holds strong references to senders and callbacks.
            # Release every object owned by this attachment before Qt destroys its
            # widgets; otherwise deleted QWidget wrappers can survive until Python
            # interpreter shutdown and make Qt teardown nondeterministic.
            # The GUI releases its own handlers, and those of the views, once it is closed.
            owned = (
                on_is_busy,
                self._merge_close_callback,
                self,
                self.action_creator,
                self.clustering,
                self.cluster_meta,
                self.merge_propositions,
            )
            # Leave None out: it would remove every handler of the process that has no sender or
            # is not a method.
            unconnect(*(item for item in owned if item is not None))
            self._merge_close_callback = None

        selection_restored = False

        @connect(sender=self.cluster_view)
        def on_ready(sender):
            """Select the clusters from the cluster view state, once: the table is ready again
            each time it is rebuilt, for example for the column of a new label."""
            nonlocal selection_restored
            if selection_restored:
                return
            selection_restored = True
            selected = gui.state.get('ClusterView', {}).get('selected', [])
            if selected:  # pragma: no cover
                self.cluster_view.select(selected)

    def _add_layout_filter(self, layouts):
        """Let every view layout remember which units the Cluster View shows: its filter, which the
        group filter button names."""
        view = self.cluster_view

        def set_filter(text):
            text = text if isinstance(text, str) else ''
            # This also applies in Merge mode, which only prevents changes within a layout.
            if text != view._filter_text:
                view.filter(text)

        layouts.add_setting('cluster_filter', lambda: view._filter_text, set_filter, default='')

    @property
    def selected_clusters(self):
        """Selected clusters in the cluster view only."""
        return list(self.selection.state.cluster_ids)

    @property
    def selected_similar(self):
        """Selected clusters in the similarity view only."""
        return list(self.selection.state.similar_ids)

    @property
    def selected_merge(self):
        """Clusters staged in Merge View, or an empty list in Normal mode."""
        state = self.selection.state
        return list(state.merge_ids) if state.is_merge_mode else []

    @property
    def selected(self):
        """Selected clusters in the cluster and similarity views."""
        return list(self.selection.state.presentation_order)

    @property
    def selection_color_indices(self):
        """Immutable mapping from cluster IDs to stable selected-color slots."""
        preview_colors = self.merge_preview.color_indices
        if preview_colors is not None and self.clustering.merge_preview is not None:
            return preview_colors
        color_indices = self.selection.state.color_indices
        if self.unit_preview.color_indices is not None:
            # Some views show the proposed units, and the others the selected clusters.
            return MappingProxyType({**color_indices, **self.unit_preview.color_indices})
        return color_indices

    def n_spikes(self, cluster_id):
        """Number of spikes in a given cluster."""
        try:
            return len(self.clustering.cluster_spikes(cluster_id))
        except KeyError:
            return 0

    # Clustering actions
    # -------------------------------------------------------------------------

    def merge(self, cluster_ids=None, to=None):
        """Merge the selected clusters."""
        self._settle_selection()
        merge_mode = self.selection.state.is_merge_mode
        task_logger_processing = bool(
            getattr(getattr(self, 'task_logger', None), '_processing', False)
        )
        if merge_mode and cluster_ids is not None and set(cluster_ids) != set(self.selected):
            logger.warning('An explicit merge cannot differ from the active Merge workspace.')
            return
        if cluster_ids is None:
            cluster_ids = self.selected
        # A cluster typed twice is merged once.
        cluster_ids = tuple(dict.fromkeys(map(int, cluster_ids)))
        if len(cluster_ids) <= 1:
            if merge_mode:
                logger.warning('Select at least one additional candidate before merging.')
            return
        selection_before = self.selection.snapshot()
        proposition_id = (
            selection_before.merge.proposition_id
            if merge_mode and selection_before.merge is not None
            else None
        )
        workflow_context = (
            {'mode': 'merge', 'tables': self._workflow_context()} if merge_mode else None
        )
        prepared_review = None
        review_before = None
        if proposition_id is not None:
            # Validate every review-side condition before changing spike assignments.
            # ``to`` is made explicit so the preflight result and clustering result
            # necessarily describe the same unit.
            to = int(self.clustering.new_cluster_id() if to is None else to)
            review_before = self.merge_propositions.snapshot()
            prepared_review = self.merge_propositions.prepare_accept(
                proposition_id, cluster_ids, to
            )
        elif to is not None:
            to = int(to)
        controllers = [self.clustering]
        if proposition_id is not None:
            controllers.append(self.merge_propositions)
        with self._global_history.register_on_error(
            *controllers,
            description='merge',
            selection_before=selection_before,
            workflow_context=workflow_context,
        ):
            # A merge synchronously emits several related table mutations: metadata
            # inheritance, addition of the merged cluster, and removal of its
            # ancestors. Fit each attached table once after the complete operation
            # instead of rescanning every row after every intermediate mutation.
            with ExitStack() as stack:
                for table_name in ('cluster_view', 'similarity_view', 'merge_view'):
                    table = getattr(self, table_name, None)
                    if table is not None:
                        stack.enter_context(table.batch_update())
                out = self.clustering.merge(list(cluster_ids), to=to)
            if not task_logger_processing:
                if merge_mode:
                    self._finish_merge(out, selection_before)
                else:
                    self._select_after_merge(out, selection_before)
            if proposition_id is not None:
                self.merge_propositions.commit_prepared(review_before, prepared_review)
            self._refresh_propositions()
            if proposition_id is not None:
                self._set_merge_mode_ui(False)
                self._hide_merge_view()
                self.merge_propositions_view.select_key(proposition_id)
        self._global_history.action(
            *controllers,
            description='merge',
            selection_before=selection_before,
            selection_after=self.selection.snapshot(),
            workflow_context=workflow_context,
            workflow_context_after={
                'mode': 'post_merge',
                'tables': self._workflow_context(),
            },
        )
        if self.selection.state.is_merge_mode:
            self._set_merge_mode_ui(True)
        return out

    def _requested_split(self, spike_ids=None, spike_clusters_rel=0):
        """Return the spikes to split and their relative clusters: those given, or those that the
        views request.

        A view responds to `request_split` with an array of spike ids, which make one new cluster,
        or with a Bunch `spike_ids, spike_clusters_rel` to divide them into several new clusters,
        like the seeds of the Feature View. The relative clusters are 0 unless a view does this.

        """
        if spike_ids is not None:
            return spike_ids, spike_clusters_rel
        # Concatenate all spike_ids returned by views who respond to request_split.
        # A view may return None, and no view may respond at all.
        responses = emit('request_split', self) or ()
        spike_ids, groups, n_groups = [], [], 0
        for response in responses:
            if response is None:
                continue
            if isinstance(response, dict):
                rel = np.asarray(response['spike_clusters_rel'], dtype=np.int64)
                response = response['spike_ids']
                assert len(rel) == len(response)
                if len(rel):
                    # Group 0 is for the spikes of the views without groups.
                    groups.append(rel - rel.min() + n_groups + 1)
                    n_groups = int(groups[-1].max())
            else:
                groups.append(np.zeros(len(response), dtype=np.int64))
            spike_ids.append(response)
        spike_ids = np.concatenate(spike_ids or [[]]).astype(np.int64)
        assert spike_ids.dtype == np.int64
        assert spike_ids.ndim == 1
        return spike_ids, np.concatenate(groups) if n_groups else 0

    def split(self, spike_ids=None, spike_clusters_rel=0):
        """Make a new cluster out of the specified spikes."""
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            logger.warning('Split is unavailable in Merge mode.')
            return
        spike_ids, spike_clusters_rel = self._requested_split(spike_ids, spike_clusters_rel)
        if len(spike_ids) == 0:
            logger.warning("""No spikes selected, cannot split.""")
            return
        selection_before = self.selection.snapshot()
        task_logger = getattr(self, 'task_logger', None)
        with self._global_history.register_on_error(
            self.clustering, description='split', selection_before=selection_before
        ):
            out = self.clustering.split(spike_ids, spike_clusters_rel=spike_clusters_rel)
            if not getattr(task_logger, '_processing', False):
                self._select_after_split(out)
            self._refresh_propositions()
        self._global_history.action(
            self.clustering,
            description='split',
            selection_before=selection_before,
            selection_after=self.selection.snapshot(),
        )
        return out

    def split_good(self, spike_ids=None):
        """Split the selected spikes into a new cluster labeled good (single unit)."""
        return self._split_and_label('good', spike_ids)

    def split_noise(self, spike_ids=None):
        """Split the selected spikes into a new cluster labeled noise."""
        return self._split_and_label('noise', spike_ids)

    def _split_and_label(self, group, spike_ids=None):
        """Split spikes into a new cluster and set its group, as one undo step."""
        spike_ids, spike_clusters_rel = self._requested_split(spike_ids)
        if np.ndim(spike_clusters_rel):
            # Which of the new clusters should get the group is not known.
            message = (
                f'The seeds make several clusters: split them without the `{group}` group, then '
                'set the group of each one.'
            )
            logger.warning(message)
            if self.gui is not None:
                self.gui.status_message = message
            return
        out = self.split(spike_ids)
        if out is None or not len(out.added):
            return out
        # Label only the cluster of the split spikes: the remaining spikes of the old
        # clusters also get new ids, and keep the group they inherited.
        new_ids = np.unique(self.clustering.spike_clusters[spike_ids])
        with self._global_history.register_on_error(self.cluster_meta, to_current_action=True):
            self.cluster_meta.set('group', [int(c) for c in new_ids], group)
        self._global_history.add_to_current_action(self.cluster_meta)
        return out

    # Move actions
    # -------------------------------------------------------------------------

    @property
    def fields(self):
        """List of all cluster label names."""
        return tuple(f for f in self.cluster_meta.fields if f not in ('group',))

    def get_labels(self, field):
        """Return the labels of all clusters, for a given label name."""
        return {c: self.cluster_meta.get(field, c) for c in self.clustering.cluster_ids}

    def label(self, name, value, cluster_ids=None):
        """Assign a label to some clusters.

        The name of a cluster metric, such as `n_spikes`, is rejected: metrics are computed. So are
        the names `id`, `similarity` and `is_masked`, which the cluster tables use.

        """
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            logger.warning('Cluster metadata changes are unavailable in Merge mode.')
            return
        if cluster_ids is None:
            cluster_ids = self.selected
        if not hasattr(cluster_ids, '__len__'):
            cluster_ids = [cluster_ids]
        if len(cluster_ids) == 0:
            return
        if name in self.cluster_metrics or name in _RESERVED_COLUMNS:
            # A label field replaces the metric of the same name in the cluster view, so the
            # column would become empty for every cluster without the label.
            message = f'`{name}` is a computed column: it cannot be changed with a label.'
            if name in _RESERVED_COLUMNS:
                message = f'`{name}` is a reserved name: it cannot be the name of a label.'
            logger.warning(message)
            if self.gui is not None:
                self.gui.status_message = message
            return
        selection_before = self.selection.snapshot()
        with self._global_history.register_on_error(
            self.cluster_meta, description=f'label:{name}', selection_before=selection_before
        ):
            self.cluster_meta.set(name, cluster_ids, value)
        self._global_history.action(
            self.cluster_meta,
            description=f'label:{name}',
            selection_before=selection_before,
            selection_after=self.selection.snapshot(),
        )
        # Add column if needed.
        if name != 'group' and name not in self.columns:
            logger.debug('Add column %s.', name)
            self.columns.append(name)
            self._reset_cluster_view()

    def move(self, group, which):
        """Assign a cluster group to some clusters."""
        self._settle_selection()
        if which == 'all':
            which = self.selected
        elif which == 'best':
            which = self.selected_clusters
        elif which == 'similar':
            which = self.selected_similar
        if isinstance(which, int):
            which = [which]
        if not which:
            return
        _ensure_all_ints(which)
        logger.debug('Move %s to %s.', which, group)
        group = 'unsorted' if group is None else group
        self.label('group', group, cluster_ids=which)

    # Noise rules
    # -------------------------------------------------------------------------

    def show_noise_rules(self):
        """Open the dialog that marks clusters as noise by amplitude or spike count, and takes
        artifact spikes out of clusters."""
        if self._noise_rules_dialog is None:
            dialog = NoiseRulesDialog(
                self.noise_rules,
                trim_rule=self.trim_rule,
                can_trim=self.spike_waveforms is not None or self.spike_features is not None,
                parent=self.gui,
                skip_predicted_good=self.noise_rules_skip_predicted_good,
                has_predictions=self.label_suggestions is not None,
            )
            dialog.rules_changed.connect(self._set_noise_rules)
            dialog.skip_predicted_good_changed.connect(self._set_skip_predicted_good)
            dialog.apply_requested.connect(self._request_noise_rules)
            dialog.trim_rule_changed.connect(self._set_trim_rule)
            dialog.trim_requested.connect(self._request_trim)
            dialog.preview_requested.connect(self.outlier_preview.toggle)
            dialog.set_preview_checked(self.outlier_preview.is_active)
            self._noise_rules_dialog = dialog
        self._noise_rules_dialog.show()
        self._noise_rules_dialog.raise_()
        self._noise_rules_dialog.activateWindow()

    def _set_noise_rules(self, rules):
        self.noise_rules = rules

    def _set_skip_predicted_good(self, skip):
        self.noise_rules_skip_predicted_good = skip

    def _set_trim_rule(self, rule):
        """Take the trim rule from the dialog or from the panel of the outlier preview, and
        show it in the other one."""
        self.trim_rule = rule
        dialog = self._noise_rules_dialog
        if dialog is not None and dialog.trim_row.rule() != rule:
            dialog.set_trim_rule(rule)
        self.outlier_preview.update()

    def _request_noise_rules(self, rules):
        """Apply rules from the dialog, as an action."""
        self._request_noise_action('apply_noise_rules', rules)

    def _request_trim(self, rule):
        """Apply the trim rule from the dialog, as an action."""
        self._request_noise_action('trim_artifact_spikes', rule)

    def _request_move_outliers(self):
        """Move the spikes of the outlier preview to noise, as an action."""
        emit('action', self.action_creator, 'move_outliers_to_noise')

    def _request_noise_action(self, name, *args):
        if self.selection.state.is_merge_mode:
            self._show_noise_rules_message('Leave Merge mode to apply noise rules.')
        elif self.merge_preview.is_active:
            self._show_noise_rules_message('Leave the merge preview to apply noise rules.')
        else:
            emit('action', self.action_creator, name, *args)

    def _show_noise_rules_message(self, message):
        if self.gui is not None:
            self.gui.status_message = message
        if self._noise_rules_dialog is not None:
            self._noise_rules_dialog.message.setText(message)

    def apply_noise_rules(self, rules=None, callback=None, skip_predicted_good=None):
        """Move every cluster that matches at least one rule to the noise group.

        The rules are those checked in the noise rules dialog by default. All clusters are
        considered, including those that are hidden by the Cluster View filter or already good
        or mua. A rule on a column that the dataset does not have is skipped, and a cluster
        without a value does not match. The change is one undo step.

        With `skip_predicted_good`, the clusters that the unit classifier predicts to be good
        are left out, and nothing changes while a cluster that matches still waits for its
        prediction. By default, this is the choice made in the dialog, which has no effect on a
        dataset without predictions.

        """
        self._settle_selection()
        output = None
        if rules is None:
            rules = [rule for rule in self.noise_rules if rule.enabled]
        if skip_predicted_good is None:
            skip_predicted_good = (
                self.noise_rules_skip_predicted_good and self.label_suggestions is not None
            )
        if self.selection.state.is_merge_mode:
            logger.warning('Cluster metadata changes are unavailable in Merge mode.')
        elif skip_predicted_good and self.label_suggestions is None:
            message = 'The unit classifier has no prediction for this dataset: nothing changed.'
            logger.warning(message)
            self._show_noise_rules_message(message)
        else:
            checks = []
            missing = []
            for rule in rules:
                get_value = self.cluster_metrics.get(rule.column)
                if get_value is None and rule.column in self.cluster_meta.fields:
                    get_value = partial(self.cluster_meta.get, rule.column)
                if get_value is not None:
                    checks.append((rule, get_value))
                elif rule.column not in missing:
                    missing.append(rule.column)
            messages = []
            if checks:
                cluster_ids = [
                    cluster_id
                    for cluster_id in map(int, self.clustering.cluster_ids)
                    if self.cluster_meta.get('group', cluster_id) != 'noise'
                    and any(rule.matches(get_value(cluster_id)) for rule, get_value in checks)
                ]
                conditions = ' or '.join(rule.condition for rule, _ in checks)
                n_skipped = n_waiting = 0
                if skip_predicted_good:
                    predicted_good, waiting = self._predicted_good(cluster_ids)
                    n_skipped, n_waiting = len(predicted_good), len(waiting)
                    cluster_ids = [c for c in cluster_ids if c not in predicted_good]
                if n_waiting:
                    # One of these clusters may be predicted good.
                    cluster_ids = []
                    messages.append(
                        f'Nothing changed: {n_waiting} of the clusters with {conditions} have '
                        'no prediction yet. Try again when the `pred` column is filled in, or '
                        'uncheck "Only clusters not predicted good".'
                    )
                else:
                    previous = [self.cluster_meta.get('group', c) for c in cluster_ids]
                    messages.append(
                        f'Moved {len(cluster_ids)} clusters with {conditions} to noise '
                        f'({previous.count("good")} were good, {previous.count("mua")} mua).'
                    )
                    if skip_predicted_good:
                        messages.append(f'Left out {n_skipped} predicted good.')
                logger.info(' '.join(messages))
                if cluster_ids:
                    self.label('group', 'noise', cluster_ids=cluster_ids)
                    output = UpdateInfo(description='metadata_group', metadata_changed=cluster_ids)
            for column in missing:
                messages.append(f'This dataset has no `{column}` column.')
                logger.warning(messages[-1])
            self._show_noise_rules_message(' '.join(messages) or 'No noise rule is checked.')
        if callback is not None:
            callback(output)
        return output

    def _predicted_good(self, cluster_ids):
        """Return the clusters that the unit classifier predicts to be good, and those that it
        is not done with."""
        good, waiting = set(), set()
        for cluster_id in cluster_ids:
            # This also asks for the prediction if it is not computed yet.
            suggestion = self.get_label_suggestion(cluster_id)
            if suggestion is not None:
                if suggestion[0] == 'good':
                    good.add(cluster_id)
            elif self.has_label_suggestion_result is not None:
                if not self.has_label_suggestion_result(cluster_id):
                    waiting.add(cluster_id)
        return good, waiting

    def _apply_default_noise_rule(self, name, threshold, callback):
        """Apply a rule in its default direction to all clusters, whatever the choices of the
        dialog, and without changing them."""
        try:
            rule = default_noise_rule(name, threshold=threshold)
        except ValueError as e:
            logger.warning(str(e))
            self._show_noise_rules_message(str(e))
            if callback is not None:
                callback(None)
            return
        return self.apply_noise_rules((rule,), callback=callback, skip_predicted_good=False)

    def reject_low_amplitude(self, threshold=10, callback=None):
        """Move every cluster with an `Amplitude` below `threshold` to the noise group."""
        return self._apply_default_noise_rule('low_amplitude', threshold, callback)

    def reject_high_amplitude(self, threshold=50, callback=None):
        """Move every cluster with an `Amplitude` above `threshold` to the noise group."""
        return self._apply_default_noise_rule('high_amplitude', threshold, callback)

    def reject_few_spikes(self, threshold=60, callback=None):
        """Move every cluster with fewer than `threshold` spikes to the noise group."""
        return self._apply_default_noise_rule('few_spikes', threshold, callback)

    def trim_artifact_spikes(self, n_sds=20, selected_only=False, callback=None):
        """Move the spikes that are more than `n_sds` standard deviations away from the mean
        waveform of their cluster to one new noise cluster.

        The distance is the largest one over the samples and channels of the cluster, and the
        mean and SD do not include the artifacts. The trimmed clusters get a new id, as with a
        split, and keep their group and labels. By default all clusters are trimmed, including
        those that are hidden by the Cluster View filter, but never the noise clusters, those
        with too few spikes for a reliable SD, or those that would lose more than half of their
        spikes. The change is one undo step.

        `n_sds` can also be a `TrimRule`, as the Noise rules dialog gives: the spikes that
        meet one of its criteria are moved, in the clusters that it tells.

        """
        self._settle_selection()
        output = None
        if self.selection.state.is_merge_mode:
            logger.warning('Trimming spikes is unavailable in Merge mode.')
        elif self.spike_waveforms is None and not (
            isinstance(n_sds, TrimRule) and self.spike_features is not None
        ):
            self._show_noise_rules_message('This dataset has no spike waveforms.')
        else:
            try:
                if isinstance(n_sds, TrimRule):
                    rule = n_sds
                else:
                    rule = TrimRule.peak_only(n_sds=n_sds, selected_only=selected_only)
            except ValueError as e:
                logger.warning(str(e))
                self._show_noise_rules_message(str(e))
            else:
                output = self._trim_artifact_spikes(rule)
        if callback is not None:
            callback(output)
        return output

    def _trim_artifact_spikes(self, rule, repeat=False):
        """Move the spikes that a trim rule takes to noise. With `repeat`, the rule is applied
        again to the spikes that it leaves, until it takes none."""
        if not rule.is_used:
            self._show_noise_rules_message('No criterion is checked: no spike was moved.')
            return
        cluster_ids = self.selected if rule.selected_only else self.clustering.cluster_ids
        cluster_ids = [
            c for c in map(int, cluster_ids) if self.cluster_meta.get('group', c) != 'noise'
        ]
        found = self._find_artifact_spikes(cluster_ids, rule, repeat=repeat)
        if found is None:
            self._show_noise_rules_message('Cancelled: no spike was moved.')
            return
        artifacts, skipped, repeated = found
        messages = [f'No spike is {rule.condition}.']
        out = None
        if artifacts:
            spike_ids = np.sort(np.concatenate(list(artifacts.values())))
            out, noise_id = self._move_spikes_to_noise(spike_ids)
            n_passes = max((len(repeated[c].taken_by_pass(rule)) for c in repeated), default=0)
            passes = f' in {n_passes} passes' if n_passes > 1 else ''
            messages = [
                f'Moved {_count(spike_ids, "spike")} {rule.condition} from '
                f'{_count(artifacts, "cluster")} to the new noise cluster {noise_id}{passes}.'
            ]
            for cluster_id, scores in repeated.items():
                # The passes that stopped although the rule may take more spikes.
                messages.extend(f'Cluster {cluster_id}: {r}.' for r in scores.reasons(rule))
        for reason, ids in skipped.items():
            if ids:
                messages.append(f'{_count(ids, "cluster")} not trimmed: {reason}.')
                logger.info('Clusters not trimmed (%s): %s.', reason, ', '.join(map(str, ids)))
        logger.info(messages[0])
        self._show_noise_rules_message(' '.join(messages))
        return out

    def _find_artifact_spikes(self, cluster_ids, rule, repeat=False):
        """Return the spikes of every cluster that a trim rule takes, the clusters that cannot
        be trimmed for every reason, and with `repeat` the `RepeatedScores` of every cluster
        that loses spikes, or None if the user cancels. A number stands for the rule of the
        deviation alone."""
        if not isinstance(rule, TrimRule):
            rule = TrimRule.peak_only(n_sds=rule)
        artifacts = {}
        repeated = {}
        most = 'more than half of the spikes would be moved'
        skipped = {}
        spikes_per_cluster = self.clustering.spikes_per_cluster
        n_total = sum(len(spikes_per_cluster[c]) for c in cluster_ids)
        n_done = 0
        # The progress dialog blocks its parent and the main window: no other action can start.
        dialog = self._noise_rules_dialog
        parent = dialog if dialog is not None and dialog.isVisible() else self.gui
        progress = _SplitProgress(parent, 'Trim artifact spikes', self.trim_progress_delay)
        waveforms, features = self.spike_waveforms, self.spike_features
        try:
            for i, cluster_id in enumerate(cluster_ids):
                spike_ids = spikes_per_cluster[cluster_id]
                text = f'Testing the spikes of cluster {cluster_id} ({i + 1}/{len(cluster_ids)})'
                new_scores = partial(
                    ClusterScores,
                    cluster_id,
                    load_waveforms=partial(waveforms, cluster_id) if waveforms else None,
                    load_features=partial(features, cluster_id) if features else None,
                )
                first = new_scores(spike_ids)
                scores = RepeatedScores(first, new_scores) if repeat else first
                while scores.pending(rule):
                    scores.advance(rule)
                    done, total = scores.progress(rule)
                    fraction = done / total if total else 1.0
                    if not progress.update(text, n_done + fraction * len(spike_ids), n_total):
                        return
                n_done += len(spike_ids)
                reasons = first.reasons(rule)
                found = scores.taken(rule)
                if reasons:
                    # The rule cannot be applied in full: the cluster is left as it is.
                    skipped.setdefault(reasons[0], []).append(cluster_id)
                elif 2 * len(found) > len(spike_ids):
                    # The mean waveform does not describe this cluster, or the threshold is low.
                    skipped.setdefault(most, []).append(cluster_id)
                elif len(found):
                    artifacts[cluster_id] = found
                    if repeat:
                        repeated[cluster_id] = scores
        finally:
            progress.close()
        return artifacts, skipped, repeated

    def move_outliers_to_noise(self, callback=None):
        """Move the outlier spikes of the selected clusters, those that the trim rule takes, to
        one new noise cluster.

        The outlier preview shows these spikes while it is on. Without it, they are found and
        moved at once, with the thresholds last set in the preview or in the Noise rules
        dialog. As nobody looks at the spikes then, the noise clusters are left alone, and so
        are those that would lose more than half of their spikes.

        When the preview repeats the rule until no outlier is left, or did so when it was last
        on, the spikes of all the passes move together. The clusters get a new id, as with a
        split, keep their group and labels, and stay selected. The change is one undo step.

        """
        self._settle_selection()
        output = None
        preview = self.outlier_preview
        if not preview.is_active:
            output = self._move_outliers_without_preview()
        elif not preview.finish():
            self._show_noise_rules_message('Cancelled: no spike was moved.')
        elif not len(preview.spike_ids):
            self._show_noise_rules_message('The outlier preview shows no spike to move.')
        else:
            spike_ids = preview.spike_ids.copy()
            n_clusters = len(np.unique(self.clustering.spike_clusters[spike_ids]))
            condition = self.trim_rule.condition
            passes = f' in {preview.n_passes} passes' if preview.n_passes > 1 else ''
            output, noise_id = self._move_spikes_to_noise(spike_ids)
            message = (
                f'Moved {_count(spike_ids, "spike")} {condition} from '
                f'{n_clusters} cluster{"s" if n_clusters > 1 else ""} to the new noise '
                f'cluster {noise_id}{passes}.'
            )
            logger.info(message)
            self._show_noise_rules_message(message)
        if callback is not None:
            callback(output)
        return output

    def _move_outliers_without_preview(self):
        """Move the spikes that the outlier preview would show to noise."""
        if self.selection.state.is_merge_mode:
            logger.warning('Moving spikes to noise is unavailable in Merge mode.')
        elif self.spike_waveforms is None and self.spike_features is None:
            self._show_noise_rules_message('This dataset has no spike waveforms.')
        elif all(self.cluster_meta.get('group', int(c)) == 'noise' for c in self.selected):
            self._show_noise_rules_message(
                'Select a cluster that is not noise to move its outlier spikes to noise.'
            )
        else:
            # The clusters chosen in the Noise rules dialog are for its own button.
            rule = replace(self.trim_rule, selected_only=True)
            return self._trim_artifact_spikes(rule, repeat=self.outlier_preview.repeat)

    def _move_spikes_to_noise(self, spike_ids):
        """Move spikes of any clusters to one new noise cluster, as one undo step, and keep the
        selection on the same units. Return the update and the id of the noise cluster."""
        selection_before = self.selection.snapshot()
        with self._global_history.register_on_error(
            self.clustering,
            self.cluster_meta,
            description='trim_artifact_spikes',
            selection_before=selection_before,
        ):
            out = self.clustering.split(spike_ids)
            noise_id = int(self.clustering.spike_clusters[spike_ids[0]])
            self.cluster_meta.set('group', [noise_id], 'noise')
            # The rest of a trimmed cluster has a new id.
            new_ids = {int(old): int(new) for old, new in out.descendants if new != noise_id}
            # A cluster that has lost all its spikes does not exist any more.
            existing = set(self.clustering.cluster_ids)
            cluster_ids, similar_ids = (
                tuple(new_ids.get(c, c) for c in ids if new_ids.get(c, c) in existing)
                for ids in (selection_before.cluster_ids, selection_before.similar_ids)
            )
            if selection_before.cluster_ids and not cluster_ids:
                # Similar clusters cannot be selected alone.
                cluster_ids, similar_ids = similar_ids or (noise_id,), ()
            change = self.selection.set_normal_selection(cluster_ids, similar_ids)
            self._apply_selection_change(change)
            self._refresh_propositions()
        self._global_history.action(
            self.clustering,
            self.cluster_meta,
            description='trim_artifact_spikes',
            selection_before=selection_before,
            selection_after=self.selection.snapshot(),
        )
        return out, noise_id

    def move_spikes_to_noise(self, spike_ids, callback=None):
        """Move the given spikes, of any clusters, to one new noise cluster.

        The clusters that lose spikes get a new id, as with a split, keep their group and
        labels, and stay selected. The change is one undo step.

        """
        self._settle_selection()
        output = None
        spike_ids = np.unique(np.asarray(spike_ids, dtype=np.int64))
        if self.selection.state.is_merge_mode:
            logger.warning('Moving spikes to noise is unavailable in Merge mode.')
        elif len(spike_ids):
            output, _ = self._move_spikes_to_noise(spike_ids)
        if callback is not None:
            callback(output)
        return output

    # Unit classifier suggestions
    # -------------------------------------------------------------------------

    def refresh_cluster_metrics(self, cluster_ids, names):
        """Show the current value of some computed columns for some clusters, after these
        values changed. Other columns and clusters are left as they are."""
        existing = set(self.clustering.cluster_ids)
        data = [
            {'id': cluster_id, **{name: self.cluster_metrics[name](cluster_id) for name in names}}
            for cluster_id in cluster_ids
            if cluster_id in existing
        ]
        for name in ('cluster_view', 'similarity_view', 'merge_view'):
            view = getattr(self, name, None)
            if view is not None and data:
                view.change(data)
        self._update_accept_predictions()

    def get_label_suggestion(self, cluster_id):
        """Return the `(group, confidence)` that the unit classifier suggests for a cluster,
        or None."""
        if self.label_suggestions is None:
            return None
        suggestion = self.label_suggestions(cluster_id)
        if suggestion is None:
            return None
        group, confidence = suggestion
        if group not in SUGGESTED_GROUPS or confidence is None:
            return None
        return group, float(confidence)

    def _set_suggested_groups(self, assignments, bulk):
        """Set the group of clusters to their suggestion, as one history entry.

        `assignments` maps cluster ids to groups. A bulk acceptance records the accepted
        group in the `bulk_accepted` label; accepting a suggestion for chosen clusters
        clears it. Both are undone together with the group.

        """
        field = BULK_ACCEPTED_FIELD
        updates = []
        for group in SUGGESTED_GROUPS:
            cluster_ids = [c for c, value in assignments.items() if value == group]
            if not cluster_ids:
                continue
            updates.append(('group', cluster_ids, group))
            if bulk:
                updates.append((field, cluster_ids, group))
        if not bulk:
            updates.extend(self._bulk_accepted_removal(assignments))
        self._set_cluster_meta(
            updates, description='accept suggestions' if bulk else 'accept suggestion'
        )
        if bulk and field not in self.columns:
            self.columns.append(field)
            self._reset_cluster_view()
        self._update_save_feedback()

    def _bulk_accepted_removal(self, cluster_ids):
        """Return the updates that remove the marks of a bulk acceptance from clusters."""
        field = BULK_ACCEPTED_FIELD
        if field not in self.cluster_meta.fields:
            return []
        flagged = [c for c in cluster_ids if self.cluster_meta.get(field, c) is not None]
        return [(field, flagged, None)] if flagged else []

    def _set_cluster_meta(self, updates, description):
        """Change the metadata of clusters as one history entry, which leaves the selection as
        it is. An update is a tuple `(field, cluster_ids, value)`."""
        selection_before = self.selection.snapshot()
        with ExitStack() as stack:
            stack.enter_context(
                self._global_history.register_on_error(
                    self.cluster_meta, description=description, selection_before=selection_before
                )
            )
            for table_name in ('cluster_view', 'similarity_view', 'merge_view'):
                table = getattr(self, table_name, None)
                if table is not None:
                    stack.enter_context(table.batch_update())
            for name, cluster_ids, value in updates:
                self.cluster_meta.set(name, cluster_ids, value)
        self._global_history.action(
            *([self.cluster_meta] * len(updates)),
            description=description,
            selection_before=selection_before,
            selection_after=self.selection.snapshot(),
        )

    def _suggestions_unavailable(self):
        if self.label_suggestions is not None:
            return False
        message = 'The unit classifier has no suggestion for this dataset.'
        logger.warning(message)
        if self.gui is not None:
            self.gui.status_message = message
        return True

    def accept_suggestion(self, cluster_ids=None, callback=None):
        """Give the selected clusters the group that the unit classifier suggests.

        Clusters without a suggestion are left as they are. The change is one undo step.

        """
        self._settle_selection()
        if cluster_ids is None:
            cluster_ids = self.selected
        if not hasattr(cluster_ids, '__len__'):
            cluster_ids = [cluster_ids]
        assignments = {}
        if not self.selection.state.is_merge_mode and not self._suggestions_unavailable():
            for cluster_id in map(int, cluster_ids):
                suggestion = self.get_label_suggestion(cluster_id)
                if suggestion is not None:
                    assignments[cluster_id] = suggestion[0]
        output = None
        if assignments:
            self._set_suggested_groups(assignments, bulk=False)
            output = UpdateInfo(description='metadata_group', metadata_changed=list(assignments))
        if callback is not None:
            callback(output)
        return output

    def _is_unclassified(self, cluster_id):
        return self.cluster_meta.get('group', cluster_id) in (None, 'unsorted')

    def _unclassified_predictions(self):
        """Return the predictions of the clusters without a group shown in the cluster view."""
        data = UnclassifiedPredictions()
        has_result = self.has_label_suggestion_result
        shown = {c for c in map(int, self.cluster_view.get_ids()) if self._is_unclassified(c)}
        for cluster_id in sorted(shown):
            # This also asks for the prediction if it is not computed yet.
            suggestion = self.get_label_suggestion(cluster_id)
            if suggestion is not None:
                data.predictions[cluster_id] = suggestion
            elif has_result is not None and not has_result(cluster_id):
                data.n_waiting += 1
            else:
                data.n_without += 1
        data.n_hidden = sum(
            cluster_id not in shown and self._is_unclassified(cluster_id)
            for cluster_id in map(int, self.clustering.cluster_ids)
        )
        return data

    def show_accept_predictions(self):
        """Open the dialog that gives the unclassified units the group that the unit classifier
        predicts, above a confidence chosen while seeing how many units get each group."""
        if self._suggestions_unavailable():
            return
        dialog = self._accept_predictions_dialog
        if dialog is None:
            dialog = self._accept_predictions_dialog = AcceptPredictionsDialog(
                self._unclassified_predictions,
                {group: _TOOLBAR_LABELS[f'move_best_to_{group}'] for group in SUGGESTED_GROUPS},
                cumulative=self.accept_cumulative,
                parent=self.gui,
            )
            dialog.apply_requested.connect(self._request_accept_predictions)
        if not dialog.isVisible():
            # The threshold of a cancelled dialog is forgotten.
            dialog.set_threshold(self.accept_threshold)
        dialog.refresh()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _update_accept_predictions(self, *args):
        """Count the units of the open dialog again, after the units, their predictions or the
        filter changed."""
        if self._accept_predictions_dialog is not None:
            self._accept_predictions_dialog.request_update()

    def _request_accept_predictions(self, threshold):
        """Accept the predictions above the threshold of the dialog, as an action."""
        dialog = self._accept_predictions_dialog
        if self.selection.state.is_merge_mode:
            dialog.set_message('Leave Merge mode to accept predictions.')
        elif self.merge_preview.is_active:
            dialog.set_message('Leave the merge preview to accept predictions.')
        else:
            self.accept_threshold = threshold
            dialog.accept()
            emit('action', self.action_creator, 'accept_suggestions_above', threshold)

    def unclassify_all(self, callback=None):
        """Move every cluster that has a group to the `unsorted` group.

        All clusters are considered, including those that are hidden by the Cluster View filter.
        The marks of the groups accepted in bulk are removed too. The change is one undo step.

        """
        self._settle_selection()
        output = None
        if self.selection.state.is_merge_mode:
            logger.warning('Cluster metadata changes are unavailable in Merge mode.')
        else:
            all_ids = [int(c) for c in self.clustering.cluster_ids]
            cluster_ids = [c for c in all_ids if not self._is_unclassified(c)]
            message = 'Every unit is already unclassified.'
            if cluster_ids:
                groups = Counter(self.cluster_meta.get('group', c) for c in cluster_ids)
                counts = ', '.join(f'{n} {group}' for group, n in sorted(groups.items()))
                self._set_cluster_meta(
                    [
                        ('group', cluster_ids, 'unsorted'),
                        *self._bulk_accepted_removal(all_ids),
                    ],
                    description='unclassify all',
                )
                self._update_save_feedback()
                output = UpdateInfo(description='metadata_group', metadata_changed=cluster_ids)
                message = f'Unclassified {_count(cluster_ids, "unit")} ({counts}).'
            logger.info(message)
            if self.gui is not None:
                self.gui.status_message = message
        if callback is not None:
            callback(output)
        return output

    def accept_suggestions_above(self, threshold, callback=None):
        """Give every unsorted cluster shown in the cluster view the group that the unit
        classifier suggests, if the confidence of the suggestion is at least `threshold`
        (between 0 and 1).

        Clusters that already have a group are never changed. The accepted group is also
        recorded in the `bulk_accepted` label: a cluster whose `bulk_accepted` equals its
        `group` has not been verified by a person, and is not used to train the classifier.
        The change is one undo step.

        """
        self._settle_selection()
        output = None
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            threshold = None
        if threshold is None or not 0 < threshold <= 1:
            message = 'The confidence threshold must be a number between 0 and 1.'
            logger.warning(message)
            if self.gui is not None:
                self.gui.status_message = message
        elif not self.selection.state.is_merge_mode and not self._suggestions_unavailable():
            assignments = self._unclassified_predictions().above(threshold)
            counts = ', '.join(
                f'{sum(value == group for value in assignments.values())} {group}'
                for group in SUGGESTED_GROUPS
            )
            message = (
                f'Accepted {len(assignments)} suggestions with confidence >= {threshold:g} '
                f'({counts}). They are marked in the `{BULK_ACCEPTED_FIELD}` column.'
            )
            logger.info(message)
            if assignments:
                self._set_suggested_groups(assignments, bulk=True)
                output = UpdateInfo(
                    description='metadata_group', metadata_changed=list(assignments)
                )
            if self.gui is not None:
                self.gui.status_message = message
        if callback is not None:
            callback(output)
        return output

    # Wizard actions
    # -------------------------------------------------------------------------

    # There are callbacks because the table API remains asynchronous for compatibility.

    def reset_wizard(self, callback=None):
        """Reset the wizard."""
        if self._reject_cluster_action_in_merge_mode('reset_wizard'):
            return
        self.cluster_view.first(callback=callback or partial(emit, 'wizard_done', self))

    def next_best(self, callback=None):
        """Select the next best cluster in the cluster view."""
        if self._reject_cluster_action_in_merge_mode('next_best'):
            return
        self.cluster_view.next(callback=callback or partial(emit, 'wizard_done', self))

    def previous_best(self, callback=None):
        """Select the previous best cluster in the cluster view."""
        if self._reject_cluster_action_in_merge_mode('previous_best'):
            return
        self.cluster_view.previous(callback=callback or partial(emit, 'wizard_done', self))

    def next(self, callback=None):
        """Select the next cluster in the similarity view."""
        if self.selection.state.is_merge_mode:
            self.similarity_view.next(callback=callback or partial(emit, 'wizard_done', self))
        elif not self.selected_clusters:
            self.cluster_view.first(callback=callback or partial(emit, 'wizard_done', self))
        else:
            self.similarity_view.next(callback=callback or partial(emit, 'wizard_done', self))

    def previous(self, callback=None):
        """Select the previous cluster in the similarity view."""
        self.similarity_view.previous(callback=callback or partial(emit, 'wizard_done', self))

    def unselect_similar(self, callback=None):
        """Select only the clusters in the cluster view."""
        change = self.selection.clear_similarity_selection()
        self._apply_selection_change(change, callback=callback)

    def toggle_merge_mode(self, callback=None):
        """Enter Merge mode, or cancel the active Merge workspace."""
        if self.selection.state.is_merge_mode:
            self._cancel_merge_mode()
            if callback:
                callback(self.selection.state)
            return self.selection.state
        self._settle_selection()
        if not self.selection.state.cluster_ids:
            logger.warning('Select at least one Cluster View row before entering Merge mode.')
            # Nothing changes, but complete the task for the TaskLogger.
            if callback:
                callback(None)
            return
        change = self.selection.enter_merge_mode(self._workflow_context())
        self._show_merge_view()
        self._set_merge_mode_ui(True)
        self._apply_selection_change(change, callback=callback)
        return change.after

    @staticmethod
    def _proposition_shortcut_blocked_by_text_input():
        return isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit))

    def _merge_workflow_history_context(self):
        if not self.selection.state.is_merge_mode:
            return None
        return {'mode': 'merge', 'tables': self._workflow_context()}

    def _pending_proposition_relative_to(self, key, direction, ordered_keys=None):
        """Find another pending proposition in visible order, wrapping once."""
        view = self.merge_propositions_view
        if view is None:
            return None
        ordered = tuple(ordered_keys or view.visible_keys())
        if not ordered:
            return None
        if key in ordered:
            start = ordered.index(key)
        else:
            start = -1 if direction == 'next' else 0
        step = 1 if direction == 'next' else -1
        catalog = self.merge_propositions.catalog
        for offset in range(1, len(ordered) + 1):
            candidate = ordered[(start + step * offset) % len(ordered)]
            if candidate == key or catalog.entry_for(candidate) is None:
                continue
            if catalog.status_for(candidate) is PropositionStatus.PENDING:
                return candidate
        return None

    def _activate_merge_proposition(self, sender, key):
        """Replace any temporary Merge workspace with the clicked proposition."""
        active_key = self._active_merge_proposition_key()
        if active_key == key:
            self.merge_propositions_view.select_key(key)
            return self.selection.state
        self.merge_propositions_view.select_key(key)
        self.merge_propositions.project_live_ids(self.clustering.cluster_ids)
        catalog = self.merge_propositions.catalog
        if (
            catalog.entry_for(key) is None
            or catalog.status_for(key) is not PropositionStatus.PENDING
        ):
            if self.selection.state.is_merge_mode:
                self._cancel_merge_mode()
            self._refresh_propositions()
            self.merge_propositions_view.select_key(key)
            return
        proposition = catalog.entry_for(key).proposition
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            change = self.selection.switch_merge_proposition(key, proposition.unit_ids)
        else:
            change = self.selection.enter_merge_proposition(
                key, proposition.unit_ids, self._workflow_context()
            )
        self._show_merge_view()
        self._set_merge_mode_ui(True)
        self._apply_selection_change(change)
        self.merge_propositions_view.set_active_key(key, previous_key=active_key)
        self._update_proposition_actions()
        return change.after

    def _review_merge_proposition(self, sender, key):
        """Compatibility alias for explicit programmatic review requests."""
        return self._activate_merge_proposition(sender, key)

    def _navigate_merge_proposition(self, direction, callback=None, ordered_keys=None):
        if self._proposition_shortcut_blocked_by_text_input():
            if callback:
                callback(self.selection.state)
            return
        current = self._active_merge_proposition_key() or (
            self.merge_propositions_view.current_key
            if self.merge_propositions_view is not None
            else None
        )
        self.merge_propositions.project_live_ids(self.clustering.cluster_ids)
        key = self._pending_proposition_relative_to(current, direction, ordered_keys)
        if key is not None:
            self._activate_merge_proposition(self.merge_propositions_view, key)
        else:
            if self.selection.state.is_merge_mode:
                self._cancel_merge_mode()
            self._refresh_propositions()
            if current is not None:
                self.merge_propositions_view.select_key(current)
        if callback:
            callback(self.selection.state)
        return self.selection.state

    def next_merge_proposition(self, callback=None):
        """Cancel the current workspace and review the next pending proposition."""
        return self._navigate_merge_proposition('next', callback=callback)

    def previous_merge_proposition(self, callback=None):
        """Cancel the current workspace and review the previous pending proposition."""
        return self._navigate_merge_proposition('previous', callback=callback)

    def _reject_merge_proposition(self, sender, key):
        before = self.selection.snapshot()
        workflow_before = self._merge_workflow_history_context()
        ordered_keys = self.merge_propositions_view.visible_keys()
        if self.selection.state.is_merge_mode:
            if self._active_merge_proposition_key() != key:
                logger.warning('Only the active merge proposition can be rejected.')
                return
        self.merge_propositions.project_live_ids(self.clustering.cluster_ids)
        with self._global_history.register_on_error(
            self.merge_propositions,
            description=f'reject merge proposition {key}',
            selection_before=before,
            workflow_context=workflow_before,
        ):
            self.merge_propositions.reject(key)
            self._refresh_propositions()
            next_key = self._pending_proposition_relative_to(key, 'next', ordered_keys)
            if next_key is not None:
                self._activate_merge_proposition(self.merge_propositions_view, next_key)
            elif self.selection.state.is_merge_mode:
                self._cancel_merge_mode()
        self._global_history.action(
            self.merge_propositions,
            description=f'reject merge proposition {key}',
            selection_before=before,
            selection_after=self.selection.snapshot(),
            workflow_context=workflow_before,
            workflow_context_after=self._merge_workflow_history_context(),
        )
        if self.selection.state.is_merge_mode:
            self._set_merge_mode_ui(True)
        self._update_save_feedback()
        return self.selection.state

    def reject_merge_proposition(self, callback=None):
        """Reject the active proposition and review the next pending one."""
        if self._proposition_shortcut_blocked_by_text_input():
            if callback:
                callback(self.selection.state)
            return
        key = self._active_merge_proposition_key()
        if key is not None:
            self._reject_merge_proposition(self.merge_propositions_view, key)
        if callback:
            callback(self.selection.state)
        return self.selection.state

    def _reset_merge_proposition(self, sender, key):
        if self.selection.state.is_merge_mode:
            self._cancel_merge_mode()
        before = self.selection.snapshot()
        self.merge_propositions.project_live_ids(self.clustering.cluster_ids)
        with self._global_history.register_on_error(
            self.merge_propositions,
            description=f'reset merge proposition {key}',
            selection_before=before,
        ):
            try:
                self.merge_propositions.reset(key)
            except ValueError as e:
                logger.warning('%s', e)
                self._refresh_propositions()
                self.merge_propositions_view.select_key(key)
                return
            self._refresh_propositions()
            self._activate_merge_proposition(self.merge_propositions_view, key)
        self._global_history.action(
            self.merge_propositions,
            description=f'reset merge proposition {key}',
            selection_before=before,
            selection_after=self.selection.snapshot(),
            workflow_context_after=self._merge_workflow_history_context(),
        )
        self._set_merge_mode_ui(True)
        self._update_save_feedback()
        return self.selection.state

    def reset_merge_proposition(self, callback=None):
        """Reset the highlighted review and reopen it when actionable."""
        if self._proposition_shortcut_blocked_by_text_input():
            if callback:
                callback(self.selection.state)
            return
        view = self.merge_propositions_view
        key = view.current_key if view is not None else None
        if key is not None and view.can_trigger('reset'):
            self._reset_merge_proposition(view, key)
        if callback:
            callback(self.selection.state)
        return self.selection.state

    def add_to_merge(self, cluster_ids, insertion=None, callback=None):
        """Transfer candidate IDs into the Merge workspace."""
        self._settle_selection()
        cluster_ids = tuple(cluster_ids)
        candidates = set(self.similarity_view.get_ids())
        if not set(cluster_ids) <= candidates:
            logger.warning('Merge candidates must be visible in Similarity View.')
            return
        change = self.selection.add_to_merge(cluster_ids, insertion=insertion)
        self._apply_selection_change(change, callback=callback)
        return change.after

    def transfer_to_primary(self, cluster_ids, callback=None):
        """Transfer visible IDs into Cluster selection or the active Merge workspace."""
        self._settle_selection()
        if isinstance(cluster_ids, Integral):
            cluster_ids = (int(cluster_ids),)
        try:
            change = self.selection.transfer_to_primary(cluster_ids)
        except ValueError as e:
            logger.warning('%s', e)
            return
        self._apply_selection_change(change, callback=callback)
        return change.after

    def transfer_to_similarity(self, cluster_ids, callback=None):
        """Transfer IDs from the current primary role into Similarity."""
        self._settle_selection()
        if isinstance(cluster_ids, Integral):
            cluster_ids = (int(cluster_ids),)
        try:
            change = self.selection.transfer_to_similarity(cluster_ids)
        except ValueError as e:
            logger.warning('%s', e)
            return
        self._apply_selection_change(change, callback=callback)
        return change.after

    def transfer_cluster(self, cluster_id, callback=None):
        """Transfer one effective cluster according to its current role."""
        self._settle_selection()
        state = self.selection.state
        if cluster_id in state.merge_ids:
            return self.transfer_to_similarity((cluster_id,), callback=callback)
        if cluster_id in state.similar_ids:
            return self.transfer_to_primary((cluster_id,), callback=callback)
        logger.warning('Cluster %s is not in the effective selection.', cluster_id)

    def remove_from_merge(self, cluster_ids, callback=None):
        """Transfer staged candidates back to Similarity View."""
        self._settle_selection()
        if isinstance(cluster_ids, Integral):
            cluster_ids = (int(cluster_ids),)
        try:
            change = self.selection.remove_from_merge(cluster_ids)
        except ValueError as e:
            logger.warning('%s', e)
            return
        self._apply_selection_change(change, callback=callback)
        return change.after

    def deselect_from_merge(self, cluster_ids, callback=None):
        """Remove staged clusters entirely from the active Merge selection."""
        self._settle_selection()
        if isinstance(cluster_ids, Integral):
            cluster_ids = (int(cluster_ids),)
        try:
            change = self.selection.deselect_from_merge(cluster_ids)
        except ValueError as e:
            logger.warning('%s', e)
            return
        self._apply_selection_change(change, callback=callback)
        return change.after

    def reorder_merge(self, cluster_ids, insertion, callback=None):
        """Reorder staged candidates and their scientific presentation order."""
        self._settle_selection()
        change = self.selection.reorder_merge(cluster_ids, insertion)
        self._apply_selection_change(change, callback=callback, refresh_similarity=False)
        return change.after

    def select_first_similar(self, n=None, callback=None):
        """Select N eligible similar clusters, advancing after the current selection."""
        self._select_similar_batch(n=n, callback=callback)

    def select_previous_similar(self, callback=None):
        """Select the preceding batch of eligible similar clusters in visible order."""
        self._select_similar_batch(backwards=True, callback=callback)

    def _select_similar_batch(self, n=None, *, backwards=False, callback=None):
        self._settle_selection()
        select_from_start = n is not None
        if n is not None:
            self.n_similar_clusters_to_select = self._validate_n_similar_clusters_to_select(n)
        n = self.n_similar_clusters_to_select

        # Native tables expose current IDs synchronously. Create the mutation in
        # this turn: a deferred candidate-list callback can otherwise outlive its
        # reference, model, workflow, or widgets. Only completion stays asynchronous.
        cluster_ids = self.similarity_view.get_navigable_ids()
        selected = self.similarity_view.get_selected_ids()
        if backwards:
            selected = set(selected)
            end = next(
                (index for index, cluster_id in enumerate(cluster_ids) if cluster_id in selected),
                len(cluster_ids),
            )
            self.similarity_view.select(cluster_ids[max(0, end - n) : end], callback=callback)
            return
        start = 0
        if not select_from_start:
            if selected and selected[-1] in cluster_ids:
                start = cluster_ids.index(selected[-1]) + 1
        self.similarity_view.select(cluster_ids[start : start + n], callback=callback)

    def set_similarity(self, similarity, columns=None, callback=None):
        """Rank the clusters in the similarity view with another similarity function.

        `similarity` maps a cluster id to a list of candidates `(cluster_id, similarity)` or
        `(cluster_id, similarity, info)`, where `info` is a dictionary `{column_name: value}`.
        `columns` replaces the extra columns shown right after `similarity` and filled from
        `info` (see `similarity_columns`); `None` means no extra column. The similarity view
        is recomputed for the current reference cluster, and its selection, which belonged to
        the previous ranking, is cleared.

        """
        # Invalid column names raise before anything changes.
        self.similarity_columns = columns
        self.similarity = similarity
        if getattr(self, 'similarity_view', None) is None:
            return
        self._settle_selection()
        self._update_similarity_view_columns()
        change = self.selection.clear_similarity_selection()
        self._apply_selection_change(change, callback=callback)

    def _update_similarity_view_columns(self):
        """Show the current `similarity_columns` in the similarity view, keeping the sort and
        the column order of the columns that remain."""
        view = self.similarity_view
        base = view.columns[: view.columns.index('similarity') + 1]
        columns = base + list(self.similarity_columns)
        if columns == view.columns:
            return
        # Remember where the columns that go were, to put them back there if they come back.
        order = _merge_column_order(
            self._table_column_orders.get('similarity', ()), view.column_order()
        )
        self._table_column_orders['similarity'] = order
        # A sort on columns that go falls back to the default sort of the similarity view.
        sort = [key for key in view.sort_keys if key[0] in columns] or [('similarity', 'desc')]
        # The table is empty until the similarity view is reset for the reference cluster.
        self._suspend_presentation_order_sync = True
        try:
            view._reset_table(columns=columns, sort=sort)
            view.set_column_order(order)
        finally:
            self._suspend_presentation_order_sync = False

    def set_skip_masked_clusters(self, skip_masked, callback=None):
        """Set whether automatic navigation and selection skip noise and MUA clusters."""
        self.skip_masked_clusters = self._validate_skip_masked_clusters(skip_masked)
        for view_name in ('cluster_view', 'similarity_view'):
            view = getattr(self, view_name, None)
            if view is not None:
                view.skip_masked = self.skip_masked_clusters
        select_actions = getattr(self, 'select_actions', None)
        if select_actions:
            action = select_actions.get('skip_noise_and_mua')
            if action is not None:
                action.setChecked(self.skip_masked_clusters)
        if callback:
            callback(self.skip_masked_clusters)

    def first(self, callback=None):
        """Select the first cluster in the cluster view."""
        if self._reject_cluster_action_in_merge_mode('first'):
            return
        # The TaskLogger passes a callback that completes the task.
        self.cluster_view.first(callback=callback)

    def last(self, callback=None):
        """Select the last cluster in the cluster view."""
        if self._reject_cluster_action_in_merge_mode('last'):
            return
        self.cluster_view.last(callback=callback)

    # Other actions
    # -------------------------------------------------------------------------

    def is_dirty(self):
        """Return whether there are any pending changes."""
        data_dirty = (
            self._is_dirty
            if self._is_dirty in (False, True)
            else self._global_history.current_position > 0
        )
        review_dirty = bool(
            self.merge_propositions is not None and self.merge_propositions.is_dirty()
        )
        return data_dirty or review_dirty

    def _update_save_feedback(self, saved=False):
        """Reflect the current curation-save state in the attached GUI."""
        if self.gui is None:
            return
        is_dirty = not saved and self.is_dirty()
        self.gui._set_dirty(is_dirty)
        save_action = self.gui.file_actions.get('save')
        if save_action is not None:
            save_action.setEnabled(is_dirty)
        if saved:
            self.gui.status_message = 'Curation changes saved.'

    def undo(self):
        """Undo the last action."""
        self._settle_selection()
        if self.selection.state.is_merge_mode and self._active_merge_proposition_key() is None:
            logger.warning('Undo is unavailable while a Merge workspace is active.')
            return
        # Selection-only exploration does not create history entries. Preserve the exact
        # state at the time undo is requested so redo remains a true inverse operation.
        if self._global_history.current_position > 0:
            workflow_after = self._merge_workflow_history_context()
            current_context = self._global_history.current_item.workflow_context_after
            if (
                workflow_after is None
                and isinstance(current_context, dict)
                and current_context.get('mode') == 'post_merge'
            ):
                workflow_after = {
                    'mode': 'post_merge',
                    'tables': self._workflow_context(),
                }
            self._global_history.update_current_context(
                selection_after=self.selection.snapshot(),
                workflow_context_after=workflow_after,
            )
        self._global_history.undo()
        # Undoing a merge proposition review emits no `cluster` event.
        self._update_save_feedback()

    def redo(self):
        """Undo the last undone action."""
        self._settle_selection()
        if self.selection.state.is_merge_mode:
            index = self._global_history.current_position + 1
            history = self._global_history._history
            if index >= len(history) or not self._is_merge_history_context(
                history[index].workflow_context
            ):
                logger.warning('Redo is unavailable for this Merge workspace.')
                return
        self._global_history.redo()
        self._update_save_feedback()

    def save(self):
        """Save the manual clustering back to disk.

        This method emits the `save_clustering(spike_clusters, groups, *labels)` event.
        After every save step succeeds, it emits `curation_saved`. It also does so when the clusters
        are saved but the merge proposition reviews cannot be, because their `curation.json` has
        changed: a handler of `save_proposition_reviews` returns False to tell it. The reviews then
        stay unsaved.
        It is up to the caller to react to this event and save the data to disk.

        """
        self._settle_selection()
        # Never save the clusters of a merge preview.
        self.merge_preview.exit()
        spike_clusters = self.clustering.spike_clusters
        groups = {
            c: self.cluster_meta.get('group', c) or 'unsorted' for c in self.clustering.cluster_ids
        }
        # List of tuples (field_name, dictionary).
        labels = [
            (field, self.get_labels(field))
            for field in self.cluster_meta.fields
            if field != 'next_cluster'
        ]
        emit('save_clustering', self, spike_clusters, groups, *labels)
        reviews_lost = False
        if self.merge_propositions is not None:
            responses = emit(
                'save_proposition_reviews',
                self,
                self.merge_propositions.catalog.review_mapping(),
            )
            if any(response is False for response in responses or ()):
                # Nothing is lost if the reviews have not changed since they were last saved.
                reviews_lost = self.merge_propositions.is_dirty()
            else:
                self.merge_propositions.mark_saved()
        # Cache the spikes_per_cluster array.
        self._save_spikes_per_cluster()
        self._is_dirty = False
        self._update_save_feedback(saved=not reviews_lost)
        emit('curation_saved', self)
        if reviews_lost:
            message = (
                'The clusters are saved, but not the reviews of the merge propositions: '
                '`curation.json` has changed since the dataset was opened. Open the dataset again '
                'to review its new propositions.'
            )
            if self.gui is not None:
                self.gui.status_message = message
            # An error, so that the user sees it in a dialog also when phy is closing.
            logger.error(message)

    def block(self):
        """Block until there are no pending actions.

        Only used in the automated testing suite.

        """
        debouncers = (
            self.cluster_view.debouncer,
            self.similarity_view.debouncer,
        )
        for _ in range(100):
            for debouncer in debouncers:
                debouncer.flush()
            _block(lambda: self.task_logger.has_finished() and not self._is_busy)
            if not any(debouncer.has_pending for debouncer in debouncers):
                break
        else:  # pragma: no cover
            raise RuntimeError('Could not flush pending selections.')
        assert not self._is_busy
        _wait(50)
