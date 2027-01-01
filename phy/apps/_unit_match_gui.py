"""Unit Match view: the units of the open session and their matches in another session.

`UnitMatchMixin` adds to a controller the view `UnitMatchView` (View > Add view) and the action
"Match units with another session…" in the Quality menu. The view only reads the two
datasets: it changes no cluster and no label of either.

"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
import threading
import warnings
from pathlib import Path

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect
from PyQt5.QtWidgets import QFileDialog, QSplitter

from phy.cluster import _unit_match as um
from phy.gui import Actions
from phy.gui.qt import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    Qt,
    QVBoxLayout,
    QWidget,
    TaskCancelledError,
    Worker,
    mockable,
    pyqtSignal,
    thread_pool,
)
from phy.gui.widgets import Table

from . import _unit_match_report as report

logger = logging.getLogger(__name__)

# A dock can be made too small for the plot: matplotlib then warns at every repaint.
warnings.filterwarnings('ignore', message='constrained_layout not applied')

QUALITY_MENU = '&Quality'


# ------------------------------------------------------------------------------
# Dialogs
# ------------------------------------------------------------------------------


@mockable
def _ask_params_path(parent, start):  # pragma: no cover
    """Ask for the `params.py` of another session. Returns '' when cancelled."""
    path, _ = QFileDialog.getOpenFileName(
        parent,
        'Choose the params.py of another session of the same probe',
        start,
        'params.py (params.py);;Python files (*.py)',
    )
    return path


@mockable
def _ask_tsv_path(parent, start):  # pragma: no cover
    """Ask where to export the match table. Returns '' when cancelled."""
    path, _ = QFileDialog.getSaveFileName(
        parent, 'Export the unit matches', start, 'Tab-separated values (*.tsv)'
    )
    return path


# ------------------------------------------------------------------------------
# View
# ------------------------------------------------------------------------------


class _MatchTable(Table):
    """A table whose rows are the units of the open session. Clicking a row emits
    `unit_match_row`, not the `select` event that cluster tables emit."""

    def _on_row_clicked(self, index):
        row_id = self._visible_ids()[index.row()]
        self.set_selected_ids([row_id])
        emit('unit_match_row', self, row_id)


def _round(value, digits=3):
    return None if value is None else round(float(value), digits)


class UnitMatchView(QWidget):
    """The units of the open session with their matches in another session of the same probe.

    Each row is a unit of the open session: the matched unit of the other session, the score
    of the match (0 to 1), the runner-up (best score of either unit with any other unit; a
    runner-up close to the score marks an ambiguous match) and the components of the score.
    Clicking a row selects the unit in the GUI and draws the two mean waveforms on the
    channels both sessions have, and the two autocorrelograms.

    The view reads the other dataset and writes nothing: no cluster or label is changed in
    either session. The table can be exported to a TSV file.

    Constructor
    -----------

    snapshot : function
        `snapshot()` returns the current curation of the open session. It is called on the GUI
        thread, and its result is given to `compute`.
    compute : function
        `compute(curation, other_params_path, params, groups, progress)` returns a Bunch with
        `result` (see `phy.cluster._unit_match.match_sessions()`) and `control` (split-half
        control of the open session). It runs on a worker thread.
    select : function
        `select(unit_id)` selects a unit of the open session in the GUI and returns whether
        the unit still exists.
    dir_path : Path
        Directory of the open dataset.
    enable_threading : bool
        Whether to compute in a background thread.

    """

    _default_position = 'right'
    columns = (
        'id',
        'match',
        'score',
        'runner_up',
        'runner_up_unit',
        'waveform',
        'distance_um',
        'acg',
        'amplitude',
        'peak_shape',
        'channels',
    )
    # Parameters kept between sessions of the GUI.
    state_attrs = ('threshold', 'max_distance_um', 'max_shift_um', 'groups')
    # The other session is remembered for each dataset.
    local_state_attrs = ('other_params_path',)

    _progress = pyqtSignal(str)

    def __init__(
        self, snapshot=None, compute=None, select=None, dir_path=None, enable_threading=True
    ):
        super().__init__()
        self._snapshot = snapshot
        self._compute = compute
        self._select = select
        self.dir_path = Path(dir_path) if dir_path else Path.cwd()
        self._enable_threading = enable_threading
        defaults = um.MatchParams()
        self.threshold = defaults.threshold
        self.max_distance_um = defaults.max_distance_um
        self.max_shift_um = defaults.max_shift_um
        self.groups = 'good'
        self.other_params_path = ''
        self.result = None
        self.control = None
        self.gui = None
        self._closed = False
        self._busy = False
        self._outdated = False
        self._token = 0
        # Set when the view is closed, to stop the computation.
        self._cancelled = threading.Event()
        self._matches = {}
        self._unmatched = {}
        # The parameters and the units of the last match that was started, and the units of the
        # result shown.
        self._started = None
        self._result_groups = None

        self.info = QLabel(self)
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.choose_button = QPushButton('Choose session…', self)
        self.choose_button.setToolTip(
            'Choose the params.py file of another session recorded with the same probe,\n'
            'and match its units with those of this session.'
        )
        self.choose_button.clicked.connect(lambda checked=False: self.choose_session())
        self.again_button = QPushButton('Match again', self)
        self.again_button.setToolTip(
            'Repeat the matching with the same session, using the current clusters and settings.'
        )
        self.again_button.clicked.connect(lambda checked=False: self.match_again())
        self.export_button = QPushButton('Export TSV…', self)
        self.export_button.setToolTip('Save the table of matches as a tab-separated (TSV) file.')
        self.export_button.clicked.connect(lambda checked=False: self.export_tsv())
        buttons = QHBoxLayout()
        for button in (self.choose_button, self.again_button, self.export_button):
            buttons.addWidget(button)
        buttons.addStretch(1)

        self.table = _MatchTable(
            columns=list(self.columns), data=[], sort=('score', 'desc'), title='Unit matches'
        )
        self.table.table_view.setSelectionMode(QAbstractItemView.SingleSelection)

        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.match_figure = Figure(figsize=(6, 3), dpi=100, layout='constrained')
        self.plot = FigureCanvasQTAgg(self.match_figure)
        self.plot.setMinimumHeight(220)

        splitter = QSplitter(Qt.Vertical, self)
        splitter.addWidget(self.table)
        splitter.addWidget(self.plot)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(buttons)
        layout.addWidget(self.info)
        layout.addWidget(splitter, 1)

        self._progress.connect(self._on_progress)
        connect(self._on_row, event='unit_match_row', sender=self.table)
        self._refresh()

    # State
    # -------------------------------------------------------------------------

    @property
    def state(self):
        """The persisted attributes of the view."""
        return Bunch({k: getattr(self, k) for k in self.state_attrs + self.local_state_attrs})

    def set_state(self, state):
        """Restore persisted attributes; invalid values keep the defaults."""
        for key, kind in (
            ('threshold', float),
            ('max_distance_um', float),
            ('max_shift_um', float),
        ):
            try:
                value = kind(state[key])
            except (KeyError, TypeError, ValueError):
                continue
            try:
                self._params(**{key: value})
            except ValueError:
                continue
            setattr(self, key, value)
        if state.get('groups') in um.GROUP_CHOICES:
            self.groups = state['groups']
        if isinstance(state.get('other_params_path'), str):
            self.other_params_path = state['other_params_path']
        self._refresh()

    def _params(self, **changes):
        values = {
            'threshold': self.threshold,
            'max_distance_um': self.max_distance_um,
            'max_shift_um': self.max_shift_um,
        }
        values.update(changes)
        return um.MatchParams(**values)

    # GUI
    # -------------------------------------------------------------------------

    def attach(self, gui):
        """Add the view to the GUI, with its menu."""
        gui.add_view(self, position=self._default_position)
        self.gui = gui
        gui.state.add_local_keys([f'{self.name}.{key}' for key in self.local_state_attrs])
        self.set_state(gui.state.get_view_state(self))

        self.actions = Actions(gui, name=self.name, view=self)
        self.actions.add(
            self.choose_session,
            name='Choose session…',
            alias='umc',
            show_shortcut=False,
            icon='f07c',
            tooltip='Choose the session to compare with…',
        )
        self.actions.add(
            self.match_again,
            name='Match again',
            alias='uma',
            show_shortcut=False,
            icon='f2f1',
            tooltip='Compute the matches again',
        )
        self.actions.add(
            self.export_tsv,
            name='Export TSV…',
            alias='ume',
            show_shortcut=False,
            icon='f56e',
            tooltip='Save the matches in a file…',
        )
        self.actions.add(
            self.set_threshold,
            name='Set score threshold (0 to 1)…',
            alias='umt',
            prompt=True,
            prompt_default=lambda: f'{self.threshold:g}',
            show_shortcut=False,
            icon='f1de',
            tooltip='Set the lowest score of a match…',
        )
        self.actions.add(
            self.set_max_distance_um,
            name='Set largest distance between matched units (µm)…',
            alias='umd',
            prompt=True,
            prompt_default=lambda: f'{self.max_distance_um:g}',
            show_shortcut=False,
            icon='f337',
            tooltip='Set the largest distance between matched units…',
        )
        self.actions.add(
            self.set_max_shift_um,
            name='Set largest probe shift (µm, 0 for none)…',
            alias='ums',
            prompt=True,
            prompt_default=lambda: f'{self.max_shift_um:g}',
            show_shortcut=False,
            icon='f338',
            tooltip='Set the largest shift of the probe…',
        )
        self.actions.add(
            self.toggle_all_units,
            name='Match all units not labelled noise',
            alias='umg',
            checkable=True,
            checked=self.groups == 'all',
            show_shortcut=False,
            icon='f0ae',
            tooltip='Match every unit that is not marked as noise',
        )
        self.actions.add(self.close, name='Close', show_shortcut=False)

        connect(self._on_cluster, event='cluster')
        connect(self._on_select, event='select')

        def disconnect():
            self._closed = True
            # A result still being computed is dropped when it arrives.
            self._token += 1
            self._cancelled.set()
            unconnect(on_close_view)
            unconnect(on_close)
            unconnect(on_closed)
            # The handlers that are methods of the view, and those of its table.
            unconnect(self, self.table)

        @connect
        def on_close_view(view_, gui_):
            if view_ is not self:
                return
            gui.state.update_view_state(self, self.state)
            disconnect()
            gui.remove_menu(self.name)
            for action in self.actions._actions_dict.values():
                gui.removeAction(action.qaction)
            if self.actions in gui.actions:
                gui.actions.remove(self.actions)

        @connect(event='close_accepted', sender=gui)
        def on_close(sender):
            gui.state.update_view_state(self, self.state)

        # `closed` follows an accepted closure of the window; `close` can still be refused.
        @connect(sender=gui)
        def on_closed(sender):
            disconnect()

        self._refresh()

    def close(self):
        """Close the view."""
        if getattr(self, 'dock', None) is not None:
            self.dock.close()
        else:
            self._closed = True
            self._cancelled.set()
            unconnect(self, self.table)
            super().close()

    def _status(self, message):
        if self.gui is not None:
            self.gui.status_message = message

    # Actions
    # -------------------------------------------------------------------------

    def choose_session(self):
        """Choose the params.py of another session of the same probe and match its units with
        the units of this session. Nothing is written in either dataset."""
        if self._busy:
            self._status('Unit matching is running. Wait for it to finish.')
            return
        start = self.other_params_path or str(self.dir_path.parent)
        path = str(_ask_params_path(self, start) or '').strip()
        if not path:
            return
        self.match(path)

    def match_again(self):
        """Match again with the same session, from the current clusters and parameters."""
        if not self.other_params_path:
            return self.choose_session()
        self.match(self.other_params_path)

    def match(self, other_params_path):
        """Match the units of this session with those of the dataset of `other_params_path`."""
        if self._busy:
            self._status('Unit matching is running. Wait for it to finish.')
            return
        path = Path(other_params_path)
        if not path.is_file():
            self._fail(f'There is no file {path}.')
            return
        self.other_params_path = str(path)
        self._token += 1
        token = self._token
        params = self._params()
        groups = self.groups
        self._started = (params, groups)
        self._busy = True
        self._refresh(f'Matching with {path} …')
        self._status(f'Unit matching: reading {path}')

        def progress(message):
            # The view may be deleted, and the dataset be about to close.
            if self._cancelled.is_set():
                raise TaskCancelledError()
            self._progress.emit(str(message))

        def compute(*args):
            try:
                return self._compute(*args)
            except TaskCancelledError:
                # Not an error to report: `_done()` ignores the result of a closed view.
                return None

        # The curation is copied on the GUI thread, so that the worker thread compares a
        # consistent curation whatever is done meanwhile.
        curation = self._snapshot() if self._snapshot is not None else None
        if not self._enable_threading:
            try:
                out = self._compute(curation, path, params, groups, progress)
            except Exception as e:
                self._done(token, None, str(e))
            else:
                self._done(token, out, None)
            return
        worker = Worker(compute, curation, path, params, groups, progress)
        worker.signals.result.connect(lambda out: self._done(token, out, None))
        worker.signals.error.connect(lambda err: self._done(token, None, str(err[1])))
        thread_pool().start(worker)

    def export_tsv(self):
        """Write the match table to a tab-separated file. The file has no `cluster_id` column,
        so it is not read back as a cluster label, wherever it is saved."""
        if self.result is None:
            self._status('There are no unit matches to export yet.')
            return
        path = str(_ask_tsv_path(self, str(self.dir_path / report.TSV_NAME)) or '').strip()
        if not path:
            return
        um.write_matches_tsv(path, [self.result])
        self._status(f'{len(self.result.matches)} unit matches written to {path}')
        return path

    def _set_param(self, name, value, label):
        try:
            value = float(value)
            self._params(**{name: value})
        except (TypeError, ValueError) as e:
            self._status(
                f'{label}: {e}' if isinstance(e, ValueError) else f'{label}: not a number.'
            )
            return
        setattr(self, name, value)
        self._settings_changed()

    def _settings_changed(self):
        """Run the matching again with the new settings."""
        if self._busy:
            # See `_done()`.
            self._status('Unit matching will run again with the new settings when it ends.')
        elif self.other_params_path and self.result is not None:
            self.match_again()
        else:
            self._refresh()

    def set_threshold(self, threshold):
        """Lowest score of an accepted match, between 0 and 1. The matching is run again."""
        self._set_param('threshold', threshold, 'Score threshold')

    def set_max_distance_um(self, distance_um):
        """Largest distance between two matched units, after removing the probe shift, in µm.
        The matching is run again."""
        self._set_param('max_distance_um', distance_um, 'Largest distance')

    def set_max_shift_um(self, shift_um):
        """Largest probe shift between the sessions looked for, in µm. 0: do not estimate a
        shift. The matching is run again."""
        self._set_param('max_shift_um', shift_um, 'Largest probe shift')

    def toggle_all_units(self, checked):
        """Match every unit not labelled noise, instead of the units labelled good only. The
        matching is run again."""
        self.groups = 'all' if checked else 'good'
        self._settings_changed()

    # Results
    # -------------------------------------------------------------------------

    def _on_progress(self, message):
        if not self._closed and self._busy:
            self._status(f'Unit matching: {message}')

    def _fail(self, message):
        self._busy = False
        self._refresh(f'Unit matching failed: {message}')
        self._status(f'Unit matching failed: {message}')
        logger.warning('Unit matching failed: %s', message)

    def _done(self, token, out, error):
        if self._closed or token != self._token:
            return
        self._busy = False
        started = self._started
        if error is not None:
            self._fail(error)
        else:
            self.result, self.control = out.result, out.control
            self._result_groups = started[1]
            self._outdated = False
            self._fill()
            self._refresh()
            self._status(report.summary_text(self.result))
            emit('unit_matches_computed', self, self.result)
        # A setting was changed while the matching was running.
        if not self._closed and not self._busy and started != (self._params(), self.groups):
            self.match_again()

    def _fill(self):
        result = self.result
        self._matches = {m['unit_a']: m for m in result.matches}
        other = result.b.label
        rows = []
        for m in result.matches:
            runner = (
                f'{m["runner_up_session"]} {m["runner_up_unit"]}'
                if m['runner_up_unit'] is not None
                else None
            )
            rows.append(
                {
                    'id': m['unit_a'],
                    'match': m['unit_b'],
                    'score': _round(m['score']),
                    'runner_up': _round(m['runner_up_score']),
                    'runner_up_unit': runner,
                    'waveform': _round(m['waveform']),
                    'distance_um': _round(m['distance_um'], 1),
                    'acg': _round(m['acg']),
                    'amplitude': _round(m['amplitude']),
                    'peak_shape': _round(m['peak_shape']),
                    'channels': m['n_shared_channels'],
                    '_tooltip': f'Unit {m["unit_a"]} matches unit {m["unit_b"]} of {other}.',
                }
            )
        for u in result.unmatched_a:
            best = (
                f'Its best candidate scores {u["best_score"]:.2f}.'
                if u['best_score'] is not None
                else 'No unit of the other session is close enough.'
            )
            rows.append({'id': u['unit'], '_tooltip': f'No match in {other}. {best}'})
        self._unmatched = {u['unit']: u for u in result.unmatched_a}
        self.table.remove_all_and_add(rows)
        self.table.sort_by('score', 'desc')
        self._show_text('Select a unit, here or in the Cluster View, to compare its match.')

    def summary(self):
        """Lines of text describing the state of the view."""
        if self.result is None:
            units = 'units labelled good' if self.groups == 'good' else 'units not labelled noise'
            lines = [
                'Match the units of this session with another session of the same probe '
                f'({units}; score ≥ {self.threshold:g}; within {self.max_distance_um:g} µm). '
                'Nothing is written in either dataset.'
            ]
            if self.other_params_path:
                lines.append(f'Last session matched: {self.other_params_path}')
            return lines
        result = self.result
        lines = [
            f'Other session: {result.b.path}',
            report.summary_text(result),
            'Only units labelled good are matched, in both sessions.'
            if self._result_groups == 'good'
            else 'All units not labelled noise are matched, in both sessions.',
        ]
        lines.append(
            f'{len(result.unmatched_a)} units of this session and {len(result.unmatched_b)} of '
            f'the other have no match. {int((result.a_to_b >= 0).sum())} shared channels.'
        )
        if self.control is not None:
            lines.append(report.control_text(self.control, result.params.threshold))
        if self._outdated:
            lines.insert(
                0,
                'Outdated: clusters or groups changed since these matches were computed. '
                'Match again.',
            )
        return lines

    def _refresh(self, message=None):
        """Update the text and the buttons."""
        lines = [message] if message else self.summary()
        self.info.setText('\n'.join(lines))
        self.choose_button.setEnabled(not self._busy)
        self.again_button.setEnabled(not self._busy and bool(self.other_params_path))
        self.export_button.setEnabled(not self._busy and self.result is not None)
        dock = getattr(self, 'dock', None)
        if dock is None:
            return
        if message:
            dock.set_status(message)
        elif self.result is None:
            dock.set_status('No session matched yet')
        else:
            r = self.result
            if r.shift_n_pairs:
                x, y = np.round(r.shift) + 0.0
                shift = f'shift x {x:+.0f}, y {y:+.0f} µm'
            else:
                shift = 'no shift removed'
            status = f'{len(r.matches)}/{len(r.a)} units matched with {r.b.label} · {shift}'
            dock.set_status(('OUTDATED · ' if self._outdated else '') + status)

    # Links with the GUI
    # -------------------------------------------------------------------------

    def _show_text(self, text):
        """Write a line in the place of the plots."""
        self.match_figure.clear()
        self.match_figure.text(0.5, 0.5, text, ha='center', va='center', wrap=True)
        self.plot.draw_idle()

    def show_unit(self, unit_id):
        """Draw the match of a unit of this session, if it has one."""
        if self.result is None:
            return
        match = self._matches.get(unit_id)
        if match is not None:
            report.draw_match(self.match_figure, self.result, match)
            self.plot.draw_idle()
        else:
            unmatched = self._unmatched.get(unit_id)
            if unmatched is None:
                text = f'Unit {unit_id} was not matched: see above which units are.'
            elif unmatched['best_score'] is None:
                text = f'Unit {unit_id}: no unit of the other session is close enough.'
            else:
                text = (
                    f'Unit {unit_id} has no match: its best candidate scores '
                    f'{unmatched["best_score"]:.2f}, below the threshold.'
                )
            self._show_text(text)

    def _on_row(self, sender, unit_id):
        if self._closed:
            return
        self.show_unit(unit_id)
        if self._select is not None and not self._select(unit_id):
            self._status(f'Unit {unit_id} no longer exists in this session. Match again.')

    def _on_select(self, sender, cluster_ids, **kwargs):
        """Follow the selection of the GUI: show the match of the first selected cluster."""
        if self._closed or self.result is None or not isinstance(cluster_ids, list):
            return
        if sender.__class__.__name__ != 'Supervisor' or not cluster_ids:
            return
        unit_id = int(cluster_ids[0])
        if self.table.get_selected_ids() == [unit_id]:
            return
        # A cluster that was not matched has no row: clear the match of the previous one.
        known = unit_id in self._matches or unit_id in self._unmatched
        self.table.set_selected_ids([unit_id] if known else [])
        if known:
            self.table.scroll_to(unit_id)
        self.show_unit(unit_id)

    def _on_cluster(self, sender, up):
        """A merge, a split or a change of group changes the units being matched: the matches
        no longer describe them."""
        if self._closed or self.result is None or self._outdated:
            return
        changed = len(getattr(up, 'added', ()) or ()) or len(getattr(up, 'deleted', ()) or ())
        regrouped = str(getattr(up, 'description', '')) == 'metadata_group' and len(
            getattr(up, 'metadata_changed', ()) or ()
        )
        if changed or regrouped:
            self._outdated = True
            self._refresh()


# ------------------------------------------------------------------------------
# Controller
# ------------------------------------------------------------------------------


class UnitMatchMixin:
    """Add unit matching with another session to a controller with templates."""

    _new_views = ('UnitMatchView',)

    def __init__(self, *args, **kwargs):
        # Held while a worker thread may read the model, which must not be closed meanwhile.
        self._unit_match_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def close(self, close_model=True):
        """Release files owned by the controller, once a matching that is running has stopped."""
        with self._unit_match_lock:
            super().close(close_model=close_model)

    def _set_view_creator(self):
        super()._set_view_creator()
        self.view_creator['UnitMatchView'] = self.create_unit_match_view

    def _unit_match_compute(self, curation, other_params_path, params, groups, progress):
        """Match the units of this session, as currently curated, with the saved curation of
        another dataset. Runs on a worker thread: it only reads the model."""
        with self._unit_match_lock:
            if self._model_closed:
                raise TaskCancelledError()
            return self._unit_match_sessions(curation, other_params_path, params, groups, progress)

    def _unit_match_sessions(self, curation, other_params_path, params, groups, progress):
        spike_clusters, cluster_groups = curation
        here = Path(self.dir_path) / 'params.py'
        label_a, label_b = um.session_labels([here, other_params_path])
        progress(f'summarizing the units of {label_a}')
        a = um.session_from_model(
            self.model,
            label=label_a,
            path=here,
            groups=groups,
            spike_clusters=spike_clusters,
            cluster_groups=cluster_groups,
        )
        if not len(a):
            raise ValueError(
                report.no_template_message(a)
                or (
                    'This session has no unit labelled good. Label good units, or turn on '
                    '"Match all units not labelled noise" in the menu of the view.'
                    if groups == 'good'
                    else 'This session has no unit to match.'
                )
            )
        progress(f'reading {other_params_path}')
        other = um.read_model(other_params_path)
        try:
            b = um.session_from_model(other, label=label_b, path=other_params_path, groups=groups)
        finally:
            other.close()
        if not len(b):
            raise ValueError(
                report.no_template_message(b)
                or (
                    f'The other session has no unit labelled good ({other_params_path}).'
                    if groups == 'good'
                    else f'The other session has no unit to match ({other_params_path}).'
                )
            )
        result = um.match_sessions(a, b, params, progress=progress)
        progress('split-half control of this session')
        control = um.split_half_control(
            self.model,
            label=label_a,
            groups=groups,
            params=params,
            spike_clusters=spike_clusters,
            cluster_groups=cluster_groups,
        )
        return Bunch(result=result, control=control)

    def create_unit_match_view(self):
        """Create the Unit Match view: this session's units and their matches in another
        session of the same probe."""

        def snapshot():
            supervisor = self.supervisor
            return (
                supervisor.clustering.spike_clusters.copy(),
                {
                    int(c): supervisor.cluster_meta.get('group', c)
                    for c in supervisor.clustering.cluster_ids
                },
            )

        def select(unit_id):
            if unit_id not in self.supervisor.clustering.cluster_ids:
                return False
            self.supervisor.select([unit_id])
            return True

        return UnitMatchView(
            snapshot=snapshot,
            compute=self._unit_match_compute,
            select=select,
            dir_path=self.dir_path,
            enable_threading=self._enable_threading,
        )

    def match_units_with_another_session(self, gui):
        """Show the Unit Match view and choose another session to match with this one."""
        views = gui.list_views('UnitMatchView')
        view = views[0] if views else gui.create_and_add_view('UnitMatchView')
        if view is None:  # pragma: no cover
            return
        view.dock.show()
        view.dock.raise_()
        view.choose_session()
        return view

    def _create_quality_actions(self, gui):
        super()._create_quality_actions(gui)
        actions = Actions(gui, name='Unit matching', menu=QUALITY_MENU, insert_menu_before='&Help')

        def match_units_with_another_session():
            """Choose another sorted session of the same probe (its params.py) and propose
            which of its units are the same neurons as the units of this session. Shows the
            Unit Match view. Nothing is written in either dataset."""
            return self.match_units_with_another_session(gui)

        actions.add(
            match_units_with_another_session,
            name='Match units with another session…',
            alias='mu',
            icon='match_units',
            tooltip='Find the same units in another session…',
        )
