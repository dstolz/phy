"""Spike cleanup: find the spikes that the sorter counted twice and the spikes that occur at
once on distant parts of the probe, show them in the views, and move them to noise.

The computations are in `_coincident_spikes`; this module has the tool of the GUI.

"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
from itertools import combinations

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect
from PyQt5.QtWidgets import QTabWidget

from phy.gui.actions import Actions
from phy.gui.qt import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSlider,
    Qt,
    QTableWidget,
    QTableWidgetItem,
    QTimer,
    QVBoxLayout,
    QWidget,
    pyqtSignal,
)

from ._coincident_spikes import (
    FLANK,
    chance_synchrony,
    find_double_counted,
    group_events,
    neighbour_clusters,
    probe_parts,
    synchronous_spikes,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------

_NO_SPIKES = np.array([], dtype=np.int64)
_ORANGE = '#ff661a'
_INDICATOR_STYLESHEET = (
    f'background-color: {_ORANGE}; color: black; font-weight: bold; padding: 2px 10px;'
)

# The three searches. The first two are the double-counted spikes of the selected clusters,
# and of the first selected cluster with its neighbours.
SELECTED, NEIGHBOURS, SYNCHRONY = 'selected', 'neighbours', 'synchrony'
_TITLES = {
    SELECTED: 'double-counted spikes',
    NEIGHBOURS: 'double-counted spikes',
    SYNCHRONY: 'synchronous artifacts',
}

# name: (default, minimum, maximum, step, unit, number of decimals)
PARAMETERS = {
    # Largest time between the two detections of one spike, in ms.
    'duplicate_window': (0.25, 0.05, 2.0, 0.05, 'ms', 2),
    # Largest distance between the best channels of neighbour clusters, in µm.
    'neighbour_distance': (60.0, 10.0, 500.0, 10.0, 'µm', 0),
    # Largest time between the spikes of a synchronous event and its central spike, in ms.
    'synchrony_window': (0.5, 0.1, 5.0, 0.1, 'ms', 1),
    # Channels further apart than this are on different parts of the probe, in µm: between
    # the site spacing and the shank spacing (150 to 250 µm) of the usual multi-shank probes.
    # The nearest sites of shanks 150 µm apart are closer than that when they have two columns.
    'min_separation': (100.0, 10.0, 1000.0, 10.0, 'µm', 0),
    # Number of parts of the probe with a spike in a synchronous event.
    'min_parts': (3, 2, 12, 1, 'parts', 0),
    # Number of spikes in a synchronous event: an artifact reaches many units at once.
    'min_spikes': (5, 2, 30, 1, 'spikes', 0),
}

_WHOLE = ('min_parts', 'min_spikes')

# Bounds of the work and of the tables.
MAX_SELECTED_CLUSTERS = 12
MAX_NEIGHBOURS = 40
MAX_ROWS = 60
# Number of shifted spike trains that give the chance level of the synchronous events.
N_SHUFFLES = 3
# Largest number of clusters selected with a synchronous event.
MAX_EVENT_CLUSTERS = 8


def _count(n, noun):
    return f'{n:,} {noun}' if n == 1 else f'{n:,} {noun}s'


def _percent(value):
    if value is None:
        return ''
    return f'{value:.2f}%' if value < 10 else f'{value:.1f}%'


def _number(value):
    """A count that may not be whole, such as a number expected by chance."""
    if value is None:
        return ''
    return f'{value:.1f}' if value < 100 else f'{value:,.0f}'


def _count_text(value, noun):
    """A number expected by chance, with its noun."""
    return f'{_number(value)} {noun}s'


def _parameter_text(name, value):
    unit, decimals = PARAMETERS[name][4:]
    return f'{value:.{decimals}f} {unit}'


# ------------------------------------------------------------------------------
# Panel
# ------------------------------------------------------------------------------


class _ParameterSlider:
    """The widgets of one parameter: its name, a slider and its value with its unit."""

    def __init__(self, name, label, tooltip, panel):
        self.name = name
        _, self.minimum, self.maximum, self.step, _, _ = PARAMETERS[name]
        self.label = QLabel(label, panel)
        self.slider = QSlider(Qt.Horizontal, panel)
        self.slider.setRange(0, int(round((self.maximum - self.minimum) / self.step)))
        self.slider.setSingleStep(1)
        self.slider.setPageStep(5)
        self.slider.setMinimumWidth(180)
        self.slider.setToolTip('Drag, or scroll the mouse wheel over the slider.\n' + tooltip)
        # Keys go to the shortcuts of the main window.
        self.slider.setFocusPolicy(Qt.NoFocus)
        self.text = QLabel(panel)
        self.text.setMinimumWidth(60)
        self.label.setToolTip(tooltip)

    @property
    def widgets(self):
        return self.label, self.slider, self.text

    def value(self):
        value = self.minimum + self.slider.value() * self.step
        return int(round(value)) if self.name in _WHOLE else round(float(value), 6)

    def set(self, value):
        """Show a value, without telling that the user changed it."""
        blocked = self.slider.blockSignals(True)
        self.slider.setValue(int(round((value - self.minimum) / self.step)))
        self.slider.blockSignals(blocked)
        self.text.setText(_parameter_text(self.name, value))

    def set_enabled(self, enabled):
        for widget in self.widgets:
            widget.setEnabled(enabled)


def _table(headers, panel):
    table = QTableWidget(0, len(headers), panel)
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setFocusPolicy(Qt.NoFocus)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.setMinimumHeight(120)
    return table


def _item(text, data=None, tooltip=''):
    item = QTableWidgetItem(text)
    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    if data is not None:
        item.setData(Qt.UserRole, data)
    if tooltip:
        item.setToolTip(tooltip)
    return item


class SpikeCleanupPanel(QWidget):
    """The two searches of the spike cleanup, one per tab, with their parameters as sliders,
    what they find, and the buttons that move the spikes found to noise and leave the preview.

    A tool window over the GUI, which never takes the keyboard: the shortcuts of the GUI keep
    working while it is shown.

    """

    # Emitted with the search when the user changes the tab or the clusters compared.
    mode_changed = pyqtSignal(str)
    # Emitted with the name and the value of a parameter that the user changed.
    parameter_changed = pyqtSignal(str, object)
    # Emitted with a pair of clusters and whether its duplicates are taken.
    pair_toggled = pyqtSignal(int, int, bool)
    # Emitted with the clusters of the row that the user clicked.
    clusters_requested = pyqtSignal(object)
    # Emitted with +1 or -1 for the next or previous synchronous event.
    event_requested = pyqtSignal(int)
    selected_only_changed = pyqtSignal(bool)
    apply_requested = pyqtSignal()
    closed = pyqtSignal()

    duplicate_headers = (
        'Use',
        'Clusters',
        'Distance',
        'Coincident',
        'By chance',
        '× chance',
        '% of 1st',
        '% of 2nd',
        'Moves from',
    )
    synchrony_headers = ('Cluster', 'Group', 'Flagged spikes', '% of its spikes')

    def __init__(self, parent=None, apply_key=''):
        super().__init__(parent, Qt.Tool)
        self.setObjectName('spike-cleanup')
        self.setWindowTitle('Spike cleanup')
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.sliders = {}
        self._filling = False

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        self.tabs.setFocusPolicy(Qt.NoFocus)
        layout.addWidget(self.tabs)
        self.tabs.addTab(self._duplicate_tab(), 'Double-counted spikes')
        self.tabs.addTab(self._synchrony_tab(), 'Synchronous artifacts')
        self.tabs.currentChanged.connect(self._on_mode)

        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.apply = QPushButton(self)
        self.apply.setToolTip(
            'Move the orange spikes to one new noise cluster, as one undo step'
            + (f' ({apply_key})' if apply_key else '')
        )
        self.apply.clicked.connect(self.apply_requested.emit)
        self.leave = QPushButton('Leave the preview', self)
        self.leave.setToolTip('Stop the preview: nothing is changed')
        self.leave.clicked.connect(self.close)
        buttons.addWidget(self.apply)
        buttons.addStretch(1)
        buttons.addWidget(self.leave)
        for button in (self.apply, self.leave):
            button.setFocusPolicy(Qt.NoFocus)
        self.set_apply(0, 0)

    # Tabs
    # -------------------------------------------------------------------------

    def _add_sliders(self, layout, rows):
        grid = QGridLayout()
        layout.addLayout(grid)
        for i, (name, label, tooltip) in enumerate(rows):
            row = self.sliders[name] = _ParameterSlider(name, label, tooltip, self)
            for column, widget in enumerate(row.widgets):
                grid.addWidget(widget, i, column)
            row.slider.valueChanged.connect(lambda _, row=row: self._on_slider(row))
        grid.setColumnStretch(1, 1)

    def _label(self, layout, text=''):
        label = QLabel(text, self)
        label.setWordWrap(True)
        label.setTextFormat(Qt.RichText)
        layout.addWidget(label)
        return label

    def _duplicate_tab(self):
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        self.duplicate_help = self._label(layout)
        scope = QHBoxLayout()
        layout.addLayout(scope)
        scope.addWidget(QLabel('Compare', self))
        self.scope = QComboBox(self)
        self.scope.addItem('the selected clusters with each other', SELECTED)
        self.scope.addItem('the first selected cluster with its neighbours', NEIGHBOURS)
        self.scope.setFocusPolicy(Qt.NoFocus)
        self.scope.currentIndexChanged.connect(self._on_mode)
        scope.addWidget(self.scope)
        scope.addStretch(1)
        self._add_sliders(
            layout,
            (
                (
                    'duplicate_window',
                    'Spikes within ±',
                    'Two spikes at most this far apart are one spike counted twice.',
                ),
                (
                    'neighbour_distance',
                    'Neighbours within',
                    'Clusters whose best channel is at most this far from the best channel of '
                    'the first selected cluster, from the channel positions.',
                ),
            ),
        )
        self.duplicate_summary = self._label(layout)
        self.duplicate_table = _table(self.duplicate_headers, self)
        self.duplicate_table.itemChanged.connect(self._on_item_changed)
        self.duplicate_table.cellClicked.connect(
            lambda row, column: self._on_cell_clicked(self.duplicate_table, row, column)
        )
        layout.addWidget(self.duplicate_table, 1)
        return tab

    def _synchrony_tab(self):
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        self.synchrony_help = self._label(
            layout,
            f'Spikes at the same time on distant parts of the probe are probably movement, '
            f'licking or electrical artifacts. All clusters are searched; the spikes found '
            f'are drawn in <b style="color: {_ORANGE}">orange</b> in every view, for the '
            f'selected clusters. Nothing changes until you move them.',
        )
        self._add_sliders(
            layout,
            (
                (
                    'synchrony_window',
                    'Spikes within ±',
                    'The spikes of an event are at most this far from its central spike.',
                ),
                (
                    'min_separation',
                    'Probe parts more than',
                    'Channels at most this far apart, directly or through other channels, are '
                    'one part of the probe. Between the site spacing and the shank spacing, '
                    'the parts are the shanks. The channel positions are used, not the '
                    'shank numbers.',
                ),
                (
                    'min_parts',
                    'Spikes on at least',
                    'Number of parts of the probe with a spike in an event. Two busy units '
                    'often fire together by chance: three parts or more do less often.',
                ),
                (
                    'min_spikes',
                    'Events of at least',
                    'Number of spikes in an event, all clusters together. An artifact reaches '
                    'many units at once; raise it when chance gives as many events as found.',
                ),
            ),
        )
        self.synchrony_summary = self._label(layout)
        self.synchrony_table = _table(self.synchrony_headers, self)
        self.synchrony_table.cellClicked.connect(
            lambda row, column: self._on_cell_clicked(self.synchrony_table, row, column)
        )
        layout.addWidget(self.synchrony_table, 1)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.previous_event = QPushButton('Previous event', self)
        self.next_event = QPushButton('Next event', self)
        tooltip = 'Show the {} synchronous event in the Trace View and select its clusters'
        self.previous_event.setToolTip(tooltip.format('previous'))
        self.next_event.setToolTip(tooltip.format('next'))
        self.previous_event.clicked.connect(lambda: self.event_requested.emit(-1))
        self.next_event.clicked.connect(lambda: self.event_requested.emit(1))
        self.event_label = QLabel(self)
        self.selected_only = QCheckBox('Move the spikes of the selected clusters only', self)
        self.selected_only.setToolTip(
            'Unchecked, the button below moves the flagged spikes of all clusters: every '
            'cluster that loses spikes gets a new id.'
        )
        self.selected_only.toggled.connect(self.selected_only_changed.emit)
        for widget in (self.previous_event, self.next_event, self.selected_only):
            widget.setFocusPolicy(Qt.NoFocus)
        row.addWidget(self.previous_event)
        row.addWidget(self.next_event)
        row.addWidget(self.event_label)
        row.addStretch(1)
        layout.addWidget(self.selected_only)
        return tab

    # Signals
    # -------------------------------------------------------------------------

    def mode(self):
        """The search shown."""
        if self.tabs.currentIndex() == 1:
            return SYNCHRONY
        return self.scope.currentData()

    def set_mode(self, mode):
        """Show a search, without telling that the user chose it."""
        blocked = [w.blockSignals(True) for w in (self.tabs, self.scope)]
        self.tabs.setCurrentIndex(1 if mode == SYNCHRONY else 0)
        if mode != SYNCHRONY:
            self.scope.setCurrentIndex(self.scope.findData(mode))
        for widget, state in zip((self.tabs, self.scope), blocked):
            widget.blockSignals(state)
        self.sliders['neighbour_distance'].set_enabled(self.mode() == NEIGHBOURS)

    def _on_mode(self, *args):
        self.sliders['neighbour_distance'].set_enabled(self.mode() == NEIGHBOURS)
        self.mode_changed.emit(self.mode())

    def _on_slider(self, row):
        row.text.setText(_parameter_text(row.name, row.value()))
        self.parameter_changed.emit(row.name, row.value())

    def _on_item_changed(self, item):
        if self._filling or item.column() != 0:
            return
        pair = item.data(Qt.UserRole)
        if pair is not None:
            self.pair_toggled.emit(pair[0], pair[1], item.checkState() == Qt.Checked)

    def _on_cell_clicked(self, table, row, column):
        item = table.item(row, 0)
        clusters = item.data(Qt.UserRole) if item is not None else None
        # The check box of the first column of the pairs is not a request to select them.
        if clusters is not None and not (table is self.duplicate_table and column == 0):
            self.clusters_requested.emit(tuple(clusters))

    def closeEvent(self, e):
        self.closed.emit()
        super().closeEvent(e)

    # Content
    # -------------------------------------------------------------------------

    def set_parameters(self, values):
        for name, row in self.sliders.items():
            row.set(values[name])

    def set_selected_only(self, checked):
        blocked = self.selected_only.blockSignals(True)
        self.selected_only.setChecked(checked)
        self.selected_only.blockSignals(blocked)

    def set_duplicate_help(self, rule):
        """Explain the search and state which spike of a pair moves."""
        if rule == 'amplitude':
            loser = (
                'the spike of the cluster with the <b>smaller amplitude</b> (the Amplitude '
                'column of the Cluster View)'
            )
        else:
            loser = (
                'the spike of the cluster with <b>fewer spikes</b>, as the amplitude of the '
                'clusters is not known'
            )
        self.duplicate_help.setText(
            f'One spike detected twice gives two spikes at nearly the same time, in two '
            f'clusters on the same channels or in one cluster. The duplicates are drawn in '
            f'<b style="color: {_ORANGE}">orange</b> in every view. Nothing changes until you '
            f'move them.<br>Of the two spikes of a pair, {loser} moves; in one cluster, the '
            f'later spike moves. The other spike of the pair always stays.'
        )

    def _fill(self, table, rows):
        self._filling = True
        try:
            table.clearContents()
            table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, item in enumerate(row):
                    if j:
                        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    table.setItem(i, j, item)
        finally:
            self._filling = False

    def set_duplicates(self, summary, pairs, distances, window_ms):
        """Show the pairs of clusters compared: a list of `PairCoincidences`."""
        self.duplicate_summary.setText(summary)
        low, high = (f * window_ms for f in FLANK)
        chance = (
            f'Number of pairs expected within the window if the clusters fired independently: '
            f'the mean of the cross-correlogram at lags from {low:g} to {high:g} ms.'
        )
        rows = []
        for pair in pairs:
            use = _item('', data=(pair.cluster_a, pair.cluster_b))
            use.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            use.setCheckState(Qt.Checked if pair.included else Qt.Unchecked)
            use.setToolTip(
                'Checked: the duplicates of this pair are drawn in orange and moved by the '
                'button below. Checked at first for the pairs with more coincidences than '
                'chance explains.'
            )
            if pair.is_within:
                name = f'{pair.cluster_a} alone'
            else:
                name = f'{pair.cluster_a} and {pair.cluster_b}'
            distance = distances.get((pair.cluster_a, pair.cluster_b))
            ratio = f'{pair.ratio:.1f}' if pair.ratio is not None else ''
            rows.append(
                (
                    use,
                    _item(name),
                    _item(f'{distance:.0f} µm' if distance is not None else ''),
                    _item(f'{pair.n_coincident:,}', tooltip='Pairs of spikes within the window.'),
                    _item(_number(pair.expected), tooltip=chance),
                    _item(
                        ratio,
                        tooltip='Coincident pairs divided by the number expected by chance. '
                        'Empty when no pair is expected by chance. The pairs with clearly more '
                        'coincidences than chance are checked at first.',
                    ),
                    _item(_percent(pair.percent_a)),
                    _item('' if pair.is_within else _percent(pair.percent_b)),
                    _item(
                        f'{pair.loser}: {len(pair.spike_ids):,}' if pair.included else '',
                        tooltip='The cluster that loses its duplicates, and how many.',
                    ),
                )
            )
        self._fill(self.duplicate_table, rows)

    def set_synchrony(self, summary, rows, event_text='', has_events=False):
        """Show the clusters with flagged spikes: `(cluster_id, group, n, percent)` rows."""
        self.synchrony_summary.setText(summary)
        self._fill(
            self.synchrony_table,
            [
                (
                    _item(str(cluster_id), data=(cluster_id,)),
                    _item(group or ''),
                    _item(f'{n:,}'),
                    _item(_percent(percent)),
                )
                for cluster_id, group, n, percent in rows
            ],
        )
        self.event_label.setText(event_text)
        self.previous_event.setEnabled(has_events)
        self.next_event.setEnabled(has_events)

    def set_apply(self, n_spikes, n_clusters):
        """Show how many spikes the apply button would move."""
        if n_spikes:
            self.apply.setText(
                f'Move {_count(n_spikes, "spike")} of {_count(n_clusters, "cluster")} to noise'
            )
        else:
            self.apply.setText('Move to noise')
        self.apply.setEnabled(bool(n_spikes))


# ------------------------------------------------------------------------------
# Spike cleanup
# ------------------------------------------------------------------------------


class SpikeCleanup:
    """Find the spikes counted twice and the spikes that occur at once on distant parts of
    the probe, show them in the views, and move them to noise when the user asks.

    There are three searches, from the `Quality` menu and the tabs of a panel:

    * the double-counted spikes of the selected clusters, compared with each other and each
      with itself;
    * the double-counted spikes of the first selected cluster and its neighbours, the clusters
      whose best channel is within `neighbour_distance` µm;
    * the synchronous artifacts: the spikes within `±synchrony_window` of a spike with at
      least `min_spikes` spikes on at least `min_parts` parts of the probe around it, where
      the parts are the groups of channels more than `min_separation` µm apart.

    While a search is on, the spikes found are drawn in the split color in every view, like
    the spikes of the outlier preview: the search is a split selection (see
    `SplitSelectionMixin`). The search follows the selection, the changes of the clusters
    and the sliders of the panel.

    Nothing changes in the curation until `move_to_noise`, which moves the spikes found to
    one new noise cluster through the `move_spikes_to_noise` action of the Supervisor, as one
    undo step. Of two coincident spikes, one always stays.

    Constructor
    -----------

    supervisor : Supervisor
    spike_times : array-like
        Time of every spike, in seconds, sorted.
    channel_positions : array-like
        `(n_channels, 2)` positions in µm, or None: the searches that need positions are
        then unavailable.
    best_channel : function
        `best_channel(cluster_id)` returns the channel with the largest waveform of a cluster.
    cluster_amplitude : function
        `cluster_amplitude(cluster_id)` returns the amplitude of a cluster, or None. Without
        it, the cluster with fewer spikes loses its duplicates.

    """

    # Milliseconds between a change of a slider and the search.
    update_delay = 150
    menu = '&Quality'

    def __init__(
        self,
        supervisor,
        spike_times,
        channel_positions=None,
        best_channel=None,
        cluster_amplitude=None,
    ):
        self.supervisor = supervisor
        self.spike_times = spike_times
        self.channel_positions = (
            np.asarray(channel_positions, dtype=np.float64)
            if channel_positions is not None
            else None
        )
        self._best_channel = best_channel
        self._cluster_amplitude = cluster_amplitude
        self.parameters = {name: values[0] for name, values in PARAMETERS.items()}
        self.selected_only = False
        self.mode = None
        self.is_active = False
        self.panel = None
        self.actions = None
        self._gui = None
        self._indicator = None
        self._handlers = ()
        self._is_sorted = None
        # The best channel of every cluster: a cluster never changes.
        self._channels = {}
        # The user's choice of the pairs whose duplicates are taken.
        self._choices = {}
        self._duplicates = None
        self._synchrony = None
        self._ids = _NO_SPIKES
        self._event = -1
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.update)
        self._chance_timer = QTimer()
        self._chance_timer.setSingleShot(True)
        self._chance_timer.timeout.connect(self._chance_step)

    @property
    def gui(self):
        """The GUI whose views preview the spikes found."""
        return self._gui

    @property
    def spike_ids(self):
        """The spikes that `move_to_noise` would move, sorted."""
        if self.mode == SYNCHRONY and self.selected_only and len(self._ids):
            selected = np.asarray(self.supervisor.selected, dtype=np.int64)
            clusters = self.supervisor.clustering.spike_clusters[self._ids]
            return self._ids[np.isin(clusters, selected)]
        return self._ids

    @property
    def duplicates(self):
        """What the last search of double-counted spikes found (see `find_double_counted`),
        or None."""
        return self._duplicates

    @property
    def synchrony(self):
        """What the last search of synchronous artifacts found, or None."""
        return self._synchrony

    # GUI
    # -------------------------------------------------------------------------

    def attach(self, gui):
        """Add the searches to the `Quality` menu of the GUI."""
        self._gui = gui
        state = gui.state.get('spike_cleanup', None) or {}
        for name, (_, minimum, maximum, _, _, _) in PARAMETERS.items():
            value = state.get(name, None)
            if isinstance(value, (int, float)) and minimum <= value <= maximum:
                self.parameters[name] = int(value) if name in _WHOLE else float(value)
        self.selected_only = bool(state.get('selected_only', False))

        self.actions = Actions(
            gui, name='Spike cleanup', menu=self.menu, insert_menu_before='&View'
        )
        self.actions.separator()
        self.actions.add(
            self.find_double_counted_spikes,
            name='Find double-counted spikes',
            alias='fdc',
            docstring='Show the spikes of the selected clusters that are within a fraction '
            'of a millisecond of each other, as one spike detected twice, with the number '
            'expected by chance. Nothing changes until you move them to noise.',
        )
        self.actions.add(
            self.find_double_counted_spikes_with_neighbours,
            name='Find double-counted spikes with neighbours',
            alias='fdn',
            docstring='Compare the first selected cluster with the clusters on the channels '
            'around it, and show the spikes detected twice. Nothing changes until you move '
            'them to noise.',
        )
        self.actions.add(
            self.find_synchronous_artifacts,
            name='Find synchronous artifacts',
            alias='fsa',
            docstring='Show the spikes that occur at the same time on distant parts of the '
            'probe, in all clusters, with the number expected by chance. Nothing changes '
            'until you move them to noise.',
        )
        self.actions.add(
            self.next_synchronous_event,
            name='Next synchronous event',
            alias='nse',
            docstring='Show the next synchronous event in the Trace View and select its clusters.',
        )
        self.actions.add(
            self.previous_synchronous_event,
            name='Previous synchronous event',
            alias='pse',
            docstring='Show the previous synchronous event in the Trace View and select its '
            'clusters.',
        )
        self.actions.add(
            self.move_to_noise,
            name='Move coincident spikes to noise',
            alias='mcn',
            set_busy=True,
            docstring='Move the orange spikes of the spike cleanup to one new noise cluster, '
            'as one undo step. Of two coincident spikes, one always stays.',
        )
        self.actions.separator()

        @connect(sender=gui)
        def on_close(sender):
            unconnect(on_close)
            gui.state['spike_cleanup'] = dict(self.parameters, selected_only=self.selected_only)
            self.exit()
            self._timer.stop()
            self._chance_timer.stop()
            if self.panel is not None:
                self.panel.deleteLater()
                self.panel = None
            self._gui = None

    def find_double_counted_spikes(self):
        """Find the spikes counted twice in the selected clusters."""
        return self.enter(SELECTED)

    def find_double_counted_spikes_with_neighbours(self):
        """Find the spikes counted twice in the first selected cluster and its neighbours."""
        return self.enter(NEIGHBOURS)

    def find_synchronous_artifacts(self):
        """Find the spikes that occur at once on distant parts of the probe."""
        return self.enter(SYNCHRONY)

    def next_synchronous_event(self):
        """Show the next synchronous event in the Trace View."""
        self.go_to_event(1)

    def previous_synchronous_event(self):
        """Show the previous synchronous event in the Trace View."""
        self.go_to_event(-1)

    # Preview
    # -------------------------------------------------------------------------

    def _unavailable(self, mode):
        """Return why a search cannot run, or None."""
        supervisor = self.supervisor
        if self._is_sorted is None:
            times = np.asarray(self.spike_times)
            self._is_sorted = bool(len(times) < 2 or np.all(np.diff(times) >= 0))
        if not self._is_sorted:
            return (
                'The spike times of this dataset are not sorted: coincident spikes cannot be '
                'found.'
            )
        if mode != SELECTED and (self.channel_positions is None or self._best_channel is None):
            return 'This dataset has no channel positions: this search is unavailable.'
        if supervisor.selection.state.is_merge_mode:
            return f'Leave Merge mode to find {_TITLES[mode]}.'
        if supervisor.merge_preview.is_active:
            return f'Leave the merge preview to find {_TITLES[mode]}.'
        return None

    def enter(self, mode):
        """Start a search and show what it finds. Return whether it is on."""
        reason = self._unavailable(mode)
        if reason:
            logger.warning(reason)
            self._set_status(reason)
            return False
        changed = mode != self.mode
        self.mode = mode
        if not self.is_active:
            self.is_active = True
            self._connect()
            # A lasso, split boxes and the outlier preview are drawn in the same color.
            emit('split_selection_activated', self)
        if changed:
            self._choices = {}
            self._event = -1
        self._set_ui(True)
        self._set_status(
            f'Preview of the {_TITLES[mode]}: the orange spikes would move to noise. '
            'Nothing has changed.'
        )
        self.update()
        return True

    def exit(self, message=''):
        """Stop the preview. Return whether it was on."""
        if not self.is_active:
            return False
        self.is_active = False
        self.mode = None
        self._timer.stop()
        self._chance_timer.stop()
        self._disconnect()
        self._duplicates = None
        self._synchrony = None
        self._ids = _NO_SPIKES
        if self.gui is not None:
            emit('split_preview_changed', self, contains=None)
        self._set_ui(False)
        self._set_status(message)
        return True

    def set_parameter(self, name, value, delay=False):
        """Change a window, a distance or the number of parts, and search again: at once, or
        after `update_delay` ms without another change."""
        _, minimum, maximum, _, _, _ = PARAMETERS[name]
        value = min(max(value, minimum), maximum)
        self.parameters[name] = int(round(value)) if name in _WHOLE else float(value)
        if self.panel is not None:
            self.panel.sliders[name].set(self.parameters[name])
        if not self.is_active:
            return
        if delay:
            self._timer.start(self.update_delay)
        else:
            self.update()

    def set_pair_included(self, cluster_a, cluster_b, included):
        """Take or leave the duplicates of a pair of clusters."""
        self._choices[frozenset((int(cluster_a), int(cluster_b)))] = bool(included)
        if self.is_active:
            self.update()

    def set_selected_only(self, checked):
        """Whether `move_to_noise` moves the synchronous spikes of the selected clusters
        only."""
        self.selected_only = bool(checked)
        if self.panel is not None:
            self.panel.set_selected_only(self.selected_only)
        self._show()

    def update(self):
        """Search again, and show the spikes found."""
        self._timer.stop()
        if not self.is_active:
            return
        supervisor = self.supervisor
        if supervisor.selection.state.is_merge_mode or supervisor.merge_preview.is_active:
            self.exit('Spike cleanup left.')
            return
        self._chance_timer.stop()
        if self.mode == SYNCHRONY:
            self._duplicates = None
            self._find_synchrony()
        else:
            self._synchrony = None
            self._find_duplicates()
        self._show()
        if self.gui is not None:
            emit('split_preview_changed', self, contains=self.contains)
        if self._synchrony is not None and len(self._synchrony.chance) < N_SHUFFLES:
            self._chance_timer.start(0)

    def contains(self, spike_ids):
        """Return a boolean array telling which of these spikes were found. The views call it
        on the spikes they display."""
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        ids = self._ids
        if not len(ids):
            return np.zeros(len(spike_ids), dtype=bool)
        index = np.minimum(np.searchsorted(ids, spike_ids), len(ids) - 1)
        return ids[index] == spike_ids

    def _own_split_preview_spikes(self):
        """The spikes found in the selected clusters, by cluster: the views that show
        waveforms draw those of the spikes they do not display."""
        out = {}
        if len(self._ids):
            clusters = self.supervisor.clustering.spike_clusters[self._ids]
            for cluster_id in self.supervisor.selected:
                ids = self._ids[clusters == cluster_id]
                if len(ids):
                    out[int(cluster_id)] = ids
        return out

    # Events
    # -------------------------------------------------------------------------

    def _connect(self):
        supervisor = self.supervisor

        @connect(event='select', sender=supervisor)
        def on_select(sender, cluster_ids, **kwargs):
            if self.mode == SYNCHRONY:
                # The search covers all clusters: only what is shown follows the selection.
                self._show()
            else:
                self.update()

        @connect(event='cluster', sender=supervisor)
        def on_cluster(sender, up):
            # The clusters of the pairs have new ids. An action emits several of these events.
            self._choices = {}
            self._timer.start(0)

        @connect(event='split_selection_activated')
        def on_split_selection_activated(sender):
            if sender is not self and getattr(sender, 'gui', None) is self.gui:
                self.exit('Spike cleanup left: another split selection started.')

        self._handlers = (on_select, on_cluster, on_split_selection_activated)

    def _disconnect(self):
        for handler in self._handlers:
            unconnect(handler)
        self._handlers = ()

    # Double-counted spikes
    # -------------------------------------------------------------------------

    def _channel(self, cluster_id):
        """The best channel of a cluster, or None."""
        if cluster_id not in self._channels:
            channel = None
            if self._best_channel is not None:
                try:
                    channel = self._best_channel(cluster_id)
                except Exception as e:  # pragma: no cover
                    logger.debug('No best channel for cluster %d: %s', cluster_id, e)
            self._channels[cluster_id] = int(channel) if channel is not None else None
        return self._channels[cluster_id]

    def _position(self, cluster_id):
        """The position of the best channel of a cluster in µm, or None."""
        channel = self._channel(cluster_id) if self.channel_positions is not None else None
        if channel is None or not 0 <= channel < len(self.channel_positions):
            return None
        return self.channel_positions[channel]

    def _distance(self, cluster_a, cluster_b):
        a, b = self._position(cluster_a), self._position(cluster_b)
        return float(np.linalg.norm(a - b)) if a is not None and b is not None else None

    def _amplitude(self, cluster_id):
        if self._cluster_amplitude is None:
            return None
        try:
            value = self._cluster_amplitude(cluster_id)
        except Exception as e:  # pragma: no cover
            logger.debug('No amplitude for cluster %d: %s', cluster_id, e)
            return None
        return float(value) if value is not None and np.isfinite(value) else None

    def _is_noise(self, cluster_id):
        return self.supervisor.cluster_meta.get('group', cluster_id) == 'noise'

    def _find_duplicates(self):
        supervisor = self.supervisor
        spikes_per_cluster = supervisor.clustering.spikes_per_cluster
        selected = [
            c
            for c in dict.fromkeys(int(c) for c in supervisor.selected)
            if c in spikes_per_cluster
        ]
        notes = []
        if self.mode == NEIGHBOURS:
            reference = selected[0] if selected else None
            pairs = []
            if reference is not None and self._position(reference) is None:
                notes.append(f'Cluster {reference} has no best channel.')
            elif reference is not None:
                positions = {reference: self._position(reference)}
                for cluster_id in map(int, supervisor.clustering.cluster_ids):
                    position = None if self._is_noise(cluster_id) else self._position(cluster_id)
                    if position is not None:
                        positions.setdefault(cluster_id, position)
                distance = self.parameters['neighbour_distance']
                neighbours = neighbour_clusters(reference, positions, distance)
                if len(neighbours) > MAX_NEIGHBOURS:
                    notes.append(
                        f'Only the {MAX_NEIGHBOURS} nearest of {len(neighbours)} neighbours '
                        'are compared.'
                    )
                    neighbours = neighbours[:MAX_NEIGHBOURS]
                pairs = [(reference, reference)] + [(reference, c) for c, _ in neighbours]
        else:
            if len(selected) > MAX_SELECTED_CLUSTERS:
                notes.append(
                    f'Only the first {MAX_SELECTED_CLUSTERS} of the {len(selected)} selected '
                    'clusters are compared.'
                )
                selected = selected[:MAX_SELECTED_CLUSTERS]
            pairs = [(c, c) for c in selected] + list(combinations(selected, 2))
        clusters = list(dict.fromkeys(c for pair in pairs for c in pair))
        amplitudes = {c: self._amplitude(c) for c in clusters}

        def included(pair):
            key = frozenset((pair.cluster_a, pair.cluster_b))
            return self._choices.get(key, pair.exceeds_chance)

        found = find_double_counted(
            self.spike_times,
            spikes_per_cluster,
            pairs,
            self.parameters['duplicate_window'] * 1e-3,
            amplitudes=amplitudes,
            included=included,
        )
        found.notes = notes
        found.reference = selected[0] if selected and self.mode == NEIGHBOURS else None
        found.distances = {
            (pair.cluster_a, pair.cluster_b): self._distance(pair.cluster_a, pair.cluster_b)
            for pair in found.pairs
            if not pair.is_within
        }
        self._duplicates = found
        self._ids = found.spike_ids

    def _duplicate_summary(self):
        found = self._duplicates
        window = _parameter_text('duplicate_window', self.parameters['duplicate_window'])
        if not found.pairs:
            text = 'Select a cluster to look for its double-counted spikes.'
            return ' '.join([text, *found.notes])
        if self.mode == NEIGHBOURS:
            n = len(found.pairs) - 1
            distance = _parameter_text('neighbour_distance', self.parameters['neighbour_distance'])
            where = (
                f'Cluster {found.reference} and its {_count(n, "neighbour")} within '
                f'{distance} (noise clusters left out)'
            )
        else:
            n = len({c for pair in found.pairs for c in (pair.cluster_a, pair.cluster_b)})
            where = f'{_count(n, "selected cluster")}'
        n_pairs = sum(pair.included and bool(len(pair.spike_ids)) for pair in found.pairs)
        n_excess = sum(pair.exceeds_chance for pair in found.pairs)
        parts = [
            f'{where}, spikes within ±{window}.',
            f'<b>{_count(len(found.spike_ids), "duplicate")}</b> in the '
            f'{_count(n_pairs, "checked pair")}.',
            f'{_count(n_excess, "pair")} of {len(found.pairs)} '
            f'{"has" if n_excess == 1 else "have"} more coincidences than chance explains.',
        ]
        return '<br>'.join(parts + found.notes)

    # Synchronous artifacts
    # -------------------------------------------------------------------------

    def _find_synchrony(self):
        supervisor = self.supervisor
        clustering = supervisor.clustering
        spike_clusters = np.asarray(clustering.spike_clusters)
        times = np.asarray(self.spike_times, dtype=np.float64)
        window = self.parameters['synchrony_window'] * 1e-3
        min_parts = int(self.parameters['min_parts'])
        min_spikes = int(self.parameters['min_spikes'])
        channel_parts = probe_parts(self.channel_positions, self.parameters['min_separation'])
        n_parts = int(channel_parts.max()) + 1 if len(channel_parts) else 0

        cluster_ids = np.asarray(clustering.cluster_ids, dtype=np.int64)
        size = int(max(cluster_ids.max() if len(cluster_ids) else 0, spike_clusters.max())) + 1
        part_of_cluster = np.full(size, -1, dtype=np.int64)
        is_noise = np.zeros(size, dtype=bool)
        for cluster_id in map(int, cluster_ids):
            channel = self._channel(cluster_id)
            if channel is not None and 0 <= channel < len(channel_parts):
                part_of_cluster[cluster_id] = channel_parts[channel]
            is_noise[cluster_id] = self._is_noise(cluster_id)
        spike_parts = part_of_cluster[spike_clusters]
        # The spikes already in noise take part in the events, and are not flagged again.
        counted = ~is_noise[spike_clusters]

        flagged = synchronous_spikes(times, spike_parts, window, min_parts, min_spikes)
        # The events are those of all the flagged spikes: one with noise spikes in the middle
        # is still one event.
        ids = np.flatnonzero(flagged).astype(np.int64)
        events = group_events(times[ids], window)
        ids, events = ids[counted[ids]], events[counted[ids]]
        events = np.unique(events, return_inverse=True)[1] if len(events) else events
        clusters, counts = np.unique(spike_clusters[ids], return_counts=True)
        order = np.lexsort((clusters, -counts))
        self._synchrony = Bunch(
            spike_ids=ids,
            events=events,
            n_events=int(events[-1]) + 1 if len(events) else 0,
            clusters=clusters[order],
            counts=counts[order],
            n_parts=n_parts,
            part_sizes=np.bincount(channel_parts, minlength=n_parts),
            n_spikes=len(times),
            # What chance gives: `(n_events, n_spikes)` for every shifted spike train.
            chance=[],
            _input=(times, spike_parts, window, min_parts, min_spikes, counted),
        )
        self._ids = ids
        self._event = -1

    def _chance_step(self):
        """Count the events of one more shifted spike train, and go on."""
        found = self._synchrony
        if not self.is_active or found is None or len(found.chance) >= N_SHUFFLES:
            return
        times, spike_parts, window, min_parts, min_spikes, counted = found._input
        found.chance.append(
            chance_synchrony(
                times,
                spike_parts,
                window,
                min_parts,
                min_spikes,
                counted=counted,
                seed=len(found.chance),
            )
        )
        self._show()
        if len(found.chance) < N_SHUFFLES:
            self._chance_timer.start(0)

    def finish(self):
        """Compute the chance level of the synchronous events at once."""
        self._chance_timer.stop()
        while self._synchrony is not None and len(self._synchrony.chance) < N_SHUFFLES:
            self._chance_step()
        self._chance_timer.stop()

    def expected_synchrony(self):
        """The number of synchronous events and of flagged spikes expected by chance, the mean
        over the shifted spike trains, or None while they are computed."""
        found = self._synchrony
        if found is None or len(found.chance) < N_SHUFFLES:
            return None
        return tuple(float(x) for x in np.mean(found.chance, axis=0))

    def _synchrony_summary(self):
        found = self._synchrony
        p = self.parameters
        window = _parameter_text('synchrony_window', p['synchrony_window'])
        separation = _parameter_text('min_separation', p['min_separation'])
        sizes = ', '.join(str(n) for n in found.part_sizes[:12])
        sizes += ', …' if found.n_parts > 12 else ''
        lines = [
            f'The probe has {_count(found.n_parts, "part")} more than {separation} apart '
            f'({sizes} channels).'
        ]
        if found.n_parts < p['min_parts']:
            lines.append(
                f'<b>No event can span {p["min_parts"]} parts.</b> Lower the separation or the '
                'number of parts.'
            )
            return '<br>'.join(lines)
        percent = 100.0 * len(found.spike_ids) / found.n_spikes if found.n_spikes else 0.0
        lines.append(
            f'Found within ±{window}: <b>{_count(found.n_events, "event")}</b>, '
            f'<b>{_count(len(found.spike_ids), "spike")}</b> ({_percent(percent)} of all '
            f'spikes) in {_count(len(found.clusters), "cluster")}; noise clusters left out.'
        )
        expected = self.expected_synchrony()
        if expected is None:
            lines.append(
                f'By chance: computing ({len(found.chance)}/{N_SHUFFLES} shifted spike trains)…'
            )
        else:
            n_events, n_spikes = expected
            line = (
                f'By chance: about <b>{_count_text(n_events, "event")}</b>, '
                f'{_count_text(n_spikes, "spike")} (mean of {N_SHUFFLES} searches with the '
                'spikes of every part shifted in time).'
            )
            if found.n_events and 2 * n_events >= found.n_events:
                line += (
                    ' <b>Chance explains half of these events or more:</b> raise the number '
                    'of parts or of spikes.'
                )
            elif n_events:
                line += f' {found.n_events / n_events:.1f} × more were found.'
            lines.append(line)
        if len(found.clusters) > MAX_ROWS:
            lines.append(f'The table shows the {MAX_ROWS} clusters with the most flagged spikes.')
        return '<br>'.join(lines)

    def go_to_event(self, step=1):
        """Show the next (`step=1`) or previous (`step=-1`) synchronous event in the Trace
        View, and select its clusters."""
        found = self._synchrony
        if not self.is_active or found is None:
            if not self.enter(SYNCHRONY):
                return
            found = self._synchrony
        if not found.n_events:
            self._set_status('There is no synchronous event to show.')
            return
        self._event = (max(self._event, -1 if step > 0 else 0) + step) % found.n_events
        ids = found.spike_ids[found.events == self._event]
        time = float(np.mean(np.asarray(self.spike_times)[ids]))
        clusters = self.supervisor.clustering.spike_clusters[ids]
        cluster_ids = [int(c) for c in dict.fromkeys(clusters.tolist())]
        self._set_status(
            f'Synchronous event {self._event + 1:,} of {found.n_events:,} at {time:.4f} s: '
            f'{_count(len(ids), "spike")} of {_count(len(cluster_ids), "cluster")}.'
        )
        self.supervisor.select(cluster_ids[:MAX_EVENT_CLUSTERS])
        # The Trace View of the controller follows this event.
        emit('select_time', self, time)
        self._show()

    # Move to noise
    # -------------------------------------------------------------------------

    def move_to_noise(self):
        """Move the spikes found to one new noise cluster, as one undo step. Return the
        number of spikes moved."""
        if not self.is_active:
            message = 'Find double-counted spikes or synchronous artifacts first.'
            logger.warning(message)
            self._set_status(message)
            return 0
        # The search is up to date with the sliders.
        if self._timer.isActive():
            self.update()
        spike_ids = np.array(self.spike_ids, dtype=np.int64)
        if not len(spike_ids):
            self._set_status('The spike cleanup shows no spike to move.')
            return 0
        supervisor = self.supervisor
        title = _TITLES[self.mode]
        n_clusters = len(np.unique(supervisor.clustering.spike_clusters[spike_ids]))
        before = supervisor.clustering.spike_clusters[spike_ids].copy()
        emit('action', supervisor.action_creator, 'move_spikes_to_noise', spike_ids)
        after = supervisor.clustering.spike_clusters[spike_ids]
        if np.array_equal(before, after):
            self._set_status('No spike was moved.')
            return 0
        message = (
            f'Moved {_count(len(spike_ids), "spike")} ({title}) from '
            f'{_count(n_clusters, "cluster")} to the new noise cluster {int(after[0])}. '
            'Undo puts them back.'
        )
        logger.info(message)
        self._set_status(message)
        return len(spike_ids)

    # User interface
    # -------------------------------------------------------------------------

    def _set_status(self, message):
        if self.gui is not None:
            self.gui.status_message = message

    def _show(self):
        """Show what the search found in the panel."""
        panel = self.panel
        if panel is None or not self.is_active:
            return
        spike_ids = self.spike_ids
        clusters = self.supervisor.clustering.spike_clusters[spike_ids]
        panel.set_apply(len(spike_ids), len(np.unique(clusters)))
        if self._duplicates is not None:
            found = self._duplicates
            panel.set_duplicate_help(found.rule)
            panel.set_duplicates(
                self._duplicate_summary(),
                found.pairs[:MAX_ROWS],
                found.distances,
                self.parameters['duplicate_window'],
            )
        elif self._synchrony is not None:
            found = self._synchrony
            n_per_cluster = self.supervisor.clustering.spikes_per_cluster
            rows = []
            for cluster_id, n in zip(found.clusters[:MAX_ROWS], found.counts[:MAX_ROWS]):
                cluster_id = int(cluster_id)
                total = len(n_per_cluster.get(cluster_id, ()))
                rows.append(
                    (
                        cluster_id,
                        self.supervisor.cluster_meta.get('group', cluster_id),
                        int(n),
                        100.0 * n / total if total else None,
                    )
                )
            event = f'Event {self._event + 1:,} of {found.n_events:,}' if self._event >= 0 else ''
            panel.set_synchrony(
                self._synchrony_summary(), rows, event_text=event, has_events=bool(found.n_events)
            )

    def _create_panel(self):
        gui = self.gui
        panel = SpikeCleanupPanel(parent=gui)
        panel.mode_changed.connect(self.enter)
        panel.parameter_changed.connect(lambda name, value: self.set_parameter(name, value, True))
        panel.pair_toggled.connect(self.set_pair_included)
        panel.clusters_requested.connect(self._on_clusters_requested)
        panel.event_requested.connect(self.go_to_event)
        panel.selected_only_changed.connect(self.set_selected_only)
        panel.apply_requested.connect(self.move_to_noise)
        panel.closed.connect(self._on_panel_closed)
        panel.resize(820, 700)
        # At the top right corner of the GUI, away from the tables on the left.
        corner = gui.mapToGlobal(gui.rect().topRight())
        panel.move(max(corner.x() - panel.width() - 40, 0), corner.y() + 120)
        return panel

    def _on_clusters_requested(self, cluster_ids):
        """Select the clusters of a row of the panel."""
        cluster_ids = [int(c) for c in cluster_ids]
        if self.mode == SELECTED:
            # The selection is what is compared: the table would lose its other rows.
            return
        if self.mode == NEIGHBOURS and self._duplicates is not None:
            # The reference stays first, so that its neighbours stay listed.
            reference = self._duplicates.reference
            cluster_ids = [reference] + [c for c in cluster_ids if c != reference]
        self.supervisor.select(cluster_ids)

    def _on_panel_closed(self):
        self.exit()

    def _set_ui(self, active):
        """Show the panel and the indicator, or remove them."""
        gui = self.gui
        if gui is None:
            return
        if not active:
            if self.panel is not None:
                self.panel.hide()
            if self._indicator is not None:
                gui.statusBar().removeWidget(self._indicator)
                self._indicator.deleteLater()
                self._indicator = None
            return
        if self.panel is None:
            self.panel = self._create_panel()
        self.panel.set_mode(self.mode)
        self.panel.set_parameters(self.parameters)
        self.panel.set_selected_only(self.selected_only)
        self.panel.show()
        if self._indicator is None:
            self._indicator = QLabel(gui)
            self._indicator.setStyleSheet(_INDICATOR_STYLESHEET)
            gui.statusBar().addPermanentWidget(self._indicator)
        self._indicator.setText(
            f'{_TITLES[self.mode].upper()}: orange spikes would move to noise. '
            'Close the Spike cleanup panel to leave.'
        )
        self._indicator.show()


def attach_spike_cleanup(controller, gui):
    """Create the spike cleanup of a controller and add it to the `Quality` menu of its GUI.
    Return it, or None for a dataset without spike times."""
    model = getattr(controller, 'model', None)
    spike_times = getattr(model, 'spike_times', None)
    supervisor = getattr(controller, 'supervisor', None)
    if spike_times is None or supervisor is None:
        return None
    cleanup = SpikeCleanup(
        supervisor,
        spike_times,
        channel_positions=getattr(model, 'channel_positions', None),
        best_channel=getattr(controller, 'get_best_channel', None),
        cluster_amplitude=getattr(controller, 'get_cluster_amplitude', None),
    )
    cleanup.attach(gui)
    controller.spike_cleanup = cleanup
    return cleanup
