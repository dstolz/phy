"""Dialog that tunes the unit classifier and trains it again from the GUI."""

import logging

import numpy as np

from phy.cluster._unit_classifier import (
    CLASSES,
    MISSING_SKLEARN,
    TRAINING_OPTIONS,
    changed_options,
    sklearn_version,
)
from phy.cluster._unit_features import FEATURE_GROUPS
from phy.gui.qt import (
    LatestTask,
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    _wrap_tooltip,
    message_box,
    pyqtSignal,
)

from ._classifier import evaluate_settings, train_with_settings
from ._classifier_io import (
    default_settings,
    read_dataset_entries,
    read_settings,
    settings_key,
    store_dir,
    store_fingerprint,
    training_set,
    update_settings,
)

logger = logging.getLogger(__name__)

SUBMENU = 'Classifier suggestions'

_BACKEND_LABELS = {
    'hgb': 'Gradient-boosted trees',
    'logreg': 'Logistic regression',
    'mlp': 'Small neural network',
}
_BACKEND_TOOLTIP = (
    'Gradient-boosted trees: the default, which also handles missing features.\n'
    'Logistic regression: a simple linear model.\n'
    'Small neural network: uses the samples of the waveform directly.'
)

# Label and tooltip of every feature group.
_FEATURE_LABELS = {
    'shape': ('Waveform shape', 'Durations, slopes and peak ratios on the peak channel'),
    'footprint': ('Spatial footprint', 'Spread and agreement of the waveform across channels'),
    'raw': (
        'Raw waveforms',
        'Amplitude, signal-to-noise ratio and variability of the raw waveforms. '
        'Empty for datasets without raw data',
    ),
    'scalar': (
        'Amplitude and firing',
        'Amplitude, number of spikes, firing rate and presence in the recording',
    ),
    'isolation': (
        'Refractory period',
        'Fraction of short inter-spike intervals, and the contamination that it suggests',
    ),
}

# Label and tooltip of every training option, and the labels of its choices or the decimals and
# the step of its value.
_OPTION_WIDGETS = {
    'balance': (
        'Balance the groups',
        'How much more the clusters of the rarer groups count. Balancing finds more of them, '
        'with more false alarms. The confidence (pred_conf) is then no longer the probability '
        'at the actual frequencies of the groups: check your thresholds again.',
        {'none': 'No', 'partial': 'Partly', 'full': 'Fully'},
    ),
    'correction_weight': (
        'Weight of corrections',
        'How many times a group that you gave against the suggestion counts, compared with any '
        'other group',
        (1, 0.5),
    ),
    'calibration': (
        'Confidence calibration',
        'How the confidence is computed. Isotonic follows the data more closely and needs '
        'thousands of clusters. Automatic uses it from 5000 clusters, and sigmoid below.',
        {'auto': 'Automatic', 'sigmoid': 'Sigmoid', 'isotonic': 'Isotonic'},
    ),
    'n_components': (
        'Waveform components',
        'Number of principal components of the waveform given to the model. 0 leaves the '
        'waveform itself out and keeps the features.',
        (0, 1),
    ),
    'learning_rate': (
        'Learning rate',
        'Contribution of each tree. A lower value needs more trees.',
        (2, 0.01),
    ),
    'max_iter': ('Number of trees', 'Largest number of trees per group', (0, 10)),
    'max_leaf_nodes': (
        'Leaves per tree',
        'Largest number of leaves of a tree. Fewer leaves make a simpler model.',
        (0, 1),
    ),
    'min_samples_leaf': (
        'Clusters per leaf',
        'Smallest number of clusters in a leaf. More clusters make a simpler model.',
        (0, 1),
    ),
    'l2_regularization': (
        'Regularization',
        'L2 penalty of the trees. A higher value makes a simpler model.',
        (2, 0.1),
    ),
    'C': (
        'Inverse regularization',
        'A lower value makes a simpler model.',
        (3, 0.1),
    ),
    'hidden_units': (
        'Hidden units',
        'Size of the first hidden layer. The second one is half as large.',
        (0, 8),
    ),
    'alpha': (
        'Regularization',
        'L2 penalty of the weights. A higher value makes a simpler model.',
        (4, 0.0001),
    ),
}

_INTRODUCTION = (
    'Change how the good, mua and noise suggestions are learned from the clusters you have '
    'labeled. <b>Test</b> measures the settings on datasets held out from training, and changes '
    'nothing. <b>Train</b> makes the model and keeps the settings for the next trainings.'
)
_TABLE_COLUMNS = ('Settings', *CLASSES, 'Accuracy', 'Macro-F1')
_TABLE_TOOLTIP = (
    'Measured on datasets held out from training.\n'
    'Precision: fraction of the clusters suggested as this group that you put in it.\n'
    'Recall: fraction of the clusters you put in this group that are suggested as such.\n'
    'Macro-F1: agreement averaged over the groups, whatever their size.\n'
    'Click a row to show its settings again.'
)


def describe_settings(settings):
    """Return how settings differ from the default ones, as a short text."""
    default = default_settings()
    parts = []
    if settings['backend'] != default['backend']:
        parts.append(_BACKEND_LABELS[settings['backend']])
    if settings['feature_groups'] != default['feature_groups']:
        names = [_FEATURE_LABELS[name][0].lower() for name in settings['feature_groups']]
        parts.append('features: ' + ', '.join(names))
    for name, value in changed_options(settings['backend'], settings['options']).items():
        label, _, widget = _OPTION_WIDGETS[name]
        text = widget[value].lower() if isinstance(widget, dict) else f'{value:g}'
        parts.append(f'{label.lower()}: {text}')
    return '; '.join(parts) or 'default'


def _describe_training_set(data):
    """Return the size of a training set as text."""
    counts = ', '.join(f'{int(np.sum(data.y == name)):,} {name}' for name in CLASSES)
    return f'{len(data.y):,} clusters from {len(data.report):,} datasets ({counts})'


class _OptionRow:
    """The label and the box of a training option."""

    def __init__(self, option, dialog):
        self.option = option
        label, tooltip, widget = _OPTION_WIDGETS[option.name]
        self.label = QLabel(label, dialog)
        self._choices = None
        if option.choices is not None:
            self._choices = list(option.choices)
            self.box = QComboBox(dialog)
            self.box.addItems([widget[choice] for choice in self._choices])
        else:
            decimals, step = widget
            if isinstance(option.default, int):
                self.box = QSpinBox(dialog)
            else:
                self.box = QDoubleSpinBox(dialog)
                self.box.setDecimals(decimals)
            self.box.setRange(option.minimum, option.maximum)
            self.box.setSingleStep(step)
        for item in (self.label, self.box):
            item.setToolTip(_wrap_tooltip(tooltip))

    @property
    def value(self):
        """The value entered."""
        if self._choices is not None:
            return self._choices[self.box.currentIndex()]
        return self.box.value()

    @value.setter
    def value(self, value):
        if self._choices is not None:
            self.box.setCurrentIndex(self._choices.index(value))
        else:
            self.box.setValue(value)

    def set_visible(self, visible):
        """Show or hide the option."""
        self.label.setVisible(visible)
        self.box.setVisible(visible)


class ClassifierDialog(QDialog):
    """Choose the settings of the unit classifier, measure them, and train the model with them.

    The dialog is not modal. The training data are read, and the models fitted, on another
    thread. Nothing changes in the store before a training ends.

    Parameters
    ----------
    store : Path
        Directory of the training data and model.
    on_trained : function, optional
        Called with the new classifier. Returns a sentence that says what becomes of the
        suggestions of the open dataset.
    has_unsaved_changes : function, optional
        Whether the open dataset has groups that are not in the training data yet.
    enable_threading : bool

    """

    # Emitted by the other thread with what it is doing.
    progressed = pyqtSignal(str)

    def __init__(
        self,
        store,
        on_trained=None,
        has_unsaved_changes=None,
        parent=None,
        enable_threading=True,
    ):
        super().__init__(parent)
        self.setObjectName('retrain-classifier')
        self.setWindowTitle('Retrain classifier')
        self.setModal(False)
        self.store = store
        self._on_trained = on_trained
        self._has_unsaved_changes = has_unsaved_changes
        self._task = LatestTask(enable_threading=enable_threading)
        # What the task is doing: `read`, `test`, `train` or None.
        self._running = None
        # `(settings, scores)` of every row of the table, and the training data they are for.
        self._results = []
        self._fingerprint = None
        self.progressed.connect(self._on_progress)
        self._create_widgets()
        self.set_settings(read_settings(store))

    # Widgets
    # -------------------------------------------------------------------------

    def _create_widgets(self):
        layout = QVBoxLayout(self)
        introduction = QLabel(_INTRODUCTION, self)
        introduction.setWordWrap(True)
        layout.addWidget(introduction)
        self.training_data = QLabel(self)
        self.training_data.setWordWrap(True)
        layout.addWidget(self.training_data)

        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        self.backend = QComboBox(self)
        for name, label in _BACKEND_LABELS.items():
            self.backend.addItem(label, name)
        self.backend.setToolTip(_BACKEND_TOOLTIP)
        self.backend.currentIndexChanged.connect(self._on_change)
        grid.addWidget(QLabel('Model', self), 0, 0)
        grid.addWidget(self.backend, 0, 1)

        self.features = {}
        boxes = QGridLayout()
        for i, name in enumerate(FEATURE_GROUPS):
            label, tooltip = _FEATURE_LABELS[name]
            box = self.features[name] = QCheckBox(label, self)
            box.setToolTip(_wrap_tooltip(tooltip))
            box.toggled.connect(self._on_change)
            boxes.addWidget(box, i // 3, i % 3)
        grid.addWidget(QLabel('Features', self), 1, 0)
        grid.addLayout(boxes, 1, 1)

        self.options = {}
        for i, option in enumerate(TRAINING_OPTIONS.values()):
            row = self.options[option.name] = _OptionRow(option, self)
            grid.addWidget(row.label, i + 2, 0)
            grid.addWidget(row.box, i + 2, 1)

        self.table = QTableWidget(0, len(_TABLE_COLUMNS), self)
        self.table.setHorizontalHeaderLabels(
            [f'{name}\nprecision / recall' if name in CLASSES else name for name in _TABLE_COLUMNS]
        )
        self.table.setToolTip(_TABLE_TOOLTIP)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setMinimumSize(640, 130)
        self.table.cellClicked.connect(lambda row, _: self.set_settings(self._results[row][0]))
        layout.addWidget(self.table, 1)

        self.message = QLabel(self)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)

        self.defaults = QPushButton('Restore defaults', self)
        self.defaults.setToolTip('Show the default settings. Nothing changes until you train')
        self.defaults.clicked.connect(lambda: self.set_settings(default_settings()))
        self.stop_button = QPushButton('Stop', self)
        self.stop_button.setToolTip('Stop the test or the training')
        self.stop_button.clicked.connect(self.stop)
        self.test_button = QPushButton('Test', self)
        self.test_button.setToolTip(
            _wrap_tooltip(
                'Compare these settings with the current ones on datasets held out from '
                'training. This fits several models and can take minutes.'
            )
        )
        self.test_button.clicked.connect(self.test)
        self.train_button = QPushButton('Train', self)
        self.train_button.setToolTip(
            _wrap_tooltip('Train the model with these settings, and use it from now on')
        )
        self.train_button.clicked.connect(self.train)
        close = QPushButton('Close', self)
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        buttons.addWidget(self.defaults)
        buttons.addStretch(1)
        for button in (self.stop_button, self.test_button, self.train_button, close):
            buttons.addWidget(button)
        for button in (
            self.defaults,
            self.stop_button,
            self.test_button,
            self.train_button,
            close,
        ):
            # Enter in a box must not press a button.
            button.setAutoDefault(False)

    def settings(self):
        """Return the settings as entered. The options of the other models are kept."""
        return {
            'backend': self.backend.currentData(),
            'feature_groups': [name for name, box in self.features.items() if box.isChecked()],
            'options': {name: row.value for name, row in self.options.items()},
        }

    def set_settings(self, settings):
        """Show some settings."""
        self.backend.setCurrentIndex(self.backend.findData(settings['backend']))
        for name, box in self.features.items():
            box.setChecked(name in settings['feature_groups'])
        for name, row in self.options.items():
            row.value = settings['options'][name]
        self._on_change()

    def _on_change(self, *args):
        backend = self.backend.currentData()
        for row in self.options.values():
            row.set_visible(row.option.backends is None or backend in row.option.backends)
        self._update_buttons()

    def _update_buttons(self):
        is_ready = self._running is None and any(b.isChecked() for b in self.features.values())
        self.test_button.setEnabled(is_ready)
        self.train_button.setEnabled(is_ready)
        self.stop_button.setEnabled(self._running in ('test', 'train'))

    # Tasks
    # -------------------------------------------------------------------------

    def _start(self, name, function, on_result):
        """Run `function(progress)` on the other thread. `progress` shows a line of text, and
        stops the function if its result is not needed any more."""

        def run(check):
            def progress(text=None):
                check()
                if text is not None:
                    self.progressed.emit(text)

            return function(progress)

        def finished(result):
            self._running = None
            on_result(result)
            self._update_buttons()

        def failed(error):
            self._running = None
            logger.debug('Unit classifier: the %s failed.', name, exc_info=error)
            self.message.setText(f'Not done: {error}')
            self._update_buttons()

        self._running = name
        self._update_buttons()
        self._task.submit(run, finished, failed)

    def _on_progress(self, text):
        # A line sent just before the task was stopped comes too late.
        if self._running is not None:
            self.message.setText(text)

    def stop(self):
        """Stop the test or the training. A model being fitted is dropped when it is ready."""
        if self._running is None:
            return
        self._task.cancel()
        self._running = None
        self.message.setText('Stopped.')
        self._update_buttons()

    def refresh(self):
        """Read the size of the training data again."""
        if self._running is not None:
            return
        self.training_data.setText('Reading the training data…')

        def read(progress):
            entries, _ = read_dataset_entries(self.store)
            return training_set(entries)

        def show(data):
            text = f'Training data: {_describe_training_set(data)}.'
            if not len(data.y):
                text = (
                    'There are no training data yet: add curated datasets with the command '
                    '`phy classifier-train`.'
                )
            elif self._has_unsaved_changes is not None and self._has_unsaved_changes():
                text += ' The changes of this dataset are not saved: save them to train on them.'
            self.training_data.setText(text)

        self._start('read', read, show)

    def test(self):
        """Measure the settings entered, and the current ones, on held-out datasets."""
        entered = update_settings(default_settings(), **self.settings())
        measured = {settings_key(settings) for settings, _ in self._results}
        fingerprint = self._fingerprint

        def measure(progress):
            found = store_fingerprint(self.store)
            # Scores on other training data do not compare.
            known = measured if found == fingerprint else set()
            results = []
            current = read_settings(self.store)
            for title, settings in (('current', current), ('new', entered)):
                key = settings_key(settings)
                if key in known:
                    continue
                known = known | {key}

                def show(line, title=title):
                    # `model: fold 2 of 5`
                    progress(f'Testing the {title} settings, {line.split(": ")[-1]}…')

                results.append((settings, evaluate_settings(self.store, settings, show)))
            return found, results

        def show(output):
            found, results = output
            if found != self._fingerprint:
                self._results = []
            self._fingerprint = found
            self._results += results
            self._show_results()
            self.message.setText(
                'Test done: the model is unchanged.'
                if results
                else 'These settings are already in the table.'
            )

        self.message.setText('Testing…')
        self._start('test', measure, show)

    def _show_results(self):
        current = settings_key(read_settings(self.store))
        self.table.setRowCount(len(self._results))
        for row, (settings, scores) in enumerate(self._results):
            text = describe_settings(settings)
            if settings_key(settings) == current:
                text = f'Current: {text}'
            cells = [text]
            if 'accuracy' in scores:
                for name in CLASSES:
                    group = scores['per_class'][name]
                    cells.append(f'{group["precision"]:.2f} / {group["recall"]:.2f}')
                cells += [f'{scores["accuracy"]:.3f}', f'{scores["macro_f1"]:.3f}']
            else:
                cells += ['not scored'] + [''] * (len(_TABLE_COLUMNS) - 2)
            for column, cell in enumerate(cells):
                item = QTableWidgetItem(cell)
                if column == 0:
                    item.setToolTip(_wrap_tooltip(cell))
                self.table.setItem(row, column, item)
        self.table.resizeRowsToContents()

    def train(self):
        """Train the model with the settings entered."""
        settings = self.settings()

        def fit(progress):
            return train_with_settings(self.store, settings, check=progress)

        def show(output):
            classifier, data = output
            text = f'Trained model {classifier.model_id} on {_describe_training_set(data)}.'
            logger.info('Unit classifier: trained model %s.', classifier.model_id)
            if self._on_trained is not None:
                text += f' {self._on_trained(classifier)}'
            self.message.setText(text)
            # Another row may be the current one.
            self._show_results()

        self.message.setText('Training…')
        self._start('train', fit, show)

    def reject(self):
        """Close the dialog. A test is stopped, but a training goes on."""
        if self._running == 'test':
            self.stop()
        super().reject()


def attach_classifier_dialog(controller, gui):
    """Add the dialog to the menu of the suggestions of the unit classifier. Return a function
    that stops what the dialog is doing, to call when the GUI closes."""
    supervisor = controller.supervisor
    dialog = None

    def on_trained(classifier):
        session = controller.unit_classifier
        if session is None:
            return 'Open the dataset again to see its suggestions.'
        reason = session.use_classifier(classifier)
        if reason is not None:
            return f'This dataset keeps its suggestions: {reason}.'
        return 'The suggestions of this dataset are updated.'

    def retrain_classifier():
        """Tune the unit classifier, measure it and train it again."""
        nonlocal dialog
        try:
            sklearn_version()
        except ImportError:
            message_box(MISSING_SKLEARN, title='Retrain classifier', level='warning')
            return
        if dialog is None:
            dialog = ClassifierDialog(
                store_dir(controller.config_dir),
                on_trained=on_trained,
                has_unsaved_changes=supervisor.is_dirty,
                parent=gui,
                enable_threading=controller._enable_threading,
            )
        dialog.refresh()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        controller.classifier_dialog = dialog

    actions = supervisor.action_creator.edit_actions
    actions.separator(submenu=SUBMENU)
    actions.add(
        retrain_classifier,
        submenu=SUBMENU,
        icon='classifier+refresh',
        tooltip='Tune the classifier that suggests the groups, and train it again',
    )

    def stop():
        if dialog is not None:
            dialog.stop()

    return stop
