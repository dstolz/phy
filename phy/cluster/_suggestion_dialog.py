"""Dialog that accepts the predictions of the unit classifier above a confidence."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import numbers
from dataclasses import dataclass, field

import numpy as np
from PyQt5.QtCore import QRectF
from PyQt5.QtWidgets import QToolTip

from phy.gui.qt import (
    QColor,
    QDialog,
    QDoubleSpinBox,
    QEvent,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPainter,
    QPalette,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStyle,
    Qt,
    QTimer,
    QVBoxLayout,
    QWidget,
    _wrap_tooltip,
    pyqtSignal,
)

# -----------------------------------------------------------------------------
# Predictions
# -----------------------------------------------------------------------------

DEFAULT_THRESHOLD = 0.95
# Steps of the threshold between 0 and 1, which are also the bins of the histogram.
N_STEPS = 100


def valid_threshold(value):
    """Whether a value is a confidence threshold, between 0 (excluded) and 1."""
    is_number = isinstance(value, numbers.Real) and not isinstance(value, bool)
    return bool(is_number and 0 < value <= 1)


@dataclass
class UnclassifiedPredictions:
    """The predictions of the units without a group that the Cluster View shows."""

    # cluster_id => (group, confidence)
    predictions: dict = field(default_factory=dict)
    # Number of units whose prediction is not computed yet, and of those that have none.
    n_waiting: int = 0
    n_without: int = 0
    # Number of units without a group that the Cluster View filter hides.
    n_hidden: int = 0

    def above(self, threshold):
        """Return the predicted group of every unit whose confidence is at least a threshold."""
        return {
            cluster_id: group
            for cluster_id, (group, confidence) in self.predictions.items()
            if confidence >= threshold
        }


def _units(n):
    return f'{n} unit{"" if n == 1 else "s"}'


# -----------------------------------------------------------------------------
# Histogram
# -----------------------------------------------------------------------------

# Colors of the groups on a light and on a dark background, which stay distinct with a color
# vision deficiency. As in the Cluster View, good is green.
_GROUP_COLORS = {
    'good': ('#00b894', '#00a888'),
    'mua': ('#257de0', '#338ced'),
    'noise': ('#f47230', '#e76624'),
}


def _group_color(group, palette):
    is_dark = palette.color(QPalette.Window).lightness() < 128
    return QColor(_GROUP_COLORS[group][is_dark])


class ConfidenceHistogram(QWidget):
    """Number of units by confidence, stacked by predicted group. The units below the threshold
    are pale."""

    _PALE = 70

    def __init__(self, titles, parent=None):
        super().__init__(parent)
        # Group => name shown.
        self.titles = titles
        # Pixels on both sides of the axis, so that it is aligned with the slider above.
        self.margin = 6
        self.threshold = DEFAULT_THRESHOLD
        # Number of units, by group and bin.
        self.counts = np.zeros((len(titles), N_STEPS), dtype=np.int64)
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_confidences(self, confidences):
        """Show the confidences of every group."""
        for row, group in enumerate(self.titles):
            # A confidence on the edge of two bins belongs to the upper one, which a threshold
            # of the same value takes.
            bins = np.floor(np.asarray(confidences[group], dtype=float) * N_STEPS + 1e-9)
            bins = np.clip(bins, 0, N_STEPS - 1).astype(np.int64)
            self.counts[row] = np.bincount(bins, minlength=N_STEPS)
        self.update()

    def set_threshold(self, threshold):
        """Move the line of the threshold."""
        self.threshold = threshold
        self.update()

    def _x(self, confidence):
        return self.margin + confidence * (self.width() - 2 * self.margin)

    def text_at(self, x):
        """Return the units in the bin at a horizontal position, or None out of the axis."""
        position = (x - self.margin) / max(1, self.width() - 2 * self.margin)
        if not 0 <= position < 1:
            return None
        i = int(position * N_STEPS)
        counts = ', '.join(
            f'{n} {title}' for n, title in zip(self.counts[:, i], self.titles.values())
        )
        return f'Confidence {i / N_STEPS:.2f} to {(i + 1) / N_STEPS:.2f}: {counts}'

    def event(self, e):
        if e.type() == QEvent.ToolTip:
            text = self.text_at(e.pos().x())
            if text:
                QToolTip.showText(e.globalPos(), text, self)
            else:
                QToolTip.hideText()
            return True
        return super().event(e)

    def paintEvent(self, e):
        palette = self.palette()
        ink = palette.color(QPalette.WindowText)
        axis = QColor(ink)
        axis.setAlpha(110)
        painter = QPainter(self)
        text_height = painter.fontMetrics().height()
        top, bottom = 4, self.height() - text_height - 4
        highest = max(1, self.counts.sum(axis=0).max())
        scale = (bottom - top) / highest
        # Bars, with a gap between them where they are wide enough for it.
        step = (self.width() - 2 * self.margin) / N_STEPS
        width = max(1.0, step - 1)
        first = int(round(self.threshold * N_STEPS))
        for i in np.flatnonzero(self.counts.sum(axis=0)):
            y = bottom
            for row, group in enumerate(self.titles):
                height = self.counts[row, i] * scale
                color = _group_color(group, palette)
                if i < first:
                    color.setAlpha(self._PALE)
                y -= height
                painter.fillRect(QRectF(self._x(i / N_STEPS), y, width, height), color)
        # Axis.
        painter.setPen(axis)
        painter.drawLine(int(self._x(0)), bottom, int(self._x(1)), bottom)
        for value in (0, 0.25, 0.5, 0.75, 1):
            text = f'{value:g}'
            text_width = painter.fontMetrics().width(text)
            x = min(max(0, self._x(value) - text_width / 2), self.width() - text_width)
            painter.setPen(ink)
            painter.drawText(int(x), self.height() - painter.fontMetrics().descent() - 1, text)
        # Threshold.
        painter.fillRect(QRectF(self._x(self.threshold) - 1, 0, 2, bottom), ink)
        painter.end()


# -----------------------------------------------------------------------------
# Dialog
# -----------------------------------------------------------------------------


class AcceptPredictionsDialog(QDialog):
    """Choose a confidence, with the number of units that would get each group, then give these
    units their predicted group.

    The dialog is not modal: the tables and views stay usable while it is open, to look at the
    units that a threshold takes. `request_update()` tells it that the units have changed.

    Parameters
    ----------
    load : function
        Returns the current `UnclassifiedPredictions`.
    titles : dict
        Maps every group that can be predicted to the name shown.
    threshold : float
    parent : QWidget

    """

    # Emitted with the threshold when the user applies it.
    apply_requested = pyqtSignal(float)

    # Milliseconds that gather the changes of many units in one update.
    _UPDATE_DELAY = 50

    def __init__(self, load, titles, threshold=DEFAULT_THRESHOLD, parent=None):
        super().__init__(parent)
        self.setObjectName('accept-predictions')
        self.setWindowTitle('Accept predictions')
        self.setModal(False)
        self._load = load
        self.titles = titles
        self.data = UnclassifiedPredictions()
        self._confidences = {group: np.zeros(0) for group in titles}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self._UPDATE_DELAY)
        self._timer.timeout.connect(self.refresh)

        layout = QVBoxLayout(self)
        intro = QLabel(
            'Give the unclassified units shown in the Cluster View their predicted group, if the '
            'confidence of the prediction is at least:',
            self,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        tooltip = _wrap_tooltip(
            'Smallest confidence (`pred_conf` column) of the predictions to accept. A higher '
            'threshold classifies fewer units, with fewer errors.'
        )
        self.slider = QSlider(Qt.Horizontal, self)
        self.slider.setRange(1, N_STEPS)
        self.slider.setPageStep(5)
        self.slider.setMinimumWidth(400)
        self.slider.setToolTip(tooltip)
        self.spin = QDoubleSpinBox(self)
        self.spin.setDecimals(2)
        self.spin.setRange(1 / N_STEPS, 1)
        self.spin.setSingleStep(1 / N_STEPS)
        self.spin.setToolTip(tooltip)
        self.histogram = ConfidenceHistogram(titles, self)
        handle = self.slider.style().pixelMetric(QStyle.PM_SliderLength, None, self.slider)
        self.histogram.margin = handle / 2
        grid = QGridLayout()
        grid.addWidget(self.slider, 0, 0)
        grid.addWidget(self.spin, 0, 1)
        grid.addWidget(self.histogram, 1, 0)
        grid.setColumnStretch(0, 1)
        grid.setRowStretch(1, 1)
        layout.addLayout(grid, 1)

        self._create_counts(layout)

        # What the counts leave out, and why the threshold could not be applied.
        self.note = QLabel(self)
        self.message = QLabel(self)
        for label in (self.note, self.message):
            label.setWordWrap(True)
            layout.addWidget(label)

        self.cancel_button = QPushButton('Cancel', self)
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button = QPushButton('Apply', self)
        self.apply_button.clicked.connect(lambda: self.apply_requested.emit(self.threshold))
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        for button in (self.apply_button, self.cancel_button):
            # Enter in the threshold box must not press a button.
            button.setAutoDefault(False)
            buttons.addWidget(button)
        layout.addLayout(buttons)

        self.slider.valueChanged.connect(self._on_slider)
        self.spin.valueChanged.connect(self._on_spin)
        self.set_threshold(threshold)

    def _create_counts(self, layout):
        """Create the table of the units of every group on both sides of the threshold."""
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        layout.addLayout(grid)
        for column, text in ((1, 'Will be classified'), (2, 'Left unclassified')):
            grid.addWidget(QLabel(text, self), 0, column, Qt.AlignRight)
        # Group, or None for the total => the labels of the two numbers.
        self.count_labels = {}
        rows = [*self.titles.items(), (None, 'Total')]
        for i, (group, title) in enumerate(rows, start=1):
            name = QHBoxLayout()
            if group is None:
                line = QFrame(self)
                line.setFrameShape(QFrame.HLine)
                line.setFrameShadow(QFrame.Sunken)
                grid.addWidget(line, i, 0, 1, 3)
                i += 1
            else:
                swatch = QFrame(self)
                swatch.setFixedSize(12, 12)
                swatch.setStyleSheet(
                    f'background: {_group_color(group, self.palette()).name()}; border: none;'
                )
                name.addWidget(swatch)
                name.addSpacing(6)
            name.addWidget(QLabel(title, self))
            name.addStretch(1)
            grid.addLayout(name, i, 0)
            labels = self.count_labels[group] = (QLabel(self), QLabel(self))
            font = labels[0].font()
            font.setBold(True)
            labels[0].setFont(font)
            for column, label in enumerate(labels, start=1):
                grid.addWidget(label, i, column, Qt.AlignRight)
        grid.setColumnStretch(0, 1)

    # Threshold
    # -------------------------------------------------------------------------

    @property
    def threshold(self):
        """The threshold shown."""
        return self.slider.value() / N_STEPS

    def set_threshold(self, threshold):
        """Show a threshold, to the nearest hundredth."""
        self.slider.setValue(int(round(threshold * N_STEPS)))
        self._on_slider()

    def _on_slider(self, *args):
        blocked = self.spin.blockSignals(True)
        self.spin.setValue(self.threshold)
        self.spin.blockSignals(blocked)
        self._update_counts()

    def _on_spin(self, value):
        # The box keeps its text: the user may still be typing the number.
        blocked = self.slider.blockSignals(True)
        self.slider.setValue(int(round(value * N_STEPS)))
        self.slider.blockSignals(blocked)
        self._update_counts()

    # Units
    # -------------------------------------------------------------------------

    def request_update(self):
        """Show the current predictions soon, if the dialog is open."""
        if self.isVisible() and not self._timer.isActive():
            self._timer.start()

    def refresh(self):
        """Show the current predictions of the units."""
        self.data = data = self._load()
        self._confidences = {
            group: np.array([c for g, c in data.predictions.values() if g == group], dtype=float)
            for group in self.titles
        }
        self.histogram.set_confidences(self._confidences)
        notes = []
        if not (data.predictions or data.n_waiting or data.n_without):
            notes.append('Every unit that the Cluster View shows already has a group.')
        if data.n_waiting:
            notes.append(f'{_units(data.n_waiting)} still waiting for a prediction.')
        if data.n_without:
            notes.append(f'{_units(data.n_without)} without a prediction.')
        if data.n_hidden:
            notes.append(
                f'{_units(data.n_hidden)} left out: unclassified, but hidden by the Cluster View '
                'filter.'
            )
        self.note.setText('\n'.join(notes))
        self.note.setVisible(bool(notes))
        self._update_counts()

    def _update_counts(self):
        """Count the units on both sides of the threshold."""
        threshold = self.threshold
        self.histogram.set_threshold(threshold)
        totals = [0, 0]
        for group, confidences in self._confidences.items():
            n_above = int(np.count_nonzero(confidences >= threshold))
            counts = (n_above, len(confidences) - n_above)
            for i, label in enumerate(self.count_labels[group]):
                label.setText(str(counts[i]))
                totals[i] += counts[i]
        for label, total in zip(self.count_labels[None], totals):
            label.setText(str(total))
        self.set_message('')
        self.apply_button.setEnabled(totals[0] > 0)
        self.apply_button.setToolTip(
            _wrap_tooltip(
                f'Classify {_units(totals[0])}. They are marked in the `bulk_accepted` column '
                'until you check them, and one undo restores them all.'
            )
            if totals[0]
            else 'No unit is above this threshold'
        )

    def set_message(self, text):
        """Tell why the threshold was not applied."""
        self.message.setText(text)
        self.message.setVisible(bool(text))
