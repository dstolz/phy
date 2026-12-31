"""Dialog that accepts the predictions of the unit classifier above a confidence."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import numbers
from dataclasses import dataclass, field

import numpy as np
from PyQt5.QtCore import QPointF, QRectF
from PyQt5.QtWidgets import QToolTip

from phy.gui.qt import (
    QCheckBox,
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
    QPen,
    QPolygonF,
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


def _tick_step(span, steps, n_max):
    """Return the smallest step that divides a span in at most a number of intervals."""
    return next((step for step in steps if span <= n_max * step), steps[-1])


class ConfidenceHistogram(QWidget):
    """Number of units by confidence, stacked by predicted group, or the cumulative distribution
    of the confidences of every group. The units below the threshold are pale."""

    _PALE = 100
    # Smallest number of bins shown.
    _MIN_BINS = 10
    # Space above the plot, and between the texts and the plot.
    _TOP = 8
    _GAP = 5

    def __init__(self, titles, parent=None):
        super().__init__(parent)
        # Group => name shown.
        self.titles = titles
        metrics = self.fontMetrics()
        # Width of the numbers and the label of the vertical axis.
        self.gutter = metrics.height() + metrics.width('0000') + 2 * self._GAP
        # Pixels on both sides of the horizontal axis, which is aligned with the slider above.
        self.left = self.gutter
        self.right = 6
        self.threshold = DEFAULT_THRESHOLD
        self.cumulative = False
        # First and last steps of the horizontal axis.
        self.first, self.last = 0, N_STEPS
        # Number of units, by group and bin.
        self.counts = np.zeros((len(titles), N_STEPS), dtype=np.int64)
        self.setMinimumHeight(170)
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

    def set_cumulative(self, cumulative):
        """Show the cumulative distributions, or the histogram."""
        self.cumulative = bool(cumulative)
        self.update()

    def fit_axis(self, step):
        """Zoom the horizontal axis on the units and a step of the threshold.

        Return the first and last steps of the axis, which is complete without units.

        """
        bins = np.flatnonzero(self.counts.sum(axis=0))
        first, last = 0, N_STEPS
        if len(bins):
            # One empty bin on both sides shows that there is nothing further.
            first = max(0, min(step, int(bins[0])) - 1)
            last = min(N_STEPS, max(step, int(bins[-1]) + 1) + 1)
            first = max(0, min(first, last - self._MIN_BINS))
            last = max(last, first + self._MIN_BINS)
        self.first, self.last = first, last
        self.update()
        return first, last

    @property
    def _plot_width(self):
        return max(1, self.width() - self.left - self.right)

    def _x(self, step):
        """Return the horizontal position of a step of the threshold."""
        return self.left + (step - self.first) / (self.last - self.first) * self._plot_width

    def text_at(self, x):
        """Return the units in the bin at a horizontal position, or those below this position
        with the cumulative distributions, or None out of the axis."""
        position = (x - self.left) / self._plot_width
        if not 0 <= position < 1:
            return None
        position = self.first + position * (self.last - self.first)
        if self.cumulative:
            i = int(round(position))
            below, totals = self.counts[:, :i].sum(axis=1), self.counts.sum(axis=1)
            counts = ', '.join(
                f'{n} of {total} {title} ({n / total:.0%})'
                for n, total, title in zip(below, totals, self.titles.values())
                if total
            )
            return f'Confidence below {i / N_STEPS:.2f}: {counts or "no unit"}'
        i = int(position)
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
        ink = self.palette().color(QPalette.WindowText)
        painter = QPainter(self)
        top = self._TOP
        # The numbers and the label of the horizontal axis are below the plot.
        bottom = self.height() - 2 * painter.fontMetrics().height() - 2 * self._GAP
        highest = 100 if self.cumulative else max(1, int(self.counts.sum(axis=0).max()))
        self._paint_axes(painter, ink, top, bottom, highest)
        if self.cumulative:
            self._paint_curves(painter, top, bottom)
        else:
            self._paint_bars(painter, bottom, (bottom - top) / highest)
        # Threshold.
        x = self._x(self.threshold * N_STEPS)
        painter.fillRect(QRectF(x - 1, 0, 2, bottom), ink)
        painter.end()

    def _paint_axes(self, painter, ink, top, bottom, highest):
        """Draw both axes with their numbers and labels, and the horizontal grid lines."""
        metrics = painter.fontMetrics()
        height = metrics.height()
        axis, grid = QColor(ink), QColor(ink)
        axis.setAlpha(110)
        grid.setAlpha(30)
        left, right = int(self._x(self.first)), int(self._x(self.last))

        # Vertical axis.
        steps = [base * 10**power for power in range(7) for base in (1, 2, 5)]
        step = 25 if self.cumulative else _tick_step(highest, steps, 4)
        for value in range(0, highest + 1, step):
            y = int(round(bottom - value / highest * (bottom - top)))
            if value:
                painter.setPen(grid)
                painter.drawLine(left, y, right, y)
            painter.setPen(ink)
            rect = QRectF(0, y - height / 2, self.left - self._GAP, height)
            painter.drawText(rect, Qt.AlignRight | Qt.AlignVCenter, str(value))
        painter.save()
        painter.translate(0, bottom)
        painter.rotate(-90)
        rect = QRectF(0, 0, bottom, height)
        painter.drawText(rect, Qt.AlignCenter, '% of group' if self.cumulative else 'Units')
        painter.restore()

        # Horizontal axis.
        painter.setPen(axis)
        painter.drawLine(left, bottom, right, bottom)
        step = _tick_step(self.last - self.first, (2, 5, 10, 25), 6)
        for value in range(-(-self.first // step) * step, self.last + 1, step):
            text = f'{value / N_STEPS:.2f}'
            text_width = metrics.width(text)
            x = self._x(value)
            painter.setPen(axis)
            painter.drawLine(int(x), bottom, int(x), bottom + 3)
            painter.setPen(ink)
            x = min(max(0, x - text_width / 2), self.width() - text_width)
            painter.drawText(QRectF(x, bottom + self._GAP, text_width + 1, height), 0, text)
        rect = QRectF(left, self.height() - height, right - left, height)
        painter.drawText(rect, Qt.AlignCenter, 'Confidence of the prediction')

    def _paint_bars(self, painter, bottom, scale):
        """Draw the histogram, with a gap between the bars where they are wide enough for it."""
        step = self._plot_width / (self.last - self.first)
        margin = 1 if step >= 8 else 0
        width = max(1.0, step - max(1, 2 * margin))
        threshold = int(round(self.threshold * N_STEPS))
        colors = [_group_color(group, self.palette()) for group in self.titles]
        bins = np.flatnonzero(self.counts.sum(axis=0))
        for i in bins[(bins >= self.first) & (bins < self.last)]:
            y = bottom
            for count, color in zip(self.counts[:, i], colors):
                height = count * scale
                color.setAlpha(self._PALE if i < threshold else 255)
                y -= height
                painter.fillRect(QRectF(self._x(i) + margin, y, width, height), color)

    def _paint_curves(self, painter, top, bottom):
        """Draw the part of the units of every group whose confidence is below each step."""
        steps = range(self.first, self.last + 1)
        x_threshold = self._x(self.threshold * N_STEPS)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        for counts, group in zip(self.counts, self.titles):
            total = counts.sum()
            if not total:
                continue
            below = np.concatenate(([0], np.cumsum(counts))) / total
            curve = QPolygonF(
                [QPointF(self._x(i), bottom - below[i] * (bottom - top)) for i in steps]
            )
            color = _group_color(group, self.palette())
            for alpha, x0, x1 in (
                (self._PALE, 0, x_threshold),
                (255, x_threshold, self.width()),
            ):
                color.setAlpha(alpha)
                painter.setPen(QPen(color, 2))
                painter.setClipRect(QRectF(x0, 0, x1 - x0, self.height()))
                painter.drawPolyline(curve)
        painter.restore()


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
    cumulative : bool
        Whether to show the cumulative distributions of the confidences, not their histogram.
    parent : QWidget

    """

    # Emitted with the threshold when the user applies it.
    apply_requested = pyqtSignal(float)

    # Milliseconds that gather the changes of many units in one update.
    _UPDATE_DELAY = 50

    def __init__(self, load, titles, threshold=DEFAULT_THRESHOLD, cumulative=False, parent=None):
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
        self.slider.setPageStep(5)
        self.slider.setMinimumWidth(400)
        self.slider.setToolTip(tooltip)
        self.spin = QDoubleSpinBox(self)
        self.spin.setDecimals(2)
        self.spin.setRange(1 / N_STEPS, 1)
        self.spin.setSingleStep(1 / N_STEPS)
        self.spin.setToolTip(tooltip)
        self.histogram = ConfidenceHistogram(titles, self)
        self.cumulative_box = QCheckBox('Cumulative distributions', self)
        self.cumulative_box.setToolTip(
            _wrap_tooltip(
                'Show, for each predicted group, the percentage of its units whose confidence is '
                'below each value, instead of the number of units at each confidence. At the '
                'threshold, it is the percentage left unclassified.'
            )
        )
        self.cumulative_box.toggled.connect(self.histogram.set_cumulative)
        self.cumulative_box.setChecked(cumulative)
        # The slider starts after the vertical axis, and its handle is above the threshold line.
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setColumnMinimumWidth(0, self.histogram.gutter)
        grid.addWidget(self.slider, 0, 1)
        grid.addWidget(self.spin, 0, 2)
        grid.addWidget(self.histogram, 1, 0, 1, 2)
        handle = self.slider.style().pixelMetric(QStyle.PM_SliderLength, None, self.slider)
        self.histogram.left = self.histogram.gutter + grid.horizontalSpacing() + handle / 2
        self.histogram.right = handle / 2
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(1, 1)
        layout.addLayout(grid, 1)
        layout.addSpacing(4)
        layout.addWidget(self.cumulative_box)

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
        self.slider.sliderReleased.connect(self._fit_axis)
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
        # The axis may start at 0, which is not a threshold.
        return max(1, self.slider.value()) / N_STEPS

    @property
    def cumulative(self):
        """Whether the cumulative distributions are shown."""
        return self.cumulative_box.isChecked()

    def set_threshold(self, threshold):
        """Show a threshold, to the nearest hundredth."""
        self._fit_axis(int(round(threshold * N_STEPS)))
        self._on_slider()

    def _fit_axis(self, step=None):
        """Zoom the slider and the horizontal axis on the units and the threshold, which moves to
        a step if there is one."""
        if step is None:
            if self.slider.isSliderDown():
                # The handle must stay under the mouse. This is called again on release.
                return
            step = self.slider.value()
        first, last = self.histogram.fit_axis(step)
        blocked = self.slider.blockSignals(True)
        self.slider.setRange(first, last)
        self.slider.setValue(step)
        self.slider.blockSignals(blocked)

    def _on_slider(self, *args):
        blocked = self.spin.blockSignals(True)
        self.spin.setValue(self.threshold)
        self.spin.blockSignals(blocked)
        self._update_counts()

    def _on_spin(self, value):
        # The box keeps its text: the user may still be typing the number.
        self._fit_axis(int(round(value * N_STEPS)))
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
        self._fit_axis()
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
