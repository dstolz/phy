"""Rules that mark clusters as noise by the value of a Cluster View column, the rule that
takes artifact spikes out of clusters, and their dialog."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
import operator
from dataclasses import dataclass, replace

import numpy as np

from phy.gui.qt import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    _get_icon,
    pyqtSignal,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Rules
# -----------------------------------------------------------------------------

# Direction of a rule: (symbol, comparison of a value with the threshold).
_DIRECTIONS = {'below': ('<', operator.lt), 'above': ('>', operator.gt)}


@dataclass(frozen=True)
class NoiseRule:
    """Mark as noise the clusters whose `column` value is below or above a threshold."""

    name: str
    column: str
    label: str
    direction: str
    threshold: float
    # Whether the threshold is a whole number.
    integer: bool = False
    # Whether the rule is checked in the dialog.
    enabled: bool = True

    def __post_init__(self):
        if self.direction not in _DIRECTIONS:
            raise ValueError(f'The direction must be one of {", ".join(_DIRECTIONS)}.')
        kind = 'integer' if self.integer else 'number'
        error = f'The {self.label.lower()} threshold must be a positive {kind}.'
        try:
            threshold = float(self.threshold)
        except (TypeError, ValueError):
            raise ValueError(error) from None
        if not 0 < threshold < float('inf') or (self.integer and not threshold.is_integer()):
            raise ValueError(error)
        object.__setattr__(self, 'threshold', int(threshold) if self.integer else threshold)

    @property
    def condition(self):
        """The rule as text, for example `Amplitude < 10`."""
        threshold = self.threshold if self.integer else f'{self.threshold:g}'
        return f'{self.label} {_DIRECTIONS[self.direction][0]} {threshold}'

    def matches(self, value):
        """Whether a value is beyond the threshold. A missing or NaN value never is."""
        return value is not None and _DIRECTIONS[self.direction][1](float(value), self.threshold)


DEFAULT_NOISE_RULES = (
    NoiseRule('low_amplitude', 'Amplitude', 'Amplitude', 'below', 10),
    NoiseRule('high_amplitude', 'Amplitude', 'Amplitude', 'above', 50),
    NoiseRule('few_spikes', 'n_spikes', 'Spike count', 'below', 60, integer=True),
)


def default_noise_rule(name, **changes):
    """Return a default rule with some fields changed."""
    return next(replace(rule, **changes) for rule in DEFAULT_NOISE_RULES if rule.name == name)


def noise_rules_to_state(rules):
    """Return the user's choices as a dictionary for the GUI state."""
    return {
        rule.name: {
            'enabled': rule.enabled,
            'direction': rule.direction,
            'threshold': rule.threshold,
        }
        for rule in rules
    }


def noise_rules_from_state(state):
    """Return the rules with the choices saved in a GUI state.

    A rule with invalid saved choices, or without any, has the default ones.

    """
    saved = state.get('noise_rules', None)
    if saved is None:
        # Development versions saved the threshold of the first rule alone.
        saved = {'low_amplitude': {'threshold': state.get('noise_amplitude_threshold', 10)}}
    rules = []
    for rule in DEFAULT_NOISE_RULES:
        try:
            choices = dict(saved.get(rule.name, {}))
            rule = replace(
                rule,
                enabled=bool(choices.get('enabled', rule.enabled)),
                direction=choices.get('direction', rule.direction),
                threshold=choices.get('threshold', rule.threshold),
            )
        except (AttributeError, TypeError, ValueError) as e:
            logger.warning('Ignoring the invalid saved noise rule `%s`: %s', rule.name, e)
        rules.append(rule)
    return tuple(rules)


# -----------------------------------------------------------------------------
# Artifact spikes
# -----------------------------------------------------------------------------

# Clusters with fewer spikes are not trimmed: their mean and SD are not reliable.
MIN_TRIM_SPIKES = 30
# Number of spikes, evenly spaced in the cluster, that give its mean waveform and SD.
_N_REFERENCE_SPIKES = 1000
# Spikes farther than this from the median waveform, in robust SDs, do not contribute to the
# mean and SD. At least half of the spikes always do.
_MAX_REFERENCE_DEVIATION = 10


@dataclass(frozen=True)
class TrimRule:
    """Take out of the clusters the spikes far from the mean waveform of their cluster.

    Unlike a `NoiseRule`, this rule does not mark the cluster as noise.

    """

    # Number of standard deviations. The default is high on purpose: at 10 to 15 SDs, many
    # spikes are real ones that overlap with a spike of another unit.
    n_sds: float = 20
    # Whether to trim the selected clusters only.
    selected_only: bool = False

    def __post_init__(self):
        error = 'The number of standard deviations must be a positive number.'
        try:
            n_sds = float(self.n_sds)
        except (TypeError, ValueError):
            raise ValueError(error) from None
        if not 0 < n_sds < float('inf'):
            raise ValueError(error)
        object.__setattr__(self, 'n_sds', n_sds)


def trim_rule_to_state(rule):
    """Return the user's choices as a dictionary for the GUI state."""
    return {'n_sds': rule.n_sds, 'selected_only': rule.selected_only}


def trim_rule_from_state(state):
    """Return the rule with the choices saved in a GUI state, or the default ones."""
    try:
        saved = dict(state.get('trim_rule', None) or {})
        return TrimRule(
            n_sds=saved.get('n_sds', TrimRule.n_sds),
            selected_only=bool(saved.get('selected_only', TrimRule.selected_only)),
        )
    except (TypeError, ValueError) as e:
        logger.warning('Ignoring the invalid saved trim rule: %s', e)
        return TrimRule()


def _reference_waveform(waveforms):
    """Return the mean and SD of some waveforms at every sample and channel, without the
    artifacts among them.

    Artifacts would increase the SD that should reveal them: among `n` spikes, none can be
    farther than `sqrt(n)` SDs from the mean, so that no spike of a small cluster would ever
    reach a high threshold. The median and the median absolute deviation, which a few artifacts
    do not change, tell which spikes to leave out.

    """
    median = np.median(waveforms, axis=0)
    deviation = np.abs(waveforms - median)
    # The factor gives the SD for a normal distribution.
    robust_sd = 1.4826 * np.median(deviation, axis=0)
    deviation = _max_deviation(deviation, robust_sd)
    kept = waveforms[deviation <= max(_MAX_REFERENCE_DEVIATION, np.median(deviation))]
    return kept.mean(axis=0), kept.std(axis=0, ddof=1)


def _max_deviation(deviation, sd):
    """Return the largest deviation of every spike over samples and channels, in SDs. Points
    that do not vary, for example on a dead channel, are ignored."""
    scaled = np.divide(deviation, sd, out=np.zeros_like(deviation), where=sd > 0)
    return scaled.reshape((len(scaled), -1)).max(axis=1)


def iter_artifact_spikes(spike_ids, load_waveforms, n_sds, batch_size=1000):
    """Find the spikes of a cluster that are far from its mean waveform, batch by batch.

    A spike is an artifact if its waveform is more than `n_sds` standard deviations away from
    the mean waveform, above or below it, at one sample of one channel at least. The mean and
    the SD are those of the cluster at that sample and channel, without its artifacts.

    Parameters
    ----------

    spike_ids : array
        The spikes of the cluster.
    load_waveforms : function
        Maps an array of spike ids to a `(n_spikes, n_samples, n_channels)` array, or None when
        the waveforms are not available.
    n_sds : float
        The number of standard deviations.
    batch_size : int
        The number of waveforms in memory at once.

    Yields
    ------

    n_tested, artifacts : int, array
        The number of spikes in the batch, and the ids of the artifacts among them. `artifacts`
        is None, and nothing follows, when the waveforms are not available.

    """
    spike_ids = np.asarray(spike_ids, dtype=np.int64)
    n = len(spike_ids)
    n_reference = min(n, _N_REFERENCE_SPIKES)
    reference = load_waveforms(spike_ids[np.arange(n_reference) * n // n_reference])
    if reference is None:
        yield 0, None
        return
    mean, sd = _reference_waveform(reference)
    for start in range(0, n, batch_size):
        ids = spike_ids[start : start + batch_size]
        # A small cluster is already loaded.
        waveforms = reference if len(ids) == n == n_reference else load_waveforms(ids)
        if waveforms is None:
            yield 0, None
            return
        yield len(ids), ids[_max_deviation(np.abs(waveforms - mean), sd) > n_sds]


# -----------------------------------------------------------------------------
# Dialog
# -----------------------------------------------------------------------------


class _RuleRow:
    """The widgets of one rule: a check box, a direction, a threshold and an apply button."""

    def __init__(self, rule, dialog):
        self._rule = rule

        self.enabled = QCheckBox(rule.label, dialog)
        self.enabled.setChecked(rule.enabled)
        self.enabled.setToolTip('Include this rule in "Apply checked rules"')

        self.direction = QComboBox(dialog)
        self.direction.addItems(list(_DIRECTIONS))
        self.direction.setCurrentText(rule.direction)
        self.direction.setToolTip('Mark the clusters below or above the value')

        if rule.integer:
            self.threshold = QSpinBox(dialog)
            self.threshold.setRange(1, 10**9)
            self.threshold.setSingleStep(10)
        else:
            self.threshold = QDoubleSpinBox(dialog)
            self.threshold.setDecimals(2)
            self.threshold.setRange(0.01, 1e9)
        self.threshold.setValue(rule.threshold)
        self.threshold.setToolTip('A cluster exactly at this value is not marked')

        self.apply = QToolButton(dialog)
        self.apply.setIcon(_get_icon('f05e'))
        self.apply.setAutoRaise(True)

        self.widgets = (self.enabled, self.direction, self.threshold, self.apply)

    def rule(self):
        """Return the rule as entered."""
        return replace(
            self._rule,
            enabled=self.enabled.isChecked(),
            direction=self.direction.currentText(),
            threshold=self.threshold.value(),
        )


class _TrimRow:
    """The widgets of the trim rule: a threshold, the clusters to trim and an apply button."""

    _SCOPES = ('all clusters', 'selected clusters')

    def __init__(self, rule, dialog):
        self.n_sds = QDoubleSpinBox(dialog)
        self.n_sds.setDecimals(1)
        self.n_sds.setRange(1, 1000)
        self.n_sds.setSuffix(' SD')
        self.n_sds.setValue(rule.n_sds)
        self.n_sds.setToolTip(
            'Distance from the mean waveform of the cluster, in standard deviations, at the '
            'sample and channel where it is the largest.\n'
            'Below about 15 SD, many spikes are real ones that overlap with another unit.'
        )

        self.scope = QComboBox(dialog)
        self.scope.addItems(self._SCOPES)
        self.scope.setCurrentIndex(int(rule.selected_only))
        self.scope.setToolTip('Clusters to trim. Noise clusters are never trimmed.')

        self.apply = QToolButton(dialog)
        self.apply.setIcon(_get_icon('f0c4'))
        self.apply.setAutoRaise(True)

        self.widgets = (self.n_sds, self.scope, self.apply)

    def rule(self):
        """Return the rule as entered."""
        return TrimRule(n_sds=self.n_sds.value(), selected_only=self.scope.currentIndex() == 1)


class NoiseRulesDialog(QDialog):
    """Edit the noise rules, and apply one of them or all the checked ones. Below them, the trim
    rule takes artifact spikes out of clusters, and is always applied alone.

    The dialog is not modal: the tables and views stay usable while it is open.

    """

    # Emitted with every rule when the user changes one of them.
    rules_changed = pyqtSignal(object)
    # Emitted with the rules to apply.
    apply_requested = pyqtSignal(object)
    # Emitted with the trim rule when the user changes it, and to apply it.
    trim_rule_changed = pyqtSignal(object)
    trim_requested = pyqtSignal(object)

    def __init__(self, rules, trim_rule=None, can_trim=True, parent=None):
        super().__init__(parent)
        self.setObjectName('noise-rules')
        self.setWindowTitle('Noise rules')
        self.setModal(False)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Mark clusters as noise by:', self))
        grid = QGridLayout()
        layout.addLayout(grid)
        self.rows = {}
        for i, rule in enumerate(rules):
            row = self.rows[rule.name] = _RuleRow(rule, self)
            for column, widget in enumerate(row.widgets):
                grid.addWidget(widget, i, column)
            row.enabled.toggled.connect(self._on_change)
            row.direction.currentTextChanged.connect(self._on_change)
            row.threshold.valueChanged.connect(self._on_change)
            row.apply.clicked.connect(lambda _, row=row: self.apply_requested.emit((row.rule(),)))

        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.apply_checked = QPushButton('Apply checked rules', self)
        self.apply_checked.setToolTip(
            'Mark as noise every cluster that matches at least one checked rule'
        )
        self.apply_checked.clicked.connect(
            lambda: self.apply_requested.emit(tuple(r for r in self.rules() if r.enabled))
        )
        buttons.addStretch(1)
        buttons.addWidget(self.apply_checked)

        line = QFrame(self)
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        layout.addWidget(line)
        label = QLabel(
            'Move single spikes far from the mean waveform of their cluster to a new noise '
            'cluster. The clusters keep their group:',
            self,
        )
        label.setWordWrap(True)
        layout.addWidget(label)
        self.trim_row = _TrimRow(trim_rule or TrimRule(), self)
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(QLabel('Spikes beyond', self))
        for widget in self.trim_row.widgets:
            row.addWidget(widget)
            widget.setEnabled(can_trim)
            if not can_trim:
                widget.setToolTip('This dataset has no spike waveforms')
        row.addStretch(1)
        self.trim_row.n_sds.valueChanged.connect(self._on_trim_change)
        self.trim_row.scope.currentIndexChanged.connect(self._on_trim_change)
        self.trim_row.apply.clicked.connect(lambda: self.trim_requested.emit(self.trim_row.rule()))

        # The result of the last rules applied.
        self.message = QLabel(self)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)

        close = QPushButton('Close', self)
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        buttons.addStretch(1)
        buttons.addWidget(close)
        for button in (self.apply_checked, close):
            # Enter in a threshold box must not press a button.
            button.setAutoDefault(False)
        self._update_buttons()
        if can_trim:
            self._update_trim_button()

    def rules(self):
        """Return every rule as entered."""
        return tuple(row.rule() for row in self.rows.values())

    def _on_change(self, *args):
        self._update_buttons()
        self.rules_changed.emit(self.rules())

    def _on_trim_change(self, *args):
        self._update_trim_button()
        self.trim_rule_changed.emit(self.trim_row.rule())

    def _update_trim_button(self):
        row = self.trim_row
        self.trim_row.apply.setToolTip(
            f'Move the spikes beyond {row.rule().n_sds:g} SD to a new noise cluster, in '
            f'{row.scope.currentText()}'
        )

    def _update_buttons(self):
        rules = self.rules()
        for rule in rules:
            self.rows[rule.name].apply.setToolTip(
                f'Mark every cluster with {rule.condition} as noise'
            )
        self.apply_checked.setEnabled(any(rule.enabled for rule in rules))
