"""Rules that mark clusters as noise by the value of a Cluster View column, and their dialog."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
import operator
from dataclasses import dataclass, replace

from phy.gui.qt import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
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


class NoiseRulesDialog(QDialog):
    """Edit the noise rules, and apply one of them or all the checked ones.

    The dialog is not modal: the tables and views stay usable while it is open.

    """

    # Emitted with every rule when the user changes one of them.
    rules_changed = pyqtSignal(object)
    # Emitted with the rules to apply.
    apply_requested = pyqtSignal(object)

    def __init__(self, rules, parent=None):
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

        # The result of the last rules applied.
        self.message = QLabel(self)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)

        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.apply_checked = QPushButton('Apply checked rules', self)
        self.apply_checked.setToolTip(
            'Mark as noise every cluster that matches at least one checked rule'
        )
        self.apply_checked.clicked.connect(
            lambda: self.apply_requested.emit(tuple(r for r in self.rules() if r.enabled))
        )
        close = QPushButton('Close', self)
        close.clicked.connect(self.close)
        buttons.addStretch(1)
        for button in (self.apply_checked, close):
            # Enter in a threshold box must not press a button.
            button.setAutoDefault(False)
            buttons.addWidget(button)
        self._update_buttons()

    def rules(self):
        """Return every rule as entered."""
        return tuple(row.rule() for row in self.rows.values())

    def _on_change(self, *args):
        self._update_buttons()
        self.rules_changed.emit(self.rules())

    def _update_buttons(self):
        rules = self.rules()
        for rule in rules:
            self.rows[rule.name].apply.setToolTip(
                f'Mark every cluster with {rule.condition} as noise'
            )
        self.apply_checked.setEnabled(any(rule.enabled for rule in rules))
