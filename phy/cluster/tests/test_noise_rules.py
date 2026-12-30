"""Test the rules that mark clusters as noise by amplitude or spike count, and their dialog."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import fixture, mark, raises

from phy.gui import GUI
from phy.gui.qt import Qt

from .._noise_rules import (
    DEFAULT_NOISE_RULES,
    default_noise_rule,
    noise_rules_from_state,
    noise_rules_to_state,
)
from ..supervisor import Supervisor

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

_GROUPS = {0: 'noise', 1: 'good', 10: 'mua'}
_N_SPIKES = {0: 5, 1: 59, 2: 60, 10: 12, 11: 200, 20: 61, 30: 1}
# 0 is already noise. 11 and 20 have no usable value.
_AMPLITUDES = {0: 90.0, 1: 50.1, 2: 50.0, 10: 80.0, 11: None, 20: float('nan'), 30: 3.0}


@fixture
def make_supervisor(qtbot, tempdir):
    guis = []

    def make(amplitudes=_AMPLITUDES, **kwargs):
        gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
        guis.append(gui)
        gui.set_default_actions()
        s = Supervisor(
            np.repeat(list(_N_SPIKES), list(_N_SPIKES.values())),
            cluster_groups=dict(_GROUPS),
            cluster_metrics={'Amplitude': amplitudes.get} if amplitudes else None,
            similarity=lambda cluster_id: [],
            **kwargs,
        )
        s.attach(gui)
        with qtbot.waitExposed(gui):
            gui.show()
        s.block()
        return s

    yield make
    for gui in guis:
        gui.close()
    qtbot.wait(5)


def _groups(supervisor):
    return {c: supervisor.cluster_meta.get('group', c) for c in supervisor.clustering.cluster_ids}


def _noise(supervisor):
    """The clusters that were not noise initially and now are."""
    return {c for c, group in _groups(supervisor).items() if group == 'noise'} - {0}


def _open(supervisor):
    supervisor.actions.get('noise_rules').trigger()
    dialog = supervisor._noise_rules_dialog
    assert dialog.isVisible()
    return dialog


# ------------------------------------------------------------------------------
# Rules
# ------------------------------------------------------------------------------


def test_noise_rule():
    low, high, few = DEFAULT_NOISE_RULES
    assert [r.condition for r in (low, high, few)] == [
        'Amplitude < 10',
        'Amplitude > 50',
        'Spike count < 60',
    ]
    # The comparison is strict, and missing values never match.
    assert few.matches(59) and not few.matches(60) and not few.matches(61)
    assert high.matches(50.1) and not high.matches(50)
    for rule in DEFAULT_NOISE_RULES:
        assert not rule.matches(None)
        assert not rule.matches(float('nan'))

    for threshold in (0, -1, 'x', None, float('nan'), float('inf')):
        with raises(ValueError, match='positive number'):
            default_noise_rule('high_amplitude', threshold=threshold)
    for threshold in (0, 2.5):
        with raises(ValueError, match='positive integer'):
            default_noise_rule('few_spikes', threshold=threshold)
    with raises(ValueError, match='direction'):
        default_noise_rule('few_spikes', direction='beside')


def test_noise_rules_state():
    rules = (
        default_noise_rule('low_amplitude', threshold=7.5, enabled=False),
        default_noise_rule('high_amplitude', direction='below'),
        default_noise_rule('few_spikes', threshold=100),
    )
    assert noise_rules_from_state({'noise_rules': noise_rules_to_state(rules)}) == rules
    assert noise_rules_from_state({}) == DEFAULT_NOISE_RULES
    # An invalid saved rule has its default values; the others are kept.
    state = {'low_amplitude': {'threshold': -1}, 'few_spikes': {'threshold': 5}}
    low, high, few = noise_rules_from_state({'noise_rules': state})
    assert (low, high, few.threshold) == (*DEFAULT_NOISE_RULES[:2], 5)
    assert noise_rules_from_state({'noise_rules': 'x'}) == DEFAULT_NOISE_RULES
    # The threshold saved by an earlier development version.
    assert noise_rules_from_state({'noise_amplitude_threshold': 8.0})[0].threshold == 8


# ------------------------------------------------------------------------------
# Dialog
# ------------------------------------------------------------------------------


@mark.parametrize(
    'name,expected',
    [('low_amplitude', {30}), ('high_amplitude', {1, 10}), ('few_spikes', {1, 10, 30})],
)
def test_dialog_apply_one_rule(make_supervisor, qtbot, name, expected):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)
    # The button of a rule applies it even if it is not checked.
    dialog.rows[name].enabled.setChecked(False)

    qtbot.mouseClick(dialog.rows[name].apply, Qt.LeftButton)
    supervisor.block()
    assert _noise(supervisor) == expected
    assert f'Moved {len(expected)} clusters' in dialog.message.text()
    assert supervisor.gui.status_message == dialog.message.text()

    # One undo step restores every cluster.
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before


def test_dialog_direction_and_threshold(make_supervisor, qtbot):
    supervisor = make_supervisor()
    dialog = _open(supervisor)
    row = dialog.rows['few_spikes']
    row.direction.setCurrentText('above')
    row.threshold.setValue(60)
    assert 'Spike count > 60' in row.apply.toolTip()
    qtbot.mouseClick(row.apply, Qt.LeftButton)
    supervisor.block()
    assert _noise(supervisor) == {11, 20}


def test_dialog_apply_checked_rules(make_supervisor, qtbot):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)
    dialog.rows['few_spikes'].enabled.setChecked(False)
    qtbot.mouseClick(dialog.apply_checked, Qt.LeftButton)
    supervisor.block()
    assert _noise(supervisor) == {1, 10, 30}
    assert 'Amplitude < 10 or Amplitude > 50' in dialog.message.text()
    assert '1 were good, 1 mua' in dialog.message.text()

    # Several rules are still one undo step.
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before

    for row in dialog.rows.values():
        row.enabled.setChecked(False)
    assert not dialog.apply_checked.isEnabled()


def test_dialog_enter_applies_nothing(make_supervisor, qtbot):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)
    qtbot.keyClick(dialog.rows['few_spikes'].threshold, Qt.Key_Return)
    supervisor.block()
    assert dialog.isVisible()
    assert _groups(supervisor) == before


def test_dialog_without_amplitude_column(make_supervisor, qtbot):
    supervisor = make_supervisor(amplitudes=None)
    dialog = _open(supervisor)
    qtbot.mouseClick(dialog.rows['low_amplitude'].apply, Qt.LeftButton)
    supervisor.block()
    assert dialog.message.text() == 'This dataset has no `Amplitude` column.'
    assert not supervisor.is_dirty()

    # The other checked rules still apply.
    qtbot.mouseClick(dialog.apply_checked, Qt.LeftButton)
    supervisor.block()
    assert _noise(supervisor) == {1, 10, 30}
    assert 'no `Amplitude` column' in dialog.message.text()


def test_dialog_in_merge_mode_and_preview(make_supervisor, qtbot):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)
    supervisor.select([1, 2])
    supervisor.block()

    supervisor.actions.get('preview_merge').trigger()
    assert supervisor.merge_preview.is_active
    qtbot.mouseClick(dialog.apply_checked, Qt.LeftButton)
    assert 'merge preview' in dialog.message.text()
    assert supervisor.merge_preview.is_active
    supervisor.merge_preview.exit()

    supervisor.toggle_merge_mode()
    supervisor.block()
    assert supervisor.selection.state.is_merge_mode
    qtbot.mouseClick(dialog.apply_checked, Qt.LeftButton)
    assert 'Merge mode' in dialog.message.text()
    assert _groups(supervisor) == before


def test_dialog_choices_are_remembered(make_supervisor):
    supervisor = make_supervisor()
    dialog = _open(supervisor)
    dialog.rows['low_amplitude'].enabled.setChecked(False)
    dialog.rows['high_amplitude'].threshold.setValue(70.5)
    dialog.rows['few_spikes'].direction.setCurrentText('above')
    rules = dialog.rules()

    # Closing and reopening the dialog, then the GUI. Nothing was applied.
    dialog.close()
    assert _open(supervisor) is dialog
    assert dialog.rules() == rules
    supervisor.gui.close()

    supervisor = make_supervisor()
    assert supervisor.noise_rules == rules
    assert _open(supervisor).rules() == rules


# ------------------------------------------------------------------------------
# Clusters predicted good
# ------------------------------------------------------------------------------

# The checked rules match 1, 10 and 30. 30 has no prediction.
_PREDICTIONS = {1: ('mua', 0.9), 2: ('good', 0.9), 10: ('good', 0.4)}


def test_dialog_skip_predicted_good(make_supervisor, qtbot):
    supervisor = make_supervisor(label_suggestions=_PREDICTIONS.get)
    before = _groups(supervisor)
    dialog = _open(supervisor)
    box = dialog.skip_predicted_good
    assert box.isEnabled() and not box.isChecked()
    assert 'predicted good' not in dialog.apply_checked.toolTip()
    box.setChecked(True)
    assert 'except those predicted good' in dialog.apply_checked.toolTip()
    assert 'except those predicted good' in dialog.rows['few_spikes'].apply.toolTip()

    # The prediction counts, not the group: 1 is good but predicted mua.
    qtbot.mouseClick(dialog.apply_checked, Qt.LeftButton)
    supervisor.block()
    assert _noise(supervisor) == {1, 30}
    assert 'Moved 2 clusters' in dialog.message.text()
    assert '1 were good, 0 mua' in dialog.message.text()
    assert 'Left out 1 predicted good.' in dialog.message.text()
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before

    # The button of one rule leaves them out too.
    qtbot.mouseClick(dialog.rows['high_amplitude'].apply, Qt.LeftButton)
    supervisor.block()
    assert _noise(supervisor) == {1}

    # Without the option, the predictions do not matter.
    box.setChecked(False)
    qtbot.mouseClick(dialog.apply_checked, Qt.LeftButton)
    supervisor.block()
    assert _noise(supervisor) == {1, 10, 30}


def test_dialog_skip_predicted_good_waits_for_predictions(make_supervisor, qtbot):
    done = {1, 10}
    supervisor = make_supervisor(
        label_suggestions=_PREDICTIONS.get, has_label_suggestion_result=done.__contains__
    )
    before = _groups(supervisor)
    dialog = _open(supervisor)
    dialog.skip_predicted_good.setChecked(True)
    qtbot.mouseClick(dialog.apply_checked, Qt.LeftButton)
    supervisor.block()
    assert _groups(supervisor) == before
    assert not supervisor.is_dirty()
    assert 'Nothing changed: 1 of the clusters' in dialog.message.text()

    # The classifier is done with 30, without a prediction.
    done.add(30)
    qtbot.mouseClick(dialog.apply_checked, Qt.LeftButton)
    supervisor.block()
    assert _noise(supervisor) == {1, 30}


def test_skip_predicted_good_is_remembered(make_supervisor, qtbot):
    supervisor = make_supervisor(label_suggestions=_PREDICTIONS.get)
    _open(supervisor).skip_predicted_good.setChecked(True)
    supervisor.gui.close()

    # A dataset without predictions: the box is off, and the rules apply to all clusters.
    supervisor = make_supervisor()
    dialog = _open(supervisor)
    assert not dialog.skip_predicted_good.isEnabled()
    assert not dialog.skip_predicted_good.isChecked()
    # Asking for the option explicitly changes nothing.
    assert supervisor.apply_noise_rules(skip_predicted_good=True) is None
    assert _noise(supervisor) == set()
    assert 'no prediction for this dataset' in dialog.message.text()
    qtbot.mouseClick(dialog.apply_checked, Qt.LeftButton)
    supervisor.block()
    assert _noise(supervisor) == {1, 10, 30}
    supervisor.gui.close()

    # That dataset did not change the choice.
    supervisor = make_supervisor(label_suggestions=_PREDICTIONS.get)
    assert _open(supervisor).skip_predicted_good.isChecked()
    # The commands apply to all clusters.
    supervisor.actions.run('nh', '50')
    supervisor.block()
    assert _noise(supervisor) == {1, 10}


def test_noise_rules_action(make_supervisor):
    supervisor = make_supervisor()
    action = supervisor.actions.get('noise_rules')
    assert action.shortcut().toString() == 'Shift+N'
    assert not action.icon().isNull()
    assert action in supervisor.action_creator.curation_toolbar.actions()
    # The dialog is the only menu item; the single rules are commands to type.
    menu = supervisor.gui.get_menu('&Edit').actions()
    assert action in menu
    assert supervisor.actions.get('reject_few_spikes') not in menu


# ------------------------------------------------------------------------------
# Checked rules without the dialog
# ------------------------------------------------------------------------------


def test_apply_noise_rules_shortcut(make_supervisor, qtbot):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    action = supervisor.actions.get('apply_noise_rules')
    assert action.shortcut().toString() == 'Ctrl+Shift+N'
    assert action in supervisor.gui.get_menu('&Edit').actions()

    qtbot.keyClick(supervisor.gui, Qt.Key_N, Qt.ControlModifier | Qt.ShiftModifier)
    supervisor.block()
    assert _noise(supervisor) == {1, 10, 30}
    assert 'Moved 3 clusters' in supervisor.gui.status_message
    assert supervisor._noise_rules_dialog is None

    # One undo step restores every cluster.
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before


def test_apply_noise_rules_uses_the_choices_of_the_dialog(make_supervisor):
    supervisor = make_supervisor(label_suggestions=_PREDICTIONS.get)
    dialog = _open(supervisor)
    dialog.rows['few_spikes'].enabled.setChecked(False)
    dialog.rows['high_amplitude'].threshold.setValue(50.05)
    dialog.skip_predicted_good.setChecked(True)
    dialog.close()
    supervisor.gui.close()

    # In the next session, the dialog has not been opened. 10 is predicted good.
    supervisor = make_supervisor(label_suggestions=_PREDICTIONS.get)
    supervisor.actions.apply_noise_rules()
    supervisor.block()
    assert _noise(supervisor) == {1, 30}
    assert 'Left out 1 predicted good.' in supervisor.gui.status_message
    assert supervisor._noise_rules_dialog is None


def test_apply_noise_rules_without_checked_rule(make_supervisor):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)
    for row in dialog.rows.values():
        row.enabled.setChecked(False)
    dialog.close()
    supervisor.actions.apply_noise_rules()
    supervisor.block()
    assert supervisor.gui.status_message == 'No noise rule is checked.'
    assert not dialog.isVisible()
    assert _groups(supervisor) == before


def test_apply_noise_rules_in_merge_preview_and_mode(make_supervisor):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    supervisor.select([1, 2])
    supervisor.block()

    action = supervisor.actions.get('apply_noise_rules')
    supervisor.actions.get('preview_merge').trigger()
    assert not action.isEnabled()
    action.trigger()
    assert supervisor.merge_preview.is_active
    # The clusters of the preview are not the real ones: compare the groups after it.
    supervisor.merge_preview.exit()
    assert action.isEnabled()
    assert _groups(supervisor) == before

    supervisor.toggle_merge_mode()
    supervisor.block()
    assert not action.isEnabled()
    action.trigger()
    supervisor.block()
    assert _groups(supervisor) == before


# ------------------------------------------------------------------------------
# Commands
# ------------------------------------------------------------------------------


def test_reject_commands(make_supervisor):
    supervisor = make_supervisor()
    supervisor.actions.run('ns', '10')
    supervisor.block()
    assert _noise(supervisor) == {30}
    supervisor.actions.run('nh', '60')
    supervisor.block()
    assert _noise(supervisor) == {10, 30}
    supervisor.actions.run('nh', '-1')
    supervisor.block()
    assert 'positive number' in supervisor.gui.status_message
    # The commands leave the choices of the dialog alone.
    assert supervisor.noise_rules == DEFAULT_NOISE_RULES


def test_reject_few_spikes_after_merge(make_supervisor):
    supervisor = make_supervisor()
    supervisor.merge([10, 1])
    supervisor.block()
    merged = max(supervisor.clustering.cluster_ids)
    supervisor.actions.reject_few_spikes()
    supervisor.block()
    # Both parents had fewer than 60 spikes; the merged cluster has 71.
    assert _noise(supervisor) == {30}
    assert merged in supervisor.clustering.cluster_ids
