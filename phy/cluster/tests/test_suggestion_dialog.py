"""Test the dialog that accepts the predictions of the unit classifier above a confidence, and the
action that takes the group of every unit away."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import fixture, mark

from phy.gui import GUI
from phy.gui.qt import Qt

from .._suggestion_dialog import N_STEPS, ConfidenceHistogram, valid_threshold
from ..supervisor import Supervisor

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

_CLUSTER_IDS = (0, 1, 2, 10, 11, 20, 30, 31)
_GROUPS = {0: 'noise', 1: 'good', 10: 'mua', 11: 'unsorted'}
# 2, 11, 20, 30 and 31 are unclassified. 31 has no prediction.
_PREDICTIONS = {
    0: ('good', 0.99),
    1: ('mua', 0.97),
    2: ('good', 0.99),
    10: ('mua', 0.70),
    11: ('good', 0.90),
    20: ('noise', 0.96),
    30: ('mua', 0.80),
}


@fixture
def make_supervisor(qtbot, tempdir):
    guis = []

    def make(label_suggestions=_PREDICTIONS.get, **kwargs):
        gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
        guis.append(gui)
        gui.set_default_actions()
        s = Supervisor(
            np.repeat(_CLUSTER_IDS, 2),
            cluster_groups=dict(_GROUPS),
            similarity=lambda cluster_id: [],
            label_suggestions=label_suggestions,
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
    return {
        int(c): supervisor.cluster_meta.get('group', c) for c in supervisor.clustering.cluster_ids
    }


def _bulk_accepted(supervisor):
    if 'bulk_accepted' not in supervisor.cluster_meta.fields:
        return {}
    labels = supervisor.get_labels('bulk_accepted')
    return {int(c): value for c, value in labels.items() if value is not None}


def _button(supervisor, name):
    creator = supervisor.action_creator
    return creator.curation_toolbar.widgetForAction(creator.edit_actions.get(name))


def _open(supervisor):
    _button(supervisor, 'accept_predictions').click()
    dialog = supervisor._accept_predictions_dialog
    assert dialog.isVisible()
    return dialog


def _counts(dialog):
    """Return the numbers shown: `{group: (will be classified, left unclassified)}`."""
    return {
        group: tuple(int(label.text()) for label in labels)
        for group, labels in dialog.count_labels.items()
    }


# ------------------------------------------------------------------------------
# Accept predictions
# ------------------------------------------------------------------------------


def test_accept_predictions_counts_follow_the_threshold(make_supervisor):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)

    # Only the units without a group count: 0, 1 and 10 have one.
    assert dialog.threshold == 0.95
    assert _counts(dialog) == {'good': (1, 1), 'mua': (0, 1), 'noise': (1, 0), None: (2, 2)}
    assert dialog.note.text() == '1 unit without a prediction.'

    # The slider and the box show the same threshold, and a unit at the threshold is taken.
    dialog.slider.setValue(90)
    assert dialog.spin.value() == 0.9
    assert dialog.histogram.threshold == 0.9
    assert _counts(dialog) == {'good': (2, 0), 'mua': (0, 1), 'noise': (1, 0), None: (3, 1)}
    dialog.spin.setValue(0.8)
    assert dialog.slider.value() == 80
    assert _counts(dialog) == {'good': (2, 0), 'mua': (1, 0), 'noise': (1, 0), None: (4, 0)}
    dialog.spin.setValue(1)
    assert _counts(dialog)[None] == (0, 4)
    assert not dialog.apply_button.isEnabled()

    # Nothing changes until the threshold is applied.
    assert _groups(supervisor) == before
    assert not supervisor.is_dirty()


# 0.29 and 0.57 are not exact in floating point.
@mark.parametrize('percent', (1, 29, 57, 95, 100))
def test_accept_predictions_applies_what_it_counts(make_supervisor, percent):
    """A unit exactly at the threshold is counted, and classified."""
    unclassified = (2, 11, 20)
    confidences = dict(zip(unclassified, (percent / 100, percent / 100 - 1e-6, 1.0)))
    supervisor = make_supervisor(lambda c: ('good', confidences.get(c, 0.0)))
    dialog = _open(supervisor)
    dialog.slider.setValue(percent)
    assert _counts(dialog)['good'][0] == 2
    before = _groups(supervisor)
    dialog.apply_button.click()
    supervisor.block()
    assert _groups(supervisor) == {**before, 2: 'good', 20: 'good'}


def test_accept_predictions_apply_and_undo(make_supervisor, qtbot):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)
    dialog.slider.setValue(90)
    qtbot.mouseClick(dialog.apply_button, Qt.LeftButton)
    supervisor.block()
    assert not dialog.isVisible()
    after = {**before, 2: 'good', 11: 'good', 20: 'noise'}
    assert _groups(supervisor) == after
    # As with `accept_suggestions_above`, nobody has looked at these units.
    assert _bulk_accepted(supervisor) == {2: 'good', 11: 'good', 20: 'noise'}
    assert '2 good, 0 mua, 1 noise' in supervisor.gui.status_message

    # One undo step.
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before
    assert not _bulk_accepted(supervisor)
    supervisor.actions.redo()
    supervisor.block()
    assert _groups(supervisor) == after


def test_accept_predictions_cancel(make_supervisor, qtbot):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)
    dialog.slider.setValue(50)
    qtbot.mouseClick(dialog.cancel_button, Qt.LeftButton)
    supervisor.block()
    assert not dialog.isVisible()
    assert _groups(supervisor) == before
    assert not supervisor.is_dirty()
    # The threshold that was not applied is forgotten.
    assert _open(supervisor).threshold == 0.95

    # Escape cancels, and Enter in the box of the threshold does not apply it.
    dialog.spin.setFocus()
    qtbot.keyClick(dialog.spin, Qt.Key_Return)
    supervisor.block()
    assert dialog.isVisible()
    qtbot.keyClick(dialog, Qt.Key_Escape)
    assert not dialog.isVisible()
    assert _groups(supervisor) == before


def test_accept_predictions_remembers_the_applied_threshold(make_supervisor):
    supervisor = make_supervisor()
    dialog = _open(supervisor)
    dialog.slider.setValue(85)
    dialog.apply_button.click()
    supervisor.block()
    assert _open(supervisor).threshold == 0.85
    supervisor.gui.close()
    assert not dialog.isVisible()

    supervisor = make_supervisor()
    assert _open(supervisor).threshold == 0.85


def test_accept_predictions_remembers_the_cumulative_distributions(make_supervisor):
    """The plot shown is kept even if no threshold is applied, in the next sessions too."""
    supervisor = make_supervisor()
    dialog = _open(supervisor)
    assert not dialog.cumulative and not dialog.histogram.cumulative
    dialog.cumulative_box.click()
    assert dialog.histogram.cumulative
    dialog.cancel_button.click()
    dialog = _open(supervisor)
    assert dialog.cumulative
    supervisor.gui.close()

    # A session that does not open the dialog keeps the choice.
    supervisor = make_supervisor()
    supervisor.gui.close()

    supervisor = make_supervisor()
    dialog = _open(supervisor)
    assert dialog.cumulative and dialog.histogram.cumulative
    dialog.cumulative_box.click()
    supervisor.gui.close()
    assert not _open(make_supervisor()).cumulative


def _axis(dialog):
    """Return the axis of the plot, which is also that of the slider."""
    axis = (dialog.histogram.first, dialog.histogram.last)
    assert axis == (dialog.slider.minimum(), dialog.slider.maximum())
    return axis


def test_accept_predictions_axis_fits_the_units(make_supervisor, qtbot):
    supervisor = make_supervisor()
    dialog = _open(supervisor)
    # The confidences go from 0.80 to 0.99.
    assert _axis(dialog) == (79, 100)

    # The axis always contains the threshold.
    dialog.spin.setValue(0.3)
    assert dialog.threshold == 0.3
    assert _axis(dialog) == (29, 100)
    dialog.spin.setValue(0.9)
    assert dialog.threshold == 0.9
    assert _axis(dialog) == (79, 100)

    # It does not move under the mouse: the units that change count when the handle is released.
    dialog.slider.setSliderDown(True)
    supervisor.actions.move('good', [30])
    supervisor.block()
    qtbot.waitUntil(lambda: _counts(dialog)[None] == (3, 0))
    assert _axis(dialog) == (79, 100)
    dialog.slider.setSliderDown(False)
    assert _axis(dialog) == (89, 100)
    assert dialog.threshold == 0.9


def test_accept_predictions_threshold_is_never_zero(make_supervisor):
    supervisor = make_supervisor(lambda c: ('good', 0.0))
    dialog = _open(supervisor)
    assert _axis(dialog) == (0, 96)
    dialog.slider.setValue(0)
    assert dialog.threshold == dialog.spin.value() == dialog.histogram.threshold == 0.01


def test_valid_threshold():
    assert valid_threshold(0.5) and valid_threshold(1)
    for value in (None, 0, -1, 1.5, True, '0.5', float('nan')):
        assert not valid_threshold(value)


def test_accept_predictions_open_dialog_follows_the_units(make_supervisor, qtbot):
    """The dialog is not modal: its numbers follow the groups, the filter and predictions."""
    predictions = {c: p for c, p in _PREDICTIONS.items() if c != 30}
    done = set(_CLUSTER_IDS) - {30}
    supervisor = make_supervisor(predictions.get, has_label_suggestion_result=lambda c: c in done)
    dialog = _open(supervisor)
    assert _counts(dialog)[None] == (2, 1)
    assert '1 unit still waiting for a prediction.' in dialog.note.text()

    # A prediction arrives, as when the classifier computes them in the background.
    predictions[30] = ('mua', 0.98)
    done.add(30)
    supervisor.refresh_cluster_metrics([30], ['n_spikes'])
    qtbot.waitUntil(lambda: _counts(dialog)['mua'] == (1, 0))
    assert 'waiting' not in dialog.note.text()

    # A unit gets a group, then loses it.
    supervisor.actions.move('good', [2])
    supervisor.block()
    qtbot.waitUntil(lambda: _counts(dialog)['good'] == (0, 1))
    supervisor.actions.undo()
    supervisor.block()
    qtbot.waitUntil(lambda: _counts(dialog)['good'] == (1, 1))

    # The units that the filter hides are left out, and the dialog says so.
    supervisor.filter('id < 20')
    supervisor.block()
    qtbot.waitUntil(lambda: _counts(dialog)[None] == (1, 1))
    assert '3 units left out' in dialog.note.text()
    before = _groups(supervisor)
    dialog.apply_button.click()
    supervisor.block()
    assert _groups(supervisor) == {**before, 2: 'good'}


def test_accept_predictions_when_every_unit_has_a_group(make_supervisor):
    supervisor = make_supervisor()
    supervisor.move('good', list(_CLUSTER_IDS))
    supervisor.block()
    dialog = _open(supervisor)
    assert _counts(dialog)[None] == (0, 0)
    assert 'already has a group' in dialog.note.text()
    assert not dialog.apply_button.isEnabled()


def test_accept_predictions_without_classifier(make_supervisor):
    supervisor = make_supervisor(None)
    action = supervisor.actions.get('accept_predictions')
    assert not action.isEnabled()
    assert 'Unavailable' in action.toolTip()
    # Leaving Merge mode enables the other actions again, not this one.
    supervisor.select([1])
    supervisor.block()
    supervisor.toggle_merge_mode()
    supervisor.toggle_merge_mode()
    supervisor.block()
    assert supervisor.actions.get('unclassify_all').isEnabled()
    assert not action.isEnabled()
    supervisor.show_accept_predictions()
    assert supervisor._accept_predictions_dialog is None
    assert 'no suggestion' in supervisor.gui.status_message


def test_accept_predictions_in_merge_mode_and_preview(make_supervisor):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)
    supervisor.select([1, 2])
    supervisor.block()

    supervisor.actions.get('preview_merge').trigger()
    assert supervisor.merge_preview.is_active
    dialog.apply_button.click()
    assert dialog.isVisible()
    assert dialog.message.text() == 'Leave the merge preview to accept predictions.'
    supervisor.merge_preview.exit()

    supervisor.toggle_merge_mode()
    supervisor.block()
    dialog.apply_button.click()
    assert dialog.isVisible()
    assert dialog.message.text() == 'Leave Merge mode to accept predictions.'
    supervisor.toggle_merge_mode()
    supervisor.block()
    assert _groups(supervisor) == before


# ------------------------------------------------------------------------------
# Histogram
# ------------------------------------------------------------------------------


@fixture
def histogram(qtbot):
    histogram = ConfidenceHistogram({'good': 'Good', 'mua': 'MUA', 'noise': 'Noise'})
    qtbot.addWidget(histogram)
    # Two pixels per bin.
    histogram.resize(212, 170)
    histogram.left = histogram.right = 6
    return histogram


def test_confidence_histogram(histogram):
    # Every hundredth falls in the bin that starts with it, whatever its rounding.
    edges = np.arange(1, N_STEPS) / N_STEPS
    histogram.set_confidences({'good': edges, 'mua': [0.955, 1.0], 'noise': []})
    assert np.array_equal(histogram.counts[0], [0] + [1] * (N_STEPS - 1))
    assert histogram.counts[1, 95] == histogram.counts[1, 99] == 1
    assert histogram.counts[2].sum() == 0
    assert histogram.text_at(6 + 2 * 95 + 1) == ('Confidence 0.95 to 0.96: 1 Good, 1 MUA, 0 Noise')
    assert histogram.text_at(2) is None
    assert histogram.text_at(210) is None

    # The bars below the threshold are paler than those above it.
    histogram.set_confidences({'good': [0.305] * 5 + [0.705] * 5, 'mua': [], 'noise': []})
    histogram.set_threshold(0.5)
    image = histogram.grab().toImage()
    y = 60
    below, above = (image.pixelColor(6 + 2 * i, y) for i in (30, 70))
    assert above.name() in ('#00b894', '#00a888')
    assert below.saturation() < above.saturation()


def test_confidence_histogram_fit_axis(histogram):
    # The axis is complete without units.
    assert histogram.fit_axis(95) == (0, N_STEPS)

    # One empty bin on both sides of the units and of the threshold.
    histogram.set_confidences({'good': [0.605], 'mua': [], 'noise': [0.785]})
    assert histogram.fit_axis(70) == (59, 80)
    assert histogram.fit_axis(40) == (39, 80)
    assert histogram.fit_axis(95) == (59, 96)
    assert (histogram.first, histogram.last) == (59, 96)

    # A few bins at least, within the possible confidences.
    histogram.set_confidences({'good': [0.995], 'mua': [], 'noise': []})
    assert histogram.fit_axis(99) == (90, 100)
    histogram.set_confidences({'good': [0.0], 'mua': [], 'noise': []})
    assert histogram.fit_axis(1) == (0, 10)

    # Now 20 pixels per bin.
    assert histogram.text_at(6 + 10) == 'Confidence 0.00 to 0.01: 1 Good, 0 MUA, 0 Noise'
    assert histogram.text_at(6 + 190) == 'Confidence 0.09 to 0.10: 0 Good, 0 MUA, 0 Noise'
    assert histogram.text_at(210) is None


def test_confidence_histogram_cumulative(histogram):
    histogram.set_cumulative(True)
    assert histogram.text_at(6 + 2 * 50) == 'Confidence below 0.50: no unit'
    histogram.set_confidences({'good': [0.1, 0.3, 0.5, 0.9], 'mua': [], 'noise': [0.7]})
    # As with the threshold, a unit at 0.50 is not below 0.50. MUA has no unit.
    assert histogram.text_at(6 + 2 * 50) == (
        'Confidence below 0.50: 2 of 4 Good (50%), 0 of 1 Noise (0%)'
    )
    assert histogram.text_at(6 + 2 * 51) == (
        'Confidence below 0.51: 3 of 4 Good (75%), 0 of 1 Noise (0%)'
    )

    # The curve of the only group is flat at 100% above its confidence, and paler below the
    # threshold.
    histogram.set_confidences({'good': [0.2], 'mua': [], 'noise': []})
    histogram.set_threshold(0.5)
    image = histogram.grab().toImage()
    y = histogram._TOP
    below, above = (image.pixelColor(6 + 2 * i, y) for i in (35, 80))
    assert above.name() in ('#00b894', '#00a888')
    assert 0 < below.saturation() < above.saturation()


# ------------------------------------------------------------------------------
# Unclassify all
# ------------------------------------------------------------------------------


def test_unclassify_all_and_undo(make_supervisor):
    supervisor = make_supervisor()
    supervisor.select([1])
    supervisor.block()
    selection = supervisor.selection.snapshot()
    before = _groups(supervisor)

    _button(supervisor, 'unclassify_all').click()
    supervisor.block()
    after = {**before, 0: 'unsorted', 1: 'unsorted', 10: 'unsorted'}
    assert _groups(supervisor) == after
    assert supervisor.gui.status_message == 'Unclassified 3 units (1 good, 1 mua, 1 noise).'
    assert supervisor.selection.snapshot() == selection
    assert supervisor.is_dirty()
    assert supervisor.cluster_view._model.row_by_id(0)['group'] == 'unsorted'

    # One undo step restores every group.
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before
    assert supervisor.cluster_view._model.row_by_id(0)['group'] == 'noise'
    supervisor.actions.redo()
    supervisor.block()
    assert _groups(supervisor) == after

    # Nothing is left to change, and the history does not get an empty step.
    supervisor.actions.unclassify_all()
    supervisor.block()
    assert supervisor.gui.status_message == 'Every unit is already unclassified.'
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before


def test_unclassify_all_reaches_hidden_units(make_supervisor):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    supervisor.filter("group == 'good'")
    supervisor.block()
    supervisor.select([1])
    supervisor.block()
    assert supervisor.shown_cluster_ids == [1]
    supervisor.actions.unclassify_all()
    supervisor.block()
    assert set(_groups(supervisor).values()) == {None, 'unsorted'}
    assert supervisor.shown_cluster_ids == []

    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before
    assert supervisor.shown_cluster_ids == [1]


def test_unclassify_all_then_accept_predictions(make_supervisor):
    """Together, the two actions classify every unit from the predictions, in two steps."""
    supervisor = make_supervisor()
    before = _groups(supervisor)
    dialog = _open(supervisor)
    dialog.slider.setValue(90)
    dialog.apply_button.click()
    supervisor.block()
    accepted, marks = _groups(supervisor), _bulk_accepted(supervisor)
    assert marks == {2: 'good', 11: 'good', 20: 'noise'}

    # The marks go with the groups: a person may give the same group later.
    supervisor.actions.unclassify_all()
    supervisor.block()
    assert not _bulk_accepted(supervisor)

    dialog = _open(supervisor)
    dialog.slider.setValue(70)
    assert _counts(dialog)[None] == (7, 0)
    dialog.apply_button.click()
    supervisor.block()
    groups = {c: group for c, (group, _) in _PREDICTIONS.items()}
    assert _groups(supervisor) == {**groups, 31: None}

    supervisor.actions.undo()
    supervisor.block()
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == accepted
    assert _bulk_accepted(supervisor) == marks
    supervisor.actions.undo()
    supervisor.block()
    assert _groups(supervisor) == before


def test_unclassify_all_is_unavailable_in_merge_mode(make_supervisor):
    supervisor = make_supervisor()
    before = _groups(supervisor)
    supervisor.select([1])
    supervisor.block()
    supervisor.toggle_merge_mode()
    supervisor.block()
    assert not supervisor.actions.get('unclassify_all').isEnabled()
    supervisor.actions.unclassify_all()
    supervisor.block()
    assert supervisor.unclassify_all() is None
    assert _groups(supervisor) == before
