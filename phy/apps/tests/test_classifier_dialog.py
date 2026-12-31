"""Tests of the dialog that tunes and trains the unit classifier."""

import logging
import threading

import numpy as np
from pytest import fixture, importorskip, mark

from phy.cluster._unit_classifier import CLASSES, TRAINING_OPTIONS
from phy.cluster._unit_features import FEATURE_GROUPS

from .. import _classifier_dialog as dialog_module
from .._classifier import CONFIDENCE_COLUMN, SUGGESTION_COLUMN
from .._classifier_dialog import (
    _FEATURE_LABELS,
    _OPTION_WIDGETS,
    SUBMENU,
    ClassifierDialog,
    describe_settings,
)
from .._classifier_io import (
    classifier_status,
    default_settings,
    fit_from_store,
    read_classifier_metadata,
    read_settings,
    store_dir,
    update_settings,
    write_dataset_entry,
)
from .test_classifier import (  # noqa: F401
    _controller,
    _dataset,
    _Session,
    _stored_entry,
    _wait_for_training,
    trained,
)
from .test_classifier_io import _entry

importorskip('sklearn')

# A model that does not agree with the default one on the mock datasets.
OTHER = {'backend': 'logreg', 'feature_groups': ['shape'], 'options': {'balance': 'full'}}


def _files(store):
    return {p.name: p.read_bytes() for p in store.iterdir() if p.is_file()}


def _enter(dialog, **changes):
    """Enter settings in the dialog."""
    dialog.set_settings(update_settings(dialog.settings(), **changes))


def _cells(dialog, row):
    return [dialog.table.item(row, column).text() for column in range(dialog.table.columnCount())]


@fixture
def store(tempdir):
    for i, name in enumerate('abc'):
        write_dataset_entry(tempdir, _entry(name * 16, seed=i))
    fit_from_store(tempdir)
    return tempdir


@fixture
def dialog(qtbot, store):
    dialog = ClassifierDialog(store, enable_threading=False)
    qtbot.addWidget(dialog)
    dialog.show()
    return dialog


# ------------------------------------------------------------------------------
# Dialog
# ------------------------------------------------------------------------------


def test_every_setting_has_a_widget():
    assert set(_OPTION_WIDGETS) == set(TRAINING_OPTIONS)
    assert set(_FEATURE_LABELS) == set(FEATURE_GROUPS)
    for name, option in TRAINING_OPTIONS.items():
        if option.choices is not None:
            assert tuple(_OPTION_WIDGETS[name][2]) == option.choices


def test_dialog_settings(dialog):
    assert dialog.settings() == default_settings()
    # Every value goes through the boxes without being rounded or clipped.
    for bound in ('minimum', 'maximum'):
        options = {
            name: option.choices[-1] if option.choices else getattr(option, bound)
            for name, option in TRAINING_OPTIONS.items()
        }
        settings = update_settings(default_settings(), 'mlp', ['raw'], options)
        dialog.set_settings(settings)
        assert dialog.settings() == settings

    # Only the options of the model are shown.
    for backend in ('hgb', 'logreg', 'mlp'):
        _enter(dialog, backend=backend)
        for name, option in TRAINING_OPTIONS.items():
            is_used = option.backends is None or backend in option.backends
            assert dialog.options[name].box.isVisible() == is_used
            assert dialog.options[name].label.isVisible() == is_used

    dialog.defaults.click()
    assert dialog.settings() == default_settings()

    # A model needs features.
    for box in dialog.features.values():
        assert dialog.train_button.isEnabled() or not box.isChecked()
        box.setChecked(False)
    assert not dialog.train_button.isEnabled()
    assert not dialog.test_button.isEnabled()


def test_describe_settings():
    settings = default_settings()
    assert describe_settings(settings) == 'default'
    # The options of the other models do not matter.
    assert describe_settings(update_settings(settings, options={'C': 2})) == 'default'
    settings = update_settings(
        settings, 'logreg', ['shape', 'raw'], {'C': 2, 'balance': 'partial'}
    )
    assert describe_settings(settings) == (
        'Logistic regression; features: waveform shape, raw waveforms; '
        'balance the groups: partly; inverse regularization: 2'
    )


def test_dialog_training_data(dialog, store):
    dialog.refresh()
    assert dialog.training_data.text() == (
        'Training data: 180 clusters from 3 datasets (60 good, 60 mua, 60 noise).'
    )
    dialog._has_unsaved_changes = lambda: True
    dialog.refresh()
    assert 'not saved' in dialog.training_data.text()
    for path in (store / 'datasets').iterdir():
        path.unlink()
    dialog.refresh()
    assert 'phy classifier-train' in dialog.training_data.text()


def test_dialog_test_changes_nothing(dialog, store):
    files = _files(store)
    _enter(dialog, options={'max_iter': 20})
    dialog.test_button.click()
    assert _files(store) == files
    assert 'the model is unchanged' in dialog.message.text()
    assert dialog.table.rowCount() == 2
    assert _cells(dialog, 0)[0] == 'Current: default'
    assert _cells(dialog, 1)[0] == 'number of trees: 20'
    for row, (_, scores) in enumerate(dialog._results):
        cells = _cells(dialog, row)
        good = scores['per_class']['good']
        assert cells[1] == f'{good["precision"]:.2f} / {good["recall"]:.2f}'
        assert cells[-2] == f'{scores["accuracy"]:.3f}'
        assert scores['n'] == 180

    # What was measured is not measured again.
    dialog.test_button.click()
    assert dialog.table.rowCount() == 2
    assert 'already in the table' in dialog.message.text()
    _enter(dialog, options={'max_iter': 30})
    dialog.test_button.click()
    assert dialog.table.rowCount() == 3

    # A row shows its settings again.
    dialog.table.cellClicked.emit(1, 0)
    assert dialog.settings()['options']['max_iter'] == 20

    # Scores on other training data do not compare.
    write_dataset_entry(store, _entry('d' * 16, seed=3))
    dialog.test_button.click()
    assert dialog.table.rowCount() == 2
    assert [scores['n'] for _, scores in dialog._results] == [240, 240]


def test_dialog_test_needs_two_datasets(dialog, store):
    for name in 'bc':
        (store / 'datasets' / f'{name * 16}.npz').unlink()
    dialog.test_button.click()
    assert 'at least two datasets' in dialog.message.text()
    assert dialog.table.rowCount() == 0
    assert dialog.test_button.isEnabled()


def test_dialog_train(dialog, store):
    model_id = read_classifier_metadata(store)['model_id']
    received = []

    def on_trained(classifier):
        received.append(classifier)
        return 'Shown.'

    dialog._on_trained = on_trained
    _enter(dialog, **OTHER)
    dialog.test_button.click()
    dialog.train_button.click()
    metadata = read_classifier_metadata(store)
    assert metadata['model_id'] != model_id
    assert [classifier.model_id for classifier in received] == [metadata['model_id']]
    assert metadata['model_id'] in dialog.message.text()
    assert dialog.message.text().endswith('Shown.')
    assert read_settings(store) == dialog.settings()
    assert classifier_status(store) is None
    # The row of the settings that are now used is marked.
    assert [_cells(dialog, row)[0].startswith('Current') for row in range(2)] == [False, True]


def test_dialog_train_failure_keeps_the_model(dialog, store):
    for i, name in enumerate('abc'):
        write_dataset_entry(store, _entry(name * 16, n_per_class=1, seed=i))
    files = _files(store)
    _enter(dialog, **OTHER)
    dialog.train_button.click()
    assert 'Not done: At least' in dialog.message.text()
    assert _files(store) == files
    assert dialog.train_button.isEnabled()


@mark.parametrize('task', ['test', 'train'])
def test_dialog_stop(qtbot, store, task):
    """The GUI stays usable during a task, which can be stopped without changing anything."""
    dialog = ClassifierDialog(store)
    qtbot.addWidget(dialog)
    dialog.show()
    files = _files(store)
    _enter(dialog, **OTHER)
    getattr(dialog, f'{task}_button').click()
    assert dialog._running == task
    assert not dialog.train_button.isEnabled() and not dialog.test_button.isEnabled()
    dialog.stop_button.click()
    assert dialog._running is None
    assert dialog.train_button.isEnabled() and not dialog.stop_button.isEnabled()
    qtbot.waitUntil(lambda: dialog._task._worker is None, timeout=60000)
    assert dialog.message.text() == 'Stopped.'
    assert dialog.table.rowCount() == 0
    assert _files(store) == files


def test_dialog_close(qtbot, store):
    """Closing the dialog stops a test, whose result nobody would see, but not a training."""
    dialog = ClassifierDialog(store)
    qtbot.addWidget(dialog)
    dialog.show()
    _enter(dialog, **OTHER)
    dialog.test_button.click()
    dialog.close()
    assert dialog._running is None

    dialog.show()
    dialog.train_button.click()
    dialog.close()
    assert not dialog.isVisible()
    qtbot.waitUntil(lambda: dialog._running is None, timeout=60000)
    assert read_settings(store)['backend'] == 'logreg'


def test_dialog_progress(qtbot, store):
    dialog = ClassifierDialog(store)
    qtbot.addWidget(dialog)
    lines = []
    dialog.progressed.connect(lines.append)
    _enter(dialog, options={'max_iter': 10})
    dialog.test()
    qtbot.waitUntil(lambda: dialog._running is None, timeout=60000)
    assert lines[0] == 'Testing the current settings, fold 1 of 3…'
    assert lines[-1] == 'Testing the new settings, fold 3 of 3…'
    assert dialog.table.rowCount() == 2


# ------------------------------------------------------------------------------
# Curation session
# ------------------------------------------------------------------------------


def _open_dialog(session):
    session.supervisor.actions.retrain_classifier()
    return session.controller.classifier_dialog


def test_menu(qtbot, trained, tempdir):  # noqa: F811
    with _Session(tempdir, trained) as session:
        menu = session.gui.get_submenu('&Edit', SUBMENU)
        action = session.supervisor.actions.get('retrain_classifier')
        assert action in menu.actions()
        dialog = _open_dialog(session)
        assert dialog.isVisible()
        assert '92 clusters from 2 datasets' in dialog.training_data.text()
        assert 'not saved' not in dialog.training_data.text()
        # The same dialog comes back, with what was entered.
        _enter(dialog, **OTHER)
        dialog.close()
        assert _open_dialog(session) is dialog
        assert dialog.settings()['backend'] == 'logreg'
        # Opening it is not a curation action.
        assert not session.supervisor.is_dirty()

        session.supervisor.move('good', [int(session.supervisor.clustering.cluster_ids[0])])
        session.supervisor.block()
        dialog = _open_dialog(session)
        assert 'not saved' in dialog.training_data.text()


def test_menu_without_sklearn(qtbot, tempdir, monkeypatch):
    def missing():
        raise ImportError()

    shown = []
    monkeypatch.setattr(dialog_module, 'sklearn_version', missing)
    monkeypatch.setattr(dialog_module, 'message_box', lambda *args, **kwargs: shown.append(args))
    with _Session(tempdir, _dataset(tempdir)) as session:
        session.supervisor.actions.retrain_classifier()
        assert 'pip install phy[classifier]' in shown[0][0]
        assert not hasattr(session.controller, 'classifier_dialog')


def test_train_without_a_model(qtbot, tempdir):
    store = store_dir(tempdir / 'config')
    for i, name in enumerate('ab'):
        write_dataset_entry(store, _entry(name * 16, seed=i))
    with _Session(tempdir, _dataset(tempdir)) as session:
        assert session.classifier is None
        dialog = _open_dialog(session)
        dialog.train_button.click()
        assert classifier_status(store) is None
        assert 'Open the dataset again' in dialog.message.text()


def test_train_updates_the_suggestions(qtbot, trained, tempdir):  # noqa: F811
    """The suggestions change, but not the groups, nor what the training data say was shown when
    a group was given."""
    store = store_dir(tempdir / 'config')
    with _Session(tempdir, trained) as session:
        supervisor = session.supervisor
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        groups = {c: supervisor.cluster_meta.get('group', c) for c in cluster_ids}
        before = {c: supervisor.get_label_suggestion(c) for c in cluster_ids}

        # A group given against the suggestion of the first model.
        corrected = next(c for c in cluster_ids if groups[c] is None)
        correction = next(name for name in CLASSES if name != before[corrected][0])
        supervisor.move(correction, [corrected])
        supervisor.block()

        dialog = _open_dialog(session)
        _enter(dialog, **OTHER)
        dialog.train_button.click()
        assert 'are updated' in dialog.message.text()
        metadata = read_classifier_metadata(store)
        assert session.classifier.classifier.model_id == metadata['model_id']
        after = {c: supervisor.get_label_suggestion(c) for c in cluster_ids}
        changed = [c for c in cluster_ids if after[c][0] != before[c][0]]
        assert changed
        for cluster_id in cluster_ids:
            assert session.row(cluster_id)[SUGGESTION_COLUMN] == after[cluster_id][0]
            assert session.row(cluster_id)[CONFIDENCE_COLUMN] == round(after[cluster_id][1], 3)
        assert {c: supervisor.cluster_meta.get('group', c) for c in cluster_ids} == {
            **groups,
            corrected: correction,
        }

        # A group given after the new suggestion was shown.
        moved = next(c for c in cluster_ids if groups[c] is None and c != corrected)
        supervisor.move('mua', [moved])
        supervisor.block()
        supervisor.save()
        entry = _stored_entry(store, session.classifier)
        shown = dict(zip(entry.cluster_ids.tolist(), entry.suggestions.tolist()))
        assert shown[corrected] == before[corrected][0]
        assert shown[moved] == after[moved][0]
        for cluster_id in set(changed) & {c for c, group in groups.items() if group in CLASSES}:
            assert shown[cluster_id] == before[cluster_id][0]
        # The save trained the model with the new settings.
        assert read_classifier_metadata(store)['backend'] == 'logreg'
        assert read_classifier_metadata(store)['options']['balance'] == 'full'


def test_train_between_gui_events(qtbot, trained, tempdir):  # noqa: F811
    """With an event loop, the table shows the previous suggestions until the new ones are
    computed, and a save in between loses no cluster."""
    store = store_dir(tempdir / 'config')
    controller = _controller(tempdir, trained)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        session = controller.unit_classifier
        supervisor = controller.supervisor
        model = supervisor.cluster_view._model
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        before = {c: model.row_by_id(c)[SUGGESTION_COLUMN] for c in cluster_ids}
        assert None not in before.values()
        session.synchronous = False
        classifier, _ = fit_from_store(store, settings=OTHER)
        assert session.use_classifier(classifier) is None
        assert not session._suggestions
        assert {c: model.row_by_id(c)[SUGGESTION_COLUMN] for c in cluster_ids} == before
        session.save_training_entry()
        _wait_for_training()
        assert len(_stored_entry(store, session).cluster_ids) == 46

        qtbot.waitUntil(lambda: not session._pending and not session._scheduled, timeout=60000)
        after = {c: model.row_by_id(c)[SUGGESTION_COLUMN] for c in cluster_ids}
        assert after != before
        assert after == {c: supervisor.get_label_suggestion(c)[0] for c in cluster_ids}
    finally:
        gui.close()
        controller.close()
    assert session.use_classifier(classifier) is not None


def test_use_classifier_of_other_recordings(qtbot, trained, tempdir):  # noqa: F811
    with _Session(tempdir, trained) as session:
        used = session.classifier.classifier
        other_store = tempdir / 'other_store'
        for i, name in enumerate('ab'):
            description = {'sample_rate': 1.0, 'templates_normalized': True}
            write_dataset_entry(other_store, _entry(name * 16, seed=i, description=description))
        other, _ = fit_from_store(other_store)
        assert 'sampling rate' in session.classifier.use_classifier(other)
        assert session.classifier.classifier is used


def test_closing_the_gui_stops_the_dialog(
    qtbot,
    trained,  # noqa: F811
    tempdir,
    monkeypatch,
    caplog,
):
    caplog.set_level(logging.WARNING, logger='phy')
    # The training waits until the GUI is closed.
    closed = threading.Event()
    train_with_settings = dialog_module.train_with_settings

    def train_later(*args, **kwargs):
        assert closed.wait(60)
        return train_with_settings(*args, **kwargs)

    monkeypatch.setattr(dialog_module, 'train_with_settings', train_later)
    controller = _controller(tempdir, trained)
    gui = controller.create_gui(do_prompt_save=False)
    # Only the dialog uses another thread.
    controller._enable_threading = True
    controller.supervisor.actions.retrain_classifier()
    dialog = controller.classifier_dialog
    qtbot.waitUntil(lambda: dialog._running is None, timeout=60000)
    files = _files(store_dir(tempdir / 'config'))
    _enter(dialog, **OTHER)
    dialog.train_button.click()
    task = dialog._task
    assert task.is_busy
    gui.close()
    assert not task.is_busy
    closed.set()
    qtbot.waitUntil(lambda: task._worker is None, timeout=60000)
    controller.close()
    assert _files(store_dir(tempdir / 'config')) == files
    assert not [r for r in caplog.records if 'nit classifier' in r.message]
    assert np.all([r.levelno < logging.ERROR for r in caplog.records])
