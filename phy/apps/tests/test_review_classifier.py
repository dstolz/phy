"""Regression tests of the code review: suggestions, training data, refit and reports."""

import logging
import shutil
import threading
from types import SimpleNamespace

import numpy as np
from phylib.io.model import load_model
from phylib.utils._misc import write_tsv
from pytest import importorskip, raises

from .. import _classifier as classifier_module
from .. import _classifier_io as io
from .._classifier import (
    classifier_train,
    extract_dataset_entry,
    load_unit_classifier_session,
)
from .._classifier_io import (
    classifier_status,
    fit_from_store,
    read_classifier,
    read_classifier_metadata,
    read_dataset_entries,
    store_dir,
    write_dataset_entry,
)
from .._classifier_report import render_report, report_data
from ..base import StatusBarHandler
from .test_classifier import (  # noqa: F401
    _controller,
    _dataset,
    _groups,
    _Session,
    _stored_entry,
    _wait_for_training,
    trained,
)
from .test_classifier_io import _entry

importorskip('sklearn')


def _compute_pending(classifier):
    while classifier._pending:
        classifier._tick()


def _open_asynchronous(tempdir, params_path):
    """A session whose suggestions are not computed until the test asks for them."""
    controller = _controller(tempdir, params_path)
    classifier = controller.unit_classifier
    classifier.synchronous = False
    classifier._is_gui_busy = lambda: True
    gui = controller.create_gui(do_prompt_save=False)
    return controller, classifier, gui


def _entry_of(store, dataset_id):
    entries, _ = read_dataset_entries(store)
    return next(e for e in entries if e.dataset_id == dataset_id)


def test_cluster_removed_while_pending_gets_a_suggestion_after_undo(qtbot, trained, tempdir):  # noqa: F811
    controller, classifier, gui = _open_asynchronous(tempdir, trained)
    try:
        supervisor = controller.supervisor
        a, b = (int(c) for c in supervisor.clustering.cluster_ids[:2])
        supervisor.select([a, b])
        supervisor.block()
        supervisor.actions.merge()
        supervisor.block()
        classifier._is_gui_busy = lambda: False
        _compute_pending(classifier)
        assert not classifier.has_result(a)

        supervisor.actions.undo()
        supervisor.block()
        _compute_pending(classifier)
        for cluster_id in (a, b):
            assert classifier.has_result(cluster_id)
            assert supervisor.get_label_suggestion(cluster_id) is not None
    finally:
        gui.close()
        controller.close()


def test_save_before_the_features_are_computed_keeps_the_stored_rows(qtbot, trained, tempdir):  # noqa: F811
    store = store_dir(tempdir / 'config')
    # Once with the digests of the spikes, once as an earlier version wrote the entry.
    for legacy in (False, True):
        controller, classifier, gui = _open_asynchronous(tempdir, trained)
        try:
            before = _stored_entry(store, classifier)
            if legacy:
                before.digests[:] = ''
                write_dataset_entry(store, before)
            supervisor = controller.supervisor
            row = int(np.flatnonzero(before.labels != 'noise')[0])
            moved = int(before.cluster_ids[row])
            supervisor.move('noise', [moved])
            supervisor.block()
            supervisor.save()
            gui.close()
            _wait_for_training()
            after = _stored_entry(store, classifier)
            assert sorted(after.cluster_ids) == sorted(before.cluster_ids)
            assert after.labels[list(after.cluster_ids).index(moved)] == 'noise'
        finally:
            gui.close()
            controller.close()


def test_only_the_stored_rows_of_unchanged_clusters_are_kept(tempdir):
    stored = _entry()
    stored.suggestions[:] = stored.labels
    stored.confidences[:] = 0.5
    stored.digests[:] = 'same'
    # The spikes of the second cluster changed. Those of the third one are not known.
    stored.digests[1], stored.digests[2] = 'other', ''
    write_dataset_entry(tempdir, stored)
    ids = [int(c) for c in stored.cluster_ids[:4]]
    groups = [str(label) for label in stored.labels[:4]]
    groups[3] = 'mua' if groups[3] != 'mua' else 'good'
    empty = io.DatasetEntry(stored.dataset_id, [], [], [], [])
    merged, n_kept = io.keep_stored_rows(
        tempdir, empty, {c: ('same', group, False, '') for c, group in zip(ids, groups)}
    )
    assert n_kept == 3
    assert list(merged.cluster_ids) == [ids[0], ids[2], ids[3]]
    assert np.array_equal(merged.X, stored.X[[0, 2, 3]], equal_nan=True)
    assert list(merged.labels) == [groups[0], groups[2], groups[3]]
    # The suggestion of a cluster whose group changed is not known.
    assert list(merged.suggestions) == [groups[0], groups[2], '']
    # A row whose spikes were not recorded must not look checked from now on.
    assert list(merged.digests) == ['same', '', 'same']


def test_save_after_a_failure_keeps_the_entry(qtbot, trained, tempdir, caplog):  # noqa: F811
    store = store_dir(tempdir / 'config')
    controller = _controller(tempdir, trained)
    classifier = controller.unit_classifier
    classifier.synchronous = False

    def fail(spike_ids):
        raise OSError('unreadable')

    classifier.source.features = fail
    gui = controller.create_gui(do_prompt_save=False)
    try:
        qtbot.waitUntil(lambda: classifier._closed, timeout=30000)
        path = store / 'datasets' / f'{classifier.dataset_id}.npz'
        before = path.read_bytes()
        supervisor = controller.supervisor
        supervisor.move('noise', [int(supervisor.clustering.cluster_ids[1])])
        supervisor.block()
        with caplog.at_level(logging.WARNING, logger='phy.apps._classifier'):
            supervisor.save()
        _wait_for_training()
        assert path.read_bytes() == before
        assert 'not added to the training data' in caplog.text
    finally:
        gui.close()
        controller.close()


def _write_all_mua(path, cluster_ids):
    for name in ('group', 'KSLabel'):
        write_tsv(
            path / f'cluster_{name}.tsv',
            [{'cluster_id': int(c), name: 'mua'} for c in cluster_ids],
            first_field='cluster_id',
        )


def test_classifier_train_keeps_the_curated_copy_of_a_dataset(tempdir):
    for curated_name, copy_name in (('ks4', 'ks4_copy'), ('sorted', 'raw')):
        base = tempdir / curated_name
        base.mkdir()
        curated = _dataset(base, curated_name)
        shutil.copytree(curated.parent, base / copy_name)
        copy = base / copy_name / curated.name
        _write_all_mua(copy.parent, np.unique(np.load(copy.parent / 'spike_clusters.npy')))
        expected = extract_dataset_entry(curated)[0]

        echoed = []
        config = base / 'config'
        classifier_train([curated.parent, copy.parent], config, recursive=True, echo=echoed.append)
        entries, _ = read_dataset_entries(store_dir(config))
        assert len(entries) == 1
        assert list(entries[0].labels) == list(expected.labels)
        text = '\n'.join(echoed)
        assert 'SAME DATASET' in text
        assert '1 datasets added or replaced' in text
        assert 'WARNING' not in text


def test_classifier_train_keeps_the_recorded_suggestions(tempdir):
    params_path = _dataset(tempdir)
    config = tempdir / 'config'
    store = store_dir(config)
    classifier_train([params_path], config_dir=config, echo=lambda s: 0)
    entry = read_dataset_entries(store)[0][0]
    # As a curation session leaves it: suggestions, of which three were corrected.
    entry.suggestions[:] = entry.labels
    entry.confidences[:] = 0.5
    for i in range(3):
        entry.suggestions[i] = 'good' if entry.labels[i] != 'good' else 'mua'
    entry.metadata.update(source='curation session', model_id='0123456789ab')
    # Entries of an earlier version have no digest: their features are compared.
    for legacy in (False, True):
        if legacy:
            entry.digests = np.full(len(entry.labels), '')
        write_dataset_entry(store, entry)
        classifier_train([params_path], config_dir=config, echo=lambda s: 0)
        after = read_dataset_entries(store)[0][0]
        assert list(after.suggestions) == list(entry.suggestions)
        assert np.array_equal(after.confidences, entry.confidences)
        assert after.metadata['source'] == 'curation session'
        assert after.metadata['model_id'] == '0123456789ab'


def test_sorter_labels_of_curated_clusters_are_not_a_baseline(tempdir, trained):  # noqa: F811
    path = trained.parent
    spike_clusters = np.load(path / 'spike_clusters.npy').ravel()
    cluster_ids, counts = np.unique(spike_clusters, return_counts=True)
    merged = int(cluster_ids.max()) + 1
    a, b = (int(c) for c in cluster_ids[np.argsort(counts)[-2:]])
    spike_clusters[np.isin(spike_clusters, [a, b])] = merged
    np.save(path / 'spike_clusters.npy', spike_clusters)
    all_ids = [int(c) for c in np.unique(spike_clusters)]
    write_tsv(
        path / 'cluster_KSLabel.tsv',
        [{'cluster_id': c, 'KSLabel': 'good'} for c in all_ids],
        first_field='cluster_id',
    )
    write_tsv(
        path / 'cluster_group.tsv',
        [{'cluster_id': c, 'group': 'good'} for c in all_ids],
        first_field='cluster_id',
    )
    templates = np.load(path / 'spike_templates.npy').ravel()
    whole = {
        c
        for c in all_ids
        if np.all(templates[spike_clusters == c] == c)
        and np.sum(templates == c) == np.sum(spike_clusters == c)
    }
    assert whole and merged not in whole

    entry = extract_dataset_entry(trained)[0]
    labels = dict(zip(map(int, entry.cluster_ids), entry.sorter_labels))
    assert labels[merged] == ''
    assert {c for c, label in labels.items() if label} == whole & set(labels)

    with _Session(tempdir, trained) as session:
        entry, _ = session.classifier.training_entry()
        labels = dict(zip(map(int, entry.cluster_ids), entry.sorter_labels))
        assert labels[merged] == ''
        assert {c for c, label in labels.items() if label} == whole & set(labels)


def test_the_process_waits_for_the_training_after_a_save(qtbot, trained, tempdir, monkeypatch):  # noqa: F811
    release = threading.Event()
    monkeypatch.setattr(classifier_module, 'refit_from_store', lambda store: release.wait(30))
    model = load_model(trained)
    session, _ = load_unit_classifier_session(model, config_dir=tempdir / 'config')
    try:
        session.synchronous = False
        # As much of a supervisor as a save needs, with nothing labelled.
        session.attach(
            SimpleNamespace(
                clustering=SimpleNamespace(cluster_ids=[]),
                cluster_meta=SimpleNamespace(fields=()),
            )
        )
        session.save_training_entry()
        (thread,) = (t for t in threading.enumerate() if t.name == 'phy-unit-classifier')
        # A daemon thread is killed when the process exits.
        assert not thread.daemon
    finally:
        release.set()
        _wait_for_training()
        model.close()


def test_session_trains_an_out_of_date_model_again(trained, tempdir):  # noqa: F811
    config = tempdir / 'config'
    store = store_dir(config)
    model_id = read_classifier_metadata(store)['model_id']
    write_dataset_entry(
        store, _entry(description=read_dataset_entries(store)[0][0].metadata['description'])
    )
    assert classifier_status(store) == 'the training data changed'
    model = load_model(trained)
    try:
        session, _ = load_unit_classifier_session(model, config_dir=config)
        _wait_for_training()
        # The session keeps the model that it was opened with.
        assert session.classifier.model_id == model_id
        assert classifier_status(store) is None
    finally:
        model.close()


def test_interrupted_model_write_leaves_a_usable_model(tempdir, monkeypatch):
    write_dataset_entry(tempdir, _entry('a' * 16))
    first, _ = fit_from_store(tempdir)
    write_dataset_entry(tempdir, _entry('b' * 16, seed=1))

    def interrupted(path, data):
        raise KeyboardInterrupt

    for _ in range(2):
        with monkeypatch.context() as m:
            m.setattr(io, 'write_json_atomic', interrupted)
            with raises(KeyboardInterrupt):
                fit_from_store(tempdir)
        assert classifier_status(tempdir) == 'the training data changed'
        classifier, reason = read_classifier(tempdir, allow_stale_data=True)
        assert reason is None
        assert classifier.model_id == first.model_id
    fit_from_store(tempdir)
    assert classifier_status(tempdir) is None


def test_status_bar_handler_sets_the_message_on_the_gui_thread(qtbot):
    class Gui:
        threads = []

        @property
        def status_message(self):  # pragma: no cover
            return ''

        @status_message.setter
        def status_message(self, value):
            self.threads.append((value, threading.current_thread()))

    handler = StatusBarHandler(Gui())
    record = logging.makeLogRecord({'msg': 'from a worker'})
    thread = threading.Thread(target=handler.handle, args=(record,))
    thread.start()
    thread.join()
    qtbot.waitUntil(lambda: bool(Gui.threads))
    assert Gui.threads == [('from a worker', threading.main_thread())]
    # On the GUI thread the message is shown at once.
    handler.handle(logging.makeLogRecord({'msg': 'now'}))
    assert Gui.threads[-1][0] == 'now'


def test_report_gives_the_weight_of_corrections(tempdir):
    store = store_dir(tempdir / 'config')
    write_dataset_entry(store, _entry())
    io.write_settings(store, options={'correction_weight': 5})
    document = render_report(report_data(store, benchmark=False))
    assert 'weigh double' not in document
    assert 'have a weight of 5 in training' in document
