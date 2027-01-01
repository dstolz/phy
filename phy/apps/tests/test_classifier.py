"""Tests of the unit classifier in a curation session and on the command line."""

import hashlib
import json
import logging
import sys
import threading

import numpy as np
from click.testing import CliRunner
from phylib.io.model import get_template_params
from phylib.io.tests.conftest import _make_dataset
from phylib.utils._misc import read_tsv, write_tsv
from pytest import fixture, importorskip, raises

from phy.apps import phycli
from phy.cluster._noise_rules import default_noise_rule
from phy.cluster._unit_classifier import CLASSES, CORRECTION_WEIGHT
from phy.cluster.supervisor import BULK_ACCEPTED_FIELD

from .. import _classifier as classifier_module
from .._classifier import (
    CONFIDENCE_COLUMN,
    SUGGESTION_COLUMN,
    classifier_benchmark,
    classifier_status,
    classifier_train,
    extract_dataset_entry,
    find_params_paths,
    load_unit_classifier_session,
    refit_from_store,
    spikes_per_cluster,
)
from .._classifier_io import classifier_status as model_status
from .._classifier_io import (
    fit_from_store,
    read_classifier_metadata,
    read_dataset_entries,
    store_dir,
    training_set,
    write_dataset_entry,
)
from ..template.gui import TemplateController
from .test_classifier_io import _entry

importorskip('sklearn')


# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


def _groups(spike_clusters):
    """A group for three clusters out of four, given by their number of spikes so that a
    model can learn it."""
    cluster_ids, counts = np.unique(spike_clusters, return_counts=True)
    ranks = np.argsort(np.argsort(counts, kind='stable'), kind='stable')
    return {
        int(c): CLASSES[3 * int(rank) // len(cluster_ids)]
        for c, rank in zip(cluster_ids, ranks)
        if int(c) % 4
    }


def _count(groups):
    return {name: sum(group == name for group in groups.values()) for name in CLASSES}


def _dataset(tempdir, name='dataset', shift=0, param='dense', groups=True):
    """A mock dataset in its own directory. `shift` makes it another dataset."""
    path = tempdir / name
    path.mkdir()
    params_path = _make_dataset(path, param=param, has_spike_attributes=False)
    if shift:
        spike_times = np.load(path / 'spike_times.npy')
        np.save(path / 'spike_times.npy', spike_times + shift)
    if groups and (path / 'spike_clusters.npy').exists():
        groups = _groups(np.load(path / 'spike_clusters.npy'))
        write_tsv(
            path / 'cluster_group.tsv',
            [{'cluster_id': c, 'group': group} for c, group in groups.items()],
            first_field='cluster_id',
        )
    return params_path


def _snapshot(path):
    """The digest of every file of a directory."""
    return {
        p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(path.rglob('*'))
        if p.is_file()
    }


def _controller(tempdir, params_path, config='config', **kwargs):
    return TemplateController(
        config_dir=tempdir / config,
        clear_cache=kwargs.pop('clear_cache', True),
        clear_state=True,
        enable_threading=False,
        **get_template_params(params_path),
        **kwargs,
    )


class _Session:
    """An open template GUI."""

    def __init__(self, tempdir, params_path, **kwargs):
        self.controller = _controller(tempdir, params_path, **kwargs)
        self.gui = self.controller.create_gui(do_prompt_save=False)
        self.supervisor = self.controller.supervisor
        self.classifier = self.controller.unit_classifier

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.gui.close()
        self.controller.close()

    def row(self, cluster_id):
        return self.supervisor.cluster_view._model.row_by_id(cluster_id)


def _stored_entry(store, classifier):
    """The training entry of the dataset of a session."""
    entries, skipped = read_dataset_entries(store)
    assert not skipped
    (entry,) = (e for e in entries if e.dataset_id == classifier.dataset_id)
    return entry


def _lines(echoed):
    return '\n'.join(echoed)


@fixture
def trained(tempdir):
    """A curated dataset, and the model trained on it and on another one: one mock dataset
    has too few clusters for the model to tell the groups apart."""
    params_path = _dataset(tempdir)
    twin = _dataset(tempdir, 'twin', shift=1)
    classifier = classifier_train(
        [params_path, twin], config_dir=tempdir / 'config', echo=lambda s: 0
    )
    assert classifier is not None
    return params_path


# ------------------------------------------------------------------------------
# Headless extraction and commands
# ------------------------------------------------------------------------------


def test_spikes_per_cluster():
    spike_clusters = np.array([3, 1, 3, 7, 1, 3])
    clusters = spikes_per_cluster(spike_clusters)
    assert list(clusters) == [1, 3, 7]
    assert list(clusters[1]) == [1, 4]
    assert list(clusters[3]) == [0, 2, 5]
    assert list(clusters[7]) == [3]


def test_extract_dataset_entry_writes_nothing(tempdir):
    params_path = _dataset(tempdir)
    path = params_path.parent
    cluster_ids = np.unique(np.load(path / 'spike_clusters.npy'))
    groups = _groups(np.load(path / 'spike_clusters.npy'))
    # Sorter labels, and two groups accepted in bulk of which one was changed afterwards.
    good, mua = (
        (c for c in groups if groups[c] == 'good'),
        (c for c in groups if groups[c] == 'mua'),
    )
    accepted, changed = next(good), next(mua)
    write_tsv(
        path / 'cluster_KSLabel.tsv',
        [{'cluster_id': c, 'KSLabel': 'good'} for c in map(int, cluster_ids)],
        first_field='cluster_id',
    )
    write_tsv(
        path / f'cluster_{BULK_ACCEPTED_FIELD}.tsv',
        [
            {'cluster_id': accepted, BULK_ACCEPTED_FIELD: 'good'},
            {'cluster_id': changed, BULK_ACCEPTED_FIELD: 'good'},
        ],
        first_field='cluster_id',
    )
    before = _snapshot(path)
    assert 'whitening_mat_inv.npy' not in before

    entry, report = extract_dataset_entry(params_path)

    # Reading a dataset for training changes nothing in its directory.
    assert _snapshot(path) == before
    assert not (path / '.phy').exists()
    assert not (path / 'phy.log').exists()

    assert list(entry.cluster_ids) == sorted(groups)
    assert list(entry.labels) == [groups[c] for c in sorted(groups)]
    assert set(entry.sorter_labels) == {'good'}
    assert list(entry.cluster_ids[entry.bulk_accepted]) == [accepted]
    assert np.all(entry.suggestions == '')
    assert entry.metadata['source'] == 'classifier-train'
    assert entry.metadata['description']['sample_rate'] == 25000.0
    assert np.all(np.isfinite(entry.W))

    assert report['n_clusters'] == len(cluster_ids)
    assert report['groups'] == _count(groups)
    assert report['no_group'] == len(cluster_ids) - len(groups)
    assert report['sorter_labels_compared'] == len(groups)
    assert report['same_as_sorter_label'] == report['groups']['good']
    assert not report['has_curation_history']
    assert not report['looks_uncurated']

    # The unverified bulk acceptance is not a training row.
    data = training_set([entry])
    assert len(data.y) == len(groups) - 1


def test_extract_dataset_entry_closes_the_raw_data(tempdir, monkeypatch):
    # An open raw data file cannot be moved or deleted on Windows.
    load = classifier_module._load_model_read_only
    mmaps = []

    def load_and_keep(*args, **kwargs):
        model = load(*args, **kwargs)
        mmaps.append(list(model.traces._mmaps))
        return model

    monkeypatch.setattr(classifier_module, '_load_model_read_only', load_and_keep)
    params_path = _dataset(tempdir)
    entry, _ = extract_dataset_entry(params_path)
    assert entry is not None

    # Also when the dataset gives no entry.
    (params_path.parent / 'cluster_group.tsv').unlink()
    entry, _ = extract_dataset_entry(params_path)
    assert entry is None

    assert len(mmaps) == 2
    for arrays in mmaps:
        assert arrays
        assert all(arr._mmap.closed for arr in arrays)


def test_extract_dataset_entry_skips_datasets_never_opened(tempdir):
    # Without `spike_clusters.npy`, phylib would create it from the templates.
    params_path = _dataset(tempdir, param='misc')
    before = _snapshot(params_path.parent)
    entry, report = extract_dataset_entry(params_path)
    assert entry is None
    assert 'never opened' in report['skipped']
    assert _snapshot(params_path.parent) == before


def test_extract_dataset_entry_without_groups(tempdir):
    params_path = _dataset(tempdir, groups=False)
    (params_path.parent / 'cluster_group.tsv').unlink()
    entry, report = extract_dataset_entry(params_path)
    assert entry is None
    assert report['skipped'] == 'no cluster has a good, mua or noise group'


def test_classifier_train_warns_about_sorter_groups(tempdir):
    # The groups are the sorter's labels, as Kilosort writes them: nothing shows a curation.
    params_path = _dataset(tempdir, groups=False)
    path = params_path.parent
    cluster_ids = np.unique(np.load(path / 'spike_clusters.npy'))
    labels = {int(c): ('good', 'mua')[int(c) % 2] for c in cluster_ids}
    for name in ('group', 'KSLabel'):
        write_tsv(
            path / f'cluster_{name}.tsv',
            [{'cluster_id': c, name: label} for c, label in labels.items()],
            first_field='cluster_id',
        )
    echoed = []
    classifier_train([params_path], config_dir=tempdir / 'config', echo=echoed.append)
    text = _lines(echoed)
    assert 'WARNING: every group equals the sorter label' in text
    assert f'{len(labels)} of {len(labels)} groups equal to KSLabel' in text

    # A curation history is evidence that a person saved the dataset.
    (path / 'phy_curation_history.jsonl').write_text('{}\n')
    echoed = []
    classifier_train([params_path], config_dir=tempdir / 'config', echo=echoed.append)
    assert 'WARNING' not in _lines(echoed)
    assert 'curation history present' in _lines(echoed)


def test_classifier_commands(tempdir):
    config_dir = tempdir / 'config'
    store = store_dir(config_dir)
    first = _dataset(tempdir, 'first')
    second = _dataset(tempdir, 'second', shift=1)
    unopened = _dataset(tempdir, 'unopened', param='misc')

    echoed = []
    classifier_status(config_dir=config_dir, echo=echoed.append)
    assert 'Training data: 0 clusters from 0 datasets' in _lines(echoed)
    assert 'Model: none' in _lines(echoed)

    # Too few clusters: the training data are kept, no model is made.
    echoed = []
    assert classifier_train([], config_dir=config_dir, echo=echoed.append) is None
    assert 'No model trained' in _lines(echoed)

    echoed = []
    classifier = classifier_train(
        [first, second, unopened], config_dir=config_dir, echo=echoed.append
    )
    text = _lines(echoed)
    assert f'{unopened}: skipped' in text
    counts = _count(_groups(np.load(first.parent / 'spike_clusters.npy')))
    assert sum(counts.values()) == 46
    assert (
        'Training data: 92 clusters from 2 datasets '
        f'({2 * counts["good"]} good, {2 * counts["mua"]} mua, {2 * counts["noise"]} noise).'
    ) in text
    assert f'Trained model {classifier.model_id} (hgb;' in text
    assert classifier.metadata['calibration'] == 'sigmoid, held out by dataset'
    assert model_status(store) is None

    # Training again with the same datasets replaces their entries and gives the same model.
    again = classifier_train([first], config_dir=config_dir, echo=lambda s: 0)
    assert again.model_id == classifier.model_id
    assert len(read_dataset_entries(store)[0]) == 2

    # Settings are kept for the later trainings, including those that follow a save.
    other = classifier_train(
        config_dir=config_dir, backend='logreg', feature_groups=('shape',), echo=lambda s: 0
    )
    assert other.metadata['backend'] == 'logreg'
    assert other.metadata['feature_groups'] == ['shape']
    assert refit_from_store(store) is None  # up to date
    with raises(ValueError):
        classifier_train(config_dir=config_dir, backend='unknown', echo=lambda s: 0)

    echoed = []
    classifier_status(config_dir=config_dir, echo=echoed.append)
    text = _lines(echoed)
    assert 'Training data: 92 clusters from 2 datasets' in text
    assert str(first.parent.resolve()) in text
    assert 'Settings: logreg; features: shape.' in text
    assert f'Model {other.model_id}' in text
    assert 'Model status: up to date.' in text

    echoed = []
    output = tempdir / 'benchmark.json'
    report = classifier_benchmark(config_dir=config_dir, output=output, echo=echoed.append)
    assert report['n_clusters'] == 92
    assert report['n_datasets'] == 2
    assert 'majority class' in report['baselines']
    assert len(report['datasets']) == 2
    assert json.loads(output.read_text())['n_clusters'] == 92
    assert '92 labelled clusters from 2 datasets' in _lines(echoed)


def _tree(tempdir):
    """A directory of datasets: two curated ones, at different depths, and what a search
    must leave alone."""
    root = tempdir / 'data'
    (root / 'mouse1').mkdir(parents=True)
    (root / 'mouse2' / 'probe0').mkdir(parents=True)
    (root / '.hidden').mkdir()
    (root / 'scripts').mkdir()
    first = _dataset(root / 'mouse1', 'session1')
    second = _dataset(root / 'mouse2' / 'probe0', 'session2', shift=1)
    unopened = _dataset(root / 'mouse2', 'unopened', param='misc')
    hidden = _dataset(root / '.hidden', 'session3', shift=3)
    # Not a dataset: a file of this name is not opened, let alone executed.
    stray = root / 'scripts' / 'params.py'
    stray.write_text("raise RuntimeError('executed')\n")
    return root, first, second, unopened, hidden, stray


def test_find_params_paths(tempdir):
    root, first, second, unopened, hidden, stray = _tree(tempdir)
    echoed = []
    found = find_params_paths([root], recursive=True, echo=echoed.append)
    assert found == [first, second, unopened, stray]
    assert hidden not in found
    assert echoed == [f'Found 4 params.py files under {root}.']

    # Files are taken as they are, and a dataset named twice is taken once.
    assert find_params_paths([second, first]) == [second, first]
    assert find_params_paths([hidden, root, first], recursive=True) == [hidden, *found]

    with raises(ValueError) as e:
        find_params_paths([first, root])
    assert 'is a directory' in str(e.value)
    assert '--recursive' in str(e.value)
    (tempdir / 'empty').mkdir()
    with raises(ValueError) as e:
        find_params_paths([tempdir / 'empty'], recursive=True)
    assert str(e.value) == f'No params.py file under {tempdir / "empty"}.'
    assert find_params_paths([]) == []


def test_classifier_train_recursive(tempdir):
    root, first, second, unopened, hidden, stray = _tree(tempdir)
    config_dir = tempdir / 'config'
    store = store_dir(config_dir)
    before = _snapshot(root)

    # A directory is not searched unless asked, and then nothing is written.
    with raises(ValueError):
        classifier_train([root], config_dir=config_dir, backend='logreg', echo=lambda s: 0)
    assert not store.exists()

    echoed = []
    classifier = classifier_train(
        [root], config_dir=config_dir, recursive=True, echo=echoed.append
    )
    text = _lines(echoed)
    assert classifier is not None
    assert f'Found 4 params.py files under {root}.' in text
    assert f'{unopened}: skipped' in text
    assert f'{stray}: skipped' in text
    assert '2 datasets added or replaced, 2 skipped, 0 could not be read.' in text
    assert 'Training data: 92 clusters from 2 datasets' in text
    entries, _ = read_dataset_entries(store)
    assert sorted(entry.metadata['dataset_path'] for entry in entries) == sorted(
        str(p.parent.resolve()) for p in (first, second)
    )
    # The search and the training leave the datasets as they are.
    assert _snapshot(root) == before


def test_classifier_train_reports_datasets_that_cannot_be_read(tempdir):
    root, first, second, _, _, _ = _tree(tempdir)
    config_dir = tempdir / 'config'
    # A dataset with a damaged file.
    (second.parent / 'spike_templates.npy').write_bytes(b'not an array')
    echoed = []
    classifier = classifier_train([first, second], config_dir=config_dir, echo=echoed.append)
    text = _lines(echoed)
    assert f'{second}: NOT READ (' in text
    assert '1 datasets added or replaced, 0 skipped, 1 could not be read.' in text
    assert 'Not read, and so not in the training data' in text
    # The dataset that can be read is used.
    assert 'Training data: 46 clusters from 1 datasets' in text
    assert classifier is not None
    entries, _ = read_dataset_entries(store_dir(config_dir))
    assert [entry.metadata['dataset_path'] for entry in entries] == [str(first.parent.resolve())]


def test_classifier_benchmark_needs_two_datasets(tempdir):
    classifier_train([_dataset(tempdir)], config_dir=tempdir / 'config', echo=lambda s: 0)
    with raises(ValueError) as e:
        classifier_benchmark(config_dir=tempdir / 'config', echo=lambda s: 0)
    assert 'at least two datasets' in str(e.value)


def test_cli(tempdir, monkeypatch):
    store = store_dir(tempdir / 'config')
    monkeypatch.setattr(classifier_module, 'store_dir', lambda config_dir=None: store)
    first = _dataset(tempdir, 'first')
    second = _dataset(tempdir, 'second', shift=1)
    before = _snapshot(first.parent)

    def run(*args, exit_code=0):
        result = CliRunner().invoke(phycli, [str(arg) for arg in args])
        assert result.exit_code == exit_code, result.output
        return result.output

    assert 'Model: none' in run('classifier-status')
    output = run('classifier-benchmark', exit_code=1)
    assert 'Error: ' in output

    output = run('classifier-train', first, second, '--feature-groups', 'shape, scalar')
    assert 'Training data: 92 clusters from 2 datasets' in output
    assert 'features: shape, scalar' in output
    assert _snapshot(first.parent) == before
    assert model_status(store) is None

    # The settings are kept when the model is trained again.
    output = run('classifier-train', '--backend', 'logreg')
    assert '(logreg; features: shape, scalar;' in output
    output = run('classifier-status')
    assert 'Settings: logreg; features: shape, scalar.' in output
    assert 'Model status: up to date.' in output

    report_path = tempdir / 'report.json'
    output = run('classifier-benchmark', '--output', report_path)
    assert '92 labelled clusters from 2 datasets' in output
    assert json.loads(report_path.read_text())['n_datasets'] == 2

    # Every dataset below a directory.
    output = run('classifier-train', tempdir, exit_code=1)
    assert 'is a directory' in output
    output = run('classifier-train', '--recursive', tempdir)
    assert f'Found 2 params.py files under {tempdir}.' in output
    assert '2 datasets added or replaced, 0 skipped, 0 could not be read.' in output
    assert _snapshot(first.parent) == before

    # Invalid settings change nothing.
    output = run('classifier-train', '--feature-groups', 'shape,unknown', exit_code=1)
    assert 'unknown: unknown' in output
    run('classifier-train', '--backend', 'cnn', exit_code=2)
    run('classifier-train', tempdir / 'missing' / 'params.py', exit_code=2)
    assert 'Settings: logreg; features: shape, scalar.' in run('classifier-status')


def test_cli_without_sklearn(tempdir, monkeypatch):
    store = store_dir(tempdir / 'config')
    monkeypatch.setattr(classifier_module, 'store_dir', lambda config_dir=None: store)
    monkeypatch.setitem(sys.modules, 'sklearn', None)
    result = CliRunner().invoke(phycli, ['classifier-train'])
    assert result.exit_code == 1
    assert 'phy[classifier]' in result.output
    result = CliRunner().invoke(phycli, ['classifier-status'])
    assert result.exit_code == 0, result.output


# ------------------------------------------------------------------------------
# When the classifier is not used
# ------------------------------------------------------------------------------


def _assert_not_used(session):
    assert session.classifier is None
    supervisor = session.supervisor
    assert SUGGESTION_COLUMN not in supervisor.columns
    assert CONFIDENCE_COLUMN not in supervisor.columns
    cluster_id = int(supervisor.clustering.cluster_ids[0])
    group = supervisor.cluster_meta.get('group', cluster_id)
    supervisor.select([cluster_id])
    supervisor.block()
    assert supervisor.get_label_suggestion(cluster_id) is None
    supervisor.actions.accept_suggestion()
    supervisor.block()
    supervisor.actions.accept_suggestions_above(0.5)
    supervisor.block()
    assert supervisor.cluster_meta.get('group', cluster_id) == group
    assert not supervisor.is_dirty()


def test_controller_without_model(qtbot, tempdir, caplog):
    params_path = _dataset(tempdir)
    with (
        caplog.at_level(logging.INFO, logger='phy.apps.base'),
        _Session(tempdir, params_path) as session,
    ):
        _assert_not_used(session)
        assert 'Unit classifier' not in caplog.text
        # Saving does not start a training data directory.
        session.supervisor.move('good', [0])
        session.supervisor.block()
        session.supervisor.save()
    assert not store_dir(tempdir / 'config').exists()


def test_controller_without_sklearn(qtbot, trained, tempdir, monkeypatch):
    monkeypatch.setitem(sys.modules, 'sklearn', None)
    session, reason = load_unit_classifier_session(
        get_template_model(trained), config_dir=tempdir / 'config'
    )
    assert session is None
    assert 'phy[classifier]' in reason
    with _Session(tempdir, trained) as session:
        _assert_not_used(session)


def get_template_model(params_path):
    """A stand-in for a model: only its metadata are read before scikit-learn is needed."""

    class Model:
        metadata = {}

    return Model()


def test_controller_with_model_of_other_recordings(qtbot, tempdir, caplog):
    # A model trained at another sampling rate.
    store = store_dir(tempdir / 'config')
    write_dataset_entry(store, _entry())
    fit_from_store(store)
    params_path = _dataset(tempdir)
    with (
        caplog.at_level(logging.WARNING, logger='phy.apps.base'),
        _Session(tempdir, params_path) as session,
    ):
        _assert_not_used(session)
    assert 'Unit classifier not used: this dataset (sampling rate 25000.0' in caplog.text


def test_controller_with_column_of_the_same_name(qtbot, trained, tempdir):
    write_tsv(
        trained.parent / f'cluster_{SUGGESTION_COLUMN}.tsv',
        [{'cluster_id': 2, SUGGESTION_COLUMN: 'mine'}],
        first_field='cluster_id',
    )
    with _Session(tempdir, trained) as session:
        # The column of the dataset is kept as it is.
        supervisor = session.supervisor
        assert session.classifier is None
        assert CONFIDENCE_COLUMN not in supervisor.columns
        assert supervisor.cluster_meta.get(SUGGESTION_COLUMN, 2) == 'mine'
        assert session.row(2)[SUGGESTION_COLUMN] == 'mine'
        assert supervisor.get_label_suggestion(2) is None


def test_controller_with_metric_of_the_same_name(qtbot, trained, tempdir, caplog):
    # A plugin's metric keeps its column.
    class Controller(TemplateController):
        def _set_cluster_metrics(self):
            super()._set_cluster_metrics()
            self.cluster_metrics[CONFIDENCE_COLUMN] = lambda cluster_id: 7

    with caplog.at_level(logging.WARNING, logger='phy.apps.base'):
        controller = Controller(
            config_dir=tempdir / 'config',
            clear_cache=True,
            clear_state=True,
            enable_threading=False,
            **get_template_params(trained),
        )
    try:
        assert f'there is already a column named `{CONFIDENCE_COLUMN}`' in caplog.text
        assert controller.unit_classifier is None
        assert SUGGESTION_COLUMN not in controller.cluster_metrics
        assert controller.cluster_metrics[CONFIDENCE_COLUMN](0) == 7
        assert controller.supervisor.label_suggestions is None
    finally:
        controller.close()


def test_controller_with_unreadable_model(qtbot, trained, tempdir, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise RuntimeError('broken model')

    monkeypatch.setattr('phy.apps.base.load_unit_classifier_session', fail)
    with (
        caplog.at_level(logging.WARNING, logger='phy.apps.base'),
        _Session(tempdir, trained) as session,
    ):
        _assert_not_used(session)
    assert 'Unit classifier disabled: broken model' in caplog.text


def test_controller_classifier_is_opt_in_per_application(qtbot, trained, tempdir):
    class Controller(TemplateController):
        enable_unit_classifier = False

    controller = Controller(
        config_dir=tempdir / 'config',
        clear_cache=True,
        clear_state=True,
        enable_threading=False,
        **get_template_params(trained),
    )
    try:
        assert controller.unit_classifier is None
        assert SUGGESTION_COLUMN not in controller.cluster_metrics
    finally:
        controller.close()


# ------------------------------------------------------------------------------
# Suggestions in a curation session
# ------------------------------------------------------------------------------


def test_controller_suggestions(qtbot, trained, tempdir):
    with _Session(tempdir, trained) as session:
        supervisor = session.supervisor
        assert session.classifier is not None
        columns = supervisor.columns
        assert columns.index(CONFIDENCE_COLUMN) == columns.index(SUGGESTION_COLUMN) + 1
        assert BULK_ACCEPTED_FIELD not in columns

        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        for cluster_id in cluster_ids:
            group, confidence = supervisor.get_label_suggestion(cluster_id)
            assert group in CLASSES
            assert 1 / 3 < confidence <= 1
            row = session.row(cluster_id)
            assert row[SUGGESTION_COLUMN] == group
            assert row[CONFIDENCE_COLUMN] == round(confidence, 3)

        # The groups on disk are not changed by the suggestions.
        groups = _groups(supervisor.clustering.spike_clusters)
        for cluster_id in cluster_ids:
            assert supervisor.cluster_meta.get('group', cluster_id) == groups.get(cluster_id)
        assert not supervisor.is_dirty()


def test_controller_accept_suggestion(qtbot, trained, tempdir):
    with _Session(tempdir, trained) as session:
        supervisor = session.supervisor
        meta = supervisor.cluster_meta
        groups = _groups(supervisor.clustering.spike_clusters)
        cluster_id = next(int(c) for c in supervisor.clustering.cluster_ids if c not in groups)
        suggested = supervisor.get_label_suggestion(cluster_id)[0]

        supervisor.select([cluster_id])
        supervisor.block()
        supervisor.actions.accept_suggestion()
        supervisor.block()
        assert meta.get('group', cluster_id) == suggested
        assert session.row(cluster_id)['group'] == suggested
        assert supervisor.is_dirty()

        supervisor.undo()
        supervisor.block()
        assert meta.get('group', cluster_id) is None
        supervisor.redo()
        supervisor.block()
        assert meta.get('group', cluster_id) == suggested

        # A chosen cluster gets its suggestion whatever its group.
        other = next(group for group in CLASSES if group != suggested)
        supervisor.move(other, [cluster_id])
        supervisor.block()
        assert meta.get('group', cluster_id) == other
        supervisor.accept_suggestion([cluster_id])
        supervisor.block()
        assert meta.get('group', cluster_id) == suggested


def test_controller_bulk_accept_and_save(qtbot, trained, tempdir):
    path = trained.parent
    store = store_dir(tempdir / 'config')
    with _Session(tempdir, trained) as session:
        supervisor = session.supervisor
        meta = supervisor.cluster_meta
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        groups = _groups(supervisor.clustering.spike_clusters)
        unsorted = [c for c in cluster_ids if c not in groups]
        suggestions = {c: supervisor.get_label_suggestion(c) for c in cluster_ids}
        threshold = float(np.median([suggestions[c][1] for c in unsorted]))
        expected = {c: suggestions[c][0] for c in unsorted if suggestions[c][1] >= threshold}
        assert 0 < len(expected) < len(unsorted)

        supervisor.actions.accept_suggestions_above(threshold)
        supervisor.block()
        for cluster_id in cluster_ids:
            # Clusters that had a group keep it.
            group = expected.get(cluster_id, groups.get(cluster_id))
            assert meta.get('group', cluster_id) == group
            assert meta.get(BULK_ACCEPTED_FIELD, cluster_id) == expected.get(cluster_id)
        assert BULK_ACCEPTED_FIELD in supervisor.columns

        # The filters given in the documentation.
        cluster_view = supervisor.cluster_view
        cluster_view.filter(f'group != None && {BULK_ACCEPTED_FIELD} == group')
        assert sorted(cluster_view.get_ids()) == sorted(expected)
        cluster_view.filter(f"group == None && {SUGGESTION_COLUMN} == 'mua'")
        assert sorted(cluster_view.get_ids()) == [
            c for c in unsorted if c not in expected and suggestions[c][0] == 'mua'
        ]
        cluster_view.filter(f'{CONFIDENCE_COLUMN} >= {threshold}')
        assert set(expected) <= set(cluster_view.get_ids())
        cluster_view.filter('')

        # One undo step.
        supervisor.undo()
        supervisor.block()
        for cluster_id in cluster_ids:
            assert meta.get('group', cluster_id) == groups.get(cluster_id)
            assert meta.get(BULK_ACCEPTED_FIELD, cluster_id) is None
        supervisor.redo()
        supervisor.block()

        # A person verifies one of them, and changes another.
        verified, changed = list(expected)[:2]
        supervisor.select([verified])
        supervisor.block()
        supervisor.actions.accept_suggestion()
        supervisor.block()
        assert meta.get(BULK_ACCEPTED_FIELD, verified) is None
        other = next(group for group in CLASSES if group != expected[changed])
        supervisor.move(other, [changed])
        supervisor.block()
        assert meta.get(BULK_ACCEPTED_FIELD, changed) == expected[changed]

        supervisor.save()
        classifier = session.classifier

    # Decisions, unverified acceptances and suggestions are separate files.
    saved_groups = {int(c): group for c, group in _read_column(path, 'group').items()}
    assert saved_groups == {**groups, **expected, changed: other}
    saved_accepted = _read_column(path, BULK_ACCEPTED_FIELD)
    assert saved_accepted == {c: group for c, group in expected.items() if c != verified}
    assert not (path / f'cluster_{SUGGESTION_COLUMN}.tsv').exists()
    assert not (path / f'cluster_{CONFIDENCE_COLUMN}.tsv').exists()
    info = {int(row['cluster_id']): row for row in read_tsv(path / 'cluster_info.tsv')}
    for cluster_id in cluster_ids:
        assert info[cluster_id][SUGGESTION_COLUMN] == suggestions[cluster_id][0]
        assert float(info[cluster_id][CONFIDENCE_COLUMN]) == round(suggestions[cluster_id][1], 3)

    # The training data hold every cluster with a group, and mark the unverified ones.
    entry = _stored_entry(store, classifier)
    assert entry.metadata['source'] == 'curation session'
    assert list(entry.cluster_ids) == sorted(saved_groups)
    unverified = set(expected) - {verified, changed}
    assert set(entry.cluster_ids[entry.bulk_accepted]) == unverified
    data = training_set([entry])
    assert len(data.y) == len(saved_groups) - len(unverified)
    # A group that differs from the suggestion counts more.
    row = list(entry.cluster_ids[entry.trainable]).index(changed)
    assert data.sample_weight[row] == CORRECTION_WEIGHT

    # The next session shows which groups are still unverified.
    with _Session(tempdir, trained, clear_cache=False) as session:
        supervisor = session.supervisor
        assert BULK_ACCEPTED_FIELD in supervisor.columns
        for cluster_id in unverified:
            assert supervisor.cluster_meta.get(BULK_ACCEPTED_FIELD, cluster_id) == (
                supervisor.cluster_meta.get('group', cluster_id)
            )


def test_controller_unclassify_all_and_accept_predictions(qtbot, trained, tempdir):
    """The toolbar buttons, with predictions that are computed while the dialog is open."""
    with _Session(tempdir, trained) as session:
        supervisor, classifier = session.supervisor, session.classifier
        meta = supervisor.cluster_meta
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        before = {c: meta.get('group', c) for c in cluster_ids}
        predictions = {c: supervisor.get_label_suggestion(c) for c in cluster_ids}
        threshold = round(float(np.median([p[1] for p in predictions.values()])), 2)
        expected = {c: group for c, (group, p) in predictions.items() if p >= threshold}
        assert 0 < len(expected) < len(cluster_ids)
        supervisor.actions.get('unclassify_all').trigger()
        supervisor.block()
        assert {meta.get('group', c) for c in cluster_ids} <= {None, 'unsorted'}

        # Compute every prediction again, between GUI events.
        classifier.synchronous = False
        classifier._suggestions.clear()
        supervisor.actions.get('accept_predictions').trigger()
        dialog = supervisor._accept_predictions_dialog
        assert f'{len(cluster_ids)} units still waiting' in dialog.note.text()
        dialog.set_threshold(threshold)
        counts = {
            group: str(sum(value == group for value in expected.values())) for group in CLASSES
        }
        qtbot.waitUntil(
            lambda: {g: dialog.count_labels[g][0].text() for g in CLASSES} == counts,
            timeout=60000,
        )
        qtbot.waitUntil(lambda: 'waiting' not in dialog.note.text())

        dialog.apply_button.click()
        supervisor.block()
        accepted = {
            c: meta.get('group', c) for c in cluster_ids if meta.get('group', c) in CLASSES
        }
        assert accepted == expected

        # Two undo steps: the predictions, then the groups that were taken away.
        supervisor.actions.undo()
        supervisor.block()
        assert {meta.get('group', c) for c in cluster_ids} <= {None, 'unsorted'}
        supervisor.actions.undo()
        supervisor.block()
        assert {c: meta.get('group', c) for c in cluster_ids} == before


def _read_column(path, name):
    return {
        int(row['cluster_id']): row[name]
        for row in read_tsv(path / f'cluster_{name}.tsv')
        if row.get(name) not in (None, '')
    }


def test_controller_suggestions_of_new_clusters(qtbot, trained, tempdir):
    with _Session(tempdir, trained) as session:
        supervisor = session.supervisor
        counts = {int(c): supervisor.n_spikes(c) for c in supervisor.clustering.cluster_ids}
        a, b = sorted(counts, key=counts.get)[-2:]
        supervisor.select([a, b])
        supervisor.block()
        supervisor.actions.merge()
        supervisor.block()
        merged = int(supervisor.clustering.cluster_ids[-1])
        assert merged not in counts
        group, confidence = supervisor.get_label_suggestion(merged)
        assert session.row(merged)[SUGGESTION_COLUMN] == group
        # The features of the merged cluster come from its own spikes.
        digest = session.classifier._features[merged][0]
        assert digest not in (
            session.classifier._features[a][0],
            session.classifier._features[b][0],
        )

        supervisor.undo()
        supervisor.block()
        assert session.row(merged) is None
        assert session.row(a)[SUGGESTION_COLUMN] == supervisor.get_label_suggestion(a)[0]


def _wait_for_training():
    for thread in threading.enumerate():
        if thread.name == 'phy-unit-classifier':
            thread.join()


def test_controller_suggestions_computed_between_gui_events(qtbot, trained, tempdir):
    store = store_dir(tempdir / 'config')
    controller = _controller(tempdir, trained)
    classifier = controller.unit_classifier
    classifier.synchronous = False
    # The computation waits while the GUI is in the middle of an action.
    is_gui_busy = classifier._is_gui_busy
    classifier._is_gui_busy = lambda: True
    gui = controller.create_gui(do_prompt_save=False)
    try:
        supervisor = controller.supervisor
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        groups = _groups(supervisor.clustering.spike_clusters)
        unsorted = [c for c in cluster_ids if c not in groups]
        # Nothing is computed while the table is built.
        assert not classifier._suggestions
        assert sorted(classifier._pending) == cluster_ids
        assert supervisor.get_label_suggestion(cluster_ids[0]) is None
        assert not supervisor.has_label_suggestion_result(cluster_ids[0])
        # The noise rules do not take a cluster that may be predicted good.
        rule = default_noise_rule('few_spikes', direction='above', threshold=1)
        assert supervisor.apply_noise_rules([rule], skip_predicted_good=True) is None
        assert 'Nothing changed' in gui.status_message

        # Saving at this point keeps the training entry for when the features are there.
        supervisor.move('good', [unsorted[0]])
        supervisor.block()
        supervisor.save()
        _wait_for_training()
        entry = _stored_entry(store, classifier)
        assert entry.metadata['source'] == 'curation session'
        # The rows that the store had are kept; the cluster without features is not added.
        assert sorted(entry.cluster_ids) == sorted(groups)
        assert classifier._entry_pending
        # A later change that is not saved does not reach the training data.
        supervisor.move('noise', [unsorted[1]])
        supervisor.block()
        assert not classifier._suggestions
        classifier._is_gui_busy = is_gui_busy

        qtbot.waitUntil(
            lambda: not classifier._pending and not classifier._scheduled, timeout=120000
        )
        _wait_for_training()
        model = supervisor.cluster_view._model
        for cluster_id in cluster_ids:
            group, confidence = supervisor.get_label_suggestion(cluster_id)
            assert supervisor.has_label_suggestion_result(cluster_id)
            assert model.row_by_id(cluster_id)[SUGGESTION_COLUMN] == group
            assert model.row_by_id(cluster_id)[CONFIDENCE_COLUMN] == round(confidence, 3)
        entry = _stored_entry(store, classifier)
        assert sorted(entry.cluster_ids) == sorted([*groups, unsorted[0]])
        assert not classifier._entry_pending
        # Closing the GUI stops the computation that was asked for.
        classifier._is_gui_busy = lambda: True
        supervisor.select(cluster_ids[:2])
        supervisor.block()
        supervisor.actions.merge()
        supervisor.block()
        merged = int(supervisor.clustering.cluster_ids[-1])
        assert classifier.suggestion(merged) is None
        assert classifier._pending == [merged]
        gui.close()
        assert not classifier._pending
    finally:
        gui.close()
        controller.close()
    # Closing the controller stops it for good.
    assert classifier.suggestion(cluster_ids[0]) is not None
    classifier._suggestions.clear()
    assert classifier.suggestion(cluster_ids[0]) is None
    assert not classifier._pending


def test_controller_failing_suggestions_disable_the_classifier(qtbot, trained, tempdir, caplog):
    controller = _controller(tempdir, trained)
    classifier = controller.unit_classifier
    classifier.synchronous = False

    def fail(spike_ids):
        raise RuntimeError('unreadable')

    classifier.source.features = fail
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with caplog.at_level(logging.WARNING, logger='phy.apps._classifier'):
            qtbot.waitUntil(lambda: classifier._closed, timeout=30000)
        assert 'Unit classifier disabled: could not compute suggestions.' in caplog.text
        assert not classifier._pending
        supervisor = controller.supervisor
        cluster_id = int(supervisor.clustering.cluster_ids[0])
        assert supervisor.get_label_suggestion(cluster_id) is None
        # Curation goes on.
        supervisor.move('noise', [cluster_id])
        supervisor.block()
        assert supervisor.cluster_meta.get('group', cluster_id) == 'noise'
    finally:
        gui.close()
        controller.close()


# ------------------------------------------------------------------------------
# Features
# ------------------------------------------------------------------------------


def test_features_are_the_same_in_a_session_and_headless(qtbot, trained, tempdir):
    entry, _ = extract_dataset_entry(trained)
    with _Session(tempdir, trained) as session:
        features = session.classifier._features
        assert len(entry.cluster_ids) > 40
        for row, cluster_id in enumerate(entry.cluster_ids):
            _, values, waveform = features[int(cluster_id)]
            assert np.array_equal(values, entry.X[row], equal_nan=True)
            assert np.array_equal(waveform, entry.W[row])


def test_features_do_not_depend_on_the_selection_or_the_raw_data_filter(qtbot, trained, tempdir):
    with _Session(tempdir, trained) as session:
        classifier, supervisor = session.classifier, session.supervisor
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        before = {c: classifier._features[c] for c in cluster_ids}
        suggestions = dict(classifier._suggestions)

        supervisor.select(cluster_ids[:3])
        supervisor.block()
        assert session.controller.raw_data_filter.next() != session.controller.raw_data_filter_name
        classifier._features.clear()
        classifier._suggestions.clear()

        for cluster_id in cluster_ids:
            assert classifier.suggestion(cluster_id) == suggestions[cluster_id]
            digest, values, waveform = classifier._features[cluster_id]
            assert digest == before[cluster_id][0]
            assert np.array_equal(values, before[cluster_id][1], equal_nan=True)
            assert np.array_equal(waveform, before[cluster_id][2])


def test_feature_cache(qtbot, trained, tempdir, monkeypatch):
    cache_path = trained.parent / '.phy' / 'unit_classifier' / 'features.npz'
    with _Session(tempdir, trained) as session:
        features = dict(session.classifier._features)
        suggestions = dict(session.classifier._suggestions)
        assert len(features) > 40
    assert cache_path.exists()

    # The features are read from the cache, not computed again.
    computed = []
    original = classifier_module.UnitFeatureSource.features

    def features_spy(self, spike_ids):
        computed.append(len(spike_ids))
        return original(self, spike_ids)

    monkeypatch.setattr(classifier_module.UnitFeatureSource, 'features', features_spy)
    with _Session(tempdir, trained, clear_cache=False) as session:
        assert not computed
        assert session.classifier._suggestions == suggestions
        for cluster_id, (digest, values, waveform) in features.items():
            cached = session.classifier._features[cluster_id]
            assert cached[0] == digest
            assert np.array_equal(cached[1], values, equal_nan=True)
            assert np.array_equal(cached[2], waveform)

    # A cache of other spikes is not used.
    with np.load(cache_path) as data:
        content = dict(data)
    key = json.loads(str(content['key']))
    key['dataset_id'] = '0' * 16
    content['key'] = np.array(json.dumps(key, sort_keys=True))
    np.savez(cache_path, **content)
    with _Session(tempdir, trained, clear_cache=False) as session:
        assert len(computed) == len(features)
        assert session.classifier._suggestions == suggestions

    # Neither is a damaged cache.
    cache_path.write_bytes(b'damaged')
    computed.clear()
    with _Session(tempdir, trained, clear_cache=False) as session:
        assert len(computed) == len(features)
        assert session.classifier._suggestions == suggestions


# ------------------------------------------------------------------------------
# Saving
# ------------------------------------------------------------------------------


def _curate(supervisor):
    """A merge and two moves."""
    counts = {int(c): supervisor.n_spikes(c) for c in supervisor.clustering.cluster_ids}
    a, b, c, d = sorted(counts, key=counts.get)[-4:]
    supervisor.select([a, b])
    supervisor.block()
    supervisor.actions.merge()
    supervisor.block()
    supervisor.move('good', [c])
    supervisor.block()
    supervisor.move('noise', [d])
    supervisor.block()


def test_save_writes_the_same_curation_with_and_without_classifier(qtbot, tempdir):
    with_classifier = _dataset(tempdir, 'with')
    without = _dataset(tempdir, 'without')
    classifier_train([with_classifier], config_dir=tempdir / 'config', echo=lambda s: 0)

    with _Session(tempdir, with_classifier) as session:
        assert session.classifier is not None
        _curate(session.supervisor)
        session.supervisor.save()
    with _Session(tempdir, without, config='other') as session:
        assert session.classifier is None
        _curate(session.supervisor)
        session.supervisor.save()

    for name in ('spike_clusters.npy', 'cluster_group.tsv'):
        a = (with_classifier.parent / name).read_bytes()
        assert a == (without.parent / name).read_bytes()
    assert not (with_classifier.parent / f'cluster_{BULK_ACCEPTED_FIELD}.tsv').exists()
    # The classifier only adds its two columns to the cluster information.
    rows = read_tsv(with_classifier.parent / 'cluster_info.tsv')
    for row, expected in zip(rows, read_tsv(without.parent / 'cluster_info.tsv')):
        row.pop(SUGGESTION_COLUMN), row.pop(CONFIDENCE_COLUMN)
        assert row == expected


def test_save_does_not_depend_on_the_classifier(qtbot, trained, tempdir, caplog):
    path = trained.parent
    with _Session(tempdir, trained) as session:
        supervisor = session.supervisor

        def fail():
            raise RuntimeError('disk full')

        session.classifier.save_training_entry = fail
        _curate(supervisor)
        spike_clusters = supervisor.clustering.spike_clusters.copy()
        with caplog.at_level(logging.WARNING, logger='phy.apps.base'):
            supervisor.save()
        assert 'could not add this dataset to the training data' in caplog.text
        assert not supervisor.is_dirty()

    assert np.array_equal(np.load(path / 'spike_clusters.npy'), spike_clusters)
    records = [
        json.loads(line) for line in (path / 'phy_curation_history.jsonl').read_text().splitlines()
    ]
    assert len(records) == 1


def test_save_adds_the_dataset_to_the_training_data(qtbot, trained, tempdir):
    config_dir = tempdir / 'config'
    store = store_dir(config_dir)
    model_id = read_classifier_metadata(store)['model_id']
    other = _dataset(tempdir, 'other', shift=2, groups=False)
    (other.parent / 'cluster_group.tsv').unlink()

    with _Session(tempdir, other) as session:
        supervisor = session.supervisor
        assert session.classifier.classifier.model_id == model_id
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        suggestions = {c: supervisor.get_label_suggestion(c) for c in cluster_ids}

        # Nothing has a group: saving adds no training row and trains no model.
        supervisor.move('unsorted', [cluster_ids[0]])
        supervisor.block()
        supervisor.save()
        entries, _ = read_dataset_entries(store)
        assert sorted(len(entry.cluster_ids) for entry in entries) == [0, 46, 46]
        assert read_classifier_metadata(store)['model_id'] == model_id

        # One suggestion accepted, one corrected.
        accepted, corrected = cluster_ids[1], cluster_ids[2]
        supervisor.select([accepted])
        supervisor.block()
        supervisor.actions.accept_suggestion()
        supervisor.block()
        correction = next(group for group in CLASSES if group != suggestions[corrected][0])
        supervisor.move(correction, [corrected])
        supervisor.block()
        supervisor.save()

        entries, _ = read_dataset_entries(store)
        entry = next(e for e in entries if e.dataset_id == session.classifier.dataset_id)
        assert list(entry.cluster_ids) == [accepted, corrected]
        assert list(entry.labels) == [suggestions[accepted][0], correction]
        assert list(entry.suggestions) == [suggestions[accepted][0], suggestions[corrected][0]]
        assert np.allclose(
            entry.confidences, [suggestions[accepted][1], suggestions[corrected][1]]
        )
        assert entry.metadata['model_id'] == model_id
        assert entry.metadata['dataset_path'] == str(other.parent.resolve())
        data = training_set(entries)
        assert len(data.y) == 94
        assert sorted(data.sample_weight)[-2:] == [1, CORRECTION_WEIGHT]

        # A new model was trained on both datasets...
        metadata = read_classifier_metadata(store)
        assert metadata['model_id'] != model_id
        assert sum(metadata['n_rows'].values()) == 94
        assert model_status(store) is None
        # ...and this session keeps the suggestions it showed.
        assert session.classifier.classifier.model_id == model_id
        assert {c: supervisor.get_label_suggestion(c) for c in cluster_ids} == suggestions

    # The next session uses the new model.
    with _Session(tempdir, other, clear_cache=False) as session:
        assert session.classifier.classifier.model_id == metadata['model_id']
