"""Regression tests: the loaders of unit matching, of the curation replay and of the classifier
training write nothing in a dataset, and need no write access to it."""

import gc
import stat

import numpy as np
from phylib.io.model import load_model
from phylib.io.tests.conftest import _make_dataset
from phylib.utils import Bunch
from pytest import fixture, mark, raises

from phy.cluster import _unit_match as um
from phy.cluster.tests.test_unit_match import _digest
from phy.cluster.tests.unit_match_data import label_all

from .. import _unit_match_report as report
from .._classifier import _load_model_read_only
from .._curation_replay import replay_dataset
from .._unit_match_gui import UnitMatchMixin

LOADERS = (um.read_model, _load_model_read_only)


@fixture
def dataset(tempdir):
    path = tempdir / 'day1'
    path.mkdir()
    params_path = _make_dataset(path, param='dense', has_spike_attributes=False)
    label_all(path)
    return params_path


@fixture
def nan_dataset(dataset):
    path = dataset.parent / 'templates.npy'
    templates = np.load(path)
    templates[3] = np.nan
    np.save(path, templates)
    return dataset


@mark.parametrize('load', LOADERS)
def test_loading_does_not_create_spike_clusters(dataset, load):
    (dataset.parent / 'spike_clusters.npy').unlink()
    before = _digest(dataset.parent)
    model = load(dataset)
    try:
        # The clusters are the templates, as when phylib creates the file.
        assert np.array_equal(model.spike_clusters, model.spike_templates)
        assert model.spike_clusters.dtype == np.int32
        assert not np.shares_memory(model.spike_clusters, model.spike_templates)
    finally:
        model.close()
    assert _digest(dataset.parent) == before


@mark.parametrize('load', LOADERS)
def test_loading_does_not_change_nan_templates(nan_dataset, load):
    before = _digest(nan_dataset.parent)
    model = load(nan_dataset)
    try:
        # Replaced by zeros in memory only.
        data = np.array(model.sparse_templates.data)
    finally:
        model.close()
    assert not data[3].any() and np.isfinite(data).all() and data[2].any()
    assert _digest(nan_dataset.parent) == before
    # The same values as phylib's model, which changes the file.
    model = load_model(nan_dataset)
    try:
        assert np.array_equal(model.sparse_templates.data, data)
    finally:
        model.close()


def test_replay_does_not_change_nan_templates(nan_dataset):
    before = _digest(nan_dataset.parent)
    record, _, skipped = replay_dataset(nan_dataset)
    assert record is not None and skipped is None
    assert _digest(nan_dataset.parent) == before


def test_match_read_only_files(dataset):
    """Files without write access are read like the others."""
    expected = um.load_session(dataset)
    files = [path for path in dataset.parent.iterdir() if path.is_file()]
    for path in files:
        path.chmod(stat.S_IREAD)
    try:
        session = um.load_session(dataset)
    finally:
        for path in files:
            path.chmod(stat.S_IREAD | stat.S_IWRITE)
    assert len(session) == len(expected) > 0
    assert session.n_without_template == 0


def test_missing_templates_are_reported(dataset):
    """A fully labelled session whose templates cannot be read is not said to have no good
    unit."""
    (dataset.parent / 'templates.npy').unlink()
    with raises(ValueError, match='has a template'):
        report.compute_matches([dataset, dataset])
    # Without any good unit, that is the reason.
    label_all(dataset.parent, group='mua')
    with raises(ValueError, match='No unit is labelled good'):
        report.compute_matches([dataset, dataset])


@mark.parametrize('groups', ['good', 'all'])
@mark.parametrize('missing', ['this session', 'the other session'])
def test_view_reports_missing_templates(dataset, tempdir, groups, missing):
    """The Unit Match view gives the same reason, whichever units are matched."""
    other = tempdir / 'day2'
    other.mkdir()
    other_params = _make_dataset(other, param='dense', has_spike_attributes=False)
    label_all(other)
    if missing == 'this session':
        (dataset.parent / 'templates.npy').unlink()
    else:
        (other / 'templates.npy').unlink()
    model = um.read_model(dataset)
    try:
        controller = Bunch(dir_path=dataset.parent, model=model)
        curation = (model.spike_clusters, model.metadata['group'])
        with raises(ValueError, match='has a template'):
            UnitMatchMixin._unit_match_sessions(
                controller, curation, other_params, um.MatchParams(), groups, lambda message: None
            )
    finally:
        model.close()
        # The traceback of the error keeps the models, whose raw data files Windows cannot
        # delete while they are mapped.
        del controller, model
        gc.collect()
