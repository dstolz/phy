"""The labels that phy saves are those of the next session, and a failed save changes nothing."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
import shutil

import numpy as np
from phylib.io.model import get_template_params, load_metadata
from phylib.io.tests.conftest import _make_dataset
from pytest import fixture, mark, raises

from phy.apps import _utils
from phy.apps._classifier import _load_model_read_only
from phy.apps._labdb_capture import folder_metadata
from phy.cluster import supervisor as supervisor_module
from phy.cluster._unit_match import read_model
from phy.gui.qt import mock_dialogs

from ..gui import TemplateController

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


@fixture
def dataset(tempdir):
    return _make_dataset(tempdir, param='dense', has_spike_attributes=False).parent


def _open(dataset, clear_cache=False):
    return TemplateController(
        config_dir=dataset / 'config',
        clear_cache=clear_cache,
        clear_state=True,
        enable_threading=False,
        **get_template_params(dataset / 'params.py'),
    )


def _labels(controller, field):
    labels = controller.supervisor.get_labels(field)
    return {c: value for c, value in labels.items() if value is not None}


def _set_labels(dataset, field, values):
    """Change labels in a session, and save."""
    controller = _open(dataset)
    try:
        for cluster_id, value in values.items():
            controller.supervisor.label(field, value, [cluster_id])
        controller.supervisor.save()
        return _labels(controller, field)
    finally:
        controller.close()


# ------------------------------------------------------------------------------
# Labels
# ------------------------------------------------------------------------------


def test_saved_label_of_a_file_with_several_columns(qtbot, dataset, caplog):
    """`cluster_metrics.tsv` has the columns `met1` and `met2`."""
    assert 'met1' in load_metadata(dataset / 'cluster_metrics.tsv')
    saved = _set_labels(dataset, 'met1', {2: 999.0, 7: 777.0})
    assert saved[2] == 999.0 and saved[7] == 777.0

    caplog.clear()
    controller = _open(dataset)
    try:
        assert _labels(controller, 'met1') == saved
        # The other column of the file is still read.
        assert _labels(controller, 'met2')
        messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        messages = [m for m in messages if 'cluster_metrics.tsv' in m]
        assert len(messages) == 1
        assert '`met1`' in messages[0] and 'cluster_met1.tsv' in messages[0]
        assert 'met2' not in messages[0]
    finally:
        controller.close()


@mark.parametrize('original', ['cluster_group.tsv', 'cluster_info.tsv'])
def test_saved_groups_win_over_a_backup(qtbot, dataset, original):
    _set_labels(dataset, 'group', {2: 'good', 3: 'good', 4: 'good'})
    backup = dataset / original.replace('.tsv', '_old.tsv')
    shutil.copy(dataset / original, backup)
    saved = _set_labels(dataset, 'group', {2: 'noise', 3: 'mua'})
    assert (saved[2], saved[3], saved[4]) == ('noise', 'mua', 'good')

    controller = _open(dataset)
    try:
        assert _labels(controller, 'group') == saved
        # The columns that phy computes do not become labels, and stay computed.
        fields = set(controller.supervisor.cluster_meta.fields)
        assert not fields & {'amp', 'ch', 'depth', 'fr', 'n_spikes', 'sh', 'rp'}
        assert controller.quality_metrics is not None
        controller.supervisor.save()
    finally:
        controller.close()
    assert not (dataset / 'cluster_depth.tsv').exists()
    groups = load_metadata(dataset / 'cluster_group.tsv')['group']
    assert (groups[2], groups[3], groups[4]) == ('noise', 'mua', 'good')

    # So do the other readers of a curated dataset.
    for load in (_load_model_read_only, read_model):
        model = load(dataset / 'params.py')
        assert model.metadata['group'] == groups
        model.close()
    assert folder_metadata(dataset)['group'] == groups


# ------------------------------------------------------------------------------
# Failed saves
# ------------------------------------------------------------------------------


def _contents(dataset):
    names = ('spike_clusters.npy', *(p.name for p in dataset.glob('cluster_*.tsv')))
    return {name: (dataset / name).read_bytes() for name in names}


@mark.parametrize('failing', ['cluster_met2.tsv', 'spike_clusters.npy'])
def test_failed_save_is_reported_and_keeps_all_files(qtbot, dataset, monkeypatch, failing):
    """A file cannot be replaced while another program has it open, on Windows."""
    from phylib.utils import _misc

    _set_labels(dataset, 'group', {2: 'good'})
    before = _contents(dataset)

    controller = _open(dataset)
    gui = controller.create_gui(do_prompt_save=False)
    supervisor = controller.supervisor
    messages = []
    monkeypatch.setattr(
        supervisor_module, 'message_box', lambda text, **kwargs: messages.append(text)
    )
    replace = _misc.os.replace

    def locked(source, target):
        if str(target).endswith(failing):
            raise PermissionError(13, 'Permission denied', str(target))
        return replace(source, target)

    try:
        supervisor.block()
        supervisor.merge([2, 3])
        supervisor.block()
        supervisor.label('new_label', 'hello', [4])
        supervisor.block()
        assert supervisor.is_dirty()

        with monkeypatch.context() as m:
            m.setattr(_misc.os, 'replace', locked)
            gui.file_actions.get('save').trigger()
        assert len(messages) == 1 and failing in messages[0]
        assert supervisor.is_dirty()
        assert gui.windowTitle().startswith('* ')
        assert gui.file_actions.get('save').isEnabled()
        assert _contents(dataset) == before
        assert not list((dataset / '.phy').glob('save_*'))

        # The same save works once the file is free.
        gui.file_actions.get('save').trigger()
        assert len(messages) == 1
        assert not supervisor.is_dirty()
        after = _contents(dataset)
        assert after['spike_clusters.npy'] != before['spike_clusters.npy']
        assert after['cluster_group.tsv'] != before['cluster_group.tsv']
        assert 'cluster_new_label.tsv' in after
    finally:
        with mock_dialogs('ok'):
            gui.close()
        controller.close()


def test_locked_export_does_not_undo_the_save(qtbot, dataset, monkeypatch):
    """`cluster_info.tsv` is only an export: the clusters and the labels are kept."""
    controller = _open(dataset)
    gui = controller.create_gui(do_prompt_save=False)
    messages = []
    monkeypatch.setattr(
        supervisor_module, 'message_box', lambda text, **kwargs: messages.append(text)
    )

    def locked():
        raise PermissionError(13, 'Permission denied', 'cluster_info.tsv')

    monkeypatch.setattr(controller, '_save_cluster_info', locked)
    try:
        controller.supervisor.block()
        controller.supervisor.label('group', 'noise', [2])
        controller.supervisor.block()
        gui.file_actions.get('save').trigger()
        assert len(messages) == 1 and 'cluster_info.tsv' in messages[0]
        assert controller.supervisor.is_dirty()
        assert load_metadata(dataset / 'cluster_group.tsv')['group'][2] == 'noise'
    finally:
        gui.close()
        controller.close()


@mark.parametrize(
    'name, value',
    [('bad\0name', 'x'), ('x' * 250, 'x'), ('note', '\u03b2')],
    ids=['character', 'length', 'encoding'],
)
def test_label_that_no_file_can_contain_does_not_block_the_save(
    qtbot, dataset, monkeypatch, name, value
):
    """Saving again does not help, and the whole session would be lost."""
    # As on Windows, where the text files are not in UTF-8.
    monkeypatch.setattr(_utils.locale, 'getpreferredencoding', lambda *args: 'ascii')
    controller = _open(dataset)
    gui = controller.create_gui(do_prompt_save=False)
    supervisor = controller.supervisor
    messages = []
    monkeypatch.setattr(
        supervisor_module, 'message_box', lambda text, **kwargs: messages.append(text)
    )
    before = _contents(dataset)
    try:
        supervisor.block()
        supervisor.merge([2, 3])
        supervisor.block()
        supervisor.label(name, value, [4])
        supervisor.block()
        supervisor.label('other', 'hello', [4])
        supervisor.block()
        gui.file_actions.get('save').trigger()
        assert len(messages) == 1 and f'the label `{name}` is not' in messages[0]
        assert supervisor.is_dirty()
        assert _contents(dataset)['spike_clusters.npy'] != before['spike_clusters.npy']
        assert load_metadata(dataset / 'cluster_other.tsv')['other'] == {4: 'hello'}

        # Without this label, nothing is left to report.
        supervisor.label(name, None, [4])
        supervisor.block()
        gui.file_actions.get('save').trigger()
        assert len(messages) == 1
        assert not supervisor.is_dirty()
    finally:
        gui.close()
        controller.close()


def test_metric_that_fails_does_not_block_the_save(qtbot, dataset):
    controller = _open(dataset)
    try:

        def fail(cluster_id):
            raise ValueError('no such metric')

        controller._sorter_metrics['broken'] = {}
        controller.cluster_metrics['broken'] = fail
        labels = {'group': {2: 'noise'}}
        spike_clusters = controller.supervisor.clustering.spike_clusters + 1
        with raises(OSError, match='`broken` is not.*no such metric'):
            controller.on_save_clustering(None, spike_clusters, {}, *labels.items())
        assert np.array_equal(np.load(dataset / 'spike_clusters.npy').ravel(), spike_clusters)
        assert load_metadata(dataset / 'cluster_group.tsv')['group'] == {2: 'noise'}
    finally:
        controller.close()


# ------------------------------------------------------------------------------
# Cache
# ------------------------------------------------------------------------------


def test_cache_is_dropped_when_the_channels_change(qtbot, tempdir, caplog):
    # Without `template_ind.npy`, the best channels of a cluster are on one shank.
    dataset = _make_dataset(tempdir, param='sparse', has_spike_attributes=False).parent
    assert not (dataset / 'template_ind.npy').exists()
    shanks = np.load(dataset / 'channel_shanks.npy')

    controller = _open(dataset, clear_cache=True)
    spikes_per_cluster = controller.supervisor.clustering.spikes_per_cluster
    cluster_id = int(max(spikes_per_cluster, key=lambda c: len(spikes_per_cluster[c])))
    best = [int(c) for c in controller.get_best_channels(cluster_id)]
    assert len(best) > 3
    controller.context.save('new_cluster_id', {'new_cluster_id': 1000})
    controller._get_features(cluster_id)
    controller.context.save_memcache()
    controller.supervisor.save()
    controller.close()
    (dataset / '.phy/other').mkdir()

    # Nothing changed, except what phy saved: the cache is used.
    controller = _open(dataset)
    memcache = controller.context._memcache
    assert any((cluster_id,) in cache for name, cache in memcache.items() if 'channels' in name)
    controller.close()
    assert list((dataset / '.phy').rglob('output.pkl'))

    # These three channels are now on a shank of their own.
    new = np.zeros_like(shanks.ravel())
    new[best[:3]] = 1
    np.save(dataset / 'channel_shanks.npy', new.reshape(shanks.shape))
    caplog.set_level('INFO')
    controller = _open(dataset)
    try:
        assert sorted(controller.get_best_channels(cluster_id)) == sorted(best[:3])
        assert 'channel_shanks.npy' in caplog.text
        assert not list((dataset / '.phy').rglob('output.pkl'))
        assert (dataset / '.phy/other').exists()
        # The ids of the clusters are not results: they are never used again.
        assert controller.supervisor.clustering.new_cluster_id() == 1000
    finally:
        controller.close()
