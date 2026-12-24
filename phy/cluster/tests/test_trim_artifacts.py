"""Test the rule that takes artifact spikes out of clusters."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import fixture, mark, raises

from phy.gui import GUI
from phy.gui.qt import QProgressDialog, Qt, QTimer

from .._noise_rules import (
    MIN_TRIM_SPIKES,
    TrimRule,
    iter_artifact_spikes,
    trim_rule_from_state,
    trim_rule_to_state,
)
from ..supervisor import Supervisor

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

_N_SAMPLES, _N_CHANNELS = 20, 3
_GROUPS = {0: 'good', 1: 'mua', 3: 'noise'}
_N_SPIKES = {0: 100, 1: 1500, 2: 60, 3: 50, 4: MIN_TRIM_SPIKES - 1, 5: 40}
_SPIKE_CLUSTERS = np.repeat(list(_N_SPIKES), list(_N_SPIKES.values()))


def _spikes(cluster_id, indices=slice(None)):
    """The ids of the spikes of a cluster, or of some of them."""
    return np.flatnonzero(np.isin(_SPIKE_CLUSTERS, cluster_id))[indices]


# Two artifacts in 0, one of them negative, one in 1 after the first batch, one in the unsorted
# cluster 2, one in the noise cluster 3 and one in the small cluster 4.
_ARTIFACTS = {c: _spikes(c, i) for c, i in {0: [3, 50], 1: [1200], 2: [7], 3: [2], 4: [5]}.items()}
_TRIMMED = np.sort(np.concatenate([_ARTIFACTS[c] for c in (0, 1, 2)]))


def _waveforms():
    """The waveforms of every spike: the template of its cluster, noise with an SD of 1, and
    artifacts of 40 SDs at one sample of one channel."""
    rng = np.random.default_rng(0)
    n = len(_SPIKE_CLUSTERS)
    data = rng.normal(size=(n, _N_SAMPLES, _N_CHANNELS)).astype(np.float32)
    # The spikes themselves are much larger than the threshold.
    data[:, 10, :] -= 100 * (1 + _SPIKE_CLUSTERS[:, np.newaxis])
    for sign, ids in enumerate(_ARTIFACTS.values()):
        data[ids, 15, 1] += 40 * (-1) ** sign
    data[_ARTIFACTS[0][1], 15, 1] -= 80
    return data


@fixture
def make_supervisor(qtbot, tempdir):
    guis = []

    def make(waveforms=True):
        gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
        guis.append(gui)
        gui.set_default_actions()
        data = _waveforms()
        s = Supervisor(
            _SPIKE_CLUSTERS.copy(),
            cluster_groups=dict(_GROUPS),
            similarity=lambda cluster_id: [(c, 1.0) for c in _N_SPIKES if c != cluster_id],
            spike_waveforms=(lambda cluster_id, ids: data[ids]) if waveforms else None,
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


def _open(supervisor):
    supervisor.actions.get('noise_rules').trigger()
    return supervisor._noise_rules_dialog


def _groups(supervisor):
    return {
        int(c): supervisor.cluster_meta.get('group', c) for c in supervisor.clustering.cluster_ids
    }


def _find(data, n_sds=20, **kwargs):
    out = list(iter_artifact_spikes(np.arange(len(data)), lambda ids: data[ids], n_sds, **kwargs))
    assert sum(n for n, _ in out) == len(data)
    return np.concatenate([ids for _, ids in out]).tolist()


# ------------------------------------------------------------------------------
# Rule
# ------------------------------------------------------------------------------


def test_trim_rule():
    assert TrimRule() == TrimRule(n_sds=20, selected_only=False)
    for n_sds in (0, -1, 'x', None, float('nan'), float('inf')):
        with raises(ValueError, match='positive number'):
            TrimRule(n_sds=n_sds)

    rule = TrimRule(n_sds=12.5, selected_only=True)
    assert trim_rule_from_state({'trim_rule': trim_rule_to_state(rule)}) == rule
    for state in ({}, {'trim_rule': 'x'}, {'trim_rule': {'n_sds': -1}}, {'trim_rule': 3}):
        assert trim_rule_from_state(state) == TrimRule()


def test_iter_artifact_spikes():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(50, _N_SAMPLES, _N_CHANNELS))
    assert _find(data) == []
    # With only 50 spikes, no spike can be 20 SDs away when the SD includes the artifacts.
    data[[4, 9, 30]] += 1000
    assert (np.abs(data - data.mean(0)) / data.std(0, ddof=1)).max() < 20
    assert _find(data) == [4, 9, 30]
    # A constant channel is ignored.
    data[..., 2] = 0
    assert _find(data) == [4, 9, 30]
    # The batches do not change the result, including artifacts outside the reference spikes.
    data = rng.normal(size=(2500, _N_SAMPLES, _N_CHANNELS))
    data[[0, 1, 1234, 2499], 3, 1] -= 60
    assert _find(data) == _find(data, batch_size=7) == [0, 1, 1234, 2499]
    assert _find(data, n_sds=100) == []


def test_iter_artifact_spikes_without_waveforms():
    assert list(iter_artifact_spikes(np.arange(50), lambda ids: None, 20)) == [(0, None)]


# ------------------------------------------------------------------------------
# Action
# ------------------------------------------------------------------------------


def test_trim_all_clusters(make_supervisor, qtbot):
    supervisor = make_supervisor()
    supervisor.select([0])
    supervisor.block()
    dialog = _open(supervisor)
    qtbot.mouseClick(dialog.trim_row.apply, Qt.LeftButton)
    supervisor.block()

    spike_clusters = supervisor.clustering.spike_clusters.copy()
    noise_id = spike_clusters[_TRIMMED[0]]
    np.testing.assert_array_equal(np.nonzero(spike_clusters == noise_id)[0], _TRIMMED)
    # The rest of every unit stays together, and keeps its own group.
    rest = {}
    for c in _N_SPIKES:
        ids = np.unique(spike_clusters[np.setdiff1d(_spikes(c), _TRIMMED)])
        assert len(ids) == 1
        rest[c] = int(ids[0])
    groups = _groups(supervisor)
    assert groups[noise_id] == 'noise'
    assert {c: groups[rest[c]] for c in rest} == {c: _GROUPS.get(c) for c in _N_SPIKES}
    # The noise, small and clean clusters are not changed.
    assert [c for c in rest if rest[c] == c] == [3, 4, 5]
    # The same unit is selected.
    assert supervisor.selected == [rest[0]]
    message = dialog.message.text()
    # The dialog applies every criterion of the rule.
    assert f'Moved 4 spikes {TrimRule().condition} from 3 clusters' in message
    assert TrimRule().condition.endswith('beyond 20 SD')
    assert '1 cluster not trimmed: fewer than 30 spikes' in message

    # One undo step.
    supervisor.actions.undo()
    supervisor.block()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)
    assert _groups(supervisor) == {c: _GROUPS.get(c) for c in _N_SPIKES}
    assert supervisor.selected == [0]
    supervisor.actions.redo()
    supervisor.block()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, spike_clusters)
    assert _groups(supervisor) == groups
    assert supervisor.selected == [rest[0]]


def test_trim_selected_clusters(make_supervisor, qtbot):
    supervisor = make_supervisor()
    supervisor.select([2, 3])
    supervisor.block()
    dialog = _open(supervisor)
    dialog.trim_row.scope.setCurrentIndex(1)
    qtbot.mouseClick(dialog.trim_row.apply, Qt.LeftButton)
    supervisor.block()
    changed = np.nonzero(supervisor.clustering.spike_clusters != _SPIKE_CLUSTERS)[0]
    np.testing.assert_array_equal(changed, _spikes(2))
    assert 'Moved 1 spike below 25%' in dialog.message.text()
    assert 'beyond 20 SD from 1 cluster to' in dialog.message.text()
    # Applying the rule again finds nothing, and is not an undo step.
    position = supervisor._global_history.current_position
    qtbot.mouseClick(dialog.trim_row.apply, Qt.LeftButton)
    supervisor.block()
    assert f'No spike is {TrimRule().condition}.' in dialog.message.text()
    assert supervisor._global_history.current_position == position


def test_trim_command(make_supervisor):
    supervisor = make_supervisor()
    supervisor.actions.run('nt', '-1')
    supervisor.block()
    assert 'positive number' in supervisor.gui.status_message
    supervisor.actions.run('nt', '60')
    supervisor.block()
    assert 'No spike is beyond 60 SD' in supervisor.gui.status_message
    # A threshold within the noise would take most of the spikes: no unit is destroyed.
    supervisor.actions.run('nt', '0.5')
    supervisor.block()
    assert 'more than half' in supervisor.gui.status_message
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)
    assert not supervisor.is_dirty()
    # The command leaves the choice of the dialog alone, and works with its default.
    assert supervisor.trim_rule == TrimRule()
    supervisor.trim_artifact_spikes()
    supervisor.block()
    assert len(np.unique(supervisor.clustering.spike_clusters[_TRIMMED])) == 1


def test_trim_without_waveforms(make_supervisor):
    supervisor = make_supervisor(waveforms=False)
    dialog = _open(supervisor)
    assert not dialog.trim_row.apply.isEnabled()
    supervisor.trim_artifact_spikes()
    assert 'no spike waveforms' in dialog.message.text()

    # The waveforms of some clusters may be missing.
    data = _waveforms()
    supervisor.spike_waveforms = lambda c, ids: None if c == 1 else data[ids]
    supervisor.trim_artifact_spikes()
    supervisor.block()
    assert 'Moved 3 spikes' in dialog.message.text()
    assert '1 cluster not trimmed: no waveforms' in dialog.message.text()


def test_trim_in_merge_mode_and_preview(make_supervisor, qtbot):
    supervisor = make_supervisor()
    dialog = _open(supervisor)
    supervisor.select([0, 1])
    supervisor.block()
    supervisor.actions.get('preview_merge').trigger()
    qtbot.mouseClick(dialog.trim_row.apply, Qt.LeftButton)
    assert 'merge preview' in dialog.message.text()
    supervisor.merge_preview.exit()
    supervisor.toggle_merge_mode()
    supervisor.block()
    qtbot.mouseClick(dialog.trim_row.apply, Qt.LeftButton)
    assert 'Merge mode' in dialog.message.text()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)


@mark.parametrize('cancel', [True, False])
def test_trim_progress(make_supervisor, qtbot, cancel):
    supervisor = make_supervisor()
    supervisor.trim_progress_delay = 0
    dialog = _open(supervisor)
    shown = []

    def on_progress():
        progress = dialog.findChild(QProgressDialog)
        shown.append(progress is not None)
        if progress is not None and cancel:
            progress.cancel()

    load = supervisor.spike_waveforms

    def spike_waveforms(cluster_id, spike_ids):
        QTimer.singleShot(0, on_progress)
        return load(cluster_id, spike_ids)

    supervisor.spike_waveforms = spike_waveforms
    qtbot.mouseClick(dialog.trim_row.apply, Qt.LeftButton)
    supervisor.block()
    assert any(shown)
    unchanged = np.array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)
    assert unchanged == cancel
    assert ('Cancelled' in dialog.message.text()) == cancel
    qtbot.waitUntil(lambda: not dialog.findChildren(QProgressDialog))


def test_trim_choices_are_remembered(make_supervisor):
    supervisor = make_supervisor()
    row = _open(supervisor).trim_row
    row.n_sds.setValue(15.5)
    row.scope.setCurrentIndex(1)
    assert '15.5 SD' in row.apply.toolTip()
    supervisor.gui.close()

    supervisor = make_supervisor()
    assert supervisor.trim_rule == TrimRule(n_sds=15.5, selected_only=True)
    assert _open(supervisor).trim_row.rule() == supervisor.trim_rule


def test_trim_action_is_not_in_the_menu(make_supervisor):
    supervisor = make_supervisor()
    menu = supervisor.gui.get_menu('&Edit').actions()
    assert supervisor.actions.get('trim_artifact_spikes') not in menu
