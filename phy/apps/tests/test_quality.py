"""Test the refractory period and bimodality columns."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import json
import logging

import numpy as np
from phylib.io.model import get_template_params
from phylib.io.tests.conftest import _make_dataset
from phylib.utils import Bunch, emit
from phylib.utils._misc import write_tsv
from pytest import fixture, raises

from phy.cluster._quality_metrics import (
    RP_FAIL,
    RP_PASS,
    RP_TOO_FEW,
    dip_pvalue_floor,
    dip_statistic,
)

from .. import _quality
from .._quality import (
    ALPHA_ACTION,
    ALPHA_STATE_KEY,
    DIP_P_COLUMN,
    EXPLAIN_ACTION,
    MENU,
    NO_SPLIT_FLAG,
    QUALITY_COLUMNS,
    RP_COLUMN,
    RP_CONTAMINATION_COLUMN,
    SHOW_ACTION,
    SPLIT_COLUMN,
    SPLIT_FLAG,
    VISIBLE_STATE_KEY,
    QualityMetricsSession,
)
from ..template.gui import TemplateController

SAMPLE_RATE = 30000.0

# ------------------------------------------------------------------------------
# A synthetic dataset
# ------------------------------------------------------------------------------

CLEAN, CONTAMINATED, BIMODAL, TINY = 0, 1, 2, 3


def _train(rng, rate, duration, contamination, refractory_period=0.002):
    neuron_rate = rate * (1 - contamination)
    n = int(1.5 * neuron_rate * duration) + 100
    neuron = np.cumsum(refractory_period + rng.exponential(1 / neuron_rate - 0.002, n))
    others = rng.random(rng.poisson(rate * contamination * duration)) * duration
    return np.round(np.r_[neuron[neuron < duration], others] * SAMPLE_RATE) / SAMPLE_RATE


class _Supervisor:
    """What a session uses of a supervisor."""

    def __init__(self, spike_clusters):
        self.set_clusters(spike_clusters)
        self.refreshed = []
        self.selected = []

    def set_clusters(self, spike_clusters):
        cluster_ids = np.unique(spike_clusters)
        self.clustering = Bunch(
            cluster_ids=cluster_ids,
            spikes_per_cluster={int(c): np.flatnonzero(spike_clusters == c) for c in cluster_ids},
        )

    def refresh_cluster_metrics(self, cluster_ids, names):
        self.refreshed.append((list(cluster_ids), list(names)))


def _synthetic(features=True, seed=0):
    """Return `(controller, supervisor, spike_clusters)` of four clusters: a clean neuron, a
    contaminated one, a neuron made of spikes of two templates of different amplitudes, and a
    cluster of a few spikes."""
    rng = np.random.default_rng(seed)
    trains = [
        _train(rng, 8, 1800, 0.0),
        _train(rng, 8, 1800, 0.3),
        _train(rng, 4, 1800, 0.0),
        _train(rng, 0.01, 1800, 0.0),
    ]
    times = np.concatenate(trains)
    clusters = np.concatenate([np.full(len(t), c) for c, t in enumerate(trains)])
    order = np.argsort(times, kind='stable')
    times, clusters = times[order], clusters[order]
    n = len(times)
    # The spikes of the third cluster come from two templates, the second one twice as
    # large: their scaling amplitudes are alike, their amplitudes are not.
    templates = clusters.copy()
    templates[(clusters == BIMODAL) & (rng.random(n) < 0.5)] = 4
    pcs = rng.normal(size=(n, 1, 3))
    pcs[templates == 4, 0, 0] += 6
    model = Bunch(
        spike_times=times,
        spike_samples=np.round(times * SAMPLE_RATE).astype(np.int64),
        spike_templates=templates,
        n_templates=5,
        sample_rate=SAMPLE_RATE,
        amplitudes=rng.normal(10, 0.5, n),
        features=pcs if features else None,
    )
    calls = []

    def get_features(spike_ids, channel_ids):
        calls.append(len(spike_ids))
        return pcs[spike_ids]

    controller = Bunch(
        model=model,
        get_template_amplitude=lambda template_id: 2.0 if template_id == 4 else 1.0,
        get_best_channel=lambda cluster_id: 7,
        _get_lasso_spike_features=get_features,
        feature_calls=calls,
    )
    return controller, _Supervisor(clusters), clusters


def _session(controller, supervisor, cache_dir=None, synchronous=True):
    session = QualityMetricsSession(controller, cache_dir=cache_dir, synchronous=synchronous)
    session.attach(supervisor)
    return session


# ------------------------------------------------------------------------------
# Values
# ------------------------------------------------------------------------------


def test_session_columns():
    controller, supervisor, _ = _synthetic()
    session = _session(controller, supervisor)
    try:
        metrics = session.cluster_metrics
        assert tuple(metrics) == QUALITY_COLUMNS

        assert metrics[RP_COLUMN](CLEAN) == RP_PASS
        assert metrics[RP_CONTAMINATION_COLUMN](CLEAN) == 0.5
        assert metrics[RP_COLUMN](CONTAMINATED) == RP_FAIL
        assert 15 <= metrics[RP_CONTAMINATION_COLUMN](CONTAMINATED) <= 35
        # A cluster with too few spikes has a state, not a number.
        assert metrics[RP_COLUMN](TINY) == RP_TOO_FEW
        assert metrics[RP_CONTAMINATION_COLUMN](TINY) is None
        assert metrics[DIP_P_COLUMN](TINY) is None
        assert metrics[SPLIT_COLUMN](TINY) is None

        assert metrics[DIP_P_COLUMN](CLEAN) > 0.01
        assert metrics[SPLIT_COLUMN](CLEAN) == NO_SPLIT_FLAG
        assert metrics[DIP_P_COLUMN](BIMODAL) == dip_pvalue_floor()
        assert metrics[SPLIT_COLUMN](BIMODAL) == SPLIT_FLAG

        # The amplitude of a spike is its scaling amplitude times that of its template, and
        # both tests use a bounded sample of the spikes.
        record = session.record(BIMODAL)
        assert record['amp']['p_is_floor'] and record['pc']['p_is_floor']
        assert record['amp']['n'] == record['pc']['n'] == record['n_sampled'] == 2000
        assert record['pc_channel'] == 7
        assert max(controller.feature_calls) <= 2000
        # A cluster that does not exist has no value.
        assert metrics[RP_COLUMN](99) is None
    finally:
        session.close()


def test_session_without_features_or_amplitudes():
    controller, supervisor, _ = _synthetic(features=False)
    session = _session(controller, supervisor)
    try:
        record = session.record(BIMODAL)
        assert record['pc']['p'] is None
        assert record['pc']['reason'] == 'not available'
        # The amplitudes alone give the flag.
        assert session.split_flag(BIMODAL) == SPLIT_FLAG
        assert not controller.feature_calls
        assert 'First principal component: not tested (not available' in session.explain(BIMODAL)

        controller.model.amplitudes = None
        session._records.clear()
        session._cache.clear()
        assert session.min_dip_p(BIMODAL) is None
        assert session.split_flag(BIMODAL) is None
        assert 'dip_p and split: empty' in session.explain(BIMODAL)
        # The refractory period metric does not depend on them.
        assert session.rp_status(CLEAN) == RP_PASS
    finally:
        session.close()


def test_session_alpha():
    controller, supervisor, _ = _synthetic()
    session = _session(controller, supervisor)
    try:
        p = session.min_dip_p(CLEAN)
        assert session.split_flag(CLEAN) == NO_SPLIT_FLAG
        session.set_alpha(min(0.999, p * 1.5))
        assert session.split_flag(CLEAN) == SPLIT_FLAG
        assert session.min_dip_p(CLEAN) == p
        for alpha in (0, 1, -0.1):
            with raises(ValueError):
                session.set_alpha(alpha)
    finally:
        session.close()


def test_session_explain():
    controller, supervisor, clusters = _synthetic()
    session = _session(controller, supervisor)
    try:
        text = session.explain(CLEAN)
        n = int((clusters == CLEAN).sum())
        assert text.startswith(f'Cluster {CLEAN}\n')
        assert f'Used {n:,} spikes over' in text
        assert 'rp: pass. 0 pairs of spikes are closer than 2.00 ms' in text
        assert 'expected with 10 % contamination, and up to' in text
        assert 'rp_cont: 0.5 %.' in text
        assert 'Amplitude: dip = 0.' in text and 'from 2,000 spikes' in text
        assert f'Estimated from a sample of 2,000 of the {n:,} spikes' in text
        assert 'First principal component on channel 7: dip = 0.' in text
        assert 'split: no.' in text

        text = session.explain(CONTAMINATED)
        record = session.record(CONTAMINATED)['rp']
        assert 'rp: fail.' in text
        assert f'{record["violations"]:,} pairs of spikes are closer than' in text
        assert f'at most {record["max_violations"]:,} would pass' in text

        text = session.explain(BIMODAL)
        assert 'p <= 0.0001' in text
        assert 'split: split? The smallest p-value, 0.0001, is below alpha = 0.01' in text
        assert 'drift also makes amplitudes bimodal' in text

        text = session.explain(TINY)
        assert 'rp: few spikes.' in text and 'The metric cannot tell.' in text
        assert 'not tested (fewer than 50 values' in text
        assert session.explain(99) == 'Cluster 99 has no spikes.'

        # With several clusters selected, the first one is explained.
        assert 'Select a cluster' in session.explanation_text()
        supervisor.selected = [CONTAMINATED, CLEAN]
        text = session.explanation_text()
        assert text.startswith(f'Cluster {CONTAMINATED}\n')
        assert '2 clusters are selected' in text
    finally:
        session.close()


def test_explain_thinned_and_unbounded():
    rp = {
        'status': RP_FAIL,
        'min_contamination': None,
        'confidence': 0.0,
        'rp': 0.0005,
        'violations': 3287,
        'max_violations': -1,
        'expected_violations': 895.3,
        'rp_min_contamination': None,
        'n_spikes': 2_000_000,
        'n_spikes_used': 500_000,
        'duration': 3600.0,
        'firing_rate': 138.9,
    }
    text = '\n'.join(_quality._explain_refractory(rp))
    assert 'a random subset of 500,000 of the 2,000,000 spikes' in text
    assert 'no number of pairs would pass' in text
    assert 'rp_cont: empty. No contamination up to 35 % can be excluded' in text


# ------------------------------------------------------------------------------
# Cache and invalidation
# ------------------------------------------------------------------------------


def test_session_cache(tempdir, monkeypatch):
    controller, supervisor, clusters = _synthetic()
    session = _session(controller, supervisor, cache_dir=tempdir)
    values = {c: [f(c) for f in session.cluster_metrics.values()] for c in range(4)}
    path = tempdir / 'quality_metrics' / 'metrics.json'
    assert not path.exists()
    session.close()
    data = json.loads(path.read_text())
    assert sorted(data['clusters']) == ['0', '1', '2', '3']
    assert data['key']['version'] == _quality.CACHE_VERSION

    # Cached values are not computed again.
    computed = []
    compute = _quality.sliding_refractory

    def recording(spike_times, sample_rate):
        computed.append(len(spike_times))
        return compute(spike_times, sample_rate)

    monkeypatch.setattr(_quality, 'sliding_refractory', recording)
    session = _session(controller, supervisor, cache_dir=tempdir)
    assert {c: [f(c) for f in session.cluster_metrics.values()] for c in range(4)} == values
    assert not computed
    session.close()

    # Only the clusters whose spikes changed are computed again.
    changed = clusters.copy()
    moved = np.flatnonzero(clusters == CONTAMINATED)[::2]
    changed[moved] = 5
    supervisor.set_clusters(changed)
    session = _session(controller, supervisor, cache_dir=tempdir)
    for cluster_id in (CLEAN, CONTAMINATED, BIMODAL, TINY, 5):
        session.rp_status(cluster_id)
    assert sorted(computed) == sorted(
        [len(moved), int((clusters == CONTAMINATED).sum()) - len(moved)]
    )
    assert session.rp_status(CLEAN) == values[CLEAN][0]
    session.close()

    # The values of another dataset are not used.
    del computed[:]
    controller.model.spike_samples = controller.model.spike_samples + 1
    session = _session(controller, supervisor, cache_dir=tempdir)
    session.rp_status(CLEAN)
    assert len(computed) == 1
    session.close()

    # An unreadable cache is ignored.
    path.write_text('{')
    session = _session(controller, supervisor, cache_dir=tempdir)
    assert session.rp_status(CLEAN) == values[CLEAN][0]
    session.close()
    assert json.loads(path.read_text())['clusters']


def test_session_forgets_changed_clusters():
    controller, supervisor, clusters = _synthetic()
    session = _session(controller, supervisor)
    try:
        assert session.rp_status(CLEAN) == RP_PASS
        assert session.rp_status(CONTAMINATED) == RP_FAIL
        # A merge: the two clusters become one, with a new id.
        merged = clusters.copy()
        merged[np.isin(clusters, (CLEAN, CONTAMINATED))] = 4
        supervisor.set_clusters(merged)
        emit('cluster', supervisor, Bunch(added=[4], deleted=[CLEAN, CONTAMINATED]))
        assert supervisor.refreshed[-1] == ([4], list(QUALITY_COLUMNS))
        assert session.rp_status(CLEAN) is None
        assert session.rp_status(4) == RP_FAIL
        assert session.record(4)['rp']['n_spikes'] == int(np.isin(clusters, (0, 1)).sum())

        # Undo: an id that comes back gets the values of its spikes, and one that is reused
        # for other spikes does not keep the old ones.
        reused = clusters.copy()
        reused[clusters == CLEAN] = 4
        supervisor.set_clusters(reused)
        emit('cluster', supervisor, Bunch(added=[4, CONTAMINATED], deleted=[4]))
        assert session.rp_status(4) == RP_PASS
        assert session.rp_status(CONTAMINATED) == RP_FAIL
        # A change of labels changes nothing.
        n = len(supervisor.refreshed)
        emit('cluster', supervisor, Bunch(added=[], deleted=[], metadata_changed=[4]))
        assert len(supervisor.refreshed) == n
        assert 4 in session._records
    finally:
        session.close()
    # A closed session no longer listens.
    emit('cluster', supervisor, Bunch(added=[4], deleted=[]))
    assert 4 in session._records


def test_hidden_columns_are_not_computed(monkeypatch):
    controller, supervisor, _ = _synthetic()
    session = _session(controller, supervisor)
    try:
        monkeypatch.setattr(_quality, 'sliding_refractory', None)
        session.set_visible(False)
        for metric in session.cluster_metrics.values():
            assert metric(CLEAN) is None
        assert not session._records
        monkeypatch.undo()
        session.set_visible(True)
        assert session.rp_status(CLEAN) == RP_PASS
    finally:
        session.close()


# ------------------------------------------------------------------------------
# Background computation
# ------------------------------------------------------------------------------


def test_session_computes_between_gui_events(qtbot, tempdir):
    controller, supervisor, _ = _synthetic()
    session = _session(controller, supervisor, cache_dir=tempdir, synchronous=False)
    try:
        busy = [True]
        session._is_gui_busy = lambda: busy[0]
        # Nothing is computed when the table asks for the values.
        for cluster_id in (CLEAN, CONTAMINATED, BIMODAL, TINY):
            for metric in session.cluster_metrics.values():
                assert metric(cluster_id) is None
        assert list(session._pending) == [CLEAN, CONTAMINATED, BIMODAL, TINY]
        assert not session._records
        # Nor while the GUI is in the middle of an action.
        qtbot.wait(50)
        assert not session._records

        # The explanation of a cluster does not wait.
        assert 'rp: fail.' in session.explain(CONTAMINATED)
        assert list(session._pending) == [CLEAN, BIMODAL, TINY]

        busy[0] = False
        qtbot.waitUntil(lambda: not session._pending and not session._scheduled, timeout=30000)
        refreshed = [c for cluster_ids, names in supervisor.refreshed for c in cluster_ids]
        assert sorted(refreshed) == [CLEAN, BIMODAL, TINY]
        assert all(names == list(QUALITY_COLUMNS) for _, names in supervisor.refreshed)
        assert session.rp_status(CLEAN) == RP_PASS
        assert session.split_flag(BIMODAL) == SPLIT_FLAG
        # The cache is saved when the computation ends.
        assert (tempdir / 'quality_metrics' / 'metrics.json').exists()
    finally:
        session.close()
    session._records.clear()
    assert session.rp_status(CLEAN) is None
    assert not session._pending


def test_failing_computation_stops(qtbot, caplog):
    controller, supervisor, _ = _synthetic()
    session = _session(controller, supervisor, synchronous=False)
    try:
        controller.model.spike_times = None
        with caplog.at_level(logging.WARNING, logger='phy.apps._quality'):
            assert session.rp_status(CLEAN) is None
            qtbot.waitUntil(lambda: session._closed, timeout=30000)
        assert 'Quality metrics disabled' in caplog.text
        assert session.rp_status(CONTAMINATED) is None
        assert not session._pending
    finally:
        session.close()


# ------------------------------------------------------------------------------
# Template GUI
# ------------------------------------------------------------------------------


@fixture
def params_path(tempdir):
    path = tempdir / 'dataset'
    path.mkdir()
    return _make_dataset(path, param='dense', has_spike_attributes=False)


def _controller(tempdir, params_path, clear_state=True, **kwargs):
    return TemplateController(
        config_dir=tempdir / 'config',
        clear_cache=False,
        clear_state=clear_state,
        enable_threading=False,
        **get_template_params(params_path),
        **kwargs,
    )


def _hidden(table):
    return [table.table_view.isColumnHidden(table.columns.index(c)) for c in QUALITY_COLUMNS]


def _menu_actions(gui, name):
    return [action.text() for action in gui.get_menu(name).actions() if action.text()]


def test_gui_columns_menu_and_state(qtbot, tempdir, params_path):
    controller = _controller(tempdir, params_path)
    gui = controller.create_gui(do_prompt_save=False)
    session = controller.quality_metrics
    try:
        supervisor = controller.supervisor
        for column in QUALITY_COLUMNS:
            assert column in supervisor.columns
            assert column in supervisor.cluster_view.columns
        # The mock clusters have a dozen spikes: a state, and no number.
        cluster_ids = [int(c) for c in supervisor.clustering.cluster_ids]
        row = supervisor.cluster_view._model.row_by_id(cluster_ids[0])
        assert row[RP_COLUMN] == RP_TOO_FEW
        assert row[RP_CONTAMINATION_COLUMN] is None
        assert row[SPLIT_COLUMN] is None

        # The tools are in the Quality menu, before the View menu.
        actions = [SHOW_ACTION, EXPLAIN_ACTION, ALPHA_ACTION]
        assert [a for a in _menu_actions(gui, MENU) if a in actions] == actions
        menus = [action.text() for action in gui.menuBar().actions()]
        assert menus.index(MENU) < menus.index('&View')
        show = session.actions.get(SHOW_ACTION)
        assert show.isCheckable() and show.isChecked()
        assert 'alias: qcols' in show.statusTip()
        assert _hidden(supervisor.cluster_view) == [False] * 4
        assert _hidden(supervisor.similarity_view) == [False] * 4

        # Hiding the columns.
        show.trigger()
        assert not session.visible
        assert _hidden(supervisor.cluster_view) == [True] * 4
        assert _hidden(supervisor.similarity_view) == [True] * 4
        assert supervisor.cluster_view._model.row_by_id(cluster_ids[0])[RP_COLUMN] is None
        assert gui.state[VISIBLE_STATE_KEY] is False
        # They stay hidden in a table that is built again.
        controller.set_similarity('template')
        assert _hidden(supervisor.similarity_view) == [True] * 4

        # The snippet shows them again.
        session.actions.run('qcols')
        assert session.visible and show.isChecked()
        assert _hidden(supervisor.cluster_view) == [False] * 4
        assert supervisor.cluster_view._model.row_by_id(cluster_ids[0])[RP_COLUMN] == RP_TOO_FEW

        session.actions.run('dipalpha', 0.05)
        assert session.alpha == 0.05
        assert gui.state[ALPHA_STATE_KEY] == 0.05
        session.actions.run('qcols')
        assert not session.visible
    finally:
        gui.close()
        controller.close()

    # The settings are those of the next session.
    controller = _controller(tempdir, params_path, clear_state=False)
    gui = controller.create_gui(do_prompt_save=False)
    session = controller.quality_metrics
    try:
        assert not session.visible
        assert session.alpha == 0.05
        assert not session.actions.get(SHOW_ACTION).isChecked()
        assert _hidden(controller.supervisor.cluster_view) == [True] * 4
    finally:
        gui.close()
        controller.close()


def test_gui_explanation_follows_the_selection(qtbot, tempdir, params_path):
    controller = _controller(tempdir, params_path)
    gui = controller.create_gui(do_prompt_save=False)
    session = controller.quality_metrics
    try:
        supervisor = controller.supervisor
        a, b = (int(c) for c in supervisor.clustering.cluster_ids[:2])
        supervisor.select([a])
        supervisor.block()
        session.actions.get(EXPLAIN_ACTION).trigger()
        dialog = session._dialog
        assert dialog.isVisible() and not dialog.isModal()
        assert dialog._text.toPlainText().startswith(f'Cluster {a}\n')
        assert 'rp: few spikes.' in dialog._text.toPlainText()

        supervisor.select([b])
        supervisor.block()
        assert dialog._text.toPlainText().startswith(f'Cluster {b}\n')
        # The same window is used again.
        session.actions.run('explain')
        assert session._dialog is dialog
    finally:
        gui.close()
        controller.close()
    # The window closes with the GUI, and the session no longer follows it.
    assert session._dialog is None
    assert session.gui is None
    emit('select', controller.supervisor, [a])


def test_gui_new_clusters_and_undo(qtbot, tempdir, params_path):
    controller = _controller(tempdir, params_path)
    gui = controller.create_gui(do_prompt_save=False)
    session = controller.quality_metrics
    try:
        supervisor = controller.supervisor
        model = supervisor.cluster_view._model
        counts = {int(c): supervisor.n_spikes(c) for c in supervisor.clustering.cluster_ids}
        a, b = sorted(counts, key=counts.get)[-2:]
        before = dict(session._cache[a])
        supervisor.select([a, b])
        supervisor.block()
        supervisor.actions.merge()
        supervisor.block()
        merged = int(supervisor.clustering.cluster_ids[-1])
        assert merged not in counts
        # The merged cluster has the values of its own spikes.
        assert model.row_by_id(merged)[RP_COLUMN] == RP_TOO_FEW
        assert session.record(merged)['rp']['n_spikes'] == counts[a] + counts[b]
        assert a not in session._records

        supervisor.undo()
        supervisor.block()
        assert model.row_by_id(merged) is None
        assert merged not in session._records
        assert model.row_by_id(a)[RP_COLUMN] == RP_TOO_FEW
        # The values of the cluster that came back are those cached for its spikes.
        assert session.record(a) == before
        # Nothing changed the clusters or their labels.
        assert not supervisor.cluster_meta.get('group', a)
        # Saving writes the columns with the other columns of the Cluster View.
        supervisor.save()
        lines = (params_path.parent / 'cluster_info.tsv').read_text().splitlines()
        header = lines[0].split('\t')
        assert set(QUALITY_COLUMNS) <= set(header)
        assert lines[1].split('\t')[header.index(RP_COLUMN)] == RP_TOO_FEW
        assert lines[1].split('\t')[header.index(RP_CONTAMINATION_COLUMN)] == ''
    finally:
        gui.close()
        controller.close()
    assert (params_path.parent / '.phy' / 'quality_metrics' / 'metrics.json').exists()


def test_gui_values_come_from_the_dataset(qtbot, tempdir, params_path):
    """The amplitudes and features of the dataset reach the tests of a cluster with enough
    spikes."""
    controller = _controller(tempdir, params_path)
    gui = controller.create_gui(do_prompt_save=False)
    session = controller.quality_metrics
    try:
        supervisor = controller.supervisor
        model = controller.model
        supervisor.select([int(c) for c in supervisor.clustering.cluster_ids[:30]])
        supervisor.block()
        supervisor.actions.merge()
        supervisor.block()
        merged = int(supervisor.clustering.cluster_ids[-1])
        spike_ids = supervisor.clustering.spikes_per_cluster[merged]
        assert len(spike_ids) >= 100

        record = session.record(merged)
        assert record['n_sampled'] == record['rp']['n_spikes'] == len(spike_ids)
        assert record['rp']['duration'] == np.ptp(model.spike_times[spike_ids])
        # Every spike has an amplitude, in the unit of the amplitude column.
        assert record['amp']['n'] == len(spike_ids)
        amplitudes = controller._get_comparable_spike_amplitudes(spike_ids)
        assert record['amp']['dip'] == dip_statistic(amplitudes)
        assert 0 < record['amp']['p'] <= 1
        # The features are those of the first component on the best channel, for the spikes
        # that have features on this channel.
        channel_id = controller.get_best_channel(merged)
        assert record['pc_channel'] == channel_id
        features = controller._get_lasso_spike_features(spike_ids, [channel_id])[:, 0, 0]
        assert record['pc']['n'] == np.isfinite(features).sum()
        if record['pc']['n'] >= 50:
            assert record['pc']['dip'] == dip_statistic(features[np.isfinite(features)])
        row = supervisor.cluster_view._model.row_by_id(merged)
        assert row[DIP_P_COLUMN] == session.min_dip_p(merged)
        assert row[SPLIT_COLUMN] in (SPLIT_FLAG, NO_SPLIT_FLAG)
        assert f'Computed from all {len(spike_ids):,} spikes' in session.explain(merged)
        # The table can be filtered and sorted on the columns.
        supervisor.cluster_view.filter(f"split == '{NO_SPLIT_FLAG}' or split == '{SPLIT_FLAG}'")
        assert supervisor.cluster_view._proxy.rowCount() == 1
        supervisor.cluster_view.filter(f"rp == '{RP_TOO_FEW}'")
        assert (
            supervisor.cluster_view._proxy.rowCount()
            == supervisor.cluster_view._model.rowCount() - 1
        )
        supervisor.cluster_view.filter('')
        supervisor.cluster_view.sort_by(DIP_P_COLUMN, 'desc')
    finally:
        gui.close()
        controller.close()


def test_gui_keeps_a_dataset_column_of_the_same_name(qtbot, tempdir, params_path, caplog):
    write_tsv(
        params_path.parent / f'cluster_{RP_COLUMN}.tsv',
        [{'cluster_id': 2, RP_COLUMN: 'mine'}],
        first_field='cluster_id',
    )
    with caplog.at_level(logging.WARNING, logger='phy.apps.template.gui'):
        controller = _controller(tempdir, params_path)
    gui = controller.create_gui(do_prompt_save=False)
    try:
        assert f'there is already a column named `{RP_COLUMN}`' in caplog.text
        assert controller.quality_metrics is None
        supervisor = controller.supervisor
        assert SPLIT_COLUMN not in supervisor.columns
        assert supervisor.cluster_view._model.row_by_id(2)[RP_COLUMN] == 'mine'
        # The Quality menu holds the other tools only.
        assert SHOW_ACTION not in _menu_actions(gui, MENU)
    finally:
        gui.close()
        controller.close()
