"""Test the outlier preview that repeats the trim rule until no outlier is left."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import connect, unconnect
from pytest import fixture

from phy.gui import GUI
from phy.gui.qt import Qt

from .._noise_rules import (
    MIN_TRIM_SPIKES,
    ClusterScores,
    OutlierPreviewPanel,
    RepeatedScores,
    TrimRule,
)
from ..supervisor import Supervisor

# ------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------

_N_SAMPLES, _N_CHANNELS = 20, 2
_N_SPIKES = {0: 600, 1: 300, 2: MIN_TRIM_SPIKES - 1}
_SPIKE_CLUSTERS = np.repeat(list(_N_SPIKES), list(_N_SPIKES.values()))
# Takes the spikes with a deviation at one sample that is large for the cluster.
_RULE = TrimRule.peak_only(6)


def _spikes(cluster_id):
    return np.flatnonzero(cluster_id == _SPIKE_CLUSTERS)


def _waveforms():
    """Cluster 0 has deflections of many sizes at the same sample: the largest ones increase the
    SD there, and hide the next ones. Cluster 1 has one outlier."""
    rng = np.random.default_rng(0)
    data = rng.normal(size=(len(_SPIKE_CLUSTERS), _N_SAMPLES, _N_CHANNELS))
    data[_spikes(0)[5:125], 3, 0] += np.linspace(4, 40, 120)
    data[_spikes(1)[7], 3, 0] += 50
    return data


def _one_pass(data, spike_ids, rule):
    scores = ClusterScores(0, spike_ids, lambda ids: data[ids])
    while scores.pending(rule):
        scores.advance(rule)
    return scores.taken(rule)


def _by_hand(data, spike_ids, rule):
    """The spikes taken by every pass when the outliers are moved one pass after the other."""
    passes = []
    while len(found := _one_pass(data, spike_ids, rule)):
        passes.append(found)
        spike_ids = np.setdiff1d(spike_ids, found)
    return passes


def _repeated(data, spike_ids, load=None):
    def new_scores(ids):
        return ClusterScores(0, ids, load or (lambda i: data[i]))

    return RepeatedScores(new_scores(spike_ids), new_scores)


def _run(scores, rule):
    while scores.pending(rule):
        scores.advance(rule)
    return scores


# ------------------------------------------------------------------------------
# Scores
# ------------------------------------------------------------------------------


def test_repeated_scores_until_none_is_left():
    data, spike_ids = _waveforms(), _spikes(0)
    expected = _by_hand(data, spike_ids, _RULE)
    assert len(expected) >= 3

    scores = _repeated(data, spike_ids)
    assert scores.pending(_RULE) and not len(scores.taken(_RULE))
    _run(scores, _RULE)
    passes = scores.taken_by_pass(_RULE)
    assert len(passes) == len(expected)
    for a, b in zip(passes, expected):
        np.testing.assert_array_equal(a, b)
    taken = scores.taken(_RULE)
    assert len(np.unique(taken)) == len(taken)
    # Nothing is left to take, and no other spike was needed for that.
    assert not len(_one_pass(data, np.setdiff1d(spike_ids, taken), _RULE))
    assert scores.reasons(_RULE) == []
    assert scores.progress(_RULE) == (600, 600)
    assert scores.advance(_RULE) == 0


def test_repeated_scores_follow_the_rule():
    data, spike_ids = _waveforms(), _spikes(0)
    loaded = []
    scores = _repeated(data, spike_ids, load=lambda ids: loaded.append(len(ids)) or data[ids])
    n_taken = len(_run(scores, _RULE).taken(_RULE))
    # With another rule, the first pass is there at once, and the others are computed again.
    del loaded[:]
    other = TrimRule.peak_only(12)
    np.testing.assert_array_equal(scores.taken(other), _one_pass(data, spike_ids, other))
    assert not loaded and scores.pending(other)
    _run(scores, other)
    np.testing.assert_array_equal(
        scores.taken(other), np.concatenate(_by_hand(data, spike_ids, other))
    )
    assert len(scores.taken(other)) < n_taken
    # The passes of the other rule are not mixed with those of the first one.
    assert len(_run(scores, _RULE).taken(_RULE)) == n_taken
    # A rule that takes nothing, and no rule at all.
    for rule in (
        TrimRule.peak_only(1000),
        TrimRule(use_peak=False, use_amplitude=False, use_distance=False),
    ):
        assert not scores.pending(rule) and not len(scores.taken(rule))
        assert scores.reasons(rule) == []


def test_repeated_scores_stop_before_half_of_the_cluster():
    """A threshold within the noise takes spikes at every pass: the cluster must not vanish."""
    data, spike_ids = _waveforms(), _spikes(0)
    rule = TrimRule.peak_only(2.62)
    expected = _by_hand(data, spike_ids, rule)
    n = np.cumsum([len(p) for p in expected])
    assert n[0] < 300 < n[-1]
    n_kept = int(np.sum(n <= 300))
    scores = _run(_repeated(data, spike_ids), rule)
    assert len(scores.taken_by_pass(rule)) == n_kept
    assert len(scores.taken(rule)) == n[n_kept - 1]
    (reason,) = scores.reasons(rule)
    assert reason.startswith(f'stopped after {n_kept} pass')
    assert reason.endswith('more than half of the spikes would be moved')

    # The first pass is kept, as without repeating the rule.
    rule = TrimRule.peak_only(2)
    scores = _run(_repeated(data, spike_ids), rule)
    first = _one_pass(data, spike_ids, rule)
    assert len(first) > 300
    np.testing.assert_array_equal(scores.taken(rule), first)
    assert scores.reasons(rule)[0].startswith('stopped after 1 pass, ')


def test_repeated_scores_small_clusters_and_missing_data():
    data = _waveforms()
    scores = _repeated(data, _spikes(2))
    assert scores.too_few and not scores.pending(_RULE) and not len(scores.taken(_RULE))
    assert scores.reasons(_RULE) == [f'fewer than {MIN_TRIM_SPIKES} spikes']

    # Too few spikes are left for another pass.
    ids = _spikes(1)[:MIN_TRIM_SPIKES]
    scores = _run(_repeated(data, ids), _RULE)
    np.testing.assert_array_equal(scores.taken(_RULE), _spikes(1)[[7]])
    assert scores.reasons(_RULE) == [
        f'stopped after 1 pass, fewer than {MIN_TRIM_SPIKES} spikes are left'
    ]

    # No waveforms at all, and waveforms that cannot be loaded in the second pass: the preview
    # must not tell that no outlier is left.
    scores = _run(_repeated(data, _spikes(0), load=lambda ids: None), _RULE)
    assert not len(scores.taken(_RULE)) and scores.reasons(_RULE) == ['no waveforms']
    scores = _repeated(data, _spikes(0))
    while not scores.taken_by_pass(_RULE) or scores.first.pending(_RULE):
        scores.advance(_RULE)
    scores.fail('the spikes could not be loaded')
    _run(scores, _RULE)
    assert len(scores.taken_by_pass(_RULE)) == 1
    assert scores.reasons(_RULE) == ['stopped after 1 pass, the spikes could not be loaded']


# ------------------------------------------------------------------------------
# Panel and supervisor
# ------------------------------------------------------------------------------


def test_repeat_box_of_the_panel(qtbot):
    panel = OutlierPreviewPanel(TrimRule())
    qtbot.addWidget(panel)
    changed = []
    panel.repeat_changed.connect(changed.append)
    assert not panel.repeat.isChecked() and panel.repeat.focusPolicy() == Qt.NoFocus
    assert panel.repeat.toolTip()
    panel.set_repeat(True)
    assert panel.repeat.isChecked() and not changed
    panel.repeat.click()
    assert changed == [False]


def test_panel_grows_with_its_summary(qtbot):
    """The passes make the summary longer, which must not cut the instructions."""
    panel = OutlierPreviewPanel(TrimRule())
    qtbot.addWidget(panel)
    panel.show()
    panel.resize(panel.width(), panel.layout().totalHeightForWidth(panel.width()))
    before = panel.height()
    panel.set_summary('Found in 9 passes. ' * 20, 5)
    assert panel.height() > before
    assert panel.height() >= panel.layout().totalHeightForWidth(panel.width())
    # It does not shrink again while the sliders move.
    height = panel.height()
    panel.set_summary('', 0)
    assert panel.height() == height


@fixture
def make_supervisor(qtbot, tempdir):
    guis, handlers = [], []

    def make():
        gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
        guis.append(gui)
        gui.set_default_actions()
        data = _waveforms()
        s = Supervisor(
            _SPIKE_CLUSTERS.copy(),
            similarity=lambda cluster_id: [(c, 1.0) for c in _N_SPIKES if c != cluster_id],
            spike_waveforms=lambda cluster_id, ids: data[ids],
        )
        s.attach(gui)
        s.data = data
        s.trim_rule = _RULE
        with qtbot.waitExposed(gui):
            gui.show()
        s.block()
        # What the views would preview.
        s.previewed = []

        @connect(event='split_preview_changed')
        def on_split_preview_changed(sender, contains=None):
            if sender is s.outlier_preview:
                ids = np.arange(len(_SPIKE_CLUSTERS))
                s.previewed.append(None if contains is None else ids[contains(ids)])

        handlers.append(on_split_preview_changed)
        return s

    yield make
    for handler in handlers:
        unconnect(handler)
    for gui in guis:
        gui.close()
    qtbot.wait(5)


def _start(supervisor, qtbot, cluster_ids=(0,)):
    supervisor.select(list(cluster_ids))
    supervisor.block()
    supervisor.actions.get('preview_outliers').trigger()
    preview = supervisor.outlier_preview
    qtbot.waitUntil(lambda: preview.is_scored)
    return preview


def test_repeat_shows_and_moves_all_the_passes(make_supervisor, qtbot):
    supervisor = make_supervisor()
    passes = _by_hand(supervisor.data, _spikes(0), _RULE)
    expected = np.sort(np.concatenate(passes))
    preview = _start(supervisor, qtbot)
    # Off by default: the preview shows one pass.
    assert not preview.repeat and not preview.panel.repeat.isChecked()
    np.testing.assert_array_equal(supervisor.previewed[-1], np.sort(passes[0]))
    assert 'pass' not in preview.panel.summary.text()

    preview.panel.repeat.click()
    assert preview.repeat and not preview.is_scored
    assert ', pass 2 (' in preview.panel.summary.text()
    qtbot.waitUntil(lambda: preview.is_scored)
    # Every view shows all the spikes that would move, and nothing has changed yet.
    np.testing.assert_array_equal(preview.spike_ids, expected)
    np.testing.assert_array_equal(supervisor.previewed[-1], expected)
    counts = ' + '.join(str(len(p)) for p in passes)
    text = preview.panel.summary.text()
    assert f'{len(expected)} outliers in the 600 spikes of cluster 0' in text
    assert f'Found in {len(passes)} passes ({counts}). None is left after that.' in text
    assert preview.panel.apply.text() == f'Move {len(expected)} spikes to noise'
    assert not supervisor.is_dirty()

    # Unchecking the box shows the first pass again, at once.
    preview.panel.repeat.click()
    assert preview.is_scored
    np.testing.assert_array_equal(supervisor.previewed[-1], np.sort(passes[0]))
    preview.panel.repeat.click()

    # The action finishes the passes, and moves all the spikes to one cluster.
    assert not preview.is_scored
    supervisor.actions.move_outliers_to_noise()
    supervisor.block()
    after = supervisor.clustering.spike_clusters
    noise_id = after[expected[0]]
    np.testing.assert_array_equal(np.flatnonzero(after == noise_id), expected)
    assert supervisor.cluster_meta.get('group', noise_id) == 'noise'
    assert f'noise cluster {noise_id} in {len(passes)} passes.' in supervisor.gui.status_message
    # No outlier is left.
    qtbot.waitUntil(lambda: preview.is_scored)
    assert preview.is_active and not len(preview.spike_ids)
    assert '0 outliers' in preview.panel.summary.text()
    assert 'Found in' not in preview.panel.summary.text()

    # One undo step.
    supervisor.actions.undo()
    supervisor.block()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)
    qtbot.waitUntil(lambda: preview.is_scored)
    np.testing.assert_array_equal(preview.spike_ids, expected)


def test_repeat_without_the_preview(make_supervisor):
    """The shortcut moves the spikes that the preview would show, with all the passes."""
    supervisor = make_supervisor()
    supervisor.outlier_preview.repeat = True
    supervisor.select([0, 1])
    supervisor.block()
    supervisor.actions.move_outliers_to_noise()
    supervisor.block()
    passes = _by_hand(supervisor.data, _spikes(0), _RULE)
    expected = np.sort(np.r_[np.concatenate(passes), _spikes(1)[7]])
    after = supervisor.clustering.spike_clusters
    noise_id = after[expected[0]]
    np.testing.assert_array_equal(np.flatnonzero(after == noise_id), expected)
    message = supervisor.gui.status_message
    assert f'from 2 clusters to the new noise cluster {noise_id} in {len(passes)} passes.' in (
        message
    )
    assert 'stopped' not in message
    assert not supervisor.previewed and supervisor.outlier_preview.panel is None

    # One undo step.
    supervisor.actions.undo()
    supervisor.block()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)


def test_repeat_without_the_preview_tells_when_it_stops_early(make_supervisor):
    supervisor = make_supervisor()
    supervisor.trim_rule = TrimRule.peak_only(2.62)
    supervisor.outlier_preview.repeat = True
    supervisor.select([0])
    supervisor.block()
    supervisor.actions.move_outliers_to_noise()
    supervisor.block()
    message = supervisor.gui.status_message
    assert 'Cluster 0: stopped after' in message and 'more than half' in message
    # At most half of the 600 spikes of the cluster are moved.
    n_left = np.sum(supervisor.clustering.spike_clusters == supervisor.selected[0])
    assert 300 <= n_left < 600


def test_repeat_with_several_clusters_and_sliders(make_supervisor, qtbot):
    supervisor = make_supervisor()
    supervisor.outlier_preview.repeat = True
    preview = _start(supervisor, qtbot, [0, 1, 2])
    assert preview.panel.repeat.isChecked()
    passes = _by_hand(supervisor.data, _spikes(0), _RULE)
    expected = np.sort(np.r_[np.concatenate(passes), _spikes(1)[7]])
    np.testing.assert_array_equal(preview.spike_ids, expected)
    text = preview.panel.summary.text()
    assert f'({len(passes[0]) + 1} + {len(passes[1])}' in text
    assert 'None is left' in text and 'Cluster 2: fewer than' in text

    # A slider shows its first pass at once. The next passes wait until it stops.
    slider = preview.panel.rows['peak'].slider
    slider.setValue(slider.value() + 6)
    rule = supervisor.trim_rule
    assert rule.n_sds == 12
    first = np.sort(np.r_[_one_pass(supervisor.data, _spikes(0), rule), _spikes(1)[7]])
    np.testing.assert_array_equal(supervisor.previewed[-1], first)
    assert preview._timer.interval() == int(1000 * preview.repeat_delay)
    qtbot.waitUntil(lambda: preview.is_scored)
    expected = np.concatenate(_by_hand(supervisor.data, _spikes(0), rule))
    np.testing.assert_array_equal(preview.spike_ids, np.sort(np.r_[expected, _spikes(1)[7]]))


def test_repeat_tells_when_it_stops_early(make_supervisor, qtbot):
    supervisor = make_supervisor()
    supervisor.trim_rule = TrimRule.peak_only(2.62)
    supervisor.outlier_preview.repeat = True
    preview = _start(supervisor, qtbot)
    text = preview.panel.summary.text()
    assert 0 < len(preview.spike_ids) <= 300
    assert 'None is left' not in text
    assert 'Cluster 0: stopped after' in text and 'more than half' in text


def test_repeat_is_remembered(make_supervisor, qtbot):
    supervisor = make_supervisor()
    preview = _start(supervisor, qtbot)
    preview.panel.repeat.click()
    gui = supervisor.gui
    gui.close()
    assert not preview._repeated
    assert gui.state['repeat_outlier_preview'] is True
    supervisor = make_supervisor()
    assert supervisor.outlier_preview.repeat
