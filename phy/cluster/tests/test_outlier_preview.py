"""Test the scores of the trim rule and the outlier preview."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from dataclasses import replace

import numpy as np
from phylib.utils import connect, emit, unconnect
from pytest import fixture, mark, raises

from phy.gui import GUI
from phy.gui.qt import Qt

from .._noise_rules import (
    MIN_TRIM_SPIKES,
    ClusterScores,
    NoiseRulesDialog,
    OutlierPreviewPanel,
    TrimRule,
    feature_distances,
    feature_reference,
    iter_feature_distances,
    iter_outlier_scores,
    outlier_reference,
    outlier_scores,
    trim_rule_from_state,
    trim_rule_to_state,
)
from ..supervisor import Supervisor

# ------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------

_N_SAMPLES, _N_CHANNELS, _N_PCS = 30, 4, 3
_N_SPIKES = {0: 400, 1: 2500, 2: MIN_TRIM_SPIKES - 1, 3: 300}
_SPIKE_CLUSTERS = np.repeat(list(_N_SPIKES), list(_N_SPIKES.values()))


def _spikes(cluster_id, indices=slice(None)):
    return np.flatnonzero(np.equal(_SPIKE_CLUSTERS, cluster_id))[indices]


# Spikes without the spike of their cluster, and spikes with a slow deflection on every channel
# that is small at every sample.
_MISSING = {0: _spikes(0, [5, 77, 300]), 1: _spikes(1, [10, 1800])}
_SLOW = {0: _spikes(0, [40, 200]), 1: _spikes(1, [2400])}
_OUTLIERS = {c: np.sort(np.r_[_MISSING[c], _SLOW[c]]) for c in (0, 1)}


def _template(scale=30.0):
    """A spike on the first two channels, large against a noise SD of 1."""
    t = np.arange(_N_SAMPLES)
    template = np.zeros((_N_SAMPLES, _N_CHANNELS))
    template[:, 0] = -scale * np.exp(-0.5 * ((t - 15) / 2.0) ** 2)
    template[:, 1] = 0.5 * template[:, 0]
    return template


def _waveforms():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(len(_SPIKE_CLUSTERS), _N_SAMPLES, _N_CHANNELS))
    template = _template()
    missing = np.concatenate(list(_MISSING.values()))
    has_spike = ~np.isin(np.arange(len(data)), missing)
    # The amplitude of the spikes varies by 10%.
    amplitude = 1 + 0.1 * rng.normal(size=len(data))
    data[has_spike] += amplitude[has_spike, np.newaxis, np.newaxis] * template
    # 6 SDs at every sample: far below 20 SDs anywhere.
    data[np.concatenate(list(_SLOW.values()))] += 6.0
    return data.astype(np.float32)


def _features():
    """Features with an SD of 1, far away for the outliers, and missing on the last channel
    for some spikes."""
    rng = np.random.default_rng(1)
    data = rng.normal(size=(len(_SPIKE_CLUSTERS), _N_CHANNELS, _N_PCS))
    for ids in _OUTLIERS.values():
        data[ids, 0, :] += 15
    data[::7, -1, :] = np.nan
    return data


def _scores(data, **kwargs):
    ids = np.arange(len(data))
    out = list(iter_outlier_scores(ids, lambda i: data[i], **kwargs))
    assert np.array_equal(np.concatenate([o[0] for o in out]), ids)
    return [np.concatenate([o[i] for o in out]) for i in (1, 2, 3)]


# ------------------------------------------------------------------------------
# Scores
# ------------------------------------------------------------------------------


def test_outlier_scores():
    data = _waveforms()[_spikes(0)]
    missing = np.isin(_spikes(0), _MISSING[0])
    slow = np.isin(_spikes(0), _SLOW[0])
    peak, amplitude, distance = _scores(data)

    # A waveform without the spike has an amplitude around 0, the others around 1.
    assert np.all(np.abs(amplitude[missing]) < 0.15)
    assert np.all(amplitude[~missing] >= 0.6)
    # A deflection that lasts is far from the mean waveform as a whole, but at no sample.
    assert np.all(distance[slow] > 20)
    assert np.all(peak[slow] < 12)
    assert np.all(distance[~slow & ~missing] < 6)
    # The default rule takes exactly the outliers, and its first criterion the missing spikes.
    rule = TrimRule()
    np.testing.assert_array_equal(rule.matches(peak, amplitude, distance), missing | slow)
    only = replace(rule, use_distance=False, use_peak=False)
    np.testing.assert_array_equal(only.matches(peak, amplitude, distance), missing)
    assert not replace(only, use_amplitude=False).matches(peak, amplitude, distance).any()

    # The batches do not change the values.
    for a, b in zip(_scores(data), _scores(data, batch_size=37)):
        np.testing.assert_allclose(a, b)


def test_outlier_scores_reference():
    data = _waveforms()[_spikes(0)]
    reference = outlier_reference(data)
    # The mean waveform is kept at its largest points only.
    assert np.count_nonzero(reference.template[:, 0])
    assert not np.count_nonzero(reference.template[:, 2:])
    peak, amplitude, distance = outlier_scores(data, reference)
    assert peak.shape == amplitude.shape == distance.shape == (len(data),)
    # A flat cluster has no amplitude to compare with: no spike is missing.
    flat = np.random.default_rng(2).normal(size=(100, _N_SAMPLES, _N_CHANNELS))
    flat[..., :] *= 0
    peak, amplitude, distance = outlier_scores(flat, outlier_reference(flat))
    assert np.all(amplitude == 1) and not peak.any() and not distance.any()


def test_small_spikes_are_not_missing():
    """In a cluster of spikes as small as the noise, the amplitudes spread down to zero: a
    small amplitude is usual, and tells nothing."""
    rng = np.random.default_rng(3)
    data = rng.normal(size=(500, _N_SAMPLES, _N_CHANNELS)) + _template(scale=1.0)
    raw = data.reshape((500, -1)) @ _template(1.0).ravel() / np.sum(_template(1.0) ** 2)
    _, amplitude, _ = _scores(data)
    rule = TrimRule(use_peak=False, use_distance=False)
    # Many spikes have less than 25% of the mean amplitude, and none is taken.
    assert np.sum(raw < 0.25) > 20
    assert rule.matches(None, amplitude, None).sum() <= 2


def test_feature_distances():
    features = _features()[_spikes(0)]
    outliers = np.isin(_spikes(0), _OUTLIERS[0])
    reference = feature_reference(features)
    distance = feature_distances(features, reference)
    assert np.all(distance[outliers] > 20)
    assert np.all(distance[~outliers] < 10)
    # A spike without any feature is not an outlier.
    features[3] = np.nan
    assert feature_distances(features, reference)[3] == 0
    # A feature that most spikes lack is not compared.
    features[: len(features) // 2 + 20, 1, :] = np.nan
    assert feature_reference(features).dims.sum() == (_N_CHANNELS - 1) * _N_PCS

    # Batches, and features that are not available.
    ids = np.arange(len(features))
    features = _features()[_spikes(0)]
    out = list(iter_feature_distances(ids, lambda i: features[i], batch_size=90))
    assert len(out) == 5
    np.testing.assert_allclose(np.concatenate([d for _, d in out]), distance)
    assert next(iter_feature_distances(ids, lambda i: None))[1] is None
    # Too few spikes with features for a covariance.
    assert feature_reference(features[:10]) is None
    assert feature_reference(np.full((100, _N_CHANNELS, _N_PCS), np.nan)) is None


# ------------------------------------------------------------------------------
# Rule
# ------------------------------------------------------------------------------


def test_trim_rule_criteria():
    rule = TrimRule()
    assert (rule.min_amplitude, rule.max_distance, rule.max_pca_distance) == (0.25, 10, 20)
    assert rule.is_used and rule.needs_waveforms and not rule.needs_features
    assert rule.condition == (
        'below 25% of the amplitude of the cluster, at a distance above 10 or beyond 20 SD'
    )
    pca = replace(rule, distance_method='pca', use_peak=False, use_amplitude=False)
    assert pca.needs_features and not pca.needs_waveforms
    assert pca.distance_threshold == 20
    assert pca.condition == 'at a distance above 20 (PCA)'
    assert TrimRule.peak_only(12).condition == 'beyond 12 SD'
    none = TrimRule(use_peak=False, use_amplitude=False, use_distance=False)
    assert not none.is_used and not none.matches(np.ones(3), np.zeros(3), np.ones(3)).any()

    for kwargs in (
        {'min_amplitude': 0},
        {'min_amplitude': 1.5},
        {'max_distance': -1},
        {'max_pca_distance': 'x'},
        {'distance_method': 'ica'},
    ):
        with raises(ValueError):
            TrimRule(**kwargs)

    rule = TrimRule(
        n_sds=15, min_amplitude=0.4, max_distance=6, max_pca_distance=9, use_peak=False
    )
    rule = replace(rule, distance_method='pca', selected_only=True)
    assert trim_rule_from_state({'trim_rule': trim_rule_to_state(rule)}) == rule
    # A state saved before the criteria were added.
    old = {'trim_rule': {'n_sds': 15.5, 'selected_only': True}}
    assert trim_rule_from_state(old) == TrimRule(n_sds=15.5, selected_only=True)
    assert trim_rule_from_state({'trim_rule': {'distance_method': 'x'}}) == TrimRule()


def test_cluster_scores_compute_what_the_rule_needs():
    data, features = _waveforms(), _features()
    calls = {'waveforms': 0, 'features': 0}

    def load(kind, array):
        def f(spike_ids):
            calls[kind] += 1
            return array[spike_ids]

        return f

    scores = ClusterScores(1, _spikes(1), load('waveforms', data), load('features', features))
    rms = TrimRule()
    pca = replace(rms, distance_method='pca', use_peak=False, use_amplitude=False)
    assert scores.pending(pca) and scores.progress(pca) == (0, 2500)
    while scores.pending(pca):
        assert scores.advance(pca)
    # The features alone are loaded: the reference and one batch.
    assert calls == {'waveforms': 0, 'features': 2}
    assert not scores.advance(pca)
    np.testing.assert_array_equal(scores.taken(pca), _OUTLIERS[1])
    assert not len(scores.taken(rms))

    # The waveforms come in batches, and the rule takes spikes among those tested so far.
    assert scores.pending(rms)
    assert scores.advance(rms) == 1000
    np.testing.assert_array_equal(scores.taken(rms), _spikes(1, [10]))
    assert scores.progress(rms) == (1000, 2500)
    while scores.pending(rms):
        scores.advance(rms)
    np.testing.assert_array_equal(scores.taken(rms), _OUTLIERS[1])
    assert scores.reasons(rms) == []
    # Both kinds of values, each for its criteria.
    both = replace(rms, distance_method='pca')
    assert scores.progress(both) == (5000, 5000)
    np.testing.assert_array_equal(scores.taken(both), _OUTLIERS[1])

    # Missing data and small clusters.
    scores = ClusterScores(0, _spikes(0), lambda ids: None, None)
    assert scores.pending(rms) and not scores.advance(rms) and not scores.pending(rms)
    assert scores.reasons(rms) == ['no waveforms']
    assert not scores.advance(pca) and scores.reasons(pca) == ['no features']
    assert not len(scores.taken(rms))
    scores = ClusterScores(2, _spikes(2), load('waveforms', data))
    assert not scores.pending(rms)
    assert scores.reasons(rms) == [f'fewer than {MIN_TRIM_SPIKES} spikes']


# ------------------------------------------------------------------------------
# Dialog and panel
# ------------------------------------------------------------------------------


def test_trim_row_criteria(qtbot):
    rule = TrimRule(max_distance=6, max_pca_distance=30, use_peak=False)
    dialog = NoiseRulesDialog((), trim_rule=rule)
    qtbot.addWidget(dialog)
    row = dialog.trim_row
    changed, previews = [], []
    dialog.trim_rule_changed.connect(changed.append)
    dialog.preview_requested.connect(previews.append)
    assert row.rule() == rule
    assert not row.use['peak'].isChecked() and not row.thresholds['peak'].isEnabled()
    assert (row.thresholds['amplitude'].value(), row.thresholds['distance'].value()) == (25, 6)

    row.thresholds['amplitude'].setValue(40)
    assert changed[-1] == replace(rule, min_amplitude=0.4)
    # Each distance method has its own threshold.
    row.method.setCurrentIndex(1)
    assert changed[-1] == replace(rule, min_amplitude=0.4, distance_method='pca')
    assert row.thresholds['distance'].value() == 30
    row.thresholds['distance'].setValue(12)
    row.method.setCurrentIndex(0)
    assert changed[-1] == replace(rule, min_amplitude=0.4, max_pca_distance=12)
    assert row.thresholds['distance'].value() == 6
    assert 'at a distance above 6' in row.apply.toolTip()

    # Without any criterion, there is nothing to apply.
    for name in ('amplitude', 'distance'):
        row.use[name].setChecked(False)
    assert not row.apply.isEnabled() and not row.method.isEnabled()
    row.use['distance'].setChecked(True)
    assert row.apply.isEnabled()

    # A rule changed in the preview is shown without another signal.
    n = len(changed)
    dialog.set_trim_rule(TrimRule(n_sds=33))
    assert row.rule() == TrimRule(n_sds=33) and len(changed) == n
    qtbot.mouseClick(row.preview, Qt.LeftButton)
    assert previews == [True] and row.preview.isChecked()
    dialog.set_preview_checked(False)
    assert not row.preview.isChecked()


def test_outlier_preview_panel(qtbot):
    panel = OutlierPreviewPanel(
        TrimRule(), toggle_key='Shift+O', apply_key='Ctrl+Shift+O', wheel_gesture='Shift+wheel'
    )
    qtbot.addWidget(panel)
    changed, applied, closed = [], [], []
    panel.rule_changed.connect(changed.append)
    panel.apply_requested.connect(lambda: applied.append(True))
    panel.closed.connect(lambda: closed.append(True))

    # The panel tells how to use the preview, with the keys.
    text = panel.instructions.text()
    for words in ('Drag a slider', 'mouse wheel', 'Shift+wheel', 'Ctrl+Shift+O', 'Shift+O'):
        assert words in text
    # It never takes the keyboard from the shortcuts of the GUI.
    assert panel.testAttribute(Qt.WA_ShowWithoutActivating)
    assert all(row.slider.focusPolicy() == Qt.NoFocus for row in panel.rows.values())

    rows = panel.rows
    assert rows['amplitude'].text.text() == '25 %'
    assert rows['distance'].text.text() == '10' and rows['peak'].text.text() == '20 SD'
    # Dragging a slider, or the wheel over it, moves its value.
    rows['amplitude'].slider.setValue(rows['amplitude'].slider.value() + 15)
    assert changed[-1] == TrimRule(min_amplitude=0.4)
    assert rows['amplitude'].text.text() == '40 %'
    # The wheel in a view moves the threshold changed last, shown in bold.
    assert panel.target == 'amplitude' and rows['amplitude'].use.font().bold()
    rows['distance'].slider.setValue(rows['distance'].position(12))
    assert panel.target == 'distance' and not rows['amplitude'].use.font().bold()
    assert panel.adjust(-2)
    assert changed[-1] == TrimRule(min_amplitude=0.4, max_distance=11)
    assert panel.adjust(1, 'peak') and changed[-1].n_sds == 21
    # A criterion that is not used does not move.
    rows['peak'].use.setChecked(False)
    assert not changed[-1].use_peak and not rows['peak'].slider.isEnabled()
    assert not panel.adjust(1, 'peak')
    # The other distance has its own threshold.
    panel.method.setCurrentIndex(1)
    assert changed[-1].distance_method == 'pca' and rows['distance'].text.text() == '20'
    assert changed[-1].max_distance == 11

    # A threshold outside the slider is kept until the slider moves.
    rule = TrimRule(n_sds=500)
    n = len(changed)
    panel.set_rule(rule)
    assert panel.rule() == rule and len(changed) == n
    rows['amplitude'].slider.setValue(9)
    assert changed[-1] == TrimRule(n_sds=500, min_amplitude=0.1)

    panel.set_summary('3 outliers', 3)
    assert panel.apply.isEnabled() and panel.apply.text() == 'Move 3 spikes to noise'
    qtbot.mouseClick(panel.apply, Qt.LeftButton)
    assert applied == [True]
    panel.set_summary('None', 0)
    assert not panel.apply.isEnabled()
    panel.show()
    qtbot.mouseClick(panel.leave, Qt.LeftButton)
    assert closed == [True]


# ------------------------------------------------------------------------------
# Supervisor
# ------------------------------------------------------------------------------


class _View:
    """Stands for a view of the GUI: it previews the split selections of its GUI."""

    def __init__(self, gui):
        self.gui = gui


class _Wheel:
    """A mouse wheel event of a canvas."""

    def __init__(self, delta, modifiers):
        self.delta, self.modifiers = delta, modifiers


@fixture
def make_supervisor(qtbot, tempdir):
    guis, handlers = [], []

    def make(waveforms=True, features=True):
        gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
        guis.append(gui)
        gui.set_default_actions()
        data, feats = _waveforms(), _features()
        s = Supervisor(
            _SPIKE_CLUSTERS.copy(),
            similarity=lambda cluster_id: [(c, 1.0) for c in _N_SPIKES if c != cluster_id],
            spike_waveforms=(lambda cluster_id, ids: data[ids]) if waveforms else None,
            spike_features=(lambda cluster_id, ids: feats[ids]) if features else None,
        )
        s.attach(gui)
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
    assert preview.is_active
    qtbot.waitUntil(lambda: preview.is_scored)
    return preview


def test_outlier_preview_action(make_supervisor, qtbot):
    supervisor = make_supervisor()
    action = supervisor.actions.get('preview_outliers')
    assert action.shortcut().toString() == 'Shift+O'
    assert action.isCheckable() and not action.icon().isNull()
    assert action in supervisor.action_creator.curation_toolbar.actions()
    assert supervisor.actions.get('move_outliers_to_noise').shortcut().toString() == (
        'Ctrl+Shift+O'
    )
    preview = _start(supervisor, qtbot)
    assert action.isChecked()

    # The spikes that the rule takes are previewed like a split selection.
    np.testing.assert_array_equal(preview.spike_ids, _OUTLIERS[0])
    np.testing.assert_array_equal(supervisor.previewed[-1], _OUTLIERS[0])
    assert list(preview._own_split_preview_spikes()) == [0]
    # The panel and the status bar tell what is shown and how to leave.
    panel = preview.panel
    assert panel.isVisible() and panel.parent() is supervisor.gui
    assert panel.summary.text() == '5 outliers in the 400 spikes of cluster 0 (1.2%).'
    assert panel.apply.text() == 'Move 5 spikes to noise'
    assert 'Shift+O' in panel.instructions.text()
    assert 'OUTLIER PREVIEW' in preview._indicator.text()
    assert 'Shift+O' in preview._indicator.text()
    assert 'Nothing has changed' in supervisor.gui.status_message
    # Nothing has changed.
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)
    assert not supervisor.is_dirty()

    action.trigger()
    assert not preview.is_active and not action.isChecked()
    assert supervisor.previewed[-1] is None
    assert not panel.isVisible() and preview._indicator is None
    # The events of the supervisor no longer reach the preview.
    n = len(supervisor.previewed)
    supervisor.select([1])
    supervisor.block()
    assert len(supervisor.previewed) == n and not preview._jobs


def test_outlier_preview_thresholds_are_live(make_supervisor, qtbot):
    supervisor = make_supervisor()
    preview = _start(supervisor, qtbot)
    panel = preview.panel
    rows = panel.rows
    loaded = []
    load = supervisor.spike_waveforms
    supervisor.spike_waveforms = lambda c, ids: loaded.append(c) or load(c, ids)

    # Without the distance, the spikes with a slow deflection are no longer outliers.
    rows['distance'].use.setChecked(False)
    np.testing.assert_array_equal(supervisor.previewed[-1], _MISSING[0])
    assert not supervisor.trim_rule.use_distance
    rows['distance'].use.setChecked(True)
    # A threshold within the noise takes many spikes, at once and without loading anything.
    rows['distance'].slider.setValue(rows['distance'].position(1))
    assert supervisor.trim_rule.max_distance == 1
    assert len(supervisor.previewed[-1]) > 40
    assert '(1' in panel.summary.text() or '(2' in panel.summary.text()
    rows['distance'].slider.setValue(rows['distance'].position(10))
    np.testing.assert_array_equal(supervisor.previewed[-1], _OUTLIERS[0])
    assert not loaded

    # The mouse wheel in a view moves the threshold changed last.
    before = supervisor.trim_rule.max_distance
    preview._wheel.on_mouse_wheel(_Wheel(1, ('Shift',)))
    assert supervisor.trim_rule.max_distance == before + 0.5
    preview._wheel.on_mouse_wheel(_Wheel(-1, ('Shift',)))
    preview._wheel.on_mouse_wheel(_Wheel(-1, ()))
    preview._wheel.on_mouse_wheel(_Wheel(-1, ('Control',)))
    assert supervisor.trim_rule.max_distance == before

    # The dialog shows the same rule, and changes the preview too.
    supervisor.actions.get('noise_rules').trigger()
    dialog = supervisor._noise_rules_dialog
    assert dialog.trim_row.preview.isChecked()
    assert dialog.trim_row.rule() == supervisor.trim_rule
    dialog.trim_row.use['distance'].setChecked(False)
    assert not rows['distance'].use.isChecked()
    np.testing.assert_array_equal(supervisor.previewed[-1], _MISSING[0])
    rows['distance'].use.setChecked(True)
    assert dialog.trim_row.use['distance'].isChecked()
    np.testing.assert_array_equal(supervisor.previewed[-1], _OUTLIERS[0])
    # The button of the dialog leaves the preview.
    qtbot.mouseClick(dialog.trim_row.preview, Qt.LeftButton)
    assert not preview.is_active and not dialog.trim_row.preview.isChecked()
    assert not supervisor.actions.get('preview_outliers').isChecked()


def test_outlier_preview_with_pca(make_supervisor, qtbot):
    supervisor = make_supervisor()
    preview = _start(supervisor, qtbot)
    loaded = []
    load = supervisor.spike_waveforms
    supervisor.spike_waveforms = lambda c, ids: loaded.append(c) or load(c, ids)
    preview.panel.method.setCurrentIndex(1)
    assert supervisor.trim_rule.distance_method == 'pca'
    qtbot.waitUntil(lambda: preview.is_scored)
    np.testing.assert_array_equal(supervisor.previewed[-1], _OUTLIERS[0])
    # With the distance alone, the waveforms are not needed.
    for name in ('amplitude', 'peak'):
        preview.panel.rows[name].use.setChecked(False)
    supervisor.select([3])
    supervisor.block()
    qtbot.waitUntil(lambda: preview.is_scored)
    assert not loaded
    assert '0 outliers in the 300 spikes of cluster 3' in preview.panel.summary.text()
    preview.set_distance_method('rms')
    assert preview.panel.method.currentIndex() == 0
    qtbot.waitUntil(lambda: preview.is_scored)
    assert loaded


def test_outlier_preview_follows_the_selection(make_supervisor, qtbot):
    supervisor = make_supervisor()
    preview = _start(supervisor, qtbot)
    supervisor.select([1])
    supervisor.block()
    qtbot.waitUntil(lambda: preview.is_scored)
    # A large cluster is scored batch by batch, between Qt events.
    preview._jobs = {}
    preview._restart()
    assert not preview.is_scored
    assert 'Scoring the 2,500 spikes of cluster 1' in preview.panel.summary.text()
    qtbot.waitUntil(lambda: preview.is_scored)
    np.testing.assert_array_equal(supervisor.previewed[-1], _OUTLIERS[1])

    # Several clusters, one of them too small.
    supervisor.select([0, 1, 2])
    supervisor.block()
    qtbot.waitUntil(lambda: preview.is_scored)
    np.testing.assert_array_equal(preview.spike_ids, np.r_[_OUTLIERS[0], _OUTLIERS[1]])
    text = preview.panel.summary.text()
    assert '8 outliers in the 2,900 spikes of 2 clusters (0.3%)' in text
    assert 'By cluster: 5 in 0, 3 in 1.' in text
    assert f'Cluster 2: fewer than {MIN_TRIM_SPIKES} spikes.' in text
    assert set(preview._own_split_preview_spikes()) == {0, 1}

    supervisor.select([3])
    supervisor.block()
    qtbot.waitUntil(lambda: preview.is_scored)
    assert not len(preview.spike_ids) and not preview.panel.apply.isEnabled()
    assert '0 outliers in the 300 spikes of cluster 3 (0.0%).' in preview.panel.summary.text()


def test_move_outliers_to_noise(make_supervisor, qtbot):
    supervisor = make_supervisor()
    preview = _start(supervisor, qtbot, [0, 1])
    qtbot.mouseClick(preview.panel.apply, Qt.LeftButton)
    supervisor.block()
    spike_clusters = supervisor.clustering.spike_clusters.copy()
    moved = np.r_[_OUTLIERS[0], _OUTLIERS[1]]
    noise_id = spike_clusters[moved[0]]
    np.testing.assert_array_equal(np.flatnonzero(spike_clusters == noise_id), moved)
    assert supervisor.cluster_meta.get('group', noise_id) == 'noise'
    rest = [int(spike_clusters[_spikes(c, 0)]) for c in (0, 1)]
    assert noise_id not in rest and not set(rest) & {0, 1}
    # The same units stay selected, and the preview goes on with them.
    assert supervisor.selected == rest
    assert preview.is_active
    qtbot.waitUntil(lambda: preview.is_scored)
    assert not len(preview.spike_ids)
    assert '0 outliers' in preview.panel.summary.text()
    # The status bar still tells what was moved.
    assert f'Moved 8 spikes {supervisor.trim_rule.condition} from 2 clusters to the new noise' in (
        supervisor.gui.status_message
    )

    # One undo step.
    supervisor.actions.undo()
    supervisor.block()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)
    assert supervisor.selected == [0, 1]
    qtbot.waitUntil(lambda: preview.is_scored)
    np.testing.assert_array_equal(preview.spike_ids, moved)


def test_move_outliers_shortcut_without_the_preview(make_supervisor, qtbot):
    supervisor = make_supervisor()
    supervisor.trim_rule = replace(supervisor.trim_rule, use_distance=False)
    action = supervisor.actions.get('move_outliers_to_noise')
    assert action in supervisor.gui.get_menu('&Edit').actions()
    # Holding the keys down must not move more spikes.
    assert not action.autoRepeat()
    supervisor.select([0, 2])
    supervisor.block()

    qtbot.keyClick(supervisor.gui, Qt.Key_O, Qt.ControlModifier | Qt.ShiftModifier)
    supervisor.block()
    # The last thresholds are used, and only in the selected clusters.
    spike_clusters = supervisor.clustering.spike_clusters.copy()
    noise_id = spike_clusters[_MISSING[0][0]]
    np.testing.assert_array_equal(np.flatnonzero(spike_clusters == noise_id), _MISSING[0])
    np.testing.assert_array_equal(spike_clusters[_spikes(1)], 1)
    assert supervisor.cluster_meta.get('group', noise_id) == 'noise'
    # The same units stay selected.
    assert supervisor.selected == [int(spike_clusters[_spikes(0, 0)]), 2]
    message = supervisor.gui.status_message
    assert f'Moved 3 spikes {supervisor.trim_rule.condition} from 1 cluster to' in message
    assert f'1 cluster not trimmed: fewer than {MIN_TRIM_SPIKES} spikes.' in message
    # Neither the preview nor its window nor the dialog was opened, and no choice has changed.
    preview = supervisor.outlier_preview
    assert not preview.is_active and preview.panel is None and not supervisor.previewed
    assert supervisor._noise_rules_dialog is None
    assert not supervisor.trim_rule.selected_only

    # One undo step.
    supervisor.actions.undo()
    supervisor.block()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)
    assert supervisor.selected == [0, 2]


def test_move_outliers_without_the_preview_changes_nothing(make_supervisor, qtbot):
    supervisor = make_supervisor()

    def move():
        supervisor.actions.move_outliers_to_noise()
        supervisor.block()
        np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)
        return supervisor.gui.status_message

    # Without a selection, and in a cluster without outliers.
    assert 'Select a cluster' in move()
    supervisor.select([3])
    supervisor.block()
    assert move().startswith('No spike is below 25%')
    # A threshold within the noise would take the cluster apart, and nobody looks at it.
    rule = supervisor.trim_rule
    supervisor.trim_rule = TrimRule.peak_only(0.5)
    assert 'more than half of the spikes would be moved' in move()
    supervisor.trim_rule = replace(rule, use_amplitude=False, use_distance=False, use_peak=False)
    assert 'No criterion is checked' in move()
    supervisor.trim_rule = rule
    assert not supervisor.is_dirty()

    # The outliers of a noise cluster are already noise.
    supervisor.select([0])
    supervisor.block()
    supervisor.actions.move_best_to_noise()
    supervisor.block()
    supervisor.select([0])
    supervisor.block()
    assert 'Select a cluster that is not noise' in move()

    # The merge preview and Merge mode show clusters that do not exist.
    supervisor.select([0, 1])
    supervisor.block()
    supervisor.actions.get('preview_merge').trigger()
    supervisor.actions.get('move_outliers_to_noise').trigger()
    assert supervisor.merge_preview.is_active
    supervisor.merge_preview.exit()
    np.testing.assert_array_equal(supervisor.clustering.spike_clusters, _SPIKE_CLUSTERS)
    supervisor.toggle_merge_mode()
    supervisor.block()
    assert supervisor.move_outliers_to_noise() is None
    move()


def test_move_outliers_without_the_preview_and_waveforms(make_supervisor):
    supervisor = make_supervisor(waveforms=False, features=False)
    supervisor.select([0])
    supervisor.block()
    supervisor.actions.move_outliers_to_noise()
    supervisor.block()
    assert 'no spike waveforms' in supervisor.gui.status_message

    # The features alone are enough when the distance is measured with them.
    supervisor = make_supervisor(waveforms=False)
    supervisor.trim_rule = TrimRule(distance_method='pca', use_peak=False, use_amplitude=False)
    supervisor.select([0])
    supervisor.block()
    supervisor.actions.move_outliers_to_noise()
    supervisor.block()
    changed = supervisor.clustering.spike_clusters[_OUTLIERS[0]]
    assert len(np.unique(changed)) == 1
    assert np.sum(supervisor.clustering.spike_clusters == changed[0]) == len(_OUTLIERS[0])


def test_split_takes_the_previewed_outliers(make_supervisor, qtbot):
    supervisor = make_supervisor()
    preview = _start(supervisor, qtbot)
    supervisor.actions.split()
    supervisor.block()
    spike_clusters = supervisor.clustering.spike_clusters
    split_off = np.unique(spike_clusters[_OUTLIERS[0]])
    assert len(split_off) == 1
    np.testing.assert_array_equal(np.flatnonzero(spike_clusters == split_off[0]), _OUTLIERS[0])
    assert preview.is_active


def test_move_outliers_scores_the_remaining_spikes(make_supervisor, qtbot):
    supervisor = make_supervisor()
    preview = _start(supervisor, qtbot, [1])
    # The scores are not all there yet.
    preview._jobs = {}
    preview._restart()
    assert not preview.is_scored
    supervisor.actions.move_outliers_to_noise()
    supervisor.block()
    spike_clusters = supervisor.clustering.spike_clusters
    assert len(np.unique(spike_clusters[_OUTLIERS[1]])) == 1
    assert np.sum(spike_clusters == spike_clusters[_OUTLIERS[1][0]]) == len(_OUTLIERS[1])


def test_outlier_preview_ends_with_other_modes(make_supervisor, qtbot):
    supervisor = make_supervisor()
    preview = _start(supervisor, qtbot, [0, 1])
    action = supervisor.actions.get('preview_outliers')

    # A lasso or split boxes started in a view of this GUI replace the preview.
    emit('split_selection_activated', _View(None))
    assert preview.is_active
    emit('split_selection_activated', _View(supervisor.gui))
    assert not preview.is_active and not action.isChecked()
    assert 'split selection' in supervisor.gui.status_message

    # Starting the preview ends the split selections of the views.
    activated = []

    @connect(event='split_selection_activated')
    def on_split_selection_activated(sender):
        activated.append(sender)

    action.trigger()
    unconnect(on_split_selection_activated)
    assert activated == [preview] and preview.is_active

    # The merge preview shows a cluster that does not exist.
    supervisor.actions.get('preview_merge').trigger()
    assert supervisor.merge_preview.is_active and not preview.is_active
    assert not action.isChecked()
    action.trigger()
    assert not preview.is_active and 'merge preview' in supervisor.gui.status_message
    supervisor.merge_preview.exit()

    action.trigger()
    assert preview.is_active
    supervisor.toggle_merge_mode()
    supervisor.block()
    assert not preview.is_active and not action.isChecked()
    action.trigger()
    assert not preview.is_active and 'Merge mode' in supervisor.gui.status_message
    assert not action.isChecked()


def test_outlier_preview_panel_close_and_gui_close(make_supervisor, qtbot):
    supervisor = make_supervisor()
    preview = _start(supervisor, qtbot)
    preview.panel.close()
    assert not preview.is_active
    assert not supervisor.actions.get('preview_outliers').isChecked()
    preview = _start(supervisor, qtbot)
    preview.panel.rows['amplitude'].slider.setValue(39)
    gui = supervisor.gui
    gui.close()
    assert not preview.is_active and preview.panel is None and not preview._handlers
    # The thresholds are remembered.
    assert gui.state['trim_rule'] == trim_rule_to_state(supervisor.trim_rule)
    assert gui.state['trim_rule']['min_amplitude'] == 0.4


@mark.parametrize('features', [True, False])
def test_outlier_preview_without_waveforms(make_supervisor, qtbot, features):
    supervisor = make_supervisor(waveforms=False, features=features)
    supervisor.select([0])
    supervisor.block()
    action = supervisor.actions.get('preview_outliers')
    action.trigger()
    preview = supervisor.outlier_preview
    if not features:
        assert not preview.is_active and not action.isChecked()
        assert 'no spike waveforms' in supervisor.gui.status_message
        return
    # The features alone give the distance, once it is measured with them.
    qtbot.waitUntil(lambda: preview.is_scored)
    assert 'Cluster 0: no waveforms.' in preview.panel.summary.text()
    assert not len(preview.spike_ids)
    preview.set_distance_method('pca')
    qtbot.waitUntil(lambda: preview.is_scored)
    np.testing.assert_array_equal(preview.spike_ids, _OUTLIERS[0])


def test_outlier_preview_tells_when_not_all_are_drawn(make_supervisor, qtbot):
    supervisor = make_supervisor()

    class WaveformView:
        waveforms_type = 'waveforms'

    supervisor.gui._views.append(view := WaveformView())
    try:
        preview = _start(supervisor, qtbot)
        assert len(preview.spike_ids) == 5
        assert 'draws' not in preview.panel.summary.text()
        preview.max_preview_waveforms = 4
        preview.update()
        assert preview.panel.summary.text().endswith('The Waveform View draws about 4 of them.')
    finally:
        supervisor.gui._views.remove(view)


def test_trim_with_all_criteria(make_supervisor, qtbot):
    """The rule of the dialog moves the missing spikes and the slow deflections of every
    cluster, with either distance."""
    for method in ('rms', 'pca'):
        supervisor = make_supervisor()
        supervisor.trim_artifact_spikes(TrimRule(distance_method=method))
        supervisor.block()
        spike_clusters = supervisor.clustering.spike_clusters
        moved = np.r_[_OUTLIERS[0], _OUTLIERS[1]]
        noise_id = spike_clusters[moved[0]]
        np.testing.assert_array_equal(np.flatnonzero(spike_clusters == noise_id), moved)
        assert 'Moved 8 spikes below 25%' in supervisor.gui.status_message
        assert '1 cluster not trimmed: fewer than' in supervisor.gui.status_message

    # A cluster without the data that the rule needs is left alone.
    supervisor = make_supervisor(features=False)
    supervisor.trim_artifact_spikes(TrimRule(distance_method='pca'))
    supervisor.block()
    assert '3 clusters not trimmed: no features' in supervisor.gui.status_message
    assert not supervisor.is_dirty()
    supervisor.trim_artifact_spikes(
        TrimRule(use_peak=False, use_amplitude=False, use_distance=False)
    )
    assert 'No criterion is checked' in supervisor.gui.status_message
