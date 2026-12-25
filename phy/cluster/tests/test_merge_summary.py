"""Test the merge summary: the numbers of clusters before a merge and of the merged cluster."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import threading

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from phylib.utils import Bunch
from phylib.utils.event import _EVENT
from pytest import approx

from .._merge_summary import (
    _FLAG_COLOR,
    ASHMAN_D_THRESHOLD,
    BIMODALITY_THRESHOLD,
    ashman_d,
    bimodality_coefficient,
    format_contamination,
    format_summary_html,
    format_summary_line,
    format_summary_text,
    merge_summary,
    merged_refractoriness,
    sample_evenly,
    summary_rows,
    weighted_mean_sd,
)
from .._metrics import kilosort_refractoriness
from .test_supervisor import _select, gui, supervisor  # noqa: F401

# ------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------


def test_sample_evenly():
    spike_ids = np.arange(100, 1100)
    assert sample_evenly(spike_ids, 2000) is spike_ids
    assert sample_evenly(spike_ids, None) is spike_ids
    sample = sample_evenly(spike_ids, 10)
    assert len(sample) == 10
    assert sample[0] == 100 and sample[-1] == 1099
    assert np.all(np.diff(sample) > 0)
    assert_array_equal(sample, sample_evenly(spike_ids, 10))
    assert len(sample_evenly(np.array([], dtype=np.int64), 10)) == 0


def test_weighted_mean_sd():
    assert weighted_mean_sd([]) is None
    assert weighted_mean_sd([np.nan]) is None
    assert weighted_mean_sd([1, 3]) == (2.0, 1.0)
    # A weight is the number of spikes that a value stands for.
    assert weighted_mean_sd([1, 3], [3, 1]) == approx(weighted_mean_sd([1, 1, 1, 3]))
    assert weighted_mean_sd([1, 3, np.nan], [1, 1, 5]) == (2.0, 1.0)


def test_bimodality_coefficient():
    rng = np.random.default_rng(0)
    n = 200_000
    # Known values: 1/3 for a normal distribution, 5/9 for a uniform one.
    assert bimodality_coefficient(rng.normal(size=n)) == approx(1 / 3, abs=0.01)
    assert bimodality_coefficient(rng.uniform(size=n)) == approx(5 / 9, abs=0.01)
    assert BIMODALITY_THRESHOLD == 5 / 9
    # Two equal point masses: skewness 0 and excess kurtosis -2, so the coefficient is 1.
    assert bimodality_coefficient(np.repeat([0.0, 1.0], n)) == approx(1, abs=1e-4)
    # Two units of different sizes are above the threshold, one unit is below.
    one = rng.normal(10, 1, n)
    two = np.concatenate([one, rng.normal(20, 1, n)])
    assert bimodality_coefficient(one) < BIMODALITY_THRESHOLD < bimodality_coefficient(two)

    # The small-sample formula, by hand: skewness 0, excess kurtosis -1.36, n = 4.
    values = [0.0, 1.0, 2.0, 3.0]
    assert bimodality_coefficient(values) == approx(1 / (-1.36 + 3 * 9 / 2))

    # The moments are those of the weighted values.
    values = rng.normal(size=50)
    weights = rng.integers(1, 4, 50)
    repeated = np.repeat(values, weights)
    m2 = np.mean((repeated - repeated.mean()) ** 2)
    g1 = np.mean((repeated - repeated.mean()) ** 3) / m2**1.5
    g2 = np.mean((repeated - repeated.mean()) ** 4) / m2**2 - 3
    expected = (g1**2 + 1) / (g2 + 3 * 49**2 / (48 * 47))
    assert bimodality_coefficient(values, weights) == approx(expected)

    # No value without enough distinct values.
    assert bimodality_coefficient([1, 2, 3]) is None
    assert bimodality_coefficient([2, 2, 2, 2, 2]) is None
    assert bimodality_coefficient([1, 2, 3, np.nan]) is None


def test_ashman_d():
    assert ashman_d(0, 1, 2, 1) == approx(2)
    assert ashman_d(2, 1, 0, 1) == approx(2)
    assert ashman_d(10, 3, 10, 4) == 0
    assert ashman_d(0, 0, 3, 0) is None
    assert ASHMAN_D_THRESHOLD == 2


def _refractory_train(rng, n, duration=1000.0, refractory=0.003):
    """A spike train without two spikes closer than `refractory`."""
    times = np.sort(rng.uniform(0, duration, n))
    return times[np.r_[True, np.diff(times) > refractory]]


def test_merged_refractoriness():
    rng = np.random.default_rng(0)
    times = np.sort(rng.uniform(0, 1000, 5000))
    # Without thinning, exactly Kilosort's contamination.
    ratio, thinned = merged_refractoriness(times)
    assert not thinned
    assert ratio == kilosort_refractoriness(times)[0]
    # Order does not matter: the merged train is the concatenation of the clusters' trains.
    assert merged_refractoriness(rng.permutation(times)) == (ratio, False)
    # With a bound on the pairs: an estimate, the same at every call.
    estimate = merged_refractoriness(times, max_pairs=2000)
    assert estimate[1] is True
    assert estimate == merged_refractoriness(times, max_pairs=2000)
    assert estimate[0] == approx(ratio, abs=0.3)
    # A refractory train is not contaminated.
    assert merged_refractoriness(_refractory_train(rng, 5000))[0] < 0.05
    # As Kilosort: no value for 10 spikes or fewer, or simultaneous spikes.
    assert merged_refractoriness(times[:10]) is None
    assert merged_refractoriness(np.ones(20)) is None


# ------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------


def _summary(**kwargs):
    rng = np.random.default_rng(1)
    params = {
        'to': 7,
        'contamination': {2: 0.0312, 5: 0.0449},
        'merged_contamination': (0.2551, False),
        'pairs': {
            5: Bunch(ccg_ratio=0.8449, verdict='different', thinned=False, shape=0.93, size=1.8)
        },
        'amplitudes': {2: rng.normal(10, 1, 1000), 5: rng.normal(20, 1, 500)},
        'amplitude_name': 'template',
    }
    params.update(kwargs)
    return merge_summary([2, 5], {2: 1000, 5: 500}, **params)


def test_merge_summary_values():
    s = _summary()
    assert s.cluster_ids == [2, 5] and s.to == 7
    assert s.n_spikes == {2: 1000, 5: 500} and s.n_spikes_merged == 1500
    # Percent with one decimal, as Kilosort writes ContamPct.
    assert s.contam_pct == {2: 3.1, 5: 4.5}
    assert s.merged_contam_pct == 25.5
    assert s.pairs[5].ccg == 84.5
    assert s.pairs[5].verdict == 'different'
    assert (s.pairs[5].shape, s.pairs[5].size) == (0.93, 1.8)
    assert s.amplitude[2].mean == approx(10, abs=0.1)
    assert s.amplitude[5].sd == approx(1, abs=0.1)
    assert s.amplitude[2].n == 1000
    # All spikes: one third of the merged cluster's spikes are the large ones.
    assert s.merged_amplitude.mean == approx(10 * 2 / 3 + 20 / 3, abs=0.1)
    assert s.merged_amplitude.bimodality > BIMODALITY_THRESHOLD
    assert s.amplitude[2].bimodality < BIMODALITY_THRESHOLD
    assert s.pairs[5].ashman_d == approx(10, abs=0.5)
    # Every documented threshold is crossed.
    assert s.flags == {'merged_contam_pct', 'merged_bimodality', ('ccg', 5), ('ashman_d', 5)}
    assert s.notes == []


def test_merge_summary_no_flag():
    rng = np.random.default_rng(2)
    s = _summary(
        merged_contamination=(0.04, False),
        pairs={5: Bunch(ccg_ratio=0.02, verdict='same', thinned=False, shape=0.99, size=1.0)},
        amplitudes={2: rng.normal(10, 1, 1000), 5: rng.normal(10.2, 1, 500)},
    )
    # The merged contamination is not above the higher of the two clusters'.
    assert s.merged_contam_pct == 4.0 < max(s.contam_pct.values())
    assert s.flags == set()
    assert _FLAG_COLOR not in format_summary_html(s)
    assert '!' not in format_summary_text(s)

    # A verdict that is not 'different' is not flagged, whatever the ratio.
    s = _summary(
        merged_contamination=(0.04, False),
        pairs={5: Bunch(ccg_ratio=0.9, verdict=None, thinned=False)},
        amplitudes=None,
    )
    assert s.flags == set()
    assert 'too few spikes' in format_summary_text(s)


def test_merge_summary_weights_samples():
    # 100 sampled amplitudes stand for 100 spikes of one cluster and 10,000 of the other.
    a = np.full(100, 10.0) + np.linspace(-1, 1, 100)
    b = np.full(100, 20.0) + np.linspace(-1, 1, 100)
    s = merge_summary([1, 2], {1: 100, 2: 10_000}, amplitudes={1: a, 2: b})
    expected = (100 * 10 + 10_000 * 20) / 10_100
    assert s.merged_amplitude.mean == approx(expected)
    # The summary says which values come from a sample.
    assert s.notes == ['Amplitudes: from 100 evenly spaced spikes of cluster 2.']
    assert s.notes[0] in format_summary_text(s)
    assert s.notes[0] in format_summary_html(s)


def test_merge_summary_missing_values():
    # Nothing is made up: a value that cannot be computed is None, and shown as n/a.
    s = merge_summary(
        [1, 2, 3],
        {1: 5, 2: 50, 3: 60},
        contamination={1: None, 2: 0.1, 3: 0.2},
        merged_contamination=None,
        pairs={2: Bunch(shape=0.5, size=2.0), 3: Bunch(ccg_ratio=0.1, verdict='same')},
        amplitudes={1: np.arange(5.0), 2: None},
    )
    assert s.contam_pct == {1: None, 2: 10.0, 3: 20.0}
    assert s.merged_contam_pct is None
    assert not s.pairs[2].computed and s.pairs[2].ccg is None
    assert s.pairs[3].computed and s.pairs[3].shape is None
    assert s.amplitude[2] is None and s.amplitude[3] is None
    # Without the amplitudes of every cluster, none for the merged cluster.
    assert s.merged_amplitude is None
    assert s.pairs[2].ashman_d is None
    assert s.flags == set()

    header, rows = summary_rows(s)
    assert header == ['', 'merged', '1', '2', '3']
    rows = {label: [text for text, _ in cells] for label, cells in rows}
    assert rows['Spikes'] == ['115', '5', '50', '60']
    assert rows['ContamPct (%)'] == ['n/a', 'n/a', '10.0', '20.0']
    assert rows['Amplitude'][:3] == ['n/a', '2.0', 'n/a']
    assert rows['ccg vs 1 (%)'] == ['', '', 'n/a', '10.0']
    assert rows['ccg verdict'] == ['', '', 'n/a', 'same']
    assert rows['Shape vs 1'] == ['', '', '0.500', 'n/a']
    assert rows['Size vs 1'] == ['', '', '2.000', 'n/a']
    assert format_contamination(s) == 'ContamPct n/a, 10.0, 20.0 → n/a%'

    # Spike counts alone.
    s = merge_summary([4, 3], {3: 1, 4: 2})
    assert [label for label, _ in summary_rows(s)[1]] == ['Spikes']
    assert format_contamination(s) == ''
    assert format_summary_line(s) == 'Merging clusters 4 + 3: spikes 2 + 1 = 3.'


def test_merge_summary_thinned_note():
    s = _summary(merged_contamination=(0.2, True), max_pairs=100_000)
    assert s.notes == [
        'ccg and merged ContamPct: estimated from a random subset of spikes '
        '(about 100,000 pairs per correlogram).'
    ]
    pair = Bunch(ccg_ratio=0.2, verdict=None, thinned=True)
    assert len(_summary(pairs={5: pair}).notes) == 1


def test_merge_summary_text():
    s = _summary()
    text = format_summary_text(s).splitlines()
    assert text[0].split() == ['merged', '2', '5']
    # What decides the merge comes first, the numbers of spikes last.
    assert text[1].split() == ['ccg', 'verdict', 'different', '!']
    assert text[2].split() == ['ccg', 'vs', '2', '(%)', '84.5', '!']
    assert text[3].split() == ['ContamPct', '(%)', '25.5', '!', '3.1', '4.5']
    assert text[len(text) - len(s.notes) - 1].split() == ['Spikes', '1,500', '1,000', '500']

    html = format_summary_html(s)
    # Only the four flagged values are colored (the ccg flag colors the ratio and the verdict).
    assert html.count(_FLAG_COLOR) == 5
    assert '25.5</span>' in html and 'different</span>' in html

    line = format_summary_line(s)
    assert '\n' not in line
    assert line.startswith('Merging clusters 2 + 5 as 7: spikes 1000 + 500 = 1500; ')
    assert 'ContamPct 3.1, 4.5 → 25.5%' in line
    assert '5 vs 2: ccg 84.5% (different), shape 0.930, size 1.800' in line


# ------------------------------------------------------------------------------
# Merge preview
# ------------------------------------------------------------------------------


def test_supervisor_merge_preview_summary(qtbot, gui, supervisor):  # noqa: F811
    _select(supervisor, [30], [20])
    preview = supervisor.merge_preview
    spike_clusters = supervisor.clustering.spike_clusters.copy()
    n_callbacks = len(_EVENT._callbacks)
    n_history = len(supervisor._global_history._history)
    assert preview.summary is None

    # Without a controller, the summary holds the numbers of spikes.
    supervisor.actions.get('preview_merge').trigger()
    summary = preview.summary
    to = supervisor.clustering.merge_preview.to
    assert summary.cluster_ids == [30, 20] and summary.to == to
    assert summary.n_spikes == {30: 2, 20: 2} and summary.n_spikes_merged == 4
    for table in (supervisor.cluster_view, supervisor.similarity_view):
        overlay = table._interaction_overlay.text()
        assert 'Press P to leave the preview, G to merge.' in overlay
        assert format_summary_html(summary) in overlay
    assert format_summary_text(summary).splitlines()[1] in preview._indicator.toolTip()
    # The summary adds no event handler and no undo step.
    assert len(_EVENT._callbacks) == n_callbacks
    assert len(supervisor._global_history._history) == n_history

    supervisor.actions.get('preview_merge').trigger()
    assert preview.summary is None
    assert preview._indicator is None
    for table in (supervisor.cluster_view, supervisor.similarity_view):
        assert not table._interaction_blocked
        assert not table._interaction_overlay.isVisible()
    assert_array_equal(supervisor.clustering.spike_clusters, spike_clusters)
    assert not supervisor._is_dirty
    assert len(_EVENT._callbacks) == n_callbacks


def test_supervisor_merge_preview_summary_function(qtbot, gui, supervisor):  # noqa: F811
    _select(supervisor, [30], [20])
    preview = supervisor.merge_preview
    calls = []

    def summarize(cluster_ids, to=None):
        # Called while the clusters still have their spikes.
        assert supervisor.clustering.merge_preview is None
        calls.append((list(cluster_ids), to))
        return merge_summary(
            cluster_ids,
            {c: supervisor.n_spikes(c) for c in cluster_ids},
            to=to,
            contamination={30: 0.01, 20: 0.02},
            merged_contamination=(0.3, False),
        )

    preview.summary_function = summarize
    to = supervisor.clustering.new_cluster_id()
    preview.toggle()
    assert calls == [([30, 20], to)]
    assert 'ContamPct 1.0, 2.0 → 30.0%.' in preview._indicator.text()
    assert 'Press P to leave' in preview._indicator.text()
    assert _FLAG_COLOR in supervisor.cluster_view._interaction_overlay.text()
    # Merging ends the preview and merges the real clusters.
    supervisor.actions.merge()
    supervisor.block()
    assert preview.summary is None
    assert supervisor.clustering.merge_preview is None
    assert supervisor.n_spikes(to) == 4

    # A failing summary does not prevent the preview.
    def fail(cluster_ids, to=None):
        raise RuntimeError('no summary')

    preview.summary_function = fail
    _select(supervisor, [to], [10])
    preview.toggle()
    assert preview.is_active and preview.summary is None
    overlay = supervisor.cluster_view._interaction_overlay.text()
    assert overlay.startswith('MERGE PREVIEW\n')
    assert preview._indicator.toolTip() == ''
    preview.toggle()
    assert not preview.is_active
    assert_allclose(supervisor.n_spikes(to), 4)


def test_supervisor_merge_preview_summary_in_the_background(qtbot, gui, supervisor):  # noqa: F811
    _select(supervisor, [30], [20])
    preview = supervisor.merge_preview
    gate = threading.Event()
    n_calls = [0]

    def summarize(cluster_ids, to=None):
        # The clusters are read here, while they still have their spikes.
        assert supervisor.clustering.merge_preview is None
        n_spikes = {c: supervisor.n_spikes(c) for c in cluster_ids}

        def compute():
            assert threading.current_thread() is not threading.main_thread()
            n_calls[0] += 1
            gate.wait(10)
            return merge_summary(cluster_ids, n_spikes, to=to, merged_contamination=(0.3, False))

        return compute

    def overlay():
        return supervisor.cluster_view._interaction_overlay.text()

    preview.summary_function = summarize
    try:
        # The preview is shown at once, without the summary.
        preview.toggle()
        to = supervisor.clustering.merge_preview.to
        assert preview.is_active and preview.is_summarizing and preview.summary is None
        assert 'Press P to leave the preview, G to merge.' in overlay()
        assert 'Computing the merge summary…' in overlay()
        assert preview._indicator.toolTip() == 'Computing the merge summary…'
        assert 'as 31. Computing the summary… Press P to leave.' in preview._indicator.text()
        qtbot.waitUntil(lambda: n_calls[0] == 1)
        gate.set()
        qtbot.waitUntil(lambda: preview.summary is not None)
        assert not preview.is_summarizing
        assert preview.summary.n_spikes == {30: 2, 20: 2} and preview.summary.to == to
        assert format_summary_html(preview.summary) in overlay()
        assert 'Computing' not in overlay() + preview._indicator.toolTip()
        assert '30.0%' in preview._indicator.text()
        assert 'Press P to leave' in gui.status_message
        preview.toggle()

        # Leaving the preview does not wait for the summary, which is dropped: it is not that
        # of the next preview.
        gate.clear()
        preview.toggle()
        qtbot.waitUntil(lambda: n_calls[0] == 2)
        preview.toggle()
        assert not preview.is_active and not preview.is_summarizing
        _select(supervisor, [30], [11])
        preview.toggle()
        gate.set()
        qtbot.waitUntil(lambda: preview.summary is not None)
        assert preview.summary.cluster_ids == [30, 11] and n_calls[0] == 3
        preview.toggle()

        # Merging does not wait for it either.
        gate.clear()
        preview.toggle()
        qtbot.waitUntil(lambda: n_calls[0] == 4)
        supervisor.actions.merge()
        supervisor.block()
        assert supervisor.clustering.merge_preview is None
        assert supervisor.n_spikes(to) == 4
        gate.set()
        qtbot.waitUntil(lambda: preview._summary_task._worker is None)
        assert preview.summary is None and preview._indicator is None
        assert not supervisor.cluster_view._interaction_overlay.isVisible()

        # A failure leaves the preview without a summary.
        def fail(cluster_ids, to=None):
            def compute():
                raise RuntimeError('no summary')

            return compute

        preview.summary_function = fail
        _select(supervisor, [to], [10])
        preview.toggle()
        qtbot.waitUntil(lambda: not preview.is_summarizing)
        assert preview.is_active and preview.summary is None
        assert 'Computing' not in overlay() and overlay().startswith('MERGE PREVIEW\n')
        preview.toggle()
    finally:
        gate.set()
