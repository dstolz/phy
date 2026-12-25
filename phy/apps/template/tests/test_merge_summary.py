"""Test the merge summary of the merge preview in the Template GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
import threading

import numpy as np
from numpy.testing import assert_array_equal
from phylib.io.model import get_template_params
from phylib.io.tests.conftest import _make_dataset
from phylib.utils.event import _EVENT
from pytest import approx

from phy.apps import _merge_summary
from phy.cluster._merge_summary import (
    bimodality_coefficient,
    format_summary_html,
    format_summary_text,
)
from phy.cluster._metrics import kilosort_refractoriness

from ..gui import TemplateController

# ------------------------------------------------------------------------------
# Utils
# ------------------------------------------------------------------------------


def _create(tempdir, qtbot):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controller = TemplateController(
        config_dir=tempdir / 'config',
        clear_cache=True,
        clear_state=True,
        enable_threading=False,
        **get_template_params(dataset),
    )
    gui = controller.create_gui(do_prompt_save=False)
    with qtbot.waitExposed(gui):
        gui.show()
    return controller, gui


def _compared_pair(controller):
    """A cluster and a similar one whose spike trains the Merge evidence compares."""
    clustering = controller.supervisor.clustering
    for c in clustering.cluster_ids:
        if len(clustering.spikes_per_cluster[c]) <= 10:
            continue
        for other, _, info in controller.merge_evidence_similarity(c):
            if info['ccg'] is not None:
                return int(c), int(other)
    raise AssertionError('No pair of clusters with comparable spike trains.')


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_merge_summary_agrees_with_similarity_view(qtbot, tempdir, caplog):
    controller, gui = _create(tempdir, qtbot)
    supervisor = controller.supervisor
    preview = supervisor.merge_preview
    model = controller.model
    try:
        cluster_id, other = _compared_pair(controller)
        controller._similarity_actions['merge_evidence'].trigger()
        supervisor.block()
        supervisor.select([cluster_id])
        supervisor.block()
        # The row of the other cluster in the Similarity View.
        row = supervisor.similarity_view.get(other)
        assert row['ccg'] is not None and row['merged_contam'] is not None
        supervisor.similarity_view.select([other])
        supervisor.block()
        assert supervisor.selected == [cluster_id, other]
        spikes = {c: supervisor.clustering.spikes_per_cluster[c] for c in (cluster_id, other)}
        spike_clusters = supervisor.clustering.spike_clusters.copy()
        n_history = len(supervisor._global_history._history)
        n_callbacks = len(_EVENT._callbacks)
        # The preview hides the clusters: their values are read before it.
        contam_pct = {c: controller._kilosort_contam_pct(c) for c in spikes}
        verdict = controller._get_merge_evidence(cluster_id, other).verdict

        with caplog.at_level(logging.INFO, logger='phy.cluster._merge_preview'):
            supervisor.actions.get('preview_merge').trigger()
        assert preview.is_active
        s = preview.summary
        to = supervisor.clustering.merge_preview.to
        assert s.cluster_ids == [cluster_id, other] and s.to == to

        # Spike counts.
        assert s.n_spikes == {c: len(ids) for c, ids in spikes.items()}
        assert s.n_spikes_merged == supervisor.n_spikes(to)

        # The values of the Similarity View for the same pair.
        pair = s.pairs[other]
        assert pair.ccg == row['ccg']
        assert s.merged_contam_pct == row['merged_contam']
        assert pair.shape == row['shape']
        assert pair.size == row['size']
        assert pair.verdict == verdict

        # Each cluster's ContamPct, as phy computes the column.
        for c, ids in spikes.items():
            metrics = kilosort_refractoriness(model.spike_times[ids])
            if metrics is None:
                assert s.contam_pct[c] is None
            else:
                assert s.contam_pct[c] == contam_pct[c]
                assert s.contam_pct[c] == float(f'{100 * metrics[0]:.1f}')

        # Amplitudes: all spikes of these small clusters, so no sampling note.
        for c, ids in spikes.items():
            a = controller._get_comparable_spike_amplitudes(ids)
            assert s.amplitude[c].n == len(ids)
            assert s.amplitude[c].mean == approx(a.mean())
            assert s.amplitude[c].sd == approx(a.std())
        merged = controller._get_comparable_spike_amplitudes(np.concatenate(list(spikes.values())))
        assert s.merged_amplitude.mean == approx(merged.mean())
        assert s.merged_amplitude.bimodality == approx(bimodality_coefficient(merged))
        assert s.notes == []

        # It is shown on the cluster tables and in the status bar, and logged on one line.
        html = format_summary_html(s)
        for table in (supervisor.cluster_view, supervisor.similarity_view):
            assert table._interaction_overlay.isVisible()
            assert html in table._interaction_overlay.text()
        assert f'{row["merged_contam"]:.1f}%' in preview._indicator.text()
        assert format_summary_text(s).splitlines()[-1] in preview._indicator.toolTip()
        lines = [r.getMessage() for r in caplog.records if 'Merging clusters' in r.getMessage()]
        assert len(lines) == 1
        assert f'ccg {row["ccg"]:.1f}%' in lines[0]

        # Nothing changed: no undo step, no new event handler, nothing to save.
        assert len(supervisor._global_history._history) == n_history
        assert len(_EVENT._callbacks) == n_callbacks
        assert not supervisor._is_dirty

        # It disappears with the preview.
        supervisor.actions.get('preview_merge').trigger()
        assert not preview.is_active
        assert preview.summary is None and preview._indicator is None
        for table in (supervisor.cluster_view, supervisor.similarity_view):
            assert not table._interaction_overlay.isVisible()
        assert_array_equal(supervisor.clustering.spike_clusters, spike_clusters)
        assert len(_EVENT._callbacks) == n_callbacks

        # G still merges the previewed clusters, as one undo step.
        supervisor.actions.get('preview_merge').trigger()
        assert preview.summary is not None
        supervisor.actions.merge()
        supervisor.block()
        assert preview.summary is None
        assert supervisor.n_spikes(to) == s.n_spikes_merged
        supervisor.undo()
        supervisor.block()
        assert_array_equal(supervisor.clustering.spike_clusters, spike_clusters)
    finally:
        gui.close()
        controller.close()


def test_merge_summary_three_clusters_and_samples(qtbot, tempdir):
    controller, gui = _create(tempdir, qtbot)
    supervisor = controller.supervisor
    preview = supervisor.merge_preview
    model = controller.model
    try:
        cluster_id, other = _compared_pair(controller)
        third = next(
            int(c) for c in supervisor.clustering.cluster_ids if c not in (cluster_id, other)
        )
        ids = [cluster_id, other, third]
        spikes = np.concatenate([supervisor.clustering.spikes_per_cluster[c] for c in ids])
        # At most 5 spikes of each cluster for the amplitudes.
        preview.summary_function.n_spikes_amplitudes = 5
        supervisor.select(ids)
        supervisor.block()
        info = {c: i for c, _, i in controller.merge_evidence_similarity(cluster_id)}
        preview.toggle()
        s = preview.summary
        assert s.cluster_ids == ids
        # More than two clusters: Kilosort's contamination of all their spikes.
        metrics = kilosort_refractoriness(model.spike_times[spikes])
        assert s.merged_contam_pct == float(f'{100 * metrics[0]:.1f}')
        # Each cluster against the first one, as in the first one's Similarity View.
        assert set(s.pairs) == {other, third}
        assert s.pairs[other].ccg == info[other]['ccg']
        assert s.pairs[other].shape == info[other]['shape']
        # The sample is named.
        assert all(s.amplitude[c].n <= 5 for c in ids)
        assert any('Amplitudes: from 5 evenly spaced spikes' in note for note in s.notes)
        assert 'Amplitudes: from 5 evenly spaced spikes' in (
            supervisor.cluster_view._interaction_overlay.text()
        )
        preview.toggle()
        assert preview.summary is None
    finally:
        gui.close()
        controller.close()


def test_merge_summary_cleanup_on_close(qtbot, tempdir):
    controller, gui = _create(tempdir, qtbot)
    supervisor = controller.supervisor
    preview = supervisor.merge_preview
    spike_clusters = supervisor.clustering.spike_clusters.copy()
    try:
        cluster_id, other = _compared_pair(controller)
        supervisor.select([cluster_id, other])
        supervisor.block()
        preview.toggle()
        assert preview.summary is not None
    finally:
        # Closing during the preview restores the clusters and drops the summary.
        gui.close()
        controller.close()
    assert preview.summary is None
    assert preview._indicator is None
    assert supervisor.clustering.merge_preview is None
    assert_array_equal(supervisor.clustering.spike_clusters, spike_clusters)
    owned = {supervisor, preview, preview.summary_function}
    assert not any(
        sender in owned or getattr(callback, '__self__', None) in owned
        for _, sender, callback, _ in _EVENT._callbacks
    )
    # Nor any handler of the preview's or the summary's modules.
    assert not any(
        'merge_preview' in callback.__module__ or 'merge_summary' in callback.__module__
        for _, _, callback, _ in _EVENT._callbacks
    )


def test_merge_summary_in_the_background(qtbot, tempdir, monkeypatch):
    controller, gui = _create(tempdir, qtbot)
    supervisor = controller.supervisor
    preview = supervisor.merge_preview
    spike_clusters = supervisor.clustering.spike_clusters.copy()
    gate = threading.Event()
    compute = _merge_summary._compute_summary
    threads = []

    def wait(*args, **kwargs):
        threads.append(threading.current_thread())
        gate.wait(10)
        return compute(*args, **kwargs)

    try:
        cluster_id, other = _compared_pair(controller)
        supervisor.select([cluster_id, other])
        supervisor.block()
        # The controller does not use other threads: this is the summary to find.
        assert not preview.enable_threading
        preview.toggle()
        expected = format_summary_text(preview.summary)
        preview.toggle()

        preview.enable_threading = True
        monkeypatch.setattr(_merge_summary, '_compute_summary', wait)
        preview.toggle()
        assert preview.is_active and preview.is_summarizing and preview.summary is None
        qtbot.waitUntil(lambda: len(threads) == 1)
        assert threads[0] is not threading.main_thread()
        # The clusters are hidden while the summary is computed.
        assert cluster_id not in supervisor.clustering.spikes_per_cluster
        gate.set()
        qtbot.waitUntil(lambda: preview.summary is not None)
        assert format_summary_text(preview.summary) == expected
        assert preview.summary.notes == []
        preview.toggle()

        # A part that fails is told, and leaves the others.
        def fail(*args, **kwargs):
            raise ValueError('no pairs')

        monkeypatch.setattr(_merge_summary, 'pair_refractoriness', fail)
        preview.toggle()
        qtbot.waitUntil(lambda: preview.summary is not None)
        assert preview.summary.notes == ['Not computed: pairs (no pairs).']
        assert preview.summary.pairs[other].ccg is None
        assert preview.summary.contam_pct[cluster_id] is not None
        preview.toggle()

        # Closing the GUI while the summary is computed.
        gate.clear()
        preview.toggle()
        qtbot.waitUntil(lambda: len(threads) == 3)
    finally:
        gui.close()
        gate.set()
        qtbot.waitUntil(lambda: preview._summary_task._worker is None)
        controller.close()
    assert preview.summary is None and not preview.is_summarizing
    assert_array_equal(supervisor.clustering.spike_clusters, spike_clusters)
