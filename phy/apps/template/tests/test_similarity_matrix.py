"""Test the Similarity Matrix View in the Template GUI."""

import unittest

import numpy as np
from phylib.utils import Bunch, connect, unconnect

from phy.apps.tests.test_base import MinimalControllerTests
from phy.cluster.views import SimilarityMatrixView, WaveformView
from phy.gui.qt import Qt

from .test_gui import _make_dataset, _template_controller


class SimilarityMatrixTests(MinimalControllerTests, unittest.TestCase):
    @classmethod
    def get_controller(cls, tempdir):
        dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
        return _template_controller(tempdir, dataset.parent)

    def test_similarity_matrix(self):
        controller = self.controller
        view = self.gui.create_and_add_view(SimilarityMatrixView.__name__)
        waveform = self.gui.list_views(WaveformView)[0]
        cluster_ids = [int(c) for c in self.cluster_ids[:4]]
        self.supervisor.select(cluster_ids)
        self.supervisor.block()
        self.qtbot.wait(100)

        shown = [c for matrix in view.matrices for c in matrix.cluster_ids]
        assert sorted(shown) == sorted(cluster_ids)

        off_diagonal = ~np.eye(len(cluster_ids), dtype=bool)
        for name in controller.similarity_functions:
            controller.set_similarity(name)
            self.supervisor.block()
            b = controller.get_pairwise_similarities(cluster_ids)
            assert np.isnan(np.diag(b.values)).all()
            # The matrix does not show the peak channel similarity.
            if name == 'peak_channel':
                assert view.similarity_name == 'primary_channel'
            else:
                assert view.similarity_name == name
                # The clusters of this dataset have too few spikes for a d'.
                if name != 'd_prime':
                    assert np.isfinite(b.values[off_diagonal]).all()
        controller.set_similarity('primary_channel')
        self.supervisor.block()
        self.supervisor.select(cluster_ids)
        self.supervisor.block()

        # The matrix agrees with the similarity view's function.
        listed = dict(controller.primary_channel_similarity(cluster_ids[0]))
        b = controller.get_pairwise_similarities(cluster_ids)
        for j, other in enumerate(cluster_ids[1:], 1):
            if other in listed:
                np.testing.assert_allclose(b.values[0, j], listed[other])

        view.actions.get('toggle_sort_by_similarity').trigger()
        assert view.sort_by_similarity
        assert sorted(c for m in view.matrices for c in m.cluster_ids) == sorted(cluster_ids)
        view.actions.get('toggle_sort_by_similarity').trigger()
        assert not view.sort_by_similarity

        # Hovering a cell highlights its two clusters.
        k, matrix = max(enumerate(view.matrices), key=lambda m: len(m[1].cluster_ids))
        pair = matrix.cluster_ids[:2]
        assert len(pair) == 2
        center = view.cell_rect(k, 0, 1).center()
        selected = list(self.selected)
        shown_waveforms = list(waveform.cluster_ids)
        view._hover_at(center.x(), center.y())
        table = self.cluster_view
        assert view.hovered_cluster_ids == pair
        self.qtbot.waitUntil(lambda: list(waveform.cluster_ids) == pair)
        assert self.selected == selected
        assert table._highlighted_ids == set(pair)
        assert f'{pair[0]} vs {pair[1]}' in view.status
        view.canvas.repaint()

        # A row label highlights one cluster.
        center = view.cell_rect(k, 1, -1).center()
        view._hover_at(center.x(), center.y())
        assert view.hovered_cluster_ids == pair[1:]

        view._hover_at(-10, -10)
        assert not table._highlighted_ids
        self.qtbot.waitUntil(lambda: list(waveform.cluster_ids) == shown_waveforms)

        # Clicking a label or the diagonal keeps the selection, clicking a cell selects its
        # two clusters.
        selected = list(self.selected)
        for row, col in ((0, -1), (0, 0)):
            center = view.cell_rect(k, row, col).center().toPoint()
            self.qtbot.mouseClick(view.canvas, Qt.LeftButton, pos=center)
        self.supervisor.block()
        assert self.selected == selected
        center = view.cell_rect(k, 1, 0).center().toPoint()
        self.qtbot.mouseClick(view.canvas, Qt.LeftButton, pos=center)
        self.supervisor.block()
        self.qtbot.wait(100)
        assert sorted(self.selected) == sorted(pair)
        assert [sorted(m.cluster_ids) for m in view.matrices] == [sorted(pair)]
        k = 0

        # Closing the view while hovering clears the highlight.
        center = view.cell_rect(k, 0, 1).center()
        view._hover_at(center.x(), center.y())
        view._emit_preview()
        view.dock.close()
        self.qtbot.wait(100)
        assert sorted(waveform.cluster_ids) == sorted(pair)
        assert waveform._preview_restore is None
        assert not table._highlighted_ids

    def test_step_similarity_metric(self):
        controller, supervisor = self.controller, self.supervisor
        view = self.gui.create_and_add_view(SimilarityMatrixView.__name__)
        names = [name for name in controller.similarity_functions if name != 'peak_channel']
        assert names == ['primary_channel', 'merge_evidence', 'd_prime', 'template']
        assert controller.similarity == names[0]

        # Select clusters in both tables.
        supervisor.select([int(self.cluster_ids[0])])
        supervisor.block()
        self.similarity_view.select(self.similarity_view.get_ids()[:2])
        supervisor.block()
        self.qtbot.wait(100)
        selected = list(self.selected)
        assert len(selected) == 3
        assert view.similarity_name == names[0]
        assert f'(1/{len(names)})' in view.status

        def check(name):
            assert view.similarity_name == name
            for matrix in view.matrices:
                expected = controller.get_pairwise_similarities(matrix.cluster_ids, name=name)
                assert expected.name == name
                np.testing.assert_array_equal(matrix.values, expected.values)
            # The ranking and the selection of the similarity view do not change.
            supervisor.block()
            assert controller.similarity == names[0]
            assert self.selected == selected

        # Stepping forward and backward wraps around.
        for name in names[1:] + names[:1]:
            view.actions.get('next_similarity_metric').trigger()
            check(name)
        view.actions.get('previous_similarity_metric').trigger()
        check(names[-1])

        # So do the title bar buttons.
        self.qtbot.mouseClick(view.dock.get_widget('next_similarity_metric'), Qt.LeftButton)
        check(names[0])
        self.qtbot.mouseClick(view.dock.get_widget('previous_similarity_metric'), Qt.LeftButton)
        check(names[-1])

        # A new selection keeps the metric of the view.
        supervisor.select(selected[:2])
        supervisor.block()
        self.qtbot.wait(100)
        assert view.similarity_name == names[-1]

        # Choosing the metric of the similarity view applies to this view again.
        controller.set_similarity(names[1])
        supervisor.block()
        assert view.similarity_name == names[1]
        view.next_similarity_metric()
        assert view.similarity_name == names[2]

        # The matrix never shows the peak channel similarity, even when the similarity view
        # uses it, and steps from the metric that it shows instead.
        controller.set_similarity('peak_channel')
        supervisor.block()
        assert controller.similarity == 'peak_channel'
        assert view.similarity_name == names[0]
        view.next_similarity_metric()
        assert view.similarity_name == names[1]
        controller.set_similarity(names[0])
        supervisor.block()

    def test_matrix_similarity_names_without_other_metric(self):
        controller = self.controller
        functions = controller.similarity_functions
        try:
            controller.similarity_functions = {'peak_channel': functions['peak_channel']}
            assert controller._get_matrix_similarity_names() == ['peak_channel']
            assert controller._get_matrix_similarities([]).name == 'peak_channel'
        finally:
            controller.similarity_functions = functions

    def test_step_similarity_metric_hover(self):
        # The second metric makes another pair of clusters similar.
        pairs = {'first': {(10, 12)}, 'second': {(10, 11)}}

        def similarities(cluster_ids, name='first'):
            values = [
                [float((a, b) in pairs[name] or (b, a) in pairs[name]) for b in cluster_ids]
                for a in cluster_ids
            ]
            return Bunch(name=name, values=np.reshape(values, (len(cluster_ids),) * 2))

        view = SimilarityMatrixView(similarities=similarities, similarity_names=lambda: pairs)
        highlighted = []

        @connect(sender=view)
        def on_highlight_clusters(sender, cluster_ids=()):
            highlighted.append(cluster_ids)

        # Stepping before any selection chooses the metric of the next selection.
        view.next_similarity_metric()
        view.on_select(cluster_ids=[10, 11, 12])
        assert view.similarity_name == 'second'
        view.next_similarity_metric()

        # The hovered cell stays hovered, and shows its value for each metric.
        view._set_hover((0, 0, 1))
        assert view.status == '10 vs 11: 0.000 (first)'
        view.next_similarity_metric()
        assert view.status == '10 vs 11: 1.000 (second)'
        assert highlighted == [[10, 11]]

        # When sorting puts other clusters in the cell, these are highlighted.
        view.toggle_sort_by_similarity(True)
        view._set_hover((0, 0, 1))
        before = view.hovered_cluster_ids
        view.next_similarity_metric()
        assert view.hovered_cluster_ids != before
        assert highlighted[-1] == view.hovered_cluster_ids

        # A hidden view with a pending selection only records the metric.
        view._pending_selection = ([10, 11], {})
        matrices = view.matrices
        view.next_similarity_metric()
        assert view.similarity_name == 'second'
        assert view.matrices is matrices

        unconnect(on_highlight_clusters)
        view.close()

    def test_sort_by_similarity(self):
        # Two pairs of similar clusters, interleaved in the selection.
        values = np.array(
            [
                [np.nan, 0.1, 0.9, 0.1],
                [0.1, np.nan, 0.1, 0.8],
                [0.9, 0.1, np.nan, 0.2],
                [0.1, 0.8, 0.2, np.nan],
            ]
        )
        ids = [10, 11, 12, 13]

        def similarities(cluster_ids):
            i = [ids.index(c) for c in cluster_ids]
            return Bunch(name='test', values=values[np.ix_(i, i)])

        view = SimilarityMatrixView(similarities=similarities)
        view.on_select(cluster_ids=ids)
        assert view.matrices[0].cluster_ids == ids

        view.toggle_sort_by_similarity(True)
        matrix = view.matrices[0]
        order = matrix.cluster_ids
        assert abs(order.index(10) - order.index(12)) == 1
        assert abs(order.index(11) - order.index(13)) == 1
        np.testing.assert_array_equal(matrix.values, similarities(order).values)
        assert view.state['sort_by_similarity']

        view.toggle_sort_by_similarity(False)
        assert view.matrices[0].cluster_ids == ids
        view.close()

    def test_one_matrix_per_shank(self):
        view = SimilarityMatrixView(
            similarities=self.controller.get_pairwise_similarities,
            cluster_shank=lambda c: (c % 2,),
        )
        view.on_select(cluster_ids=[0, 1, 2, 3, 5])
        assert [m.title for m in view.matrices] == ['Shank 0', 'Shank 1']
        assert [m.cluster_ids for m in view.matrices] == [[0, 2], [1, 3, 5]]
        view.canvas.resize(500, 300)
        for k, matrix in enumerate(view.matrices):
            center = view.cell_rect(k, 1, 0).center()
            assert view._cell_at(center.x(), center.y()) == (k, 1, 0)
        view.canvas.grab()
        view.close()
