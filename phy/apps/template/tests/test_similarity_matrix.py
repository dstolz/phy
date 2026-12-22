"""Test the Similarity Matrix View in the Template GUI."""

import unittest

import numpy as np
from phylib.utils import Bunch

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
            assert view.similarity_name == name
            b = controller.get_pairwise_similarities(cluster_ids)
            assert np.isnan(np.diag(b.values)).all()
            if name != 'peak_channel':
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
        view._hover_at(center.x(), center.y())
        table = self.cluster_view
        assert view.hovered_cluster_ids == pair
        assert waveform._highlighted_cluster_ids == set(pair)
        assert table._highlighted_ids == set(pair)
        assert f'{pair[0]} vs {pair[1]}' in view.status
        view.canvas.repaint()

        # A row label highlights one cluster.
        center = view.cell_rect(k, 1, -1).center()
        view._hover_at(center.x(), center.y())
        assert view.hovered_cluster_ids == pair[1:]

        view._hover_at(-10, -10)
        assert not waveform._highlighted_cluster_ids
        assert not table._highlighted_ids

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
        view.dock.close()
        self.qtbot.wait(100)
        assert not waveform._highlighted_cluster_ids
        assert not table._highlighted_ids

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
