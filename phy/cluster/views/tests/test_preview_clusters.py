"""Test the preview of some of the selected clusters in a view."""

from phy.cluster.views.base import ManualClusteringView


class _View(ManualClusteringView):
    def __init__(self):
        super().__init__(enable_threading=False)
        self.plotted = []

    def on_select(self, cluster_ids=None, **kwargs):
        self.cluster_ids = cluster_ids
        self.plotted.append(list(cluster_ids))


def test_preview_clusters(qtbot):
    view = _View()
    view.on_select(cluster_ids=[1, 2, 3])

    # Another preview replaces the first one, and the end of it restores the selection.
    view.preview_clusters([1, 2])
    view.preview_clusters([3])
    view.preview_clusters([])
    assert view.plotted == [[1, 2, 3], [1, 2], [3], [1, 2, 3]]

    # Without a preview, there is nothing to restore.
    view.preview_clusters([])
    assert len(view.plotted) == 4

    view.auto_update = False
    view.preview_clusters([1, 2])
    assert len(view.plotted) == 4
    view.canvas.close()


def test_preview_clusters_keeps_split_selection(qtbot):
    view = _View()
    view.on_select(cluster_ids=[1, 2, 3])
    view._has_split_selection = lambda: True

    # The view dims the other clusters instead of plotting the previewed ones.
    view.preview_clusters([1, 2])
    assert view.plotted == [[1, 2, 3]]
    assert view._is_dimmed(3) and not view._is_dimmed(1)

    view.preview_clusters([])
    assert not view._is_dimmed(3)
    view.canvas.close()
