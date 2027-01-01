"""Regression tests for the Cluster Scatter View of the Template GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np

from .test_button_bars import gui  # noqa: F401

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_cluster_scatter_view_keeps_filter_after_merge(qtbot, gui):  # noqa: F811
    view = gui.list_views('ClusterScatterView')
    view = view[0] if view else gui.create_and_add_view('ClusterScatterView')
    supervisor = view.cluster_info.__self__

    supervisor.cluster_view.filter('id < 10')
    qtbot.waitUntil(lambda: len(view.all_cluster_ids) == 10)

    supervisor.merge([2, 5])
    supervisor.block()
    shown = np.sort(supervisor.shown_cluster_ids)
    assert len(shown) == 8
    np.testing.assert_array_equal(view.all_cluster_ids, shown)

    supervisor.undo()
    supervisor.block()
    np.testing.assert_array_equal(view.all_cluster_ids, np.arange(10))
