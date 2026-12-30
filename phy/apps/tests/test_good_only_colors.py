"""Test the `good_only` color scheme in a GUI."""

import numpy as np

from phy.cluster.views import ClusterScatterView, TraceView
from phy.utils.color import colormaps

from .test_base import MyControllerT, _mock_controller


def test_good_only_color_scheme(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerT)
    supervisor = controller.supervisor
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.block()
        view = gui.list_views(TraceView)[0]
        scatter = gui.list_views(ClusterScatterView)[0]
        a, b, c = (int(i) for i in supervisor.clustering.cluster_ids[:3])
        supervisor.actions.move('good', [a])
        supervisor.actions.move('mua', [b])
        supervisor.block()

        view.toggle_highlighted_spikes(True)
        for v in (view, scatter):
            v.actions.get('Change color scheme to good_only').trigger()
            assert v.color_scheme == 'good_only'
            assert [v.is_cluster_highlighted(i) for i in (a, b, c)] == [True, False, False]

            # The good clusters have the same colors as in the `random` scheme.
            gray = colormaps.cluster_group[0]
            colors = v.get_cluster_colors([a, b, c])[:, :3]
            np.testing.assert_allclose(colors[1:], [gray, gray])
            random = v.color_schemes.get('random').get_colors([a])[0, :3]
            np.testing.assert_allclose(colors[0], random)

        # The Trace View colors the spikes of the good and of the selected clusters.
        def drawn():
            return {int(w.spike_cluster) for w in view._drawn_waveforms()}

        def expected():
            shown = {int(w.spike_cluster) for w in view._displayed_waveforms}
            groups = {i: supervisor.cluster_meta.get('group', i) for i in shown}
            assert 'good' in groups.values() and set(groups.values()) != {'good'}
            return {i for i in shown if groups[i] == 'good' or i in supervisor.selected}

        assert drawn() == expected()

        # The views follow the groups, also with undo.
        updates = []
        view._draw_waveforms = lambda draw=view._draw_waveforms: (updates.append(1), draw())
        supervisor.actions.move('good', [b])
        supervisor.block()
        assert updates
        assert view.is_cluster_highlighted(b)
        assert drawn() == expected()
        updates.clear()
        supervisor.actions.undo()
        supervisor.block()
        assert updates
        assert not view.is_cluster_highlighted(b)
        assert drawn() == expected()
    finally:
        gui.close()
        controller.close()
