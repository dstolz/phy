"""Test the selection of the next clusters of the cluster view."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from pytest import fixture, mark

from phy.gui import GUI
from phy.gui.qt import Qt

from ..supervisor import Supervisor

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

# The cluster view shows them by descending id: 30, 20, 11, 10, 2, 1, 0.
CLUSTERS = (0, 1, 2, 10, 11, 20, 30)


@fixture
def gui(tempdir, qtbot):
    gui = GUI(position=(200, 100), size=(500, 500), config_dir=tempdir)
    gui.set_default_actions()
    with qtbot.waitExposed(gui):
        gui.show()
    yield gui
    gui.close()
    qtbot.wait(5)


@fixture
def supervisor(gui):
    supervisor = Supervisor(
        np.repeat(CLUSTERS, 2),
        cluster_groups={11: 'noise', 2: 'mua'},
        similarity=lambda c: [(other, 1.0) for other in CLUSTERS if other != c],
        sort=('id', 'desc'),
    )
    supervisor.attach(gui)
    supervisor.set_skip_masked_clusters(False)
    supervisor.block()
    return supervisor


def _select(supervisor, cluster_ids):
    supervisor.select(cluster_ids)
    supervisor.block()
    assert supervisor.selected_clusters == cluster_ids


def _select_next(supervisor, n):
    supervisor.select_actions.get(f'select_next_{n}').trigger()
    supervisor.block()
    assert supervisor.task_logger.has_finished()
    return supervisor.selected_clusters


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


@mark.parametrize(
    'key,selected,expected,message',
    [
        (Qt.Key_1, [30], [30, 20], 'Selected 2 clusters.'),
        (Qt.Key_2, [30], [30, 20, 11], 'Selected 3 clusters.'),
        (Qt.Key_2, [11], [11, 10, 2], 'Selected 3 clusters.'),
        # Without a selection, the first clusters.
        (Qt.Key_1, [], [30], 'Selected 1 cluster.'),
        (Qt.Key_3, [], [30, 20, 11], 'Selected 3 clusters.'),
        # Fewer clusters below than asked for, then none.
        (Qt.Key_9, [2], [2, 1, 0], 'Selected 3 clusters.'),
        (Qt.Key_1, [0], [0], 'No cluster to select below the selected ones.'),
    ],
)
def test_select_next_shortcuts(qtbot, gui, supervisor, key, selected, expected, message):
    # The shortcuts work with the focus on either table.
    for view in (supervisor.cluster_view, supervisor.similarity_view):
        _select(supervisor, selected)
        view.table_view.setFocus()
        qtbot.keyClick(view.table_view, key, Qt.ControlModifier)
        supervisor.block()
        assert supervisor.selected_clusters == expected
        assert supervisor.task_logger.has_finished()
        assert gui.status_message == message


def test_select_next_extends_several_clusters(supervisor):
    # The clusters below the lowest selected row, whatever the order of the selection. The
    # selected clusters stay, and the first one stays the reference.
    _select(supervisor, [10, 30])
    assert _select_next(supervisor, 1) == [10, 30, 2]
    assert supervisor.selection.state.reference_id == 10
    assert _select_next(supervisor, 1) == [10, 30, 2, 1]


def test_select_next_skips_noise_and_mua(supervisor):
    supervisor.set_skip_masked_clusters(True)
    _select(supervisor, [20])
    assert _select_next(supervisor, 2) == [20, 10, 1]
    # A selected noise cluster still counts as the current one.
    _select(supervisor, [11])
    assert _select_next(supervisor, 1) == [11, 10]


def test_select_next_follows_sort_and_filter(supervisor):
    supervisor.filter('id > 1')
    supervisor.sort('id', 'asc')
    supervisor.block()
    _select(supervisor, [])
    assert _select_next(supervisor, 2) == [2, 10]
    assert _select_next(supervisor, 1) == [2, 10, 11]

    supervisor.filter('id > 100')
    supervisor.block()
    _select_next(supervisor, 1)
    assert supervisor.gui.status_message == 'No cluster to select.'


def _move(supervisor, name):
    supervisor.actions.get(name).trigger()
    supervisor.block()
    assert supervisor.task_logger.has_finished()
    return supervisor.selected_clusters


@mark.parametrize('group', ['good', 'mua', 'noise', 'unsorted'])
@mark.parametrize('which', ['best', 'all'])
def test_move_selects_next_batch(supervisor, group, which):
    _select(supervisor, [30])
    assert _select_next(supervisor, 1) == [30, 20]
    # Every move goes on with as many clusters, down to the end of the table.
    assert _move(supervisor, f'move_{which}_to_{group}') == [11, 10]
    assert {supervisor.cluster_meta.get('group', c) for c in (30, 20)} == {group}
    if which == 'best':
        assert supervisor.selected_similar == []
        assert _move(supervisor, f'move_best_to_{group}') == [2, 1]
        assert _move(supervisor, f'move_best_to_{group}') == [0]
        assert _move(supervisor, f'move_best_to_{group}') == []


def test_move_selects_next_batch_after_several_presses(supervisor):
    _select(supervisor, [30])
    _select_next(supervisor, 1)
    assert _select_next(supervisor, 1) == [30, 20, 11]
    assert _move(supervisor, 'move_best_to_good') == [10, 2, 1]


def test_move_selects_next_batch_until_another_selection(supervisor):
    _select(supervisor, [30])
    _select_next(supervisor, 1)
    assert _move(supervisor, 'move_best_to_good') == [11, 10]
    _select(supervisor, [20])
    assert _move(supervisor, 'move_best_to_good') == [11]
    assert _move(supervisor, 'move_best_to_good') == [10]
    # Several clusters selected in another way are not a batch.
    _select(supervisor, [30, 20])
    assert _move(supervisor, 'move_best_to_mua') == [20]


def test_move_selects_next_batch_after_undo(supervisor):
    _select(supervisor, [30])
    _select_next(supervisor, 1)
    _move(supervisor, 'move_best_to_good')
    assert _move(supervisor, 'move_best_to_good') == [2, 1]
    for expected in ([11, 10], [30, 20]):
        supervisor.actions.undo()
        supervisor.block()
        assert supervisor.selected_clusters == expected
    assert _move(supervisor, 'move_best_to_noise') == [11, 10]


def test_move_selects_next_batch_skips_noise_and_mua(supervisor):
    supervisor.set_skip_masked_clusters(True)
    _select(supervisor, [30])
    _select_next(supervisor, 1)
    # Noise 11 and MUA 2 are passed over.
    assert _move(supervisor, 'move_best_to_noise') == [10, 1]


def test_move_selects_next_batch_when_the_batch_leaves_the_table(supervisor):
    # The next batch is below where the moved one was, not at the top of the filtered table.
    supervisor.filter("group != 'good'")
    supervisor.block()
    _select(supervisor, [20])
    assert _select_next(supervisor, 1) == [20, 11]
    assert _move(supervisor, 'move_best_to_good') == [10, 2]
    assert supervisor.shown_cluster_ids == [30, 10, 2, 1, 0]


def test_move_of_similar_clusters_keeps_the_batch(supervisor):
    _select(supervisor, [30])
    _select_next(supervisor, 1)
    supervisor.select_actions.next()
    supervisor.block()
    assert len(supervisor.selected_similar) == 1
    assert _move(supervisor, 'move_similar_to_good') == [30, 20]
    assert _move(supervisor, 'move_best_to_good') == [11, 10]


def test_select_next_is_unavailable_in_merge_mode(supervisor):
    _select(supervisor, [30])
    supervisor.toggle_merge_mode()
    state = supervisor.selection.state
    assert not supervisor.select_actions.get('select_next_1').isEnabled()
    supervisor.select_actions.select_next_1()
    supervisor.select_next_clusters(1)
    supervisor.block()
    assert supervisor.selection.state is state

    supervisor.toggle_merge_mode()
    assert supervisor.select_actions.get('select_next_1').isEnabled()
