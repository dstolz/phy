"""Test unit matching with another session in the Template GUI."""

import re
import unittest

import numpy as np
from phylib.utils import Bunch, connect, unconnect
from phylib.utils import event as phylib_event
from PyQt5.QtCore import QThread

from phy.apps._unit_match_gui import QUALITY_MENU, UnitMatchView
from phy.apps.tests.test_base import MinimalControllerTests
from phy.cluster import _unit_match as um
from phy.cluster.tests.test_unit_match import _digest, _two_sessions
from phy.cluster.tests.unit_match_data import label_all, make_second_session
from phy.gui.qt import mock_dialogs

from .test_gui import _make_dataset, _template_controller


def _status(view):
    """The whole status line of the view's dock, which shows it elided."""
    return view.dock._status.toolTip() or view.dock.status


class UnitMatchTests(MinimalControllerTests, unittest.TestCase):
    @classmethod
    def get_controller(cls, tempdir):
        (tempdir / 'day1').mkdir()
        dataset = _make_dataset(tempdir / 'day1', param='dense', has_spike_attributes=False)
        label_all(dataset.parent, other={2: 'noise', 5: 'mua'})
        cls.other_params, cls.truth = make_second_session(
            dataset.parent,
            tempdir / 'day2',
            seed=1,
            drop_channels=(3, 10),
            position_shift=(0.0, 20.0),
            noise=0.05,
        )
        cls.other_before = _digest(cls.other_params.parent)
        return _template_controller(tempdir, dataset.parent)

    def _action(self):
        (actions,) = [a for a in self.gui.actions if a.name == 'Unit matching']
        return actions, actions.get('Match units with another session…')

    def test_unit_match_1_action(self):
        """The action is in the Quality menu, with a description and a snippet."""
        actions, action = self._action()
        assert actions.menu == QUALITY_MENU
        menu = self.gui.get_menu(QUALITY_MENU)
        assert action in menu.actions()
        assert action.text() == 'Match units with another session…'
        assert 'Nothing is written in either dataset' in action.statusTip()
        assert '(alias: mu)' in action.statusTip()
        # The view is also offered in View > Add view.
        assert 'UnitMatchView' in self.controller.view_creator
        assert not self.gui.list_views(UnitMatchView)

        # Cancelling the file dialog creates the view, empty, and computes nothing.
        with mock_dialogs(' '):
            action.trigger()
        (view,) = self.gui.list_views(UnitMatchView)
        assert view.result is None
        assert _status(view) == 'No session matched yet'
        assert not view.export_button.isEnabled() and not view.again_button.isEnabled()
        assert 'Nothing is written in either dataset' in view.info.text()

    def test_unit_match_2_match(self):
        """Choosing the other session fills the table with this session's good units."""
        cls = self.__class__
        (view,) = self.gui.list_views(UnitMatchView)
        dirty = self.supervisor.is_dirty()
        _, action = self._action()
        with mock_dialogs(str(cls.other_params)):
            action.trigger()
        assert len(self.gui.list_views(UnitMatchView)) == 1
        result = view.result
        assert result is not None
        assert view.other_params_path == str(cls.other_params)
        assert result.a.label == 'day1' and result.b.label == 'day2'
        assert result.shift == approx_shift()

        # Every good unit of this session is a row; the noise and mua clusters are not.
        rows = {row['id']: row for row in view.table._model._rows}
        good = [
            int(c)
            for c in self.cluster_ids
            if self.supervisor.cluster_meta.get('group', c) == 'good'
        ]
        assert sorted(rows) == sorted(good) and 2 not in rows and 5 not in rows
        for unit, row in rows.items():
            assert row['match'] == cls.truth[unit]
            assert 0.8 <= row['score'] <= 1
            assert row['acg'] is None  # too few spikes: an empty cell
            assert row['channels'] > 0 and row['distance_um'] < 10
        assert list(view.table.columns) == list(UnitMatchView.columns)
        # Sorted by decreasing score.
        scores = [rows[i]['score'] for i in view.table._visible_ids()]
        assert scores == sorted(scores, reverse=True)

        # The key numbers are in the view, in its dock and in the status bar.
        assert f'{len(good)}/{len(good)} units matched with day2' in _status(view)
        assert re.search(r'shift x [+-]0, y \+20 µm', _status(view))
        assert str(cls.other_params) in view.info.text()
        assert 'Control of day1' in view.info.text()
        assert 'matches between' in self.gui.status_message
        assert view.export_button.isEnabled() and view.again_button.isEnabled()

        # Nothing is changed in this session's curation, nothing written in the other dataset.
        assert self.supervisor.is_dirty() == dirty
        assert _digest(cls.other_params.parent) == cls.other_before

    def test_unit_match_3_links(self):
        """A row selects its unit in the GUI; a selection in the GUI shows its row."""
        (view,) = self.gui.list_views(UnitMatchView)
        ids = view.table._visible_ids()
        unit = ids[3]
        index = view.table._proxy.index(3, 0)
        view.table._on_row_clicked(index)
        self.supervisor.block()
        assert self.selected == [unit]
        assert view.table.get_selected_ids() == [unit]
        # The two waveforms and the autocorrelogram panel are drawn.
        axes = view.match_figure.axes
        assert len(axes) == 2
        assert f'unit {unit}' in view.match_figure.get_suptitle()
        assert len(axes[0].lines) > 4

        other = ids[7]
        self.supervisor.select([other])
        self.supervisor.block()
        assert view.table.get_selected_ids() == [other]
        assert f'unit {other}' in view.match_figure.get_suptitle()
        # A cluster that is not in the table (noise) does not keep the match of another one.
        self.supervisor.select([2])
        self.supervisor.block()
        assert view.table.get_selected_ids() == []
        assert not view.match_figure.axes
        assert 'Unit 2 was not matched' in view.match_figure.texts[0].get_text()
        assert 'Only units labelled good' in view.info.text()

    def test_unit_match_4_export(self):
        cls = self.__class__
        (view,) = self.gui.list_views(UnitMatchView)
        path = cls._tempdir / 'exported.tsv'
        with mock_dialogs(str(path)):
            view.actions.get('Export TSV…').trigger()
        lines = path.read_text(encoding='utf8').splitlines()
        assert lines[0].split('\t') == list(um.MATCH_COLUMNS)
        assert len(lines) == 1 + len(view.result.matches)
        assert 'unit matches written to' in self.gui.status_message

    def test_unit_match_5_parameters(self):
        """Parameters are in the view's menu; changing one runs the matching again."""
        (view,) = self.gui.list_views(UnitMatchView)
        names = set(view.actions._actions_dict)
        assert {
            'Choose session…',
            'Match again',
            'Export TSV…',
            'Set score threshold (0 to 1)…',
            'Set largest distance between matched units (µm)…',
            'Set largest probe shift (µm, 0 for none)…',
            'Match all units not labelled noise',
        } <= names

        view.set_threshold(1.0)
        assert view.threshold == 1.0 and view.result.params.threshold == 1.0
        assert view.result.matches == []
        # Without match, every unit is still a row, with empty cells.
        rows = view.table._model._rows
        assert len(rows) == len(view.result.a) and all(r.get('match') is None for r in rows)
        unit = rows[0]['id']
        view.show_unit(unit)
        assert 'has no match' in view.match_figure.texts[0].get_text()

        # An invalid value changes nothing and says why.
        view.set_threshold('2')
        assert view.threshold == 1.0
        assert 'Score threshold' in self.gui.status_message
        view.set_max_distance_um('abc')
        assert view.max_distance_um == 40.0

        view.set_threshold(0.8)
        view.set_max_distance_um(30)
        view.set_max_shift_um(0)
        assert view.result.shift_n_pairs == 0
        assert 'no shift removed' in _status(view)
        view.set_max_shift_um(50)
        assert len(view.result.matches) == len(view.result.a)

        # All units not labelled noise: the mua cluster joins.
        view.toggle_all_units(True)
        assert view.groups == 'all'
        ids = [row['id'] for row in view.table._model._rows]
        assert 5 in ids and 2 not in ids
        view.toggle_all_units(False)
        assert 5 not in [row['id'] for row in view.table._model._rows]

    def test_unit_match_6_outdated(self):
        """A merge makes the matches outdated; nothing is recomputed behind the user's back."""
        (view,) = self.gui.list_views(UnitMatchView)
        result = view.result
        ids = view.table._visible_ids()[:2]
        self.supervisor.select(ids)
        self.supervisor.block()
        self.merge()
        assert view.result is result
        assert _status(view).startswith('OUTDATED')
        assert view.info.text().startswith('Outdated')
        # A row of a unit that no longer exists says so instead of selecting it.
        view._on_row(view.table, ids[0])
        assert 'no longer exists' in self.gui.status_message

        # Matching again uses the live clusters: the merged cluster has no group, so it is
        # not among the good units any more.
        view.match_again()
        assert not _status(view).startswith('OUTDATED')
        new_ids = [row['id'] for row in view.table._model._rows]
        assert ids[0] not in new_ids and ids[1] not in new_ids
        self.undo()
        self.supervisor.block()
        assert _status(view).startswith('OUTDATED')
        view.match_again()
        # A change of group changes which units are matched.
        assert not _status(view).startswith('OUTDATED')
        self.supervisor.select([ids[0]])
        self.supervisor.block()
        self.move('best_to_mua')
        assert _status(view).startswith('OUTDATED')
        self.undo()
        view.match_again()
        assert ids[0] in [row['id'] for row in view.table._model._rows]

    def test_unit_match_7_errors(self):
        cls = self.__class__
        (view,) = self.gui.list_views(UnitMatchView)
        result = view.result
        view.match(cls._tempdir / 'nowhere' / 'params.py')
        assert 'Unit matching failed: There is no file' in view.info.text()
        assert view.result is result
        # A session without good unit: an explanation, and the previous table stays.
        (cls._tempdir / 'none').mkdir()
        empty, _ = make_second_session(cls.other_params.parent, cls._tempdir / 'none')
        label_all(empty.parent, group='mua')
        view.match(empty)
        assert 'The other session has no unit labelled good' in view.info.text()
        assert view.result is result and not view._busy
        view.match(cls.other_params)
        assert view.result is not result and view.result.matches

    def test_unit_match_8_state_and_close(self):
        """The other session is remembered for the dataset; closing removes every handler."""
        cls = self.__class__
        (view,) = self.gui.list_views(UnitMatchView)
        view.set_threshold(0.85)
        name = view.name
        n_actions = len(self.gui.actions)
        view.dock.close()
        self.qtbot.wait(50)
        assert not self.gui.list_views(UnitMatchView)
        assert len(self.gui.actions) == n_actions - 1
        state = self.gui.state[name]
        assert state['other_params_path'] == str(cls.other_params)
        assert state['threshold'] == 0.85 and state['groups'] == 'good'
        assert f'{name}.other_params_path' in self.gui.state._local_keys

        # Events no longer reach the closed view.
        before = (view._outdated, view.table.get_selected_ids())
        self.supervisor.select([int(self.cluster_ids[0])])
        self.supervisor.block()
        assert (view._outdated, view.table.get_selected_ids()) == before

        # A new view starts from the saved parameters and offers the same session again,
        # without computing anything by itself.
        before = list(phylib_event._EVENT._callbacks)
        view = self.gui.create_and_add_view('UnitMatchView')
        assert view.threshold == 0.85
        assert view.other_params_path == str(cls.other_params)
        assert view.result is None and view.again_button.isEnabled()
        assert 'Last session matched' in view.info.text()
        computed = []

        @connect(sender=view)
        def on_unit_matches_computed(sender, result):
            computed.append(result)

        view.again_button.click()
        unconnect(on_unit_matches_computed)
        assert len(computed) == 1 and view.result is computed[0]
        dock = view.dock
        dock.close()
        self.qtbot.wait(50)
        # The second view left no handler behind. (The GUI keeps its own handler for the
        # closing of each dock it ever had.)
        left = [c for c in phylib_event._EVENT._callbacks if c not in before and c[1] is not dock]
        assert left == []


def approx_shift():
    from pytest import approx

    return approx(np.array([0.0, 20.0]), abs=0.5)


def test_unit_match_view_threaded(qtbot, tempdir):
    """The matching runs on a worker thread; its progress and its result come back on the GUI
    thread, and a view closed meanwhile ignores them."""
    a, b, truth = _two_sessions(n=6, only_a=1, only_b=0)
    other = tempdir / 'params.py'
    other.write_text('')
    seen = {}

    def compute(curation, path, params, groups, progress):
        seen.update(curation=curation, path=path, groups=groups, thread=QThread.currentThread())
        progress('halfway')
        return Bunch(result=um.match_sessions(a, b, params), control=None)

    selected = []
    view = UnitMatchView(
        snapshot=lambda: 'curation',
        compute=compute,
        select=lambda unit: selected.append(unit) or True,
        dir_path=tempdir,
        enable_threading=True,
    )
    qtbot.addWidget(view)
    view.match(other)
    assert view._busy and not view.choose_button.isEnabled()
    # A second request while one is running is refused.
    view.match(other)
    qtbot.waitUntil(lambda: view.result is not None, timeout=10000)
    assert not view._busy and view.choose_button.isEnabled()
    assert seen['curation'] == 'curation' and seen['path'] == other and seen['groups'] == 'good'
    assert seen['thread'] is not QThread.currentThread()
    assert {m['unit_a']: m['unit_b'] for m in view.result.matches} == truth
    assert len(view.table._model._rows) == len(a)
    unit = view.result.matches[0]['unit_a']
    view._on_row(view.table, unit)
    assert selected == [unit]

    # An error on the worker thread is reported, and the table stays.
    def failing(curation, path, params, groups, progress):
        raise ValueError('The sessions have different sample rates')

    result = view.result
    view._compute = failing
    view.match(other)
    qtbot.waitUntil(lambda: not view._busy, timeout=10000)
    assert 'Unit matching failed: The sessions have different sample rates' in view.info.text()
    assert view.result is result

    # A result that arrives after the view is closed is dropped.
    view._compute = compute
    view.match(other)
    view.close()
    qtbot.wait(300)
    assert view.result is result and view._closed
