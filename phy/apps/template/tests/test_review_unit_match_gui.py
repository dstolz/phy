"""Regression test: an option of the Unit Match view changed while a match is running."""

import threading

from phylib.utils import Bunch

from phy.apps._unit_match_gui import UnitMatchView
from phy.cluster import _unit_match as um
from phy.cluster.tests.test_unit_match import _two_sessions


def _view(qtbot, tempdir):
    """A threaded view whose first computation waits for `release`."""
    a, b, _ = _two_sessions(n=6, only_a=1, only_b=0)
    good_a = um._subset(a, a.unit_ids[:4])
    (tempdir / 'params.py').write_text('')
    release = threading.Event()
    calls = []

    def compute(curation, path, params, groups, progress):
        calls.append((params.threshold, groups))
        assert release.wait(20)
        session = good_a if groups == 'good' else a
        return Bunch(result=um.match_sessions(session, b, params), control=None)

    view = UnitMatchView(compute=compute, dir_path=tempdir, enable_threading=True)
    qtbot.addWidget(view)
    return view, release, calls


def test_option_changed_while_matching(qtbot, tempdir):
    view, release, calls = _view(qtbot, tempdir)
    shown = []
    fill = view._fill

    def record():
        fill()
        shown.append((len(view.result.a), view.summary()[2]))

    view._fill = record
    view.match(tempdir / 'params.py')
    assert view._busy
    view.toggle_all_units(True)
    release.set()
    qtbot.waitUntil(lambda: len(shown) == 2 and not view._busy, timeout=20000)

    # The matching ran again with the new option, and each result is described by the units
    # that it was computed on.
    assert calls == [(0.8, 'good'), (0.8, 'all')]
    assert shown == [
        (4, 'Only units labelled good are matched, in both sessions.'),
        (7, 'All units not labelled noise are matched, in both sessions.'),
    ]
    assert view.groups == 'all'


def test_threshold_changed_while_matching(qtbot, tempdir):
    view, release, calls = _view(qtbot, tempdir)
    view.match(tempdir / 'params.py')
    view.set_threshold(0.9)
    # Turned on and off again: nothing else to do.
    view.toggle_all_units(True)
    view.toggle_all_units(False)
    release.set()
    qtbot.waitUntil(
        lambda: view.result is not None and view.result.params.threshold == 0.9, timeout=20000
    )
    qtbot.waitUntil(lambda: not view._busy, timeout=20000)
    assert calls == [(0.8, 'good'), (0.9, 'good')]
