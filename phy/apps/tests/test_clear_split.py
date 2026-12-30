"""Test `Esc`, which clears what is drawn in the views to split clusters, or else the filter."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import pytest
from phylib.utils import Bunch

from phy.cluster.views import (
    AmplitudeView,
    ClusterScatterView,
    FeatureView,
    TraceView,
    WaveformView,
)
from phy.cluster.views.waveform import WaveformSplitBox
from phy.gui.qt import Qt
from phy.plot.tests import mouse_click

from .test_unit_preview import _CLUSTER, Session

_FILTER = 'id >= 0'

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


@pytest.fixture
def session(qtbot, tempdir):
    views = ('FeatureView', 'WaveformView', 'AmplitudeView', 'TraceView', 'ClusterScatterView')
    s = Session(qtbot, tempdir, views=views)
    s.supervisor.filter(_FILTER)
    s.select(_CLUSTER)
    yield s
    s.close()


def _filter(s):
    return s.supervisor.cluster_view._filter_text


def _escape(s, view):
    """Press `Esc` while a plot has the keyboard."""
    s.qtbot.keyClick(view.canvas, Qt.Key_Escape)
    s.supervisor.block()


def _lasso(s, view, n=4):
    w, h = view.canvas.get_size()
    for x, y in ((0.1, 0.1), (0.1, 0.2), (0.2, 0.2), (0.2, 0.1))[:n]:
        mouse_click(s.qtbot, view.canvas, (x * w, y * h), modifiers=('Control',))
    assert view.canvas.lasso.count == n


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_escape_clears_seeds_then_the_filter(session):
    s = session
    view = s.feature_view
    button = view.dock.button_bar.get_button('Clear k-means seeds')
    assert not button.isEnabled()
    s.place_seeds()
    assert button.isEnabled() and s.preview.is_active

    # From another view than that of the seeds.
    _escape(s, s.view(WaveformView))
    s.wait()
    assert view.n_seeds == 0 and not button.isEnabled() and not s.preview.is_active
    # The filter and the selected clusters stay.
    assert _filter(s) == _FILTER and s.supervisor.selected == [_CLUSTER]

    # There is nothing else to clear: `Esc` clears the filter.
    _escape(s, view)
    assert _filter(s) == ''


def test_clear_seeds_button(session):
    s = session
    bar = s.feature_view.dock.button_bar
    # Next to the button that places the seeds, at the start of the bar, where a narrow view has
    # room for them.
    names = [b.action.text() for b in bar.buttons]
    assert names[:2] == ['Place k-means seeds', 'Clear k-means seeds']
    s.place_seeds()
    bar.get_button('Clear k-means seeds').click()
    s.wait()
    assert s.feature_view.n_seeds == 0 and not s.preview.is_active


@pytest.mark.parametrize('cls', [FeatureView, AmplitudeView, ClusterScatterView])
@pytest.mark.parametrize('n', [1, 4])
def test_escape_clears_a_lasso(session, cls, n):
    s = session
    view = s.view(cls)
    _lasso(s, view, n)
    selected = s.supervisor.selected
    _escape(s, view)
    assert view.canvas.lasso.count == 0
    assert _filter(s) == _FILTER and s.supervisor.selected == selected


def test_escape_clears_waveform_boxes(session):
    s = session
    view = s.view(WaveformView)
    view.add_split_box(WaveformSplitBox(view.channel_ids[0], -0.5, 0.5, -1.0, 1.0))
    _escape(s, view)
    assert not view.split_boxes and _filter(s) == _FILTER


def test_escape_clears_the_amplitude_threshold(session):
    s = session
    view = s.view(AmplitudeView)
    w, h = view.canvas.get_size()
    view.on_mouse_press(Bunch(button='Right', modifiers=('Alt',), pos=(w / 3, h / 2)))
    assert view.split_threshold is not None
    _escape(s, view)
    assert view.split_threshold is None and _filter(s) == _FILTER


def test_escape_cancels_the_box_of_the_trace_view(session):
    s = session
    view = s.view(TraceView)
    w, h = view.canvas.get_size()
    view.on_mouse_press(Bunch(button='Left', modifiers=('Control',), pos=(w / 3, h / 3)))
    view.on_mouse_move(Bunch(button='Left', modifiers=('Control',), pos=(w / 2, h / 2)))
    assert view._selection_box.corners is not None
    _escape(s, view)
    assert view._selection_box is None and _filter(s) == _FILTER


def test_escape_leaves_the_previews(session):
    s = session
    outliers, cleanup = s.supervisor.outlier_preview, s.controller.spike_cleanup
    action = s.supervisor.action_creator.edit_actions.get('preview_outliers')

    action.trigger()
    assert outliers.is_active and action.isChecked()
    _escape(s, s.feature_view)
    assert not outliers.is_active and not action.isChecked()
    assert s.gui.status_message == 'Outlier preview left.' and _filter(s) == _FILTER

    assert cleanup.find_double_counted_spikes()
    _escape(s, s.feature_view)
    assert not cleanup.is_active
    assert s.gui.status_message == 'Spike cleanup left.' and _filter(s) == _FILTER


def test_escape_in_merge_mode(session):
    """The lasso goes, but the filter stays: the Cluster View is disabled."""
    s = session
    view = s.view(AmplitudeView)
    s.supervisor.toggle_merge_mode()
    assert s.supervisor.selection.state.is_merge_mode
    _lasso(s, view, 1)
    _escape(s, view)
    assert view.canvas.lasso.count == 0
    _escape(s, view)
    assert _filter(s) == _FILTER


def test_escape_leaves_the_snippet_mode_only(session):
    s = session
    _lasso(s, s.feature_view, 1)
    s.gui.snippets.mode_on()
    _escape(s, s.feature_view)
    assert not s.gui.snippets.is_mode_on()
    assert s.feature_view.canvas.lasso.count == 1 and _filter(s) == _FILTER
