"""Test that a split selection drawn in a view never outlives the clusters it was drawn on."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from phylib.utils import Bunch, emit

from phy.plot import NDC
from phy.plot.tests import mouse_press

from ..scatter import ScatterView
from . import _point_to_window
from .test_split_preview import (
    SQUARE,
    _amplitude_lasso,
    _amplitude_view,
    _assert_no_preview,
    _attach,
    _feature_lasso,
    _feature_view,
    _waveform_view,
)

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

_LASSO = [(0.5, 0.2), (9.5, 0.2), (9.5, 0.8), (0.5, 0.8)]


class Supervisor:
    """What sends the `select` events."""


@pytest.fixture
def views(qtbot, gui):
    views = _attach(qtbot, gui, _feature_view(), _amplitude_view(), _waveform_view())
    for v in views:
        v.canvas.panzoom.reset()
    yield views
    for v in views:
        v.close()


def _select(*cluster_ids):
    emit('select', Supervisor(), list(cluster_ids))


def _hide(qtbot, view):
    view.dock.hide()
    qtbot.waitUntil(lambda: not view._dock_visible)


def _set_threshold(qtbot, av):
    pos = _point_to_window(av, (5.0, 0.5))
    mouse_press(qtbot, av.canvas, pos, button='Right', modifiers=('Alt',))
    assert av.split_threshold == pytest.approx(0.5, abs=0.01)


def _draw(qtbot, view, kind):
    """Draw a split selection, and return whether the view still has it."""
    if kind == 'threshold':
        _set_threshold(qtbot, view)
        return lambda: view.split_threshold is not None
    if kind == 'amplitude lasso':
        _amplitude_lasso(qtbot, view, _LASSO)
    else:
        _feature_lasso(qtbot, view, SQUARE)
    return lambda: view.canvas.lasso.count == 4


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


@pytest.mark.parametrize('kind', ['threshold', 'amplitude lasso', 'feature lasso'])
def test_hidden_view_forgets_its_split_selection(qtbot, views, kind):
    """K must not split the new cluster with what was drawn on the previous one."""
    view = views[0] if kind == 'feature lasso' else views[1]
    is_drawn = _draw(qtbot, view, kind)
    assert is_drawn()

    _hide(qtbot, view)
    _select(1)
    assert view.cluster_ids == [1] and view._pending_selection is not None
    assert not is_drawn()
    assert not view._has_split_selection()
    assert not len(view.on_request_split())
    # The other views do not preview it any more.
    _assert_no_preview(*views)

    # Nor does it come back with the view, or with the first cluster.
    _select(0)
    view.dock.show()
    qtbot.waitUntil(lambda: view._pending_selection is None)
    assert not is_drawn()
    assert not len(view.on_request_split())


@pytest.mark.parametrize('kind', ['threshold', 'amplitude lasso', 'feature lasso'])
def test_hidden_view_still_splits_its_cluster(qtbot, views, kind):
    """A split selection made before the view was hidden is valid for the same cluster."""
    view = views[0] if kind == 'feature lasso' else views[1]
    _draw(qtbot, view, kind)
    _hide(qtbot, view)
    spike_ids = view.on_request_split()
    assert 0 < len(spike_ids) < 200
    assert np.all(spike_ids < 200)


def test_hidden_view_keeps_the_lasso_of_its_clusters(qtbot, views):
    """The same clusters selected again are still those that the lasso was drawn on."""
    view = views[0]
    is_drawn = _draw(qtbot, view, 'feature lasso')
    expected = len(view._displayed_spikes_in_lasso())
    _hide(qtbot, view)
    _select(0)
    assert view._pending_selection is not None
    assert is_drawn()
    assert len(view.on_request_split()) >= expected > 0


@pytest.mark.parametrize('kind', ['threshold', 'amplitude lasso'])
def test_hidden_amplitude_view_forgets_its_split_selection(qtbot, views, kind):
    """The same cluster selected again may have the amplitudes of another channel."""
    view = views[1]
    is_drawn = _draw(qtbot, view, kind)
    _hide(qtbot, view)
    _select(0)
    assert not is_drawn()
    assert not len(view.on_request_split())
    _assert_no_preview(*views)


def test_hidden_view_forgets_its_lasso_when_the_axes_change(qtbot, gui):
    """The axes of the template features are the clusters, in the order of the selection."""
    positions = np.random.RandomState(0).uniform(-1, 1, (400, 2))

    def coords(cluster_ids, load_all=False):
        columns = [0, 1] if cluster_ids == [0, 1] else [1, 0]
        ids = [np.arange(200 * c, 200 * (c + 1)) for c in cluster_ids]
        return [Bunch(pos=positions[i][:, columns], spike_ids=i, data_bounds=None) for i in ids]

    (view,) = _attach(qtbot, gui, ScatterView(coords=coords), cluster_ids=(0, 1))
    for point in ((-0.9, 0.0), (-0.9, 0.9), (0.0, 0.9)):
        view.canvas.lasso.add(point)
        emit('lasso_updated', view.canvas, view.canvas.lasso.polygon)
    _hide(qtbot, view)
    _select(1, 0)
    assert view.cluster_ids == [1, 0]
    assert not len(view.on_request_split())
    assert not view._has_split_selection()
    view.close()


def test_visible_view_forgets_its_threshold(qtbot, views):
    """A threshold belongs to the clusters it was set on. A lasso of a visible view stays, by
    design: the view plots the new clusters under it and previews their spikes."""
    kind = 'threshold'
    view = views[1]
    is_drawn = _draw(qtbot, view, kind)
    _select(1)
    assert view.cluster_ids == [1] and not is_drawn()
    assert not len(view.on_request_split())
    _assert_no_preview(*views)


@pytest.mark.parametrize('kind', ['amplitude lasso', 'feature lasso'])
def test_visible_view_keeps_the_lasso_of_its_clusters(qtbot, views, kind):
    """The same clusters in another order, as when the best cluster changes, are the same spikes."""
    view = views[0] if kind == 'feature lasso' else views[1]
    _select(0, 1)
    is_drawn = _draw(qtbot, view, kind)
    _select(1, 0)
    assert is_drawn()
    assert len(view.on_request_split())
