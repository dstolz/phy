"""Regression test of the local attributes of the views that are dictionaries."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from phylib.utils import Bunch, load_json, save_json

from ..state import GUIState

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_gui_state_restores_local_dictionaries(tempdir):
    global_path = tempdir / 'global/state.json'
    local_path = tempdir / 'local/state.json'
    view = Bunch(name='MyView', local_state_attrs=('thresholds', 'thresh', 'empty'))
    local_keys = [f'MyView.{key}' for key in view.local_state_attrs]
    save_json(global_path, {'MyView': {'n_bins': 100}})
    state = GUIState(global_path, local_path=local_path, local_keys=list(local_keys))
    state.update_view_state(view, {'thresholds': {'template': 3.5}, 'empty': {}})
    state.save()
    assert load_json(local_path) == {'MyView': {'thresholds': {'template': 3.5}, 'empty': {}}}

    # A global value of a local attribute comes from another dataset.
    save_json(global_path, {'MyView': {'n_bins': 100, 'thresh': 5.0}})
    state = GUIState(global_path, local_path=local_path, local_keys=list(local_keys))
    view_state = state.get_view_state(view)
    assert view_state['thresholds'] == {'template': 3.5}
    # Another attribute whose name starts the same is still left out.
    assert 'thresh' not in view_state
    assert view_state['n_bins'] == 100
