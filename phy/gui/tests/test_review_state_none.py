"""A parameter set to None is saved in the GUI state."""

from phylib.utils import load_json

from ..state import GUIState


def test_gui_state_saves_none(tempdir):
    state = GUIState(tempdir / 'state.json')
    state.update({'limit': None, 'other': 3, '_private': None, 'View': {'a': 1, 'b': None}})
    state.save()
    # Views have their default value for an attribute without a value, as before.
    assert load_json(tempdir / 'state.json') == {'limit': None, 'other': 3, 'View': {'a': 1}}
    state = GUIState(tempdir / 'state.json')
    assert state.get('limit', 10) is None
