"""Test what the GUI state keeps between the sessions of a dataset."""

from phylib.utils import Bunch, load_json, save_json
from pytest import fixture

from ..state import GUIState

VIEW = Bunch(name='MyView', local_state_attrs=('bin', 'thresholds'))
LOCAL_KEYS = ['MyView.bin', 'MyView.thresholds']


@fixture
def paths(tempdir):
    return {
        'path': tempdir / 'global' / 'state.json',
        'local_path': tempdir / 'local' / 'state.json',
    }


def test_local_state_of_a_view_that_is_not_created(paths):
    state = GUIState(**paths)
    state.add_local_keys(LOCAL_KEYS)
    state.update_view_state(VIEW, {'n': 3, 'bin': 0.5, 'thresholds': {'a': 4.5}})
    state.save()
    local = {'MyView': {'bin': 0.5, 'thresholds': {'a': 4.5}}}
    assert load_json(paths['local_path']) == local

    # A session with another view, and one without any local key.
    for keys in (['OtherView.x'], []):
        state = GUIState(**paths)
        state.add_local_keys(keys)
        state.save()
        assert load_json(paths['local_path']) == local
        assert load_json(paths['path']) == {'MyView': {'n': 3}}

    state = GUIState(**paths)
    state.add_local_keys(LOCAL_KEYS)
    assert state.get_view_state(VIEW) == {'n': 3, **local['MyView']}


def test_key_that_is_no_longer_local_becomes_global(paths):
    """The view of the session tells which of its keys are local."""
    save_json(paths['path'], {})
    paths['local_path'].parent.mkdir()
    save_json(paths['local_path'], {'MyView': {'old': 1, 'bin': 2}})
    state = GUIState(**paths)
    state.add_local_keys(LOCAL_KEYS)
    state.update_view_state(VIEW, {'old': 1, 'bin': 2})
    state.save()
    assert load_json(paths['path']) == {'MyView': {'old': 1}}
    assert load_json(paths['local_path']) == {'MyView': {'bin': 2}}


def test_local_dict_is_restored(paths):
    # The value of another dataset in the global file is not mixed with the local one.
    paths['path'].parent.mkdir()
    save_json(paths['path'], {'MyView': {'thresholds': {'b': 9}}})
    state = GUIState(**paths)
    state.add_local_keys(LOCAL_KEYS)
    assert state.get_view_state(VIEW) == {}
    state.update_view_state(VIEW, {'thresholds': {'a': 4.5}})
    state.save()
    save_json(paths['path'], {'MyView': {'thresholds': {'b': 9}}})

    state = GUIState(**paths)
    state.add_local_keys(LOCAL_KEYS)
    assert state.get_view_state(VIEW) == {'thresholds': {'a': 4.5}}


def test_parameter_set_to_none_is_restored(paths):
    state = GUIState(**paths)
    state.update({'limit': None, 'total': 400, '_private': None, 'MyView': {'x': None, 'y': 1}})
    state.save()
    assert load_json(paths['path']) == {'limit': None, 'total': 400, 'MyView': {'y': 1}}

    state = GUIState(**paths)
    # As the controller reads its parameters, with the value of the class by default.
    assert state.get('limit', 100) is None
    assert state.get('total', None) == 400
