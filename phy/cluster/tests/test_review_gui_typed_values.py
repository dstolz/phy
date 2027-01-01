"""Test the values typed in the curation prompts and snippets: labels, groups, filters and ids."""

from phylib.utils.testing import captured_logging
from pytest import mark

from phy.gui.qt import mock_dialogs

from .test_supervisor import gui, supervisor  # noqa: F401


def _type(supervisor, how, name, text):  # noqa: F811
    """Type the arguments of an action in its dialog, or in a snippet."""
    if how == 'prompt':
        actions = supervisor.actions if name in supervisor.actions else supervisor.select_actions
        with mock_dialogs((text, True)):
            actions.get(name).trigger()
    else:
        supervisor.gui.snippets.run(f':{name} {text}')
    supervisor.block()


@mark.parametrize('how', ['prompt', 'snippet'])
@mark.parametrize(
    'text,value',
    [
        ('layer 2-3', '2-3'),
        ('layer 2024-06', '2024-06'),
        ('layer pv,sst', 'pv,sst'),
        ('layer 007', '007'),
        ('layer pre-motor', 'pre-motor'),
        ('layer a good unit', 'a good unit'),
        ('layer -1', -1),
        ('layer -0.5', -0.5),
        ('layer 5', 5),
        ('layer good', 'good'),
    ],
)
def test_label_value_is_what_was_typed(supervisor, how, text, value):  # noqa: F811
    supervisor.select([20])
    supervisor.block()
    _type(supervisor, how, 'label', text)
    stored = supervisor.cluster_meta.get('layer', 20)
    assert stored == value
    assert type(stored) is type(value)
    for cluster_id in (0, 2, 3, 5, 10):
        assert supervisor.cluster_meta.get('layer', cluster_id) is None
    supervisor.undo()
    supervisor.block()
    assert supervisor.cluster_meta.get('layer', 20) is None


@mark.parametrize('ids,expected', [('10', {10}), ('1-2', {1, 2}), ('10,20', {10, 20})])
def test_label_other_clusters(supervisor, ids, expected):  # noqa: F811
    """Cluster ids after the value keep their syntax."""
    supervisor.select([30])
    supervisor.block()
    _type(supervisor, 'snippet', 'label', f'layer 2-3 {ids}')
    labeled = {
        cluster_id
        for cluster_id in map(int, supervisor.clustering.cluster_ids)
        if supervisor.cluster_meta.get('layer', cluster_id) == '2-3'
    }
    assert labeled == expected


def test_select_and_move_ids(supervisor):  # noqa: F811
    for text, expected in (('1-2', [1, 2]), ('1 20', [1, 20]), ('20,1', [20, 1])):
        _type(supervisor, 'snippet', 'select', text)
        assert supervisor.selected == expected

    _type(supervisor, 'snippet', 'move', 'good 10,20')
    assert supervisor.cluster_meta.get('group', 10) == 'good'
    assert supervisor.cluster_meta.get('group', 20) == 'good'
    supervisor.select([30])
    supervisor.block()
    _type(supervisor, 'prompt', 'move', 'pre-motor best')
    assert supervisor.cluster_meta.get('group', 30) == 'pre-motor'


@mark.parametrize('how', ['prompt', 'snippet'])
@mark.parametrize(
    'text,expected',
    [
        ('id > 5', [30, 20, 11, 10]),
        ("group == 'good'", [11, 1]),
        ('id>-1 && id <= 2', [2, 1, 0]),
        # Only the clusters 10 and 0 have a value.
        ('test_label > 200', [0]),
    ],
)
def test_filter_expression(supervisor, how, text, expected):  # noqa: F811
    _type(supervisor, how, 'filter', text)
    assert supervisor.shown_cluster_ids == expected
    supervisor.select_all()
    supervisor.block()
    assert supervisor.selected == expected


def test_merge_preview_survives_snippet_mode(supervisor):  # noqa: F811
    """Leaving the snippet mode does not enable what the merge preview disables."""
    supervisor.select([20, 30])
    supervisor.block()
    save = supervisor.gui.file_actions.get('save')
    assert not save.isEnabled()
    supervisor.actions.get('preview_merge').trigger()
    names = ('split', 'label', 'undo', 'merge', 'preview_merge')
    enabled = [supervisor.actions.get(name).isEnabled() for name in names]
    assert enabled == [False, False, False, True, True]

    supervisor.gui.snippets.mode_on()
    supervisor.gui.snippets.mode_off()
    assert [supervisor.actions.get(name).isEnabled() for name in names] == enabled
    assert not save.isEnabled()

    with captured_logging('phy.gui.actions') as buf:
        supervisor.gui.snippets.run(':label layer 1')
    assert 'unavailable' in buf.getvalue()
    supervisor.actions.get('preview_merge').trigger()
