"""Test the values typed in prompts and snippets, the snippet mode, and the busy cursor."""

from phylib.utils.testing import captured_logging
from pytest import mark, raises

from ..actions import parse_text, parse_value
from ..qt import QApplication, Qt, busy_cursor, mock_dialogs


@mark.parametrize(
    'text,expected',
    [
        ('-1', (-1,)),
        ('-0.5 1e-3', (-0.5, 0.001)),
        ('pre-motor', ('pre-motor',)),
        ('3-5 a,2', ([3, 4, 5], ['a', 2])),
    ],
)
def test_typed_numbers_and_dashes(gui, actions, text, expected):
    args = []

    @actions.add(prompt=True, alias='tt')
    def typed(*args_):
        args.append(args_)

    with mock_dialogs((text, True)):
        actions.get('typed').trigger()
    gui.snippets.run(f':tt {text}')
    assert args == [expected, expected]


def test_parse_value():
    for text, value in (('5', 5), ('-1', -1), ('0.50', 0.5), ('1e-3', 0.001), ('0', 0)):
        assert parse_value(text) == value
        assert not isinstance(parse_value(text), str)
    for text in ('007', '2-3', '2024-06', 'a,b', '1,2', 'nan', 'inf', '1_000', 'two words', ''):
        assert parse_value(text) == text


def test_typed_text_parser(gui, actions):
    """An action can take the whole text, and an error of its parser is reported."""
    args = []

    def parse(text):
        if text == 'bad':
            raise ValueError('not good')
        return parse_text(text)

    @actions.add(prompt=True, parser=parse)
    def expression(text):
        args.append(text)

    with mock_dialogs(('a > 5 && b == -1', True)):
        actions.get('expression').trigger()
    gui.snippets.run(':expression c-d, e')
    assert args == ['a > 5 && b == -1', 'c-d, e']

    with captured_logging('phy.gui.actions') as buf, mock_dialogs(('bad', True)):
        actions.get('expression').trigger()
    assert 'not good' in buf.getvalue()
    assert len(args) == 2


def test_snippet_quotes_can_be_typed(qtbot, gui, actions):
    args = []
    actions.add(args.append, name='expression', parser=parse_text, docstring='Take a text.')
    text = """a == 'b' || c == "d\""""

    gui.activateWindow()
    gui.snippets.mode_on()
    qtbot.keyClicks(gui, f'expression {text}')
    assert gui.snippets.command == f':expression {text}'
    qtbot.keyClick(gui, Qt.Key_Return)
    assert args == [text]


@mark.parametrize('leave', ['escape', 'enter'])
def test_snippet_mode_keeps_disabled_actions(gui, actions, leave):
    actions.add(lambda: None, name='on', docstring='on')
    actions.add(lambda: None, name='off', docstring='off')
    actions.add(lambda: None, name='later', docstring='later')
    actions.disable('off')
    actions.disable('later')

    gui.snippets.mode_on()
    assert not actions.get('on').isEnabled()
    # Enabled by the application while the snippet is typed.
    actions.enable('later')
    if leave == 'escape':
        gui.snippets.actions._snippet_disable()
    else:
        gui.snippets.actions._snippet_activate()

    assert actions.get('on').isEnabled()
    assert not actions.get('off').isEnabled()
    assert actions.get('later').isEnabled()
    # The actions of the snippet mode, except the one that starts it.
    assert gui.snippets.actions.get('enable_snippet_mode').isEnabled()
    assert not gui.snippets.actions.get('_snippet_0').isEnabled()


def test_snippet_does_not_run_a_disabled_action(gui, actions):
    called = []
    actions.add(lambda: called.append(1), name='mine', docstring='mine')
    actions.disable('mine')
    with captured_logging('phy.gui.actions') as buf:
        gui.snippets.run(':mine')
    assert 'unavailable' in buf.getvalue()
    assert not called

    actions.enable('mine')
    gui.snippets.run(':mine')
    assert called == [1]


def test_snippet_toggles_a_checkable_action(gui, actions):
    options = []
    actions.add(options.append, name='option', checkable=True, docstring='option')
    action = actions.get('option')

    for snippet, checked in ((':option', True), (':option', False), (':option 1', True)):
        gui.snippets.run(snippet)
        assert action.isChecked() is checked
        assert options[-1] is checked
    # Nothing to do: the option is already on.
    gui.snippets.run(':option 1')
    assert options == [True, False, True]
    gui.snippets.run(':option 0')
    assert not action.isChecked()


def test_busy_cursor_removed_after_error(qapp, actions):
    with raises(RuntimeError), busy_cursor():
        assert QApplication.overrideCursor().shape() == Qt.WaitCursor
        raise RuntimeError
    assert QApplication.overrideCursor() is None

    @actions.add(set_busy=True)
    def failing():
        raise RuntimeError

    actions.get('failing').trigger()
    assert QApplication.overrideCursor() is None


def test_snippet_reports_a_value_error(gui, actions):
    """A `ValueError` is an error of the action, not a sign that the action does not exist."""

    def fail(text):
        raise ValueError('not good')

    actions.add(lambda text: None, name='unreadable', parser=fail, docstring='Fail to parse.')
    actions.add(fail, name='failing', docstring='Fail to run.')
    for snippet in (':unreadable x', ':failing x'):
        with captured_logging('phy.gui.actions') as buf:
            gui.snippets.run(snippet)
        assert 'not good' in buf.getvalue()
        assert "Couldn't find" not in buf.getvalue()
