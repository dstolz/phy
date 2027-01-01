"""Actions and snippets."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import inspect
import logging
import re
import sys
import traceback
from functools import partial, wraps

from phylib.utils import Bunch

from .button_bar import set_button
from .icons import get_icon, is_color_icon
from .qt import QAction, QKeySequence, busy_cursor, input_dialog, require_qt

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Snippet parsing utilities
# -----------------------------------------------------------------------------


def _parse_arg(s):
    """Parse a number or string."""
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _parse_list(s):
    """Parse a range of ids, or a comma-separated list of values (strings or numbers)."""
    # Range: 'x-y'. Any other dash belongs to a number or to a text: '-1', '1e-3', 'pre-motor'.
    if re.fullmatch(r'\d+-\d+', s):
        m, M = map(int, s.split('-'))
        return list(range(m, M + 1))
    # List of ids: 'x,y,z'
    elif ',' in s:
        return list(map(_parse_arg, s.split(',')))
    else:
        return _parse_arg(s)


def _parse_snippet(s):
    """Parse an entire snippet command."""
    return tuple(map(_parse_list, s.split(' ')))


def parse_value(s):
    """Parse a value to store: a number written in the usual way, or the text itself.

    A text that only looks like a number, such as `007` or `nan`, a range or a list stays a text.

    """
    s = s.strip()
    number = r'-?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    return _parse_arg(s) if re.fullmatch(number, s) else s


def parse_text(s):
    """Parse the arguments of an action that takes a single text, such as an expression."""
    return (s.strip(),)


def _prompt_args(title, docstring, default=None, parser=None):
    """Display a prompt dialog requesting function arguments.

    'default' is a function returning the default value for the proposed input dialog.
    'parser' is a function returning the tuple of arguments written in a text.

    """
    # There are args, need to display the dialog.
    # Extract Example: `...` in the docstring to put a predefined text
    # in the input dialog.
    logger.debug('Prompting arguments for %s', title)
    r = re.search('Example: `([^`]+)`', docstring)
    docstring_ = docstring[: r.start()].strip() if r else docstring
    try:
        text = str(default()) if default else (r.group(1) if r else None)
    except Exception as e:  # pragma: no cover
        logger.error('Error while handling user input: %s', str(e))
        return
    s, ok = input_dialog(title, docstring_, text)
    if not ok or not s:
        return
    # Parse user-supplied arguments and call the function.
    try:
        return (parser or _parse_snippet)(s)
    except Exception as e:
        logger.warning('Invalid arguments `%s`: %s', s, str(e))
        return


# -----------------------------------------------------------------------------
# Show shortcut utility functions
# -----------------------------------------------------------------------------


def _get_shortcut_string(shortcut):
    """Return a string representation of a shortcut."""
    if not shortcut:
        return ''
    if isinstance(shortcut, (tuple, list)):
        return ', '.join([_get_shortcut_string(s) for s in shortcut])
    if isinstance(shortcut, str):
        if hasattr(QKeySequence, shortcut):
            shortcut = QKeySequence(getattr(QKeySequence, shortcut))
        else:
            return shortcut.lower()
    assert isinstance(shortcut, QKeySequence)
    s = shortcut.toString() or ''
    return str(s).lower()


def _get_qkeysequence(shortcut):
    """Return a QKeySequence or list of QKeySequence from a shortcut string."""
    if shortcut is None:
        return []
    if isinstance(shortcut, (tuple, list)):
        return [_get_qkeysequence(s) for s in shortcut]
    assert isinstance(shortcut, str)
    if hasattr(QKeySequence, shortcut):
        return QKeySequence(getattr(QKeySequence, shortcut))
    sequence = QKeySequence.fromString(shortcut)
    assert not sequence.isEmpty()
    return sequence


def _action_tooltip(action, description=None):
    """Return a tooltip naming what an action does and the keys that trigger it.

    The keys are those the action currently holds, written as the platform writes them.

    """
    # Without a description, the action text without its `&` mnemonic markers.
    description = description or re.sub('&(.)', r'\1', action.text())
    keys = [
        sequence.toString(QKeySequence.NativeText)
        for sequence in action.shortcuts()
        if not sequence.isEmpty()
    ]
    return f'{description} ({", ".join(keys)})' if keys else description


def _keep_tooltip_current(action, description=None):
    """Set the action's tooltip, and set it again whenever the action's text or keys change."""

    def update():
        tooltip = _action_tooltip(action, description)
        # Setting the same tooltip emits no `changed` signal, which ends the update.
        if action.toolTip() != tooltip:
            action.setToolTip(tooltip)

    action.changed.connect(update)
    update()


def _show_shortcuts(shortcuts):
    """Display shortcuts."""
    out = []
    for n in sorted(shortcuts):
        shortcut = _get_shortcut_string(shortcuts[n])
        if not n.startswith('_') and not shortcut.startswith('-'):
            out.append(f'- {n:<40} {shortcut:s}')
    if out:
        print('Keyboard shortcuts')
        print('\n'.join(out))
        print('')


def _show_snippets(snippets):
    """Display snippets."""
    out = []
    for n in sorted(snippets):
        snippet = snippets[n]
        if not n.startswith('_'):
            out.append(f'- {n:<40} :{snippet:s}')
    if out:
        print('Snippets')
        print('\n'.join(out))
        print('')


def show_shortcuts_snippets(actions):
    """Show the shortcuts and snippets of an Actions instance."""
    print(actions.name)
    print('-' * len(actions.name))
    print()
    _show_shortcuts(actions.shortcuts)
    _show_snippets(actions._default_snippets)


# -----------------------------------------------------------------------------
# Actions
# -----------------------------------------------------------------------------


def _alias(name):
    # Get the alias from the character after & if it exists.
    alias = name[name.index('&') + 1] if '&' in name else name
    alias = alias.replace(' ', '_').lower()
    return alias


def _expected_args(f):
    if isinstance(f, partial):
        argspec = inspect.getfullargspec(f.func)
    else:
        argspec = inspect.getfullargspec(f)
    f_args = argspec.args
    if 'self' in f_args:
        f_args.remove('self')
    # Remove arguments with defaults from the list.
    if len(argspec.defaults or ()):
        f_args = f_args[: -len(argspec.defaults)]
    # Remove arguments supplied in a partial.
    if isinstance(f, partial):
        f_args = f_args[len(f.args) :]
        f_args = [arg for arg in f_args if arg not in f.keywords]
    return tuple(f_args)


def _action_text(name):
    """Return the text shown for an action name: capitalized, with spaces for underscores."""
    return name[0].upper() + name[1:].replace('_', ' ')


@require_qt
def _create_qaction(gui, in_button_bar=False, **kwargs):
    # Create the QAction instance.
    name = _action_text(kwargs.get('name', ''))
    action = QAction(name, gui)
    action.setObjectName(kwargs.get('name', ''))

    # Show an input dialog if there are args.
    callback = kwargs.get('callback')
    title = getattr(callback, '__name__', 'action')
    # Number of expected arguments.
    n_args = kwargs.get('n_args') or len(_expected_args(callback))

    @wraps(callback)
    def wrapped(is_checked, *args):
        if kwargs.get('checkable'):
            args = (is_checked,) + args
        if kwargs.get('prompt'):
            default, parser = kwargs.get('prompt_default'), kwargs.get('parser')
            args += _prompt_args(title, docstring, default=default, parser=parser) or ()
            if not args:  # pragma: no cover
                logger.debug('User cancelled input prompt, aborting.')
                return
        if len(args) < n_args:
            logger.warning(
                'Invalid function arguments: expecting %d but got %d', n_args, len(args)
            )
            return
        try:
            # Set a busy cursor if set_busy is True.
            with busy_cursor(kwargs.get('set_busy')):
                return callback(*args)
        except Exception:  # pragma: no cover
            logger.warning('Error when executing action %s.', name)
            logger.debug(''.join(traceback.format_exception(*sys.exc_info())))

    action.triggered.connect(wrapped)
    sequence = _get_qkeysequence(kwargs.get('shortcut'))
    if not isinstance(sequence, (tuple, list)):
        sequence = [sequence]
    action.setShortcuts(sequence)
    assert kwargs.get('docstring')
    docstring = re.sub(r'\s+', ' ', kwargs.get('docstring'))
    docstring += f' (alias: {kwargs.get("alias")})'
    action.setStatusTip(docstring)
    action.setWhatsThis(docstring)
    action.setCheckable(kwargs.get('checkable'))
    action.setChecked(kwargs.get('checked'))
    icon = kwargs.get('icon')
    if icon and not in_button_bar:
        action.setIcon(get_icon(icon))
    set_button(
        action,
        # The button bars of the views only have Font Awesome icons.
        icon=None if is_color_icon(icon) else icon,
        visible=kwargs.get('view_button', True),
        order=kwargs.get('button_order', 0),
    )
    # Private actions are never shown, and snippet mode toggles many of them at once.
    if not name.startswith('_'):
        _keep_tooltip_current(action, kwargs.get('tooltip'))
    return action


class Actions:
    """Group of actions bound to a GUI.

    This class attaches to a GUI and implements the following features:

    * Add and remove actions
    * Keyboard shortcuts for the actions
    * Display all shortcuts
    * Describe mouse gestures in the GUI's reference of shortcuts and commands

    Constructor
    -----------

    gui : GUI instance
    name : str
        Name of this group of actions.
    menu : str
        Name of the GUI menu that will contain the actions.
    submenu : str
        Name of the GUI submenu that will contain the actions.
    default_shortcuts : dict
        Map action names to keyboard shortcuts (regular strings).
    default_snippets : dict
        Map action names to snippets (regular strings).

    """

    def __init__(
        self,
        gui,
        name=None,
        menu=None,
        submenu=None,
        view=None,
        insert_menu_before=None,
        default_shortcuts=None,
        default_snippets=None,
    ):
        self._actions_dict = {}
        self._mouse_gestures = {}
        self._aliases = {}
        self._default_shortcuts = default_shortcuts or {}
        self._default_snippets = default_snippets or {}
        assert name
        self.name = name
        self.menu = menu
        self.submenu = submenu
        self.view = view
        self.view_submenu = None
        self.insert_menu_before = insert_menu_before
        self._view_submenus = {}
        self.gui = gui
        gui.actions.append(self)
        # Create the menu when creating the Actions instance.
        if menu:
            gui.get_menu(menu, insert_menu_before)

    def _get_menu(self, menu=None, submenu=None, view=None, view_submenu=None):
        """Return the QMenu depending on a combination of keyword arguments."""
        # Defaults.
        menu = menu or self.menu
        submenu = submenu or self.submenu
        view = view or self.view
        view_submenu = view_submenu or self.view_submenu

        # If the action is a view action, it should be added to the view's menu in the dock widget.
        if view:
            if view_submenu:
                return self.add_view_submenu(view_submenu, view=view)
            else:
                return view.dock._menu

        # Create the submenu if there is one.
        if submenu:
            # Create the submenu.
            self.gui.get_submenu(menu, submenu)
            # Make sure the action gets added to the submenu.
            menu = submenu
        if menu:
            return self.gui.get_menu(menu)

    def add_view_submenu(self, name, icon=None, tooltip=None, button_order=None, view=None):
        """Add a submenu to the menu of the view, or get it if it exists, and return it.

        Actions go into a submenu with `add(..., view_submenu=name)`, which creates it if needed.
        This method also sets how the button bar of the view shows the submenu.

        Parameters
        ----------

        name : str
            Name of the submenu.
        icon : str
            Hexadecimal code of the font-awesome icon of its button (see `add()`).
        tooltip : str
            A short description shown when hovering over its button.
        button_order : int
            The place of its button (see `add()`).
        view : QWidget
            The view, by default the one of this group of actions.

        """
        if name not in self._view_submenus:
            self._view_submenus[name] = (view or self.view).dock._menu.addMenu(name)
        submenu = self._view_submenus[name]
        set_button(submenu, icon=icon, tooltip=tooltip, order=button_order)
        return submenu

    def add(
        self,
        callback=None,
        name=None,
        shortcut=None,
        alias=None,
        prompt=False,
        n_args=None,
        docstring=None,
        menu=None,
        submenu=None,
        view=None,
        view_submenu=None,
        verbose=True,
        checkable=False,
        checked=False,
        set_busy=False,
        prompt_default=None,
        parser=None,
        show_shortcut=True,
        icon=None,
        toolbar=False,
        tooltip=None,
        view_button=True,
        button_order=0,
    ):
        """Add an action with a keyboard shortcut.

        Parameters
        ----------

        callback : function
            Take no argument if checkable is False, or a boolean (checked) if it is True
        name : str
            Action name, the callback's name by default.
        shortcut : str
            The keyboard shortcut for this action.
        alias : str
            Snippet, the name by default.
        prompt : boolean
            Whether this action should display a dialog with an input box where the user can
            write arguments to the callback function.
        n_args : int
            If prompt is True, specify the number of expected arguments.
        set_busy : boolean
            Whether to use a busy cursor while performing the action.
        prompt_default : str
            The default text in the input text box, if prompt is True.
        parser : function
            Take the text that the user writes after the name of a snippet or in the dialog, and
            return the tuple of arguments of the callback function. By default, the words of the
            text are the arguments: a word can be a number, a text, a range of ids (`3-6`), or a
            list (`a,b`). An action that takes a text as is, such as an expression, needs
            `phy.gui.actions.parse_text`.
        docstring : str
            The action docstring, to be displayed in the status bar when hovering over the action
            item in the menu. By default, the function's docstring.
        menu : str
            The name of the menu where the action should be added. It is automatically created
            if it doesn't exist.
        submenu : str
            The name of the submenu where the action should be added. It is automatically created
            if it doesn't exist.
        view : QWidget
            A view that belongs to the GUI, if the actions are to be added to the view's menu bar.
        view_submenu : str
            The name of a submenu in the view menu.
        checkable : boolean
            Whether the action is checkable (toggle on/off).
        checked : boolean
            Whether the checkable action is initially checked or not.
        show_shortcut : boolean
            Whether to show the shortcut in the Help action that displays all GUI shortcuts.
        icon : str
            Hexadecimal code of the font-awesome icon. The icon of a view action is the one of its
            button in the button bar of the view. It can be two codes joined by `+`, as in
            `f53f+f0da`: the second icon is drawn small in the corner of the first one. The
            other actions, shown in the menus and the toolbars of the GUI, can also have a color
            icon: a name in `phy.gui.icons.ICONS`, such as `merge`.
        toolbar : boolean
            Whether to add the action to the toolbar.
        tooltip : str
            A short description shown when hovering over the action in a toolbar or in the button
            bar of a view, followed by the action's keyboard shortcuts. The action name by default.
        view_button : boolean
            Whether a view action has a button in the button bar of the view.
        button_order : int
            The buttons of a view are in the order of its menu, but those with a lower number come
            first. In a narrow view, the last buttons are the ones that do not fit.

        """
        param_names = sorted(inspect.signature(Actions.add).parameters)
        l = locals()
        kwargs = {param_name: l[param_name] for param_name in param_names if param_name != 'self'}
        if callback is None:
            # Allow to use either add(func) or @add or @add(...).
            kwargs.pop('callback', None)
            return partial(self.add, **kwargs)
        assert callback

        # Get the name from the callback function if needed.
        name = name or callback.__name__
        alias = alias or self._default_snippets.get(name, _alias(name)).split(' ')[0]
        name = name.replace('&', '')
        shortcut = shortcut or self._default_shortcuts.get(name, None)

        # Skip existing action.
        if name in self._actions_dict:
            return

        # Set the status tip from the function's docstring.
        docstring = docstring or callback.__doc__ or name
        docstring = re.sub(r'[ \t\r\f\v]{2,}', ' ', docstring.strip())

        # Create and register the action.
        kwargs.update(name=name, alias=alias, shortcut=shortcut, docstring=docstring)
        # The button bar of a view draws the icons itself.
        in_button_bar = bool(view or self.view) and not toolbar
        action = _create_qaction(self.gui, in_button_bar=in_button_bar, **kwargs)
        action_obj = Bunch(qaction=action, **kwargs)
        if verbose and not name.startswith('_'):
            logger.log(5, 'Add action `%s` (%s).', name, _get_shortcut_string(action.shortcut()))
        self.gui.addAction(action)

        # Do not show private actions in the menu.
        if not name.startswith('_'):
            # Find the menu in which the action should be added.
            qmenu = self._get_menu(
                menu=menu, submenu=submenu, view=view, view_submenu=view_submenu
            )
            if qmenu:
                qmenu.addAction(action)

        # Add the action to the toolbar.
        if toolbar:
            self.gui._toolbar.show()
            self.gui._toolbar.addAction(action)

        self._actions_dict[name] = action_obj
        # Register the alias -> name mapping.
        self._aliases[alias] = name

        # Set the callback method.
        if callback:
            setattr(self, name.lower().replace(' ', '_').replace(':', ''), callback)

    def separator(self, **kwargs):
        """Add a separator.

        Parameters
        ----------

        menu : str
            The name of the menu where the separator should be added. It is automatically created
            if it doesn't exist.
        submenu : str
            The name of the submenu where the separator should be added. It is automatically
            created if it doesn't exist.
        view : QWidget
            A view that belongs to the GUI, if the separator is to be added to the view's menu bar.
        view_submenu : str
            The name of a submenu in the view menu.

        """
        self._get_menu(**kwargs).addSeparator()

    def add_mouse_gesture(self, name, gesture, docstring):
        """Describe a mouse gesture in the GUI's reference of shortcuts and commands
        (**Help > Show shortcuts and commands**).

        A view handles its mouse gestures in its mouse event handlers, so this only adds a row
        to the reference: it creates no action, menu item or keyboard shortcut.

        Parameters
        ----------

        name : str
            Name of the gesture, shown like an action name: `draw_split_box` is shown as
            "Draw split box".
        gesture : str
            The keys and mouse buttons of the gesture, for example `alt+left drag`.
        docstring : str
            What the gesture does.

        """
        self._mouse_gestures[name] = Bunch(name=name, gesture=gesture, docstring=docstring)

    def disable(self, name=None):
        """Disable all actions, or only one if a name is passed."""
        if name is None:
            for name in self._actions_dict:
                self.disable(name)
            return
        self._actions_dict[name].qaction.setEnabled(False)

    def enable(self, name=None):
        """Enable all actions, or only one if a name is passed.."""
        if name is None:
            for name in self._actions_dict:
                self.enable(name)
            return
        self._actions_dict[name].qaction.setEnabled(True)

    def get(self, name):
        """Get a QAction instance from its name."""
        return self._actions_dict[name].qaction if name in self._actions_dict else None

    def _parse_args(self, name, text):
        """Return the arguments written in a text for an action, given by its name or alias."""
        action = self._actions_dict[self._aliases.get(name, name)]
        return (action.parser or _parse_snippet)(text)

    def run(self, name, *args):
        """Run an action as specified by its name.

        An action that is disabled is not run. Running a checkable action toggles it, or checks or
        unchecks it with an argument.

        """
        assert isinstance(name, str)
        # Resolve the alias if it is an alias.
        name = self._aliases.get(name, name)
        # Get the action.
        action = self._actions_dict.get(name, None)
        if not action:
            raise ValueError(f"Action `{name}` doesn't exist.")
        if not name.startswith('_'):
            logger.debug('Execute action `%s`.', name)
        if not action.qaction.isEnabled():
            logger.warning('Action `%s` is unavailable.', name)
            return
        if action.checkable and len(args) <= 1:
            # The callback gets the new state from the QAction, which the menus and buttons show.
            if not args or bool(args[0]) != action.qaction.isChecked():
                action.qaction.trigger()
            return
        try:
            return action.callback(*args)
        except TypeError as e:
            logger.warning(f'Invalid action arguments: {str(e)}')
            return

    def remove(self, name):
        """Remove an action."""
        self.gui.removeAction(self._actions_dict[name].qaction)
        del self._actions_dict[name]
        delattr(self, name)

    def remove_all(self):
        """Remove all actions and mouse gestures."""
        names = sorted(self._actions_dict.keys())
        for name in names:
            self.remove(name)
        self._mouse_gestures.clear()

    @property
    def shortcuts(self):
        """A dictionary mapping action names to keyboard shortcuts."""
        out = {}
        for name in sorted(self._actions_dict):
            action = self._actions_dict[name]
            if not action.show_shortcut:
                continue
            # Discard actions without shortcut and without an alias.
            if not action.shortcut and not action.alias:
                continue
            # Only show alias for actions with no shortcut.
            alias_str = f' (:{action.alias})' if action.alias != name else ''
            shortcut = action.shortcut or '-'
            shortcut = shortcut if isinstance(action.shortcut, str) else ', '.join(shortcut)
            out[name] = f'{shortcut}{alias_str}'
        return out

    def show_shortcuts(self):
        """Display all shortcuts in the console."""
        show_shortcuts_snippets(self)

    def __contains__(self, name):
        """Whether the Actions group contains a specified action."""
        return name in self._actions_dict

    def __repr__(self):
        return f'<Actions {sorted(self._actions_dict)}>'


# -----------------------------------------------------------------------------
# Snippets
# -----------------------------------------------------------------------------


class Snippets:
    """Provide keyboard snippets to quickly execute actions from a GUI.

    This class attaches to a GUI and an `Actions` instance. To every command
    is associated a snippet with the same name, or with an alias as indicated
    in the action. The arguments of the action's callback functions can be
    provided in the snippet's command with a simple syntax. For example, the
    following command:

    ```
    :my_action string 3-6
    ```

    corresponds to:

    ```python
    my_action('string', (3, 4, 5, 6))
    ```

    The snippet mode is activated with the `:` keyboard shortcut. A snippet
    command is activated with `Enter`, and one can leave the snippet mode
    with `Escape`.

    When the snippet mode is enabled (with `:`), this object adds a hidden Qt action
    for every keystroke. These actions are removed when the snippet mode is disabled.

    Constructor
    -----------

    gui : GUI instance

    """

    # HACK: Unicode characters do not seem to work on Python 2
    cursor = '\u200a\u258c'

    # Allowed characters in snippet mode.
    # A Qt shortcut will be created for every character.
    _snippet_chars = r'abcdefghijklmnopqrstuvwxyz0123456789 ,.;?!_-+~=*/\(){}[]<>&|' + '\'"'

    def __init__(self, gui):
        self.gui = gui
        self._status_message = gui.status_message
        self._command = ''
        # The QActions that the snippet mode disabled, to enable when leaving it.
        self._silenced_actions = []

        self.actions = Actions(gui, name='Snippets', menu='&File')

        # Register snippet mode shortcut.
        @self.actions.add(shortcut=':')
        def enable_snippet_mode():
            """Enable the snippet mode (type action alias in the status
            bar)."""
            self.mode_on()

        self._create_snippet_actions()
        self.mode_off()

    @property
    def command(self):
        """Current snippet command, without the status-bar cursor or guidance."""
        return self._command

    @command.setter
    def command(self, value):
        self._command = value
        self.gui.unlock_status()
        self.gui.status_message = f'{value}{self.cursor}  Enter: run · Esc: cancel'
        self.gui.lock_status()

    def _backspace(self):
        """Erase the last character in the snippet command."""
        if self.command == ':':
            return
        logger.log(5, 'Snippet keystroke `Backspace`.')
        self.command = self.command[:-1]

    def _enter(self):
        """Disable the snippet mode and execute the command."""
        command = self.command
        logger.log(5, 'Snippet keystroke `Enter`.')
        # NOTE: we need to set back the actions (mode_off) before running
        # the command.
        self.mode_off()
        self.run(command)

    def _create_snippet_actions(self):
        """Add mock Qt actions for snippet keystrokes.

        Used to enable snippet mode.

        """
        # One action per allowed character.
        for i, char in enumerate(self._snippet_chars):

            def _make_func(char):
                def callback():
                    logger.log(5, 'Snippet keystroke `%s`.', char)
                    self.command += char

                return callback

            # Lowercase letters.
            self.actions.add(name=f'_snippet_{i}', shortcut=char, callback=_make_func(char))

            # Uppercase letters.
            if char in self._snippet_chars[:26]:
                self.actions.add(
                    name=f'_snippet_{i}_upper',
                    shortcut=f'shift+{char}',
                    callback=_make_func(char.upper()),
                )

        self.actions.add(name='_snippet_backspace', shortcut='backspace', callback=self._backspace)
        self.actions.add(
            name='_snippet_activate', shortcut=('enter', 'return'), callback=self._enter
        )
        self.actions.add(name='_snippet_disable', shortcut='escape', callback=self.mode_off)

    def run(self, snippet):
        """Execute a snippet command.

        May be overridden.

        """
        assert snippet[0] == ':'
        snippet = snippet[1:]
        name, has_args, text = snippet.partition(' ')

        logger.debug('Processing snippet `%s`.', snippet)
        try:
            # Try to run the snippet on all attached Actions instances.
            for actions in self.gui.actions:
                if actions._aliases.get(name, name) in actions:
                    args = actions._parse_args(name, text) if has_args else ()
                    actions.run(name, *args)
                    return
            logger.warning("Couldn't find action `%s`.", name)
        except Exception as e:
            logger.warning('Error when executing snippet: "%s".', str(e))
            logger.debug(''.join(traceback.format_exception(*sys.exc_info())))

    def is_mode_on(self):
        """Whether the snippet mode is enabled."""
        return self.command.startswith(':')

    def mode_on(self):
        """Enable the snippet mode."""
        # The activation shortcut remains enabled while collecting a command.
        # Ignore repeated ':' presses: saving the in-progress prompt as the
        # restoration message would leave the status bar looking active after
        # Escape, while the Escape action has already been disabled.
        if self.is_mode_on():
            return
        logger.debug('Snippet mode enabled, press `escape` to leave this mode.')
        # Save the current status message.
        self._status_message = self.gui.status_message
        self.gui.lock_status()

        # Silent all actions except the Snippets actions.
        for actions in self.gui.actions:
            if actions != self.actions:
                for action in actions._actions_dict.values():
                    # Those that are already disabled stay so when leaving the snippet mode.
                    if action.qaction.isEnabled():
                        action.qaction.setEnabled(False)
                        self._silenced_actions.append(action.qaction)
        self.actions.enable()

        self.command = ':'

    def mode_off(self):
        """Disable the snippet mode."""
        self._command = ''
        self.gui.unlock_status()
        # Reset the GUI status message that was set before the mode was
        # activated.
        self.gui.status_message = self._status_message

        # Re-enable the actions that the snippet mode disabled.
        self.actions.disable()
        for action in self._silenced_actions:
            action.setEnabled(True)
        self._silenced_actions = []
        # The `:` shortcut should always be enabled.
        self.actions.enable('enable_snippet_mode')
