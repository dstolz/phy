"""View layouts: named arrangements of the docks of a GUI, to switch between."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
import re
from collections import Counter
from collections.abc import Mapping
from functools import partial

from phylib.utils import Bunch, emit

from .actions import parse_text
from .qt import (
    QActionGroup,
    QDockWidget,
    QMenu,
    Qt,
    input_dialog,
    prompt,
    show_box,
)
from .state import _load_state

logger = logging.getLogger(__name__)

# Number of view layouts of a GUI.
N_LAYOUTS = 4
# Longest layout name shown on a toolbar button.
_MAX_BUTTON_NAME = 20


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def _view_class_name(name):
    """Return the class name of a view from its unique name, `ISIView` for `ISIView (1)`."""
    return re.sub(r' \(\d+\)$', '', name)


def _iter_leaves(arrangement):
    """Iterate over the view names of an arrangement."""
    if isinstance(arrangement, str):
        yield arrangement
        return
    for _, child in arrangement[1:]:
        yield from _iter_leaves(child)


def _prune(arrangement, available):
    """Return an arrangement without the views that are not available, or None if it is empty."""
    if isinstance(arrangement, str):
        return arrangement if arrangement in available else None
    direction, *children = arrangement
    children = [(weight, _prune(child, available)) for weight, child in children]
    children = [(weight, child) for weight, child in children if child is not None]
    if len(children) <= 1:
        return children[0][1] if children else None
    return (direction, *children)


def _direct_leaf(arrangement, direction):
    """Return a view of an arrangement that is not within a nested split in a direction."""
    if isinstance(arrangement, str):
        return arrangement
    if arrangement[0] == direction:
        return None
    leaves = (_direct_leaf(child, direction) for _, child in arrangement[1:])
    return next(filter(None, leaves), None)


# -----------------------------------------------------------------------------
# View layouts
# -----------------------------------------------------------------------------


class ViewLayouts:
    """The view layouts of a GUI. One of them is active.

    A layout is an arrangement of docks: which views are shown, where, and with which size. The
    layouts share the views, so a view keeps its settings and its contents from one layout to
    another. Switching hides the views that the other layout does not show, and creates those
    that do not exist yet.

    The active layout follows what the user does with the docks: its arrangement is recorded when
    leaving it and when closing the GUI, in `gui.state['layouts']`. The GUI always starts with the
    first layout.

    A layout can also remember settings of other components, see `add_setting()`.

    Events raised:

    - `layout_will_change(gui)`: before the arrangement of the active layout is recorded.
    - `layout_changed(gui, created)`: after a switch, with the list of the views it created.

    Constructor
    -----------

    gui : GUI instance
    defaults : list-like
        At most four tuples `(name, arrangement)`, the default layouts. An arrangement is a view
        name, or a tuple `(direction, (weight, arrangement), ...)` that splits the space from left
        to right (`'h'`) or from top to bottom (`'v'`). Views that are not available are left out.
        An arrangement of None is the one of the default GUI state.

    """

    def __init__(self, gui, defaults):
        self.gui = gui
        self.defaults = tuple(defaults)[:N_LAYOUTS]
        assert self.defaults
        # Classes of the views that could not be created, for example because the dataset has no
        # raw data. The layouts still list these views, for the datasets that have them.
        self._unavailable = set()
        self._buttons_menu = None
        # The settings that every layout remembers: (getter, setter, default) by name.
        self._settings = {}

        # The saved layouts, by index as a string: JSON has no other keys.
        saved = gui.state.get('layouts', None)
        self._state = gui.state['layouts'] = saved if isinstance(saved, Mapping) else Bunch()
        self._active = 1
        # The layout that the previous session was closed in: the saved view count and geometry
        # of the GUI are those of this layout.
        active = self._state.get('active', 1)
        self._last_active = active if active in self.indices else 1

    # Properties
    # -------------------------------------------------------------------------

    @property
    def indices(self):
        """The layout indices, starting from 1."""
        return range(1, len(self.defaults) + 1)

    @property
    def active(self):
        """Index of the active layout."""
        return self._active

    def name(self, index):
        """Return the name of a layout."""
        return self._entry(index).get('name', None) or self.defaults[index - 1][0]

    def _entry(self, index):
        """Return what is saved about a layout."""
        entry = self._state.get(str(index), None)
        return entry if isinstance(entry, Mapping) else Bunch()

    def _update_entry(self, index, **kwargs):
        self._state[str(index)] = Bunch(self._entry(index), **kwargs)

    # Views
    # -------------------------------------------------------------------------

    @staticmethod
    def _is_persistent(view):
        """Whether a view, like the Merge View, is shown and hidden by the code that owns it."""
        return view.dock.persistent

    @staticmethod
    def _is_closable(view):
        return bool(view.dock.features() & QDockWidget.DockWidgetClosable)

    def _live_views(self):
        """Return the views by name."""
        return {view.name: view for view in self.gui.views}

    def _create_missing(self, names):
        """Create the views that do not exist yet, and return them."""
        live = self._live_views()
        created = []
        for name in names:
            view_name = _view_class_name(name)
            if name in live or view_name in self._unavailable:
                continue
            view = self.gui.create_and_add_view(view_name, name=name)
            if view is not None:
                created.append(view)
        return created

    def set_unavailable(self, view_name):
        """Record that a view cannot be created in this GUI."""
        self._unavailable.add(view_name)

    def shown_views(self):
        """Return the names of the views of the active layout."""
        names = []
        for view in self.gui.views:
            try:
                if not self._is_persistent(view) and not view.dock.isHidden():
                    names.append(view.name)
            except RuntimeError:  # pragma: no cover
                # The dock was already destroyed while closing the GUI.
                continue
        names.extend(
            name
            for name in self._entry(self.active).get('views', ())
            if _view_class_name(name) in self._unavailable and name not in names
        )
        return names

    def startup_views(self):
        """Return the names of the views to create when the GUI starts, by class name."""
        out = {}
        for name in self._entry(self.active).get('views', ()):
            out.setdefault(_view_class_name(name), []).append(name)
        return out

    def startup_state(self):
        """Return the view count and the geometry state that the GUI starts with.

        The window gets its last geometry, with the docks of the first layout.

        """
        state = self.gui.state
        view_count, gs = state.get('view_count', None), state.get('geometry_state', None)
        if self._last_active == 1:
            return view_count, gs
        entry = self._entry(1)
        if not self._is_recorded(entry):
            # The first layout was reset from another one.
            entry = self._default_entry() or {}
        view_count = dict(Counter(map(_view_class_name, entry.get('views', ()))))
        docks = {'state': entry.get('state', None), 'toolbars': entry.get('toolbars', ())}
        return view_count, {**(gs or {}), **docks}

    # Settings
    # -------------------------------------------------------------------------

    def add_setting(self, name, getter, setter, default=None):
        """Let every layout remember its own value of a setting.

        The value is recorded and restored with the arrangement of the layout. The value of the
        active layout is applied immediately.

        Parameters
        ----------

        name : str
            Name of the setting in the saved layouts.
        getter : function
            Return the current value, which must be serializable in JSON.
        setter : function
            Apply a value. It comes from the saved GUI state, so it can be invalid.
        default : object
            Value of the layouts that have none yet, or that are reset.

        """
        self._settings[name] = (getter, setter, default)
        self._apply_settings(name)

    def _saved_settings(self, index):
        """Return the values of the settings that are saved with a layout."""
        settings = self._entry(index).get('settings', None)
        return settings if isinstance(settings, Mapping) else {}

    def _apply_settings(self, *names):
        """Apply the values of the active layout, for all settings by default."""
        saved = self._saved_settings(self.active)
        for name in names or self._settings:
            _, setter, default = self._settings[name]
            setter(saved.get(name, default))

    # Arrangements
    # -------------------------------------------------------------------------

    @staticmethod
    def _is_recorded(entry):
        """Whether what is saved about a layout includes its arrangement."""
        return bool(entry.get('state', None)) and 'views' in entry

    def _default_entry(self):
        """Return the arrangement of the GUI state that comes with the GUI, if there is one."""
        path = self.gui.state._default_state_path
        default = _load_state(path) if path and path.exists() else {}
        gs, view_count = default.get('geometry_state', None), default.get('view_count', None)
        if not (gs and gs.get('state', None) and view_count):
            return None
        names = [
            f'{view_name} ({i})' if i else view_name
            for view_name, n in view_count.items()
            for i in range(n)
        ]
        return {**gs, 'views': names, 'docks': names}

    def _capture(self):
        """Return the current arrangement, with the settings."""
        # While the window waits for its restored size, its docks do not have their sizes yet.
        gs = self.gui._pending_dock_state or self.gui.save_geometry_state()
        return {
            'state': gs['state'],
            'toolbars': list(gs.get('toolbars', ())),
            'views': self.shown_views(),
            'docks': [view.name for view in self.gui.views],
            # Keep the settings of the components that this session does not have.
            'settings': {
                **self._saved_settings(self.active),
                **{name: getter() for name, (getter, _, _) in self._settings.items()},
            },
        }

    def save_active(self):
        """Record the current arrangement in the active layout."""
        self._state['active'] = self.active
        self._update_entry(self.active, **self._capture())

    def _place_persistent(self, view):
        """Put a hidden persistent dock back at its default place."""
        dock = view.dock
        if dock.isFloating():
            return
        self.gui.removeDockWidget(dock)
        if dock.below is not None:
            self.gui.splitDockWidget(dock.below.dock, dock, Qt.Vertical)
        else:
            self.gui.addDockWidget(Qt.LeftDockWidgetArea, dock, Qt.Horizontal)
        dock.hide()

    def _restore(self, entry):
        """Restore a recorded arrangement. Return the views created."""
        names = entry['views']
        created = self._create_missing(names)
        self.gui._settle_dock_state()
        self.gui._restore_dock_state(entry)
        # A recorded state knows neither the views created since then nor the user's choice for
        # them: the list of views decides what is shown.
        for view in self.gui.views:
            if self._is_persistent(view):
                view.dock.hide()
                if view.name not in entry.get('docks', ()):
                    self._place_persistent(view)
                continue
            shown = view.name in names or not self._is_closable(view)
            if view.dock.isHidden() == shown:
                view.dock.setVisible(shown)
        return created

    def _arrange(self, arrangement):
        """Build an arrangement in the current window. Return the views created."""
        gui = self.gui
        created = self._create_missing(_iter_leaves(arrangement))
        gui._settle_dock_state()
        live = self._live_views()
        arrangement = _prune(arrangement, live)
        placed = set(_iter_leaves(arrangement)) if arrangement else set()

        # Start from an empty window.
        for view in live.values():
            if not self._is_persistent(view):
                gui.removeDockWidget(view.dock)
        if arrangement:
            first = live[next(_iter_leaves(arrangement))].dock
            first.setFloating(False)
            gui.addDockWidget(Qt.LeftDockWidgetArea, first, Qt.Horizontal)
            first.show()
            self._split(arrangement, live)
        for name, view in live.items():
            if self._is_persistent(view):
                view.dock.hide()
                self._place_persistent(view)
            elif name not in placed:
                # The hidden docks need a place too, where they open when the user shows them.
                gui.addDockWidget(Qt.RightDockWidgetArea, view.dock, Qt.Horizontal)
                view.dock.setVisible(not self._is_closable(view))
        if arrangement:
            self._resize(arrangement, live, gui.width(), gui.height())
        return created

    def _split(self, arrangement, live):
        """Split the space of the first view of an arrangement between all its views."""
        if isinstance(arrangement, str):
            return
        direction, *children = arrangement
        orientation = Qt.Horizontal if direction == 'h' else Qt.Vertical
        previous = None
        for _, child in children:
            dock = live[next(_iter_leaves(child))].dock
            if previous is not None:
                dock.setFloating(False)
                self.gui.splitDockWidget(previous, dock, orientation)
                dock.show()
            previous = dock
        for _, child in children:
            self._split(child, live)

    def _resize(self, arrangement, live, width, height):
        """Give the docks of an arrangement their share of the space."""
        if isinstance(arrangement, str):
            return
        direction, *children = arrangement
        total = sum(weight for weight, _ in children)
        extent = width if direction == 'h' else height
        docks, sizes = [], []
        for weight, child in children:
            size = max(1, int(extent * weight / total))
            leaf = _direct_leaf(child, direction)
            if leaf is not None:
                docks.append(live[leaf].dock)
                sizes.append(size)
        self.gui.resizeDocks(docks, sizes, Qt.Horizontal if direction == 'h' else Qt.Vertical)
        for weight, child in children:
            size = max(1, int(extent * weight / total))
            if direction == 'h':
                self._resize(child, live, size, height)
            else:
                self._resize(child, live, width, size)

    def _show_default(self, index):
        """Show the default arrangement of a layout. Return the views created."""
        arrangement = self.defaults[index - 1][1]
        if arrangement is not None:
            return self._arrange(arrangement)

        entry = self._default_entry()
        if entry is not None:
            return self._restore(entry)

        # Otherwise, the tables on the left and the default views in two columns.
        tables = [name for name, view in self._live_views().items() if not self._is_closable(view)]
        views = list(self.gui.default_views)
        half = (len(views) + 1) // 2
        columns = [(1, tables), (2, views[:half]), (2, views[half:])]
        return self._arrange(
            ('h', *((w, ('v', *((1, n) for n in names))) for w, names in columns if names))
        )

    def _show(self, index):
        """Make a layout active and show it."""
        self._active = self._state['active'] = index
        entry = self._entry(index)
        created = []
        self.gui.setUpdatesEnabled(False)
        try:
            if self._is_recorded(entry):
                created = self._restore(entry)
            else:
                created = self._show_default(index)
            self._apply_settings()
        finally:
            self.gui.setUpdatesEnabled(True)
            self._update_actions()
            emit('layout_changed', self.gui, created)
        self.gui.status_message = f'Layout {index}: {self.name(index)}'

    # Public methods
    # -------------------------------------------------------------------------

    def switch(self, index):
        """Record the current arrangement in the active layout, and show another layout."""
        if index not in self.indices:
            raise ValueError(f'There is no layout {index}.')
        if index == self.active:
            # A click on the button of the active layout must leave it checked.
            self._update_actions()
            return
        logger.debug('Switch to layout %d.', index)
        emit('layout_will_change', self.gui)
        self.save_active()
        self._show(index)

    def rename(self, name, index=None):
        """Rename a layout, the active one by default. An empty name restores the default one."""
        index = index or self.active
        self._update_entry(index, name=' '.join(name.split()))
        self._update_actions()

    def reset(self, index=None):
        """Restore the default name and arrangement of a layout, the active one by default."""
        index = index or self.active
        if index == self.active:
            emit('layout_will_change', self.gui)
        self._state.pop(str(index), None)
        self._update_actions()
        if index == self.active:
            self._show(index)

    def copy_to(self, index):
        """Replace the arrangement of another layout by the current one. It keeps its name."""
        if index not in self.indices:
            raise ValueError(f'There is no layout {index}.')
        if index == self.active:
            return
        # The Merge View must not become a part of the other layout.
        emit('layout_will_change', self.gui)
        try:
            self._update_entry(index, **self._capture())
        finally:
            emit('layout_changed', self.gui, [])
        self.gui.status_message = f'Layout {index} ({self.name(index)}) has this arrangement now'

    # Actions
    # -------------------------------------------------------------------------

    def create_actions(self):
        """Add the toolbar buttons and the menu items."""
        gui, actions = self.gui, self.gui.view_actions
        toolbar = gui._toolbar

        self._action_group = QActionGroup(gui)
        self._action_group.setExclusive(True)
        for index in self.indices:

            def show_layout(checked=True, index=index):
                self.switch(index)

            actions.add(
                show_layout,
                name=f'layout_{index}',
                submenu='Layouts',
                checkable=True,
                checked=index == self.active,
                toolbar=True,
                docstring=f'Show view layout {index}. Right-click its button for its options.',
            )
            action = actions.get(f'layout_{index}')
            self._action_group.addAction(action)
            button = toolbar.widgetForAction(action)
            button.setContextMenuPolicy(Qt.CustomContextMenu)
            button.customContextMenuRequested.connect(
                partial(self._show_button_menu, button, index)
            )
        toolbar.addSeparator()
        actions.separator(submenu='Layouts')

        @actions.add(submenu='Layouts', show_shortcut=False, parser=parse_text)
        def rename_layout(*words):
            """Rename the current view layout."""
            if words:
                self.rename(' '.join(map(str, words)))
            else:
                self.prompt_rename(self.active)

        @actions.add(submenu='Layouts', show_shortcut=False)
        def reset_layout():
            """Restore the default arrangement and name of the current view layout."""
            self.prompt_reset(self.active)

        gui.get_submenu('Layouts', 'Copy current layout to')
        for index in self.indices:
            actions.add(
                partial(self.prompt_copy_to, index),
                name=f'copy_layout_to_{index}',
                menu='Layouts',
                submenu='Copy current layout to',
                show_shortcut=False,
                docstring=f'Replace view layout {index} by the current arrangement.',
            )
        self._update_actions()

    def _update_actions(self):
        """Show the names of the layouts, and which one is active, in the menu and toolbar."""
        actions = self.gui.view_actions
        for index in self.indices:
            action = actions.get(f'layout_{index}')
            if action is None:
                # The default actions are not created yet.
                return
            name = self.name(index)
            short = name if len(name) <= _MAX_BUTTON_NAME else f'{name[:_MAX_BUTTON_NAME]}…'
            # Qt reads a single & as the marker of a mnemonic.
            text = f'Layout {index}: {name}'.replace('&', '&&')
            action.setText(text)
            # The buttons have no icon: without text, they keep the number of the layout.
            label = f'{index} {short}' if self.gui.toolbar_text else str(index)
            action.setIconText(label.replace('&', '&&'))
            action.setChecked(index == self.active)
            copy = actions.get(f'copy_layout_to_{index}')
            if copy is not None:
                copy.setText(text)
                copy.setVisible(index != self.active)

    def _create_button_menu(self, index):
        """Create the menu of a layout button."""
        menu = QMenu(self.gui)
        menu.setAttribute(Qt.WA_DeleteOnClose)
        menu.addAction('Rename…', partial(self.prompt_rename, index))
        if index != self.active:
            menu.addAction('Replace with current layout…', partial(self.prompt_copy_to, index))
        menu.addAction('Reset to default…', partial(self.prompt_reset, index))
        return menu

    def _show_button_menu(self, button, index, pos):  # pragma: no cover
        self._create_button_menu(index).popup(button.mapToGlobal(pos))

    def _confirm(self, message):
        """Ask before an arrangement is lost."""
        return show_box(prompt(message, buttons=['yes', 'no'], title='Layout')) == 'yes'

    def prompt_rename(self, index):
        """Ask for the new name of a layout."""
        name, ok = input_dialog(
            'Rename layout', f'Name of layout {index} (empty for the default):', self.name(index)
        )
        if ok:
            self.rename(name, index)

    def prompt_reset(self, index):
        """Reset a layout after a confirmation."""
        if self._confirm(f'Reset layout {index} ({self.name(index)}) to its default?'):
            self.reset(index)

    def prompt_copy_to(self, index):
        """Replace a layout by the current one after a confirmation."""
        if index == self.active:
            return
        if self._confirm(
            f'Replace the arrangement of layout {index} ({self.name(index)}) by the current one?'
        ):
            self.copy_to(index)
