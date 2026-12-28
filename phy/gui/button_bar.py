"""Bar of small icon buttons that gives access to the functions of a view."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

from .qt import (
    QColor,
    QEvent,
    QFont,
    QFontMetrics,
    QMenu,
    QPainter,
    QPainterPath,
    QPen,
    QPointF,
    QSize,
    QSizePolicy,
    Qt,
    QTimer,
    QToolButton,
    QWidget,
    _load_font,
    _wrap_tooltip,
    pyqtSignal,
)

logger = logging.getLogger(__name__)


# When the button bars of the views are shown.
BUTTON_BAR_MODES = ('always', 'hover', 'hidden')
DEFAULT_BUTTON_BAR_MODE = 'hover'

# Icons of the functions that have none: an action and a submenu added by a plugin.
_DEFAULT_ICON = 'f12e'
_DEFAULT_MENU_ICON = 'f0ca'
_MORE_ICON = 'f141'

# Sizes in pixels. The size of an icon is the size of its font.
_BUTTON_SIZE = (22, 20)
_BAR_HEIGHT = 22
_MARGIN = 2
_SEPARATOR_WIDTH = 7
_ICON_SIZE = 12
_BADGE_SIZE = 9

# Same colors as the title bar.
_BACKGROUND = QColor('#232426')
_HOVERED = QColor('#3a3d42')
_PRESSED = QColor('#53575e')
_CHECKED = QColor('#6c717a')
_SEPARATOR = QColor('#53575e')
_COLOR = QColor('white')
_DISABLED_COLOR = QColor('#6c717a')


# -----------------------------------------------------------------------------
# Icons
# -----------------------------------------------------------------------------

_GLYPHS = {}
_GLYPH_FONT_SIZE = 100


def _glyph(code):
    """Return the outline of a Font Awesome icon centered on the origin, or None if the font does
    not have it. Outlines stay sharp at every size and on every screen."""
    if code not in _GLYPHS:
        font = QFont(_load_font('fa-solid-900.ttf'))
        font.setPixelSize(_GLYPH_FONT_SIZE)
        font.setHintingPreference(QFont.PreferNoHinting)
        char = chr(int(code, 16))
        if not QFontMetrics(font).inFont(char):
            return None
        path = QPainterPath()
        path.addText(0, 0, font, char)
        path.translate(-path.boundingRect().center())
        _GLYPHS[code] = path
    return _GLYPHS[code]


def _draw_glyph(painter, code, center, size, color, outline=None):
    """Draw an icon around a point, optionally in an outline that detaches it from what is below.
    Return whether the font has the icon."""
    path = _glyph(code)
    if path is None:
        return False
    painter.save()
    painter.translate(center)
    scale = size / _GLYPH_FONT_SIZE
    painter.scale(scale, scale)
    if outline is not None:
        painter.setPen(QPen(outline, 3 / scale, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(outline)
        painter.drawPath(path)
    painter.fillPath(path, color)
    painter.restore()
    return True


def set_button(action, icon=None, tooltip=None, visible=None, order=None):
    """Set how the button bar of a view shows an action or a submenu of the view's menu. What is
    not given does not change.

    Parameters
    ----------

    action : QAction or QMenu
    icon : str
        Hexadecimal code of a Font Awesome icon, or two codes joined by `+`: the second icon is
        drawn small in the corner of the first one, as in `f53f+f0da`.
    tooltip : str
        Short description of what the button does. By default, the action's own tooltip. An
        action created with `Actions.add()` keeps the tooltip given there.
    visible : boolean
        Whether the action has a button. True by default.
    order : int
        The buttons are in the order of the menu, but those with a lower number come first. In a
        narrow view, the last buttons are the ones that do not fit. 0 by default.

    """
    if isinstance(action, QMenu):
        action = action.menuAction()
    if icon:
        action.setProperty('button_icon', icon)
    if tooltip:
        action.setToolTip(tooltip)
    if visible is not None:
        action.setProperty('button_hidden', not visible)
    if order is not None:
        action.setProperty('button_order', order)


def _button_order(action):
    return action.property('button_order') or 0


# -----------------------------------------------------------------------------
# Buttons
# -----------------------------------------------------------------------------


class _BarButton(QToolButton):
    """A flat button showing an icon only."""

    def __init__(self, icon, parent=None):
        super().__init__(parent)
        self.icon_code = icon
        self.setFixedSize(*_BUTTON_SIZE)
        # The keys pressed after a click still go to the shortcuts of the GUI.
        self.setFocusPolicy(Qt.NoFocus)

    def _background(self):
        if self.isDown():
            return _PRESSED
        if self.isChecked():
            return _CHECKED
        return _HOVERED if self.underMouse() and self.isEnabled() else _BACKGROUND

    def paintEvent(self, e):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            background = self._background()
            painter.fillRect(self.rect(), _BACKGROUND)
            painter.setPen(Qt.NoPen)
            painter.setBrush(background)
            painter.drawRoundedRect(self.rect().adjusted(1, 0, -1, 0), 3, 3)
            color = _COLOR if self.isEnabled() else _DISABLED_COLOR
            w, h = self.width(), self.height()
            icon, _, badge = self.icon_code.partition('+')
            # Submenus have a small arrow in the corner.
            badge = badge or ('f0d7' if self.menu() is not None and icon != _MORE_ICON else '')
            offset = 2 if badge else 0
            center = QPointF(0.5 * w - offset, 0.5 * h - 0.5 * offset)
            if not _draw_glyph(painter, icon, center, _ICON_SIZE, color):
                painter.setPen(color)
                painter.drawText(self.rect(), Qt.AlignCenter, self.text()[:2])
            elif badge:
                corner = QPointF(w - 5.5, h - 5.5)
                _draw_glyph(painter, badge, corner, _BADGE_SIZE, color, outline=background)
        finally:
            painter.end()


class _ActionButton(_BarButton):
    """The button of an action or of a submenu, which follows the state of the action."""

    def __init__(self, action, parent=None):
        icon = _DEFAULT_ICON if action.menu() is None else _DEFAULT_MENU_ICON
        super().__init__(icon, parent)
        self.action = action
        if action.menu() is not None:
            self.setMenu(action.menu())
            self.setPopupMode(QToolButton.InstantPopup)
        else:
            self.clicked.connect(self._trigger)
        action.changed.connect(self._update)
        self._update()

    def _trigger(self):
        self.action.trigger()
        # The action decides whether it is checked, not the click.
        self._update()

    def _update(self):
        action = self.action
        self.icon_code = action.property('button_icon') or self.icon_code
        self.setText(action.text())
        self.setToolTip(_wrap_tooltip(action.toolTip()))
        self.setEnabled(action.isEnabled())
        self.setCheckable(action.isCheckable())
        self.setChecked(action.isChecked())
        self.update()


# -----------------------------------------------------------------------------
# Button bar
# -----------------------------------------------------------------------------


class ButtonBar(QWidget):
    """A row of small buttons, one for every action and submenu in the menu of a view.

    The bar follows the menu: the actions that views and plugins add later get their button too.
    The buttons that do not fit in the width of the bar are listed in the menu of a last button,
    so that the bar never prevents a view from being made narrower.

    Constructor
    -----------

    menu : QMenu
        The menu of the view.
    exclude : function
        Takes the name of an action, and returns whether to leave it out of the bar.
    parent : QWidget

    """

    # Emitted after a change of the menu.
    changed = pyqtSignal()

    # Used when Python has cleared the attributes of the bar and Qt has not destroyed it yet.
    _timer = None

    def __init__(self, menu, exclude=None, parent=None):
        super().__init__(parent)
        self._menu = menu
        self._exclude = exclude
        self._buttons = {}  # The buttons by action.
        self._groups = []  # The groups of buttons between two separators.
        self._separators = []  # The positions of the visible separators.
        self._overflow = None  # The actions listed in the menu of the last button.
        self._is_stale = True

        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setFixedHeight(_BAR_HEIGHT)

        self._more_menu = QMenu(menu.parentWidget())
        self._more_button = _BarButton(_MORE_ICON, self)
        self._more_button.setMenu(self._more_menu)
        self._more_button.setPopupMode(QToolButton.InstantPopup)
        self._more_button.setToolTip('Show the other buttons')
        self._more_button.hide()

        # The menu changes many times in a row while a view is created.
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self._on_menu_changed)
        menu.installEventFilter(self)

    # Content
    # -------------------------------------------------------------------------

    def eventFilter(self, obj, event):
        """Follow the changes of the menu."""
        changes = (QEvent.ActionAdded, QEvent.ActionRemoved)
        if self._timer is not None and event.type() in changes:
            self._is_stale = True
            self._timer.start()
        return False

    def _on_menu_changed(self):
        if self.isVisible():
            self.refresh()
        self.changed.emit()

    def _has_button(self, action):
        if action.property('button_hidden') or not action.isVisible():
            return False
        if action.menu() is not None:
            return bool(action.menu().actions())
        return not (self._exclude and self._exclude(action.objectName()))

    def _action_groups(self):
        """Return the actions that have a button, in groups."""
        groups = [[]]
        for action in self._menu.actions():
            if action.isSeparator():
                groups.append([])
            elif self._has_button(action):
                groups[-1].append(action)
        # Actions of the same order stay in the order and in the groups of the menu.
        orders = sorted({_button_order(action) for group in groups for action in group})
        groups = [
            [action for action in group if _button_order(action) == order]
            for order in orders
            for group in groups
        ]
        return [group for group in groups if group]

    @property
    def is_empty(self):
        """Whether the view has no function to show in the bar."""
        return not self._action_groups()

    @property
    def buttons(self):
        """The buttons of the actions and submenus, in order, including those that do not fit."""
        self.refresh()
        return [button for group in self._groups for button in group]

    def get_button(self, name):
        """Return the button of an action from the name of the action, or the button of a submenu
        from its title. Return None if there is none."""
        for button in self.buttons:
            if name in (button.action.objectName(), button.action.text()):
                return button

    def refresh(self):
        """Create the buttons of the actions added to the menu, and remove those of the actions
        removed from it."""
        if not self._is_stale:
            return
        self._is_stale = False
        groups = self._action_groups()
        buttons = {
            action: self._buttons.pop(action, None) or _ActionButton(action, self)
            for group in groups
            for action in group
        }
        for button in self._buttons.values():
            button.hide()
            button.deleteLater()
        self._buttons = buttons
        self._groups = [[buttons[action] for action in group] for group in groups]
        self._place_buttons()
        self.updateGeometry()

    # Layout
    # -------------------------------------------------------------------------

    @property
    def is_menu_open(self):
        """Whether the menu of one of the buttons is open."""
        buttons = [*self._buttons.values(), self._more_button]
        return any(b.menu() is not None and b.menu().isVisible() for b in buttons)

    def content_width(self):
        """Return the width that shows every button."""
        self.refresh()
        return self._content_width()

    def _content_width(self):
        n_buttons = sum(map(len, self._groups))
        n_separators = max(0, len(self._groups) - 1)
        return 2 * _MARGIN + n_buttons * _BUTTON_SIZE[0] + n_separators * _SEPARATOR_WIDTH

    def sizeHint(self):
        """The size that shows every button."""
        return QSize(self.content_width(), _BAR_HEIGHT)

    def minimumSizeHint(self):
        """The bar can be as narrow as needed."""
        return QSize(0, _BAR_HEIGHT)

    def _place_buttons(self):
        """Show the buttons that fit, and list the others in the menu of the last button."""
        width, height = _BUTTON_SIZE
        y = (_BAR_HEIGHT - height) // 2
        right = self.width() - _MARGIN
        has_overflow = self._content_width() > self.width()
        if has_overflow:
            right -= width

        self._separators = []
        overflow = []
        x = _MARGIN
        for group in self._groups:
            if x > _MARGIN:
                separator = x + _SEPARATOR_WIDTH // 2
                x += _SEPARATOR_WIDTH
                if x + width <= right and not overflow:
                    self._separators.append(separator)
            hidden = []
            for button in group:
                # Once a button does not fit, neither do the next ones.
                fits = not overflow and not hidden and x + width <= right
                button.setVisible(fits)
                if fits:
                    button.move(x, y)
                    x += width
                else:
                    hidden.append(button.action)
            if hidden:
                overflow.append(hidden)

        self._more_button.setVisible(has_overflow)
        self._more_button.move(max(0, min(x, right)), y)
        if overflow != self._overflow:
            self._overflow = overflow
            self._more_menu.clear()
            for i, actions in enumerate(overflow):
                if i > 0:
                    self._more_menu.addSeparator()
                self._more_menu.addActions(actions)
        self.update()

    def showEvent(self, e):
        """Update the buttons before they are shown."""
        self.refresh()
        super().showEvent(e)

    def resizeEvent(self, e):
        """Show as many buttons as the new width allows."""
        super().resizeEvent(e)
        # The buttons must not be created here: `QWidget.grab()` disables the updates of a widget
        # while it sends the resize event, and buttons created then would never be painted.
        if not self._is_stale:
            self._place_buttons()

    def paintEvent(self, e):
        """Draw the background and the separators."""
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), _BACKGROUND)
            painter.setPen(_SEPARATOR)
            for x in self._separators:
                painter.drawLine(x, 4, x, self.height() - 5)
        finally:
            painter.end()
