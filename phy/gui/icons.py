"""Color icons of the toolbars, and of the menus and dialogs that have the same functions.

The button bars of the views do not use them: they draw Font Awesome icons (see `button_bar`).

An icon is a drawing on a grid of 16 x 16 units. Its colors are names, which `THEMES` gives a value
on a light and on a dark background. They have the same meaning in every icon:

* `blue` and `red`: the first and the second selected cluster, as in the views. Blue is also the
  color of moving and selecting, and red the one of noise and of removing.
* `green`: good clusters. `amber`: multi-unit activity, and spikes that stand out.
* `purple`: similar clusters, the result of a merge, and what the classifier predicts.
* `teal`: labels, table columns and probes.
* `ink` and `dim`: everything else, strong or in the background. `on`: over a filled shape.

"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

from string import Template

from PyQt5.QtSvg import QSvgRenderer

from .qt import (
    QApplication,
    QByteArray,
    QColor,
    QIcon,
    QPainter,
    QPalette,
    QPixmap,
    QPointF,
    Qt,
    _get_icon,
)

# -----------------------------------------------------------------------------
# Colors
# -----------------------------------------------------------------------------

THEMES = {
    'light': {
        'ink': '#30353c',
        'dim': '#8b929c',
        'on': '#ffffff',
        'blue': '#0d7ae0',
        'red': '#dc3a30',
        'green': '#269a3b',
        'amber': '#e38900',
        'purple': '#8444d6',
        'teal': '#00958a',
    },
    'dark': {
        'ink': '#eceef1',
        'dim': '#8d949e',
        'on': '#17181a',
        'blue': '#4db1ff',
        'red': '#ff6459',
        'green': '#62d26f',
        'amber': '#ffb52e',
        'purple': '#c594ff',
        'teal': '#35d3c3',
    },
}

# Side of the grid of an icon, and the place of its badge: the icon is cleared in a disc there.
_GRID = 16
_BADGE_CENTER = 12
_BADGE_CLEARANCE = 4.8
# Opacity of the icon of a disabled button, which is also in shades of grey.
_DISABLED_OPACITY = 0.45
# Sizes in pixels of the images in a `QIcon`: those of the toolbars, and on screens that scale.
_PIXMAP_SIZES = (16, 20, 24, 32, 48)


# -----------------------------------------------------------------------------
# Shapes
# -----------------------------------------------------------------------------


def _line(color, d, width=1.5, dash=None):
    """A line along an SVG path."""
    dash = f' stroke-dasharray="{dash}"' if dash else ''
    return (
        f'<path d="{d}" fill="none" stroke="${color}" stroke-width="{width}"{dash} '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )


def _fill(color, d, opacity=1):
    """A filled SVG path."""
    return f'<path d="{d}" fill="${color}" fill-opacity="{opacity}"/>'


def _dot(color, x, y, r):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="${color}"/>'


def _ring(color, x, y, r, width=1.5, dash=None):
    dash = f' stroke-dasharray="{dash}"' if dash else ''
    return (
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="${color}" '
        f'stroke-width="{width}"{dash}/>'
    )


def _rect(color, x, y, w, h, r=0, opacity=1):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="${color}" '
        f'fill-opacity="{opacity}"/>'
    )


def _mirror(shapes):
    """Swap the left and the right of shapes."""
    return f'<g transform="matrix(-1 0 0 1 16 0)">{shapes}</g>'


def _rows(*colors, x=8, width=7):
    """The rows of a table."""
    return ''.join(
        _rect(color, x, y, width, 3, 1) for color, y in zip(colors, (1, 6.5, 12), strict=True)
    )


def _checks(*colors):
    """A list whose items are checked in a color, or not with None."""
    shapes = ''
    for color, y in zip(colors, (3, 8, 13), strict=True):
        if color:
            shapes += _line(color, f'M1 {y}l1.6 1.6L5.4 {y - 1.8}', 1.7)
        else:
            shapes += _rect('dim', 2, y - 1, 2, 2)
        shapes += _rect('ink' if color else 'dim', 8, y - 1, 7, 2, 1)
    return shapes


def _blocks(x, *ys):
    """Clusters of the Similarity View."""
    return ''.join(_rect('purple', x, y, 4, 4, 1) for y in ys)


def _ticks(color, *xs, top, bottom, width=1.6):
    """The spikes of a raster."""
    return _line(color, ''.join(f'M{x} {top}V{bottom}' for x in xs), width)


def _bell(color, x):
    """A bell-shaped distribution."""
    d = f'M{x - 5} 13C{x - 2} 13 {x - 2.4} 3 {x} 3S{x + 2} 13 {x + 5} 13'
    return _fill(color, f'{d}z', 0.45) + _line(color, d)


_TO_THE_LEFT = _line('purple', 'M15 8H7.6M10.4 5L7.4 8l3 3', 1.8)
_TO_THE_RIGHT = _line('purple', 'M1 8h7.4M5.6 5l3 3-3 3', 1.8)
_BACK = _line('blue', 'M5.4 1.8L1.8 5.4 5.4 9M2.2 5.4h7.6a4.3 4.3 0 0 1 0 8.6H6', 2)
_TWO_PEAKS = 'M.8 13c1.8 0 1.4-7.4 3.4-7.4S6.2 11 8 11s1.8-4 3.8-4 1.6 6 3.4 6'
_GROUND = _line('ink', 'M1 14.6h14', 1.2)
_NEXT_EVENT = (
    _rect('red', 1, 0, 5, 16, 1.5, 0.3)
    + _line('red', 'M3.5 1.5v2M3.5 7v2M3.5 12.5v2', 2)
    + _fill('blue', 'M8.4 2.6v10.8L15.4 8z')
)


# -----------------------------------------------------------------------------
# Icons
# -----------------------------------------------------------------------------

ICONS = {
    # Moving through the clusters. Arrows up and down in the Cluster View, left and right in the
    # Similarity View, like the keys.
    'cluster_first': _line('blue', 'M1 2h5M3.5 14.2V6M1 8.2l2.5-2.7L6 8.2', 1.8)
    + _rows('blue', 'dim', 'dim'),
    'cluster_previous': _line('blue', 'M3.5 14V2.5M1 5.2l2.5-2.7L6 5.2', 1.8)
    + _rows('blue', 'dim', 'dim'),
    'cluster_next': _line('blue', 'M3.5 2v11.5M1 10.8l2.5 2.7L6 10.8', 1.8)
    + _rows('dim', 'dim', 'blue'),
    'similar_previous': _TO_THE_LEFT + _blocks(1, 6),
    'similar_next': _TO_THE_RIGHT + _blocks(11, 6),
    'similar_batch_previous': _TO_THE_LEFT + _blocks(1, 1, 6, 11),
    'similar_batch_next': _TO_THE_RIGHT + _blocks(11, 1, 6, 11),
    'similar_rows': _rows('purple', 'purple', 'purple', x=1, width=12),
    # Selecting and filtering.
    'select_all': _checks('blue', 'blue', 'blue'),
    'select_good': _checks('green', None, 'green'),
    'filter': _fill('blue', 'M1.2 2h13.6L9.6 8.4v5.4L6.4 11.6V8.4z'),
    # Groups.
    'good': _dot('green', 8, 8, 7) + _line('on', 'M4.6 8.3l2.4 2.5 4.6-5.2', 2),
    'mua': _dot('amber', 8, 8, 7)
    + _dot('on', 8, 5, 1.7)
    + _dot('on', 5.2, 9.8, 1.7)
    + _dot('on', 10.8, 9.8, 1.7),
    'noise': _dot('red', 8, 8, 7)
    + _line('on', 'M3.4 8.2h1.4l1.4-3.4 1.8 6.4 1.8-6.4 1.4 3.4h1.4', 1.5),
    'unsorted': _ring('dim', 8, 8, 6.3, 1.5, '2.6 1.8')
    + _line('ink', 'M6 6.4a2 2 0 1 1 3.1 1.7C8.3 8.6 8 9 8 9.6', 1.6)
    + _dot('ink', 8, 12, 1),
    'unclassify': _dot('green', 2.6, 3, 2)
    + _dot('amber', 7.4, 3, 2)
    + _fill('red', 'M10.6 5.2l4 3.6-3 3.4-4-3.6z')
    + _fill('ink', 'M7 9.2l4 3.6-1.4 1.6H6.2l-1.4-1.2a.8.8 0 0 1 0-1.2z')
    + _line('dim', 'M1.5 14.4h13', 1.2),
    # Changing the clusters.
    'merge_mode': _dot('blue', 4.2, 3.6, 2.6)
    + _dot('red', 11.8, 3.6, 2.6)
    + _line('ink', 'M8 4.4v5.4M5.8 7.8L8 10l2.2-2.2', 1.6)
    + _line('ink', 'M1.4 9.4v4.8h13.2V9.4', 1.8),
    'merge': _line('ink', 'M5 3.4c3 .3 2 4.6 5 4.6M5 12.6c3-.3 2-4.6 5-4.6', 1.6)
    + _dot('blue', 3.4, 3.4, 2.6)
    + _dot('red', 3.4, 12.6, 2.6)
    + _dot('purple', 11.6, 8, 3.8),
    'merge_preview': _line(
        'ink', 'M1 8c1.9-3.4 4.2-5 7-5s5.1 1.6 7 5c-1.9 3.4-4.2 5-7 5s-5.1-1.6-7-5z'
    )
    + _fill('blue', 'M8 5a3 3 0 0 0 0 6z')
    + _fill('red', 'M8 5a3 3 0 0 1 0 6z'),
    'split': _line('ink', 'M5.2 10.2L11 1.4M10.8 10.2L5 1.4', 1.7)
    + _ring('blue', 3.8, 12.2, 2.3, 1.8)
    + _ring('red', 12.2, 12.2, 2.3, 1.8),
    'tag': _fill(
        'teal',
        'M1.5 3A1.5 1.5 0 0 1 3 1.5h4.4a1.5 1.5 0 0 1 1 .4l5.7 5.7a1.5 1.5 0 0 1 0 2.1l-4.4 4.4'
        'a1.5 1.5 0 0 1-2.1 0L1.9 8.4a1.5 1.5 0 0 1-.4-1z',
    )
    + _dot('on', 5, 5, 1.4),
    'rules': _line('dim', 'M1.4 3.5h13.2M1.4 9.5h13.2', 1.6)
    + _dot('blue', 10.4, 3.5, 2.4)
    + _dot('blue', 4.4, 9.5, 2.4),
    'outliers': _line('dim', 'M1 6h3.4L6.8 13 9.4 4l2 3.4L15 6', 1.4)
    + _line('dim', 'M1 7.4h3L6.4 14.4 9 5.4l2 3.4 4-1.4', 1.4)
    + _line('amber', 'M1 4.6h3L6 1.4l3 7.2 2.6-5.2 3.4 1.2', 1.9),
    'classifier': _line('ink', 'M6.5 4V1.8', 1.4)
    + _dot('amber', 6.5, 1.6, 1.3)
    + _rect('purple', 1, 4, 11, 9, 2)
    + _dot('on', 4.4, 7.6, 1.3)
    + _dot('on', 8.6, 7.6, 1.3)
    + _line('on', 'M4.6 10.6h3.8', 1.2),
    'undo': _BACK,
    'redo': _mirror(_BACK),
    'save': _fill(
        'blue',
        'M1.5 3A1.5 1.5 0 0 1 3 1.5h8.6l2.9 2.9V13a1.5 1.5 0 0 1-1.5 1.5H3A1.5 1.5 0 0 1 1.5 13z',
    )
    + _rect('on', 4.5, 1.5, 6, 4)
    + _rect('blue', 8, 2.3, 1.5, 2.4)
    + _rect('on', 4, 8.5, 8, 6),
    'keyboard': _rect('ink', 0.8, 2.6, 14.4, 9.6, 1.6)
    + ''.join(_rect('on', x, y, 1.6, 1.6) for y in (4.6, 7.2) for x in (3, 5.8, 8.6, 11.4))
    + _rect('on', 4.4, 9.6, 5, 1.2),
    # Quality.
    'columns': _rect('dim', 1, 2, 14, 12, 1.5, 0.35)
    + _rect('teal', 6.5, 2, 3.5, 12)
    + _rect('teal', 11, 2, 4, 12, 1)
    + _line('ink', 'M1.7 2.7h12.6v10.6H1.7zM1.7 5.8h12.6', 1.3),
    'info': _dot('blue', 8, 8, 7) + _dot('on', 8, 4.6, 1.2) + _line('on', 'M8 7.6v4', 2),
    'two_peaks': _fill('blue', f'{_TWO_PEAKS}z', 0.35)
    + _line('blue', _TWO_PEAKS)
    + _GROUND
    + _line('ink', 'M8 9.2V1.4', 1.4)
    + _fill('red', 'M8 .8l6.6 2.4L8 5.6z'),
    'unit_map': _fill('teal', 'M6 2a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v9.5L8 15l-2-3.5z')
    + _dot('blue', 3, 4.6, 2.2)
    + _dot('amber', 12.8, 3.6, 1.7)
    + _dot('green', 12.6, 9.8, 2.5)
    + _dot('red', 3.6, 10.6, 1.7),
    'cell_types': _line('ink', 'M2 1.5V14h12.5')
    + ''.join(_dot('amber', x, y, 1.4) for x, y in ((5, 3), (6.4, 6), (8.4, 3.4)))
    + ''.join(_dot('blue', x, y, 1.4) for x, y in ((9.4, 11), (11.4, 8.4), (13.2, 11.2))),
    'separability': _bell('blue', 5.6) + _bell('red', 10.4) + _GROUND,
    'double_counted': _rect('amber', 5, 0.5, 6, 15, 1.5, 0.35)
    + _ticks('blue', 2, 6.8, 9.2, 14, top=3, bottom=13, width=1.8),
    'double_counted_neighbors': _rect('amber', 5, 0.5, 6, 15, 1.5, 0.35)
    + _ticks('blue', 2.5, 8, 13.5, top=2, bottom=6)
    + _ticks('red', 3.5, 8, 12.5, top=10, bottom=14),
    'synchronous': _rect('red', 5.5, 0, 5, 16, 1.5, 0.3)
    + _ticks('dim', 2, 12.5, top=1.5, bottom=3.5)
    + _ticks('dim', 3.5, 14, top=7, bottom=9)
    + _ticks('dim', 2.5, 12, top=12.5, bottom=14.5)
    + _line('red', 'M8 1.5v2M8 7v2M8 12.5v2', 2),
    'synchronous_previous': _mirror(_NEXT_EVENT),
    'synchronous_next': _NEXT_EVENT,
    'match_units': _line('ink', 'M3 3l10 2.5M3 8l10 5M3 13l10-4', 1.2)
    + ''.join(_dot('blue', 3, y, 2) for y in (3, 8, 13))
    + ''.join(_dot('purple', 13, y, 2) for y in (3.6, 8.6, 13.4)),
}

# Drawn small in the corner of an icon.
BADGES = {
    'cancel': _line('red', 'M9.4 9.4l5.2 5.2M14.6 9.4l-5.2 5.2', 2.1),
    'accept': _line('green', 'M8.8 12.4l2.3 2.4 4-4.8', 2.1),
    'refresh': _line('blue', 'M9.5 10.9A2.7 2.7 0 1 1 9.8 13.8M9.5 9v2.1h2.1', 1.6),
    'question': _line('ink', 'M10.4 10.2a1.7 1.7 0 1 1 2.6 1.5c-.7.4-1 .7-1 1.3', 1.5)
    + _dot('ink', 12, 15, 0.9),
    'help': _dot('blue', 12, 12, 4)
    + _line('on', 'M10.8 11a1.2 1.2 0 1 1 1.9 1c-.5.4-.7.5-.7.9', 1.2)
    + _dot('on', 12, 14.3, 0.7),
    'noise': _dot('red', 12, 12, 4) + _line('on', 'M9.4 12h.8l.8-1.7 1.2 3.4 1-1.7h1', 1.2),
    'groups': _dot('green', 12, 9.7, 1.8)
    + _dot('amber', 9.9, 13.6, 1.8)
    + _dot('dim', 14.1, 13.6, 1.8),
}


# -----------------------------------------------------------------------------
# Drawing
# -----------------------------------------------------------------------------


def _grey(color):
    lightness = QColor(color).lightness()
    return QColor(lightness, lightness, lightness).name()


def _render(painter, shapes, colors):
    """Draw shapes on the whole image."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_GRID} {_GRID}">'
        f'{Template(shapes).substitute(colors)}</svg>'
    )
    QSvgRenderer(QByteArray(svg.encode())).render(painter)


def _icon_pixmap(icon, size, theme, enabled=True):
    """Return the image of an icon of this module, with its badge."""
    name, _, badge = icon.partition('+')
    colors = THEMES[theme]
    if not enabled:
        colors = {key: _grey(color) for key, color in colors.items()}
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.Antialiasing)
        _render(painter, ICONS[name], colors)
        if badge:
            scale = size / _GRID
            center = QPointF(_BADGE_CENTER * scale, _BADGE_CENTER * scale)
            painter.save()
            painter.setPen(Qt.NoPen)
            painter.setBrush(Qt.black)
            painter.setCompositionMode(QPainter.CompositionMode_Clear)
            painter.drawEllipse(center, _BADGE_CLEARANCE * scale, _BADGE_CLEARANCE * scale)
            painter.restore()
            _render(painter, BADGES[badge], colors)
        if not enabled:
            # Fade the whole image: shapes that each fade would show through one another.
            painter.setCompositionMode(QPainter.CompositionMode_DestinationIn)
            painter.setOpacity(_DISABLED_OPACITY)
            painter.fillRect(pixmap.rect(), Qt.black)
    finally:
        painter.end()
    return pixmap


def is_color_icon(icon):
    """Return whether this module draws an icon, and not the Font Awesome font."""
    return (icon or '').partition('+')[0] in ICONS


def _window_theme():
    """Return the theme that suits the background of the windows."""
    lightness = QApplication.palette().color(QPalette.Window).lightness()
    return 'dark' if lightness < 128 else 'light'


def get_icon(icon):
    """Return the `QIcon` of a toolbar button, a menu item or a button of a dialog.

    Parameters
    ----------

    icon : str
        Name of an icon in `ICONS`, which can be followed by `+` and the name of a badge in
        `BADGES`, as in `filter+accept`. Or hexadecimal code of a Font Awesome icon, drawn in
        black.

    """
    if not is_color_icon(icon):
        return _get_icon(icon)
    theme = _window_theme()
    qicon = QIcon()
    for size in _PIXMAP_SIZES:
        qicon.addPixmap(_icon_pixmap(icon, size, theme))
        qicon.addPixmap(_icon_pixmap(icon, size, theme, enabled=False), QIcon.Disabled)
    return qicon
