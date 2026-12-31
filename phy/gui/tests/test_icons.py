"""Test the color icons of the toolbars."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from pytest import fixture, mark, raises

from ..actions import Actions
from ..icons import _PIXMAP_SIZES, BADGES, ICONS, THEMES, _icon_pixmap, get_icon, is_color_icon
from ..qt import QApplication, QColor, QIcon, QPalette

# ------------------------------------------------------------------------------
# Utilities and fixtures
# ------------------------------------------------------------------------------


@fixture
def palette(qapp):
    """The palette of the application, restored after the test."""
    saved = QPalette(qapp.palette())
    yield qapp.palette()
    qapp.setPalette(saved)


def _colors(pixmap):
    """Return the colors of the visible pixels, and how many there are."""
    image = pixmap.toImage()
    pixels = [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height())]
    return [color for color in pixels if color.alpha() > 0]


def _data(pixmap):
    image = pixmap.toImage()
    return bytes(image.constBits().asarray(image.byteCount()))


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


@mark.parametrize('theme', sorted(THEMES))
def test_icons_are_drawn(qtbot, theme):
    """Every icon draws something of its own, and stays inside its grid."""
    images = {name: _icon_pixmap(name, 16, theme) for name in ICONS}
    for name, pixmap in images.items():
        # An SVG that Qt cannot read leaves the image empty.
        assert len(_colors(pixmap)) > 30, name
    assert len({_data(pixmap) for pixmap in images.values()}) == len(ICONS)


def test_badges_are_drawn(qtbot):
    """A badge changes the corner of the icon only."""
    plain = _icon_pixmap('filter', 32, 'light').toImage()
    for badge in BADGES:
        image = _icon_pixmap(f'filter+{badge}', 32, 'light').toImage()
        changed = [
            (x, y)
            for x in range(32)
            for y in range(32)
            if image.pixelColor(x, y) != plain.pixelColor(x, y)
        ]
        assert changed, badge
        assert min(min(position) for position in changed) >= 12, badge


def test_disabled_icons_are_grey(qtbot):
    colors = _colors(get_icon('merge').pixmap(24, 24, QIcon.Disabled))
    # The colors of faint pixels are not exact.
    colors = [color for color in colors if color.alpha() > 60]
    assert colors
    assert max(color.saturation() for color in colors) < 20
    assert max(color.alpha() for color in colors) < 128
    assert max(color.saturation() for color in _colors(get_icon('merge').pixmap(24, 24))) > 100


def test_get_icon(qtbot):
    sizes = {size.width() for size in get_icon('filter+accept').availableSizes()}
    assert sizes == set(_PIXMAP_SIZES)
    assert is_color_icon('filter+accept') and is_color_icon('good')
    assert not is_color_icon('f0c1') and not is_color_icon('f0c1+f067') and not is_color_icon(None)
    # The Font Awesome codes that plugins use still work.
    assert not get_icon('f0c1').isNull()
    with raises(KeyError):
        get_icon('filter+unknown')


def test_icons_follow_the_palette(qtbot, palette):
    """The icons are light when the windows are dark."""

    def lightness():
        colors = [c for c in _colors(get_icon('keyboard').pixmap(48, 48)) if c.alpha() == 255]
        return sum(color.lightness() for color in colors) / len(colors)

    palette.setColor(QPalette.Window, QColor('#f0f0f0'))
    QApplication.setPalette(palette)
    on_light = lightness()
    palette.setColor(QPalette.Window, QColor('#202124'))
    QApplication.setPalette(palette)
    assert lightness() > on_light


def test_actions_with_color_icons(gui):
    """The toolbar has the color icon. The button bars of the views do not get its name, which
    their font does not have."""
    actions = Actions(gui, name='Test', menu='&Test')
    actions.add(lambda: None, name='color', icon='merge', toolbar=True)
    actions.add(lambda: None, name='glyph', icon='f0c1', toolbar=True)
    color, glyph = actions.get('color'), actions.get('glyph')
    assert not color.icon().isNull() and not glyph.icon().isNull()
    assert color.property('button_icon') is None
    assert glyph.property('button_icon') == 'f0c1'
