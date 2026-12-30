"""Text of the subplots of a view: how much of it fits without hiding the data.

The characters of a `TextVisual` have a fixed size in pixels, so the part of a subplot that they
cover depends on the size of the view.

"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import textwrap

from phy.plot.axes import AxisLocator, get_nbins
from phy.plot.transform import NDC
from phy.plot.visuals import FONT_MAP_CHARS, FONT_MAP_SIZE

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Font size of the text written in the subplots, smaller than the ticks of the axes, in points.
SUBPLOT_FONT_SIZE = 4.5
# Less bright than the data.
SUBPLOT_TEXT_COLOR = (0.9, 0.9, 0.9, 1.0)

# Distance between two lines, as a factor of the height of a character.
LINE_SPACING = 1.1
# Largest part of the height of a subplot that the text may take, unless a single line is taller.
MAX_TEXT_FRACTION = 0.35
# The data keep at least this part of the height, even if a single line of text then covers them.
MIN_DATA_FRACTION = 0.5

# Margin between the text and the edges of the subplot, in pixels.
TEXT_MARGIN = 3

# Largest part of the height of the view left for the ticks of the x axis, and of its width for
# those of the y axis.
MAX_TICKS_FRACTION = 0.25

# Height of a subplot of a `Stacked` layout, as a fraction of the height of the canvas divided by
# the number of subplots.
_STACKED_BOX_HEIGHT = 0.95


# -----------------------------------------------------------------------------
# Text layout
# -----------------------------------------------------------------------------


def char_size(visual):
    """Return the width and height in pixels of the characters of a text visual."""
    n_rows, n_cols = FONT_MAP_SIZE
    height, width = visual._tex.shape[:2]
    # Characters are half the size of their texture cell in the shader.
    return (
        width / n_cols * visual.font_size / 24,
        height / n_rows * visual.font_size / 24,
    )


def line_anchor(line, visual, x_margin=TEXT_MARGIN, y_margin=TEXT_MARGIN, top=True):
    """Return the anchor of a line of text of a `TextVisual` that starts at some distance, in
    pixels, from the top left or the bottom left of the view or of its subplot."""
    width, height = char_size(visual)
    # The unit of the anchors is half of the size of the text.
    y = 1 + 2 * y_margin / height
    return 1 + 2 * x_margin / (width * max(1, len(line))), -y if top else y


def cut_line(line, n_chars):
    """Cut a line of text to a number of characters, and replace those the font does not have."""
    line = ''.join(c if c in FONT_MAP_CHARS else '?' for c in line)
    if len(line) <= n_chars:
        return line
    return line[: max(1, n_chars - 2)] + '..'


def wrap_lines(lines, n_chars):
    """Break the lines of text that are longer than a number of characters."""
    return [part for line in lines for part in textwrap.wrap(line, max(8, n_chars))]


def stacked_data_bounds(stacked, x_min, x_max, ylim):
    """Return the data bounds of the axes of a canvas with a `Stacked` layout, whose x axis goes
    from `x_min` to `x_max` in the subplots, and y axis from 0 to `ylim` in the lowest one."""
    margin = stacked.bottom_margin
    box = _STACKED_BOX_HEIGHT * (1 - margin) / stacked.n_boxes
    y_min = -ylim * margin / box
    # The range of the x axis is unknown when no cluster has data.
    if x_min is not None and x_max is not None:
        x_max = x_min + (x_max - x_min) / (1 - stacked.right_margin)
    return x_min, y_min, x_max, y_min + ylim / box


def _y_ticks_width(canvas, y_min, y_max):
    """Return the width in pixels of the longest tick of the y axis of a canvas."""
    locator = AxisLocator(data_bounds=(0, y_min, 1, y_max), format_y=canvas.axes.format_y)
    n_chars = 0
    # The axes have the default number of ticks when their bounds change, and another one, that
    # depends on the size of the view, once it is resized.
    for nbins in ((None, None), get_nbins(*canvas.get_size())):
        locator.set_nbins(*nbins)
        locator.set_view_bounds(NDC)
        for y, tick in zip(locator.yticks_view, locator.ytext):
            if -1 <= y <= 1:
                n_chars = max(n_chars, len(tick))
    return n_chars * char_size(canvas.axes.tyvisual)[0]


def leave_room_for_ticks(canvas, ylim, y_ticks=True):
    """Set the margins of the `Stacked` layout of a canvas so that the ticks of the x axis are below
    the subplots, and those of the y axis, if shown, on their right.

    `ylim` is the top of the y axis in the lowest subplot. The visuals must be updated afterwards.

    """
    stacked = canvas.stacked
    width, height = canvas.get_size()
    ticks = char_size(canvas.axes.txvisual)[1] + TEXT_MARGIN
    stacked.bottom_margin = min(MAX_TICKS_FRACTION, ticks / height)
    right_margin = 0.0
    if y_ticks:
        _, y_min, _, y_max = stacked_data_bounds(stacked, 0, 1, ylim)
        ticks = _y_ticks_width(canvas, y_min, y_max) + TEXT_MARGIN
        right_margin = min(MAX_TICKS_FRACTION, ticks / width)
    stacked.right_margin = right_margin


class StackedText:
    """Choose the text of stacked subplots, and the space above the data that it needs.

    Constructor
    -----------

    visual : TextVisual
    size : tuple
        Width and height of the canvas, in pixels.
    n_boxes : int
        Number of subplots.
    bottom_margin : float
        Fraction of the height of the canvas left free below the subplots.
    right_margin : float
        Fraction of the width of the canvas left free on the right of the subplots.

    """

    def __init__(self, visual, size, n_boxes, bottom_margin=0.0, right_margin=0.0):
        self.visual = visual
        self.char_width, self.char_height = char_size(visual)
        width, height = size
        width = width * (1 - right_margin)
        height = height * (1 - bottom_margin)
        self.box_height = max(1.0, _STACKED_BOX_HEIGHT * height / max(1, n_boxes))
        self.n_chars = max(1, int((width - 2 * TEXT_MARGIN) / self.char_width))

    def text_height(self, n_lines):
        """Height of some lines of text and of the margins around them, in pixels."""
        if not n_lines:
            return 0.0
        return 2 * TEXT_MARGIN + self.char_height * (1 + LINE_SPACING * (n_lines - 1))

    def fits(self, lines):
        """Whether some lines of text leave enough room for the data of their subplot."""
        return (
            all(len(line) <= self.n_chars for line in lines)
            and self.text_height(len(lines)) <= MAX_TEXT_FRACTION * self.box_height
        )

    def choose(self, candidates):
        """Return the first of several versions of the text of all subplots that fits in all of
        them, or else the last one, cut to the width of the view.

        `candidates` is a list of versions, the preferred one first. Each version is a list with
        the lines of text of every subplot.

        """
        texts = ()
        for texts in candidates:
            if all(self.fits(lines) for lines in texts):
                break
        return [[cut_line(line, self.n_chars) for line in lines] for lines in texts]

    def ylim_factor(self, texts):
        """Return the top of the y axis, as a factor of the height of the data, that leaves the
        text above the data."""
        n_lines = max((len(lines) for lines in texts), default=0)
        text = self.text_height(n_lines) / self.box_height
        return 1.0 / max(MIN_DATA_FRACTION, 1.0 - text)

    def batch_data(self, lines):
        """Return the position of some lines of text at the top left of their subplot, as the
        arguments of `TextVisual.add_batch_data()`."""
        spacing = LINE_SPACING * self.char_height
        return {
            'text': lines,
            'pos': [(-1, 1)] * len(lines),
            'anchor': [
                line_anchor(line, self.visual, y_margin=TEXT_MARGIN + i * spacing)
                for i, line in enumerate(lines)
            ],
        }


def fit_stacked_text(canvas, visual, ymax, choose, y_ticks=True):
    """Choose the text of the subplots of a `Stacked` layout, and leave room for this text and for
    the ticks of the axes.

    `ymax` is the height of the data, and `choose` a function that takes a `StackedText` and
    returns the lines of text of every subplot, and the factor from `ymax` to the top of the y
    axis. Return the `StackedText`, these lines, and the top of the y axis.

    """
    stacked = canvas.stacked
    right_margin = 0.0
    leave_room_for_ticks(canvas, ymax, y_ticks=y_ticks)
    # The ticks of the y axis depend on the room for the text, which depends on the width that
    # these ticks leave: keep the widest ones.
    while True:
        right_margin = max(right_margin, stacked.right_margin)
        text = StackedText(
            visual, canvas.get_size(), stacked.n_boxes, stacked.bottom_margin, right_margin
        )
        texts, factor = choose(text)
        leave_room_for_ticks(canvas, ymax * factor, y_ticks=y_ticks)
        if stacked.right_margin <= right_margin:
            break
    stacked.right_margin = right_margin
    return text, texts, ymax * factor
