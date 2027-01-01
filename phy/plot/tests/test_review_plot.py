"""Regression tests of the OpenGL layer: layouts, buffers, clicks, ticks and text."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from numpy.testing import assert_allclose as ac
from phylib.utils import emit
from pytest import approx, mark

from .. import gloo
from ..axes import Axes, get_nbins
from ..gloo import buffer as gloo_buffer
from ..gloo import variable as gloo_variable
from ..interact import Boxed, Stacked
from ..panzoom import PanZoom
from ..transform import NDC
from ..visuals import FONT_MAP_CHARS, LineVisual, ScatterVisual, TextVisual
from . import mouse_click, mouse_drag

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


def _scatter(canvas, layout, n):
    """Add one point per box of a layout."""
    layout.attach(canvas)
    PanZoom(aspect=None, constrain_bounds=NDC).attach(canvas)
    visual = ScatterVisual()
    canvas.add_visual(visual)
    visual.set_data(x=np.zeros(n), y=np.zeros(n))
    visual.set_box_index(np.arange(n)[:, np.newaxis])
    return visual


def _stacked_shader_bounds(visual, box):
    """The bounds of a box in the vertex shader of `Stacked`, with the uniforms of a visual."""
    u = {name: float(np.ravel(visual.program[name])[0]) for name in ('n_boxes', 'u_bottom_margin')}
    n, bottom = u['n_boxes'], u['u_bottom_margin']
    right = float(np.ravel(visual.program['u_right_margin'])[0])
    top_origin = bool(np.ravel(visual.program['u_top_origin'])[0])
    margin = 0.1 / n
    a = 1 - 2.0 / n + margin
    b = -1 + 2.0 / n - margin
    k = ((n - 1.0 - box) if top_origin else box) / max(1.0, n - 1.0)
    y0 = -1 + k * (a + 1)
    y1 = b + k * (1 - b)
    ym = 0.5 * (y0 + y1)
    yh = np.ravel(visual.program['u_box_size'])[1] * (y1 - ym)
    y0, y1 = ym - yh, ym + yh
    return (
        -1.0,
        y0 * (1 - bottom) + bottom,
        1.0 - 2 * right,
        y1 * (1 - bottom) + bottom,
    )


# ------------------------------------------------------------------------------
# Layouts
# ------------------------------------------------------------------------------


@mark.parametrize('origin', ['top', 'bottom'])
@mark.parametrize('n', [1, 2, 3, 10, 100])
def test_stacked_cpu_boxes_are_those_of_the_shader(canvas, n, origin):
    stacked = Stacked(n_boxes=n, origin=origin)
    visual = _scatter(canvas, stacked, n)
    for scaling in ((1.0, 1.0), (1.0, 3.0), (2.0, 0.5)):
        stacked._box_scaling = scaling
        for bottom, right in ((0.0, 0.0), (0.2, 0.1)):
            stacked.bottom_margin = bottom
            stacked.right_margin = right
            stacked.update()
            expected = [_stacked_shader_bounds(visual, i) for i in range(n)]
            # The uniforms have a simple precision.
            ac(stacked.box_bounds, expected, atol=1e-5)
            for i in (0, n // 2, n - 1):
                x0, y0, x1, y1 = expected[i]
                center = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
                assert stacked.get_closest_box(center) == i
                ac(
                    stacked.map([[0.5, -0.5]], box=i),
                    [[x1 - (x1 - x0) / 4, y0 + (y1 - y0) / 4]],
                    atol=1e-5,
                )
                ac(stacked.imap([[x1, y1]], box=i), [[1, 1]], atol=1e-4)


def test_stacked_n_boxes_updates_the_visuals(canvas):
    stacked = Stacked(n_boxes=4)
    visual = _scatter(canvas, stacked, 4)
    assert visual.program['n_boxes'] == 4
    stacked.n_boxes = 8
    assert visual.program['n_boxes'] == 8
    # The boxes are kept without data.
    stacked.n_boxes = 0
    assert stacked.n_boxes == 8


def test_boxed_cpu_boxes_follow_the_scaling(canvas):
    # Two columns of four boxes.
    pos = np.array([(x, y) for x in (0.0, 1.0) for y in range(4)], dtype=np.float64)
    n = len(pos)
    boxed = Boxed(box_pos=pos)
    visual = _scatter(canvas, boxed, n)
    unscaled = boxed.box_bounds.copy()
    ac(unscaled, np.c_[boxed.box_pos - boxed.box_size, boxed.box_pos + boxed.box_size])

    for layout_scaling, box_scaling in (
        ((1.0, 1.0), (1.0, 1.0)),
        ((1.0, 0.5), (1.0, 1.0)),
        ((1.4, 1.8), (1.0, 1.0)),
        ((1.0, 1.0), (1.2, 6.0)),
        ((0.6, 0.5), (0.5, 4.0)),
    ):
        boxed._layout_scaling = layout_scaling
        boxed._box_scaling = box_scaling
        boxed.update()
        # As in the vertex shader of `Boxed`, which has the box positions in a texture.
        tex = np.asarray(visual.program['u_box_pos']).reshape((n, 2))
        center = (2 * tex - 1) * np.ravel(visual.program['u_layout_scaling'])
        half = np.ravel(visual.program['u_box_size'])
        ac(boxed.box_bounds, np.c_[center - half, center + half], atol=1e-5)
        for i in range(n):
            assert boxed.get_closest_box(center[i]) == i
            ac(boxed.imap([center[i] + half], box=i), [[1, 1]], atol=1e-4)


def test_boxed_closest_box_when_the_boxes_overlap():
    # Two columns, the second one higher by half a box: a column of each box is never ambiguous.
    pos = np.array([(x, y + 0.5 * x) for x in (0.0, 1.0) for y in range(4)], dtype=np.float64)
    boxed = Boxed(box_pos=pos)
    rng = np.random.default_rng(0)
    bounds = boxed.box_bounds.copy()
    points = [(b[:2] + rng.uniform(size=2) * (b[2:] - b[:2]), i) for i, b in enumerate(bounds)]
    points += [(b[2:], i) for i, b in enumerate(bounds)]
    for box_scaling in ((1.0, 1.0), (1.0, 8.0), (1.0, 0.2), (3.0, 3.0), (0.5, 0.5)):
        # The scaled boxes overlap or shrink: the closest box is still the unscaled one.
        boxed._box_scaling = box_scaling
        for point, i in points:
            assert boxed.get_closest_box(point) == i
    # Only the last box of the first column is high enough to contain this position.
    boxed._box_scaling = (1.0, 8.0)
    x0, _, x1, y1 = bounds[3]
    assert boxed.get_closest_box((x1, y1 + 2 * (y1 - bounds[3][1]))) == 3


# ------------------------------------------------------------------------------
# Vertex buffers
# ------------------------------------------------------------------------------


class _FakeGL:
    """The OpenGL functions of the vertex buffers: there is no OpenGL context in the tests."""

    def __init__(self):
        self.alive = set()
        self.pointers = {}
        self.bound = 0
        self.n_created = 0

    def __getattr__(self, name):
        value = getattr(gloo.gl, name)
        return (lambda *args: None) if callable(value) and name.startswith('gl') else value

    def glGenBuffers(self, n):
        self.n_created += 1
        self.alive.add(self.n_created)
        return self.n_created

    def glBindBuffer(self, target, handle):
        assert handle == 0 or handle in self.alive
        self.bound = handle

    def glVertexAttribPointer(self, location, *args):
        assert self.bound
        self.pointers[location] = self.bound

    def glDeleteBuffers(self, n, handles):
        for handle in handles:
            # The buffer is not deleted twice, nor while an attribute still reads it.
            self.alive.remove(int(handle))
            assert int(handle) not in self.pointers.values()

    def glGetAttribLocation(self, program, name):
        return sorted(self.names).index(name)


def _fake_gl(monkeypatch, program):
    fake = _FakeGL()
    fake.names = list(program._attributes)
    monkeypatch.setattr(gloo_buffer, 'gl', fake)
    monkeypatch.setattr(gloo_variable, 'gl', fake)
    return fake


def _draw(program):
    """What `Program.draw()` does with the attributes."""
    for attribute in program._attributes.values():
        attribute.activate()
    for attribute in program._attributes.values():
        assert attribute.data._handle > -1
        attribute.deactivate()


def test_replaced_vertex_buffers_are_deleted(canvas, monkeypatch):
    visual = LineVisual()
    canvas.add_visual(visual)
    fake = _fake_gl(monkeypatch, visual.program)
    n_attributes = len(visual.program._attributes)

    for n in (3, 3, 10, 1):
        visual.set_data(pos=np.zeros((n, 4)))
        # Nothing is deleted before the next frame: the OpenGL context is not current.
        before = set(fake.alive)
        # These buffers are never uploaded.
        visual.set_data(pos=np.ones((n, 4)))
        assert fake.alive == before
        _draw(visual.program)
        assert len(fake.alive) == n_attributes
        # Nothing changes when the same data is drawn again.
        after = set(fake.alive)
        _draw(visual.program)
        assert fake.alive == after
    assert fake.n_created == 4 * n_attributes

    # The buffers can also be freed explicitly.
    canvas.free_visual_data(visual)
    visual.set_data(pos=np.zeros((5, 4)))
    (callback,) = canvas._next_paint_callbacks
    # Here, the attributes are pointed to the new buffers afterwards, before the visual is drawn.
    fake.pointers.clear()
    callback()
    assert not fake.alive
    _draw(visual.program)
    assert len(fake.alive) == n_attributes


def test_shared_vertex_buffers_are_kept(canvas, monkeypatch):
    first, second = LineVisual(), LineVisual()
    for visual in (first, second):
        canvas.add_visual(visual)
        visual.set_data(pos=np.zeros((3, 4)))
    fake = _fake_gl(monkeypatch, first.program)
    _draw(first.program)

    # The same buffer again is not a replacement.
    buffer = first.program['a_position']
    first.program['a_position'] = buffer
    _draw(first.program)
    assert buffer._handle in fake.alive

    # Another program uses the buffer.
    second.program['a_position'] = buffer
    first.program['a_position'] = np.ones((6, 2), dtype=np.float32)
    _draw(first.program)
    assert buffer._handle in fake.alive
    _draw(second.program)


# ------------------------------------------------------------------------------
# Mouse clicks
# ------------------------------------------------------------------------------


def test_quick_drag_is_not_a_click(qtbot, canvas):
    events = []

    class Listener:
        def on_mouse_click(self, e):
            events.append((e.button, tuple(e.pos)))

        def on_mouse_release(self, e):
            events.append('release')

    canvas.attach_events(Listener())
    canvas.show()

    # These drags take much less than the duration of a click.
    canvas_drag = [((100, 100), (300, 200)), ((100, 100), (100, 120))]
    for p0, p1 in canvas_drag:
        mouse_drag(qtbot, canvas, p0, p1)
        assert events == ['release']
        events.clear()

    # The mouse may move a little during a click.
    mouse_drag(qtbot, canvas, (100, 100), (103, 102))
    assert events == ['release', ('Left', (103, 102))]
    events.clear()

    mouse_click(qtbot, canvas, (100, 100), button='right')
    assert events == ['release', ('Right', (100, 100))]


# ------------------------------------------------------------------------------
# Axes
# ------------------------------------------------------------------------------


def _visible_ticks(axes, panzoom):
    x0, y0, x1, y1 = panzoom.get_range()
    x, y = axes.locator.xticks_view, axes.locator.yticks_view
    return int(np.sum((x >= x0) & (x <= x1))), int(np.sum((y >= y0) & (y <= y1)))


def test_axes_keep_zoom_with_other_bounds(qtbot, canvas_pz):
    c = canvas_pz
    axes = Axes(data_bounds=(0, -10, 1000, 10))
    axes.attach(c)
    c.panzoom.zoom = (12, 12)
    c.panzoom.pan = (-0.03, -0.05)
    axes.locator.set_view_bounds(c.panzoom.get_range())
    expected = axes.locator.xticks_view.copy(), axes.locator.yticks_view.copy()
    assert min(_visible_ticks(axes, c.panzoom)) >= 2

    axes.reset_data_bounds((0, -10, 1000, 10))
    ac(axes.locator.xticks_view, expected[0])
    ac(axes.locator.yticks_view, expected[1])
    # The ticks are also those of the visuals.
    assert axes.xvisual.n_vertices == 2 * len(expected[0])

    # Zooming out updates the ticks again.
    c.panzoom.zoom = (1, 1)
    c.panzoom.pan = (0, 0)
    axes.locator.set_view_bounds(NDC)
    expected = axes.locator.xticks_view.copy()
    axes.reset_data_bounds((0, -10, 1000, 10))
    ac(axes.locator.xticks_view, expected)


def test_axes_keep_number_of_ticks_with_other_bounds(qtbot, canvas_pz):
    c = canvas_pz
    axes = Axes(data_bounds=(0, 0, 1, 1))
    axes.attach(c)
    c.resize(1600, 1000)
    qtbot.waitUntil(lambda: c.get_size() == (1600, 1000))
    emit('resize', c, 1600, 1000)
    n_ticks = _visible_ticks(axes, c.panzoom)
    axes.reset_data_bounds((0, 0, 1, 1))
    assert _visible_ticks(axes, c.panzoom) == n_ticks
    assert get_nbins(1600, 1000)[0] <= n_ticks[0]


# ------------------------------------------------------------------------------
# Text
# ------------------------------------------------------------------------------


def test_text_visual_unknown_characters(canvas):
    visual = TextVisual()
    canvas.add_visual(visual)
    text = ['amp (\N{MICRO SIGN}V)', '\t12 \N{DEGREE SIGN}C']
    data = visual.set_data(pos=np.zeros((2, 2)), text=text)
    assert visual.n_vertices == 6 * sum(map(len, text))
    assert data.text == text
    glyphs = np.asarray(visual.program['a_char_index']).view(np.float32)[::6]
    shown = ''.join(FONT_MAP_CHARS[int(i)] for i in glyphs)
    assert shown == 'amp (?V)' + '?12 ?C'
    # The characters of the font do not change.
    assert visual._get_glyph_indices(FONT_MAP_CHARS) == approx(range(len(FONT_MAP_CHARS)))
