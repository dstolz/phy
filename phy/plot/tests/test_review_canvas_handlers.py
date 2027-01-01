"""The event handlers of a canvas go away with it."""

import gc
import weakref

import numpy as np
from phylib.utils.event import _EVENT

from ..plot import PlotCanvas


def test_review_closed_canvas_is_released(qtbot):
    before = list(_EVENT._callbacks)
    canvas = PlotCanvas()
    canvas.set_layout('grid', shape=(1, 2))
    canvas.enable_axes()
    canvas.enable_lasso()
    canvas.show()
    canvas[0, 0].scatter(x=np.zeros(10), y=np.zeros(10))
    canvas.update()
    qtbot.wait(10)
    assert len(_EVENT._callbacks) > len(before)

    canvas.close()
    assert _EVENT._callbacks == before

    ref = weakref.ref(canvas)
    del canvas
    gc.collect()
    assert ref() is None
