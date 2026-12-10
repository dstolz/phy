import os

import numpy as np

from phy.plot import NDC
from phy.plot.transform import Range


def _stop_and_close(qtbot, v):
    if os.environ.get('PHY_TEST_STOP', None):  # pragma: no cover
        qtbot.stop()
    v.close()


def _reference_rows(gui, scope):
    """Rows `(action, shortcut, command, description)` of one actions group, such as a view,
    in the GUI's reference of shortcuts and commands."""
    reference = gui.show_shortcuts_and_commands()
    entries = reference.entries
    rows = [
        tuple(entries.item(row, column).text() for column in range(entries.columnCount()))
        for row in range(entries.rowCount())
    ]
    reference.close()
    return [row[1:] for row in rows if row[0] == scope]


def _point_to_window(v, point):
    """Pixel position of a data point of a view whose canvas shows `v.data_bounds`, through
    pan and zoom."""
    ndc = Range(v.data_bounds, NDC).apply(np.atleast_2d(point).astype(np.float64))[0]
    panzoom = v.canvas.panzoom
    position = (ndc + np.asarray(panzoom.pan)) * np.asarray(panzoom._zoom_aspect())
    w, h = v.canvas.get_size()
    return ((position[0] + 1) * w / 2.0, (1 - position[1]) * h / 2.0)


def _subplot_point_to_window(v, box, point, data_bounds):
    """Pixel position of a data point in a subplot of a view with a grid layout, such as the
    Feature View, through the grid, pan and zoom."""
    subplot = Range(data_bounds, NDC).apply(np.atleast_2d(point).astype(np.float64))
    ndc = np.asarray(v.canvas.grid.map(subplot, box=box), dtype=np.float64).reshape(-1)[:2]
    panzoom = v.canvas.panzoom
    position = (ndc + np.asarray(panzoom.pan)) * np.asarray(panzoom._zoom_aspect())
    w, h = v.canvas.get_size()
    return ((position[0] + 1) * w / 2.0, (1 - position[1]) * h / 2.0)
