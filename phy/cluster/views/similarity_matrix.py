"""Similarity matrix view: the similarity between every pair of selected units, one matrix per
shank."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect
from PyQt5.QtCore import QRectF, QTimer
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from phy.gui.qt import QColor, QPainter, QPen, Qt, QWidget
from phy.utils.color import selected_cluster_color

from .base import ManualClusteringView

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Colors
# -----------------------------------------------------------------------------

# Anchors of the viridis colormap, from the lowest to the highest similarity.
_COLORMAP = np.array(
    [
        (68, 1, 84),
        (71, 44, 122),
        (59, 81, 139),
        (44, 113, 142),
        (33, 144, 141),
        (39, 173, 129),
        (92, 200, 99),
        (170, 220, 50),
        (253, 231, 37),
    ],
    dtype=np.float64,
)


def similarity_color(value, vmin=0.0, vmax=1.0):
    """Return the RGB color, between 0 and 255, of a similarity between `vmin` and `vmax`."""
    x = 0.0 if vmax <= vmin else (value - vmin) / (vmax - vmin)
    x = float(np.clip(x, 0, 1)) * (len(_COLORMAP) - 1)
    i = min(int(x), len(_COLORMAP) - 2)
    rgb = _COLORMAP[i] + (x - i) * (_COLORMAP[i + 1] - _COLORMAP[i])
    return tuple(int(round(c)) for c in rgb)


def similarity_label(name, capitalize=False):
    """Return the name of a similarity function as shown to the user."""
    if name == 'd_prime':
        return "d'"
    label = name.replace('_', ' ')
    return label.capitalize() if capitalize else label


def _text_color(rgb):
    r, g, b = rgb
    return QColor(0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 140 else QColor(255, 255, 255)


# -----------------------------------------------------------------------------
# Ordering
# -----------------------------------------------------------------------------


def similarity_order(values):
    """Return the indices of a similarity matrix in an order that puts similar items next to
    each other: the leaf order of their average linkage clustering.

    A pair's similarity is the mean of its two directions, or the one that has a value. A pair
    without a value counts as the least similar.

    """
    n = len(values)
    finite = np.isfinite(values)
    np.fill_diagonal(finite, False)
    if n < 3 or not finite.any():
        return list(range(n))
    forward = np.where(finite, values, values.T)
    backward = np.where(finite.T, values.T, forward)
    similarity = (forward + backward) / 2
    off_diagonal = similarity[~np.eye(n, dtype=bool)]
    low = off_diagonal[np.isfinite(off_diagonal)].min()
    similarity = np.where(np.isfinite(similarity), similarity, low)
    distance = similarity.max() - similarity
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method='average', optimal_ordering=True)
    order = [int(i) for i in leaves_list(tree)]
    # Either direction of the leaves is equivalent: keep the closest to the given order.
    return order if order[0] < order[-1] else order[::-1]


# -----------------------------------------------------------------------------
# Widget
# -----------------------------------------------------------------------------


class _MatrixCanvas(QWidget):
    """The widget drawing the matrices of a `SimilarityMatrixView`."""

    def __init__(self):
        super().__init__()
        self.view = None
        self.setMouseTracking(True)
        self.setMinimumSize(120, 120)

    def attach_events(self, view):
        self.view = view

    def paintEvent(self, e):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0))
        if self.view is not None:
            self.view._paint(painter)
        painter.end()

    def mouseMoveEvent(self, e):
        if self.view is not None:
            self.view._hover_at(e.x(), e.y())

    def mousePressEvent(self, e):
        if self.view is not None and e.button() == Qt.LeftButton:
            self.view._click_at(e.x(), e.y())

    def leaveEvent(self, e):
        if self.view is not None:
            self.view._set_hover(None)


# -----------------------------------------------------------------------------
# Similarity matrix view
# -----------------------------------------------------------------------------


class SimilarityMatrixView(ManualClusteringView):
    """A matrix of the similarities between all selected clusters, with one matrix per shank
    when the selected clusters are on several shanks.

    The cell of a row and a column shows the similarity of the cluster of the column to the
    cluster of the row, colored from the lowest to the highest similarity. A cell is empty when
    the similarity function does not give the pair a value.

    Hovering a cell, or the label of a row or column, emits `highlight_clusters` with the
    keyword argument `cluster_ids` to outline these clusters in the tables, then, once the mouse
    rests for `preview_delay` milliseconds, `preview_clusters` for the other views to show these
    clusters only. Leaving the cells emits both with no cluster.

    Clicking a cell that compares two clusters emits `request_select` with these two clusters,
    that of the row first, and the GUI selects them.

    The rows and columns of each matrix follow the selection order, or, with
    `sort_by_similarity`, an order that puts similar clusters next to each other.

    The view uses the similarity function of the similarity view until
    `next_similarity_metric()` or `previous_similarity_metric()` steps to another one, for this
    view only. Choosing the function of the similarity view makes the view follow it again.

    Constructor
    -----------

    similarities : function
        Maps a list of cluster ids to a `Bunch(values, name)`, `values` being an array of shape
        `(n_clusters, n_clusters)` with NaN where there is no value, and `name` the name of the
        similarity function. The Bunch can also have `shown`, an array of the same shape with the
        numbers to write in the cells instead of the similarities, which still give the colors
        and the order. To step through the metrics, the function must also accept the name of a
        similarity function as a keyword argument `name`.
    cluster_shank : function (optional)
        Maps a cluster id to the sortable key of its shank, `(probe, shank)` or `(shank,)`.
    similarity_names : function (optional)
        Returns the names of the similarity functions to step through.

    """

    _default_position = 'right'
    plot_canvas_class = _MatrixCanvas
    defer_hidden_updates = True

    # Number of pairs grows with the square of the number of clusters.
    max_matrix_clusters = 50

    # Rest of the mouse, in milliseconds, before the other views are redrawn.
    preview_delay = 120

    _margin = 6
    _title_height = 18
    _max_cell_size = 72
    # Smallest cell that shows its value, in pixels.
    _min_text_cell_size = 22

    sort_by_similarity = False

    default_shortcuts = {
        'next_similarity_metric': 'x',
        'previous_similarity_metric': 'shift+x',
    }

    def __init__(self, similarities=None, cluster_shank=None, similarity_names=None, **kwargs):
        super().__init__(**kwargs)
        self.state_attrs += ('sort_by_similarity',)
        self.similarities = similarities
        self.cluster_shank = cluster_shank
        self.similarity_names = similarity_names
        # Similarity function chosen in this view, or None to use that of the similarity view.
        self._metric = None
        self.matrices = []
        self.similarity_name = ''
        self._n_selected = 0
        self._vmin, self._vmax = 0.0, 1.0
        # (matrix index, row, column), a row or column of -1 being the labels.
        self._hover = None
        # Clusters last sent to the other views.
        self._previewed = []
        self._preview_timer = QTimer(self.canvas)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._emit_preview)

    # Data
    # -------------------------------------------------------------------------

    def _group_by_shank(self, cluster_ids):
        """Return `(title, indices)` for every shank of the clusters, in shank order."""
        if self.cluster_shank is None:
            return [('', list(range(len(cluster_ids))))]
        keys = [tuple(self.cluster_shank(cluster_id)) for cluster_id in cluster_ids]
        out = []
        for key in sorted(set(keys)):
            title = f'Shank {key[-1]}'
            if len(key) == 2:
                title = f'Probe {key[0]}, shank {key[1]}'
            out.append((title, [i for i, k in enumerate(keys) if k == key]))
        return out

    def _get_similarities(self, cluster_ids):
        if self._metric is None:
            return self.similarities(cluster_ids)
        return self.similarities(cluster_ids, name=self._metric)

    def _compute(self, cluster_ids):
        cluster_ids = [int(c) for c in cluster_ids]
        self._n_selected = len(cluster_ids)
        cluster_ids = cluster_ids[: self.max_matrix_clusters]
        colors = [
            selected_cluster_color(self.cluster_color_index(cluster_id, i))
            for i, cluster_id in enumerate(cluster_ids)
        ]
        matrices = []
        finite = []
        for title, indices in self._group_by_shank(cluster_ids):
            ids = [cluster_ids[i] for i in indices]
            b = self._get_similarities(ids)
            values = np.array(b.values, dtype=np.float64)
            shown = b.get('shown', None)
            shown = values if shown is None else np.array(shown, dtype=np.float64)
            assert values.shape == shown.shape == (len(ids), len(ids))
            self.similarity_name = b.name
            finite.extend(values[~np.eye(len(ids), dtype=bool) & np.isfinite(values)])
            order = list(range(len(ids)))
            if self.sort_by_similarity:
                order = similarity_order(values)
            matrices.append(
                Bunch(
                    title=title,
                    cluster_ids=[ids[i] for i in order],
                    values=values[np.ix_(order, order)],
                    shown=shown[np.ix_(order, order)],
                    colors=[colors[indices[i]] for i in order],
                )
            )
        # All matrices share one color scale, from 0 to 1 unless the values exceed it.
        self._vmin, self._vmax = 0.0, max([1.0, *finite])
        self.matrices = matrices

    def on_select(self, cluster_ids=None, **kwargs):
        self.cluster_ids = cluster_ids
        self._set_hover(None)
        # The views plot a new selection without a preview.
        self._previewed = []
        self._compute(cluster_ids or ())
        self.canvas.update()
        self.update_status()

    def plot(self, **kwargs):
        """Recompute the matrices of the selected clusters."""
        self.on_select(cluster_ids=list(self.cluster_ids or ()))

    # Similarity metric
    # -------------------------------------------------------------------------

    def _metric_names(self):
        return list(self.similarity_names()) if self.similarity_names is not None else []

    def _step_similarity_metric(self, step):
        names = self._metric_names()
        if not names:
            return
        current = self._get_similarities([]).name
        index = (names.index(current) + step) % len(names) if current in names else 0
        self._metric = self.similarity_name = names[index]
        logger.debug('Switch to similarity metric: %s.', self._metric)
        # A hidden view computes its matrices when it is shown.
        if not self._pending_selection:
            previous = self.hovered_cluster_ids
            self._compute(self.cluster_ids or ())
            self.canvas.update()
            # The mouse is still over the same cell, but sorting by another similarity may have
            # put other clusters there.
            cluster_ids = self.hovered_cluster_ids
            if cluster_ids != previous:
                emit('highlight_clusters', self, cluster_ids=cluster_ids)
                self._preview_timer.start(self.preview_delay)
        self.update_status()

    def next_similarity_metric(self):
        """Show the next similarity metric in this view, without changing the similarity view."""
        self._step_similarity_metric(+1)

    def previous_similarity_metric(self):
        """Show the previous similarity metric in this view, without changing the similarity
        view."""
        self._step_similarity_metric(-1)

    # Layout and drawing
    # -------------------------------------------------------------------------

    def _layout(self):
        """Return one `Bunch(x, y, label_width, label_height, cell)` per matrix: the position
        of its top left corner, the size of its labels and the size of its cells, in pixels."""
        n = len(self.matrices)
        if not n:
            return []
        width, height = self.canvas.width(), self.canvas.height()
        label_width, label_height = 40, 18
        n_max = max(len(m.cluster_ids) for m in self.matrices)

        # The number of matrices per row that gives the largest cells.
        def cell_size(n_cols):
            n_rows = -(-n // n_cols)
            w = width / n_cols - 2 * self._margin - label_width
            h = height / n_rows - 2 * self._margin - label_height - self._title_height
            return min(w, h) / n_max

        n_cols = max(range(1, n + 1), key=cell_size)
        n_rows = -(-n // n_cols)
        cell = max(2.0, min(float(self._max_cell_size), cell_size(n_cols)))
        return [
            Bunch(
                x=(k % n_cols) * width / n_cols + self._margin,
                y=(k // n_cols) * height / n_rows + self._margin,
                label_width=label_width,
                label_height=label_height,
                cell=cell,
            )
            for k in range(n)
        ]

    def cell_rect(self, matrix_index, row, col):
        """Return the rectangle of a cell, in pixels. A row or column of -1 is its labels."""
        b = self._layout()[matrix_index]
        x0 = b.x + b.label_width
        y0 = b.y + self._title_height + b.label_height
        x = b.x if col < 0 else x0 + col * b.cell
        y = y0 - b.label_height if row < 0 else y0 + row * b.cell
        w = b.label_width if col < 0 else b.cell
        h = b.label_height if row < 0 else b.cell
        return QRectF(x, y, w, h)

    def _draw_label(self, painter, rect, cluster_id, color, emphasized):
        rgb = tuple(int(255 * c) for c in color[:3])
        painter.fillRect(rect.adjusted(1, 1, -1, -1), QColor(*rgb))
        painter.setPen(_text_color(rgb))
        font = painter.font()
        font.setPixelSize(max(6, min(11, int(min(rect.width(), rect.height()) * 0.7))))
        font.setBold(emphasized)
        painter.setFont(font)
        painter.drawText(rect, Qt.AlignCenter, str(cluster_id))
        if emphasized:
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.drawRect(rect.adjusted(1, 1, -1, -1))

    def _paint(self, painter):
        if not self.matrices:
            painter.setPen(QColor(128, 128, 128))
            painter.drawText(self.canvas.rect(), Qt.AlignCenter, 'Select clusters to compare them')
            return
        for k, (matrix, layout) in enumerate(zip(self.matrices, self._layout())):
            hover = self._hover if self._hover and self._hover[0] == k else None
            n = len(matrix.cluster_ids)
            font = painter.font()
            font.setPixelSize(12)
            font.setBold(False)
            painter.setFont(font)
            painter.setPen(QColor(220, 220, 220))
            painter.drawText(
                QRectF(layout.x, layout.y, layout.label_width + n * layout.cell + 200, 16),
                Qt.AlignLeft | Qt.AlignVCenter,
                matrix.title,
            )
            for i, cluster_id in enumerate(matrix.cluster_ids):
                color = matrix.colors[i]
                for row, col in ((i, -1), (-1, i)):
                    emphasized = hover is not None and (hover[1] if col < 0 else hover[2]) == i
                    self._draw_label(
                        painter, self.cell_rect(k, row, col), cluster_id, color, emphasized
                    )
            font.setPixelSize(max(7, min(13, int(layout.cell * 0.3))))
            font.setBold(False)
            painter.setFont(font)
            for i in range(n):
                for j in range(n):
                    self._draw_cell(
                        painter,
                        matrix.values[i, j],
                        matrix.shown[i, j],
                        i == j,
                        self.cell_rect(k, i, j),
                    )
            if hover is not None and hover[1] >= 0 and hover[2] >= 0:
                painter.setPen(QPen(QColor(255, 255, 255), 2))
                painter.drawRect(self.cell_rect(k, hover[1], hover[2]).adjusted(1, 1, -1, -1))

    def _draw_cell(self, painter, value, shown, diagonal, rect):
        inner = rect.adjusted(0.5, 0.5, -0.5, -0.5)
        if diagonal or not np.isfinite(value):
            painter.fillRect(inner, QColor(64, 64, 64) if diagonal else QColor(24, 24, 24))
            return
        rgb = similarity_color(value, self._vmin, self._vmax)
        painter.fillRect(inner, QColor(*rgb))
        if rect.width() >= self._min_text_cell_size:
            painter.setPen(_text_color(rgb))
            # Values of 10 and more, such as a large d′, have one decimal to fit in the cell.
            text = f'{shown:.2f}' if abs(shown) < 9.995 else f'{shown:.1f}'
            painter.drawText(rect, Qt.AlignCenter, text)

    # Hover
    # -------------------------------------------------------------------------

    def _cell_at(self, x, y):
        """Return `(matrix index, row, column)` at a position in pixels, or None."""
        for k, (matrix, b) in enumerate(zip(self.matrices, self._layout())):
            col = int(np.floor((x - b.x - b.label_width) / b.cell))
            row = int(np.floor((y - b.y - self._title_height - b.label_height) / b.cell))
            n = len(matrix.cluster_ids)
            # The labels, left of the first column and above the first row.
            if b.x <= x < b.x + b.label_width:
                col = -1
            if b.y + self._title_height <= y < b.y + self._title_height + b.label_height:
                row = -1
            if -1 <= row < n and -1 <= col < n and (row, col) != (-1, -1):
                if (col == -1 and x < b.x) or (row == -1 and y < b.y + self._title_height):
                    continue
                return k, row, col
        return None

    def _hover_at(self, x, y):
        self._set_hover(self._cell_at(x, y))

    def _click_at(self, x, y):
        """Select the two clusters of the cell at a position. The labels and the diagonal do
        nothing."""
        cell = self._cell_at(x, y)
        if cell is None:
            return
        k, row, col = cell
        if min(row, col) < 0 or row == col:
            return
        ids = self.matrices[k].cluster_ids
        emit('request_select', self, [ids[row], ids[col]])

    @property
    def hovered_cluster_ids(self):
        """The clusters of the hovered cell or label."""
        if self._hover is None:
            return []
        k, row, col = self._hover
        ids = self.matrices[k].cluster_ids
        return list(dict.fromkeys(ids[i] for i in (row, col) if i >= 0))

    def _set_hover(self, hover):
        if hover == self._hover:
            return
        previous = self.hovered_cluster_ids
        self._hover = hover
        cluster_ids = self.hovered_cluster_ids
        self.canvas.update()
        self.update_status()
        if cluster_ids != previous:
            emit('highlight_clusters', self, cluster_ids=cluster_ids)
            self._preview_timer.start(self.preview_delay)

    def _emit_preview(self):
        self._preview_timer.stop()
        cluster_ids = self.hovered_cluster_ids
        if cluster_ids != self._previewed:
            self._previewed = cluster_ids
            emit('preview_clusters', self, cluster_ids=cluster_ids)

    def preview_clusters(self, cluster_ids=()):
        """The matrices always show the whole selection."""

    @property
    def status(self):
        name = similarity_label(self.similarity_name)
        if self._hover is not None and min(self._hover[1:]) >= 0:
            k, row, col = self._hover
            matrix = self.matrices[k]
            a, b = matrix.cluster_ids[row], matrix.cluster_ids[col]
            value = matrix.shown[row, col]
            text = 'no value' if not np.isfinite(value) else f'{value:.3f}'
            return f'{a} vs {b}: {text} ({name})' if row != col else f'cluster {a}'
        names = self._metric_names()
        if len(names) > 1 and self.similarity_name in names:
            name += f' ({names.index(self.similarity_name) + 1}/{len(names)})'
        if self._n_selected > self.max_matrix_clusters:
            name += f' (first {self.max_matrix_clusters} of {self._n_selected} clusters)'
        return name

    def toggle_sort_by_similarity(self, checked):
        """Order the matrices by similarity, or else by selection order."""
        self.sort_by_similarity = checked
        if self.cluster_ids:
            self.plot()

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)

        self.actions.add(
            self.toggle_sort_by_similarity,
            checkable=True,
            checked=self.sort_by_similarity,
            show_shortcut=False,
            icon='f160',
            tooltip='Put similar clusters next to each other',
        )

        if self.similarity_names is not None:
            self.actions.add(self.next_similarity_metric, set_busy=True)
            self.actions.add(self.previous_similarity_metric, set_busy=True)
            # The title bar places its buttons from right to left.
            for name, icon in (
                ('next_similarity_metric', 'f054'),
                ('previous_similarity_metric', 'f053'),
            ):
                action = self.actions.get(name)
                button = self.dock.add_button(
                    callback=lambda checked, action=action: action.trigger(), name=name, icon=icon
                )
                shortcut = self.shortcuts.get(name)
                label = f'Show the {name.replace("_", " ")} in this view'
                button.setToolTip(f'{label} ({shortcut})' if shortcut else label)

        @connect(event='similarity_changed')
        def on_similarity_changed(sender):
            self._metric = None
            if self.cluster_ids and not self._closed:
                self.plot()

        @connect(sender=self.dock)
        def on_close_dock_widget(sender):
            # The other views must not stay highlighted after the view is closed.
            self._set_hover(None)
            self._emit_preview()
            unconnect(on_similarity_changed)
            unconnect(on_close_dock_widget)
