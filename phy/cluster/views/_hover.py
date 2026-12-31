"""The view and data point under the mouse cursor: the waveform of the point in a popup next to
the cursor, or the spike, cluster or view sent to the other views."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
from weakref import WeakMethod

import numpy as np
from phylib.utils import connect, emit, unconnect
from phylib.utils.geometry import get_non_overlapping_boxes

from phy.gui.qt import (
    QApplication,
    QColor,
    QEvent,
    QObject,
    QPainter,
    QPen,
    QPoint,
    QPointF,
    QPolygonF,
    Qt,
    QTimer,
    QWidget,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Waveform popup
# -----------------------------------------------------------------------------


def _qcolor(color, alpha=None):
    """Return a QColor from an RGBA tuple with values between 0 and 1."""
    r, g, b, a = (tuple(np.asarray(color, dtype=np.float64).ravel()[:4]) + (1.0,))[:4]
    a = a if alpha is None else alpha
    return QColor.fromRgbF(*(float(np.clip(v, 0, 1)) for v in (r, g, b, a)))


def _popup_layout(positions):
    """Return the centers `(n, 2)` and half size `(w, h)` of the channel boxes, in NDC.

    The boxes follow the probe geometry, like in the Waveform View. Channels that share one
    position, or a single channel, are stacked from top to bottom instead.

    """
    positions = np.asarray(positions, dtype=np.float64).reshape((-1, 2))
    n = len(positions)
    if n > 1 and len(np.unique(positions, axis=0)) == n:
        with np.errstate(all='ignore'):
            centers, size = get_non_overlapping_boxes(positions)
        centers = np.asarray(centers, dtype=np.float64)
        size = np.asarray(size, dtype=np.float64)
        if np.isfinite(centers).all() and np.isfinite(size).all() and (size > 0).all():
            return centers, size
    h = 1.0 / max(n, 1)
    centers = np.c_[np.zeros(n), 1 - h - 2 * h * np.arange(n)]
    return centers, np.array([0.95, 0.9 * h])


class WaveformPopup(QWidget):
    """A small window next to the mouse cursor that draws the waveforms of one data point.

    The channels are laid out following the probe geometry, like in the Waveform View, and
    share one amplitude scale. The window is a tool tip: it never takes the focus nor the mouse.

    """

    popup_size = (260, 240)
    margin = 6
    title_height = 18
    # At most this many channels, the first ones of the waveforms, which are the best ones.
    max_channels = 16
    # Distance in pixels between the mouse cursor and the popup.
    cursor_offset = 18
    background_color = (0.07, 0.07, 0.09, 0.94)
    axis_color = (0.4, 0.4, 0.4, 1.0)
    text_color = (1.0, 1.0, 1.0, 1.0)
    default_color = (1.0, 1.0, 1.0, 1.0)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.ToolTip | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.resize(*self.popup_size)
        self.title = ''
        self.data = None
        self.color = self.default_color
        self._alphas = ()
        self._centers = self._size = None
        self._scale = 1.0

    def set_waveforms(self, bunch, title='', color=None):
        """Set the waveforms to draw.

        `bunch` has `data`, an array `(n_samples, n_channels)` or `(n_traces, n_samples,
        n_channels)`, and `channel_positions`. Its optional `masks` `(n_traces, n_channels)`
        make the traces of the less important templates fainter.

        """
        data = np.asarray(bunch.data, dtype=np.float64)
        if data.ndim == 2:
            data = data[np.newaxis, ...]
        n_channels = min(data.shape[2], self.max_channels)
        data = data[..., :n_channels]
        positions = np.asarray(bunch.get('channel_positions', np.zeros((n_channels, 2))))
        self._centers, self._size = _popup_layout(positions[:n_channels])
        finite = data[np.isfinite(data)]
        self._scale = float(np.abs(finite).max()) if finite.size else 0.0
        self._scale = self._scale or 1.0
        masks = bunch.get('masks', None)
        if masks is not None and len(masks) == len(data):
            self._alphas = np.clip(np.asarray(masks, dtype=np.float64).max(axis=1), 0.25, 1)
        else:
            self._alphas = np.ones(len(data))
        self.data = data
        self.title = title
        self.color = self.default_color if color is None else color
        self.update()

    def show_at(self, global_pos):
        """Show the popup below and to the right of a global position, inside the screen."""
        x, y = global_pos.x() + self.cursor_offset, global_pos.y() + self.cursor_offset
        screen = QApplication.screenAt(global_pos) or QApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            if x + self.width() > area.right():
                x = global_pos.x() - self.cursor_offset - self.width()
            if y + self.height() > area.bottom():
                y = global_pos.y() - self.cursor_offset - self.height()
            x = max(x, area.left())
            y = max(y, area.top())
        self.move(QPoint(int(x), int(y)))
        if not self.isVisible():
            self.show()
        self.raise_()

    def _box_rect(self, index):
        """Return the pixel rectangle `(x0, y0, x1, y1)` of a channel box, y going down."""
        m = self.margin
        left, top = m, m + self.title_height
        width, height = self.width() - 2 * m, self.height() - top - m
        (cx, cy), (hw, hh) = self._centers[index], self._size
        x0 = left + (cx - hw + 1) * 0.5 * width
        x1 = left + (cx + hw + 1) * 0.5 * width
        y0 = top + (1 - (cy + hh)) * 0.5 * height
        y1 = top + (1 - (cy - hh)) * 0.5 * height
        return x0, y0, x1, y1

    def paintEvent(self, e):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.fillRect(self.rect(), _qcolor(self.background_color))
            painter.setPen(_qcolor(self.text_color))
            painter.drawText(
                self.margin,
                self.margin,
                self.width() - 2 * self.margin,
                self.title_height,
                Qt.AlignLeft | Qt.AlignVCenter,
                self.title,
            )
            if self.data is None or not self.data.size:
                return
            n_traces, n_samples, n_channels = self.data.shape
            t = np.linspace(0, 1, n_samples)
            axis_pen = QPen(_qcolor(self.axis_color))
            axis_pen.setWidthF(0.5)
            for c in range(n_channels):
                x0, y0, x1, y1 = self._box_rect(c)
                ym, hh = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
                painter.setPen(axis_pen)
                painter.drawLine(QPointF(x0, ym), QPointF(x1, ym))
                xs = x0 + t * (x1 - x0)
                # Draw the first trace, the main template, last so that it is on top.
                for i in reversed(range(n_traces)):
                    ys = ym - self.data[i, :, c] / self._scale * hh
                    ok = np.isfinite(ys)
                    if ok.sum() < 2:
                        continue
                    pen = QPen(_qcolor(self.color, alpha=float(self._alphas[i])))
                    pen.setWidthF(1.5 if i == 0 else 1.0)
                    painter.setPen(pen)
                    painter.drawPolyline(
                        QPolygonF([QPointF(x, y) for x, y in zip(xs[ok], ys[ok])])
                    )
        finally:
            painter.end()


# -----------------------------------------------------------------------------
# Hover mixin
# -----------------------------------------------------------------------------


class _CanvasEventFilter(QObject):
    """Call a method of a view on some events of its canvas.

    A view that is not referenced anymore can be deleted while its canvas is still shown. Python
    then deletes the attributes of the view and of this filter one by one, and the canvas sends a
    last event, as it is hidden, when only some of them are left. The view is over by then: it is
    referenced weakly, so that its method is not called.

    """

    # The filter may have lost its own attributes too.
    _callback = None

    def __init__(self, callback):
        super().__init__()
        self._callback = WeakMethod(callback)

    def _call(self, *args):
        callback = self._callback() if self._callback is not None else None
        if callback is not None:
            callback(*args)


class _HoverEventFilter(_CanvasEventFilter):
    """Call a method when the mouse leaves a canvas or acts on it."""

    _event_types = (
        QEvent.Leave,
        QEvent.MouseButtonPress,
        QEvent.MouseButtonDblClick,
        QEvent.Wheel,
        QEvent.KeyPress,
        QEvent.Hide,
    )

    def eventFilter(self, obj, event):
        if event.type() in self._event_types:
            self._call()
        return False


class _MouseOverFilter(_CanvasEventFilter):
    """Call a method with whether the mouse is over a canvas."""

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Enter, QEvent.MouseMove):
            self._call(True)
        elif event.type() in (QEvent.Leave, QEvent.Hide):
            self._call(False)
        return False


class HoverViewMixin:
    """Tell the GUI that the mouse is over the view.

    Once attached, the view emits `view_hovered` with the keyword arguments `hovered`, whether
    the mouse is over the view, and `cluster_id`, the cluster under the mouse cursor in a view
    that shows every cluster, or None in a view of the selected clusters. The GUI uses it to
    zoom the Trace View to the channels of these clusters.

    """

    # Whether the view is about the selected clusters. Otherwise, the view is hovered only from
    # the first cluster under the mouse cursor, which it gives to `_set_view_hovered()`.
    _hover_selected_clusters = True
    # `(hovered, cluster_id)` as last emitted.
    _view_hover = (False, None)

    def attach(self, gui):
        super().attach(gui)
        self._mouse_over_filter = _MouseOverFilter(self._on_mouse_over)
        self.canvas.installEventFilter(self._mouse_over_filter)

        @connect(event='close_view', sender=self)
        def on_close_view(view, gui):
            self._set_view_hovered(False)
            unconnect(on_close_view)

    def _on_mouse_over(self, hovered):
        if not hovered or (self._hover_selected_clusters and not self._closed):
            self._set_view_hovered(hovered)

    def _set_view_hovered(self, hovered, cluster_id=None):
        """Emit `view_hovered` if the view or cluster under the mouse cursor changed."""
        if (hovered, cluster_id) == self._view_hover:
            return
        self._view_hover = (hovered, cluster_id)
        emit('view_hovered', self, hovered=hovered, cluster_id=cluster_id)


class _HoverTargetMixin:
    """Find the data point under the mouse cursor. Views implement `_hover_target(pos)`."""

    # Distance in pixels beyond the edge of a marker within which the marker is hovered.
    hover_distance = 4
    # Seconds the mouse rests on a point before its waveform is loaded.
    hover_delay = 0.08

    def _hover_target(self, pos):
        """Return `(id, label, color)` for the data point at a mouse position, or None.

        To override.

        """
        return None

    def _hover_pixel_scale(self):
        """Return the number of pixels per NDC unit along x and y, with the current zoom."""
        w, h = self.canvas.get_size()
        panzoom = getattr(self.canvas, 'panzoom', None)
        zoom = np.asarray(panzoom._zoom_aspect(), dtype=np.float64) if panzoom else np.ones(2)
        return zoom * (0.5 * w, 0.5 * h)


class HoverSpikeMixin(_HoverTargetMixin):
    """Tell the other views of the GUI which spike is under the mouse cursor.

    The view implements `_hover_target(pos)`, which returns `(spike_id, label, color)` for the
    spike under a mouse position, or None, and calls `_update_spike_hover(e)` on mouse moves.
    Once the mouse rests on a spike for `hover_delay` seconds, the view emits `spike_hovered`
    with the keyword argument `spike_id`. When the mouse leaves the spike or the canvas, acts on
    the canvas, or the selection changes, it emits `spike_hovered` with `spike_id=None`. The GUI
    highlights the waveform of the hovered spike in the Waveform View, and the view can
    highlight the spike itself in `_on_own_spike_hovered()`. The
    `toggle_highlight_waveform_on_hover` action of the view menu switches this on or off; it is
    on by default.

    """

    # Default, before the user's saved choice.
    highlight_waveform_on_hover = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_attrs += ('highlight_waveform_on_hover',)
        # The spike sent to the other views, and the spike waiting for the mouse to rest on it.
        self._hovered_spike_id = None
        self._hover_pending = None
        self._hover_timer = None
        self._hover_filter = _HoverEventFilter(self._end_spike_hover)
        self.canvas.installEventFilter(self._hover_filter)

    def attach(self, gui):
        super().attach(gui)
        self.actions.add(
            self.toggle_highlight_waveform_on_hover,
            checkable=True,
            checked=self.highlight_waveform_on_hover,
            show_shortcut=False,
            icon='f245',
            tooltip='Highlight the spike under the mouse, and its waveform',
        )
        # Keep the toggle apart from the view's own actions that follow it.
        self.actions.separator()

        @connect(event='close_view', sender=self)
        def on_close_view(view, gui):
            self._end_spike_hover()
            unconnect(on_close_view)

    def toggle_highlight_waveform_on_hover(self, checked):
        """Highlight the spike under the mouse cursor, and its waveform in the Waveform View."""
        self.highlight_waveform_on_hover = bool(checked)
        if not checked:
            self._end_spike_hover()

    def on_select(self, *args, **kwargs):
        self._end_spike_hover()
        return super().on_select(*args, **kwargs)

    def _update_spike_hover(self, e):
        """Send the spike under the mouse cursor once the mouse rests on it, or stop sending
        it. Views call this from `on_mouse_move()`."""
        if not self.highlight_waveform_on_hover or self._closed:
            return
        target = self._hover_target(e.pos) if e.get('button', None) is None else None
        # A drag (pan, lasso) or no spike.
        if target is None:
            self._end_spike_hover()
            return
        spike_id = int(target[0])
        if spike_id == self._hovered_spike_id:
            # Back on the spike already sent, before the delay of another one.
            self._cancel_pending_hover()
            return
        if spike_id == self._hover_pending:
            return
        # The spike already sent stays highlighted until this one replaces it.
        self._hover_pending = spike_id
        if self.hover_delay <= 0:
            self._send_pending_hover()
            return
        if self._hover_timer is None:
            self._hover_timer = QTimer()
            self._hover_timer.setSingleShot(True)
            self._hover_timer.timeout.connect(self._send_pending_hover)
        self._hover_timer.start(int(1000 * self.hover_delay))

    def _cancel_pending_hover(self):
        self._hover_pending = None
        if self._hover_timer is not None:
            self._hover_timer.stop()

    def _send_pending_hover(self):
        """Send the spike the mouse rests on to the other views."""
        spike_id = self._hover_pending
        self._hover_pending = None
        if spike_id is None or self._closed or spike_id == self._hovered_spike_id:
            return
        self._hovered_spike_id = spike_id
        self._on_own_spike_hovered()
        emit('spike_hovered', self, spike_id=spike_id)

    def _end_spike_hover(self):
        """Stop sending the spike under the mouse cursor."""
        self._cancel_pending_hover()
        if self._hovered_spike_id is not None:
            self._hovered_spike_id = None
            self._on_own_spike_hovered()
            emit('spike_hovered', self, spike_id=None)

    def _on_own_spike_hovered(self):
        """Called when `_hovered_spike_id`, the spike sent to the other views, changes, so that
        the view can highlight it too. To override."""


class HoverWaveformMixin(_HoverTargetMixin):
    """Show the waveform of the data point under the mouse cursor in a popup.

    The view implements `_hover_target(pos)`, and the GUI sets `hover_waveform`, a function
    mapping the id that `_hover_target()` returns (a spike or a cluster) to a Bunch with the
    attributes `data`, `channel_ids`, `channel_positions` and optionally `channel_labels`,
    `cluster_id`, `label` and `masks`, or to None. The `toggle_waveform_on_hover` action of the
    view menu switches the popup on or off. It is off by default; a view sets
    `show_waveform_on_hover = True` to turn it on by default.

    """

    # Function mapping an id to the waveform shown in the popup, set by the GUI.
    hover_waveform = None
    # Default of the popup, before the user's saved choice.
    show_waveform_on_hover = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_attrs += ('show_waveform_on_hover',)
        self._hover_popup = None
        self._hover_key = None
        self._hover_pending = None
        self._hover_timer = None
        self._hover_filter = _HoverEventFilter(self.hide_hover_waveform)
        self.canvas.installEventFilter(self._hover_filter)

    def attach(self, gui):
        super().attach(gui)
        if self.hover_waveform is None:
            return
        self.actions.add(
            self.toggle_waveform_on_hover,
            checkable=True,
            checked=self.show_waveform_on_hover,
            show_shortcut=False,
            icon='f245+f83e',
            tooltip='Show the waveform of the point under the mouse',
        )
        # Keep the toggle apart from the view's own actions that follow it.
        self.actions.separator()

        @connect(event='close_view', sender=self)
        def on_close_view(view, gui):
            self.hide_hover_waveform()
            if self._hover_popup is not None:
                self._hover_popup.close()
                self._hover_popup.deleteLater()
                self._hover_popup = None
            unconnect(on_close_view)

    def toggle_waveform_on_hover(self, checked):
        """Show the waveform of the data point under the mouse cursor in a popup."""
        self.show_waveform_on_hover = bool(checked)
        if not checked:
            self.hide_hover_waveform()

    def on_select(self, *args, **kwargs):
        self.hide_hover_waveform()
        return super().on_select(*args, **kwargs)

    def _update_hover(self, e):
        """Show or hide the popup after a mouse move. Views call this from `on_mouse_move()`."""
        if not self.show_waveform_on_hover or self.hover_waveform is None or self._closed:
            return
        if e.get('button', None) is not None:
            # A drag: pan, lasso, or a split gesture.
            self.hide_hover_waveform()
            return
        target = self._hover_target(e.pos)
        if target is None:
            self.hide_hover_waveform()
            return
        key, label, color = target
        x, y = e.pos
        global_pos = self.canvas.mapToGlobal(QPoint(int(x), int(y)))
        popup = self._hover_popup
        if key == self._hover_key:
            if self._hover_pending is not None:
                self._hover_pending = (key, label, color, global_pos)
            elif popup is not None and popup.isVisible():
                popup.show_at(global_pos)
            return
        self.hide_hover_waveform()
        self._hover_key = key
        self._hover_pending = (key, label, color, global_pos)
        if self.hover_delay <= 0:
            self._show_pending_hover()
            return
        if self._hover_timer is None:
            self._hover_timer = QTimer()
            self._hover_timer.setSingleShot(True)
            self._hover_timer.timeout.connect(self._show_pending_hover)
        self._hover_timer.start(int(1000 * self.hover_delay))

    def _show_pending_hover(self):
        """Load the waveform of the hovered point and show it in the popup."""
        if self._hover_pending is None or self._closed:
            return
        key, label, color, global_pos = self._hover_pending
        self._hover_pending = None
        try:
            bunch = self.hover_waveform(key)
        except Exception as e:  # pragma: no cover
            logger.warning('Could not load the waveform of %s: %s', label, e)
            bunch = None
        if bunch is None or bunch.get('data', None) is None or not np.size(bunch.data):
            return
        title = [label]
        cluster_id = bunch.get('cluster_id', None)
        if cluster_id is not None and 'cluster' not in label:
            title.append(f'cluster {cluster_id}')
        if bunch.get('label', None):
            title.append(bunch.label)
        labels = bunch.get('channel_labels', None)
        channel_ids = bunch.get('channel_ids', None)
        if labels is not None and len(labels):
            title.append(f'ch {labels[0]}')
        elif channel_ids is not None and len(channel_ids):
            title.append(f'ch {channel_ids[0]}')
        if self._hover_popup is None:
            self._hover_popup = WaveformPopup(self.gui)
        self._hover_popup.set_waveforms(bunch, title=' · '.join(title), color=color)
        self._hover_popup.show_at(global_pos)

    def hide_hover_waveform(self):
        """Hide the waveform popup."""
        self._hover_key = None
        self._hover_pending = None
        if self._hover_timer is not None:
            self._hover_timer.stop()
        if self._hover_popup is not None and self._hover_popup.isVisible():
            self._hover_popup.hide()
