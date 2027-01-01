"""Qt utilities."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
import os
import os.path as op
import sys
import textwrap
import traceback
from contextlib import contextmanager
from datetime import datetime
from functools import partial, wraps
from pathlib import Path
from timeit import default_timer

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# PyQt import
# -----------------------------------------------------------------------------

# BUG FIX on Ubuntu, otherwise the canvas is all black:
# https://riverbankcomputing.com/pipermail/pyqt/2014-January/033681.html
from OpenGL import GL  # noqa

from PyQt5.QtCore import (
    Qt,
    QByteArray,
    QMetaObject,
    QAbstractTableModel,
    QObject,  # noqa
    QVariant,
    QEventLoop,
    QPoint,
    QPointF,
    QTimer,
    QThreadPool,
    QRunnable,
    pyqtSignal,
    pyqtSlot,
    QSize,
    QEvent,
    QCoreApplication,
    QModelIndex,
    QMimeData,
    QItemSelection,
    QItemSelectionModel,
    QSortFilterProxyModel,
    qInstallMessageHandler,
)
from PyQt5.QtGui import (  # noqa
    QBrush,
    QCursor,
    QKeySequence,
    QIcon,
    QColor,
    QPalette,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QGuiApplication,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QDrag,
    QWindow,
    QOpenGLContext,
    QOpenGLWindow as _QOpenGLWindow,
)
from PyQt5.QtWidgets import (  # noqa
    QAction,
    QActionGroup,
    QAbstractItemView,
    QHeaderView,
    QStatusBar,
    QMainWindow,
    QDockWidget,
    QDialog,
    QDialogButtonBox,
    QToolBar,
    QToolButton,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QGridLayout,
    QScrollArea,
    QSizePolicy,
    QPushButton,
    QLabel,
    QCheckBox,
    QComboBox,
    QPlainTextEdit,
    QLineEdit,
    QSlider,
    QSpinBox,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QDoubleSpinBox,
    QFrame,
    QMessageBox,
    QApplication,
    QMenu,
    QMenuBar,
    QInputDialog,
    QOpenGLWidget,
    QProgressDialog,
    QStyle,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
)


if os.environ.get('QT_QPA_PLATFORM') == 'offscreen':

    class QOpenGLWindow(QWidget):
        """Use a lightweight QWidget-backed compatibility surface in headless mode.

        Qt's offscreen platform plugin can segfault when native OpenGL surfaces try to create
        or use a context on macOS. Headless tests only need widget/event semantics, so the
        compatibility canvas intentionally avoids calling `initializeGL()` and `paintGL()`.
        """

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Like a window, receive the mouse moves without a pressed button.
            self.setMouseTracking(True)

        def grabFramebuffer(self):
            return self.grab()


else:
    QOpenGLWindow = _QOpenGLWindow

# Enable high DPI support.
# BUG: uncommenting this create scaling bugs on high DPI screens
# on Ubuntu.
# QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)


# -----------------------------------------------------------------------------
# Testing functions: mock dialogs in automated tests
# -----------------------------------------------------------------------------

_MOCK = None


def mockable(f):
    """Wrap interactive Qt functions that should be mockable in the testing suite."""

    @wraps(f)
    def wrapped(*args, **kwargs):
        if _MOCK is not None:
            return _MOCK
        return f(*args, **kwargs)

    return wrapped


@contextmanager
def mock_dialogs(result):
    """A context manager such that all mockable functions called inside just return some output
    instead of prompting a dialog.

    **Important: the returned result should not be None.**

    """
    assert result is not None
    globals()['_MOCK'] = result
    yield
    globals()['_MOCK'] = None


# -----------------------------------------------------------------------------
# Qt app
# -----------------------------------------------------------------------------

# Global variable with the current Qt application.
QT_APP = None


def create_app():
    """Create a Qt application."""
    global QT_APP
    QT_APP = QApplication.instance()
    if QT_APP is None:  # pragma: no cover
        QT_APP = QApplication(sys.argv)
    return QT_APP


def require_qt(func):
    """Function decorator to specify that a function requires a Qt application.

    Use this decorator to specify that a function needs a running
    Qt application before it can run. An error is raised if that is not
    the case.

    """

    @wraps(func)
    def wrapped(*args, **kwargs):
        if not QApplication.instance():  # pragma: no cover
            logger.warning('Creating a Qt application.')
            create_app()
        return func(*args, **kwargs)

    return wrapped


@require_qt
def run_app():  # pragma: no cover
    """Run the Qt application."""
    global QT_APP
    return QT_APP.exit(QT_APP.exec_())


# -----------------------------------------------------------------------------
# Internal utility functions
# -----------------------------------------------------------------------------


@mockable
def _button_enum_from_name(name):
    return getattr(QMessageBox, name.capitalize())


@mockable
def _button_name_from_enum(enum):
    names = dir(QMessageBox)
    for name in names:
        if getattr(QMessageBox, name) == enum:
            return name.lower()


@contextmanager
def _wait_signal(signal, timeout=None):
    """Block loop until signal emitted, or timeout (ms) elapses."""
    # http://jdreaver.com/posts/2014-07-03-waiting-for-signals-pyside-pyqt.html
    loop = QEventLoop()
    signal.connect(loop.quit)

    yield

    if timeout is not None:
        QTimer.singleShot(timeout, loop.quit)  # pragma: no cover
    loop.exec_()


_DEFAULT_TIMEOUT = 5  # in seconds


def _block(until_true, timeout=None):
    """Block until the given function returns True. There is a timeout of a couple of seconds."""
    if until_true():
        return
    t0 = default_timer()
    timeout = timeout or _DEFAULT_TIMEOUT

    while not until_true() and (default_timer() - t0 < timeout):
        app = QApplication.instance()
        app.processEvents(QEventLoop.AllEvents, int(timeout * 1000))
    if not until_true():
        logger.error('Timeout in _block().')
        # NOTE: make sure we remove any busy cursor.
        app.restoreOverrideCursor()
        app.restoreOverrideCursor()
        raise RuntimeError('Timeout in _block().')


def _wait(ms):
    """Wait for a given number of milliseconds, without blocking the GUI."""
    from PyQt5 import QtTest

    QtTest.QTest.qWait(ms)


def _debug_trace():  # pragma: no cover
    """Set a tracepoint in the Python debugger that works with Qt."""
    from pdb import set_trace

    from PyQt5.QtCore import pyqtRemoveInputHook

    pyqtRemoveInputHook()
    set_trace()


_FONTS = {}


def _load_font(name, size=8):
    """Load a TTF font."""
    if name in _FONTS:
        return _FONTS[name]
    font_id = QFontDatabase.addApplicationFont(str(_static_abs_path(name)))
    font_db = QFontDatabase()
    font_families = QFontDatabase.applicationFontFamilies(font_id)
    if font_families:
        font = font_db.font(font_families[0], None, size)
    else:
        font = QApplication.font()
        font.setPointSize(size)
        logger.warning("Failed to load font '%s', using system default '%s'.", name, font.family())
    _FONTS[name] = font
    return font


# -----------------------------------------------------------------------------
# Public functions
# -----------------------------------------------------------------------------


@mockable
def prompt(message, buttons=('yes', 'no'), title='Question'):
    """Display a dialog with several buttons to confirm or cancel an action.

    Parameters
    ----------

    message : str
        Dialog message.
    buttons : tuple
        Name of the standard buttons to show in the prompt: yes, no, ok, cancel, close, etc.
        See the full list at https://doc.qt.io/qt-5/qmessagebox.html#StandardButton-enum
    title : str
        Dialog title.

    """
    buttons = [(button, _button_enum_from_name(button)) for button in buttons]
    arg_buttons = 0
    for _, button in buttons:
        arg_buttons |= button
    box = QMessageBox()
    box.setWindowTitle(title)
    box.setText(message)
    box.setStandardButtons(arg_buttons)
    box.setDefaultButton(buttons[0][1])
    return box


@mockable
def message_box(message, title='Message', level=None):  # pragma: no cover
    """Display a message box.

    Parameters
    ----------
    message : str
    title : str
    level : str
        information, warning, or critical

    """
    getattr(QMessageBox, level, 'information')(None, title, message)


class QtDialogLogger(logging.Handler):
    """Display a message box for all errors."""

    def emit(self, record):  # pragma: no cover
        msg = self.format(record)
        message_box(msg, title='An error has occurred', level='critical')


@mockable
def input_dialog(title, sentence, text=None):  # pragma: no cover
    """Display a dialog with a text box.

    Parameters
    ----------

    title : str
        Title of the dialog.
    sentence : str
        Message of the dialog.
    text : str
        Default text in the text box.

    """
    return QInputDialog.getText(None, title, sentence, text=text)


@mockable
def show_box(box):  # pragma: no cover
    """Display a dialog."""
    return _button_name_from_enum(box.exec_())


def set_busy(busy):
    """Set a busy or normal cursor in a Qt application."""
    app = create_app()
    if busy:
        app.setOverrideCursor(Qt.WaitCursor)
    else:
        app.restoreOverrideCursor()
        app.restoreOverrideCursor()


@contextmanager
def busy_cursor(activate=True):
    """Context manager displaying a busy cursor during a long command."""
    if not activate:
        yield
    else:
        set_busy(True)
        try:
            yield
        finally:
            set_busy(False)


def screenshot_default_path(widget, dir=None):
    """Return a default path for the screenshot of a widget."""
    from phylib.utils._misc import phy_config_dir

    date = datetime.now().strftime('%Y%m%d%H%M%S')
    name = f'phy_screenshot_{date}_{widget.__class__.__name__}.png'
    path = (Path(dir) if dir else phy_config_dir() / 'screenshots') / name
    path.parent.mkdir(exist_ok=True, parents=True)
    return path


def screenshot(widget, path=None, dir=None):
    """Save a screenshot of a Qt widget to a PNG file.

    By default, the screenshots are saved in `~/.phy/screenshots/`.

    Parameters
    ----------

    widget : Qt widget
        Any widget to capture (including OpenGL widgets).
    path : str or Path
        Path to the PNG file.

    """
    path = path or screenshot_default_path(widget, dir=dir)
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if isinstance(widget, QOpenGLWindow):
        # Special call for OpenGL widgets.
        widget.grabFramebuffer().save(str(path))
    else:
        # Generic call for regular Qt widgets.
        widget.grab().save(str(path))
    logger.info('Saved screenshot to %s.', path)
    return path


@require_qt
def screen_size():
    """Return the screen size as a tuple (width, height)."""
    screen = QGuiApplication.primaryScreen()
    geometry = screen.geometry()
    return (geometry.width(), geometry.height())


@require_qt
def is_high_dpi():
    """Return whether the screen has a high density.

    Note: currently, this only returns whether the screen width is greater than an arbitrary
    value chosen at 3000.

    """
    return screen_size()[0] > 3000


def _wrap_tooltip(text, width=80):
    """Break the long lines of a tooltip: Qt wraps rich text, but shows every line of a plain
    text on one line of the screen, however long."""
    if not text or Qt.mightBeRichText(text):
        return text
    return '\n'.join(
        textwrap.fill(line, width, break_long_words=False, break_on_hyphens=False)
        for line in text.split('\n')
    )


def _get_icon(icon, size=64, color='black'):
    """Get a QIcon from a font-awesome icon's hexadecimal code. Cache the PNG in the phy repo,
    to be staged under version control so that users don't need to install PIL."""
    hex_icon = chr(int(icon, 16))
    # from https://github.com/Pythonity/icon-font-to-png/blob/master/icon_font_to_png/icon_font.py
    static_dir = op.join(op.dirname(op.abspath(__file__)), 'static/icons/')
    ttf_file = op.abspath(op.join(static_dir, '../fa-solid-900.ttf'))
    output_path = op.join(static_dir, f'{icon}.png')

    if not op.exists(output_path):  # pragma: no cover
        # Ideally, this should only run on the developer's machine.
        logger.debug('Saving icon `%s` using the PIL library.', output_path)
        from PIL import Image, ImageDraw, ImageFont

        org_size = size
        size = max(150, size)

        image = Image.new('RGBA', (size, size), color=(0, 0, 0, 0))
        draw = ImageDraw.Draw(image)

        font = ImageFont.truetype(ttf_file, int(size))
        left, top, right, bottom = draw.textbbox((0, 0), hex_icon, font=font)
        width, height = right - left, bottom - top

        draw.text(
            (float(size - width) / 2, float(size - height) / 2),
            hex_icon,
            font=font,
            fill=color,
        )

        # Get bounding box
        bbox = image.getbbox()

        # Create an alpha mask
        image_mask = Image.new('L', (size, size), 0)
        draw_mask = ImageDraw.Draw(image_mask)

        # Draw the icon on the mask
        draw_mask.text(
            (float(size - width) / 2, float(size - height) / 2),
            hex_icon,
            font=font,
            fill=255,
        )

        # Create a solid color image and apply the mask
        icon_image = Image.new('RGBA', (size, size), color)
        icon_image.putalpha(image_mask)

        if bbox:
            icon_image = icon_image.crop(bbox)

        border_w = int((size - (bbox[2] - bbox[0])) / 2)
        border_h = int((size - (bbox[3] - bbox[1])) / 2)

        # Create output image
        out_image = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        out_image.paste(icon_image, (border_w, border_h))

        # If necessary, scale the image to the target size
        if org_size != size:
            resampling = getattr(Image, 'Resampling', Image)
            out_image = out_image.resize((org_size, org_size), resampling.LANCZOS)

        # Save file
        os.makedirs(op.dirname(output_path), exist_ok=True)
        out_image.save(output_path)

    assert op.exists(output_path)
    return QIcon(output_path)


# -----------------------------------------------------------------------------
# Widgets
# -----------------------------------------------------------------------------


def _static_abs_path(rel_path):
    """Return the absolute path of a static file saved in this repository."""
    return Path(__file__).parent / 'static' / rel_path


# -----------------------------------------------------------------------------
# Threading
# -----------------------------------------------------------------------------


class WorkerSignals(QObject):
    """Object holding some signals for the workers."""

    finished = pyqtSignal()
    error = pyqtSignal(tuple)
    result = pyqtSignal(object)


def thread_pool():
    """Return a QThreadPool instance that can `start()` Worker instances for multithreading.

    Example
    -------

    ```python
    w = Worker(print, "hello world")
    thread_pool().start(w)
    ```

    """
    return QThreadPool.globalInstance()


class Worker(QRunnable):
    """A task (just a Python function) running in the thread pool.

    Constructor
    -----------

    fn : function
    *args : function positional arguments
    **kwargs : function keyword arguments

    """

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    @pyqtSlot()
    def run(self):  # pragma: no cover
        """Run the task in a background thread. Should not be called directly unless you want
        to bypass the thread pool."""
        # Bug with coverage, which doesn't recognize these lines as
        # called when they are called from a different thread.
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception:
            traceback.print_exc()
            exctype, value = sys.exc_info()[:2]
            self.signals.error.emit((exctype, value, traceback.format_exc()))
        else:
            self.signals.result.emit(result)
        finally:
            self.signals.finished.emit()


class TaskCancelledError(Exception):
    """Raised in a task of `LatestTask` when its result is not needed any more."""


class LatestTask:
    """Run functions on the thread pool, one at a time, and give the result of the last one.

    Submitting a function cancels the previous one: its result is dropped, and it stops at its
    next call of `check()`. A function that waits for its turn is replaced. The results are
    given on the thread that submitted the functions, the GUI thread, and never after
    `cancel()`.

    The functions run on another thread: they must work on data that nothing else changes, such
    as a copy, and must not use any Qt object.

    Constructor
    -----------

    enable_threading : bool
        If False, `submit()` runs the function at once, and gives its result before it returns.

    """

    def __init__(self, enable_threading=True):
        self.enable_threading = enable_threading
        # The number of the last task: a task with another number is cancelled.
        self._token = 0
        self._is_busy = False
        # The running worker, kept until its signals are received, and the task that waits.
        self._worker = None
        self._next = None

    @property
    def is_busy(self):
        """Whether a result is expected."""
        return self._is_busy

    def submit(self, fn, on_result, on_error=None):
        """Run `fn(check)`, then `on_result(result)`, or `on_error(exception)` if it fails.

        A long function should call `check()`, without argument, between its steps: it raises
        `TaskCancelledError` when the result is not needed any more.

        """
        self.cancel()
        self._is_busy = True
        self._next = (self._token, fn, on_result, on_error)
        if self._worker is None:
            self._start()

    def cancel(self):
        """Drop the result of the last function submitted, if it was not given yet."""
        self._token += 1
        self._is_busy = False
        self._next = None

    def _start(self):
        token, fn, on_result, on_error = self._next
        self._next = None

        def check():
            if token != self._token:
                raise TaskCancelledError()

        def run():
            # The exceptions are returned: a cancelled task is not an error to print.
            try:
                check()
                return fn(check), None
            except TaskCancelledError:
                return None, None
            except Exception as e:
                logger.debug('Background task failed.', exc_info=True)
                return None, e

        def done(out):
            if token != self._token:
                return
            self._is_busy = False
            result, error = out
            if error is None:
                on_result(result)
            elif on_error is not None:
                on_error(error)
            else:
                logger.error('Background task failed: %s', error)

        if not self.enable_threading:
            done(run())
            return

        def finished():
            self._worker = None
            if self._next is not None:
                self._start()

        self._worker = Worker(run)
        self._worker.signals.result.connect(done)
        self._worker.signals.finished.connect(finished)
        thread_pool().start(self._worker)


class Debouncer:
    """Debouncer to work in a Qt application.

    Jobs are submitted at given times. They are executed immediately if the
    delay since the last submission is greater than some threshold. Otherwise, execution
    is delayed until the delay since the last submission is greater than the threshold.
    During the waiting time, all submitted jobs erase previous jobs in the queue, so
    only the last jobs are taken into account.

    This is used when multiple row selections are done in an HTML table, and each row
    selection is taking a perceptible time to finish.

    Constructor
    -----------

    delay : int
        The minimal delay between the execution of two successive actions.

    Example
    -------

    ```python
    d = Debouncer(delay=250)
    for i in range(10):
        d.submit(print, "hello world", i)
    d.trigger()  # show "hello world 0" and "hello world 9" after a delay

    ```

    """

    _log_level = 5
    delay = 500

    def __init__(self, delay=None, parent=None):
        # Minimum delay between job executions, in ms. Check explicitly for None so callers
        # can disable the delay with ``delay=0``.
        self.delay = self.delay if delay is None else delay
        self._last_submission_time = 0
        self.is_waiting = False  # whether we're already waiting for the end of the interactions
        self.pending_functions = {}  # assign keys to pending functions.
        self._timer = QTimer(parent)
        self._timer.timeout.connect(self._timer_callback)

    def _elapsed_enough(self):
        """Return whether the elapsed time since the last submission is greater
        than the threshold."""
        return default_timer() - self._last_submission_time > self.delay * 0.001

    def _timer_callback(self):
        """Callback for the timer."""
        if self._elapsed_enough():
            logger.log(self._log_level, 'Stop waiting and triggering.')
            self._timer.stop()
            self.trigger()

    def submit(self, f, *args, key=None, **kwargs):
        """Submit a function call. Execute immediately if the delay since the last submission
        is higher than the threshold, or wait until executing it otherwiser."""
        self.pending_functions[key] = (f, args, kwargs)
        if self._elapsed_enough():
            logger.log(self._log_level, 'Triggering action immediately.')
            # Trigger the action immediately if the delay since the last submission is greater
            # than the threshold.
            self.trigger()
        else:
            logger.log(self._log_level, 'Waiting...')
            # Otherwise, we start the timer.
            if not self._timer.isActive():
                self._timer.start(25)
        self._last_submission_time = default_timer()

    def trigger(self):
        """Execute the pending actions."""
        self.flush()

    @property
    def has_pending(self):
        """Whether at least one submitted action has not run yet."""
        return any(item is not None for item in self.pending_functions.values())

    def flush(self):
        """Synchronously execute all pending actions."""
        self._timer.stop()
        # Clear the live queue before invoking callbacks. A callback may submit another action,
        # including one with the same key, and that new action must remain pending.
        pending_functions = self.pending_functions
        self.pending_functions = {}
        for item in pending_functions.values():
            if item is None:
                continue
            f, args, kwargs = item
            logger.log(self._log_level, 'Trigger %s.', f.__name__)
            f(*args, **kwargs)

    def stop_waiting(self, delay=0.1):
        """Stop waiting and force the pending actions to execute (almost) immediately."""
        # The trigger will occur in `delay` seconds.
        self._last_submission_time = default_timer() - (self.delay * 0.001 - delay)


class AsyncCaller:
    """Call a Python function after a delay."""

    def __init__(self, delay=10):
        self._delay = delay
        self._timer = None

    def _create_timer(self, f):
        self._timer = QTimer()
        self._timer.timeout.connect(f)
        self._timer.setSingleShot(True)

    def set(self, f):
        """Call a function after a delay, unless another function is set in the meantime."""
        self.stop()
        self._create_timer(f)
        self.start()

    def start(self):
        """Start the timer and call the function after a delay."""
        if self._timer:
            self._timer.start(self._delay)

    def stop(self):
        """Stop the current timer if there is one and cancel the async call."""
        if self._timer:
            self._timer.stop()
            self._timer.deleteLater()
