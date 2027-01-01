"""Shared application resource helpers."""

import locale
import logging
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)


def _label_file_error(name, values):
    """Return why a label can never be written to `cluster_<name>.tsv`, or None.

    Unlike a file that another program uses, saving again does not help: such a label must not
    prevent the clusters and the other labels from being saved.

    """
    forbidden = r'[<>:"|?*\x00-\x1f]' if os.name == 'nt' else r'\x00'
    # phylib first writes `.cluster_<name>.tsv.<32 characters>.tmp`, and a file name has at most
    # 255 characters or bytes.
    size = len(name) if os.name == 'nt' else len(name.encode('utf8', 'replace'))
    if re.search(forbidden, name) or size > 200:
        return 'its name cannot be used in the name of a file'
    # phylib writes the text files in the default encoding, which is not UTF-8 on Windows.
    encoding = locale.getpreferredencoding(False)
    try:
        for text in (name, *values.values()):
            if isinstance(text, str):
                text.encode(encoding)
    except UnicodeError:
        return f'it has characters that do not exist in the encoding {encoding}'
    return None


def _file_signature(path):
    """Return what changes when a file is written or replaced, None without this file."""
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


@contextmanager
def _restore_files_on_error(paths, backup_dir):
    """Give files back their contents when the code that writes them fails.

    Some files of a set cannot be written when another program, such as a spreadsheet, uses them
    on Windows. Without this, the files written before the failure would not go with the others.

    Parameters
    ----------

    paths : list of Path
        Files that the code may write, whether or not they exist.
    backup_dir : Path
        A directory on the same disk, for the copies of the files.

    """
    backup_dir = Path(backup_dir)
    # The user may have deleted the cache during the session.
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(tempfile.mkdtemp(prefix='save_', dir=backup_dir))
    is_restored = True
    try:
        before = {path: _file_signature(path) for path in paths}
        # Files of different directories can have the same name.
        backups = {path: backup_dir / f'{i}_{path.name}' for i, path in enumerate(before)}
        for path, signature in before.items():
            if signature is not None:
                shutil.copy2(path, backups[path])
        try:
            yield
        except BaseException:
            for path, signature in before.items():
                try:
                    if _file_signature(path) == signature:
                        continue
                    if signature is None:
                        path.unlink()
                    else:
                        os.replace(backups[path], path)
                except OSError as e:
                    is_restored = False
                    logger.error(
                        'Could not restore %s: %s. Its previous version is %s.',
                        path,
                        e,
                        backups[path],
                    )
            raise
    finally:
        if is_restored:
            shutil.rmtree(backup_dir, ignore_errors=True)


def _close_trace_reader(traces):
    """Close a phylib trace reader, including readers without a public close method."""
    if traces is None:
        return

    close = getattr(traces, 'close', None)
    if callable(close):
        close()
        return

    arrays = list(getattr(traces, '_mmaps', ()))
    arr = getattr(traces, 'arr', None)
    if arr is not None:
        arrays.append(arr)
    for arr in arrays:
        mmap = getattr(arr, '_mmap', None)
        if mmap is not None and not mmap.closed:
            mmap.close()

    reader = getattr(traces, 'reader', None)
    close = getattr(reader, 'close', None)
    if callable(close):
        close()


class _TraceNavigationPrefetch:
    """Translate explicit view navigation into one shared reader's finite lookahead hint."""

    def __init__(self, reader):
        self.reader = reader
        self.available = all(
            callable(getattr(reader, method, None)) for method in ('prefetch', 'cancel_prefetch')
        )
        self._views = {}
        self._guis = {}
        self._owner = None
        self._direction = None
        self._navigation = None

    def _release(self, view):
        if self._owner is view:
            self.reader.cancel_prefetch()
            self._owner = self._direction = None
        if self._navigation is not None and self._navigation[0] is view:
            self._navigation = None

    def register(self, view):
        from phylib.utils import connect

        view._prefetch_available = self.available
        if not self.available:
            return
        self._views[view] = {'gui': None, 'visibility': None, 'callbacks': []}

        @connect(sender=view)
        def on_trace_navigation(sender, interval, direction, phase, serial):
            self._navigate(view, interval, direction, phase, serial)

        @connect(sender=view)
        def on_trace_prefetch_changed(sender, enabled):
            if not enabled:
                self._release(view)

        @connect(sender=view)
        def on_close_view(sender, gui):
            self.remove(view)

        @connect(sender=view)
        def on_view_attached(sender, gui):
            entry = self._views.get(view)
            if entry is None:
                return
            entry['gui'] = gui

            def visibility(visible):
                if not visible:
                    self._release(view)

            entry['visibility'] = visibility
            view.dock.visibilityChanged.connect(visibility)
            if gui not in self._guis:

                @connect(sender=gui)
                def on_closed(sender):
                    for client, info in list(self._views.items()):
                        if info['gui'] is gui:
                            self.remove(client)

                self._guis[gui] = on_closed

        self._views[view]['callbacks'] = [
            on_trace_navigation,
            on_trace_prefetch_changed,
            on_close_view,
            on_view_attached,
        ]

    def _navigate(self, view, interval, direction, phase, serial):
        if view not in self._views:
            return
        entry = self._views[view]
        permitted = view.background_prefetch and (entry['gui'] is None or view.dock.isVisible())
        token = (view, serial)
        if phase == 'before':
            if self._owner is not None and (
                self._owner is not view
                or direction != self._direction
                or direction is None
                or not permitted
            ):
                self._release(self._owner)
            self._navigation = token
            if direction is not None and permitted:
                self._owner, self._direction = view, direction
        elif token == self._navigation:
            self._navigation = None
            if phase == 'failed':
                self._release(view)
            elif self._owner is view and direction is not None and permitted:
                sr = view.sample_rate
                start, stop = (int(round(t * sr)) for t in interval)
                total = self.reader.n_samples
                if (direction > 0 and stop >= total) or (direction < 0 and start <= 0):
                    self._release(view)
                    return
                horizon = max(1, round(0.5 * sr))
                sample = stop - 1 + horizon if direction > 0 else start - horizon
                self.reader.prefetch(min(total - 1, max(0, sample)))

    def remove(self, view):
        from phylib.utils import unconnect

        entry = self._views.pop(view, None)
        if entry is None:
            return
        self._release(view)
        view.background_prefetch = False
        for callback in entry['callbacks']:
            unconnect(callback)
        if entry['visibility'] is not None:
            from PyQt5 import sip

            # The GUI may already have destroyed its docks before controller cleanup.
            if not sip.isdeleted(view.dock):
                view.dock.visibilityChanged.disconnect(entry['visibility'])
        gui = entry['gui']
        if gui in self._guis and not any(info['gui'] is gui for info in self._views.values()):
            unconnect(self._guis.pop(gui))

    def close(self):
        """Detach all clients without closing their shared recording."""
        for view in list(self._views):
            self.remove(view)
