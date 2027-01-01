"""Execution context that handles parallel processing and caching."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import inspect
import logging
import os
import pickle
import secrets
import shutil
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from pickle import UnpicklingError, dump, load

from phylib.utils._misc import _fullname, load_json, load_pickle, save_json, save_pickle

from .config import ensure_dir_exists, phy_config_dir

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Context
# ------------------------------------------------------------------------------


def _cache_methods(obj, memcached, cached):  # pragma: no cover
    for name in memcached:
        f = getattr(obj, name)
        setattr(obj, name, obj.context.memcache(f))

    for name in cached:
        f = getattr(obj, name)
        setattr(obj, name, obj.context.cache(f))


@contextmanager
def _replacing(path):
    """Yield a temporary path, moved over `path` once it has been written.

    An interrupted write leaves the previous file, not a truncated one.

    """
    # The files of earlier writes that were killed. A recent one may be that of another process.
    for old in path.parent.glob(f'.{path.name}.*.tmp'):
        try:
            if time.time() - old.stat().st_mtime > 3600:
                old.unlink()
        except OSError:
            continue
    tmp = path.parent / f'.{path.name}.{secrets.token_hex(8)}.tmp'
    try:
        yield tmp
        if path.exists():
            shutil.copymode(path, tmp)
        try:
            os.replace(tmp, path)
        except PermissionError:
            # Windows does not replace a file that another program has open, but can write in it.
            shutil.copyfile(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _is_truncated_pickle(path, error):
    """Whether the loading error of a pickle file comes from a missing end."""
    # The errors of pickle and joblib at the end of a file.
    if isinstance(error, EOFError) or any(
        s in str(error) for s in ('EOF', 'truncated', 'exhausted')
    ):
        return True
    # Another error: the file is empty, or without its last byte, the STOP opcode.
    with open(path, 'rb') as fd:
        first = fd.read(1)
        if not first:
            return True
        fd.seek(-1, os.SEEK_END)
        return first == pickle.PROTO and fd.read() != pickle.STOP


class Context:
    """Handle function disk and memory caching with joblib.

    Memcaching a function is used to save *in memory* the output of the function for all
    passed inputs. Input should be hashable. NumPy arrays are supported. The contents of the
    memcache in memory can be persisted to disk with `context.save_memcache()` and
    `context.load_memcache()`.

    Caching a function is used to save *on disk* the output of the function for all passed
    inputs. Input should be hashable. NumPy arrays are supported. This is to be preferred
    over memcache when the inputs or outputs are large, and when the computations are longer
    than loading the result from disk.

    Constructor
    -----------

    cache_dir : str
        The directory in which the cache will be created.
    verbose : int
        The verbosity level passed to joblib Memory.

    Examples
    --------

    ```python
    @context.memcache
    def my_function(x):
        return x * x

    @context.cache
    def my_function(x):
        return x * x
    ```

    """

    """Maximum cache size, in bytes."""
    cache_limit = 2 * 1024**3  # 2 GB

    def __init__(self, cache_dir, verbose=0):
        self.verbose = verbose
        # Make sure the cache directory exists.
        self.cache_dir = Path(cache_dir).expanduser()
        if not self.cache_dir.exists():
            logger.debug('Create cache directory `%s`.', self.cache_dir)
            os.makedirs(str(self.cache_dir))

        # Ensure the memcache directory exists.
        path = self.cache_dir / 'memcache'
        if not path.exists():
            path.mkdir()

        self._set_memory(self.cache_dir)
        self._memcache = {}

    def _set_memory(self, cache_dir):
        """Create the joblib Memory instance."""

        # Try importing joblib.
        try:
            from joblib import Memory

            self._memory = Memory(location=self.cache_dir, mmap_mode=None, verbose=self.verbose)
            logger.debug('Initialize joblib cache dir at `%s`.', self.cache_dir)
            logger.debug('Reducing the size of the cache if needed.')
            try:
                self._memory.reduce_size(bytes_limit=self.cache_limit)
            except TypeError:  # pragma: no cover
                # joblib < 1.3 has no argument here.
                logger.debug('This version of joblib cannot limit the size of the cache.')
        except ImportError:  # pragma: no cover
            logger.warning('Joblib is not installed. Install it with `conda install joblib`.')
            self._memory = None

    def cache(self, f):
        """Cache a function using the context's cache directory."""
        if self._memory is None:  # pragma: no cover
            logger.debug('Joblib is not installed: skipping caching.')
            return f
        assert f
        # NOTE: discard self in instance methods.
        ignore = ['self'] if 'self' in inspect.getfullargspec(f).args else None
        disk_cached = self._memory.cache(f, ignore=ignore)
        return disk_cached

    def load_memcache(self, name):
        """Load the memcache from disk (pickle file), if it exists."""
        path = self.cache_dir / 'memcache' / (f'{name}.pkl')
        cache = {}
        if path.exists():
            logger.debug('Load memcache for `%s`.', name)
            try:
                with open(str(path), 'rb') as fd:
                    cache = load(fd)
            except Exception as e:
                # Only values that can be computed again.
                logger.warning('Ignoring the unreadable cache %s: %s.', path, e)
        self._memcache[name] = cache
        return cache

    def save_memcache(self):
        """Save the memcache to disk using pickle."""
        for name, cache in self._memcache.items():
            path = self.cache_dir / 'memcache' / (f'{name}.pkl')
            logger.debug('Save memcache for `%s`.', name)
            with _replacing(path) as tmp, open(tmp, 'wb') as fd:
                dump(cache, fd)

    def _clear_results(self):
        """Delete the results of the cached functions, in memory and on disk. The other files of
        the cache directory, such as the local GUI state, are kept."""
        self._memcache = {}
        for path in (self.cache_dir / 'memcache').glob('*.pkl'):
            path.unlink()
        # NOTE: `self._memory.clear()` would delete all the subdirectories. joblib keeps the
        # results of a function in a directory with the code of this function.
        for root, dirs, files in os.walk(self.cache_dir):
            if 'func_code.py' in files:
                dirs.clear()
                shutil.rmtree(root)

    def memcache(self, f):
        """Cache a function in memory using an internal dictionary."""
        name = _fullname(f)
        cache = self.load_memcache(name)

        @wraps(f)
        def memcached(*args, **kwargs):
            """Cache the function in memory."""
            # The arguments need to be hashable. Much faster than using hash().
            h = args
            out = cache.get(h, None)
            if out is None:
                out = f(*args, **kwargs)
                cache[h] = out
            return out

        return memcached

    def _get_path(self, name, location, file_ext='.json'):
        """Get the path to the cache file."""
        if location == 'local':
            return self.cache_dir / (name + file_ext)
        elif location == 'global':
            return phy_config_dir() / (name + file_ext)

    def save(self, name, data, location='local', kind='json'):
        """Save a dictionary in a JSON/pickle file within the cache directory.

        Parameters
        ----------

        name : str
            The name of the object to save to disk.
        data : dict
            Any serializable dictionary that will be persisted to disk.
        location : str
            Can be `local` or `global`.
        kind : str
            Can be `json` or `pickle`.

        """
        file_ext = '.json' if kind == 'json' else '.pkl'
        path = self._get_path(name, location, file_ext=file_ext)
        ensure_dir_exists(path.parent)
        logger.debug('Save data to `%s`.', path)
        if kind == 'json':
            save_json(path, data)
        else:
            with _replacing(path) as tmp:
                save_pickle(tmp, data)

    def load(self, name, location='local'):
        """Load a dictionary saved in the cache directory.

        Parameters
        ----------

        name : str
            The name of the object to save to disk.
        location : str
            Can be `local` or `global`.

        """
        path = self._get_path(name, location, file_ext='.json')
        if path.exists():
            return load_json(path)
        path = self._get_path(name, location, file_ext='.pkl')
        if path.exists():
            try:
                return load_pickle(path)
            except Exception as error:
                # Left by an interrupted write: as if there were no cache. A complete file that
                # is rejected is preserved and reported.
                if _is_truncated_pickle(path, error):
                    logger.warning('Ignoring the truncated cache %s: %s.', path, error)
                    return {}
                if not isinstance(error, UnpicklingError):
                    raise
                raise UnpicklingError(
                    f'Cannot load pickle cache {path}: {error} '
                    'The file has been preserved. Regenerate only derived caches; '
                    'see the pickle cache migration instructions in docs/dataset.md.'
                ) from error
        logger.debug("The file `%s` doesn't exist.", path)
        return {}

    def __getstate__(self):
        """Make sure that this class is picklable."""
        state = self.__dict__.copy()
        state['_memory'] = None
        return state

    def __setstate__(self, state):
        """Make sure that this class is picklable."""
        self.__dict__ = state
        # Recreate the joblib Memory instance.
        self._set_memory(state['cache_dir'])
