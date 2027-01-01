"""py.test utilities."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
import os
import unittest
import warnings
from functools import wraps
from itertools import groupby

import matplotlib
import numpy as np
import pytest
from phylib import add_default_handler
from phylib.conftest import *  # noqa

# ------------------------------------------------------------------------------
# Common fixtures
# ------------------------------------------------------------------------------

logger = logging.getLogger('phy')
logger.setLevel(10)
add_default_handler(5, logger=logger)

os.environ.setdefault('JUPYTER_PLATFORM_DIRS', '1')
# Keep Qt tests headless by default so GUI windows do not interrupt the desktop.
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
warnings.filterwarnings(
    'ignore',
    message='Jupyter is migrating its paths to use standard platformdirs',
    category=DeprecationWarning,
)
warnings.filterwarnings(
    'ignore',
    message=r'tostring\(\) is deprecated\. Use tobytes\(\) instead\.',
    category=DeprecationWarning,
)
warnings.filterwarnings(
    'ignore',
    category=DeprecationWarning,
    module=r'OpenGL\.GL\.VERSION\.GL_2_0',
)


def _suppress_pyopengl_tostring_warning():
    try:
        from OpenGL.GL.VERSION import GL_2_0
    except Exception:
        return

    def _wrap(func):
        @wraps(func)
        def inner(*args, **kwargs):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    'ignore',
                    message=r'tostring\(\) is deprecated\. Use tobytes\(\) instead\.',
                    category=DeprecationWarning,
                )
                return func(*args, **kwargs)

        return inner

    for name in ('glGetActiveAttrib', 'glGetActiveUniform'):
        func = getattr(GL_2_0, name, None)
        if callable(func):
            setattr(GL_2_0, name, _wrap(func))


_suppress_pyopengl_tostring_warning()

# Fix the random seed in the tests.
np.random.seed(2019)

# warnings.filterwarnings('ignore', category=matplotlib.cbook.mplDeprecation)
# warnings.filterwarnings("ignore", message="numpy.dtype size changed")
# warnings.filterwarnings("ignore", message="numpy.ufunc size changed")


def pytest_addoption(parser):
    """Repeat option."""
    parser.addoption('--repeat', action='store', help='Number of times to repeat each test')


def pytest_generate_tests(metafunc):  # pragma: no cover
    # Use --repeat option.
    if metafunc.config.option.repeat is not None:
        count = int(metafunc.config.option.repeat)
        metafunc.fixturenames.append('tmp_ct')
        metafunc.parametrize('tmp_ct', range(count))


def _repeat_test_cases(items, count):
    """Apply --repeat to the methods of TestCase classes, which cannot be parametrized.

    The selected methods of a class run in order, `count` times, each time with a new class node and
    so with a new `setUpClass`: the methods of a class can be successive steps on one GUI. Every
    round has its own node ids, since xdist runs the tests with the same id only once.

    """
    out = []
    for parent, group in groupby(items, key=lambda item: item.parent):
        group = list(group)
        out += group
        cls = getattr(parent, 'obj', None)
        if not (isinstance(cls, type) and issubclass(cls, unittest.TestCase)):
            continue
        for i in range(1, count):
            node = type(parent).from_parent(parent.parent, name=parent.name)
            methods = {method.name: method for method in node.collect()}
            for item in group:
                method = methods[item.name]
                method._nodeid = f'{method.nodeid}[{i}]'
                out.append(method)
    items[:] = out


@pytest.hookimpl(tryfirst=True)  # Some versions of xdist read the groups in the same hook.
def pytest_collection_modifyitems(session, config, items):
    """Run app tests after the rest of the suite, and keep the tests of a class together."""
    if config.option.repeat is not None:
        _repeat_test_cases(items, int(config.option.repeat))
    if config.pluginmanager.hasplugin('xdist'):
        # The tests of a TestCase are successive steps on one GUI. With `--dist loadgroup`, a group
        # runs in order in one process, and any other test in whichever process is free.
        for item in items:
            if item.cls is not None and issubclass(item.cls, unittest.TestCase):
                item.add_marker(pytest.mark.xdist_group(item.cls.__qualname__))
    items.sort(
        key=lambda item: ('/phy/apps/' in str(item.fspath).replace(os.sep, '/'), str(item.fspath))
    )
