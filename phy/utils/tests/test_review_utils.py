"""Regression tests of the utilities."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal as ae
from phylib.utils import connect, unconnect
from pytest import fixture, mark, raises

from .. import config as _config
from ..color import ClusterColorSelector
from ..context import Context
from ..plugin import _emit_isolated

# ------------------------------------------------------------------------------
# Colors
# ------------------------------------------------------------------------------


def test_color_log_scale_with_zero_and_missing_values():
    values = {1: 1.0, 2: 10.0, 3: 0.0}
    selector = ClusterColorSelector(
        values.__getitem__, colormap='linear', logarithmic=True, categorical=False
    )
    # Cluster 3 has no spike, and cluster 4 has no value at all.
    selector.set_cluster_ids([1, 2, 3])
    assert (selector.vmin, selector.vmax) == (1.0, 10.0)

    colors = selector.get_colors([1, 2, 3, 4])
    ae(colors[2], colors[0])
    ae(colors[3], colors[0])
    assert not np.array_equal(colors[1], colors[0])
    assert len(selector.get(4)) == 4


# ------------------------------------------------------------------------------
# Events
# ------------------------------------------------------------------------------


def test_emit_isolated_calls_every_handler(caplog):
    sender = object()
    called = []

    @connect(sender=sender, event='review_ready')
    def first(sender):
        raise AttributeError('broken plugin')

    @connect(sender=sender, event='review_ready', last=True)
    def third(sender):
        called.append('last')

    @connect(event='review_ready')
    def second(sender):
        called.append('second')

    try:
        _emit_isolated('review_ready', sender)
    finally:
        unconnect(first, second, third)

    assert called == ['second', 'last']
    assert 'broken plugin' in caplog.text
    assert 'first' in caplog.text


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------


@mark.parametrize('name', ['Jos\u00e9', "O'Brien"])
def test_default_config_with_special_home_directory(tempdir, name):
    config_dir = tempdir / name / '.phy'
    # In a new process, with the locale encoding (cp1252 on Windows) and not the UTF-8 mode.
    code = (
        'import sys; from pathlib import Path; from phy.utils.config import load_master_config; '
        'config = load_master_config(Path(sys.argv[1])); '
        'assert config and config.Plugins.dirs == [str(Path(sys.argv[1]) / "plugins")], config'
    )
    env = {**os.environ, 'PYTHONUTF8': '0', 'PYTHONPATH': str(Path(_config.__file__).parents[2])}
    subprocess.run([sys.executable, '-c', code, str(config_dir)], env=env, check=True)


# ------------------------------------------------------------------------------
# Profiling
# ------------------------------------------------------------------------------


def test_enable_pdb(monkeypatch):
    from PyQt5 import QtCore

    from ..profiling import _enable_pdb

    monkeypatch.setattr(QtCore, 'pyqtRemoveInputHook', lambda: None)
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    _enable_pdb()
    assert sys.excepthook.call_pdb


# ------------------------------------------------------------------------------
# Context
# ------------------------------------------------------------------------------


@fixture
def context(tempdir):
    return Context(tempdir / 'cache')


@mark.parametrize('size', [0, 2, 20, -1])
def test_context_truncated_pickle_is_missing(context, size):
    data = {c: np.arange(100) for c in range(3)}
    context.save('spikes_per_cluster', data, kind='pickle')
    path = context.cache_dir / 'spikes_per_cluster.pkl'
    path.write_bytes(path.read_bytes()[:size])

    assert context.load('spikes_per_cluster') == {}


def test_context_pickle_truncated_anywhere_is_missing(context):
    # Also where the last byte left is that of a complete pickle: array data can have any byte.
    data = {0: np.full(3, ord('.')), 1: 'a.b'}
    context.save('spikes_per_cluster', data, kind='pickle')
    path = context.cache_dir / 'spikes_per_cluster.pkl'
    content = path.read_bytes()
    for size in range(len(content)):
        path.write_bytes(content[:size])
        assert context.load('spikes_per_cluster') == {}, size


@mark.parametrize('content', [b'', b'\x80\x04\x95'])
def test_context_truncated_memcache_is_empty(context, content):
    (context.cache_dir / 'memcache' / 'f.pkl').write_bytes(content)
    assert context.load_memcache('f') == {}


class _Interrupted:
    def __reduce__(self):
        raise KeyboardInterrupt()


def test_context_interrupted_write_keeps_the_previous_cache(context):
    context.save('data', {'a': 1}, kind='pickle')
    context._memcache['f'] = {(1,): 2}
    context.save_memcache()

    with raises(KeyboardInterrupt):
        context.save('data', {'a': np.arange(100000), 'b': _Interrupted()}, kind='pickle')
    context._memcache['f'] = {(1,): np.arange(100000), (2,): _Interrupted()}
    with raises(KeyboardInterrupt):
        context.save_memcache()

    assert context.load('data') == {'a': 1}
    assert context.load_memcache('f') == {(1,): 2}
    assert not list(context.cache_dir.rglob('*.tmp'))


def test_context_write_while_another_program_reads(context):
    context.save('data', {'a': 1}, kind='pickle')
    with open(context.cache_dir / 'data.pkl', 'rb'):
        context.save('data', {'a': 2}, kind='pickle')
    assert context.load('data') == {'a': 2}


def test_context_removes_the_files_of_killed_writes(context):
    old, recent = (context.cache_dir / f'.data.pkl.{i}.tmp' for i in range(2))
    old.touch()
    recent.touch()
    os.utime(old, (0, 0))
    context.save('data', {'a': 1}, kind='pickle')
    assert not old.exists()
    assert recent.exists()


def _big(x):
    return np.zeros(10000) + x


def test_context_cache_limit(tempdir, monkeypatch):
    context = Context(tempdir / 'cache')
    cached = context.cache(_big)
    for x in range(5):
        cached(x)

    def size():
        return sum(p.stat().st_size for p in (tempdir / 'cache').rglob('output.pkl'))

    full = size()
    assert full > 5 * 80000
    monkeypatch.setattr(Context, 'cache_limit', full // 2)
    Context(tempdir / 'cache')
    assert 0 < size() <= full // 2
