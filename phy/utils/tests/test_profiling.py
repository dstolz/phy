"""Tests of testing utility functions."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import builtins
import time

from line_profiler import LineProfiler
from pytest import mark

from ..profiling import _enable_profiler, _profile, benchmark

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_benchmark():
    with benchmark():
        time.sleep(0.002)


@mark.parametrize('line_by_line', [False, True])
def test_profile(tempdir, line_by_line):
    # An enabled profiler stays in the builtins, and is used again instead of the requested one.
    builtins.__dict__.pop('profile', None)
    try:
        prof = _enable_profiler(line_by_line=line_by_line)
        assert isinstance(prof, LineProfiler) == line_by_line
        _profile(prof, 'import time; time.sleep(.001)', {}, {})
    finally:
        builtins.__dict__.pop('profile', None)
    filename = 'lstats.txt' if line_by_line else 'stats.txt'
    assert (tempdir / '.profile' / filename).exists()
