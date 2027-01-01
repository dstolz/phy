"""Test the `phy trace-gui` command."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from contextlib import nullcontext

import numpy as np
from click.testing import CliRunner
from numpy.testing import assert_array_equal as ae
from pytest import fixture, mark, raises

import phy.apps as apps

from .. import gui as trace_gui

# These tests share the state of the Trace GUI in the user's configuration directory.
pytestmark = mark.xdist_group('trace_gui')


# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------


@fixture
def traces():
    return np.arange(4000, dtype=np.int16).reshape((1000, 4))


@fixture
def run(qtbot, tmp_path, traces, monkeypatch):
    """Run the command on a raw data file with an 8-byte header, without the event loop. Return
    the result, and the traces that the GUI has read."""
    path = tmp_path / 'raw.bin'
    path.write_bytes(bytes(8) + traces.tobytes())
    read = []
    create = trace_gui.create_trace_gui

    def create_trace_gui(*args, **kwargs):
        gui = create(*args, **kwargs)
        qtbot.addWidget(gui)
        read.append(gui._trace_reader[:])
        return gui

    monkeypatch.setattr(apps, 'capture_exceptions', nullcontext)
    monkeypatch.setattr(trace_gui, 'create_trace_gui', create_trace_gui)
    monkeypatch.setattr(trace_gui, 'run_app', lambda: None)

    def _run(*args):
        command = ['trace-gui', str(path), '--sample-rate', '1000', '--dtype', 'int16']
        result = CliRunner().invoke(apps.phycli, [*command, '--n-channels', '4', *args])
        return result, read

    return _run


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_trace_gui_command_without_offset(run, traces):
    # The command of the README.
    result, read = run()
    assert result.exception is None, result.output
    (data,) = read
    # The header is read as one more sample.
    assert data.shape == (1001, 4)
    ae(data[1:], traces)


def test_trace_gui_command_with_offset(run, traces):
    result, read = run('--offset', '8')
    assert result.exception is None, result.output
    ae(read[0], traces)


def test_create_trace_gui_ignores_missing_options(qtbot, tmp_path, traces):
    path = tmp_path / 'raw.bin'
    traces.tofile(path)
    gui = trace_gui.create_trace_gui(
        path, sample_rate=1000.0, dtype='int16', n_channels_dat=4, offset=None, order=None
    )
    try:
        ae(gui._trace_reader[:], traces)
    finally:
        gui.close()


@mark.parametrize('option', ['-f', '--fortran'])
def test_trace_gui_command_refuses_fortran_order(run, option):
    result, read = run(option)
    # A usage error, not a traceback.
    assert result.exit_code == 2
    assert '--fortran' in result.output and 'not supported' in result.output
    assert not read


def test_create_trace_gui_refuses_fortran_order(tmp_path, traces):
    path = tmp_path / 'raw.bin'
    traces.tofile(path)
    with raises(ValueError, match='Fortran'):
        trace_gui.create_trace_gui(
            path, sample_rate=1000.0, dtype='int16', n_channels_dat=4, order='F'
        )
