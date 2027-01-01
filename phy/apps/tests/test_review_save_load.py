"""Files and settings that a controller loads and saves: options of Kilosort, merge propositions,
features in the cache, and parameters in the GUI state."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import json
import os
import stat
from pathlib import Path

import numpy as np
from phylib.utils import Bunch
from pytest import mark

from .. import _proposition_io
from .._kilosort_features import kilosort_feature_channels
from .._proposition_io import write_json_atomic
from .test_base import (
    MyControllerF,
    MyControllerFull,
    MyModel,
    MyPropositionController,
    _mock_controller,
)
from .test_kilosort_features import _export, _save, _spikes

# ------------------------------------------------------------------------------
# Merge propositions
# ------------------------------------------------------------------------------


@mark.parametrize('name', ['curation.json', 'curation_review.json'])
def test_unreadable_proposition_file_only_disables_propositions(
    tempdir, monkeypatch, caplog, name
):
    source = {
        'format_version': '2',
        'unit_ids': list(range(MyModel.n_clusters)),
        'merges': [{'unit_ids': [1, 2]}],
    }
    (tempdir / 'curation.json').write_text(json.dumps(source), encoding='utf8')
    open_ = Path.open

    def locked(self, *args, **kwargs):
        if self.name == name:
            raise PermissionError(13, 'Permission denied', str(self))
        return open_(self, *args, **kwargs)

    monkeypatch.setattr(_proposition_io.Path, 'open', locked)
    controller = _mock_controller(tempdir, MyPropositionController)
    try:
        assert controller.supervisor.merge_propositions is None
        assert 'Merge Propositions disabled' in caplog.text and name in caplog.text
    finally:
        controller.close()


@mark.skipif(os.name == 'nt', reason='Windows has no permissions for the group and the others.')
def test_json_file_is_readable_by_the_users_who_could_read_it(tmp_path):
    path = tmp_path / 'curation_review.json'
    previous = os.umask(0o022)
    try:
        write_json_atomic(path, {})
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
        path.chmod(0o664)
        write_json_atomic(path, {})
        assert stat.S_IMODE(path.stat().st_mode) == 0o664
    finally:
        os.umask(previous)


# ------------------------------------------------------------------------------
# Options of Kilosort
# ------------------------------------------------------------------------------


class _Code:
    """An object whose pickle creates a file when it is loaded."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return open, (str(self.path), 'w')


class _Settings(dict):
    """An object that phy does not know."""


def test_kilosort_options_do_not_run_code(tmp_path):
    clusters, templates = _spikes()
    _, sparse = _export(clusters, templates)
    _save(tmp_path, templates)
    expected = kilosort_feature_channels(tmp_path, clusters, sparse)

    ops = np.load(tmp_path / 'ops.npy', allow_pickle=True).item()
    marker = tmp_path / 'code_ran'
    ops.update(
        filename=tmp_path / 'data.bin',
        settings=_Settings(fs=30000.0),
        fs=np.float64(30000),
        names=np.array(['a', None], dtype=object),
        code=_Code(marker),
    )
    np.save(tmp_path / 'ops.npy', ops)
    actual = kilosort_feature_channels(tmp_path, clusters, sparse)
    assert not marker.exists()
    # The channels are found as before.
    np.testing.assert_array_equal(actual.cols, expected.cols)
    np.testing.assert_array_equal(actual.spike_rows, expected.spike_rows)


# ------------------------------------------------------------------------------
# Features
# ------------------------------------------------------------------------------


def test_cached_features_follow_the_spike_limits(tempdir):
    controller = _mock_controller(tempdir, MyControllerF)

    def n_spikes(*args, **kwargs):
        return len(controller._get_features(*args, **kwargs).spike_ids)

    try:
        controller.n_spikes_features = 3
        controller.n_spikes_features_background = 10
        background = n_spikes(channel_ids=[0, 1])
        assert n_spikes(1) == 3
        n_all = n_spikes(1, load_all=True)
        assert n_all > 10

        controller.n_spikes_features = 10
        controller.n_spikes_features_background = 100
        assert n_spikes(1) == 10
        assert n_spikes(channel_ids=[0, 1]) > background
        assert n_spikes(1, load_all=True) == n_all

        # The same request with the same limits still uses the cache.
        def fail(*args, **kwargs):
            raise AssertionError('not cached')

        controller.get_spike_ids = fail
        assert n_spikes(1) == 10
        controller.n_spikes_features = 3
        assert n_spikes(1) == 3
    finally:
        controller.close()


# ------------------------------------------------------------------------------
# GUI state
# ------------------------------------------------------------------------------


def test_settings_are_restored_in_the_next_session(qtbot, tempdir):
    def session():
        controller = _mock_controller(tempdir, MyControllerFull)
        return controller, controller.create_gui(default_views=(), do_prompt_save=False)

    controller, gui = session()
    try:
        assert controller.n_spikes_waveforms == 100
        assert controller.raw_data_filter.current == 'high_pass'
        # What the dialogs of the views do when the limit per cluster is turned off.
        controller.n_spikes_waveforms, controller.n_spikes_waveforms_total = None, 400
        controller.n_spikes_amplitudes = None
        gui.view_actions.switch_raw_data_filter()
        assert controller.raw_data_filter.current == 'raw'
    finally:
        gui.close()
        controller.close()

    controller, gui = session()
    try:
        assert controller.n_spikes_waveforms is None
        assert controller.n_spikes_waveforms_total == 400
        assert controller.n_spikes_amplitudes is None
        assert controller.raw_data_filter.current == 'raw'
        # These limits can be turned on again.
        controller.n_spikes_waveforms = 50
        gui.view_actions.switch_raw_data_filter()
    finally:
        gui.close()
        controller.close()

    # A limit that is None by default still follows what a plugin or a subclass sets.
    controller = _mock_controller(tempdir, MyControllerFull)
    controller.n_spikes_correlograms_total = 1234
    gui = controller.create_gui(default_views=(), do_prompt_save=False)
    try:
        assert controller.n_spikes_waveforms == 50
        assert controller.n_spikes_correlograms_total == 1234
        assert controller.raw_data_filter.current == 'high_pass'
    finally:
        gui.close()
        controller.close()
