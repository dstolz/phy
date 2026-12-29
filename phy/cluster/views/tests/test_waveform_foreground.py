"""Test that the Waveform View draws the highlighted waveforms in front of the others, and all
the waveforms of the spikes that a tool such as the outlier preview detects."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
import pytest
from phylib.utils import Bunch, emit
from phylib.utils.geometry import staggered_positions

from ..waveform import WaveformView

# ------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------

N_CHANNELS = 2
N_SAMPLES = 10
N_SHOWN = 4
N_SPIKES = 300


def _waveforms(spike_ids):
    """Flat waveforms, whose value is the spike id."""
    data = np.ones((len(spike_ids), N_SAMPLES, N_CHANNELS), dtype=np.float32)
    return data * np.asarray(spike_ids, dtype=np.float32)[:, np.newaxis, np.newaxis]


def _shown(cluster_id):
    return 1000 * cluster_id + np.arange(N_SHOWN)


class _Source:
    """A tool that previews spikes, like the outlier preview."""

    def __init__(self, gui, spikes, max_preview_waveforms=None):
        self.gui = gui
        self.spikes = spikes
        if max_preview_waveforms is not None:
            self.max_preview_waveforms = max_preview_waveforms

    def _own_split_preview_spikes(self):
        return self.spikes

    def show(self):
        ids = np.concatenate(list(self.spikes.values()))
        emit('split_preview_changed', self, contains=lambda spike_ids: np.isin(spike_ids, ids))

    def hide(self):
        emit('split_preview_changed', self, contains=None)


@pytest.fixture
def view(qtbot, gui):
    def get_waveforms(cluster_id):
        return Bunch(
            data=_waveforms(_shown(cluster_id)),
            spike_ids=_shown(cluster_id),
            channel_ids=np.arange(N_CHANNELS),
            channel_positions=staggered_positions(N_CHANNELS),
        )

    v = WaveformView(
        waveforms=get_waveforms,
        sample_rate=10000.0,
        spike_waveforms=lambda spike_ids, channel_ids: _waveforms(spike_ids),
    )
    with qtbot.waitExposed(v.canvas):
        v.show()
    v.attach(gui)
    v.on_select(cluster_ids=[1, 2])
    yield v
    v.close()


def _drawn(v):
    """Return the spikes of the displayed waveforms in the order in which they are drawn, the
    last one in front, and their colors."""
    acc = v.waveform_visual._acc
    # One line per waveform and channel.
    spike_ids = np.array([y[0] for y in acc.items['y']]).astype(np.int64)
    assert len(spike_ids) == len(acc.color) == 2 * N_SHOWN * N_CHANNELS
    return spike_ids[::N_CHANNELS].tolist(), acc.color[::N_CHANNELS]


def _load(v):
    while v._preview_wave_timer.isActive():
        v._preview_wave_timer.stop()
        v._preview_waves_step()


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_highlighted_waveforms_are_in_front(view):
    v = view
    usual = [1000, 1001, 1002, 1003, 2000, 2001, 2002, 2003]
    assert _drawn(v)[0] == usual

    # In front of the waveforms of every cluster, also those of the clusters drawn later.
    v.set_highlighted_spike_ids([1001, 2000])
    spike_ids, colors = _drawn(v)
    assert spike_ids == [1000, 1002, 1003, 2001, 2002, 2003, 1001, 2000]
    np.testing.assert_allclose(colors[-2:], [v.highlighted_spike_color] * 2)
    # The others keep the color of their cluster.
    for bunch, i in zip(v._displayed_bunchs, (slice(0, 3), slice(3, 6))):
        np.testing.assert_allclose(colors[i], [bunch.base_color] * 3, atol=1e-6)

    # Every waveform of a cluster.
    v.set_highlighted_spike_ids(_shown(1))
    assert _drawn(v)[0] == usual[4:] + usual[:4]

    v.set_highlighted_spike_ids()
    assert _drawn(v)[0] == usual


def test_previewed_waveforms_are_in_front(view, gui):
    v = view
    source = _Source(gui, {1: np.array([1002, 1500]), 2: np.array([2001])})
    source.show()
    _load(v)
    spike_ids, colors = _drawn(v)
    assert spike_ids[-2:] == [1002, 2001]
    np.testing.assert_allclose(colors[-2:], [v.split_preview_color] * 2)
    assert np.all(np.any(colors[:-2] != colors[-1], axis=1))

    # The waveform that is not displayed is in the same color, in front too.
    (drawn,) = v._preview_waves
    assert drawn.spike_ids.tolist() == [1500]
    visual = v.split_preview_waveform_visual
    assert visual.color == v.split_preview_color
    visuals = [item.visual for item in v.canvas.visuals]
    assert visuals.index(visual) > visuals.index(v.waveform_visual)

    source.hide()
    assert _drawn(v)[0] == sorted(spike_ids)
    assert visual._hidden


def test_all_detected_waveforms_are_drawn(view, gui):
    v = view
    v.split_preview_max_spikes = 50
    v.split_preview_batch_size = 10
    detected = 1000 + np.arange(N_SPIKES)
    uploads = []
    set_data = v.split_preview_waveform_visual.set_data
    v.split_preview_waveform_visual.set_data = lambda *args, **kwargs: (
        uploads.append(1),
        set_data(*args, **kwargs),
    )[1]

    # The limit of the source replaces that of the view.
    source = _Source(gui, {1: detected}, max_preview_waveforms=N_SPIKES)
    source.show()
    _load(v)
    (drawn,) = v._preview_waves
    np.testing.assert_array_equal(drawn.spike_ids, np.setdiff1d(detected, _shown(1)))
    np.testing.assert_array_equal(drawn.data, _waveforms(drawn.spike_ids))
    assert v.split_preview_waveform_visual.n_vertices == (
        (N_SPIKES - N_SHOWN) * N_CHANNELS * N_SAMPLES
    )
    # The 30 batches do not each upload all the waveforms again, nor does a new drawing of the
    # same waveforms.
    n_uploads = len(uploads)
    assert n_uploads <= 7
    v._render_bunchs()
    assert len(uploads) == n_uploads
    # A change of layout moves the waveforms.
    v.overlap = True
    v.plot()
    assert len(uploads) > n_uploads

    source.max_preview_waveforms = 20
    source.show()
    assert len(v._preview_waves[0].spike_ids) == 20
    # Without its own limit, that of the view holds.
    del source.max_preview_waveforms
    source.show()
    assert len(v._preview_waves[0].spike_ids) == 50


def test_replaced_waveforms_leave_the_gpu(view, gui):
    """The buffers of the replaced waveforms are deleted at the next frame, not before: the
    OpenGL context is not current until then."""
    v = view
    source = _Source(gui, {1: np.arange(1100, 1120)})
    source.show()
    _load(v)
    v.canvas._next_paint_callbacks.clear()

    def buffers():
        attributes = v.split_preview_waveform_visual.program._attributes
        return [attributes[name].data for name in ('a_position', 'a_box_index')]

    # As if they had been drawn: there is no OpenGL context in the tests.
    old, deleted = buffers(), []
    for i, buffer in enumerate(old):
        buffer._handle = i + 1
        buffer._delete = lambda i=i: deleted.append(i)
    source.spikes = {1: np.arange(1100, 1110)}
    source.show()
    assert all(new is not buffer for new, buffer in zip(buffers(), old))
    assert not deleted
    (callback,) = v.canvas._next_paint_callbacks
    callback()
    assert sorted(deleted) == [0, 1]
    assert all(buffer._handle == -1 for buffer in old)

    # Buffers that were never drawn are not on the GPU: nothing is kept for them.
    v.canvas._next_paint_callbacks.clear()
    source.spikes = {1: np.arange(1100, 1105)}
    source.show()
    assert not v.canvas._next_paint_callbacks
