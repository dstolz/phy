"""Test the split preview of other views in the Trace View."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch

from ..trace import TraceView
from . import _stop_and_close
from .test_split_preview import (
    SPIKE_CLUSTERS,
    SQUARE,
    TIMES,
    _attach,
    _captured,
    _clear_lasso,
    _feature_lasso,
    _feature_view,
    _finish_count,
    _in_feature_lasso,
    _peak_box,
    _waveform_view,
)

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

SAMPLE_RATE = 1000.0
N_CHANNELS = 2
# Every tenth spike is in cluster 1, which is not selected.
OTHER_SPIKES = np.arange(N_CHANNELS, len(SPIKE_CLUSTERS) // 2, 10)


def _trace_view(selected=0):
    """A Trace View showing the spikes of cluster `selected` in the interval, and some others."""

    def get_traces(interval):
        n = int(round((interval[1] - interval[0]) * SAMPLE_RATE))
        waveforms = []
        a, b = TIMES.searchsorted(interval)
        for i in range(a, b):
            cluster_id = 1 if i in OTHER_SPIKES else int(SPIKE_CLUSTERS[i])
            waveforms.append(
                Bunch(
                    data=np.zeros((4, N_CHANNELS)),
                    channel_ids=np.arange(N_CHANNELS),
                    start_time=float(TIMES[i]),
                    spike_id=i,
                    spike_cluster=cluster_id,
                    select_index=0 if cluster_id == selected else None,
                )
            )
        return Bunch(data=np.zeros((n, N_CHANNELS)), waveforms=waveforms)

    return TraceView(
        traces=get_traces,
        spike_times=lambda: TIMES,
        sample_rate=SAMPLE_RATE,
        duration=float(TIMES[-1]),
        n_channels=N_CHANNELS,
    )


def _displayed(tv, selected=True):
    return np.array(
        [w.spike_id for w in tv._displayed_waveforms if (w.select_index is not None) == selected]
    )


def _drawn_in_preview_color(tv, monkeypatch):
    """Redraw the waveforms and return the spikes drawn in the preview color, and the order in
    which the spikes are drawn."""
    drawn = []
    plot_spike = tv._plot_spike

    def record(bunch, color=None):
        drawn.append((bunch.spike_id, color))
        plot_spike(bunch, color=color)

    with monkeypatch.context() as m:
        m.setattr(tv, '_plot_spike', record)
        tv._draw_waveforms()
    previewed = [s for s, color in drawn if color == tv.split_preview_color]
    # The previewed spikes are drawn last, over the others.
    assert [s for s, _ in drawn[len(drawn) - len(previewed) :]] == previewed
    return np.sort(previewed)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_trace_view_previews_split_boxes(qtbot, gui, monkeypatch):
    wv, tv = _attach(qtbot, gui, _waveform_view(), _trace_view())
    wv.split_preview_publish_interval = 0
    tv.set_interval((1.0, 2.0))
    captured = _captured(0, (0.3, 0.6))
    assert not len(_drawn_in_preview_color(tv, monkeypatch))

    wv.add_split_box(_peak_box(0.3, 0.6))
    _finish_count(wv)
    expected = np.intersect1d(_displayed(tv), captured)
    assert 0 < len(expected) < len(_displayed(tv))
    np.testing.assert_array_equal(tv._split_preview_spike_ids, expected)
    np.testing.assert_array_equal(_drawn_in_preview_color(tv, monkeypatch), expected)
    # One band, of two triangles, for each.
    assert not tv.preview_band_visual._hidden
    assert tv.preview_band_visual.n_vertices == 6 * len(expected)

    # The spikes of the next interval are previewed too.
    tv.set_interval((2.0, 3.0))
    expected = np.intersect1d(_displayed(tv), captured)
    assert len(expected)
    np.testing.assert_array_equal(_drawn_in_preview_color(tv, monkeypatch), expected)

    wv.clear_waveform_split_boxes()
    assert tv._split_preview is None
    assert not len(_drawn_in_preview_color(tv, monkeypatch))
    assert tv.preview_band_visual._hidden

    for v in (wv, tv):
        _stop_and_close(qtbot, v)


def test_trace_view_previews_feature_lasso(qtbot, gui, monkeypatch):
    fv, tv = _attach(qtbot, gui, _feature_view(), _trace_view())
    tv.set_interval((1.0, 2.0))

    _feature_lasso(qtbot, fv, SQUARE)
    expected = _in_feature_lasso(fv, _displayed(tv))
    assert 0 < len(expected) < len(_displayed(tv))
    # The spikes of clusters that are not selected are not split off, wherever they are.
    assert len(_in_feature_lasso(fv, _displayed(tv, selected=False)))
    np.testing.assert_array_equal(_drawn_in_preview_color(tv, monkeypatch), expected)

    _clear_lasso(qtbot, fv)
    assert not len(_drawn_in_preview_color(tv, monkeypatch))
    # A lasso in another view does not clear anything of the Trace View.
    assert len(tv._displayed_waveforms)

    for v in (fv, tv):
        _stop_and_close(qtbot, v)
