"""Tests of the primary channel marks of the Waveform View."""

import numpy as np
from phylib.io.mock import artificial_waveforms
from phylib.utils import Bunch

from ..waveform import WaveformView
from . import _stop_and_close


def _waveforms(cluster_id):
    return Bunch(
        data=artificial_waveforms(3, 20, 4),
        channel_ids=np.arange(4),
        channel_positions=np.c_[np.zeros(4), np.arange(4)],
    )


def _strings(visual):
    """The strings of a text visual, and their colors."""
    items = visual._acc.items
    return [(text[0], tuple(color[0])) for text, color in zip(items['text'], items['color'])]


def _marks(view):
    """The colors of the primary channel marks."""
    if view.primary_channel_visual._hidden:
        return []
    return [color for _, color in _strings(view.primary_channel_visual)]


def test_waveform_view_primary_channel(qtbot, gui):
    best = {0: 2, 1: 2, 2: 0}
    view = WaveformView(waveforms=_waveforms, sample_rate=10000.0, best_channel=best.get)
    view.show()
    qtbot.waitForWindowShown(view.canvas)
    view.attach(gui)
    assert 'show_primary_channel' in view.state_attrs
    white = (1.0, 1.0, 1.0, 1.0)

    view.on_select(cluster_ids=[0])
    assert _marks(view) == []

    view.toggle_show_primary_channel(True)
    labels = _strings(view.text_visual)
    assert [text for text, _ in labels] == ['0', '1', '2', '3']
    assert _marks(view) == [labels[2][1]] != [white]
    assert labels[0][1] == white

    view.toggle_show_labels(False)
    assert _marks(view) == []
    view.toggle_show_labels(True)
    assert len(_marks(view)) == 1

    # Clusters sharing a primary channel: one mark each, and a white label.
    view.on_select(cluster_ids=[0, 1, 2])
    labels = _strings(view.text_visual)
    marks = _marks(view)
    assert len(marks) == 3
    assert labels[0][1] == marks[0] != white
    assert labels[2][1] == white
    assert marks[1] != marks[2]

    view.toggle_show_primary_channel(False)
    assert _marks(view) == []
    assert {color for _, color in _strings(view.text_visual)} == {white}

    _stop_and_close(qtbot, view)
