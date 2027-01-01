"""What a view leaves behind when it is closed, and when its GUI is closed."""

from phylib.utils import Bunch
from phylib.utils.event import _EVENT
from pytest import mark

from ..similarity_matrix import SimilarityMatrixView
from .test_split_preview import (
    _amplitude_view,
    _attach,
    _feature_view,
    _peak_box,
    _waveform_view,
)


def _similarity_matrix_view():
    return SimilarityMatrixView(similarities=lambda cluster_ids: Bunch(name='test'))


@mark.parametrize(
    'create', [_waveform_view, _feature_view, _amplitude_view, _similarity_matrix_view]
)
@mark.parametrize('close_gui', [False, True])
def test_review_closed_view_leaves_no_handler(qtbot, gui, create, close_gui):
    """Neither the view nor its canvas leaves a handler, with any sender or none."""
    before = [c for c in _EVENT._callbacks if c[1] is not gui]
    view = create()
    view.attach(gui)
    assert len(_EVENT._callbacks) > len(before)
    (gui if close_gui else view.dock).close()
    assert view._closed
    assert [c for c in _EVENT._callbacks if c[1] is not gui] == before
    if close_gui:
        assert not [c for c in _EVENT._callbacks if c[1] is gui]


def test_review_gui_close_stops_the_count_of_the_split_boxes(qtbot, gui):
    """The dataset may be closed just after its GUI: nothing may read it from then on."""
    loads = []
    view = _waveform_view(batch_size=1)
    split_waveforms = view._split_waveforms

    def counting(cluster_id, channel_ids=None):
        for bunch in split_waveforms(cluster_id, channel_ids=channel_ids):
            loads.append(bunch.spike_ids)
            yield bunch

    view._split_waveforms = counting
    _attach(qtbot, gui, view)
    view.add_split_box(_peak_box(0.3, 0.6))
    assert view._capture.state in ('pending', 'scanning')

    gui.close()
    n_loads = len(loads)
    assert not view._capture_timer.isActive()
    assert not view._preview_wave_timer.isActive()
    assert view._capture is None
    qtbot.wait(50)
    assert len(loads) == n_loads
