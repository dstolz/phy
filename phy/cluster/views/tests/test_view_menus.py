"""Test the text of the items in the submenus of the views."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import numpy as np
from phylib.utils import Bunch
from pytest import mark

from ..amplitude import AmplitudeView
from ..cluscatter import ClusterScatterView
from ..missed_spikes import MissedSpikesView
from . import _stop_and_close

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _amplitudes(cluster_ids, load_all=False):
    return None


def _item_texts(view, submenu):
    actions = view.actions.add_view_submenu(submenu).actions()
    return [a.text() for a in actions if not a.isSeparator()]


@mark.parametrize('view_class', [AmplitudeView, MissedSpikesView])
def test_amplitudes_type_menu_text(qtbot, gui, view_class):
    v = view_class(amplitudes={'template': _amplitudes, 'raw_data': _amplitudes})
    v.show()
    v.attach(gui)
    assert _item_texts(v, 'Change amplitudes type') == ['Template', 'Raw data']
    # The name of the action, which its snippet comes from, is the same.
    v.actions.get('Change amplitudes type to raw_data').trigger()
    assert v.amplitudes_type == 'raw_data'
    _stop_and_close(qtbot, v)


def test_cluster_scatter_menu_text(qtbot, gui):
    v = ClusterScatterView(
        cluster_info=lambda c: Bunch(amp=float(c), n_spikes=float(c)),
        cluster_ids=np.arange(3),
        bindings=Bunch({'x_axis': 'amp', 'y_axis': 'amp', 'size': 'amp'}),
    )
    v.show()
    v.attach(gui)
    for dim in ('x_axis', 'y_axis', 'size'):
        assert _item_texts(v, f'Change {dim}') == ['Amp', 'N spikes', 'Toggle log scale']
        v.actions.get(f'Change {dim} to n_spikes').trigger()
        assert getattr(v, dim) == 'n_spikes'
        v.actions.get(f'Toggle log scale for {dim}').trigger()
        assert getattr(v, f'{dim}_log_scale')
    _stop_and_close(qtbot, v)
