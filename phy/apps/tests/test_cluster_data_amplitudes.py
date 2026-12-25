"""Test the amplitude of spikes compared between templates."""

import numpy as np
from phylib.utils import Bunch

from .._cluster_data import (
    comparable_spike_amplitudes,
    template_totals,
    templates_are_normalized,
)


def _model(sorter, rng):
    """Two templates, the second one twice as large, as different sorters save them."""
    size = np.array([50.0, 100.0])
    templates = np.repeat([0, 1], 500)
    # The real amplitude of every spike.
    amplitudes = size[templates] * (1 + 0.1 * rng.normal(size=1000))
    shape = np.array([[0.0, 0.0], [-1.0, -0.5], [0.0, 0.0]])
    if sorter == 'kilosort4':
        # The norm of the spike, and templates that have the size of the unit.
        saved, data = amplitudes * np.linalg.norm(shape), size[:, None, None] * shape
    elif sorter == 'normalized':
        norm = np.linalg.norm(shape)
        saved, data = amplitudes * norm, np.stack([shape, shape]) / norm
    else:
        # The factor from the template to the spike, around 1.
        saved, data = amplitudes / size[templates], size[:, None, None] * shape
    model = Bunch(
        amplitudes=saved,
        spike_templates=templates,
        n_templates=2,
        sparse_templates=Bunch(data=data),
    )
    return model, amplitudes, lambda t: np.ptp(data[t], axis=0).max()


def test_comparable_spike_amplitudes():
    spike_ids = np.arange(0, 1000, 3)
    for sorter in ('kilosort4', 'normalized', 'factor'):
        model, expected, template_amplitude = _model(sorter, np.random.default_rng(0))
        totals = template_totals(model)
        normalized = templates_are_normalized(model, totals)
        assert normalized == (sorter == 'normalized')
        found = comparable_spike_amplitudes(
            model, spike_ids, totals, normalized, template_amplitude
        )
        np.testing.assert_allclose(found, expected[spike_ids], rtol=0.01)


def test_comparable_spike_amplitudes_missing():
    model, _, template_amplitude = _model('kilosort4', np.random.default_rng(0))
    totals = template_totals(model)
    args = (totals, False, lambda t: np.nan if t else template_amplitude(t))
    found = comparable_spike_amplitudes(model, np.array([0, 999]), *args)
    assert np.isfinite(found[0]) and np.isnan(found[1])
    assert not len(comparable_spike_amplitudes(model, np.array([], dtype=int), *args))
    model.amplitudes = None
    assert comparable_spike_amplitudes(model, np.array([0]), *args) is None
