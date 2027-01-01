"""Regression tests of the firing rate used by the sliding refractory period metric."""

import numpy as np
from pytest import approx, mark

from .._quality_metrics import RP_FAIL, RP_PASS, RP_TOO_FEW, sliding_refractory
from .test_quality_metrics import SAMPLE_RATE, _spike_train


@mark.parametrize('n_spikes', [2, 3, 5])
def test_a_few_close_spikes_do_not_pass(n_spikes):
    """Spikes within a few ms: their only pairs are violations."""
    st = 100 + np.arange(n_spikes) * 0.001
    r = sliding_refractory(st, SAMPLE_RATE)
    assert r.status == RP_TOO_FEW
    assert r.min_contamination is None


def test_two_bursts_a_second_apart_do_not_pass():
    """The few pairs at 1 to 2 s do not make a huge rate."""
    st = np.array([10.0, 10.001, 11.0005, 11.0015])
    assert sliding_refractory(st, SAMPLE_RATE).status != RP_PASS


@mark.parametrize('end', ['slow', 'stray spikes'])
@mark.parametrize('contamination, status', [(0.05, RP_PASS), (0.25, RP_FAIL)])
def test_rate_change_does_not_change_the_verdict(end, contamination, status):
    active = _spike_train(20, 600, 0.002, contamination, seed=0)
    steady = sliding_refractory(active, SAMPLE_RATE)
    if end == 'slow':
        rest = 600 + _spike_train(0.5, 3000, 0.002, contamination, seed=1)
    else:
        rest = np.array([3500.0, 3550.0, 3599.0])
    r = sliding_refractory(np.r_[active, rest], SAMPLE_RATE)
    assert steady.status == r.status == status
    assert r.min_contamination == approx(steady.min_contamination, abs=1.5)


@mark.parametrize('duration', [20, 60, 3600])
def test_rate_of_a_steady_train(duration):
    """For a steady train, the rate is the number of spikes over the duration."""
    st = _spike_train(40, duration, 0.002, 0.0, seed=3)
    r = sliding_refractory(st, SAMPLE_RATE)
    assert r.firing_rate == approx(len(st) / duration, rel=0.05)
    assert r.status == RP_PASS
