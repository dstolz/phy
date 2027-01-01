"""Regression tests of the code review: the scores of the unit classifier."""

import numpy as np
from pytest import approx, importorskip

from phy.cluster._unit_classifier import _scores

importorskip('sklearn')


def test_macro_f1_averages_the_groups_that_are_there():
    y = np.array(['good', 'mua'] * 5, dtype='<U5')
    assert _scores(y, y)['macro_f1'] == 1
    # A group that is predicted but that no cluster has counts.
    predicted = y.copy()
    predicted[0] = 'noise'
    scores = _scores(y, predicted)
    assert scores['macro_f1'] == approx(
        np.mean([scores['per_class'][name]['f1'] for name in ('good', 'mua', 'noise')])
    )
