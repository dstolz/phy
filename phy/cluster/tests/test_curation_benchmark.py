"""Tests of the scores of proposals of curation actions."""

import numpy as np
from pytest import approx, raises

from .._curation_benchmark import (
    SCORE_KEYS,
    DatasetTruth,
    label_effort,
    proposal_outcomes,
    score_outcomes,
    validate_proposal,
    wilson_lower,
)
from .._curation_replay import derive_truth

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


def _clusters(*counts):
    return np.concatenate([np.full(n, c, dtype=np.int64) for c, n in counts])


def _record():
    """Clusters 0 and 1 merged in 10 (good), cluster 2 cut in 11 (good) and 12 (noise),
    cluster 3 noise, cluster 4 mua, cluster 5 without a group."""
    initial = _clusters((0, 100), (1, 50), (2, 200), (3, 40), (4, 60), (5, 30))
    final = np.concatenate(
        [
            _clusters((10, 150)),
            _clusters((11, 120), (12, 80)),
            _clusters((3, 40), (4, 60), (5, 30)),
        ]
    )
    groups = {10: 'good', 11: 'good', 12: 'noise', 3: 'noise', 4: 'mua'}
    truth, split_spikes = derive_truth(initial, final, groups=groups)
    return {'truth': truth, 'log': None}, split_spikes


class _Spikes:
    def __init__(self, split_spikes):
        self.split_spikes = split_spikes

    def get(self, initial_id, final_id):
        return self.split_spikes.get(f'{initial_id}_{final_id}')


def _label(unit_id, value, confidence=1.0):
    return {'kind': 'label', 'unit_ids': [unit_id], 'value': value, 'confidence': confidence}


def _by_item(outcomes):
    return {(o['key'], o['item']): o for o in outcomes}


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_wilson_lower():
    assert wilson_lower(0, 0) == 0
    # Few proposals, all correct, do not show a high precision.
    assert wilson_lower(10, 10) == approx(0.7225, abs=1e-3)
    assert wilson_lower(1000, 1000) > 0.996
    assert wilson_lower(990, 1000) == approx(0.9817, abs=1e-3)
    assert wilson_lower(0, 10) == 0
    assert wilson_lower(5, 10) < 0.5 < wilson_lower(90, 100)


def test_validate_proposal():
    proposal = validate_proposal({'kind': 'label', 'unit_ids': (np.int64(3),), 'value': 'noise'})
    assert proposal == {'kind': 'label', 'unit_ids': [3], 'value': 'noise', 'confidence': 1.0}
    assert type(proposal['unit_ids'][0]) is int
    kept = validate_proposal(
        {'kind': 'merge', 'unit_ids': [1, 2], 'confidence': '0.5', 'rationale': 'same shape'}
    )
    assert kept['confidence'] == 0.5 and kept['rationale'] == 'same shape'

    for proposal, message in (
        ([], 'must be an object'),
        ({'kind': 'delete', 'unit_ids': [1]}, 'kind of a proposal'),
        ({'kind': 'split'}, 'list of cluster ids'),
        ({'kind': 'split', 'unit_ids': []}, 'list of cluster ids'),
        ({'kind': 'split', 'unit_ids': ['a']}, 'list of cluster ids'),
        ({'kind': 'merge', 'unit_ids': [1]}, 'two clusters or more'),
        ({'kind': 'merge', 'unit_ids': [1, 1]}, 'names a cluster twice'),
        ({'kind': 'label', 'unit_ids': [1], 'value': 'unsorted'}, 'value of a label'),
        ({'kind': 'split', 'unit_ids': [1], 'confidence': 'high'}, 'must be a number'),
        ({'kind': 'split', 'unit_ids': [1], 'confidence': 1.5}, 'between 0 and 1'),
    ):
        with raises(ValueError, match=message):
            validate_proposal(proposal)


def test_dataset_truth():
    record, _ = _record()
    truth = DatasetTruth(record)
    # The clusters of a merge have the group of what they became; a cluster that was cut in
    # two has none, and neither has a cluster that the person gave none.
    assert truth.labels == {0: 'good', 1: 'good', 3: 'noise', 4: 'mua'}
    assert truth.merge_pairs == {(0, 1)}
    assert truth.split_units == {2} and truth.trimmed_units == set()
    assert truth.whole == {0, 1, 3, 4, 5}
    assert truth.split_parts == {2: [12]}
    assert truth.n_truth() == {
        'label:good': 2,
        'label:mua': 1,
        'label:noise': 1,
        'merge': 1,
        'split': 1,
    }
    assert set(truth.n_truth()) == set(SCORE_KEYS)


def test_proposal_outcomes():
    record, split_spikes = _record()
    truth = DatasetTruth(record)
    proposals = [
        _label(0, 'good', 0.9),
        _label(3, 'good', 0.6),
        # Two proposals about one cluster: the most confident one is scored.
        _label(3, 'noise', 0.8),
        # About a cluster that was cut, one without a group, and one that does not exist.
        _label(2, 'good'),
        _label(5, 'noise'),
        _label(99, 'noise'),
        {'kind': 'merge', 'unit_ids': [0, 1, 3], 'confidence': 0.7},
        {'kind': 'merge', 'unit_ids': [2, 3], 'confidence': 0.7},
        {'kind': 'split', 'unit_ids': [2, 4], 'confidence': 0.5},
        {'kind': 'split', 'unit_ids': [99], 'confidence': 0.5},
    ]
    outcomes, n_unscorable = proposal_outcomes(truth, list(map(validate_proposal, proposals)))

    assert n_unscorable == 5
    by_item = _by_item(outcomes)
    assert set(by_item) == {
        ('label:good', 0),
        ('label:noise', 3),
        ('merge', (0, 1)),
        ('merge', (0, 3)),
        ('merge', (1, 3)),
        ('split', 2),
        ('split', 4),
    }
    assert by_item['label:good', 0] == {
        'key': 'label:good',
        'item': 0,
        'confidence': 0.9,
        'correct': True,
        'truth': 'good',
    }
    assert by_item['label:noise', 3]['confidence'] == 0.8
    # Every pair of a merge of three clusters is a proposal.
    correct = {item: outcome['correct'] for item, outcome in by_item.items()}
    assert correct['merge', (0, 1)] and not correct['merge', (0, 3)]
    assert correct['split', 2] and not correct['split', 4]


def test_proposal_outcomes_spikes_of_a_split():
    record, split_spikes = _record()
    truth = DatasetTruth(record)
    taken = split_spikes['2_12']
    assert len(taken) == 80

    def overlap(spike_ids, unit_id=2):
        proposal = validate_proposal(
            {'kind': 'split', 'unit_ids': [unit_id], 'spike_ids': list(spike_ids)}
        )
        (outcome,), _ = proposal_outcomes(truth, [proposal], _Spikes(split_spikes))
        return outcome['overlap']

    assert overlap(taken) == 1.0
    # 40 of the 80 spikes taken, and 40 others: 40 in common out of 120.
    assert overlap([*taken[:40], *range(150, 190)]) == approx(1 / 3, abs=1e-6)
    assert overlap(range(150, 160)) == 0
    # A cluster that the person did not split.
    assert overlap(range(350, 360), unit_id=3) == 0

    # Without the spikes of the person, or of the proposal, no overlap is given.
    proposal = validate_proposal({'kind': 'split', 'unit_ids': [2], 'spike_ids': [1]})
    assert 'overlap' not in proposal_outcomes(truth, [proposal])[0][0]
    proposal = validate_proposal({'kind': 'split', 'unit_ids': [2]})
    assert 'overlap' not in proposal_outcomes(truth, [proposal], _Spikes(split_spikes))[0][0]


def test_score_outcomes():
    outcomes = [
        *(
            {'key': 'label:noise', 'item': k, 'confidence': 0.995, 'correct': True}
            for k in range(1000)
        ),
        *(
            {
                'key': 'label:noise',
                'item': 1000 + k,
                'confidence': 0.7,
                'correct': k < 80,
                'truth': 'noise' if k < 80 else ('good' if k < 85 else 'mua'),
            }
            for k in range(100)
        ),
        {'key': 'merge', 'item': (0, 1), 'confidence': 0.9, 'correct': True},
        {'key': 'split', 'item': 2, 'confidence': 0.5, 'correct': True, 'overlap': 0.6},
        {'key': 'split', 'item': 3, 'confidence': 0.5, 'correct': True, 'overlap': 0.2},
        {'key': 'split', 'item': 4, 'confidence': 0.5, 'correct': False, 'overlap': 0.0},
    ]
    n_truth = {'label:noise': 1200, 'label:good': 50, 'merge': 4, 'split': 2}
    scores = score_outcomes(outcomes, n_truth, thresholds=(0.0, 0.5, 0.9, 0.99))

    assert set(scores) == set(SCORE_KEYS)
    noise = scores['label:noise']
    assert (noise['n'], noise['n_correct'], noise['n_truth']) == (1100, 1080, 1200)
    assert noise['precision'] == approx(1080 / 1100, abs=1e-6)
    assert noise['recall'] == approx(0.9)
    assert [row['n'] for row in noise['by_confidence']] == [1100, 1100, 1000, 1000]
    confident = noise['by_confidence'][-1]
    assert confident == {
        'threshold': 0.99,
        'n': 1000,
        'n_correct': 1000,
        'precision': 1.0,
        'precision_lower': approx(wilson_lower(1000, 1000), abs=1e-6),
        'coverage': approx(1000 / 1200, abs=1e-6),
        'wrong': {},
    }
    # What the clusters wrongly called noise are for the person: units that would be lost.
    assert noise['by_confidence'][0]['wrong'] == {'good': 5, 'mua': 15}
    assert 'wrong' not in scores['merge']['by_confidence'][0]
    # Usable without review from the lowest confidence that is right often enough.
    assert noise['operating_point']['threshold'] == 0.9
    assert (
        score_outcomes(outcomes, n_truth, target_precision=0.999)['label:noise']['operating_point']
        is None
    )

    # No proposal of a kind, and too few proposals to trust.
    good = scores['label:good']
    assert (good['n'], good['precision'], good['recall']) == (0, None, 0.0)
    assert good['operating_point'] is None
    assert scores['label:mua']['recall'] is None
    merge = scores['merge']
    assert (merge['precision'], merge['recall']) == (1.0, 0.25)
    assert merge['operating_point'] is None
    split = scores['split']
    assert split['precision'] == approx(2 / 3, abs=1e-6) and split['recall'] == 1.0
    # Of the clusters that were split.
    assert split['mean_spike_overlap'] == approx(0.4)
    assert 'mean_spike_overlap' not in merge


def test_label_effort():
    record, _ = _record()
    assert all(entry['n'] == 0 for entry in label_effort(record, []).values())

    def event(seq, cluster_ids, value, effort_s, **extra):
        return {
            'seq': seq,
            'session': 0,
            't': float(seq),
            'type': 'label',
            'field': 'group',
            'cluster_ids': cluster_ids,
            'value': value,
            'effort_s': effort_s,
            **extra,
        }

    record['log'] = {
        'events': [
            event(0, [3], 'noise', 10.0),
            event(1, [4], 'mua', 20.0),
            # The merged cluster, under the id that the merge gave it: both of its clusters.
            event(2, [10], 'good', 30.0),
            # Undone, not saved, part of another action, or about a cluster that only existed
            # in between: not actions whose time can be saved.
            event(3, [3], 'good', 5.0, undone=True),
            event(4, [3], 'good', 5.0, persisted=False),
            {**event(5, [12], 'noise', 0.0), 'part_of': 'split'},
            event(6, [77], 'noise', 5.0),
            {'seq': 7, 'session': 0, 't': 7.0, 'type': 'merge', 'effort_s': 9.0},
        ]
    }
    for entry in record['log']['events']:
        if entry.get('part_of'):
            entry.pop('effort_s')
    outcomes = [
        {'key': 'label:noise', 'item': 3, 'confidence': 0.99, 'correct': True},
        {'key': 'label:good', 'item': 0, 'confidence': 0.9, 'correct': True},
        {'key': 'label:good', 'item': 1, 'confidence': 0.6, 'correct': True},
        {'key': 'label:good', 'item': 4, 'confidence': 0.99, 'correct': False},
    ]

    effort = label_effort(record, outcomes)
    assert effort == {
        'good': {'n': 1, 'seconds': 30.0, 'n_covered': 1, 'seconds_covered': 30.0},
        'mua': {'n': 1, 'seconds': 20.0, 'n_covered': 0, 'seconds_covered': 0.0},
        'noise': {'n': 1, 'seconds': 10.0, 'n_covered': 1, 'seconds_covered': 10.0},
    }
    # Above a confidence that one of the two merged clusters does not reach.
    effort = label_effort(record, outcomes, threshold=0.8)
    assert effort['good']['n_covered'] == 0 and effort['noise']['n_covered'] == 1
