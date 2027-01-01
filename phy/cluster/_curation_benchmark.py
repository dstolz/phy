"""Score proposals of curation actions against what a person did.

A proposal says, for a dataset as the sorter left it, that a cluster should get a group, that
some clusters should be merged, or that a cluster should be split. The replay set
(`phy/cluster/_curation_replay.py`) says what a person did with the same clusters. This module
compares the two: how often a proposal is right, how much of the person's work the proposals
that are right would have done, and from which confidence the proposals can be trusted.

Whatever makes the proposals is scored in the same way: a rule, the unit classifier, or a
language model that looked at the clusters. Pure NumPy and standard library.

A proposal is a dict:

- `kind`: `label`, `merge` or `split`.
- `unit_ids`: the clusters, by the ids that the sorter gave them. One or more clusters for a
  label, two or more for a merge (every pair of them is proposed), one or more for a split.
- `value`: for a label, the group (`good`, `mua` or `noise`).
- `confidence`: between 0 and 1. Without it the proposal counts as certain.
- `spike_ids`: for a split, optionally, the spikes to take out of the cluster.
- `source`, `rationale`: free text, kept and not scored.

"""

import math

import numpy as np

from ._curation_replay import GROUPS, _kept, _Units

PROPOSAL_SCHEMA_VERSION = 1
KINDS = ('label', 'merge', 'split')
# The confidences above which the proposals are scored.
THRESHOLDS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
# A kind of proposal may be applied without review above the lowest confidence from which
# its precision is at least this, counting the uncertainty of the measure against it.
TARGET_PRECISION = 0.99
# The keys of the scores: the labels are scored for each group.
SCORE_KEYS = (*(f'label:{group}' for group in GROUPS), 'merge', 'split')


def wilson_lower(n_correct, n, z=1.96):
    """Return the lower bound of the 95% Wilson interval of a proportion: the precision that
    the proposals have at least, given how few of them were measured."""
    if n <= 0:
        return 0.0
    p = n_correct / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - spread) / (1 + z * z / n))


def validate_proposal(proposal):
    """Return a proposal with its fields checked and its numbers made plain, or raise
    ValueError with what is wrong."""
    if not isinstance(proposal, dict):
        raise ValueError('a proposal must be an object')
    kind = proposal.get('kind')
    if kind not in KINDS:
        raise ValueError(f'the kind of a proposal must be one of {", ".join(KINDS)}, not {kind!r}')
    unit_ids = proposal.get('unit_ids')
    if not isinstance(unit_ids, (list, tuple)) or not unit_ids:
        raise ValueError('`unit_ids` must be a list of cluster ids')
    try:
        unit_ids = [int(c) for c in unit_ids]
    except (TypeError, ValueError):
        raise ValueError('`unit_ids` must be a list of cluster ids') from None
    if len(set(unit_ids)) != len(unit_ids):
        raise ValueError('`unit_ids` names a cluster twice')
    if kind == 'merge' and len(unit_ids) < 2:
        raise ValueError('a merge needs two clusters or more')
    if kind == 'label' and proposal.get('value') not in GROUPS:
        raise ValueError(f'the value of a label must be one of {", ".join(GROUPS)}')
    confidence = proposal.get('confidence', 1.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        raise ValueError('`confidence` must be a number') from None
    if not 0 <= confidence <= 1:
        raise ValueError('`confidence` must be between 0 and 1')
    return {**proposal, 'unit_ids': unit_ids, 'confidence': confidence}


class DatasetTruth:
    """What a person decided about the clusters of one dataset, by the sorter's cluster ids."""

    def __init__(self, record):
        truth = record['truth']
        self.units = {unit['id']: unit for unit in truth['initial_units']}
        # A cluster that was cut in two has no group of its own.
        self.whole = {c for c, unit in self.units.items() if not unit['split']}
        # Only the groups that a person set, where the actions of the dataset are known: a
        # cluster that nobody touched still has the group that the sorter gave it.
        self.labels = {
            c: self.units[c]['group']
            for c in self.whole
            if self.units[c]['group'] in GROUPS and self.units[c].get('group_confirmed', True)
        }
        self.merge_pairs = set()
        for merge in truth['merges']:
            ids = sorted(merge['initial_ids'])
            self.merge_pairs.update((a, b) for k, a in enumerate(ids) for b in ids[k + 1 :])
        # A merged cluster went to the merge almost whole, even when the person took enough
        # spikes out of the result afterwards for it to count as split.
        self.mergeable = self.whole.union(*(merge['initial_ids'] for merge in truth['merges']))
        self.split_units = {c for c, unit in self.units.items() if unit['split']}
        self.trimmed_units = {c for c, unit in self.units.items() if unit['trimmed']}
        self.split_parts = {
            split['initial_id']: [part['final_id'] for part in split['parts'][1:]]
            for split in truth['splits']
        }

    def n_truth(self):
        """The number of decisions of each kind that proposals could have made."""
        counts = {f'label:{group}': 0 for group in GROUPS}
        for group in self.labels.values():
            counts[f'label:{group}'] += 1
        counts['merge'] = len(self.merge_pairs)
        counts['split'] = len(self.split_units)
        return counts


def proposal_outcomes(truth, proposals, split_spikes=None):
    """Return whether every proposal about one dataset agrees with what the person did.

    Parameters
    ----------
    truth : DatasetTruth
    proposals : list
        Valid proposals (`validate_proposal`).
    split_spikes : object, optional
        With a method `get(initial_id, final_id)` that returns the spikes that the person
        took from a cluster, to compare with the `spike_ids` of the split proposals.

    Returns
    -------
    outcomes : list
        One dict for every item that can be scored, with `key` (one of `SCORE_KEYS`), `item`
        (a cluster, or a pair of clusters), `confidence` and `correct`; for a label, `truth`
        is the group that the person gave. When several proposals are about the same item,
        the most confident one is scored.
    n_unscorable : int
        The items about clusters that do not exist, that the person cut in two (and, for a
        merge, did not merge), or that the person gave no group.

    """
    best = {}
    n_unscorable = 0

    def add(key, item, confidence, correct, **extra):
        previous = best.get((key.split(':')[0], item))
        if previous is None or confidence > previous['confidence']:
            best[key.split(':')[0], item] = {
                'key': key,
                'item': item,
                'confidence': confidence,
                'correct': bool(correct),
                **extra,
            }

    for proposal in proposals:
        kind, unit_ids, confidence = proposal['kind'], proposal['unit_ids'], proposal['confidence']
        if kind == 'label':
            for unit_id in unit_ids:
                if unit_id not in truth.labels:
                    n_unscorable += 1
                    continue
                value, group = proposal['value'], truth.labels[unit_id]
                add(f'label:{value}', unit_id, confidence, group == value, truth=group)
        elif kind == 'merge':
            ids = sorted(unit_ids)
            for k, a in enumerate(ids):
                for b in ids[k + 1 :]:
                    if a not in truth.mergeable or b not in truth.mergeable:
                        n_unscorable += 1
                        continue
                    add('merge', (a, b), confidence, (a, b) in truth.merge_pairs)
        else:
            for unit_id in unit_ids:
                if unit_id not in truth.units:
                    n_unscorable += 1
                    continue
                extra = {}
                if proposal.get('spike_ids') is not None and split_spikes is not None:
                    extra['overlap'] = _best_overlap(
                        proposal['spike_ids'], truth, unit_id, split_spikes
                    )
                add('split', unit_id, confidence, unit_id in truth.split_units, **extra)
    return list(best.values()), n_unscorable


def _best_overlap(spike_ids, truth, unit_id, split_spikes):
    """The overlap (intersection over union) of the spikes proposed with the part of the
    cluster that the person took that is most like them. 0 if the person took none."""
    proposed = np.unique(np.asarray(spike_ids, dtype=np.int64))
    overlap = 0.0
    for final_id in truth.split_parts.get(unit_id, ()):
        taken = split_spikes.get(unit_id, final_id)
        if taken is None or not len(taken):
            continue
        common = len(np.intersect1d(proposed, taken, assume_unique=True))
        overlap = max(overlap, common / (len(proposed) + len(taken) - common))
    return round(overlap, 6)


def _wrong_groups(outcomes, threshold):
    """Count the wrong label proposals above a confidence, by the group that the person gave."""
    counts = {}
    for outcome in outcomes:
        if not outcome['correct'] and outcome['confidence'] >= threshold and 'truth' in outcome:
            counts[outcome['truth']] = counts.get(outcome['truth'], 0) + 1
    return dict(sorted(counts.items()))


def score_outcomes(outcomes, n_truth, thresholds=THRESHOLDS, target_precision=TARGET_PRECISION):
    """Return the precision and the coverage of proposals, for each kind.

    Parameters
    ----------
    outcomes : list
        The outcomes of `proposal_outcomes`, of every dataset together.
    n_truth : dict
        For each of `SCORE_KEYS`, the number of decisions that the person made.

    Returns
    -------
    scores : dict
        For each of `SCORE_KEYS`: `n` proposals, `n_correct`, `precision`, `n_truth`,
        `recall`, and `by_confidence`, a row for each threshold with the same numbers among
        the proposals at least that confident, `precision_lower` (the Wilson lower bound) and
        `coverage` (the decisions of the person that those proposals make). `operating_point`
        is the row of the lowest threshold whose `precision_lower` reaches
        `target_precision`, or None: only above it would the proposals be applied unseen.
        For a label, `wrong` counts the wrong proposals by the group that the person gave:
        a unit proposed as noise is lost, which a precision over many noise clusters hides.

    """
    scores = {}
    for key in SCORE_KEYS:
        rows = [outcome for outcome in outcomes if outcome['key'] == key]
        confidences = np.array([row['confidence'] for row in rows], dtype=np.float64)
        correct = np.array([row['correct'] for row in rows], dtype=bool)
        total = int(n_truth.get(key, 0))

        by_confidence = []
        for threshold in thresholds:
            kept = confidences >= threshold
            n, n_correct = int(kept.sum()), int((kept & correct).sum())
            row = {
                'threshold': threshold,
                'n': n,
                'n_correct': n_correct,
                'precision': round(n_correct / n, 6) if n else None,
                'precision_lower': round(wilson_lower(n_correct, n), 6),
                'coverage': round(n_correct / total, 6) if total else None,
            }
            if key.startswith('label:'):
                row['wrong'] = _wrong_groups(rows, threshold)
            by_confidence.append(row)
        n, n_correct = len(rows), int(correct.sum())
        entry = {
            'n': n,
            'n_correct': n_correct,
            'precision': round(n_correct / n, 6) if n else None,
            'n_truth': total,
            'recall': round(n_correct / total, 6) if total else None,
            'by_confidence': by_confidence,
            'operating_point': next(
                (
                    row
                    for row in by_confidence
                    if row['n'] and row['precision_lower'] >= target_precision
                ),
                None,
            ),
        }
        overlaps = [row['overlap'] for row in rows if 'overlap' in row and row['correct']]
        if overlaps:
            # Of the splits proposed with their spikes, for clusters that were split.
            entry['mean_spike_overlap'] = round(float(np.mean(overlaps)), 6)
        scores[key] = entry
    return scores


def label_effort(record, outcomes, threshold=0.0):
    """Return the work on the groups that correct label proposals would have saved.

    Every action of the log that set a group, and that a save kept, is covered when each of
    its clusters has a correct label proposal at least `threshold` confident. Its time is the
    time that the person worked before making it.

    Returns `{group: {n, seconds, n_covered, seconds_covered}}` for the groups, among the
    actions on clusters that the replay understands.

    """
    effort = {
        group: {'n': 0, 'seconds': 0.0, 'n_covered': 0, 'seconds_covered': 0.0} for group in GROUPS
    }
    if not record.get('log'):
        return effort
    units = _Units(record['truth'])
    correct = {
        outcome['item']
        for outcome in outcomes
        if outcome['key'].startswith('label:')
        and outcome['correct']
        and outcome['confidence'] >= threshold
    }
    for event in record['log']['events']:
        if (
            event['type'] != 'label'
            or event.get('field') != 'group'
            or event.get('value') not in GROUPS
            or 'effort_s' not in event
            or not _kept(event)
        ):
            continue
        resolved = [units.resolve(cluster_id) for cluster_id in event['cluster_ids']]
        if not resolved or any(r is None for r in resolved):
            continue
        members = [unit_id for ids, _ in resolved for unit_id in ids]
        entry = effort[event['value']]
        entry['n'] += 1
        entry['seconds'] += event['effort_s']
        if all(unit_id in correct for unit_id in members):
            entry['n_covered'] += 1
            entry['seconds_covered'] += event['effort_s']
    for entry in effort.values():
        entry['seconds'] = round(entry['seconds'], 3)
        entry['seconds_covered'] = round(entry['seconds_covered'], 3)
    return effort
