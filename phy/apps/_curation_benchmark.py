"""Benchmark of proposals of curation actions on a replay set.

`curation_benchmark` backs `phy curation-benchmark`: it scores files of proposals, and the
baselines that phy can already compute, against what a person did to the datasets of a replay
set (`phy curation-replay`). The scores say which actions an automation may take without
review, and how much work that saves.

The baselines are what any new proposer has to beat:

- `ks-label`: the sorter's own label of every cluster, as its group.
- `classifier`: the group that the unit classifier suggests, by a model trained without the
  dataset, and without any dataset of the same group (`group_by`) of recordings.
- `similarity`: a merge of every pair of clusters whose templates the sorter finds similar.
- `amplitude-dip`: a split of every cluster whose spike amplitudes are not unimodal.

Nothing is written in the dataset directories.

"""

import json
import logging
import re
from pathlib import Path

import numpy as np

from phy.cluster._curation_benchmark import (
    PROPOSAL_SCHEMA_VERSION,
    SCORE_KEYS,
    TARGET_PRECISION,
    DatasetTruth,
    label_effort,
    proposal_outcomes,
    score_outcomes,
    validate_proposal,
)
from phy.cluster._curation_replay import GROUPS

from ._curation_replay import read_replay
from ._proposition_io import write_json_atomic

logger = logging.getLogger(__name__)

BASELINES = ('ks-label', 'classifier', 'similarity', 'amplitude-dip')
# The least similarity of two templates for the `similarity` baseline to propose their merge.
MIN_SIMILARITY = 0.5
SORTER_GROUPS = {'good': 'good', 'mua': 'mua', 'noise': 'noise'}


# ------------------------------------------------------------------------------
# Proposals
# ------------------------------------------------------------------------------


def read_proposals(path):
    """Return `{dataset_id: [proposals]}` from a file of proposals, or from every `.json` file
    of a directory.

    A file holds `{"dataset_id": ..., "proposals": [...]}`, or `{"datasets": [...]}` with a
    list of such objects. A proposal is described in `phy/cluster/_curation_benchmark.py`.

    """
    path = Path(path)
    files = sorted(path.glob('*.json')) if path.is_dir() else [path]
    if not files:
        raise ValueError(f'No .json file of proposals in {path}.')
    out = {}
    for file in files:
        try:
            with file.open(encoding='utf8') as stream:
                document = json.load(stream)
        except (OSError, ValueError) as e:
            raise ValueError(f'{file} cannot be read as JSON: {e}') from e
        if not isinstance(document, dict):
            raise ValueError(f'{file}: a file of proposals holds an object.')
        datasets = document.get('datasets', [document])
        for dataset in datasets:
            if not isinstance(dataset, dict) or not isinstance(dataset.get('proposals'), list):
                raise ValueError(f'{file}: a dataset needs `dataset_id` and a list `proposals`.')
            dataset_id = dataset.get('dataset_id')
            if not isinstance(dataset_id, str) or not dataset_id:
                raise ValueError(f'{file}: a dataset needs `dataset_id`.')
            for index, proposal in enumerate(dataset['proposals']):
                try:
                    out.setdefault(dataset_id, []).append(validate_proposal(proposal))
                except ValueError as e:
                    raise ValueError(
                        f'{file}, dataset {dataset_id}, proposal {index}: {e}.'
                    ) from e
    return out


def write_proposals(path, proposals, source):
    """Write `{dataset_id: [proposals]}` as one file of proposals."""
    write_json_atomic(
        path,
        {
            'schema_version': PROPOSAL_SCHEMA_VERSION,
            'source': source,
            'datasets': [
                {'dataset_id': dataset_id, 'proposals': items}
                for dataset_id, items in sorted(proposals.items())
            ],
        },
    )


def group_names(records, group_by=None):
    """Return the group of recordings of every dataset: what the regular expression `group_by`
    finds in the path of the dataset (its first group, if it has one), such as the name of
    the animal, or the dataset itself.

    Datasets of one animal share neurons from one day to the next: a model must be measured
    on animals that it did not learn from.

    """
    pattern = re.compile(group_by) if group_by else None
    names = {}
    for record in records:
        name = record['dataset_id']
        if pattern is not None:
            match = pattern.search(record['dataset_path'].replace('\\', '/'))
            if match is not None:
                name = match.group(1) if match.groups() else match.group(0)
        names[record['dataset_id']] = name
    return names


# ------------------------------------------------------------------------------
# Baselines
# ------------------------------------------------------------------------------


def ks_label_proposals(records):
    """The sorter's label of every cluster, as a certain proposal of its group."""
    proposals = {}
    for record in records:
        items = [
            {
                'kind': 'label',
                'unit_ids': [unit['id']],
                'value': SORTER_GROUPS[unit['sorter_label']],
                'confidence': 1.0,
                'source': 'ks-label',
            }
            for unit in record['truth']['initial_units']
            if unit['sorter_label'] in SORTER_GROUPS
        ]
        if items:
            proposals[record['dataset_id']] = items
    return proposals


def classifier_proposals(records, groups, config_dir=None, echo=None, group_by=None):
    """The group that the unit classifier suggests for every cluster, by a model that was
    trained without the dataset and without the datasets of the same group of recordings.

    The training data hold the clusters as they were saved. A cluster of the sorter takes the
    suggestion of the saved cluster that holds it, unless it was cut in two.

    `groups` has the datasets of the replay set. With `group_by`, the other datasets of the
    training data get their group from their own path, and those that do not say where they
    were are left out: they could be recordings of the animal that is scored.

    """
    from phy.cluster._unit_classifier import (
        CLASSES,
        benchmark_configs,
        benchmark_unit_classifier,
        sklearn_version,
    )

    from ._classifier_io import read_dataset_entries, read_settings, store_dir, training_set

    sklearn_version()
    store = store_dir(config_dir)
    entries, _ = read_dataset_entries(store)
    settings = read_settings(store)
    if group_by:
        others = [entry for entry in entries if entry.dataset_id not in groups]
        unknown = {e.dataset_id for e in others if not e.metadata.get('dataset_path')}
        if unknown:
            (echo or logger.warning)(
                f'{len(unknown)} datasets of the training data do not say where they were: left '
                'out, as their group of recordings is not known.'
            )
        entries = [entry for entry in entries if entry.dataset_id not in unknown]
        located = [
            {'dataset_id': e.dataset_id, 'dataset_path': e.metadata['dataset_path']}
            for e in others
            if e.dataset_id not in unknown
        ]
        groups = {**group_names(located, group_by), **groups}
    data = training_set(entries, settings['options']['correction_weight'])
    if not len(data.y):
        raise ValueError(f'The unit classifier has no training data in {store}.')
    # The model that is in use, alone: the other models are compared by `classifier-benchmark`.
    config = benchmark_configs(settings)[0]
    held_out = np.array([groups.get(dataset_id, dataset_id) for dataset_id in data.groups])
    _, predictions = benchmark_unit_classifier(
        data.X,
        data.W,
        data.y,
        held_out,
        sample_weight=data.sample_weight,
        configs=(config,),
        return_predictions=True,
        progress=echo,
    )
    probabilities = predictions[config[0]]
    by_cluster = {}
    for row, (dataset_id, cluster_id) in enumerate(zip(data.groups, data.cluster_ids)):
        if np.all(np.isfinite(probabilities[row])):
            best = int(np.argmax(probabilities[row]))
            by_cluster[str(dataset_id), int(cluster_id)] = (
                CLASSES[best],
                float(probabilities[row, best]),
            )
    proposals = {}
    for record in records:
        dataset_id = record['dataset_id']
        items = []
        for unit in record['truth']['initial_units']:
            suggestion = by_cluster.get((dataset_id, unit['final_id']))
            if suggestion is None or unit['split']:
                continue
            items.append(
                {
                    'kind': 'label',
                    'unit_ids': [unit['id']],
                    'value': suggestion[0],
                    'confidence': round(suggestion[1], 6),
                    'source': f'classifier ({config[0]})',
                }
            )
        if items:
            proposals[dataset_id] = items
    return proposals


def similarity_proposals(records, min_similarity=MIN_SIMILARITY):
    """A merge of every pair of clusters whose templates the sorter finds similar, with the
    similarity as confidence. Reads `similar_templates.npy` of every dataset."""
    proposals = {}
    for record in records:
        path = Path(record['dataset_path']) / 'similar_templates.npy'
        if not path.exists():
            continue
        similarity = np.load(path, mmap_mode='r')
        unit_ids = [u['id'] for u in record['truth']['initial_units'] if u['id'] < len(similarity)]
        block = np.asarray(similarity[np.ix_(unit_ids, unit_ids)], dtype=np.float64)
        rows, columns = np.nonzero(np.triu(block >= min_similarity, k=1))
        items = [
            {
                'kind': 'merge',
                'unit_ids': [unit_ids[i], unit_ids[j]],
                'confidence': round(float(min(max(block[i, j], 0.0), 1.0)), 6),
                'source': 'similarity',
            }
            for i, j in zip(rows.tolist(), columns.tolist())
        ]
        if items:
            proposals[record['dataset_id']] = items
    return proposals


def amplitude_dip_proposals(records):
    """A split of every cluster whose spike amplitudes are not unimodal, by the dip test of
    the quality columns, with one minus its p-value as confidence. Reads `amplitudes.npy` and
    `spike_templates.npy` of every dataset."""
    from phy.cluster._quality_metrics import bimodality_test

    proposals = {}
    for record in records:
        dir_path = Path(record['dataset_path'])
        paths = dir_path / 'amplitudes.npy', dir_path / 'spike_templates.npy'
        if not all(path.exists() for path in paths):
            continue
        amplitudes = np.load(paths[0]).ravel()
        templates = np.load(paths[1]).ravel()
        if len(amplitudes) != len(templates):
            continue
        order = np.argsort(templates, kind='stable')
        sorted_templates = templates[order]
        items = []
        for unit in record['truth']['initial_units']:
            lo, hi = np.searchsorted(sorted_templates, [unit['id'], unit['id'] + 1])
            # In the order of the spikes, which the test samples over the whole recording.
            test = bimodality_test(amplitudes[order[lo:hi]])
            if test.p is None:
                continue
            items.append(
                {
                    'kind': 'split',
                    'unit_ids': [unit['id']],
                    'confidence': round(float(1.0 - test.p), 6),
                    'source': 'amplitude-dip',
                }
            )
        if items:
            proposals[record['dataset_id']] = items
    return proposals


def _has_same_files(record):
    """Whether the directory of a dataset still holds the sorting that was replayed: the same
    clusters of the sorter, with the same numbers of spikes."""
    dir_path = Path(record['dataset_path'])
    # The names that phylib reads.
    for pattern in ('spike_templates.npy', 'spikes.templates*.npy'):
        for path in sorted(dir_path.glob(pattern)):
            ids, counts = np.unique(np.load(path), return_counts=True)
            return dict(zip(ids.tolist(), counts.tolist())) == {
                unit['id']: unit['n_spikes'] for unit in record['truth']['initial_units']
            }
    return False


def baseline_proposals(name, records, groups, config_dir=None, echo=None, group_by=None):
    """Return the proposals of one of `BASELINES`."""
    if name == 'ks-label':
        return ks_label_proposals(records)
    if name == 'classifier':
        return classifier_proposals(
            records, groups, config_dir=config_dir, echo=echo, group_by=group_by
        )
    if name in ('similarity', 'amplitude-dip'):
        # They read the files of the datasets as they are now.
        same = []
        for record in records:
            if _has_same_files(record):
                same.append(record)
            else:
                (echo or logger.warning)(
                    f'{record["dataset_path"]}: no {name} proposals, as it no longer holds the '
                    'sorting of the replay set. Run `phy curation-replay` again.'
                )
        records = same
    if name == 'similarity':
        return similarity_proposals(records)
    if name == 'amplitude-dip':
        return amplitude_dip_proposals(records)
    raise ValueError(f'Unknown baseline `{name}`: choose among {", ".join(BASELINES)}.')


# ------------------------------------------------------------------------------
# Scores
# ------------------------------------------------------------------------------


def score_proposals(replay, proposals, groups, target_precision=TARGET_PRECISION):
    """Score the proposals of one source on a replay set.

    Parameters
    ----------
    replay : list
        Pairs `(record, split_spikes)`, as `read_replay` yields them.
    proposals : dict
        `{dataset_id: [proposals]}`.
    groups : dict
        The group of recordings of every dataset (`group_names`).

    Returns
    -------
    result : dict
        `scores` (`score_outcomes`, over all the datasets), `n_datasets` with proposals,
        `n_unscorable`, `unknown_datasets` (proposals about datasets that the replay set does
        not have), `effort` (the work on groups that the correct proposals above each
        operating point would have saved, `label_effort`), and `groups`: for every kind, the
        lowest precision above its operating point among the groups of recordings.

    """
    known = {record['dataset_id'] for record, _ in replay}
    n_truth = dict.fromkeys(SCORE_KEYS, 0)
    outcomes, by_dataset = [], {}
    n_unscorable = n_datasets = 0
    for record, split_spikes in replay:
        truth = DatasetTruth(record)
        for key, n in truth.n_truth().items():
            n_truth[key] += n
        items = proposals.get(record['dataset_id'])
        if not items:
            continue
        n_datasets += 1
        scored, unscorable = proposal_outcomes(truth, items, split_spikes)
        n_unscorable += unscorable
        by_dataset[record['dataset_id']] = scored
        outcomes.extend(scored)
    scores = score_outcomes(outcomes, n_truth, target_precision=target_precision)

    effort = {
        group: {'n': 0, 'seconds': 0.0, 'n_covered': 0, 'seconds_covered': 0.0} for group in GROUPS
    }
    worst = {}
    for record, _ in replay:
        dataset_id = record['dataset_id']
        scored = by_dataset.get(dataset_id, [])
        # Above the operating point of each group, or nothing if it has none.
        trusted = []
        for outcome in scored:
            point = scores[outcome['key']]['operating_point']
            if point is not None and outcome['confidence'] >= point['threshold']:
                trusted.append(outcome)
                tally = worst.setdefault(outcome['key'], {}).setdefault(
                    groups.get(dataset_id, dataset_id), [0, 0]
                )
                tally[0] += outcome['correct']
                tally[1] += 1
        for group, entry in label_effort(record, trusted).items():
            for name, value in entry.items():
                effort[group][name] += value
    for entry in effort.values():
        entry['seconds'] = round(entry['seconds'], 3)
        entry['seconds_covered'] = round(entry['seconds_covered'], 3)
    by_group = {}
    for key, tallies in worst.items():
        name, (n_correct, n) = min(tallies.items(), key=lambda item: item[1][0] / item[1][1])
        by_group[key] = {
            'n_groups': len(tallies),
            'worst_group': name,
            'worst_precision': round(n_correct / n, 6),
            'worst_n': n,
        }
    return {
        'scores': scores,
        'n_datasets': n_datasets,
        'n_unscorable': n_unscorable,
        'unknown_datasets': sorted(set(proposals) - known),
        'effort': effort,
        'groups': by_group,
    }


def _percent(value):
    return '-' if value is None else f'{100 * value:.1f}%'


def format_result(name, result, target_precision=TARGET_PRECISION):
    """The lines of the report of one source of proposals."""
    lines = [
        '',
        f'{name}: proposals for {result["n_datasets"]} datasets'
        + (f', {result["n_unscorable"]} that cannot be scored' if result['n_unscorable'] else '')
        + '.',
    ]
    if result['unknown_datasets']:
        lines.append(
            f'  {len(result["unknown_datasets"])} datasets of the proposals are not in the '
            'replay set.'
        )
    header = (
        f'  {"":13s} {"proposed":>9s} {"correct":>8s} {"precision":>10s} {"recall":>8s}   '
        f'usable without review (precision at least {target_precision:.0%})'
    )
    lines.append(header)
    for key in SCORE_KEYS:
        score = result['scores'][key]
        if not score['n']:
            continue
        point = score['operating_point']
        if point is None:
            usable = 'at no confidence'
        else:
            usable = (
                f'from confidence {point["threshold"]:g}: {point["n"]} proposals, '
                f'{_percent(point["precision"])} correct (at least '
                f'{_percent(point["precision_lower"])}), {_percent(point["coverage"])} of the '
                f'{score["n_truth"]} decisions'
            )
            group = result['groups'].get(key)
            if group is not None and group['n_groups'] > 1:
                usable += (
                    f'; worst of {group["n_groups"]} groups of recordings: '
                    f'{_percent(group["worst_precision"])} of {group["worst_n"]}'
                )
        lines.append(
            f'  {key:13s} {score["n"]:9d} {score["n_correct"]:8d} '
            f'{_percent(score["precision"]):>10s} {_percent(score["recall"]):>8s}   {usable}'
        )
        mistakes = score['by_confidence'][0].get('wrong')
        if mistakes:
            # What the clusters wrongly given this group really are: units called noise are lost.
            listed = ', '.join(f'{n} {group}' for group, n in mistakes.items())
            lines.append(f'  {"":13s} the wrong ones are, for the person: {listed}')
            if point is not None and point['wrong'] != mistakes:
                listed = ', '.join(f'{n} {group}' for group, n in point['wrong'].items()) or 'none'
                lines.append(
                    f'  {"":13s} from confidence {point["threshold"]:g}, the wrong ones are: {listed}'
                )
        if 'mean_spike_overlap' in score:
            lines.append(
                f'  {"":13s} the spikes proposed overlap those taken by '
                f'{_percent(score["mean_spike_overlap"])} on average'
            )
    saved = [
        f'{entry["n_covered"]} of {entry["n"]} {group} actions '
        f'({entry["seconds_covered"] / 3600:.2f} of {entry["seconds"] / 3600:.2f} h)'
        for group, entry in result['effort'].items()
        if entry['n']
    ]
    if saved and any(entry['n_covered'] for entry in result['effort'].values()):
        lines.append(
            '  Work on groups that the usable proposals would have done: ' + ', '.join(saved) + '.'
        )
    return lines


def curation_benchmark(
    replay_dir,
    proposals=(),
    baselines=(),
    group_by=None,
    target_precision=TARGET_PRECISION,
    output=None,
    write_baselines=None,
    config_dir=None,
    echo=print,
):
    """Score proposals of curation actions on a replay set.

    Parameters
    ----------
    replay_dir : str or Path
        The directory that `phy curation-replay` wrote.
    proposals : list
        Files or directories of proposals (`read_proposals`).
    baselines : list
        Names among `BASELINES`.
    group_by : str, optional
        A regular expression that finds the group of recordings of a dataset in its path.
    target_precision : float
        The precision that proposals need to be usable without review.
    output : str or Path, optional
        Also write the report as JSON.
    write_baselines : str or Path, optional
        A directory in which to write the proposals of the baselines, one file for each.

    Returns the report.

    """
    if not 0 < target_precision <= 1:
        raise ValueError('The target precision must be above 0 and at most 1.')
    unknown = [name for name in baselines if name not in BASELINES]
    if unknown:
        raise ValueError(f'Unknown baseline `{unknown[0]}`: choose among {", ".join(BASELINES)}.')
    if group_by:
        try:
            re.compile(group_by)
        except re.error as e:
            raise ValueError(f'`{group_by}` is not a regular expression: {e}.') from e
    replay = list(read_replay(replay_dir))
    if not replay:
        raise ValueError(f'{replay_dir} holds no replay set: run `phy curation-replay` first.')
    if not proposals and not baselines:
        raise ValueError('Give proposals to score, or the name of a baseline.')
    # Before any long computation: a wrong file changes nothing.
    sources = [(str(path), read_proposals(path)) for path in proposals]
    records = [record for record, _ in replay]
    groups = group_names(records, group_by)
    n_groups = len(set(groups.values()))
    echo(
        f'{len(records)} datasets in the replay set, in {n_groups} groups of recordings'
        + ('.' if group_by else ' (each dataset is its own group: see --group-by).')
    )
    for name in baselines:
        items = baseline_proposals(
            name, records, groups, config_dir=config_dir, echo=echo, group_by=group_by
        )
        sources.append((name, items))
        if write_baselines is not None:
            write_proposals(Path(write_baselines) / f'{name}.json', items, name)

    report = {
        'schema_version': PROPOSAL_SCHEMA_VERSION,
        'replay': str(Path(replay_dir).resolve()),
        'n_datasets': len(records),
        'group_by': group_by,
        'n_groups': n_groups,
        'target_precision': target_precision,
        'sources': {},
    }
    for name, items in sources:
        result = score_proposals(replay, items, groups, target_precision=target_precision)
        report['sources'][name] = result
        for line in format_result(name, result, target_precision):
            echo(line)
        if name == 'ks-label':
            units = [unit for record in records for unit in record['truth']['initial_units']]
            n_unknown = sum(unit['sorter_label'] is None for unit in units)
            result['n_without_sorter_label'] = n_unknown
            if n_unknown:
                echo(
                    f"  The sorter's label is not known for {n_unknown} of {len(units)} clusters: "
                    'they have no proposal, and count in the recall.'
                )
    if output is not None:
        write_json_atomic(output, report)
        echo('')
        echo(f'Report written to {output}.')
    return report
