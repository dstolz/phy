"""Replay set: what was done to curated datasets, read from the files that they keep.

`curation_replay` backs `phy curation-replay`. It writes, for every dataset, the changes that
its curation made (`phy/cluster/_curation_replay.py`): a test set against which any
automation of the curation can be scored. The actions come from the curation journal of the
dataset (`phy/cluster/_journal.py`) and, for the sessions that were made before phy kept a
journal, from its `phy.log`.

A dataset is read without a curation session and without phylib's writes on load, like the
training data of the unit classifier: nothing is created, logged or cached in its directory.

"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from phy.cluster._curation_replay import (
    EFFORT_CAP,
    REPLAY_SCHEMA_VERSION,
    compared_pairs,
    confirm_groups,
    derive_truth,
    drop_foreign_sessions,
    effort_summary,
    mark_persisted,
    mark_superseded,
    merge_parsed,
    parse_journal,
    parse_phy_log,
    reconcile,
    truth_sensitivity,
)
from phy.cluster._journal import JOURNAL_FILENAME, read_journal

from ._classifier import (
    SORTER_LABEL_FIELD,
    _has_spike_clusters,
    _load_model_read_only,
    find_params_paths,
)
from ._classifier_io import _replace_atomically
from ._proposition_io import write_json_atomic
from ._unit_feature_source import dataset_identity
from ._utils import _close_trace_reader

logger = logging.getLogger(__name__)

LOG_FILENAME = 'phy.log'
HISTORY_FILENAME = 'phy_curation_history.jsonl'
SUMMARY_FILENAME = 'summary.json'


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read_saves(dir_path):
    """Return `(session_id, time)` for every save in the curation history of a dataset, the
    time in seconds since 1970. A line that cannot be read is left out."""
    path = Path(dir_path) / HISTORY_FILENAME
    saves = []
    if not path.exists():
        return saves
    with path.open(encoding='utf8', errors='replace') as stream:
        for line in stream:
            try:
                record = json.loads(line)
                if record.get('event') != 'curation_saved':
                    continue
                saved_at = datetime.fromisoformat(record['saved_at'].replace('Z', '+00:00'))
                saves.append((record['session_id'], saved_at.timestamp()))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return saves


def _journal_sorter_labels(journal_events, dataset_id):
    """Return the sorter's labels of the clusters as the sessions of a journal found them.

    phy saves the labels of the clusters that exist then: once a cluster of the sorter was
    merged or split, its label is only in the journal. The first session has the most of them.

    """
    labels = {}
    for event in journal_events:
        if event['type'] == 'session_start' and event.get('dataset_id') == dataset_id:
            for cluster_id, label in (event.get('sorter_labels') or {}).items():
                labels.setdefault(int(cluster_id), label)
    return labels


def replay_dataset(params_path, allow_python_execution=False):
    """Return what the curation of one dataset changed.

    Returns
    -------
    record : dict or None
        The saved state (`truth`), the actions of the journal and of the log (`log`), their
        comparison with the saved state (`reconciliation`), the pairs of clusters that were
        compared (`compared_pairs`) and the time worked (`effort`). None for a dataset that
        was never opened in phy.
    split_spikes : dict
        The spikes that every split took from a cluster, by `<initial id>_<final id>`.
    skipped : str or None
        Why there is no record.

    """
    params_path = Path(params_path)
    # phylib creates `spike_clusters.npy` when it is missing: leave such a dataset untouched.
    if not _has_spike_clusters(params_path.parent):
        return None, {}, 'no spike_clusters.npy: the dataset was never opened in phy'
    model = _load_model_read_only(params_path, allow_python_execution=allow_python_execution)
    try:
        dir_path = Path(model.dir_path)
        dataset_id = dataset_identity(model)
        journal_events = read_journal(dir_path / JOURNAL_FILENAME)
        truth, split_spikes = derive_truth(
            model.spike_templates,
            model.spike_clusters,
            groups=model.metadata.get('group', {}),
            sorter_labels={
                **_journal_sorter_labels(journal_events, dataset_id),
                **model.metadata.get(SORTER_LABEL_FIELD, {}),
            },
        )
        truth['counts']['n_without_sorter_label'] = sum(
            unit['sorter_label'] is None for unit in truth['initial_units']
        )
        sensitivity = truth_sensitivity(model.spike_templates, model.spike_clusters)
    finally:
        # `model.close()` leaves the raw data mapped: an open file cannot be moved or deleted
        # on Windows.
        _close_trace_reader(getattr(model, 'traces', None))
        model.close()

    record = {
        'schema_version': REPLAY_SCHEMA_VERSION,
        'dataset_id': dataset_id,
        'dataset_path': str(dir_path),
        'truth': truth,
        'sensitivity': sensitivity,
        'sources': [],
        'log': None,
        'reconciliation': {
            'reconciled': False,
            'reasons': [f'the dataset has no {JOURNAL_FILENAME} and no {LOG_FILENAME}'],
        },
        'compared_pairs': [],
        'effort': None,
    }
    parsed = None
    saves = read_saves(dir_path)
    log_path = dir_path / LOG_FILENAME
    if log_path.exists():
        with log_path.open(encoding='utf8', errors='replace') as stream:
            parsed = parse_phy_log(stream)
        # The sessions of other datasets that the same process opened afterwards.
        parsed = drop_foreign_sessions(
            parsed,
            dir_path,
            own_sessions=[
                *(session_id for session_id, _ in saves),
                *(event.get('session_id') for event in journal_events),
            ],
            own_paths=[
                event['dataset_path'] for event in journal_events if event.get('dataset_path')
            ],
        )
        if parsed['n_foreign_sessions']:
            logger.info(
                '%s: %d sessions of other datasets left out.',
                log_path,
                parsed['n_foreign_sessions'],
            )
        record['sources'].append('log')
    if journal_events:
        # The sessions that the journal has are read from it: it says more than the log.
        from_journal = parse_journal(journal_events)
        if parsed is None:
            parsed = from_journal
        else:
            n_foreign = parsed['n_foreign_sessions']
            parsed = merge_parsed(parsed, from_journal)
            parsed['n_foreign_sessions'] = n_foreign
        record['sources'].append('journal')
    if parsed is not None:
        mark_persisted(parsed, saves)
        mark_superseded(parsed, dataset_id=dataset_id)
        # Which of the saved groups a person set, and which are still the sorter's.
        confirm_groups(parsed, truth)
        record.update(
            log=parsed,
            n_saves=len(saves),
            reconciliation=reconcile(parsed, truth),
            compared_pairs=compared_pairs(parsed, truth),
            effort=effort_summary(parsed),
        )
    return record, split_spikes, None


def _write_split_spikes(path, split_spikes):
    arrays = {
        key: spike_ids.astype(np.uint32 if spike_ids.max(initial=0) < 2**32 else np.int64)
        for key, spike_ids in split_spikes.items()
    }

    def write(tmp):
        # A file name would get `.npz` appended.
        with open(tmp, 'wb') as stream:
            np.savez_compressed(stream, **arrays)

    _replace_atomically(path, write)


def _summary_row(record):
    counts = record['truth']['counts']
    effort = record['effort']
    return {
        'dataset_id': record['dataset_id'],
        'dataset_path': record['dataset_path'],
        'counts': counts,
        'has_log': record['log'] is not None,
        'reconciled': record['reconciliation']['reconciled'],
        'reasons': record['reconciliation']['reasons'],
        'n_compared_pairs': len(record['compared_pairs']),
        'n_compared_pairs_merged': sum(pair['merged'] for pair in record['compared_pairs']),
        'effort': effort,
    }


def _add_effort(total, effort):
    for name, row in effort['categories'].items():
        entry = total['categories'].setdefault(name, {'n': 0, 'seconds': 0.0, 'n_undone': 0})
        for key in entry:
            entry[key] += row[key]
    for key in ('n_sessions', 'active_s', 'unattributed_s'):
        total[key] += effort[key]


def _totals(rows, records):
    """Sum the datasets. The time worked is given for all the datasets with a log, and for
    those whose log agrees with the saved state, which is the figure to trust."""
    counts = {}
    for row in rows:
        for key, value in row['counts'].items():
            if key == 'groups':
                groups = counts.setdefault('groups', {})
                for name, n in value.items():
                    groups[name] = groups.get(name, 0) + n
            else:
                counts[key] = counts.get(key, 0) + value
    sensitivity = {}
    for record in records:
        for entry in record['sensitivity']:
            key = (entry['merge_fraction'], entry['min_part_spikes'], entry['min_part_fraction'])
            total = sensitivity.setdefault(
                key, {**entry, 'n_merge_groups': 0, 'n_major_splits': 0}
            )
            total['n_merge_groups'] += entry['n_merge_groups']
            total['n_major_splits'] += entry['n_major_splits']
    efforts = {}
    for name, keep in (('all', lambda row: True), ('reconciled', lambda row: row['reconciled'])):
        total = {'categories': {}, 'n_sessions': 0, 'active_s': 0.0, 'unattributed_s': 0.0}
        n = 0
        for row in rows:
            if row['effort'] is not None and keep(row):
                _add_effort(total, row['effort'])
                n += 1
        for entry in total['categories'].values():
            entry['seconds'] = round(entry['seconds'], 3)
        total['active_s'] = round(total['active_s'], 3)
        total['unattributed_s'] = round(total['unattributed_s'], 3)
        total['categories'] = dict(sorted(total['categories'].items()))
        total['n_datasets'] = n
        efforts[name] = total
    return {
        'n_datasets': len(rows),
        'n_with_log': sum(row['has_log'] for row in rows),
        'n_reconciled': sum(row['reconciled'] for row in rows),
        'counts': counts,
        'sensitivity': list(sensitivity.values()),
        'n_compared_pairs': sum(row['n_compared_pairs'] for row in rows),
        'n_compared_pairs_merged': sum(row['n_compared_pairs_merged'] for row in rows),
        'effort': efforts,
    }


def format_effort(effort):
    """The lines of a table of the actions and of the time worked, by category."""
    active = effort['active_s']
    rows = sorted(effort['categories'].items(), key=lambda item: -item[1]['seconds'])
    rows = [(name, row['n'], row['seconds']) for name, row in rows]
    rows.append(('(no action)', '', effort['unattributed_s']))
    lines = [f'  {"":14s} {"actions":>8s} {"hours":>8s} {"share":>6s}']
    for name, n, seconds in rows:
        share = f'{100 * seconds / active:.0f}%' if active else ''
        lines.append(f'  {name:14s} {n!s:>8s} {seconds / 3600:8.2f} {share:>6s}')
    lines.append(f'  {"total":14s} {"":>8s} {active / 3600:8.2f}')
    return lines


def _format_dataset(path, record):
    counts = record['truth']['counts']
    line = (
        f'{path}: {counts["n_initial"]} clusters, {counts["n_final"]} after curation; '
        f'{counts["n_merge_groups"]} merges, {counts["n_major_splits"]} splits, '
        f'{counts["n_trims"]} clusters trimmed'
    )
    reconciliation = record['reconciliation']
    if reconciliation['reconciled']:
        return line + '; the log agrees.'
    return line + f'; LOG NOT USED ({"; ".join(reconciliation["reasons"])}).'


def _inside(path, directory):
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def curation_replay(
    params_paths,
    output,
    recursive=False,
    allow_python_execution=False,
    echo=print,
):
    """Write the replay set of some curated datasets.

    `params_paths` are `params.py` files and, if `recursive`, directories in which to look
    for them. `output` is a directory, which gets for every dataset `<dataset id>.json` and,
    if spikes were taken from clusters, `<dataset id>.npz`; and `summary.json`. A dataset that
    cannot be read is reported and left out.

    Nothing is written in the dataset directories, so `output` must not be in one of them.

    Returns the summary.

    """
    # Before anything is written: a wrong path changes nothing.
    params_paths = find_params_paths(params_paths, recursive=recursive, echo=echo)
    output = Path(output).resolve()
    for params_path in params_paths:
        if _inside(output, Path(params_path).resolve().parent):
            raise ValueError(
                f'{output} is inside the dataset {Path(params_path).parent}: choose an output '
                'directory outside the datasets.'
            )
    output.mkdir(parents=True, exist_ok=True)

    rows, records, failed = [], [], []
    seen = {}
    n_skipped = 0
    for params_path in params_paths:
        try:
            record, split_spikes, skipped = replay_dataset(
                params_path, allow_python_execution=allow_python_execution
            )
        except Exception as e:
            logger.debug('Could not read %s.', params_path, exc_info=True)
            failed.append(f'{params_path}: {type(e).__name__}: {e}')
            echo(f'{params_path}: NOT READ ({type(e).__name__}: {e}).')
            continue
        if record is None:
            n_skipped += 1
            echo(f'{params_path}: skipped ({skipped}).')
            continue
        dataset_id = record['dataset_id']
        if dataset_id in seen:
            echo(f'{params_path}: skipped (the same dataset as {seen[dataset_id]}).')
            n_skipped += 1
            continue
        seen[dataset_id] = params_path
        write_json_atomic(output / f'{dataset_id}.json', record)
        spikes_path = output / f'{dataset_id}.npz'
        if split_spikes:
            _write_split_spikes(spikes_path, split_spikes)
        elif spikes_path.exists():
            # Of an earlier run, before the dataset was saved without its splits.
            spikes_path.unlink()
        echo(_format_dataset(params_path, record))
        rows.append(_summary_row(record))
        records.append(record)

    summary = {
        'schema_version': REPLAY_SCHEMA_VERSION,
        'created_at': _timestamp(),
        'effort_cap': EFFORT_CAP,
        'n_skipped': n_skipped,
        'not_read': failed,
        'totals': _totals(rows, records),
        'datasets': rows,
    }
    write_json_atomic(output / SUMMARY_FILENAME, summary)
    for line in format_summary(summary):
        echo(line)
    echo(f'Written to {output}.')
    return summary


def format_summary(summary):
    """The lines that `phy curation-replay` prints after the datasets."""
    totals = summary['totals']
    counts = totals['counts']
    lines = [
        '',
        f'{totals["n_datasets"]} datasets read, {summary["n_skipped"]} skipped, '
        f'{len(summary["not_read"])} not read.',
    ]
    if not totals['n_datasets']:
        return lines
    lines.append(
        f'Saved state: {counts["n_initial"]} clusters from the sorter, {counts["n_final"]} '
        f'after curation; {counts["n_merge_groups"]} merges of {counts["n_merged_initial"]} '
        f'clusters, {counts["n_major_splits"]} clusters split, {counts["n_trims"]} trimmed.'
    )
    groups = ', '.join(f'{n} {name}' for name, n in counts['groups'].items())
    lines.append(f'Groups after curation: {groups}.')
    if 'n_groups_confirmed' in counts:
        lines.append(
            f'A person set the group of {counts["n_groups_confirmed"]} of these clusters, as far '
            "as the actions show: the others still have the sorter's group, or none."
        )
    if counts.get('n_without_sorter_label'):
        lines.append(
            f"The sorter's label is not known for {counts['n_without_sorter_label']} of its "
            f'{counts["n_initial"]} clusters: the sorter gave none, or a save no longer has it.'
        )
    lines.append(
        f'Compared and left apart: {totals["n_compared_pairs"] - totals["n_compared_pairs_merged"]} '
        f'pairs of clusters; compared and merged: {totals["n_compared_pairs_merged"]}.'
    )
    lines.append(
        f'The log agrees with the saved state in {totals["n_reconciled"]} of '
        f'{totals["n_with_log"]} datasets that have a log.'
    )
    tables = [('all', 'Work in all the datasets with a log')]
    if totals['n_reconciled'] < totals['n_with_log']:
        # The figure to trust first.
        tables.insert(0, ('reconciled', 'Work in the datasets whose log agrees'))
    for name, title in tables:
        effort = totals['effort'][name]
        if not effort['n_datasets']:
            continue
        lines.append('')
        lines.append(
            f'{title} ({effort["n_datasets"]} datasets, {effort["n_sessions"]} sessions; a gap '
            f'between two log lines counts for at most {summary["effort_cap"]:g} s):'
        )
        lines.extend(format_effort(effort))
    return lines


def read_replay(directory):
    """Yield `(record, split_spikes)` for every dataset of a replay set. The spikes are read
    when they are asked for.

    The datasets are those that the summary lists: the records of an earlier run in the same
    directory are of datasets that were sorted again, moved or left out since. Without a
    summary, as when `phy curation-replay` was interrupted, every record is read.

    """
    directory = Path(directory)
    summary_path = directory / SUMMARY_FILENAME
    paths = sorted(path for path in directory.glob('*.json') if path != summary_path)
    if summary_path.exists():
        with summary_path.open(encoding='utf8') as stream:
            summary = json.load(stream)
        if not isinstance(summary, dict) or not isinstance(summary.get('datasets'), list):
            raise ValueError(
                f'{summary_path} is not the summary of a replay set: run `phy curation-replay` '
                'again.'
            )
        listed = sorted(directory / f'{row["dataset_id"]}.json' for row in summary['datasets'])
        others = [path.name for path in paths if path not in listed]
        if others:
            logger.warning(
                '%s: %d files that the last `phy curation-replay` did not write are left out '
                '(%s).',
                directory,
                len(others),
                ', '.join(others[:5]) + (', ...' if len(others) > 5 else ''),
            )
        paths = listed
    for path in paths:
        if not path.exists():
            logger.warning('%s is missing: left out.', path)
            continue
        with path.open(encoding='utf8') as stream:
            record = json.load(stream)
        if (
            not isinstance(record, dict)
            or record.get('schema_version') != REPLAY_SCHEMA_VERSION
            or 'dataset_id' not in record
            or 'truth' not in record
        ):
            logger.warning('%s is not a replay record of this version: left out.', path)
            continue
        yield record, _SplitSpikes(path.with_suffix('.npz'))


class _SplitSpikes:
    """The spikes that the splits of one dataset took, read from the disk on demand."""

    def __init__(self, path):
        self.path = Path(path)

    def __bool__(self):
        return self.path.exists()

    def get(self, initial_id, final_id):
        """The spikes of a cluster that went to a final cluster, or None for the largest
        part of the cluster, which is not stored."""
        if not self.path.exists():
            return None
        with np.load(self.path, allow_pickle=False) as arrays:
            key = f'{initial_id}_{final_id}'
            return arrays[key].astype(np.int64) if key in arrays else None
