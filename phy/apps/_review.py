"""The commands with which a person, or a Claude Code session, reviews a sorting step by step.

They list what there is to review, draw it, and write down a proposal. They call no model. See
`_review_data` for what is shown and what is left out.

"""

import json
from pathlib import Path

from ._curation_replay import _inside
from ._review_data import MIN_SPIKES_PAIR, ReviewDataset, usable_classifier
from ._review_evidence import pair_evidence, unit_evidence
from ._review_picture import draw_picture
from ._review_proposals import add_proposal

# The columns of the tables, with their headers.
_UNIT_COLUMNS = {
    'id': 'id',
    'n_spikes': 'spikes',
    'firing_rate_hz': 'rate Hz',
    'contamination_pct': 'contam %',
    'presence_ratio': 'presence',
    'channel': 'channel',
    'y_um': 'y um',
    'template_amplitude': 'amplitude',
    'n_channels_above_half': 'channels',
}
_UNIT_EVIDENCE_COLUMNS = {
    'contamination_below_pct': 'contam below %',
    'missed_spikes_pct': 'missed %',
    'nn_hit_rate': 'NN hit',
    'nn_miss_rate': 'NN miss',
    'outlier_waveforms_pct': 'outliers %',
}
_PAIR_COLUMNS = {
    'unit_ids': 'ids',
    'similarity': 'similarity',
    'waveform_shape': 'shape',
    'waveform_size_ratio': 'size',
    'ccg_ratio': 'ccg ratio',
    'ccg_verdict': 'ccg',
    'merged_contamination_pct': 'merged contam %',
}
_PAIR_EVIDENCE_COLUMNS = {
    'd_prime': "d'",
    'coincident_spikes_pct': 'coincident %',
    'coincident_above_chance': 'above chance',
}


def _check_outside(output, params_path):
    """Raise ValueError if a file to write is in the directory of the dataset."""
    directory = Path(params_path).resolve().parent
    if _inside(Path(output).resolve(), directory):
        raise ValueError(f'{output} is inside the dataset {directory}: write it elsewhere.')


def _cell(value):
    if value is None:
        return '-'
    return ' '.join(map(str, value)) if isinstance(value, list) else str(value)


def _table(rows, columns):
    """Return the lines of a table."""
    cells = [list(columns.values())]
    cells += [[_cell(row.get(name)) for name in columns] for row in rows]
    widths = [max(map(len, column)) for column in zip(*cells)]
    return ['  '.join(c.rjust(w) for c, w in zip(row, widths)) for row in cells]


def review_list(
    params_path,
    merges=False,
    all_units=False,
    evidence=True,
    as_json=False,
    allow_python_execution=False,
    config_dir=None,
    echo=print,
):
    """List the clusters to review, or the candidate merges, with their metrics: the basic ones,
    and those of `_review_evidence` if `evidence`."""
    with ReviewDataset(params_path, allow_python_execution=allow_python_execution) as dataset:
        classifier, reason = (None, None) if all_units else usable_classifier(dataset, config_dir)
        if merges:
            rows = dataset.merge_candidates(
                dataset.uncertain_units(classifier, min_spikes=MIN_SPIKES_PAIR)
            )
        else:
            rows = [dataset.unit_metrics(c) for c in dataset.uncertain_units(classifier)]
        columns = _PAIR_COLUMNS if merges else _UNIT_COLUMNS
        if evidence and merges:
            rows = [{**row, **pair_evidence(dataset, *row['unit_ids'])} for row in rows]
            columns = {**columns, **_PAIR_EVIDENCE_COLUMNS}
        elif evidence:
            rows = [{**row, **unit_evidence(dataset, row['id'])} for row in rows]
            columns = {**columns, **_UNIT_EVIDENCE_COLUMNS}
        name = 'merge_candidates' if merges else 'units'
        if as_json:
            document = {'dataset_id': dataset.dataset_id, name: rows}
            if reason is not None:
                document['no_classifier'] = reason
            echo(json.dumps(document, indent=1))
            return
        what = 'candidate merges' if merges else 'clusters to review'
        echo(
            f'Dataset {dataset.dataset_id}: {len(rows)} {what}, of '
            f'{len(dataset.clusters)} clusters of the sorter.'
        )
        if reason is not None:
            echo(f'No unit classifier, so noise is listed too: {reason}.')
        if rows:
            for line in _table(rows, columns):
                echo(line)


def review_picture(params_path, unit_ids, output, allow_python_execution=False, echo=print):
    """Draw one or two clusters in a PNG file."""
    unit_ids = list(dict.fromkeys(unit_ids))
    if len(unit_ids) > 2:
        raise ValueError('A picture shows one cluster or two.')
    _check_outside(output, params_path)
    with ReviewDataset(params_path, allow_python_execution=allow_python_execution) as dataset:
        dataset.check_unit_ids(unit_ids)
        picture = draw_picture(dataset, unit_ids)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(picture)
    echo(f'Wrote {output}.')


def review_add(
    params_path,
    output,
    kind,
    unit_ids,
    confidence,
    value=None,
    rationale=None,
    source=None,
    allow_python_execution=False,
    echo=print,
):
    """Add a proposal about a dataset to a file of proposals."""
    if (kind == 'label') != (value is not None):
        raise ValueError('--value is needed for a label, and only for a label.')
    _check_outside(output, params_path)
    with ReviewDataset(params_path, allow_python_execution=allow_python_execution) as dataset:
        dataset.check_unit_ids(unit_ids)
        dataset_id = dataset.dataset_id
    proposal = {'kind': kind, 'unit_ids': list(unit_ids), 'confidence': confidence}
    optional = {'value': value, 'rationale': rationale, 'source': source}
    proposal.update({name: text for name, text in optional.items() if text is not None})
    replaced = add_proposal(output, dataset_id, proposal)
    echo(f'{"Replaced" if replaced else "Added"} the {kind} proposal in {output}.')
