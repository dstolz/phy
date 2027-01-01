"""Files of proposals made by a review, and their merges in the Merge Propositions dock.

A file of proposals is the one that `phy curation-benchmark` scores
(`phy/cluster/_curation_benchmark.py`), in the cluster ids of the sorter. Nothing is applied to a
dataset here: merges go to `curation.json`, for a person to accept or reject in phy.

"""

import json
from pathlib import Path

import numpy as np

from phy.cluster._curation_benchmark import PROPOSAL_SCHEMA_VERSION, validate_proposal
from phy.cluster._propositions import CURATION_FORMAT_VERSION

from ._curation_benchmark import read_proposals
from ._proposition_io import CURATION_FILENAME, write_json_atomic
from ._review_data import ReviewDataset

# In `curation.json`, where the propositions come from.
CURATION_SOURCE = 'phy review-merges'


def _same_subject(a, b):
    """Whether two proposals are about the same thing, so that one replaces the other."""
    return a['kind'] == b['kind'] and set(a['unit_ids']) == set(b['unit_ids'])


def add_proposal(path, dataset_id, proposal):
    """Add a proposal to a file, which is made if it does not exist. A proposal of the same
    kind about the same clusters is replaced. Returns whether one was."""
    path = Path(path)
    proposal = validate_proposal(proposal)
    document = {'schema_version': PROPOSAL_SCHEMA_VERSION, 'datasets': []}
    if path.exists():
        read_proposals(path)  # It raises if the file is not one of proposals.
        with path.open(encoding='utf8') as stream:
            document = json.load(stream)
        if 'datasets' not in document:
            document = {'schema_version': PROPOSAL_SCHEMA_VERSION, 'datasets': [document]}
    for dataset in document['datasets']:
        if dataset['dataset_id'] == dataset_id:
            break
    else:
        dataset = {'dataset_id': dataset_id, 'proposals': []}
        document['datasets'].append(dataset)
    kept = [p for p in dataset['proposals'] if not _same_subject(p, proposal)]
    replaced = len(kept) < len(dataset['proposals'])
    dataset['proposals'] = [*kept, proposal]
    write_json_atomic(path, document)
    return replaced


def write_merge_propositions(
    params_path,
    proposals_path,
    min_confidence=0.5,
    output=None,
    force=False,
    allow_python_execution=False,
):
    """Write the proposed merges of a dataset as its `curation.json`, the surest first.

    A merge is left out when a cluster of it no longer has the spikes that the sorter gave it:
    the proposal was about other spikes.

    Returns
    -------
    path : Path
    n_written : int
    n_changed : int
        The merges left out because a cluster changed.

    """
    proposals = read_proposals(proposals_path)
    with ReviewDataset(params_path, allow_python_execution=allow_python_execution) as dataset:
        dataset_id = dataset.dataset_id
        clusters = dataset.clusters
        spike_clusters = np.array(dataset.model.spike_clusters)
    if dataset_id not in proposals:
        raise ValueError(f'{proposals_path} has no proposals for this dataset ({dataset_id}).')
    path = Path(output) if output else Path(params_path).parent / CURATION_FILENAME
    if path.exists() and not force:
        raise ValueError(
            f'{path} exists already, maybe from another program. Use --force to replace it.'
        )
    live_ids, live_counts = np.unique(spike_clusters, return_counts=True)
    live = dict(zip(live_ids.tolist(), live_counts.tolist()))

    def _is_unchanged(unit_id):
        spike_ids = clusters.get(unit_id)
        return (
            spike_ids is not None
            and live.get(unit_id) == len(spike_ids)
            and bool(np.all(spike_clusters[spike_ids] == unit_id))
        )

    merges = [
        p
        for p in proposals[dataset_id]
        if p['kind'] == 'merge' and p['confidence'] >= min_confidence
    ]
    merges.sort(key=lambda p: -p['confidence'])
    written, seen = [], set()
    n_changed = 0
    for proposal in merges:
        if not all(map(_is_unchanged, proposal['unit_ids'])):
            n_changed += 1
            continue
        key = frozenset(proposal['unit_ids'])
        if key in seen:
            continue
        seen.add(key)
        written.append(
            {
                'unit_ids': proposal['unit_ids'],
                # Not in the format, and kept by phy as it is.
                **{k: proposal[k] for k in ('confidence', 'source', 'rationale') if k in proposal},
            }
        )
    write_json_atomic(
        path,
        {
            'format_version': CURATION_FORMAT_VERSION,
            'source': CURATION_SOURCE,
            'unit_ids': live_ids.tolist(),
            'merges': written,
        },
    )
    return path, len(written), n_changed
