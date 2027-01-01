"""Test that a save is recorded when `curation.json` has changed on disk."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import json

import numpy as np
from pytest import mark

from .test_base import MyModel, MyPropositionController, _mock_controller

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


@mark.parametrize('change', ['rewritten', 'deleted'])
def test_save_is_recorded_when_curation_json_has_changed(tempdir, caplog, change):
    source = {
        'format_version': '2',
        'unit_ids': list(range(MyModel.n_clusters)),
        'merges': [{'unit_ids': [1, 2]}],
    }
    path = tempdir / 'curation.json'
    path.write_text(json.dumps(source), encoding='utf8')
    controller = _mock_controller(tempdir, MyPropositionController)
    supervisor = controller.supervisor
    saved = []
    controller.model.save_spike_clusters = lambda clusters: saved.append(np.array(clusters))
    history = tempdir / 'phy_curation_history.jsonl'
    try:
        if change == 'rewritten':
            source['merges'].append({'unit_ids': [3, 4]})
            path.write_text(json.dumps(source), encoding='utf8')
        else:
            path.unlink()
        (proposition,) = supervisor.merge_propositions.catalog.propositions
        supervisor.merge_propositions.reject(proposition.key)
        supervisor.clustering.merge([5, 6])
        supervisor.save()

        # The clusters are saved, and this save is recorded.
        assert len(saved) == 1
        np.testing.assert_array_equal(saved[0], supervisor.clustering.spike_clusters)
        assert len(history.read_text(encoding='utf8').splitlines()) == 1
        # The reviews belong to propositions that have changed: they are not saved.
        assert not (tempdir / 'curation_review.json').exists()
        assert supervisor.is_dirty()
        assert 'not the reviews of the merge propositions' in caplog.text
    finally:
        controller.close()
