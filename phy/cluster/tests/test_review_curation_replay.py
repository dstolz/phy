"""Regression tests of the replay and of the benchmark of past curation."""

from pytest import mark

from .._curation_benchmark import (
    DatasetTruth,
    proposal_outcomes,
    score_outcomes,
    validate_proposal,
)
from .._curation_replay import (
    confirm_groups,
    derive_truth,
    drop_foreign_sessions,
    effort_summary,
    mark_persisted,
    mark_superseded,
    parse_journal,
    parse_phy_log,
    reconcile,
)
from .test_curation_replay import (
    _START,
    _clusters,
    _events,
    _journal_event,
    _line,
    _move,
    _session_start,
)

_A = 'aaaaaaaa-0000-0000-0000-000000000000'
_B = 'bbbbbbbb-0000-0000-0000-000000000000'


def _merged_truth():
    """Clusters 3 and 4 merged in 100, as good."""
    initial = _clusters((3, 50), (4, 50), (5, 50))
    final = _clusters((100, 100), (5, 50))
    truth, _ = derive_truth(initial, final, groups={100: 'good'})
    return truth


# ------------------------------------------------------------------------------
# Undo after the last save
# ------------------------------------------------------------------------------


def _merge_log(*after):
    """A merge saved at 15 s, and what follows."""
    return [
        *_session_start(0, _A),
        *_move(5, [3, 4], 'good'),
        _line(10, 'Merge clusters 3, 4 to 100.'),
        *after,
    ]


def _merge_journal(*after):
    return [
        _journal_event(0, 'session_start', 0, dataset_id='abc'),
        _journal_event(1, 'label', 5, field='group', cluster_ids=[3, 4], value='good'),
        _journal_event(2, 'merge', 10, deleted=[3, 4], added=[{'id': 100, 'n_spikes': 100}]),
        *after,
    ]


def _parsed(source, *steps):
    """The parsed actions of a merge followed by `steps`, at 20 s, 30 s...: `undo`, `redo` or
    `save`, from the log or from the journal."""
    times = [20 + 10 * k for k in range(len(steps))]
    if source == 'log':
        lines = [
            _line(t, f'{step.capitalize()} cluster assign.')
            for t, step in zip(times, steps)
            if step != 'save'
        ]
        saves = [(_A, _START + t) for t, step in zip(times, steps) if step == 'save']
        return mark_persisted(parse_phy_log(_merge_log(*lines)), saves)
    events = [
        _journal_event(3 + k, step, t, **({} if step == 'save' else _ASSIGN))
        for k, (t, step) in enumerate(zip(times, steps))
    ]
    return mark_persisted(parse_journal(_merge_journal(*events)), [])


_ASSIGN = {'kind': 'assign', 'target_seq': 2}


@mark.parametrize('source', ['log', 'journal'])
def test_undo_that_no_save_kept(source):
    parsed = _parsed(source, 'save', 'undo')
    (merge,) = _events(parsed, 'merge')
    (undo,) = _events(parsed, 'undo')
    assert undo['persisted'] is False and 'persisted' not in merge
    # The saved files have the merge.
    assert 'undone' not in merge
    truth = confirm_groups(parsed, _merged_truth())
    assert reconcile(parsed, truth)['reconciled']
    assert truth['counts']['n_groups_confirmed'] == 1


@mark.parametrize('source', ['log', 'journal'])
def test_undo_and_redo_around_a_save(source):
    # An undo that was saved stays, whatever was done again afterwards without saving.
    (merge,) = _events(_parsed(source, 'undo', 'save', 'redo'), 'merge')
    assert merge['undone'] is True and 'persisted' not in merge
    (merge,) = _events(_parsed(source, 'undo', 'redo', 'save', 'undo'), 'merge')
    assert 'undone' not in merge
    (merge,) = _events(_parsed(source, 'undo', 'save'), 'merge')
    assert merge['undone'] is True
    # In a session that never saved, the undo is of an action that no save kept either.
    parsed = _parsed(source, 'undo')
    (merge,) = _events(parsed, 'merge')
    assert merge['undone'] is True and merge['persisted'] is False
    assert effort_summary(parsed)['categories']['merge']['n_undone'] == 1


# ------------------------------------------------------------------------------
# Cluster ids given again
# ------------------------------------------------------------------------------


def _superseded(lines, saves):
    parsed = mark_superseded(mark_persisted(parse_phy_log(lines), saves))
    return parsed['n_resets'], [session['superseded'] for session in parsed['sessions']]


def test_id_of_an_undone_merge_given_again():
    lines = [
        *_session_start(0, _A),
        _line(10, 'Merge clusters 3, 4 to 100.'),
        _line(11, 'Clusters selected: [100] (5)', 'DEBUG'),
        _line(20, 'Undo cluster assign.'),
        *_move(30, [5], 'good'),
        # The cache was cleared: the highest id of the saved clusters is 99.
        *_session_start(100, _B),
        _line(110, 'Merge clusters 3, 5 to 100.'),
    ]
    saves = [(_A, _START + 40), (_B, _START + 120)]
    assert _superseded(lines, saves) == (0, [False, False])


def test_id_of_an_unsaved_merge_given_again():
    lines = [
        *_session_start(0, _A),
        *_move(5, [5], 'good'),
        _line(20, 'Merge clusters 3, 4 to 100.'),
        _line(21, 'Clusters selected: [100] (5)', 'DEBUG'),
        *_session_start(100, _B),
        _line(110, 'Merge clusters 3, 5 to 100.'),
    ]
    saves = [(_A, _START + 10), (_B, _START + 120)]
    assert _superseded(lines, saves) == (0, [False, False])


def test_id_of_a_saved_merge_given_again_is_a_reset():
    """What shows that a dataset was started over still does."""
    lines = [
        *_session_start(0, _A),
        _line(10, 'Merge clusters 3, 4 to 100.'),
        *_session_start(100, _B),
        _line(110, 'Merge clusters 3, 5 to 100.'),
    ]
    assert _superseded(lines, [(_A, _START + 20), (_B, _START + 120)]) == (1, [True, False])

    # A cluster that was only selected, before any action, is one of the saved clusters.
    lines = [
        *_session_start(0, _A),
        _line(10, 'Clusters selected: [150] (5)', 'DEBUG'),
        *_move(15, [5], 'good'),
        *_session_start(100, _B),
        _line(110, 'Merge clusters 3, 5 to 100.'),
    ]
    assert _superseded(lines, [(_A, _START + 20), (_B, _START + 120)]) == (1, [True, False])


@mark.parametrize('after', ['next session', 'saved split'])
def test_reset_detected_after_an_action_that_was_not_kept(after):
    """The ids shown by a later session, or after a saved split, are those of saved clusters."""
    select = 'Clusters selected: [150] (5)'
    if after == 'next session':
        lines = [
            *_session_start(0, _A),
            *_move(5, [5], 'good'),
            _line(20, 'Merge clusters 3, 4 to 100.'),
            *_session_start(30, _B),
            _line(40, select, 'DEBUG'),
            *_move(45, [5], 'mua'),
        ]
        saves = [(_A, _START + 10), (_B, _START + 60)]
    else:
        lines = [
            *_session_start(0, _A),
            _line(10, 'Merge clusters 3, 4 to 100.'),
            _line(20, 'Undo cluster assign.'),
            # A lasso split: the log does not say which clusters it made.
            _line(30, 'Assigned 5 spikes.'),
            _line(40, select, 'DEBUG'),
        ]
        saves = [(_A, _START + 60)]
    lines += [*_session_start(100, 'cccccccc'), _line(110, 'Merge clusters 3, 5 to 100.')]
    n_resets, superseded = _superseded(lines, [*saves, ('cccccccc', _START + 120)])
    assert n_resets == 1 and superseded[-1] is False and all(superseded[:-1])


# ------------------------------------------------------------------------------
# Sessions of other datasets in the log
# ------------------------------------------------------------------------------


def _session_at(seconds, session_id, dataset_path):
    """The start of a session, as phy logs it."""
    session = {'schema_version': 1, 'session_id': session_id, 'dataset_path': dataset_path}
    return [
        _line(seconds, "Starting Template GUI: {'phy': {}}", name='phy.apps'),
        _line(seconds, f'Curation session started: {session}', name='phy.apps.base'),
    ]


def _two_datasets(path_a, path_b):
    return parse_phy_log(
        [
            *_session_at(0, _A, path_a),
            _line(10, 'Merge clusters 3, 4 to 100.'),
            *_move(20, [100], 'good'),
            *_session_at(100, _B, path_b),
            _line(110, 'Merge clusters 1, 2 to 50.'),
            _line(120, 'Undo cluster assign.'),
        ]
    )


def test_drop_foreign_sessions():
    path_a = "C:\\data\\mouse's recording\\A"
    parsed = _two_datasets(path_a, 'C:\\data\\B')
    assert [session['dataset_path'] for session in parsed['sessions']] == [path_a, 'C:\\data\\B']

    own = drop_foreign_sessions(parsed, path_a)
    assert own['n_foreign_sessions'] == 1
    assert [session['session_id'] for session in own['sessions']] == [_A]
    assert [event['type'] for event in own['events']] == ['merge', 'label']

    # Without them, the other dataset supersedes this one, and its time is counted.
    mark_superseded(mark_persisted(own, [(_A, _START + 30)]))
    assert own['n_resets'] == 0 and not own['sessions'][0]['superseded']
    assert effort_summary(own)['active_s'] == 20
    truth = confirm_groups(own, _merged_truth())
    assert truth['counts']['n_groups_confirmed'] == 1
    assert reconcile(own, truth)['reconciled']


def test_drop_foreign_sessions_keeps_those_of_a_moved_dataset():
    # Both sessions are of this dataset, which was moved in between, and then again.
    parsed = _two_datasets('/old/A', '/new/A')
    kept = drop_foreign_sessions(parsed, '/now/A', own_sessions=[_B])
    assert kept['n_foreign_sessions'] == 0
    assert kept['sessions'] == parsed['sessions'] and kept['events'] == parsed['events']
    # The journal says that the dataset was there.
    assert drop_foreign_sessions(parsed, '/now/A', own_paths=['/new/A'])['events']
    assert drop_foreign_sessions(parsed, '/now/A', own_paths=['/new/A'])['n_foreign_sessions'] == 0
    # Written in another way.
    parsed = _two_datasets('D:\\old\\A', 'd:/New/A/')
    assert drop_foreign_sessions(parsed, 'D:\\new\\a')['n_foreign_sessions'] == 0
    # Older sessions do not say where they were.
    parsed = parse_phy_log([*_session_start(0, _A), *_session_start(100, _B)])
    assert drop_foreign_sessions(parsed, '/now/A')['n_foreign_sessions'] == 0


def test_drop_foreign_sessions_numbers_the_others_again():
    parsed = parse_phy_log(
        [
            *_session_at(0, _A, '/A'),
            *_move(10, [1], 'good'),
            *_session_at(100, _B, '/B'),
            *_move(110, [2], 'good'),
            *_session_at(200, 'cccccccc', '/A'),
            _line(210, 'Merge clusters 3, 4 to 100.'),
            _line(220, 'Undo cluster assign.'),
        ]
    )
    own = drop_foreign_sessions(parsed, '/A')
    assert [session['index'] for session in own['sessions']] == [0, 1]
    assert [(event['seq'], event['session']) for event in own['events']] == [
        (0, 0),
        (1, 1),
        (2, 1),
    ]
    (undo,) = _events(own, 'undo')
    assert undo['target'] == _events(own, 'merge')[0]['seq'] == 1


# ------------------------------------------------------------------------------
# Benchmark
# ------------------------------------------------------------------------------


def test_merge_cleaned_afterwards_is_scored():
    # Clusters 1 and 2 merged, then 30 spikes of each taken out of the result. Cluster 3 was
    # cut in two, and cluster 4 left as it was.
    initial = _clusters((1, 2000), (2, 2000), (3, 1000), (4, 1000))
    final = _clusters((12, 30), (11, 1970), (11, 1970), (12, 30), (5, 500), (6, 500), (4, 1000))
    record, _ = derive_truth(initial, final, groups={11: 'good', 12: 'noise'})
    truth = DatasetTruth({'truth': record})
    assert truth.split_units == {1, 2, 3} and truth.merge_pairs == {(1, 2)}

    def outcomes(*unit_ids):
        proposal = validate_proposal({'kind': 'merge', 'unit_ids': list(unit_ids)})
        scored, n_unscorable = proposal_outcomes(truth, [proposal])
        return {outcome['item']: outcome['correct'] for outcome in scored}, n_unscorable

    assert outcomes(1, 2) == ({(1, 2): True}, 0)
    # A merge that the person did not make is as wrong as with any other cluster.
    assert outcomes(1, 4) == ({(1, 4): False}, 0)
    # A cluster that was cut in two, and not merged, could not be.
    assert outcomes(1, 3) == ({}, 1)
    assert outcomes(3, 4) == ({}, 1)

    scored, _ = proposal_outcomes(
        truth, [validate_proposal({'kind': 'merge', 'unit_ids': [1, 2]})]
    )
    merge = score_outcomes(scored, truth.n_truth())['merge']
    assert (merge['n_correct'], merge['n_truth'], merge['recall']) == (1, 1, 1.0)
