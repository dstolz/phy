"""Tests of the replay of past curation sessions."""

from datetime import datetime, timezone

import numpy as np
from pytest import approx, raises

from .._curation_replay import (
    EFFORT_CAP,
    compared_pairs,
    confirm_groups,
    derive_truth,
    effort_summary,
    mark_persisted,
    mark_superseded,
    merge_parsed,
    parse_journal,
    parse_phy_log,
    reconcile,
    spike_contingency,
    truth_sensitivity,
)

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------

_START = datetime(2026, 12, 9, 18, 0, 0, tzinfo=timezone.utc).timestamp()
_SUPERVISOR = 'phy.cluster.supervisor'


def _line(seconds, message, level='INFO', name=_SUPERVISOR):
    """A dated log line, `seconds` after 18:00 UTC."""
    minutes, seconds = divmod(seconds, 60)
    return f'2026-12-09T18:{int(minutes):02d}:{seconds:06.3f}Z [{level}] {name}: {message}'


def _old_line(time, message, level='I', name='supervisor:738'):
    """A line as phy logged it before the lines were dated."""
    return f'\x1b[0m{time} [{level}] {name:20s} {message}\x1b[0m'


def _session_start(seconds, session_id='11111111-2222-3333-4444-555555555555'):
    return [
        _line(seconds, "Starting Template GUI: {'phy': {'version': '2.2.0'}}", name='phy.apps'),
        _line(
            seconds + 0.1,
            f"Curation session started: {{'schema_version': 1, 'session_id': '{session_id}'}}",
            name='phy.apps.base',
        ),
        _line(seconds + 0.2, 'Initialize joblib cache dir at `x`.', 'DEBUG', 'phy.utils.context'),
    ]


def _move(seconds, cluster_ids, group):
    """The two lines of a group set by a person."""
    ids = ', '.join(map(str, cluster_ids))
    return [
        _line(seconds, f'Move {list(cluster_ids)} to {group}.', 'DEBUG'),
        _line(seconds, f'Change metadata_group for clusters {ids} to {group}.'),
    ]


def _events(parsed, kind):
    return [event for event in parsed['events'] if event['type'] == kind]


def _clusters(*counts):
    """An array with `n` spikes of cluster `c` for every pair `(c, n)`."""
    return np.concatenate([np.full(n, c, dtype=np.int64) for c, n in counts])


# ------------------------------------------------------------------------------
# Ground truth from the saved state
# ------------------------------------------------------------------------------


def test_spike_contingency():
    initial_ids, final_ids, counts = spike_contingency([0, 0, 1, 1, 1], [0, 2, 1, 1, 2])
    assert initial_ids.tolist() == [0, 0, 1, 1]
    assert final_ids.tolist() == [0, 2, 1, 2]
    assert counts.tolist() == [1, 1, 2, 1]

    assert [len(a) for a in spike_contingency([], [])] == [0, 0, 0]
    with raises(ValueError, match='2 and 3 spikes'):
        spike_contingency([0, 1], [0, 1, 2])
    with raises(ValueError, match='negative'):
        spike_contingency([0, -1], [0, 1])


def test_derive_truth_of_an_untouched_dataset():
    clusters = _clusters((0, 30), (1, 50))
    truth, split_spikes = derive_truth(
        clusters, clusters, groups={0: 'good', 1: 'unsorted'}, sorter_labels={0: 'mua'}
    )
    assert split_spikes == {}
    assert truth['merges'] == truth['splits'] == []
    assert truth['counts']['n_unchanged'] == 2
    assert truth['counts']['groups'] == {'good': 1, 'mua': 0, 'noise': 0, 'other': 1}
    first, second = truth['initial_units']
    assert first == {
        'id': 0,
        'n_spikes': 30,
        'final_id': 0,
        'fraction_in_final': 1.0,
        'group': 'good',
        'sorter_label': 'mua',
        'merged': False,
        'split': False,
        'trimmed': False,
    }
    # `unsorted` is no group, like a cluster without a group.
    assert second['group'] is None and second['sorter_label'] is None


def test_derive_truth_merge():
    initial = _clusters((0, 100), (1, 50), (2, 30))
    final = _clusters((10, 150), (2, 30))
    truth, split_spikes = derive_truth(initial, final, groups={10: 'good', 2: 'noise'})

    assert split_spikes == {}
    assert truth['merges'] == [
        {'final_id': 10, 'group': 'good', 'initial_ids': [0, 1], 'n_spikes': [100, 50]}
    ]
    merged = {unit['id']: unit['merged'] for unit in truth['initial_units']}
    assert merged == {0: True, 1: True, 2: False}
    # A merged cluster takes the group of the cluster it is part of.
    assert [unit['group'] for unit in truth['initial_units']] == ['good', 'good', 'noise']
    assert truth['final_units'][1] == {
        'id': 10,
        'n_spikes': 150,
        'group': 'good',
        'sources': [[0, 100], [1, 50]],
    }
    counts = truth['counts']
    assert (counts['n_initial'], counts['n_final']) == (3, 2)
    assert (counts['n_merge_groups'], counts['n_merged_initial']) == (1, 2)
    assert counts['n_unchanged'] == 1


def test_derive_truth_split_and_trim():
    # Cluster 0 is cut in two, and loses 5 spikes more. Cluster 1 only loses 3 spikes.
    initial = _clusters((0, 1000), (1, 500))
    final = np.concatenate([_clusters((5, 600), (6, 395), (7, 5)), _clusters((8, 497), (7, 3))])
    truth, split_spikes = derive_truth(initial, final, groups={5: 'good', 6: 'noise', 7: 'noise'})

    cut, trimmed = truth['splits']
    assert cut == {
        'initial_id': 0,
        'n_spikes': 1000,
        'major': True,
        'parts': [
            {'final_id': 5, 'n_spikes': 600, 'group': 'good'},
            {'final_id': 6, 'n_spikes': 395, 'group': 'noise'},
            {'final_id': 7, 'n_spikes': 5, 'group': 'noise'},
        ],
    }
    assert trimmed['initial_id'] == 1 and not trimmed['major']
    flags = {u['id']: (u['split'], u['trimmed']) for u in truth['initial_units']}
    assert flags == {0: (True, False), 1: (False, True)}
    assert truth['counts']['n_major_splits'] == 1
    assert truth['counts']['n_trims'] == 1
    # A trimmed cluster is still that cluster, under its new id.
    assert truth['initial_units'][1]['final_id'] == 8
    assert truth['initial_units'][1]['fraction_in_final'] == approx(0.994)

    # The spikes of every part but the largest.
    assert sorted(split_spikes) == ['0_6', '0_7', '1_7']
    assert split_spikes['0_6'].tolist() == list(range(600, 995))
    assert split_spikes['0_7'].tolist() == list(range(995, 1000))
    assert split_spikes['1_7'].tolist() == list(range(1497, 1500))


def test_derive_truth_part_of_a_split_given_to_another_cluster():
    # 40 spikes of cluster 0 were moved to cluster 1: a split, and no merge.
    initial = _clusters((0, 100), (1, 100))
    final = np.concatenate([_clusters((5, 60), (6, 40)), _clusters((6, 100))])
    truth, split_spikes = derive_truth(initial, final)

    assert truth['merges'] == []
    assert [split['initial_id'] for split in truth['splits']] == [0]
    assert truth['final_units'][1]['sources'] == [[1, 100], [0, 40]]
    units = {unit['id']: unit for unit in truth['initial_units']}
    assert units[0]['split'] and not units[1]['merged']
    assert units[1]['final_id'] == 6
    assert split_spikes['0_6'].tolist() == list(range(60, 100))


def test_truth_sensitivity():
    # 85% of cluster 0 joined cluster 1, and 15 spikes were taken from it.
    initial = _clusters((0, 100), (1, 100))
    final = np.concatenate([_clusters((5, 85), (6, 15)), _clusters((5, 100))])
    rows = {
        (row['merge_fraction'], row['min_part_spikes']): row
        for row in truth_sensitivity(initial, final)
    }
    assert len(rows) == 9
    assert rows[0.8, 20]['n_merge_groups'] == 1
    assert rows[0.9, 20]['n_merge_groups'] == 0
    assert rows[0.9, 1]['n_major_splits'] == 1
    assert rows[0.9, 20]['n_major_splits'] == 0

    truth, _ = derive_truth(initial, final)
    assert truth['counts']['n_merge_groups'] == 0
    truth, _ = derive_truth(initial, final, merge_fraction=0.8, min_part_spikes=1)
    assert truth['counts']['n_merge_groups'] == 1
    assert truth['counts']['n_major_splits'] == 1


# ------------------------------------------------------------------------------
# Actions from the log
# ------------------------------------------------------------------------------


def test_parse_actions():
    lines = [
        *_session_start(0),
        _line(10, 'Clusters selected: [21] (22)', 'DEBUG'),
        _line(12, 'Similar clusters selected: [np.int32(26)] (76)', 'DEBUG'),
        *_move(20, [21], 'good'),
        _line(30, 'Clusters selected: [36, 38] (40)', 'DEBUG'),
        _line(35, 'Merge clusters 36, 38 to 40.'),
        _line(40, 'Clusters selected: [17] (18)', 'DEBUG'),
        _line(
            50,
            'Waveform box split: 4 of 594 spikes of cluster 17 pass through 1 box.',
            name='phy.cluster.views.waveform',
        ),
        _line(50.015, 'Assigned 594 spikes.'),
        _line(55, 'Clusters selected: [41] (42)', 'DEBUG'),
        _line(60, 'Lasso has 5 points.', 'DEBUG', 'phy.plot.interact'),
        _line(61, 'Assigned 1250 spikes.'),
        _line(70, 'Assigned 300 spikes.'),
        _line(70.01, 'Change metadata_group for clusters 50 to noise.'),
        _line(
            70.02,
            'Moved 3 spikes below 70% of the amplitude of the cluster from 1 cluster to the '
            'new noise cluster 50.',
        ),
    ]
    parsed = parse_phy_log(lines)

    assert parsed['n_lines'] == len(lines)
    assert parsed['n_repeated_lines'] == parsed['n_unparsed_lines'] == 0
    (session,) = parsed['sessions']
    assert session['session_id'] == '11111111-2222-3333-4444-555555555555'
    assert session['time_base'] == 'utc'
    assert session['t_start'] == _START and session['t_end'] == approx(_START + 70.02)
    assert session['active_s'] == approx(70.02)

    kinds = [event['type'] for event in parsed['events']]
    assert kinds == [
        'select',
        'select_similar',
        'label',
        'select',
        'merge',
        'select',
        'split',
        'select',
        'split',
        'split',
        'label',
    ]
    assert [event['seq'] for event in parsed['events']] == list(range(11))

    select, similar = parsed['events'][:2]
    assert select['cluster_ids'] == [21] and select['t'] == _START + 10
    # numpy prints its integers with their type.
    assert similar['cluster_ids'] == [26]

    label, trim_label = _events(parsed, 'label')
    assert (label['field'], label['cluster_ids'], label['value']) == ('group', [21], 'good')
    # The time worked since the session started.
    assert label['effort_s'] == approx(20)

    (merge,) = _events(parsed, 'merge')
    assert (merge['deleted'], merge['added']) == ([36, 38], 40)
    assert merge['effort_s'] == approx(15)

    box, lasso, trim = _events(parsed, 'split')
    assert box['method'] == 'waveform_box'
    assert (box['n_taken'], box['n_cluster_spikes'], box['n_boxes']) == (4, 594, 1)
    assert box['cluster_ids'] == [17] and box['n_spikes'] == 594
    assert lasso['method'] == 'lasso' and lasso['cluster_ids'] == [41]
    assert lasso['effort_s'] == approx(61 - 50.015)
    assert trim['method'] == 'trim_rule'
    assert (trim['n_taken'], trim['new_cluster']) == (3, 50)
    assert trim['condition'] == 'below 70% of the amplitude of the cluster'
    # The group that a trim gives its new cluster is not an action of its own.
    assert trim_label['part_of'] == 'split' and 'effort_s' not in trim_label


def test_parse_split_without_a_hint():
    lines = [
        *_session_start(0),
        _line(10, 'Lasso has 5 points.', 'DEBUG', 'phy.plot.interact'),
        # Another selection: that lasso was not used.
        _line(20, 'Clusters selected: [3] (4)', 'DEBUG'),
        _line(
            30,
            'Waveform box split: 4 of 594 spikes of cluster 3 pass through 2 boxes.',
            name='phy.cluster.views.waveform',
        ),
        # Too long after the box for it to be the reason of the split.
        _line(40, 'Assigned 100 spikes.'),
    ]
    (split,) = _events(parse_phy_log(lines), 'split')
    assert 'method' not in split
    assert split['cluster_ids'] == [3]


def test_parse_undo_and_redo():
    lines = [
        *_session_start(0),
        _line(10, 'Merge clusters 1, 2 to 10.'),
        *_move(20, [10], 'good'),
        _line(30, 'Undo move.'),
        _line(40, 'Undo cluster assign.'),
        _line(50, 'Redo cluster assign.'),
        # A new action: what was undone cannot be redone any more.
        *_move(60, [3], 'noise'),
        _line(70, 'Redo move.'),
    ]
    parsed = parse_phy_log(lines)
    (merge,) = _events(parsed, 'merge')
    first, second = _events(parsed, 'label')
    undo_move, undo_merge = _events(parsed, 'undo')
    redo_merge, redo_nothing = _events(parsed, 'redo')

    assert (undo_move['kind'], undo_move['target']) == ('meta', first['seq'])
    assert (undo_merge['kind'], undo_merge['target']) == ('assign', merge['seq'])
    assert redo_merge['target'] == merge['seq']
    assert redo_nothing['target'] is None
    # The merge was done again; the first group was not.
    assert 'undone' not in merge
    assert first['undone'] is True
    assert 'undone' not in second
    assert undo_move['effort_s'] == approx(10)


def test_parse_undo_of_a_split_with_its_group():
    lines = [
        *_session_start(0),
        _line(10, 'Assigned 300 spikes.'),
        _line(10.01, 'Change metadata_group for clusters 50 to noise.'),
        _line(20, 'Undo move.'),
        _line(20.01, 'Undo cluster assign.'),
    ]
    parsed = parse_phy_log(lines)
    first, second = _events(parsed, 'undo')
    # One action of the person, logged once for the group and once for the spikes.
    assert 'effort_s' in first and 'part_of' not in first
    assert second['part_of'] == 'undo' and 'effort_s' not in second
    assert all(event['undone'] for event in parsed['events'] if event['type'] != 'undo')
    assert effort_summary(parsed)['categories']['undo']['n'] == 1


def test_parse_older_format():
    lines = [
        _old_line('23:59:40.000', 'Create cache directory `x`.', 'D', 'context:80'),
        _old_line('23:59:40.000', 'Create cache directory `x`.', 'D', 'context:80'),
        _old_line('23:59:40.100', 'Initialize joblib cache dir at `x`.', 'D', 'context:99'),
        _old_line('23:59:40.100', 'Initialize joblib cache dir at `x`.', 'D', 'context:99'),
        _old_line('23:59:50.000', 'Clusters selected: [19, 103] (104)', 'D', 'supervisor:887'),
        _old_line('23:59:50.000', 'Clusters selected: [19, 103] (104)', 'D', 'supervisor:887'),
        # Past midnight.
        _old_line('00:00:10.000', 'Merge clusters 19, 103 to 104.'),
        _old_line('00:00:10.000', 'Merge clusters 19, 103 to 104.'),
        'Traceback (most recent call last):',
        # The dataset is opened again.
        _old_line('09:00:00.000', 'Initialize joblib cache dir at `x`.', 'D', 'context:99'),
        _old_line('09:00:05.000', 'Undo move.', name='supervisor:747'),
    ]
    parsed = parse_phy_log(lines)

    assert parsed['n_lines'] == 11
    assert parsed['n_repeated_lines'] == 4
    assert parsed['n_unparsed_lines'] == 1
    first, second = parsed['sessions']
    assert first['time_base'] == second['time_base'] == 'time_of_day'
    assert first['session_id'] is None
    assert first['active_s'] == approx(30)
    (merge,) = _events(parsed, 'merge')
    assert (merge['deleted'], merge['added'], merge['session']) == ([19, 103], 104, 0)
    # 23:59:40 to 00:00:10.
    assert merge['effort_s'] == approx(30)
    assert merge['t'] == approx(86400 + 10)
    # The history of actions does not outlive a session.
    (undo,) = _events(parsed, 'undo')
    assert (undo['session'], undo['target']) == (1, None)
    assert 'undone' not in merge


def test_parse_sessions_and_breaks():
    lines = [
        *_session_start(0, 'aaaaaaaa-0000-0000-0000-000000000000'),
        *_move(10, [1], 'noise'),
        # A break, of which only the first two minutes count.
        *_move(1010, [2], 'noise'),
        *_session_start(1500, 'bbbbbbbb-0000-0000-0000-000000000000'),
        *_move(1510, [3], 'good'),
    ]
    parsed = parse_phy_log(lines, effort_cap=EFFORT_CAP)
    first, second = parsed['sessions']
    assert first['session_id'].startswith('aaaa') and second['session_id'].startswith('bbbb')
    assert (first['n_events'], second['n_events']) == (2, 1)
    assert first['active_s'] == approx(10 + EFFORT_CAP)
    efforts = [event['effort_s'] for event in _events(parsed, 'label')]
    # The time between two sessions is not work.
    assert efforts == [approx(10), approx(EFFORT_CAP), approx(10)]
    assert [event['session'] for event in parsed['events']] == [0, 0, 1]

    summary = effort_summary(parsed)
    assert summary['n_sessions'] == 2
    assert summary['categories'] == {
        'good': {'n': 1, 'seconds': 10.0, 'n_undone': 0},
        'noise': {'n': 2, 'seconds': 10 + EFFORT_CAP, 'n_undone': 0},
    }
    assert summary['active_s'] == approx(20 + EFFORT_CAP)
    assert summary['unattributed_s'] == 0


def test_effort_summary_categories():
    lines = [
        *_session_start(0),
        *_move(10, [1], 'unsorted'),
        _line(20, 'Change metadata_quality for clusters 1 to 3.'),
        _line(30, 'Merge clusters 1, 2 to 10.'),
        _line(40, 'Assigned 20 spikes.'),
        _line(50, 'Accepted 12 suggestions with confidence >= 0.95 (2 good, 0 mua, 10 noise).'),
        _line(50.01, 'Change metadata_group for clusters 4, 5 to noise.'),
        _line(60, 'Undo move.'),
        _line(75, 'Clusters selected: [7] (8)', 'DEBUG'),
    ]
    parsed = parse_phy_log(lines)
    (accept,) = _events(parsed, 'accept_suggestions')
    assert (accept['n'], accept['threshold']) == (12, 0.95)
    labels = _events(parsed, 'label')
    assert labels[-1]['part_of'] == 'accept_suggestions'

    summary = effort_summary(parsed)
    assert {name: row['n'] for name, row in summary['categories'].items()} == {
        'accept_suggestions': 1,
        'label': 1,
        'merge': 1,
        'split': 1,
        'undo': 1,
        'unsorted': 1,
    }
    # Looking at a cluster after the last action is work that no action accounts for.
    assert summary['active_s'] == approx(75)
    assert summary['unattributed_s'] == approx(15)


def test_mark_persisted():
    lines = [
        *_session_start(0, 'aaaaaaaa-0000-0000-0000-000000000000'),
        *_move(10, [1], 'noise'),
        *_move(30, [2], 'noise'),
        *_session_start(100, 'bbbbbbbb-0000-0000-0000-000000000000'),
        *_move(110, [3], 'good'),
        _old_line('09:00:00.000', 'Initialize joblib cache dir at `x`.', 'D', 'context:99'),
        _old_line('09:00:05.000', 'Merge clusters 5, 6 to 7.'),
    ]
    parsed = parse_phy_log(lines)
    saves = [
        ('aaaaaaaa-0000-0000-0000-000000000000', _START + 5),
        ('aaaaaaaa-0000-0000-0000-000000000000', _START + 20),
    ]
    assert mark_persisted(parsed, saves) is parsed

    first, second, third = _events(parsed, 'label')
    (merge,) = _events(parsed, 'merge')
    assert 'persisted' not in first
    # After the last save of its session, and in a session that never saved.
    assert second['persisted'] is False
    assert third['persisted'] is False
    # Nothing is known of the saves of the sessions without an identifier.
    assert 'persisted' not in merge
    assert [session.get('n_saves') for session in parsed['sessions']] == [2, 0, None]


def test_mark_superseded():
    lines = [
        *_session_start(0, 'aaaaaaaa-0000-0000-0000-000000000000'),
        _line(10, 'Merge clusters 3, 4 to 118.'),
        *_session_start(100, 'bbbbbbbb-0000-0000-0000-000000000000'),
        *_move(110, [5], 'good'),
        # The ids start over: the dataset was sorted again.
        *_session_start(200, 'cccccccc-0000-0000-0000-000000000000'),
        _line(210, 'Assigned 300 spikes.'),
        _line(210.01, 'Change metadata_group for clusters 92 to noise.'),
        _line(210.02, 'Moved 3 spikes beyond 20 SD from 2 clusters to the new noise cluster 92.'),
        _line(220, 'Merge clusters 107, 109 to 150.'),
    ]
    parsed = mark_superseded(parse_phy_log(lines))

    assert parsed['n_resets'] == 1
    assert [session['superseded'] for session in parsed['sessions']] == [True, True, False]
    old_merge, new_merge = _events(parsed, 'merge')
    assert old_merge['superseded'] is True and old_merge['persisted'] is False
    assert _events(parsed, 'label')[0]['persisted'] is False
    assert 'persisted' not in new_merge and 'superseded' not in new_merge

    # Ids that only grow are one history.
    lines = [
        *_session_start(0),
        _line(10, 'Merge clusters 3, 4 to 118.'),
        _line(20, 'Merge clusters 5, 118 to 119.'),
    ]
    parsed = mark_superseded(parse_phy_log(lines))
    assert parsed['n_resets'] == 0
    assert not any('superseded' in event for event in parsed['events'])


# ------------------------------------------------------------------------------
# Comparison of the two
# ------------------------------------------------------------------------------


def _curated():
    """Clusters 0 and 1 merged in 10, cluster 2 trimmed to 11 with its spikes in 12."""
    initial = _clusters((0, 100), (1, 50), (2, 200), (3, 40), (4, 60))
    final = np.concatenate(
        [_clusters((10, 150)), _clusters((11, 195), (12, 5)), _clusters((3, 40), (4, 60))]
    )
    groups = {10: 'good', 11: 'good', 12: 'noise', 3: 'noise', 4: 'mua'}
    truth, _ = derive_truth(initial, final, groups=groups)
    return truth


def _curation_log():
    return [
        *_session_start(0),
        _line(5, 'Clusters selected: [0] (1)', 'DEBUG'),
        _line(6, 'Similar clusters selected: [1] (4)', 'DEBUG'),
        _line(10, 'Merge clusters 0, 1 to 10.'),
        *_move(20, [10], 'good'),
        _line(25, 'Clusters selected: [2] (3)', 'DEBUG'),
        _line(30, 'Assigned 200 spikes.'),
        *_move(40, [12], 'noise'),
        *_move(50, [11], 'good'),
        *_move(60, [3], 'noise'),
        *_move(70, [4], 'mua'),
    ]


def test_reconcile():
    truth = _curated()
    result = reconcile(parse_phy_log(_curation_log()), truth)
    assert result == {
        'labels_checked': 5,
        'labels_agree': 5,
        'merges_truth': 1,
        'merges_logged': 1,
        'merges_confirmed': 1,
        'splits_truth': 1,
        'splits_logged': 1,
        'reconciled': True,
        'reasons': [],
    }


def test_reconcile_merge_of_renamed_clusters():
    # A trim renamed the clusters before they were merged: the merge is still that of the
    # saved state, which the id of its result shows.
    lines = [
        *_session_start(0),
        _line(10, 'Assigned 300 spikes.'),
        _line(20, 'Merge clusters 107, 109 to 10.'),
    ]
    result = reconcile(parse_phy_log(lines), _curated())
    assert result['merges_confirmed'] == 1
    assert result['reconciled']

    # Renamed after the merge: counted, and not confirmed.
    lines = [
        *_session_start(0),
        _line(10, 'Merge clusters 107, 109 to 150.'),
        _line(20, 'Assigned 300 spikes.'),
    ]
    result = reconcile(parse_phy_log(lines), _curated())
    assert (result['merges_logged'], result['merges_confirmed']) == (1, 0)
    assert result['reconciled']


def test_reconcile_finds_a_log_of_another_state():
    truth = _curated()

    result = reconcile(parse_phy_log(_session_start(0)), truth)
    assert not result['reconciled']
    assert result['reasons'] == ['the log has no curation action that a save kept']

    # The groups of the log are not those that were saved.
    lines = [*_session_start(0), *_move(10, [3], 'good'), *_move(20, [4], 'good')]
    result = reconcile(parse_phy_log(lines), truth)
    assert (result['labels_checked'], result['labels_agree']) == (2, 0)
    assert not result['reconciled']
    assert result['reasons'] == [
        'the saved group differs from the last logged one for 2 of 2 clusters',
        'the log shows 0 merges, and 1 were saved',
        'the log shows no split, and 1 clusters lost spikes',
    ]

    # An action that was undone, or that no save kept, is not expected in the saved state.
    undone = [*_curation_log(), *_move(80, [4], 'good'), _line(90, 'Undo move.')]
    assert reconcile(parse_phy_log(undone), truth)['reconciled']
    unsaved = parse_phy_log([*_curation_log(), *_move(80, [4], 'good')])
    session_id = unsaved['sessions'][0]['session_id']
    mark_persisted(unsaved, [(session_id, _START + 75)])
    assert reconcile(unsaved, truth)['reconciled']


def _confirmed(lines, truth=None):
    truth = confirm_groups(parse_phy_log(lines), truth or _curated())
    return {unit['id'] for unit in truth['final_units'] if unit['group_confirmed']}


def test_confirm_groups():
    # Every saved group was set by a person: the merged and the trimmed cluster too.
    truth = confirm_groups(parse_phy_log(_curation_log()), _curated())
    assert {unit['id']: unit['group_confirmed'] for unit in truth['final_units']} == {
        3: True,
        4: True,
        10: True,
        11: True,
        12: True,
    }
    assert truth['counts']['n_groups_confirmed'] == 5
    # A cluster of the sorter has the confirmation of what it became.
    assert all(unit['group_confirmed'] for unit in truth['initial_units'])

    # A cluster that nobody touched keeps the group that it had: no decision.
    assert _confirmed([*_session_start(0), *_move(10, [3], 'noise')]) == {3}
    # The last group set is not the saved one: something else changed it since.
    assert _confirmed([*_session_start(0), *_move(10, [3], 'good')]) == set()
    # An action that was undone decided nothing.
    undone = [*_session_start(0), *_move(10, [3], 'noise'), _line(20, 'Undo move.')]
    assert _confirmed(undone) == set()


def test_confirm_groups_of_merged_and_split_clusters():
    # Both clusters were given the group before they were merged: the merged one has it.
    lines = [
        *_session_start(0),
        *_move(10, [0, 1], 'good'),
        _line(20, 'Merge clusters 0, 1 to 10.'),
    ]
    assert _confirmed(lines) == {10}
    # Only one of them was: phy gave the merged cluster a group that nobody chose.
    lines = [*_session_start(0), *_move(10, [0], 'good'), _line(20, 'Merge clusters 0, 1 to 10.')]
    assert _confirmed(lines) == set()

    # The log does not say what a split made: the trimmed cluster has to be given its group
    # again for the group to count. The journal says it, and the group follows the cluster.
    part = {'n_spikes': 5, 'group': 'good'}
    journal = [
        _journal_event(0, 'session_start', 0),
        _journal_event(1, 'label', 5, field='group', cluster_ids=[2], value='good'),
        _journal_event(
            2, 'split', 10, deleted=[2], added=[{'id': 11, **part}, {'id': 12, **part}]
        ),
        _journal_event(3, 'save', 20),
    ]
    truth = confirm_groups(parse_journal(journal), _curated())
    confirmed = {unit['id']: unit['group_confirmed'] for unit in truth['final_units']}
    # The spikes taken inherited `good`, and were saved as noise by something else.
    assert confirmed == {3: False, 4: False, 10: False, 11: True, 12: False}

    # A group accepted in bulk from the unit classifier, or set by an automation, was not
    # checked by a person.
    journal = [
        _journal_event(0, 'session_start', 0),
        _journal_event(1, 'action_requested', 5, name='accept_suggestions_above', args=[0.9]),
        _journal_event(
            2,
            'label',
            5,
            field='group',
            cluster_ids=[3],
            value='noise',
            action='accept_suggestions_above',
            request_seq=1,
        ),
        _journal_event(
            3, 'label', 6, actor='auto:rule', field='group', cluster_ids=[4], value='mua'
        ),
        _journal_event(4, 'label', 7, field='group', cluster_ids=[10], value='good'),
        _journal_event(5, 'save', 20),
    ]
    truth = confirm_groups(parse_journal(journal), _curated())
    assert {u['id'] for u in truth['final_units'] if u['group_confirmed']} == {10}


def test_compared_pairs():
    truth = _curated()
    lines = [
        *_session_start(0),
        # Clusters 0 and 1, which were merged afterwards.
        _line(10, 'Clusters selected: [0] (1)', 'DEBUG'),
        _line(12, 'Similar clusters selected: [1] (4)', 'DEBUG'),
        # Clusters 3 and 4, twice, and left apart.
        _line(20, 'Clusters selected: [3] (4)', 'DEBUG'),
        _line(21, 'Similar clusters selected: [4] (0)', 'DEBUG'),
        _line(51, 'Clusters selected: [4, 3] (0)', 'DEBUG'),
        # The merged cluster and the trimmed one, under their final ids, and a cluster that
        # only existed in between, of which the log says nothing.
        _line(61, 'Clusters selected: [10, 11, 107] (0)', 'DEBUG'),
        # A break.
        _line(1000, 'Clusters selected: [3] (4)', 'DEBUG'),
    ]
    pairs = compared_pairs(parse_phy_log(lines), truth)
    by_ids = {tuple(pair['unit_ids']): pair for pair in pairs}

    assert set(by_ids) == {(0, 1), (3, 4), (0, 2), (1, 2)}
    assert by_ids[0, 1] == {'unit_ids': [0, 1], 'n_shown': 1, 'shown_s': 8.0, 'merged': True}
    assert by_ids[3, 4] == {'unit_ids': [3, 4], 'n_shown': 2, 'shown_s': 40.0, 'merged': False}
    # The merged cluster stands for its two clusters, and a break counts for two minutes.
    assert by_ids[0, 2]['merged'] is False and by_ids[1, 2]['merged'] is False
    assert by_ids[0, 2]['shown_s'] == EFFORT_CAP
    # Longest shown first.
    assert [pair['shown_s'] for pair in pairs] == sorted(
        (pair['shown_s'] for pair in pairs), reverse=True
    )


def test_compared_pairs_leaves_out_what_cannot_be_trusted():
    truth = _curated()
    many = list(range(7))
    lines = [
        *_session_start(0, 'aaaaaaaa-0000-0000-0000-000000000000'),
        # Too many clusters at once to be a comparison.
        _line(10, f'Clusters selected: {many} (9)', 'DEBUG'),
        _line(20, 'Clusters selected: [3, 4] (0)', 'DEBUG'),
        _line(30, 'Clusters selected: [3] (4)', 'DEBUG'),
    ]
    parsed = parse_phy_log(lines)
    assert [pair['unit_ids'] for pair in compared_pairs(parsed, truth)] == [[3, 4]]
    assert [p['unit_ids'] for p in compared_pairs(parsed, truth, max_shown=7)][0] == [3, 4]
    assert len(compared_pairs(parsed, truth, max_shown=7)) > 1

    # The ids of a session that no save kept may be those of other clusters.
    mark_persisted(parsed, [])
    assert compared_pairs(parsed, truth) == []

    # A cluster that was cut in two is not one unit to compare.
    initial = _clusters((0, 100), (1, 100))
    final = _clusters((5, 60), (6, 40), (1, 100))
    cut, _ = derive_truth(initial, final)
    lines = [*_session_start(0), _line(10, 'Clusters selected: [0, 1] (2)', 'DEBUG')]
    assert compared_pairs(parse_phy_log(lines), cut) == []


# ------------------------------------------------------------------------------
# Actions from the journal
# ------------------------------------------------------------------------------


def _journal_event(seq, event_type, seconds, session_id='s1', actor='user', **fields):
    """An event as the curation journal writes it, `seconds` after 18:00 UTC."""
    moment = datetime.fromtimestamp(_START + seconds, tz=timezone.utc)
    return {
        'schema_version': 1,
        'session_id': session_id,
        'seq': seq,
        't': moment.isoformat(timespec='milliseconds'),
        'actor': actor,
        'type': event_type,
        **fields,
    }


def _journal(session_id='s1'):
    part = {'n_spikes': 5, 'group': 'noise'}
    events = [
        _journal_event(0, 'session_start', 0, dataset_id='abc', clusters=[[1, 10, None]]),
        _journal_event(1, 'views', 0.1, names=['ClusterView']),
        _journal_event(2, 'select', 5, cluster_ids=[1], similar_ids=[2], rows=[{'id': 1}]),
        _journal_event(3, 'action_requested', 10, name='merge', args=[]),
        _journal_event(
            4, 'merge', 10, deleted=[1, 2], added=[{'id': 10, 'n_spikes': 30}], action='merge'
        ),
        _journal_event(5, 'select', 10.1, cluster_ids=[10], similar_ids=[], action='merge'),
        _journal_event(6, 'note', 12, text='same waveform', target_seq=4),
        _journal_event(7, 'action_requested', 20, name='split_noise', args=[]),
        _journal_event(
            8,
            'split',
            20,
            deleted=[10],
            added=[{'id': 11, **part}, {'id': 12, 'n_spikes': 25, 'group': None}],
            action='split_noise',
            request_seq=7,
        ),
        _journal_event(
            9,
            'label',
            20,
            field='group',
            cluster_ids=[11],
            value='noise',
            action='split_noise',
            request_seq=7,
        ),
        _journal_event(10, 'action_requested', 30, name='undo', args=[]),
        _journal_event(11, 'undo', 30, kind='meta', target_seq=9, action='undo', request_seq=10),
        _journal_event(12, 'undo', 30, kind='assign', target_seq=8, action='undo', request_seq=10),
        _journal_event(13, 'action_requested', 40, name='accept_suggestions_above', args=[0.9]),
        _journal_event(
            14,
            'label',
            40,
            field='group',
            cluster_ids=[3, 4],
            value='noise',
            action='accept_suggestions_above',
            request_seq=13,
        ),
        _journal_event(
            15,
            'label',
            40,
            field='group',
            cluster_ids=[5],
            value='good',
            action='accept_suggestions_above',
            request_seq=13,
        ),
        _journal_event(16, 'save', 50),
        _journal_event(
            17, 'label', 60, actor='auto:classifier', field='group', cluster_ids=[6], value='noise'
        ),
        _journal_event(18, 'label', 1000, field='group', cluster_ids=[7], value='mua'),
    ]
    return [{**event, 'session_id': session_id} for event in events]


def test_parse_journal():
    parsed = parse_journal(_journal())

    (session,) = parsed['sessions']
    assert session == {
        'index': 0,
        'session_id': 's1',
        'time_base': 'utc',
        't_start': _START,
        't_end': _START + 1000,
        'n_lines': 19,
        'active_s': 60 + EFFORT_CAP,
        'n_events': len(parsed['events']),
        'source': 'journal',
        'dataset_id': 'abc',
        'n_saves': 1,
    }
    events = parsed['events']
    assert [event['type'] for event in events] == [
        'select',
        'select_similar',
        'merge',
        'select',
        'split',
        'label',
        'undo',
        'undo',
        'accept_suggestions',
        'label',
        'label',
        'label',
        'label',
    ]
    assert [event['seq'] for event in events] == list(range(13))
    select, similar, merge, after_merge, split, split_label = events[:6]
    assert (select['cluster_ids'], similar['cluster_ids']) == ([1], [2])
    assert merge == {
        'seq': 2,
        'session': 0,
        't': _START + 10,
        'type': 'merge',
        'deleted': [1, 2],
        'added': 10,
        'action': 'merge',
        'effort_s': 10.0,
        'note': 'same waveform',
    }
    # The selection that phy made after the merge.
    assert after_merge['action'] == 'merge'
    assert split == {
        **split,
        'n_spikes': 30,
        'cluster_ids': [10],
        'added_ids': [11, 12],
        'new_cluster': 11,
        'method': 'split_noise',
        'undone': True,
    }
    # The group that a split gives its new cluster, and the two halves of its undo.
    assert split_label['part_of'] == 'split' and 'effort_s' not in split_label
    assert split_label['undone'] is True
    undo_label, undo_split = events[6:8]
    assert (undo_label['target'], undo_split['target']) == (split_label['seq'], split['seq'])
    assert undo_label['effort_s'] == approx(10) and 'part_of' not in undo_label
    assert undo_split['part_of'] == 'undo' and 'effort_s' not in undo_split
    assert 'request_seq' not in undo_label

    accept, first, second, automatic, unsaved = events[8:]
    assert accept == {**accept, 'threshold': 0.9, 'effort_s': 10.0}
    assert first['part_of'] == second['part_of'] == 'accept_suggestions'
    # An automation worked no time, and its events say that no person made them.
    assert automatic['actor'] == 'auto:classifier' and 'effort_s' not in automatic
    # The time of the person since their last action, whatever an automation did meanwhile.
    assert 'actor' not in unsaved and unsaved['effort_s'] == approx(20 + EFFORT_CAP)
    # What came after the last save is not in the dataset.
    assert [event.get('persisted') for event in events[-3:]] == [None, False, False]

    summary = effort_summary(parsed)
    assert {name: row['n'] for name, row in summary['categories'].items()} == {
        'accept_suggestions': 1,
        'merge': 1,
        'mua': 1,
        'split': 1,
        'undo': 1,
    }


def test_parse_journal_of_a_session_that_never_saved():
    events = [event for event in _journal() if event['type'] != 'save']
    parsed = parse_journal(events)
    assert parsed['sessions'][0]['n_saves'] == 0
    assert all(event['persisted'] is False for event in parsed['events'])
    # The history file has nothing to add about a session of the journal.
    mark_persisted(parsed, [('s1', _START + 2000)])
    assert all(event['persisted'] is False for event in parsed['events'])
    assert parse_journal([]) == {
        'sessions': [],
        'events': [],
        'n_lines': 0,
        'n_repeated_lines': 0,
        'n_unparsed_lines': 0,
        'effort_cap': EFFORT_CAP,
    }


def test_merge_parsed():
    log = parse_phy_log(
        [
            _old_line('09:00:00.000', 'Initialize joblib cache dir at `x`.', 'D', 'context:99'),
            _old_line('09:00:05.000', 'Merge clusters 5, 6 to 7.'),
            # The session that the journal has too.
            *_session_start(0, 'aaaa1111'),
            _line(10, 'Merge clusters 1, 2 to 10.'),
            _line(30, 'Undo cluster assign.'),
            # A session that only the log has: the journal was disabled.
            *_session_start(2000, 'bbbb2222'),
            *_move(2010, [8], 'good'),
        ]
    )
    later = [
        _journal_event(0, 'session_start', 5000, session_id='cccc3333', dataset_id='abc'),
        _journal_event(
            1,
            'merge',
            5010,
            session_id='cccc3333',
            deleted=[3, 4],
            added=[{'id': 20, 'n_spikes': 9}],
        ),
        _journal_event(2, 'undo', 5020, session_id='cccc3333', kind='assign', target_seq=1),
    ]
    merged = merge_parsed(log, parse_journal([*_journal('aaaa1111'), *later]))

    sessions = merged['sessions']
    assert [session['index'] for session in sessions] == [0, 1, 2, 3]
    assert [session['session_id'] for session in sessions] == [
        None,
        'aaaa1111',
        'bbbb2222',
        'cccc3333',
    ]
    assert [session.get('source') for session in sessions] == [None, 'journal', None, 'journal']
    events = merged['events']
    assert [event['seq'] for event in events] == list(range(len(events)))
    # In the order of the sessions, each event in its session.
    assert [event['session'] for event in events] == sorted(event['session'] for event in events)
    merges = [event for event in events if event['type'] == 'merge']
    assert [(m['session'], m['added']) for m in merges] == [(0, 7), (1, 10), (3, 20)]
    # The session of the journal is not read from the log as well.
    assert sum(event['session'] == 1 for event in events) == 13
    assert [event['value'] for event in events if event['session'] == 2] == ['good']
    # An undo still points at its action.
    undo = events[-1]
    assert undo['type'] == 'undo' and events[undo['target']] is merges[-1]
    assert merges[-1]['undone'] is True
    assert merged['n_lines'] == log['n_lines'] + 22


def test_mark_superseded_by_the_dataset_of_a_session():
    events = [
        _journal_event(0, 'session_start', 0, session_id='s1', dataset_id='old'),
        _journal_event(1, 'label', 5, session_id='s1', field='group', cluster_ids=[1], value='x'),
        _journal_event(2, 'save', 6, session_id='s1'),
        _journal_event(0, 'session_start', 100, session_id='s2', dataset_id='new'),
        _journal_event(
            1, 'label', 105, session_id='s2', field='group', cluster_ids=[1], value='y'
        ),
        _journal_event(2, 'save', 106, session_id='s2'),
    ]
    parsed = mark_superseded(parse_journal(events), dataset_id='new')
    assert [session['superseded'] for session in parsed['sessions']] == [True, False]
    first, second = parsed['events']
    assert first['superseded'] is True and first['persisted'] is False
    assert 'superseded' not in second and 'persisted' not in second
    assert parsed['n_resets'] == 1

    # Without the identifier of the dataset, or with the same one, nothing is superseded.
    assert mark_superseded(parse_journal(events))['n_resets'] == 0
    same = [{**event, 'dataset_id': 'new'} if 'dataset_id' in event else event for event in events]
    assert mark_superseded(parse_journal(same), dataset_id='new')['n_resets'] == 0
