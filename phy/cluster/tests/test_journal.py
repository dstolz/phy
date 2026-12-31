"""Tests of the curation journal that need no supervisor."""

import json
import logging
from datetime import datetime

import numpy as np
from pytest import raises

from .._journal import (
    JOURNAL_SCHEMA_VERSION,
    CurationJournal,
    _plain,
    decode_spike_ids,
    encode_spike_ids,
    read_journal,
    replay_journal,
    split_parts,
)

# ------------------------------------------------------------------------------
# Values and spikes
# ------------------------------------------------------------------------------


def test_plain():
    value = {
        1: np.int32(3),
        'float': np.float32(0.5),
        'nan': float('nan'),
        'inf': np.inf,
        'bool': np.bool_(True),
        'array': np.arange(3),
        'tuple': (1, 'a', None),
        'set': {2},
        'object': logging.DEBUG,
        'other': datetime,
    }
    plain = _plain(value)
    assert plain == {
        '1': 3,
        'float': 0.5,
        'nan': None,
        'inf': None,
        'bool': True,
        'array': [0, 1, 2],
        'tuple': [1, 'a', None],
        'set': [2],
        'object': 10,
        'other': str(datetime),
    }
    # Nothing that JSON refuses or that it would write as a number that is not one.
    assert json.loads(json.dumps(plain, allow_nan=False)) == plain
    assert type(plain['1']) is int and type(plain['bool']) is bool


def test_encode_spike_ids():
    for spike_ids in ([], [7], [5, 3, 3, 9], np.arange(0, 100000, 7), [2**40, 2**40 + 1, 3]):
        encoded = encode_spike_ids(spike_ids)
        assert json.loads(json.dumps(encoded)) == encoded
        decoded = decode_spike_ids(encoded)
        assert decoded.dtype == np.int64
        assert decoded.tolist() == sorted(set(np.asarray(spike_ids).tolist()))
        assert encoded['n'] == len(decoded)

    # Close spikes cost little.
    assert len(encode_spike_ids(np.arange(100000))['data']) < 1000
    assert encode_spike_ids([2**40])['dtype'] == '<u8'

    encoded = encode_spike_ids([1, 2, 3])
    with raises(ValueError, match='damaged'):
        decode_spike_ids({**encoded, 'n': 4})
    with raises(ValueError, match='Unknown encoding'):
        decode_spike_ids({**encoded, 'dtype': 'object'})


def _stored(spike_ids, spike_clusters, descendants):
    sizes, stored = split_parts(spike_ids, spike_clusters, descendants)
    return sizes, {new: ids.tolist() for new, ids in stored.items()}


def test_split_parts():
    spikes = np.arange(10)

    # Two spikes taken from a cluster: what is left of it is not recorded.
    new = np.where(np.isin(spikes, [2, 3]), 10, 11)
    assert _stored(spikes, new, [(5, 10), (5, 11)]) == ({10: 2, 11: 8}, {10: [2, 3]})

    # Most of the cluster taken: the smaller part is recorded, whichever it is.
    new = np.where(np.isin(spikes, [2, 3]), 11, 10)
    assert _stored(spikes, new, [(5, 10), (5, 11)]) == ({10: 8, 11: 2}, {11: [2, 3]})

    # A cluster cut in three: every part but the largest.
    new = np.array([10] * 5 + [11] * 3 + [12] * 2)
    sizes, stored = _stored(spikes, new, [(5, 10), (5, 11), (5, 12)])
    assert sizes == {10: 5, 11: 3, 12: 2}
    assert stored == {11: [5, 6, 7], 12: [8, 9]}

    # The order of the spikes does not matter.
    order = np.array([9, 0, 5, 3, 7, 1, 8, 2, 6, 4])
    assert _stored(spikes[order], new[order], [(5, 10), (5, 11), (5, 12)]) == (sizes, stored)


def test_split_parts_of_several_clusters():
    # Spikes trimmed from two clusters at once, into one new cluster.
    spikes = np.arange(20)
    new = np.array([21] * 10 + [22] * 10)
    new[[1, 12]] = 20
    descendants = [(5, 20), (6, 20), (5, 21), (6, 22)]
    assert _stored(spikes, new, descendants) == ({20: 2, 21: 9, 22: 9}, {20: [1, 12]})

    # A whole cluster taken with one spike of another: the cluster of the spikes taken comes
    # from two clusters, so it is recorded even though it is the largest part of one.
    spikes = np.array([0, 1, 2, 3, 10, 11, 12])
    new = np.array([20, 20, 20, 20, 20, 21, 21])
    sizes, stored = _stored(spikes, new, [(5, 20), (6, 20), (6, 21)])
    assert sizes == {20: 5, 21: 2}
    assert stored == {20: [0, 1, 2, 3, 10]}


# ------------------------------------------------------------------------------
# File
# ------------------------------------------------------------------------------


def test_journal_write_and_read(tempdir):
    path = tempdir / 'journal.jsonl'
    journal = CurationJournal(path, {'session_id': 'abc', 'software': {'phy': '2.2'}})
    assert journal.n_events == 0 and not path.exists()

    assert journal.write('session_start', clusters=[(np.int64(3), 10, None)]) == 0
    assert journal.write('merge', deleted=np.array([1, 2]), added=[{'id': np.int32(9)}]) == 1
    assert journal.n_events == 2

    first, second = read_journal(path)
    assert first == {
        'schema_version': JOURNAL_SCHEMA_VERSION,
        'session_id': 'abc',
        'seq': 0,
        't': first['t'],
        'actor': 'user',
        'type': 'session_start',
        'clusters': [[3, 10, None]],
    }
    assert datetime.fromisoformat(first['t']).utcoffset().total_seconds() == 0
    assert (second['seq'], second['deleted'], second['added']) == (1, [1, 2], [{'id': 9}])
    # One event on each line, with nothing held open in between.
    assert len(path.read_text(encoding='utf8').splitlines()) == 2

    # Another session of the same dataset goes on in the same file.
    other = CurationJournal(path, {'session_id': 'def'})
    assert other.write('save') == 0
    assert [(e['session_id'], e['seq']) for e in read_journal(path)] == [
        ('abc', 0),
        ('abc', 1),
        ('def', 0),
    ]


def test_read_journal_leaves_out_what_it_cannot_read(tempdir):
    assert read_journal(tempdir / 'missing.jsonl') == []
    path = tempdir / 'journal.jsonl'
    CurationJournal(path, {'session_id': 'abc'}).write('save')
    with path.open('a', encoding='utf8') as stream:
        stream.write('[1, 2]\n')
        stream.write(json.dumps({'schema_version': 99, 'type': 'save'}) + '\n')
        stream.write(json.dumps({'schema_version': JOURNAL_SCHEMA_VERSION}) + '\n')
        # A session that was killed while it wrote.
        stream.write('{"schema_version": 1, "type": "mer')
    assert [event['type'] for event in read_journal(path)] == ['save']


def test_journal_actor(tempdir):
    path = tempdir / 'journal.jsonl'
    journal = CurationJournal(path)
    journal.write('label')
    with journal.acting_as('auto:classifier'):
        journal.write('label')
    with raises(RuntimeError), journal.acting_as('auto:other'):
        raise RuntimeError
    journal.write('label')
    assert [event['actor'] for event in read_journal(path)] == ['user', 'auto:classifier', 'user']
    assert read_journal(path)[0]['session_id'] is None


def test_journal_disable(tempdir, caplog):
    path = tempdir / 'journal.jsonl'
    journal = CurationJournal(path)
    journal.write('label')
    with caplog.at_level(logging.WARNING, logger='phy.cluster._journal'):
        journal.disable(OSError('disk full'))
        journal.disable(OSError('again'))
    # Said once.
    (record,) = caplog.records
    assert 'Curation journal disabled for this session (OSError: disk full)' in record.message
    assert 'The curation itself is not affected' in record.message
    assert journal.write('label') is None
    assert journal.n_events == 1 and len(read_journal(path)) == 1

    # A file that cannot be written is an error for the caller to handle.
    with raises(OSError):
        CurationJournal(tempdir / 'no' / 'such' / 'directory.jsonl').write('label')


# ------------------------------------------------------------------------------
# Replay
# ------------------------------------------------------------------------------


def _split_event(seq, spike_clusters, taken, new, rest):
    """The event of a split that takes some spikes of one cluster."""
    (old,) = np.unique(spike_clusters[taken])
    spike_ids = np.flatnonzero(spike_clusters == old)
    assigned = np.where(np.isin(spike_ids, taken), new, rest)
    sizes, stored = split_parts(spike_ids, assigned, [(old, new), (old, rest)])
    return {
        'seq': seq,
        'type': 'split',
        'deleted': [int(old)],
        'added': [{'id': c, 'n_spikes': n} for c, n in sizes.items()],
        'descendants': [[int(old), new], [int(old), rest]],
        'spikes': {str(c): encode_spike_ids(ids) for c, ids in stored.items()},
    }


def test_replay_journal():
    base = np.repeat([0, 1, 2], 10)
    merge = {'seq': 0, 'type': 'merge', 'deleted': [0, 1], 'added': [{'id': 3}]}
    after_merge = np.where(base == 2, 2, 3)
    assert replay_journal(base, [merge]).tolist() == after_merge.tolist()
    # The spikes given are not changed.
    assert base.tolist() == np.repeat([0, 1, 2], 10).tolist()

    # Three spikes taken from the merged cluster.
    split = _split_event(1, after_merge, [4, 5, 12], new=4, rest=5)
    expected = after_merge.copy()
    expected[after_merge == 3] = 5
    expected[[4, 5, 12]] = 4
    assert replay_journal(base, [merge, split]).tolist() == expected.tolist()
    # In the order of `seq`, whatever the order of the list.
    assert replay_journal(base, [split, merge]).tolist() == expected.tolist()

    undo = {'seq': 2, 'type': 'undo', 'kind': 'assign', 'target_seq': 1}
    assert replay_journal(base, [merge, split, undo]).tolist() == after_merge.tolist()
    redo = {'seq': 3, 'type': 'redo', 'kind': 'assign', 'target_seq': 1}
    assert replay_journal(base, [merge, split, undo, redo]).tolist() == expected.tolist()
    # The undo of a group, and the events that change no spike, change nothing here.
    others = [
        {'seq': 4, 'type': 'label', 'field': 'group', 'cluster_ids': [4], 'value': 'noise'},
        {'seq': 5, 'type': 'undo', 'kind': 'meta', 'target_seq': 4},
        {'seq': 6, 'type': 'select', 'cluster_ids': [4]},
    ]
    assert replay_journal(base, [merge, split, *others]).tolist() == expected.tolist()

    both = [merge, split, undo, {'seq': 3, 'type': 'undo', 'kind': 'assign', 'target_seq': 0}]
    assert replay_journal(base, both).tolist() == base.tolist()


def test_replay_journal_most_of_a_cluster_taken():
    base = np.repeat([0, 1], 10)
    taken = np.arange(2, 10)
    split = _split_event(0, base, taken, new=2, rest=3)
    # The spikes that were left are those recorded.
    assert list(split['spikes']) == ['3']
    expected = base.copy()
    expected[:2] = 3
    expected[taken] = 2
    assert replay_journal(base, [split]).tolist() == expected.tolist()


def test_replay_journal_refuses_what_it_cannot_apply():
    base = np.repeat([0, 1], 10)
    split = _split_event(0, base, [1, 2], new=2, rest=3)
    without = {key: value for key, value in split.items() if key != 'spikes'}
    with raises(ValueError, match='are not in the journal'):
        replay_journal(base, [{**without, 'spikes_left_out': True}])
    with raises(ValueError, match='cannot be applied'):
        replay_journal(base, [{**split, 'descendants': [[0, 2]]}])
