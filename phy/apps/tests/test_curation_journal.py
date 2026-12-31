"""Tests of the curation journal in a curation session."""

import dataclasses
import json
import logging

import numpy as np
from phylib.io.model import get_template_params
from phylib.io.tests.conftest import _make_dataset
from phylib.utils import connect, emit, unconnect

from phy.cluster._journal import (
    JOURNAL_FILENAME,
    MAX_ARGUMENT_LENGTH,
    CurationJournal,
    decode_spike_ids,
    read_journal,
    replay_journal,
    split_origin,
)
from phy.cluster.views.waveform import WaveformSplitBox

from .._curation_replay import replay_dataset
from ..base import BaseController
from ..template.gui import TemplateController

# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------


class _NoJournalController(TemplateController):
    enable_curation_journal = False


def _dataset(tempdir, name='dataset', shift=0):
    path = tempdir / name
    path.mkdir()
    params_path = _make_dataset(path, param='dense', has_spike_attributes=False)
    if shift:
        np.save(path / 'spike_times.npy', np.load(path / 'spike_times.npy') + shift)
    return params_path


class _Session:
    """An open template GUI."""

    def __init__(self, tempdir, params_path, controller_class=TemplateController):
        self.path = params_path.parent
        self.controller = controller_class(
            config_dir=tempdir / 'config',
            clear_cache=True,
            clear_state=True,
            enable_threading=False,
            **get_template_params(params_path),
        )
        self.gui = self.controller.create_gui(do_prompt_save=False)
        self.supervisor = self.controller.supervisor

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.gui.close()
        self.controller.close()

    @property
    def journal(self):
        return read_journal(self.path / JOURNAL_FILENAME)

    def largest(self, n):
        """The `n` largest clusters, smallest first."""
        supervisor = self.supervisor
        counts = {int(c): supervisor.n_spikes(c) for c in supervisor.clustering.cluster_ids}
        return sorted(counts, key=counts.get)[-n:]


def _curate(session):
    """A merge with its group, a split undone and done again, and a move. Returns the
    clusters and the spikes concerned."""
    supervisor = session.supervisor
    a, b, c, d = session.largest(4)
    supervisor.select([a, b])
    supervisor.block()
    supervisor.actions.merge()
    supervisor.block()
    supervisor.actions.move_best_to_good()
    supervisor.block()
    supervisor.select([c])
    supervisor.block()
    taken = [int(s) for s in supervisor.clustering.spikes_per_cluster[c][:3]]
    supervisor.actions.split(taken)
    supervisor.block()
    supervisor.actions.undo()
    supervisor.block()
    supervisor.actions.redo()
    supervisor.block()
    # Called from code, as a plugin would.
    supervisor.move('noise', [d])
    supervisor.block()
    return a, b, c, d, taken


def _types(events):
    return [event['type'] for event in events]


def _one(events, event_type):
    (event,) = [event for event in events if event['type'] == event_type]
    return event


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def test_journal_is_kept_by_the_template_gui_only():
    assert BaseController.enable_curation_journal is False
    assert TemplateController.enable_curation_journal is True


def test_journal_of_a_session(qtbot, tempdir):
    params_path = _dataset(tempdir)
    path = params_path.parent
    with _Session(tempdir, params_path) as session:
        a, b, c, d, taken = _curate(session)
        merged = int(session.supervisor.clustering.spike_clusters[taken[0]])
        session.supervisor.save()
        events = session.journal
        session_id = session.controller._curation_session['session_id']

    assert _types(events) == [
        'session_start',
        'views',
        'select',
        'action_requested',
        'merge',
        'select',
        'action_requested',
        'label',
        'select',
        'action_requested',
        'split',
        'select',
        'action_requested',
        'undo',
        'select',
        'action_requested',
        'redo',
        'select',
        'label',
        'save',
    ]
    assert [event['seq'] for event in events] == list(range(len(events)))
    assert {event['session_id'] for event in events} == {session_id}
    assert {event['actor'] for event in events} == {'user'}
    # The journal and the curation history are about the same session.
    (saved,) = map(json.loads, (path / 'phy_curation_history.jsonl').read_text().splitlines())
    assert saved['session_id'] == session_id

    start = events[0]
    assert start['session']['session_id'] == session_id
    assert start['dataset_path'] == str(session.controller.dir_path)
    assert len(start['dataset_id']) == 16
    initial = np.load(path / 'spike_templates.npy').ravel()
    counts = dict(zip(*(x.tolist() for x in np.unique(initial, return_counts=True))))
    assert {c: n for c, n, _ in start['clusters']} == counts
    assert 'ClusterView' in events[1]['names'] and 'WaveformView' in events[1]['names']

    # What the person selected, with what the cluster table showed of it.
    select = events[2]
    assert select['cluster_ids'] == [a, b] and select['similar_ids'] == []
    assert 'action' not in select
    assert [row['id'] for row in select['rows']] == [a, b]
    assert select['rows'][0]['n_spikes'] == counts[a]

    request, merge, after_merge = events[3:6]
    assert (request['name'], request['args']) == ('merge', [])
    assert sorted(merge['deleted']) == sorted([a, b])
    (new,) = merge['added']
    assert new == {'id': new['id'], 'n_spikes': counts[a] + counts[b], 'group': None}
    assert (merge['action'], merge['request_seq']) == ('merge', request['seq'])
    # The selection that the supervisor makes after a merge comes after the merge, and says
    # that the person did not make it.
    assert after_merge['cluster_ids'] == [new['id']]
    assert (after_merge['action'], after_merge['request_seq']) == ('merge', request['seq'])

    request, label = events[6:8]
    assert (request['name'], request['args']) == ('move', ['good', 'best'])
    assert label == {
        **label,
        'field': 'group',
        'cluster_ids': [new['id']],
        'value': 'good',
        'previous': {str(new['id']): None},
        'action': 'move',
        'request_seq': request['seq'],
    }

    split = _one(events, 'split')
    assert split['deleted'] == [c] and split['action'] == 'split'
    small, rest = sorted(split['added'], key=lambda part: part['n_spikes'])
    assert (small['n_spikes'], rest['n_spikes']) == (3, counts[c] - 3)
    assert split['descendants'] == sorted([[c, small['id']], [c, rest['id']]])
    # The spikes taken, and not those that are left.
    assert list(split['spikes']) == [str(small['id'])]
    assert decode_spike_ids(split['spikes'][str(small['id'])]).tolist() == taken

    undo, redo = _one(events, 'undo'), _one(events, 'redo')
    assert (undo['kind'], undo['target_seq']) == ('assign', split['seq'])
    assert [part['id'] for part in undo['added']] == [c]
    assert sorted(undo['deleted']) == sorted([small['id'], rest['id']])
    assert (redo['kind'], redo['target_seq']) == ('assign', split['seq'])
    assert sorted(part['id'] for part in redo['added']) == sorted([small['id'], rest['id']])

    # An action that code called has no request.
    move = events[-2]
    assert (move['cluster_ids'], move['value']) == ([d], 'noise')
    assert 'action' not in move and 'request_seq' not in move
    assert events[-1]['type'] == 'save'
    assert merged == rest['id'] or merged == small['id']

    # The journal lacks nothing: its merges and splits give the clusters that were saved.
    saved_clusters = np.load(path / 'spike_clusters.npy').ravel()
    assert replay_journal(initial, events).tolist() == saved_clusters.tolist()


def test_journal_of_groups_and_their_undo(qtbot, tempdir):
    params_path = _dataset(tempdir)
    with _Session(tempdir, params_path) as session:
        supervisor = session.supervisor
        a, b = session.largest(2)
        supervisor.move('good', [a])
        supervisor.block()
        supervisor.move('noise', [a, b])
        supervisor.block()
        supervisor.undo()
        supervisor.block()
        supervisor.label('quality', 3, cluster_ids=[b])
        supervisor.block()
        events = session.journal

    first, second, labelled = [event for event in events if event['type'] == 'label']
    assert first['previous'] == {str(a): None}
    # The group that each cluster had, which the first move had set for one of them.
    assert second['previous'] == {str(a): 'good', str(b): None}
    undo = _one(events, 'undo')
    assert (undo['kind'], undo['target_seq']) == ('meta', second['seq'])
    assert undo['cluster_ids'] == [a, b]
    assert undo['groups'] == {str(a): 'good', str(b): None}
    # Another label than the group.
    assert (labelled['field'], labelled['value']) == ('quality', 3)
    assert 'previous' not in labelled


def test_journal_of_a_selection_shown_twice(qtbot, tempdir):
    params_path = _dataset(tempdir)
    with _Session(tempdir, params_path) as session:
        supervisor = session.supervisor
        a, b = session.largest(2)
        supervisor.select([a])
        supervisor.block()
        # The views are told again of the same selection.
        emit('select', supervisor, supervisor.selected)
        supervisor.select([a, b])
        supervisor.block()
        selections = [e['cluster_ids'] for e in session.journal if e['type'] == 'select']
    assert selections == [[a], [a, b]]


def test_journal_note(qtbot, tempdir):
    params_path = _dataset(tempdir)
    with _Session(tempdir, params_path) as session:
        recorder = session.controller._journal
        (a,) = session.largest(1)
        session.supervisor.move('noise', [a])
        session.supervisor.block()
        assert recorder.note('  ') is None
        seq = recorder.note(' axon, not a soma ')
        events = session.journal
    note = _one(events, 'note')
    assert note['seq'] == seq
    assert note['text'] == 'axon, not a soma'
    assert note['target_seq'] == _one(events, 'label')['seq']


def test_journal_note_action(qtbot, tempdir):
    params_path = _dataset(tempdir)
    with _Session(tempdir, params_path) as session:
        (a,) = session.largest(1)
        session.supervisor.move('noise', [a])
        session.supervisor.block()
        # Edit > Add curation note, with the text that its dialog would return.
        session.supervisor.actions.add_curation_note('drifts away after an hour')
        assert session.gui.status_message == 'Note added to the curation journal.'
        session.supervisor.actions.add_curation_note(' ')
        assert session.gui.status_message == 'No note was added to the curation journal.'
        events = session.journal
    note = _one(events, 'note')
    assert note['text'] == 'drifts away after an hour'
    assert note['target_seq'] == _one(events, 'label')['seq']


def test_journal_split_origin(qtbot, tempdir):
    params_path = _dataset(tempdir)
    with _Session(tempdir, params_path) as session:
        supervisor = session.supervisor
        (c,) = session.largest(1)
        supervisor.select([c])
        supervisor.block()
        taken = np.asarray(supervisor.clustering.spikes_per_cluster[c][:3], dtype=np.int64)
        waveform_view = next(v for v in session.gui.views if v.name == 'WaveformView')
        box = WaveformSplitBox(channel_id=0, x0=-0.5, x1=0.5, y0=-1.0, y1=1.0)
        waveform_view.split_boxes = (box,)

        def answer(sender):
            return taken

        # The split key: the supervisor asks the views for the spikes.
        connect(answer, event='request_split', sender=supervisor)
        try:
            supervisor.actions.split()
            supervisor.block()
        finally:
            unconnect(answer)
        # The view has given its boxes, and cleared them: the journal read them before.
        assert not waveform_view.split_boxes

        # A split with the spikes given, as a plugin makes: no view is asked.
        cluster_id = int(supervisor.clustering.spike_clusters[taken[0]])
        many = list(range(MAX_ARGUMENT_LENGTH + 1))
        supervisor.actions.split(supervisor.clustering.spikes_per_cluster[cluster_id][:1])
        supervisor.block()
        supervisor.actions.label('quality', many)
        supervisor.block()
        events = session.journal

    first, second = [event for event in events if event['type'] == 'split']
    assert first['origins'] == [
        {'view': 'WaveformView', 'method': 'waveform_box', 'boxes': [dataclasses.asdict(box)]}
    ]
    assert decode_spike_ids(next(iter(first['spikes'].values()))).tolist() == taken.tolist()
    assert 'origins' not in second
    # The request has the spikes of a short list, and only the length of a long one.
    requests = [event for event in events if event['type'] == 'action_requested']
    assert requests[-2]['name'] == 'split' and len(requests[-2]['args'][0]) == 1
    assert requests[-1]['args'] == ['quality', {'n': MAX_ARGUMENT_LENGTH + 1}]


def test_split_origin_of_the_views(qtbot, tempdir, monkeypatch):
    """The journal reads how a split is made from the views: this fails if a view renames
    what it reads."""
    params_path = _dataset(tempdir)
    with _Session(tempdir, params_path) as session:
        views = {view.name: view for view in session.gui.views}
        assert all(split_origin(view) is None for view in views.values())

        amplitude = views['AmplitudeView']
        assert amplitude.split_threshold is None
        monkeypatch.setattr(amplitude, 'split_threshold', 12.5)
        assert split_origin(amplitude) == {
            'view': 'AmplitudeView',
            'method': 'amplitude_threshold',
            'threshold': 12.5,
        }

        waveform = views['WaveformView']
        assert waveform.split_boxes == ()
        box = WaveformSplitBox(channel_id=3, x0=-0.5, x1=0.5, y0=-1.0, y1=1.0)
        monkeypatch.setattr(waveform, 'split_boxes', (box,))
        assert split_origin(waveform)['boxes'] == [
            {'channel_id': 3, 'x0': -0.5, 'x1': 0.5, 'y0': -1.0, 'y1': 1.0}
        ]

        feature = views['FeatureView']
        assert not feature._seeds
        for pos in ((0.0, 0.0), (0.5, 0.0), (0.5, 0.25)):
            feature.canvas.lasso.add(pos)
        assert split_origin(feature) == {
            'view': 'FeatureView',
            'method': 'lasso',
            'n_points': 3,
            'polygon': [[0.0, 0.0], [0.5, 0.0], [0.5, 0.25]],
        }
        feature.canvas.lasso.clear()
        assert split_origin(feature) is None
        monkeypatch.setattr(feature, '_seeds', [object(), object()])
        assert split_origin(feature) == {'view': 'FeatureView', 'method': 'seeds', 'n_seeds': 2}

    # Anything that is not a view of phy gives nothing, and no error.
    assert split_origin(object()) is None


def test_journal_failure_does_not_touch_the_curation(qtbot, tempdir, monkeypatch, caplog):
    params_path = _dataset(tempdir)
    path = params_path.parent
    with _Session(tempdir, params_path) as session:
        n_before = len(session.journal)
        assert n_before == 2

        def fail(self, event_type, **fields):
            raise OSError('disk full')

        monkeypatch.setattr(CurationJournal, 'write', fail)
        with caplog.at_level(logging.WARNING, logger='phy.cluster._journal'):
            a, b, c, d, taken = _curate(session)
            session.supervisor.save()
        monkeypatch.undo()

        # Every action was made, and saved.
        supervisor = session.supervisor
        assert a not in supervisor.clustering.cluster_ids
        assert supervisor.cluster_meta.get('group', d) == 'noise'
        saved = np.load(path / 'spike_clusters.npy').ravel()
        assert saved.tolist() == supervisor.clustering.spike_clusters.tolist()
        assert (path / 'phy_curation_history.jsonl').exists()

        # The journal stopped, said so once, and stays stopped: a journal with a hole in it
        # would be read as a whole session.
        warnings = [r for r in caplog.records if 'Curation journal disabled' in r.message]
        assert len(warnings) == 1
        assert not session.controller._journal.journal.enabled
        supervisor.move('good', [c])
        supervisor.block()
        assert len(session.journal) == n_before


def test_journal_that_cannot_be_written_from_the_start(qtbot, tempdir, caplog):
    params_path = _dataset(tempdir)
    # Something else has the name of the journal.
    (params_path.parent / JOURNAL_FILENAME).mkdir()
    with (
        caplog.at_level(logging.WARNING, logger='phy.cluster._journal'),
        _Session(tempdir, params_path) as session,
    ):
        _curate(session)
        session.supervisor.save()
    assert len([r for r in caplog.records if 'Curation journal disabled' in r.message]) == 1
    assert (params_path.parent / 'spike_clusters.npy').exists()


def test_save_writes_the_same_curation_with_and_without_journal(qtbot, tempdir):
    with_journal = _dataset(tempdir, 'with')
    without = _dataset(tempdir, 'without')

    with _Session(tempdir, with_journal) as session:
        assert session.controller._journal is not None
        _curate(session)
        session.supervisor.save()
    with _Session(tempdir, without, _NoJournalController) as session:
        assert session.controller._journal is None
        _curate(session)
        session.supervisor.save()

    for name in ('spike_clusters.npy', 'cluster_group.tsv', 'cluster_info.tsv'):
        a = (with_journal.parent / name).read_bytes()
        assert a == (without.parent / name).read_bytes(), name
    assert (with_journal.parent / JOURNAL_FILENAME).exists()
    assert not (without.parent / JOURNAL_FILENAME).exists()


def test_journal_stops_with_its_controller(qtbot, tempdir):
    first = _dataset(tempdir, 'first')
    second = _dataset(tempdir, 'second', shift=3)

    with _Session(tempdir, first) as session:
        (a,) = session.largest(1)
        session.supervisor.move('noise', [a])
        session.supervisor.block()
        closed = session.controller._journal
    n_first = len(read_journal(first.parent / JOURNAL_FILENAME))
    assert closed.supervisor is None and session.controller._journal is None

    # A second dataset in the same process: its actions go to its own journal only.
    with _Session(tempdir, second) as session:
        (a,) = session.largest(1)
        session.supervisor.move('good', [a])
        session.supervisor.block()
        events = session.journal
    assert len(read_journal(first.parent / JOURNAL_FILENAME)) == n_first
    assert _types(events) == ['session_start', 'views', 'label']

    # The first dataset again: a new session, after the first one in the same file.
    with _Session(tempdir, first) as session:
        pass
    events = read_journal(first.parent / JOURNAL_FILENAME)
    assert len({event['session_id'] for event in events}) == 2
    assert _types(events)[n_first:] == ['session_start', 'views']
    assert events[n_first]['seq'] == 0


def test_replay_reads_the_journal(qtbot, tempdir):
    params_path = _dataset(tempdir)
    with _Session(tempdir, params_path) as session:
        a, b, c, d, taken = _curate(session)
        session.supervisor.save()
        # After the save: not in the dataset.
        session.supervisor.move('mua', [d])
        session.supervisor.block()

    record, split_spikes, skipped = replay_dataset(params_path)

    assert record['sources'] == ['log', 'journal']
    (session,) = record['log']['sessions']
    # The session is read once, from the journal.
    assert session['source'] == 'journal'
    assert session['dataset_id'] == record['dataset_id']
    assert not session['superseded'] and session['n_saves'] == 1
    assert record['reconciliation'] == {
        'labels_checked': 2,
        'labels_agree': 2,
        'merges_truth': 1,
        'merges_logged': 1,
        'merges_confirmed': 1,
        'splits_truth': 1,
        'splits_logged': 1,
        'reconciled': True,
        'reasons': [],
    }
    events = record['log']['events']
    (split,) = [event for event in events if event['type'] == 'split']
    # The journal says which cluster was split and what it became.
    assert split['cluster_ids'] == [c] and len(split['added_ids']) == 2
    assert split['method'] == 'split' and 'undone' not in split
    (unsaved,) = [event for event in events if event.get('value') == 'mua']
    assert unsaved['persisted'] is False
    # The clusters that were merged were shown together first.
    assert {'unit_ids': sorted([a, b]), 'merged': True}.items() <= record['compared_pairs'][
        0
    ].items()
    categories = record['effort']['categories']
    assert {name: row['n'] for name, row in categories.items()} == {
        'good': 1,
        'merge': 1,
        'mua': 1,
        'noise': 1,
        'split': 1,
        'undo': 2,
    }
    assert sorted(split_spikes) == [f'{c}_{int(k)}' for k in split_spikes_keys(record, c)]


def split_spikes_keys(record, cluster_id):
    """The final clusters that hold the smaller parts of a split cluster."""
    (split,) = [s for s in record['truth']['splits'] if s['initial_id'] == cluster_id]
    return sorted(part['final_id'] for part in split['parts'][1:])


def test_replay_of_a_dataset_that_was_sorted_again(qtbot, tempdir):
    params_path = _dataset(tempdir)
    with _Session(tempdir, params_path) as session:
        _curate(session)
        session.supervisor.save()
    # The recording is sorted again, and the journal stays where it was.
    path = params_path.parent
    np.save(path / 'spike_times.npy', np.load(path / 'spike_times.npy') + 2)
    np.save(path / 'spike_clusters.npy', np.load(path / 'spike_templates.npy'))
    (path / 'cluster_group.tsv').unlink()

    record, _, _ = replay_dataset(params_path)

    (session,) = record['log']['sessions']
    assert session['dataset_id'] != record['dataset_id']
    assert session['superseded']
    assert all(event['persisted'] is False for event in record['log']['events'])
    assert record['log']['n_resets'] == 1
    assert record['compared_pairs'] == []
    assert record['reconciliation']['reasons'] == [
        'the log has no curation action that a save kept'
    ]
