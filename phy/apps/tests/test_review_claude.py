"""Tests of the review of a sorting with Claude: what is shown, what is sent, what is kept."""

import base64
import json
import re
import sys
from types import SimpleNamespace

import numpy as np
from click.testing import CliRunner
from pytest import fixture, importorskip, mark, raises

from phy.apps import phycli
from phy.cluster._propositions import decode_curation_mapping

from .. import _review_claude
from .._curation_benchmark import read_proposals
from .._review import review_list, review_picture
from .._review_claude import (
    MISSING_ANTHROPIC,
    ReviewError,
    claude_review,
    parse_answer,
    review_proposals,
    usage_cost,
)
from .._review_data import ReviewDataset
from .._review_picture import PAIR_SIZE, UNIT_SIZE, draw_picture
from .._review_proposals import add_proposal, write_merge_propositions
from .test_curation_replay import _dataset, _snapshot

# ------------------------------------------------------------------------------
# A client that answers without the network
# ------------------------------------------------------------------------------


class _AnthropicError(Exception):
    def __init__(self, message='no', status_code=None):
        super().__init__(message)
        self.message, self.status_code = message, status_code


def _error(name, base=_AnthropicError):
    return type(name, (base,), {})


def _fake_anthropic():
    status = _error('APIStatusError')
    names = (
        'AuthenticationError',
        'PermissionDeniedError',
        'NotFoundError',
        'RateLimitError',
        'BadRequestError',
    )
    return SimpleNamespace(
        AnthropicError=_AnthropicError,
        APIStatusError=status,
        APIConnectionError=_error('APIConnectionError'),
        CredentialsError=_error('CredentialsError'),
        **{name: _error(name, status) for name in names},
    )


_ANSWERS = {
    'unit': {
        'rationale': 'A clear trough.',
        'group': 'good',
        'group_probability': 0.9,
        'split_probability': 0.2,
    },
    'pair': {'rationale': 'The same shape.', 'merge_probability': 0.8},
}


def _message(answer, stop_reason='end_turn', model='claude-opus-5-6'):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return SimpleNamespace(
        id='msg_1',
        model=model,
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type='thinking', thinking=''),
            SimpleNamespace(type='text', text=text),
        ],
        usage=SimpleNamespace(
            input_tokens=2000,
            output_tokens=500,
            cache_creation_input_tokens=None,
            cache_read_input_tokens=1000,
        ),
    )


def _kind(params):
    fields = params['output_config']['format']['schema']['required']
    return 'pair' if 'merge_probability' in fields else 'unit'


class _Client:
    """The part of the client of the API that phy uses. `answer(params)` gives a message, or
    raises."""

    def __init__(self, answer=None):
        self.answer = answer or (lambda params: _message(_ANSWERS[_kind(params)]))
        self.requests, self.sent, self._batches = [], [], {}
        self.ended = True
        self.models = SimpleNamespace(retrieve=lambda model: None)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = SimpleNamespace(
            batches=SimpleNamespace(
                create=self._create_batch, retrieve=self._retrieve, results=self._results
            )
        )

    def _create(self, **params):
        self.requests.append(params)
        return self.answer(params)

    def _create_batch(self, requests):
        batch_id = f'msgbatch_{len(self.sent)}'
        self.sent.append([request['custom_id'] for request in requests])
        self.requests += [request['params'] for request in requests]
        self._batches[batch_id] = list(requests)
        return SimpleNamespace(id=batch_id)

    def _retrieve(self, batch_id):
        if batch_id not in self._batches:
            raise sys.modules['anthropic'].NotFoundError('gone', 404)
        return SimpleNamespace(processing_status='ended' if self.ended else 'in_progress')

    def _results(self, batch_id):
        # In any order.
        for request in reversed(self._batches[batch_id]):
            result = self.answer(request['params'])
            if not hasattr(result, 'type'):
                result = SimpleNamespace(type='succeeded', message=result)
            yield SimpleNamespace(custom_id=request['custom_id'], result=result)


@fixture
def anthropic(monkeypatch):
    module = _fake_anthropic()
    monkeypatch.setitem(sys.modules, 'anthropic', module)
    return module


@fixture
def params_path(tempdir):
    """A mock dataset with curated groups and two templates that are similar."""
    path = _dataset(tempdir)
    similar = np.eye(len(np.load(path.parent / 'similar_templates.npy')))
    spikes = np.load(path.parent / 'spike_templates.npy').ravel()
    a, b = _largest(spikes)
    similar[a, b] = similar[b, a] = 0.9
    np.save(path.parent / 'similar_templates.npy', similar)
    return path


def _largest(spike_templates):
    """The ids of the two largest clusters."""
    ids, counts = np.unique(spike_templates, return_counts=True)
    return sorted(int(c) for c in ids[np.argsort(-counts, kind='stable')[:2]])


@fixture
def few_spikes(monkeypatch):
    """Let the small clusters of the mock dataset be reviewed."""
    monkeypatch.setattr(_review_claude, 'MIN_SPIKES', 5)
    monkeypatch.setattr(_review_claude, 'MIN_SPIKES_PAIR', 5)
    from .. import _review_data

    original = ReviewDataset.merge_candidates
    monkeypatch.setattr(
        _review_data.ReviewDataset,
        'merge_candidates',
        lambda self, unit_ids=None, **kwargs: original(self, unit_ids, min_spikes=5),
    )


def _review(params_path, output, client, **kwargs):
    lines = []
    kwargs.setdefault('config_dir', output.parent / 'config')
    result = claude_review(
        [params_path], output, client=client, echo=lines.append, sleep=_never, **kwargs
    )
    return result, '\n'.join(map(str, lines))


def _never(seconds):
    raise AssertionError('The command waited.')


# ------------------------------------------------------------------------------
# What is shown
# ------------------------------------------------------------------------------


def test_review_dataset_has_the_clusters_of_the_sorter(params_path):
    before = _snapshot(params_path.parent)
    initial = np.load(params_path.parent / 'spike_templates.npy').ravel()
    with ReviewDataset(params_path) as dataset:
        assert dataset.unit_ids == np.unique(initial).tolist()
        metrics = [dataset.unit_metrics(c) for c in dataset.unit_ids]
        for row in metrics:
            assert row['n_spikes'] == np.sum(initial == row['id'])
        # Plain numbers only, and nothing of what the person or the sorter called good.
        assert not re.search('good|noise|mua|label|group|NaN', json.dumps(metrics))
        with raises(ValueError, match='no cluster 64'):
            dataset.check_unit_ids([64])
    assert _snapshot(params_path.parent) == before


def test_merge_candidates(params_path):
    a, b = _largest(np.load(params_path.parent / 'spike_templates.npy'))
    with ReviewDataset(params_path) as dataset:
        candidates = dataset.merge_candidates(min_spikes=5)
        assert [pair['unit_ids'] for pair in candidates] == [[a, b]]
        assert candidates[0]['similarity'] == 0.9
        assert dataset.merge_candidates([a], min_spikes=5) == []
        assert dataset.merge_candidates(min_similarity=0.95, min_spikes=5) == []


@mark.parametrize('verdict, shape, kept', [('different', 0.5, False), ('different', 0.95, True)])
def test_merge_candidates_without_a_refractory_period(params_path, verdict, shape, kept):
    """A pair that fires independently is a candidate only if its waveforms are alike."""
    with ReviewDataset(params_path) as dataset:
        dataset.pair_metrics = lambda a, b: {'ccg_verdict': verdict, 'waveform_shape': shape}
        assert bool(dataset.merge_candidates(min_spikes=5)) is kept


def test_uncertain_units_leave_out_confident_noise(params_path):
    class _Classifier:
        def predict(self, values, waveforms):
            n = len(values)
            labels = np.array(['noise', 'noise', 'good'] + ['mua'] * (n - 3))
            return labels, np.array([0.99, 0.6, 0.99] + [0.5] * (n - 3))

    with ReviewDataset(params_path) as dataset:
        every = dataset.uncertain_units(min_spikes=1)
        with_features = [c for c in every if dataset.source.features(dataset.clusters[c])]
        kept = dataset.uncertain_units(_Classifier(), min_spikes=1)
        assert sorted(set(every) - set(kept)) == with_features[:1]
        assert min(len(dataset.clusters[c]) for c in dataset.uncertain_units(min_spikes=6)) >= 6


def _png_size(data):
    assert data.startswith(b'\x89PNG')
    return int.from_bytes(data[16:20], 'big'), int.from_bytes(data[20:24], 'big')


def test_pictures(params_path, tempdir):
    before = _snapshot(params_path.parent)
    with ReviewDataset(params_path) as dataset:
        a, b = dataset.unit_ids[:2]
        # Drawn twice, a picture is the same.
        assert draw_picture(dataset, [a]) == draw_picture(dataset, [a])
        assert _png_size(draw_picture(dataset, [a])) == UNIT_SIZE
        assert _png_size(draw_picture(dataset, [a, b])) == PAIR_SIZE
        for unit_ids in ([], [a, a], [a, b, dataset.unit_ids[2]]):
            with raises(ValueError):
                draw_picture(dataset, unit_ids)
    review_picture(params_path, [a], tempdir / 'new' / 'a.png', echo=lambda line: None)
    assert (tempdir / 'new' / 'a.png').exists()
    with raises(ValueError, match='inside the dataset'):
        review_picture(params_path, [a], params_path.parent / 'a.png')
    assert _snapshot(params_path.parent) == before


def test_picture_without_raw_data(params_path):
    """The pictures fall back on the templates."""
    with ReviewDataset(params_path) as dataset:
        dataset.source = SimpleNamespace(
            has_raw=False, totals=dataset.source.totals, normalized=dataset.source.normalized
        )
        a, b = dataset.unit_ids[:2]
        assert _png_size(draw_picture(dataset, [a, b])) == PAIR_SIZE


# ------------------------------------------------------------------------------
# Proposals
# ------------------------------------------------------------------------------


def test_add_proposal(tempdir):
    path = tempdir / 'proposals.json'
    label = {'kind': 'label', 'unit_ids': [3], 'value': 'mua', 'confidence': 0.6}
    assert not add_proposal(path, 'a', label)
    assert not add_proposal(path, 'b', label)
    assert not add_proposal(path, 'a', {'kind': 'merge', 'unit_ids': [3, 7], 'confidence': 0.7})
    # The same subject, in any order of the clusters.
    assert add_proposal(path, 'a', {'kind': 'merge', 'unit_ids': [7, 3], 'confidence': 0.2})
    assert add_proposal(path, 'a', {**label, 'value': 'good'})
    proposals = read_proposals(path)
    assert proposals['b'] == [label]
    assert sorted((p['kind'], p['confidence']) for p in proposals['a']) == [
        ('label', 0.6),
        ('merge', 0.2),
    ]
    with raises(ValueError):
        add_proposal(path, 'a', {'kind': 'merge', 'unit_ids': [3], 'confidence': 1})
    path.write_text('[]')
    with raises(ValueError):
        add_proposal(path, 'a', label)
    assert path.read_text() == '[]'


def test_merges_are_shown_in_phy(params_path, tempdir):
    """The merges go to `curation.json`, except those about clusters that were changed."""
    with ReviewDataset(params_path) as dataset:
        dataset_id = dataset.dataset_id
        # In the mock dataset, clusters 0, 9 and 35 were curated.
        a, b, c = [u for u in dataset.unit_ids if u not in (0, 9, 35)][:3]
    path = tempdir / 'proposals.json'
    for unit_ids, confidence in (([a, b], 0.6), ([b, c], 0.9), ([a, c], 0.1), ([a, 9], 0.95)):
        add_proposal(
            path, dataset_id, {'kind': 'merge', 'unit_ids': unit_ids, 'confidence': confidence}
        )
    before = _snapshot(params_path.parent)
    written, n_written, n_changed = write_merge_propositions(params_path, path)
    assert (n_written, n_changed) == (2, 1)
    after = _snapshot(params_path.parent)
    assert set(after) - set(before) == {'curation.json'}
    assert {name: after[name] for name in before} == before

    mapping = json.loads(written.read_text(encoding='utf8'))
    assert [m['unit_ids'] for m in mapping['merges']] == [[b, c], [a, b]]
    live = np.unique(np.load(params_path.parent / 'spike_clusters.npy')).tolist()
    assert mapping['unit_ids'] == live
    # phy reads it.
    assert len(decode_curation_mapping(mapping).propositions) == 2

    # What is there, maybe from another program, is not replaced unasked.
    with raises(ValueError, match='--force'):
        write_merge_propositions(params_path, path)
    assert write_merge_propositions(params_path, path, min_confidence=0.7, force=True)[1] == 1

    other = tempdir / 'other.json'
    add_proposal(other, 'other', {'kind': 'split', 'unit_ids': [1], 'confidence': 1})
    with raises(ValueError, match='no proposals for this dataset'):
        write_merge_propositions(params_path, other, force=True)


# ------------------------------------------------------------------------------
# Answers
# ------------------------------------------------------------------------------


def test_parse_answer():
    assert parse_answer('pair', _message(_ANSWERS['pair'])) == _ANSWERS['pair']
    unit = _ANSWERS['unit']
    bad = [
        _message(unit, stop_reason='max_tokens'),
        _message(unit, stop_reason='refusal'),
        _message('no JSON'),
        _message('[]'),
        _message({'rationale': 'x'}),
        _message({**unit, 'group_probability': 1.2}),
        _message({**unit, 'split_probability': True}),
        _message({**unit, 'split_probability': '0.5'}),
        _message({**unit, 'group': 'great'}),
        _message(json.dumps({**unit, 'split_probability': float('nan')})),
    ]
    for message in bad:
        with raises(ValueError):
            parse_answer('unit', message)
    message = _message(unit)
    message.content = message.content[:1]
    with raises(ValueError):
        parse_answer('unit', message)


def test_proposals_of_a_review():
    review = {'kind': 'unit', 'unit_ids': [3], 'served_by': 'm', 'answer': dict(_ANSWERS['unit'])}
    assert [p['kind'] for p in review_proposals(review)] == ['label']
    review['answer']['split_probability'] = 0.5
    label, split = review_proposals(review)
    assert (label['value'], label['confidence']) == ('good', 0.9)
    assert (split['kind'], split['confidence'], split['source']) == ('split', 0.5, 'claude (m)')
    pair = {'kind': 'pair', 'unit_ids': [3, 4], 'served_by': 'm', 'answer': _ANSWERS['pair']}
    assert review_proposals(pair)[0]['confidence'] == 0.8
    pair['answer'] = {'rationale': '', 'merge_probability': 0.49}
    assert review_proposals(pair) == []


def test_usage_cost():
    usage = {
        'input_tokens': 1_000_000,
        'output_tokens': 100_000,
        'cache_creation_input_tokens': 0,
        'cache_read_input_tokens': 1_000_000,
    }
    assert usage_cost('claude-opus-5-6', usage) == 4 + 2 + 0.2
    assert usage_cost('claude-opus-5-6', usage, batch=True) == (4 + 2 + 0.2) / 2
    assert usage_cost('claude-unknown', usage) is None


# ------------------------------------------------------------------------------
# What is sent, and what is kept
# ------------------------------------------------------------------------------


@mark.parametrize('now', [False, True])
def test_review(params_path, tempdir, anthropic, few_spikes, now):
    before = _snapshot(params_path.parent)
    output = tempdir / 'review'
    client = _Client()
    result, text = _review(params_path, output, client, now=now)
    n = result['n_asked']
    assert n > 1
    assert (result['n_answered'], result['failed'], result['n_under_way']) == (n, [], 0)
    assert len(client.requests) == n
    assert _snapshot(params_path.parent) == before

    with ReviewDataset(params_path) as dataset:
        dataset_id = dataset.dataset_id
    proposals = read_proposals(output)  # The directory, as `curation-benchmark -p` reads it.
    assert list(proposals) == [dataset_id]
    a, b = _largest(np.load(params_path.parent / 'spike_templates.npy'))
    merges = [p for p in proposals[dataset_id] if p['kind'] == 'merge']
    assert [p['unit_ids'] for p in merges] == [[a, b]]
    assert len(proposals[dataset_id]) == n
    assert 'about $' in text

    # Nothing is asked, or paid, twice.
    result, text = _review(params_path, output, client, now=now)
    assert (result['n_asked'], len(client.requests)) == (0, n)
    assert result['counts'] == {'good': n - 1, 'merge': 1}
    # Another effort is another review.
    result, _ = _review(params_path, output, client, now=now, effort='low', limit=2)
    assert (result['n_asked'], len(client.requests)) == (2, n + 2)
    assert sum(result['counts'].values()) == 2


@mark.parametrize('now', [False, True])
def test_requests_hold_nothing_but_the_clusters(params_path, tempdir, anthropic, few_spikes, now):
    """Neither who, where or which dataset, nor the groups that a review is scored against."""
    client = _Client()
    _review(params_path, tempdir / 'review', client, now=now)
    with ReviewDataset(params_path) as dataset:
        dataset_id = dataset.dataset_id
    for params in client.requests:
        (message,) = params['messages']
        image, text = message['content']
        assert base64.b64decode(image['source']['data']).startswith(b'\x89PNG')
        # The metrics, without the instructions.
        for word in (dataset_id, str(tempdir), tempdir.name, 'params', 'KSLabel', 'good'):
            assert word not in text['text']
        assert params['output_config']['effort'] == 'medium'
        assert params['output_config']['format']['schema']['additionalProperties'] is False
        # A batch takes no fallback model.
        assert ('fallbacks' in params) is now
        # Removed from the API.
        assert not {'temperature', 'thinking'} & set(params)


def test_batches_are_read_by_a_later_run(params_path, tempdir, anthropic, few_spikes):
    """A batch under way is not sent again, and its answers are kept when it ends."""
    output = tempdir / 'review'
    client = _Client()
    client.ended = False
    result, text = _review(params_path, output, client, wait=False, limit=2)
    assert (result['n_asked'], result['n_answered'], result['n_under_way']) == (2, 0, 1)
    assert result['proposals'] is None
    assert 'under way' in text

    result, _ = _review(params_path, output, client, wait=False, limit=1)
    assert (result['n_asked'], result['n_under_way']) == (1, 2)
    assert len({key for keys in client.sent for key in keys}) == 3

    client.ended = True
    result, _ = _review(params_path, output, client, wait=False, confirm=lambda text: False)
    assert (result['n_asked'], result['n_answered'], result['n_under_way']) == (0, 3, 0)
    assert len(client.sent) == 2
    assert sum(result['counts'].values()) == 3


def test_a_batch_that_is_gone_is_asked_again(params_path, tempdir, anthropic, few_spikes):
    output = tempdir / 'review'
    client = _Client()
    client.ended = False
    _review(params_path, output, client, wait=False, limit=1)
    new = _Client()
    result, text = _review(params_path, output, new, limit=1)
    assert 'no longer there' in text
    assert (result['n_asked'], result['n_answered']) == (1, 1)
    assert new.sent == client.sent


def test_waiting_for_a_batch(params_path, tempdir, anthropic, few_spikes):
    client = _Client()
    client.ended = False
    naps = []

    def _sleep(seconds):
        naps.append(seconds)
        client.ended = len(naps) == 3

    result = claude_review(
        [params_path],
        tempdir / 'review',
        client=client,
        limit=1,
        sleep=_sleep,
        echo=lambda line: None,
        config_dir=tempdir / 'config',
    )
    assert len(naps) == 3
    assert result['n_answered'] == 1


@mark.parametrize('now', [False, True])
def test_a_failed_review_is_asked_again(params_path, tempdir, anthropic, few_spikes, now):
    """An answer that cannot be used is reported, and is not kept."""
    output = tempdir / 'review'
    client = _Client(lambda params: _message('{', stop_reason='max_tokens'))
    result, text = _review(params_path, output, client, now=now, limit=2)
    assert (result['n_answered'], len(result['failed'])) == (0, 2)
    assert 'NOT REVIEWED' in text
    # It was paid.
    assert '1,000 out' in text
    assert result['proposals'] is None
    result, _ = _review(params_path, output, _Client(), now=now, limit=2)
    assert (result['n_asked'], result['n_answered']) == (2, 2)


def test_failed_requests_of_a_batch(params_path, tempdir, anthropic, few_spikes):
    errored = SimpleNamespace(
        type='errored', error=SimpleNamespace(error=SimpleNamespace(message='too large'))
    )
    results = iter([errored, SimpleNamespace(type='expired'), _message(_ANSWERS['unit'])])
    client = _Client(lambda params: next(results))
    result, text = _review(params_path, tempdir / 'review', client, limit=3, kinds=('unit',))
    assert (result['n_answered'], len(result['failed'])) == (1, 2)
    assert 'too large' in text and 'expired' in text


@mark.parametrize(
    'name, match',
    [
        ('AuthenticationError', 'refused the credentials'),
        ('NotFoundError', 'no model'),
        ('RateLimitError', 'again later'),
        ('BadRequestError', 'refused the request'),
        ('APIConnectionError', 'cannot be reached'),
    ],
)
def test_an_error_of_every_request_stops_the_run(
    params_path, tempdir, anthropic, few_spikes, name, match
):
    """What was answered before it is kept, and the rest is not sent."""
    n_calls = []

    def _answer(params):
        n_calls.append(1)
        if len(n_calls) > 2:
            raise getattr(anthropic, name)('stop')
        return _message(_ANSWERS[_kind(params)])

    output = tempdir / 'review'
    with raises(ReviewError, match=match):
        _review(params_path, output, _Client(_answer), now=True)
    kept = sum(map(len, read_proposals(output).values()))
    assert kept == 2
    client = _Client()
    result, _ = _review(params_path, output, client, now=True)
    assert result['n_answered'] == result['n_asked'] == len(client.requests)
    assert sum(result['counts'].values()) == kept + result['n_asked']


def test_an_error_of_one_request_does_not_stop_the_run(
    params_path, tempdir, anthropic, few_spikes
):
    n_calls = []

    def _answer(params):
        n_calls.append(1)
        if len(n_calls) == 1:
            raise anthropic.APIStatusError('overloaded', 529)
        return _message(_ANSWERS[_kind(params)])

    result, text = _review(params_path, tempdir / 'review', _Client(_answer), now=True, limit=3)
    assert (result['n_answered'], len(result['failed'])) == (2, 1)
    assert 'overloaded' in text


def test_missing_credentials(params_path, tempdir, anthropic):
    """The package raises a TypeError, before anything is read or drawn."""

    def _retrieve(model):
        raise TypeError('Could not resolve authentication method.')

    client = _Client()
    client.models.retrieve = _retrieve
    with raises(ReviewError, match='ant auth login'):
        _review(params_path, tempdir / 'review', client)
    assert not (tempdir / 'review').exists()


def test_missing_package(params_path, tempdir, monkeypatch):
    monkeypatch.setitem(sys.modules, 'anthropic', None)
    with raises(ImportError) as e:
        _review(params_path, tempdir / 'review', None)
    assert str(e.value) == MISSING_ANTHROPIC


def test_dry_run_needs_no_package(params_path, tempdir, monkeypatch, few_spikes):
    monkeypatch.setitem(sys.modules, 'anthropic', None)
    result, text = _review(params_path, tempdir / 'review', None, dry_run=True)
    assert result['n_asked'] > 1
    assert 'very roughly $' in text
    assert not (tempdir / 'review').exists()


def test_nothing_is_sent_without_a_yes(params_path, tempdir, anthropic, few_spikes):
    client = _Client()
    questions = []
    result, text = _review(
        params_path, tempdir / 'review', client, confirm=lambda text: questions.append(text)
    )
    assert (client.requests, result['n_asked'], len(questions)) == ([], 0, 1)
    assert 'Nothing was sent' in text
    assert '$' in questions[0] and 'Anthropic' in questions[0]


def test_output_outside_the_datasets(params_path, anthropic):
    with raises(ValueError, match='inside the dataset'):
        _review(params_path, params_path.parent / 'review', _Client())


def test_a_dataset_that_cannot_be_read_is_left_out(params_path, tempdir, anthropic, few_spikes):
    broken = tempdir / 'broken' / 'params.py'
    broken.parent.mkdir()
    broken.write_text('dat_path = []\n')
    lines = []
    result = claude_review(
        [broken, params_path],
        tempdir / 'review',
        client=_Client(),
        limit=1,
        echo=lines.append,
        config_dir=tempdir / 'config',
    )
    assert result['n_answered'] == 1
    assert any('NOT READ' in line for line in lines)


# ------------------------------------------------------------------------------
# Real package
# ------------------------------------------------------------------------------


@mark.parametrize('now', [False, True])
def test_requests_with_the_real_package(params_path, tempdir, few_spikes, now):
    """The names and the shapes of the calls are those of the `anthropic` package."""
    anthropic = importorskip('anthropic')
    http = importorskip('httpx2')
    sent = {}

    def _body(params):
        return {
            'id': 'msg_1',
            'type': 'message',
            'role': 'assistant',
            'model': params['model'],
            'content': [{'type': 'text', 'text': json.dumps(_ANSWERS[_kind(params)])}],
            'stop_reason': 'end_turn',
            'stop_sequence': None,
            'usage': {'input_tokens': 2000, 'output_tokens': 500},
        }

    def _handle(request):
        path = request.url.path
        if path.startswith('/v1/models/'):
            return http.Response(200, json={'id': 'claude-opus-5-6', 'type': 'model'})
        if path == '/v1/messages':
            sent['beta'] = request.headers['anthropic-beta']
            params = json.loads(request.content)
            assert params['fallbacks'] == 'default'
            return http.Response(200, json=_body(params))
        batch = {'id': 'msgbatch_1', 'type': 'message_batch', 'processing_status': 'ended'}
        batch['results_url'] = 'https://api.anthropic.com/v1/messages/batches/msgbatch_1/results'
        if request.method == 'POST':
            sent['requests'] = json.loads(request.content)['requests']
        if path.endswith('/results'):
            lines = [
                json.dumps(
                    {
                        'custom_id': r['custom_id'],
                        'result': {'type': 'succeeded', 'message': _body(r['params'])},
                    }
                )
                for r in sent['requests']
            ]
            return http.Response(200, content='\n'.join(lines).encode())
        return http.Response(200, json=batch)

    client = anthropic.Anthropic(
        api_key='test', http_client=http.Client(transport=http.MockTransport(_handle))
    )
    result, _ = _review(params_path, tempdir / 'review', client, now=now, limit=3)
    assert (result['n_answered'], result['failed']) == (3, [])
    assert ('beta' in sent) is now


# ------------------------------------------------------------------------------
# Commands
# ------------------------------------------------------------------------------


def _run(*args, **kwargs):
    return CliRunner().invoke(phycli, list(map(str, args)), **kwargs)


def test_commands_of_a_claude_code_session(params_path, tempdir):
    """List, draw, propose, then show the merge in phy."""
    result = _run('review-list', params_path, '--all', '--json')
    assert result.exit_code == 0, result.output
    # The log goes to stderr, so that a program can read the output.
    dataset_id = json.loads(result.stdout)['dataset_id']
    result = _run('review-list', params_path, '--merges', '--all')
    assert result.exit_code == 0 and dataset_id in result.output

    picture = tempdir / 'pair.png'
    assert _run('review-picture', params_path, 1, 2, '-o', picture).exit_code == 0
    assert picture.exists()

    path = tempdir / 'proposals.json'
    add = ('review-add', params_path)
    result = _run(*add, 'merge', 2, 3, '-o', path, '--confidence', 0.8, '--rationale', 'Alike.')
    assert result.exit_code == 0, result.output
    options = ('-o', path, '--confidence', 0.7)
    assert _run(*add, 'label', 2, *options, '--value', 'mua').exit_code == 0
    for args in (
        (*add, 'label', 2, *options),
        (*add, 'merge', 2, 3, *options, '--value', 'mua'),
        (*add, 'split', 64, *options),
        (*add, 'split', 2, '-o', params_path.parent / 'p.json', '--confidence', 1),
        ('review-picture', params_path, 1, 2, 3, '-o', picture),
    ):
        result = _run(*args)
        assert result.exit_code == 1 and 'Error: ' in result.output, args
    merge, label = read_proposals(path)[dataset_id]
    assert merge == {
        'kind': 'merge',
        'unit_ids': [2, 3],
        'confidence': 0.8,
        'rationale': 'Alike.',
    }
    assert label['value'] == 'mua'

    result = _run('review-merges', params_path, path)
    assert result.exit_code == 0 and 'Wrote 1 merges' in result.output
    assert _run('review-merges', params_path, path).exit_code == 1


def test_review_list_table(params_path, tempdir, monkeypatch):
    lines = []
    with ReviewDataset(params_path) as dataset:
        n = len(dataset.uncertain_units())
    review_list(params_path, config_dir=tempdir, echo=lines.append)
    assert 'No unit classifier' in lines[1]
    assert len(lines) == 2 + (n + 1 if n else 0)


def test_review_claude_command(params_path, tempdir, anthropic, few_spikes, monkeypatch):
    client = _Client()
    anthropic.Anthropic = lambda: client
    monkeypatch.setattr(
        _review_claude, 'usable_classifier', lambda dataset, config_dir: (None, 'none')
    )
    command = ('review-claude', params_path, '-o', tempdir / 'review', '--review', 'merges')
    result = _run(*command, input='n\n')
    assert result.exit_code == 0 and 'Nothing was sent' in result.output
    assert client.requests == []
    result = _run(*command, input='y\n')
    assert result.exit_code == 0, result.output
    assert [_kind(params) for params in client.requests] == ['pair']
    assert '1 merge' in result.output
    client.answer = lambda params: _message('{')
    assert _run(*command, '--yes', '--effort', 'high').exit_code == 1
    assert _run('review-claude', tempdir, '-o', tempdir / 'review').exit_code == 1
