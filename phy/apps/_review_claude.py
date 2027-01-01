"""Review the uncertain clusters and the candidate merges of a sorting with the Claude API.

`claude_review` backs `phy review-claude`. For every cluster or pair to review, it sends one
picture (`_review_picture`) and the metrics of the clusters (`_review_data`), and nothing else:
no path, name, date or group. Claude answers with a JSON object, from which the command writes a
file of proposals that `phy curation-benchmark` scores and `phy review-merges` shows in phy.
Nothing is applied to a dataset.

Every answer is kept in `<output>/reviews`, by what was asked: the dataset, the clusters, the
model, its effort, and the version of the instructions and of the pictures. Running the command
again asks only what has no answer, so an interrupted run loses nothing and no review is paid
twice.

Requests go to the Message Batches API by default, at half the price, with the answers within
minutes to a day. With `now`, they are sent one by one.

The `anthropic` package is an optional dependency (the `claude` extra). phy holds no key: the
package finds the credentials of the user by itself.

"""

import base64
import hashlib
import json
import logging
import math
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ._curation_benchmark import write_proposals
from ._proposition_io import read_json_mapping, write_json_atomic
from ._review_data import (
    MAX_NOISE_CONFIDENCE,
    MIN_SPIKES,
    MIN_SPIKES_PAIR,
    ReviewDataset,
    usable_classifier,
)
from ._review_evidence import EVIDENCE_VERSION, member_evidence, pair_evidence, unit_evidence
from ._review_picture import PAIR_SIZE, PICTURE_VERSION, UNIT_SIZE, draw_picture, picture_tokens

logger = logging.getLogger(__name__)

MISSING_ANTHROPIC = (
    'Reviewing with the Claude API needs the `anthropic` package, which is optional. In the '
    "environment of phy, run `uv sync --dev --extra claude` or `pip install 'anthropic>=2,<3'`."
)
CREDENTIALS_HELP = (
    'The Claude API needs credentials: sign in with `ant auth login`, or set the environment '
    'variable ANTHROPIC_API_KEY. See docs/cli.md#review-a-sorting-with-claude.'
)

DEFAULT_MODEL = 'claude-opus-5-6'
DEFAULT_EFFORT = 'medium'
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')
KINDS = ('unit', 'pair')

MAX_TOKENS = 16_000
# Requests sent at the same time with `now`, and requests in one batch: a batch holds 256 MB.
N_WORKERS = 4
BATCH_SIZE = 250
POLL_SECONDS = 60
# A merge or a split is proposed from this probability on.
MIN_PROBABILITY = 0.5

# Models for which the API runs a request that the safety classifiers decline on another model.
_WITH_FALLBACKS = ('claude-opus-5', 'claude-sonnet-5-5', 'claude-sonnet-5-6', 'claude-fable-5')
_FALLBACK_BETA = 'server-side-fallback-2026-07-01'

# US dollars per million tokens: input, output, cache read. Only to tell the user what to expect.
PRICES_DATE = 'December 2026'
PRICES = {
    'claude-fable-5-2': (8.0, 40.0, 0.20),
    'claude-opus-5-6': (4.0, 20.0, 0.20),
    'claude-opus-5-5': (4.0, 20.0, 0.20),
    'claude-sonnet-5-6': (2.0, 10.0, 0.10),
    'claude-sonnet-5-5': (2.0, 10.0, 0.10),
}
_CACHE_WRITE = 1.25
_BATCH_DISCOUNT = 0.5
# A guess, as thinking counts: the command reports what was used.
_OUTPUT_TOKENS_GUESS = 1500
_METRICS_TOKENS_GUESS = 400
_CHARACTERS_PER_TOKEN = 3.5


_GO_ON = 'Run the command again later to go on from there.'


class ReviewError(ValueError):
    """The review cannot go on. The message is for the user."""


# ------------------------------------------------------------------------------
# What is asked
# ------------------------------------------------------------------------------

_CONTEXT = """\
You review the output of a spike sorter (Kilosort) on an extracellular recording, as an \
experienced electrophysiologist does when curating it by hand. You get one picture and the \
metrics of the clusters as the sorter left them.

How to read the picture:
- Waveforms, channels in probe order: the filtered waveforms of some spikes (thin) and their \
mean (thick) on the channels where the clusters are largest, in the order of their places on \
the probe, not to scale. The small numbers are channel ids.
- One channel in detail: the same on the largest channel, with more spikes. Outlying waveforms \
show here.
- Correlograms: counts of pairs of spikes by lag, in bins of 1 ms. Dotted lines at 2 ms. A \
neuron almost never fires twice within 2 ms.
- Amplitude over the recording, with its distribution at the right.
- First principal component of the spikes on the two largest channels.
A panel that says that something is missing is no evidence either way.

Metrics: contamination_pct is Kilosort's estimate of refractory period violations relative to \
chance, near 0 for a clean neuron and 100 or more without a refractory period; it says little \
for a cluster with few spikes. presence_ratio is the part of the recording in which the cluster \
fires. Positions are in micrometers.
"""

_PROBABILITY = """\
Give probabilities that mean what they say: among the cases to which you give 0.8, an \
experienced curator should agree in about 80%. Use the whole range, and stay near the middle \
when the evidence is thin, as with few spikes. In the rationale, name the evidence that decided, \
in one to three sentences."""

SYSTEM = {
    'unit': f"""{_CONTEXT}
Answer two questions about the cluster.

1. Its group:
- good: the spikes of one well isolated neuron. A consistent waveform with a clear trough, \
largest on one or a few neighboring channels and fading with distance, few refractory period \
violations, and an amplitude distribution that is not cut off.
- mua: real spikes, of several neurons that cannot be told apart, or too contaminated or too \
small for a single unit.
- noise: not spikes. Artifacts of about the same size on many distant channels, oscillations or \
slow deflections, shapes that no neuron makes, or events without a consistent waveform.
group_probability is the probability that the group you chose is right.

2. Whether it should be split: whether it holds separate sets of spikes that a curator would \
pull apart, such as two waveforms, two clouds of points, two bands of amplitude, or a clear set \
of outlying waveforms mixed in an otherwise clean unit. A handful of stray spikes, slow drift, \
and one broad cloud are no reasons to split, and splitting noise is useless.

{_PROBABILITY}""",
    'pair': f"""{_CONTEXT}
The sorter often splits one neuron in two clusters. Say whether the two clusters should be \
merged.

For a merge: the waveforms have the same shape on the same channels, even when one is larger \
(a neuron's amplitude changes with drift and within bursts); the cross-correlogram dips around \
0 as the autocorrelograms do; the clouds of points touch or continue each other; one cluster \
fires when the other stops, or their amplitudes join up over time.
Against a merge: the shapes or the largest channels differ; the cross-correlogram is flat or \
peaks at 0 although each cluster is refractory; the clouds are apart while both are active.
ccg_ratio compares the cross-correlogram near 0 with its shoulders: near 0 for one neuron, near \
1 for two independent ones. ccg_verdict is a statistical test of it, "undecided" when there are \
too few spikes. merged_contamination_pct is the contamination that the merged cluster would \
have: compare it with that of each cluster. waveform_shape is a cosine similarity, whatever the \
size.

{_PROBABILITY}""",
}


def _schema(**properties):
    return {
        'type': 'object',
        'properties': properties,
        'required': list(properties),
        'additionalProperties': False,
    }


# What the metrics of `_review_evidence` mean. The basic instructions stay as they are, so that
# reviews with and without these metrics can be compared.
_MISSED = """\
- missed_spikes_pct: the estimated percentage of the neuron's spikes that were too small to be \
detected, from the shape of the amplitude distribution. null when it cannot be estimated, which says \
nothing about the unit."""
_REFRACTORY = """\
- contamination_below_pct: the spike times show, with 90% confidence, that the contamination is \
below this. null: not even 35% can be guaranteed. refractory_test says the same for a limit of \
10%, and "few spikes" means that there are too few to tell. So a contamination_pct of 0 with \
null here is a lack of spikes, not a clean unit, and no fault of the unit either."""
EVIDENCE = {
    'unit': f"""More metrics. None of them decides alone: weigh them with the picture.
{_REFRACTORY}
{_MISSED} A large value means a unit cut off by the detection, and so incomplete.
- nn_hit_rate: in the space of the features, the part of the nearest neighbors of the cluster's \
spikes that are in the cluster too; near 1 for an isolated one. nn_miss_rate: the part of the \
nearest neighbors of other spikes that are in this cluster; near 0 for an isolated one. The \
other spikes are those of the n_clusters_nearby clusters on the same channels, which the \
picture does not show. A neighbor can be a part of the same neuron that the sorter split off, \
so that a low hit rate is not always contamination. null without neighbors or features.
- outlier_waveforms_pct: the percentage of spikes whose waveform is far from the mean waveform \
at some point, or has almost no amplitude. They can be artifacts or other neurons, which speaks \
for a split when they are many, or spikes that overlap with a spike of another neuron.""",
    'pair': f"""More metrics. None of them decides alone: weigh them with the picture.
{_REFRACTORY}
{_MISSED} When the detection cuts off one cluster where the amplitudes of the other begin, \
they may be one neuron.
- coincident_spikes_pct: the percentage of the spikes of the smaller cluster that are within \
0.25 ms of a spike of the other one, and coincident_by_chance_pct what chance gives. When \
coincident_above_chance is true, the sorter probably detected the same spikes twice, or one \
cluster holds the sum of two neurons. Then ccg_ratio and merged_contamination_pct mislead: they \
leave lag 0 out, and can be near 0 as for one neuron although nothing supports it. A curator \
discards such a duplicate rather than merging it, as a merge would count the spikes twice.
- d_prime: the distance between the two clouds in the space of the features, in standard \
deviations. Near 0, they are one cloud. A large value does not speak against a merge by itself: \
two clusters of one neuron that differ in size are far apart too. It does when the shapes \
differ. null without common channels.""",
}


def instructions(kind, evidence=True):
    """Return the instructions of a review, with what the metrics of `_review_evidence` mean
    if they are sent."""
    return f'{SYSTEM[kind]}\n\n{EVIDENCE[kind]}' if evidence else SYSTEM[kind]


# The reason comes first, so that the numbers follow from it.
SCHEMAS = {
    'unit': _schema(
        rationale={'type': 'string'},
        group={'type': 'string', 'enum': ['good', 'mua', 'noise']},
        group_probability={'type': 'number', 'description': 'Between 0 and 1.'},
        split_probability={'type': 'number', 'description': 'Between 0 and 1.'},
    ),
    'pair': _schema(
        rationale={'type': 'string'},
        merge_probability={'type': 'number', 'description': 'Between 0 and 1.'},
    ),
}


def review_version(evidence=True):
    """Return what identifies the instructions, the metrics and the pictures: reviews made with
    others are not mixed."""
    parts = [PICTURE_VERSION, SYSTEM, SCHEMAS]
    if evidence:
        parts += [EVIDENCE_VERSION, EVIDENCE]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class ReviewItem:
    """One cluster, or one pair of clusters, to review."""

    params_path: Path
    dataset_id: str
    kind: str
    unit_ids: tuple

    def key(self, model, effort, version):
        """What identifies the review, and the id of its request in a batch."""
        asked = [self.dataset_id, self.kind, sorted(self.unit_ids), model, effort, version]
        return hashlib.sha256(json.dumps(asked).encode()).hexdigest()[:32]


def item_metrics(dataset, kind, unit_ids, evidence=True):
    """Return the metrics that are sent for a cluster or a pair."""
    if kind == 'unit':
        (unit_id,) = unit_ids
        metrics = dataset.unit_metrics(unit_id)
        return {**metrics, **unit_evidence(dataset, unit_id)} if evidence else metrics
    clusters = [dataset.unit_metrics(c) for c in unit_ids]
    pair = {k: v for k, v in dataset.pair_metrics(*unit_ids).items() if k != 'unit_ids'}
    if evidence:
        clusters = [{**row, **member_evidence(dataset, row['id'])} for row in clusters]
        pair.update(pair_evidence(dataset, *unit_ids))
    return {'clusters': clusters, 'pair': pair}


def request_params(kind, picture, metrics, model, effort, evidence=True):
    """Return the parameters of the Messages API that ask for a review."""
    return {
        'model': model,
        'max_tokens': MAX_TOKENS,
        'system': [
            {
                'type': 'text',
                'text': instructions(kind, evidence),
                'cache_control': {'type': 'ephemeral'},
            }
        ],
        'output_config': {
            'effort': effort,
            'format': {'type': 'json_schema', 'schema': SCHEMAS[kind]},
        },
        'messages': [
            {
                'role': 'user',
                'content': [
                    {
                        'type': 'image',
                        'source': {
                            'type': 'base64',
                            'media_type': 'image/png',
                            'data': base64.standard_b64encode(picture).decode('ascii'),
                        },
                    },
                    {'type': 'text', 'text': f'Metrics:\n{json.dumps(metrics, indent=1)}'},
                ],
            }
        ],
    }


def dataset_items(dataset, kinds=KINDS, classifier=None, all_units=False, max_noise=None):
    """Return the `ReviewItem`s of a dataset: the clusters whose group is not obvious, and the
    pairs of such clusters that could be one neuron."""
    max_noise = MAX_NOISE_CONFIDENCE if max_noise is None else max_noise
    classifier = None if all_units else classifier

    def _units(min_spikes):
        return dataset.uncertain_units(
            classifier, min_spikes=min_spikes, max_noise_confidence=max_noise
        )

    def _item(kind, unit_ids):
        return ReviewItem(
            params_path=Path(dataset.params_path),
            dataset_id=dataset.dataset_id,
            kind=kind,
            unit_ids=tuple(unit_ids),
        )

    items = []
    if 'pair' in kinds:
        candidates = dataset.merge_candidates(_units(MIN_SPIKES_PAIR))
        items.extend(_item('pair', pair['unit_ids']) for pair in candidates)
    if 'unit' in kinds:
        items.extend(_item('unit', [c]) for c in _units(MIN_SPIKES))
    return items


# ------------------------------------------------------------------------------
# Answers
# ------------------------------------------------------------------------------


def _probability(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{value!r} is no probability')
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{value!r} is not between 0 and 1')
    return float(value)


def parse_answer(kind, message):
    """Return the checked answer of a message of the API, or raise ValueError with why there is
    none."""
    if message.stop_reason != 'end_turn':
        raise ValueError(f'no usable answer ({message.stop_reason})')
    texts = [block.text for block in message.content if block.type == 'text']
    if not texts:
        raise ValueError('an empty answer')
    try:
        answer = json.loads(texts[-1])
    except ValueError:
        raise ValueError('an answer that is not JSON') from None
    if not isinstance(answer, dict) or set(answer) != set(SCHEMAS[kind]['required']):
        raise ValueError('an answer without the fields asked for')
    if not isinstance(answer['rationale'], str):
        raise ValueError('an answer without a rationale')
    if kind == 'unit' and answer['group'] not in ('good', 'mua', 'noise'):
        raise ValueError(f'an unknown group {answer["group"]!r}')
    for name in answer:
        if name.endswith('_probability'):
            answer[name] = _probability(answer[name])
    return answer


def review_proposals(review):
    """Return the proposals that follow from a stored review."""
    answer, unit_ids = review['answer'], list(review['unit_ids'])
    common = {
        'unit_ids': unit_ids,
        'source': f'claude ({review["served_by"]})',
        'rationale': answer['rationale'],
    }
    if review['kind'] == 'pair':
        p = answer['merge_probability']
        return [{'kind': 'merge', 'confidence': p, **common}] if p >= MIN_PROBABILITY else []
    proposals = [
        {
            'kind': 'label',
            'value': answer['group'],
            'confidence': answer['group_probability'],
            **common,
        }
    ]
    if answer['split_probability'] >= MIN_PROBABILITY:
        proposals.append({'kind': 'split', 'confidence': answer['split_probability'], **common})
    return proposals


# ------------------------------------------------------------------------------
# What is kept
# ------------------------------------------------------------------------------


class ReviewStore:
    """The answers and the batches under way of an output directory."""

    def __init__(self, output, model, effort, evidence=True):
        self.output = Path(output)
        self.directory = self.output / 'reviews'
        self.model, self.effort, self.evidence = model, effort, evidence
        self.version = review_version(evidence)
        self.batches_path = self.directory / 'batches.json'

    def key(self, item):
        """What identifies the review of an item with the settings in use."""
        return item.key(self.model, self.effort, self.version)

    def has(self, key):
        return (self.directory / f'{key}.json').exists()

    def save(self, key, entry, message):
        """Keep the answer of a message. Raises ValueError if it has no usable answer."""
        answer = parse_answer(entry['kind'], message)
        usage = message.usage
        write_json_atomic(
            self.directory / f'{key}.json',
            {
                'dataset_id': entry['dataset_id'],
                'kind': entry['kind'],
                'unit_ids': list(entry['unit_ids']),
                'model': entry['model'],
                'served_by': message.model,
                'effort': entry['effort'],
                'review_version': entry['review_version'],
                'answer': answer,
                'message_id': message.id,
                'usage': {name: getattr(usage, name, None) or 0 for name in _USAGE},
                'reviewed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            },
        )

    def reviews(self):
        """Return the reviews made with the model, the effort and the instructions in use."""
        out = []
        for path in sorted(self.directory.glob('*.json')):
            if path == self.batches_path:
                continue
            review = read_json_mapping(path)
            if (review['model'], review['effort'], review['review_version']) == (
                self.model,
                self.effort,
                self.version,
            ):
                out.append(review)
        return out

    def batches(self):
        """Return the batches whose answers were not read yet, `{batch id: {key: entry}}`."""
        return (read_json_mapping(self.batches_path, missing_ok=True) or {}).get('batches', {})

    def set_batch(self, batch_id, entries):
        """Remember a batch, or forget it when `entries` is None."""
        batches = self.batches()
        if entries is None:
            batches.pop(batch_id, None)
        else:
            batches[batch_id] = entries
        write_json_atomic(self.batches_path, {'batches': batches})

    def write_proposals(self):
        """Write `proposals.json` from the reviews, and return its path and the counts."""
        proposals, counts = {}, {}
        for review in self.reviews():
            for proposal in review_proposals(review):
                proposals.setdefault(review['dataset_id'], []).append(proposal)
                name = proposal.get('value', proposal['kind'])
                counts[name] = counts.get(name, 0) + 1
        path = self.output / 'proposals.json'
        settings = f'{self.model}, {self.effort}{"" if self.evidence else ", basic metrics"}'
        write_proposals(path, proposals, f'phy review-claude ({settings})')
        return path, counts


# ------------------------------------------------------------------------------
# Cost
# ------------------------------------------------------------------------------

_USAGE = (
    'input_tokens',
    'output_tokens',
    'cache_creation_input_tokens',
    'cache_read_input_tokens',
)


def usage_cost(model, usage, batch=False):
    """Return the price of some tokens in US dollars, or None for a model without a price."""
    if model not in PRICES:
        return None
    price_in, price_out, price_read = PRICES[model]
    cost = (
        usage['input_tokens'] * price_in
        + usage['cache_creation_input_tokens'] * price_in * _CACHE_WRITE
        + usage['cache_read_input_tokens'] * price_read
        + usage['output_tokens'] * price_out
    ) / 1e6
    return cost * (_BATCH_DISCOUNT if batch else 1.0)


def estimate(items, model, batch=False, evidence=True):
    """Return a rough estimate of the tokens and of the cost of some reviews."""
    sizes = {'unit': UNIT_SIZE, 'pair': PAIR_SIZE}
    usage = dict.fromkeys(_USAGE, 0)
    usage['input_tokens'] = sum(
        picture_tokens(sizes[item.kind])
        + round(len(instructions(item.kind, evidence)) / _CHARACTERS_PER_TOKEN)
        + _METRICS_TOKENS_GUESS
        for item in items
    )
    usage['output_tokens'] = len(items) * _OUTPUT_TOKENS_GUESS
    return usage, usage_cost(model, usage, batch=batch)


def _format_cost(cost):
    return 'an unknown cost' if cost is None else f'${cost:.2f}'


# ------------------------------------------------------------------------------
# Calls
# ------------------------------------------------------------------------------


def _import_anthropic():
    try:
        import anthropic
    except ImportError as e:
        raise ImportError(MISSING_ANTHROPIC) from e
    return anthropic


def _explain(anthropic, e, model):
    """Return what to tell the user about an error that every other request would meet too, or
    None for an error of one request."""
    if isinstance(e, (TypeError, anthropic.CredentialsError)):
        # What the package raises when it finds no credentials.
        return CREDENTIALS_HELP
    if isinstance(e, anthropic.AuthenticationError):
        return f'The Claude API refused the credentials. {CREDENTIALS_HELP}'
    if isinstance(e, anthropic.PermissionDeniedError):
        return f'The credentials do not allow this: {e.message}'
    if isinstance(e, anthropic.NotFoundError):
        return f'The Claude API has no model `{model}` for this account.'
    if isinstance(e, anthropic.RateLimitError):
        return f'The Claude API limits the requests of this account: {e.message} {_GO_ON}'
    if isinstance(e, anthropic.BadRequestError):
        return f'The Claude API refused the request: {e.message}'
    if isinstance(e, anthropic.APIStatusError) and e.status_code == 402:
        return f'The Claude API reports a billing problem: {e.message}'
    if isinstance(e, anthropic.APIConnectionError):
        return f'The Claude API cannot be reached: {e} {_GO_ON}'
    return None


class _Calls:
    """The calls to the API, with their errors as `ReviewError`."""

    def __init__(self, model, client=None):
        self.anthropic = _import_anthropic()
        self.model = model
        try:
            self.client = self.anthropic.Anthropic() if client is None else client
        except (TypeError, self.anthropic.AnthropicError) as e:
            raise ReviewError(
                _explain(self.anthropic, e, model) or f'The Claude API client failed: {e}'
            ) from e

    def _call(self, function, *args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (TypeError, self.anthropic.AnthropicError) as e:
            reason = _explain(self.anthropic, e, self.model)
            raise ReviewError(reason or f'The Claude API failed: {e}') from e

    def check(self):
        """Check the credentials and the model, at no cost, before anything is drawn."""
        self._call(self.client.models.retrieve, self.model)

    def review(self, params):
        """Ask for one review. An error of this request alone is returned, not raised."""
        kwargs = dict(params)
        if self.model.startswith(_WITH_FALLBACKS):
            kwargs.update(betas=[_FALLBACK_BETA], fallbacks='default')
        try:
            return self.client.beta.messages.create(**kwargs)
        except (TypeError, self.anthropic.AnthropicError) as e:
            reason = _explain(self.anthropic, e, self.model)
            if reason is not None:
                raise ReviewError(reason) from e
            return e

    def create_batch(self, requests):
        return self._call(self.client.messages.batches.create, requests=requests).id

    def batch_status(self, batch_id):
        """Return the status of a batch, or None if the API no longer has it."""
        try:
            return self.client.messages.batches.retrieve(batch_id).processing_status
        except self.anthropic.NotFoundError:
            return None
        except (TypeError, self.anthropic.AnthropicError) as e:
            reason = _explain(self.anthropic, e, self.model)
            raise ReviewError(reason or f'The Claude API failed: {e}') from e

    def batch_results(self, batch_id):
        return self._call(lambda: list(self.client.messages.batches.results(batch_id)))


# ------------------------------------------------------------------------------
# Command
# ------------------------------------------------------------------------------


class _Run:
    """One run of the command: what was answered and what was not."""

    def __init__(self, store, calls, echo, allow_python_execution=False):
        self.store, self.calls, self.echo = store, calls, echo
        self.allow_python_execution = allow_python_execution
        self.usage = {True: dict.fromkeys(_USAGE, 0), False: dict.fromkeys(_USAGE, 0)}
        self.n_answered = 0
        self.failed = []

    def entry(self, item):
        """What is remembered of a request, to understand its answer in a later run."""
        return {
            'dataset_id': item.dataset_id,
            'kind': item.kind,
            'unit_ids': list(item.unit_ids),
            'model': self.store.model,
            'effort': self.store.effort,
            'review_version': self.store.version,
        }

    def _fail(self, entry, reason):
        clusters = ', '.join(map(str, entry['unit_ids']))
        self.failed.append(f'{entry["dataset_id"]}, cluster {clusters}: {reason}')

    def answer(self, key, entry, message, batch):
        # An answer that cannot be used was paid too.
        for name in _USAGE:
            self.usage[batch][name] += getattr(message.usage, name, None) or 0
        try:
            self.store.save(key, entry, message)
        except ValueError as e:
            self._fail(entry, str(e))
        else:
            self.n_answered += 1

    def draw(self, items):
        """Yield every item with the parameters of its request, opening each dataset once."""
        by_dataset = {}
        for item in items:
            by_dataset.setdefault(item.params_path, []).append(item)
        for params_path, group in by_dataset.items():
            with ReviewDataset(
                params_path, allow_python_execution=self.allow_python_execution
            ) as dataset:
                for item in group:
                    store = self.store
                    params = request_params(
                        item.kind,
                        draw_picture(dataset, item.unit_ids),
                        item_metrics(dataset, item.kind, item.unit_ids, store.evidence),
                        store.model,
                        store.effort,
                        store.evidence,
                    )
                    yield item, params

    # One by one
    # -------------------------------------------------------------------------

    def send_now(self, items):
        """Send the requests a few at a time. Every answer is kept as soon as it comes."""
        pending = {}

        def _collect(done):
            for future in done:
                item = pending.pop(future)
                result = future.result()  # It raises a `ReviewError` that stops the run.
                if isinstance(result, Exception):
                    self._fail(self.entry(item), f'{type(result).__name__}: {result}')
                else:
                    key = self.store.key(item)
                    self.answer(key, self.entry(item), result, batch=False)
                n = self.n_answered + len(self.failed)
                if n % 10 == 0 or n == len(items):
                    self.echo(f'{n} of {len(items)} reviewed.')

        with ThreadPoolExecutor(N_WORKERS) as pool:
            try:
                for item, params in self.draw(items):
                    pending[pool.submit(self.calls.review, params)] = item
                    # Pictures are drawn only as fast as they are sent.
                    while len(pending) >= 2 * N_WORKERS:
                        _collect(wait_futures(pending, return_when=FIRST_COMPLETED).done)
                while pending:
                    _collect(wait_futures(pending, return_when=FIRST_COMPLETED).done)
            except BaseException:
                # The requests that are not sent yet are dropped; the others are paid, and kept.
                for future in [f for f in pending if f.cancel()]:
                    pending.pop(future)
                for future in wait_futures(pending).done:
                    if future.exception() is None:
                        _collect([future])
                raise

    # In batches
    # -------------------------------------------------------------------------

    def send_batches(self, items):
        """Send the requests in batches, each remembered before the next one is made."""
        requests, entries = [], {}

        def _send():
            batch_id = self.calls.create_batch(requests)
            self.store.set_batch(batch_id, dict(entries))
            self.echo(f'Sent batch {batch_id} with {len(requests)} reviews.')
            requests.clear()
            entries.clear()

        for item, params in self.draw(items):
            key = self.store.key(item)
            requests.append({'custom_id': key, 'params': params})
            entries[key] = self.entry(item)
            if len(requests) >= BATCH_SIZE:
                _send()
        if requests:
            _send()

    def collect_batches(self):
        """Keep the answers of the batches that ended. Returns the number of the others."""
        n_under_way = 0
        for batch_id, entries in self.store.batches().items():
            status = self.calls.batch_status(batch_id)
            if status is None:
                self.echo(f'Batch {batch_id} is no longer there: its reviews are asked again.')
                self.store.set_batch(batch_id, None)
                continue
            if status != 'ended':
                n_under_way += 1
                continue
            for result in self.calls.batch_results(batch_id):
                entry = entries.get(result.custom_id)
                if entry is None:
                    continue
                if result.result.type == 'succeeded':
                    self.answer(result.custom_id, entry, result.result.message, batch=True)
                elif result.result.type == 'errored':
                    self._fail(entry, result.result.error.error.message)
                else:
                    self._fail(entry, result.result.type)
            self.store.set_batch(batch_id, None)
        return n_under_way

    def wait_for_batches(self, sleep=time.sleep):
        while n := self.collect_batches():
            self.echo(f'{n} {"batch" if n == 1 else "batches"} under way.')
            sleep(POLL_SECONDS)


def _find_items(params_paths, echo, allow_python_execution, config_dir, **kwargs):
    """Return the items of all the datasets, each dataset once."""
    items, seen = [], {}
    told = False
    for params_path in params_paths:
        try:
            with ReviewDataset(
                params_path, allow_python_execution=allow_python_execution
            ) as dataset:
                if dataset.dataset_id in seen:
                    echo(f'{params_path}: the same dataset as {seen[dataset.dataset_id]}.')
                    continue
                seen[dataset.dataset_id] = params_path
                classifier, reason = usable_classifier(dataset, config_dir)
                if classifier is None and not kwargs.get('all_units') and not told:
                    echo(f'No unit classifier, so noise is reviewed too: {reason}.')
                    told = True
                found = dataset_items(dataset, classifier=classifier, **kwargs)
                n_clusters = len(dataset.clusters)
        except Exception as e:
            logger.debug('Could not read %s.', params_path, exc_info=True)
            echo(f'{params_path}: NOT READ ({type(e).__name__}: {e}).')
            continue
        n_pairs = sum(item.kind == 'pair' for item in found)
        echo(
            f'{params_path}: {n_clusters} clusters, {len(found) - n_pairs} to review, '
            f'{n_pairs} candidate merges.'
        )
        items.extend(found)
    return items


def claude_review(
    params_paths,
    output,
    recursive=False,
    kinds=KINDS,
    model=DEFAULT_MODEL,
    effort=DEFAULT_EFFORT,
    now=False,
    wait=True,
    limit=None,
    all_units=False,
    max_noise_confidence=None,
    evidence=True,
    dry_run=False,
    confirm=None,
    allow_python_execution=False,
    client=None,
    config_dir=None,
    echo=print,
    sleep=time.sleep,
):
    """Review datasets with the Claude API, and write `<output>/proposals.json`.

    Parameters
    ----------
    params_paths : list
        `params.py` files and, if `recursive`, directories.
    output : path
        A directory outside the datasets, for the answers and the proposals.
    kinds : tuple
        `unit` (the group of a cluster, and whether to split it), `pair` (merges), or both.
    now : bool
        Send the requests one by one instead of in batches.
    wait : bool
        Wait for the batches. Otherwise, a later run reads their answers.
    limit : int
        The most reviews to ask for in this run.
    all_units : bool
        Also review the clusters that the unit classifier calls noise.
    evidence : bool
        Send the metrics of `_review_evidence` too. Without them, Claude gets the basic metrics
        only, to compare.
    dry_run : bool
        Only say what would be sent and what it may cost. Nothing is written or sent.
    confirm : function
        Called with the question to ask the user before anything is sent. Nothing is sent
        unless it returns True; None sends without asking.
    client : Anthropic
        The client of the API, for the tests.

    Returns
    -------
    result : dict
        `n_asked`, `n_answered`, `failed`, `n_under_way` (batches), `counts` of the proposals,
        and the `proposals` path, None when nothing was written.

    """
    from ._classifier import find_params_paths
    from ._curation_replay import _inside

    if effort not in EFFORTS:
        raise ReviewError(f'The effort must be one of {", ".join(EFFORTS)}.')
    params_paths = find_params_paths(params_paths, recursive=recursive, echo=echo)
    output = Path(output).resolve()
    for params_path in params_paths:
        if _inside(output, Path(params_path).resolve().parent):
            raise ReviewError(
                f'{output} is inside the dataset {Path(params_path).parent}: choose an output '
                'directory outside the datasets.'
            )
    store = ReviewStore(output, model, effort, evidence)
    result = {
        'n_asked': 0,
        'n_answered': 0,
        'failed': [],
        'n_under_way': 0,
        'counts': {},
        'proposals': None,
    }
    run = None
    if not dry_run:
        calls = _Calls(model, client=client)
        calls.check()
        run = _Run(store, calls, echo, allow_python_execution)
        # What an earlier run asked and did not read.
        run.collect_batches()
        if run.failed:
            echo(f'{len(run.failed)} reviews of an earlier run have no answer: {run.failed[0]}')
            # They are asked again now, with the others.
            run.failed.clear()

    items = _find_items(
        params_paths,
        echo,
        allow_python_execution,
        config_dir,
        kinds=kinds,
        all_units=all_units,
        max_noise=max_noise_confidence,
    )
    under_way = {key for entries in store.batches().values() for key in entries}
    n_found = len(items)
    items = [
        item
        for item in items
        if not store.has(store.key(item)) and store.key(item) not in under_way
    ]
    if n_found > len(items):
        echo(f'{n_found - len(items)} of {n_found} reviews were asked before.')
    if limit is not None:
        items = items[:limit]
    result['n_asked'] = len(items)
    if items:
        _, cost = estimate(items, model, batch=not now, evidence=evidence)
        question = (
            f'{len(items)} reviews with {model}, for very roughly {_format_cost(cost)}'
            f'{f" at the prices of {PRICES_DATE}" if cost is not None else ""}. Each sends a '
            'picture and the metrics of one or two clusters to Anthropic.'
        )
        if dry_run:
            echo(question)
        elif confirm is not None and not confirm(question):
            echo('Nothing was sent.')
            items = []
            result['n_asked'] = 0
    elif dry_run:
        echo('Nothing to review.')
    if dry_run:
        return result

    try:
        if items and now:
            run.send_now(items)
        elif items:
            run.send_batches(items)
        if wait:
            run.wait_for_batches(sleep)
    finally:
        # Also when the run stops early: what was answered is worth its price.
        result['n_answered'] = run.n_answered
        result['failed'] = run.failed
        result['n_under_way'] = len(store.batches())
        if store.reviews():
            result['proposals'], result['counts'] = store.write_proposals()
        _report(echo, run, result)
    return result


def _report(echo, run, result):
    for line in run.failed[:20]:
        echo(f'NOT REVIEWED: {line}')
    if len(run.failed) > 20:
        echo(f'... and {len(run.failed) - 20} more.')
    if run.failed:
        echo('Run the command again to ask for these reviews again.')
    costs = [
        usage_cost(run.store.model, usage, batch=batch)
        for batch, usage in run.usage.items()
        if any(usage.values())
    ]
    if costs:
        n_in = sum(
            usage[name] for usage in run.usage.values() for name in _USAGE if 'input' in name
        )
        n_out = sum(usage['output_tokens'] for usage in run.usage.values())
        cost = None if None in costs else sum(costs)
        echo(
            f'{run.n_answered} reviews answered: {n_in:,} tokens in, {n_out:,} out, about '
            f'{_format_cost(cost)}.'
        )
    if result['n_under_way']:
        echo('Some batches are under way. Run the command again later to read their answers.')
    if result['proposals'] is not None:
        counts = ', '.join(f'{n} {name}' for name, n in sorted(result['counts'].items()))
        echo(f'Wrote {result["proposals"]} ({counts or "no proposals"}).')
