# Review of a sorting with Claude

Status: implemented on the unreleased phy 2.2 branch for Template GUI datasets. It makes
proposals and applies none. No proposal of Claude has been scored on real recordings yet: that
is the first thing to do with it (section 6).

User documentation: `docs/cli.md#review-a-sorting-with-claude`. The files of proposals, the
replay set and the score are those of [the curation journal](curation-journal.md).

## 1. Two ways on one core

| | Claude Code session | Claude API |
|---|---|---|
| Commands | `review-list`, `review-picture`, `review-add` | `review-claude` |
| Who decides what to look at | The session | The command: every uncertain cluster and candidate merge, one request each |
| Credentials | Those of Claude Code | The `anthropic` package finds them. phy stores none |
| Output | The same file of proposals | The same file of proposals |

Modules in `phy/apps`: `_review_data.py` (metrics and candidates), `_review_picture.py`
(pictures), `_review_proposals.py` (files of proposals, `curation.json`), `_review.py` (the
commands without a model), `_review_claude.py` (the API). Only the last one imports
`anthropic`, when it runs.

## 2. Rules

- **The sorter's clusters only.** Everything is about `spike_templates.npy`, whose cluster ids
  are those of the proposals. The groups that a person gave, the clusters that they made and the
  sorter's own labels are never shown to a reviewer: it could not be scored against them.
- **Datasets are read only.** The one exception is `review-merges`, which writes `curation.json`
  at the user's request and replaces an existing one only with `--force`. It leaves out a merge
  when a cluster of it no longer has the spikes that the sorter gave it.
- **What leaves the computer.** A request holds the instructions, one picture, and the metrics of
  one or two clusters. No name, path, date, dataset id or group
  (`test_requests_hold_nothing_but_the_clusters`).
- **Nothing is billed unasked.** The command says what it would send and about what it would
  cost, and asks. `--dry-run` needs neither the package nor the network.
- **Nothing is paid twice.** See section 4.

## 3. What is reviewed

- *Clusters* with at least 50 spikes, without those that the unit classifier of the user calls
  noise at 0.95 or more.
- *Pairs* of such clusters, of at least 20 spikes, whose templates have a similarity of at least
  0.5, unless their cross-correlogram clearly has no refractory period and their waveforms
  differ in shape (cosine below 0.9).

On 151 curated recordings, this gives 480 pairs, which hold 41 of the 45 pairs that the person
merged. Without the classifier it gives 3,317 pairs, and the same 41. A first rule, which
dropped every pair without a refractory period, found only 25: people do merge contaminated
clusters. The classifier had learned from these same recordings, so on new ones its filter will
be less good than that.

## 4. Requests to the API

One request for a cluster asks for its group and for the probability that it should be split;
one for a pair asks for the probability of a merge. The answer is constrained by a JSON schema in
which the rationale comes first, and is checked again here. A merge or a split is proposed from
a probability of 0.5; the benchmark finds the confidence that is worth applying.

- Batches are the default, at half the price. With `--now`, requests go one by one and name a
  fallback for those that the safety classifiers of the model decline; batches accept none. The
  `source` of a proposal is the model that answered.
- `<output>/reviews/<key>.json` keeps every answer with its tokens. The key is a digest of the
  dataset, the clusters, the model, the effort, and the version of the instructions, schema and
  pictures (`REVIEW_VERSION`). It is also the id of the request in its batch. Change
  `PICTURE_VERSION` when a picture changes.
- `<output>/reviews/batches.json` holds the batches whose answers were not read. It is written
  before the next batch is sent, so that a run that is stopped loses none, and a later run asks
  nothing that is under way.
- An error that every request would meet (credentials, model, limits, connection) stops the run
  with what to do. An error or an unusable answer of one request is reported, not kept, and
  asked again by the next run.
- `<output>/proposals.json` is made from all the answers of the current model, effort and
  version. `curation-benchmark --proposals <output>` reads that file only.

## 5. Tests

`phy/apps/tests/test_review_claude.py`. Most use a client that answers without the network.
`test_requests_with_the_real_package` sends the requests through the `anthropic` package to a
fake server; it needs the `claude` extra, which the CI installs.

## 6. What comes next

1. Score the proposals on the replay set (`curation-benchmark`), on a few recordings first, and
   write the result here. Until then, the proposals are for a person to check.
2. Compare the efforts and the models on the same recordings.
3. Show the proposed groups and splits in phy. Only merges are shown now, in the Merge
   Propositions dock.
4. Give the model worked examples from the journals and their notes.
