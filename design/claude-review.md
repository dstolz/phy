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

Modules in `phy/apps`: `_review_data.py` (basic metrics and candidates),
`_review_evidence.py` (more metrics), `_review_picture.py`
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

### Metrics

`_review_evidence.py` adds, with the functions behind the views and tools of the GUI: missed spikes,
sliding refractory period, nearest-neighbor rates and outlier waveforms for a cluster; d′ and
coincident spikes for a pair. They are computed when a request is made, at about 0.2 s per
cluster. `EVIDENCE` in `_review_claude.py` tells the model what each one means
(`test_every_metric_of_the_evidence_is_explained`). Change `EVIDENCE_VERSION` when a value changes
its meaning. `--basic-metrics` sends the earlier request, word for word.

Measured on 1 January 2027 on the 1,063 clusters and 480 pairs to review of the 151 recordings,
against what the person did. The value is the area under the ROC curve (AUC) of a small model
trained on the metrics alone, tested on recordings held out, over 5 splits:

| Question | Basic | With the new ones |
|---|---|---|
| Is the cluster good? (564 of 1,015) | 0.883 | 0.893 |
| Was it split? (85 of 1,063) | 0.731 | 0.786 |
| Was the pair merged? (45 of 480) | 0.836 | 0.836; 0.852 with the coincident spikes only |

What follows from it:

- **Coincident spikes.** None of the 23 pairs with more of them than chance was merged, and most
  have a `ccg_ratio` of 0, which leaves lag 0 out: by the basic metrics alone they look like one
  neuron. The instructions say so.
- **d′** does not tell the merged pairs (AUC 0.46 alone). Clusters of one neuron that differ in size
  are far apart. The instructions say not to count it alone against a merge.
- **Outliers** beyond 10 SD tell the clusters that were trimmed of a few spikes better than beyond
  the 20 SD of the tool of the GUI (AUC 0.69 and 0.61). They do not tell those that were split in
  large parts (0.53).
- **Missed spikes** are left out when the fit is uncertain: it then gives values up to 100%.

These are the limits of the metrics with a simple model. Whether they help Claude, which also
sees the picture, is for the benchmark to say. The thresholds and the two warnings were chosen on
these same recordings.

Left out on purpose: the suggestion of the unit classifier and the label of the sorter, which the
model would repeat, and which learned from the groups that it is scored against; the dip test of the
amplitudes, right for 3.4% of its splits; and other similarities, which would look like more
evidence than they are.

## 4. Requests to the API

One request for a cluster asks for its group and for the probability that it should be split;
one for a pair asks for the probability of a merge. The answer is constrained by a JSON schema in
which the rationale comes first, and is checked again here. A merge or a split is proposed from
a probability of 0.5; the benchmark finds the confidence that is worth applying.

- Batches are the default, at half the price. With `--now`, requests go one by one and name a
  fallback for those that the safety classifiers of the model decline; batches accept none. The
  `source` of a proposal is the model that answered.
- `<output>/reviews/<key>.json` keeps every answer with its tokens. The key is a digest of the
  dataset, the clusters, the model, the effort, and the version of the instructions, schema,
  metrics and pictures (`review_version`). It is also the id of the request in its batch. Change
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
2. Compare the efforts, the models, and the reviews with and without `--basic-metrics`, on the same
   recordings.
3. Show the proposed groups and splits in phy. Only merges are shown now, in the Merge
   Propositions dock.
4. Give the model worked examples from the journals and their notes.
