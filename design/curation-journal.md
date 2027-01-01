# Curation journal, replay and benchmark

Status: implemented on the unreleased phy 2.2 branch for Template GUI datasets. This is the
foundation for automating the curation, with or without a language model: nothing here applies
a change to a dataset by itself. Section 7 lists what comes next.

User documentation: `docs/clustering.md#curation-journal` and
`docs/cli.md#curation-replay-and-benchmark`.

## 1. Purpose

Before an automation is allowed to change a dataset, it has to be scored against what a person
did. That needs two things:

- a test set made from the sessions already curated (the replay set), and a score (the
  benchmark);
- a record of future sessions that is complete enough to learn from (the journal).

## 2. Decisions

| Topic | Decision |
|---|---|
| Autonomy aimed at | Apply without review what is right often enough; queue the rest |
| Gate | A kind of proposal is usable without review only above the confidence from which its precision, at the lower bound of its 95% interval, reaches the target (0.99 by default), on recordings that the proposer did not learn from |
| Who acted | Every journal event has an `actor`. Only the events of a person are ground truth |
| How a model is reached | A Claude Code session that runs the commands and reads and writes the files below, or the Claude API through `phy review-claude` (decided on 1 January 2027; [claude-review.md](claude-review.md)). phy holds no key |
| Contract with any proposer | A file of proposals in the sorter's cluster ids (section 5) |
| What a log is worth | The saved files are the truth. A log or a journal is used only where it agrees with them |
| Applying noise without review | A setting chosen for a dataset or a run, off by default: whether mua units are used depends on the project (decided on 31 December 2026, after the scores of section 6) |

Current Claude models cannot be fine-tuned on these records. The records serve as a test set,
as worked examples that a model reads, and as training data for local models.

## 3. Journal (`phy/cluster/_journal.py`)

`<dataset>/phy_curation_journal.jsonl`, one JSON object per line, appended. `CurationJournal`
writes the file; `JournalRecorder` listens to a supervisor. No Qt.

Every event has `schema_version` (1), `session_id` (that of `phy_curation_history.jsonl`),
`seq` (from 0 in each session), `t` (UTC, milliseconds), `actor` and `type`:

| Type | Content |
|---|---|
| `session_start` | `session` (software versions), `dataset_id`, `dataset_path`, `classifier_model`, `clusters`: every cluster with its number of spikes and its group, before any action, and `sorter_labels`: the `KSLabel` of the clusters, of which a save keeps only those of the clusters that are left |
| `views` | The names of the views of the GUI |
| `select` | `cluster_ids`, `similar_ids`, `rows` (what the cluster tables show of at most 8 of them), and `action` with `request_seq` when the selection follows from an action and a person did not make it. In Merge mode, `mode` is `merge`, `cluster_ids` is empty and `merge_ids` lists the clusters staged in the Merge View, whose `rows` are recorded: there is an event each time that they change |
| `action_requested` | `name` and `args` of an action asked for in the GUI. A list longer than 20 is recorded as its length |
| `merge` | `deleted`, `added` (id, number of spikes, inherited group), `action`, `request_seq` |
| `split` | `deleted`, `added`, `descendants`, `spikes`, `origins`, `action`, `request_seq` |
| `label` | `field`, `cluster_ids`, `value`; for a group, `previous` and the `suggestions` of the unit classifier |
| `undo`, `redo` | `kind` (`assign` or `meta`), `target_seq`, and the clusters or groups that are back |
| `save` | |
| `note` | `text` and `target_seq`: a reason that the person gave for the last action |

Details:

- **Order.** `JournalRecorder` is created before the supervisor, so that its handlers come
  first on the event bus: a request is written before its effect, and the effect before the
  selection that the supervisor makes after it.
- **Spikes of a split.** `spikes` has the spike ids of every new cluster (differences,
  compressed, base64), except the largest new cluster that comes from one old cluster only:
  its spikes are those of the old cluster that no other new cluster has. Above 1 MB encoded,
  the spikes are left out and the event has `spikes_left_out`.
- **How a split was made.** `origins` lists the views that held a selection of spikes when the
  split was asked for: `waveform_box` with its boxes, `amplitude_threshold`, `seeds`, or
  `lasso` with its polygon. The views are read, not changed; `test_split_origin_of_the_views`
  fails if a view renames what is read.
- **Half a line.** A session that is killed, or whose disk is full, can leave half a line.
  `read_journal` leaves it out, and the next session starts on a line of its own.
- **Bulk acceptance.** There is no event of its own: the `label` events have the action
  `accept_suggestions_above`, and the request has the threshold.
- **Not recorded.** The verdict of the merge preview; the values of the similarity view are in
  the `rows` of the selection before a merge.

`replay_journal(spike_clusters, events)` applies the merges and splits of a session to the
clusters at its start. That it gives the saved clusters is the test that the journal lacks
nothing.

### Rules

1. The journal never changes the curation: with and without it, the same actions save the same
   `spike_clusters.npy`, `cluster_group.tsv` and `cluster_info.tsv`.
2. A failure of the journal disables it for the session, with one warning. It cannot make an
   action or a save fail, and a session never has a journal with a hole in it.
3. Nothing is computed for the journal but what it writes. `rows` are copied from the table
   models. A split costs time proportional to the spikes of the clusters concerned.
4. The handlers are unconnected when the controller closes: the next dataset of the process
   writes to its own journal only.
5. `enable_curation_journal` is `False` on `BaseController` and `True` on `TemplateController`.
   A plugin can turn it off before the supervisor exists.

Each rule has a regression test in `phy/apps/tests/test_curation_journal.py`.

## 4. Replay set (`phy/cluster/_curation_replay.py`, `phy/apps/_curation_replay.py`)

`phy curation-replay` writes, for every dataset, `<dataset id>.json` and `<dataset id>.npz`,
and `summary.json`. Datasets are read as for the training data of the unit classifier, with no
curation session: nothing is created in their directories.

### 4.1 Truth from the saved files

`derive_truth` compares the cluster of every spike before (`spike_templates.npy`) and after
(`spike_clusters.npy`):

- **Merge**: a final cluster that holds at least 90% of each of two or more initial clusters.
- **Split**: an initial cluster whose spikes went to several final clusters. It is `major` when
  two or more parts are each at least 20 spikes and 1% of the cluster; otherwise spikes were
  only trimmed from it. The `.npz` has the spikes of every part but the largest.
- **Label**: the saved group of the final cluster that holds most of an initial cluster.

The summary gives the counts for other thresholds.

### 4.2 Actions from the journal and the log

`parse_journal` and `parse_phy_log` give the same events. A session that the journal has is
read from it; the others from `phy.log`, in both formats that phy has written. From the log:

- undo and redo are resolved with one stack per kind of action;
- a split has the selected clusters, and its method where a line before or after it shows it;
- the time of an action is the time worked since the previous one, where a gap between two
  lines counts for at most 120 s.

The log does not say which clusters a split made, so a cluster id of the log is understood
only when it is an initial cluster or a final cluster made of whole initial clusters.

### 4.3 Which actions count

- `drop_foreign_sessions`: a log can hold the sessions of the datasets that the same process
  opened afterwards. A session that says that its dataset is in another directory is left out,
  unless the curation history or the journal shows that the dataset was there.
- `mark_persisted`: the actions after the last save of a session, or of a session that never
  saved, are not in the dataset. An action is undone only if a save kept its undo.
- `mark_superseded`: phy never reuses the id of a saved cluster, so a new cluster with such an id
  means that the dataset was started over. The ids of actions that were undone or not saved are
  given again once the cache is cleared, and prove nothing. A session of the
  journal made on another `dataset_id` means the same. The sessions before are set aside.
- `reconcile`: the last group that the remaining actions set must be the saved one for 95% of
  the clusters, and the log must have at least as many merges as were saved.
- `confirm_groups`: a saved group is a person's decision only when an action set it. A cluster
  that nobody touched still has the group that the sorter gave it.
- `compared_pairs`: clusters shown together and left apart are decisions not to merge, which
  the saved files do not record.

## 5. Benchmark (`phy/cluster/_curation_benchmark.py`, `phy/apps/_curation_benchmark.py`)

A file of proposals:

```json
{"dataset_id": "...", "proposals": [
  {"kind": "label", "unit_ids": [12], "value": "noise", "confidence": 0.98},
  {"kind": "merge", "unit_ids": [3, 7], "confidence": 0.9, "rationale": "..."},
  {"kind": "split", "unit_ids": [5], "confidence": 0.7, "spike_ids": [10, 52]}
]}
```

`unit_ids` are the sorter's cluster ids. Scoring:

- **Label**: right when it is the group that a person set. Clusters that were cut in two, or
  whose group nobody set, are not scored.
- **Merge**: every pair of the clusters named is a proposal, right when both are in one saved
  merge, also when spikes were taken out of the result afterwards. A pair with a cluster that
  was cut in two and not merged is not scored.
- **Split**: right when the cluster was split into several large parts. With `spike_ids`, the
  overlap with the spikes that the person took is reported.
- Per kind: precision, recall, and precision with coverage above each confidence, with the
  lower bound of the 95% Wilson interval. The operating point is the lowest confidence whose
  lower bound reaches the target.
- **Work saved**: the label actions of the log whose clusters all have a correct proposal
  above the operating point, in actions and in time.
- **Groups of recordings** (`--group-by`): the `classifier` baseline is trained without the
  datasets of the same group, and the report names the group in which the precision is lowest.

Baselines: `ks-label`, `classifier`, `similarity`, `amplitude-dip`.

## 6. Measured on the curated datasets

Measured on 31 December 2026 on 151 Kilosort4 datasets of 8 animals, curated in phy before
the journal existed, so from the saved files and `phy.log`. `--group-by` held out whole animals.

**Replay set.** 9,969 clusters from the sorter became 10,432.

| | |
|---|---|
| Saved merges | 34, of 73 clusters |
| Clusters split into large parts | 298 |
| Clusters trimmed of a few spikes | 911 |
| Final groups | 9,573 noise, 634 good, 88 mua, 137 none |
| Groups that a person set | 10,029 |
| Pairs compared and left apart | 682 |
| Datasets whose log agrees with the saved files | 151 of 151, with the group agreeing for 10,003 of 10,004 clusters |
| Datasets started over at least once | 16 |

Of 168 merges in the logs, 47 were made before a dataset was started over and 5 were undone.
Most of the others put back together parts of one cluster that had just been split: a merge of
whole clusters is rare.

**Work.** 26.1 hours with a log line at least every two minutes, in 268 sessions:

| Kind of action | Actions | Hours | Share |
|---|---|---|---|
| Group set to noise | 9,432 | 9.3 | 36% |
| Split | 716 | 5.9 | 23% |
| Group set to good | 1,222 | 3.2 | 12% |
| Merge | 168 | 2.4 | 9% |
| Group set to mua | 193 | 0.2 | 1% |
| No action after it | | 4.9 | 19% |

Of the splits, 389 used boxes in the Waveform View, 195 a trim rule and 113 a lasso; the log
does not say for 19. Suggestions of the unit classifier were never accepted in bulk.

**Baselines.**

| Baseline | Kind | Proposed | Correct | Precision | Recall |
|---|---|---|---|---|---|
| `ks-label` | good | 937 | 190 | 20.3% | 49.2% |
| `ks-label` | mua | 7,622 | 57 | 0.7% | 73.1% |
| `classifier` | noise | 8,959 | 8,831 | 98.6% | 99.4% |
| `classifier` | good | 386 | 336 | 87.0% | 87.0% |
| `classifier` | mua | 0 | | | 0% |
| `similarity` | merge | 8,843 | 39 | 0.4% | 86.7% |
| `amplitude-dip` | split | 8,678 | 298 | 3.4% | 100% |

What they show:

- **Noise.** The precision of the classifier does not rise with its confidence: it stays near
  98.9% up to 0.995, and no confidence reaches the 0.99 target. The wrong noise proposals are
  50 good and 78 mua units. The classifier never proposes mua, and calls every mua unit noise.

  | Confidence at least | Noise proposals | Share of the noise decisions | Good units lost | Mua units lost |
  |---|---|---|---|---|
  | 0 | 8,959 | 99.4% | 50 | 78 |
  | 0.9 | 8,519 | 94.8% | 21 | 77 |
  | 0.95 | 8,100 | 90.2% | 14 | 73 |
  | 0.99 | 5,900 | 65.7% | 4 | 58 |
  | 0.999 | 1,025 | 11.3% | 0 | 19 |

  Whether noise can be applied without review therefore depends on whether mua units are
  used. If they are not, 0.99 loses 4 good units in 5,900 proposals; if they are, the
  classifier has to learn mua first.
- **Good.** From confidence 0.9, all 232 good proposals are right (at least 98.4%), which is
  60% of the good decisions.
- **Merges.** Template similarity finds 39 of the 45 merged pairs among 8,843 candidates. It
  is a list of candidates, not a decision.
- **Splits.** The dip test of the amplitudes is right for a quarter of its confident
  proposals, and those are 3% of the clusters that were split: most splits take outlier
  waveforms out of a cluster, which the amplitudes do not show.
- The sorter's own labels are no guide to the group.

## 7. Limits and what comes next

Limits:

- The log has only the selections that a person made, so the compared pairs of the sessions
  before the journal are fewer than those seen.
- The `classifier` baseline reads features of the saved clusters. A cluster of the sorter that
  was trimmed takes the suggestion of what is left of it.
- The time worked is the time between log lines. It does not see a person who looks at the
  screen for more than two minutes without touching anything.

Next, in this order, each one gated by the benchmark on recordings held out by animal:

1. Apply the noise suggestions of the unit classifier above the measured confidence, as a
   setting chosen for a dataset or a run and off by default, since it discards mua units
   (section 6). The groups applied are written to the journal with an `actor` that is not
   `user`, and are not ground truth until a person checks them. The journal says whether a
   group was ever set by a person, which removes the limit noted in `unit-classifier.md`
   section 8.
2. Done ([claude-review.md](claude-review.md)): a tool surface for Claude Code sessions: list the clusters of a dataset, draw one picture of
   a cluster or of a pair without a window (matplotlib; the OpenGL views draw nothing without
   one), and write files of proposals. Merges as `curation.json`, which the Merge Propositions
   dock already reviews.
3. Proposers of merges and splits, with a model reviewing only the proposals that the
   benchmark shows to be uncertain. `phy review-claude` makes such proposals; they are not
   scored yet.
4. A written rulebook taken from the journals and their notes, and an audit of past decisions
   against it.
