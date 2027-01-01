# Command-line reference

Run `phy --help` for the commands provided by the installed version, and
`phy <command> --help` for command-specific arguments.

## Version

```bash
phy --version
```

Development checkouts append Git information to the package development version.

## Template datasets

```bash
phy template-describe path/to/params.py
phy template-gui path/to/params.py
```

GUI commands accept:

```text
--clear-state     reset global and dataset-local GUI state
--clear-cache     remove and rebuild the dataset .phy cache
```

## Lab database

```bash
phy db-browse
phy db-roots [NAME PATH]
phy db-send [--retry-failed]
```

These need the optional `labdb` extra and are described in the [lab database guide](database.md).

## Raw trace viewer

```bash
phy trace-gui recording.bin \
    --sample-rate 30000 \
    --dtype int16 \
    --n-channels 384
```

Use `--offset` to skip a header, in bytes. The samples of all channels at one time must be next to
each other in the file (C order): `--fortran`, for Fortran-ordered raw data, is not supported and
stops with an error. The Trace GUI is experimental.

## Legacy Kwik datasets

```bash
phy kwik-describe recording.kwik
phy kwik-gui recording.kwik
```

Both commands accept `--channel-group` and `--clustering`. The optional `klusta` and
`klustakwik2` packages are required for this legacy workflow.

## Pre-extract waveform subsets

```bash
phy extract-waveforms params.py 500 --nc 16
```

Run this command from the environment in which phy and phylib are installed,
before opening the GUI. Its purpose is to pre-generate the individual spike
waveforms that the Waveform View needs, avoiding repeated extraction from the
raw binary during curation. It reads the binary named by `dat_path` and writes:

- `_phy_spikes_subset.waveforms.npy`
- `_phy_spikes_subset.channels.npy`
- `_phy_spikes_subset.spikes.npy`

The positional value (`500` above) is the maximum number of spikes sampled per
original template. `--nc` requests the number of best channels per waveform;
phylib may keep more when the model's minimum closest-channel count is larger.
Existing subset files with these names are overwritten. Keep all three files
together.

This is the supported way to precompute a reusable waveform **subset**. It is
useful when random access to the raw data is expensive, when the raw data will
not accompany a shared dataset, or when compressed raw data would otherwise
make on-demand extraction slow.

The saved subset is a pool for the GUI, not the exact set drawn at once. For
each selected cluster, the Waveform View chooses up to
`controller.n_spikes_waveforms` spikes from that pool (100 by default).
`controller.n_spikes_waveforms_total` is `None` by default, preserving the
per-cluster count as selections grow; set it to an integer to impose a shared
display budget. Merges and splits continue to use whichever constituent spike
IDs are present in the pool.

It does **not** pre-extract every spike in the recording. The current phylib
implementation samples from 20 representative raw-data chunks and applies the
per-template limit. There is no supported CLI option that materializes all
spike waveforms. Doing that can create a very large array; for example, one
million spikes × 82 samples × 16 channels at the extractor's default
`float64` output requires about 10.5 GB before filesystem overhead. Choose a
larger positional limit only when the resulting storage and extraction time
are acceptable.

After extraction, launch the GUI normally:

```bash
phy template-gui params.py
```

Phy detects the three files automatically. See
[Raw data and waveform subsets](dataset.md#raw-data-and-waveform-subsets) for
the dataset contract.

When `dat_path` points to compressed MTSComp ephys data and no saved subset
exists, `template-gui` automatically performs the equivalent extraction with
500 spikes per template and 16 requested channels during startup.

## Unit classifier

These commands need the [`classifier` extra](installation.md#unit-classifier-support). See
[First-pass group suggestions](clustering.md#first-pass-group-suggestions) for what the
classifier does in the GUI.

```bash
phy classifier-train /path/to/curated1/params.py /path/to/curated2/params.py
phy classifier-train --recursive /path/to/curated
phy classifier-train
phy classifier-train --backend hgb --feature-groups shape,footprint,raw,scalar
```

`classifier-train` reads the `good`, `mua` and `noise` groups of each dataset and the features
of their clusters, adds them to the training data in `~/.phy/unit_classifier/`, and trains the
model on all the training data. A dataset that is already there is replaced, not duplicated: a
dataset is recognized by its spike times and templates, not by its path. The suggestions that
curation sessions recorded are kept for the clusters whose spikes and group did not change. If
one run names two copies of a dataset, such as one made before curation, the command says so and
uses the one with more signs of curation. Without a `params.py` path, the command trains again
on the existing training data.

The command writes nothing in the dataset directories: no cache, no log, no curation record. It
skips a dataset that has no `spike_clusters.npy`, since such a dataset was never opened in phy.
It prints one line per dataset, with the number of clusters per group and what shows whether a
person curated it. Remove a dataset from the training data by deleting its file, named in
`phy classifier-status`, from `~/.phy/unit_classifier/datasets/`, then train again.

With `--recursive` (`-r`), a path can be a directory: every `params.py` below it is taken,
except in directories whose name starts with a dot. The command says how many it found, and
ends with the number of datasets added, skipped and not read. Three points to keep in mind:

* every dataset below the directory is taken, curated or not. Give only directories whose
  datasets are all curated, and read the warnings about datasets that show no sign of
  curation;
* a `params.py` is opened only if its directory holds `spike_clusters.npy`. This matters
  because phy runs `params.py` as Python code: search only directories whose contents you
  trust;
* a dataset that cannot be read is reported with the error and left out, and the others are
  used. This holds without `--recursive` too. The datasets that were not read are listed again
  at the end.

A directory given without `--recursive`, or one with no `params.py` below it, is an error, and
nothing is changed.

`--backend` chooses the model: `hgb` (gradient-boosted trees, the default), `logreg` (logistic
regression) or `mlp` (a small neural network). `--feature-groups` chooses the features, among
`shape`, `footprint`, `raw`, `scalar` and `isolation`; the default is all but `isolation`. Both
are remembered, and used when a save in the GUI trains the model again. The other settings, such as
the balance of the groups, are chosen in the
[retraining dialog](clustering.md#tuning-and-retraining) of the GUI, and used by this command too.

```bash
phy classifier-benchmark
phy classifier-benchmark --output benchmark.json
```

`classifier-benchmark` measures, on the training data, how well each model and group of
features labels datasets that it was not trained on. The current settings are measured too when
they are not those of one of these models. It changes neither the training data nor
the model. `--output` also writes the full report as JSON, including the reliability table of the
confidence. It fits one model per configuration and fold and prints a line before each; on
large training data this takes from minutes to more than an hour.

```bash
phy classifier-report
phy classifier-report --output report.html --benchmark-output benchmark.json
phy classifier-report --no-benchmark
```

`classifier-report` writes one self-contained HTML file, by default
`unit_classifier_report.html` in the current directory, that shows the training data and the
performance of the classifier as figures, each with a table of its values:

* the training data: clusters per group and dataset, the waveform of each group, the
  distribution of every feature per group, missing values, and a two-dimensional view of the
  features;
* the performance on held-out datasets, from the same measurement as `classifier-benchmark`:
  the models and baselines compared, precision and recall per group, the confusion matrix, the
  calibration of the confidence, the accuracy against the confidence threshold, the accuracy
  per dataset, and the clusters on which the classifier disagrees most confidently with the
  saved group, with the path of their dataset;
* for datasets saved from curation sessions, how many saved groups equal the suggestion shown.

It reads the training data and writes only the report: nothing in the dataset directories or
in `~/.phy/unit_classifier/`. `--no-benchmark` leaves the performance part out and takes
seconds. `--benchmark-output` also writes the measurement as JSON, so that one run gives both.
The report names dataset paths and cluster ids; check that before sharing the file.

```bash
phy classifier-status
```

`classifier-status` lists the datasets in the training data, with the number of clusters used
per group, the number of corrected suggestions and the number of groups accepted in bulk and not
used, then the settings, the model and whether the model is up to date.

## Curation replay and benchmark

These two commands measure how much of a manual curation an automation would have done, and how
often it would have been right. The first one builds the test set from datasets that you have
curated; the second one scores proposals on it. See the
[curation journal](clustering.md#curation-journal) for what phy records of a session.

```bash
phy curation-replay --recursive /path/to/curated --output replay
phy curation-replay /path/to/curated1/params.py /path/to/curated2/params.py -o replay
```

`curation-replay` describes what was done to each dataset:

* from the saved files, by comparing the clusters of the sorter (`spike_templates.npy`) with the
  saved ones: the merges, the clusters that were split with the spikes taken from them, and the
  group of every cluster;
* from the curation journal and, for the sessions made before phy kept one, from `phy.log`: the
  actions in order, the pairs of clusters that were compared and left apart, the time worked on
  each kind of action, and which saved groups a person set. A cluster that nobody touched still
  has the group that the sorter gave it, which is no decision.

It writes `<dataset id>.json` and `<dataset id>.npz` for every dataset and `summary.json`, in
the `--output` directory, which must be outside the datasets, and nothing in the dataset
directories. It prints one line per dataset, then the totals and a table of the actions and of
the hours worked by kind of action. The time of an action is the time since the previous one,
in which a gap between two log lines counts for at most two minutes. A replay set is the
datasets of the last run: `curation-benchmark` leaves out the other files of the directory, such
as the record of a recording that was sorted again since.

The log is used only where it agrees with the saved state. The command sets aside the sessions
that no save kept, those of other datasets that phy wrote to the log of this one, and those made
before a dataset was sorted again, and says for which datasets the rest of the log disagrees with the saved files. `--recursive` works as for
`classifier-train`: every `params.py` below a directory is taken, and read only if its
directory holds `spike_clusters.npy`.

```bash
phy curation-benchmark replay --baseline ks-label --baseline classifier \
    --baseline similarity --baseline amplitude-dip --group-by "mouse(\d+)_"
phy curation-benchmark replay --proposals proposals.json --output report.json
```

`curation-benchmark` scores proposals against the replay set. A proposal says that a cluster of
the sorter should get a group, that clusters should be merged, or that a cluster should be
split, with a confidence between 0 and 1:

```json
{"dataset_id": "3f9c2a1b7d4e5f60", "proposals": [
  {"kind": "label", "unit_ids": [12], "value": "noise", "confidence": 0.98},
  {"kind": "merge", "unit_ids": [3, 7], "confidence": 0.9, "rationale": "same waveform"},
  {"kind": "split", "unit_ids": [5], "confidence": 0.7, "spike_ids": [10, 52, 97]}
]}
```

`unit_ids` are the cluster ids of the sorter, and `dataset_id` is the one in the replay set. A
file can hold several datasets as `{"datasets": [...]}`, and `--proposals` can name a directory
of files. `source` and `rationale` are kept and not scored.

For each kind of proposal, the report gives the number proposed, the number that agree with the
person, the precision, the recall, and the lowest confidence from which the proposals are right
often enough to be applied without review (`--target-precision`, 0.99 by default). That
confidence is chosen on the lower bound of the 95% interval of the precision, so that a few
correct proposals do not pass for a reliable rule. The report also gives the work on groups
that those proposals would have done, in actions and hours. Groups are scored only for the
clusters whose group a person set, and merges and splits against the saved clusters.

The baselines are what phy can already propose, for a new method to beat:

| Baseline | Proposes |
|---|---|
| `ks-label` | The sorter's label of every cluster, as its group. A save keeps the labels of the current clusters only: those of the clusters merged or split come from the curation journal, and the report says how many are not known |
| `classifier` | The group that the [unit classifier](#unit-classifier) suggests, by a model trained without the dataset |
| `similarity` | A merge of every pair of clusters whose templates the sorter finds similar |
| `amplitude-dip` | A split of every cluster whose spike amplitudes are not unimodal |

`similarity` and `amplitude-dip` read the files of the datasets, and propose nothing for a
dataset that was sorted again or moved since the replay.

`--group-by` is a regular expression that finds, in the path of a dataset, the recordings that
belong together, such as the name of the animal. Consecutive sessions of one animal hold the
same neurons, so the `classifier` baseline is trained without any dataset of the same group,
also those of the training data that are not in the replay set, and the report
gives the precision of the group of recordings in which it is lowest.
`--write-baselines DIR` writes the proposals of the baselines, which also serve as examples of
the file format. `--output` writes the whole report as JSON.

## Review a sorting with Claude

These commands have Claude, the model of Anthropic, look at the clusters of a sorting and propose
groups, merges and splits. Nothing is applied: the result is a file of proposals, which
[`curation-benchmark`](#curation-replay-and-benchmark) scores and whose merges you accept or
reject in phy. How good the proposals are on your recordings is not known until you score them:
do so on a few curated recordings before you rely on them.

They show the clusters as the sorter left them, before any curation, and never the groups that
you gave. They write nothing in the dataset directories, except `review-merges`.

### With the Claude API

```bash
phy review-claude path/to/params.py -o review --dry-run
phy review-claude --recursive /path/to/sorted -o review --limit 50
```

`review-claude` picks what is worth a look, sends one request for each, and writes
`proposals.json` in the output directory, which must be outside the datasets:

* for each cluster with at least 50 spikes, its group and whether to split it. The clusters that
  the [unit classifier](#unit-classifier) calls noise with confidence are left out
  (`--max-noise-confidence`, 0.95 by default); `--all` keeps them;
* for each pair of clusters that could be one neuron, by the similarity of their templates, their
  waveforms and their cross-correlogram, whether to merge them.

`--review units` or `--review merges` asks for one of the two.

**Cost and data.** The API is billed by use, apart from a claude.ai subscription. The command
says about what the run will cost and asks before it sends anything; `--dry-run` only says it,
and `--limit` bounds a run. Each request sends to Anthropic a picture of one or two clusters
(waveforms, correlograms, amplitudes, features) with their metrics, and no name, path or date.
The default model, `claude-opus-5-6`, needs the 30-day data retention of Anthropic: an
organization with zero data retention has to choose another with `--model`. `--effort` sets how
much Claude thinks, and so most of the cost.

**Batches.** Requests go in batches, at half the price; the answers come within minutes to a day.
You can stop the command, or use `--no-wait`, and run it again later: it reads the answers that
are there, and asks only what it never asked. The answers are kept in the `reviews` directory of
the output, and none is paid twice. `--now` sends the requests one by one instead, at the full
price. If the safety filters of the model decline such a request, another Claude model answers
it, and `source` in the proposals names it.

**Setup.** This needs the [`claude` extra](installation.md#claude-api-support) and credentials of
the Claude API. phy stores none:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

### With a Claude Code session

A Claude Code session, or a person, can do the same step by step, without the API or its
credentials:

```bash
phy review-list path/to/params.py            # the clusters to review, with their metrics
phy review-list path/to/params.py --merges   # the pairs that could be one neuron
phy review-picture path/to/params.py 3 7 -o pair.png
phy review-add path/to/params.py merge 3 7 -o proposals.json \
    --confidence 0.9 --rationale "Same waveform, and a refractory period between them"
phy review-add path/to/params.py label 12 --value noise -o proposals.json --confidence 0.98
```

`review-list --json` writes JSON, and `--all` also lists what is clearly noise. `review-picture`
draws one cluster or compares two, without opening a window. `review-add` adds one proposal
(`label`, `merge` or `split`) to a file, in place of one of the same kind about the same
clusters. To start, ask for example: *Review the sorting in path/to/params.py with the
`phy review-*` commands. Look at the picture of every candidate merge, and write your proposals in
proposals.json.*

### What the review looks at

Besides the picture, the spike count, the firing rate, the contamination, the position and the
shape of each cluster, and the similarity and the refractory period of each pair, the review uses:

| Metric | For | What it tells |
|---|---|---|
| Missed spikes | clusters, pairs | The part of the spikes too small to be detected, as in the Missed Spikes View. It is left out when the fit is uncertain |
| Contamination that can be ruled out | clusters, pairs | The sliding refractory period, which tells a clean unit from one with too few spikes to know |
| Nearest neighbors | clusters | How much the cluster mixes with the spikes of the other clusters on its channels, which its picture does not show |
| Outlier waveforms | clusters | The part of the spikes far from the mean waveform (beyond 10 SD), or almost without amplitude |
| Coincident spikes | pairs | Spikes detected twice, one in each cluster. Such a pair can look like one neuron by its cross-correlogram, and should not be merged |
| d′ | pairs | The distance between the two clouds of features. Two clusters of one neuron can be far apart when they differ in size, so Claude is told not to count this alone against a merge |

`review-list` shows them too. `--basic-metrics`, for `review-list` and `review-claude`, leaves
these out. The group that the unit classifier suggests and the label of the sorter are never
shown, so that Claude judges by itself.

### Use the proposals

```bash
phy curation-replay --recursive /path/to/curated -o replay
phy curation-benchmark replay --proposals review
phy review-merges path/to/params.py review/proposals.json --min-confidence 0.7
```

The first two score the proposals against what you did. To see whether the metrics below help on
your recordings, review the same ones with `--basic-metrics` in another output directory, and score
both. Each of the two reviews is paid. `review-merges` writes the proposed
merges, the surest first, in the `curation.json` of the dataset, where the Merge Propositions view
shows them for you to accept or reject. It leaves out the merges of clusters that you changed
since the sorter, and does not replace an existing `curation.json` without `--force`. Groups and
splits are not shown in phy yet.

## Match units between sessions

```bash
phy match-units day1/params.py day2/params.py -o matches
```

`match-units` proposes which units of two or more sorted sessions of the same probe are the
same neurons, from their saved curation and templates. It writes `unit_matches.tsv`, a
self-contained `unit_matches.html` report and, with more than two sessions,
`tracked_units.tsv`; it writes nothing in the datasets. Options: `-o/--out-dir`, `--threshold`,
`--max-distance-um`, `--max-shift-um`, `--groups good|all`, `--no-control`. See
[matching units between sessions](unit_matching.md) for the method, the outputs and the limits.

## Convert to ALF

```bash
phy alf-convert sorter_output converted_output
```

Multiple input directories are interpreted as probes from the same recording and are merged
before conversion. Treat conversion as a separate data-processing operation and write to a new
output directory.
