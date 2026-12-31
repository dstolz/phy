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

Additional options include `--offset` for a byte header and `--fortran` for Fortran-ordered raw
data. The Trace GUI is experimental.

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
dataset is recognized by its spike times and templates, not by its path. Without a `params.py`
path, the command trains again on the existing training data.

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
