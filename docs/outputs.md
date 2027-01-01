# Saving and output files

phy keeps clustering changes in memory until you save. Press Control-S or choose **File > Save**
regularly, and save before using the curated results in another program.

## Files written by the Template GUI

Saving writes:

* `spike_clusters.npy`: the current cluster ID for every spike;
* `cluster_group.tsv`: the `good`, `mua`, `noise`, or unsorted group assignments;
* `cluster_<label>.tsv`: one file for each additional cluster label;
* `cluster_info.tsv`: a convenient snapshot of the columns currently known to the Cluster View.

With the [unit classifier](clustering.md#first-pass-group-suggestions), its suggestions and your
decisions stay in separate places:

* `cluster_group.tsv` holds the groups, which change only when you accept a suggestion or move a
  cluster;
* `cluster_bulk_accepted.tsv` holds, for the groups accepted in bulk, the group that was
  accepted. A cluster whose `bulk_accepted` equals its `group` has not been verified by a
  person. The file exists only once suggestions were accepted in bulk;
* `cluster_info.tsv` holds the suggestions and their confidence, in the `pred` and `pred_conf`
  columns, as they were shown in the session. Suggestions that were not computed yet when
  saving are empty. phy does not read this file back.

Saving also adds the saved groups of the dataset to the classifier's training data in
`~/.phy/unit_classifier/`, outside the dataset directory.

If one of these files cannot be written, for example because a spreadsheet has it open on
Windows, a message says so and the session stays marked as unsaved. `spike_clusters.npy` and the
label files then keep their previous contents, all of them, so that they always go together.
`cluster_info.tsv` is written after them, and a failure to write it does not undo them. A label
that no file can contain, for example because Windows does not allow its name in the name of a file,
is reported too, and everything else is saved.

`spike_templates.npy` is not changed. It continues to record the original template assignment
made by the spike sorter.

Merges and splits create new cluster IDs. Old IDs are not reused, so downstream analysis should
always reload `spike_clusters.npy` and the cluster metadata after curation.

## Backups

The Template GUI overwrites its output files when saving; it does not create a versioned backup
of every save. Before beginning a new curation pass, copy at least:

```text
spike_clusters.npy
cluster_*.tsv
cluster_info.tsv
```

For a complete reproducible backup, retain the original sorter output as well. Version-control
small TSV files if useful, but avoid putting large raw binary or NumPy arrays into an ordinary Git
repository.

If you close a session with unsaved clustering changes, phy prompts you to save, discard, or
cancel closing. Undo and redo apply within the active editing history; they are not a substitute
for file backups.

## Cache and state files

The dataset's `.phy/` directory contains cached computations and local GUI state, not the primary
curated spike assignments. It can be removed and reconstructed, although the first selections
afterward will be slower. phy deletes the cached computations itself when `params.py`, the raw data
or a NumPy file of the dataset, other than `spike_clusters.npy`, has changed since they were made.

The global `~/.phy/` directory contains plugins, configuration, screenshots, and GUI state. Do not
delete it as a general troubleshooting step unless you have backed up custom plugins and
configuration.

`~/.phy/unit_classifier/` holds the training data and the model of the
[unit classifier](clustering.md#first-pass-group-suggestions): `datasets/<id>.npz`, one file per
dataset with the features, groups and suggestions of its clusters; `settings.json`; and
`model.joblib` with its description `model.json`. The training data cannot be rebuilt without
the curated datasets; the model can always be rebuilt from the training data with
`phy classifier-train`. The model file is a Python pickle that phy loads only when its digest
matches `model.json`: do not put a model file from someone you do not trust in this directory.
The features of a dataset are also cached in its `.phy/unit_classifier/` directory.

See [Troubleshooting](troubleshooting.md) for targeted reset commands.
