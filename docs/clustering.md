# Manual clustering

phy lets you classify, merge, split clusters manually if the output of the automatic spike sorting algorithms are not satisfactory.

## Merging clusters

When multiple clusters seem to correspond to the same unit, select them and press `G` ("group") to merge them into a new cluster.

![image](https://user-images.githubusercontent.com/1942359/58953841-ded7b200-8797-11e9-9b2c-0b352c62999a.png)

All spikes belonging to either of the selected clusters will be assigned to that new cluster.

![image](https://user-images.githubusercontent.com/1942359/58953860-eac37400-8797-11e9-962d-2cf79ea55853.png)

### Previewing a merge

Press `P` (**Edit > Preview merge**, or the **Preview merge** toolbar button) to see the selected
clusters as if they were merged, before you merge them. Every view shows the cluster that `G`
would create, with the id it would get: one waveform, one autocorrelogram, one color. Press `P`
again to leave the preview and see the clusters as they were.

The preview changes nothing and is not an undo step. While it is shown:

- a red **MERGE PREVIEW** indicator in the status bar, and a dark overlay over the Cluster View
  and Similarity View, name the previewed clusters and say how to leave the preview;
- the cluster tables are blocked, and every curation and selection action is disabled, Save
  included: only `P` (leave the preview) and `G` (merge the previewed clusters) work;
- the views stay interactive: you can zoom, hover and change what they show.

#### Merge summary

The overlay over the cluster tables also shows what the merge would do in numbers, before → after:
one column for the merged cluster, then one per selected cluster. The status bar indicator repeats
the contamination (`ContamPct 2.1, 4.0 → 9.3%`), its tooltip holds the whole table for when the
tables are hidden or narrow, and one line with the same numbers goes to the log. The summary is
computed in the background: the preview is shown at once, with **Computing the merge summary…**
until the numbers are ready, and `P` and `G` work meanwhile.

| Row | Meaning |
|---|---|
| **Spikes** | Number of spikes of each cluster, and their sum. |
| **ContamPct (%)** | Rate of refractory period violations as Kilosort 4 computes `ContamPct`: of each cluster from all its spikes, and of the merged cluster. For two clusters it is the Similarity View's `merged_contam`. **Red** when the merged value is above the higher of the clusters' values: the merge adds violations. |
| **Amplitude**, **Amp. SD** | Mean and standard deviation of the spike amplitudes, in the unit of the `amp` column: the amplitude of each spike's template, scaled by the spike's value in `amplitudes.npy` relative to the template's other spikes. The Amplitude View's `template` amplitudes are the values of `amplitudes.npy` themselves, which do not always compare between templates. |
| **Amp. bimodality** | Sarle's bimodality coefficient of the amplitudes, `(skewness² + 1) / (excess kurtosis + 3(n−1)²/((n−2)(n−3)))`: 0.33 for a bell-shaped distribution, 0.56 for a flat one, up to 1 for two separate modes. **Red** when the merged cluster's is above 5/9 ≈ 0.56 and above every cluster's own: the merge would put two sizes of spikes in one cluster. |
| **Amp. D vs** *first* | Ashman's D between the amplitudes of the cluster and of the first cluster, `√2 · \|mean₁ − mean₂\| / √(SD₁² + SD₂²)`. **Red** above 2: the two amplitude distributions are cleanly separated. |
| **ccg vs** *first* **(%)**, **ccg verdict** | The Similarity View's `ccg` of the cluster with the first cluster (refractoriness ratio of their cross-correlogram: near 0 for one neuron, near 100 for two independent ones), and what it shows: `same` neuron, `different` neurons (**red**) or `too few spikes` to tell. |
| **Shape vs** *first*, **Size vs** *first* | The Similarity View's `shape` and `size` with the first cluster: similarity of the waveforms' shapes (1 for the same shape), and the cluster's waveform size relative to the first cluster's. |

The first cluster is the first one selected (the blue reference in Merge mode). The pair values are
those of the [Merge evidence](similarity.md#merge-evidence) similarity, from the same computation, so they equal
the Similarity View's columns for the same pair; the summary computes them for every selected
cluster, including those beyond the Similarity View's `merge_evidence_n_candidates`. `n/a` marks a
value that cannot be computed (10 spikes or fewer, no template, no `amplitudes.npy`): it is never
shown as 0, so a cluster of 10 spikes or fewer has `n/a` here where the `ContamPct` column, like
Kilosort, has 0. The `ContamPct` column shows the sorter's own value for an unchanged sorter
cluster; the summary always computes it from the spikes, so that before and after compare.

A line under the table says when values are estimates: `ccg` and the merged `ContamPct` count at
most about `merge_evidence_max_pairs` (100,000) pairs of spikes per correlogram, in a random but
repeatable subset of the spikes of large clusters, and the amplitudes are those of at most 10,000
evenly spaced spikes per cluster. Only values that cross one of the thresholds above are colored.

`G` merges the real clusters, which ends the preview. The preview also works in Merge mode, on the
clusters staged for the merge. Global views such as the Cluster Scatter View, Raster View and
Template View keep showing the separate clusters, without highlighting them.

### Staging candidates in Merge View

Press `V` with at least one Cluster View row selected to open **MERGE MODE**. phy stages the blue
reference first, followed by the other Cluster View selections and the current Similarity View
selection. Cluster View is dimmed and read-only while the workspace is active, but it remains
scrollable; its overlay reminds you that `V` returns to the normal workflow.

Every row in Merge View is part of the pending merge. Continue exploring Similarity View, where
sorting, filtering, `Control+Space`/`Control+Shift+Space`, and multi-selection remain available.
The Merge View status shows the number of staged clusters, selected similar clusters, and the
total that `G` will merge.

Move candidates between the two views with right-click or drag-and-drop. Drag within
Merge View to reorder any row, including the blue reference. Reordering preserves the reference
identity and every cluster's color. The blue reference can also be transferred when another
staged row remains. The first remaining row then becomes the blue reference and
the old reference remains selected in Similarity. The final staged row cannot be transferred, and
the selection order shown by scientific views is always the Merge View order followed by selected
Similarity View rows in visible table order. Transfers, table sorting, and Merge reordering redraw
order-dependent views, while each cluster keeps the same color across tables and scientific views
for the entire Merge session. Press `Backspace` to clear only the Similarity View selection when the
merge should contain only the staged rows.

Press `G` to commit the staged clusters plus all selected Similarity candidates, including selected
rows currently hidden by a filter. The resulting
unit becomes the sole Cluster View selection, Merge mode closes, and Similarity View is recomputed
around the result. phy clears the Cluster View filter, keeps its sort, brings the result into view,
and leaves it ready for immediate quality assignment. Press `V` again to stage it for another
merge. Group and metadata changes remain unavailable only while Merge mode is active.

Before a merge is committed, pressing `V`, using **Cancel Merge Mode**, or closing Merge View
cancels and restores the exact state from before entry. Undoing a committed Merge-mode merge
directly restores the complete workspace as it appeared just before `G`; Redo reapplies the merge
and returns to Normal mode with the result selected. The Merge View dock is reused throughout the dataset session:
proposition changes do not move it, and reopening restores its previous docked extent or floating
position and size without resetting neighboring docks.

### Reviewing merge propositions

For Template GUI datasets, phy can also review automatic merge propositions from a
dataset-local AIND/SpikeInterface format-version 2 `curation.json`. When the file
contains valid `merges`, the persistent **Merge Propositions** view labels source
entries `P1`, `P2`, and so on in their original file order, then shows a compact
ordered unit list: all IDs for four or fewer units, or the first two,
an ellipsis, the last, and the total count for larger propositions. A supplied
`new_unit_id` follows `⇒`; it is provenance only because phy allocates the result
through its ordinary merge model. There are no row action buttons. Hover a row
for its full IDs, key, status, reference, and any reason. Row colors identify
accepted, accepted-modified, rejected, stale, and invalid lifecycle states. The
selected-row background alone identifies the active review, leaving blue text
reserved for the merge reference cluster.

The `P` label is intended for navigation and discussion; filtering and status
changes do not renumber it. Review persistence continues to use the internal
stable key. Labels such as `P12.1` are reserved for future persisted propositions
derived from `P12`; this release does not generate derived proposition rows.

Click a pending row to stage it in Merge View immediately; this atomically
replaces any manual or proposition workspace already open in the same dock.
Clicking a completed, stale, or invalid row cancels any active workspace and only highlights that row.
You can still add, remove, and reorder candidates in a pending review. `Alt+Down`
and `Alt+Up` replace the current workspace with the next or previous pending
proposition in the current visible table order, wrapping at either end.
`Alt+Backspace` rejects the active proposition and advances; `Alt+Shift+Backspace`
resets the highlighted completed review and reopens it when reviewable.
These shortcuts do nothing while a text input has focus.

Press `G` to accept only after the ordinary merge succeeds; an edited set of
candidates is marked `accepted_modified`. A successful proposition merge closes
Merge View and reveals the result in Cluster View for quality assignment. Press
`Alt+Down` or `Alt+Up` when ready to open the next or previous pending proposition.
Failed merges do not advance proposition review. Press `V`, use Cancel, or close
Merge View to leave the current proposition pending. Reject and reset are undoable,
and undo/redo restore the exact before/after proposition workspaces. Overlapping
propositions are allowed, but one whose source cluster no longer exists after a
merge or split becomes stale and is never automatically remapped.

phy never overwrites producer-owned `curation.json`. It stores accepted and
rejected decisions in dataset-local `curation_review.json`, atomically after the
ordinary clustering files have been saved. Undo and redo restore both the
clustering result and the associated proposition review state. If `curation.json` changes while
the dataset is open, a save writes the clusters and their labels but not the new review decisions,
which belong to the former propositions, and phy tells you so.


## Splitting clusters

You can create a new cluster by drawing a polygon around a set of spikes in the feature view, the amplitude view, the template amplitude view, or the spike attribute views (**Control+click** to add points to the polygon).

![image](https://user-images.githubusercontent.com/1942359/58953705-8d2f2780-8797-11e9-8cca-e64567b9bb1b.png)

Then, press `k` ("kluster"). All spikes within the polygon are assigned to a new cluster.

![image](https://user-images.githubusercontent.com/1942359/58953725-9a4c1680-8797-11e9-9932-ad4ef57150d2.png)

To split and label in one step, press `Shift+K` (new cluster labeled `good`, a single unit) or `Ctrl+K` (labeled `noise`) instead. Undo reverts both the split and the label.

Remaining clusters, i.e. spikes outside the polygon, are also assigned to new cluster ids. Remember that **cluster ids are unique** and are not reused when the clusters change.

Note: if not all spikes are displayed (there is a limit to the number of spikes displayed in each view), then all spikes are loaded before computing which spikes belong to the drawn polygon.

When exactly one cluster is selected in Normal mode, the Amplitude View also
supports a threshold split. Hold **Alt** and right-drag to place a horizontal
threshold, then press `K` to split the finite-amplitude spikes strictly below
it. The preview is sampled for responsiveness, but the committed split is
evaluated over every eligible spike in the cluster. Use
**Control+right-click** or **View > Clear amplitude split threshold** to clear
the threshold; an empty or whole-cluster threshold is not committed.

You can also split one selected cluster with voltage/time boxes drawn on its
waveforms in the Waveform View. Hold **Alt** (by default) and left-drag on a channel to draw
a box; Alt+drag moves or resizes a box, and Alt+right-click deletes it. Spikes
whose waveforms pass through every box are shown in orange; press `K` to split
them off. As with a threshold, the split tests every spike in the cluster, not
only the displayed waveforms. See
[Splitting with waveform boxes](visualization.md#splitting-with-waveform-boxes).

To split clusters into several groups at once, `Shift+click` on each group of spikes in the Feature
View to place k-means seeds. The spikes take the color of their group, the other views show each
group as a cluster so that you can judge the split before you make it, and `K` makes one cluster per
group. See [Splitting with k-means seeds](visualization.md#splitting-with-k-means-seeds).

Press `Esc` in any view to start over. It clears the lassos, the amplitude threshold, the waveform
boxes and the k-means seeds, and leaves the [outlier preview](#previewing-outlier-spikes) and the
spike cleanup. No cluster changes. If there is nothing to clear, `Esc` clears the Cluster View
filter instead.


## Wizard

The **wizard** is a way to quickly get to pairs of clusters that might require merging.

You can move up and down in the **cluster view** with the `Up` and `Down` arrows. When using the wizard, the cluster selected in the cluster view is called the **best cluster**.

You can move up and down in the **similarity view** with the `Space` and `Shift-space` arrows. The cluster selected in the similarity view is called the **similar cluster**. The idea is to go through every "best cluster" in the cluster view, and review the "similar clusters" in the similarity view (sorted by decreasing similarity with the best cluster).

In Normal mode, ordinary single-row selection and wizard navigation both replace
the current similar cluster. With one blue reference, the replacement candidate
therefore remains red whether you click it or move with `Space`/`Shift+Space`.
Extending a selection with Control or Shift keeps existing cluster colors;
Control-deselecting and reselecting a row restores its reserved color. Backspace
clears those Normal-mode candidate reservations, so the next candidate starts
red again. Merge-mode colors remain fixed for the entire Merge session.

Press `Control+Space` to select the first 15 eligible clusters currently shown in Similarity View
while preserving the Cluster View selection. Repeat it to select the next batch.
`Control+Shift+Space` selects the preceding batch; with no eligible candidate selected, it starts
from the final batch. Both shortcuts use the current sorting, filtering, and saved batch size.
To choose a different number, use **Select > Select N Similar**; the preference is remembered
across sessions. When no primary reference remains, Similarity View and batch selection are empty.

Wizard navigation skips clusters labeled `noise` or `mua` by default. To include them when moving through either table or when selecting N similar clusters, uncheck **Select > Skip Noise and MUA**. This preference is remembered across sessions. Direct selection with the mouse, a cluster ID, or a snippet can always select these clusters. Code that creates a `Supervisor` can choose the initial behavior with `skip_masked_clusters=False`; saved GUI state takes precedence when present.

Press `Ctrl+A` (**Select > Select all**, `Cmd+A` on macOS) to select every cluster that Cluster View
shows, in table order. Clusters hidden by a Cluster View filter stay unselected, and the status bar
says how many there are. Selecting many clusters at once can make the other views slow to update.

Press `Shift+G` (**Select > Select all good**) to select every cluster labeled `good` that Cluster
View shows, in table order, for example to look at all accepted units together in the Raster or
Template View. The first of them is the blue reference of Similarity View. Labels changed in this
session count, saved or not. A Cluster View filter applies: hidden good clusters stay unselected,
and the status bar says how many there are, so press `Esc` first to select them all. When no good
cluster is shown, the selection does not change. The action is unavailable in Merge mode.

Press `1` to `9` (**Select > Select shank**) to select every cluster on
shank 1 to 9 that Cluster View shows, in table order. The number is the one in the `sh` column: the
shank of the cluster's best channel, from `channel_shanks.npy`. If the file numbers shanks from 0,
`1` selects shank 1, the second one. With several probes, clusters on that shank of every probe
are selected. As with `Shift+G`, hidden clusters stay unselected and are counted in the status bar,
and the selection does not change when there is nothing to select.

Press `Ctrl+1` to `Ctrl+9` (**Select > Select next**, `Cmd` on macOS) to add the next 1 to 9 clusters
below the selected one in Cluster View to the selection. With one cluster selected, `Ctrl+2` selects
three: that cluster and the two below it. With several selected, all of them stay selected and the
clusters are added below the lowest one, so pressing `Ctrl+1` again adds one more each time. With
none selected, `Ctrl+2` selects the first two clusters of the table. The current sort and filter
apply, and clusters labeled `noise` or `mua` are passed over unless you uncheck **Select > Skip Noise
and MUA**. The action is unavailable in Merge mode.

Moving clusters selected this way to a group, for example with `Alt+G`, or accepting their suggested
groups, selects the next batch of the same size below them instead of one cluster. Three clusters
selected with `Ctrl+2` are followed by the next three, and so on down the table. Undo selects the
previous batch again. Select clusters in any other way, such as with a click or the arrow keys, to
go back to one cluster at a time.

Press `F` (**Select > Cycle group filter**, or the filter button in the main toolbar) to switch the
Cluster View between all units, good units only, and unclassified units only (no group, or moved to
`unsorted`), in that order. The button names what Cluster View shows. Each press sets the Cluster
View filter, replacing any filter you typed; the button then reads *Custom filter* until the next
press. A unit whose group changes joins or leaves the filtered table at once, so in *Unclassified
only* each unit you label leaves the list, and the unit below it is selected. `Esc` shows all units
again, unless it has a [split selection to clear](#splitting-clusters) first. The action is
unavailable in Merge mode.

On macOS, both batch shortcuts use the physical Control key. If `Control+Space` is assigned to
switching input sources in macOS System Settings, disable or remap that system shortcut so that
phy can receive it.

In Normal mode, scientific views follow the selected Cluster and Similarity rows in their visible
table order, with the blue Similarity reference first. Sorting or filtering either table updates
that presentation without recoloring existing table selections. Colors follow the selection
operation rather than incidental row order: replacement starts from the first candidate color,
while Control/Shift multi-selection preserves existing assignments. Selecting a new reference
starts a new color sequence. Use Merge mode when you need to collect or explicitly order candidates.

For each similar cluster, you can either:

* Press `space` to do nothing and go to the next similar cluster.
* Press `g` to merge the best and similar clusters, and go to the next similar cluster.
* Press one of the keyboard shortcuts to move either the similar cluster, the best cluster, or both clusters, to either the `good`, `mua`, or `noise` group (there are nine keyboard shortcuts for nine possibilities, see below). The best and/or similar clusters change automatically afterwards.
* Press `backspace` to unselect all similar clusters, and keep only best clusters (in the cluster view) selected.


## Moving clusters to different groups

Depending on the quality of the clusters, you can move them to the `good`, `mua`, or `noise` groups.

```
- move                                     - (:move)
- move_all_to_good                         ctrl+alt+g
- move_all_to_mua                          ctrl+alt+m
- move_all_to_noise                        ctrl+alt+n
- move_all_to_unsorted                     ctrl+alt+u
- move_best_to_good                        alt+g
- move_best_to_mua                         alt+m
- move_best_to_noise                       alt+n
- move_best_to_unsorted                    alt+u
- move_similar_to_good                     ctrl+g
- move_similar_to_mua                      ctrl+m
- move_similar_to_noise                    ctrl+n
- move_similar_to_unsorted                 ctrl+u
```

### Marking clusters as noise by rules

**Edit > Noise rules** (`Shift+N`, or the **Noise rules…** toolbar button) opens a dialog with
three rules, each of which moves the clusters beyond a value to `noise` (a fourth one
[removes single spikes](#removing-artifact-spikes-from-clusters), with a
[preview](#previewing-outlier-spikes)):

| Rule | Default |
|---|---|
| Amplitude | below 10 |
| Amplitude | above 50 |
| Spike count | below 60 |

For each rule, choose **below** or **above** and set the value. The icon button at the end of a
row applies that rule alone. **Apply checked rules** applies all the rules whose box is checked: a
cluster that matches at least one of them is moved. The dialog stays open while you work in the
main window, and your values and choices are remembered between sessions.

**Edit > Apply noise rules** (`Ctrl+Shift+N`) does the same as **Apply checked rules** without
opening the dialog, with the values and choices last made there. The status bar shows how many
clusters were moved.

A cluster exactly at the value is not moved. All clusters are considered, including those hidden
by the Cluster View filter and those already `good` or `mua`. The amplitude rules need the
`Amplitude` column (`cluster_Amplitude.tsv`) and do not move clusters without a value. The spike
count is the current one, after any split or merge.

Check **Only clusters not predicted good** to leave out the clusters whose `pred` column is `good`,
the group suggested by the [unit classifier](#first-pass-group-suggestions). It applies to
**Apply checked rules** and to the button of each rule, and is remembered between sessions.
Clusters predicted `mua` or `noise`, and those for which the classifier has no suggestion, are still
moved. If a cluster beyond a value is still waiting for its prediction, nothing changes and the
dialog says so: try again once the column is filled in. The box is disabled when the classifier is
not used for the dataset; the rules then apply to all clusters.

The commands `:na 10` (amplitude below), `:nh 50` (amplitude above) and `:ns 60` (spike count
below) apply one rule to all clusters, including those predicted good, without opening the dialog or
changing its values. A single undo restores
every group changed by a button or a command.

### Removing artifact spikes from clusters

The last rule of the **Noise rules** dialog does not classify clusters. It takes single spikes out
of them: spikes that the sorter put in a unit and that do not fit its mean waveform. phy never
deletes spikes, so they move to one new `noise` cluster. The rest of each trimmed cluster gets a
new id, as after a split, and keeps its group and labels.

A spike is moved if it meets one checked criterion or more:

| Criterion | Default | What it finds |
|---|---|---|
| **Missing spike**: amplitude below | 25 % | Waveforms without the spike of the cluster: noise, or another event. |
| **Whole waveform**: distance above | 10 (waveform RMS), 20 (PCA) | Large deflections that last or spread over channels, without being extreme at any sample. |
| **One sample**: deviation above | 20 SD | A large, short deflection at one sample of one channel or more. |

* The **amplitude** of a spike is how much of the mean waveform of its cluster is in it: the
  factor that fits the mean waveform to the spike best, at the samples and channels where the mean
  waveform reaches 30 % of its peak. It is about 100 % for an ordinary spike, and about 0 % when
  the waveform holds no spike of the cluster. In a cluster of small spikes the amplitudes spread
  down to zero, so a small one tells nothing: a spike is taken only if its amplitude is also
  3 robust standard deviations below the median amplitude of its cluster.
* The **distance** of a spike to its cluster is counted in robust standard deviations above the
  median distance of the cluster. The box next to the value chooses how it is measured. With
  **waveform RMS**, it is the root mean square, over all samples and channels, of the distance
  from the mean waveform in standard deviations. With **PCA of the features**, it is the
  Mahalanobis distance of the features that the sorter saved (`pc_features.npy`, the principal
  components of the waveforms) from the median features of the cluster: it needs no raw data, and
  is computed at once. The two distances are not on the same scale, so each keeps its own value.
  The same choice is in the menu of the Waveform View, under **Outlier distance**.
* The **deviation** is the distance from the mean waveform in standard deviations, above or below,
  at the sample and channel where it is the largest.

The mean waveform and the standard deviations are computed at every sample and channel, on up to
1000 spikes of the cluster, with the raw data filter of the Waveform View. They leave out the
artifacts, which would otherwise inflate the SD and hide themselves in small clusters.

The defaults are conservative on purpose, for applying the rule to clusters that you have not
looked at. With lower thresholds, more of the spikes taken are real ones: at a deviation of 10 to
15 SD, for example, many are spikes that overlap with a large spike of another unit. Look at the
new noise cluster after applying the rule, and undo if it holds real spikes, or use the
[outlier preview](#previewing-outlier-spikes) to set the thresholds while looking at the spikes.

Choose **all clusters** or **selected clusters**, then click the scissors button. **Apply checked
rules** does not include this rule. These clusters are not trimmed:

* `noise` clusters;
* clusters with fewer than 30 spikes, whose SD is not reliable;
* clusters that would lose more than half of their spikes;
* clusters without the data that a checked criterion needs: the waveforms when the raw data are
  missing, or the features for the PCA distance.

Testing all clusters reads the waveform of every spike, which can take from seconds to minutes: a
progress window lets you cancel, and nothing changes then. A single undo puts every spike back.
The command `:nt 20` trims all clusters with the deviation criterion alone, at 20 SD, without
opening the dialog or using its values.

### Previewing outlier spikes

**Edit > Preview outliers** (`Shift+O`, the **Preview outliers** toolbar button, or **Preview on
the selected clusters** in the Noise rules dialog) shows what the rule above would take from the
selected clusters before anything changes. While the preview is on:

* The spikes that the rule would move are drawn in orange in every view, like the spikes inside a
  lasso, in front of the other spikes. The Waveform View also draws the waveforms of all the
  outliers that are not in its sample of spikes (show the individual waveforms, not the mean
  waveforms, to see them). It draws up to 10,000 of them
  (`OutlierPreview.max_preview_waveforms`), and the window tells when there are more.
* The **Outlier preview** window shows the three thresholds as sliders, with the number of
  outliers and what proportion of the cluster they are. **Drag a slider**, or **scroll the mouse
  wheel over it**, and the orange spikes follow at once. Uncheck a criterion to ignore it.
* In the Waveform View, `Shift`+mouse wheel changes the threshold shown in bold in the window,
  the last one you changed there.
* **Repeat until no outlier is left** looks for outliers again among the spikes that are left,
  until there are none: see [below](#repeating-until-no-outlier-is-left).
* **Move to noise** (`Ctrl+Shift+O`) moves the orange spikes to a new `noise` cluster, as one undo
  step. The rest of the cluster stays selected. The split action (`K`) splits them off instead,
  without a group.
* The preview follows the selection, so you can step through the clusters with it on. Press
  `Shift+O` again, or close the window, to leave. The window never takes the keyboard: the
  shortcuts of the main window keep working.

The thresholds are those of the Noise rules dialog: changing them in one place changes them in the
other, and they are remembered between sessions. The spikes of large clusters are tested in the
background, and the window shows the progress. Clusters with fewer than 30 spikes are not tested.
`Esc` leaves the preview, as does starting a lasso or split boxes in a view, or Merge mode.

#### Moving outliers without the preview

When the preview is off, `Ctrl+Shift+O` (**Edit > Move outliers to noise**) finds the outliers of
the selected clusters and moves them to a new `noise` cluster at once, without opening a window. It
uses the thresholds and the **Repeat until no outlier is left** choice last set, and the status bar
tells how many spikes were moved. A single undo puts them back.

As you do not see the spikes first, `noise` clusters are left alone, and so are clusters that would
lose more than half of their spikes, that have fewer than 30 spikes, or that lack the data that a
checked criterion needs. The status bar tells how many were left for each of these last reasons.

#### Repeating until no outlier is left

Large outliers change the mean waveform and the spread of their cluster, and can hide smaller
ones: after moving the outliers to noise, the preview often finds a few more. Check **Repeat until
no outlier is left** in the **Outlier preview** window to do all these passes at once. Each pass
computes the mean waveform and the spread again without the outliers already found, and tests the
spikes that are left, until a pass finds none.

* The orange spikes are those of all the passes. The window tells how many each pass found, for
  example `Found in 4 passes (20 + 7 + 3 + 1). None is left after that.`
* **Move to noise** moves them together to one `noise` cluster, as one undo step. If the passes are
  not done yet, it finishes them first.
* After you change a threshold, the spikes of the first pass follow at once, and the other passes
  start when you stop.
* With a threshold within the noise of the cluster, every pass finds more spikes. The passes stop
  before more than half of the spikes of a cluster would be moved, or when fewer than 30 are left,
  and the window tells it. Use a less strict threshold then.

The box is off by default and is remembered between sessions. It also applies to `Ctrl+Shift+O`
[without the preview](#moving-outliers-without-the-preview), but has no effect on the scissors
button of the Noise rules dialog, which applies the rule once.

### Removing double-counted spikes and synchronous artifacts

The **Quality** menu has two searches for spikes that are in a cluster by mistake because of
*when* they occur. Both open the **Spike cleanup** window, one tab each, and both only show what
they find until you ask to move it:

| Quality menu | Command | What it finds |
|---|---|---|
| **Find double-counted spikes** | `:fdc` | spikes of the selected clusters detected twice |
| **Find double-counted spikes with neighbours** | `:fdn` | the same, between the first selected cluster and the clusters on the channels around it |
| **Find synchronous artifacts** | `:fsa` | spikes at the same time on distant parts of the probe, in all clusters |
| **Previous / Next synchronous event** | `:pse`, `:nse` | shows an event in the Trace View and selects its clusters |
| **Move coincident spikes to noise** | `:mcn` | moves the orange spikes to one new `noise` cluster |

While a search is on, the spikes it found are drawn in orange in every view, as in the outlier
preview, and the window shows the numbers behind them. Every parameter is a slider: drag it, or
scroll the mouse wheel over it, and the orange spikes and the numbers follow. The values are
remembered between sessions. The search follows the selection and the changes of the clusters.
Close the window, press `Esc` or press **Leave the preview**, to leave; starting a lasso, split boxes, the
outlier preview, the merge preview or Merge mode leaves it too. The window never takes the
keyboard.

The searches run in the background: on a long recording you can go on working, or drag a slider
again, before one is done. While a search runs, the window says so, no spike is orange and
**Move … to noise** is disabled, so that it only ever moves the spikes that are shown. A search
that is out of date, because a slider, the selection or the clusters changed, is stopped and its
result is never shown.

**Move … to noise** moves the orange spikes to one new `noise` cluster as one undo step. The
clusters that lose spikes get a new id, as with a split, keep their group and labels, and stay
selected. Nothing else changes a cluster.

#### Double-counted spikes

A sorter can detect one spike twice: in two clusters whose templates overlap on the same
channels, or twice in one cluster. It shows as a sharp peak at zero in the cross-correlogram of
the two clusters.

* **Spikes within ±** (0.25 ms by default, 0.05 to 2 ms): two spikes at most this far apart are a
  coincident pair. Every spike is in one pair at most.
* **Compare**: the selected clusters with each other (up to 12 clusters), or the first selected
  cluster with its neighbours. The neighbours are the clusters, noise clusters left out, whose
  best channel is within **Neighbours within** (60 µm by default) of the best channel of the
  first selected cluster, measured on the channel positions; the 40 nearest are compared.
* The table has one row per pair of clusters, and one per cluster alone (two spikes of the same
  cluster within the window): the distance between the best channels, the number of **coincident**
  pairs, the number expected **by chance**, their ratio, and what percentage of each cluster's
  spikes the pairs are. The chance level is the mean height of the cross-correlogram at lags of 4
  to 24 windows on both sides (1 to 6 ms for 0.25 ms), so it follows the firing rates of the two
  clusters and their slow common changes, but not a sharp peak at zero.
* **Use**: a pair is checked at first when it has at least 5 coincident pairs and clearly more
  than chance (probability below 0.001 for a Poisson count). Only the checked pairs are drawn in
  orange and moved. Check or uncheck a pair to decide yourself: the pair keeps your choice
  when other clusters change, until you switch to another search.
* **Which spike moves**: of the two spikes of a pair, the one in the cluster with the smaller
  amplitude (the `amp` column of the Cluster View); if the amplitude of a cluster is not
  known, the one in the cluster with fewer spikes. In one cluster, the later spike moves. The
  **Moves from** column names the cluster and the number of spikes. The other spike of a pair
  always stays: a spike only counts as a duplicate of a spike that is kept.
* With neighbours, clicking a row selects its two clusters, so that the Correlogram View shows
  the peak.

#### Synchronous artifacts

Movement, licking and electrical artifacts reach the whole probe at once, and the sorter may
assign them to many clusters. This search covers all clusters and all spikes.

* **Probe parts more than** (100 µm by default): channels at most this far apart, directly or
  through other channels, form one part of the probe. With a separation between the site spacing
  and the shank spacing, the parts are the physical shanks; 100 µm separates the shanks of the
  usual multi-shank probes (150 to 250 µm apart). A site further than this from all others is a
  part of its own, even on the same shank. Only the channel positions are used, never the
  shank numbers of `channel_shanks.npy`. The window says how many parts it found and how many
  channels each has: check this first. A cluster belongs to the part of its best channel.
* **Spikes within ±** (0.5 ms by default), **Spikes on at least** (3 parts by default) and
  **Events of at least** (5 spikes by default): an event has a central spike with, within the
  window around it, spikes on at least that many parts and at least that many spikes in all,
  itself included. All the spikes within the window of a central spike are flagged.
* **By chance**: the same search on spike trains in which the spikes of every part are shifted by
  a different time of up to about 50 ms, which keeps the spike trains of each part and the slow
  common changes of rate but breaks the synchrony between parts. The window gives the mean of
  three such searches (always the same shifts), computed just after the search, and warns when
  chance explains half of the events or more. Raise the number of parts or of spikes until few
  events are expected by chance.
* The table lists the clusters with flagged spikes, with the number and the percentage of their
  spikes. Clicking a row selects the cluster. Spikes already in a `noise` cluster take part in
  the events but are neither listed nor moved again.
* **Next event** and **Previous event** show an event in the Trace View and select its clusters
  (the first 8), so that you can see whether it looks like an artifact before moving anything.
* The button moves the flagged spikes of **all** clusters, so many clusters may get a new id.
  Check **Move the spikes of the selected clusters only** to limit it.

#### What these searches cannot tell

* Timing alone does not say that a spike is false. Neurons that really fire together within a
  fraction of a millisecond (through gap junctions or a strong common input) give the same peak
  at zero and the same synchronous events. Look at the waveforms and at the Trace View before
  moving spikes, and use undo if a cluster looks worse afterwards.
* Two clusters with high firing rates have many coincidences by chance. They are counted in the
  **By chance** column and the pair is left unchecked, but if you check it, the spikes moved are
  mostly real spikes of the cluster with the smaller amplitude. The same holds for synchronous
  events when the chance level is close to the number found.
* The rule that chooses which spike of a pair moves is about clusters, not about the two spikes:
  it does not compare how well each spike fits each cluster.
* The chance levels are estimates: the one for pairs assumes a cross-correlogram that is flat
  over a few milliseconds without the peak, and the one for events is the mean of three draws.
* A probe whose channels are all within the separation of a neighbour, such as a single shank,
  is one part: no event is found until the separation is lowered below the site spacing, where
  neighbouring sites count as distant.
* The searches need sorted spike times, and the neighbours and the parts need channel positions.


## First-pass group suggestions

The unit classifier suggests a group (`good`, `mua` or `noise`) for every cluster, so that a
curation pass starts from suggestions to check instead of from unsorted clusters. It learns from
datasets that you have already curated, and from every dataset you save afterwards. It never
changes a group by itself: a group changes only when you accept a suggestion or move a cluster.

The classifier is optional and does nothing until you have trained a model:

1. Install the [`classifier` extra](installation.md#unit-classifier-support).
2. Train a model on curated datasets, once:

    ```bash
    phy classifier-train /path/to/curated1/params.py /path/to/curated2/params.py ...
    phy classifier-train --recursive /path/to/curated
    ```

    The second form takes every dataset below a directory.
    Name only datasets whose groups a person has set or checked. Kilosort writes its own
    `KSLabel` into `cluster_group.tsv`, so a dataset that nobody curated has groups too, and
    phy cannot tell them from yours. The command prints, for every dataset, the number of
    clusters per group, how many groups equal `KSLabel`, and whether phy has a record of a
    curation save; it warns when nothing shows that a person changed the sorter's output.
    Nothing is written in the dataset directories.

3. Open a dataset in the Template GUI.

See the [command-line reference](cli.md#unit-classifier) for the commands.

### What the suggestion is based on

Each cluster is described by:

* the shape of its template on its peak channel: polarity, trough-to-peak duration, half-width,
  peak-to-trough ratios, repolarization and recovery slopes, number of extrema, flatness of the
  baseline and of the tail, and the waveform itself, aligned on its trough, resampled to a fixed
  time base and scaled to unit amplitude;
* its spatial footprint on up to 12 channels: number of channels above half and a fifth of the
  peak amplitude, spatial spread, decay of the amplitude with distance, and agreement of the
  shape and timing across neighbouring channels;
* when the raw data are available, the mean waveform of 100 spikes taken evenly across the
  recording (median-subtracted, 150 Hz high-pass, whatever the raw data filter of the GUI):
  amplitude, signal-to-noise ratio, variability across spikes, and agreement with the template;
* amplitude, number of spikes, firing rate, number of templates, variability of the spike
  amplitudes, and fraction of the recording in which the cluster fires.

Refractory-period measures are not used by default. They can be added with the **Refractory
period** box of the [retraining dialog](#tuning-and-retraining), or with
`phy classifier-train --feature-groups shape,footprint,raw,scalar,isolation`; the benchmark
reports whether they help.

A model applies only to datasets with the sampling rate and the kind of templates (normalized or
not) of a dataset it was trained on. For other datasets, and until a model is trained, the columns
and suggestions below are absent.

### Checking suggestions

The Cluster View has two more columns:

* `pred`: the suggested group;
* `pred_conf`: the estimated probability, between 0 and 1, that this suggestion is the group you
  would give. Whether this estimate can be trusted on your recordings is what
  `phy classifier-benchmark` reports.

They fill in over the first seconds of a session, then again for clusters created by a merge or
a split. They are computed columns: they can be sorted and filtered like any other, and cannot be
edited. For example:

```text
group == None && pred == 'good' && pred_conf > 0.95
pred == 'noise' && group != 'noise'
```

The suggestions of a session come from the model that existed when the dataset was opened, and do
not change during the session unless you [train the model again](#tuning-and-retraining) from the
GUI. A dataset that is already part of the training data gets
suggestions from a model that has seen its groups: they agree with your groups more often than
they would on a new dataset.

```
- accept_suggestion                        alt+a
- accept_suggestions_above                 - (:a)
```

* **Edit > Classifier suggestions > Accept suggestion** (`alt+a`) gives the selected clusters
  their suggested group, whatever their current group, then moves on like a move to a group.
* **Accept suggestions above** (`:a 0.95`) gives every cluster shown in the Cluster View that
  has no group (or the `unsorted` group) its suggested group, if `pred_conf` is at least the
  threshold. Clusters that already have a group are never changed, and neither are clusters
  hidden by the Cluster View filter. The status bar reports how many clusters received each
  group.
* **Accept predictions** (the **Accept predictions…** toolbar button) does the same with a
  [dialog to choose the threshold](#choosing-the-threshold).

Each is a single undo step.

Groups accepted in bulk have not been looked at. phy records them in a `bulk_accepted` column,
which holds the group that was accepted, and saves it as `cluster_bulk_accepted.tsv`. A cluster
is unverified as long as its `bulk_accepted` equals its `group`:

```text
group != None && bulk_accepted == group
```

Accepting the suggestion of a selected cluster, or moving it to another group, verifies it.
Moving a cluster to the group it already has does not: use `alt+a` to confirm a group accepted
in bulk. Merged and split clusters inherit `bulk_accepted` like any other label.

### Choosing the threshold

The **Accept predictions…** button in the second toolbar row, or **Edit > Classifier suggestions >
Accept predictions**, opens a small dialog with a slider for the confidence. While you move it, the
dialog shows:

* for each group, how many units will be classified and how many will be left unclassified;
* a histogram of the confidences, in the color of the predicted groups, where the units below the
  threshold are pale. Hover over a bar to read its numbers. The confidence axis, and the slider above
  it, zoom to the range of the confidences and the threshold: type a number in the box to choose a
  threshold out of this range;
* with **Cumulative distributions**, the percentage of the units of each predicted group whose
  confidence is below each value, instead of the histogram. Where a curve crosses the threshold, it
  gives the percentage of this group that will be left unclassified;
* how many units are left out because they have no prediction, or no prediction yet, or because the
  Cluster View filter hides them.

Units that already have a group are not counted and never change. **Apply** classifies the units, as
one undo step, and **Cancel** changes nothing. phy remembers the threshold that you applied last,
0.95 at first, and whether you show the cumulative distributions, also in the next sessions.

The Cluster View stays usable while the dialog is open. To judge a threshold, sort by `pred_conf` and
look at the units just above it. The numbers follow the groups that you change and the filter.

The button is disabled when the classifier is not used for the dataset.

### Starting again from unclassified units

**Unclassify all**, in the second toolbar row and in the **Edit** menu, moves every unit that has a
group to the `unsorted` group, including the units hidden by the Cluster View filter, and removes
the `bulk_accepted` marks. It is one undo step. Use it before **Accept predictions…** to classify
every unit from the predictions, including those that had a group.

### Learning from corrections

Every time you save, the clusters of the dataset that have a `good`, `mua` or `noise` group are
added to the training data, replacing what an earlier save of the same dataset added, and the
model is trained again in the background. The next dataset you open uses the new model. If you
close phy before the training ends, it exits once the model is saved. A save made while
suggestions are still being computed keeps what the training data already had for the clusters
that have not changed.

* A group that differs from the suggestion that was shown counts twice as much as another group
  in training.
* Groups accepted in bulk and not verified since are stored but not used for training: the model
  does not learn from its own suggestions.
* Clusters without group, or `unsorted`, are not used.
* A failure of the classifier never prevents or changes a save.

The training data are the reference, and the model file can always be rebuilt from them with
`phy classifier-train`. A model made by another version of scikit-learn or of the features is not
used: phy logs it when the dataset opens, and `phy classifier-train` without argument trains the
model again. `phy classifier-status` lists the datasets in the training data and says whether the
model is up to date.

### Tuning and retraining

**Edit > Classifier suggestions > Retrain classifier** opens a dialog that changes how the model is
trained, measures the result, and trains it. You can keep working while it is open. It needs the
`classifier` extra and training data: a first model still comes from `phy classifier-train`, or from
this dialog once datasets were added with that command.

* **Test** compares the settings in the dialog with the current ones on datasets held out from
  training, and changes nothing. Every tested setting adds a row to the table, with the precision
  (how many of the clusters suggested as this group you put in it) and the recall (how many of the
  clusters you put in this group are suggested as such) of each group. Click a row to show its
  settings again. Testing one setting trains the model 5 times, which can take a minute or more. It
  needs at least two datasets.
* **Train** trains the model with the settings in the dialog, and keeps them for the trainings that
  follow a save. The suggestions of the open dataset are then updated. No group changes.
* **Stop** ends a test or a training, without changing the model or the settings. Closing the dialog
  stops a test, and lets a training finish.

Unsaved changes of the open dataset are not in the training data: save first to train on them.

| Setting | Effect |
|---|---|
| Model | Gradient-boosted trees (the default), logistic regression, or a small neural network |
| Features | The [measures](#what-the-suggestion-is-based-on) given to the model |
| Balance the groups | How much more the clusters of the rarer groups count: not at all (the default), partly (by the square root of the ratio of the sizes), or fully (every group has the same total weight) |
| Weight of corrections | How many times a group given against the suggestion counts (default 2) |
| Confidence calibration | How `pred_conf` is computed: sigmoid, isotonic, or isotonic from 5000 clusters and sigmoid below (automatic, the default) |
| Waveform components | Number of principal components of the waveform given to the model (default 8) |
| Other settings | Size and regularization of the chosen model, with the defaults of scikit-learn |

Start with **Balance the groups**. Most clusters of a sorted recording are noise, and a model trained
on them as they are favors noise when in doubt. Balancing finds more of the good clusters, and
suggests more clusters as good by mistake. It also changes what `pred_conf` means: it is no longer
the probability at the actual frequencies of the groups, so choose the threshold of
**Accept suggestions above** again. Test before training: full balance can lower the accuracy a lot
when a group is very rare.

A setting that wins by a small margin may do so by chance, especially after many tests on the same
datasets.

### Measuring the classifier

```bash
phy classifier-benchmark --output benchmark.json
```

trains on some datasets and tests on the others, never on clusters of a dataset used for
training, and reports for the default model, for variants with fewer or more features, for two
other kinds of model, and for the sorter's `KSLabel`: precision and recall per group, the
confusion matrix, the calibration of `pred_conf`, and the accuracy among the suggestions above
each confidence. Use it to choose a threshold for **Accept suggestions above**, and to decide
whether the suggestions are worth using on your recordings. It needs at least two datasets.

```bash
phy classifier-report
```

runs the same measurement and writes it, with the training data, as one HTML file of figures
and tables: see the [command-line reference](cli.md#unit-classifier). Two parts of the report
go beyond the benchmark:

* the accuracy per dataset, each dataset being scored only by models that were not trained on
  it. A dataset far below the others was recorded or curated differently from them;
* the clusters on which the classifier disagrees most confidently with the group you saved.
  Each is an error of the classifier or a group worth a second look; the report cannot tell
  which.

The report keeps apart two things that are easy to confuse. Its performance figures use only
suggestions for datasets held out from training. The share of your saved groups that equal the
suggestions you were shown is in a separate section, and is not a measure of accuracy: you saw
the suggestion before deciding.

With fewer than about a hundred labelled clusters, the default model cannot tell the groups
apart and suggests the same group with a low confidence for every cluster.


## Using cluster labels

phy supports custom cluster labels.

### Cluster label files

Cluster labels are saved in TSV (tab-separated values) files:

* Filename: `cluster_somename.tsv`
* Header: `cluster_id	somename` on the first line (there is a tab character between)
* Rows: `cluster_id	value` (for example, `47	good`)

A new column is automatically added for every cluster label TSV file found in the directory.

Cluster groups are saved in the same file format (`cluster_group.tsv`).

### Using labels in the GUI

You can also add cluster labels in the GUI. For example, to add a new label `neurontype` and assign the value `interneuron` to selected clusters:

* Select one or several clusters
* Press `:l neurontype interneuron` (this is the lowercase L snippet)
* Press `Enter`
* Save with **Control+S**

The names of computed columns, and `id`, `similarity` and `is_masked`, cannot be used for a label.

![image](https://user-images.githubusercontent.com/1942359/58955810-290f6200-879d-11e9-9fb0-06feb1268787.png)

A column is automatically added, and a `cluster_neurontype.tsv` file is automatically created with the following contents:

```
cluster_id	neurontype
299	interneuron
```

Everything after the name is the value. It is stored as you typed it, spaces, dashes and commas
included (`:l layer 2-3`), and only a number, such as `5` or `-0.5`, is stored as a number. There is
one exception: after a value of one word, a last word that is a cluster ID, a range (`3-6`) or a list
(`3,5`) gives the clusters to label, instead of the selected clusters.

Computed columns cannot be changed with a label. These include `n_spikes`, `amp`, `ch`, `depth`,
`fr`, the unit classifier's `pred` and `pred_conf`, and Kilosort's `KSLabel`, `ContamPct`, and `Amplitude`, which phy
[computes for new clusters](dataset.md). The status bar says so; use another label name instead.


## Curation journal

The Template GUI records every curation action of a session in `phy_curation_journal.jsonl`, in
the dataset directory, one line per event:

* the clusters that you select or stage in the Merge View, with what the cluster table shows of
  them, and the clusters that phy selects by itself after an action;
* every merge, split and change of group or label, with the action that made it. A split has
  the spikes that it took, the clusters that it made, and how it was made: the boxes of the
  Waveform View, the threshold of the Amplitude View, the lasso or the seeds;
* every undo and redo, with the action concerned, and every save.

The dataset's `phy.log` has some of this in words. The journal is complete enough to make the
saved clusters again from the sorter's output, which is what
[measuring an automation of the curation](cli.md#curation-replay-and-benchmark) needs.

**Edit > Add curation note** asks for a line of text and attaches it to your last action: why
you merged two clusters, or why a unit is noise. Reasons are what the saved files can never
show.

The journal never changes the curation: the same actions save the same files with and without
it. If it cannot be written, phy says so once in the log, stops writing it for the session, and
the curation goes on. Deleting the file loses the record and nothing else. To keep no journal,
turn it off in a [plugin](plugins.md):

```python
from phy import IPlugin


class NoCurationJournal(IPlugin):
    def attach_to_controller(self, controller):
        controller.enable_curation_journal = False
```


## Undo and redo

You can undo and redo clustering actions (merge, split, move, label) with the **Control+Z** and **Control+Y** keyboard shortcuts.
