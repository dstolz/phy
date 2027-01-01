# Changelog

This file records user-visible changes to phy. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) where practical.

## [Unreleased] — 2.2.0.dev0

Changes below are available from the latest source checkout but have not yet
been included in a stable release. The current entries cover all user-visible
changes committed since 23 July 2026; test-only commits are represented by the
behavior they verify rather than listed separately.

### Documentation

- Added software citation metadata for GitHub's “Cite this repository” option.
- Documented uv-first installation of exact previous phy releases in separate
  environments, including how to intentionally replace a tool installation.

### Added

- **Curation journal**: the Template GUI records every curation action of a session in
  `phy_curation_journal.jsonl`, in the dataset directory: selections with the values of the
  cluster table, merges, splits with their spikes and how they were made, changes of group, undo,
  redo and saves. **Edit > Add curation note** attaches a reason to the last action. The journal
  never changes what is saved, and a failure to write it only stops the journal. See
  [Curation journal](clustering.md#curation-journal).
- `phy curation-replay` describes what was done to curated datasets, from their saved files,
  their curation journal and their `phy.log`: merges, splits with their spikes, groups and which
  of them a person set, pairs of clusters that were compared and left apart, and the hours worked
  by kind of action. `phy curation-benchmark` scores proposals of groups, merges and splits
  against it, with the confidence from which they are right often enough to be applied without
  review, for the sorter's labels, the unit classifier, template similarity, the amplitude dip
  test, or a file of proposals from any other source. Neither writes in the dataset directories.
  See [Curation replay and benchmark](cli.md#curation-replay-and-benchmark).
- `phy review-claude` has Claude review the uncertain clusters and the candidate merges of a
  sorting through the Claude API, and writes its proposals of groups, merges and splits in a file
  that `phy curation-benchmark` scores. It tells the cost and asks before it sends anything, and
  needs the new optional `claude` extra. Claude also gets the missed spikes, the contamination that
  can be ruled out, the isolation from the neighboring clusters, the outlier waveforms, the
  double-counted spikes and d′; `--basic-metrics` leaves them out, to compare. `phy review-list`, `phy review-picture` and
  `phy review-add` let a Claude Code session, or a person, do the same step by step, and
  `phy review-merges` shows the proposed merges in the Merge Propositions view. Nothing is applied
  to a dataset. See [Review a sorting with Claude](cli.md#review-a-sorting-with-claude).
- **Button bars**: every view, and each cluster table, has a bar of small icon buttons for the
  functions of its menu, with tooltips. **View > Button bars** shows them always, while the mouse is
  over the view (the default), or never, and an arrow in the title bar opens and closes the bar of
  one view. The view menus of the cluster tables, empty until now, have the actions about each
  table. Plugins give their view actions an icon and a tooltip with `Actions.add()` and
  `Actions.add_view_submenu()`. See [Button bars](gui.md#button-bars).
- **Accept predictions** (a button in the second toolbar row, and **Edit > Classifier
  suggestions**) opens a dialog that gives the unclassified units the group that the unit classifier
  predicts, above a confidence that you choose. While you move the threshold, it shows how many
  units would become `good`, `mua` and `noise`, how many would stay unclassified, and a histogram of
  the confidences, zoomed to their range, or their cumulative distributions. **Apply** is one undo
  step, and **Cancel** changes nothing. phy remembers the applied threshold and the plot shown. See
  [Choosing the threshold](clustering.md#choosing-the-threshold).
- **Unclassify all** (a button in the second toolbar row, and **Edit > Unclassify all**) takes the
  group of every unit away, including the units that the Cluster View filter hides, as one undo
  step.
- **Good only color scheme**: **Change color scheme > Good only** colors the clusters labeled good,
  each in its own color, and leaves the others gray, or uncolored in the Trace View. While it is on,
  `Ctrl+click` and `Ctrl+drag` in the view select good clusters only. Plugins can do the same with
  the `cluster_filter` argument of `add_color_scheme()`. See [Color schemes](visualization.md#color-schemes).
- **Joint principal components in the Feature View**: **Joint PCs of several channels**, in the
  button bar and the menu of the view, shows the principal components of up to 8 channels taken
  together instead of those of single channels, to look for units that differ a little on many
  channels. The lasso, its preview, the k-means seeds and the split work on these plots too. See
  [Joint principal components](visualization.md#joint-principal-components).
- **d′ similarity**: **Select > Similarity metric > d'** ranks the clusters by how hard they are to
  tell apart in the space of the sorter's PC features, with d′ in a `d_prime` column of the Similarity
  View. The Similarity Matrix View also offers it (`X`): its cells contain d′, and are brighter for
  the pairs that are less separable. See [d′ similarity](similarity.md#d-similarity).
- **Select clusters in the Trace View**: hovering a spike highlights it, and its waveform in the
  Waveform View and point in the Feature View; clicking it selects its cluster and keeps the spike
  highlighted. `Ctrl+drag` draws a temporary box that selects every cluster with a spike in it.
  `Ctrl+Shift+click` and `Ctrl+Shift+drag` add to the selection. This works for the spikes of every
  cluster, whether or not they are colored. **Toggle highlight waveform on hover** in the view menu
  turns the hover off. See [Trace view](visualization.md#trace-view).
- **k-means seeds in the Feature View**: `Shift+click` on groups of spikes in any subplot, or press
  **Place k-means seeds** and click, to divide the selected clusters into one group per seed. The
  groups are computed with all the principal components on the channels that the clusters share, and
  drawn in the color of their seed in every subplot. The other views preview the split: the
  waveforms, amplitudes, correlograms, ISIs, firing rates and other views show each proposed unit
  as a cluster, in the color of its seed, with the id and spikes that it would have. `K` makes
  these clusters, as one undo step. **Refine seeds with k-means** can be turned off to put each
  spike in the group of the nearest seed, and **Preview the split in the other views** to compare
  with the selected clusters. A view can now answer the `request_split` event with several groups
  of spikes. See [Splitting with k-means seeds](visualization.md#splitting-with-k-means-seeds).
- **Lab database** (optional extra `labdb`): `phy db-browse` lists the sorted recordings the lab's
  database knows, with their status and unit counts, opens the chosen one, and records each save
  in the database without making the save wait; `phy db-roots` says where the database's storage
  roots are on this computer; `phy db-send` sends the saves that could not be sent yet. Nothing
  changes for a dataset opened any other way. See the [lab database guide](database.md).
- **Unit map and cell-type scatter** (Template GUI): two overviews of the whole dataset, in the
  new **Quality** menu and in **View > Add view**. The
  [Unit Map View](visualization.md#unit-map-view) draws every cluster at its estimated position on
  the probe (the amplitude-weighted center of mass of its template), sized by amplitude, colored by
  group, with the selected clusters circled, and a compact layout that keeps shanks far apart
  readable. The [Cell Type Scatter View](visualization.md#cell-type-scatter-view) plots the
  trough-to-peak duration of every cluster against its firing rate, with an optional guide line;
  it labels no cluster. The Cluster Scatter View can also plot `trough_to_peak_ms` and
  `half_width_ms`, labels its axes with units, describes the hovered cluster in its status bar and
  outlines it in the cluster tables, leaves out clusters without a value instead of drawing them at
  0, and shows all clusters again when the cluster view filter is cleared.
- **Merge summary**: the merge preview (`P`) now shows numbers, before → after, on the overlay of the
  cluster tables: spike counts, `ContamPct` of each cluster and of the merged cluster, amplitude
  mean, SD and bimodality, and for each cluster against the first one the `ccg` ratio with its
  verdict, the amplitude separation, and the waveform `shape` and `size`. Values that cross a
  documented threshold are red; the status bar indicator shows the contamination before and after.
  The numbers are computed in the background, so that the preview does not wait for them.
  See [Previewing a merge](clustering.md#previewing-a-merge).
- **Spike cleanup** (new **Quality** menu): **Find double-counted spikes** compares the selected
  clusters, or a cluster and its neighbours on the probe, and shows the spikes detected twice
  within an adjustable window (±0.25 ms by default) with the number expected by chance from the
  cross-correlogram; **Find synchronous artifacts** shows the spikes that occur within an
  adjustable window (±0.5 ms by default) on several parts of the probe at once, where the parts
  come from the channel positions, with the number of events expected by chance. The spikes found
  are drawn in orange in every view while the sliders move, synchronous events can be stepped
  through in the Trace View, and nothing changes until **Move … to noise**, one undo step that
  never takes both spikes of a coincident pair. The searches run in the background, and nothing
  can be moved until the spikes of the current search are shown. See
  [Removing double-counted spikes and synchronous artifacts](clustering.md#removing-double-counted-spikes-and-synchronous-artifacts).
- **Separability View** (**Quality > Separability of the selected clusters**): with two or more clusters
  selected, the histograms of their spikes on the Fisher linear discriminant of their PC features
  (the axis of Hill et al., 2011, which gives both clusters the same weight whatever their sizes),
  with d′ and the percentage of misclassified spikes, both cross-validated; with one cluster, its
  isolation distance, L-ratio and nearest-neighbour hit rate against the spikes of the neighbouring
  clusters, with the histograms of their Mahalanobis distances. It previews lasso, split-box and
  amplitude-threshold splits as "split off vs kept", and follows the merge preview. All values are
  estimates from sampled spikes and are relative to the sorter's features. See
  [Separability view](visualization.md#separability-view).
- **Refractory period and bimodality columns** in the Cluster View of the Template GUI: `rp`
  (`pass`, `fail` or `few spikes`) and `rp_cont` are the sliding refractory period metric of the
  Steinmetz lab and IBL, which does not assume a refractory period; `dip_p` and `split` (`split?`)
  come from Hartigan's dip test on the amplitudes and first principal component of a bounded
  sample of spikes. They are computed in the background after the window opens, cached per
  dataset, and computed again only for the clusters that a merge or a split creates. The new
  **Quality** menu shows or hides them, sets the alpha of the flag, and opens a window that
  explains the numbers behind the columns of the selected cluster. See
  [Refractory period and bimodality columns](quality_metrics.md).
- **Unit matching between sessions**: for chronic recordings, `phy match-units` and
  **Quality > Match units with another session…** in the Template GUI propose which units of
  two sorted sessions of the same probe are the same neuron, from templates compared on the
  channels both sessions have, positions after removing a rigid probe shift, amplitudes and
  autocorrelograms. The result is a separate match table with a runner-up score for each match
  and a control within each session; no cluster id or group is changed. See
  [matching units between sessions](unit_matching.md).
- **Quality buttons**: the first toolbar row has a small icon button, with a tooltip, for every
  function of the **Quality** menu. See [Toolbars](gui.md#toolbars).
- **Color toolbar icons**: the buttons of both toolbar rows have new icons that show what they do, in
  colors with a meaning: the first two selected clusters are blue and red, as in the views, similar
  clusters are purple, and the groups are green (good), amber (MUA) and red (noise). The filter
  button shows which units the Cluster View lists. The icons stay readable with a dark desktop
  theme, and the tooltips of these buttons are shorter and plainer. The buttons of the views have
  not changed. Plugins can use these icons by name in `Actions.add()`. See
  [Toolbars](gui.md#toolbars).
- **View > Small toolbar icons** makes the icons of both toolbar rows smaller. phy remembers the
  choice. See [Toolbars](gui.md#toolbars).
- **View > Toolbar button text** hides or shows the text of the toolbar buttons. Without it, the
  buttons only have their icon, and those of the view layouts their number. phy remembers the
  choice. See [Toolbars](gui.md#toolbars).
- **View layouts**: four arrangements of the views, to switch between with the numbered toolbar
  buttons, `Alt+1` to `Alt+4`, **View > Layouts**, or `:l1` to `:l4`. Layout 1 is your current
  arrangement; the others start with views chosen to compare clusters, judge the quality of a unit,
  and look at the raw traces. Each layout remembers how you last arranged it and which units the
  Cluster View shows in it (all, good only, unclassified only, or your own filter), and phy
  always opens with layout 1. Right-click the button of a layout to rename it, replace it with the
  current arrangement, or reset it. See
  [View layouts](gui.md#view-layouts).
- The Probe View sizes the dots of the selected clusters by spike amplitude: the diameter of a
  cluster's dot on a channel is proportional to the maximum absolute voltage of each of its spikes
  on that channel, averaged over the spikes that the Waveform View samples. The largest dot is the
  largest amplitude among the selected clusters. Without waveforms, all dots have the same size.
  The dots of three or more clusters on a channel no longer hide each other.
- **Circles of the Probe View**: `alt+wheel`, or the buttons **Increase**, **Decrease** and
  **Reset marker size**, scale the circles of the selected clusters. **Toggle show unit positions**
  shows a single circle per cluster, at its estimated position on the probe (the position of the
  Unit Map View), instead of one on each of its channels; clusters at nearly the same position are
  put side by side. The circles now have a solid outline, a translucent fill and a thin dark edge,
  so that circles that overlap, of different clusters or of one cluster on neighbouring channels,
  can be told apart. Both settings are remembered. See [Probe view](visualization.md#probe-view).
- **Refresh waveform sample** (`Shift+R`, and a button in the title bar of the Waveform View) shows
  the waveforms, or their mean, of other spikes of the selected clusters, on the same axes, to see
  how consistent they are. The samples have few or no spikes in common and follow the same
  distribution of amplitudes. The view's status bar tells which one is shown, such as
  `sample 2/20`; selecting clusters goes back to the first.
- **View > Toggle show primary channel** in the Waveform View marks the primary (best) channel of
  every selected cluster with a `*` in the cluster's color above the channel label.
- The waveforms that the Waveform View samples from a cluster now follow the distribution of its
  peak amplitudes (the voltage on the best channel where the spikes are aligned), instead of being
  taken evenly over the recording. The mean waveform and its error bands use the same spikes. Phy
  measures up to 2,000 spikes per cluster (`controller.n_spikes_waveforms_pool`), spread over the
  recording, to choose them.
- **Similarity Matrix View** (**View > Add view**): a colored matrix of the similarities, with their
  values, between all selected clusters, using the metric chosen in **Similarity metric**, with one
  matrix per shank when the selection spans several. Hovering a cell, or a row or column label,
  outlines its clusters in the cluster and similarity tables and shows only them in the other views,
  without changing the selection. Clicking a cell selects its two clusters.
  **Toggle sort by similarity** in the view menu puts similar clusters next to each other.
  `X` and `Shift+X`, or the arrow buttons in the title bar of the view, step through the similarity
  metrics in the matrix without changing the Similarity View's ranking or selection. The matrix
  leaves out the peak channel metric, which gives 1 to every cluster it lists.
- The Waveform View writes the number of each cluster in its color above its waveforms, at the top
  of every column of channels, and, when the recording has several shanks, the label of each
  displayed shank above its waveforms. `Ctrl+L` toggles them together with the channel labels.
- **Missed Spikes View** (**View > Add view**): for each selected cluster, the histogram of its spike
  amplitudes with a Gaussian fitted to the part above the detection threshold, following
  Hill et al. (2011). The shaded tail below the threshold is the estimated number of spikes
  the detection missed, given as a count out of the estimated total and a percentage. The
  view updates when you select clusters and while you draw a lasso, waveform split boxes or
  an Amplitude View threshold, with a second estimate for the spikes the cluster would keep.
  The threshold defaults to each cluster's lowest amplitude; `:mst` sets a known one.
- **Merge preview** (`P`, **Edit > Preview merge**): shows the selected clusters in every view
  as the cluster that merging them would create, until you press `P` again. The preview changes
  nothing and is not an undo step. A red status bar indicator and an overlay on the cluster
  tables show it is on; meanwhile the tables and every action but `P` and `G` (merge) are
  disabled.
- **Select > Cycle group filter** (`F`, and a button in the main toolbar): switches the Cluster
  View between all units, good units only, and unclassified units only. The button names the
  units shown.
- **Edit > Split good** (`Shift+K`, `:kg`) and **Edit > Split noise** (`Ctrl+K`, `:kn`) split
  the selected spikes like `K`, then label the new cluster(s) `good` (single unit) or `noise`.
  The split and the label are one undo step.
- **Edit > Noise rules** (`Shift+N`, `:nr`, and a button in the curation toolbar) opens a dialog
  that moves clusters to `noise` by `Amplitude` (below 10, above 50) or spike count (below 60).
  Each rule has a value, a below/above choice, a check box and a button that applies it alone;
  **Apply checked rules** applies the checked ones as one undo step. The choices are remembered
  between sessions. Clusters already good or mua are moved too; clusters without an `Amplitude`
  value are not. The commands `:na 10`, `:nh 50` and `:ns 60` apply one rule without the dialog.
- **Edit > Apply noise rules** (`Ctrl+Shift+N`) applies the rules checked in the **Noise rules**
  dialog, with the values last set there, without opening it.
- **Only clusters not predicted good**, a box in the **Noise rules** dialog, leaves out the clusters
  that the unit classifier predicts to be `good` (`pred` column) when rules are applied. It is off
  by default. See
  [Marking clusters as noise by rules](clustering.md#marking-clusters-as-noise-by-rules).
- The **Noise rules** dialog can also remove artifact spikes from clusters without classifying
  the clusters: the spikes more than 20 SD (by default) away from the mean waveform of their
  cluster move to one new `noise` cluster, and the trimmed clusters keep their group and labels.
  The rule applies to all clusters or to the selected ones, as one undo step, and `:nt 20` applies
  it without the dialog. See
  [Removing artifact spikes from clusters](clustering.md#removing-artifact-spikes-from-clusters).
- The rule that removes artifact spikes has two more criteria, each with a check box: **missing
  spike** (amplitude below 25 % of the mean waveform of the cluster) and **whole waveform**
  (distance to the cluster above a value), which find the noise waveforms and the slow deflections
  that the deviation at one sample misses. The distance is measured on the waveforms (RMS) or on
  the features saved by the sorter (PCA, without reading the raw data); the choice is in the
  dialog and in the menu of the Waveform View, under **Outlier distance**. `:nt 20` still uses
  the deviation alone.
- **Preview outliers** (`Shift+O`, a toolbar button, or the button of the Noise rules dialog)
  draws the spikes that the rule would take from the selected clusters in orange in every view,
  before anything changes. A small window shows the thresholds as sliders that move by dragging
  or with the mouse wheel, and `Shift`+wheel in the Waveform View moves the last one changed; the
  orange spikes follow at once. **Move to noise** (`Ctrl+Shift+O`) moves them to a new `noise`
  cluster as one undo step. See
  [Previewing outlier spikes](clustering.md#previewing-outlier-spikes).
- **Repeat until no outlier is left**, a box in the window of the outlier preview, looks for
  outliers again among the spikes that are left, with the mean waveform computed without those
  already found, until there are none. The spikes of all the passes are orange and move to noise
  together, as one undo step. The passes stop before more than half of a cluster would be moved.
  See [Repeating until no outlier is left](clustering.md#repeating-until-no-outlier-is-left).
- `Ctrl+Shift+O` (**Edit > Move outliers to noise**) also works without the outlier preview: it
  moves the outliers of the selected clusters to a new `noise` cluster at once, with the thresholds
  and the repeat choice last set. Clusters that would lose more than half of their spikes are left
  alone. See
  [Moving outliers without the preview](clustering.md#moving-outliers-without-the-preview).
- Optional unit classifier for the Template GUI (`phy[classifier]`, scikit-learn).
  `phy classifier-train` learns from curated datasets to suggest a `good`, `mua`
  or `noise` group for every cluster, from the template shape on the peak
  channel, the spatial footprint, the mean raw waveform when raw data are
  available, and amplitude and firing statistics. The Cluster View shows the
  suggestion and its confidence in the `pred` and `pred_conf` columns. A group
  changes only when you accept a suggestion: for the selected clusters
  (`alt+a`), or for every unsorted cluster above a confidence (`:a 0.95`), in
  which case the `bulk_accepted` label marks the group as unverified until you
  confirm or change it. Saving adds the dataset to the training data and trains
  the model again; corrected suggestions count double, unverified bulk
  acceptances are not used. `phy classifier-benchmark` measures the classifier
  on datasets held out from training, against the sorter's `KSLabel`,
  `phy classifier-report` writes that measurement and the training data as one
  HTML file of figures and tables, including the accuracy per dataset and the
  clusters on which the classifier disagrees most confidently with the saved
  group, and
  `phy classifier-status` describes the training data and the model. Without a
  trained model nothing changes. See
  [First-pass group suggestions](clustering.md#first-pass-group-suggestions).
- **Edit > Classifier suggestions > Retrain classifier** opens a dialog that tunes the unit
  classifier: the model and its parameters, the features, the balance of the groups, the weight of
  the corrections and the calibration of the confidence. **Test** compares settings on datasets held
  out from training, and **Train** trains the model with them, keeps them for the next trainings, and
  updates the suggestions of the open dataset. `phy classifier-benchmark` and
  `phy classifier-report` also measure the settings chosen there. See
  [Tuning and retraining](clustering.md#tuning-and-retraining).
- A second toolbar row holds the curation commands: Merge mode, Merge, Split,
  the Good, MUA, Noise and Unsorted groups, Label, Noise rules, Undo, Redo and Save. A group
  button moves the Cluster View selection; its arrow moves the Similarity View
  selection or every selected cluster instead. The first row gains buttons for
  the previous and next batch of similar clusters, deselecting similar
  clusters and selecting every good cluster, and captions naming the table its
  arrows move through; Cluster View navigation shows up and down arrows, like
  its keys. Every toolbar tooltip names the button's keyboard shortcuts, and
  follows a shortcut that a plugin rebinds. A window layout saved by an earlier
  phy keeps the new row below the first.
- The GUI title bar names the phy build: its version and, when phy runs from a
  Git checkout, the commit, the commit's date and time, and whether the
  checkout has uncommitted changes.
- Reclustering example actions for the Template GUI, using ISO-SPLIT or a
  Gaussian mixture on existing PC features.
- Install the legacy Kwik GUI dependencies with the optional `phy[kwik]`
  extra. The supported legacy environment uses Python 3.10 or 3.11 and NumPy
  1.23 without constraining regular Template GUI installations.
- Expose `--allow-python-execution` for trusted legacy `params.py` files in
  template, trace, waveform-extraction, and ALF-conversion commands when using
  phylib's new configuration API. Unsupported configurations are never retried
  automatically. Document version requirements and pickle cache migration;
  rejected pickle caches report their path and remain on disk. Trace-prefetch
  cleanup also tolerates docks already destroyed during GUI teardown.

- Cluster View shows how many clusters match the filter alongside the total.
- Select the preceding Similarity View batch with `Control+Shift+Space`, using
  the same saved batch size as `Control+Space`.
- Drag the blue reference row anywhere in Merge View while preserving its
  reference identity and color. Scientific views follow the reordered rows.

- Added session-only, opt-in background lookahead for TraceView and TraceImageView
  with supporting phylib readers. Explicit scrolling hints share the reader cache
  without enabling speculation during waveform reads. Added an accepted `closed`
  GUI event so cancelling a save prompt preserves navigation resources.

- Documented SpikeInterface JSON/Zarr recordings with current phylib source and
  added GUI integration coverage. Standalone TraceGUI accepts string paths and
  preserves every binary part listed in `params.py`, with clear errors for empty
  or unsupported inputs.

- Explain Linux OpenGL context lookup failures once instead of leaving only
  debug messages. Existing backend selection remains unchanged. Document a
  verified Chromebook workaround, add a matched `xcb-glx` diagnostic experiment,
  and check selection redraws without screenshot-triggered updates.

- Record phy/phylib versions, checkout revisions and UTC timestamps in `phy.log`
  at startup and in dataset-local `phy_curation_history.jsonl` after successful
  curation saves. `phy --version` now identifies the phy checkout itself.

- Added a standalone graphics diagnostic with embedded coding-agent instructions,
  selectable probes, synthetic selection tests and screenshots, crash/hang logs,
  and incremental workspaces for a shareable ZIP report. It runs against existing
  phy installations without requiring a new release. Frame history, exposure,
  context, and input traces distinguish rendering anomalies from invalid test
  conditions; controlled-fault tests validate these classifications.

- Jump to the next short-ISI spike pair in the Trace View with
  `Shift+Alt+PageDown`, using the first open Correlogram View's refractory period
  and all spikes from the first selected cluster.

- Right-clicking a correlogram transfers its row cluster between the primary and
  Similarity roles. This also works during Merge mode and proposition review;
  transferring the reference promotes the next staged cluster and retains the old
  reference in Similarity. Modified right-click is not a transfer alias.
- Split the lower-amplitude portion of one selected cluster directly from the
  Amplitude View: use `Alt`-right-drag to preview a threshold, then press `K`
  to commit an exact all-spike split. Individual waveform traces receive the
  same transient preview; **Control+right-click** or **View > Clear amplitude
  split threshold** clears it.
- Split one selected cluster with voltage/time boxes drawn on its individual
  waveforms in the Waveform View, like a window discriminator: `Alt`-left-drag
  draws, moves, or resizes a box on any displayed channel and `Alt`-right-click
  deletes it. A box applies to the channel with the most displayed waveforms
  passing through it, wherever they are drawn: over the plots of other channels
  when the waveforms are scaled up, or outside every plot when they are larger
  than the y axis set by the first selection shown. A box through no waveform
  applies to the channel whose zero line is nearest.
  Boxes have a white outline with a black border, visible over waveforms of any color.
  Waveforms passing through every box are previewed in orange as the
  boxes change, and `K` splits every matching spike of the cluster, not only the
  displayed ones. The split loads and filters waveforms only on the channels
  that have a box. When it takes more than a second, a progress dialog shows
  how many spikes have been tested, and **Cancel** stops it, leaving the
  cluster and the boxes unchanged. With a raw data filter added by a plugin,
  all displayed channels are loaded, because such a filter may combine
  channels. Set `WaveformView.split_box_modifier` to `Shift` or `Meta` in a
  plugin on Linux desktops where `Alt`+drag moves the window.
- Mean waveforms in the Waveform View (`M`) are drawn over an error band of the
  sampled waveforms, in a fainter shade of the cluster color. The band is
  chosen in the view menu (**Error band of the mean waveforms**) or with
  `E`/`Shift+E`: none, ±1 SD (default), ±1 SEM, the 95% confidence interval of
  the mean (Student's t), the 25th–75th or 5th–95th percentiles, or min–max.
  The choice is saved in the GUI state. When the mean waveforms set the y axis,
  it is scaled to fit the band; toggled from raw waveforms, they keep the raw
  waveforms' y axis, and changing the band keeps the current y axis. Set
  `WaveformView.error_band_alpha` in a plugin to change the band's opacity.
  Controllers give the bands as `error_bands`, computed by
  `phy.cluster.views.waveform_error_bands()`.
- A lasso in the Feature View or the Amplitude View is previewed in every view
  from its third point, and updated at each new point: the spikes of the
  selected clusters inside it are drawn in orange, over the others, in every
  subplot of the Feature View, in the Amplitude View, in the Waveform View
  (individual waveforms) and in the template feature and spike attribute views.
  Each view places the spikes it shows in the lasso by their features, or their
  times and amplitudes, so the views agree although they show different
  samples, and the orange spikes are those that `K` splits off. The Waveform
  View also draws, in the same orange, the waveforms of up to 1,000 spikes
  inside the lasso that it does not display, loaded in the background, so that
  a small lasso shows its waveforms although few of them are in the view's own
  sample. The preview ends with the lasso (`ctrl+right click`, a split, or
  another split selection). The Waveform View's split boxes are previewed in the
  same views:
  as the view counts the spikes of the cluster passing through every box, the
  other views draw the spikes it has found among those they show, and once the
  count ends, the orange spikes are those that `K` splits off, including spikes
  that the Waveform View does not display. The Feature View split now uses the
  subplot of the lasso's first point, which the preview uses too, even after an
  `alt+click` on another subplot.
- The Trace View previews the split selection too: the waveforms of the spikes
  in its interval that pass through the Waveform View's split boxes, or are
  inside the lasso of the Feature View or the Amplitude View, are drawn in
  orange over the traces, each marked by a faint orange band across every
  channel.
- **Help > Show shortcuts and commands** lists mouse gestures as well as
  actions: the lasso (`ctrl+left click`, `ctrl+right click`) in the Feature,
  Amplitude and spike attribute views, the Amplitude View's time selection
  (`alt+left click`) and split threshold (`alt+right drag`), and the Waveform
  View's split boxes (draw, move or resize, delete) with the configured
  modifier key, such as `alt+left drag`. Plugins can list their own with
  `Actions.add_mouse_gesture()`.
- Waveform View split boxes show how many spikes of the cluster they capture,
  and what proportion of the cluster that is, such as
  `412 of 5,310 spikes captured (7.8%)`. Shortly after the boxes last change,
  the view tests every spike in the background, as the split does, and draws
  the captured waveforms in orange in front of the displayed ones, so that captured
  spikes that are not displayed are visible too (at most 1,000, evenly spread).
  `K` then splits the counted spikes without testing them again, and boxes
  moved or added on the same channels are counted from the waveforms already
  loaded.
- Show the waveform of the point under the mouse cursor in a popup: the spike's
  waveform in the Amplitude View, on the best channels of its cluster, and the
  cluster's templates, or else its mean waveform, in the Cluster Scatter View.
  The popup is on by default in the Cluster Scatter View and off in the
  Amplitude View; **Toggle waveform on hover** in each view's menu switches it.
- Resting the mouse cursor on a spike in the Feature View highlights its
  waveform in white in the Waveform View, which names the spike and its cluster
  in its status bar. A spike the Waveform View does not display, such as a
  background spike, is loaded and drawn on every displayed channel. On by
  default; **Toggle highlight waveform on hover** in the Feature View's menu
  switches it.
- **View > Toggle highlight waveform on hover** in the Waveform View draws the
  individual waveform under the mouse cursor in white over the others, and the
  view's status bar names its spike and cluster. It finds the waveform on any
  channel, including where the plots of channels overlap and where waveforms are
  drawn outside their channel's plot.
- The spike under the mouse cursor in the Feature View is drawn as a larger
  white point in every subplot, and so is the spike of the waveform under the
  mouse cursor in the Waveform View (with **Toggle highlight waveform on hover**
  checked there), including spikes that the Feature View does not display.
- The Trace View emphasizes the spike under the mouse cursor in the Feature View
  or the Waveform View: its waveform is drawn in white over the raw traces, in
  front of a light band across every channel, and the status bar names the
  spike. When the waveform is off screen, whatever the pan and zoom of the time
  axis, the Trace View centers on it after the mouse rests on the spike for
  0.3 s; **Toggle go to hovered spike** in the Trace View's menu turns this off.
- **Toggle spike blocks** in the Trace View's menu, off by default, marks the
  spikes with a block in a dark shade of the color of their cluster behind the
  traces, instead of coloring their waveforms, so the raw traces stay visible.
- **Toggle zoom to hovered channels** in the Trace View's menu, off by default,
  keeps the current zoom and pans vertically to center the best channel of the
  selected clusters while the mouse is over the Waveform View or the Feature
  View, or of the cluster under the mouse cursor in the Cluster Scatter View.
  The previous position comes back when the mouse leaves.
- Display elapsed recording time in seconds, minutes, or hours in Amplitude
  and Firing Rate views. Choose the shared preference from **View > Recording
  time unit** and see open views update immediately. Axis labels use thousands
  separators and at most two decimal places.
- Stage and order manual merge candidates in the new **Merge View**. Press `V`
  to enter or cancel Merge mode, transfer candidates with
  right-click or drag-and-drop, and press `G` to merge every staged
  cluster plus the current Similarity View selection. Merge View opens below
  Cluster View and keeps one stable in-session dock identity, position, and
  size; proposition navigation updates that dock without moving neighboring
  views. The dimmed Cluster View remains scrollable. Scientific views follow Merge View order and then
  selected Similarity rows in visible table order. Cancellation restores the entry state, and
  undo restores the full pre-merge workspace. After a successful merge, Merge
  mode closes, the Cluster View filter clears without changing its sort, and the
  result becomes the sole visible Cluster View selection for quality assignment
  or explicit entry into another merge.
- Select and center an exact cluster ID by entering a bare integer in an enabled
  table filter and pressing Enter. Rearrange Cluster, Similarity, and Merge table
  columns by dragging their headers; each layout is persisted independently by
  column name, including across plugin-column changes.
- Review AIND/SpikeInterface format-version 2 merge propositions from
  dataset-local `curation.json` in a persistent **Merge Propositions** view.
  Its compact rows have no action buttons and carry stable source-order display
  labels (`P1`, `P2`, ...). The selection background marks the active review;
  foreground colors show completed/problem states while blue stays reserved for
  the merge reference cluster. Click a pending row to stage it in Merge View,
  while tooltips retain the full IDs, status, key, and reason.
  `Alt+Down`/`Alt+Up` navigate pending rows, `Alt+Backspace` rejects and advances,
  and `Alt+Shift+Backspace` resets a
  highlighted completed review. `G` accepts the ordinary merge, marks edited
  acceptance `accepted_modified`, and returns to Cluster View; `Alt+Down` or
  `Alt+Up` explicitly opens another pending proposition. Undo/redo restore exact
  proposition workspaces; stale
  overlapping proposals are never remapped, and decisions are atomically saved
  in `curation_review.json` without overwriting `curation.json`.

- Select the first eligible clusters in the Similarity View with
  `Control+Space`; repeat the shortcut to select successive batches. The
  default is 15 clusters; **Select > Select N Similar** changes the number
  and remembers it across sessions.
- Skip clusters labeled `noise` or `mua` during wizard navigation and batch
  similarity selection. **Select > Skip Noise and MUA** controls the behavior
  and remembers the preference across sessions.
- Primary channel similarity, the new Template GUI default, ranks nearby
  clusters by how alike their mean waveforms are on the two clusters' primary
  channels, in shape and size. It estimates waveforms from the templates and
  spike amplitudes, so it follows splits and merges and needs neither raw data
  nor `similar_templates.npy`. Choose between it, template, and peak channel
  similarity from **Select > Similarity metric**; the choice is remembered
  across sessions.
- Merge evidence similarity, a new choice in **Select > Similarity metric** of
  the Template GUI. It ranks candidates by the shape of their mean waveforms on
  all their channels, whatever their size, and compares the spike trains of the
  10 most similar. The Similarity View gains the columns `shape`, `size`, `ccg`
  (Kilosort 4's refractoriness ratio of the pair's cross-correlogram, in
  percent: near 0 for two parts of one neuron, near 100 for unrelated neurons)
  and `merged_contam` (the `ContamPct` the two clusters would have once
  merged). A candidate whose cross-correlogram clearly shows a different neuron
  ranks lower. Primary channel similarity remains the default. See
  [Cluster similarity](similarity.md#merge-evidence).
- A similarity function added by a plugin can fill Similarity View columns of
  its own: it returns `(cluster_id, score, values)` for each candidate, and the
  plugin names the columns in `controller.similarity_columns`. Functions that
  return `(cluster_id, score)` pairs work as before.
- Select every cluster that Cluster View shows with `Ctrl+A` (**Select > Select all**, and a
  button in the main toolbar), in table order. Clusters hidden by the Cluster View filter are
  left out, and the status bar reports how many.
- Select every cluster labeled `good` that Cluster View shows with `Shift+G`
  (**Select > Select all good**), in table order. Good clusters hidden by the
  Cluster View filter are left out, and the status bar reports how many.
- Select every cluster on shank 1 to 9 that Cluster View shows with `1` to `9`
  (**Select > Select shank**). The number is the one in the `sh` column. Clusters hidden by the
  Cluster View filter are left out, and the status bar reports how many.
- Add the next 1 to 9 clusters below the selected one in Cluster View to the selection with
  `Ctrl+1` to `Ctrl+9` (**Select > Select next**, and a button in the bar of Cluster View). With
  none selected, they select the first 1 to 9 clusters. Noise and MUA clusters are passed over
  while **Skip Noise and MUA** is checked. Moving these clusters to a group selects the next batch
  of the same size, until you select clusters in another way.
- Cluster View remembers a sort on several columns across sessions, such as
  descending spike count and then shank, not only the last column clicked.
  Click a header to sort by that column alone, and click it again to reverse
  the order. `Ctrl`+click (`Cmd`+click on macOS) another header to add it as
  the next tie-breaker, or to reverse it if it is already a sort key. With
  several sort keys, each sorted header shows its rank and direction, such as
  `n_spikes 1▼` and `sh 2▲`, and hovering over a header lists every key. The
  full sort also survives merges, splits, and new label columns, which
  previously reset it.
- Configure the total number of gray background points in the Amplitude View
  with `n_spikes_amplitudes_background` (10,000 by default).
- Waveform, Amplitude, and Correlogram views support optional fixed total spike
  budgets across multi-cluster selections. They use fixed per-cluster budgets
  by default so sampling accuracy does not decrease as selections grow.
- Configure per-cluster and optional shared spike budgets from **View
  settings** in the Waveform, Amplitude, and Correlogram view menus.
  Correlogram, Firing Rate, and ISI settings dialogs also expose their bin,
  window, range, and related display parameters.
- Hidden or inactive-tab Waveform, Amplitude, and Correlogram views defer
  selection plotting until they become visible, retaining only the latest
  selection.
- The Trace View and the Trace Image View order the channels shank by shank,
  each shank by depth, so the shanks of a multi-shank probe no longer
  interleave. **Channel order** in the view menu also offers ordering every
  channel by depth (the previous behavior) or keeping the original channel
  order of the data, and the choice is remembered across sessions.
- **Trace colors** in the Trace View menu colors the traces by depth (the
  default), by shank, by probe, in alternating shades of grey, or all grey or
  all white, and the choice is remembered across sessions.
- The Trace View groups the channels of each shank and probe: a label and a
  colored bar in the left margin mark each group, and the background of every
  other group is lighter. **Toggle show groups** in the view menu hides them.

### Fixed

- Choosing Save in the prompt shown when closing a GUI with unsaved changes now saves them. Nothing
  was written before. If the save fails, the GUI stays open.
- Choosing Cancel in that prompt leaves a GUI that still works. Before, later actions and saves did
  nothing, and the next close lost the changes without asking.
- Closing a GUI no longer disconnects the event handlers of other GUIs and plugins in the same
  process, and callbacks of the `closed` event now run. The new `close_accepted` event is emitted
  once no `close` callback has refused the closure, before the GUI state is saved, and `close_view`
  is now also emitted for every view of a GUI that is closed.
- `phy db-browse` no longer writes the log of a dataset into the `phy.log` of the datasets opened
  before it.
- Closing the GUI while units are being matched with another session no longer crashes phy. The
  matching is stopped first.
- Closing the GUI stops the count of the spikes captured by the split boxes of the Waveform View,
  which went on reading the dataset.
- Closed views no longer leave event handlers behind.
- Saved labels and groups are no longer replaced at the next start by another CSV or TSV file of
  the dataset with a column of the same name, such as a backup or a file with several metrics:
  `cluster_<field>.tsv` always wins for its field, and a warning names the files whose values are
  ignored. The computed columns of a copy of `cluster_info.tsv` are no longer read as labels.
- A failed save, for example while a label file is open in a spreadsheet on Windows, is now
  reported in a dialog. `spike_clusters.npy` and the label files then keep their previous contents
  together, and the session stays marked as unsaved.
- A dataset whose `curation.json` or `curation_review.json` cannot be read opens without Merge
  Propositions instead of not opening, and `curation_review.json` keeps the usual file permissions,
  so that other users of a shared dataset can read it.
- A per-cluster spike limit turned off in the **View settings** of a view, and the raw data filter
  chosen with `Alt+R`, are restored in the next session.
- The cached computations of a dataset are deleted when `params.py`, the raw data or a NumPy file
  of the dataset, such as `channel_shanks.npy`, has changed. The caches made by earlier versions
  are rebuilt once.
- The Feature View follows `n_spikes_features` and `n_spikes_features_background` for clusters that
  were already shown, without `--clear-cache`.
- Opening a Kilosort 4 dataset no longer runs the code that the pickle in `ops.npy` can contain.
- Saving no longer stops at a label that cannot be written to a file, for example because Windows
  does not allow its name in a file name: everything else is saved, and a message names the label.
- Right-clicking a Cluster View row that is not among the similar clusters, or removing such a
  cluster from Merge View, gives it a row in the Similarity View. Previously it was selected
  without being shown there, the next click in the Similarity View failed, and `G` merged the
  former pair.
- A cluster that a table filter hides after its group changes, for example with **Accept
  predictions**, **Unclassify all** or a split to noise, stays selected, as the views show it.
  Previously it left the selection silently while the views still showed it, and clicks in a
  filtered Similarity View could stop working.
- Moving a cluster to a group under a filter that then hides it, such as *Unclassified only*,
  selects the next cluster below it, in the Cluster View and in the Similarity View. Previously the
  selection jumped to the first row of the table.
- Adding a label with a new name, or accepting predictions for the first time, keeps the selection.
  Previously the clusters selected at the end of the last session were selected again, and the next
  action applied to them.
- The names `id`, `similarity` and `is_masked` are rejected for labels, and a saved label named
  `id` is ignored. Previously `:l id 5` removed the ids of all clusters from the Cluster View, and
  the dataset could not be opened again after a save.
- Labels whose name is a part of `next_cluster`, such as `x`, `n` or `cluster`, are saved.
  Previously they were dropped without a message.
- When `curation.json` changes while the dataset is open, a save is recorded in the curation
  history and journal, and phy says that only the merge proposition reviews are not saved.
  Previously the clusters were written but the save was reported as failed and never recorded.
- Moving all the spikes of a selected cluster to noise, for example with the spike cleanup, takes
  the cluster out of the selection. Previously views failed to draw the cluster that no longer
  existed.
- Undoing or redoing the review of a merge proposition after a save enables **Save** again.
- The Merge Propositions view no longer shows a proposition as being reviewed after Merge mode is
  left or the last proposition is rejected.
- When a selected cluster is deleted by moving all its spikes to noise, or by an undo, the views no
  longer keep showing it.
- Fixed wrong merges after a dataset was sorted again in the same directory: the spikes of each
  cluster cached in `.phy` are checked against `spike_clusters.npy` and recomputed if they do not
  match. Opening such a dataset no longer fails when the new sorting has more clusters.
- Fixed undo and redo after a view or a cache file fails during a merge, split, move or label: the
  action stays in the undo history, so **Ctrl+Z** undoes it and not an earlier one.
- Reduced the memory that phy keeps for each merge, split, undo and redo of large clusters, and the
  time that they take.
- Fixed a new cluster taking the group or label of an old row with its id in `cluster_group.tsv` or
  another label file, instead of those of the clusters that it comes from.
- Fixed the number of spikes, firing rate and correlograms of a cluster merged with a repeated id,
  such as `:g 30,20,30`, or split with spikes selected in two views.
- The curation journal records the clusters staged in the Merge View, with their values in the
  cluster table.
- Fixed the start of a session missing from the curation journal when the session before it was
  killed while writing.
- A merge, split or label change is now completed, with a warning in the log, when phy cannot save
  the new cluster id in the `.phy` directory, for example because another program locks the file.
  Before, the Cluster View kept the old clusters, and showed them twice after an undo.
- A label value typed in **Edit > Label** or with `:l` is stored as you typed it, spaces, dashes
  and commas included: `layer 2-3`, `session 2024-06` and `celltype pv,sst` were saved as lists,
  and `007` as 7.
- Negative numbers, such as `-1`, and words with a dash can be typed in every dialog and snippet.
  Previously they raised an error.
- Filter expressions with spaces and quotes, such as `group == 'good'`, work in **Select > Filter**
  and in the `:f` snippet.
- The filter of the cluster tables no longer shows the clusters without a value for `<`, `<=`, `>`
  and `>=`, so **Select all** does not select them either. Negative numbers such as `depth > -100`,
  and expressions that start with `!`, are accepted, and the status bar reports an invalid
  expression.
- The settings of a view for a dataset, such as the bin size of the Correlogram View, are kept when
  you close a session that does not show this view.
- The detection thresholds of the Missed Spikes View are restored when you open a dataset again.
- A spike limit that you disable in the view settings stays disabled in the next session.
- Leaving the snippet mode no longer enables the actions that were unavailable, for example in the
  merge preview. A snippet does not run an unavailable action, and the snippet of an option toggles
  it, with its menu item and button.
- Selecting all clusters, and scrolling the table afterwards, is several times faster with
  thousands of clusters.
- The mouse cursor no longer stays a wait cursor after an action fails.
- An amplitude split threshold, or a lasso in a view that is hidden or behind another tab, belongs
  to the clusters it was drawn on: it is cleared when you select other clusters. `K` could split
  the newly selected cluster by a threshold or a lasso drawn on the previous one. A lasso in a
  visible view still stays, and previews the spikes of the new clusters.
- The Raster, Template, Unit Map and other views of all clusters color the selected clusters like
  the other views after a cluster is deselected, in Merge mode, and while the mouse rests on a cell
  of the Similarity Matrix View.
- The Waveform View no longer keeps a wrong or undefined y axis after a cluster without any
  waveform, which drew the next clusters far too tall or stopped every view from following the
  selection. It shows no waveform for such a cluster, instead of those of the previous one.
- A view that cannot load or plot the selected clusters says so in its status bar and in the log,
  and no longer shows the previous clusters in their place.
- The color scheme of the Raster, Template, Trace and Cluster Scatter views is restored in the next
  session. Without a saved one, the Template GUI starts with `firing_rate` in the Cluster Scatter
  View and `depth` in the Trace View.
- Choosing a color scheme in the **Change color scheme** submenu keeps the colors of the selected
  clusters in the Cluster Scatter, Unit Map and Cell Type Scatter views.
- The Amplitude View with feature amplitudes shows each selected cluster in its own color when no
  other cluster is on the channel. The first cluster was drawn as gray background, and the preview
  of a lasso left its spikes out.
- A view floating outside the main window is still floating in the next session.
- A hidden Amplitude View forgets its split threshold and its lasso at any new selection, also of
  the same clusters, and any hidden view forgets its lasso when the order of the selected clusters
  changes: the split action (`K`) could apply what was drawn on one channel, or on one pair of
  axes, to another.
- **Raster View**: after a filter, a merge or a split, the rows are drawn with the current number
  of clusters instead of the previous one, and `Ctrl+click` selects the cluster that is drawn under
  the mouse cursor. Plotting thousands of rows is also faster.
- **Waveform View**: `Ctrl+click`, and a click with a number key, select the channel drawn under
  the mouse cursor when the probe is extended or shrunk (`probe_scaling`), instead of a neighboring
  channel.
- **Separability View**: the status bar and the highlighted cluster are those of the histogram bar
  under the mouse cursor. The position of the bars was computed differently from how they are
  drawn.
- A quick drag, for example to pan or zoom the Cluster Scatter View, is not taken for a click
  anymore, and does not change the selected clusters.
- The memory of the graphics card does not grow with every selection: the vertex buffers of the
  previous data are deleted when a view is drawn with new data.
- The ticks of the axes stay right for the current zoom level and window size when other clusters
  are selected. They were those of the view without zoom, so that few or none were visible when
  zoomed in.
- Text in the views may have characters that their font does not have, such as `µ`: they are shown
  as `?`. Choosing a cluster field with such a name as an axis of the Cluster Scatter View raised
  an error, then and at every later update.
- Filtering the Cluster View during a merge preview no longer fails: the clusters that the preview
  hides keep their values, and their place in the Cluster Scatter View and the other views of all
  clusters.
- A view added from the View menu shows the clusters selected in both the Cluster View and the
  Similarity View, in the same colors as the other views, or the merged cluster during a merge
  preview. It showed the Cluster View selection only, and could fail during a merge preview.
- The Template View draws the template of most spikes of a merged cluster, instead of the template
  with the lowest number, which could be a flat line.
- In the Trace View, `Ctrl+drag` around a spike on the best channel of its cluster selects this
  cluster, and hovering or clicking overlapping spikes picks the cluster that is larger on the
  channel: the amplitudes of a cluster were attributed to the wrong channels.
- The Template Feature View works on datasets without PC features (`pc_features.npy`), and on those
  whose template features cover some of the spikes only.
- `phy trace-gui` opens a raw data file without `--offset`, as documented.
- `phy trace-gui --fortran` stops with an error instead of showing scrambled traces: raw data files
  in Fortran order are not supported.
- The Trace View and the Trace Image View bound their time interval to about 16 million values
  (samples times channels, 1.4 s of a 384-channel recording at 30 kHz) and to at least 20 samples:
  widening no longer loads the whole recording, and after narrowing, widen and scroll still move.
- Next and previous spike in the Trace View no longer skip spikes or stay on the same one,
  including at the start and end of the recording.
- `Ctrl+click` beside a spike in the Trace View no longer picks a spike of an earlier selection.
- The Raster View no longer recolors every spike several times when the selected colors have not
  changed.
- The Cluster Scatter View keeps the filter of the cluster view after a merge, split or undo.
- A click in the Unit Map and the Cluster Scatter View selects the marker under the cursor, the one
  that the status bar names.
- The Feature View no longer mislabels or hides a cluster when an earlier selected cluster has no
  features.
- Show the range of the ISI View in milliseconds in its settings dialog and prompts. The dialog
  showed seconds labelled as ms, so that pressing OK divided the range by 1000.
- Give the y axis of the ISI and Firing Rate views the scale of the lowest histogram, which it is
  next to, when several clusters are selected. It had the scale of the tallest one.
- Keep the whole recording in the Firing Rate View when scaling up: a recording longer than 1000 s
  was cut to 1000 s. **Reset the scale** now restores the whole recording in the Firing Rate View,
  50 ms in the ISI View, and the default window in the Correlogram View, where it did nothing.
- Draw the refractory period lines of the Correlogram View at the refractory period. They enclosed
  one bin too many on each side, and were no longer symmetric after most changes of the window or
  bin size.
- Round the bins of the Correlogram View to a whole number of samples, at least one, and show the
  size used in the status bar. With a calibrated sample rate the bins were shorter than shown and
  the baseline too high, and a bin shorter than one sample stopped the view from updating, also in
  later sessions.
- Preview an amplitude threshold in the Separability and Missed Spikes views with the feature
  amplitudes of the selected channel and component, not those of the previous one.
- Restore the detection thresholds of the Missed Spikes View when a dataset is opened again.
- Update the feature amplitudes of the Missed Spikes View after a click on a channel or component
  in the Feature View.
- Draw the clusters of one channel side by side in the Probe View on probes with a single column of
  sites, instead of on top of each other.
- **Spike cleanup**: a pair of clusters that you check or uncheck keeps your choice when another
  cluster changes, such as after a label, an undo or a move of other spikes. Before, any change
  checked the pair again, and **Move to noise** took the spikes that you had left out.
- **Spike cleanup**: with 11 or 12 selected clusters, every pair compared has a row in the table.
  Before, the last pairs were not listed, but their duplicates were moved.
- **Spike cleanup**: of several close spikes in one cluster, a later one is no longer moved to
  noise when the first one is itself moved as a duplicate of another cluster's spike and no spike
  that stays is within the window.
- A view added while the spike cleanup or the outlier preview is on draws the orange spikes like
  the other views.
- **PCA distance of outlier spikes**: a spike whose features were saved on only some of the
  channels of its cluster is compared on these channels alone. Before, its distance was too large
  when the features of the channels vary together, so low thresholds took many ordinary spikes.
- The **Spike cleanup** panel and its documentation name the `amp` column, the one that chooses the
  cluster that loses its duplicates, instead of `Amplitude`.
- Unit matching finds the matching units when the probe shift between the sessions falls between
  recording sites. Before, no channel and no unit was matched for about a third of the shifts on a
  Neuropixels 1.0 layout.
- Unit matching no longer drops a near-perfect match in favor of two pairs just above the score
  threshold.
- The autocorrelogram component of the unit matching score no longer makes unrelated units with
  flat autocorrelograms look alike.
- `phy match-units`, the Unit Match view, `phy curation-replay` and the training of the unit
  classifier no longer create `spike_clusters.npy` or change `templates.npy` in the datasets that
  they read, and they work with read-only files. Unit matching says when the templates of a session
  cannot be read, instead of reporting that no unit is labelled good.
- Changing an option of the Unit Match view while a matching is running runs it again when it ends,
  and the text above the table describes the units that were matched.
- The `rp` and `rp_cont` columns use the firing rate around the spikes of a cluster, from the pairs
  of spikes 1 to 2 s apart, instead of its mean rate between the first and last spikes. A unit that
  is silent or fires less during part of the recording is no longer shown as contaminated for that
  reason, and a cluster of a few spikes within milliseconds is `few spikes` instead of `pass`.
  Cached values are computed again.
- Fix a unit classifier suggestion staying empty after undoing a merge or split made before the
  suggestion was computed.
- Fix a save made before all suggestions were computed, or after they failed, removing clusters
  from the dataset's training data.
- Fix the training that follows a save being lost when phy is closed: phy now waits for it before
  exiting, and trains an out-of-date model again when a dataset is opened.
- Fix the unit classifier's background training writing to the status bar from another thread.
- `phy classifier-train` no longer lets an uncurated copy of a dataset replace the curated one
  named in the same run, and keeps the corrections recorded by curation sessions.
- Fix the classifier's macro-F1 counting a group that is absent from the data as zero.
- The `KSLabel` baseline of the classifier no longer includes merged or split clusters, whose label
  phy computes.
- Fix the classifier report saying that corrections weigh double whatever the configured weight.
- `phy curation-replay` no longer treats a saved action as undone when its undo came after the last
  save.
- `phy curation-replay` no longer sets aside earlier sessions as those of a dataset sorted again
  when phy gives again the id of a cluster that was undone or not saved, as after `--clear-cache`.
- `phy curation-replay` leaves out the sessions of other datasets that an earlier version of phy
  wrote to the `phy.log` of a dataset, as `phy db-browse` did.
- `phy curation-benchmark` credits the proposal of a merge whose result was cleaned afterwards,
  which the recall of the merges counted as missed.
- The curation journal keeps the sorter's `KSLabel` of the clusters that a session merges or
  splits, so that the `ks-label` baseline of `phy curation-benchmark` has a proposal for them. The
  replay and the benchmark say for how many clusters the label is not known.
- `phy curation-benchmark` scores only the datasets of the last `phy curation-replay`, and no
  longer fails when its own report or proposals were written in the replay directory. The
  `similarity` and `amplitude-dip` baselines leave out a dataset that was sorted again or moved
  since the replay.
- With `--group-by`, the `classifier` baseline of `phy curation-benchmark` also holds out the
  recordings of the same animal that are in the training data but not in the replay set.
- Fix a save in a sort opened with `phy db-browse` failing on Windows while the files of the save
  before were still being read for the lab database.
- Fix saves going unrecorded in the lab database while the curation journal kept growing.
- Fix the sort browser showing a folder that was sorted again as `Curated` because of saves made in
  the sort it replaced.
- A save whose files cannot be read for the lab database is now tried again and kept to be sent
  later, instead of being dropped.
- Fix a `curation.json` replaced while a dataset was being opened going unnoticed when its reviews
  were saved.
- Fix **Preview merge** failing when the Raster View or Template View colors clusters by `depth` or
  `firing_rate`.
- Fix `make publish-pypi` uploading earlier builds left in `dist/`, and printing the publish token
  when publishing to PyPI or TestPyPI.
- Fix the action example plugin failing at startup; a plugin that fails while the GUI opens no
  longer stops the other plugins from setting up, and its traceback is logged.
- Fix the default `phy_config.py` being unreadable when the home directory has non-ASCII characters
  or an apostrophe. Delete a broken file to have it created again.
- Fix `--pdb` crashing at startup with IPython 9.
- Fix the OpenGL view and cluster statistics example plugins failing when used.
- Fix phy failing to open a dataset after it was interrupted while writing its cache.
- Limit the function cache of a dataset in `.phy` to 2 GB, removing the least recently used
  results.
- Fix `tools/Run-Tests.ps1` deleting other `.log` files in `-LogDir`, leaving environment variables
  set in the PowerShell session, and misreading test paths and `-k` expressions.
- Fix `pytest --repeat` running the methods of `TestCase` classes only once.
- Fix the graphics diagnostic leaving home directory paths in its report on Windows.
- Fix the documentation generators failing on Windows with a non-UTF-8 locale, and their output
  depending on `QT_QPA_PLATFORM`.
- The text of the Missed Spikes and Separability Views no longer covers their histograms. It is
  smaller, has its own space above each histogram, and is shortened to the main numbers where the
  subplots are small; enlarge the view to see all of it. The numbers of the axes are below the last
  histogram and on the right of the histograms instead of over them, also in the ISI and Firing Rate
  Views. The axis labels of the Cluster Scatter, Cell Type Scatter and Unit Map Views are smaller,
  drawn under the markers, and no longer cut.
- The time axis of the Feature View shows the time of each spike. For a cluster with more spikes than
  the view displays (2,500 by default), a point had the feature of one spike and the time of another.
  This also misplaced the lasso preview, the k-means seeds and the spike under the mouse cursor in
  the subplots with time; a split with the lasso was right.
- **Preview merge** no longer fails with an error when **Toggle show primary channel** is on in the
  Waveform View, nor when a Waveform View is hidden behind another tab.
- The title bar of every view shows the name of the view again. It had no width since docks can be
  made narrower.
- **Toggle mean waveforms** in the menu of the Waveform View is checked whenever the mean waveforms
  are shown, also after `W` or `Shift+W`, and **Toggle normalization** in the menu of the
  Correlogram View starts with the saved setting.
- A trace GUI that was closed no longer reacts to the selections made in another GUI of the same
  Python session. It read its closed recording, which raised errors or crashed Python.
- Python no longer crashes when a closed OpenGL canvas is deleted while another one is drawn. This
  could happen in scripts and plugins with canvases of their own.
- The keyboard shortcuts and snippets of a view work again after you close the view and add it
  back. The closed view kept its shortcuts, so the new view did not react to them.
- The Feature and Amplitude Views use the actual channels of the features exported by
  Kilosort 4.1.7. When the spikes of a detection template are in several clusters, Kilosort
  writes the wrong channels in `pc_feature_ind.npy` for some of the features, and replaces
  others by zeros. phy finds the actual channels from the files of the dataset, which it does
  not change; the log tells how many spikes are concerned. Features that Kilosort replaced by
  zeros cannot be recovered. Lasso and threshold splits on features, and the example
  recluster plugin, use the actual channels too.
- The Feature and Amplitude Views no longer draw on the zero lines the spikes that have no
  features on a channel. These spikes are not drawn, and a lasso or an amplitude threshold
  does not take them. By default, both views start with the best channels on which most
  spikes of the cluster have features.
- With several clusters selected, the Feature View shows the features of each cluster on the
  displayed channels, also when they are not among the best channels of the cluster. It used
  to draw such a cluster on the zero lines.
- The default colors of the Trace View traces follow the depth of the channels.
  The gradient used to follow the channel index, between two dark colors that
  were hard to tell apart, so it did not show depth unless the channels were
  stored in depth order.
- Views keep the widths and heights you gave them from one session to the next
  when the window was maximized or full screen. phy restored the view layout
  before the window had its full size, so the views came back squeezed and then
  stretched out of proportion, differently in each session. A layout saved by
  an earlier phy is restored correctly too.
- Splitting spikes from several clusters at once no longer mixes their groups and labels. What is
  left of each cluster keeps its own; every new cluster used to get those of one of the clusters,
  so that an unsorted or `mua` cluster could become `good`.
- A cluster made by a merge or a split keeps the group and labels it inherited
  from its parents when a later label change is undone. Undo used to rebuild the
  labels without the inherited values, so the new cluster silently became
  unsorted and was saved that way.
- Undoing a merge or a split no longer gives the restored clusters the group or
  labels of the cluster that the undo removes. Undoing the merge of a `good` and
  an unsorted cluster used to leave both marked `good`.
- `Control+Alt+Space` resets the wizard to the first cluster, as the shortcut
  reference has long said; no action had that shortcut.
- Cluster View and Similarity View scroll to keep the selected row in view
  whenever it moves: after a wizard step, labelling, undo or redo, a split, or a
  sort, and when a new label or value moves the selected row in a sorted table.
  Updates that leave the selected row where it was do not scroll, so a table you
  scrolled away from stays where you put it.
- Merging or splitting clusters no longer reorders Cluster View rows that tie on
  every sort column, such as clusters on one channel sorted by channel. Rows
  keep the order they were shown in, and a new cluster that ties with a cluster
  it replaces takes that cluster's place.
- Clusters created by splits and merges no longer show a parent's Kilosort
  `ContamPct`, `KSLabel`, or `Amplitude`. phy computes these columns from the new
  cluster's spikes with Kilosort's definitions, after checking that they
  reproduce the sorter's values on the sorter's clusters. For `KSLabel`, phy
  uses the Kilosort `acg_threshold` that reproduces the sorter's labels:
  `kilosort_acg_threshold` (0.2 by default) or 0.1, the value in the Kilosort 4
  paper. Saving writes the recomputed values to the `cluster_*.tsv` files, and
  values copied by earlier versions are replaced. When phy cannot reproduce a
  column, as for Kilosort 2.5's `KSLabel`, new clusters have an empty cell, and
  clusters loaded with the dataset keep the value they have on disk until a
  split or a merge changes them. phy keeps the outcome of this check in the
  dataset's `.phy` folder, and checks again when the sorter's values change.
- Peak channel similarity, and the example mean-waveform similarity plugin,
  list clusters created after a cluster was first compared. Previously they
  reused the cached list.
- `Space` selects the next similar cluster again after an action that changed
  nothing: a split without selected spikes or with a rejected selection, an
  undo or redo with nothing left to undo or redo, the `:s` and `:f` snippets,
  `Home`, `End`, or `V` pressed with no cluster selected. Previously `Space`
  did nothing until another action completed.
- An action started while a merge, split, undo or redo is still updating the
  views, such as `Ctrl+Z` pressed right after `G` with the Raster or Template
  View open, no longer makes the first action complete twice. Previously the
  first action's follow-up also ran with the second action's change, which
  could select the wrong clusters or stop the second action halfway with an
  error.
- A split request when no open view can select spikes reports that no spikes
  are selected instead of raising an error.
- Labeling a computed Cluster View column, such as `:l KSLabel good` or
  `:l amp 10`, is rejected with a status bar message. Previously the label
  emptied that column for every other cluster, and a label on a Kilosort
  metric column was not saved.
- Sorting a Cluster View or Similarity View column that contains NaN values
  orders the other rows correctly. NaN cells sort with the empty cells;
  previously rows on either side of a NaN could stay out of order.
- Use the system font when a bundled font cannot load, and readable text for
  dock buttons whose icon glyph is unavailable.

- Require PyQt5-sip 12.20.1 or later to avoid native shutdown crashes when
  Qt cleanup callbacks create or destroy wrapped objects.

- Settle pending table selections before curation actions and discard obsolete
  candidate updates after reference changes. Moving the final selected cluster
  to a quality group clears Similarity View before subsequent batch selection.
- Keep correlogram chance baselines visible when they exceed histogram counts.

- Clean up synthetic scene windows before the graphics diagnostic exits, including
  failed probes, instead of leaving native Qt window destruction to interpreter shutdown.

- Fit the Amplitude View to every finite displayed amplitude of the selected
  clusters, with padding, instead of clipping the outer percentiles. Background
  outliers no longer compress selected traces; existing spike budgets still apply.
- `feature` amplitudes in the Amplitude View start on the peak channel of each
  new cluster selection. A channel picked with Control+click in the Waveform
  View, or a dimension picked with Alt+click in the Feature View, used to stay
  in use for every later cluster. A cluster with no PC features on that channel,
  such as a Kilosort cluster on a distant channel, then showed a flat line at
  zero.

- Order Trace Image View channels by their physical positions, matching Trace View
  even when the recording stores channels in a different order.
- Treat a spike gap exactly at the Correlogram View's refractory threshold as
  non-qualifying when navigating short ISIs, even if millisecond-to-sample
  conversion rounds the threshold slightly upward.
- Allow narrow dock layouts in Merge mode, hide the non-functional Merge View
  sort indicator, and keep long cluster IDs visible in Correlogram View as the
  view is resized.
- Opening and closing Merge View no longer resizes the other views. It takes
  height only from the views in its own column and gives exactly that height
  back when it closes. Previously it could widen the Cluster View column and
  shrink every other view, leave the column's views at different heights, and
  undo a column width you had set while it was hidden; the layout saved on exit
  kept these changes. Plugins can add a view below another one in the same way
  with `gui.add_view(view, below=other_view)`.
- Keep merge proposition review and batch Similarity selection consistent after
  failed actions, undo/redo, NumPy-backed cluster IDs, and rapid
  `Control+Space` input.
- Load and display stored spike-waveform subsets when waveform templates are absent, and derive
  cluster-specific channel rankings from those waveforms so Waveform and Probe views do not fall
  back to channel zero.
- Keep the Merge Propositions table layout and scroll state stable while moving
  between pending propositions instead of rebuilding the full queue.
- Release GUI, Supervisor, table, dock, and curation event callbacks when a
  dataset window closes, preventing retained Qt widgets and intermittent
  process crashes during shutdown.
- Closing the Merge View now restores staged clusters to their original
  Cluster and Similarity View rows, selections, and table positions. Reopening
  reveals the same dock at its prior docked extent or floating geometry.
- Show the active sort column and direction in Cluster and Similarity View
  headers.
- Dragging Merge View rows now shows the cluster ID preview, insertion boundary,
  edge autoscroll, and a row-wide hover cue without changing the order until
  the drop completes.
- Show an unsaved-changes marker in the window title, enable the Save action
  only when curation changes are pending, and confirm successful saves in the
  status bar.
- Rename the Help shortcut reference action to **Show shortcuts and commands**
  and show Enter/Escape guidance when the `:` command prompt is active. The
  shortcut now opens an in-GUI searchable reference, including plugin actions.
- Pressing `:` repeatedly no longer leaves the command prompt visible after
  Escape closes it.
- Keep the disabled Cluster View overlay fixed while scrolling in Merge mode,
  increase its dimming, and make native table rows initiate drag-and-drop.
- Display Firing Rate View values in spikes per second instead of normalized
  probability density, with the configured bin count matching the rendered bins.
- Start the GUI with released phylib versions that do not yet expose the
  disjoint-spike selection optimization hint.
- Keep dataset-local view settings isolated from global GUI state. In
  particular, a Firing Rate time range saved or leaked from another recording
  no longer clips spikes in a fresh dataset.
- Cluster and Similarity View filters only take keyboard focus after an
  explicit click, including when a table is first shown or refreshed. Their
  native double-click text selection remains editable. Enter, Escape, and
  outside clicks release filter focus so global shortcuts resume.
- Display metadata columns containing multiple values in the Cluster and
  Similarity Views instead of leaving their cells blank.
- Rescale the Waveform View y axis when switching to or from templates.
  Templates are no longer drawn as flat lines after switching away from raw
  waveforms, and raw waveforms no longer overflow their box after switching
  back. Raw and mean waveforms are in the same units, so toggling between them
  (`M`) keeps the y axis and the two can be compared at the same scale.
- Sort text columns holding numbers, such as the channel column `ch`, by
  numeric value in the Cluster and Similarity Views. Channel 2 no longer
  appears after channel 10.

### Changed

- `Esc` clears what is drawn in the views to split clusters: lassos, waveform boxes, the amplitude
  threshold and the k-means seeds. It also leaves the outlier preview and the spike cleanup. It
  clears the Cluster View filter, as before, only when there is nothing else to clear. The buttons
  of the k-means seeds are now the first ones in the button bar of the Feature View, with
  **Clear k-means seeds** next to **Place k-means seeds**, so that a narrow view shows them. See
  [Splitting clusters](clustering.md#splitting-clusters).
- **Shorter view menus**: the items of the **Change color scheme**, **Change x_axis**, **Change
  y_axis**, **Change size** and **Change amplitudes type** submenus show only the choice, such as
  **Depth** instead of **Change color scheme to depth**. Their names and snippets are the same.
- The Waveform View draws highlighted waveforms in front of the others, those of all the selected
  clusters included: the outliers of the outlier preview, the spikes inside a lasso, those passing
  through the split boxes, and those below the split threshold of the Amplitude View. The usual
  waveforms used to cover them. The outlier preview also draws the waveforms of all the outliers,
  up to 10,000 instead of 1,000 that the view does not display, in full orange instead of
  translucent orange, and its window tells when there are more.
- Tooltips are written in plainer words, and long ones are wrapped instead of running across the
  screen. The buttons of a view's title bar say what they do instead of showing an internal name
  such as `view_menu`, and `add_button()` and `add_checkbox()` of a dock widget take a `tooltip`.
- The Waveform View displays up to 32 selected clusters instead of 8.
- The Template GUI ranks similar clusters by primary channel similarity instead
  of template similarity. Restore template similarity from **Select > Similarity
  metric**.
- The `amp` column follows splits and merges. Each template's amplitude is
  scaled by the relative amplitude of the cluster's spikes from that template,
  then averaged over the spikes. Previously, both halves of a split showed the
  parent's amplitude, and a merged cluster showed its largest template's.
  Clusters the sorter made keep their value.
- Remove `pip` and `setuptools` from runtime dependencies; the embedded console
  continues to receive `ipykernel` through `qtconsole`.

- Load cluster-label columns in one silent bulk operation, avoiding duplicate
  metadata assignment and thousands of unnecessary undo-event scans at startup.

- Put content-specific actions first in every view menu, followed by a
  consistent Auto-update, Screenshot, and Close utility footer.

- Move Trace View scale shortcuts from `Alt+Up`/`Alt+Down` to
  `Control+Alt+Up`/`Control+Alt+Down`, leaving `Alt+Up`/`Alt+Down` available for
  Merge Propositions navigation.

- Group cluster traversal commands under **Select > Navigation**.

- Group available views under **View > Add view** and keep global view options
  separate from view creation.

- The first, blue Cluster View selection is now the explicit Similarity
  reference. In Normal mode, scientific views follow the selected Cluster and
  Similarity rows in visible table order; sorting or filtering either table
  updates that presentation without recoloring existing selections. Color
  assignment now follows explicit selection intent: ordinary clicks and
  `Space`/`Shift+Space` replace the Similarity candidate and reuse the first
  candidate color, so a lone candidate remains red; Control/Shift
  multi-selection preserves existing colors and reserves a toggled-off row's
  color for reselection; Backspace releases Normal-mode candidate reservations.
  Choosing a new reference starts a new color session. In Merge mode, explicit
  Merge View order takes precedence and all existing colors remain fixed for
  the entire session. Normal-mode cross-role mouse transfers and
  cross-correlogram promotion have been removed in favor of the Merge workspace.
- Undo and redo restore the complete selection context around merge, split,
  and metadata actions; redo also preserves selection-only exploration made
  after the original action.
- Merge and assignment operations update the small cluster-ID collection
  incrementally instead of rescanning every spike.
- Merges gather their spikes from the maintained per-cluster arrays while
  preserving the previous globally sorted spike order. Code that directly
  mutates the exposed `spike_clusters` array must explicitly rebuild the
  clustering indexes before invoking an operation.
- Native tables establish their fixed row height from the first populated
  payload instead of measuring every row after each update.
- Native tables retain column widths established by their first populated
  payload instead of rescanning all cells after later updates. Exceptionally
  long replacement values may therefore be clipped.
- Merge-related Cluster and Similarity View mutations batch expensive column
  and row fitting until the complete table update is applied.
- Views with a cluster-display limit now show the first eligible clusters in
  the current selection instead of retaining stale view contents. The
  Correlogram View displays at most 20 selected clusters by default.
- Row actions preserve the intended Cluster View and Similarity View
  selections.
- `Control`-left-click consistently adds or removes a row from the selection
  in its current Cluster or Similarity View.
- On macOS, the `Control+Space` batch-selection shortcut uses the physical
  Control key rather than Command.
- Cluster and Similarity View selections use a shorter debounce interval,
  reducing the delay before dependent views update.
- Spike selection uses the disjoint-cluster fast path, reducing selection
  overhead on large datasets.
- Template and feature amplitude points use stable, evenly spaced samples.
  Background clusters share one fixed display budget, so the number of gray
  points no longer grows with the number of eligible clusters.
- Waveform plotting reuses shared coordinate bounds and time axes, and draws
  each channel axis once, reducing geometry and temporary allocations for
  multi-cluster selections.

### Fixed

- Keep keyboard focus in the cluster filter while its results update.
- Preserve Similarity View column widths when the table refreshes.
- Use the live clustering after merges and splits when uncapped spike times
  are requested.
- Handle native table secondary clicks and trackpad secondary clicks
  consistently.
- Clear stale Similarity View selections when wizard navigation changes the
  primary cluster.
- Hide the feature amplitude option when a dataset has no feature arrays.

### Documentation

- Added beginner guides for installation, dataset preparation, first launch,
  curation, saving, and troubleshooting.
- Documented the default similarity metric, keyboard-shortcut customization,
  view computation limits, waveform pre-extraction and its subset limitation,
  performance tuning, CLI options, configuration, outputs, and advanced
  workflows.
- Added source-install instructions for fresh environments using the latest
  `phy` and `phylib` commits on Linux, macOS, and Windows.
- Added a task-oriented documentation navigation, synchronized API, shortcut,
  and plugin references, and strict documentation checks in continuous
  integration.
- Corrected the `pc_features.npy` description. The file stores
  `(n_spikes, n_pcs, n_channels_loc)`, phy swaps the last two axes on load,
  array indices are zero-based, and `pc_feature_ind` is indexed by the
  spike's template.

## [2.1.0] — 2026-07-17

This maintenance release restored reliable installation and operation on
current systems while leaving dataset and file formats unchanged.

### Added

- Added a project Code of Conduct.

### Changed

- Modernized packaging, dependencies, and continuous integration for Python
  3.10 and newer.
- Replaced the legacy web-based Cluster View with a native Qt implementation.
- Improved GUI startup, rendering, and resource cleanup on Linux, macOS, and
  Windows.

### Fixed

- Preserved Cluster View sort order when cluster metadata changes
  ([#1375](https://github.com/cortex-lab/phy/issues/1375)).
- Displayed NumPy scalar values correctly in native Qt Cluster View columns
  ([#1377](https://github.com/cortex-lab/phy/issues/1377)).

See the [2.1.0 release notes](release.md) for installation and
compatibility details.

## [2.0a1] — 2019-06-17

This alpha began the phy 2 series. It introduced the current plugin-oriented
curation interface, new cluster visualization views, improved splitting and
filtering workflows, multiple raw-data-file and shank support, and the
`cluster_info.tsv` export. It also moved shared non-graphical utilities to
phylib and updated the GUI to PyQt5.

## [1.0.0] — 2016-03-24

Historical stable release of the original phy interface. Development leading
to this tag expanded manual clustering, visualization, plugin support, and
template-model workflows.

## [0.2.2] — 2015-09-10

Historical maintenance release with fixes and incremental improvements to
clustering, data loading, and GUI behavior.

## [0.2.1] — 2015-07-11

Historical patch release focused on automatic-clustering, trace, and
cross-platform fixes.

## [0.2.0] — 2015-07-10

Historical feature release that expanded the Kwik-based workflow, plotting,
spike detection, automatic clustering, and public API documentation.

## [0.1.0] — 2015-05-26

First tagged phy release.

Complete commit-level history is available in the
[GitHub tags and releases](https://github.com/cortex-lab/phy/tags). The
repository did not maintain complete structured release notes for every older
tag, so the summaries above are intentionally concise.

[Unreleased]: https://github.com/cortex-lab/phy/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/cortex-lab/phy/releases/tag/v2.1.0
[2.0a1]: https://github.com/cortex-lab/phy/compare/v1.0.0...v2.0a1
[1.0.0]: https://github.com/cortex-lab/phy/compare/v0.2.2...v1.0.0
[0.2.2]: https://github.com/cortex-lab/phy/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/cortex-lab/phy/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/cortex-lab/phy/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/cortex-lab/phy/releases/tag/v0.1.0
