# Interactive visualization of ephys data

Currently, phy provides two GUIs:

* the **Template GUI** for [**KiloSort**](https://github.com/MouseLand/Kilosort/)/[**SpykingCircus**](https://spyking-circus.readthedocs.io/) datasets.
* the **Kwik GUI** for Kwik datasets, obtained with the [**klusta**](https://github.com/kwikteam/klusta/) spike-sorting program (not actively maintained).

These GUIs let you visualize ephys data that has already been spike-sorted. You can also refine the clustering manually if needed. You can also use the GUI as a platform for interactive ephys data analysis. The **IPython view** lets you interact with the data interactively from within the GUI.


## Opening a dataset in the GUI

To open the GUI on a given dataset, you need to use the command-line from the directory containing your dataset.

### KiloSort/SpykingCircus

Type `phy template-gui params.py` in the directory that contains the `params.py` file.

```
Usage: phy template-gui [OPTIONS] PARAMS_PATH

  Launch the template GUI on a params.py file.

Options:
  --clear-state / --no-clear-state
                                  Clear the GUI state in `~/.phy/` and in `.phy`.
  --clear-cache / --no-clear-cache
                                  Clear the .phy cache in the data directory.
  --help                          Show this message and exit.

```

The dataset is made of a set of `.npy` files (`spike_times.npy`, `spike_clusters.npy`, and so on). There are also `.tsv` files for cluster-dependent data.

The `cluster_info.tsv` is automatically saved along with your data. It contains all information from the cluster view.

*Note*: only `spike_clusters.npy` and TSV files are ever modified by phy. The rest of the data files are open in read-only mode.


### Kwik/Klusta

Type `phy kwik-gui filename.kwik` in the directory that contains the `filename.kwik` file.

*Note*: only the `filename.kwik` file is ever modified by phy.



## General presentation of the GUI

*Note*: we focus here on the template GUI.

The GUI is made of several parts:

* Menu bar (top)
* Toolbar (buttons with icons)
* Dock widgets (main window)
    * Cluster view
    * Similarity view
    * IPython view (optional)
    * Many graphical views
* Status bar (bottom)

[![Template GUI](https://user-images.githubusercontent.com/1942359/74028054-c284b880-49a9-11ea-8815-1b7e727a8644.png)](https://user-images.githubusercontent.com/1942359/74028054-c284b880-49a9-11ea-8815-1b7e727a8644.png)

Dock widgets can be moved anywhere in or outside of the GUI (floating mode). They can be closed as well. New views can be added from the `View` menu in the menu bar. Up to four arrangements of the views are kept as [view layouts](gui.md#view-layouts).

Use the menu, keyboard shortcuts, or snippets to trigger actions. Press `H` or choose
**Help > Show shortcuts and commands** to open the active keyboard shortcuts and snippets.


### Cluster view

The **Cluster view** shows the list of all clusters in your dataset.

![Cluster view](https://user-images.githubusercontent.com/1942359/58951131-a97b9600-8790-11e9-9765-8b380522417e.png)

#### Cluster selection

You can click on one cluster to select it. Select multiple clusters by keeping **Control** or **Shift** pressed. Selected clusters are shown in the different graphical views (detailed below). Clustering actions (merge, split, move, label...) operate on selected clusters.

Select quickly one or several cluster(s) by using **snippets**: for example, type `:c 47 49` to select clusters 47 and 49. See [the list of keyboard shortcuts and snippets](shortcuts.md) for more details.

![image](https://user-images.githubusercontent.com/1942359/58951169-bac4a280-8790-11e9-8e7b-5fa5410de152.png)

Selected clusters are assigned with a special color: blue for the explicit Similarity reference,
then red, yellow, and so on for clusters encountered with that reference. Table sorting and
filtering do not change these colors, and a deselected cluster recovers its prior color when it is
reselected. Choosing a new blue reference starts a new color sequence.


#### Cluster table

Default columns in the cluster view include the cluster id, best channel (channel with peak waveform amplitude), depth (mostly useful for Neuropixels probes), n_spikes. Click on a column to sort by the corresponding attribute. You can add custom columns (labels, see next page). Use the `:s` snippet to quickly sort by a given column.

Merges and splits keep the sort and the order of the rows. Clusters that tie on
every sort column, such as clusters on one channel sorted by channel, stay in
the order they were shown. A new cluster that ties with a cluster it replaces
takes that cluster's place; the other new clusters come after the rows they tie
with.

#### Cluster group

Clusters found by spike sorting algorithms have different qualities. Some are genuine single units, others are mixtures of neurons, others are essentially made of artifacts. For historical reasons, the **cluster group** is one of:

* `0`: `noise` (dark grey)
* `1`: `mua` (multi-unit activity, light grey)
* `2`: `good` (green)
* `None`: unsorted (white)

Rows in the cluster view are shown in different colors according to the cluster group.

*To do*: customizable groups and associated colors.

#### Cluster filtering

You can filter the list of clusters shown in the cluster view, in the `filter` text box at the top of the cluster view. Type a boolean expression using the column names as variables, and press `Enter`. Press `Escape` to clear the filtering. You can also use the `:f` snippet. Here are a few examples:

* `group == 'good'` : only show good clusters
* `n_spikes > 10000` : only show clusters that have more than 10,000 spikes
* `group != 'noise' && depth >= 1000` : only show non-noise clusters at a depth larger than 1000
* `quality < 3 || quality == null` : also show the clusters without a value, which `<`, `<=`, `>` and `>=` leave out

If the expression is not valid, all clusters are shown and the status bar says so.

![image](https://user-images.githubusercontent.com/1942359/58951225-d8920780-8790-11e9-8b3c-a048f929875b.png)


### Similarity view

The similarity view is very similar to the cluster view. It has an additional column: the **similarity**. It represents the similarity to clusters selected in the cluster view. As such, its contents change every time the cluster selection changes in the cluster view. By default, clusters in the similarity view are sorted by decreasing similarity.

The Template GUI obtains the default score from `similar_templates.npy`, which is computed by the
spike sorter. Its exact behavior for merged clusters, interpretation, candidate limit, and
customization are described in [Cluster similarity](similarity.md).


## Graphical views

Graphical views constitute the most important part of the GUI. They represent different aspects of the selected clusters and the corresponding spikes.

Views can be resized, moved around, tabbed in the GUI. You can close views that you don't need, you can add new views. You can also add multiple views of the same type. You can disable automatic updating of any view upon cluster selection.

The **view bar** is displayed at the top of every view. The **view buttons** are at the top right of every view, in the view bar. There are buttons to close the view, to make a screenshot of the view (saved in `~/.phy/screenshots`), to display the **view menu** that is specific to every view, and to toggle the automatic update of the view when selecting new clusters. The other functions of the view have small buttons in its [button bar](gui.md#button-bars), shown by default while the mouse is over the view.

![screenshot_2020-01-30-14-33-47](https://user-images.githubusercontent.com/1942359/73454051-93e55d00-436d-11ea-991b-e0587c8081fd.png)

Interactivity in all graphical views:

* **Pan**: left-click and drag
* **Zoom**: right-click and drag, mouse wheel
* **Reset pan and zoom**: double-click
* **Increase or decrease scaling**: control+wheel (only in some views).
    * Histograms: change the range on the x axis
    * Waveform, template, trace views: change the y scaling
* **Increase or decrease marker scaling**: alt+wheel (only in some views).
    * Scatter plots: change the marker size
    * Probe view: change the size of the circles of the clusters

**Help > Show shortcuts and commands** (`H`) lists the mouse gestures of the
splitting views next to the keyboard shortcuts: the lasso (Feature, Amplitude
and spike attribute views), the Amplitude View's time selection and split
threshold, and the Waveform View's split boxes. Search for `click` or `drag`.


### Cluster scatter view

This view shows all clusters in a scatter plot. The x axis, y axis, marker size, and color are computed depending on four customizable fields among the columns in the cluster view. By default, the bindings are as follows:

* x axis: waveform amplitude
* y axis: depth
* marker size: firing rate (log scale)

You can select a cluster by clicking on it, and add a cluster to the selection by shift+clicking on it. You can change the color scheme mapping with `shift+wheel`. You can select multiple clusters by drawing a lasso with ctrl+click.

Rest the mouse cursor on a cluster to see its waveform in a popup next to it:
its templates in the Template GUI (fainter for the less important templates of
a merged cluster), or else its mean waveform. The channels are laid out
following the probe geometry. The popup is on by default; **Toggle waveform on
hover** in the view menu turns it off, and the choice is remembered across
sessions.

The status bar describes the cluster under the mouse cursor (id, group, amplitude, number of
spikes, and its values on the axes), and its row is outlined in the cluster and similarity views.

In the Template GUI, the axes and the marker size can also show two waveform-shape values that are
not columns of the cluster view: `trough_to_peak_ms` and `half_width_ms` (see the
[cell-type scatter view](#cell-type-scatter-view)). They are computed the first time an axis shows
them. A cluster without a value on the x or y axis is not drawn, and the status bar says how many
clusters are left out. With **Toggle log scale**, an axis shows `log10` of the values when they are
all positive, as its label says; otherwise it shows `log(1 + value - smallest value)`.

![screenshot_2020-01-22-13-44-40](https://user-images.githubusercontent.com/1942359/73083549-aeca5400-3ecb-11ea-93de-0351731a727d.png)

#### Keyboard shortcuts

```text
Keyboard shortcuts for ClusterScatterView

------------------

Keyboard shortcuts
- add_to_lasso                             control+left click
- change_marker_size                       alt+wheel
- clear_lasso                              control+right click
- select_cluster                           click
- select_more                              shift+click
- switch_color_scheme                      shift+wheel

Snippets
- set_size                                 :css
- set_x_axis                               :csx
- set_y_axis                               :csy


```

### Unit map view

Add this view with **Quality > Unit map (clusters on the probe)**, **View > Add view >
UnitMapView**, or `:unit_map`. It is available in the Template GUI. It shows every cluster at its
estimated position on the probe, over the recording sites (faint gray discs), so that you can see
at a glance where the units are, how large they are, and how they were classified.

* **Position.** The position of a cluster is the center of mass of its channels, weighted by the
  peak-to-peak amplitude of its waveform on each channel: `sum(a_i * p_i) / sum(a_i)`. The waveform
  is the one of the cluster's templates, averaged over the cluster's spikes (the same estimate as
  for the similarity metrics, so it follows merges and splits), on the channels of these
  templates. Channels below 10% of the cluster's largest amplitude are left out, so that channels at
  the noise level do not pull the position to the middle. The estimate lies between the recording
  sites: it cannot place a unit beyond the edge of the probe, and a unit seen on one site only is
  drawn at that site. It is an estimate of where the unit is recorded, not a localization of the
  cell. A cluster without a template has no position: it is not drawn, and the status bar counts
  these clusters.
* **Size.** The marker size follows the cluster amplitude (`amp`). **Change size** in the view menu,
  or `:ums`, uses another column of the cluster view; `alt+wheel` scales all markers.
* **Color.** The color follows the cluster group, with the colors of the rows of the cluster view:
  green for good, light gray for MUA, dark gray for noise, white for unsorted.
  **Change color scheme** in the view menu, or `shift+wheel`, colors by firing rate, depth,
  amplitude or number of spikes instead.
* **Selection.** The selected clusters are circled in their selection colors, the colors they have
  in the other views. Click a marker to select its cluster, `shift+click` to add it to the
  selection, and draw a lasso with `ctrl+click` to select the clusters in it.
* **Hover.** The status bar describes the cluster under the mouse cursor: id, group, amplitude,
  number of spikes, and position in µm. Its row is outlined in the cluster and similarity views, and
  its waveform is shown in a popup (**Toggle waveform on hover**).

The view shows the clusters that pass the filter of the cluster view, and is updated after a merge,
a split, an undo, and a change of group.

The **Layout** submenu of the view menu (or `:uml compact`, `:uml stretch`, `:uml true`) chooses
how the probe is laid out. The choice is remembered.

* **Compact** (default): the empty gaps between groups of sites, such as the space between shanks
  or the distance to an isolated site, are shortened, so that the sites of every shank stay readable
  on a probe whose shanks are hundreds of µm apart. Distances within a group of sites are kept. The
  axis ticks are still labelled with true positions in µm, so the labels are not evenly spaced
  across a shortened gap. The layout only uses the channel positions, not the channel groups
  (`channel_shanks`).
* **Stretch**: x and y are each scaled to fill the view.
* **True proportions**: x and y have the same scale.

Clusters with exactly the same position, such as several units seen on one isolated site, would
hide each other. They are spread on a small circle around their position, always in the same
arrangement; the status bar says how many. The position shown when hovering is the true one.
**Toggle spread coincident units** turns this off, and **Toggle show sites** hides the recording
sites.

```text
Keyboard shortcuts for UnitMapView

-----------

Keyboard shortcuts
- add_to_lasso                             control+left click
- change_marker_size                       alt+wheel
- clear_lasso                              control+right click
- select_cluster                           click
- select_more                              shift+click
- switch_color_scheme                      shift+wheel

Snippets
- set_layout                               :uml
- set_size                                 :ums


```

### Cell-type scatter view

Open this view with **Quality > Cell-type scatter (trough-to-peak vs firing rate)**, **View > Add
view > CellTypeScatterView**, or `:cell_type_scatter`. It is available in the Template GUI. It is a
[cluster scatter view](#cluster-scatter-view) that opens on the plot commonly used to tell putative
cell types apart:

* x axis: trough-to-peak duration of the waveform, in ms;
* y axis: firing rate, in spikes per second, on a log10 scale;
* marker size: cluster amplitude; color: cluster group.

The waveform shape is measured on the cluster's template, on its channel of largest peak-to-peak
amplitude, with the same code as the features of the unit classifier (no trained model and no
optional dependency is needed). The template is the average of the cluster's templates over its
spikes, so no raw data is read. The waveform is resampled at 0.025 ms and flipped if needed so that
its largest deflection is a trough. `trough_to_peak_ms` is the time from the trough to the largest
value after it, and `half_width_ms` is the width of the trough at half its depth. Trough-to-peak
durations are therefore multiples of 0.025 ms, and clusters line up in columns. A cluster whose
template is missing or flat has no value and is not drawn; the status bar counts these clusters.

**phy does not label clusters as cell types.** Where narrow and broad waveforms separate depends on
the brain area, the species and the preparation, and the high-pass filter of the sorter changes
the durations. As a visual aid only, **Set guide line** in the view menu (or `:ctg 0.4`) draws a
vertical line at a trough-to-peak duration of your choice, in ms; `:ctg 0` removes it. There is no
line by default.

Everything else works as in the cluster scatter view: click, shift+click and lasso to select
clusters, hover to see a cluster's values and waveform, and the **Change x_axis**, **Change
y_axis**, **Change size** and **Change color scheme** submenus to plot other values, such as
`half_width_ms`. **Reset to cell type preset** in the view menu, or the Quality menu item, brings
the plot above back. The view follows the filter of the cluster view, merges, splits and changes of
group.

```text
Keyboard shortcuts for CellTypeScatterView

-------------------

Keyboard shortcuts
- add_to_lasso                             control+left click
- change_marker_size                       alt+wheel
- clear_lasso                              control+right click
- select_cluster                           click
- select_more                              shift+click
- switch_color_scheme                      shift+wheel

Snippets
- set_guide_line                           :ctg
- set_size                                 :cts
- set_x_axis                               :ctx
- set_y_axis                               :cty


```


### Waveform view

This view shows the waveforms of a selection of spikes, on the relevant channels (based on amplitude and proximity to the peak waveform amplitude channel).

The parameter `controller.n_spikes_waveforms=100` specifies the maximum number
of spikes per cluster. By default,
`controller.n_spikes_waveforms_total=None`, so every displayed cluster gets
its own budget.

The displayed spikes represent the amplitudes of the cluster. Phy takes up to
`controller.n_spikes_waveforms_pool=2000` spikes spread over the recording, reads
their voltage on the cluster's best channel where the spikes are aligned, and
displays the spikes at evenly spaced quantiles of these values. A large-amplitude
group that makes up 10% of the spikes therefore makes up 10% of the waveforms.
The most extreme amplitudes, rarer than one displayed waveform stands for, are
usually not shown.

Press `Shift+R`, or the button with the crossed arrows in the view's title bar, to
show the waveforms of other spikes of the selected clusters and see how consistent
the waveforms are. It works with the individual and the mean waveforms, and keeps
the axes. Every sample follows the distribution of the amplitudes in the same way,
and the samples have as few spikes in common as possible: with 100 waveforms from
a pool of 2,000 spikes, there are 20 samples without any spike in common. The
view's status bar shows which one is displayed (`sample 2/20`). After the last
sample, the first one is shown again, and so it is when you select clusters. Only
the spikes of the pool are shown: increase `controller.n_spikes_waveforms_pool` in
a plugin to go through more spikes of large clusters. When a cluster has no other
spikes in the pool, its waveforms stay the same.

Set the total to an integer, such as `400`, to share that fixed
number across all displayed clusters.
Choose **View settings** in the Waveform View menu to edit both limits
together. Each limit has its own enable checkbox; disabling a limit stores
`None`. Changes replot immediately, while the `:wn` snippet remains available
for quickly changing only the per-cluster value.
The parameter `controller.batch_size_waveforms=10`, by default, specifies the number of batches used to extract the waveforms. Each batch corresponds to a set of successive spikes. The different batch positions are uniformly spaced in time across the entire recording.

You can select a channel with **Control+click** (this impacts the feature view). You can change the scaling of the channel positions and the waveforms.

At most 32 selected clusters are displayed, the first ones in the selection order
(`WaveformView.max_n_clusters`).

The number of each cluster is written in its color above its waveforms, at the
top of every column of channels. Numbers that are too wide to fit side by side
are stacked; zoom in to spread them out. When the recording has several shanks
(or probes), the label of each displayed shank, from `channel_shanks.npy`, is
written above its waveforms. `Ctrl+L` hides or shows these labels together with
the channel labels.

![image](https://user-images.githubusercontent.com/1942359/58951290-0414f200-8791-11e9-8858-096fa3f5dee4.png)

You can show: spike waveforms, mean spike waveforms, or template waveforms (`toggle_mean_waveforms` and `toggle_templates` actions).

Mean waveforms are drawn over an error band, in a fainter shade of the cluster
color. Choose the band in the Waveform View menu, under **Error band of the mean
waveforms**, or cycle through the types with `E` and `Shift+E`:

| Band | Lower and upper edges |
|---|---|
| none | no band |
| ±1 SD (default) | mean ± the sample standard deviation (`ddof=1`) |
| ±1 SEM | mean ± SD / √n |
| 95% CI of the mean | mean ± t·SEM, with t the 97.5th percentile of Student's t distribution with n − 1 degrees of freedom |
| 25th–75th percentile | the interquartile range |
| 5th–95th percentile | |
| min–max | the range of the waveforms |

Every band is computed at each sample and channel over the same `n` sampled
spikes as the mean and the individual waveforms (`n_spikes_waveforms`, see
[Performance](performance.md)), after the same median subtraction and raw data
filter. SEM and the confidence interval therefore describe the mean of that
sample, not of every spike in the cluster. Percentiles interpolate linearly
between waveforms. With a single sampled spike, the SD, SEM and confidence
interval are undefined and no band is drawn for them. The view's status bar
shows the current band, and the choice is remembered across sessions.

When the mean waveforms set the y axis, it is scaled to fit the current band.
Changing the band keeps the y axis: a wider band, such as min–max, can overflow
the channel boxes; use `Ctrl+Down` to shrink the waveforms. To change the band's
opacity, set `WaveformView.error_band_alpha` (default `0.3`) in a plugin before
the view is created, and `WaveformView.default_error_band` to change the band
used when no choice has been saved.

**View > Toggle show primary channel** marks the primary channel of every
selected cluster (the best channel of the cluster view's `ch` column) with a `*`
in the cluster's color, above the channel label. When the channel is the
primary one of a single selected cluster, its label takes that color too. The
marks are hidden along with the channel labels (`Ctrl+L`), and the choice is
remembered across sessions.

**View > Toggle highlight waveform on hover** draws the individual waveform
under the mouse cursor in white over the others, and the view's status bar
shows its spike and cluster. A waveform is under the cursor when it passes
within a few pixels of it, on any channel; among several, the one nearest to the
cursor at the cursor's time is chosen. The highlight is off by default, and the
choice is remembered across sessions. The spike of the waveform under the
cursor is also drawn as a white point in every subplot of the Feature View. The
waveform of a spike under the mouse cursor in the Feature View is highlighted the
same way (see below).

#### Splitting with waveform boxes

With exactly one cluster selected in Normal mode, you can split it with
voltage/time boxes drawn on its individual spike waveforms, like a window
discriminator:

* **Alt+left-drag** on a channel draws a box on that channel. Draw as many
  boxes as you need, on one or several channels. Boxes have a white outline with
  a black border, which stays visible over waveforms of any color.
* **Alt+left-drag** inside a box moves it; on an edge or a corner, it resizes it.

Waveforms can be drawn outside their channel's plot: when they are scaled up
(`Control+wheel`), the plots of neighboring channels overlap, and the y axis is
set by the first selection shown, so the waveforms of a larger cluster overflow
their plot, over other plots or between them. You can draw a box wherever
waveforms are drawn, and it may cover the waveforms of several channels. It
applies to the channel with the most displayed waveforms passing through it, or
else to the channel whose zero line is nearest, and it changes channel when you
move it onto the waveforms of another one. The waveforms that turn orange show
which spikes the box selects.
* **Alt+right-click** on a box deletes it. **View > Clear waveform split boxes**
  deletes them all.

**Help > Show shortcuts and commands** (`H`) lists these gestures under the
Waveform View, with the modifier key in use; search for `split box` or `drag`.

`Alt` is the default modifier key. Many Linux desktops (KDE, XFCE, older GNOME)
use Alt+drag to move windows, so the gesture never reaches phy there. Choose
another key, `Shift` or `Meta` (`Control` is not allowed: Control+click selects
a channel), with a plugin in `~/.phy/plugins/` that you activate in
`~/.phy/phy_config.py` with `c.TemplateGUI.plugins = ['SplitBoxModifierPlugin']`
(see [Customization](customization.md)):

```python
from phy import IPlugin
from phy.cluster.views import WaveformView


class SplitBoxModifierPlugin(IPlugin):
    def attach_to_controller(self, controller):
        # Shift+left-drag draws, moves and resizes boxes; Shift+right-click deletes one.
        WaveformView.split_box_modifier = 'Shift'
```

Any other value raises a `ValueError` when the Waveform View is created. The
setting is not saved in the GUI state.

A spike is selected when its waveform passes through **every** box. A waveform
passes through a box when its trace touches the box, including the straight
line between two successive samples, so a steep spike edge cannot jump over a
thin box. Box edges count as inside. Selected waveforms are shown in orange and
update as you edit the boxes; the view's status bar shows how many of the
displayed waveforms pass.

A quarter of a second after you stop editing the boxes, the view tests every
spike of the cluster in the background, as the split does, and shows at the top
left how many spikes pass through every box (the captured spikes) and what
proportion of the cluster they are, for example
`412 of 5,310 spikes captured (7.8%)`. The waveforms of the captured spikes are
then drawn in orange in front of the displayed ones, so that you also see the
captured spikes that are not displayed. At most 1,000 of them are drawn, evenly
spread among the captured spikes (`WaveformView.split_preview_max_spikes`); the
count covers every spike. The view keeps the tested waveforms of the box
channels, up to 256 MB, so that a box moved or added on these channels is
counted again at once. Changing the raw data filter starts the count again, and
showing mean or template waveforms hides it with the boxes.

The other views show the captured spikes too. In every subplot of the Feature
View, in the Amplitude View and in the template feature and spike attribute
views, the captured spikes among those the view shows are drawn in orange, over
the others, so you can see where the spikes passing through the boxes lie in
feature space and in time. These views update as the count finds spikes, at
most four times a second (`WaveformView.split_preview_publish_interval`), and at
once when it ends: the orange spikes are then exactly those that `K` splits off.
When you edit the boxes, the orange spikes disappear from these views until the
next count. As with the [lasso preview](#lasso-preview), the preview ends with
the boxes: when they are cleared, when you select other clusters, after a split,
or when you start a lasso or an amplitude threshold in another view.

The Trace View shows the captured spikes of its time interval in the same way:
their waveforms are drawn in orange over the traces, and a faint orange band
across every channel marks the time of each. It does so for the lasso of the
Feature View or the Amplitude View too. Only the spikes inside the displayed
interval can show, so when a box captures few spikes, you may have to move
through the recording to see one, for example with **Go to next spike**
(`alt+pgdown`).

Press `K` to split the selected spikes into a new cluster; the remaining spikes
go to another new cluster, as with any split. The split tests every spike in the
cluster, not only the displayed waveforms: their waveforms are loaded with the
same median subtraction and filter as the view, so that the displayed waveforms
are split exactly as previewed. Only the channels with a box are loaded and
filtered; with a raw data filter added by a plugin, which might combine
channels, all the displayed channels are. The split needs the raw data for
spikes outside a stored waveform subset (`phy extract-waveforms`). Boxes that
select no spike or every spike are left in place and cannot be committed.

Once the count of the captured spikes has finished, `K` splits these spikes at
once, without testing them again. Before that, splitting a large cluster can
take a while. When it lasts more than a
second, a progress dialog shows how many spikes have been tested, and the rest
of the window waits for it. **Cancel** stops the split: the cluster is unchanged
and the boxes stay in place.

Boxes are transient. They are cleared when you select another cluster, after a
split or any other clustering change (including undo and redo), and when you
start a lasso or an amplitude threshold in another view. They are hidden, but
kept, while mean or template waveforms are shown.

#### Keyboard shortcuts

```text
Keyboard shortcuts for WaveformView

------------

Keyboard shortcuts
- change_box_size                          ctrl+wheel
- decrease                                 ctrl+down
- extend_horizontally                      shift+right
- extend_vertically                        shift+up
- increase                                 ctrl+up
- narrow                                   ctrl+left
- next_error_band                          e
- next_waveforms_type                      w
- previous_error_band                      shift+e
- previous_waveforms_type                  shift+w
- refresh_waveform_sample                  shift+r
- shrink_horizontally                      shift+left
- shrink_vertically                        shift+down
- toggle_mean_waveforms                    m
- toggle_show_labels                       ctrl+l
- toggle_waveform_overlap                  o
- widen                                    ctrl+right

Snippets
- change_n_spikes_waveforms                :wn


```


### Feature view

This view shows the principal component features of a selection of spikes in the selected clusters, on the relevant channels. The exact channels can be changed by control-clicking in the waveform view. A, B, C... refer to the first, second, third... principal components.

Background spikes from all clusters are shown in grey.

Spike sorters store the features of a spike on a few channels only. A spike that has no
features on a channel is not drawn in the subplots of this channel, and a lasso there does not
take it. The view starts with the best channels on which most spikes of the first selected
cluster have features. The same holds for the `feature` amplitudes of the Amplitude View.

Rest the mouse cursor on a point to draw that spike as a larger white point in
every subplot, highlight its waveform in white in the Waveform View, and name the spike and its cluster in the Waveform View's
status bar. The spikes of the selected clusters are found before the gray
background spikes. A spike that the Waveform View does not display, such as a
background spike, is loaded from the stored waveform subset or the raw data and
drawn on every displayed channel. The highlight shows over individual and mean
waveforms, not over templates, which are in other units. It is on by default;
**Toggle highlight waveform on hover** in the Feature View's menu turns it off,
and the choice is remembered across sessions.

Conversely, with **Toggle highlight waveform on hover** checked in the Waveform
View, the spike of the waveform under the mouse cursor there is drawn as a white
point in every subplot of the Feature View. A spike that the Feature View does
not display, as the two views sample different spikes, is placed from its
features.

#### Joint principal components

The subplots show two channels and two principal components at a time. Two units that differ a
little on many channels can overlap in all of them. **Joint PCs of several channels**, in the button
bar and the menu of the Feature View, shows the principal components of several channels taken
together instead: J1 to J4, the first four joint components, with time on the diagonal. The choice is remembered across
sessions.

* phy finds the joint components from the features that the sorter saved, not from the raw data. It
  uses the displayed spikes of the selected clusters, and up to 8 channels
  (`FeatureView.max_joint_channels`) on which most spikes of every selected cluster have features.
* The status bar of the view gives these channels, and the part of the variance along each component.
  Low values are common: most of the variance of the features is noise.
* The components are those of the selected clusters. They change with the selection, so do not compare
  the plots of different selections. They stay the same when you change the scaling or select
  a channel in another view.
* Every component has its own range, so a cloud that looks as wide along J4 as along J1 can be much
  narrower.
* A spike without features on all these channels is not drawn, and a lasso does not take it. The
  status bar counts these spikes. If the selected clusters share no channel, the plots are empty.
* The lasso and its preview work as in the other subplots, and `K` splits every spike of the clusters
  on the components that are displayed. Turning the joint components on or off clears the lasso.
  The k-means seeds stay: their groups never depend on what the subplots show.
* **Alt+click** does not select a feature for the Amplitude View, as a joint component has no channel.

The first components are the directions in which the spikes vary the most, not those that separate
units best. They can follow the amplitude, a drift, or a few large artifacts: clean these first, for
example with the [outlier preview](clustering.md#previewing-outlier-spikes). To tell if two clusters
are separate units, use the [Separability View](#separability-view).

#### Lasso preview

Draw a lasso with `ctrl+click` in one subplot to select spikes for a split (`K`).
From its third point, the spikes of the selected clusters inside the lasso are
drawn in orange, over the others, in every subplot of the Feature View, in the
Amplitude View, in the Waveform View (individual waveforms only) and in the
template feature and spike attribute views. Every view updates at each new
point. Each view shows its own sample of spikes, so each one places the spikes
it shows by their features in the lasso's subplot: the orange spikes of every
view are the shown spikes that `K` would split off. The lasso of the Amplitude
View is previewed in the same way, from the times and amplitudes of the spikes.

The Waveform View shows only 100 waveforms per cluster by default, so few of
them may be inside a small lasso. It therefore also draws, in the same
orange over the others, the waveforms of the spikes inside the lasso that the
view of the lasso shows and the Waveform View does not: up to 1,000 of them
(`WaveformView.split_preview_max_spikes`), evenly spread. They are loaded in
the background, 100 at a time, from the stored waveform subset or the raw data,
with the view's filter. Each new point of the lasso loads only the waveforms of
the spikes it adds.

The lasso belongs to the clusters it was drawn on. The preview ends when the
lasso is cleared: `ctrl+right click`, `Esc`, a split, the selection of other
clusters, or a lasso, amplitude threshold or split box started in another view.
Some lassos cannot be tested on the spikes other views show: a lasso in a view
other than the Feature and Amplitude views, on raw amplitudes, or on features
computed from a subset of the waveforms. Such a lasso is previewed in its own
view and in the Waveform View, which draws the waveforms of the spikes inside it
but does not recolor its own.

#### Splitting with k-means seeds

To split clusters into two or more groups at once, place a seed on each group of spikes:

1. Press **Place k-means seeds** in the button bar or the menu of the Feature View, and click on
   each group, in any subplot. `Shift+click` does the same without the button.
2. From the second seed, the spikes of the selected clusters take the color of their group, in every
   subplot, and the status bar of the view gives the number of displayed spikes next to each color.
   A right click (`Shift+right click` without the button) removes the nearest seed, and
   **Clear k-means seeds**, next to **Place k-means seeds** in the button bar, or `Esc` removes them
   all.
3. Look at the proposed units in the other views, which show them in the same colors: see
   [Preview of the split](#preview-of-the-split).
4. Press `K` to make one cluster of each group. This is one undo step.

The groups are not those of one subplot. They are computed with all the principal components on the
channels that the selected clusters share (8 at most), so two groups can overlap in a subplot and
still be apart. A seed is the median, in all these dimensions, of the displayed spikes nearest to the
click. Time is not one of the dimensions: a seed placed in a time subplot stands for the features of
the spikes at that time.

**Refine seeds with k-means**, on by default, adjusts the groups with the k-means algorithm, which
starts from the seeds. Turn it off to put every spike in the group of the nearest seed. The groups
follow at once, so you can compare the two. The choice is remembered across sessions.

* Only your seeds count: there are as many groups as seeds, 2 to 8.
* When several clusters are selected, their spikes are divided again together.
* The split takes every spike of the selected clusters, not only the displayed ones. A displayed
  spike always goes to the cluster of the group in which it is drawn.
* The spikes that have no features on the shared channels are in no group. The status bar of the
  view counts them, and they stay in a cluster apart.
* The k-means algorithm finds compact groups of similar extent. It does not separate groups that
  overlap in all the dimensions, and a few very large artifacts can take a seed away from its group:
  move them to noise first, for example with the
  [outlier preview](clustering.md#previewing-outlier-spikes), or turn **Refine seeds with k-means** off.
* `Shift+K` and `Ctrl+K` do nothing with seeds, which make several clusters: split with `K`, then
  label each cluster.

The seeds and a lasso replace each other, and the seeds are removed when you select other clusters.

##### Preview of the split

From the second seed, the other views show the units that `K` would make, as if they were clusters:
the waveforms, amplitudes, correlograms, ISIs, firing rates, missed spikes, traces, probe,
separability and similarity matrix. Each unit has the color of its seed, and the id and all the
spikes that its cluster will have. The status bar of the window lists the units with their total
numbers of spikes, for example `SPLIT PREVIEW: cluster 12 as 40: 2,310 41: 380 spikes`, and the
status bar of each view that shows them starts with `split preview`.

* **Nothing changes until you press `K`.** The Cluster View, the Similarity View, and the views of
  all the clusters (Cluster scatter, Raster, Template and similar views) keep the real clusters. A
  unit cannot be selected, labeled or merged before the split.
* The views follow when you add or remove a seed, or change **Refine seeds with k-means**. This
  takes a moment with many spikes.
* The spikes without features on the shared channels are one more unit, in the next color.
* **Preview the split in the other views**, in the button bar and the menu of the Feature View,
  shows the selected clusters again without removing the seeds. Use it to compare before and after.
* In the Waveform View, individual waveforms drawn on top of each other are mixed, so that no unit
  hides the others. The units have the same shape where the colors are mixed. The mean waveforms
  show small differences better. The templates are those of the sorter: units of the same cluster
  often have the same one, and the view then suggests the mean waveforms.
* A lasso, an amplitude threshold or a waveform box starts another way to split the selected
  clusters, and removes the seeds.

The parameter `controller.n_spikes_features=2500`, by default, specifies the maximum number of spikes per cluster to pick for visualization in the feature view. The parameter `controller.n_spikes_features_background=2500`, by default, specifies the maximum number of spikes to pick for the background features. These background spikes are uniformly spaced in time across the entire recording, and across all clusters indistinctively.

![image](https://user-images.githubusercontent.com/1942359/74033685-fdd9b400-49b6-11ea-8b18-4492ec4f4cc0.png)

The default subplot organization of the feature view is (x,y for each of the 4x4 subplots, 0 refers to first selected channel, 1 refers to second select channel):

```text
time,0A 1A,0A   0B,0A   1B,0A
0A,1A   time,1A 0B,1A   1B,1A
0A,0B   1A,0B   time,0B 1B,0B
0A,1B   1A,1B   0B,1B   time,1B
```

The documentation provides a plugin example showing how to customize the subplot organization.


#### Keyboard shortcuts

```text
Keyboard shortcuts for FeatureView

-----------

Keyboard shortcuts
- add_lasso_point                          ctrl+click
- add_seed                                 shift+click
- change_marker_size                       alt+wheel
- decrease                                 ctrl+-
- increase                                 ctrl++
- remove_seed                              shift+right click
- stop_lasso                               ctrl+right click
- toggle_automatic_channel_selection       c


```


### Template feature view

This view is only active when exactly two clusters are selected. It shows the `template_features.npy` file, which is created by KiloSort.

![image](https://user-images.githubusercontent.com/1942359/58952660-9ff42d00-8794-11e9-88ff-a31394ee9cea.png)


#### Keyboard shortcuts

```text
Keyboard shortcuts for ScatterView

-----------

Keyboard shortcuts
- change_marker_size                       alt+wheel


```



### Correlogram view

This view shows the autocorrelograms and cross-correlograms between all pairs of selected clusters.

Subplot at row i, column j, shows the cross-correlogram of selected cluster #i versus cluster #j.

At most 20 selected clusters are displayed by default. If more are selected, the view uses the
first 20 clusters in the selection order. To change this limit, set the view's
`max_n_clusters` attribute in a plugin, for example:

```python
from phy import IPlugin, connect
from phy.cluster.views import CorrelogramView


class CorrelogramLimitPlugin(IPlugin):
    def attach_to_controller(self, controller):
        @connect
        def on_view_attached(view, gui):
            if isinstance(view, CorrelogramView):
                view.max_n_clusters = 30
```

The horizontal line shows the baseline firing rate. Vertical lines show the refractory period, which defaults to 2 ms. You can change it with the view menu or with the `:cr` snippet.
The spike pairs closer together than the refractory period are between the two lines. With 1 ms bins and 2 ms, these are the central bin and one bin on each side. The central bin has the pairs closer than one bin, in both orders, so the lines are never inside it.

The parameter `controller.n_spikes_correlograms` (100,000 by default) bounds
the number of spikes per selected cluster. The default
`controller.n_spikes_correlograms_total=None` preserves that per-cluster
budget as the selection grows. Set the total to an integer to bound the entire
auto- and cross-correlogram calculation. These spikes are picked randomly.
See [Spike sampling and performance](performance.md) before increasing them.

You can dynamically change the window size and bin size with control+mouse wheel and alt+mouse wheel.
**Reset the scale** gives the window its default size again.
The bins have a whole number of samples, and at least one: another bin size is rounded, and the
status bar of the view shows the size that the bins really have.
Right-click a correlogram to transfer its row cluster between the primary and
Similarity roles; this row rule also applies to off-diagonal cells. During Merge
mode and proposition review, transferring the reference promotes the next staged
cluster and retains the old reference in Similarity. The final staged cluster
cannot be transferred without leaving Merge mode. Modified right-click is not a
transfer alias.
Choose **View settings** in the view menu to edit the two spike-budget modes,
bin size, window size, and refractory period together. The budget settings are
global controller preferences; the bin, window, and refractory settings are
saved for the current dataset.

*Note*: the central peak is artificially removed to avoid artifacts. Decrease the bin size (e.g. to 0.1 ms) if you need to visualize fine temporal structure.

![image](https://user-images.githubusercontent.com/1942359/58951508-9c12db80-8791-11e9-8cac-a6ca1ba7da9d.png)

#### Keyboard shortcuts

```text
Keyboard shortcuts for CorrelogramView

---------------

Keyboard shortcuts
- change_bin_size                          alt+wheel
- change_window_size                       ctrl+wheel
- transfer_cluster                         right click

Snippets
- set_bin                                  :cb
- set_refractory_period                    :cr
- set_window                               :cw


```


### Trace view

This view shows the raw data traces across all channels, with spikes from the selected clusters as well. You can also choose to show spikes from *all* clusters, not just selected clusters.

![image](https://user-images.githubusercontent.com/1942359/58951569-bf3d8b00-8791-11e9-969b-9327a4f58811.png)

You can switch the origin (top or bottom) with the `alt+o` shortcut.

The view loads the whole of its time interval at once, so the interval is
bounded: it holds at least 20 samples and at most about 16 million values
(samples times channels), 1.4 s of a 384-channel recording at 30 kHz, and never
less than the default 0.25 s. This also applies to the Trace Image View.

**Channel order** in the view menu sets the order of the channels:

- **Order channels by shank and depth** (the default) shows the channels shank
  by shank, in the order of their probe and shank indices
  (`channel_probe.npy` and `channel_shanks.npy`), and orders the channels of
  each shank by depth, the y coordinate in `channel_positions.npy`.
- **Order channels by depth** orders every channel by depth, so the channels of
  different shanks at similar depths are next to each other.
- **Original channel order** keeps the order of the channels in the data, by
  channel index.

Channels at the same depth are ordered by their x coordinate. Without shank and
probe files, ordering by shank and depth is the same as ordering by depth. The
order is remembered across sessions, and the Trace Image View has the same
menu.

**Trace colors** in the view menu sets the colors of the traces:

- **Color traces by depth** (the default) colors each trace by the depth of its
  channel, the y coordinate in `channel_positions.npy`, from blue for the
  deepest channels to red for the most superficial ones.
- **Color traces by shank** gives the traces of each shank their own color, a
  shank being a shank index (`channel_shanks.npy`) on a probe
  (`channel_probe.npy`). It is offered when `channel_shanks.npy` exists.
- **Color traces by probe** gives the traces of each probe their own color. It
  is offered when `channel_probe.npy` exists.
- **Alternate trace shades** alternates two shades of grey from one displayed
  channel to the next, to tell neighboring traces apart.
- **Grey traces** and **White traces** show every trace in the same color.

The colors of the depth, shank and probe schemes are dimmed so that the spike
waveforms drawn over the traces stand out. The choice is remembered across
sessions.

**Toggle spike blocks** in the view menu marks the spikes with a colored block
behind the traces instead of coloring their waveforms, so the raw trace of each
spike keeps its own color. A block spans the duration of the waveform on the
channels where the waveform would be colored. It has the color of the cluster,
darkened so that the traces stay visible over it, and the traces are no longer
dimmed. Where the blocks of two spikes overlap, only one of them shows. **Grey
traces** or **White traces** give the most even contrast. The option is off by
default, and the choice is remembered across sessions.

With several shanks or probes, the Trace View groups their channels. A margin
on the left names each group and marks its channels with a colored bar, and the
background of every other group is lighter. A group is a shank index
(`channel_shanks.npy`) on a probe (`channel_probe.npy`):

- `Sh 2` is shank 2 of a recording with a single probe.
- `Probe 1` is a probe with a single shank, and `P1 S2` is shank 2 of probe 1
  when some probes have several shanks.
- Consecutive groups of a single channel share one label, such as `Sh 5-12`;
  each keeps its own bar.

The groups show when the channel order keeps the channels of each together, so
some orders, such as ordering every channel by depth, can hide them. The margin
covers the start of the traces; turn **Toggle show groups** off in the view
menu to remove it. The choice is remembered across sessions.

Select clusters directly from the traces:

- **Hover** a spike to highlight it in white here, in the Waveform View and in
  the Feature View. The status bar names the spike and its cluster. The selection
  does not change. **Toggle highlight waveform on hover** in the view menu turns
  this off.
- **Click** a spike to select its cluster. The clicked spike stays highlighted in
  the three views, with a light band at its time in the Trace View, until you
  select other clusters or click beside the spikes.
- **`Ctrl+Shift+click`** a spike to add its cluster to the selection.
- **`Ctrl+drag`** draws a temporary box that selects every cluster with a spike in
  it, and **`Ctrl+Shift+drag`** adds these clusters to the selection. While you
  draw, the spikes in the box are highlighted and the status bar lists their
  clusters. `Escape`, or dragging back to the start, cancels the box.

A spike is in the box when its time is, and when its waveform on the best channel
of its cluster passes through the box: draw the box around the channels where the
spikes are the largest. All this works for the spikes of every cluster, including
noise clusters and clusters whose spikes are not colored; press `alt+s` to color
them all.

To work with the good clusters only, press `alt+s` and choose **Change color
scheme > Good only**: the spikes of the other clusters are not colored, unless
they are selected, and `Ctrl+click` and `Ctrl+drag` select good clusters only.

To inspect short interspike intervals, open a Correlogram View and press
`shift+alt+pgdown` in the Trace View, or choose **Go to next short isi** from
its menu. This jumps to the first spike of the next pair whose interval is
strictly shorter than the refractory period set in the first open Correlogram
View. Navigation uses all spikes in the first selected cluster, wraps at the
end, and reads the current selection and threshold each time. If no pair
qualifies, or no Correlogram View is open, the current time stays unchanged.
Short intervals identify candidates for inspection; they do not by themselves
establish that either spike should be excluded.

The spike under the mouse cursor in another view, a point in the Feature View
or a waveform in the Waveform View (with **Toggle highlight waveform on hover**
checked there), is emphasized in the raw traces: its waveform is drawn in white
on the best channels of its cluster, in front of a light band across every
channel at its time, and the status bar names the spike and its cluster. This
works for any spike, including spikes of clusters that are not selected. When
the waveform is not entirely on screen, because the spike is outside the
displayed interval or because the time axis is zoomed in or panned, the Trace
View centers on it, at the same zoom, once the mouse has rested on the spike for
a moment. **Toggle go to hovered spike** in the Trace View's menu turns this off,
so that the view does not move; the choice is remembered across sessions.

Check **Toggle zoom to hovered channels** in the Trace View's menu to center the
channels of a cluster while the mouse is over the Waveform View or the Feature
View. The Trace View keeps its current zoom and pans vertically to the best
channel of the selected clusters, or of the cluster of the spike under the mouse
cursor. In the Cluster Scatter View, it uses the cluster under the mouse cursor.
With several clusters, the middle of their best channels is centered, or the
first one when they do not all fit in the view. The time axis does not change,
and the previous vertical position comes back half a second after the mouse
leaves. The option is off by default, and the choice is remembered across
sessions.

#### Keyboard shortcuts

```text
Keyboard shortcuts for TraceView

---------

Keyboard shortcuts
- change_trace_size                        ctrl+wheel
- decrease                                 ctrl+alt+down
- go_left                                  alt+left
- go_right                                 alt+right
- go_to                                    alt+t
- go_to_end                                alt+end
- go_to_next_short_isi                     shift+alt+pgdown
- go_to_next_spike                         alt+pgdown
- go_to_previous_spike                     alt+pgup
- go_to_start                              alt+home
- increase                                 ctrl+alt+up
- jump_left                                shift+alt+left
- jump_right                               shift+alt+right
- narrow                                   alt++
- navigate                                 alt+wheel
- select_channel_pcA                       shift+left click
- select_channel_pcB                       shift+right click
- select_cluster                           click
- select_in_box                            ctrl+drag
- select_more                              ctrl+shift+click
- select_more_in_box                       ctrl+shift+drag
- select_spike                             ctrl+click
- switch_color_scheme                      shift+wheel
- switch_origin                            alt+o
- toggle_highlighted_spikes                alt+s
- toggle_show_labels                       alt+l
- widen                                    alt+-

Snippets
- go_to                                    :tg
- shift                                    :ts


```


### Trace image view

This minimal trace view shows the raw data traces across all channels as a textured image.

![image](https://user-images.githubusercontent.com/1942359/71995946-aae7d200-323b-11ea-8c01-85b218f5a467.png)

You can switch the origin (top or bottom) with the `ctrl+alt+o` shortcut, and
order the channels from **Channel order** in the view menu, as in the Trace
View.

#### Keyboard shortcuts

```text
Keyboard shortcuts for TraceImageView

--------------

Keyboard shortcuts
- change_trace_size                        ctrl+wheel
- decrease                                 ctrl+alt+down
- go_left                                  ctrl+alt+left
- go_right                                 ctrl+alt+right
- go_to                                    ctrl+alt+t
- go_to_end                                ctrl+alt+end
- go_to_start                              ctrl+alt+home
- increase                                 ctrl+alt+up
- jump_left                                ctrl+shift+alt+left
- jump_right                               ctrl+shift+alt+right
- narrow                                   ctrl+alt+shift++
- switch_origin                            ctrl+alt+o
- widen                                    ctrl+alt+shift+-

Snippets
- go_to                                    :tig
- shift                                    :tis


```


### Probe view

This view shows the recording sites (gray discs), with a circle in the color of the cluster on each
channel of the selected clusters, up to 20 clusters. x and y are scaled separately to fill the view.

* **Size.** The diameter of a circle is proportional to the amplitude of the cluster's spikes on the
  channel: the maximum absolute voltage of each spike, averaged over the spikes that the Waveform
  View samples. The largest circle is the largest amplitude among the selected clusters, and very
  small ones keep a minimum size. Without waveforms, all circles have the same size.
* **Scale.** `alt+wheel`, or **Increase marker size** and **Decrease marker size** in the view menu,
  scale the circles of the clusters. **Reset marker size** goes back to the default. The gray discs
  shrink with the circles, but do not grow, since they would cover each other.
* **Overlapping circles.** The circles of several clusters on one channel are side by side. A circle
  has a solid outline and a translucent fill, and small circles are drawn over large ones, so that
  you can see every circle where they overlap. Zoom in, or make the circles smaller, to separate
  them further.
* **Estimated positions.** **Toggle show unit positions** shows a single circle per cluster, at its
  estimated position on the probe, instead of one on each of its channels. The position is the one of
  the [Unit map view](#unit-map-view), with the same limits: the center of mass of the channels,
  weighted by the amplitude of the cluster's templates. The diameter shows the cluster's largest
  amplitude across channels. Clusters at nearly the same position are put side by side, at their
  own depth, so their distance along x is then not the estimated one. The status bar lists the
  clusters without a position, which are not drawn. This option is available in the Template GUI.
* **Toggle show labels** shows the channel labels.

The scale and the options are remembered.

#### Keyboard shortcuts

```text
Keyboard shortcuts for ProbeView

---------

Keyboard shortcuts
- change_marker_size                       alt+wheel


```

### Amplitude view

This view shows the amplitude of a selection of spikes belonging to the selected clusters, along with vertical histograms on the right.

**NOTE**: at the moment, **the `raw` amplitude type is extremely slow** as individual spike waveforms need to be fetched on demand from the raw data.

![image](https://user-images.githubusercontent.com/1942359/59875055-13568b00-93a0-11e9-923e-b069d3d78130.png)

#### Different types of amplitudes

You can toggle between different types of amplitudes by pressing `a`:

* `template`: the template amplitudes (stored in `amplitudes.npy`)
* `raw`: the raw spike waveform maximum amplitude on the peak channel (at the moment, extracted on the fly from the raw data file, so this is slow).
* `feature`: the spike amplitude on a specific dimension, by default the first PC component on the peak channel of the first selected cluster. **Alt+left-click** (x axis) or **Alt+right-click** (y axis) on a feature view subplot shows that dimension instead, and **Control+click** on a channel in the waveform view shows that channel. The choice applies until the next cluster selection, which starts again on the peak channel.

#### Number of spikes.

The parameter `controller.n_spikes_amplitudes=10000` bounds the selected
spikes per cluster. The default `controller.n_spikes_amplitudes_total=None`
preserves that budget for every selected cluster. Set the total to an integer
to share a fixed budget across the Amplitude View.
Choose **View settings** in the Amplitude View menu to edit the per-cluster,
optional shared total, and gray background budgets together. Changes take
effect immediately and are saved as global controller preferences.

*Note*: currently, this number is divided by 5 for the `raw` amplitudes, so as to keep loading delays reasonable.

This view supports splitting like in the feature view. When splitting, all spikes (and not just displayed spikes) are loaded before computing the spikes that belong to the lasso polygon. The lasso is previewed in orange in this view and the others, as in the feature view (see [Lasso preview](#lasso-preview)).

With exactly one cluster selected in Normal mode, you can also split by amplitude:
hold **Alt** and right-drag to place a horizontal threshold. Spikes with a
finite amplitude strictly below the threshold are highlighted in the Amplitude
View and, when individual spike waveforms are displayed, in the Waveform View.
Spikes exactly on the threshold remain in the upper group. Press `K` to split
the highlighted lower group. The split evaluates every eligible spike in the
cluster, not only the plotted or waveform samples, so the committed result
matches the active amplitude type and context. A threshold selecting no spikes
or the entire cluster is left in place and cannot be committed.

The threshold remains active after the drag so you can adjust it. Use
**Control+right-click** or **View > Clear amplitude split threshold** to clear
it; either action also clears the Amplitude View lasso. Threshold previews only
color individual waveform traces: mean and template waveforms are unchanged.

#### Waveform of a spike

**View > Toggle waveform on hover** shows the waveform of the spike under the
mouse cursor in a popup next to it, on the best channels of its cluster, with
the same median subtraction and raw data filter as the Waveform View. The
spikes of the selected clusters are found before the gray background spikes.
The waveform comes from the stored waveform subset or the raw data; without
either, no popup is shown. The popup is off by default, and the choice is
remembered across sessions.

#### Background spikes

Extra spikes beyond those of the selected clusters are shown in gray. These spikes come from clusters whose best channels include the first selected cluster's peak channel. The gray spikes come from all clusters that have some signal on the first selected cluster's peak channel, and not necessarily those for which the best channel corresponds exactly to that channel.

#### Time range

The time interval currently displayed in the trace view is shown as a vertical yellow bar. You can change the current time range with `Alt+left-click` in the amplitude view: that will automatically change the time range in the trace view.

#### Keyboard shortcuts

```text
Keyboard shortcuts for AmplitudeView

-------------

Keyboard shortcuts
- change_marker_size                       alt+wheel
- next_amplitudes_type                     a
- previous_amplitudes_type                 shift+a
- select_time                              alt+click
- select_x_dim                             shift+left click
- select_y_dim                             shift+right click


```


### Missed spikes view

This view estimates, for each selected cluster, how many of the unit's spikes were never
detected because their amplitude fell below the detection threshold. It implements the
false negatives from the threshold for detection (`f1n`) of Hill, Mehta and Kleinfeld (2011),
[Quality metrics to accompany spike sorting of extracellular signals](https://doi.org/10.1523/JNEUROSCI.0971-11.2011),
*J. Neurosci.* 31(24):8699–8705. Open it with **View > Add view > Add MissedSpikesView**; the layout remembers it.

Each subplot shows the histogram of a cluster's spike amplitudes, in spikes per bin of the
whole cluster, and the detection threshold as a vertical yellow line. A Gaussian is fitted to
the amplitudes above the threshold by maximum likelihood, taking into account that its tail
below the threshold is missing. The white curve is that fit, extended below the threshold:
the shaded area under it, left of the threshold, is the estimated number of missed spikes.
The text gives the cluster's number of spikes, then the missed spikes out of the estimated
total and their percentage, for example `missed ~3,995 of 23,995 (16.6%)`. It stays above the
histogram: where the subplots are small, it is shortened, down to the percentage.

* The amplitudes are those of the Amplitude View (`template` by default; switch with
  **View > Change amplitudes type**). `raw` amplitudes are not offered, as they would load
  the raw data of every sampled spike. Amplitudes that are mostly negative, such as some
  features, are used as magnitudes.
* The detection threshold is the lowest amplitude of each cluster, the edge of its
  histogram. To use a known threshold instead, choose **View > Set detection threshold**
  (`:mst 8`) in the units of the current amplitude type; spikes below it are not counted.
  `:mst auto` returns to the lowest amplitude. The threshold is remembered per amplitude
  type and per dataset.
* The fit uses an evenly spaced sample of `controller.n_spikes_detection = 10000` spikes
  per cluster, and the counts are scaled to the whole cluster.
* `uncertain fit` means that the fitted mean lies below the threshold, so that most of the
  distribution is extrapolated, or that the fit reached the bounds of its parameters. Fewer
  than 50 spikes are not fitted.

The view follows the split selections of the other views, as they change: a lasso in the
Feature or Amplitude View, the split boxes of the Waveform View, or the amplitude threshold
of the Amplitude View (**Alt**+right-drag). The spikes that the split would split off are
drawn in orange over the histogram, the curve and threshold become those of the spikes the
cluster would keep, and a `kept:` line gives their estimate. The Amplitude View threshold is
drawn as an orange line when both views show the same amplitude type. This shows how many
spikes a unit would be missing after removing its low-amplitude spikes.

With several clusters selected, the subplots are stacked and the y axis is not labeled.

#### Keyboard shortcuts

```text
Keyboard shortcuts for MissedSpikesView

----------------

Snippets
- set_detection_threshold                  :mst
- set_n_bins                               :msn


```


### Separability view

This view answers two questions from the sorter's PC features: *can these two clusters be told
apart?* and *how well is this cluster isolated from its neighbours?* Open it with
**Quality > Separability of the selected clusters** (`:separability`) or **View > Add view > Add
SeparabilityView**; the layout remembers it.

All its numbers are **estimates from a sample of spikes** (1,000 per cluster by default, evenly
spaced in the cluster and always the same ones), and they are **relative, not absolute**: the
sorter saves the principal components of every spike on a few channels only, computed its own
way, so the values depend on the sorter, on the channels and on the neighbours. Use them to
compare clusters within one recording, not against thresholds from the literature. The status
bar repeats this next to the numbers.

#### Two or more clusters: are they separable?

Each subplot compares the first selected cluster with one of the others (at most four). The
spikes of both clusters are projected on their **Fisher linear discriminant**, the axis of
feature space that separates the two clusters best given their covariances, and the two
histograms are drawn over each other in the colors of the clusters. The x axis is in pooled
standard deviations (the root mean square of those of the two clusters), with 0 (white line)
halfway between the two means.

The axis is the one of Hill, Mehta and Kleinfeld (2011), [Quality metrics to accompany spike
sorting of extracellular signals](https://doi.org/10.1523/JNEUROSCI.0971-11.2011), *J Neurosci*
31(24):8699–8705, figure 3C: `H = (Σₙ + Σₘ)⁻¹ (μₙ − μₘ)`, with the mean `μ` and the covariance
`Σ` of each cluster. Both clusters have the same weight, however many spikes they have. Three
things differ from that figure: the clusters are described by their PC features rather than by
their waveforms, every spike is projected on an axis found without it (see below), and each
histogram has an area of 1 unless **Normalize histograms** is off, which gives numbers of
spikes.

* **Two humps** are two separable clusters; **one lump** is a candidate for merging. Check the
  correlograms before merging: two neurons can have the same features.
* **d′** is the distance between the two means on that axis, divided by the root mean square of
  the two standard deviations. For two Gaussian clusters, d′ = 2 misclassifies about 16% of the
  spikes, d′ = 4 about 2%.
* **% misclassified** is the percentage of spikes on the wrong side of the midpoint, averaged
  over the two clusters so that it does not depend on their sizes. 50% is chance.
* Both are measured on spikes that were not used to find the axis: the axis is found on every
  other sampled spike and applied to the rest, and conversely. Without this, a discriminant in
  many dimensions would separate even two random halves of one cluster.
* The clusters are compared on the channels where at least half of the sampled spikes of both
  have features, at most 4 by default, and only spikes with features on all of them are used.
  The best channels of the two clusters are taken in turn, so the numbers do not depend on which
  cluster was selected first, nor on the other selected clusters.
  The second line of text gives the numbers of spikes and the channels; where the subplots are
  too small for it, only the first line is shown, so enlarge the view to see it. Clusters without such
  a channel, or with fewer than 10 such spikes, get a message instead of a number.

#### One cluster: how well is it isolated?

With one cluster selected, the view compares its sampled spikes with a sample of the spikes of
the **neighbouring clusters**: the clusters that have one of the compared channels among their
best channels, each giving the same fraction of its spikes (10 times as many spikes as for the
cluster, at most). Noise and multi-unit clusters count as neighbours; spikes that the sorter
did not detect cannot. The histograms are those of the squared Mahalanobis distance to the
center of the cluster, on a log10 axis, of its own spikes (in the cluster's color) and of the
other spikes (gray). The text gives:

* **Isolation distance**: the squared Mahalanobis distance of the *n*-th closest other spike,
  *n* being the number of spikes of the cluster (white line). Larger is better. It is `n/a`
  when the neighbours have fewer spikes than the cluster.
* **L-ratio**: the sum over the other spikes of the probability that a spike of the cluster
  lies that far from its center (the χ² survival function, with as many degrees of freedom as
  features), divided by the number of spikes of the cluster. Smaller is better.
* **NN hit rate**: the fraction of the 4 nearest neighbours of the cluster's spikes, in feature
  space, that belong to the cluster. Closer to 100% is better. It depends on how many own
  spikes there are for every other spike, so the larger of the two samples is thinned until
  both are the same fraction of their spikes; the text gives the numbers compared. Thinning
  lowers the rate somewhat, more so for a small cluster among many other spikes.

In a small view, the text is shortened to these three numbers, as `ID`, `L` and `NN`.

Isolation distance and L-ratio follow Schmitzer-Torbert, Jackson, Henze, Harris and Redish
(2005), [Quantitative measures of cluster quality for use in extracellular recordings](https://doi.org/10.1016/j.neuroscience.2004.09.066),
*Neuroscience* 131(1):1–11; with samples, the isolation distance is the corresponding quantile
of the sampled distances and the L-ratio sum is scaled to all other spikes. The nearest-neighbour
hit rate is the one of the Allen Institute and [SpikeInterface quality metrics](https://spikeinterface.readthedocs.io/en/latest/modules/qualitymetrics.html),
after Chung et al. (2017), [A fully automated approach to spike sorting](https://doi.org/10.1016/j.neuron.2017.08.030),
*Neuron* 95(6):1381–1394.

#### Previews, hovering and settings

* **Split previews**: with one cluster selected, a lasso in the Feature or Amplitude View, the
  split boxes of the Waveform View, or the amplitude threshold of the Amplitude View
  (**Alt**+right-drag) turns the view into a comparison of the spikes the split would split
  off (orange) with the spikes the cluster would keep: d′ tells whether the split separates two
  groups or cuts one lump in two. With several clusters selected, the view keeps comparing the
  clusters.
* **Merge preview** (`P`): the view shows the isolation of the cluster the merge would create.
* **Hovering** a histogram names its cluster and the heights of both histograms at that
  position in the status bar, and outlines the cluster's row in the cluster and similarity
  views.
* The view menu has **Set number of sampled spikes per cluster** (`:sepn 2000`),
  **Set number of histogram bins** (`:sepb 80`), **Set number of channels compared**
  (`:sepc 6`), **Normalize histograms** and **View settings** for all of them. With
  **Normalize histograms** checked (the default) every histogram has an area of 1, so that a
  small cluster shows next to a large one; unchecked, the heights are the estimated numbers of
  spikes of the whole cluster per bin. The settings are remembered.

The view only reads the features: it never changes clusters. It needs the features that the
sorter saved (`pc_features.npy`); it is not offered without them.

#### Keyboard shortcuts

```text
Keyboard shortcuts for SeparabilityView

----------------

Snippets
- Set number of channels compared          :sepc
- Set number of histogram bins             :sepb
- Set number of sampled spikes per cluster :sepn


```

### Similarity matrix view

Add this view with **View > Add view > SimilarityMatrixView**. It shows the similarity between
every pair of selected clusters, from both the cluster view and the similarity view, as a matrix
of colored cells with their values. When the selected clusters are on several shanks, taken from
the best channel of each cluster, there is one matrix per shank, and clusters of different shanks
are not compared.

The metric is the one chosen in [**Select > Similarity metric**](similarity.md). Press `X` or
`Shift+X`, or use the arrow buttons in the title bar of the view, to step through the other
metrics. The title bar shows the name of the metric, or the value of the cell under the mouse with
its metric. This changes the matrix only: the similarity view keeps its ranking and its selected
clusters. Choosing a metric in the **Select** menu applies it to the matrix again.

The matrix does not offer the peak channel metric, which gives 1 to every cluster it lists. While
the similarity view uses that metric, the matrix shows the first of the others, primary channel in
the Template GUI. Only a GUI with no other metric shows it in the matrix.

With the [d′ metric](similarity.md#d-similarity), the cells contain d′ itself, the number of
standard deviations between the two clusters in feature space, where a **smaller** number means more
similar clusters. The colors keep their meaning: yellow for a d′ of 0, dark purple for well separated
clusters. **Toggle sort by similarity** puts clusters with a small d′ next to each other.

The cell of a row and a column is the similarity of the cluster of the column to the cluster of
the row. The built-in metrics compare every pair, except that d′ leaves a cell empty when the two
clusters share no channel with features or have too few spikes. A metric added by a plugin leaves a
cell empty when it does not list the pair. All matrices share one color scale, from 0 (dark purple) to 1 (yellow); negative values
are drawn as 0. The view shows at most 50 clusters.

Rows and columns follow the selection order, the order in which the other views draw the
clusters. **Toggle sort by similarity** in the view menu reorders each matrix to put similar
clusters next to each other, using the leaf order of an average linkage clustering of the
similarities. The choice is remembered.

Move the mouse over a cell to show its two clusters in the other views, as if they alone were
selected, or over the label of a row or column to show that cluster. Their rows are outlined in the
cluster and similarity views at once, and the other views follow when the mouse rests. The selection
does not change, and moving the mouse out of the matrix shows all selected clusters again. The Trace
View, and a view where you are drawing a split, draw the other selected clusters in dark gray
instead. A view with **Toggle auto update** unchecked does not change.

Click a cell to select its two clusters. Clicking a label or the diagonal
does nothing.

```text
Keyboard shortcuts for SimilarityMatrixView

--------------------

Keyboard shortcuts
- next_similarity_metric                   x
- previous_similarity_metric               shift+x


```

### Cluster statistics view

This generic view shows histogram related to the selected clusters. Built-in statistics views include:

* Inter-spike intervals (computed using all spikes for the selected clusters)
* Instantaneous firing rate (computed using all spikes for the selected clusters)

The Firing Rate View does not sample or impose a spike budget. Its number of
bins and visible time range only control how all cluster spikes are grouped.
Choose **View settings** in the Firing Rate or ISI view menu to edit bin size
and the displayed range together. These parameters are dataset-local, so
values saved for one recording do not clip or coarsen a fresh dataset.
**Scale up** extends the Firing Rate View to the end of the recording at most, and **Reset the
scale** shows the whole recording, or the first 50 ms in the ISI View.

With several clusters selected, the subplots are stacked and every histogram fills its subplot,
whatever its height. The y axis is that of the lowest subplot, which shows the first cluster.

Amplitude and Firing Rate views display elapsed recording time on their x
axes. Choose **View > Recording time unit > Seconds**, **Minutes**, or **Hours**;
the setting is shared across compatible views and remembered between sessions.
Labels show no more than two decimal places and discard unnecessary trailing
zeroes. Unit selections update open views immediately and only change tick
labels: navigation, selection, ranges, and firing-rate bins remain in seconds.

![image](https://user-images.githubusercontent.com/1942359/58951704-193e5080-8792-11e9-873f-91a9115a9e7c.png)

#### Keyboard shortcuts

```text
Keyboard shortcuts for ISIView

-------

Keyboard shortcuts
- change_window_size                       ctrl+wheel

Snippets
- set_bin_size (ms)                        :isib
- set_n_bins                               :isin
- set_x_max (ms)                           :isimax
- set_x_min (ms)                           :isimin


```

```text
Keyboard shortcuts for FiringRateView

--------------

Keyboard shortcuts
- change_window_size                       ctrl+wheel

Snippets
- set_bin_size (s)                         :frb
- set_n_bins                               :frn
- set_x_max (s)                            :frmax
- set_x_min (s)                            :frmin


```


### Raster view

This view shows a raster plot of *all* clusters. The order of the rows depends on the sort in the cluster view. If filtering is enabled in the cluster view, only filtered in clusters are shown in the raster view.

![image](https://user-images.githubusercontent.com/1942359/58951801-599dce80-8792-11e9-83af-ba78f6a2437b.png)

Select a cluster with **Control+click**.

#### Keyboard shortcuts

```text
Keyboard shortcuts for RasterView

----------

Keyboard shortcuts
- change_marker_size                       alt+wheel
- decrease_marker_size                     ctrl+shift+-
- increase_marker_size                     ctrl+shift++
- select_cluster                           ctrl+click
- select_more                              shift+click
- switch_color_scheme                      shift+wheel


```


### Template view

This view shows all templates. The position of the templates depends on the sort in the cluster view. If filtering is enabled in the cluster view, only filtered in clusters are shown in the template view.

![image](https://user-images.githubusercontent.com/1942359/58951871-894cd680-8792-11e9-85bb-f14441a132b7.png)

Select a cluster with **Control+click**.

#### Keyboard shortcuts

```text
Keyboard shortcuts for TemplateView

------------

Keyboard shortcuts
- change_template_size                     ctrl+wheel
- decrease                                 ctrl+alt+-
- increase                                 ctrl+alt++
- select_cluster                           ctrl+click
- select_more                              shift+click
- switch_color_scheme                      shift+wheel


```


### Spike attribute view

A **spike attribute view** is a view automatically created for every `spike_somename.npy` file in the data directory, that contains as many 1D or 2D points as spikes. In other words, the array shape should be `(n_spikes,)` or `(n_spikes, 2)`:

* 1D array: the view shows time (x axis) versus the value (y axis) for every spike
* 2D array: the view shows the (x, y) values for every spike

In the following screenshot, a `spike_hello.npy` array containing `sin(spike_time)` was saved, and a `SpikeHelloView` was automatically created:

![image](https://user-images.githubusercontent.com/1942359/58956662-2a418e80-879f-11e9-8227-2c56db2965e4.png)

You can split clusters by drawing polygons in the spike attribute views, as in the feature, amplitude, and template feature views.

#### Keyboard shortcuts

```text
Keyboard shortcuts for ScatterView

-----------

Keyboard shortcuts
- change_marker_size                       alt+wheel


```


## IPython view

The **IPython view** is an interactive IPython console that runs in the GUI's process. It lets you interact with the data and the GUI interactively.

For convenience, the following variables are available in the GUI:

* `m`: the `TemplateModel` instance that represents the dataset.
* `c`: the `TemplateController` instance that links the model to the views.
* `s`: the `Supervisor` instance that handles the cluster and similarity views, the cluster assignments, the clustering actions, etc. The clustering process by itself (which spikes are assigned to which clusters) is managed by `s.clustering`, a `Clustering` instance.

![image](https://user-images.githubusercontent.com/1942359/58953022-96b79000-8795-11e9-9bdd-77523c1c099e.png)

You can use matplotlib to make quick plots in the IPython view, although it is better to write a custom view properly if you need to reuse it (see the developer section in this documentation).


## Color schemes

Some views come with a set of **color schemes** that attributes a color to each cluster (independently on whether it is selected or not), depending on some of its attributes like its depth, amplitude, firing rate, etc.

The default color schemes are:

* blank: uniform color for all clusters
* random: random color for each cluster
* cluster_group: good clusters are in green, others are in different levels of gray
* good_only: good clusters have the same colors as with random, others are gray
* depth: the cluster color depends on the probe depth
* firing_rate: the cluster color depends on the firing rate

With **Good only**, `Ctrl` selects good clusters only: `Ctrl+click` and `Ctrl+drag` in the Trace View, `Ctrl+click` in the Raster and Template Views, and the lasso in the Cluster Scatter, Unit Map and Cell Type Scatter Views. A click without `Ctrl` in the Trace View and the scatter views still selects any cluster. The selected clusters keep their selection colors, whatever their group.

A color scheme is defined by:

* a name,
* a function `cluster_id => value` that assigns a scalar value to every cluster. The value is then transformed into a color via the colormap,
* a colormap, either the name of one of the builtin colormaps (see below), or a `N*3` array,
* (optional) categorical, a boolean indicating whether the color map is categorical (one value = one color), or continuous (interpolation)
* (optional) logarithmic, a boolean indicating wwhether the values used to compute the color map should be logarithmically transformed.
* (optional) cluster_filter, a function `cluster_id => bool` for a color scheme that highlights some of the clusters only: `Ctrl` selects these clusters only, as with good_only.

The builtin colormaps are:

* blank: uniform gray color
* default: color of the selected clusters
* cluster_group: green for good clusters, different levels of gray for the other groups
* categorical: `glasbey_bw_minc_20_minl_30` (one different color per categorical value)
* rainbow: `rainbow_bgyr_35_85_c73`
* linear: `linear_wyor_100_45_c55`
* diverging: `diverging_linear_bjy_30_90_c45`

phy uses the [colorcet](https://colorcet.holoviz.org/) library to define the colormaps. You can also use it to define other colorcet colormaps, or define brand new colormap arrays.

You can write a plugin to define your own color schemes.
