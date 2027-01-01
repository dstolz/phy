# Using the graphical interface

This page explains the interaction model shared by the Template GUI views. For a description of
each plot, see the [views reference](visualization.md). For a worked first session, start with the
[quickstart](quickstart.md).

## Main window

The main window contains the Cluster and Similarity tables, a menu and two toolbar rows, a status
bar, and dockable graphical views. Use the **View** menu to add another view. Views can be resized,
tabbed, floated outside the main window, duplicated, or closed.

### Toolbars

The first toolbar row moves through clusters: the arrows after **Clusters** move through the
Cluster View, and those after **Similar** through the Similarity View. The numbered buttons, such as
**1 Overview**, switch between [view layouts](#view-layouts). The small buttons after **Quality** are
the functions of the **Quality** menu, in the same order. The second row changes
clusters: Merge mode, Merge, Split, the cluster groups, Label, Noise rules, Preview outliers,
[Accept predictions](clustering.md#choosing-the-threshold),
[Unclassify all](clustering.md#starting-again-from-unclassified-units), Undo, Redo, and Save. A
group button such as **Good** moves the Cluster View selection; its arrow moves the Similarity View
selection or every selected cluster instead. Hover over a button to see what it does and its keyboard
shortcuts.

The colors of the toolbar icons have a meaning. Blue and red dots are the first and the second
selected cluster, as in the views, and the purple dot of **Merge** is the cluster they make. Blue
arrows move through the Cluster View, and purple ones through the Similarity View. Among the groups,
green is good, amber multi-unit activity, red noise, and a grey question mark unsorted.

Right-click a toolbar to hide a row, or drag a row by its handle to move it. Check **View > Small
toolbar icons** to make the icons of both rows smaller. Uncheck **View > Toolbar button text** to
show only the icons, for example when the second row does not fit in the window: the buttons of the
view layouts then show only their number. The tooltips still name every button. phy remembers both
choices.

Each graphical view has controls for:

* opening its view-specific menu;
* taking a screenshot, saved by default under `~/.phy/screenshots/`;
* enabling or disabling automatic refresh after cluster selection changes;
* closing the view.

The arrangement and most view settings are restored the next time phy opens.

### Button bars

Every view that has functions in its menu, and each cluster table, has a bar of small buttons for
them. Hover over a button to see what it does and its keyboard shortcuts. A highlighted button is an
option that is on, and a button with a small down arrow opens a list of choices.

Choose when the bars are shown in **View > Button bars**:

* **Always visible**: in a row below the title bar of every view.
* **Show on hover** (the default): in the title bar, while the mouse is over the view. The buttons
  neither cover the plot nor change its size.
* **Hidden**: only the menus and the keyboard shortcuts remain.

The arrow on the left of a title bar opens and closes the row of buttons of that view only, whatever
the choice is. Right-click it to change the choice for all views. phy remembers both.

In a narrow view, the buttons that do not fit are listed under the **…** button at the end of the
bar.

### View layouts

The Template GUI has four layouts, which show different views for different steps of the curation.
Switch between them with the numbered buttons in the first toolbar row, `Alt+1` to `Alt+4`,
**View > Layouts**, or the `:l1` to `:l4` snippets:

| Layout | Default views, beside the Cluster and Similarity tables | Use |
|---|---|---|
| 1 Overview | the arrangement of the window before you use another layout | general work |
| 2 Compare | Waveform, Correlogram, Similarity Matrix, Feature, Amplitude | decide on a merge |
| 3 Quality | Waveform, Probe, Amplitude, Firing Rate, Correlogram, ISI, Missed Spikes | judge one unit |
| 4 Traces | a large Trace View, Amplitude, Waveform, Probe | look at the raw data |

To change a layout, switch to it and arrange the window: move, resize, tab, close or add views.
There is nothing to save. The layout keeps its last arrangement when you switch to another one and
when you close phy. phy always opens with layout 1. The layouts are shared by all your datasets.

Each layout also remembers which units the Cluster View shows: all units, good units only,
unclassified units only (`F`, or the button with the filter icon in the first toolbar row), or those
that match a [filter](#sorting-and-filtering) of your own. For example, you can show only the good
units in **3 Quality** and all units in **1 Overview**. A layout shows all units until you change
this in it. The selected clusters stay selected when you switch, even if the other layout hides them
in the table.

Right-click a layout button for more options:

* **Rename** the layout;
* **Replace with current layout** copies the arrangement on screen, and which units the Cluster View
  shows, to that layout;
* **Reset to default** restores the default name and arrangement, and shows all units.

The layouts show the same views, so a setting such as the scaling of the Waveform View applies in
all of them. **View > Add view** shows the view again if only the current layout hides it, and adds
a second one otherwise. Hidden views are not redrawn until a layout shows them. Merge View
stays open when you switch layouts in Merge mode.

### View settings

Open a plot's view-specific menu and choose **View settings**, or click the gear in its
[button bar](#button-bars), to edit related parameters together:

* Waveform, Amplitude, and Correlogram views expose independent per-cluster
  spike budgets and an optional shared total budget.
* The Amplitude View also exposes its gray background-spike budget.
* The Correlogram View also exposes bin size, window size, and refractory
  period.
* Firing Rate and ISI views expose bin size and the displayed range. These
  views use every spike in the displayed clusters and therefore have no
  spike-sampling budget.

Enabled budget checkboxes map directly to integer controller settings.
Disabling one maps that setting to `None`. Changes apply and replot
immediately. The existing snippets and mouse-wheel controls remain available
for quick single-setting changes.

## Selecting clusters

The Cluster View contains the primary selection. The first selected cluster is blue, the second
red, and subsequent clusters use additional colors that are shared by the plots.

* Click a row to select it.
* Control-click or Command-click, depending on the platform's normal table behavior, to select
  additional rows.
* Shift-click to select a range.
* Right-click a Cluster View row to transfer it to Similarity without discarding the rest of
  the selection. Right-click a Similarity row to transfer it into the primary selection. A cluster
  that is not among the similar ones gets a row in the Similarity View, without a similarity.
* Type `:c 12 34` to select clusters by ID.

The Similarity View contains candidates relative to the primary Cluster View selection.
Right-clicking a Similarity View row promotes it into the primary selection while
preserving the current comparison. See [Similarity and the wizard](similarity.md) for the complete
workflow.

Press `V` to stage the current selections in Merge View. It opens below Cluster View and reuses the
same dock, placement, and size while toggling the mode or changing propositions. In this temporary
mode, Cluster View is dimmed and
read-only but remains scrollable, every Merge View row is included in the pending merge, and
Similarity View remains available for exploring additional candidates. Right-click or drag
rows between Merge and Similarity views, or drag inside Merge View to reorder candidates. Press `G`
to commit or `V` to cancel. See
[Staging candidates in Merge View](clustering.md#staging-candidates-in-merge-view).

When a Template GUI dataset provides `curation.json` merge suggestions, the
persistent **Merge Propositions** table is a button-free review queue. Clicking
a pending row immediately opens it in Merge View and atomically replaces any active merge
workspace; clicking a nonactionable row only highlights it after cancelling the
workspace. See [Reviewing merge propositions](clustering.md#reviewing-merge-propositions).

## Sorting and filtering

Click a Cluster View column header to sort the table by that column alone, and click it again to
reverse the order. Ctrl+click (Cmd+click on macOS) a header to add that column as the next sort key:
rows that tie on the earlier keys are ordered by it. Ctrl+click a column that is already a key to
reverse that key without changing its rank. To list clusters by decreasing spike count and clusters
with equal counts by shank, click `n_spikes` twice, then Ctrl+click `shank`. With several keys, each
key's header shows its rank and direction (`n_spikes 1▼`, `shank 2▲`; ▲ is ascending, ▼ is
descending), and hovering over a header lists every key. A plain click drops the extra keys again.
phy remembers the Cluster View sort across sessions.

Enter a boolean expression in the filter box and press Enter to restrict the visible clusters:

```text
group == 'good'
n_spikes > 10000
group != 'noise' && depth >= 1000
```

Press Escape to clear the filter (if spikes are being selected for a split, the first press clears
that selection instead: see [Splitting clusters](clustering.md#splitting-clusters)). The `:s` and `:f` snippets provide keyboard-driven sorting and
filtering. Filtering and sorting also control the order and contents of global views such as the
Raster and Template views.

A bare cluster ID followed by Enter selects and centers that exact row, clearing an expression
filter if necessary. Missing IDs leave the current table state unchanged. Drag table headers to
rearrange columns; Cluster, Similarity, and Merge layouts are remembered independently. The ID
column can move but cannot be hidden.

## Common plot interactions

Most graphical views share these controls:

* left-drag to pan;
* right-drag or use the wheel to zoom;
* double-click to reset pan and zoom;
* Control-wheel to change scaling where supported;
* Alt-wheel to change marker size in scatter-like views;
* Shift-wheel to change the color scheme in color-enabled views.

View-specific controls appear in the view menu and in the
[shortcut reference](shortcuts.md). Press `H` or choose **Help > Show shortcuts and commands** to
open the bindings active in the current session.

## Automatic updates and large selections

Disable a view's automatic update when an expensive plot should remain fixed while you inspect
other clusters. Some views cap the number of selected clusters they display for responsiveness.
The Correlogram View, for example, displays the first 20 selected clusters by default. See
[Performance and spike sampling](performance.md) for the distinction between display limits and
spike-computation limits.

## GUI state

phy saves two kinds of state:

* global Template GUI state in `~/.phy/TemplateGUI/state.json`;
* dataset-specific state and cache in `<dataset>/.phy/`.

Dataset-specific values override global values. Use `--clear-state` to reset view layout and saved
settings, and `--clear-cache` to rebuild dataset computations:

```bash
phy template-gui params.py --clear-state
phy template-gui params.py --clear-cache
```

Spike-budget controller settings are global and carry across datasets.
Correlogram bin/window/refractory settings and Firing Rate/ISI bin/range
settings are dataset-specific, because appropriate display scales can depend
on the recording.

For more detail, see [Configuration and customization](configuration.md).
