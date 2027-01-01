# API documentation of phy

phy: interactive visualization and manual spike sorting of large-scale ephys data.

## Table of contents

### [phy.utils](#phyutils)

* [phy.utils.add_alpha](#phyutilsadd_alpha)
* [phy.utils.attach_plugins](#phyutilsattach_plugins)
* [phy.utils.ensure_dir_exists](#phyutilsensure_dir_exists)
* [phy.utils.load_json](#phyutilsload_json)
* [phy.utils.load_master_config](#phyutilsload_master_config)
* [phy.utils.load_pickle](#phyutilsload_pickle)
* [phy.utils.phy_config_dir](#phyutilsphy_config_dir)
* [phy.utils.read_python](#phyutilsread_python)
* [phy.utils.read_text](#phyutilsread_text)
* [phy.utils.read_tsv](#phyutilsread_tsv)
* [phy.utils.save_json](#phyutilssave_json)
* [phy.utils.save_pickle](#phyutilssave_pickle)
* [phy.utils.selected_cluster_color](#phyutilsselected_cluster_color)
* [phy.utils.write_text](#phyutilswrite_text)
* [phy.utils.write_tsv](#phyutilswrite_tsv)
* [phy.utils.Bunch](#phyutilsbunch)
* [phy.utils.ClusterColorSelector](#phyutilsclustercolorselector)
* [phy.utils.Context](#phyutilscontext)
* [phy.utils.IPlugin](#phyutilsiplugin)


### [phy.gui](#phygui)

* [phy.gui.busy_cursor](#phyguibusy_cursor)
* [phy.gui.create_app](#phyguicreate_app)
* [phy.gui.input_dialog](#phyguiinput_dialog)
* [phy.gui.is_high_dpi](#phyguiis_high_dpi)
* [phy.gui.message_box](#phyguimessage_box)
* [phy.gui.prompt](#phyguiprompt)
* [phy.gui.require_qt](#phyguirequire_qt)
* [phy.gui.run_app](#phyguirun_app)
* [phy.gui.screen_size](#phyguiscreen_size)
* [phy.gui.screenshot](#phyguiscreenshot)
* [phy.gui.thread_pool](#phyguithread_pool)
* [phy.gui.view_settings_dialog](#phyguiview_settings_dialog)
* [phy.gui.Actions](#phyguiactions)
* [phy.gui.Debouncer](#phyguidebouncer)
* [phy.gui.DockWidget](#phyguidockwidget)
* [phy.gui.GUI](#phyguigui)
* [phy.gui.GUIState](#phyguiguistate)
* [phy.gui.IPythonView](#phyguiipythonview)
* [phy.gui.KeyValueWidget](#phyguikeyvaluewidget)
* [phy.gui.Snippets](#phyguisnippets)
* [phy.gui.Table](#phyguitable)
* [phy.gui.ViewLayouts](#phyguiviewlayouts)
* [phy.gui.ViewSettingsDialog](#phyguiviewsettingsdialog)
* [phy.gui.Worker](#phyguiworker)


### [phy.plot](#phyplot)

* [phy.plot.Subplot](#phyplotsubplot)
* [phy.plot.extend_bounds](#phyplotextend_bounds)
* [phy.plot.get_linear_x](#phyplotget_linear_x)
* [phy.plot.Axes](#phyplotaxes)
* [phy.plot.AxisLocator](#phyplotaxislocator)
* [phy.plot.BaseCanvas](#phyplotbasecanvas)
* [phy.plot.BaseLayout](#phyplotbaselayout)
* [phy.plot.BaseVisual](#phyplotbasevisual)
* [phy.plot.BatchAccumulator](#phyplotbatchaccumulator)
* [phy.plot.Boxed](#phyplotboxed)
* [phy.plot.GLSLInserter](#phyplotglslinserter)
* [phy.plot.Grid](#phyplotgrid)
* [phy.plot.HistogramVisual](#phyplothistogramvisual)
* [phy.plot.ImageVisual](#phyplotimagevisual)
* [phy.plot.Lasso](#phyplotlasso)
* [phy.plot.LineVisual](#phyplotlinevisual)
* [phy.plot.PanZoom](#phyplotpanzoom)
* [phy.plot.PlotCanvas](#phyplotplotcanvas)
* [phy.plot.PlotVisual](#phyplotplotvisual)
* [phy.plot.PolygonVisual](#phyplotpolygonvisual)
* [phy.plot.Range](#phyplotrange)
* [phy.plot.Scale](#phyplotscale)
* [phy.plot.ScatterVisual](#phyplotscattervisual)
* [phy.plot.TextVisual](#phyplottextvisual)
* [phy.plot.TransformChain](#phyplottransformchain)
* [phy.plot.Translate](#phyplottranslate)
* [phy.plot.UniformPlotVisual](#phyplotuniformplotvisual)
* [phy.plot.UniformScatterVisual](#phyplotuniformscattervisual)


### [phy.cluster](#phycluster)

* [phy.cluster.estimate_missed_spikes](#phyclusterestimate_missed_spikes)
* [phy.cluster.select_traces](#phyclusterselect_traces)
* [phy.cluster.waveform_error_bands](#phyclusterwaveform_error_bands)
* [phy.cluster.AmplitudeView](#phyclusteramplitudeview)
* [phy.cluster.CellTypeScatterView](#phyclustercelltypescatterview)
* [phy.cluster.ClusterMeta](#phyclusterclustermeta)
* [phy.cluster.ClusterScatterView](#phyclusterclusterscatterview)
* [phy.cluster.ClusterView](#phyclusterclusterview)
* [phy.cluster.Clustering](#phyclusterclustering)
* [phy.cluster.CorrelogramView](#phyclustercorrelogramview)
* [phy.cluster.FeatureView](#phyclusterfeatureview)
* [phy.cluster.FiringRateView](#phyclusterfiringrateview)
* [phy.cluster.HistogramView](#phyclusterhistogramview)
* [phy.cluster.ISIView](#phyclusterisiview)
* [phy.cluster.ManualClusteringView](#phyclustermanualclusteringview)
* [phy.cluster.MissedSpikesView](#phyclustermissedspikesview)
* [phy.cluster.ProbeView](#phyclusterprobeview)
* [phy.cluster.RasterView](#phyclusterrasterview)
* [phy.cluster.ScatterView](#phyclusterscatterview)
* [phy.cluster.SeparabilityView](#phyclusterseparabilityview)
* [phy.cluster.SimilarityMatrixView](#phyclustersimilaritymatrixview)
* [phy.cluster.SimilarityView](#phyclustersimilarityview)
* [phy.cluster.Supervisor](#phyclustersupervisor)
* [phy.cluster.TemplateView](#phyclustertemplateview)
* [phy.cluster.TraceImageView](#phyclustertraceimageview)
* [phy.cluster.TraceView](#phyclustertraceview)
* [phy.cluster.UnitMapView](#phyclusterunitmapview)
* [phy.cluster.UpdateInfo](#phyclusterupdateinfo)
* [phy.cluster.WaveformSplitBox](#phyclusterwaveformsplitbox)
* [phy.cluster.WaveformView](#phyclusterwaveformview)


### [phy.apps](#phyapps)

* [phy.apps.add_default_handler](#phyappsadd_default_handler)
* [phy.apps.capture_exceptions](#phyappscapture_exceptions)
* [phy.apps.exceptionHandler](#phyappsexceptionhandler)
* [phy.apps.BaseController](#phyappsbasecontroller)
* [phy.apps.FeatureMixin](#phyappsfeaturemixin)
* [phy.apps.Path](#phyappspath)
* [phy.apps.QtDialogLogger](#phyappsqtdialoglogger)
* [phy.apps.TemplateMixin](#phyappstemplatemixin)
* [phy.apps.TraceMixin](#phyappstracemixin)
* [phy.apps.WaveformMixin](#phyappswaveformmixin)


### [phy.apps.template](#phyappstemplate)

* [phy.apps.template.from_sparse](#phyappstemplatefrom_sparse)
* [phy.apps.template.get_template_params](#phyappstemplateget_template_params)
* [phy.apps.template.load_model](#phyappstemplateload_model)
* [phy.apps.template.template_describe](#phyappstemplatetemplate_describe)
* [phy.apps.template.template_gui](#phyappstemplatetemplate_gui)
* [phy.apps.template.TemplateController](#phyappstemplatetemplatecontroller)
* [phy.apps.template.TemplateModel](#phyappstemplatetemplatemodel)


### [phy.apps.kwik](#phyappskwik)

* [phy.apps.kwik.kwik_describe](#phyappskwikkwik_describe)
* [phy.apps.kwik.kwik_gui](#phyappskwikkwik_gui)
* [phy.apps.kwik.KwikController](#phyappskwikkwikcontroller)




## phy.utils

Utilities: plugin system, event system, configuration system, profiling, debugging, caching,
basic read/write functions.

---

#### phy.utils.add_alpha


**`phy.utils.add_alpha(c, alpha=1.0)`**

Add an alpha channel to an RGB color.

**Parameters**


* `c : array-like (2D, shape[1] == 3) or 3-tuple`

* `alpha : float`

---

#### phy.utils.attach_plugins


**`phy.utils.attach_plugins(controller, plugins=None, config_dir=None, dirs=None)`**

Attach plugins to a controller object.

Attached plugins are those found in the user configuration file for the given gui_name or
class name of the Controller instance, plus those specified in the plugins keyword argument.

**Parameters**


* `controller : object`
    The controller object that will be passed to the `attach_to_controller()` plugins methods.

* `plugins : list of str`
    List of plugin names to attach in addition to those found in the user configuration file.

* `config_dir : str`
    Path to the user configuration file. By default, the directory is `~/.phy/`.

---

#### phy.utils.ensure_dir_exists


**`phy.utils.ensure_dir_exists(path)`**

Ensure a directory exists, and create it otherwise.

---

#### phy.utils.load_json


**`phy.utils.load_json(path)`**

Load a JSON file.

---

#### phy.utils.load_master_config


**`phy.utils.load_master_config(config_dir=None)`**

Load a master Config file from the user configuration file (by default, this is
`~/.phy/phy_config.py`).

---

#### phy.utils.load_pickle


**`phy.utils.load_pickle(path)`**

Load a pickle file using joblib.

---

#### phy.utils.phy_config_dir


**`phy.utils.phy_config_dir()`**

Return the absolute path to the phy user directory. By default, `~/.phy/`.

---

#### phy.utils.read_python


**`phy.utils.read_python(path)`**

Read a Python file.

**Parameters**


* `path : str or Path`

**Returns**


* `metadata : dict`
    A dictionary containing all variables defined in the Python file (with `exec()`).

---

#### phy.utils.read_text


**`phy.utils.read_text(path)`**

Read a text file.

---

#### phy.utils.read_tsv


**`phy.utils.read_tsv(path)`**

Read a CSV/TSV file.

**Returns**


* `data : list of dicts`

---

#### phy.utils.save_json


**`phy.utils.save_json(path, data)`**

Save a dictionary to a JSON file.

Support NumPy arrays and QByteArray objects. NumPy arrays are saved as base64-encoded strings,
except for 1D arrays with less than 10 elements, which are saved as a list for human
readability.

---

#### phy.utils.save_pickle


**`phy.utils.save_pickle(path, data)`**

Save data to a pickle file using joblib.

---

#### phy.utils.selected_cluster_color


**`phy.utils.selected_cluster_color(i, alpha=1.0)`**

Return the color, as a 4-tuple, of the i-th selected cluster.

---

#### phy.utils.write_text


**`phy.utils.write_text(path, contents)`**

Write a text file.

---

#### phy.utils.write_tsv


**`phy.utils.write_tsv(path, data, first_field=None, exclude_fields=(), n_significant_figures=4)`**

Write a CSV/TSV file.

**Parameters**


* `data : list of dicts`

* `first_field : str`
    The name of the field that should come first in the file.

* `exclude_fields : list-like`
    Fields present in the data that should not be saved in the file.

* `n_significant_figures : int`
    Number of significant figures used for floating-point numbers in the file.

---

### phy.utils.Bunch

A subclass of dictionary with an additional dot syntax.

---

#### Bunch.copy


**`Bunch.copy(self)`**

Return a new Bunch instance which is a copy of the current Bunch instance.

---

### phy.utils.ClusterColorSelector

Assign a color to clusters depending on cluster labels or metrics.

---

#### ClusterColorSelector.get


**`ClusterColorSelector.get(self, cluster_id, alpha=None)`**

Return the RGBA color of a single cluster.

---

#### ClusterColorSelector.get_colors


**`ClusterColorSelector.get_colors(self, cluster_ids, alpha=1.0)`**

Return the RGBA colors of some clusters.

---

#### ClusterColorSelector.get_values


**`ClusterColorSelector.get_values(self, cluster_ids)`**

Get the values of clusters for the selected color field..

---

#### ClusterColorSelector.map


**`ClusterColorSelector.map(self, values)`**

Convert values to colors using the selected colormap.

**Parameters**


* `values : array-like (1D)`

**Returns**


* `colors : array-like (2D, shape[1] == 3)`

---

#### ClusterColorSelector.set_cluster_ids


**`ClusterColorSelector.set_cluster_ids(self, cluster_ids)`**

Precompute the value range for all clusters.

---

#### ClusterColorSelector.set_color_mapping


**`ClusterColorSelector.set_color_mapping(self, fun=None, colormap=None, categorical=None, logarithmic=None)`**

Set the field used to choose the cluster colors, and the associated colormap.

**Parameters**


* `fun : function`
    Function cluster_id => value

* `colormap : array-like`
    A `(N, 3)` array with the colormaps colors

* `categorical : boolean`
    Whether the colormap is categorical (one value = one color) or continuous (values
    are continuously mapped from their initial interval to the colors).

* `logarithmic : boolean`
    Whether to use a logarithmic transform for the mapping.

---

### phy.utils.Context

Handle function disk and memory caching with joblib.

Memcaching a function is used to save *in memory* the output of the function for all
passed inputs. Input should be hashable. NumPy arrays are supported. The contents of the
memcache in memory can be persisted to disk with `context.save_memcache()` and
`context.load_memcache()`.

Caching a function is used to save *on disk* the output of the function for all passed
inputs. Input should be hashable. NumPy arrays are supported. This is to be preferred
over memcache when the inputs or outputs are large, and when the computations are longer
than loading the result from disk.

**Constructor**


* `cache_dir : str`
    The directory in which the cache will be created.

* `verbose : int`
    The verbosity level passed to joblib Memory.

**Examples**

```python
@context.memcache
def my_function(x):
    return x * x

@context.cache
def my_function(x):
    return x * x
```

---

#### Context.cache


**`Context.cache(self, f)`**

Cache a function using the context's cache directory.

---

#### Context.load


**`Context.load(self, name, location='local')`**

Load a dictionary saved in the cache directory.

**Parameters**


* `name : str`
    The name of the object to save to disk.

* `location : str`
    Can be `local` or `global`.

---

#### Context.load_memcache


**`Context.load_memcache(self, name)`**

Load the memcache from disk (pickle file), if it exists.

---

#### Context.memcache


**`Context.memcache(self, f)`**

Cache a function in memory using an internal dictionary.

---

#### Context.save


**`Context.save(self, name, data, location='local', kind='json')`**

Save a dictionary in a JSON/pickle file within the cache directory.

**Parameters**


* `name : str`
    The name of the object to save to disk.

* `data : dict`
    Any serializable dictionary that will be persisted to disk.

* `location : str`
    Can be `local` or `global`.

* `kind : str`
    Can be `json` or `pickle`.

---

#### Context.save_memcache


**`Context.save_memcache(self)`**

Save the memcache to disk using pickle.

---

### phy.utils.IPlugin

All plugin classes should derive from this class.

Plugin classes should just implement a method `attach_to_controller(self, controller)`.

---

## phy.gui

GUI routines.

---

#### phy.gui.busy_cursor


**`phy.gui.busy_cursor(activate=True)`**

Context manager displaying a busy cursor during a long command.

---

#### phy.gui.create_app


**`phy.gui.create_app()`**

Create a Qt application.

---

#### phy.gui.input_dialog


**`phy.gui.input_dialog(title, sentence, text=None)`**

Display a dialog with a text box.

**Parameters**


* `title : str`
    Title of the dialog.

* `sentence : str`
    Message of the dialog.

* `text : str`
    Default text in the text box.

---

#### phy.gui.is_high_dpi


**`phy.gui.is_high_dpi()`**

Return whether the screen has a high density.

Note: currently, this only returns whether the screen width is greater than an arbitrary
value chosen at 3000.

---

#### phy.gui.message_box


**`phy.gui.message_box(message, title='Message', level=None)`**

Display a message box.

**Parameters**

* `message : str`

* `title : str`

* `level : str`
    information, warning, or critical

---

#### phy.gui.prompt


**`phy.gui.prompt(message, buttons=('yes', 'no'), title='Question')`**

Display a dialog with several buttons to confirm or cancel an action.

**Parameters**


* `message : str`
    Dialog message.

* `buttons : tuple`
    Name of the standard buttons to show in the prompt: yes, no, ok, cancel, close, etc.
    See the full list at https://doc.qt.io/qt-5/qmessagebox.html#StandardButton-enum

* `title : str`
    Dialog title.

---

#### phy.gui.require_qt


**`phy.gui.require_qt(func)`**

Function decorator to specify that a function requires a Qt application.

Use this decorator to specify that a function needs a running
Qt application before it can run. An error is raised if that is not
the case.

---

#### phy.gui.run_app


**`phy.gui.run_app()`**

Run the Qt application.

---

#### phy.gui.screen_size


**`phy.gui.screen_size()`**

Return the screen size as a tuple (width, height).

---

#### phy.gui.screenshot


**`phy.gui.screenshot(widget, path=None, dir=None)`**

Save a screenshot of a Qt widget to a PNG file.

By default, the screenshots are saved in `~/.phy/screenshots/`.

**Parameters**


* `widget : Qt widget`
    Any widget to capture (including OpenGL widgets).

* `path : str or Path`
    Path to the PNG file.

---

#### phy.gui.thread_pool


**`phy.gui.thread_pool()`**

Return a QThreadPool instance that can `start()` Worker instances for multithreading.

**Example**

```python
w = Worker(print, "hello world")
thread_pool().start(w)
```

---

#### phy.gui.view_settings_dialog


**`phy.gui.view_settings_dialog(title, fields, parent=None, validate=None)`**

Show a typed settings dialog and return its values, or ``None`` when cancelled.

``validate`` may return an error message. The dialog remains open until the
values are valid or the user cancels it.

---

### phy.gui.Actions

Group of actions bound to a GUI.

This class attaches to a GUI and implements the following features:

* Add and remove actions
* Keyboard shortcuts for the actions
* Display all shortcuts
* Describe mouse gestures in the GUI's reference of shortcuts and commands

**Constructor**


* `gui : GUI instance`

* `name : str`
    Name of this group of actions.

* `menu : str`
    Name of the GUI menu that will contain the actions.

* `submenu : str`
    Name of the GUI submenu that will contain the actions.

* `default_shortcuts : dict`
    Map action names to keyboard shortcuts (regular strings).

* `default_snippets : dict`
    Map action names to snippets (regular strings).

---

#### Actions.add


**`Actions.add(self, callback=None, name=None, shortcut=None, alias=None, prompt=False, n_args=None, docstring=None, menu=None, submenu=None, view=None, view_submenu=None, verbose=True, checkable=False, checked=False, set_busy=False, prompt_default=None, parser=None, show_shortcut=True, icon=None, toolbar=False, tooltip=None, view_button=True, button_order=0)`**

Add an action with a keyboard shortcut.

**Parameters**


* `callback : function`
    Take no argument if checkable is False, or a boolean (checked) if it is True

* `name : str`
    Action name, the callback's name by default.

* `shortcut : str`
    The keyboard shortcut for this action.

* `alias : str`
    Snippet, the name by default.

* `prompt : boolean`
    Whether this action should display a dialog with an input box where the user can
    write arguments to the callback function.

* `n_args : int`
    If prompt is True, specify the number of expected arguments.

* `set_busy : boolean`
    Whether to use a busy cursor while performing the action.

* `prompt_default : str`
    The default text in the input text box, if prompt is True.

* `parser : function`
    Take the text that the user writes after the name of a snippet or in the dialog, and
    return the tuple of arguments of the callback function. By default, the words of the
    text are the arguments: a word can be a number, a text, a range of ids (`3-6`), or a
    list (`a,b`). An action that takes a text as is, such as an expression, needs
    `phy.gui.actions.parse_text`.

* `docstring : str`
    The action docstring, to be displayed in the status bar when hovering over the action
    item in the menu. By default, the function's docstring.

* `menu : str`
    The name of the menu where the action should be added. It is automatically created
    if it doesn't exist.

* `submenu : str`
    The name of the submenu where the action should be added. It is automatically created
    if it doesn't exist.

* `view : QWidget`
    A view that belongs to the GUI, if the actions are to be added to the view's menu bar.

* `view_submenu : str`
    The name of a submenu in the view menu.

* `checkable : boolean`
    Whether the action is checkable (toggle on/off).

* `checked : boolean`
    Whether the checkable action is initially checked or not.

* `show_shortcut : boolean`
    Whether to show the shortcut in the Help action that displays all GUI shortcuts.

* `icon : str`
    Hexadecimal code of the font-awesome icon. The icon of a view action is the one of its
    button in the button bar of the view. It can be two codes joined by `+`, as in
    `f53f+f0da`: the second icon is drawn small in the corner of the first one. The
    other actions, shown in the menus and the toolbars of the GUI, can also have a color
    icon: a name in `phy.gui.icons.ICONS`, such as `merge`.

* `toolbar : boolean`
    Whether to add the action to the toolbar.

* `tooltip : str`
    A short description shown when hovering over the action in a toolbar or in the button
    bar of a view, followed by the action's keyboard shortcuts. The action name by default.

* `view_button : boolean`
    Whether a view action has a button in the button bar of the view.

* `button_order : int`
    The buttons of a view are in the order of its menu, but those with a lower number come
    first. In a narrow view, the last buttons are the ones that do not fit.

---

#### Actions.add_mouse_gesture


**`Actions.add_mouse_gesture(self, name, gesture, docstring)`**

Describe a mouse gesture in the GUI's reference of shortcuts and commands
(**Help > Show shortcuts and commands**).

A view handles its mouse gestures in its mouse event handlers, so this only adds a row
to the reference: it creates no action, menu item or keyboard shortcut.

**Parameters**


* `name : str`
    Name of the gesture, shown like an action name: `draw_split_box` is shown as
    "Draw split box".

* `gesture : str`
    The keys and mouse buttons of the gesture, for example `alt+left drag`.

* `docstring : str`
    What the gesture does.

---

#### Actions.add_view_submenu


**`Actions.add_view_submenu(self, name, icon=None, tooltip=None, button_order=None, view=None)`**

Add a submenu to the menu of the view, or get it if it exists, and return it.

Actions go into a submenu with `add(..., view_submenu=name)`, which creates it if needed.
This method also sets how the button bar of the view shows the submenu.

**Parameters**


* `name : str`
    Name of the submenu.

* `icon : str`
    Hexadecimal code of the font-awesome icon of its button (see `add()`).

* `tooltip : str`
    A short description shown when hovering over its button.

* `button_order : int`
    The place of its button (see `add()`).

* `view : QWidget`
    The view, by default the one of this group of actions.

---

#### Actions.disable


**`Actions.disable(self, name=None)`**

Disable all actions, or only one if a name is passed.

---

#### Actions.enable


**`Actions.enable(self, name=None)`**

Enable all actions, or only one if a name is passed..

---

#### Actions.get


**`Actions.get(self, name)`**

Get a QAction instance from its name.

---

#### Actions.remove


**`Actions.remove(self, name)`**

Remove an action.

---

#### Actions.remove_all


**`Actions.remove_all(self)`**

Remove all actions and mouse gestures.

---

#### Actions.run


**`Actions.run(self, name, *args)`**

Run an action as specified by its name.

An action that is disabled is not run. Running a checkable action toggles it, or checks or
unchecks it with an argument.

---

#### Actions.separator


**`Actions.separator(self, **kwargs)`**

Add a separator.

**Parameters**


* `menu : str`
    The name of the menu where the separator should be added. It is automatically created
    if it doesn't exist.

* `submenu : str`
    The name of the submenu where the separator should be added. It is automatically
    created if it doesn't exist.

* `view : QWidget`
    A view that belongs to the GUI, if the separator is to be added to the view's menu bar.

* `view_submenu : str`
    The name of a submenu in the view menu.

---

#### Actions.show_shortcuts


**`Actions.show_shortcuts(self)`**

Display all shortcuts in the console.

---

#### Actions.shortcuts


**`Actions.shortcuts`**

A dictionary mapping action names to keyboard shortcuts.

---

### phy.gui.Debouncer

Debouncer to work in a Qt application.

Jobs are submitted at given times. They are executed immediately if the
delay since the last submission is greater than some threshold. Otherwise, execution
is delayed until the delay since the last submission is greater than the threshold.
During the waiting time, all submitted jobs erase previous jobs in the queue, so
only the last jobs are taken into account.

This is used when multiple row selections are done in an HTML table, and each row
selection is taking a perceptible time to finish.

**Constructor**


* `delay : int`
    The minimal delay between the execution of two successive actions.

**Example**

```python
d = Debouncer(delay=250)
for i in range(10):
    d.submit(print, "hello world", i)
d.trigger()  # show "hello world 0" and "hello world 9" after a delay

```

---

#### Debouncer.flush


**`Debouncer.flush(self)`**

Synchronously execute all pending actions.

---

#### Debouncer.stop_waiting


**`Debouncer.stop_waiting(self, delay=0.1)`**

Stop waiting and force the pending actions to execute (almost) immediately.

---

#### Debouncer.submit


**`Debouncer.submit(self, f, *args, key=None, **kwargs)`**

Submit a function call. Execute immediately if the delay since the last submission
is higher than the threshold, or wait until executing it otherwiser.

---

#### Debouncer.trigger


**`Debouncer.trigger(self)`**

Execute the pending actions.

---

#### Debouncer.has_pending


**`Debouncer.has_pending`**

Whether at least one submitted action has not run yet.

---

### phy.gui.DockWidget

A dock widget with a custom title bar.

The title bar has a status text at the middle, and a group of buttons on the right.
By default, the buttons on the right are screenshot and close. New buttons can be added
in this group, from right to left.

The dock also has a button bar (`button_bar`), with a small button for every function in the
menu of the view that has no button in the title bar. Depending on the mode, the button bar
is always visible in a row of its own below the title bar, shown in the title bar while the
mouse is over the view, or hidden. The arrow on the left of the title bar opens and closes the
row for this view only.

---

#### DockWidget.add_button


**`DockWidget.add_button(self, callback=None, text=None, icon=None, checkable=False, checked=False, event=None, name=None, tooltip=None)`**

Add a button to the dock title bar, to the right.

**Parameters**


* `callback : function`
    Callback function when the button is clicked.

* `text : str`
    Text of the button.

* `icon : str`
    Fontawesome icon of the button specified as a unicode string with 4 hexadecimal
    characters.

* `checkable : boolean`
    Whether the button is checkable.

* `checked : boolean`
    Whether the checkable button is initially checked.

* `event : str`
    Name of the event that is externally raised when the status of the button is changed.
    This is used to synchronize the button's checked status when the value changes
    via another mean than clicking on the button.

* `name : str`
    Name of the button.

* `tooltip : str`
    What the button does, shown when hovering over it. By default, its name.

---

#### DockWidget.add_checkbox


**`DockWidget.add_checkbox(self, callback=None, text=None, checked=False, name=None, tooltip=None)`**

Add a checkbox to the dock title bar, to the right.

**Parameters**


* `callback : function`
    Callback function when the checkbox is clicked.

* `text : str`
    Text of the checkbox.

* `checked : boolean`
    Whether the checkbox is initially checked.

* `name : str`
    Name of the button.

* `tooltip : str`
    What the checkbox does, shown when hovering over it. By default, its name.

---

#### DockWidget.add_to_menu


**`DockWidget.add_to_menu(self, *items)`**

Add existing actions and submenus to the menu of this view, and so to its button bar.
None adds a separator.

---

#### DockWidget.closeEvent


**`DockWidget.closeEvent(self, e)`**

Qt slot when the window is closed.

---

#### DockWidget.enterEvent


**`DockWidget.enterEvent(self, e)`**

Show the button bar when the mouse enters the view.

---

#### DockWidget.eventFilter


**`DockWidget.eventFilter(self, obj, event)`**

Follow the mouse over the canvas, and the room left in the title bar.

---

#### DockWidget.get_widget


**`DockWidget.get_widget(self, name)`**

Get a dock title bar widget by its name.

---

#### DockWidget.leaveEvent


**`DockWidget.leaveEvent(self, e)`**

Hide the button bar when the mouse leaves the view.

---

#### DockWidget.set_button_bar_mode


**`DockWidget.set_button_bar_mode(self, mode, toggled=False)`**

Set when the button bar is shown.

**Parameters**


* `mode : str`
    `always`, `hover` (while the mouse is over the view), or `hidden`.

* `toggled : boolean`
    Whether the user has closed the button bar of this view if the mode is `always`, or
    opened it in another mode.

---

#### DockWidget.set_status


**`DockWidget.set_status(self, text, rich_text=None)`**

Set the status text of the widget.

`rich_text` is the same text with HTML tags, for example to show colors. It is shown instead
of the text, and cut on the right if it is too long.

---

#### DockWidget.toggle_button_bar


**`DockWidget.toggle_button_bar(self)`**

Open or close the button bar of this view, whatever the mode is.

---

#### DockWidget.is_button_bar_open


**`DockWidget.is_button_bar_open`**

Whether the button bar has a row of its own, below the title bar.

---

#### DockWidget.status


**`DockWidget.status`**

Current status text of the title bar.

---

### phy.gui.GUI

A Qt main window containing docking widgets. This class derives from `QMainWindow`.

**Constructor**


* `position : 2-tuple`
    Coordinates of the GUI window on the screen, in pixels.

* `size : 2-tuple`
    Requested size of the GUI window, in pixels.

* `name : str`
    Name of the GUI window, set in the title bar.

* `subtitle : str`
    Subtitle of the GUI window, set in the title bar after the name.

* `view_creator : dict`
    Map view classnames to functions that take no arguments and return a new view instance
    of that class.

* `view_count : dict`
    Map view classnames to integers specifying the number of views to create for every
    view class.

* `default_views : list-like`
    List of view names to create by default (overridden by `view_count` if not empty).

* `default_layouts : list-like`
    Up to four default view layouts, as tuples `(name, arrangement)` (see `ViewLayouts`). The
    GUI has no view layouts without it.

* `config_dir : str or Path`
    User configuration directory used to load/save the GUI state

* `enable_threading : boolean`
    Whether to enable threading in views or not (used in `ManualClusteringView`).

**Events**

close(gui): the window is about to close. A callback that returns False keeps it open.
close_accepted(gui): no callback kept the window open. The GUI state is not saved yet.
closed(gui): the window is closed, and the GUI state is saved.
show(gui)
close_view(view, gui): a view is closed, by the user or because the GUI is closed.

---

#### GUI.add_toolbar


**`GUI.add_toolbar(self, name, title=None)`**

Add a toolbar in a new row below the existing toolbars, and return it.

Like the main toolbar, the new toolbar stays hidden until it is shown.

**Parameters**


* `name : str`
    Object name of the toolbar, which identifies it in the saved window state.

* `title : str`
    Title of the toolbar, shown in the menu that shows or hides toolbars and docks.
    The name by default.

---

#### GUI.add_view


**`GUI.add_view(self, view, position=None, closable=True, floatable=True, floating=None, persistent=False, below=None)`**

Add a dock widget to the main window.

**Parameters**


* `view : View`

* `position : str`
    Relative position where to add the view (left, right, top, bottom).

* `closable : boolean`
    Whether the view can be closed by the user.

* `floatable : boolean`
    Whether the view can be detached from the main GUI.

* `floating : boolean`
    Whether the view should be added in floating mode or not.

* `persistent : boolean`
    Whether closing the dock should hide it without removing the view.

* `below : View`
    A view already in the GUI. The new dock takes the lower part of that view's dock,
    and the other docks keep their sizes. `position` is used only if that dock is not
    in the main window's layout.

---

#### GUI.closeEvent


**`GUI.closeEvent(self, e)`**

Qt slot when the window is closed.

---

#### GUI.create_and_add_view


**`GUI.create_and_add_view(self, view_name, name=None)`**

Create a view and add it to the GUI, optionally with the unique name to give it.

---

#### GUI.create_views


**`GUI.create_views(self)`**

Create and add as many views as specified in view_count.

---

#### GUI.dialog


**`GUI.dialog(self, message)`**

Show a message in a dialog box.

---

#### GUI.get_menu


**`GUI.get_menu(self, name, insert_before=None)`**

Get or create a menu.

---

#### GUI.get_submenu


**`GUI.get_submenu(self, menu, name)`**

Get or create a submenu.

---

#### GUI.get_view


**`GUI.get_view(self, cls, index=0)`**

Return a view from a given class. If there are multiple views of the same class,
specify the view index (0 by default).

---

#### GUI.list_views


**`GUI.list_views(self, *classes)`**

Return the list of views which are instances of one or several classes.

---

#### GUI.lock_status


**`GUI.lock_status(self)`**

Lock the status bar.

---

#### GUI.remove_menu


**`GUI.remove_menu(self, name)`**

Remove a menu.

---

#### GUI.resizeEvent


**`GUI.resizeEvent(self, e)`**

Qt slot when the window is resized.

---

#### GUI.restore_geometry_state


**`GUI.restore_geometry_state(self, gs)`**

Restore the position of the main window and the docks.

The GUI widgets need to be recreated first.

This function can be called in `on_show()`. A window restored maximized or full screen
gets its size from the window system after this function returns: until the window has
the size it was saved at, every resize restores the dock sizes again.

---

#### GUI.save_geometry_state


**`GUI.save_geometry_state(self)`**

Return picklable geometry and state of the window and docks.

This function can be called in `on_close()`.

---

#### GUI.set_button_bar_mode


**`GUI.set_button_bar_mode(self, mode)`**

Set when the button bars of all views are shown: `always`, `hover` (while the mouse is
over the view), or `hidden`. The choice is remembered across sessions.

---

#### GUI.set_default_actions


**`GUI.set_default_actions(self)`**

Create the default actions (file, views, help...).

---

#### GUI.set_small_toolbar_icons


**`GUI.set_small_toolbar_icons(self, small)`**

Set whether the icons of all toolbars are small. The choice is remembered across
sessions.

---

#### GUI.set_toolbar_text


**`GUI.set_toolbar_text(self, visible)`**

Set whether the toolbar buttons that have text show it, or only their icon. The choice
is remembered across sessions.

---

#### GUI.show


**`GUI.show(self)`**

Show the window.

---

#### GUI.show_or_create_view


**`GUI.show_or_create_view(self, view_name)`**

Show a view that the current layout hides, or create one if there is none.

---

#### GUI.show_shortcuts_and_commands


**`GUI.show_shortcuts_and_commands(self)`**

Open a searchable reference of the active shortcuts and commands.

---

#### GUI.show_text_beside_icons


**`GUI.show_text_beside_icons(self, widget)`**

Show text beside the icons of a toolbar, or of one button of a toolbar, unless the
text of the toolbar buttons is hidden.

**Parameters**


* `widget : QToolBar or QToolButton`
    A toolbar of the GUI, or a button that one of them keeps until the GUI closes.

---

#### GUI.unlock_status


**`GUI.unlock_status(self)`**

Unlock the status bar.

---

#### GUI.button_bar_mode


**`GUI.button_bar_mode`**

When the button bars of the views are shown: `always`, `hover` or `hidden`.

---

#### GUI.small_toolbar_icons


**`GUI.small_toolbar_icons`**

Whether the icons of the toolbars are small.

---

#### GUI.status_message


**`GUI.status_message`**

The message in the status bar, can be set by the user.

---

#### GUI.toolbar_text


**`GUI.toolbar_text`**

Whether the toolbar buttons that have text show it.

---

#### GUI.view_count


**`GUI.view_count`**

Return the number of views of every type, as a dictionary mapping view class names
to an integer.

---

#### GUI.views


**`GUI.views`**

Return the list of views in the GUI.

---

### phy.gui.GUIState

Represent the state of the GUI: positions of the views and all parameters associated
to the GUI and views. Derive from `Bunch`, which itself derives from `dict`.

The GUI state is automatically loaded from the user configuration directory.
The default path is `~/.phy/GUIName/state.json`.

The global GUI state is common to all instances of the GUI.
The local GUI state is specific to an instance of the GUI, for example a given dataset.

**Constructor**


* `path : str or Path`
    The path to the JSON file containing the global GUI state.

* `local_path : str or Path`
    The path to the JSON file containing the local GUI state.

* `default_state_path : str or Path`
    The path to the default JSON file provided in the library.

* `local_keys : list`
    A list of strings `key1.key2` of the elements of the GUI state that should only be saved
    in the local state, and not the global state.

---

#### GUIState.add_local_keys


**`GUIState.add_local_keys(self, keys)`**

Add local keys.

---

#### GUIState.copy


**`GUIState.copy(self)`**

Return a new Bunch instance which is a copy of the current Bunch instance.

---

#### GUIState.get_view_state


**`GUIState.get_view_state(self, view)`**

Return the state of a view instance.

---

#### GUIState.load


**`GUIState.load(self)`**

Load the state from the JSON file in the config dir.

---

#### GUIState.save


**`GUIState.save(self)`**

Save the state to the JSON files in the config dir (global) and local dir (if any).

---

#### GUIState.update_view_state


**`GUIState.update_view_state(self, view, state)`**

Update the state of a view instance.

**Parameters**


* `view : View instance`

* `state : Bunch instance`

---

### phy.gui.IPythonView

A view with an IPython console living in the same Python process as the GUI.

---

#### IPythonView.attach


**`IPythonView.attach(self, gui, **kwargs)`**

Add the view to the GUI, start the kernel, and inject the specified variables.

---

#### IPythonView.closeEvent


**`IPythonView.closeEvent(self, event)`**

closeEvent(self, a0: Optional[QCloseEvent])

---

#### IPythonView.inject


**`IPythonView.inject(self, **kwargs)`**

Inject variables into the IPython namespace.

---

#### IPythonView.start_kernel


**`IPythonView.start_kernel(self)`**

Start the IPython kernel.

---

#### IPythonView.stop


**`IPythonView.stop(self)`**

Stop the kernel.

---

### phy.gui.KeyValueWidget

A Qt widget that displays a simple form where each field has a name, a type, and accept
user input.

---

#### KeyValueWidget.add_pair


**`KeyValueWidget.add_pair(self, name, default=None, vtype=None, label=None, minimum=None, maximum=None, decimals=None, suffix=None, tooltip=None)`**

Add a key-value pair.

**Parameters**


* `name : str`

* `default : object`

* `vtype : str`
    Can be 'str' (text box), 'int' (spin box), 'float' (spin box), 'bool' (checkbox),
    'mutiline' (text edit for multiline str), or 'list' (several widgets).

---

#### KeyValueWidget.attach


**`KeyValueWidget.attach(self, gui)`**

Add the view to a GUI.

---

#### KeyValueWidget.get_value


**`KeyValueWidget.get_value(self, name)`**

Get the default or user-entered value of a field.

---

#### KeyValueWidget.get_widget


**`KeyValueWidget.get_widget(self, name)`**

Get the widget of a field.

---

#### KeyValueWidget.to_dict


**`KeyValueWidget.to_dict(self)`**

Return the key-value mapping dictionary as specified by the user inputs and defaults.

---

#### KeyValueWidget.names


**`KeyValueWidget.names`**

List of field names.

---

### phy.gui.Snippets

Provide keyboard snippets to quickly execute actions from a GUI.

This class attaches to a GUI and an `Actions` instance. To every command
is associated a snippet with the same name, or with an alias as indicated
in the action. The arguments of the action's callback functions can be
provided in the snippet's command with a simple syntax. For example, the
following command:

```
:my_action string 3-6
```

corresponds to:

```python
my_action('string', (3, 4, 5, 6))
```

The snippet mode is activated with the `:` keyboard shortcut. A snippet
command is activated with `Enter`, and one can leave the snippet mode
with `Escape`.

When the snippet mode is enabled (with `:`), this object adds a hidden Qt action
for every keystroke. These actions are removed when the snippet mode is disabled.

**Constructor**


* `gui : GUI instance`

---

#### Snippets.is_mode_on


**`Snippets.is_mode_on(self)`**

Whether the snippet mode is enabled.

---

#### Snippets.mode_off


**`Snippets.mode_off(self)`**

Disable the snippet mode.

---

#### Snippets.mode_on


**`Snippets.mode_on(self)`**

Enable the snippet mode.

---

#### Snippets.run


**`Snippets.run(self, snippet)`**

Execute a snippet command.

May be overridden.

---

#### Snippets.command


**`Snippets.command`**

Current snippet command, without the status-bar cursor or guidance.

---

### phy.gui.Table

A sortable native Qt table with a compatibility API for legacy callers.

---

#### Table.accepts_cluster_drop


**`Table.accepts_cluster_drop(self, source, cluster_ids)`**

Return whether a source table and payload satisfy this table's policy.

---

#### Table.add


**`Table.add(self, objects)`**



---

#### Table.add_remove


**`Table.add_remove(self, objects, ids)`**

Add and remove rows with one model reset, sort, and fit.

The other rows keep the order in which they are shown, ties included, and the sort
places the new rows among them. A new row that ties on every sort key with a removed
row takes the place of the first such row, so that a cluster made by a merge or a
split appears where its parent was. The other new rows come after the rows they tie
with.

---

#### Table.add_style


**`Table.add_style(self, style)`**

Append a stylesheet fragment.

---

#### Table.batch_update


**`Table.batch_update(self)`**

Coalesce expensive table fitting across related mutations.

---

#### Table.change


**`Table.change(self, objects)`**



---

#### Table.clear_temporary_files


**`Table.clear_temporary_files(self)`**

Compatibility no-op kept for callers from the removed WebEngine path.

---

#### Table.cluster_ids_from_mime


**`Table.cluster_ids_from_mime(mime)`**

Decode and validate a cluster-ID-only MIME payload.

---

#### Table.column_order


**`Table.column_order(self)`**

Return column names in their current visual order.

---

#### Table.configure_cluster_drag_drop


**`Table.configure_cluster_drag_drop(self, role, *, accepted_roles=(), drag_selected_rows=True)`**

Enable reusable cluster-ID drag/drop and declare accepted source roles.

---

#### Table.emit_cluster_drop


**`Table.emit_cluster_drop(self, source, cluster_ids, insertion)`**

Emit one domain-neutral transfer/reorder intent.

---

#### Table.eval_js


**`Table.eval_js(self, expr, callback=None)`**



---

#### Table.eventFilter


**`Table.eventFilter(self, obj, event)`**

eventFilter(self, a0: Optional[QObject], a1: Optional[QEvent]) -> bool

---

#### Table.filter


**`Table.filter(self, text='')`**



---

#### Table.first


**`Table.first(self, callback=None)`**



---

#### Table.get


**`Table.get(self, id, callback=None)`**



---

#### Table.get_current_sort


**`Table.get_current_sort(self, callback=None)`**



---

#### Table.get_ids


**`Table.get_ids(self, callback=None)`**



---

#### Table.get_navigable_ids


**`Table.get_navigable_ids(self, callback=None)`**



---

#### Table.get_next_id


**`Table.get_next_id(self, callback=None)`**



---

#### Table.get_previous_id


**`Table.get_previous_id(self, callback=None)`**



---

#### Table.get_selected


**`Table.get_selected(self, callback=None)`**



---

#### Table.get_selected_ids


**`Table.get_selected_ids(self)`**



---

#### Table.get_sibling_id


**`Table.get_sibling_id(self, row_id=None, direction='next')`**



---

#### Table.is_ready


**`Table.is_ready(self)`**



---

#### Table.last


**`Table.last(self, callback=None)`**



---

#### Table.minimumSizeHint


**`Table.minimumSizeHint(self)`**

minimumSizeHint(self) -> QSize

---

#### Table.next


**`Table.next(self, callback=None)`**



---

#### Table.previous


**`Table.previous(self, callback=None)`**



---

#### Table.remove


**`Table.remove(self, ids)`**



---

#### Table.remove_all


**`Table.remove_all(self)`**



---

#### Table.remove_all_and_add


**`Table.remove_all_and_add(self, objects, fit_columns=True)`**



---

#### Table.scroll_to


**`Table.scroll_to(self, id, *, center=False)`**



---

#### Table.select


**`Table.select(self, ids, callback=None, **kwargs)`**



---

#### Table.select_toggle


**`Table.select_toggle(self, row_id)`**



---

#### Table.select_until


**`Table.select_until(self, row_id)`**



---

#### Table.selection_after_navigation


**`Table.selection_after_navigation(self, direction='next')`**

Return the row selection produced by navigation without mutating the table.

---

#### Table.set_busy


**`Table.set_busy(self, busy)`**



---

#### Table.set_column_order


**`Table.set_column_order(self, names)`**

Restore a visual order by name, tolerating changed plugin columns.

---

#### Table.set_column_texts


**`Table.set_column_texts(self, texts)`**

Give the longest text expected in some columns, as `{name: text}`.

The widths of the columns are fitted once, to the first rows. This leaves enough room in
a column whose values are computed later. It has an effect once per column and text, so
that a column that the user made narrower stays so.

---

#### Table.set_highlighted_ids


**`Table.set_highlighted_ids(self, ids=())`**

Outline some rows, without selecting them.

---

#### Table.set_selected_ids


**`Table.set_selected_ids(self, ids, *, _invalidate_pending=True)`**

Project selected row IDs without emitting a selection event.

---

#### Table.set_selected_index_mapping


**`Table.set_selected_index_mapping(self, color_indices)`**

Set explicit selected-row palette indices independently of role order.

---

#### Table.set_selected_index_offset


**`Table.set_selected_index_offset(self, n)`**



---

#### Table.set_sort_keys


**`Table.set_sort_keys(self, keys)`**

Replace every sort key.

**Parameters**


* `keys : list`
    Pairs `(column_name, order)`, primary key first, where order is `asc` or `desc`.
    Keys naming a column that the table does not have are ignored.

---

#### Table.sizeHint


**`Table.sizeHint(self)`**

sizeHint(self) -> QSize

---

#### Table.sort_by


**`Table.sort_by(self, name, sort_dir='asc')`**

Sort by a column, keeping the previous sort keys as tie-breakers.

Sorting by `shank` and then by `n_spikes` orders the rows by spike count, and rows
with the same spike count by shank.

---

#### Table.debouncer


**`Table.debouncer`**



---

#### Table.sort_keys


**`Table.sort_keys`**

Every sort key as a `(column_name, order)` pair, primary key first.

---

### phy.gui.ViewLayouts

The view layouts of a GUI. One of them is active.

A layout is an arrangement of docks: which views are shown, where, and with which size. The
layouts share the views, so a view keeps its settings and its contents from one layout to
another. Switching hides the views that the other layout does not show, and creates those
that do not exist yet.

The active layout follows what the user does with the docks: its arrangement is recorded when
leaving it and when closing the GUI, in `gui.state['layouts']`. The GUI always starts with the
first layout.

A layout can also remember settings of other components, see `add_setting()`.

Events raised:

- `layout_will_change(gui)`: before the arrangement of the active layout is recorded.
- `layout_changed(gui, created)`: after a switch, with the list of the views it created.

**Constructor**


* `gui : GUI instance`

* `defaults : list-like`
    At most four tuples `(name, arrangement)`, the default layouts. An arrangement is a view
    name, or a tuple `(direction, (weight, arrangement), ...)` that splits the space from left
    to right (`'h'`) or from top to bottom (`'v'`). Views that are not available are left out.
    An arrangement of None is the one of the default GUI state.

---

#### ViewLayouts.add_setting


**`ViewLayouts.add_setting(self, name, getter, setter, default=None)`**

Let every layout remember its own value of a setting.

The value is recorded and restored with the arrangement of the layout. The value of the
active layout is applied immediately.

**Parameters**


* `name : str`
    Name of the setting in the saved layouts.

* `getter : function`
    Return the current value, which must be serializable in JSON.

* `setter : function`
    Apply a value. It comes from the saved GUI state, so it can be invalid.

* `default : object`
    Value of the layouts that have none yet, or that are reset.

---

#### ViewLayouts.copy_to


**`ViewLayouts.copy_to(self, index)`**

Replace the arrangement of another layout by the current one. It keeps its name.

---

#### ViewLayouts.create_actions


**`ViewLayouts.create_actions(self)`**

Add the toolbar buttons and the menu items.

---

#### ViewLayouts.name


**`ViewLayouts.name(self, index)`**

Return the name of a layout.

---

#### ViewLayouts.prompt_copy_to


**`ViewLayouts.prompt_copy_to(self, index)`**

Replace a layout by the current one after a confirmation.

---

#### ViewLayouts.prompt_rename


**`ViewLayouts.prompt_rename(self, index)`**

Ask for the new name of a layout.

---

#### ViewLayouts.prompt_reset


**`ViewLayouts.prompt_reset(self, index)`**

Reset a layout after a confirmation.

---

#### ViewLayouts.rename


**`ViewLayouts.rename(self, name, index=None)`**

Rename a layout, the active one by default. An empty name restores the default one.

---

#### ViewLayouts.reset


**`ViewLayouts.reset(self, index=None)`**

Restore the default name and arrangement of a layout, the active one by default.

---

#### ViewLayouts.save_active


**`ViewLayouts.save_active(self)`**

Record the current arrangement in the active layout.

---

#### ViewLayouts.set_unavailable


**`ViewLayouts.set_unavailable(self, view_name)`**

Record that a view cannot be created in this GUI.

---

#### ViewLayouts.shown_views


**`ViewLayouts.shown_views(self)`**

Return the names of the views of the active layout.

---

#### ViewLayouts.startup_state


**`ViewLayouts.startup_state(self)`**

Return the view count and the geometry state that the GUI starts with.

The window gets its last geometry, with the docks of the first layout.

---

#### ViewLayouts.startup_views


**`ViewLayouts.startup_views(self)`**

Return the names of the views to create when the GUI starts, by class name.

---

#### ViewLayouts.switch


**`ViewLayouts.switch(self, index)`**

Record the current arrangement in the active layout, and show another layout.

---

#### ViewLayouts.active


**`ViewLayouts.active`**

Index of the active layout.

---

#### ViewLayouts.indices


**`ViewLayouts.indices`**

The layout indices, starting from 1.

---

### phy.gui.ViewSettingsDialog

A reusable typed settings form for view-specific parameters.

---

#### ViewSettingsDialog.values


**`ViewSettingsDialog.values(self)`**

Return the settings currently entered in the form.

---

### phy.gui.Worker

A task (just a Python function) running in the thread pool.

**Constructor**


* `fn : function`

* `*args : function positional arguments`

* `**kwargs : function keyword arguments`

---

#### Worker.run


**`Worker.run(self)`**

Run the task in a background thread. Should not be called directly unless you want
to bypass the thread pool.

---

## phy.plot

Plotting module based on OpenGL.

For advanced users!

---

#### phy.plot.Subplot


**`phy.plot.Subplot(shape=None, index=None, shape_gpu_var=None, index_gpu_var=None)`**

Return a particular Range transform that transforms from NDC to a subplot at a particular
location, in a grid layout.

**Parameters**

* `shape : 2-tuple`
    Number of rows and columns in the grid layout.

* `index : 2-tuple`
    Index o the row and column of the subplot.

* `shape_gpu_var : str`
    Name of the GPU variable with the grid's shape.

* `index_gpu_var : str`
    Name of the GPU variable with the grid's subplot index.

---

#### phy.plot.extend_bounds


**`phy.plot.extend_bounds(bounds_list)`**

Return a single data bounds 4-tuple from a list of data bounds.

---

#### phy.plot.get_linear_x


**`phy.plot.get_linear_x(n_signals, n_samples)`**

Get a vertical stack of arrays ranging from -1 to 1.

Return a `(n_signals, n_samples)` array.

---

### phy.plot.Axes

Dynamic axes that move along the camera when panning and zooming.

**Constructor**


* `data_bounds : 4-tuple`
    The data coordinates of the initial viewport (when there is no panning and zooming).

* `color : 4-tuple`
    Color of the grid.

* `show_x : boolean`
    Whether to show the vertical grid lines.

* `show_y : boolean`
    Whether to show the horizontal grid lines.

---

#### Axes.attach


**`Axes.attach(self, canvas)`**

Add the axes to a canvas.

Add the grid and text visuals to the canvas, and attach to the pan and zoom events
raised by the canvas.

---

#### Axes.reset_data_bounds


**`Axes.reset_data_bounds(self, data_bounds, do_update=True)`**

Reset the bounds of the view in data coordinates.

Used when the view is recreated from scratch.

---

#### Axes.set_x_formatter


**`Axes.set_x_formatter(self, formatter)`**

Set the formatter for x-axis tick labels.

---

#### Axes.update_visuals


**`Axes.update_visuals(self)`**

Update the grid and text visuals after updating the axis locator.

---

### phy.plot.AxisLocator

Determine the location of ticks in a view.

**Constructor**


* `nbinsx : int`
    Number of ticks on the x axis.

* `nbinsy : int`
    Number of ticks on the y axis.

* `data_bounds : 4-tuple`
    Initial coordinates of the viewport, as (xmin, ymin, xmax, ymax), in data coordinates.
    These are the data coordinates of the lower left and upper right points of the window.

---

#### AxisLocator.set_nbins


**`AxisLocator.set_nbins(self, nbinsx=None, nbinsy=None)`**

Change the number of bins on the x and y axes.

---

#### AxisLocator.set_view_bounds


**`AxisLocator.set_view_bounds(self, view_bounds=None)`**

Set the view bounds in normalized device coordinates. Used when panning and zooming.

This method updates the following attributes:

* xticks : the position of the ticks on the x axis
* yticks : the position of the ticks on the y axis
* xtext : the text of the ticks on the x axis
* ytext : the text of the ticks on the y axis

---

### phy.plot.BaseCanvas

Base canvas class. Derive from QOpenGLWindow.

The canvas represents an OpenGL-powered rectangular black window where one can add visuals
and attach interaction (pan/zoom, lasso) and layout (subplot) compaion objects.

---

#### BaseCanvas.add_visual


**`BaseCanvas.add_visual(self, visual, **kwargs)`**

Add a visual to the canvas and build its OpenGL program using the attached interacts.

We can't build the visual's program before, because we need the canvas' transforms first.

**Parameters**


* `visual : Visual`

* `clearable : True`
    Whether the visual should be deleted when calling `canvas.clear()`.

* `exclude_origins : list-like`
    List of interact instances that should not apply to that visual. For example, use to
    add a visual outside of the subplots, or with no support for pan and zoom.

* `key : str`
    An optional key to identify a visual

---

#### BaseCanvas.attach_events


**`BaseCanvas.attach_events(self, obj)`**

Attach an object that has `on_xxx()` methods. These methods are called when internal
events are raised by the canvas. This is used for mouse and key interactions.

---

#### BaseCanvas.clear


**`BaseCanvas.clear(self)`**

Remove all visuals except those marked `clearable=False`.

---

#### BaseCanvas.close


**`BaseCanvas.close(self)`**

Close the OpenGL canvas.

The Qt offscreen platform plugin crashes when closing a shown QOpenGLWindow after
rendering. Hiding the window avoids the native crash and is sufficient for headless
test cleanup.

---

#### BaseCanvas.emit


**`BaseCanvas.emit(self, name, **kwargs)`**

Raise an internal event and call `on_xxx()` on attached objects.

---

#### BaseCanvas.free_visual_data


**`BaseCanvas.free_visual_data(self, visual)`**

Delete the vertex buffers of a visual on the GPU at the next frame refresh. Call it
just before giving the visual new data, which is put in new buffers: the old ones would
otherwise stay in memory until the visual is drawn again, which may be much later if it is
hidden. Only visuals with a lot of data that changes often need it.

---

#### BaseCanvas.get_size


**`BaseCanvas.get_size(self)`**

Return the window size in pixels.

---

#### BaseCanvas.get_visual


**`BaseCanvas.get_visual(self, key)`**

Get a visual from its key.

---

#### BaseCanvas.has_visual


**`BaseCanvas.has_visual(self, visual)`**

Return whether a visual belongs to the canvas.

---

#### BaseCanvas.initializeGL


**`BaseCanvas.initializeGL(self)`**

Create the scene.

---

#### BaseCanvas.iter_update_queue


**`BaseCanvas.iter_update_queue(self)`**

Iterate through all OpenGL program updates called in lazy mode.

---

#### BaseCanvas.keyPressEvent


**`BaseCanvas.keyPressEvent(self, e)`**

Emit an internal `key_press` event.

---

#### BaseCanvas.keyReleaseEvent


**`BaseCanvas.keyReleaseEvent(self, e)`**

Emit an internal `key_release` event.

---

#### BaseCanvas.mouseDoubleClickEvent


**`BaseCanvas.mouseDoubleClickEvent(self, e)`**

Emit an internal `mouse_double_click` event.

---

#### BaseCanvas.mouseMoveEvent


**`BaseCanvas.mouseMoveEvent(self, e)`**

Emit an internal `mouse_move` event.

---

#### BaseCanvas.mousePressEvent


**`BaseCanvas.mousePressEvent(self, e)`**

Emit an internal `mouse_press` event.

---

#### BaseCanvas.mouseReleaseEvent


**`BaseCanvas.mouseReleaseEvent(self, e)`**

Emit an internal `mouse_release` or `mouse_click` event.

---

#### BaseCanvas.on_next_paint


**`BaseCanvas.on_next_paint(self, f)`**

Register a function to be called at the next frame refresh (in paintGL()).

---

#### BaseCanvas.paintGL


**`BaseCanvas.paintGL(self)`**

Draw all visuals.

---

#### BaseCanvas.remove


**`BaseCanvas.remove(self, *visuals)`**

Remove some visuals objects from the canvas.

---

#### BaseCanvas.resizeEvent


**`BaseCanvas.resizeEvent(self, e)`**

Emit a `resize(width, height)` event when resizing the window.

---

#### BaseCanvas.set_lazy


**`BaseCanvas.set_lazy(self, lazy)`**

When the lazy mode is enabled, all OpenGL calls are deferred. Use with
multithreading.

Must be called *after* the visuals have been added, but *before* set_data().

---

#### BaseCanvas.set_outdated


**`BaseCanvas.set_outdated(self, outdated=True)`**

Stop drawing the data of the visuals, except those marked `clearable=False`, until each
of them gets new data, or draw them again with `outdated=False`.

---

#### BaseCanvas.update


**`BaseCanvas.update(self)`**

Update the OpenGL canvas.

---

#### BaseCanvas.wheelEvent


**`BaseCanvas.wheelEvent(self, e)`**

Emit an internal `mouse_wheel` event.

---

#### BaseCanvas.window_to_ndc


**`BaseCanvas.window_to_ndc(self, mouse_pos)`**

Convert a mouse position in pixels into normalized device coordinates, taking into
account pan and zoom.

---

### phy.plot.BaseLayout

Implement global transforms on a canvas, like subplots.

---

#### BaseLayout.attach


**`BaseLayout.attach(self, canvas)`**

Attach this layout to a canvas.

---

#### BaseLayout.box_map


**`BaseLayout.box_map(self, mouse_pos)`**

Get the box and local NDC coordinates from mouse position.

---

#### BaseLayout.get_closest_box


**`BaseLayout.get_closest_box(self, ndc)`**

Override to return the box closest to a given position in NDC.

---

#### BaseLayout.imap


**`BaseLayout.imap(self, arr, box=None)`**

Apply the layout inverse transformation to a position array.

---

#### BaseLayout.map


**`BaseLayout.map(self, arr, box=None, inverse=None)`**

Apply the layout transformation to a position array.

---

#### BaseLayout.swap_active_box


**`BaseLayout.swap_active_box(self, box)`**

Context manager to temporary change the active box.

---

#### BaseLayout.update


**`BaseLayout.update(self)`**

Update all visuals in the attached canvas.

---

#### BaseLayout.update_visual


**`BaseLayout.update_visual(self, visual)`**

Called whenever visual.set_data() is called. Set a_box_index in here.

---

### phy.plot.BaseVisual

A Visual represents one object (or homogeneous set of objects).

It is rendered with a single pass of a single gloo program with a single type of GL primitive.

**Main abstract methods**

validate
    takes as input the visual's parameters, set the default values, and validates all
    values
vertex_count
    takes as input the visual's parameters, and return the total number of vertices
set_data
    takes as input the visual's parameters, and ends with update calls to the underlying
    OpenGL program: `self.program[name] = data`

**Notes**

* set_data MUST set self.n_vertices (necessary for a_box_index in layouts)
* set_data MUST call `self.emit_visual_set_data()` at the end, and return the data

---

#### BaseVisual.add_batch_data


**`BaseVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### BaseVisual.close


**`BaseVisual.close(self)`**

Close the visual.

---

#### BaseVisual.emit_visual_set_data


**`BaseVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### BaseVisual.hide


**`BaseVisual.hide(self)`**

Hide the visual.

---

#### BaseVisual.on_draw


**`BaseVisual.on_draw(self)`**

Draw the visual.

---

#### BaseVisual.on_resize


**`BaseVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### BaseVisual.reset_batch


**`BaseVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### BaseVisual.set_box_index


**`BaseVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### BaseVisual.set_data


**`BaseVisual.set_data(self)`**

Set data to the program.

Must be called *after* attach(canvas), because the program is built
when the visual is attached to the canvas.

---

#### BaseVisual.set_data_range


**`BaseVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### BaseVisual.set_primitive_type


**`BaseVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### BaseVisual.set_shader


**`BaseVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### BaseVisual.show


**`BaseVisual.show(self)`**

Show the visual.

---

#### BaseVisual.toggle


**`BaseVisual.toggle(self)`**

Toggle the visual visibility.

---

#### BaseVisual.validate


**`BaseVisual.validate(**kwargs)`**

Make consistent the input data for the visual.

---

#### BaseVisual.vertex_count


**`BaseVisual.vertex_count(**kwargs)`**

Return the number of vertices as a function of the input data.

---

### phy.plot.BatchAccumulator

Accumulate data arrays for batch visuals.

This class is used to simplify the creation of batch visuals, where different visual elements
of the same type are concatenated into a singual Visual instance, which significantly
improves the performance of OpenGL.

---

#### BatchAccumulator.add


**`BatchAccumulator.add(self, b, noconcat=(), n_items=None, n_vertices=None, **kwargs)`**

Add data for a given batch iteration.

**Parameters**


* `b : Bunch`
    Data to add to the current batch iteration.

* `noconcat : tuple`
    List of keys that should not be concatenated.

* `n_items : int`
    Number of visual items to add in this batch iteration.

* `n_vertices : int`
    Number of vertices added in this batch iteration.

**Note**

`n_items` and `n_vertices` differ for special visuals, like `TextVisual` where each
item is a string, but is represented in OpenGL as a number of vertices (six times the
number of characters, as each character requires two triangles).

---

#### BatchAccumulator.reset


**`BatchAccumulator.reset(self)`**

Reset the accumulator.

---

#### BatchAccumulator.data


**`BatchAccumulator.data`**

Return the concatenated data as a dictionary.

---

### phy.plot.Boxed

Layout showing plots in rectangles at arbitrary positions. Used by the waveform view.

The boxes are specified via their center positions and optional sizes, in which case
an iterative algorithm is used to find the largest box size that will not make them overlap.

**Constructor**


* `box_pos : array-like (2D, shape[1] == 2)`
    Position of the centers of the boxes.

* `box_var : str`
    Name of the GLSL variable with the box index.

* `keep_aspect_ratio : boolean`
    Whether to keep the aspect ratio of the bounds.

**Note**

To be used in a boxed layout, a visual must define `a_box_index` (by default) or another GLSL
variable specified in `box_var`.

---

#### Boxed.add_boxes


**`Boxed.add_boxes(self, canvas)`**

Show the boxes borders.

---

#### Boxed.attach


**`Boxed.attach(self, canvas)`**

Attach the boxed interact to a canvas.

---

#### Boxed.box_map


**`Boxed.box_map(self, mouse_pos)`**

Get the box and local NDC coordinates from mouse position.

---

#### Boxed.expand_box_height


**`Boxed.expand_box_height(self)`**



---

#### Boxed.expand_box_width


**`Boxed.expand_box_width(self)`**



---

#### Boxed.expand_layout_height


**`Boxed.expand_layout_height(self)`**



---

#### Boxed.expand_layout_width


**`Boxed.expand_layout_width(self)`**



---

#### Boxed.get_closest_box


**`Boxed.get_closest_box(self, pos)`**

Get the box closest to some position.

---

#### Boxed.imap


**`Boxed.imap(self, arr, box=None)`**

Apply the layout inverse transformation to a position array.

---

#### Boxed.map


**`Boxed.map(self, arr, box=None, inverse=None)`**

Apply the layout transformation to a position array.

---

#### Boxed.shrink_box_height


**`Boxed.shrink_box_height(self)`**



---

#### Boxed.shrink_box_width


**`Boxed.shrink_box_width(self)`**



---

#### Boxed.shrink_layout_height


**`Boxed.shrink_layout_height(self)`**



---

#### Boxed.shrink_layout_width


**`Boxed.shrink_layout_width(self)`**



---

#### Boxed.swap_active_box


**`Boxed.swap_active_box(self, box)`**

Context manager to temporary change the active box.

---

#### Boxed.update


**`Boxed.update(self)`**

Update all visuals in the attached canvas, and emit `layout_updated`.

---

#### Boxed.update_boxes


**`Boxed.update_boxes(self, box_pos)`**

Update the box positions and automatically-computed size.

---

#### Boxed.update_visual


**`Boxed.update_visual(self, visual)`**

Update a visual.

---

#### Boxed.box_bounds


**`Boxed.box_bounds`**

Bounds of the boxes.

---

#### Boxed.box_scaling


**`Boxed.box_scaling`**



---

#### Boxed.layout_scaling


**`Boxed.layout_scaling`**



---

#### Boxed.n_boxes


**`Boxed.n_boxes`**

Total number of boxes.

---

### phy.plot.GLSLInserter

Object used to insert GLSL snippets into shader code.

This class provides methods to specify the snippets to insert, and the
`insert_into_shaders()` method inserts them into a vertex and fragment shader.

---

#### GLSLInserter.add_gpu_transforms


**`GLSLInserter.add_gpu_transforms(self, tc)`**

Insert all GLSL snippets from a transform chain.

---

#### GLSLInserter.add_varying


**`GLSLInserter.add_varying(self, vtype, name, value)`**

Add a varying variable.

---

#### GLSLInserter.insert_frag


**`GLSLInserter.insert_frag(self, glsl, location=None, origin=None, index=None)`**

Insert a GLSL snippet into the fragment shader. See `insert_vert()`.

---

#### GLSLInserter.insert_into_shaders


**`GLSLInserter.insert_into_shaders(self, vertex, fragment, exclude_origins=())`**

Insert all GLSL snippets in a vertex and fragment shaders.

**Parameters**


* `vertex : str`
    GLSL code of the vertex shader

* `fragment : str`
    GLSL code of the fragment shader

* `exclude_origins : list-like`
    List of interact instances to exclude when inserting the shaders.

**Notes**

The vertex shader typically contains `gl_Position = transform(data_var_name);`
which is automatically detected, and the GLSL transformations are inserted there.

Snippets can contain `{{var}}` placeholders for the transformed variable name.

---

#### GLSLInserter.insert_vert


**`GLSLInserter.insert_vert(self, glsl, location='transforms', origin=None, index=None)`**

Insert a GLSL snippet into the vertex shader.

**Parameters**


* `glsl : str`
    The GLSL code to insert.

* `location : str`
    Where to insert the GLSL code. Can be:

    * `header`: declaration of GLSL variables
    * `start`: start of the function
    * `before_transforms`: just before the transforms in the vertex shader
    * `transforms`: where the GPU transforms are applied in the vertex shader
    * `after_transforms`: just after the GPU transforms
    * `end`: end of the function


* `origin : Interact`
    The interact object that adds this GLSL snippet. Should be discarded by
    visuals that are added with that interact object in `exclude_origins`.

* `index : int`
    Index of the snippets list to insert the snippet.

---

### phy.plot.Grid

Layout showing subplots arranged in a 2D grid.

**Constructor**


* `shape : tuple or str`
    Number of rows, cols in the grid.

* `shape_var : str`
    Name of the GLSL uniform variable that holds the shape, when it is variable.

* `box_var : str`
    Name of the GLSL variable with the box index.

* `has_clip : boolean`
    Whether subplots should be clipped.

**Note**

To be used in a grid, a visual must define `a_box_index` (by default) or another GLSL
variable specified in `box_var`.

---

#### Grid.add_boxes


**`Grid.add_boxes(self, canvas, shape=None)`**

Show subplot boxes.

---

#### Grid.attach


**`Grid.attach(self, canvas)`**

Attach the grid to a canvas.

---

#### Grid.box_map


**`Grid.box_map(self, mouse_pos)`**

Get the box and local NDC coordinates from mouse position.

---

#### Grid.get_closest_box


**`Grid.get_closest_box(self, pos)`**

Get the box index (i, j) closest to a given position in NDC coordinates.

---

#### Grid.imap


**`Grid.imap(self, arr, box=None)`**

Apply the layout inverse transformation to a position array.

---

#### Grid.map


**`Grid.map(self, arr, box=None, inverse=None)`**

Apply the layout transformation to a position array.

---

#### Grid.swap_active_box


**`Grid.swap_active_box(self, box)`**

Context manager to temporary change the active box.

---

#### Grid.update


**`Grid.update(self)`**

Update all visuals in the attached canvas.

---

#### Grid.update_visual


**`Grid.update_visual(self, visual)`**

Update a visual.

---

#### Grid.scaling


**`Grid.scaling`**

Return the grid scaling.

---

#### Grid.shape


**`Grid.shape`**

Return the grid shape.

---

### phy.plot.HistogramVisual

A histogram visual.

**Parameters**


* `hist : array-like (1D), or list of 1D arrays, or 2D array`

* `color : array-like (2D, shape[1] == 4)`

* `ylim : array-like (1D)`
    The maximum hist value in the viewport.

---

#### HistogramVisual.add_batch_data


**`HistogramVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### HistogramVisual.close


**`HistogramVisual.close(self)`**

Close the visual.

---

#### HistogramVisual.emit_visual_set_data


**`HistogramVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### HistogramVisual.hide


**`HistogramVisual.hide(self)`**

Hide the visual.

---

#### HistogramVisual.on_draw


**`HistogramVisual.on_draw(self)`**

Draw the visual.

---

#### HistogramVisual.on_resize


**`HistogramVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### HistogramVisual.reset_batch


**`HistogramVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### HistogramVisual.set_box_index


**`HistogramVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### HistogramVisual.set_data


**`HistogramVisual.set_data(self, *args, **kwargs)`**

Update the visual data.

---

#### HistogramVisual.set_data_range


**`HistogramVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### HistogramVisual.set_primitive_type


**`HistogramVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### HistogramVisual.set_shader


**`HistogramVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### HistogramVisual.show


**`HistogramVisual.show(self)`**

Show the visual.

---

#### HistogramVisual.toggle


**`HistogramVisual.toggle(self)`**

Toggle the visual visibility.

---

#### HistogramVisual.validate


**`HistogramVisual.validate(self, hist=None, color=None, ylim=None, **kwargs)`**

Validate the requested data before passing it to set_data().

---

#### HistogramVisual.vertex_count


**`HistogramVisual.vertex_count(self, hist, **kwargs)`**

Number of vertices for the requested data.

---

### phy.plot.ImageVisual

Display a 2D image.

**Parameters**

* `image : array-like (3D)`

---

#### ImageVisual.add_batch_data


**`ImageVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### ImageVisual.close


**`ImageVisual.close(self)`**

Close the visual.

---

#### ImageVisual.emit_visual_set_data


**`ImageVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### ImageVisual.hide


**`ImageVisual.hide(self)`**

Hide the visual.

---

#### ImageVisual.on_draw


**`ImageVisual.on_draw(self)`**

Draw the visual.

---

#### ImageVisual.on_resize


**`ImageVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### ImageVisual.reset_batch


**`ImageVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### ImageVisual.set_box_index


**`ImageVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### ImageVisual.set_data


**`ImageVisual.set_data(self, *args, **kwargs)`**

Update the visual data.

---

#### ImageVisual.set_data_range


**`ImageVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### ImageVisual.set_primitive_type


**`ImageVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### ImageVisual.set_shader


**`ImageVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### ImageVisual.show


**`ImageVisual.show(self)`**

Show the visual.

---

#### ImageVisual.toggle


**`ImageVisual.toggle(self)`**

Toggle the visual visibility.

---

#### ImageVisual.validate


**`ImageVisual.validate(self, image=None, **kwargs)`**

Validate the requested data before passing it to set_data().

---

#### ImageVisual.vertex_count


**`ImageVisual.vertex_count(self, image=None, **kwargs)`**

Number of vertices for the requested data.

---

### phy.plot.Lasso

Draw a polygon with the mouse and find the points that belong to the inside of the
polygon.

---

#### Lasso.add


**`Lasso.add(self, pos)`**

Add a point to the polygon.

---

#### Lasso.attach


**`Lasso.attach(self, canvas)`**

Attach the lasso to a canvas.

---

#### Lasso.clear


**`Lasso.clear(self)`**

Reset the lasso. Emit `lasso_updated` with an empty polygon if it had points.

---

#### Lasso.create_lasso_visual


**`Lasso.create_lasso_visual(self)`**

Create the lasso visual.

---

#### Lasso.in_polygon


**`Lasso.in_polygon(self, pos)`**

Return which points belong to the polygon.

---

#### Lasso.on_mouse_click


**`Lasso.on_mouse_click(self, e)`**

Add a polygon point with ctrl+click.

---

#### Lasso.update_lasso_visual


**`Lasso.update_lasso_visual(self)`**

Update the lasso visual with the current polygon.

---

#### Lasso.count


**`Lasso.count`**

Number of vertices in the polygon.

---

#### Lasso.polygon


**`Lasso.polygon`**

Coordinates of the polygon vertices.

---

### phy.plot.LineVisual

Line segments.

**Parameters**

* `pos : array-like (2D)`

* `color : array-like (2D, shape[1] == 4)`

* `data_bounds : array-like (2D, shape[1] == 4)`

---

#### LineVisual.add_batch_data


**`LineVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### LineVisual.close


**`LineVisual.close(self)`**

Close the visual.

---

#### LineVisual.emit_visual_set_data


**`LineVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### LineVisual.hide


**`LineVisual.hide(self)`**

Hide the visual.

---

#### LineVisual.on_draw


**`LineVisual.on_draw(self)`**

Draw the visual.

---

#### LineVisual.on_resize


**`LineVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### LineVisual.reset_batch


**`LineVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### LineVisual.set_box_index


**`LineVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### LineVisual.set_data


**`LineVisual.set_data(self, *args, **kwargs)`**

Update the visual data.

---

#### LineVisual.set_data_range


**`LineVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### LineVisual.set_primitive_type


**`LineVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### LineVisual.set_shader


**`LineVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### LineVisual.show


**`LineVisual.show(self)`**

Show the visual.

---

#### LineVisual.toggle


**`LineVisual.toggle(self)`**

Toggle the visual visibility.

---

#### LineVisual.validate


**`LineVisual.validate(self, pos=None, color=None, data_bounds=None, **kwargs)`**

Validate the requested data before passing it to set_data().

---

#### LineVisual.vertex_count


**`LineVisual.vertex_count(self, pos=None, **kwargs)`**

Number of vertices for the requested data.

---

### phy.plot.PanZoom

Pan and zoom interact. Support mouse and keyboard interactivity.

**Constructor**


* `aspect : float`
    Aspect ratio to keep while panning and zooming.

* `pan : 2-tuple`
    Initial pan.

* `zoom : 2-tuple`
    Initial zoom.

* `zmin : float`
    Minimum zoom allowed.

* `zmax : float`
    Maximum zoom allowed.

* `xmin : float`
    Minimum x allowed.

* `xmax : float`
    Maximum x allowed.

* `ymin : float`
    Minimum y allowed.

* `ymax : float`
    Maximum y allowed.

* `constrain_bounds : 4-tuple`
    Equivalent to (xmin, ymin, xmax, ymax).

* `pan_var_name : str`
    Name of the pan GLSL variable name

* `zoom_var_name : str`
    Name of the zoom GLSL variable name

* `enable_mouse_wheel : boolean`
    Whether to enable the mouse wheel for zooming.

**Interactivity**

* Keyboard arrows for panning
* Keyboard + and - for zooming
* Mouse left button + drag for panning
* Mouse right button + drag for zooming
* Mouse wheel for zooming
* R and double-click for reset

**Example**

```python

# Create and attach the PanZoom interact.
pz = PanZoom()
pz.attach(canvas)

# Create a visual.
visual = MyVisual(...)
visual.set_data(...)

# Attach the visual to the canvas.
canvas = BaseCanvas()
visual.attach(canvas, 'PanZoom')

canvas.show()
```

---

#### PanZoom.attach


**`PanZoom.attach(self, canvas)`**

Attach this interact to a canvas.

---

#### PanZoom.emit_update_events


**`PanZoom.emit_update_events(self)`**

Emit the pan and zoom events to update views after a pan zoom manual update.

---

#### PanZoom.get_range


**`PanZoom.get_range(self)`**

Return the bounds currently visible.

---

#### PanZoom.imap


**`PanZoom.imap(self, arr)`**

Apply the current panzoom inverse transformation to a position array.

---

#### PanZoom.map


**`PanZoom.map(self, arr)`**

Apply the current panzoom transformation to a position array.

---

#### PanZoom.on_key_press


**`PanZoom.on_key_press(self, e)`**

Pan and zoom with the keyboard.

---

#### PanZoom.on_mouse_double_click


**`PanZoom.on_mouse_double_click(self, e)`**

Reset the view by double clicking anywhere in the canvas.

---

#### PanZoom.on_mouse_move


**`PanZoom.on_mouse_move(self, e)`**

Pan and zoom with the mouse.

---

#### PanZoom.on_mouse_wheel


**`PanZoom.on_mouse_wheel(self, e)`**

Zoom with the mouse wheel.

---

#### PanZoom.on_resize


**`PanZoom.on_resize(self, e)`**

Resize event.

---

#### PanZoom.pan_delta


**`PanZoom.pan_delta(self, d)`**

Pan the view by a given amount.

---

#### PanZoom.reset


**`PanZoom.reset(self)`**

Reset the view.

---

#### PanZoom.set_constrain_bounds


**`PanZoom.set_constrain_bounds(self, bounds)`**



---

#### PanZoom.set_pan_zoom


**`PanZoom.set_pan_zoom(self, pan=None, zoom=None)`**

Set at once the pan and zoom.

---

#### PanZoom.set_range


**`PanZoom.set_range(self, bounds, keep_aspect=False)`**

Zoom to fit a box.

---

#### PanZoom.update


**`PanZoom.update(self)`**

Update all visuals in the attached canvas.

---

#### PanZoom.update_visual


**`PanZoom.update_visual(self, visual)`**

Update a visual with the current pan and zoom values.

---

#### PanZoom.window_to_ndc


**`PanZoom.window_to_ndc(self, pos)`**

Return the mouse coordinates in NDC, taking panzoom into account.

---

#### PanZoom.zoom_delta


**`PanZoom.zoom_delta(self, d, p=(0.0, 0.0), c=1.0)`**

Zoom the view by a given amount.

---

#### PanZoom.aspect


**`PanZoom.aspect`**

Aspect (width/height).

---

#### PanZoom.pan


**`PanZoom.pan`**

Pan translation.

---

#### PanZoom.size


**`PanZoom.size`**

Window size of the canvas.

---

#### PanZoom.xmax


**`PanZoom.xmax`**

Maximum x allowed for pan.

---

#### PanZoom.xmin


**`PanZoom.xmin`**

Minimum x allowed for pan.

---

#### PanZoom.ymax


**`PanZoom.ymax`**

Maximum y allowed for pan.

---

#### PanZoom.ymin


**`PanZoom.ymin`**

Minimum y allowed for pan.

---

#### PanZoom.zmax


**`PanZoom.zmax`**

Maximal zoom level.

---

#### PanZoom.zmin


**`PanZoom.zmin`**

Minimum zoom level.

---

#### PanZoom.zoom


**`PanZoom.zoom`**

Zoom level.

---

### phy.plot.PlotCanvas

Plotting canvas that supports different layouts, subplots, lasso, axes, panzoom.

---

#### PlotCanvas.add_visual


**`PlotCanvas.add_visual(self, visual, *args, **kwargs)`**

Add a visual and possibly set some data directly.

**Parameters**


* `visual : Visual`

* `clearable : True`
    Whether the visual should be deleted when calling `canvas.clear()`.

* `exclude_origins : list-like`
    List of interact instances that should not apply to that visual. For example, use to
    add a visual outside of the subplots, or with no support for pan and zoom.

* `key : str`
    An optional key to identify a visual

---

#### PlotCanvas.attach_events


**`PlotCanvas.attach_events(self, obj)`**

Attach an object that has `on_xxx()` methods. These methods are called when internal
events are raised by the canvas. This is used for mouse and key interactions.

---

#### PlotCanvas.clear


**`PlotCanvas.clear(self)`**

Remove all visuals except those marked `clearable=False`.

---

#### PlotCanvas.close


**`PlotCanvas.close(self)`**

Close the OpenGL canvas.

The Qt offscreen platform plugin crashes when closing a shown QOpenGLWindow after
rendering. Hiding the window avoids the native crash and is sufficient for headless
test cleanup.

---

#### PlotCanvas.emit


**`PlotCanvas.emit(self, name, **kwargs)`**

Raise an internal event and call `on_xxx()` on attached objects.

---

#### PlotCanvas.enable_axes


**`PlotCanvas.enable_axes(self, data_bounds=None, show_x=True, show_y=True, format_x=None, format_y=None)`**

Show axes in the canvas.

---

#### PlotCanvas.enable_lasso


**`PlotCanvas.enable_lasso(self)`**

Enable lasso in the canvas.

---

#### PlotCanvas.enable_panzoom


**`PlotCanvas.enable_panzoom(self)`**

Enable pan zoom in the canvas.

---

#### PlotCanvas.free_visual_data


**`PlotCanvas.free_visual_data(self, visual)`**

Delete the vertex buffers of a visual on the GPU at the next frame refresh. Call it
just before giving the visual new data, which is put in new buffers: the old ones would
otherwise stay in memory until the visual is drawn again, which may be much later if it is
hidden. Only visuals with a lot of data that changes often need it.

---

#### PlotCanvas.get_size


**`PlotCanvas.get_size(self)`**

Return the window size in pixels.

---

#### PlotCanvas.get_visual


**`PlotCanvas.get_visual(self, key)`**

Get a visual from its key.

---

#### PlotCanvas.has_visual


**`PlotCanvas.has_visual(self, visual)`**

Return whether a visual belongs to the canvas.

---

#### PlotCanvas.hist


**`PlotCanvas.hist(self, *args, **kwargs)`**

Add a standalone (no batch) histogram plot.

---

#### PlotCanvas.initializeGL


**`PlotCanvas.initializeGL(self)`**

Create the scene.

---

#### PlotCanvas.iter_update_queue


**`PlotCanvas.iter_update_queue(self)`**

Iterate through all OpenGL program updates called in lazy mode.

---

#### PlotCanvas.keyPressEvent


**`PlotCanvas.keyPressEvent(self, e)`**

Emit an internal `key_press` event.

---

#### PlotCanvas.keyReleaseEvent


**`PlotCanvas.keyReleaseEvent(self, e)`**

Emit an internal `key_release` event.

---

#### PlotCanvas.lines


**`PlotCanvas.lines(self, *args, **kwargs)`**

Add a standalone (no batch) line plot.

---

#### PlotCanvas.mouseDoubleClickEvent


**`PlotCanvas.mouseDoubleClickEvent(self, e)`**

Emit an internal `mouse_double_click` event.

---

#### PlotCanvas.mouseMoveEvent


**`PlotCanvas.mouseMoveEvent(self, e)`**

Emit an internal `mouse_move` event.

---

#### PlotCanvas.mousePressEvent


**`PlotCanvas.mousePressEvent(self, e)`**

Emit an internal `mouse_press` event.

---

#### PlotCanvas.mouseReleaseEvent


**`PlotCanvas.mouseReleaseEvent(self, e)`**

Emit an internal `mouse_release` or `mouse_click` event.

---

#### PlotCanvas.on_next_paint


**`PlotCanvas.on_next_paint(self, f)`**

Register a function to be called at the next frame refresh (in paintGL()).

---

#### PlotCanvas.paintGL


**`PlotCanvas.paintGL(self)`**

Draw all visuals.

---

#### PlotCanvas.plot


**`PlotCanvas.plot(self, *args, **kwargs)`**

Add a standalone (no batch) plot.

---

#### PlotCanvas.polygon


**`PlotCanvas.polygon(self, *args, **kwargs)`**

Add a standalone (no batch) polygon plot.

---

#### PlotCanvas.remove


**`PlotCanvas.remove(self, *visuals)`**

Remove some visuals objects from the canvas.

---

#### PlotCanvas.resizeEvent


**`PlotCanvas.resizeEvent(self, e)`**

Emit a `resize(width, height)` event when resizing the window.

---

#### PlotCanvas.scatter


**`PlotCanvas.scatter(self, *args, **kwargs)`**

Add a standalone (no batch) scatter plot.

---

#### PlotCanvas.set_layout


**`PlotCanvas.set_layout(self, layout=None, shape=None, n_plots=None, origin=None, box_pos=None, has_clip=True)`**

Set the plot layout: grid, boxed, stacked, or None.

---

#### PlotCanvas.set_lazy


**`PlotCanvas.set_lazy(self, lazy)`**

When the lazy mode is enabled, all OpenGL calls are deferred. Use with
multithreading.

Must be called *after* the visuals have been added, but *before* set_data().

---

#### PlotCanvas.set_outdated


**`PlotCanvas.set_outdated(self, outdated=True)`**

Stop drawing the data of the visuals, except those marked `clearable=False`, until each
of them gets new data, or draw them again with `outdated=False`.

---

#### PlotCanvas.text


**`PlotCanvas.text(self, *args, **kwargs)`**

Add a standalone (no batch) text plot.

---

#### PlotCanvas.update


**`PlotCanvas.update(self)`**

Update the OpenGL canvas.

---

#### PlotCanvas.update_visual


**`PlotCanvas.update_visual(self, visual, *args, **kwargs)`**

Set the data of a visual, standalone or at the end of a batch.

---

#### PlotCanvas.uplot


**`PlotCanvas.uplot(self, *args, **kwargs)`**

Add a standalone (no batch) uniform plot.

---

#### PlotCanvas.uscatter


**`PlotCanvas.uscatter(self, *args, **kwargs)`**

Add a standalone (no batch) uniform scatter plot.

---

#### PlotCanvas.wheelEvent


**`PlotCanvas.wheelEvent(self, e)`**

Emit an internal `mouse_wheel` event.

---

#### PlotCanvas.window_to_ndc


**`PlotCanvas.window_to_ndc(self, mouse_pos)`**

Convert a mouse position in pixels into normalized device coordinates, taking into
account pan and zoom.

---

#### PlotCanvas.canvas


**`PlotCanvas.canvas`**



---

### phy.plot.PlotVisual

Plot visual, with multiple line plots of various sizes and colors.

**Parameters**


* `x : array-like (1D), or list of 1D arrays for different plots`

* `y : array-like (1D), or list of 1D arrays, for different plots`

* `color : array-like (2D, shape[-1] == 4)`

* `depth : array-like (1D)`

* `masks : array-like (1D)`
    Similar to an alpha channel, but for color saturation instead of transparency.

* `data_bounds : array-like (2D, shape[1] == 4)`

---

#### PlotVisual.add_batch_data


**`PlotVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### PlotVisual.close


**`PlotVisual.close(self)`**

Close the visual.

---

#### PlotVisual.emit_visual_set_data


**`PlotVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### PlotVisual.hide


**`PlotVisual.hide(self)`**

Hide the visual.

---

#### PlotVisual.on_draw


**`PlotVisual.on_draw(self)`**

Draw the visual.

---

#### PlotVisual.on_resize


**`PlotVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### PlotVisual.reset_batch


**`PlotVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### PlotVisual.set_box_index


**`PlotVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### PlotVisual.set_color


**`PlotVisual.set_color(self, color)`**

Update the visual's color.

---

#### PlotVisual.set_data


**`PlotVisual.set_data(self, *args, **kwargs)`**

Update the visual data.

---

#### PlotVisual.set_data_range


**`PlotVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### PlotVisual.set_primitive_type


**`PlotVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### PlotVisual.set_shader


**`PlotVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### PlotVisual.show


**`PlotVisual.show(self)`**

Show the visual.

---

#### PlotVisual.toggle


**`PlotVisual.toggle(self)`**

Toggle the visual visibility.

---

#### PlotVisual.validate


**`PlotVisual.validate(self, x=None, y=None, color=None, depth=None, masks=None, data_bounds=None, **kwargs)`**

Validate the requested data before passing it to set_data().

---

#### PlotVisual.vertex_count


**`PlotVisual.vertex_count(self, y=None, **kwargs)`**

Number of vertices for the requested data.

---

### phy.plot.PolygonVisual

Polygon.

**Parameters**

* `pos : array-like (2D)`

* `data_bounds : array-like (2D, shape[1] == 4)`

---

#### PolygonVisual.add_batch_data


**`PolygonVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### PolygonVisual.close


**`PolygonVisual.close(self)`**

Close the visual.

---

#### PolygonVisual.emit_visual_set_data


**`PolygonVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### PolygonVisual.hide


**`PolygonVisual.hide(self)`**

Hide the visual.

---

#### PolygonVisual.on_draw


**`PolygonVisual.on_draw(self)`**

Draw the visual.

---

#### PolygonVisual.on_resize


**`PolygonVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### PolygonVisual.reset_batch


**`PolygonVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### PolygonVisual.set_box_index


**`PolygonVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### PolygonVisual.set_data


**`PolygonVisual.set_data(self, *args, **kwargs)`**

Update the visual data.

---

#### PolygonVisual.set_data_range


**`PolygonVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### PolygonVisual.set_primitive_type


**`PolygonVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### PolygonVisual.set_shader


**`PolygonVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### PolygonVisual.show


**`PolygonVisual.show(self)`**

Show the visual.

---

#### PolygonVisual.toggle


**`PolygonVisual.toggle(self)`**

Toggle the visual visibility.

---

#### PolygonVisual.validate


**`PolygonVisual.validate(self, pos=None, data_bounds=None, **kwargs)`**

Validate the requested data before passing it to set_data().

---

#### PolygonVisual.vertex_count


**`PolygonVisual.vertex_count(self, pos=None, **kwargs)`**

Number of vertices for the requested data.

---

### phy.plot.Range

Linear transform from a source rectangle to a target rectangle.

**Constructor**


* `from_bounds : 4-tuple`
    Bounds of the source rectangle.

* `to_bounds : 4-tuple`
    Bounds of the target rectangle.

* `from_gpu_var : str`
    Name of the GPU variable with the from bounds.

* `to_gpu_var : str`
    Name of the GPU variable with the to bounds.

---

#### Range.apply


**`Range.apply(self, arr, from_bounds=None, to_bounds=None)`**

Apply the transform to a NumPy array.

---

#### Range.glsl


**`Range.glsl(self, var)`**

Return a GLSL snippet that applies the transform to a given GLSL variable name.

---

#### Range.inverse


**`Range.inverse(self)`**

Return the inverse Range instance.

---

### phy.plot.Scale

Scale transform.

**Constructor**

* `amount : 2-tuple`
    Coordinates of the scaling.

* `gpu_var : str`
    The name of the GPU variable with the scaling vector.

---

#### Scale.apply


**`Scale.apply(self, arr, param=None)`**

Apply a scaling to a NumPy array.

---

#### Scale.glsl


**`Scale.glsl(self, var)`**

Return a GLSL snippet that applies the scaling to a given GLSL variable name.

---

#### Scale.inverse


**`Scale.inverse(self)`**

Return the inverse Scale instance.

---

### phy.plot.ScatterVisual

Scatter visual, displaying a fixed marker at various positions, colors, and marker sizes.

**Constructor**


* `marker : string (used for all points in the scatter visual)`
    Default: disc. Can be one of: arrow, asterisk, chevron, clover, club, cross, diamond,
    disc, ellipse, hbar, heart, infinity, pin, ring, spade, square, tag, triangle, vbar

**Parameters**


* `x : array-like (1D)`

* `y : array-like (1D)`

* `pos : array-like (2D)`

* `color : array-like (2D, shape[1] == 4)`

* `size : array-like (1D)`
    Marker sizes, in pixels

* `depth : array-like (1D)`

* `data_bounds : array-like (2D, shape[1] == 4)`

---

#### ScatterVisual.add_batch_data


**`ScatterVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### ScatterVisual.close


**`ScatterVisual.close(self)`**

Close the visual.

---

#### ScatterVisual.emit_visual_set_data


**`ScatterVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### ScatterVisual.hide


**`ScatterVisual.hide(self)`**

Hide the visual.

---

#### ScatterVisual.on_draw


**`ScatterVisual.on_draw(self)`**

Draw the visual.

---

#### ScatterVisual.on_resize


**`ScatterVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### ScatterVisual.reset_batch


**`ScatterVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### ScatterVisual.set_box_index


**`ScatterVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### ScatterVisual.set_color


**`ScatterVisual.set_color(self, color)`**

Change the color of the markers.

---

#### ScatterVisual.set_data


**`ScatterVisual.set_data(self, *args, **kwargs)`**

Update the visual data.

---

#### ScatterVisual.set_data_range


**`ScatterVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### ScatterVisual.set_marker_size


**`ScatterVisual.set_marker_size(self, marker_size)`**

Change the size of the markers.

---

#### ScatterVisual.set_primitive_type


**`ScatterVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### ScatterVisual.set_shader


**`ScatterVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### ScatterVisual.show


**`ScatterVisual.show(self)`**

Show the visual.

---

#### ScatterVisual.toggle


**`ScatterVisual.toggle(self)`**

Toggle the visual visibility.

---

#### ScatterVisual.validate


**`ScatterVisual.validate(self, x=None, y=None, pos=None, color=None, size=None, depth=None, data_bounds=None, **kwargs)`**

Validate the requested data before passing it to set_data().

---

#### ScatterVisual.vertex_count


**`ScatterVisual.vertex_count(self, x=None, y=None, pos=None, **kwargs)`**

Number of vertices for the requested data.

---

### phy.plot.TextVisual

Display strings at multiple locations.

**Constructor**


* `color : 4-tuple`

* `font_size : float`
    The font size, in points (8 by default).

**Parameters**


* `pos : array-like (2D)`
    Position of each string (of variable length).

* `text : list of strings (variable lengths)`

* `anchor : array-like (2D)`
    For each string, specifies the anchor of the string with respect to the string's position.

    Examples:

    * (0, 0): text centered at the position
    * (1, 1): the position is at the lower left of the string
    * (1, -1): the position is at the upper left of the string
    * (-1, 1): the position is at the lower right of the string
    * (-1, -1): the position is at the upper right of the string

    Values higher than 1 or lower than -1 can be used as margins, knowing that the unit
    of the anchor is (string width, string height).


* `data_bounds : array-like (2D, shape[1] == 4)`

---

#### TextVisual.add_batch_data


**`TextVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### TextVisual.close


**`TextVisual.close(self)`**

Close the visual.

---

#### TextVisual.emit_visual_set_data


**`TextVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### TextVisual.hide


**`TextVisual.hide(self)`**

Hide the visual.

---

#### TextVisual.on_draw


**`TextVisual.on_draw(self)`**

Draw the visual.

---

#### TextVisual.on_resize


**`TextVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### TextVisual.reset_batch


**`TextVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### TextVisual.set_box_index


**`TextVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### TextVisual.set_data


**`TextVisual.set_data(self, *args, **kwargs)`**

Update the visual data.

---

#### TextVisual.set_data_range


**`TextVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### TextVisual.set_primitive_type


**`TextVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### TextVisual.set_shader


**`TextVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### TextVisual.show


**`TextVisual.show(self)`**

Show the visual.

---

#### TextVisual.toggle


**`TextVisual.toggle(self)`**

Toggle the visual visibility.

---

#### TextVisual.validate


**`TextVisual.validate(self, pos=None, text=None, color=None, anchor=None, data_bounds=None, **kwargs)`**

Validate the requested data before passing it to set_data().

---

#### TextVisual.vertex_count


**`TextVisual.vertex_count(self, **kwargs)`**

Number of vertices for the requested data.

---

### phy.plot.TransformChain

A linear sequence of transforms.

---

#### TransformChain.add


**`TransformChain.add(self, transforms, origin=None)`**

Add some transforms.

---

#### TransformChain.apply


**`TransformChain.apply(self, arr)`**

Apply all transforms on an array.

---

#### TransformChain.get


**`TransformChain.get(self, class_name)`**

Get a transform in the chain from its name.

---

#### TransformChain.inverse


**`TransformChain.inverse(self)`**

Return the inverse chain of transforms.

---

#### TransformChain.transforms


**`TransformChain.transforms`**

List of transforms.

---

### phy.plot.Translate

Translation transform.

**Constructor**

* `amount : 2-tuple`
    Coordinates of the translation.

* `gpu_var : str`
    The name of the GPU variable with the translate vector.

---

#### Translate.apply


**`Translate.apply(self, arr, param=None)`**

Apply a translation to a NumPy array.

---

#### Translate.glsl


**`Translate.glsl(self, var)`**

Return a GLSL snippet that applies the translation to a given GLSL variable name.

---

#### Translate.inverse


**`Translate.inverse(self)`**

Return the inverse Translate instance.

---

### phy.plot.UniformPlotVisual

A plot visual with a uniform color.

**Constructor**


* `color : 4-tuple`

* `depth : scalar`

**Parameters**


* `x : array-like (1D), or list of 1D arrays for different plots`

* `y : array-like (1D), or list of 1D arrays, for different plots`

* `masks : array-like (1D)`
    Similar to an alpha channel, but for color saturation instead of transparency.

* `data_bounds : array-like (2D, shape[1] == 4)`

---

#### UniformPlotVisual.add_batch_data


**`UniformPlotVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### UniformPlotVisual.close


**`UniformPlotVisual.close(self)`**

Close the visual.

---

#### UniformPlotVisual.emit_visual_set_data


**`UniformPlotVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### UniformPlotVisual.hide


**`UniformPlotVisual.hide(self)`**

Hide the visual.

---

#### UniformPlotVisual.on_draw


**`UniformPlotVisual.on_draw(self)`**

Draw the visual.

---

#### UniformPlotVisual.on_resize


**`UniformPlotVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### UniformPlotVisual.reset_batch


**`UniformPlotVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### UniformPlotVisual.set_box_index


**`UniformPlotVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### UniformPlotVisual.set_data


**`UniformPlotVisual.set_data(self, *args, **kwargs)`**

Update the visual data.

---

#### UniformPlotVisual.set_data_range


**`UniformPlotVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### UniformPlotVisual.set_primitive_type


**`UniformPlotVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### UniformPlotVisual.set_shader


**`UniformPlotVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### UniformPlotVisual.show


**`UniformPlotVisual.show(self)`**

Show the visual.

---

#### UniformPlotVisual.toggle


**`UniformPlotVisual.toggle(self)`**

Toggle the visual visibility.

---

#### UniformPlotVisual.validate


**`UniformPlotVisual.validate(self, x=None, y=None, masks=None, data_bounds=None, **kwargs)`**

Validate the requested data before passing it to set_data().

---

#### UniformPlotVisual.vertex_count


**`UniformPlotVisual.vertex_count(self, y=None, **kwargs)`**

Number of vertices for the requested data.

---

### phy.plot.UniformScatterVisual

Scatter visual with a fixed marker color and size.

**Constructor**


* `marker : str`

* `color : 4-tuple`

* `size : scalar`

**Parameters**


* `x : array-like (1D)`

* `y : array-like (1D)`

* `pos : array-like (2D)`

* `masks : array-like (1D)`
    Similar to an alpha channel, but for color saturation instead of transparency.

* `data_bounds : array-like (2D, shape[1] == 4)`

---

#### UniformScatterVisual.add_batch_data


**`UniformScatterVisual.add_batch_data(self, **kwargs)`**

Prepare data to be added later with `PlotCanvas.add_visual()`.

---

#### UniformScatterVisual.close


**`UniformScatterVisual.close(self)`**

Close the visual.

---

#### UniformScatterVisual.emit_visual_set_data


**`UniformScatterVisual.emit_visual_set_data(self)`**

Emit canvas.visual_set_data event after data has been set in the visual.

---

#### UniformScatterVisual.hide


**`UniformScatterVisual.hide(self)`**

Hide the visual.

---

#### UniformScatterVisual.on_draw


**`UniformScatterVisual.on_draw(self)`**

Draw the visual.

---

#### UniformScatterVisual.on_resize


**`UniformScatterVisual.on_resize(self, width, height)`**

Update the window size in the OpenGL program.

---

#### UniformScatterVisual.reset_batch


**`UniformScatterVisual.reset_batch(self)`**

Reinitialize the batch.

---

#### UniformScatterVisual.set_box_index


**`UniformScatterVisual.set_box_index(self, box_index, data=None)`**

Set the visual's box index. This is used by layouts (e.g. subplot indices).

---

#### UniformScatterVisual.set_data


**`UniformScatterVisual.set_data(self, *args, **kwargs)`**

Update the visual data.

---

#### UniformScatterVisual.set_data_range


**`UniformScatterVisual.set_data_range(self, data_range)`**

Add a CPU Range transform for data normalization.

---

#### UniformScatterVisual.set_primitive_type


**`UniformScatterVisual.set_primitive_type(self, primitive_type)`**

Set the primitive type (points, lines, line_strip, line_fan, triangles).

---

#### UniformScatterVisual.set_shader


**`UniformScatterVisual.set_shader(self, name)`**

Set the built-in vertex and fragment shader.

---

#### UniformScatterVisual.show


**`UniformScatterVisual.show(self)`**

Show the visual.

---

#### UniformScatterVisual.toggle


**`UniformScatterVisual.toggle(self)`**

Toggle the visual visibility.

---

#### UniformScatterVisual.validate


**`UniformScatterVisual.validate(self, x=None, y=None, pos=None, masks=None, data_bounds=None, **kwargs)`**

Validate the requested data before passing it to set_data().

---

#### UniformScatterVisual.vertex_count


**`UniformScatterVisual.vertex_count(self, x=None, y=None, pos=None, **kwargs)`**

Number of vertices for the requested data.

---

## phy.cluster

Manual clustering facilities.

---

#### phy.cluster.estimate_missed_spikes


**`phy.cluster.estimate_missed_spikes(amplitudes, threshold=None, n_spikes=None, min_n_spikes=None)`**

Estimate the spikes of a unit that the detection threshold missed (Hill et al., 2011).

A Gaussian is fitted to the amplitudes at or above the threshold by maximum likelihood,
accounting for its missing tail below the threshold. The fraction of the unit's spikes that
were missed, `f1n` in the paper, is the fitted cumulative distribution at the threshold.

**Parameters**


* `amplitudes : array-like`
    The detection metric of the detected spikes of the unit, or of a sample of them, with
    the threshold in the lower tail. Non-finite values are ignored.

* `threshold : float or None`
    The detection threshold, in the units of `amplitudes`. By default, the lowest amplitude:
    the detected spikes lie above the threshold. Amplitudes below the threshold are not
    counted.

* `n_spikes : int or None`
    Number of detected spikes that `amplitudes` represents, when it is a sample. By
    default, the number of amplitudes.

* `min_n_spikes : int or None`
    Fewest amplitudes to fit, `MIN_N_SPIKES_FIT` by default.

**Returns**


* `estimate : Bunch`
    `threshold`, `n_detected` (detected spikes at or above the threshold), `fraction`
    (fraction of the unit's spikes below the threshold), `n_missed`, `n_total`
    (`n_detected + n_missed`), `mu` and `sigma` (the fitted Gaussian), and `reliable`
    (False when the fit reached the bounds of its parameters, or the mean lies below the
    threshold, so that most of the distribution is extrapolated). `fraction`, `n_missed`,
    `n_total`, `mu` and `sigma` are None when there are too few amplitudes to fit.

---

#### phy.cluster.select_traces


**`phy.cluster.select_traces(traces, interval, sample_rate=None)`**

Load traces in an interval (in seconds).

---

#### phy.cluster.waveform_error_bands


**`phy.cluster.waveform_error_bands(waveforms)`**

Return the edges of every error band of the mean of some waveforms.

**Parameters**


* `waveforms : array`
    The `(n_spikes, n_samples, n_channels)` waveforms whose mean is displayed.

**Returns**


* `bands : dict`
    Maps an error band type (a key of `WAVEFORM_ERROR_BANDS` other than `none`) to a pair
    `(lower, upper)` of `(1, n_samples, n_channels)` arrays, computed independently at
    every sample and channel over the `n_spikes` waveforms:

    * `sd`: the mean ± the sample standard deviation (`ddof=1`),
    * `sem`: the mean ± the standard error of the mean, `sd / sqrt(n_spikes)`,
    * `ci95`: the mean ± `t * sem`, with `t` the 97.5th percentile of Student's t
      distribution with `n_spikes - 1` degrees of freedom: a two-sided 95% confidence
      interval of the mean,
    * `iqr`: the 25th to the 75th percentile,
    * `p5_p95`: the 5th to the 95th percentile,
    * `range`: the minimum to the maximum.

    Percentiles interpolate linearly between the waveforms (`numpy.percentile`). `sd`,
    `sem` and `ci95` need at least two waveforms and are left out with fewer. There is no
    band at all without waveforms.

---

### phy.cluster.AmplitudeView

This view displays an amplitude plot for all selected clusters.

With `toggle_waveform_on_hover` checked in the view menu, a popup shows the waveform of the
spike under the mouse cursor. The GUI sets `hover_waveform`, a function mapping a spike id
to its waveform (see `HoverWaveformMixin`).

From its third point, the lasso is previewed: the spikes of the selected clusters inside it
are drawn in `split_preview_color`, here and in the other views of the GUI that show them
(see `SplitSelectionMixin`). The other views find these spikes among the spikes they show
with `spikes_in_lasso()`, which needs `spike_amplitudes`. The lasso of another view is
previewed here in the same way.

**Constructor**


* `amplitudes : dict`
    Dictionary `{amplitudes_type: function}`, for different types of amplitudes.

    Each function maps `cluster_ids` to a list
    `[Bunch(amplitudes, spike_ids, spike_times), ...]` for each cluster. Spikes without
    an amplitude (NaN) are not drawn, and the lasso and the threshold do not take them.
    Use `cluster_id=None` for background amplitudes.

* `spike_amplitudes : function`
    Optional function `(spike_ids, amplitudes_type) => Bunch(spike_times, amplitudes)`,
    the times and amplitudes of any spikes as the view shows them for the selected
    clusters, or None.

---

#### AmplitudeView.activate_split_selection


**`AmplitudeView.activate_split_selection(self)`**

Make this view's transient split selection the active built-in one.

---

#### AmplitudeView.attach


**`AmplitudeView.attach(self, gui)`**

Attach the view to the GUI.

---

#### AmplitudeView.clear_amplitude_split_threshold


**`AmplitudeView.clear_amplitude_split_threshold(self)`**

Clear the amplitude split threshold.

---

#### AmplitudeView.clear_drawn_selection


**`AmplitudeView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### AmplitudeView.clear_split_selection


**`AmplitudeView.clear_split_selection(self)`**

Clear this view's transient split selection.

Views with another kind of split preview can override this hook, call
``super()``, and clear their own preview state as well.

---

#### AmplitudeView.close


**`AmplitudeView.close(self)`**

Close the view.

---

#### AmplitudeView.cluster_color_index


**`AmplitudeView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### AmplitudeView.decrease_marker_size


**`AmplitudeView.decrease_marker_size(self)`**

Decrease the scaling parameter.

---

#### AmplitudeView.get_clusters_data


**`AmplitudeView.get_clusters_data(self, load_all=None, for_split=False)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

---

#### AmplitudeView.hide_hover_waveform


**`AmplitudeView.hide_hover_waveform(self)`**

Hide the waveform popup.

---

#### AmplitudeView.increase_marker_size


**`AmplitudeView.increase_marker_size(self)`**

Increase the scaling parameter.

---

#### AmplitudeView.next_amplitudes_type


**`AmplitudeView.next_amplitudes_type(self)`**

Switch to the next amplitudes type.

---

#### AmplitudeView.on_cluster


**`AmplitudeView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### AmplitudeView.on_mouse_click


**`AmplitudeView.on_mouse_click(self, e)`**

Select a time from the amplitude view to display in the trace view.

---

#### AmplitudeView.on_mouse_move


**`AmplitudeView.on_mouse_move(self, e)`**



---

#### AmplitudeView.on_mouse_press


**`AmplitudeView.on_mouse_press(self, e)`**



---

#### AmplitudeView.on_mouse_release


**`AmplitudeView.on_mouse_release(self, e)`**



---

#### AmplitudeView.on_mouse_wheel


**`AmplitudeView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### AmplitudeView.on_request_split


**`AmplitudeView.on_request_split(self, sender=None)`**

Return the spikes enclosed by the lasso.

---

#### AmplitudeView.on_select


**`AmplitudeView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### AmplitudeView.on_select_threaded


**`AmplitudeView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### AmplitudeView.plot


**`AmplitudeView.plot(self, **kwargs)`**

Update the view with the current cluster selection.

---

#### AmplitudeView.preview_clusters


**`AmplitudeView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### AmplitudeView.previous_amplitudes_type


**`AmplitudeView.previous_amplitudes_type(self)`**

Switch to the previous amplitudes type.

---

#### AmplitudeView.reset_marker_size


**`AmplitudeView.reset_marker_size(self)`**

Reset the scaling to the default value.

---

#### AmplitudeView.screenshot


**`AmplitudeView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### AmplitudeView.set_highlighted_clusters


**`AmplitudeView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### AmplitudeView.set_state


**`AmplitudeView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### AmplitudeView.show


**`AmplitudeView.show(self)`**

Show the underlying canvas.

---

#### AmplitudeView.show_time_range


**`AmplitudeView.show_time_range(self, interval=(0, 0))`**



---

#### AmplitudeView.spikes_in_lasso


**`AmplitudeView.spikes_in_lasso(self, spike_ids)`**

Return a boolean array telling which of these spikes are inside the lasso, or None.

The spikes are placed with `spike_amplitudes`, and None is returned without it, or if
it returns None for the current amplitudes type. The positions of the last few spike
sets are kept until the next plot, so that the lasso can change without loading them
again.

---

#### AmplitudeView.toggle_auto_update


**`AmplitudeView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### AmplitudeView.toggle_waveform_on_hover


**`AmplitudeView.toggle_waveform_on_hover(self, checked)`**

Show the waveform of the data point under the mouse cursor in a popup.

---

#### AmplitudeView.update_status


**`AmplitudeView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### AmplitudeView.amplitudes_type


**`AmplitudeView.amplitudes_type`**



---

#### AmplitudeView.marker_size


**`AmplitudeView.marker_size`**

Size of the spike markers, in pixels.

---

#### AmplitudeView.state


**`AmplitudeView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### AmplitudeView.status


**`AmplitudeView.status`**



---

### phy.cluster.CellTypeScatterView

A Cluster Scatter View that opens on the plot used to tell putative cell types apart:
the trough-to-peak duration of every cluster's waveform against its firing rate, on a
logarithmic scale.

The view does not label clusters. Where narrow and broad waveforms separate depends on the
brain area and the preparation: `set_guide_line()` draws a vertical line at a
trough-to-peak duration of your choice, as a visual aid only.

The axes, marker size and color scheme can be changed as in the Cluster Scatter View, and
`reset_to_cell_type_preset()` brings the preset back.

**Constructor**

Same as `ClusterScatterView`. The GUI gives `trough_to_peak_ms` and `half_width_ms` as
`extra_metrics`.

---

#### CellTypeScatterView.add_color_scheme


**`CellTypeScatterView.add_color_scheme(self, fun=None, name=None, cluster_ids=None, colormap=None, categorical=None, logarithmic=None, cluster_filter=None)`**

Add a color scheme to the view. Can be used as follows:

```python
@connect
def on_view_attached(gui, view):
    view.add_color_scheme(c.get_depth, name='depth', colormap='linear')
```

A scheme that highlights some of the clusters only has a `cluster_filter`, a function
`cluster_id => bool`. While it is the current scheme, `Ctrl+click` and `Ctrl+drag` in the
view select these clusters only.

---

#### CellTypeScatterView.attach


**`CellTypeScatterView.attach(self, gui)`**

Attach the view to the GUI.

---

#### CellTypeScatterView.axis_label


**`CellTypeScatterView.axis_label(self, dim)`**

Return the label of a dimension: its attribute, with its unit if known, and its
scale if it is logarithmic.

---

#### CellTypeScatterView.change_bindings


**`CellTypeScatterView.change_bindings(self, **kwargs)`**

Change the bindings.

---

#### CellTypeScatterView.clear_drawn_selection


**`CellTypeScatterView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### CellTypeScatterView.clear_split_selection


**`CellTypeScatterView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### CellTypeScatterView.close


**`CellTypeScatterView.close(self)`**

Close the view.

---

#### CellTypeScatterView.cluster_color_index


**`CellTypeScatterView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### CellTypeScatterView.decrease_marker_size


**`CellTypeScatterView.decrease_marker_size(self)`**

Decrease the scaling parameter.

---

#### CellTypeScatterView.get_cluster_colors


**`CellTypeScatterView.get_cluster_colors(self, cluster_ids, alpha=1.0)`**

Return the cluster colors depending on the currently-selected color scheme.

---

#### CellTypeScatterView.get_cluster_data


**`CellTypeScatterView.get_cluster_data(self, cluster_id)`**

Return the data of one cluster.

---

#### CellTypeScatterView.get_clusters_data


**`CellTypeScatterView.get_clusters_data(self, cluster_ids)`**

Return the data of a set of clusters, as a dictionary {cluster_id: Bunch}.

---

#### CellTypeScatterView.hide_hover_waveform


**`CellTypeScatterView.hide_hover_waveform(self)`**

Hide the waveform popup.

---

#### CellTypeScatterView.hover_text


**`CellTypeScatterView.hover_text(self, cluster_id)`**

Describe a cluster for the status bar: its id, group, amplitude and number of
spikes when the GUI has them, and its values on the axes.

---

#### CellTypeScatterView.increase_marker_size


**`CellTypeScatterView.increase_marker_size(self)`**

Increase the scaling parameter.

---

#### CellTypeScatterView.is_cluster_highlighted


**`CellTypeScatterView.is_cluster_highlighted(self, cluster_id)`**

Whether the current color scheme highlights a cluster: every cluster, unless the
scheme has a `cluster_filter`.

---

#### CellTypeScatterView.next_color_scheme


**`CellTypeScatterView.next_color_scheme(self)`**

Switch to the next color scheme.

---

#### CellTypeScatterView.on_cluster


**`CellTypeScatterView.on_cluster(self, sender, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### CellTypeScatterView.on_cluster_filter_changed


**`CellTypeScatterView.on_cluster_filter_changed(self)`**

Update the colors after the clusters that the color scheme highlights changed.

---

#### CellTypeScatterView.on_mouse_click


**`CellTypeScatterView.on_mouse_click(self, e)`**

Select a cluster by clicking on its template waveform.

---

#### CellTypeScatterView.on_mouse_move


**`CellTypeScatterView.on_mouse_move(self, e)`**

Show the waveform of the hovered cluster, if enabled, and tell the GUI about it.

---

#### CellTypeScatterView.on_mouse_wheel


**`CellTypeScatterView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### CellTypeScatterView.on_select


**`CellTypeScatterView.on_select(self, *args, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### CellTypeScatterView.on_select_threaded


**`CellTypeScatterView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### CellTypeScatterView.plot


**`CellTypeScatterView.plot(self, **kwargs)`**

Make the scatter plot, with the guide line.

---

#### CellTypeScatterView.prepare_color


**`CellTypeScatterView.prepare_color(self)`**

Compute the marker colors.

---

#### CellTypeScatterView.prepare_data


**`CellTypeScatterView.prepare_data(self)`**

Prepare the marker position, size, and color from the cluster information.

---

#### CellTypeScatterView.prepare_position


**`CellTypeScatterView.prepare_position(self)`**

Compute the marker positions.

---

#### CellTypeScatterView.prepare_size


**`CellTypeScatterView.prepare_size(self)`**

Compute the marker sizes.

---

#### CellTypeScatterView.preview_clusters


**`CellTypeScatterView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### CellTypeScatterView.previous_color_scheme


**`CellTypeScatterView.previous_color_scheme(self)`**

Switch to the previous color scheme.

---

#### CellTypeScatterView.reset_marker_size


**`CellTypeScatterView.reset_marker_size(self)`**

Reset the scaling to the default value.

---

#### CellTypeScatterView.reset_to_cell_type_preset


**`CellTypeScatterView.reset_to_cell_type_preset(self)`**

Show trough-to-peak duration (ms) against firing rate (log scale) again, colored by
cluster group.

---

#### CellTypeScatterView.screenshot


**`CellTypeScatterView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### CellTypeScatterView.set_cluster_ids


**`CellTypeScatterView.set_cluster_ids(self, all_cluster_ids)`**

Update the cluster data by specifying the list of all cluster ids.

---

#### CellTypeScatterView.set_fields


**`CellTypeScatterView.set_fields(self)`**



---

#### CellTypeScatterView.set_guide_line


**`CellTypeScatterView.set_guide_line(self, trough_to_peak_ms)`**

Draw a vertical guide line at a trough-to-peak duration in ms (0 removes the line).
It is a visual aid: no cluster is labelled.

---

#### CellTypeScatterView.set_highlighted_clusters


**`CellTypeScatterView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### CellTypeScatterView.set_size


**`CellTypeScatterView.set_size(self, field)`**

Set the dimension for the marker size.

---

#### CellTypeScatterView.set_spike_clusters


**`CellTypeScatterView.set_spike_clusters(self, spike_clusters)`**



---

#### CellTypeScatterView.set_state


**`CellTypeScatterView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### CellTypeScatterView.set_x_axis


**`CellTypeScatterView.set_x_axis(self, field)`**

Set the dimension for the x axis.

---

#### CellTypeScatterView.set_y_axis


**`CellTypeScatterView.set_y_axis(self, field)`**

Set the dimension for the y axis.

---

#### CellTypeScatterView.show


**`CellTypeScatterView.show(self)`**

Show the underlying canvas.

---

#### CellTypeScatterView.toggle_auto_update


**`CellTypeScatterView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### CellTypeScatterView.toggle_log_scale


**`CellTypeScatterView.toggle_log_scale(self, dim, checked)`**

Toggle logarithmic scaling for one of the dimensions.

---

#### CellTypeScatterView.toggle_waveform_on_hover


**`CellTypeScatterView.toggle_waveform_on_hover(self, checked)`**

Show the waveform of the data point under the mouse cursor in a popup.

---

#### CellTypeScatterView.update_cluster_sort


**`CellTypeScatterView.update_cluster_sort(self, cluster_ids)`**



---

#### CellTypeScatterView.update_color


**`CellTypeScatterView.update_color(self)`**

Update the cluster colors depending on the current color scheme.

---

#### CellTypeScatterView.update_select_color


**`CellTypeScatterView.update_select_color(self)`**

Update the cluster colors after the cluster selection changes.

---

#### CellTypeScatterView.update_status


**`CellTypeScatterView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### CellTypeScatterView.bindings


**`CellTypeScatterView.bindings`**



---

#### CellTypeScatterView.color_scheme


**`CellTypeScatterView.color_scheme`**

Current color scheme.

---

#### CellTypeScatterView.marker_size


**`CellTypeScatterView.marker_size`**

Size of the spike markers, in pixels.

---

#### CellTypeScatterView.n_hidden_clusters


**`CellTypeScatterView.n_hidden_clusters`**

Number of clusters that are not drawn because they have no position.

---

#### CellTypeScatterView.state


**`CellTypeScatterView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### CellTypeScatterView.status


**`CellTypeScatterView.status`**



---

### phy.cluster.ClusterMeta

Handle cluster metadata changes.

---

#### ClusterMeta.add_field


**`ClusterMeta.add_field(self, name, default_value=None)`**

Add a field with an optional default value.

---

#### ClusterMeta.from_dict


**`ClusterMeta.from_dict(self, dic)`**

Import data from a `{cluster_id: {field: value}}` dictionary.

---

#### ClusterMeta.get


**`ClusterMeta.get(self, field, cluster)`**

Retrieve the value of one cluster for a given field.

---

#### ClusterMeta.redo


**`ClusterMeta.redo(self)`**

Redo the next metadata change.

**Returns**


* `up : UpdateInfo instance`

---

#### ClusterMeta.set


**`ClusterMeta.set(self, field, clusters, value, add_to_stack=True)`**

Set the value of one of several clusters.

**Parameters**


* `field : str`
    The field to set.

* `clusters : list`
    The list of cluster ids to change.

* `value : str`
    The new metadata value for the given clusters.

* `add_to_stack : boolean`
    Whether this metadata change should be recorded in the undo stack.

**Returns**


* `up : UpdateInfo instance`

---

#### ClusterMeta.set_from_descendants


**`ClusterMeta.set_from_descendants(self, descendants, largest_old_cluster=None)`**

Update metadata of some clusters given the metadata of their ascendants.

A new cluster only inherits from its own ascendants: when a split takes spikes from
several clusters at once, the rest of each cluster keeps the values of that cluster.

**Parameters**


* `descendants : list`
    List of pairs (old_cluster_id, new_cluster_id)

* `largest_old_cluster : int`
    If available, the cluster id of the largest old cluster, used as a reference.

---

#### ClusterMeta.to_dict


**`ClusterMeta.to_dict(self, field)`**

Export data to a `{cluster_id: value}` dictionary, for a particular field.

---

#### ClusterMeta.undo


**`ClusterMeta.undo(self)`**

Undo the last metadata change.

**Returns**


* `up : UpdateInfo instance`

---

#### ClusterMeta.fields


**`ClusterMeta.fields`**

List of fields.

---

### phy.cluster.ClusterScatterView

This view shows all clusters in a customizable scatter plot.

A popup shows the waveform of the cluster under the mouse cursor. It is on by default, and
`toggle_waveform_on_hover` in the view menu turns it off. The GUI sets `hover_waveform`, a
function mapping a cluster id to its waveform (see `HoverWaveformMixin`).

**Constructor**


* `cluster_ids : array-like`
cluster_info: function
    Maps cluster_id => Bunch() with attributes.
bindings: dict
    Maps plot dimension to cluster attributes.

* `extra_metrics : dict`
    Maps the names of more cluster attributes to functions `cluster_id => value`. They are
    only computed for the dimensions they are bound to, so they may be slower than the
    columns of the cluster view.

* `field_labels : dict`
    Maps the names of cluster attributes to axis labels, such as `'depth (um)'`.

The status bar describes the cluster under the mouse cursor, and the view emits
`highlight_clusters` with the keyword argument `cluster_ids`, a list with this cluster or
an empty list, for the GUI to outline it in the cluster tables.

A cluster without a value on the x or y axis (None or NaN) is not drawn, and the status bar
counts these clusters. With a logarithmic scale, an axis shows `log10` of the values when
they are all positive, and `log(1 + value - smallest value)` otherwise; the axis label says
which.

---

#### ClusterScatterView.add_color_scheme


**`ClusterScatterView.add_color_scheme(self, fun=None, name=None, cluster_ids=None, colormap=None, categorical=None, logarithmic=None, cluster_filter=None)`**

Add a color scheme to the view. Can be used as follows:

```python
@connect
def on_view_attached(gui, view):
    view.add_color_scheme(c.get_depth, name='depth', colormap='linear')
```

A scheme that highlights some of the clusters only has a `cluster_filter`, a function
`cluster_id => bool`. While it is the current scheme, `Ctrl+click` and `Ctrl+drag` in the
view select these clusters only.

---

#### ClusterScatterView.attach


**`ClusterScatterView.attach(self, gui)`**

Attach the GUI.

---

#### ClusterScatterView.axis_label


**`ClusterScatterView.axis_label(self, dim)`**

Return the label of a dimension: its attribute, with its unit if known, and its
scale if it is logarithmic.

---

#### ClusterScatterView.change_bindings


**`ClusterScatterView.change_bindings(self, **kwargs)`**

Change the bindings.

---

#### ClusterScatterView.clear_drawn_selection


**`ClusterScatterView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### ClusterScatterView.clear_split_selection


**`ClusterScatterView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### ClusterScatterView.close


**`ClusterScatterView.close(self)`**

Close the view.

---

#### ClusterScatterView.cluster_color_index


**`ClusterScatterView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### ClusterScatterView.decrease_marker_size


**`ClusterScatterView.decrease_marker_size(self)`**

Decrease the scaling parameter.

---

#### ClusterScatterView.get_cluster_colors


**`ClusterScatterView.get_cluster_colors(self, cluster_ids, alpha=1.0)`**

Return the cluster colors depending on the currently-selected color scheme.

---

#### ClusterScatterView.get_cluster_data


**`ClusterScatterView.get_cluster_data(self, cluster_id)`**

Return the data of one cluster.

---

#### ClusterScatterView.get_clusters_data


**`ClusterScatterView.get_clusters_data(self, cluster_ids)`**

Return the data of a set of clusters, as a dictionary {cluster_id: Bunch}.

---

#### ClusterScatterView.hide_hover_waveform


**`ClusterScatterView.hide_hover_waveform(self)`**

Hide the waveform popup.

---

#### ClusterScatterView.hover_text


**`ClusterScatterView.hover_text(self, cluster_id)`**

Describe a cluster for the status bar: its id, group, amplitude and number of
spikes when the GUI has them, and its values on the axes.

---

#### ClusterScatterView.increase_marker_size


**`ClusterScatterView.increase_marker_size(self)`**

Increase the scaling parameter.

---

#### ClusterScatterView.is_cluster_highlighted


**`ClusterScatterView.is_cluster_highlighted(self, cluster_id)`**

Whether the current color scheme highlights a cluster: every cluster, unless the
scheme has a `cluster_filter`.

---

#### ClusterScatterView.next_color_scheme


**`ClusterScatterView.next_color_scheme(self)`**

Switch to the next color scheme.

---

#### ClusterScatterView.on_cluster


**`ClusterScatterView.on_cluster(self, sender, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### ClusterScatterView.on_cluster_filter_changed


**`ClusterScatterView.on_cluster_filter_changed(self)`**

Update the colors after the clusters that the color scheme highlights changed.

---

#### ClusterScatterView.on_mouse_click


**`ClusterScatterView.on_mouse_click(self, e)`**

Select a cluster by clicking on its template waveform.

---

#### ClusterScatterView.on_mouse_move


**`ClusterScatterView.on_mouse_move(self, e)`**

Show the waveform of the hovered cluster, if enabled, and tell the GUI about it.

---

#### ClusterScatterView.on_mouse_wheel


**`ClusterScatterView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### ClusterScatterView.on_select


**`ClusterScatterView.on_select(self, *args, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### ClusterScatterView.on_select_threaded


**`ClusterScatterView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### ClusterScatterView.plot


**`ClusterScatterView.plot(self, **kwargs)`**

Make the scatter plot.

---

#### ClusterScatterView.prepare_color


**`ClusterScatterView.prepare_color(self)`**

Compute the marker colors.

---

#### ClusterScatterView.prepare_data


**`ClusterScatterView.prepare_data(self)`**

Prepare the marker position, size, and color from the cluster information.

---

#### ClusterScatterView.prepare_position


**`ClusterScatterView.prepare_position(self)`**

Compute the marker positions.

---

#### ClusterScatterView.prepare_size


**`ClusterScatterView.prepare_size(self)`**

Compute the marker sizes.

---

#### ClusterScatterView.preview_clusters


**`ClusterScatterView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### ClusterScatterView.previous_color_scheme


**`ClusterScatterView.previous_color_scheme(self)`**

Switch to the previous color scheme.

---

#### ClusterScatterView.reset_marker_size


**`ClusterScatterView.reset_marker_size(self)`**

Reset the scaling to the default value.

---

#### ClusterScatterView.screenshot


**`ClusterScatterView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### ClusterScatterView.set_cluster_ids


**`ClusterScatterView.set_cluster_ids(self, all_cluster_ids)`**

Update the cluster data by specifying the list of all cluster ids.

---

#### ClusterScatterView.set_fields


**`ClusterScatterView.set_fields(self)`**



---

#### ClusterScatterView.set_highlighted_clusters


**`ClusterScatterView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### ClusterScatterView.set_size


**`ClusterScatterView.set_size(self, field)`**

Set the dimension for the marker size.

---

#### ClusterScatterView.set_spike_clusters


**`ClusterScatterView.set_spike_clusters(self, spike_clusters)`**



---

#### ClusterScatterView.set_state


**`ClusterScatterView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### ClusterScatterView.set_x_axis


**`ClusterScatterView.set_x_axis(self, field)`**

Set the dimension for the x axis.

---

#### ClusterScatterView.set_y_axis


**`ClusterScatterView.set_y_axis(self, field)`**

Set the dimension for the y axis.

---

#### ClusterScatterView.show


**`ClusterScatterView.show(self)`**

Show the underlying canvas.

---

#### ClusterScatterView.toggle_auto_update


**`ClusterScatterView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### ClusterScatterView.toggle_log_scale


**`ClusterScatterView.toggle_log_scale(self, dim, checked)`**

Toggle logarithmic scaling for one of the dimensions.

---

#### ClusterScatterView.toggle_waveform_on_hover


**`ClusterScatterView.toggle_waveform_on_hover(self, checked)`**

Show the waveform of the data point under the mouse cursor in a popup.

---

#### ClusterScatterView.update_cluster_sort


**`ClusterScatterView.update_cluster_sort(self, cluster_ids)`**



---

#### ClusterScatterView.update_color


**`ClusterScatterView.update_color(self)`**

Update the cluster colors depending on the current color scheme.

---

#### ClusterScatterView.update_select_color


**`ClusterScatterView.update_select_color(self)`**

Update the cluster colors after the cluster selection changes.

---

#### ClusterScatterView.update_status


**`ClusterScatterView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### ClusterScatterView.bindings


**`ClusterScatterView.bindings`**



---

#### ClusterScatterView.color_scheme


**`ClusterScatterView.color_scheme`**

Current color scheme.

---

#### ClusterScatterView.marker_size


**`ClusterScatterView.marker_size`**

Size of the spike markers, in pixels.

---

#### ClusterScatterView.n_hidden_clusters


**`ClusterScatterView.n_hidden_clusters`**

Number of clusters that are not drawn because they have no position.

---

#### ClusterScatterView.state


**`ClusterScatterView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### ClusterScatterView.status


**`ClusterScatterView.status`**



---

### phy.cluster.ClusterView

Display a table of all clusters with metrics and labels as columns. Derive from Table.

**Constructor**


* `parent : Qt widget`

* `data : list`
    List of dictionaries mapping fields to values.

* `columns : list`
    List of columns in the table.

* `sort : 2-tuple or list`
    Initial sort of the table as a pair (column_name, order), where order is
    either `asc` or `desc`, or a list of such pairs, primary key first.

* `skip_masked : bool`
    Whether navigation should skip noise and MUA rows.

---

#### ClusterView.accepts_cluster_drop


**`ClusterView.accepts_cluster_drop(self, source, cluster_ids)`**

Return whether a source table and payload satisfy this table's policy.

---

#### ClusterView.add


**`ClusterView.add(self, objects)`**



---

#### ClusterView.add_remove


**`ClusterView.add_remove(self, objects, ids)`**

Add and remove rows with one model reset, sort, and fit.

The other rows keep the order in which they are shown, ties included, and the sort
places the new rows among them. A new row that ties on every sort key with a removed
row takes the place of the first such row, so that a cluster made by a merge or a
split appears where its parent was. The other new rows come after the rows they tie
with.

---

#### ClusterView.add_style


**`ClusterView.add_style(self, style)`**

Append a stylesheet fragment.

---

#### ClusterView.batch_update


**`ClusterView.batch_update(self)`**

Coalesce expensive table fitting across related mutations.

---

#### ClusterView.change


**`ClusterView.change(self, objects)`**



---

#### ClusterView.clear_temporary_files


**`ClusterView.clear_temporary_files(self)`**

Compatibility no-op kept for callers from the removed WebEngine path.

---

#### ClusterView.cluster_ids_from_mime


**`ClusterView.cluster_ids_from_mime(mime)`**

Decode and validate a cluster-ID-only MIME payload.

---

#### ClusterView.column_order


**`ClusterView.column_order(self)`**

Return column names in their current visual order.

---

#### ClusterView.configure_cluster_drag_drop


**`ClusterView.configure_cluster_drag_drop(self, role, *, accepted_roles=(), drag_selected_rows=True)`**

Enable reusable cluster-ID drag/drop and declare accepted source roles.

---

#### ClusterView.emit_cluster_drop


**`ClusterView.emit_cluster_drop(self, source, cluster_ids, insertion)`**

Emit one domain-neutral transfer/reorder intent.

---

#### ClusterView.eval_js


**`ClusterView.eval_js(self, expr, callback=None)`**



---

#### ClusterView.eventFilter


**`ClusterView.eventFilter(self, obj, event)`**

eventFilter(self, a0: Optional[QObject], a1: Optional[QEvent]) -> bool

---

#### ClusterView.filter


**`ClusterView.filter(self, text='')`**



---

#### ClusterView.first


**`ClusterView.first(self, callback=None)`**



---

#### ClusterView.get


**`ClusterView.get(self, id, callback=None)`**



---

#### ClusterView.get_current_sort


**`ClusterView.get_current_sort(self, callback=None)`**



---

#### ClusterView.get_ids


**`ClusterView.get_ids(self, callback=None)`**



---

#### ClusterView.get_navigable_ids


**`ClusterView.get_navigable_ids(self, callback=None)`**



---

#### ClusterView.get_next_id


**`ClusterView.get_next_id(self, callback=None)`**



---

#### ClusterView.get_previous_id


**`ClusterView.get_previous_id(self, callback=None)`**



---

#### ClusterView.get_selected


**`ClusterView.get_selected(self, callback=None)`**



---

#### ClusterView.get_selected_ids


**`ClusterView.get_selected_ids(self)`**



---

#### ClusterView.get_sibling_id


**`ClusterView.get_sibling_id(self, row_id=None, direction='next')`**



---

#### ClusterView.is_ready


**`ClusterView.is_ready(self)`**



---

#### ClusterView.last


**`ClusterView.last(self, callback=None)`**



---

#### ClusterView.minimumSizeHint


**`ClusterView.minimumSizeHint(self)`**

minimumSizeHint(self) -> QSize

---

#### ClusterView.next


**`ClusterView.next(self, callback=None)`**



---

#### ClusterView.previous


**`ClusterView.previous(self, callback=None)`**



---

#### ClusterView.remove


**`ClusterView.remove(self, ids)`**



---

#### ClusterView.remove_all


**`ClusterView.remove_all(self)`**



---

#### ClusterView.remove_all_and_add


**`ClusterView.remove_all_and_add(self, objects, fit_columns=True)`**



---

#### ClusterView.scroll_to


**`ClusterView.scroll_to(self, id, *, center=False)`**



---

#### ClusterView.select


**`ClusterView.select(self, ids, callback=None, **kwargs)`**



---

#### ClusterView.select_toggle


**`ClusterView.select_toggle(self, row_id)`**



---

#### ClusterView.select_until


**`ClusterView.select_until(self, row_id)`**



---

#### ClusterView.selection_after_navigation


**`ClusterView.selection_after_navigation(self, direction='next')`**

Return the row selection produced by navigation without mutating the table.

---

#### ClusterView.set_busy


**`ClusterView.set_busy(self, busy)`**



---

#### ClusterView.set_column_order


**`ClusterView.set_column_order(self, names)`**

Restore a visual order by name, tolerating changed plugin columns.

---

#### ClusterView.set_column_texts


**`ClusterView.set_column_texts(self, texts)`**

Give the longest text expected in some columns, as `{name: text}`.

The widths of the columns are fitted once, to the first rows. This leaves enough room in
a column whose values are computed later. It has an effect once per column and text, so
that a column that the user made narrower stays so.

---

#### ClusterView.set_highlighted_ids


**`ClusterView.set_highlighted_ids(self, ids=())`**

Outline some rows, without selecting them.

---

#### ClusterView.set_selected_ids


**`ClusterView.set_selected_ids(self, ids, *, _invalidate_pending=True)`**

Project selected row IDs without emitting a selection event.

---

#### ClusterView.set_selected_index_mapping


**`ClusterView.set_selected_index_mapping(self, color_indices)`**

Set explicit selected-row palette indices independently of role order.

---

#### ClusterView.set_selected_index_offset


**`ClusterView.set_selected_index_offset(self, n)`**



---

#### ClusterView.set_sort_keys


**`ClusterView.set_sort_keys(self, keys)`**

Replace every sort key.

**Parameters**


* `keys : list`
    Pairs `(column_name, order)`, primary key first, where order is `asc` or `desc`.
    Keys naming a column that the table does not have are ignored.

---

#### ClusterView.set_state


**`ClusterView.set_state(self, state)`**

Set the cluster view state, with a specified sort.

---

#### ClusterView.sizeHint


**`ClusterView.sizeHint(self)`**

sizeHint(self) -> QSize

---

#### ClusterView.sort_by


**`ClusterView.sort_by(self, name, sort_dir='asc')`**

Sort by a column, keeping the previous sort keys as tie-breakers.

Sorting by `shank` and then by `n_spikes` orders the rows by spike count, and rows
with the same spike count by shank.

---

#### ClusterView.debouncer


**`ClusterView.debouncer`**



---

#### ClusterView.sort_keys


**`ClusterView.sort_keys`**

Every sort key as a `(column_name, order)` pair, primary key first.

---

#### ClusterView.state


**`ClusterView.state`**

Return the cluster view state, with the current sort and selection.

`current_sort` is the primary sort key and `sort_keys` lists every key, primary
key first.

---

### phy.cluster.Clustering

Handle cluster changes in a set of spikes.

**Constructor**


* `spike_clusters : array-like`
    Spike-cluster assignments, giving the cluster id of every spike.

* `new_cluster_id : int`
    Cluster id that is not used yet (and not used in the cache if there is one). We need to
    ensure that cluster ids are unique and not reused in a given session.

* `spikes_per_cluster : dict`
    Dictionary mapping each cluster id to the spike ids belonging to it. This is recomputed
    if not given. This object may take a while to compute, so it may be cached and passed
    to the constructor.

**Features**

* List of clusters appearing in a `spike_clusters` array
* Dictionary of spikes per cluster
* Merge
* Split and assign
* Undo/redo stack

**Notes**

The undo stack works by keeping the list of all spike cluster changes
made successively. Undoing consists of reapplying all changes from the
original `spike_clusters` array, except the last one.

**UpdateInfo**

Most methods of this class return an `UpdateInfo` instance. This object
contains information about the clustering changes done by the operation.
This object is used throughout the `phy.cluster.manual` package to let
different classes know about clustering changes.

`UpdateInfo` is a dictionary that also supports dot access (`Bunch` class).

---

#### Clustering.assign


**`Clustering.assign(self, spike_ids, spike_clusters_rel=0)`**

Make new spike cluster assignments.

**Parameters**


* `spike_ids : array-like`
    List of spike ids.

* `spike_clusters_rel : array-like`
    Relative cluster ids of the spikes in `spike_ids`. This
    must have the same size as `spike_ids`.

**Returns**


* `up : UpdateInfo instance`

**Note**

`spike_clusters_rel` contain *relative* cluster indices. Their values
don't matter: what matters is whether two give spikes
should end up in the same cluster or not. Adding a constant number
to all elements in `spike_clusters_rel` results in exactly the same
operation.

The final cluster ids are automatically generated by the `Clustering`
class. This is because we must ensure that all modified clusters
get brand new ids. The whole library is based on the assumption that
cluster ids are unique and "disposable". Changing a cluster always
results in a new cluster id being assigned.

If a spike is assigned to a new cluster, then all other spikes
belonging to the same cluster are assigned to a brand new cluster,
even if they were not changed explicitly by the `assign()` method.

In other words, the list of spikes affected by an `assign()` is almost
always a strict superset of the `spike_ids` parameter. The only case
where this is not true is when whole clusters change: this is called
a merge. It is implemented in a separate `merge()` method because it
is logically much simpler, and faster to execute.

---

#### Clustering.cluster_key


**`Clustering.cluster_key(self, cluster_id)`**

Return a key that always designates the same spikes, for a cache: the id of a cluster,
or the id and the number of the preview for a unit of `preview_units()`, as the next
preview or split may give its id to other spikes.

---

#### Clustering.cluster_spikes


**`Clustering.cluster_spikes(self, cluster_id)`**

Return the spikes of a cluster, as `spikes_per_cluster[cluster_id]`, but also those of a
cluster that `preview_merge()` hides: its id still designates the same spikes.

---

#### Clustering.displayed_clusters


**`Clustering.displayed_clusters(self, cluster_ids)`**

Return the clusters that the views show for some clusters: a preview replaces them by
the cluster that merging them would make, or by the units that splitting them would
make.

---

#### Clustering.displayed_spike_clusters


**`Clustering.displayed_spike_clusters(self, spike_ids)`**

Return the clusters of some spikes as the views show them: the units of
`preview_units()`, if any, instead of the clusters that they come from.

---

#### Clustering.end_merge_preview


**`Clustering.end_merge_preview(self)`**

Restore the clusters of the merge preview, if any. Return whether there was one.

---

#### Clustering.end_unit_preview


**`Clustering.end_unit_preview(self)`**

Forget the units of `preview_units()`, if any. Return whether there were some.

---

#### Clustering.merge


**`Clustering.merge(self, cluster_ids, to=None)`**

Merge several clusters to a new cluster.

**Parameters**


* `cluster_ids : array-like`
    List of clusters to merge.

* `to : integer`
    The id of the new cluster. By default, this is `new_cluster_id()`.

**Returns**


* `up : UpdateInfo instance`

---

#### Clustering.new_cluster_id


**`Clustering.new_cluster_id(self)`**

Generate a brand new cluster id.

**Note**

This new id strictly increases after an undo + new action,
meaning that old cluster ids are *not* reused. This ensures that
any cluster_id-based cache will always be valid even after undo
operations (i.e. no need for explicit cache invalidation in this case).

---

#### Clustering.preview_merge


**`Clustering.preview_merge(self, cluster_ids)`**

Show some clusters as if they were merged, until `end_merge_preview()`.

The spikes of the clusters are assigned to the id that a merge of the clusters would
give them, `new_cluster_id()`, so that everything reading `spike_clusters`,
`spikes_per_cluster` and `cluster_ids` sees the merged cluster. Nothing else
happens: the preview records no undo step, emits no `cluster` event and does not
use up the new id. Every action, `undo()`, `redo()` and `reset()` end it first.

Return the id of the merged cluster.

---

#### Clustering.preview_units


**`Clustering.preview_units(self, spike_ids, spike_clusters_rel)`**

Propose the units that `split(spike_ids, spike_clusters_rel)` would make, until
`end_unit_preview()`.

The units get the ids that the split would give them. They are added to
`spikes_per_cluster`, and `displayed_spike_clusters()` returns them, so that the views can
show them like any cluster. Nothing else changes: `spike_clusters` and `cluster_ids` are
still those of the curation, the clusters that would be split are still there, and no
`cluster` event is emitted. Every action, `undo()`, `redo()`, `reset()` and
`preview_merge()` end the preview first.

Return the ids of the units.

---

#### Clustering.redo


**`Clustering.redo(self)`**

Redo the last cluster assignment operation.

**Returns**


* `up : UpdateInfo instance of the changes done by this operation.`

---

#### Clustering.reset


**`Clustering.reset(self)`**

Reset the clustering to the original clustering.

All changes are lost.

---

#### Clustering.spikes_in_clusters


**`Clustering.spikes_in_clusters(self, clusters)`**

Return the array of spike ids belonging to a list of clusters.

---

#### Clustering.split


**`Clustering.split(self, spike_ids, spike_clusters_rel=0)`**

Split a number of spikes into a new cluster.

This is equivalent to an `assign()` to a single new cluster.

**Parameters**


* `spike_ids : array-like`
    Array of spike ids to split.

* `spike_clusters_rel : array-like (or None)`
    Array of relative spike clusters.

**Returns**


* `up : UpdateInfo instance`

**Note**

The note in the `assign()` method applies here as well. The list
of spikes affected by the split is almost always a strict superset
of the spike_ids parameter.

---

#### Clustering.undo


**`Clustering.undo(self)`**

Undo the last cluster assignment operation.

**Returns**


* `up : UpdateInfo instance of the changes done by this operation.`

---

#### Clustering.cluster_ids


**`Clustering.cluster_ids`**

Ordered list of ids of all non-empty clusters.

---

#### Clustering.merge_preview


**`Clustering.merge_preview`**

The merge that `preview_merge()` shows, as a `Bunch(cluster_ids, to)`, or None.

---

#### Clustering.n_clusters


**`Clustering.n_clusters`**

Total number of clusters.

---

#### Clustering.n_spikes


**`Clustering.n_spikes`**

Number of spikes.

---

#### Clustering.spike_clusters


**`Clustering.spike_clusters`**

A n_spikes-long vector containing the cluster ids of all spikes.

---

#### Clustering.spike_ids


**`Clustering.spike_ids`**

Array of all spike ids.

---

#### Clustering.spikes_per_cluster


**`Clustering.spikes_per_cluster`**

A dictionary {cluster_id: spike_ids}. It also has the units of `preview_units()`.

---

#### Clustering.unit_preview


**`Clustering.unit_preview`**

The units that `preview_units()` proposes, or None: a `Bunch` with `cluster_ids`, the
clusters that they come from, `to`, their ids, and `groups`, the group of each unit in
`spike_clusters_rel`, or -1 for the unit of the spikes left in a cluster.

---

### phy.cluster.CorrelogramView

A view showing the autocorrelogram of the selected clusters, and all cross-correlograms
of cluster pairs.

**Constructor**


* `correlograms : function`
    Maps `(cluster_ids, bin_size, window_size)` to an `(n_clusters, n_clusters, n_bins) array`.


* `firing_rate : function`
    Maps `(cluster_ids, bin_size)` to an `(n_clusters, n_clusters) array`

---

#### CorrelogramView.attach


**`CorrelogramView.attach(self, gui)`**

Attach the view to the GUI.

---

#### CorrelogramView.clear_drawn_selection


**`CorrelogramView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### CorrelogramView.clear_split_selection


**`CorrelogramView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### CorrelogramView.close


**`CorrelogramView.close(self)`**

Close the view.

---

#### CorrelogramView.cluster_color_index


**`CorrelogramView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### CorrelogramView.decrease


**`CorrelogramView.decrease(self)`**

Decrease the window size.

---

#### CorrelogramView.get_clusters_data


**`CorrelogramView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### CorrelogramView.increase


**`CorrelogramView.increase(self)`**

Increase the window size.

---

#### CorrelogramView.on_cluster


**`CorrelogramView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### CorrelogramView.on_mouse_release


**`CorrelogramView.on_mouse_release(self, e)`**

Request a row-cluster transfer after a stationary secondary click.

---

#### CorrelogramView.on_mouse_wheel


**`CorrelogramView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### CorrelogramView.on_select


**`CorrelogramView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### CorrelogramView.on_select_threaded


**`CorrelogramView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### CorrelogramView.plot


**`CorrelogramView.plot(self, **kwargs)`**

Update the view with the current cluster selection.

---

#### CorrelogramView.preview_clusters


**`CorrelogramView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### CorrelogramView.reset_scaling


**`CorrelogramView.reset_scaling(self)`**

Reset the window size to its default.

---

#### CorrelogramView.screenshot


**`CorrelogramView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### CorrelogramView.set_bin


**`CorrelogramView.set_bin(self, bin_size)`**

Set the correlogram bin size (in milliseconds).

Example: `1`

---

#### CorrelogramView.set_highlighted_clusters


**`CorrelogramView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### CorrelogramView.set_refractory_period


**`CorrelogramView.set_refractory_period(self, value)`**

Set the refractory period (in milliseconds).

---

#### CorrelogramView.set_state


**`CorrelogramView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### CorrelogramView.set_window


**`CorrelogramView.set_window(self, window_size)`**

Set the correlogram window size (in milliseconds).

Example: `100`

---

#### CorrelogramView.show


**`CorrelogramView.show(self)`**

Show the underlying canvas.

---

#### CorrelogramView.toggle_auto_update


**`CorrelogramView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### CorrelogramView.toggle_labels


**`CorrelogramView.toggle_labels(self, checked)`**

Show or hide all labels.

---

#### CorrelogramView.toggle_normalization


**`CorrelogramView.toggle_normalization(self, checked)`**

Change the normalization of the correlograms.

---

#### CorrelogramView.update_status


**`CorrelogramView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### CorrelogramView.state


**`CorrelogramView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### CorrelogramView.status


**`CorrelogramView.status`**



---

### phy.cluster.FeatureView

This view displays a 4x4 subplot matrix with different projections of the principal
component features. This view keeps track of which channels are currently shown.

When the mouse rests on a spike, the view draws it in `hovered_spike_color` in every
subplot and emits `spike_hovered`, and the GUI highlights the spike's waveform in the
Waveform View (see `HoverSpikeMixin`). It is on by default, and
`toggle_highlight_waveform_on_hover` in the view menu turns it off. Conversely,
`set_hovered_spike()` draws a spike hovered in another view, such as a waveform under the
mouse cursor in the Waveform View, in every subplot.

From its third point, the lasso is previewed: the spikes of the selected clusters inside it
are drawn in `split_preview_color` in every subplot, and in the other views of the GUI that
show them (see `SplitSelectionMixin`). The other views find these spikes among the spikes
they show with `spikes_in_lasso()`, which needs `spike_features` and `spike_attributes`.

Seeds placed with `Shift+click` divide the spikes of the selected clusters into groups with the
k-means algorithm, on all the principal components of the channels that the clusters share, and
the split action makes one cluster per group (see `SeededSplitMixin`).

With `joint_pcs`, the subplots show the principal components of the features of several channels
taken together, instead of those of single channels. These joint components are found with the
displayed spikes of the selected clusters, on the channels that these clusters share, and stay
the same until other clusters are selected: a split projects every spike of the clusters on
the components that are displayed.

**Constructor**


* `features : function`
    Maps `(cluster_id, channel_ids=None, load_all=False)` to
    `Bunch(data, channel_ids, channel_labels, spike_ids , masks, missing)`.
    * `data` is an `(n_spikes, n_channels, n_features)` array
    * `channel_ids` contains the channel ids of every row in `data`
    * `channel_labels` contains the channel labels of every row in `data`
    * `spike_ids` is a `(n_spikes,)` array
    * `masks` is an `(n_spikes, n_channels)` array
    * `missing` is an optional `(n_spikes, n_channels)` boolean array, True where a spike
      has no features on a channel: it is not drawn in the subplots of this channel

    This allows for a sparse format.


* `attributes : dict`
    Maps an attribute name to a 1D array with `n_spikes` numbers (for example, spike times).

* `spike_features : function`
    Optional function `(spike_ids, channel_ids) => array (n_spikes, n_channels,
    n_features)`, the features of any spikes as `features` gives them, with NaN for the
    spikes without features, or None.

* `spike_attributes : dict`
    Optional, maps an attribute name to a function `spike_ids => array (n_spikes,)`, the
    values of the attribute for any spikes. It is needed when `attributes` and `features` may
    take different spikes of a cluster, for example at random.

---

#### FeatureView.activate_split_selection


**`FeatureView.activate_split_selection(self)`**

Make this view's transient split selection the active built-in one.

---

#### FeatureView.add_seed


**`FeatureView.add_seed(self, box, pos)`**

Place a seed in a subplot, at a position between -1 and 1 along both axes.

---

#### FeatureView.attach


**`FeatureView.attach(self, gui)`**

Attach the view to the GUI.

---

#### FeatureView.clear_channels


**`FeatureView.clear_channels(self)`**

Reset the current channels.

---

#### FeatureView.clear_drawn_selection


**`FeatureView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### FeatureView.clear_seeds


**`FeatureView.clear_seeds(self)`**

Remove all the seeds.

---

#### FeatureView.clear_split_selection


**`FeatureView.clear_split_selection(self)`**

Clear the lasso and the seeds of this view.

---

#### FeatureView.close


**`FeatureView.close(self)`**

Close the view.

---

#### FeatureView.cluster_color_index


**`FeatureView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### FeatureView.decrease


**`FeatureView.decrease(self)`**

Decrease the scaling parameter.

---

#### FeatureView.decrease_marker_size


**`FeatureView.decrease_marker_size(self)`**

Decrease the scaling parameter.

---

#### FeatureView.get_clusters_data


**`FeatureView.get_clusters_data(self, fixed_channels=None, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### FeatureView.increase


**`FeatureView.increase(self)`**

Increase the scaling parameter.

---

#### FeatureView.increase_marker_size


**`FeatureView.increase_marker_size(self)`**

Increase the scaling parameter.

---

#### FeatureView.on_cluster


**`FeatureView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### FeatureView.on_mouse_click


**`FeatureView.on_mouse_click(self, e)`**

Select a feature dimension by clicking on a box in the feature view, or place a seed.

---

#### FeatureView.on_mouse_move


**`FeatureView.on_mouse_move(self, e)`**

Highlight the hovered spike in every subplot and its waveform in the Waveform View,
if enabled.

---

#### FeatureView.on_mouse_wheel


**`FeatureView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### FeatureView.on_request_split


**`FeatureView.on_request_split(self, sender=None)`**

Return the spikes enclosed by the lasso, or the spikes of the selected clusters divided
into the groups around the seeds, in a Bunch with `spike_ids` and `spike_clusters_rel`.

---

#### FeatureView.on_select


**`FeatureView.on_select(self, *args, **kwargs)`**



---

#### FeatureView.on_select_channel


**`FeatureView.on_select_channel(self, sender=None, channel_id=None, key=None, button=None)`**

Respond to the click on a channel from another view, and update the
relevant subplots.

---

#### FeatureView.on_select_threaded


**`FeatureView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### FeatureView.plot


**`FeatureView.plot(self, **kwargs)`**

Update the view with the selected clusters.

---

#### FeatureView.preview_clusters


**`FeatureView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### FeatureView.remove_seed


**`FeatureView.remove_seed(self, box, pos)`**

Remove the seed nearest to a position in a subplot.

---

#### FeatureView.reset_marker_size


**`FeatureView.reset_marker_size(self)`**

Reset the scaling to the default value.

---

#### FeatureView.reset_scaling


**`FeatureView.reset_scaling(self)`**

Reset the scaling to the default value.

---

#### FeatureView.screenshot


**`FeatureView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### FeatureView.set_grid_dim


**`FeatureView.set_grid_dim(self, grid_dim)`**

Change the grid dim dynamically.

**Parameters**

* `grid_dim : array-like (2D)`
    `grid_dim[row, col]` is a string with two values separated by a comma. Each value
    is the relative channel id (0, 1, 2...) followed by the PC (A, B, C...). For example,
    `grid_dim[row, col] = 0B,1A`. Each value can also be an attribute name, for example
    `time`. For example, `grid_dim[row, col] = time,2C`.

With `joint_pcs`, this grid is shown once the joint components are turned off.

---

#### FeatureView.set_highlighted_clusters


**`FeatureView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### FeatureView.set_hovered_spike


**`FeatureView.set_hovered_spike(self, spike_id=None, cluster_id=None)`**

Draw a spike hovered in another view, such as a waveform in the Waveform View, in
every subplot, in `hovered_spike_color`, or stop drawing it with `spike_id=None`.

A spike that the view does not display is placed with `spike_features` and
`spike_attributes`, and is not drawn without them. The spike under the mouse cursor in
this view takes precedence. `cluster_id` is not used. Nothing is loaded while the view
is hidden.

---

#### FeatureView.set_state


**`FeatureView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### FeatureView.show


**`FeatureView.show(self)`**

Show the underlying canvas.

---

#### FeatureView.spikes_in_lasso


**`FeatureView.spikes_in_lasso(self, spike_ids)`**

Return a boolean array telling which of these spikes are inside the lasso, or None.

The spikes are placed in the subplot of the lasso with `spike_features` and
`spike_attributes`, and None is returned without the function needed for one of its
dimensions. A spike without features is not inside. The positions of the last few spike
sets are kept until the next plot, so that the lasso can change without loading them
again.

---

#### FeatureView.toggle_auto_update


**`FeatureView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### FeatureView.toggle_automatic_channel_selection


**`FeatureView.toggle_automatic_channel_selection(self, checked)`**

Toggle the automatic selection of channels when the cluster selection changes.

---

#### FeatureView.toggle_highlight_waveform_on_hover


**`FeatureView.toggle_highlight_waveform_on_hover(self, checked)`**

Highlight the spike under the mouse cursor, and its waveform in the Waveform View.

---

#### FeatureView.toggle_joint_pcs


**`FeatureView.toggle_joint_pcs(self, checked)`**

Show the principal components of several channels taken together, instead of those of
single channels. They are found with the displayed spikes of the selected clusters.

---

#### FeatureView.toggle_place_seeds


**`FeatureView.toggle_place_seeds(self, checked)`**

Place a k-means seed with every click on the plots, and remove the nearest one with a
right click. The split action then makes one cluster per seed. Shift+click does the same at
any time.

---

#### FeatureView.toggle_preview_split


**`FeatureView.toggle_preview_split(self, checked)`**

Show the clusters that the seeds would make in the other views, or the selected clusters,
to compare them.

---

#### FeatureView.toggle_refine_seeds


**`FeatureView.toggle_refine_seeds(self, checked)`**

Adjust the groups with the k-means algorithm, which starts from the seeds, or put every
spike in the group of the nearest seed.

---

#### FeatureView.update_status


**`FeatureView.update_status(self)`**

Show the status of the view, with the colors of the groups around the seeds.

---

#### FeatureView.joint_pcs


**`FeatureView.joint_pcs`**

Whether the subplots show the joint principal components of several channels, instead of
the principal components of single channels.

---

#### FeatureView.marker_size


**`FeatureView.marker_size`**

Size of the spike markers, in pixels.

---

#### FeatureView.n_seeds


**`FeatureView.n_seeds`**

Number of seeds placed in the view.

---

#### FeatureView.state


**`FeatureView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### FeatureView.status


**`FeatureView.status`**



---

### phy.cluster.FiringRateView

Histogram view showing the time-dependent firing rate.

---

#### FiringRateView.attach


**`FiringRateView.attach(self, gui)`**

Attach the view to the GUI.

---

#### FiringRateView.clear_drawn_selection


**`FiringRateView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### FiringRateView.clear_split_selection


**`FiringRateView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### FiringRateView.close


**`FiringRateView.close(self)`**

Close the view.

---

#### FiringRateView.cluster_color_index


**`FiringRateView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### FiringRateView.decrease


**`FiringRateView.decrease(self)`**

Decrease the scaling parameter.

---

#### FiringRateView.edit_view_settings


**`FiringRateView.edit_view_settings(self)`**

Edit the histogram bin size and displayed range.

---

#### FiringRateView.get_clusters_data


**`FiringRateView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### FiringRateView.increase


**`FiringRateView.increase(self)`**

Increase the end of the x axis, up to the end of the data if it starts there.

---

#### FiringRateView.on_cluster


**`FiringRateView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### FiringRateView.on_mouse_wheel


**`FiringRateView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### FiringRateView.on_resize


**`FiringRateView.on_resize(self, e)`**

The room for the ticks of the axes, whose size is fixed, depends on the size of the
view. The histograms do not change.

---

#### FiringRateView.on_select


**`FiringRateView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### FiringRateView.on_select_threaded


**`FiringRateView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### FiringRateView.plot


**`FiringRateView.plot(self, **kwargs)`**

Update the view with the selected clusters.

---

#### FiringRateView.preview_clusters


**`FiringRateView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### FiringRateView.reset_scaling


**`FiringRateView.reset_scaling(self)`**

Reset the end of the x axis to its default: that of the view, or else of the data.

---

#### FiringRateView.screenshot


**`FiringRateView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### FiringRateView.set_bin_size


**`FiringRateView.set_bin_size(self, bin_size)`**

Set the bin size in the histogram.

---

#### FiringRateView.set_highlighted_clusters


**`FiringRateView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### FiringRateView.set_n_bins


**`FiringRateView.set_n_bins(self, n_bins)`**

Set the number of bins in the histogram.

---

#### FiringRateView.set_state


**`FiringRateView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### FiringRateView.set_x_max


**`FiringRateView.set_x_max(self, x_max)`**

Set the maximum value on the x axis for the histogram.

---

#### FiringRateView.set_x_min


**`FiringRateView.set_x_min(self, x_min)`**

Set the minimum value on the x axis for the histogram.

---

#### FiringRateView.show


**`FiringRateView.show(self)`**

Show the underlying canvas.

---

#### FiringRateView.toggle_auto_update


**`FiringRateView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### FiringRateView.update_status


**`FiringRateView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### FiringRateView.bin_size


**`FiringRateView.bin_size`**

Return the bin size (in seconds or milliseconds depending on `self.bin_unit`).

---

#### FiringRateView.state


**`FiringRateView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### FiringRateView.status


**`FiringRateView.status`**



---

### phy.cluster.HistogramView

This view displays a histogram for every selected cluster, along with a possible plot
and some text. To be overridden.

**Constructor**


* `cluster_stat : function`
    Maps `cluster_id` to `Bunch(data (1D array), plot (1D array), text)`.

---

#### HistogramView.attach


**`HistogramView.attach(self, gui)`**

Attach the view to the GUI.

---

#### HistogramView.clear_drawn_selection


**`HistogramView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### HistogramView.clear_split_selection


**`HistogramView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### HistogramView.close


**`HistogramView.close(self)`**

Close the view.

---

#### HistogramView.cluster_color_index


**`HistogramView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### HistogramView.decrease


**`HistogramView.decrease(self)`**

Decrease the scaling parameter.

---

#### HistogramView.edit_view_settings


**`HistogramView.edit_view_settings(self)`**

Edit the histogram bin size and displayed range.

---

#### HistogramView.get_clusters_data


**`HistogramView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### HistogramView.increase


**`HistogramView.increase(self)`**

Increase the end of the x axis, up to the end of the data if it starts there.

---

#### HistogramView.on_cluster


**`HistogramView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### HistogramView.on_mouse_wheel


**`HistogramView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### HistogramView.on_resize


**`HistogramView.on_resize(self, e)`**

The room for the ticks of the axes, whose size is fixed, depends on the size of the
view. The histograms do not change.

---

#### HistogramView.on_select


**`HistogramView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### HistogramView.on_select_threaded


**`HistogramView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### HistogramView.plot


**`HistogramView.plot(self, **kwargs)`**

Update the view with the selected clusters.

---

#### HistogramView.preview_clusters


**`HistogramView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### HistogramView.reset_scaling


**`HistogramView.reset_scaling(self)`**

Reset the end of the x axis to its default: that of the view, or else of the data.

---

#### HistogramView.screenshot


**`HistogramView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### HistogramView.set_bin_size


**`HistogramView.set_bin_size(self, bin_size)`**

Set the bin size in the histogram.

---

#### HistogramView.set_highlighted_clusters


**`HistogramView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### HistogramView.set_n_bins


**`HistogramView.set_n_bins(self, n_bins)`**

Set the number of bins in the histogram.

---

#### HistogramView.set_state


**`HistogramView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### HistogramView.set_x_max


**`HistogramView.set_x_max(self, x_max)`**

Set the maximum value on the x axis for the histogram.

---

#### HistogramView.set_x_min


**`HistogramView.set_x_min(self, x_min)`**

Set the minimum value on the x axis for the histogram.

---

#### HistogramView.show


**`HistogramView.show(self)`**

Show the underlying canvas.

---

#### HistogramView.toggle_auto_update


**`HistogramView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### HistogramView.update_status


**`HistogramView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### HistogramView.bin_size


**`HistogramView.bin_size`**

Return the bin size (in seconds or milliseconds depending on `self.bin_unit`).

---

#### HistogramView.state


**`HistogramView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### HistogramView.status


**`HistogramView.status`**



---

### phy.cluster.ISIView

Histogram view showing the interspike intervals.

---

#### ISIView.attach


**`ISIView.attach(self, gui)`**

Attach the view to the GUI.

---

#### ISIView.clear_drawn_selection


**`ISIView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### ISIView.clear_split_selection


**`ISIView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### ISIView.close


**`ISIView.close(self)`**

Close the view.

---

#### ISIView.cluster_color_index


**`ISIView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### ISIView.decrease


**`ISIView.decrease(self)`**

Decrease the scaling parameter.

---

#### ISIView.edit_view_settings


**`ISIView.edit_view_settings(self)`**

Edit the histogram bin size and displayed range.

---

#### ISIView.get_clusters_data


**`ISIView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### ISIView.increase


**`ISIView.increase(self)`**

Increase the end of the x axis, up to the end of the data if it starts there.

---

#### ISIView.on_cluster


**`ISIView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### ISIView.on_mouse_wheel


**`ISIView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### ISIView.on_resize


**`ISIView.on_resize(self, e)`**

The room for the ticks of the axes, whose size is fixed, depends on the size of the
view. The histograms do not change.

---

#### ISIView.on_select


**`ISIView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### ISIView.on_select_threaded


**`ISIView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### ISIView.plot


**`ISIView.plot(self, **kwargs)`**

Update the view with the selected clusters.

---

#### ISIView.preview_clusters


**`ISIView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### ISIView.reset_scaling


**`ISIView.reset_scaling(self)`**

Reset the end of the x axis to its default: that of the view, or else of the data.

---

#### ISIView.screenshot


**`ISIView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### ISIView.set_bin_size


**`ISIView.set_bin_size(self, bin_size)`**

Set the bin size in the histogram.

---

#### ISIView.set_highlighted_clusters


**`ISIView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### ISIView.set_n_bins


**`ISIView.set_n_bins(self, n_bins)`**

Set the number of bins in the histogram.

---

#### ISIView.set_state


**`ISIView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### ISIView.set_x_max


**`ISIView.set_x_max(self, x_max)`**

Set the maximum value on the x axis for the histogram.

---

#### ISIView.set_x_min


**`ISIView.set_x_min(self, x_min)`**

Set the minimum value on the x axis for the histogram.

---

#### ISIView.show


**`ISIView.show(self)`**

Show the underlying canvas.

---

#### ISIView.toggle_auto_update


**`ISIView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### ISIView.update_status


**`ISIView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### ISIView.bin_size


**`ISIView.bin_size`**

Return the bin size (in seconds or milliseconds depending on `self.bin_unit`).

---

#### ISIView.state


**`ISIView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### ISIView.status


**`ISIView.status`**



---

### phy.cluster.ManualClusteringView

Base class for clustering views.

Typical property objects:

- `self.canvas`: a `PlotCanvas` instance by default (can also be a `PlotCanvasMpl` instance).
- `self.default_shortcuts`: a dictionary with the default keyboard shortcuts for the view
- `self.shortcuts`: a dictionary with the actual keyboard shortcuts for the view (can be passed
  to the view's constructor).
- `self.state_attrs`: a tuple with all attributes that should be automatically saved in the
  view's global GUI state.
- `self.local_state_attrs`: like above, but for the local GUI state (dataset-dependent).

Events raised:

- `view_attached(view, gui)`: this is the event to connect to if you write a plugin that
  needs to modify a view.
- `is_busy(view)`
- `toggle_auto_update(view)`

---

#### ManualClusteringView.attach


**`ManualClusteringView.attach(self, gui)`**

Attach the view to the GUI.

Perform the following:

- Add the view to the GUI.
- Update the view's attribute from the GUI state
- Add the default view actions (auto_update, screenshot)
- Bind the on_select() method to the select event raised by the supervisor.

---

#### ManualClusteringView.clear_drawn_selection


**`ManualClusteringView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### ManualClusteringView.clear_split_selection


**`ManualClusteringView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### ManualClusteringView.close


**`ManualClusteringView.close(self)`**

Close the view.

---

#### ManualClusteringView.cluster_color_index


**`ManualClusteringView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### ManualClusteringView.get_clusters_data


**`ManualClusteringView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### ManualClusteringView.on_cluster


**`ManualClusteringView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### ManualClusteringView.on_select


**`ManualClusteringView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### ManualClusteringView.on_select_threaded


**`ManualClusteringView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### ManualClusteringView.plot


**`ManualClusteringView.plot(self, **kwargs)`**

Update the view with the current cluster selection.

---

#### ManualClusteringView.preview_clusters


**`ManualClusteringView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### ManualClusteringView.screenshot


**`ManualClusteringView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### ManualClusteringView.set_highlighted_clusters


**`ManualClusteringView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### ManualClusteringView.set_state


**`ManualClusteringView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### ManualClusteringView.show


**`ManualClusteringView.show(self)`**

Show the underlying canvas.

---

#### ManualClusteringView.toggle_auto_update


**`ManualClusteringView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### ManualClusteringView.update_status


**`ManualClusteringView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### ManualClusteringView.state


**`ManualClusteringView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### ManualClusteringView.status


**`ManualClusteringView.status`**

To be overridden.

---

### phy.cluster.MissedSpikesView

This view estimates, for every selected cluster, the spikes that the detection threshold
missed, with the method of Hill et al. (2011), from the histogram of the cluster's spike
amplitudes (see `estimate_missed_spikes()`).

Each subplot shows the histogram of a cluster's amplitudes, in numbers of spikes per bin,
the detection threshold as a vertical line, and the fitted Gaussian distribution of the
unit, whose shaded area below the threshold is the number of missed spikes. The text gives
the number of missed spikes out of the estimated total, and their percentage. It is above
the histogram, and is shortened to the percentage where the subplots are small.

The detection threshold is the lowest amplitude of each cluster unless a threshold is set
for the current amplitude type (`set_detection_threshold`). Amplitudes that are mostly
negative, such as some features, are used as magnitudes.

The view previews the split selection of the other views of the GUI (see
`SplitSelectionMixin`): a lasso, the split boxes of the Waveform View, or the amplitude
threshold of the Amplitude View. The spikes that the split would split off are drawn in
`split_preview_color`, and the text gives a second estimate for the spikes that the cluster
would keep.

**Constructor**


* `amplitudes : dict`
    Dictionary `{amplitudes_type: function}`. Each function maps a `cluster_id` to a
    `Bunch(spike_ids, amplitudes, n_spikes)`: a sample of the cluster's spikes, their
    amplitudes, and the number of spikes of the cluster.

* `amplitudes_type : str`
    The amplitude type shown first.

* `spike_amplitudes : function`
    Optional function `(spike_ids, amplitudes_type, cluster_id) => amplitudes`, the
    amplitudes of any spikes as the Amplitude View shows them when `cluster_id` is selected,
    or None. It previews the threshold of the Amplitude View.

---

#### MissedSpikesView.activate_split_selection


**`MissedSpikesView.activate_split_selection(self)`**

Make this view's transient split selection the active built-in one.

---

#### MissedSpikesView.attach


**`MissedSpikesView.attach(self, gui)`**

Attach the view to the GUI.

---

#### MissedSpikesView.clear_drawn_selection


**`MissedSpikesView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### MissedSpikesView.clear_split_selection


**`MissedSpikesView.clear_split_selection(self)`**

This view has no split selection of its own.

---

#### MissedSpikesView.close


**`MissedSpikesView.close(self)`**

Close the view.

---

#### MissedSpikesView.cluster_color_index


**`MissedSpikesView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### MissedSpikesView.get_clusters_data


**`MissedSpikesView.get_clusters_data(self, load_all=None)`**

Return a Bunch for every selected cluster, with its amplitudes and its estimate of
missed spikes.

---

#### MissedSpikesView.next_amplitudes_type


**`MissedSpikesView.next_amplitudes_type(self)`**

Switch to the next amplitudes type.

---

#### MissedSpikesView.on_amplitude_split_preview_changed


**`MissedSpikesView.on_amplitude_split_preview_changed(self, sender, cluster_id=None, amplitudes_type=None, threshold=None)`**

Preview the amplitude threshold of the Amplitude View, or stop previewing it.

---

#### MissedSpikesView.on_cluster


**`MissedSpikesView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### MissedSpikesView.on_resize


**`MissedSpikesView.on_resize(self, e)`**

The room for the text, whose size is fixed, depends on the size of the view.

---

#### MissedSpikesView.on_select


**`MissedSpikesView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### MissedSpikesView.on_select_threaded


**`MissedSpikesView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### MissedSpikesView.plot


**`MissedSpikesView.plot(self, **kwargs)`**

Update the view with the current cluster selection.

---

#### MissedSpikesView.preview_clusters


**`MissedSpikesView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### MissedSpikesView.previous_amplitudes_type


**`MissedSpikesView.previous_amplitudes_type(self)`**

Switch to the previous amplitudes type.

---

#### MissedSpikesView.screenshot


**`MissedSpikesView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### MissedSpikesView.set_detection_threshold


**`MissedSpikesView.set_detection_threshold(self, threshold)`**

Set the detection threshold of the current amplitude type, in its units.

`auto`, None, or a value of 0 or less uses the lowest amplitude of each cluster.

---

#### MissedSpikesView.set_highlighted_clusters


**`MissedSpikesView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### MissedSpikesView.set_n_bins


**`MissedSpikesView.set_n_bins(self, n_bins)`**

Set the number of bins of the histograms.

---

#### MissedSpikesView.set_state


**`MissedSpikesView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### MissedSpikesView.show


**`MissedSpikesView.show(self)`**

Show the underlying canvas.

---

#### MissedSpikesView.spikes_in_lasso


**`MissedSpikesView.spikes_in_lasso(self, spike_ids)`**

Return a boolean array telling which of these spikes are inside the lasso of this
view, or None if the view cannot tell.

The other views of the GUI call it on the spikes they display, to preview the lasso.
Views whose lasso selects spikes override it.

---

#### MissedSpikesView.toggle_auto_update


**`MissedSpikesView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### MissedSpikesView.update_status


**`MissedSpikesView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### MissedSpikesView.use_lowest_amplitude_as_threshold


**`MissedSpikesView.use_lowest_amplitude_as_threshold(self)`**

Use the lowest amplitude of each cluster as its detection threshold.

---

#### MissedSpikesView.amplitudes_type


**`MissedSpikesView.amplitudes_type`**

The current amplitude type.

---

#### MissedSpikesView.detection_threshold


**`MissedSpikesView.detection_threshold`**

The detection threshold of the current amplitude type, or None for the lowest
amplitude of each cluster.

---

#### MissedSpikesView.detection_thresholds


**`MissedSpikesView.detection_thresholds`**

The detection thresholds set by the user, `{amplitudes_type: threshold}`.

---

#### MissedSpikesView.state


**`MissedSpikesView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### MissedSpikesView.status


**`MissedSpikesView.status`**



---

### phy.cluster.ProbeView

This view displays the positions of all channels on the probe, highlighting channels
where the selected clusters belong.

The size of a cluster's marker on a channel shows the amplitude of its spikes on that channel,
relative to the largest amplitude among the selected clusters. The markers have a solid
outline and a translucent fill, so that those that overlap can be told apart.

The view can also show a single marker per cluster, at the estimated position of the cluster
on the probe (`toggle_show_unit_positions()`).

**Constructor**


* `positions : array-like`
    An `(n_channels, 2)` array with the channel positions

* `best_channels : function`
    Maps `cluster_id` to the list of the best_channel_ids.

* `channel_labels : list`
    List of channel label strings.

* `dead_channels : list`
    List of dead channel ids.

* `channel_amplitudes : function`
    Maps `cluster_id` to a tuple `(channel_ids, amplitudes)` with the amplitude of the
    cluster's spikes on some channels, or to None if it is unknown. By default, all markers
    have the same size.

* `cluster_position : function`
    Maps `cluster_id` to the estimated position `(x, y)` of the cluster, in the units of
    `positions`, or to None or NaN if it is unknown. Without this function, the view does
    not offer to show the clusters at their estimated positions.

---

#### ProbeView.attach


**`ProbeView.attach(self, gui)`**

Attach the view to the GUI.

---

#### ProbeView.clear_drawn_selection


**`ProbeView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### ProbeView.clear_split_selection


**`ProbeView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### ProbeView.close


**`ProbeView.close(self)`**

Close the view.

---

#### ProbeView.cluster_color_index


**`ProbeView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### ProbeView.decrease_marker_size


**`ProbeView.decrease_marker_size(self)`**

Decrease the scaling parameter.

---

#### ProbeView.get_clusters_data


**`ProbeView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### ProbeView.increase_marker_size


**`ProbeView.increase_marker_size(self)`**

Increase the scaling parameter.

---

#### ProbeView.on_cluster


**`ProbeView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### ProbeView.on_mouse_wheel


**`ProbeView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### ProbeView.on_select


**`ProbeView.on_select(self, cluster_ids=(), **kwargs)`**

Update the view with the selected clusters.

---

#### ProbeView.on_select_threaded


**`ProbeView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### ProbeView.plot


**`ProbeView.plot(self, **kwargs)`**

Update the view with the current cluster selection.

---

#### ProbeView.preview_clusters


**`ProbeView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### ProbeView.reset_marker_size


**`ProbeView.reset_marker_size(self)`**

Reset the scaling to the default value.

---

#### ProbeView.screenshot


**`ProbeView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### ProbeView.set_highlighted_clusters


**`ProbeView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### ProbeView.set_state


**`ProbeView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### ProbeView.show


**`ProbeView.show(self)`**

Show the underlying canvas.

---

#### ProbeView.toggle_auto_update


**`ProbeView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### ProbeView.toggle_show_labels


**`ProbeView.toggle_show_labels(self, checked)`**

Toggle the display of the channel ids.

---

#### ProbeView.toggle_show_unit_positions


**`ProbeView.toggle_show_unit_positions(self, checked)`**

Show one circle per selected cluster, at its estimated position on the probe, instead
of one on each of its channels.

---

#### ProbeView.update_status


**`ProbeView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### ProbeView.marker_size


**`ProbeView.marker_size`**

Scale of the markers of the clusters, 1 by default. The markers of the channels shrink
with them, but do not grow, as they would cover each other.

---

#### ProbeView.state


**`ProbeView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### ProbeView.status


**`ProbeView.status`**



---

### phy.cluster.RasterView

This view shows a raster plot of all clusters.

**Constructor**


* `spike_times : array-like`
    An `(n_spikes,)` array with the spike times, in seconds.

* `spike_clusters : array-like`
    An `(n_spikes,)` array with the spike-cluster assignments.

* `cluster_ids : array-like`
    The list of all clusters to show initially.

---

#### RasterView.add_color_scheme


**`RasterView.add_color_scheme(self, fun=None, name=None, cluster_ids=None, colormap=None, categorical=None, logarithmic=None, cluster_filter=None)`**

Add a color scheme to the view. Can be used as follows:

```python
@connect
def on_view_attached(gui, view):
    view.add_color_scheme(c.get_depth, name='depth', colormap='linear')
```

A scheme that highlights some of the clusters only has a `cluster_filter`, a function
`cluster_id => bool`. While it is the current scheme, `Ctrl+click` and `Ctrl+drag` in the
view select these clusters only.

---

#### RasterView.attach


**`RasterView.attach(self, gui)`**

Attach the view to the GUI.

---

#### RasterView.clear_drawn_selection


**`RasterView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### RasterView.clear_split_selection


**`RasterView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### RasterView.close


**`RasterView.close(self)`**

Close the view.

---

#### RasterView.cluster_color_index


**`RasterView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### RasterView.decrease_marker_size


**`RasterView.decrease_marker_size(self)`**

Decrease the scaling parameter.

---

#### RasterView.get_cluster_colors


**`RasterView.get_cluster_colors(self, cluster_ids, alpha=1.0)`**

Return the cluster colors depending on the currently-selected color scheme.

---

#### RasterView.get_clusters_data


**`RasterView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### RasterView.increase_marker_size


**`RasterView.increase_marker_size(self)`**

Increase the scaling parameter.

---

#### RasterView.is_cluster_highlighted


**`RasterView.is_cluster_highlighted(self, cluster_id)`**

Whether the current color scheme highlights a cluster: every cluster, unless the
scheme has a `cluster_filter`.

---

#### RasterView.next_color_scheme


**`RasterView.next_color_scheme(self)`**

Switch to the next color scheme.

---

#### RasterView.on_cluster


**`RasterView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### RasterView.on_cluster_filter_changed


**`RasterView.on_cluster_filter_changed(self)`**

Update the colors after the clusters that the color scheme highlights changed.

---

#### RasterView.on_mouse_click


**`RasterView.on_mouse_click(self, e)`**

Select a cluster by clicking in the raster plot.

---

#### RasterView.on_mouse_wheel


**`RasterView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### RasterView.on_select


**`RasterView.on_select(self, *args, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### RasterView.on_select_threaded


**`RasterView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### RasterView.plot


**`RasterView.plot(self, **kwargs)`**

Make the raster plot.

---

#### RasterView.preview_clusters


**`RasterView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### RasterView.previous_color_scheme


**`RasterView.previous_color_scheme(self)`**

Switch to the previous color scheme.

---

#### RasterView.reset_marker_size


**`RasterView.reset_marker_size(self)`**

Reset the scaling to the default value.

---

#### RasterView.screenshot


**`RasterView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### RasterView.set_cluster_ids


**`RasterView.set_cluster_ids(self, cluster_ids)`**

Set the shown clusters, which can be filtered and in any order (from top to bottom).

---

#### RasterView.set_highlighted_clusters


**`RasterView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### RasterView.set_spike_clusters


**`RasterView.set_spike_clusters(self, spike_clusters)`**

Set the spike clusters for all spikes.

---

#### RasterView.set_state


**`RasterView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### RasterView.show


**`RasterView.show(self)`**

Show the underlying canvas.

---

#### RasterView.toggle_auto_update


**`RasterView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### RasterView.update_cluster_sort


**`RasterView.update_cluster_sort(self, cluster_ids)`**

Update the order of all clusters.

---

#### RasterView.update_color


**`RasterView.update_color(self)`**

Update the color of the spikes, depending on the selected clusters.

---

#### RasterView.update_select_color


**`RasterView.update_select_color(self)`**

Update the cluster colors after the cluster selection changes.

---

#### RasterView.update_status


**`RasterView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### RasterView.zoom_to_time_range


**`RasterView.zoom_to_time_range(self, interval)`**

Zoom to a time interval.

---

#### RasterView.color_scheme


**`RasterView.color_scheme`**

Current color scheme.

---

#### RasterView.marker_size


**`RasterView.marker_size`**

Size of the spike markers, in pixels.

---

#### RasterView.state


**`RasterView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### RasterView.status


**`RasterView.status`**



---

### phy.cluster.ScatterView

This view displays a scatter plot for all selected clusters.

From its third point, the lasso is previewed: the spikes inside it are drawn in
`split_preview_color`. The lasso of another view, such as the Feature View, is previewed
here in the same way (see `SplitSelectionMixin`).

**Constructor**


* `coords : function`
    Maps `cluster_ids` to a list `[Bunch(x, y, spike_ids, data_bounds), ...]` for each cluster.

---

#### ScatterView.activate_split_selection


**`ScatterView.activate_split_selection(self)`**

Make this view's transient split selection the active built-in one.

---

#### ScatterView.attach


**`ScatterView.attach(self, gui)`**



---

#### ScatterView.clear_drawn_selection


**`ScatterView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### ScatterView.clear_split_selection


**`ScatterView.clear_split_selection(self)`**

Clear this view's transient split selection.

Views with another kind of split preview can override this hook, call
``super()``, and clear their own preview state as well.

---

#### ScatterView.close


**`ScatterView.close(self)`**

Close the view.

---

#### ScatterView.cluster_color_index


**`ScatterView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### ScatterView.decrease_marker_size


**`ScatterView.decrease_marker_size(self)`**

Decrease the scaling parameter.

---

#### ScatterView.get_clusters_data


**`ScatterView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

---

#### ScatterView.increase_marker_size


**`ScatterView.increase_marker_size(self)`**

Increase the scaling parameter.

---

#### ScatterView.on_cluster


**`ScatterView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### ScatterView.on_mouse_wheel


**`ScatterView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### ScatterView.on_request_split


**`ScatterView.on_request_split(self, sender=None)`**

Return the spikes enclosed by the lasso.

---

#### ScatterView.on_select


**`ScatterView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### ScatterView.on_select_threaded


**`ScatterView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### ScatterView.plot


**`ScatterView.plot(self, **kwargs)`**

Update the view with the current cluster selection.

---

#### ScatterView.preview_clusters


**`ScatterView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### ScatterView.reset_marker_size


**`ScatterView.reset_marker_size(self)`**

Reset the scaling to the default value.

---

#### ScatterView.screenshot


**`ScatterView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### ScatterView.set_highlighted_clusters


**`ScatterView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### ScatterView.set_state


**`ScatterView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### ScatterView.show


**`ScatterView.show(self)`**

Show the underlying canvas.

---

#### ScatterView.spikes_in_lasso


**`ScatterView.spikes_in_lasso(self, spike_ids)`**

Return a boolean array telling which of these spikes are inside the lasso of this
view, or None if the view cannot tell.

The other views of the GUI call it on the spikes they display, to preview the lasso.
Views whose lasso selects spikes override it.

---

#### ScatterView.toggle_auto_update


**`ScatterView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### ScatterView.update_status


**`ScatterView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### ScatterView.marker_size


**`ScatterView.marker_size`**

Size of the spike markers, in pixels.

---

#### ScatterView.state


**`ScatterView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### ScatterView.status


**`ScatterView.status`**

To be overridden.

---

### phy.cluster.SeparabilityView

This view tells whether the selected clusters are separable in feature space, and how
well one cluster is isolated from the other spikes on its channels.

The features are the principal components that the sorter saved for every spike. All
numbers come from a sample of the spikes of each cluster, always the same one, and compare
clusters of one recording with each other: they are relative, not absolute, measures.

With two or more clusters selected, each subplot compares the first cluster with one of
the others, on the channels where both have features: the spikes of the two clusters are
projected on their Fisher linear discriminant, the axis that separates them best, and the
two histograms are drawn over each other in the colors of the clusters. Two separate
humps are two separable clusters; one lump is a candidate for merging. The text gives d′,
the distance between the two humps in standard deviations, and the percentage of spikes on
the wrong side of the midpoint, both measured on spikes that were not used to find the axis
(see `phy.cluster._separability.fisher_separability()`).

With one cluster selected, the view shows the histograms of the Mahalanobis distances to
the center of the cluster of its own spikes and of the spikes of the neighbouring clusters
that have features on its channels, and gives the isolation distance, the L-ratio and
the nearest-neighbour hit rate of the cluster (see
`phy.cluster._separability.cluster_isolation()`).

The view previews the split selection of the other views of the GUI (see
`SplitSelectionMixin`): with one cluster selected and a lasso, the split boxes of the
Waveform View, or the amplitude threshold of the Amplitude View, it compares the spikes
that the split would split off, in `split_preview_color`, with the spikes that the cluster
would keep. During a merge preview it shows the isolation of the merged cluster.

The text is above the histograms. Where the subplots are small, it is shortened to the main
numbers: enlarge the view to see all of it.

Hovering a histogram names its cluster in the status bar and emits `highlight_clusters`
with the keyword argument `cluster_ids`.

**Constructor**


* `features : function`
    Maps `(cluster_ids, n_spikes)` to a `Bunch(channel_ids, channel_labels, clusters)`,
    where `clusters` is a list with, for every cluster, a `Bunch(cluster_id, spike_ids,
    data, n_spikes)`: a sample of at most `n_spikes` spikes of the cluster, their features
    `(n, n_channels, n_pcs)` on `channel_ids` with NaN where a spike has no features, and
    the number of spikes of the cluster. The Bunch of a cluster can also have
    `best_channels`, the indices of its channels in `channel_ids`, the best first: two
    clusters are then compared on their best channels taken in turn, whichever was selected
    first. Or to None without features.

* `other_features : function`
    Maps `(cluster_id, channel_ids, n_spikes)` to a `Bunch(data, n_spikes, n_clusters)`: the
    features on `channel_ids` of a sample of at most `n_spikes` spikes of the neighbouring
    clusters, the number of spikes of these clusters, and their number. Or to None.

* `spike_amplitudes : function`
    Optional function `(spike_ids, amplitudes_type, cluster_id) => amplitudes`, the
    amplitudes of any spikes as the Amplitude View shows them when `cluster_id` is selected,
    or None. It previews the threshold of the Amplitude View.

---

#### SeparabilityView.activate_split_selection


**`SeparabilityView.activate_split_selection(self)`**

Make this view's transient split selection the active built-in one.

---

#### SeparabilityView.attach


**`SeparabilityView.attach(self, gui)`**

Attach the view to the GUI.

---

#### SeparabilityView.clear_drawn_selection


**`SeparabilityView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### SeparabilityView.clear_split_selection


**`SeparabilityView.clear_split_selection(self)`**

This view has no split selection of its own.

---

#### SeparabilityView.close


**`SeparabilityView.close(self)`**

Close the view.

---

#### SeparabilityView.cluster_color_index


**`SeparabilityView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### SeparabilityView.edit_view_settings


**`SeparabilityView.edit_view_settings(self)`**

Edit the number of sampled spikes, of bins and of channels.

---

#### SeparabilityView.get_clusters_data


**`SeparabilityView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### SeparabilityView.on_amplitude_split_preview_changed


**`SeparabilityView.on_amplitude_split_preview_changed(self, sender, cluster_id=None, amplitudes_type=None, threshold=None)`**

Preview the amplitude threshold of the Amplitude View, or stop previewing it.

---

#### SeparabilityView.on_cluster


**`SeparabilityView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### SeparabilityView.on_mouse_move


**`SeparabilityView.on_mouse_move(self, e)`**

Name the histogram under the mouse cursor in the status bar, and highlight its
cluster in the cluster tables.

---

#### SeparabilityView.on_resize


**`SeparabilityView.on_resize(self, e)`**

The room for the text, whose size is fixed, depends on the size of the view.

---

#### SeparabilityView.on_select


**`SeparabilityView.on_select(self, cluster_ids=None, **kwargs)`**

Compare the selected clusters, or show the isolation of the selected cluster.

---

#### SeparabilityView.on_select_threaded


**`SeparabilityView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### SeparabilityView.plot


**`SeparabilityView.plot(self, **kwargs)`**

Update the view with the current cluster selection.

---

#### SeparabilityView.preview_clusters


**`SeparabilityView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### SeparabilityView.screenshot


**`SeparabilityView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### SeparabilityView.set_highlighted_clusters


**`SeparabilityView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### SeparabilityView.set_n_bins


**`SeparabilityView.set_n_bins(self, n_bins)`**

Set the number of bins of the histograms (bins).

---

#### SeparabilityView.set_n_channels


**`SeparabilityView.set_n_channels(self, n_channels)`**

Set the largest number of channels whose features are compared (channels).

---

#### SeparabilityView.set_n_spikes


**`SeparabilityView.set_n_spikes(self, n_spikes)`**

Set the number of spikes sampled in every cluster (spikes).

---

#### SeparabilityView.set_state


**`SeparabilityView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### SeparabilityView.show


**`SeparabilityView.show(self)`**

Show the underlying canvas.

---

#### SeparabilityView.spikes_in_lasso


**`SeparabilityView.spikes_in_lasso(self, spike_ids)`**

Return a boolean array telling which of these spikes are inside the lasso of this
view, or None if the view cannot tell.

The other views of the GUI call it on the spikes they display, to preview the lasso.
Views whose lasso selects spikes override it.

---

#### SeparabilityView.toggle_auto_update


**`SeparabilityView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### SeparabilityView.toggle_normalize


**`SeparabilityView.toggle_normalize(self, checked)`**

Give every histogram the same area, instead of the estimated number of spikes of
the cluster in every bin.

---

#### SeparabilityView.update_status


**`SeparabilityView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### SeparabilityView.hovered_cluster_ids


**`SeparabilityView.hovered_cluster_ids`**

The cluster of the histogram under the mouse cursor, in a list, if it is a
cluster.

---

#### SeparabilityView.state


**`SeparabilityView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### SeparabilityView.status


**`SeparabilityView.status`**



---

#### SeparabilityView.y_label


**`SeparabilityView.y_label`**

What the heights of the histograms are.

---

### phy.cluster.SimilarityMatrixView

A matrix of the similarities between all selected clusters, with one matrix per shank
when the selected clusters are on several shanks.

The cell of a row and a column shows the similarity of the cluster of the column to the
cluster of the row, colored from the lowest to the highest similarity. A cell is empty when
the similarity function does not give the pair a value.

Hovering a cell, or the label of a row or column, emits `highlight_clusters` with the
keyword argument `cluster_ids` to outline these clusters in the tables, then, once the mouse
rests for `preview_delay` milliseconds, `preview_clusters` for the other views to show these
clusters only. Leaving the cells emits both with no cluster.

Clicking a cell that compares two clusters emits `request_select` with these two clusters,
that of the row first, and the GUI selects them.

The rows and columns of each matrix follow the selection order, or, with
`sort_by_similarity`, an order that puts similar clusters next to each other.

The view uses the similarity function of the similarity view until
`next_similarity_metric()` or `previous_similarity_metric()` steps to another one, for this
view only. Choosing the function of the similarity view makes the view follow it again.

**Constructor**


* `similarities : function`
    Maps a list of cluster ids to a `Bunch(values, name)`, `values` being an array of shape
    `(n_clusters, n_clusters)` with NaN where there is no value, and `name` the name of the
    similarity function. The Bunch can also have `shown`, an array of the same shape with the
    numbers to write in the cells instead of the similarities, which still give the colors
    and the order. To step through the metrics, the function must also accept the name of a
    similarity function as a keyword argument `name`.

* `cluster_shank : function (optional)`
    Maps a cluster id to the sortable key of its shank, `(probe, shank)` or `(shank,)`.

* `similarity_names : function (optional)`
    Returns the names of the similarity functions to step through.

---

#### SimilarityMatrixView.attach


**`SimilarityMatrixView.attach(self, gui)`**

Attach the view to the GUI.

---

#### SimilarityMatrixView.cell_rect


**`SimilarityMatrixView.cell_rect(self, matrix_index, row, col)`**

Return the rectangle of a cell, in pixels. A row or column of -1 is its labels.

---

#### SimilarityMatrixView.clear_drawn_selection


**`SimilarityMatrixView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### SimilarityMatrixView.clear_split_selection


**`SimilarityMatrixView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### SimilarityMatrixView.close


**`SimilarityMatrixView.close(self)`**

Close the view.

---

#### SimilarityMatrixView.cluster_color_index


**`SimilarityMatrixView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### SimilarityMatrixView.get_clusters_data


**`SimilarityMatrixView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### SimilarityMatrixView.next_similarity_metric


**`SimilarityMatrixView.next_similarity_metric(self)`**

Show the next similarity metric in this view, without changing the similarity view.

---

#### SimilarityMatrixView.on_cluster


**`SimilarityMatrixView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### SimilarityMatrixView.on_select


**`SimilarityMatrixView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### SimilarityMatrixView.on_select_threaded


**`SimilarityMatrixView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### SimilarityMatrixView.plot


**`SimilarityMatrixView.plot(self, **kwargs)`**

Recompute the matrices of the selected clusters.

---

#### SimilarityMatrixView.preview_clusters


**`SimilarityMatrixView.preview_clusters(self, cluster_ids=())`**

The matrices always show the whole selection.

---

#### SimilarityMatrixView.previous_similarity_metric


**`SimilarityMatrixView.previous_similarity_metric(self)`**

Show the previous similarity metric in this view, without changing the similarity
view.

---

#### SimilarityMatrixView.screenshot


**`SimilarityMatrixView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### SimilarityMatrixView.set_highlighted_clusters


**`SimilarityMatrixView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### SimilarityMatrixView.set_state


**`SimilarityMatrixView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### SimilarityMatrixView.show


**`SimilarityMatrixView.show(self)`**

Show the underlying canvas.

---

#### SimilarityMatrixView.toggle_auto_update


**`SimilarityMatrixView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### SimilarityMatrixView.toggle_sort_by_similarity


**`SimilarityMatrixView.toggle_sort_by_similarity(self, checked)`**

Order the matrices by similarity, or else by selection order.

---

#### SimilarityMatrixView.update_status


**`SimilarityMatrixView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### SimilarityMatrixView.hovered_cluster_ids


**`SimilarityMatrixView.hovered_cluster_ids`**

The clusters of the hovered cell or label.

---

#### SimilarityMatrixView.state


**`SimilarityMatrixView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### SimilarityMatrixView.status


**`SimilarityMatrixView.status`**



---

### phy.cluster.SimilarityView

Display a table of clusters with metrics and labels as columns, and an additional
similarity column.

This view displays clusters similar to the clusters currently selected
in the cluster view. The similarity function can add columns, given after `similarity`
in `columns` (see `Supervisor.similarity_columns`).

**Events**

* request_similar_clusters(cluster_id)

---

#### SimilarityView.accepts_cluster_drop


**`SimilarityView.accepts_cluster_drop(self, source, cluster_ids)`**

Return whether a source table and payload satisfy this table's policy.

---

#### SimilarityView.add


**`SimilarityView.add(self, objects)`**



---

#### SimilarityView.add_remove


**`SimilarityView.add_remove(self, objects, ids)`**

Add and remove rows with one model reset, sort, and fit.

The other rows keep the order in which they are shown, ties included, and the sort
places the new rows among them. A new row that ties on every sort key with a removed
row takes the place of the first such row, so that a cluster made by a merge or a
split appears where its parent was. The other new rows come after the rows they tie
with.

---

#### SimilarityView.add_style


**`SimilarityView.add_style(self, style)`**

Append a stylesheet fragment.

---

#### SimilarityView.batch_update


**`SimilarityView.batch_update(self)`**

Coalesce expensive table fitting across related mutations.

---

#### SimilarityView.change


**`SimilarityView.change(self, objects)`**



---

#### SimilarityView.clear_temporary_files


**`SimilarityView.clear_temporary_files(self)`**

Compatibility no-op kept for callers from the removed WebEngine path.

---

#### SimilarityView.cluster_ids_from_mime


**`SimilarityView.cluster_ids_from_mime(mime)`**

Decode and validate a cluster-ID-only MIME payload.

---

#### SimilarityView.column_order


**`SimilarityView.column_order(self)`**

Return column names in their current visual order.

---

#### SimilarityView.configure_cluster_drag_drop


**`SimilarityView.configure_cluster_drag_drop(self, role, *, accepted_roles=(), drag_selected_rows=True)`**

Enable reusable cluster-ID drag/drop and declare accepted source roles.

---

#### SimilarityView.emit_cluster_drop


**`SimilarityView.emit_cluster_drop(self, source, cluster_ids, insertion)`**

Emit one domain-neutral transfer/reorder intent.

---

#### SimilarityView.eval_js


**`SimilarityView.eval_js(self, expr, callback=None)`**



---

#### SimilarityView.eventFilter


**`SimilarityView.eventFilter(self, obj, event)`**

eventFilter(self, a0: Optional[QObject], a1: Optional[QEvent]) -> bool

---

#### SimilarityView.filter


**`SimilarityView.filter(self, text='')`**



---

#### SimilarityView.first


**`SimilarityView.first(self, callback=None)`**



---

#### SimilarityView.get


**`SimilarityView.get(self, id, callback=None)`**



---

#### SimilarityView.get_current_sort


**`SimilarityView.get_current_sort(self, callback=None)`**



---

#### SimilarityView.get_ids


**`SimilarityView.get_ids(self, callback=None)`**



---

#### SimilarityView.get_navigable_ids


**`SimilarityView.get_navigable_ids(self, callback=None)`**



---

#### SimilarityView.get_next_id


**`SimilarityView.get_next_id(self, callback=None)`**



---

#### SimilarityView.get_previous_id


**`SimilarityView.get_previous_id(self, callback=None)`**



---

#### SimilarityView.get_selected


**`SimilarityView.get_selected(self, callback=None)`**



---

#### SimilarityView.get_selected_ids


**`SimilarityView.get_selected_ids(self)`**



---

#### SimilarityView.get_sibling_id


**`SimilarityView.get_sibling_id(self, row_id=None, direction='next')`**



---

#### SimilarityView.is_ready


**`SimilarityView.is_ready(self)`**



---

#### SimilarityView.last


**`SimilarityView.last(self, callback=None)`**



---

#### SimilarityView.minimumSizeHint


**`SimilarityView.minimumSizeHint(self)`**

minimumSizeHint(self) -> QSize

---

#### SimilarityView.next


**`SimilarityView.next(self, callback=None)`**



---

#### SimilarityView.previous


**`SimilarityView.previous(self, callback=None)`**



---

#### SimilarityView.remove


**`SimilarityView.remove(self, ids)`**



---

#### SimilarityView.remove_all


**`SimilarityView.remove_all(self)`**



---

#### SimilarityView.remove_all_and_add


**`SimilarityView.remove_all_and_add(self, objects, fit_columns=True)`**



---

#### SimilarityView.reset


**`SimilarityView.reset(self, cluster_ids, reference_id=None)`**

Recreate the view for an explicit reference and Cluster-role exclusions.

---

#### SimilarityView.scroll_to


**`SimilarityView.scroll_to(self, id, *, center=False)`**



---

#### SimilarityView.select


**`SimilarityView.select(self, ids, callback=None, **kwargs)`**



---

#### SimilarityView.select_toggle


**`SimilarityView.select_toggle(self, row_id)`**



---

#### SimilarityView.select_until


**`SimilarityView.select_until(self, row_id)`**



---

#### SimilarityView.selection_after_navigation


**`SimilarityView.selection_after_navigation(self, direction='next')`**

Return the row selection produced by navigation without mutating the table.

---

#### SimilarityView.set_busy


**`SimilarityView.set_busy(self, busy)`**



---

#### SimilarityView.set_column_order


**`SimilarityView.set_column_order(self, names)`**

Restore a visual order by name, tolerating changed plugin columns.

---

#### SimilarityView.set_column_texts


**`SimilarityView.set_column_texts(self, texts)`**

Give the longest text expected in some columns, as `{name: text}`.

The widths of the columns are fitted once, to the first rows. This leaves enough room in
a column whose values are computed later. It has an effect once per column and text, so
that a column that the user made narrower stays so.

---

#### SimilarityView.set_highlighted_ids


**`SimilarityView.set_highlighted_ids(self, ids=())`**

Outline some rows, without selecting them.

---

#### SimilarityView.set_selected_ids


**`SimilarityView.set_selected_ids(self, ids, *, _invalidate_pending=True)`**

Project selected row IDs without emitting a selection event.

---

#### SimilarityView.set_selected_index_mapping


**`SimilarityView.set_selected_index_mapping(self, color_indices)`**

Set explicit selected-row palette indices independently of role order.

---

#### SimilarityView.set_selected_index_offset


**`SimilarityView.set_selected_index_offset(self, n)`**

Set the index of the selected cluster, used for correct coloring in the similarity
view.

---

#### SimilarityView.set_sort_keys


**`SimilarityView.set_sort_keys(self, keys)`**

Replace every sort key.

**Parameters**


* `keys : list`
    Pairs `(column_name, order)`, primary key first, where order is `asc` or `desc`.
    Keys naming a column that the table does not have are ignored.

---

#### SimilarityView.set_state


**`SimilarityView.set_state(self, state)`**

Set the cluster view state, with a specified sort.

---

#### SimilarityView.sizeHint


**`SimilarityView.sizeHint(self)`**

sizeHint(self) -> QSize

---

#### SimilarityView.sort_by


**`SimilarityView.sort_by(self, name, sort_dir='asc')`**

Sort by a column, keeping the previous sort keys as tie-breakers.

Sorting by `shank` and then by `n_spikes` orders the rows by spike count, and rows
with the same spike count by shank.

---

#### SimilarityView.debouncer


**`SimilarityView.debouncer`**



---

#### SimilarityView.sort_keys


**`SimilarityView.sort_keys`**

Every sort key as a `(column_name, order)` pair, primary key first.

---

#### SimilarityView.state


**`SimilarityView.state`**

Return the cluster view state, with the current sort and selection.

`current_sort` is the primary sort key and `sort_keys` lists every key, primary
key first.

---

### phy.cluster.Supervisor

Component that brings manual clustering facilities to a GUI:

* `Clustering` instance: merge, split, undo, redo.
* `ClusterMeta` instance: change cluster metadata (e.g. group).
* Cluster selection.
* Many manual clustering-related actions, snippets, shortcuts, etc.
* Two native Qt tables: `ClusterView` and `SimilarityView`.

**Constructor**


* `spike_clusters : array-like`
    Spike-clusters assignments.

* `cluster_groups : dict`
    Maps a cluster id to a group name (noise, mea, good, None for unsorted).

* `cluster_metrics : dict`
    Maps a metric name to a function `cluster_id => value`

* `similarity : function`
    Maps a cluster id to a list of candidates `[(similar_cluster_id, similarity), ...]`.
    A candidate can also be a triple `(similar_cluster_id, similarity, info)`, where
    `info` is a dictionary `{column_name: value}` filling the `similarity_columns`.

* `new_cluster_id : function`
    Function that takes no argument and returns a brand new cluster id (smallest cluster id
    not used in the cache).

* `sort : 2-tuple or list`
    Initial sort as a pair `(column_name, order)` where `order` is either `asc` or `desc`,
    or a list of such pairs, primary key first. A sort saved in the GUI state takes
    precedence.

* `context : Context`
    Handles the cache.

* `n_similar_clusters_to_select : int`
    Number of rows selected by the select-first-similar action. The default is 15.

* `skip_masked_clusters : bool`
    Whether automatic navigation and similar-cluster selection skip noise and MUA
    clusters. The default is True.

* `similarity_columns : list`
    Names of extra similarity view columns, shown right after `similarity` and filled
    from the `info` of each candidate. A candidate without a value shows an empty cell.
    Names already used by the similarity view (`id`, `similarity`, a metric, a label,
    `group`, `is_masked`) are left out with a warning.

* `spike_waveforms : function`
    Maps `(cluster_id, spike_ids)` to the waveforms of these spikes on the channels of the
    cluster, an array `(n_spikes, n_samples, n_channels)`, or to None when they are not
    available. The trim rule and the outlier preview compare them with the mean waveform
    of the cluster.

* `spike_features : function`
    Maps `(cluster_id, spike_ids)` to the features of these spikes on the channels of the
    cluster, an array `(n_spikes, n_channels, n_pcs)` with NaN where a spike has no
    features, or to None. The trim rule and the outlier preview use them when the distance
    of a spike to its cluster is measured with the PCA.

* `label_suggestions : function`
    Maps a cluster id to the `(group, confidence)` that the unit classifier suggests, or to
    None when it has no suggestion, or none yet.

* `has_label_suggestion_result : function`
    Maps a cluster id to whether the unit classifier is done with it, with or without a
    suggestion. By default, it is done with every cluster.

**Events**

When this component is attached to a GUI, the following events are emitted:

* `select(cluster_ids)`
    When clusters are selected in the cluster view or similarity view.
* `cluster(up)`
    When a clustering action occurs, changing the spike clusters assignment of the cluster
    metadata.
* `attach_gui(gui)`
    When the Supervisor instance is attached to the GUI.
* `request_split()`
    When the user requests to split (typically, a lasso has been drawn before).
* `save_clustering(spike_clusters, cluster_groups, *cluster_labels)`
    When the user wants to save the spike cluster assignments and the cluster metadata.

---

#### Supervisor.accept_suggestion


**`Supervisor.accept_suggestion(self, cluster_ids=None, callback=None)`**

Give the selected clusters the group that the unit classifier suggests.

Clusters without a suggestion are left as they are. The change is one undo step.

---

#### Supervisor.accept_suggestions_above


**`Supervisor.accept_suggestions_above(self, threshold, callback=None)`**

Give every unsorted cluster shown in the cluster view the group that the unit
classifier suggests, if the confidence of the suggestion is at least `threshold`
(between 0 and 1).

Clusters that already have a group are never changed. The accepted group is also
recorded in the `bulk_accepted` label: a cluster whose `bulk_accepted` equals its
`group` has not been verified by a person, and is not used to train the classifier.
The change is one undo step.

---

#### Supervisor.add_to_merge


**`Supervisor.add_to_merge(self, cluster_ids, insertion=None, callback=None)`**

Transfer candidate IDs into the Merge workspace.

---

#### Supervisor.apply_noise_rules


**`Supervisor.apply_noise_rules(self, rules=None, callback=None, skip_predicted_good=None)`**

Move every cluster that matches at least one rule to the noise group.

The rules are those checked in the noise rules dialog by default. All clusters are
considered, including those that are hidden by the Cluster View filter or already good
or mua. A rule on a column that the dataset does not have is skipped, and a cluster
without a value does not match. The change is one undo step.

With `skip_predicted_good`, the clusters that the unit classifier predicts to be good
are left out, and nothing changes while a cluster that matches still waits for its
prediction. By default, this is the choice made in the dialog, which has no effect on a
dataset without predictions.

---

#### Supervisor.attach


**`Supervisor.attach(self, gui)`**

Attach to the GUI.

---

#### Supervisor.block


**`Supervisor.block(self)`**

Block until there are no pending actions.

Only used in the automated testing suite.

---

#### Supervisor.clear_filter


**`Supervisor.clear_filter(self)`**



---

#### Supervisor.clear_split_or_filter


**`Supervisor.clear_split_or_filter(self)`**

Clear everything drawn in the views to split clusters: the k-means seeds, lassos,
waveform boxes and amplitude threshold, and leave the outlier preview and the spike cleanup.
If there is nothing to clear, clear the filter of the cluster view instead.

---

#### Supervisor.clear_split_selections


**`Supervisor.clear_split_selections(self)`**

Clear everything drawn in the views to split clusters or select them: the k-means seeds,
lassos, waveform boxes and amplitude threshold. This also leaves the outlier preview and the
spike cleanup. Return whether there was something to clear.

---

#### Supervisor.cycle_group_filter


**`Supervisor.cycle_group_filter(self)`**

Show all units in the cluster view, then good units only, then unclassified units
only (no group, or unsorted), and all units again. This replaces any other filter.

---

#### Supervisor.deselect_from_merge


**`Supervisor.deselect_from_merge(self, cluster_ids, callback=None)`**

Remove staged clusters entirely from the active Merge selection.

---

#### Supervisor.filter


**`Supervisor.filter(self, text)`**

Filter the clusters using a boolean expression on the column names.

---

#### Supervisor.first


**`Supervisor.first(self, callback=None)`**

Select the first cluster in the cluster view.

---

#### Supervisor.get_cluster_info


**`Supervisor.get_cluster_info(self, cluster_id, exclude=())`**

Return the data associated to a given cluster.

---

#### Supervisor.get_label_suggestion


**`Supervisor.get_label_suggestion(self, cluster_id)`**

Return the `(group, confidence)` that the unit classifier suggests for a cluster,
or None.

---

#### Supervisor.get_labels


**`Supervisor.get_labels(self, field)`**

Return the labels of all clusters, for a given label name.

---

#### Supervisor.is_dirty


**`Supervisor.is_dirty(self)`**

Return whether there are any pending changes.

---

#### Supervisor.label


**`Supervisor.label(self, name, value, cluster_ids=None)`**

Assign a label to some clusters.

The name of a cluster metric, such as `n_spikes`, is rejected: metrics are computed. So are
the names `id`, `similarity` and `is_masked`, which the cluster tables use.

---

#### Supervisor.last


**`Supervisor.last(self, callback=None)`**

Select the last cluster in the cluster view.

---

#### Supervisor.merge


**`Supervisor.merge(self, cluster_ids=None, to=None)`**

Merge the selected clusters.

---

#### Supervisor.move


**`Supervisor.move(self, group, which)`**

Assign a cluster group to some clusters.

---

#### Supervisor.move_outliers_to_noise


**`Supervisor.move_outliers_to_noise(self, callback=None)`**

Move the outlier spikes of the selected clusters, those that the trim rule takes, to
one new noise cluster.

The outlier preview shows these spikes while it is on. Without it, they are found and
moved at once, with the thresholds last set in the preview or in the Noise rules
dialog. As nobody looks at the spikes then, the noise clusters are left alone, and so
are those that would lose more than half of their spikes.

When the preview repeats the rule until no outlier is left, or did so when it was last
on, the spikes of all the passes move together. The clusters get a new id, as with a
split, keep their group and labels, and stay selected. The change is one undo step.

---

#### Supervisor.move_spikes_to_noise


**`Supervisor.move_spikes_to_noise(self, spike_ids, callback=None)`**

Move the given spikes, of any clusters, to one new noise cluster.

The clusters that lose spikes get a new id, as with a split, keep their group and
labels, and stay selected. The change is one undo step.

---

#### Supervisor.n_spikes


**`Supervisor.n_spikes(self, cluster_id)`**

Number of spikes in a given cluster.

---

#### Supervisor.next


**`Supervisor.next(self, callback=None)`**

Select the next cluster in the similarity view.

---

#### Supervisor.next_best


**`Supervisor.next_best(self, callback=None)`**

Select the next best cluster in the cluster view.

---

#### Supervisor.next_merge_proposition


**`Supervisor.next_merge_proposition(self, callback=None)`**

Cancel the current workspace and review the next pending proposition.

---

#### Supervisor.previous


**`Supervisor.previous(self, callback=None)`**

Select the previous cluster in the similarity view.

---

#### Supervisor.previous_best


**`Supervisor.previous_best(self, callback=None)`**

Select the previous best cluster in the cluster view.

---

#### Supervisor.previous_merge_proposition


**`Supervisor.previous_merge_proposition(self, callback=None)`**

Cancel the current workspace and review the previous pending proposition.

---

#### Supervisor.redo


**`Supervisor.redo(self)`**

Undo the last undone action.

---

#### Supervisor.refresh_cluster_metrics


**`Supervisor.refresh_cluster_metrics(self, cluster_ids, names)`**

Show the current value of some computed columns for some clusters, after these
values changed. Other columns and clusters are left as they are.

---

#### Supervisor.reject_few_spikes


**`Supervisor.reject_few_spikes(self, threshold=60, callback=None)`**

Move every cluster with fewer than `threshold` spikes to the noise group.

---

#### Supervisor.reject_high_amplitude


**`Supervisor.reject_high_amplitude(self, threshold=50, callback=None)`**

Move every cluster with an `Amplitude` above `threshold` to the noise group.

---

#### Supervisor.reject_low_amplitude


**`Supervisor.reject_low_amplitude(self, threshold=10, callback=None)`**

Move every cluster with an `Amplitude` below `threshold` to the noise group.

---

#### Supervisor.reject_merge_proposition


**`Supervisor.reject_merge_proposition(self, callback=None)`**

Reject the active proposition and review the next pending one.

---

#### Supervisor.remove_from_merge


**`Supervisor.remove_from_merge(self, cluster_ids, callback=None)`**

Transfer staged candidates back to Similarity View.

---

#### Supervisor.reorder_merge


**`Supervisor.reorder_merge(self, cluster_ids, insertion, callback=None)`**

Reorder staged candidates and their scientific presentation order.

---

#### Supervisor.reset_merge_proposition


**`Supervisor.reset_merge_proposition(self, callback=None)`**

Reset the highlighted review and reopen it when actionable.

---

#### Supervisor.reset_wizard


**`Supervisor.reset_wizard(self, callback=None)`**

Reset the wizard.

---

#### Supervisor.save


**`Supervisor.save(self)`**

Save the manual clustering back to disk.

This method emits the `save_clustering(spike_clusters, groups, *labels)` event.
After every save step succeeds, it emits `curation_saved`. It also does so when the clusters
are saved but the merge proposition reviews cannot be, because their `curation.json` has
changed: a handler of `save_proposition_reviews` returns False to tell it. The reviews then
stay unsaved.
It is up to the caller to react to this event and save the data to disk.

---

#### Supervisor.select


**`Supervisor.select(self, *cluster_ids, callback=None)`**

Select a list of clusters.

---

#### Supervisor.select_all


**`Supervisor.select_all(self, callback=None)`**

Select every cluster that the cluster view shows, in table order.

Clusters hidden by the cluster view filter are left out. When the cluster view shows
no cluster, the selection is left unchanged.

---

#### Supervisor.select_all_good


**`Supervisor.select_all_good(self, callback=None)`**

Select every cluster labeled good that the cluster view shows, in table order.

Good clusters hidden by the cluster view filter are left out. When the cluster view
shows no good cluster, the selection is left unchanged.

---

#### Supervisor.select_first_similar


**`Supervisor.select_first_similar(self, n=None, callback=None)`**

Select N eligible similar clusters, advancing after the current selection.

---

#### Supervisor.select_next_clusters


**`Supervisor.select_next_clusters(self, n, callback=None)`**

Add the next `n` clusters of the cluster view, in table order, to its selection.

They are the ones below the lowest selected row, and the selected clusters stay
selected. When the cluster view shows no selected cluster, select its first `n`
clusters. Noise and MUA clusters are passed over when `skip_masked_clusters` is on, as
in the wizard. When there is no cluster to add, the selection is left unchanged.

Moving the selected clusters to a group then selects as many clusters below them, and
so on until clusters are selected in another way.

---

#### Supervisor.select_previous_similar


**`Supervisor.select_previous_similar(self, callback=None)`**

Select the preceding batch of eligible similar clusters in visible order.

---

#### Supervisor.select_shank


**`Supervisor.select_shank(self, shank, callback=None)`**

Select every cluster on a shank that the cluster view shows, in table order.

The shank is the number in the `sh` column: the shank of the best channel of the
cluster. With several probes, clusters on that shank of any probe are selected.
Clusters hidden by the cluster view filter are left out. When the cluster view shows
no cluster on the shank, the selection is left unchanged.

---

#### Supervisor.set_similarity


**`Supervisor.set_similarity(self, similarity, columns=None, callback=None)`**

Rank the clusters in the similarity view with another similarity function.

`similarity` maps a cluster id to a list of candidates `(cluster_id, similarity)` or
`(cluster_id, similarity, info)`, where `info` is a dictionary `{column_name: value}`.
`columns` replaces the extra columns shown right after `similarity` and filled from
`info` (see `similarity_columns`); `None` means no extra column. The similarity view
is recomputed for the current reference cluster, and its selection, which belonged to
the previous ranking, is cleared.

---

#### Supervisor.set_skip_masked_clusters


**`Supervisor.set_skip_masked_clusters(self, skip_masked, callback=None)`**

Set whether automatic navigation and selection skip noise and MUA clusters.

---

#### Supervisor.show_accept_predictions


**`Supervisor.show_accept_predictions(self)`**

Open the dialog that gives the unclassified units the group that the unit classifier
predicts, above a confidence chosen while seeing how many units get each group.

---

#### Supervisor.show_noise_rules


**`Supervisor.show_noise_rules(self)`**

Open the dialog that marks clusters as noise by amplitude or spike count, and takes
artifact spikes out of clusters.

---

#### Supervisor.sort


**`Supervisor.sort(self, column, sort_dir='desc')`**

Sort the cluster view by a given column, in a given order (asc or desc).

---

#### Supervisor.split


**`Supervisor.split(self, spike_ids=None, spike_clusters_rel=0)`**

Make a new cluster out of the specified spikes.

---

#### Supervisor.split_good


**`Supervisor.split_good(self, spike_ids=None)`**

Split the selected spikes into a new cluster labeled good (single unit).

---

#### Supervisor.split_noise


**`Supervisor.split_noise(self, spike_ids=None)`**

Split the selected spikes into a new cluster labeled noise.

---

#### Supervisor.toggle_merge_mode


**`Supervisor.toggle_merge_mode(self, callback=None)`**

Enter Merge mode, or cancel the active Merge workspace.

---

#### Supervisor.transfer_cluster


**`Supervisor.transfer_cluster(self, cluster_id, callback=None)`**

Transfer one effective cluster according to its current role.

---

#### Supervisor.transfer_to_primary


**`Supervisor.transfer_to_primary(self, cluster_ids, callback=None)`**

Transfer visible IDs into Cluster selection or the active Merge workspace.

---

#### Supervisor.transfer_to_similarity


**`Supervisor.transfer_to_similarity(self, cluster_ids, callback=None)`**

Transfer IDs from the current primary role into Similarity.

---

#### Supervisor.trim_artifact_spikes


**`Supervisor.trim_artifact_spikes(self, n_sds=20, selected_only=False, callback=None)`**

Move the spikes that are more than `n_sds` standard deviations away from the mean
waveform of their cluster to one new noise cluster.

The distance is the largest one over the samples and channels of the cluster, and the
mean and SD do not include the artifacts. The trimmed clusters get a new id, as with a
split, and keep their group and labels. By default all clusters are trimmed, including
those that are hidden by the Cluster View filter, but never the noise clusters, those
with too few spikes for a reliable SD, or those that would lose more than half of their
spikes. The change is one undo step.

`n_sds` can also be a `TrimRule`, as the Noise rules dialog gives: the spikes that
meet one of its criteria are moved, in the clusters that it tells.

---

#### Supervisor.unclassify_all


**`Supervisor.unclassify_all(self, callback=None)`**

Move every cluster that has a group to the `unsorted` group.

All clusters are considered, including those that are hidden by the Cluster View filter.
The marks of the groups accepted in bulk are removed too. The change is one undo step.

---

#### Supervisor.undo


**`Supervisor.undo(self)`**

Undo the last action.

---

#### Supervisor.unselect_similar


**`Supervisor.unselect_similar(self, callback=None)`**

Select only the clusters in the cluster view.

---

#### Supervisor.cluster_info


**`Supervisor.cluster_info`**

The cluster view table as a list of per-cluster dictionaries.

---

#### Supervisor.fields


**`Supervisor.fields`**

List of all cluster label names.

---

#### Supervisor.selected


**`Supervisor.selected`**

Selected clusters in the cluster and similarity views.

---

#### Supervisor.selected_clusters


**`Supervisor.selected_clusters`**

Selected clusters in the cluster view only.

---

#### Supervisor.selected_merge


**`Supervisor.selected_merge`**

Clusters staged in Merge View, or an empty list in Normal mode.

---

#### Supervisor.selected_similar


**`Supervisor.selected_similar`**

Selected clusters in the similarity view only.

---

#### Supervisor.selection_color_indices


**`Supervisor.selection_color_indices`**

Immutable mapping from cluster IDs to stable selected-color slots.

---

#### Supervisor.shown_cluster_ids


**`Supervisor.shown_cluster_ids`**

The sorted list of cluster ids as they are currently shown in the cluster view.

---

#### Supervisor.similarity_columns


**`Supervisor.similarity_columns`**

Names of the extra similarity view columns, shown right after `similarity`.

They are filled from the `info` dictionary of the candidates returned by the
similarity function. Assign them before `attach()`, like `similarity`; afterwards,
change them with `set_similarity()`.

---

#### Supervisor.state


**`Supervisor.state`**

GUI state, with the cluster view and similarity view states.

---

### phy.cluster.TemplateView

This view shows all template waveforms of all clusters in a large grid of shape
`(n_channels, n_clusters)`.

**Constructor**


* `templates : function`
    Maps `cluster_ids` to a list of `[Bunch(template, channel_ids)]` where `template` is
    an `(n_samples, n_channels)` array, and `channel_ids` specifies the channels of the
    `template` array (sparse format).

* `channel_ids : array-like`
    The list of all channel ids.

* `channel_labels : list`
    Labels of all shown channels. By default, this is just the channel ids.

* `cluster_ids : array-like`
    The list of all clusters to show initially.

---

#### TemplateView.add_color_scheme


**`TemplateView.add_color_scheme(self, fun=None, name=None, cluster_ids=None, colormap=None, categorical=None, logarithmic=None, cluster_filter=None)`**

Add a color scheme to the view. Can be used as follows:

```python
@connect
def on_view_attached(gui, view):
    view.add_color_scheme(c.get_depth, name='depth', colormap='linear')
```

A scheme that highlights some of the clusters only has a `cluster_filter`, a function
`cluster_id => bool`. While it is the current scheme, `Ctrl+click` and `Ctrl+drag` in the
view select these clusters only.

---

#### TemplateView.attach


**`TemplateView.attach(self, gui)`**



---

#### TemplateView.clear_drawn_selection


**`TemplateView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### TemplateView.clear_split_selection


**`TemplateView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### TemplateView.close


**`TemplateView.close(self)`**

Close the view.

---

#### TemplateView.cluster_color_index


**`TemplateView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### TemplateView.decrease


**`TemplateView.decrease(self)`**

Decrease the scaling parameter.

---

#### TemplateView.get_cluster_colors


**`TemplateView.get_cluster_colors(self, cluster_ids, alpha=1.0)`**

Return the cluster colors depending on the currently-selected color scheme.

---

#### TemplateView.get_clusters_data


**`TemplateView.get_clusters_data(self, load_all=None)`**

Return all templates data.

---

#### TemplateView.increase


**`TemplateView.increase(self)`**

Increase the scaling parameter.

---

#### TemplateView.is_cluster_highlighted


**`TemplateView.is_cluster_highlighted(self, cluster_id)`**

Whether the current color scheme highlights a cluster: every cluster, unless the
scheme has a `cluster_filter`.

---

#### TemplateView.next_color_scheme


**`TemplateView.next_color_scheme(self)`**

Switch to the next color scheme.

---

#### TemplateView.on_cluster


**`TemplateView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### TemplateView.on_cluster_filter_changed


**`TemplateView.on_cluster_filter_changed(self)`**

Update the colors after the clusters that the color scheme highlights changed.

---

#### TemplateView.on_mouse_click


**`TemplateView.on_mouse_click(self, e)`**

Select a cluster by clicking on its template waveform.

---

#### TemplateView.on_mouse_wheel


**`TemplateView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### TemplateView.on_select


**`TemplateView.on_select(self, *args, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### TemplateView.on_select_threaded


**`TemplateView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### TemplateView.plot


**`TemplateView.plot(self, **kwargs)`**

Make the template plot.

---

#### TemplateView.preview_clusters


**`TemplateView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### TemplateView.previous_color_scheme


**`TemplateView.previous_color_scheme(self)`**

Switch to the previous color scheme.

---

#### TemplateView.reset_scaling


**`TemplateView.reset_scaling(self)`**

Reset the scaling to the default value.

---

#### TemplateView.screenshot


**`TemplateView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### TemplateView.set_cluster_ids


**`TemplateView.set_cluster_ids(self, cluster_ids)`**

Update the cluster ids when their identity or order has changed.

---

#### TemplateView.set_highlighted_clusters


**`TemplateView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### TemplateView.set_spike_clusters


**`TemplateView.set_spike_clusters(self, spike_clusters)`**



---

#### TemplateView.set_state


**`TemplateView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### TemplateView.show


**`TemplateView.show(self)`**

Show the underlying canvas.

---

#### TemplateView.toggle_auto_update


**`TemplateView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### TemplateView.update_cluster_sort


**`TemplateView.update_cluster_sort(self, cluster_ids)`**

Update the order of the clusters.

---

#### TemplateView.update_color


**`TemplateView.update_color(self)`**

Update the color of the clusters, taking the selected clusters into account.

---

#### TemplateView.update_select_color


**`TemplateView.update_select_color(self)`**

Update the cluster colors after the cluster selection changes.

---

#### TemplateView.update_status


**`TemplateView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### TemplateView.color_scheme


**`TemplateView.color_scheme`**

Current color scheme.

---

#### TemplateView.scaling


**`TemplateView.scaling`**

Return the grid scaling.

---

#### TemplateView.state


**`TemplateView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### TemplateView.status


**`TemplateView.status`**



---

### phy.cluster.TraceImageView

This view shows the raw traces as an image

**Constructor**


* `traces : function`
    Maps a time interval `(t0, t1)` to a `Bunch(data, color, waveforms)` where
    * `data` is an `(n_samples, n_channels)` array
    * `waveforms` is a list of bunchs with the following attributes:
        * `data`
        * `color`
        * `channel_ids`
        * `start_time`


* `sample_rate : float`

* `duration : float`

* `n_channels : int`

* `channel_positions : array-like`
    Positions of the channels, used for displaying the channels in the right y order

* `channel_labels : list`
    Labels of all shown channels. By default, this is just the channel ids.

---

#### TraceImageView.activate_split_selection


**`TraceImageView.activate_split_selection(self)`**

Make this view's transient split selection the active built-in one.

---

#### TraceImageView.add_color_scheme


**`TraceImageView.add_color_scheme(self, fun=None, name=None, cluster_ids=None, colormap=None, categorical=None, logarithmic=None, cluster_filter=None)`**

Add a color scheme to the view. Can be used as follows:

```python
@connect
def on_view_attached(gui, view):
    view.add_color_scheme(c.get_depth, name='depth', colormap='linear')
```

A scheme that highlights some of the clusters only has a `cluster_filter`, a function
`cluster_id => bool`. While it is the current scheme, `Ctrl+click` and `Ctrl+drag` in the
view select these clusters only.

---

#### TraceImageView.attach


**`TraceImageView.attach(self, gui)`**

Attach the view to the GUI.

---

#### TraceImageView.clear_clicked_spike


**`TraceImageView.clear_clicked_spike(self)`**

Stop highlighting the clicked spike in every view.

---

#### TraceImageView.clear_drawn_selection


**`TraceImageView.clear_drawn_selection(self)`**

Cancel the selection box being drawn. Return whether there was one.

---

#### TraceImageView.clear_split_selection


**`TraceImageView.clear_split_selection(self)`**

This view has no split selection of its own to clear.

---

#### TraceImageView.close


**`TraceImageView.close(self)`**

Close the view.

---

#### TraceImageView.cluster_color_index


**`TraceImageView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### TraceImageView.decrease


**`TraceImageView.decrease(self)`**

Decrease the scaling parameter.

---

#### TraceImageView.get_cluster_colors


**`TraceImageView.get_cluster_colors(self, cluster_ids, alpha=1.0)`**

Return the cluster colors depending on the currently-selected color scheme.

---

#### TraceImageView.get_clusters_data


**`TraceImageView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### TraceImageView.go_left


**`TraceImageView.go_left(self)`**

Go to left.

---

#### TraceImageView.go_right


**`TraceImageView.go_right(self)`**

Go to right.

---

#### TraceImageView.go_to


**`TraceImageView.go_to(self, time)`**

Go to a specific time (in seconds).

---

#### TraceImageView.go_to_end


**`TraceImageView.go_to_end(self)`**

Go to end of the recording.

---

#### TraceImageView.go_to_next_short_isi


**`TraceImageView.go_to_next_short_isi(self)`**

Jump to the next short-ISI pair in the first selected cluster.

Use the first open CorrelogramView's refractory period. Jump to the first
spike of a pair with a strictly shorter interval, wrapping at the end.

---

#### TraceImageView.go_to_next_spike


**`TraceImageView.go_to_next_spike(self)`**

Jump to the next spike from the first selected cluster.

---

#### TraceImageView.go_to_previous_spike


**`TraceImageView.go_to_previous_spike(self)`**

Jump to the previous spike from the first selected cluster.

---

#### TraceImageView.go_to_start


**`TraceImageView.go_to_start(self)`**

Go to the start of the recording.

---

#### TraceImageView.increase


**`TraceImageView.increase(self)`**

Increase the scaling parameter.

---

#### TraceImageView.is_cluster_highlighted


**`TraceImageView.is_cluster_highlighted(self, cluster_id)`**

Whether the current color scheme highlights a cluster: every cluster, unless the
scheme has a `cluster_filter`.

---

#### TraceImageView.jump_left


**`TraceImageView.jump_left(self)`**

Jump to left.

---

#### TraceImageView.jump_right


**`TraceImageView.jump_right(self)`**

Jump to right.

---

#### TraceImageView.narrow


**`TraceImageView.narrow(self)`**

Decrease the interval size.

---

#### TraceImageView.next_color_scheme


**`TraceImageView.next_color_scheme(self)`**

Switch to the next color scheme.

---

#### TraceImageView.on_cluster


**`TraceImageView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### TraceImageView.on_cluster_filter_changed


**`TraceImageView.on_cluster_filter_changed(self)`**

Update the colors after the clusters that the color scheme highlights changed.

---

#### TraceImageView.on_key_press


**`TraceImageView.on_key_press(self, e)`**

Cancel the selection box with Escape.

---

#### TraceImageView.on_mouse_click


**`TraceImageView.on_mouse_click(self, e)`**

Select the cluster of a spike by clicking on it, or a channel with `Shift+click`.

---

#### TraceImageView.on_mouse_move


**`TraceImageView.on_mouse_move(self, e)`**

Draw the selection box, or highlight the spike under the mouse cursor.

---

#### TraceImageView.on_mouse_press


**`TraceImageView.on_mouse_press(self, e)`**

Start drawing a selection box with `Ctrl+left drag`. Any other button cancels it.

---

#### TraceImageView.on_mouse_release


**`TraceImageView.on_mouse_release(self, e)`**

Select the clusters with spikes in the selection box.

---

#### TraceImageView.on_mouse_wheel


**`TraceImageView.on_mouse_wheel(self, e)`**

Scroll through the data with alt+wheel.

---

#### TraceImageView.on_select


**`TraceImageView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### TraceImageView.on_select_threaded


**`TraceImageView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### TraceImageView.plot


**`TraceImageView.plot(self, update_traces=True, **kwargs)`**

Update the view with the current cluster selection.

---

#### TraceImageView.preview_clusters


**`TraceImageView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### TraceImageView.previous_color_scheme


**`TraceImageView.previous_color_scheme(self)`**

Switch to the previous color scheme.

---

#### TraceImageView.reset_scaling


**`TraceImageView.reset_scaling(self)`**

Reset the scaling to the default value.

---

#### TraceImageView.screenshot


**`TraceImageView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### TraceImageView.send_clicked_spike


**`TraceImageView.send_clicked_spike(self)`**

Highlight the clicked spike, if any, in the other views, once they have handled the
current event: they stop highlighting spikes when they plot a new selection, or when a
spike is no longer hovered.

---

#### TraceImageView.set_highlighted_clusters


**`TraceImageView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### TraceImageView.set_hovered_channels


**`TraceImageView.set_hovered_channels(self, channel_ids=None)`**

Center vertically the channels of the clusters hovered in another view, such as
their best channels, or go back with `channel_ids=None`.

The zoom does not change. With several channels, the middle of them is centered, or the
first one when they do not all fit in the view. The view pans after
`zoom_to_hovered_channels_delay` seconds, and `zoom_back_delay` seconds after the
channels are no longer hovered it goes back to the previous vertical position, unless
the user has panned or zoomed vertically meanwhile. The time axis does not change.
Nothing happens while `zoom_to_hovered_channels` is off or the view is hidden.

---

#### TraceImageView.set_hovered_spike


**`TraceImageView.set_hovered_spike(self, spike_id=None, spike_time=None, channel_ids=None, cluster_id=None)`**

Emphasize a spike hovered in another view, such as a point of the Feature View or a
waveform of the Waveform View, or stop with `spike_id=None`.

The spike occurs at `spike_time`, in seconds. Its waveform on the channels
`channel_ids`, taken from the displayed traces, is drawn over them in
`hovered_spike_color`, in front of a band of `hovered_spike_band_color` across every
channel, and the status bar names the spike and its cluster `cluster_id`. When its
waveform is not entirely on screen along the time axis, because the spike is outside
the loaded interval or because of the pan and zoom, and `go_to_hovered_spike` is on,
the view centers on it, at the same zoom, once it has stayed hovered for
`go_to_hovered_spike_delay` seconds. Nothing happens while the view is hidden.

---

#### TraceImageView.set_interval


**`TraceImageView.set_interval(self, interval=None, *, navigation=None)`**

Display the traces and spikes in a given interval.

---

#### TraceImageView.set_state


**`TraceImageView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### TraceImageView.shift


**`TraceImageView.shift(self, delay)`**

Shift the interval by a given delay (in seconds).

---

#### TraceImageView.show


**`TraceImageView.show(self)`**

Show the underlying canvas.

---

#### TraceImageView.spikes_in_lasso


**`TraceImageView.spikes_in_lasso(self, spike_ids)`**

Return a boolean array telling which of these spikes are inside the lasso of this
view, or None if the view cannot tell.

The other views of the GUI call it on the spikes they display, to preview the lasso.
Views whose lasso selects spikes override it.

---

#### TraceImageView.switch_origin


**`TraceImageView.switch_origin(self)`**

Switch between top and bottom origin for the channels.

---

#### TraceImageView.toggle_auto_scale


**`TraceImageView.toggle_auto_scale(self, checked)`**

Toggle automatic scaling of the traces.

---

#### TraceImageView.toggle_auto_update


**`TraceImageView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### TraceImageView.toggle_background_prefetch


**`TraceImageView.toggle_background_prefetch(self, checked)`**

Allow background lookahead for this view until the GUI is closed.

---

#### TraceImageView.toggle_go_to_hovered_spike


**`TraceImageView.toggle_go_to_hovered_spike(self, checked)`**

Go to the spike hovered in another view when it is off screen.

---

#### TraceImageView.toggle_highlight_waveform_on_hover


**`TraceImageView.toggle_highlight_waveform_on_hover(self, checked)`**

Highlight the spike under the mouse cursor, and its waveform in the Waveform View.

---

#### TraceImageView.toggle_highlighted_spikes


**`TraceImageView.toggle_highlighted_spikes(self, checked)`**

Toggle between showing all spikes or selected spikes.

---

#### TraceImageView.toggle_show_groups


**`TraceImageView.toggle_show_groups(self, checked)`**

Toggle the grouping of the channels by shank and probe.

---

#### TraceImageView.toggle_show_labels


**`TraceImageView.toggle_show_labels(self, checked)`**

Toggle the display of the channel ids.

---

#### TraceImageView.toggle_spike_blocks


**`TraceImageView.toggle_spike_blocks(self, checked)`**

Show the spikes as colored blocks behind the traces instead of coloring their
waveforms.

---

#### TraceImageView.toggle_zoom_to_hovered_channels


**`TraceImageView.toggle_zoom_to_hovered_channels(self, checked)`**

Center, at the current zoom, the channels of the clusters hovered in the Waveform,
Feature or Cluster Scatter View.

---

#### TraceImageView.update_color


**`TraceImageView.update_color(self)`**

Update the view when the color scheme changes.

---

#### TraceImageView.update_select_color


**`TraceImageView.update_select_color(self)`**

Update the cluster colors after the cluster selection changes.

---

#### TraceImageView.update_status


**`TraceImageView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### TraceImageView.widen


**`TraceImageView.widen(self)`**

Increase the interval size.

---

#### TraceImageView.channel_sort


**`TraceImageView.channel_sort`**

Order of the channels: `shank_depth` (by probe and shank, then by depth, the default),
`depth`, or `original` (by channel index).

---

#### TraceImageView.clicked_spike_id


**`TraceImageView.clicked_spike_id`**

The clicked spike, which stays highlighted in every view, or None.

---

#### TraceImageView.color_scheme


**`TraceImageView.color_scheme`**

Current color scheme.

---

#### TraceImageView.do_show_groups


**`TraceImageView.do_show_groups`**

Whether to show the groups of channels, one per shank or probe.

---

#### TraceImageView.do_show_spike_blocks


**`TraceImageView.do_show_spike_blocks`**

Whether to show the spikes as colored blocks behind the traces rather than as
colored waveforms over them.

---

#### TraceImageView.half_duration


**`TraceImageView.half_duration`**

Half of the duration of the current interval.

---

#### TraceImageView.interval


**`TraceImageView.interval`**

Interval as `(tmin, tmax)`.

---

#### TraceImageView.origin


**`TraceImageView.origin`**

Whether to show the channels from top to bottom (`top` option, the default), or from
bottom to top (`bottom`).

---

#### TraceImageView.scaling


**`TraceImageView.scaling`**

Scaling of the colormap vrange.

---

#### TraceImageView.stacked


**`TraceImageView.stacked`**



---

#### TraceImageView.state


**`TraceImageView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### TraceImageView.status


**`TraceImageView.status`**



---

#### TraceImageView.time


**`TraceImageView.time`**

Time at the center of the window.

---

#### TraceImageView.trace_color_scheme


**`TraceImageView.trace_color_scheme`**

Colors of the traces: `depth` (a gradient along the depth of the channels, the
default), `shank`, `probe`, `alternating`, `grey` or `white`.

---

### phy.cluster.TraceView

This view shows the raw traces along with spike waveforms.

With several shanks or probes, the channels of each are grouped: a label and a colored bar
in the left margin mark every group, and the background of every other group is lighter.
The groups show when the channel order keeps the channels of each together, and
`toggle_show_groups` in the view menu hides them.

With `toggle_spike_blocks` checked in the view menu, a block in a dimmed version of the
color of its cluster is drawn behind the traces at every spike, on the channels of its
waveform, instead of drawing the waveform in color over the traces. It is off by default,
and the choice is remembered across sessions.

The split selection of another view, such as the split boxes of the Waveform View or the
lasso of the Feature View, is previewed here: the waveforms of the displayed spikes that the
split action (`K`) would split off are drawn in `split_preview_color`, over the others (see
`SplitSelectionMixin`). A faint band of the same color across every channel marks the time
of each of these spikes.

`set_hovered_spike()` emphasizes a spike hovered in another view, such as a point of the
Feature View or a waveform of the Waveform View: its waveform is drawn over the traces in
`hovered_spike_color`, in front of a band of `hovered_spike_band_color` across every
channel at its time, and the status bar names the spike. When its waveform is not entirely
on screen along the time axis, at the current pan and zoom, the view centers on it once it
has stayed hovered for `go_to_hovered_spike_delay` seconds; `toggle_go_to_hovered_spike` in
the view menu, shown when the GUI sets `hover_linked`, switches this off.

With `toggle_zoom_to_hovered_channels` checked in the view menu, the view pans vertically,
at the current zoom, to center the channels of the clusters hovered in another view, the
Waveform, Feature or Cluster Scatter View, while the mouse is over that view (see
`set_hovered_channels()`). It is off by default.

The spike under the mouse cursor in this view is highlighted, and the other views highlight
it too (see `HoverSpikeMixin`). Clicking a spike emits `select_spike`: the GUI selects its
cluster, and the spike stays highlighted in every view until another selection or a click
beside the spikes. `Ctrl+Shift+click` emits `select_more` instead, to add the cluster to the
selection. `Ctrl+drag` draws a temporary box and emits `request_select` with the clusters
that have a spike in it, or `select_more` with `Ctrl+Shift+drag`. A spike is in the box when
its time is, and its waveform on the best channel of its cluster passes through the box.
With `all_spikes`, this works for every spike of the interval, including those that the view
does not color. While the view shows all spikes with a color scheme that highlights some of
the clusters only, the other spikes are not colored, and `Ctrl` selects these clusters only.

**Constructor**


* `traces : function`
    Maps a time interval `(t0, t1)` to a `Bunch(data, color, waveforms)` where
    * `data` is an `(n_samples, n_channels)` array
    * `waveforms` is a list of bunchs with the following attributes:
        * `data`
        * `color`
        * `channel_ids`
        * `start_time`
        * `spike_id`
        * `spike_cluster`


* `spike_times : function`
    Teturns the list of relevant spike times.

* `sample_rate : float`

* `duration : float`

* `n_channels : int`

* `channel_positions : array-like`
    Positions of the channels, used for displaying the channels in the right y order

* `channel_labels : list`
    Labels of all shown channels. By default, this is just the channel ids.

* `channel_shanks : array-like (optional)`
    The shank index of every channel, relative to its probe.

* `channel_probes : array-like (optional)`
    The probe index of every channel.

* `all_spikes : function (optional)`
    Maps two times `t0, t1` to a `Bunch(spike_ids, spike_times, spike_clusters)` with the
    spikes of every cluster between them, which can be hovered and selected. By default,
    only the displayed spikes can.

* `cluster_channels : function (optional)`
    Maps a cluster id to `(channel_ids, amplitudes)`, its best channels and their relative
    amplitudes. Required with `all_spikes`.

* `displayed_cluster : function (optional)`
    Maps a spike id to the cluster to name with the hovered or clicked spike in the status
    bar: during a preview, the views show clusters that do not exist yet and cannot be
    selected. By default, the cluster of `all_spikes`.

`channel_sort` orders the channels: `shank_depth` (the default) groups them by probe and
shank and orders each shank by depth, `depth` orders every channel by depth, and `original`
keeps the order of the data. The **Channel order** submenu of the view menu changes it, and
the choice is remembered across sessions.

`trace_color_scheme` colors the traces: `depth` (the default) with a gradient along the
depth of the channels, `shank` and `probe` with one color per shank or probe, `alternating`
with two shades of grey alternating from one channel to the next, or `grey` or `white`. The
**Trace colors** submenu of the view menu changes it, offering `shank` and `probe` only when
the shank or probe indices are known, and the choice is remembered across sessions.

---

#### TraceView.activate_split_selection


**`TraceView.activate_split_selection(self)`**

Make this view's transient split selection the active built-in one.

---

#### TraceView.add_color_scheme


**`TraceView.add_color_scheme(self, fun=None, name=None, cluster_ids=None, colormap=None, categorical=None, logarithmic=None, cluster_filter=None)`**

Add a color scheme to the view. Can be used as follows:

```python
@connect
def on_view_attached(gui, view):
    view.add_color_scheme(c.get_depth, name='depth', colormap='linear')
```

A scheme that highlights some of the clusters only has a `cluster_filter`, a function
`cluster_id => bool`. While it is the current scheme, `Ctrl+click` and `Ctrl+drag` in the
view select these clusters only.

---

#### TraceView.attach


**`TraceView.attach(self, gui)`**

Attach the view to the GUI.

---

#### TraceView.clear_clicked_spike


**`TraceView.clear_clicked_spike(self)`**

Stop highlighting the clicked spike in every view.

---

#### TraceView.clear_drawn_selection


**`TraceView.clear_drawn_selection(self)`**

Cancel the selection box being drawn. Return whether there was one.

---

#### TraceView.clear_split_selection


**`TraceView.clear_split_selection(self)`**

This view has no split selection of its own to clear.

---

#### TraceView.close


**`TraceView.close(self)`**

Close the view.

---

#### TraceView.cluster_color_index


**`TraceView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### TraceView.decrease


**`TraceView.decrease(self)`**

Decrease the scaling parameter.

---

#### TraceView.get_cluster_colors


**`TraceView.get_cluster_colors(self, cluster_ids, alpha=1.0)`**

Return the cluster colors depending on the currently-selected color scheme.

---

#### TraceView.get_clusters_data


**`TraceView.get_clusters_data(self, load_all=None)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### TraceView.go_left


**`TraceView.go_left(self)`**

Go to left.

---

#### TraceView.go_right


**`TraceView.go_right(self)`**

Go to right.

---

#### TraceView.go_to


**`TraceView.go_to(self, time)`**

Go to a specific time (in seconds).

---

#### TraceView.go_to_end


**`TraceView.go_to_end(self)`**

Go to end of the recording.

---

#### TraceView.go_to_next_short_isi


**`TraceView.go_to_next_short_isi(self)`**

Jump to the next short-ISI pair in the first selected cluster.

Use the first open CorrelogramView's refractory period. Jump to the first
spike of a pair with a strictly shorter interval, wrapping at the end.

---

#### TraceView.go_to_next_spike


**`TraceView.go_to_next_spike(self)`**

Jump to the next spike from the first selected cluster.

---

#### TraceView.go_to_previous_spike


**`TraceView.go_to_previous_spike(self)`**

Jump to the previous spike from the first selected cluster.

---

#### TraceView.go_to_start


**`TraceView.go_to_start(self)`**

Go to the start of the recording.

---

#### TraceView.increase


**`TraceView.increase(self)`**

Increase the scaling parameter.

---

#### TraceView.is_cluster_highlighted


**`TraceView.is_cluster_highlighted(self, cluster_id)`**

Whether the current color scheme highlights a cluster: every cluster, unless the
scheme has a `cluster_filter`.

---

#### TraceView.jump_left


**`TraceView.jump_left(self)`**

Jump to left.

---

#### TraceView.jump_right


**`TraceView.jump_right(self)`**

Jump to right.

---

#### TraceView.narrow


**`TraceView.narrow(self)`**

Decrease the interval size.

---

#### TraceView.next_color_scheme


**`TraceView.next_color_scheme(self)`**

Switch to the next color scheme.

---

#### TraceView.on_cluster


**`TraceView.on_cluster(self, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### TraceView.on_cluster_filter_changed


**`TraceView.on_cluster_filter_changed(self)`**

Update the colors after the clusters that the color scheme highlights changed.

---

#### TraceView.on_key_press


**`TraceView.on_key_press(self, e)`**

Cancel the selection box with Escape.

---

#### TraceView.on_mouse_click


**`TraceView.on_mouse_click(self, e)`**

Select the cluster of a spike by clicking on it, or a channel with `Shift+click`.

---

#### TraceView.on_mouse_move


**`TraceView.on_mouse_move(self, e)`**

Draw the selection box, or highlight the spike under the mouse cursor.

---

#### TraceView.on_mouse_press


**`TraceView.on_mouse_press(self, e)`**

Start drawing a selection box with `Ctrl+left drag`. Any other button cancels it.

---

#### TraceView.on_mouse_release


**`TraceView.on_mouse_release(self, e)`**

Select the clusters with spikes in the selection box.

---

#### TraceView.on_mouse_wheel


**`TraceView.on_mouse_wheel(self, e)`**

Scroll through the data with alt+wheel.

---

#### TraceView.on_select


**`TraceView.on_select(self, cluster_ids=None, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### TraceView.on_select_threaded


**`TraceView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### TraceView.plot


**`TraceView.plot(self, update_traces=True, update_waveforms=True)`**

Update the view with the current cluster selection.

---

#### TraceView.preview_clusters


**`TraceView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### TraceView.previous_color_scheme


**`TraceView.previous_color_scheme(self)`**

Switch to the previous color scheme.

---

#### TraceView.reset_scaling


**`TraceView.reset_scaling(self)`**

Reset the scaling to the default value.

---

#### TraceView.screenshot


**`TraceView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### TraceView.send_clicked_spike


**`TraceView.send_clicked_spike(self)`**

Highlight the clicked spike, if any, in the other views, once they have handled the
current event: they stop highlighting spikes when they plot a new selection, or when a
spike is no longer hovered.

---

#### TraceView.set_highlighted_clusters


**`TraceView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### TraceView.set_hovered_channels


**`TraceView.set_hovered_channels(self, channel_ids=None)`**

Center vertically the channels of the clusters hovered in another view, such as
their best channels, or go back with `channel_ids=None`.

The zoom does not change. With several channels, the middle of them is centered, or the
first one when they do not all fit in the view. The view pans after
`zoom_to_hovered_channels_delay` seconds, and `zoom_back_delay` seconds after the
channels are no longer hovered it goes back to the previous vertical position, unless
the user has panned or zoomed vertically meanwhile. The time axis does not change.
Nothing happens while `zoom_to_hovered_channels` is off or the view is hidden.

---

#### TraceView.set_hovered_spike


**`TraceView.set_hovered_spike(self, spike_id=None, spike_time=None, channel_ids=None, cluster_id=None)`**

Emphasize a spike hovered in another view, such as a point of the Feature View or a
waveform of the Waveform View, or stop with `spike_id=None`.

The spike occurs at `spike_time`, in seconds. Its waveform on the channels
`channel_ids`, taken from the displayed traces, is drawn over them in
`hovered_spike_color`, in front of a band of `hovered_spike_band_color` across every
channel, and the status bar names the spike and its cluster `cluster_id`. When its
waveform is not entirely on screen along the time axis, because the spike is outside
the loaded interval or because of the pan and zoom, and `go_to_hovered_spike` is on,
the view centers on it, at the same zoom, once it has stayed hovered for
`go_to_hovered_spike_delay` seconds. Nothing happens while the view is hidden.

---

#### TraceView.set_interval


**`TraceView.set_interval(self, interval=None, *, navigation=None)`**

Display the traces and spikes in a given interval.

---

#### TraceView.set_state


**`TraceView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### TraceView.shift


**`TraceView.shift(self, delay)`**

Shift the interval by a given delay (in seconds).

---

#### TraceView.show


**`TraceView.show(self)`**

Show the underlying canvas.

---

#### TraceView.spikes_in_lasso


**`TraceView.spikes_in_lasso(self, spike_ids)`**

Return a boolean array telling which of these spikes are inside the lasso of this
view, or None if the view cannot tell.

The other views of the GUI call it on the spikes they display, to preview the lasso.
Views whose lasso selects spikes override it.

---

#### TraceView.switch_origin


**`TraceView.switch_origin(self)`**

Switch between top and bottom origin for the channels.

---

#### TraceView.toggle_auto_scale


**`TraceView.toggle_auto_scale(self, checked)`**

Toggle automatic scaling of the traces.

---

#### TraceView.toggle_auto_update


**`TraceView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### TraceView.toggle_background_prefetch


**`TraceView.toggle_background_prefetch(self, checked)`**

Allow background lookahead for this view until the GUI is closed.

---

#### TraceView.toggle_go_to_hovered_spike


**`TraceView.toggle_go_to_hovered_spike(self, checked)`**

Go to the spike hovered in another view when it is off screen.

---

#### TraceView.toggle_highlight_waveform_on_hover


**`TraceView.toggle_highlight_waveform_on_hover(self, checked)`**

Highlight the spike under the mouse cursor, and its waveform in the Waveform View.

---

#### TraceView.toggle_highlighted_spikes


**`TraceView.toggle_highlighted_spikes(self, checked)`**

Toggle between showing all spikes or selected spikes.

---

#### TraceView.toggle_show_groups


**`TraceView.toggle_show_groups(self, checked)`**

Toggle the grouping of the channels by shank and probe.

---

#### TraceView.toggle_show_labels


**`TraceView.toggle_show_labels(self, checked)`**

Toggle the display of the channel ids.

---

#### TraceView.toggle_spike_blocks


**`TraceView.toggle_spike_blocks(self, checked)`**

Show the spikes as colored blocks behind the traces instead of coloring their
waveforms.

---

#### TraceView.toggle_zoom_to_hovered_channels


**`TraceView.toggle_zoom_to_hovered_channels(self, checked)`**

Center, at the current zoom, the channels of the clusters hovered in the Waveform,
Feature or Cluster Scatter View.

---

#### TraceView.update_color


**`TraceView.update_color(self)`**

Update the view when the color scheme changes.

---

#### TraceView.update_select_color


**`TraceView.update_select_color(self)`**

Update the cluster colors after the cluster selection changes.

---

#### TraceView.update_status


**`TraceView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### TraceView.widen


**`TraceView.widen(self)`**

Increase the interval size.

---

#### TraceView.channel_sort


**`TraceView.channel_sort`**

Order of the channels: `shank_depth` (by probe and shank, then by depth, the default),
`depth`, or `original` (by channel index).

---

#### TraceView.clicked_spike_id


**`TraceView.clicked_spike_id`**

The clicked spike, which stays highlighted in every view, or None.

---

#### TraceView.color_scheme


**`TraceView.color_scheme`**

Current color scheme.

---

#### TraceView.do_show_groups


**`TraceView.do_show_groups`**

Whether to show the groups of channels, one per shank or probe.

---

#### TraceView.do_show_spike_blocks


**`TraceView.do_show_spike_blocks`**

Whether to show the spikes as colored blocks behind the traces rather than as
colored waveforms over them.

---

#### TraceView.half_duration


**`TraceView.half_duration`**

Half of the duration of the current interval.

---

#### TraceView.interval


**`TraceView.interval`**

Interval as `(tmin, tmax)`.

---

#### TraceView.origin


**`TraceView.origin`**

Whether to show the channels from top to bottom (`top` option, the default), or from
bottom to top (`bottom`).

---

#### TraceView.scaling


**`TraceView.scaling`**

Scaling of the channel boxes.

---

#### TraceView.stacked


**`TraceView.stacked`**



---

#### TraceView.state


**`TraceView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### TraceView.status


**`TraceView.status`**



---

#### TraceView.time


**`TraceView.time`**

Time at the center of the window.

---

#### TraceView.trace_color_scheme


**`TraceView.trace_color_scheme`**

Colors of the traces: `depth` (a gradient along the depth of the channels, the
default), `shank`, `probe`, `alternating`, `grey` or `white`.

---

### phy.cluster.UnitMapView

This view shows every cluster at its estimated position on the probe, over the
recording sites.

The size of a marker follows the cluster's amplitude by default (view menu: Change size),
and its color follows the color scheme: the cluster group by default. The selected clusters
are circled in their selection colors. Clicking a marker selects its cluster, Shift+click
adds it to the selection, and Ctrl+click draws a lasso that selects the clusters in it.
The status bar describes the cluster under the mouse cursor.

The view menu chooses how the probe is laid out (`set_layout()`):

- `compact`: the empty gaps between groups of sites, such as shanks, are shortened, so
  that the sites of every group stay readable. The axis ticks are still labelled with
  true positions, so they are not evenly spaced across a shortened gap.
- `stretch`: x and y are each scaled to fill the view.
- `true`: x and y have the same scale.

Clusters with the same position, such as several units seen on one isolated site, are
spread on a small circle around it (`toggle_spread_coincident_units`).

**Constructor**


* `cluster_ids : array-like`

* `cluster_info : function`
    Maps cluster_id => Bunch() with attributes.

* `cluster_position : function`
    Maps cluster_id => `(x, y)` in um, or None or NaN when the position is unknown. Such
    clusters are not drawn, and the status bar counts them.

* `channel_positions : array-like`
    An `(n_channels, 2)` array with the positions of the recording sites, in um.

* `bindings : dict`
    May bind `size` to another cluster attribute than `amp`.

---

#### UnitMapView.add_color_scheme


**`UnitMapView.add_color_scheme(self, fun=None, name=None, cluster_ids=None, colormap=None, categorical=None, logarithmic=None, cluster_filter=None)`**

Add a color scheme to the view. Can be used as follows:

```python
@connect
def on_view_attached(gui, view):
    view.add_color_scheme(c.get_depth, name='depth', colormap='linear')
```

A scheme that highlights some of the clusters only has a `cluster_filter`, a function
`cluster_id => bool`. While it is the current scheme, `Ctrl+click` and `Ctrl+drag` in the
view select these clusters only.

---

#### UnitMapView.attach


**`UnitMapView.attach(self, gui)`**

Attach the view to the GUI.

---

#### UnitMapView.axis_label


**`UnitMapView.axis_label(self, dim)`**

Return the label of an axis.

---

#### UnitMapView.change_bindings


**`UnitMapView.change_bindings(self, **kwargs)`**

Change the bindings.

---

#### UnitMapView.clear_drawn_selection


**`UnitMapView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### UnitMapView.clear_split_selection


**`UnitMapView.clear_split_selection(self)`**

Clear the lasso of this view, if it has one.

---

#### UnitMapView.close


**`UnitMapView.close(self)`**

Close the view.

---

#### UnitMapView.cluster_color_index


**`UnitMapView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### UnitMapView.decrease_marker_size


**`UnitMapView.decrease_marker_size(self)`**

Decrease the scaling parameter.

---

#### UnitMapView.get_cluster_colors


**`UnitMapView.get_cluster_colors(self, cluster_ids, alpha=1.0)`**

Return the cluster colors depending on the currently-selected color scheme.

---

#### UnitMapView.get_cluster_data


**`UnitMapView.get_cluster_data(self, cluster_id)`**

Return the data of one cluster.

---

#### UnitMapView.get_clusters_data


**`UnitMapView.get_clusters_data(self, cluster_ids)`**

Return the data of a set of clusters, as a dictionary {cluster_id: Bunch}.

---

#### UnitMapView.hide_hover_waveform


**`UnitMapView.hide_hover_waveform(self)`**

Hide the waveform popup.

---

#### UnitMapView.hover_text


**`UnitMapView.hover_text(self, cluster_id)`**

Describe a cluster: id, group, amplitude, number of spikes and position.

---

#### UnitMapView.increase_marker_size


**`UnitMapView.increase_marker_size(self)`**

Increase the scaling parameter.

---

#### UnitMapView.is_cluster_highlighted


**`UnitMapView.is_cluster_highlighted(self, cluster_id)`**

Whether the current color scheme highlights a cluster: every cluster, unless the
scheme has a `cluster_filter`.

---

#### UnitMapView.next_color_scheme


**`UnitMapView.next_color_scheme(self)`**

Switch to the next color scheme.

---

#### UnitMapView.on_cluster


**`UnitMapView.on_cluster(self, sender, up)`**

Callback function when a clustering action occurs. May be overridden.

Note: this method is called *before* on_select() so as to give a chance to the view
to update itself before the selection of the new clusters.

This method is mostly only useful to views that show all clusters and not just the
selected clusters (template view, raster view).

---

#### UnitMapView.on_cluster_filter_changed


**`UnitMapView.on_cluster_filter_changed(self)`**

Update the colors after the clusters that the color scheme highlights changed.

---

#### UnitMapView.on_mouse_click


**`UnitMapView.on_mouse_click(self, e)`**

Select a cluster by clicking on its template waveform.

---

#### UnitMapView.on_mouse_move


**`UnitMapView.on_mouse_move(self, e)`**

Show the waveform of the hovered cluster, if enabled, and tell the GUI about it.

---

#### UnitMapView.on_mouse_wheel


**`UnitMapView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### UnitMapView.on_select


**`UnitMapView.on_select(self, *args, **kwargs)`**

Callback function when clusters are selected. May be overridden.

---

#### UnitMapView.on_select_threaded


**`UnitMapView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### UnitMapView.plot


**`UnitMapView.plot(self, **kwargs)`**

Draw the sites, the clusters, and the circles of the selected clusters.

---

#### UnitMapView.prepare_color


**`UnitMapView.prepare_color(self)`**

Compute the marker colors.

---

#### UnitMapView.prepare_data


**`UnitMapView.prepare_data(self)`**

Prepare the marker position, size, and color from the cluster information.

---

#### UnitMapView.prepare_position


**`UnitMapView.prepare_position(self)`**

Compute the marker positions from the positions of the clusters on the probe.

---

#### UnitMapView.prepare_size


**`UnitMapView.prepare_size(self)`**

Compute the marker sizes.

---

#### UnitMapView.preview_clusters


**`UnitMapView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### UnitMapView.previous_color_scheme


**`UnitMapView.previous_color_scheme(self)`**

Switch to the previous color scheme.

---

#### UnitMapView.reset_marker_size


**`UnitMapView.reset_marker_size(self)`**

Reset the scaling to the default value.

---

#### UnitMapView.screenshot


**`UnitMapView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### UnitMapView.set_cluster_ids


**`UnitMapView.set_cluster_ids(self, all_cluster_ids)`**

Update the cluster data by specifying the list of all cluster ids.

---

#### UnitMapView.set_fields


**`UnitMapView.set_fields(self)`**



---

#### UnitMapView.set_highlighted_clusters


**`UnitMapView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### UnitMapView.set_layout


**`UnitMapView.set_layout(self, layout)`**

Set the layout of the probe: `compact`, `stretch` or `true`.

---

#### UnitMapView.set_size


**`UnitMapView.set_size(self, field)`**

Set the dimension for the marker size.

---

#### UnitMapView.set_spike_clusters


**`UnitMapView.set_spike_clusters(self, spike_clusters)`**



---

#### UnitMapView.set_state


**`UnitMapView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### UnitMapView.set_x_axis


**`UnitMapView.set_x_axis(self, field)`**

Set the dimension for the x axis.

---

#### UnitMapView.set_y_axis


**`UnitMapView.set_y_axis(self, field)`**

Set the dimension for the y axis.

---

#### UnitMapView.show


**`UnitMapView.show(self)`**

Show the underlying canvas.

---

#### UnitMapView.to_display


**`UnitMapView.to_display(self, positions)`**

Map positions in um to the coordinates of the plot, with the current layout.

---

#### UnitMapView.toggle_auto_update


**`UnitMapView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### UnitMapView.toggle_log_scale


**`UnitMapView.toggle_log_scale(self, dim, checked)`**

Toggle logarithmic scaling for one of the dimensions.

---

#### UnitMapView.toggle_show_sites


**`UnitMapView.toggle_show_sites(self, checked)`**

Show or hide the recording sites.

---

#### UnitMapView.toggle_spread_coincident_units


**`UnitMapView.toggle_spread_coincident_units(self, checked)`**

Spread the clusters that have the same position on a small circle around it.

---

#### UnitMapView.toggle_waveform_on_hover


**`UnitMapView.toggle_waveform_on_hover(self, checked)`**

Show the waveform of the data point under the mouse cursor in a popup.

---

#### UnitMapView.update_cluster_sort


**`UnitMapView.update_cluster_sort(self, cluster_ids)`**



---

#### UnitMapView.update_color


**`UnitMapView.update_color(self)`**

Update the cluster colors depending on the current color scheme.

---

#### UnitMapView.update_select_color


**`UnitMapView.update_select_color(self)`**

Circle the selected clusters. The markers keep the colors of the color scheme.

---

#### UnitMapView.update_status


**`UnitMapView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### UnitMapView.bindings


**`UnitMapView.bindings`**



---

#### UnitMapView.color_scheme


**`UnitMapView.color_scheme`**

Current color scheme.

---

#### UnitMapView.is_compacted


**`UnitMapView.is_compacted`**

Whether the current layout shortens a gap of this probe.

---

#### UnitMapView.marker_size


**`UnitMapView.marker_size`**

Size of the spike markers, in pixels.

---

#### UnitMapView.n_hidden_clusters


**`UnitMapView.n_hidden_clusters`**

Number of clusters that are not drawn because they have no position.

---

#### UnitMapView.state


**`UnitMapView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### UnitMapView.status


**`UnitMapView.status`**



---

### phy.cluster.UpdateInfo

Object created every time the dataset is modified via a clustering or cluster metadata
action. It is passed to event callbacks that react to these changes. Derive from Bunch.

**Parameters**


* `description : str`
    Information about the update: merge, assign, or metadata_xxx for metadata changes

* `history : str`
    undo, redo, or None

* `spike_ids : array-like`
    All spike ids that were affected by the clustering action.

* `added : list`
    List of new cluster ids.

* `deleted : list`
    List of cluster ids that were deleted during the action. There are no modified clusters:
    every change triggers the deletion of and addition of clusters.

* `descendants : list`
    List of pairs (old_cluster_id, new_cluster_id), used to track the history of
    the clusters.

* `metadata_changed : list`
    List of cluster ids that had a change of metadata.

* `metadata_value : str`
    The new metadata value for the affected change.

* `undo_state : Bunch`
    Returned during an undo, it contains information about the undone action. This is used
    when redoing the undone action.

---

#### UpdateInfo.copy


**`UpdateInfo.copy(self)`**

Return a new Bunch instance which is a copy of the current Bunch instance.

---

### phy.cluster.WaveformSplitBox

A voltage/time window drawn on one channel of the waveform view.

`x0 <= x1` use the waveform view's time coordinates, where -1 and +1 are the first and
last samples of the waveform window. `y0 <= y1` are in waveform data units.

---

#### WaveformSplitBox.from_corners


**`WaveformSplitBox.from_corners(channel_id, p0, p1)`**

Create a box from two opposite corners `(x, y)`, in any order.

---

### phy.cluster.WaveformView

This view shows the waveforms of the selected clusters, on relevant channels,
following the probe geometry.

The number of every cluster is written in its color above its waveforms, at the top of every
column of channels of every shank that it is displayed on. Numbers too wide for the space
between the waveforms of neighboring clusters are stacked. With several shanks, the label of
every displayed shank is written above its waveforms. `toggle_show_labels` hides these labels
together with the channel labels.

With one cluster selected, voltage/time boxes drawn on the individual waveforms
(`Alt`+left-drag by default) select the spikes whose waveforms pass through every box,
and the split action (`K`) moves those spikes to a new cluster. A box applies to the
waveforms of one channel. Waveforms can be drawn outside their channel subplot, over other
subplots or between them: the y axis is kept across selections, so the waveforms of a
larger cluster overflow their subplot, and subplots overlap when the waveforms are scaled
up. A box drawn, moved or resized applies to the channel with the most displayed waveforms
passing through it, wherever they are drawn. On a tie, it keeps its channel, or else takes
the channel whose zero line is nearest. The displayed waveforms
that pass through every box turn orange at once, in front of the others. Shortly after the boxes last change, the
view tests every spike of the cluster in the background, shows how many pass (the
captured spikes) and what proportion of the cluster they are, and draws the captured
waveforms over the others, at most `split_preview_max_spikes` of them. The split then
uses this count without loading the waveforms again. The other views of the GUI, such as
the feature and amplitude views, draw the spikes of the count that they display in the
split color, as the count finds them: see `spikes_in_split_boxes()`.

Conversely, a lasso drawn in another view, such as the feature or amplitude view, is
previewed here: the displayed waveforms of the spikes inside the lasso are drawn in the
split color, in front of the others, and so are the waveforms of the spikes inside the lasso
that the other view shows and this view does not, at most `split_preview_max_spikes` of
them, loaded with `spike_waveforms` in batches of `split_preview_batch_size`. A tool that
previews the spikes it detects, such as the outlier preview, can have more of them drawn with
its attribute `max_preview_waveforms`.

While the view shows the units that the k-means seeds of the Feature View propose (see
`UnitPreview`), it draws the individual waveforms of the overlapping units mixed, so that none
hides the others where they have the same shape.

With `toggle_show_primary_channel` checked in the view menu, the primary channel of every
displayed cluster, as given by `best_channel`, is marked with a `*` in the cluster's color
above the channel label. A label that is the primary channel of one cluster only takes
that color too. The marks are hidden with the channel labels.

With `toggle_highlight_waveform_on_hover` checked in the view menu, the individual
waveform under the mouse cursor is drawn in white and its spike is shown in the status bar.
The view then emits `spike_hovered` with the keyword argument `spike_id`, the spike of that
waveform or None, and the GUI highlights the spike in the Feature View.
`set_hovered_spike()` does the same for a spike hovered in another view, such as the
Feature View.

The class attribute `split_box_modifier` sets the modifier key of the box gestures:
`'Alt'` (default), `'Shift'` or `'Meta'`. Set it before the view is created, for example
in a plugin, when the window manager takes `Alt`+drag to move windows (many Linux
desktops). Any other value, `'Control'` included, raises a `ValueError` when the view is
created. **Help > Show shortcuts and commands** lists the box gestures with this key.

**Constructor**


* `waveforms : dict of functions`
    Every function maps a cluster id to a Bunch with the following attributes:

    * `data` : a 3D array `(n_spikes, n_samples, n_channels_loc)`
    * `channel_ids` : the channel ids corresponding to the third dimension in `data`
    * `channel_labels` : a list of channel labels for every channel in `channel_ids`
    * `channel_positions` : a 2D array with the coordinates of the channels on the probe
    * `masks` : a 2D array `(n_spikes, n_channels)` with the waveforms masks
    * `alpha` : the alpha transparency channel
    * `error_bands` : optional, a dict mapping error band types to pairs
      `(lower, upper)` of arrays with the shape of `data`, as returned by
      `waveform_error_bands()`. The band of the current `error_band` type, if the dict
      has it, is drawn from `lower` to `upper` behind every waveform, in the waveform's
      color with the opacity `error_band_alpha`. The controllers give them with the mean
      waveforms.
    * `spike_sample` : optional, a pair `(index, count)`: which sample of the spikes of the
      cluster the waveforms come from, and how many different ones there are. See
      `refresh_waveform_sample()`.

    The keys of the dictionary are called **waveform types**. The `next_waveforms_type`
    action cycles through all available waveform types. The key `waveforms` is mandatory.

* `waveforms_type : str`
    Default key of the waveforms dictionary to plot initially.

* `split_waveforms : function`
    Maps a cluster id to an iterable of Bunch instances with attributes `spike_ids`,
    `data` and `channel_ids`, together covering **every** spike of the cluster and
    preprocessed exactly like the displayed `waveforms`, or to `None` when they are not
    available. Splitting with boxes is disabled without this function. If the function
    has a `channel_ids` parameter, it is called with the keyword argument `channel_ids`,
    the channels of the boxes, and the batches may then have only these channels. A
    batch's `channel_ids` must be among the cluster's displayed channels: a box on a
    channel missing from them rejects the split. A batch may also have `n_spikes_total`,
    the number of spikes in all batches, to show the progress of long loads.

* `split_is_eligible : function`
    Optional function returning whether box splitting is currently allowed, in addition
    to the view's own requirement of exactly one displayed cluster.

* `spike_waveforms : function`
    Optional function `(spike_ids, channel_ids) => array (n_spikes, n_samples,
    n_channels)`, the waveforms of any spikes preprocessed like the displayed `waveforms`,
    or None. The captured spikes of the split boxes are drawn only with this function.

* `split_cache_key : function`
    Optional function returning a value that changes whenever `split_waveforms` would
    return different waveforms for the same spikes, such as the name of the raw data
    filter. The view keeps the waveforms it has tested on the box channels while this
    value and the cluster stay the same, up to `split_preview_cache_bytes`.

* `channel_shanks : array-like (optional)`
    The shank index of every channel of the recording, relative to its probe.

* `channel_probes : array-like (optional)`
    The probe index of every channel of the recording.

* `best_channel : function (optional)`
    Maps a cluster id to the id of its primary (best) channel. No channel is marked
    without this function.

* `set_spike_sample : function (optional)`
    Called with the index of a sample of spikes, it makes the functions of `waveforms`
    return the waveforms of that sample from then on. `refresh_waveform_sample` is
    unavailable without this function.

---

#### WaveformView.activate_split_selection


**`WaveformView.activate_split_selection(self)`**

Make this view's transient split selection the active built-in one.

---

#### WaveformView.add_split_box


**`WaveformView.add_split_box(self, box)`**

Add a split box, a `WaveformSplitBox` on one of the displayed channels.

The spikes whose waveforms pass through every box are previewed in the split color
and split off by the split action (`K`). Return the index of the new box.

---

#### WaveformView.attach


**`WaveformView.attach(self, gui)`**

Attach the view to the GUI.

---

#### WaveformView.clear_drawn_selection


**`WaveformView.clear_drawn_selection(self)`**

Clear what the user has drawn in this view to select spikes or clusters, when `Esc` is
pressed. Return whether there was something to clear.

---

#### WaveformView.clear_split_selection


**`WaveformView.clear_split_selection(self)`**

Clear the split boxes when another view starts a split selection.

---

#### WaveformView.clear_waveform_split_boxes


**`WaveformView.clear_waveform_split_boxes(self)`**

Clear the waveform split boxes.

---

#### WaveformView.close


**`WaveformView.close(self)`**

Close the view.

---

#### WaveformView.cluster_color_index


**`WaveformView.cluster_color_index(self, cluster_id, fallback)`**

Return the stable selected-color slot for a cluster.

---

#### WaveformView.decrease


**`WaveformView.decrease(self)`**

Decrease the scaling parameter.

---

#### WaveformView.extend_horizontally


**`WaveformView.extend_horizontally(self)`**

Increase the horizontal scaling of the probe.

---

#### WaveformView.extend_vertically


**`WaveformView.extend_vertically(self)`**

Increase the vertical scaling of the waveforms.

---

#### WaveformView.get_clusters_data


**`WaveformView.get_clusters_data(self)`**

Return a list of Bunch instances, with attributes pos and spike_ids.

To override.

---

#### WaveformView.increase


**`WaveformView.increase(self)`**

Increase the scaling parameter.

---

#### WaveformView.narrow


**`WaveformView.narrow(self)`**

Decrease the horizontal scaling of the waveforms.

---

#### WaveformView.next_error_band


**`WaveformView.next_error_band(self)`**

Switch to the next type of error band behind the mean waveforms.

---

#### WaveformView.next_waveforms_type


**`WaveformView.next_waveforms_type(self)`**

Switch to the next waveforms type.

---

#### WaveformView.on_cluster


**`WaveformView.on_cluster(self, up)`**

Clear the split boxes after any clustering change, including undo and redo.

---

#### WaveformView.on_mouse_click


**`WaveformView.on_mouse_click(self, e)`**

Select a channel by clicking on a box in the waveform view, or delete a split box
with `Alt`+right-click (the `split_box_modifier` key).

---

#### WaveformView.on_mouse_move


**`WaveformView.on_mouse_move(self, e)`**

Draw, move or resize the split box being dragged, or highlight the waveform under
the mouse cursor.

---

#### WaveformView.on_mouse_press


**`WaveformView.on_mouse_press(self, e)`**

Start drawing, moving or resizing a split box with `Alt`+left-drag (the
`split_box_modifier` key).

---

#### WaveformView.on_mouse_release


**`WaveformView.on_mouse_release(self, e)`**

Finish dragging a split box.

---

#### WaveformView.on_mouse_wheel


**`WaveformView.on_mouse_wheel(self, e)`**

Change the scaling with the wheel.

---

#### WaveformView.on_request_split


**`WaveformView.on_request_split(self, sender=None)`**

Return the spikes of the selected cluster whose waveforms pass through every box.

Every spike of the cluster is tested, not only the displayed ones. A selection with
no spike or with the whole cluster is rejected and the boxes stay in place, as when
the user cancels a long load in its progress dialog.

---

#### WaveformView.on_select


**`WaveformView.on_select(self, sender=None, cluster_ids=None, **kwargs)`**

Clear transient highlighting when the displayed selection changes.

---

#### WaveformView.on_select_threaded


**`WaveformView.on_select_threaded(self, sender, cluster_ids, gui=None, **kwargs)`**



---

#### WaveformView.plot


**`WaveformView.plot(self, **kwargs)`**

Update the view with the current cluster selection.

---

#### WaveformView.preview_clusters


**`WaveformView.preview_clusters(self, cluster_ids=())`**

Show only some of the selected clusters for a while, or the selection again with no
cluster. The selection does not change.

A view with a split selection in progress, or with `previews_clusters` set to False, dims
the other clusters instead, as redrawing it would lose what the user is doing.

---

#### WaveformView.previous_error_band


**`WaveformView.previous_error_band(self)`**

Switch to the previous type of error band behind the mean waveforms.

---

#### WaveformView.previous_waveforms_type


**`WaveformView.previous_waveforms_type(self)`**

Switch to the previous waveforms type.

---

#### WaveformView.refresh_waveform_sample


**`WaveformView.refresh_waveform_sample(self)`**

Show the waveforms of other spikes of the selected clusters, to see how consistent
the waveforms are. After the last sample of spikes, the first one is shown again.

---

#### WaveformView.remove_split_box


**`WaveformView.remove_split_box(self, index)`**

Remove the split box with the given index.

---

#### WaveformView.replot_spike_sample


**`WaveformView.replot_spike_sample(self)`**

Load and draw the current sample of spikes, on the same axes.

---

#### WaveformView.reset_scaling


**`WaveformView.reset_scaling(self)`**

Reset the scaling to the default value.

---

#### WaveformView.screenshot


**`WaveformView.screenshot(self, dir=None)`**

Save a PNG screenshot of the view into a given directory. By default, the screenshots
are saved in `~/.phy/screenshots/`.

---

#### WaveformView.set_highlighted_clusters


**`WaveformView.set_highlighted_clusters(self, cluster_ids=())`**

Emphasize some of the displayed clusters by dimming the others, or restore them all
with no cluster.

---

#### WaveformView.set_highlighted_spike_ids


**`WaveformView.set_highlighted_spike_ids(self, spike_ids=None, color=None)`**

Highlight displayed individual waveform traces by spike id.

This rerenders the cached displayed data only; it never invokes a
waveform provider.  Providers without per-trace ``spike_ids`` simply
retain their ordinary cluster color.

---

#### WaveformView.set_hovered_spike


**`WaveformView.set_hovered_spike(self, spike_id=None, cluster_id=None)`**

Draw the waveform of a spike hovered in another view over the others, in white, or
stop drawing it with `spike_id=None`.

The waveform is one of the displayed individual waveforms, or else it is loaded with
`spike_waveforms` on every displayed channel. It is drawn over the individual and mean
waveforms, which are in the same units, but not over templates. The status bar names
the spike and its cluster `cluster_id`. The waveform under the mouse cursor in this view
takes precedence. Nothing is loaded while the view is hidden.

---

#### WaveformView.set_state


**`WaveformView.set_state(self, state)`**

Set the view state.

The passed object is the persisted `self.state` bunch.

May be overridden.

---

#### WaveformView.show


**`WaveformView.show(self)`**

Show the underlying canvas.

---

#### WaveformView.shrink_horizontally


**`WaveformView.shrink_horizontally(self)`**

Decrease the horizontal scaling of the waveforms.

---

#### WaveformView.shrink_vertically


**`WaveformView.shrink_vertically(self)`**

Decrease the vertical scaling of the waveforms.

---

#### WaveformView.spikes_in_lasso


**`WaveformView.spikes_in_lasso(self, spike_ids)`**

Return a boolean array telling which of these spikes are inside the lasso of this
view, or None if the view cannot tell.

The other views of the GUI call it on the spikes they display, to preview the lasso.
Views whose lasso selects spikes override it.

---

#### WaveformView.spikes_in_split_boxes


**`WaveformView.spikes_in_split_boxes(self, spike_ids)`**

Return a boolean array telling which of these spikes pass through every split box,
or None if the view cannot tell yet.

The other views of the GUI call it on the spikes they display, to preview the split.
The answer comes from the count of the spikes passing through the boxes, which tests
every spike of the cluster in the background shortly after the boxes last change, and
whose spikes the split takes. While the count runs, only the spikes it has found so
far pass.

---

#### WaveformView.toggle_auto_update


**`WaveformView.toggle_auto_update(self, checked)`**

When on, the view is automatically updated when the cluster selection changes.

---

#### WaveformView.toggle_highlight_waveform_on_hover


**`WaveformView.toggle_highlight_waveform_on_hover(self, checked)`**

Highlight the individual waveform under the mouse cursor.

---

#### WaveformView.toggle_mean_waveforms


**`WaveformView.toggle_mean_waveforms(self, checked)`**

Switch to the `mean_waveforms` type, if it is available.

---

#### WaveformView.toggle_show_labels


**`WaveformView.toggle_show_labels(self, checked)`**

Whether to show the channel ids, the cluster numbers and the shank labels or not.

---

#### WaveformView.toggle_show_primary_channel


**`WaveformView.toggle_show_primary_channel(self, checked)`**

Mark the primary channel of every displayed cluster.

---

#### WaveformView.toggle_waveform_overlap


**`WaveformView.toggle_waveform_overlap(self, checked)`**

Toggle the overlap of the waveforms.

---

#### WaveformView.update_status


**`WaveformView.update_status(self)`**

Show the status of the view, after the proposed units if it shows a unit preview.

---

#### WaveformView.widen


**`WaveformView.widen(self)`**

Increase the horizontal scaling of the waveforms.

---

#### WaveformView.box_scaling


**`WaveformView.box_scaling`**



---

#### WaveformView.boxed


**`WaveformView.boxed`**

Layout instance.

---

#### WaveformView.error_band


**`WaveformView.error_band`**

Type of the error band drawn behind the mean waveforms, a key of
`WAVEFORM_ERROR_BANDS`.

---

#### WaveformView.overlap


**`WaveformView.overlap`**

Whether to overlap the waveforms belonging to different clusters.

---

#### WaveformView.probe_scaling


**`WaveformView.probe_scaling`**



---

#### WaveformView.state


**`WaveformView.state`**

View state, a Bunch instance automatically persisted in the GUI state when the
GUI is closed. To be overridden.

---

#### WaveformView.status


**`WaveformView.status`**



---

#### WaveformView.waveforms_type


**`WaveformView.waveforms_type`**



---

## phy.apps

CLI tool.

---

#### phy.apps.add_default_handler


**`phy.apps.add_default_handler(level='INFO', logger=<Logger phylib (DEBUG)>)`**



---

#### phy.apps.capture_exceptions


**`phy.apps.capture_exceptions()`**

Log exceptions instead of crashing the GUI, and display an error dialog on errors.

---

#### phy.apps.exceptionHandler


**`phy.apps.exceptionHandler(exception_type, exception, traceback)`**



---

### phy.apps.BaseController

Base controller for manual clustering GUI.

**Constructor**

* `dir_path : str or Path`
    Path to the data directory

* `config_dir : str or Path`
    Path to the configuration directory

* `model : Model`
    Model object, optional (it is automatically created otherwise)

* `plugins : list`
    List of plugins to manually activate, optional (the plugins are automatically loaded from
    the user configuration directory).

* `clear_cache : boolean`
    Whether to clear the cache on startup.

* `clear_state : boolean`
    Whether to clear the GUI state files on startup.

* `enable_threading : boolean`
    Whether to enable threading in the views when selecting clusters.

**Methods to override**

The main methods that can be overridden when implementing a custom `Controller` are:


* `_create_model() : None => object`
    Return a Model instance (any object, see below) from the controller constructor's
    parameters.

* `_set_view_creator() : None => None`
    Populate the `self.view_creator` dictionary with custom views.

* `get_best_channels(cluster_id) : int => list`
    Return the list of best channels for any given cluster, sorted by decreasing match.

**Model**

The Model can be any object, but it needs to implement the following properties and methods
in order to work with the BaseController:


* `channel_mapping : array-like`
    A `(n_channels,)` array with the column index in the raw data array of every channel.
    The displayed channel label of channel `channel_id` is `channel_mapping[channel_id]`.

* `channel_positions : array-like`
    A `(n_channels, 2)` array with the x, y coordinates of the electrode sites,
    in any unit (e.g. μm).

* `channel_probes : array-like (optional)`
    An `(n_channels,)` array with the probe index of every channel.

* `channel_shanks : array-like (optional)`
    An `(n_channels,)` array with the shank index of every channel (every probe might have
    multiple shanks). The shank index is relative to the probe. The pair (probe, shank)
    identifies uniquely a shank.

* `duration : float`
    The total duration of the recording, in seconds.

* `features : array-like`
    The object containing the features. The feature view is shown if this object is not None.

* `metadata : dict`
    Cluster metadata. Map metadata field names to dictionaries {cluster_id: value}.
    It is only expected to hold information representative of the state of the dataset
    on disk, not during a live clustering session.
    The special metadata field name `group` is reserved to cluster groups.

* `n_channels : int`
    Total number of channels in the recording (number of columns in the raw data array).

* `n_samples_waveforms : int`
    Number of time samples to use when extracting raw waveforms.

* `sample_rate : float`
    The sampling rate of the raw data.

* `spike_attributes : dict`
    Map attribute names to spike attributes, arrays of shape `(n_spikes,)`.

* `spike_clusters : array-like`
    Initial spike-cluster assignments, shape `(n_spikes,)`.

* `spike_samples : array-like`
    Spike samples, in samples, shape `(n_spikes,)`.

* `spike_times : array-like`
    Spike times, in seconds, shape `(n_spikes,)`.

* `spike_waveforms : Bunch`
    Extracted raw waveforms for a subset of the spikes.
    Should have attributes spike_ids, spike_channels, waveforms.

* `traces : array-like`
    Array (can be virtual/memmapped) of shape `(n_samples_total, n_channels)` with the
    raw data. The trace view is shown if this object is not None.

get_features(spike_ids, channel_ids) : array-like, array-like => array-like
    Return spike features of specified spikes on the specified channels. Optional.
get_waveforms(spike_ids, channel_ids) : array-like, array-like => array-like
    Return raw spike waveforms of specified spikes on the specified channels. Optional.


* `save_spike_clusters(spike_clusters) : array-like => None`
    Save spike clusters assignments back to disk.
save_metadata(name, values) : str, dict => None
    Save cluster metadata, where name is the metadata field name, and values a dictionary
    `{cluster_id: value}`.

**Note**

The Model represents data as it is stored on disk. When cluster data changes during
a manual clustering session (like spike-cluster assignments), the data in the model
is not expected to change (it is rather the responsibility of the controller).

The model implements saving option for spike cluster assignments and cluster metadata.

---

#### BaseController.at_least_one_view


**`BaseController.at_least_one_view(self, view_name)`**

Add a view of a given type if there is not already one.

To be called before creating a GUI.

---

#### BaseController.close


**`BaseController.close(self, close_model=True)`**

Release files owned by the controller.

Closing a GUI does not necessarily end a controller's lifetime: callers may
recreate a GUI around the same model. Resource cleanup is therefore explicit.

---

#### BaseController.create_amplitude_view


**`BaseController.create_amplitude_view(self)`**

Create the amplitude view.

---

#### BaseController.create_cluster_scatter_view


**`BaseController.create_cluster_scatter_view(self)`**

Create a cluster scatter view.

---

#### BaseController.create_correlogram_view


**`BaseController.create_correlogram_view(self)`**

Create a correlogram view.

---

#### BaseController.create_gui


**`BaseController.create_gui(self, default_views=None, **kwargs)`**

Create the GUI.

**Constructor**


* `default_views : list`
    List of views to add in the GUI, optional. By default, all views from the view
    count are added.

---

#### BaseController.create_ipython_view


**`BaseController.create_ipython_view(self)`**

Create an IPython View.

---

#### BaseController.create_misc_actions


**`BaseController.create_misc_actions(self, gui)`**



---

#### BaseController.create_missed_spikes_view


**`BaseController.create_missed_spikes_view(self)`**

Create the view estimating the spikes that the detection threshold missed.

---

#### BaseController.create_probe_view


**`BaseController.create_probe_view(self)`**

Create a probe view.

---

#### BaseController.create_raster_view


**`BaseController.create_raster_view(self)`**

Create a raster view.

---

#### BaseController.create_similarity_matrix_view


**`BaseController.create_similarity_matrix_view(self)`**

Create a view of the similarities between the selected clusters.

---

#### BaseController.get_background_spike_ids


**`BaseController.get_background_spike_ids(self, n=None)`**

Return regularly spaced spikes.

---

#### BaseController.get_best_channel


**`BaseController.get_best_channel(self, cluster_id)`**

Return the best channel id of a given cluster. This is the first channel returned
by `get_best_channels()`.

---

#### BaseController.get_best_channel_label


**`BaseController.get_best_channel_label(self, cluster_id)`**

Return the channel label of the best channel, for display in the cluster view.

---

#### BaseController.get_best_channels


**`BaseController.get_best_channels(self, cluster_id)`**

Return the best channels of a given cluster. To be overridden.

---

#### BaseController.get_channel_amplitudes


**`BaseController.get_channel_amplitudes(self, cluster_id)`**

Return the best channels of a given cluster along with their relative amplitudes.
To be overridden.

---

#### BaseController.get_channel_shank


**`BaseController.get_channel_shank(self, cluster_id)`**

Return the shank of a cluster's best channel, if the channel_shanks array is available.

---

#### BaseController.get_clusters_on_channel


**`BaseController.get_clusters_on_channel(self, channel_id)`**

Return all clusters which have the specified channel among their best channels.

---

#### BaseController.get_mean_firing_rate


**`BaseController.get_mean_firing_rate(self, cluster_id)`**

Return the mean firing rate of a cluster.

---

#### BaseController.get_pairwise_similarities


**`BaseController.get_pairwise_similarities(self, cluster_ids, name=None)`**

Return the similarities between some clusters, with a similarity function.

The built-in similarity functions compare every pair, however far apart. Another
similarity function gives a pair a value only if it lists the second cluster among the
clusters similar to the first one.

**Parameters**

* `cluster_ids : list`

* `name : str (optional)`
    A key of `similarity_functions`. By default, the current similarity function.

**Returns**

* `similarities : Bunch`
    `name`, the name of the similarity function, and `values`, an array of shape
    `(n_clusters, n_clusters)`: the similarity of the cluster of the column to the
    cluster of the row. NaN on the diagonal and for pairs without a value.

---

#### BaseController.get_probe_depth


**`BaseController.get_probe_depth(self, cluster_id)`**

Return the depth of a cluster.

---

#### BaseController.get_spike_ids


**`BaseController.get_spike_ids(self, cluster_id, n=None, **kwargs)`**

Return part or all of spike ids belonging to a given cluster.

---

#### BaseController.get_spike_times


**`BaseController.get_spike_times(self, cluster_id, n=None)`**

Return the spike times of spikes returned by `get_spike_ids(cluster_id, n)`.

---

#### BaseController.on_save_clustering


**`BaseController.on_save_clustering(self, sender, spike_clusters, groups, *labels)`**

Save the modified data.

The cluster assignments and the labels go together: if one of these files cannot be
written, all of them keep their previous contents. phylib replaces every file at once, so
that none of them is ever half written. A label that no file can contain does not prevent
the others from being saved: it is reported after them.

---

#### BaseController.on_save_proposition_reviews


**`BaseController.on_save_proposition_reviews(self, sender, mapping)`**

Atomically save phy-owned review state after cluster assignments.

Return False, without saving it, if `curation.json` has changed since it was loaded.

---

#### BaseController.peak_channel_similarity


**`BaseController.peak_channel_similarity(self, cluster_id)`**

Return the list of similar clusters to a given cluster, just on the basis of the
peak channel.

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value)` sorted by decreasing
    similarity value.

---

#### BaseController.set_similarity


**`BaseController.set_similarity(self, name)`**

Rank the clusters in the similarity view with a function of `similarity_functions`.

The choice is remembered across sessions.

---

### phy.apps.FeatureMixin



---

#### FeatureMixin.close


**`FeatureMixin.close(self, close_model=True)`**

Release files owned by the controller, and the d′ caches.

---

#### FeatureMixin.create_amplitude_view


**`FeatureMixin.create_amplitude_view(self)`**



---

#### FeatureMixin.create_feature_view


**`FeatureMixin.create_feature_view(self)`**



---

#### FeatureMixin.create_separability_view


**`FeatureMixin.create_separability_view(self)`**

Create the view telling whether the selected clusters are separable in feature
space, and how well isolated a cluster is.

---

#### FeatureMixin.d_prime_similarity


**`FeatureMixin.d_prime_similarity(self, cluster_id)`**

Return the clusters that are the least separable from a given cluster in the space of
the features that the sorter saved.

The candidates are the clusters whose best channels include the cluster's best channel, or
whose best channel is among the cluster's. The similarity is 1 for a d′ of 0 and decreases
to 0 when d′ increases: the overlap of two Gaussian distributions that far apart, see
`phy.cluster._separability.d_prime_overlap()`.

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value, info)` sorted by increasing d′,
    at most 100. `info` holds `d_prime`, rounded to 2 decimals: see `get_d_prime()`.
    Clusters without a d′ are left out.

---

#### FeatureMixin.get_d_prime


**`FeatureMixin.get_d_prime(self, cluster_id, other)`**

Return d′ between two clusters in the space of the features that the sorter saved, or
None.

This is the distance between the means of the two clusters on their Fisher linear
discriminant, in standard deviations, measured on spikes that were not used to find the
discriminant: see `phy.cluster._separability.fisher_separability()`. At most
`d_prime_n_spikes` spikes of each cluster are compared, on at most `d_prime_n_channels`
channels where most of these spikes have features. The best channels of both clusters come
first, in turn, so that the order of the two clusters does not matter.

**Parameters**

* `cluster_id : int`

* `other : int`

**Returns**

* `d_prime : float or None`
    None if the clusters share no channel with features or have too few spikes.

---

#### FeatureMixin.get_spike_feature_amplitudes


**`FeatureMixin.get_spike_feature_amplitudes(self, spike_ids, channel_id=None, channel_ids=None, pc=None, **kwargs)`**

Return the features for the specified channel and PC, NaN for the spikes without
features on this channel.

---

### phy.apps.Path

PurePath subclass that can make system calls.

Path represents a filesystem path but unlike PurePath, also offers
methods to do system calls on path objects. Depending on your system,
instantiating a Path will return either a PosixPath or a WindowsPath
object. You can also instantiate a PosixPath or WindowsPath directly,
but cannot instantiate a WindowsPath on a POSIX system or vice versa.

---

### phy.apps.QtDialogLogger

Display a message box for all errors.

---

#### QtDialogLogger.emit


**`QtDialogLogger.emit(self, record)`**

Do whatever it takes to actually log the specified logging record.

This version is intended to be implemented by subclasses and so
raises a NotImplementedError.

---

### phy.apps.TemplateMixin

Support templates.

The model needs to implement specific properties and methods.

amplitudes : array-like
    The template amplitude of every spike (only with TemplateMixin).
n_templates : int
    Initial number of templates.
spike_templates : array-like
    The template initial id of every spike.
get_template(template_id) : int => Bunch(template, channel_ids)
    Return the template data as a `(n_samples, n_channels)` array, the corresponding
    channel ids of the template.

---

#### TemplateMixin.close


**`TemplateMixin.close(self, close_model=True)`**

Release files owned by the controller, and the merge evidence caches.

---

#### TemplateMixin.create_template_view


**`TemplateMixin.create_template_view(self)`**

Create a template view.

---

#### TemplateMixin.get_amplitudes


**`TemplateMixin.get_amplitudes(self, cluster_id, load_all=False)`**

Return the spike amplitudes found in `amplitudes.npy`, for a given cluster.

---

#### TemplateMixin.get_cluster_amplitude


**`TemplateMixin.get_cluster_amplitude(self, cluster_id)`**

Return the amplitude of a cluster's templates, averaged over the cluster's spikes.

Each template contributes the peak-to-peak amplitude of its waveform on its largest
channel, scaled by the mean amplitude of the cluster's spikes from this template
relative to all the template's spikes. A cluster that the sorter made has the
amplitude of its template. The amplitude of a cluster created by a split or a merge
follows the spikes it holds.

---

#### TemplateMixin.get_mean_spike_template_amplitudes


**`TemplateMixin.get_mean_spike_template_amplitudes(self, cluster_id)`**

Return the average of the spike template amplitudes.

---

#### TemplateMixin.get_spike_template_amplitudes


**`TemplateMixin.get_spike_template_amplitudes(self, spike_ids, **kwargs)`**

Return the spike template amplitudes as stored in `amplitudes.npy`.

---

#### TemplateMixin.get_spike_template_features


**`TemplateMixin.get_spike_template_features(self, spike_ids, first_cluster=None, **kwargs)`**

Return the template features of the requested spikes onto the first selected
cluster.

This is "the dot product (projection) of each spike waveform onto the template of the
first cluster."

See @mswallac's comment at
https://github.com/cortex-lab/phy/issues/868#issuecomment-520032905

---

#### TemplateMixin.get_template_amplitude


**`TemplateMixin.get_template_amplitude(self, template_id)`**

Return the maximum amplitude of a template's waveforms across all channels.

---

#### TemplateMixin.get_template_counts


**`TemplateMixin.get_template_counts(self, cluster_id)`**

Return a histogram of the number of spikes in each template for a given cluster.

---

#### TemplateMixin.get_template_for_cluster


**`TemplateMixin.get_template_for_cluster(self, cluster_id)`**

Return the largest template associated to a cluster.

---

#### TemplateMixin.merge_evidence_similarity


**`TemplateMixin.merge_evidence_similarity(self, cluster_id)`**

Return the clusters of similar shape to a given cluster, with the evidence of their
spike trains for a merge.

The candidates are those of `primary_channel_similarity()`. Each candidate's `shape` is
the `waveform_shape_similarity()` of the two estimated mean waveforms on the channels
of either, shifted by up to `similarity_max_lag_ms`: 1 for the same shape at any size.
Its `size` is the size of its waveform relative to the cluster's.

The spike trains of the `merge_evidence_n_candidates` candidates of most similar shape
are compared with the cluster's with `pair_refractoriness()`, counting at most
`merge_evidence_max_pairs` pairs of spikes per correlogram: `ccg` is the
refractoriness ratio of their cross-correlogram, and `merged_contam` the contamination
of the two clusters merged, as Kilosort computes `ContamPct`, both in percent. The
similarity is the shape, multiplied by `merge_evidence_demotion` when the shape is
positive and the cross-correlogram shows that the clusters are different neurons
(with Kilosort's `ccg_threshold` at `kilosort_ccg_threshold`).

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value, info)` sorted by decreasing
    similarity value, at most 100. `info` holds `shape` and `size`, rounded to 3
    decimals, and `ccg` and `merged_contam`, rounded to 1 decimal like `ContamPct`, or
    None when they were not computed.

---

#### TemplateMixin.primary_channel_similarity


**`TemplateMixin.primary_channel_similarity(self, cluster_id)`**

Return the clusters similar to a given cluster, compared on their primary channels.

A cluster's mean waveform is estimated from its templates, and its primary channel is
the channel where that waveform is largest. The candidates are the clusters whose best
channels include the cluster's primary channel, or whose primary channel is near the
cluster. Each candidate is scored with `waveform_similarity()` between the two
waveforms on both primary channels, shifted by up to `similarity_max_lag_ms`. The
score is 1 for identical waveforms and decreases with differences in shape, in size,
and in the ratio between the two channels.

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value)` sorted by decreasing
    similarity value, at most 100.

---

### phy.apps.TraceMixin



---

#### TraceMixin.create_trace_image_view


**`TraceMixin.create_trace_image_view(self)`**

Create a trace image view.

---

#### TraceMixin.create_trace_view


**`TraceMixin.create_trace_view(self)`**

Create a trace view.

---

### phy.apps.WaveformMixin



---

#### WaveformMixin.create_waveform_view


**`WaveformMixin.create_waveform_view(self)`**



---

#### WaveformMixin.get_mean_spike_raw_amplitudes


**`WaveformMixin.get_mean_spike_raw_amplitudes(self, cluster_id)`**

Return the average of the spike raw amplitudes.

---

#### WaveformMixin.get_spike_raw_amplitudes


**`WaveformMixin.get_spike_raw_amplitudes(self, spike_ids, channel_id=None, **kwargs)`**

Return the maximum amplitude of the raw waveforms on the best channel of
the first selected cluster.

If `channel_id` is not specified, the returned amplitudes may be null.

---

## phy.apps.template

Template GUI.

---

#### phy.apps.template.from_sparse


**`phy.apps.template.from_sparse(data, cols, channel_ids)`**

Convert a sparse structure into a dense one.

**Parameters**


* `data : array-like`
    A (n_spikes, n_channels_loc, ...) array with the data.

* `cols : array-like`
    A (n_spikes, n_channels_loc) array with the channel indices of
    every row in data.

* `channel_ids : array-like`
    List of requested channel ids (columns).

---

#### phy.apps.template.get_template_params


**`phy.apps.template.get_template_params(params_path)`**

Get a dictionary of parameters from a `params.py` file.

---

#### phy.apps.template.load_model


**`phy.apps.template.load_model(params_path)`**

Return a TemplateModel instance from a path to a `params.py` file.

---

#### phy.apps.template.template_describe


**`phy.apps.template.template_describe(params_path, *, allow_python_execution=False)`**

Describe a template dataset.

---

#### phy.apps.template.template_gui


**`phy.apps.template.template_gui(params_path, *, allow_python_execution=False, **kwargs)`**

Launch the Template GUI.

---

### phy.apps.template.TemplateController

Controller for the Template GUI.

**Constructor**

* `dir_path : str or Path`
    Path to the data directory

* `config_dir : str or Path`
    Path to the configuration directory

* `model : Model`
    Model object, optional (it is automatically created otherwise)

* `plugins : list`
    List of plugins to manually activate, optional (the plugins are automatically loaded from
    the user configuration directory).

* `clear_cache : boolean`
    Whether to clear the cache on startup.

* `enable_threading : boolean`
    Whether to enable threading in the views when selecting clusters.

---

#### TemplateController.at_least_one_view


**`TemplateController.at_least_one_view(self, view_name)`**

Add a view of a given type if there is not already one.

To be called before creating a GUI.

---

#### TemplateController.close


**`TemplateController.close(self, close_model=True)`**

Release files owned by the controller, once a matching that is running has stopped.

---

#### TemplateController.create_amplitude_view


**`TemplateController.create_amplitude_view(self)`**



---

#### TemplateController.create_cell_type_scatter_view


**`TemplateController.create_cell_type_scatter_view(self)`**

Create a scatter plot of trough-to-peak duration against firing rate.

---

#### TemplateController.create_cluster_scatter_view


**`TemplateController.create_cluster_scatter_view(self)`**

Create a cluster scatter view, with the waveform-shape metrics among its axes.

---

#### TemplateController.create_correlogram_view


**`TemplateController.create_correlogram_view(self)`**

Create a correlogram view.

---

#### TemplateController.create_feature_view


**`TemplateController.create_feature_view(self)`**



---

#### TemplateController.create_gui


**`TemplateController.create_gui(self, default_views=None, **kwargs)`**

Create the GUI.

**Constructor**


* `default_views : list`
    List of views to add in the GUI, optional. By default, all views from the view
    count are added.

---

#### TemplateController.create_ipython_view


**`TemplateController.create_ipython_view(self)`**

Create an IPython View.

---

#### TemplateController.create_misc_actions


**`TemplateController.create_misc_actions(self, gui)`**

Add the overviews to the Quality menu.

---

#### TemplateController.create_missed_spikes_view


**`TemplateController.create_missed_spikes_view(self)`**

Create the view estimating the spikes that the detection threshold missed.

---

#### TemplateController.create_probe_view


**`TemplateController.create_probe_view(self)`**

Create a probe view.

---

#### TemplateController.create_raster_view


**`TemplateController.create_raster_view(self)`**

Create a raster view.

---

#### TemplateController.create_separability_view


**`TemplateController.create_separability_view(self)`**

Create the view telling whether the selected clusters are separable in feature
space, and how well isolated a cluster is.

---

#### TemplateController.create_similarity_matrix_view


**`TemplateController.create_similarity_matrix_view(self)`**

Create a view of the similarities between the selected clusters.

---

#### TemplateController.create_template_feature_view


**`TemplateController.create_template_feature_view(self)`**



---

#### TemplateController.create_template_view


**`TemplateController.create_template_view(self)`**

Create a template view.

---

#### TemplateController.create_trace_image_view


**`TemplateController.create_trace_image_view(self)`**

Create a trace image view.

---

#### TemplateController.create_trace_view


**`TemplateController.create_trace_view(self)`**

Create a trace view.

---

#### TemplateController.create_unit_map_view


**`TemplateController.create_unit_map_view(self)`**

Create a view of all clusters at their estimated positions on the probe.

---

#### TemplateController.create_unit_match_view


**`TemplateController.create_unit_match_view(self)`**

Create the Unit Match view: this session's units and their matches in another
session of the same probe.

---

#### TemplateController.create_waveform_view


**`TemplateController.create_waveform_view(self)`**



---

#### TemplateController.d_prime_similarity


**`TemplateController.d_prime_similarity(self, cluster_id)`**

Return the clusters that are the least separable from a given cluster in the space of
the features that the sorter saved.

The candidates are the clusters whose best channels include the cluster's best channel, or
whose best channel is among the cluster's. The similarity is 1 for a d′ of 0 and decreases
to 0 when d′ increases: the overlap of two Gaussian distributions that far apart, see
`phy.cluster._separability.d_prime_overlap()`.

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value, info)` sorted by increasing d′,
    at most 100. `info` holds `d_prime`, rounded to 2 decimals: see `get_d_prime()`.
    Clusters without a d′ are left out.

---

#### TemplateController.get_amplitudes


**`TemplateController.get_amplitudes(self, cluster_id, load_all=False)`**

Return the spike amplitudes found in `amplitudes.npy`, for a given cluster.

---

#### TemplateController.get_background_spike_ids


**`TemplateController.get_background_spike_ids(self, n=None)`**

Return regularly spaced spikes.

---

#### TemplateController.get_best_channel


**`TemplateController.get_best_channel(self, cluster_id)`**

Return the best channel id of a given cluster. This is the first channel returned
by `get_best_channels()`.

---

#### TemplateController.get_best_channel_label


**`TemplateController.get_best_channel_label(self, cluster_id)`**

Return the channel label of the best channel, for display in the cluster view.

---

#### TemplateController.get_best_channels


**`TemplateController.get_best_channels(self, cluster_id)`**

Return the best channels of a given cluster.

---

#### TemplateController.get_channel_amplitudes


**`TemplateController.get_channel_amplitudes(self, cluster_id)`**

Return the channel amplitudes of the best channels of a given cluster.

---

#### TemplateController.get_channel_shank


**`TemplateController.get_channel_shank(self, cluster_id)`**

Return the shank of a cluster's best channel, if the channel_shanks array is available.

---

#### TemplateController.get_cluster_amplitude


**`TemplateController.get_cluster_amplitude(self, cluster_id)`**

Return the amplitude of a cluster's templates, averaged over the cluster's spikes.

Each template contributes the peak-to-peak amplitude of its waveform on its largest
channel, scaled by the mean amplitude of the cluster's spikes from this template
relative to all the template's spikes. A cluster that the sorter made has the
amplitude of its template. The amplitude of a cluster created by a split or a merge
follows the spikes it holds.

---

#### TemplateController.get_cluster_position


**`TemplateController.get_cluster_position(self, cluster_id)`**

Return the estimated position `(x, y)` of a cluster on the probe, in the units of
the channel positions, or NaN if the cluster has no template or does not exist.

This is the center of mass of the cluster's channels, weighted by the peak-to-peak
amplitude of its waveform on each: `sum(a_i * p_i) / sum(a_i)`, over the channels
whose amplitude is at least `unit_position_min_amplitude` (10%) of the largest. The
waveform is that of the cluster's templates, averaged over the cluster's spikes as
for the similarities, on the channels of these templates: the channels closest to a
template's peak channel, in the same channel group.

---

#### TemplateController.get_clusters_on_channel


**`TemplateController.get_clusters_on_channel(self, channel_id)`**

Return all clusters which have the specified channel among their best channels.

---

#### TemplateController.get_d_prime


**`TemplateController.get_d_prime(self, cluster_id, other)`**

Return d′ between two clusters in the space of the features that the sorter saved, or
None.

This is the distance between the means of the two clusters on their Fisher linear
discriminant, in standard deviations, measured on spikes that were not used to find the
discriminant: see `phy.cluster._separability.fisher_separability()`. At most
`d_prime_n_spikes` spikes of each cluster are compared, on at most `d_prime_n_channels`
channels where most of these spikes have features. The best channels of both clusters come
first, in turn, so that the order of the two clusters does not matter.

**Parameters**

* `cluster_id : int`

* `other : int`

**Returns**

* `d_prime : float or None`
    None if the clusters share no channel with features or have too few spikes.

---

#### TemplateController.get_mean_firing_rate


**`TemplateController.get_mean_firing_rate(self, cluster_id)`**

Return the mean firing rate of a cluster.

---

#### TemplateController.get_mean_spike_raw_amplitudes


**`TemplateController.get_mean_spike_raw_amplitudes(self, cluster_id)`**

Return the average of the spike raw amplitudes.

---

#### TemplateController.get_mean_spike_template_amplitudes


**`TemplateController.get_mean_spike_template_amplitudes(self, cluster_id)`**

Return the average of the spike template amplitudes.

---

#### TemplateController.get_pairwise_similarities


**`TemplateController.get_pairwise_similarities(self, cluster_ids, name=None)`**

Return the similarities between some clusters, with a similarity function.

The built-in similarity functions compare every pair, however far apart. Another
similarity function gives a pair a value only if it lists the second cluster among the
clusters similar to the first one.

**Parameters**

* `cluster_ids : list`

* `name : str (optional)`
    A key of `similarity_functions`. By default, the current similarity function.

**Returns**

* `similarities : Bunch`
    `name`, the name of the similarity function, and `values`, an array of shape
    `(n_clusters, n_clusters)`: the similarity of the cluster of the column to the
    cluster of the row. NaN on the diagonal and for pairs without a value.

---

#### TemplateController.get_probe_depth


**`TemplateController.get_probe_depth(self, cluster_id)`**

Return the depth of a cluster.

---

#### TemplateController.get_spike_feature_amplitudes


**`TemplateController.get_spike_feature_amplitudes(self, spike_ids, channel_id=None, channel_ids=None, pc=None, **kwargs)`**

Return the features for the specified channel and PC, NaN for the spikes without
features on this channel.

---

#### TemplateController.get_spike_ids


**`TemplateController.get_spike_ids(self, cluster_id, n=None, **kwargs)`**

Return part or all of spike ids belonging to a given cluster.

---

#### TemplateController.get_spike_raw_amplitudes


**`TemplateController.get_spike_raw_amplitudes(self, spike_ids, channel_id=None, **kwargs)`**

Return the maximum amplitude of the raw waveforms on the best channel of
the first selected cluster.

If `channel_id` is not specified, the returned amplitudes may be null.

---

#### TemplateController.get_spike_template_amplitudes


**`TemplateController.get_spike_template_amplitudes(self, spike_ids, **kwargs)`**

Return the spike template amplitudes as stored in `amplitudes.npy`.

---

#### TemplateController.get_spike_template_features


**`TemplateController.get_spike_template_features(self, spike_ids, first_cluster=None, **kwargs)`**

Return the template features of the requested spikes onto the first selected
cluster.

This is "the dot product (projection) of each spike waveform onto the template of the
first cluster."

See @mswallac's comment at
https://github.com/cortex-lab/phy/issues/868#issuecomment-520032905

---

#### TemplateController.get_spike_times


**`TemplateController.get_spike_times(self, cluster_id, n=None)`**

Return the spike times of spikes returned by `get_spike_ids(cluster_id, n)`.

---

#### TemplateController.get_template_amplitude


**`TemplateController.get_template_amplitude(self, template_id)`**

Return the maximum amplitude of a template's waveforms across all channels.

---

#### TemplateController.get_template_counts


**`TemplateController.get_template_counts(self, cluster_id)`**

Return a histogram of the number of spikes in each template for a given cluster.

---

#### TemplateController.get_template_for_cluster


**`TemplateController.get_template_for_cluster(self, cluster_id)`**

Return the largest template associated to a cluster.

---

#### TemplateController.get_waveform_shape


**`TemplateController.get_waveform_shape(self, cluster_id)`**

Return the waveform-shape metrics of a cluster, `{name: value}`, measured on its
template's peak channel as for the unit classifier. NaN without a template.

---

#### TemplateController.match_units_with_another_session


**`TemplateController.match_units_with_another_session(self, gui)`**

Show the Unit Match view and choose another session to match with this one.

---

#### TemplateController.merge_evidence_similarity


**`TemplateController.merge_evidence_similarity(self, cluster_id)`**

Return the clusters of similar shape to a given cluster, with the evidence of their
spike trains for a merge.

The candidates are those of `primary_channel_similarity()`. Each candidate's `shape` is
the `waveform_shape_similarity()` of the two estimated mean waveforms on the channels
of either, shifted by up to `similarity_max_lag_ms`: 1 for the same shape at any size.
Its `size` is the size of its waveform relative to the cluster's.

The spike trains of the `merge_evidence_n_candidates` candidates of most similar shape
are compared with the cluster's with `pair_refractoriness()`, counting at most
`merge_evidence_max_pairs` pairs of spikes per correlogram: `ccg` is the
refractoriness ratio of their cross-correlogram, and `merged_contam` the contamination
of the two clusters merged, as Kilosort computes `ContamPct`, both in percent. The
similarity is the shape, multiplied by `merge_evidence_demotion` when the shape is
positive and the cross-correlogram shows that the clusters are different neurons
(with Kilosort's `ccg_threshold` at `kilosort_ccg_threshold`).

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value, info)` sorted by decreasing
    similarity value, at most 100. `info` holds `shape` and `size`, rounded to 3
    decimals, and `ccg` and `merged_contam`, rounded to 1 decimal like `ContamPct`, or
    None when they were not computed.

---

#### TemplateController.on_save_clustering


**`TemplateController.on_save_clustering(self, sender, spike_clusters, groups, *labels)`**

Save the modified data.

The cluster assignments and the labels go together: if one of these files cannot be
written, all of them keep their previous contents. phylib replaces every file at once, so
that none of them is ever half written. A label that no file can contain does not prevent
the others from being saved: it is reported after them.

---

#### TemplateController.on_save_proposition_reviews


**`TemplateController.on_save_proposition_reviews(self, sender, mapping)`**

Atomically save phy-owned review state after cluster assignments.

Return False, without saving it, if `curation.json` has changed since it was loaded.

---

#### TemplateController.peak_channel_similarity


**`TemplateController.peak_channel_similarity(self, cluster_id)`**

Return the list of similar clusters to a given cluster, just on the basis of the
peak channel.

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value)` sorted by decreasing
    similarity value.

---

#### TemplateController.primary_channel_similarity


**`TemplateController.primary_channel_similarity(self, cluster_id)`**

Return the clusters similar to a given cluster, compared on their primary channels.

A cluster's mean waveform is estimated from its templates, and its primary channel is
the channel where that waveform is largest. The candidates are the clusters whose best
channels include the cluster's primary channel, or whose primary channel is near the
cluster. Each candidate is scored with `waveform_similarity()` between the two
waveforms on both primary channels, shifted by up to `similarity_max_lag_ms`. The
score is 1 for identical waveforms and decreases with differences in shape, in size,
and in the ratio between the two channels.

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value)` sorted by decreasing
    similarity value, at most 100.

---

#### TemplateController.set_similarity


**`TemplateController.set_similarity(self, name)`**

Rank the clusters in the similarity view with a function of `similarity_functions`.

The choice is remembered across sessions.

---

#### TemplateController.template_similarity


**`TemplateController.template_similarity(self, cluster_id)`**

Return the list of similar clusters to a given cluster.

---

### phy.apps.template.TemplateModel

Object holding all data of a KiloSort/phy dataset.

**Constructor**


* `dir_path : str or Path`
    Path to the dataset directory

* `dat_path : str, Path, or list`
    Path to the raw data files.

* `dtype : NumPy dtype`
    Data type of the raw data file

* `offset : int`
    Header offset of the binary file

* `n_channels_dat : int`
    Number of channels in the dat file

* `sample_rate : float`
    Sampling rate of the data file.

---

#### TemplateModel.close


**`TemplateModel.close(self)`**

Close all memmapped files.

---

#### TemplateModel.cluster_waveforms


**`TemplateModel.cluster_waveforms(self)`**

Computes the cluster waveforms for split and merged clusters
:return:

---

#### TemplateModel.describe


**`TemplateModel.describe(self)`**

Display basic information about the dataset.

---

#### TemplateModel.get_amplitudes_true


**`TemplateModel.get_amplitudes_true(self, sample2unit=1.0, use='templates')`**

Convert spike amplitude values to input amplitudes units
via scaling by unwhitened template waveform.
:param sample2unit float: factor to convert the raw data to a physical unit (defaults 1.)
:returns: spike_amplitudes_volts: np.array [nspikes] spike amplitudes in raw data units
:returns: templates_volts: np.array[ntemplates, nsamples, nchannels]: templates
in raw data units
:returns: template_amps_volts: np.array[ntemplates]: average templates amplitudes
 in raw data units
To scale the template for template matching,
raw_data_volts = templates_volts * spike_amplitudes_volts / template_amps_volts

---

#### TemplateModel.get_cluster_channels


**`TemplateModel.get_cluster_channels(self, cluster_id)`**

Return the most relevant channels of a cluster.

---

#### TemplateModel.get_cluster_mean_waveforms


**`TemplateModel.get_cluster_mean_waveforms(self, cluster_id, unwhiten=True)`**

Return the mean template waveforms of a cluster, as a weighted average of the
template waveforms from which the cluster originates from.

---

#### TemplateModel.get_cluster_spike_waveforms


**`TemplateModel.get_cluster_spike_waveforms(self, cluster_id)`**

Return all spike waveforms of a cluster, on the most relevant channels.

---

#### TemplateModel.get_cluster_spikes


**`TemplateModel.get_cluster_spikes(self, cluster_id)`**

Return the spike ids that belong to a given template.

---

#### TemplateModel.get_depths


**`TemplateModel.get_depths(self)`**

Compute spike depths based on spike pc features and probe depths.

---

#### TemplateModel.get_features


**`TemplateModel.get_features(self, spike_ids, channel_ids)`**

Return sparse features for given spikes.

---

#### TemplateModel.get_merge_map


**`TemplateModel.get_merge_map(self)`**

"Gets the maps of merges and splits between spikes.clusters and spikes.templates

---

#### TemplateModel.get_template


**`TemplateModel.get_template(self, template_id, channel_ids=None, amplitude_threshold=None, unwhiten=True)`**

Get data about a template.

---

#### TemplateModel.get_template_channels


**`TemplateModel.get_template_channels(self, template_id)`**

Return the most relevant channels of a template.

---

#### TemplateModel.get_template_counts


**`TemplateModel.get_template_counts(self, cluster_id)`**

Return a histogram of the number of spikes in each template for a given cluster.

---

#### TemplateModel.get_template_features


**`TemplateModel.get_template_features(self, spike_ids)`**

Return sparse template features for given spikes.

---

#### TemplateModel.get_template_spike_waveforms


**`TemplateModel.get_template_spike_waveforms(self, template_id)`**

Return all spike waveforms of a template, on the most relevant channels.

---

#### TemplateModel.get_template_spikes


**`TemplateModel.get_template_spikes(self, template_id)`**

Return the spike ids that belong to a given template.

---

#### TemplateModel.get_template_waveforms


**`TemplateModel.get_template_waveforms(self, template_id)`**

Return the waveforms of a template on the most relevant channels.

---

#### TemplateModel.get_waveforms


**`TemplateModel.get_waveforms(self, spike_ids, channel_ids=None)`**

Return spike waveforms on specified channels.

---

#### TemplateModel.save_metadata


**`TemplateModel.save_metadata(self, name, values)`**

Save a dictionary {cluster_id: value} with cluster metadata in
a TSV file.

---

#### TemplateModel.save_spike_clusters


**`TemplateModel.save_spike_clusters(self, spike_clusters)`**

Save the spike clusters.

---

#### TemplateModel.save_spikes_subset_waveforms


**`TemplateModel.save_spikes_subset_waveforms(self, max_n_spikes_per_template=None, max_n_channels=None, sample2unit=1.0)`**



---

#### TemplateModel.clusters_amplitudes


**`TemplateModel.clusters_amplitudes`**

Returns the average amplitude per cluster

---

#### TemplateModel.clusters_channels


**`TemplateModel.clusters_channels`**

Returns a vector of peak channels for all clusters waveforms

---

#### TemplateModel.clusters_waveforms_durations


**`TemplateModel.clusters_waveforms_durations`**

Returns a vector of waveform durations (ms) for all clusters

---

#### TemplateModel.templates_amplitudes


**`TemplateModel.templates_amplitudes`**

Returns the average amplitude per cluster

---

#### TemplateModel.templates_channels


**`TemplateModel.templates_channels`**

Returns a vector of peak channels for all templates waveforms

---

#### TemplateModel.templates_probes


**`TemplateModel.templates_probes`**

Returns a vector of probe index for all templates

---

#### TemplateModel.templates_waveforms_durations


**`TemplateModel.templates_waveforms_durations`**

Returns a vector of waveform durations (ms) for all templates

---

## phy.apps.kwik

Kwik GUI.

---

#### phy.apps.kwik.kwik_describe


**`phy.apps.kwik.kwik_describe(path, channel_group=None, clustering=None)`**

Describe a template dataset.

---

#### phy.apps.kwik.kwik_gui


**`phy.apps.kwik.kwik_gui(path, channel_group=None, clustering=None, **kwargs)`**

Launch the Kwik GUI.

---

### phy.apps.kwik.KwikController

Controller for the Kwik GUI.

**Constructor**

* `kwik_path : str or Path`
    Path to the kwik file

* `channel_group : int`
    The default channel group to load

* `clustering : str`
    The default clustering to load

* `config_dir : str or Path`
    Path to the configuration directory

* `model : Model`
    Model object, optional (it is automatically created otherwise)

* `plugins : list`
    List of plugins to manually activate, optional (the plugins are automatically loaded from
    the user configuration directory).

* `clear_cache : boolean`
    Whether to clear the cache on startup.

* `enable_threading : boolean`
    Whether to enable threading in the views when selecting clusters.

---

#### KwikController.at_least_one_view


**`KwikController.at_least_one_view(self, view_name)`**

Add a view of a given type if there is not already one.

To be called before creating a GUI.

---

#### KwikController.close


**`KwikController.close(self, close_model=True)`**

Release files owned by the controller, and the d′ caches.

---

#### KwikController.create_amplitude_view


**`KwikController.create_amplitude_view(self)`**



---

#### KwikController.create_cluster_scatter_view


**`KwikController.create_cluster_scatter_view(self)`**

Create a cluster scatter view.

---

#### KwikController.create_correlogram_view


**`KwikController.create_correlogram_view(self)`**

Create a correlogram view.

---

#### KwikController.create_feature_view


**`KwikController.create_feature_view(self)`**



---

#### KwikController.create_gui


**`KwikController.create_gui(self, default_views=None, **kwargs)`**

Create the GUI.

**Constructor**


* `default_views : list`
    List of views to add in the GUI, optional. By default, all views from the view
    count are added.

---

#### KwikController.create_ipython_view


**`KwikController.create_ipython_view(self)`**

Create an IPython View.

---

#### KwikController.create_misc_actions


**`KwikController.create_misc_actions(self, gui)`**



---

#### KwikController.create_missed_spikes_view


**`KwikController.create_missed_spikes_view(self)`**

Create the view estimating the spikes that the detection threshold missed.

---

#### KwikController.create_probe_view


**`KwikController.create_probe_view(self)`**

Create a probe view.

---

#### KwikController.create_raster_view


**`KwikController.create_raster_view(self)`**

Create a raster view.

---

#### KwikController.create_separability_view


**`KwikController.create_separability_view(self)`**

Create the view telling whether the selected clusters are separable in feature
space, and how well isolated a cluster is.

---

#### KwikController.create_similarity_matrix_view


**`KwikController.create_similarity_matrix_view(self)`**

Create a view of the similarities between the selected clusters.

---

#### KwikController.create_trace_image_view


**`KwikController.create_trace_image_view(self)`**

Create a trace image view.

---

#### KwikController.create_trace_view


**`KwikController.create_trace_view(self)`**

Create a trace view.

---

#### KwikController.create_waveform_view


**`KwikController.create_waveform_view(self)`**



---

#### KwikController.d_prime_similarity


**`KwikController.d_prime_similarity(self, cluster_id)`**

Return the clusters that are the least separable from a given cluster in the space of
the features that the sorter saved.

The candidates are the clusters whose best channels include the cluster's best channel, or
whose best channel is among the cluster's. The similarity is 1 for a d′ of 0 and decreases
to 0 when d′ increases: the overlap of two Gaussian distributions that far apart, see
`phy.cluster._separability.d_prime_overlap()`.

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value, info)` sorted by increasing d′,
    at most 100. `info` holds `d_prime`, rounded to 2 decimals: see `get_d_prime()`.
    Clusters without a d′ are left out.

---

#### KwikController.get_background_spike_ids


**`KwikController.get_background_spike_ids(self, n=None)`**

Return regularly spaced spikes.

---

#### KwikController.get_best_channel


**`KwikController.get_best_channel(self, cluster_id)`**

Return the best channel id of a given cluster. This is the first channel returned
by `get_best_channels()`.

---

#### KwikController.get_best_channel_label


**`KwikController.get_best_channel_label(self, cluster_id)`**

Return the channel label of the best channel, for display in the cluster view.

---

#### KwikController.get_best_channels


**`KwikController.get_best_channels(self, cluster_id)`**

Get the best channels of a given cluster.

---

#### KwikController.get_channel_amplitudes


**`KwikController.get_channel_amplitudes(self, cluster_id)`**

Return the channel amplitudes of the best channels of a given cluster.

---

#### KwikController.get_channel_shank


**`KwikController.get_channel_shank(self, cluster_id)`**

Return the shank of a cluster's best channel, if the channel_shanks array is available.

---

#### KwikController.get_clusters_on_channel


**`KwikController.get_clusters_on_channel(self, channel_id)`**

Return all clusters which have the specified channel among their best channels.

---

#### KwikController.get_d_prime


**`KwikController.get_d_prime(self, cluster_id, other)`**

Return d′ between two clusters in the space of the features that the sorter saved, or
None.

This is the distance between the means of the two clusters on their Fisher linear
discriminant, in standard deviations, measured on spikes that were not used to find the
discriminant: see `phy.cluster._separability.fisher_separability()`. At most
`d_prime_n_spikes` spikes of each cluster are compared, on at most `d_prime_n_channels`
channels where most of these spikes have features. The best channels of both clusters come
first, in turn, so that the order of the two clusters does not matter.

**Parameters**

* `cluster_id : int`

* `other : int`

**Returns**

* `d_prime : float or None`
    None if the clusters share no channel with features or have too few spikes.

---

#### KwikController.get_mean_firing_rate


**`KwikController.get_mean_firing_rate(self, cluster_id)`**

Return the mean firing rate of a cluster.

---

#### KwikController.get_mean_spike_raw_amplitudes


**`KwikController.get_mean_spike_raw_amplitudes(self, cluster_id)`**

Return the average of the spike raw amplitudes.

---

#### KwikController.get_pairwise_similarities


**`KwikController.get_pairwise_similarities(self, cluster_ids, name=None)`**

Return the similarities between some clusters, with a similarity function.

The built-in similarity functions compare every pair, however far apart. Another
similarity function gives a pair a value only if it lists the second cluster among the
clusters similar to the first one.

**Parameters**

* `cluster_ids : list`

* `name : str (optional)`
    A key of `similarity_functions`. By default, the current similarity function.

**Returns**

* `similarities : Bunch`
    `name`, the name of the similarity function, and `values`, an array of shape
    `(n_clusters, n_clusters)`: the similarity of the cluster of the column to the
    cluster of the row. NaN on the diagonal and for pairs without a value.

---

#### KwikController.get_probe_depth


**`KwikController.get_probe_depth(self, cluster_id)`**

Return the depth of a cluster.

---

#### KwikController.get_spike_feature_amplitudes


**`KwikController.get_spike_feature_amplitudes(self, spike_ids, channel_id=None, channel_ids=None, pc=None, **kwargs)`**

Return the features for the specified channel and PC, NaN for the spikes without
features on this channel.

---

#### KwikController.get_spike_ids


**`KwikController.get_spike_ids(self, cluster_id, n=None, **kwargs)`**

Return part or all of spike ids belonging to a given cluster.

---

#### KwikController.get_spike_raw_amplitudes


**`KwikController.get_spike_raw_amplitudes(self, spike_ids, channel_id=None, **kwargs)`**

Return the maximum amplitude of the raw waveforms on the best channel of
the first selected cluster.

If `channel_id` is not specified, the returned amplitudes may be null.

---

#### KwikController.get_spike_times


**`KwikController.get_spike_times(self, cluster_id, n=None)`**

Return the spike times of spikes returned by `get_spike_ids(cluster_id, n)`.

---

#### KwikController.on_save_clustering


**`KwikController.on_save_clustering(self, sender, spike_clusters, groups, *labels)`**

Save the modified data.

---

#### KwikController.on_save_proposition_reviews


**`KwikController.on_save_proposition_reviews(self, sender, mapping)`**

Atomically save phy-owned review state after cluster assignments.

Return False, without saving it, if `curation.json` has changed since it was loaded.

---

#### KwikController.peak_channel_similarity


**`KwikController.peak_channel_similarity(self, cluster_id)`**

Return the list of similar clusters to a given cluster, just on the basis of the
peak channel.

**Parameters**

* `cluster_id : int`

**Returns**

* `similarities : list`
    List of tuples `(other_cluster_id, similarity_value)` sorted by decreasing
    similarity value.

---

#### KwikController.set_similarity


**`KwikController.set_similarity(self, name)`**

Rank the clusters in the similarity view with a function of `similarity_functions`.

The choice is remembered across sessions.

---
