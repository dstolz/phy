# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

`AGENTS.md` (imported above) is the authority on issue triage, the checks to run before handing
off a change, and the regression-test and changelog rules. This file adds the commands and the
architecture behind them.

## Environment

- `uv sync --dev` creates `.venv`. `pyproject.toml` pins uv `>=0.11.8,<0.13`
  (`[tool.uv] required-version`); an older uv refuses every `uv run`. CI uses uv 0.11.31 and adds
  the extras `recluster`, `classifier`, `labdb` and `claude`.
- Python 3.10–3.12, PyQt5 5.15 only.
- phylib (cortex-lab/phylib) is a separate package: data loading (`phylib.io.model.TemplateModel`,
  trace readers), the event bus, `Bunch`, mock data and shared pytest fixtures. Bugs often span
  both repositories. Some features need unreleased phylib; see
  `docs/installation.md#reproduce-the-ci-test-environment`. After installing a phylib override, use
  `uv run --no-sync` (and `make ... UV_RUN="uv run --no-sync"`) so the next sync does not revert it.

## Commands

The Makefile only wraps `uv run`. Where `make` is not installed (Windows shells), run the recipe
directly. The checked paths are `phy scripts/diagnose_graphics.py scripts/tests`.

| Task | make | Without make |
|---|---|---|
| Lint | `make lint` | `uv run ruff check phy scripts/diagnose_graphics.py scripts/tests` |
| Format check / apply | `make format-check` / `make format` | `uv run ruff format [--check] <same paths>` |
| Tests outside `phy/apps` (runs lint + format-check first) | `make test` | `uv run pytest phy scripts/tests --ignore=phy/apps/` |
| App tests | `make test-apps` | `uv run pytest phy/apps/` |
| Both | `make test-full` | |
| Regenerate and verify docs | `make doc-check` | see [Documentation](#documentation) |
| Package | `uv build` | |
| CI sections | `make ci SECTIONS="lint docs"` | `python tools/ci.py --sections lint docs` (`--list`, `changed`, `all`) |

- One test: `uv run pytest phy/cluster/tests/test_supervisor.py::test_task_logger_delegates_merge_follow_up --no-cov`.
  `addopts` always adds `--cov=phy`; `--no-cov` keeps focused runs fast and quiet.
- `--repeat N` (defined in `phy/conftest.py`) runs each selected test N times, for timing-dependent
  GUI failures.
- `-n 4 --dist loadgroup` (pytest-xdist) runs tests in parallel. No other `--dist` keeps the
  `TestCase` classes, whose tests depend on each other, in one process. Set `OMP_NUM_THREADS=1` too:
  scikit-learn's own threads otherwise make the classifier tests several times slower.
- Run the GUI: `uv run phy template-gui path/to/params.py`. `--debug` gives verbose logging,
  `--pdb` a post-mortem debugger, `--prof`/`--lprof` profiling. `uv run phy template-describe params.py`
  checks a dataset without opening a window.
- Ruff: line length 99, single quotes.

Test environment:

- `phy/conftest.py` sets `QT_QPA_PLATFORM=offscreen` unless it is already set, so tests open no
  visible windows. Set it yourself (`windows`, `xcb`) to watch a run.
- On Windows run tests through `tools\Run-Tests.ps1`: `-Target test|apps|full` (the Makefile
  targets without lint), pytest paths and options after `--`, coverage off unless `-Coverage`.
  It runs on a hidden Windows desktop so no window reaches the user's screen, and `-Visible`
  (sets `QT_QPA_PLATFORM=windows`) is only for watching a run. It logs to
  `%LOCALAPPDATA%\phy\test_logs\`, passes pytest's exit code through, and exits 3 (a native dialog
  waits for a person: an `ACTION NEEDED` block names it) or 124 (timeout). A worktree has no
  `.venv`: pass `-Python <checkout>\.venv\Scripts\python.exe`. Call it in-session
  (`& tools\Run-Tests.ps1 ... -- -x`), not as `pwsh -File`, which does not accept `--`.
- On Windows, the `core` and `apps` sections of `tools/ci.py` do not use the hidden desktop: use
  `Run-Tests.ps1` for tests there.
- Tests under `phy/apps/` are sorted to run last. `phy/apps/kwik` is ignored by default because the
  `kwik` extra conflicts with the dev dependency group.
- Real-OpenGL tests in `scripts/tests/test_diagnose_graphics.py` are skipped unless
  `PHY_DIAGNOSTIC_GL_TESTS=1` (CI runs them on Linux under Xvfb).
- Controllers and views take `enable_threading`; tests pass `False` so selection updates run
  synchronously. `phy.gui.qt.mock_dialogs` stubs blocking dialogs.

## Architecture

Layers, bottom to top: `phy/plot` (OpenGL) → `phy/gui` (Qt shell) → `phy/cluster` (curation logic
and views) → `phy/apps` (controllers, CLI), with `phy/utils` shared.

- **`phy/plot`**: OpenGL drawing on a `QOpenGLWindow` (`BaseCanvas`), through a vendored copy of
  glumpy's `gloo` (`phy/plot/gloo`, excluded from coverage) and GLSL in `phy/plot/glsl`. A
  `BaseVisual` owns a shader program; `transform.py` composes transforms that run on CPU or in
  GLSL (`TransformChain`); `Grid`, `Boxed` and `Stacked` (`interact.py`) lay out subplots; `PanZoom`
  and `Lasso` handle interaction. Views use the `PlotCanvas` convenience API.
- **`phy/gui`**: `GUI` is a `QMainWindow` of dock widgets. `Actions`/`Snippets` provide menu items,
  shortcuts and typed `:` command snippets. `GUIState` persists layout and view state. `Table` is a
  native Qt model/view table that replaced the old web-based table in 2.1. `qt.py` has the
  `Worker`/`thread_pool`, `Debouncer` and `AsyncCaller` helpers.
- **`phy/cluster`**:
  - `Clustering` holds spike→cluster assignments and does merge, split and assign with its own undo
    stack. `ClusterMeta` (`_utils.py`) holds cluster labels such as `group`. Both emit `cluster`
    events carrying an `UpdateInfo`.
  - `Supervisor` (`supervisor.py`) ties them to the GUI: the `ClusterView` and `SimilarityView`
    tables, the curation actions, and the wizard (next/previous best cluster, similar clusters).
    Actions run through `TaskLogger`, a queue whose `_after_<action>` hooks choose the follow-up
    selection. `GlobalHistory` (`_history.py`) drives undo/redo and restores the selection context.
    `CurationSelectionController` (`_selection.py`) is the explicit selection model (normal vs merge
    mode), being migrated in alongside the older TaskLogger-derived selection.
  - Merge View and Merge Propositions (`_propositions.py`, `_proposition_view.py`,
    `phy/apps/_proposition_io.py`) are unreleased 2.2 work. Their specifications are in `design/`;
    start from `design/README.md`, where the workflow specification is the authority on behavior.
  - `cluster/views/`: one module per view. `ManualClusteringView` (`views/base.py`) owns a canvas,
    subscribes to `select`, loads data on a worker thread (`on_select_threaded`) and plots on the Qt
    thread; hidden docks defer their update until shown. Shared behavior comes from mixins:
    `BaseColorView`, `ScalingMixin`, `MarkerSizeMixin`, `LassoMixin` (lasso split),
    `BaseGlobalView`.
- **`phy/apps`**: `BaseController` (`apps/base.py`) builds everything for one dataset (model, cache,
  plugins, supervisor, spike selector), then `create_gui()`. Each GUI is a mixin composition:
  `TemplateController(WaveformMixin, FeatureMixin, TemplateMixin, TraceMixin, BaseController)`,
  the legacy `KwikController`, and the experimental trace GUI. Class attributes `_new_views`,
  `_state_params`, `_memcached` and `_cached` are concatenated across the MRO, and
  `view_creator` maps view names to `create_*_view` methods, so a mixin adds a view by extending
  them. The click CLI (`phycli`, console script `phy`) is in `apps/__init__.py`.
- **`phy/utils`**: plugin registry (`IPlugin` subclasses register on import and implement
  `attach_to_controller(controller)`; examples in `plugins/`), the traitlets config
  `~/.phy/phy_config.py`, and `Context`, the memory and disk cache for controller methods.

Contracts that span modules:

- **Model vs live state.** The model is the dataset as stored on disk and does not change during a
  session; live assignments and labels are in `supervisor.clustering` and `supervisor.cluster_meta`.
  Saving: `Supervisor.save()` emits `save_clustering` → `BaseController.on_save_clustering` →
  `model.save_spike_clusters` / `model.save_metadata`.
- **Event bus.** Components talk through phylib's process-global `connect`/`emit`/`unconnect`,
  filtered by `sender`. Main events: `select`, `cluster`, `controller_ready`, `gui_ready`,
  `view_attached`, `request_split`, `save_clustering`, `close`. Plugins hook the same events and are
  attached before the supervisor exists, so they also see setup events such as
  `request_cluster_metrics`. A
  handler that is not unconnected on close stays live into the next GUI or test; handlers added in
  `create_gui()` or `attach()` are unconnected in `on_close`, and new ones must be too.
- **State and cache locations.** Global per-GUI state: `~/.phy/<GUIName>/state.json`. Dataset-local
  state and cache: `<dataset>/.phy/`. Defaults: `phy/apps/<gui>/static/state.json`. Views list
  persisted attributes in `state_attrs` and `local_state_attrs`.
- **Bounded work.** Views show sampled spikes (`n_spikes_*` controller attributes,
  `_allocate_spike_counts`, phylib's `SpikeSelector`), keeping interactive updates bounded on large
  recordings.

## Documentation

`make doc-check` regenerates checked-in files, then fails on any diff in `docs/` or
`plugins/README.md`:

- `tools/api.py` writes `docs/api.md` from public docstrings.
- `tools/extract_shortcuts.py` rewrites the shortcut and snippet tables in `docs/*.md` from each
  class's `default_shortcuts` and `default_snippets`.
- `tools/plugins_doc.py` copies `plugins/*.py` into the code blocks of `docs/plugins.md` and
  rebuilds `plugins/README.md`.
- `tools/check_docs.py` checks local links and anchors, the documented spike-sampling defaults,
  and that the development version matches across `pyproject.toml`, `phy/__init__.py` and the
  changelog.

The `docs/` Markdown is read in the repository; this fork builds no documentation site (no MkDocs
or Read the Docs configuration).

So a changed public docstring, default shortcut or example plugin means committing regenerated
docs. Without make: `uv run python tools/api.py`, `uv run python tools/extract_shortcuts.py`,
`uv run python tools/plugins_doc.py`, `uv run python tools/check_docs.py`, then
`git diff --exit-code -- docs/ plugins/README.md`.

User-visible changes go in `docs/changelog.md`; the root `CHANGELOG.md` only points there.
`CONTRIBUTE.md` (Anaconda, flake8, a `dev` branch) and `deprecated/` predate the uv workflow;
follow `AGENTS.md` instead.
