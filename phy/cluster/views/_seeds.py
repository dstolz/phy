"""k-means seeds that the user places in the subplots of the Feature View to split clusters."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
from functools import partial
from html import escape

import numpy as np
from phylib.utils import Bunch, connect, emit, unconnect

from phy.gui.qt import QKeySequence, Qt
from phy.plot.visuals import ScatterVisual
from phy.utils.color import selected_cluster_color

from .._seeded_clustering import nearest_centers, refine_centers, seed_center
from .._separability import select_shared_channels
from .._unit_preview import color_mark

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Seeds
# -----------------------------------------------------------------------------

_NO_SPIKES = np.array([], dtype=np.int64)
_PLACE_ACTION = 'Place k-means seeds'
_REFINE_ACTION = 'Refine seeds with k-means'
_CLEAR_ACTION = 'Clear k-means seeds'
_PREVIEW_ACTION = 'Preview the split in the other views'


def _features_on_channels(bunch, channel_ids):
    """Return the features of a Bunch of the Feature View on some channels, an array `(n_spikes,
    n_channels, n_pcs)` with NaN where a spike has no features."""
    data = np.asarray(bunch.data, dtype=np.float64)
    out = np.full((data.shape[0], len(channel_ids), data.shape[2]), np.nan)
    columns = {int(c): i for i, c in enumerate(bunch.channel_ids)}
    missing = bunch.get('missing', None)
    for k, channel_id in enumerate(channel_ids):
        column = columns.get(int(channel_id))
        if column is None:
            continue
        out[:, k] = data[:, column]
        if missing is not None:
            out[np.asarray(missing)[:, column], k] = np.nan
    return out


def groups_legend(colors, counts, rich=False):
    """Return the number of spikes of every group for a status bar, each next to a mark in the color
    of the group if `rich` is True."""
    if not rich:
        return ' + '.join(f'{n:,}' for n in counts)
    return '&nbsp; '.join(f'{color_mark(c)}{n:,}' for c, n in zip(colors, counts))


class SeededSplitMixin:
    """Split the selected clusters into groups around seeds, for the Feature View.

    `Shift+click` in a subplot, or a click while the button to place seeds is checked, places a
    seed: the median, in all the dimensions, of the displayed spikes of the selected clusters
    nearest to the click. The right button removes the nearest seed instead.

    From the second seed, the spikes are divided into one group per seed, using all the principal
    components on the channels that the selected clusters share, not only those of a subplot. The
    view draws each group in the color of its seed. With `refine_seeds`, the groups are those of the
    k-means algorithm started from the seeds. Otherwise, the seeds do not move and every spike goes
    to the nearest one.

    The seeds are a split selection (see `SplitSelectionMixin`): the split action (`K`) makes one
    new cluster per group, from every spike of the selected clusters. The centers of the groups are
    those found with the displayed spikes, so a displayed spike goes to the cluster of the group in
    which it is drawn.

    The other views show the clusters that the split would make (see `UnitPreview`), unless the user
    unchecks `preview_split`, to compare them with the selected clusters. For this, the view emits
    `split_groups_changed(view, groups)` when the groups change. `groups` is None when there are none,
    or a Bunch with `cluster_ids`, the clusters that are divided, `color_indices` and `counts`, the
    color slot and the number of displayed spikes of every group, `key`, which is the same for the
    same groups, and `get_labels(spike_ids)`, which returns the group of any spikes and may be called
    on another thread.

    A seed is stored as the spikes it was made of, so that it stays valid when the displayed
    channels or the scaling change. The seeds are removed when other clusters are selected.

    The view implements `_seed_subplot_points()` and `_draw_seed_groups()`, keeps the features that
    it displays in `_displayed_features`, and calls `_update_seed_groups()` and `_draw_seeds()`
    when it plots them.

    """

    # Whether the groups are those of k-means started from the seeds, or else of the nearest seed.
    refine_seeds = True
    # As many as the clusters that the Feature View can show after the split.
    max_seeds = 8
    # A seed is the median of this many displayed spikes, or of 5% of them if that is fewer.
    n_spikes_seed = 30
    # The groups are computed on this many channels at most, those that the most spikes have.
    max_seed_channels = 8
    seed_marker_size = 6
    # A click does not place a seed if the mouse moved by more pixels: it is a quick pan or zoom.
    max_seed_click_distance = 5

    # Whether the other views show the clusters that the split would make.
    preview_split = True
    # The seeds are placed on the selected clusters: this view keeps showing them.
    shows_unit_preview = False

    # The displayed features of the selected clusters, one Bunch per cluster.
    _displayed_features = ()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_attrs += ('refine_seeds', 'preview_split')
        # One Bunch per seed, with `spike_ids` and `color_index`.
        self._seeds = []
        # The clusters selected when the seeds were placed.
        self._seed_cluster_ids = frozenset()
        # The features that the groups are computed on, None until needed.
        self._seed_data = None
        # The groups, from the second seed.
        self._seed_groups = None
        # Whether the other views have groups to draw.
        self._seed_groups_sent = False
        # Whether a click without `Shift` places a seed.
        self._placing_seeds = False
        # The last message that told what to do next.
        self._seed_help = ''

    def _create_seed_visual(self):
        self.seed_visual = ScatterVisual(marker='diamond')
        self.seed_visual.hide()
        self.canvas.add_visual(self.seed_visual)

    # Hooks
    # -------------------------------------------------------------------------

    def _seed_subplot_points(self, box=None):
        """Return the displayed points of the selected clusters in one or every subplot, as
        Bunches `box, pos, data_bounds, spike_ids, cluster_id`. To override."""
        return []

    def _draw_seed_groups(self):
        """Draw the displayed spikes again, in the colors of their groups. To override."""

    # Seeds
    # -------------------------------------------------------------------------

    @property
    def n_seeds(self):
        """Number of seeds placed in the view."""
        return len(self._seeds)

    def add_seed(self, box, pos):
        """Place a seed in a subplot, at a position between -1 and 1 along both axes."""
        if not self.cluster_ids or not len(self._displayed_features):
            return
        if len(self._seeds) >= self.max_seeds:
            self._show_seed_message(f'At most {self.max_seeds} seeds can be placed.')
            return
        spike_ids = self._spikes_near(box, pos)
        if not len(spike_ids):
            self._show_seed_message('No spike of the selected clusters to place a seed here.')
            return
        if any(np.array_equal(seed.spike_ids, spike_ids) for seed in self._seeds):
            self._show_seed_message(
                'There is already a seed here: zoom in to place seeds closer together.'
            )
            return
        if not self._seeds:
            self._seed_cluster_ids = frozenset(self.cluster_ids)
            # The seeds replace the lasso of this view, and the split selections of the others.
            self.canvas.lasso.clear()
            self.activate_split_selection()
        used = {seed.color_index for seed in self._seeds}
        color_index = min(set(range(self.max_seeds)) - used)
        self._seeds.append(Bunch(spike_ids=spike_ids, color_index=color_index))
        # The new clusters take their colors in the order of the seeds: those of the groups.
        self._seeds.sort(key=lambda seed: seed.color_index)
        self._on_seeds_changed()
        # The seed is dropped if the clusters cannot be divided, and a message tells why.
        if self._seeds:
            self._show_seed_help()

    def remove_seed(self, box, pos):
        """Remove the seed nearest to a position in a subplot."""
        points = [p for p in self._seed_positions() if p.box == tuple(box)]
        if not points:
            return
        distances = [self._seed_distances(p.pos[np.newaxis], pos)[0] for p in points]
        seed = points[int(np.argmin(distances))].seed
        self._seeds = [s for s in self._seeds if s is not seed]
        self._on_seeds_changed()
        self._show_seed_help()

    def clear_seeds(self):
        """Remove all the seeds."""
        if not self._seeds:
            return
        self._seeds = []
        self._on_seeds_changed()
        # Do not leave a message about seeds that are gone.
        if self.gui is not None and self.gui.status_message == self._seed_help:
            self._show_seed_help()

    def toggle_place_seeds(self, checked):
        """Place a k-means seed with every click on the plots, and remove the nearest one with a
        right click. The split action then makes one cluster per seed. Shift+click does the same at
        any time."""
        self._placing_seeds = bool(checked)
        if checked:
            self.canvas.setCursor(Qt.CrossCursor)
            if len(self._seeds) < 2:
                self._show_seed_help()
        else:
            self.canvas.unsetCursor()

    def _stop_placing_seeds(self):
        if self._placing_seeds:
            self.toggle_place_seeds(False)
            action = self.actions.get(_PLACE_ACTION)
            if action is not None:
                action.setChecked(False)

    def toggle_refine_seeds(self, checked):
        """Adjust the groups with the k-means algorithm, which starts from the seeds, or put every
        spike in the group of the nearest seed."""
        self.refine_seeds = bool(checked)
        if self._seeds:
            self._on_seeds_changed()

    def toggle_preview_split(self, checked):
        """Show the clusters that the seeds would make in the other views, or the selected clusters,
        to compare them."""
        self.preview_split = bool(checked)
        self._send_seed_groups()

    def _seed_distances(self, points, pos):
        """Return the squared distances on the screen between points and a position of a
        subplot."""
        width, height = self.canvas.get_size()
        scale = np.array([width / self.n_cols, height / self.n_rows])
        return (((np.asarray(points) - np.asarray(pos, dtype=np.float64)) * scale) ** 2).sum(
            axis=1
        )

    def _spikes_near(self, box, pos):
        """Return the displayed spikes of the selected clusters nearest to a position."""
        spike_ids, distances = [], []
        for p in self._seed_subplot_points(tuple(box)):
            shown = np.isfinite(p.pos).all(axis=1)
            spike_ids.append(np.asarray(p.spike_ids)[shown])
            distances.append(self._seed_distances(p.pos[shown], np.ravel(pos)[:2]))
        if not spike_ids:
            return _NO_SPIKES
        spike_ids, distances = np.concatenate(spike_ids), np.concatenate(distances)
        # A small cluster would not have 30 spikes around the click.
        n = min(self.n_spikes_seed, max(5, len(spike_ids) // 20))
        return np.sort(spike_ids[np.argsort(distances, kind='stable')[:n]])

    def _seed_positions(self):
        """Return where to draw every seed in every subplot: the median position of its spikes, as
        Bunches `seed, box, pos`."""
        rows = {}
        found = {}
        for p in self._seed_subplot_points():
            for k, seed in enumerate(self._seeds):
                # Every subplot shows the same spikes of a cluster.
                key = (k, p.cluster_id)
                if key not in rows:
                    rows[key] = np.isin(p.spike_ids, seed.spike_ids)
                pos = p.pos[rows[key]]
                found.setdefault((k, p.box), []).append(pos[np.isfinite(pos).all(axis=1)])
        out = []
        for (k, box), positions in found.items():
            positions = np.concatenate(positions)
            if len(positions):
                pos = np.median(positions, axis=0)
                out.append(Bunch(seed=self._seeds[k], box=box, pos=pos))
        return out

    # Groups
    # -------------------------------------------------------------------------

    def _load_seed_data(self):
        """Gather the displayed features on the channels that the selected clusters share."""
        bunchs = [b for b in self._displayed_features if b.get('spike_ids', None) is not None]
        if not bunchs or self.channel_ids is None or not len(self.channel_ids):
            return None
        channel_ids = np.asarray(self.channel_ids, dtype=np.int64)
        features = [_features_on_channels(b, channel_ids) for b in bunchs]
        shared = select_shared_channels(features, max_channels=self.max_seed_channels)
        if not len(shared):
            return None
        return Bunch(
            channel_ids=channel_ids[shared],
            x=np.concatenate([f[:, shared].reshape((len(f), -1)) for f in features]),
            spike_ids=np.concatenate([b.spike_ids for b in bunchs]),
        )

    def _update_seed_groups(self, new_data=False):
        """Divide the displayed spikes into groups around the seeds."""
        self._seed_groups = None
        if new_data:
            self._seed_data = None
        if not self._seeds:
            return
        if self._seed_data is None:
            self._seed_data = self._load_seed_data()
        data = self._seed_data
        if data is None:
            self._seeds = []
            self._show_seed_message(
                'The selected clusters have no features on the same channels: select clusters that '
                'are closer to each other.'
            )
            return
        rows = [np.isin(data.spike_ids, seed.spike_ids) for seed in self._seeds]
        # The spikes of a seed may no longer be displayed.
        self._seeds = [seed for seed, r in zip(self._seeds, rows) if r.any()]
        rows = [r for r in rows if r.any()]
        if len(self._seeds) < 2:
            return
        centers = np.array([seed_center(data.x, r) for r in rows])
        if self.refine_seeds:
            centers = refine_centers(data.x, centers)
        labels = nearest_centers(data.x, centers)
        order = np.argsort(data.spike_ids, kind='stable')
        self._seed_groups = Bunch(
            channel_ids=data.channel_ids,
            centers=centers,
            spike_ids=data.spike_ids[order],
            labels=labels[order],
            counts=np.bincount(labels[labels >= 0], minlength=len(centers)),
            # The spikes without features on these channels, which stay out of the groups.
            n_missing=np.count_nonzero(labels < 0),
        )

    def _seed_labels(self, spike_ids):
        """Return the group of displayed spikes, -1 for the spikes without features."""
        groups = self._seed_groups
        return groups.labels[np.searchsorted(groups.spike_ids, spike_ids)]

    def _find_seed_groups(self, groups, spike_ids):
        """Return the group of any spikes: the index of a seed, or -1 for a spike without features
        on the channels of the groups. These are the groups that the split action makes. Return None
        if the features of the spikes that this view does not display are not available."""
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        index = np.searchsorted(groups.spike_ids, spike_ids)
        index = np.minimum(index, len(groups.spike_ids) - 1)
        shown = groups.spike_ids[index] == spike_ids
        labels = np.where(shown, groups.labels[index], -1)
        if not shown.all():
            others = spike_ids[~shown]
            x = None
            if self.spike_features is not None:
                x = self.spike_features(others, [int(c) for c in groups.channel_ids])
            if x is None:
                return None
            x = np.asarray(x, dtype=np.float64).reshape((len(others), -1))
            labels[~shown] = nearest_centers(x, groups.centers)
        return labels

    def _send_seed_groups(self):
        """Let the other views of the GUI show the clusters that the split would make, or stop
        showing them."""
        groups = self._seed_groups if self.preview_split else None
        if self.gui is None or (groups is None and not self._seed_groups_sent):
            return
        self._seed_groups_sent = groups is not None
        if groups is not None:
            color_indices = [seed.color_index for seed in self._seeds]
            groups = Bunch(
                cluster_ids=self._seed_cluster_ids,
                color_indices=color_indices,
                counts=groups.counts,
                key=(
                    self._seed_cluster_ids,
                    tuple(color_indices),
                    groups.channel_ids.tobytes(),
                    groups.centers.tobytes(),
                    groups.spike_ids.tobytes(),
                ),
                # Not the current groups, which may change while another thread uses these.
                get_labels=partial(self._find_seed_groups, groups),
            )
        emit('split_groups_changed', self, groups=groups)

    def _on_seeds_changed(self):
        self._update_seed_groups()
        self._draw_seed_groups()
        self._draw_seeds()
        self.canvas.update()
        self.update_status()
        self._send_seed_groups()

    def _draw_seeds(self):
        """Draw the seeds in every subplot, over the spikes."""
        self._update_seed_actions()
        visual = self.seed_visual
        positions = self._seed_positions() if self._seeds else []
        if not positions:
            visual.hide()
            return
        visual.reset_batch()
        for p in positions:
            color = selected_cluster_color(p.seed.color_index, 1.0)
            # A white edge inside a black one shows on spikes of any color.
            for size, c in ((4, (0.0, 0.0, 0.0, 1.0)), (2, (1.0, 1.0, 1.0, 1.0)), (0, color)):
                visual.add_batch_data(
                    pos=p.pos[np.newaxis],
                    color=c,
                    size=self.seed_marker_size + size,
                    data_bounds=None,
                    box_index=p.box,
                )
        self.canvas.update_visual(visual)
        visual.show()

    # Split
    # -------------------------------------------------------------------------

    def _show_seed_message(self, message):
        logger.info(message)
        if self.gui is not None:
            self.gui.status_message = message

    def _split_key(self):
        """The keyboard shortcut of the split action, as the user sees it."""
        for actions in getattr(self.gui, 'actions', ()):
            action = actions.get('split')
            if action is not None and not action.shortcut().isEmpty():
                return action.shortcut().toString(QKeySequence.NativeText)
        return 'K'

    def _show_seed_help(self):
        """Tell what to do next in the status bar of the GUI."""
        groups = self._seed_groups
        if not self._seeds:
            message = 'Click on a group of spikes in any plot to place a seed there.'
            if not self._placing_seeds:
                message = ''
        elif groups is None:
            message = 'Now place a seed on every other group of spikes: they get the color of their seed.'
        else:
            n = np.count_nonzero(groups.counts)
            what = 'cluster' if len(self.cluster_ids) == 1 else 'clusters'
            click = 'Right-click' if self._placing_seeds else 'Shift+right-click'
            message = (
                f'Press {self._split_key()} to split the selected {what} into {n} clusters, one per '
                f'color. {click} on a seed to remove it.'
            )
            if groups.n_missing:
                message += (
                    ' The spikes without features on these channels are left in a cluster of '
                    'their own.'
                )
        self._seed_help = message
        if self.gui is not None:
            self.gui.status_message = message

    def _seed_status(self, rich=False):
        """Describe the groups in the status bar of the view: how many displayed spikes have the
        color of every seed, with these colors if `rich` is True."""
        if not self._seeds:
            return ''
        colors = [selected_cluster_color(seed.color_index) for seed in self._seeds]
        groups = self._seed_groups
        if groups is None:
            return f'{color_mark(colors[0]) if rich else ""}1 seed, place at least 2'
        method = 'k-means' if self.refine_seeds else 'nearest seed'
        status = f'{method}: {groups_legend(colors, groups.counts, rich=rich)} spikes shown'
        if groups.n_missing:
            status += f', {groups.n_missing:,} without features'
        return status

    def update_status(self):
        """Show the status of the view, with the colors of the groups around the seeds."""
        if not self._seeds or not hasattr(self, 'dock'):
            return super().update_status()
        rest = f'{self.status} {self.ex_status}'.strip()
        self.dock.set_status(
            f'{self._seed_status()}; {rest}',
            rich_text=f'{self._seed_status(rich=True)} &nbsp; {escape(rest)}',
        )

    def _split_with_seeds(self):
        """Return every spike of the selected clusters with its group, or no spike."""
        groups = self._seed_groups
        # The view is not updated while it is hidden: these may no longer be its clusters.
        if frozenset(self.cluster_ids or ()) != self._seed_cluster_ids:
            self.clear_seeds()
            return _NO_SPIKES
        if groups is None:
            self._show_seed_message('Place at least 2 seeds to split the selected clusters.')
            return _NO_SPIKES
        spike_ids, labels = [], []
        for cluster_id in self.cluster_ids:
            bunch = self.features(cluster_id, channel_ids=groups.channel_ids, load_all=True)
            if not bunch:
                continue
            x = _features_on_channels(bunch, groups.channel_ids)
            spike_ids.append(np.asarray(bunch.spike_ids, dtype=np.int64))
            labels.append(nearest_centers(x.reshape((len(x), -1)), groups.centers))
        spike_ids, labels = np.concatenate(spike_ids), np.concatenate(labels)
        # The spikes without features stay together, like those outside a lasso.
        spike_ids, labels = spike_ids[labels >= 0], labels[labels >= 0]
        if len(np.unique(labels)) < 2:
            self._show_seed_message('All the spikes are in the group of one seed: no split.')
            return _NO_SPIKES
        return Bunch(
            spike_ids=spike_ids, spike_clusters_rel=np.unique(labels, return_inverse=True)[1]
        )

    # View
    # -------------------------------------------------------------------------

    def _has_split_selection(self):
        return bool(self._seeds) or super()._has_split_selection()

    def clear_split_selection(self):
        """Clear the lasso and the seeds of this view."""
        super().clear_split_selection()
        self.clear_seeds()

    def _on_own_lasso_changed(self):
        # A new lasso replaces the seeds.
        if self.canvas.lasso.count:
            self._stop_placing_seeds()
            self.clear_seeds()
        super()._on_own_lasso_changed()

    def on_select(self, cluster_ids=None, **kwargs):
        # The seeds belong to the spikes of the clusters that they were placed on.
        if frozenset(cluster_ids or ()) != self._seed_cluster_ids:
            self.clear_seeds()
        return super().on_select(cluster_ids=cluster_ids, **kwargs)

    def on_mouse_click(self, e):
        """Place a seed with shift+click, or remove the nearest one with shift+right click. `Shift`
        is not needed while the button to place seeds is checked."""
        modifiers = tuple(e.modifiers)
        if modifiers != ('Shift',) and not (self._placing_seeds and not modifiers):
            return
        pressed = self.canvas._mouse_press_position
        if pressed is not None:
            distance = np.abs(np.subtract(e.pos, pressed)).max()
            if distance > self.max_seed_click_distance:
                return
        box, pos = self.canvas.grid.box_map(e.pos)
        box, pos = tuple(int(k) for k in box), np.ravel(pos)[:2]
        if e.button == 'Left':
            self.add_seed(box, pos)
        elif e.button == 'Right':
            self.remove_seed(box, pos)

    def _update_seed_actions(self):
        """There is nothing to clear without seeds."""
        actions = getattr(self, 'actions', None)
        if actions is not None and actions.get(_CLEAR_ACTION) is not None:
            (actions.enable if self._seeds else actions.disable)(_CLEAR_ACTION)

    def _add_seed_actions(self):
        # First in the button bar: the last buttons do not fit in a narrow view.
        add = partial(self.actions.add, button_order=-1)
        add(
            self.toggle_place_seeds,
            name=_PLACE_ACTION,
            alias='place_seeds',
            checkable=True,
            checked=self._placing_seeds,
            show_shortcut=False,
            icon='f140+f067',
            tooltip='Click on groups of spikes to split them apart (k-means seeds; Shift+click '
            'works at any time)',
        )
        add(
            self.clear_seeds,
            name=_CLEAR_ACTION,
            alias='clear_seeds',
            show_shortcut=False,
            icon='f140+f00d',
            tooltip='Remove all the k-means seeds (Esc)',
        )
        add(
            self.toggle_refine_seeds,
            name=_REFINE_ACTION,
            alias='refine_seeds',
            checkable=True,
            checked=self.refine_seeds,
            show_shortcut=False,
            icon='f140+f0d0',
            tooltip='On: k-means adjusts the groups, starting from the seeds. Off: every spike '
            'joins the nearest seed',
        )
        add(
            self.toggle_preview_split,
            name=_PREVIEW_ACTION,
            alias='preview_split',
            checkable=True,
            checked=self.preview_split,
            show_shortcut=False,
            icon='f140+f06e',
            tooltip='On: the other views show the clusters that the seeds would make. Off: they show '
            'the selected clusters',
        )
        self._update_seed_actions()
        self.actions.add_mouse_gesture(
            'add_seed',
            'shift+left click',
            'Place a k-means seed. From the second seed, the spikes of the selected clusters are '
            'divided into one group per seed, and the split action (K by default) makes a cluster '
            'of each group.',
        )
        self.actions.add_mouse_gesture(
            'remove_seed', 'shift+right click', 'Remove the k-means seed nearest to the click.'
        )

    def attach(self, gui):
        super().attach(gui)

        @connect(event='cluster')
        def on_cluster(sender, up):
            # A hidden view is not told of the new selection: forget the seeds of old clusters.
            if self._seeds and self._seed_cluster_ids.intersection(up.deleted or ()):
                self.clear_seeds()

        @connect(event='close_view', sender=self)
        def on_close_view(view, gui):
            self._seed_groups = None
            self._send_seed_groups()
            unconnect(on_cluster)
            unconnect(on_close_view)
