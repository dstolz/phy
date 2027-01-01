"""Feature view."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
import re

import numpy as np
from phylib.utils import Bunch, emit

from phy.plot.transform import Range
from phy.plot.visuals import LineVisual, ScatterVisual, TextVisual
from phy.utils.color import selected_cluster_color

from .._joint_pcs import fit_joint_pcs
from ._hover import HoverSpikeMixin, HoverViewMixin
from ._seeds import SeededSplitMixin, _features_on_channels
from .base import ManualClusteringView, MarkerSizeMixin, ScalingMixin, SplitSelectionMixin

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Feature view
# -----------------------------------------------------------------------------


def _get_default_grid():
    """In the grid specification, 0 corresponds to the best channel, 1
    to the second best, and so on. A, B, C refer to the PC components."""
    s = """
    time,0A 1A,0A   0B,0A   1B,0A
    0A,1A   time,1A 0B,1A   1B,1A
    0A,0B   1A,0B   time,0B 1B,0B
    0A,1B   1A,1B   0B,1B   time,1B
    """.strip()
    return [[_ for _ in re.split(' +', line.strip())] for line in s.splitlines()]


# The dimensions of the grid of the joint principal components.
_JOINT_DIMS = ('J1', 'J2', 'J3', 'J4')
_JOINT_ACTION = 'Joint PCs of several channels'


def _get_joint_grid():
    """The grid of the joint principal components, with time on the diagonal like the default grid.
    J1, J2... refer to the joint components."""
    return [[f'{"time" if x == y else x},{y}' for x in _JOINT_DIMS] for y in _JOINT_DIMS]


def _get_point_color(clu_idx=None):
    color = selected_cluster_color(clu_idx, 0.5) if clu_idx is not None else (0.5,) * 4
    assert len(color) == 4
    return color


def _get_point_masks(masks=None, clu_idx=None):
    masks = masks if masks is not None else 1.0
    # NOTE: we add the cluster relative index for the computation of the depth on the GPU.
    return masks * 0.99999 + (clu_idx or 0)


def _get_masks_max(px, py):
    mx = px.get('masks', None)
    my = py.get('masks', None)
    if mx is None or my is None:
        return None
    return np.maximum(mx, my)


def _uniq(seq):
    seen = set()
    seen_add = seen.add
    return [x for x in seq if not (x in seen or seen_add(x))]


class FeatureView(
    HoverViewMixin,
    HoverSpikeMixin,
    MarkerSizeMixin,
    ScalingMixin,
    SeededSplitMixin,
    SplitSelectionMixin,
    ManualClusteringView,
):
    """This view displays a 4x4 subplot matrix with different projections of the principal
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

    Constructor
    -----------

    features : function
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

    attributes : dict
        Maps an attribute name to a 1D array with `n_spikes` numbers (for example, spike times).
    spike_features : function
        Optional function `(spike_ids, channel_ids) => array (n_spikes, n_channels,
        n_features)`, the features of any spikes as `features` gives them, with NaN for the
        spikes without features, or None.
    spike_attributes : dict
        Optional, maps an attribute name to a function `spike_ids => array (n_spikes,)`, the
        values of the attribute for any spikes. It is needed when `attributes` and `features` may
        take different spikes of a cluster, for example at random.

    """

    # Do not show too many clusters.
    max_n_clusters = 8

    _default_position = 'right'
    cluster_ids = ()
    # Most spike sets whose positions in the subplot of the lasso are kept until the next plot,
    # see `spikes_in_lasso()`: one per other view previewing the lasso, and spares.
    _lasso_cache_size = 4

    # The spike under the mouse cursor, here or in another view, drawn in every subplot.
    hovered_spike_color = (1.0, 1.0, 1.0, 1.0)

    # Whether to disable automatic selection of channels.
    fixed_channels = False
    feature_scaling = 1.0

    # The joint principal components are found on this many channels at most.
    max_joint_channels = 8
    _joint_pcs = False
    # The displayed joint components: a Bunch with `cluster_ids`, the clusters that they were found
    # with, `channel_ids`, and `pcs`, a `JointPCs` instance, or None if there are none.
    _joint_fit = None
    # The largest displayed absolute value of every joint component.
    _joint_lims = (1.0,) * len(_JOINT_DIMS)

    default_shortcuts = {
        'change_marker_size': 'alt+wheel',
        'increase': 'ctrl++',
        'decrease': 'ctrl+-',
        'add_lasso_point': 'ctrl+click',
        'stop_lasso': 'ctrl+right click',
        'add_seed': 'shift+click',
        'remove_seed': 'shift+right click',
        'toggle_automatic_channel_selection': 'c',
    }

    def __init__(
        self, features=None, attributes=None, spike_features=None, spike_attributes=None, **kwargs
    ):
        super().__init__(**kwargs)
        self.state_attrs += ('fixed_channels', 'feature_scaling', 'joint_pcs')

        assert features
        self.features = features
        self.spike_features = spike_features
        self.spike_attributes = spike_attributes or {}
        # Positions of spikes in the subplot of the lasso, see `spikes_in_lasso()`.
        self._lasso_cache = {}
        self._lim = 1

        self.grid_dim = _get_default_grid()  # 2D array where every item a string like `0A,1B`
        # The grid to show without the joint components.
        self._channel_grid_dim = self.grid_dim
        self.n_rows, self.n_cols = np.array(self.grid_dim).shape
        self.canvas.set_layout('grid', shape=(self.n_rows, self.n_cols))
        self.canvas.enable_lasso()

        # Channels being shown.
        self.channel_ids = None

        # The points of the last plot, to find the spike under the mouse cursor: one Bunch per
        # subplot and cluster, with `box`, `x`, `y`, `data_bounds`, `spike_ids`, `color` and
        # `cluster_id`.
        self._hover_points = []

        # Attributes: extra features. This is a dictionary
        # {name: array}
        # where each array is a `(n_spikes,)` array.
        self.attributes = attributes or {}

        self.visual = ScatterVisual()
        # (cluster id, data) of every batch of points of the scatter visual.
        self._point_batches = []
        self.canvas.add_visual(self.visual)

        self.text_visual = TextVisual()
        self.canvas.add_visual(self.text_visual)

        self.line_visual = LineVisual()
        self.canvas.add_visual(self.line_visual)

        # The spikes of the split preview, drawn over the others.
        self.split_preview_visual = ScatterVisual()
        self.split_preview_visual.hide()
        self.canvas.add_visual(self.split_preview_visual)

        # The seeds of a split into several groups, see `SeededSplitMixin`.
        self._create_seed_visual()

        # The spike under the mouse cursor, here or in another view, drawn over everything
        # in every subplot. See `set_hovered_spike()`.
        self._linked_hover_spike_id = None
        self.hover_visual = ScatterVisual()
        self.hover_visual.hide()
        self.canvas.add_visual(self.hover_visual)

    def set_grid_dim(self, grid_dim):
        """Change the grid dim dynamically.

        Parameters
        ----------
        grid_dim : array-like (2D)
            `grid_dim[row, col]` is a string with two values separated by a comma. Each value
            is the relative channel id (0, 1, 2...) followed by the PC (A, B, C...). For example,
            `grid_dim[row, col] = 0B,1A`. Each value can also be an attribute name, for example
            `time`. For example, `grid_dim[row, col] = time,2C`.

        With `joint_pcs`, this grid is shown once the joint components are turned off.

        """
        self._channel_grid_dim = grid_dim
        self._update_grid_dim()

    def _update_grid_dim(self):
        """Show the grid of the joint components, or the one of the channels."""
        self.grid_dim = _get_joint_grid() if self.joint_pcs else self._channel_grid_dim
        self.n_rows, self.n_cols = np.array(self.grid_dim).shape
        self.canvas.grid.shape = (self.n_rows, self.n_cols)

    # Joint principal components
    # -------------------------------------------------------------------------

    @property
    def joint_pcs(self):
        """Whether the subplots show the joint principal components of several channels, instead of
        the principal components of single channels."""
        return self._joint_pcs

    @joint_pcs.setter
    def joint_pcs(self, value):
        value = bool(value)
        if value == self._joint_pcs:
            return
        self._joint_pcs = value
        self._joint_fit = None
        # The lasso was drawn on other dimensions.
        self.canvas.lasso.clear()
        self._update_grid_dim()
        actions = getattr(self, 'actions', None)
        action = actions.get(_JOINT_ACTION) if actions is not None else None
        if action is not None:
            action.setChecked(value)
        if self.cluster_ids:
            self.plot(fixed_channels=True)
            self.update_status()

    def toggle_joint_pcs(self, checked):
        """Show the principal components of several channels taken together, instead of those of
        single channels. They are found with the displayed spikes of the selected clusters."""
        self.joint_pcs = checked

    def _update_joint_fit(self, bunchs):
        """Find the joint components of the displayed features of the selected clusters, unless
        they are already known: they do not change with the scaling or the displayed channels."""
        cluster_ids = frozenset(self.cluster_ids)
        if self._joint_fit is not None and self._joint_fit.cluster_ids == cluster_ids:
            return
        features = [_features_on_channels(b, self.channel_ids) for b in bunchs]
        pcs = fit_joint_pcs(
            features, n_components=len(_JOINT_DIMS), max_channels=self.max_joint_channels
        )
        channel_ids = [] if pcs is None else [int(self.channel_ids[k]) for k in pcs.channels]
        self._joint_fit = Bunch(
            cluster_ids=cluster_ids,
            channel_ids=channel_ids,
            channel_labels=[self.channel_labels[c] for c in channel_ids],
            pcs=pcs,
            n_missing=0,
        )

    def _get_joint_bunch(self, cluster_id=None, load_all=False):
        """Return the joint components of the spikes of a cluster, or of the background spikes, in a
        Bunch with `scores`, an `(n_spikes, n_components)` array with NaN for the spikes without
        features on all the channels, and `spike_ids`."""
        fit = self._joint_fit
        channel_ids = fit.channel_ids or list(self.channel_ids)
        bunch = self.features(cluster_id, channel_ids=channel_ids, load_all=load_all)
        return self._project_joint_bunch(bunch, cluster_id=cluster_id)

    def _project_joint_bunch(self, bunch, cluster_id=None):
        """Return the joint components of spikes whose features are already loaded, like
        `_get_joint_bunch()`."""
        fit = self._joint_fit
        if not bunch:
            return Bunch()
        if fit.pcs is None:
            scores = np.full((len(bunch.data), len(_JOINT_DIMS)), np.nan)
        else:
            scores = fit.pcs.transform(_features_on_channels(bunch, fit.channel_ids))
        return Bunch(scores=scores, spike_ids=bunch.get('spike_ids', None), cluster_id=cluster_id)

    def _load_joint_channels(self, bunchs):
        """Return the features of the selected clusters on the channels of the joint components
        too, which the displayed channels may no longer include.

        `features()` may return other spikes of a cluster every time: the points and the groups
        around the seeds must both come from the Bunches returned here."""
        channel_ids = _uniq([*self.channel_ids, *self._joint_fit.channel_ids])
        out = []
        for bunch in bunchs:
            if not np.isin(self._joint_fit.channel_ids, bunch.channel_ids).all():
                cluster_id = bunch.cluster_id
                bunch = self.features(cluster_id, channel_ids=channel_ids)
                bunch.cluster_id = cluster_id
            out.append(bunch)
        return out

    def _update_joint_lims(self, bunchs):
        """Find the range of every joint component: the last ones vary much less than the first."""
        scores = np.concatenate([b.scores for b in bunchs if b])
        scores = np.abs(scores[np.isfinite(scores[:, 0])])
        lims = np.nan_to_num(scores.max(axis=0)) if len(scores) else np.zeros(len(_JOINT_DIMS))
        self._joint_lims = tuple(float(lim) if lim > 0 else 1.0 for lim in lims)
        self._joint_fit.n_missing = sum(np.isnan(b.scores[:, 0]).sum() for b in bunchs if b)

    # Internal methods
    # -------------------------------------------------------------------------

    def _iter_subplots(self):
        """Yield (i, j, dim)."""
        for i in range(self.n_rows):
            for j in range(self.n_cols):
                dim = self.grid_dim[i][j]
                dim_x, dim_y = dim.split(',')
                yield i, j, dim_x, dim_y

    def _get_axis_label(self, dim):
        """Return the channel label from a dimension, if applicable."""
        if str(dim[:-1]).isdecimal():
            n = len(self.channel_ids)
            channel_id = self.channel_ids[int(dim[:-1]) % n]
            return self.channel_labels[channel_id] + dim[-1]
        else:
            return dim

    def _get_channel_and_pc(self, dim):
        """Return the channel_id and PC of a dim."""
        if self.channel_ids is None:
            return
        assert dim not in self.attributes  # This is called only on PC data.
        s = 'ABCDEFGHIJ'
        # Channel relative index, typically just 0 or 1.
        c_rel = int(dim[:-1])
        # Get the channel_id from the currently-selected channels.
        channel_id = self.channel_ids[c_rel % len(self.channel_ids)]
        pc = s.index(dim[-1])
        return channel_id, pc

    def _get_axis_data(self, bunch, dim, cluster_id=None, load_all=None):
        """Extract the points from the data on a given dimension, NaN for the spikes without
        features on it.

        bunch is returned by the features() function.
        dim is the string specifying the dimensions to extract for the data.

        """
        if dim in self.attributes:
            attribute = self.attributes[dim](cluster_id, load_all=load_all)
            spike_ids = bunch.get('spike_ids', None)
            if not attribute or spike_ids is None:
                return attribute
            # The attribute may be that of other random spikes of the cluster than the features:
            # take its values for the same spikes, and only its limits from there.
            values = self._spike_axis_data(spike_ids, dim)
            if values is None:
                return attribute
            return Bunch(data=values, spike_ids=spike_ids, lim=attribute.get('lim', (0, 0)))
        if dim in _JOINT_DIMS:
            # The Bunch comes from `_get_joint_bunch()`.
            return Bunch(data=self.feature_scaling * bunch.scores[:, _JOINT_DIMS.index(dim)])
        masks = bunch.get('masks', None)
        channel_id, pc = self._get_channel_and_pc(dim)
        # Skip the plot if the channel id is not displayed.
        if channel_id not in bunch.channel_ids:  # pragma: no cover
            return Bunch(data=np.full((bunch.data.shape[0],), np.nan))
        # Get the column index of the current channel in data.
        c = list(bunch.channel_ids).index(channel_id)
        if masks is not None:
            masks = masks[:, c]
        data = self.feature_scaling * bunch.data[:, c, pc]
        missing = bunch.get('missing', None)
        if missing is not None:
            data = np.where(missing[:, c], np.nan, data)
        return Bunch(data=data, masks=masks)

    def _get_axis_bounds(self, dim, bunch):
        """Return the min/max of an axis."""
        if dim in self.attributes:
            # Attribute: specified lim, or compute the min/max.
            vmin, vmax = bunch.get('lim', (0, 0))
            assert vmin is not None
            assert vmax is not None
            return vmin, vmax
        lim = self._joint_lims[_JOINT_DIMS.index(dim)] if dim in _JOINT_DIMS else self._lim
        return (-lim, +lim)

    def _plot_points(self, bunch, clu_idx=None):
        if not bunch:
            return
        cluster_id = self.cluster_ids[clu_idx] if clu_idx is not None else None
        for i, j, dim_x, dim_y in self._iter_subplots():
            px = self._get_axis_data(bunch, dim_x, cluster_id=cluster_id)
            py = self._get_axis_data(bunch, dim_y, cluster_id=cluster_id)
            # Skip empty data.
            if px is None or py is None:  # pragma: no cover
                logger.warning('Skipping empty data for cluster %d.', cluster_id)
                return
            assert px.data.shape == py.data.shape
            xmin, xmax = self._get_axis_bounds(dim_x, px)
            ymin, ymax = self._get_axis_bounds(dim_y, py)
            assert xmin <= xmax
            assert ymin <= ymax
            data_bounds = (xmin, ymin, xmax, ymax)
            masks = _get_masks_max(px, py)
            color = _get_point_color(
                self.cluster_color_index(cluster_id, clu_idx) if cluster_id is not None else None
            )
            spike_ids = bunch.get('spike_ids', None)
            if spike_ids is not None and len(spike_ids) == len(px.data):
                self._hover_points.append(
                    Bunch(
                        box=(i, j),
                        x=px.data,
                        y=py.data,
                        data_bounds=data_bounds,
                        spike_ids=spike_ids,
                        color=color,
                        cluster_id=cluster_id,
                    )
                )
            # Prepare the batch visual with all subplots
            # for the selected cluster.
            # Do not draw the spikes that have no features on these channels.
            shown = np.isfinite(px.data) & np.isfinite(py.data)
            masks = _get_point_masks(clu_idx=clu_idx, masks=masks)
            batch = {
                'x': px.data[shown],
                'y': py.data[shown],
                'color': color,
                # Reduced marker size for background features
                'size': self._marker_size,
                'masks': masks[shown] if np.shape(masks) == shown.shape else masks,
                'data_bounds': data_bounds,
                'box_index': (i, j),
            }
            if shown.any():
                self._point_batches.append((cluster_id, batch))
            # Get the channel ids corresponding to the relative channel indices
            # specified in the dimensions. Channel 0 corresponds to the first
            # best channel for the selected cluster, and so on.
            label_x = self._get_axis_label(dim_x)
            label_y = self._get_axis_label(dim_y)
            # Add labels.
            self.text_visual.add_batch_data(
                pos=[1, 1],
                anchor=[-1, -1],
                text=label_y,
                data_bounds=None,
                box_index=(i, j),
            )
            self.text_visual.add_batch_data(
                pos=[0, -1.0],
                anchor=[0, 1],
                text=label_x,
                data_bounds=None,
                box_index=(i, j),
            )

    def _upload_points(self):
        """Send the plotted points to the GPU, the highlighted clusters drawn last."""
        self.visual.reset_batch()
        batches = self._point_batches if self._seed_groups is None else self._seed_group_batches()
        for cluster_id, batch in sorted(batches, key=lambda item: self._highlight_order(item[0])):
            color = self._highlight_color(cluster_id, batch['color'])
            self.visual.add_batch_data(**{**batch, 'color': color})
        self.canvas.update_visual(self.visual)

    def _update_cluster_highlight(self):
        if self._point_batches:
            self._upload_points()
            self.canvas.update()

    def _plot_axes(self):
        self.line_visual.reset_batch()
        for i, j, dim_x, dim_y in self._iter_subplots():
            self.line_visual.add_batch_data(
                pos=[[-1.0, 0.0, +1.0, 0.0], [0.0, -1.0, 0.0, +1.0]],
                color=(0.5, 0.5, 0.5, 0.5),
                box_index=(i, j),
                data_bounds=None,
            )
        self.canvas.update_visual(self.line_visual)

    def _get_lim(self, bunchs):
        if not bunchs:  # pragma: no cover
            return 1
        m, M = (
            min(bunch.data.min() for bunch in bunchs),
            max(bunch.data.max() for bunch in bunchs),
        )
        M = max(abs(m), abs(M))
        return M

    def _get_scaling_value(self):
        return self.feature_scaling

    def _set_scaling_value(self, value):
        self.feature_scaling = value
        self.plot(fixed_channels=True)

    # Public methods
    # -------------------------------------------------------------------------

    def clear_channels(self):
        """Reset the current channels."""
        self.channel_ids = None
        # The joint components are found again on the best channels.
        self._joint_fit = None
        self.plot()

    def get_clusters_data(self, fixed_channels=None, load_all=None):
        # Get the feature data.
        # Specify the channel ids if these are fixed, otherwise
        # choose the first cluster's best channels.
        c = self.channel_ids if fixed_channels else None
        bunchs = [self.features(cluster_id, channel_ids=c) for cluster_id in self.cluster_ids]
        # Label the bunches before dropping the empty ones, those of clusters without features.
        for cluster_id, bunch in zip(self.cluster_ids, bunchs):
            if bunch:
                bunch.cluster_id = cluster_id
        bunchs = [b for b in bunchs if b]
        if not bunchs:  # pragma: no cover
            return []

        # Choose the channels based on the first selected cluster.
        channel_ids = list(bunchs[0].get('channel_ids', [])) if bunchs else []
        common_channels = list(channel_ids)
        # Intersection (with order kept) of channels belonging to all clusters.
        for bunch in bunchs:
            common_channels = [c for c in bunch.get('channel_ids', []) if c in common_channels]
        # The selected channels will be (1) the channels common to all clusters, followed
        # by (2) remaining channels from the first cluster (excluding those already selected
        # in (1)).
        n = len(channel_ids)
        not_common_channels = [c for c in channel_ids if c not in common_channels]
        channel_ids = common_channels + not_common_channels[: n - len(common_channels)]
        assert len(channel_ids) > 0

        # Choose the channels automatically unless fixed_channels is set.
        if not fixed_channels or self.channel_ids is None:
            self.channel_ids = channel_ids
        assert len(self.channel_ids)

        # The best channels of the other clusters may not include the displayed channels: load
        # the features of these clusters on the displayed channels, as a split does.
        for k, bunch in enumerate(bunchs):
            if not np.isin(self.channel_ids, bunch.get('channel_ids', self.channel_ids)).all():
                cluster_id = bunch.cluster_id
                bunchs[k] = self.features(cluster_id, channel_ids=self.channel_ids)
                bunchs[k].cluster_id = cluster_id

        # Channel labels.
        self.channel_labels = {}
        for d in bunchs:
            chl = d.get('channel_labels', [f'{ch}' for ch in d.get('channel_ids', [])])
            self.channel_labels.update(
                {channel_id: chl[i] for i, channel_id in enumerate(d.get('channel_ids', []))}
            )

        return bunchs

    def plot(self, **kwargs):
        """Update the view with the selected clusters."""

        # Determine whether the channels should be fixed or not.
        added = kwargs.get('up', {}).get('added', None)
        # Fix the channels if the view updates after a cluster event
        # and there are new clusters.
        fixed_channels = self.fixed_channels or kwargs.get('fixed_channels') or added is not None

        # Get the clusters data.
        bunchs = self.get_clusters_data(fixed_channels=fixed_channels)
        bunchs = [b for b in bunchs if b]
        if not bunchs:
            return
        self._lim = self._get_lim(bunchs)

        # Get the background data, and the joint components.
        if self.joint_pcs:
            self._update_joint_fit(bunchs)
            bunchs = self._load_joint_channels(bunchs)
            displayed = [self._project_joint_bunch(b, cluster_id=b.cluster_id) for b in bunchs]
            self._update_joint_lims(displayed)
            background = self._get_joint_bunch()
        else:
            displayed = bunchs
            background = self.features(channel_ids=self.channel_ids)

        # Plot all features.
        self._plot_axes()

        # NOTE: the columns in bunch.data are ordered by decreasing quality
        # of the associated channels. The channels corresponding to each
        # column are given in bunch.channel_ids in the same order.

        # Plot points.
        self.visual.reset_batch()
        self.text_visual.reset_batch()
        self._hover_points = []
        self._point_batches = []

        self._plot_points(background)  # background spikes

        # Plot each cluster.
        # A selected cluster without features has no bunch: find the position of each one.
        for bunch, shown in zip(bunchs, displayed):
            clu_idx = list(self.cluster_ids).index(bunch.cluster_id)
            self._plot_points(shown, clu_idx=clu_idx)

        # The groups around the seeds, with the features on the displayed channels.
        self._displayed_features = bunchs
        self._update_seed_groups(new_data=True)

        # Upload the data on the GPU.
        self._upload_points()
        self.canvas.update_visual(self.text_visual)

        # The positions of spikes in the subplot of the lasso may have changed.
        self._lasso_cache.clear()
        self._replot_split_preview()
        self._draw_seeds()
        if self._seeds:
            self.update_status()
        self._send_seed_groups()
        self._update_hovered_spike_visual()
        self.canvas.update()

    def _on_plot_failed(self):
        super()._on_plot_failed()
        # The mouse must not find the spikes of the previous clusters.
        self._hover_points = []
        self._point_batches = []
        self._displayed_features = ()

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)

        self.actions.add(
            self.toggle_automatic_channel_selection,
            checked=not self.fixed_channels,
            checkable=True,
            icon='f0d0',
            tooltip='Choose the channels automatically for every selection',
        )
        self.actions.add(self.clear_channels, icon='f12d', tooltip='Go back to the best channels')
        self.actions.add(
            self.toggle_joint_pcs,
            name=_JOINT_ACTION,
            alias='joint_pcs',
            checkable=True,
            checked=self.joint_pcs,
            show_shortcut=False,
            icon='f5fd',
            tooltip='On: the plots show the principal components of several channels taken '
            'together. Off: those of single channels',
        )
        self.actions.separator()
        self._add_seed_actions()
        self.actions.separator()
        self._add_lasso_gestures()

    def toggle_automatic_channel_selection(self, checked):
        """Toggle the automatic selection of channels when the cluster selection changes."""
        self.fixed_channels = not checked

    @property
    def status(self):
        if self.channel_ids is None:  # pragma: no cover
            return ''
        if self.joint_pcs and self._joint_fit is not None:
            return self._joint_status()
        channel_labels = [self.channel_labels[ch] for ch in self.channel_ids[:2]]
        return f'channels: {", ".join(channel_labels)}'

    def _joint_status(self):
        """Describe the joint components: their channels, and what they do not show."""
        fit = self._joint_fit
        if fit.pcs is None:
            return 'joint PCs: none, too few spikes have features on the same channels'
        n = len(fit.channel_labels)
        variance = ', '.join(
            f'{dim} {ratio:.0%}'
            for dim, ratio in zip(_JOINT_DIMS, fit.pcs.variance_ratio)
            if np.isfinite(ratio)
        )
        status = (
            f'joint PCs of {n} channel{"s" if n != 1 else ""}: {", ".join(fit.channel_labels)}; '
            f'variance: {variance}'
        )
        if fit.n_missing:
            s = 's' if fit.n_missing != 1 else ''
            status += f'; {fit.n_missing:,} spike{s} without features on them'
        return status

    # Dimension selection
    # -------------------------------------------------------------------------

    def on_select_channel(self, sender=None, channel_id=None, key=None, button=None):
        """Respond to the click on a channel from another view, and update the
        relevant subplots."""
        channels = self.channel_ids
        if channels is None:
            return
        if len(channels) == 1:
            self.plot()
            return
        assert len(channels) >= 2
        # Get the axis from the pressed button (1, 2, etc.)
        if key is not None:
            d = np.clip(len(channels) - 1, 0, key - 1)
        else:
            d = 0 if button == 'Left' else 1
        # Change the first or second best channel.
        old = channels[d]
        # Avoid updating the view if the channel doesn't change.
        if channel_id == old:
            return
        channels[d] = channel_id
        # Ensure that the first two channels are different.
        if channels[1 - min(d, 1)] == channel_id:
            channels[1 - min(d, 1)] = old
        assert channels[0] != channels[1]
        # Remove duplicate channels.
        self.channel_ids = _uniq(channels)
        logger.debug('Choose channels %d and %d in feature view.', *channels[:2])
        # Fix the channels temporarily.
        self.plot(fixed_channels=True)
        self.update_status()

    def on_mouse_click(self, e):
        """Select a feature dimension by clicking on a box in the feature view, or place a seed."""
        super().on_mouse_click(e)
        b = e.button
        if 'Alt' in e.modifiers:
            # Get mouse position in NDC.
            (i, j), _ = self.canvas.grid.box_map(e.pos)
            dim = self.grid_dim[i][j]
            dim_x, dim_y = dim.split(',')
            if self.joint_pcs:
                # There is no channel to select.
                self._show_seed_message(
                    f'Turn off "{_JOINT_ACTION}" to select the feature of a channel.'
                )
                return
            dim = dim_x if b == 'Left' else dim_y
            other_dim = dim_y if b == 'Left' else dim_x
            if dim not in self.attributes:
                # When a regular (channel, PC) dimension is selected.
                channel_pc = self._get_channel_and_pc(dim)
                if channel_pc is None:
                    return
                channel_id, pc = channel_pc
                logger.debug(
                    'Click on feature dim %s, channel id %s, PC %s.',
                    dim,
                    channel_id,
                    pc,
                )
            else:
                # When the selected dimension is an attribute, e.g. "time".
                pc = None
                # Take the channel id in the other dimension.
                channel_pc = self._get_channel_and_pc(other_dim)
                channel_id = channel_pc[0] if channel_pc is not None else None
                logger.debug('Click on feature dim %s.', dim)
            emit('select_feature', self, dim=dim, channel_id=channel_id, pc=pc)

    def _hover_target(self, pos):
        """Return the spike nearest to a mouse position in the subplot under it, within its
        marker, or None.

        The spikes of the selected clusters are drawn over the background spikes, so they are
        found first.

        """
        if not self._hover_points:
            return None
        grid = self.canvas.grid
        ndc = np.asarray(self.canvas.window_to_ndc(pos), dtype=np.float64).ravel()[:2]
        box = tuple(int(k) for k in grid.get_closest_box(ndc))
        # Mouse position in the subplot coordinates, which go from -1 to 1 across its frame.
        # Positions in the margin between subplots are clipped, and so is a point there.
        # Unlike `box_map()`, this does not change the active subplot that the lasso uses.
        mouse = np.asarray(grid.imap(np.atleast_2d(ndc), box=box), dtype=np.float64)
        mouse = mouse.reshape((-1, 2))
        # The subplot transform is linear: two points give the canvas units per subplot unit.
        ref = np.asarray(grid.map(np.array([[0.0, 0.0], [0.25, 0.25]]), box=box))
        ref = ref.reshape((-1, 2))
        if len(mouse) != 1 or len(ref) != 2:
            return None
        mouse = mouse[0]
        scale = 4 * np.abs(ref[1] - ref[0]) * self._hover_pixel_scale()
        # The grid clips each subplot to its frame.
        extent = 1.0 / np.asarray(grid.scaling, dtype=np.float64)
        radius = 0.5 * self._marker_size + self.hover_distance
        entries = [entry for entry in self._hover_points if entry.box == box]
        selected = [entry for entry in entries if entry.cluster_id is not None]
        background = [entry for entry in entries if entry.cluster_id is None]
        for group in (selected, background):
            best = None
            for entry in group:
                if not len(entry.spike_ids):
                    continue
                with np.errstate(all='ignore'):
                    points = Range(entry.data_bounds).apply(
                        np.c_[np.asarray(entry.x, dtype=np.float64), entry.y]
                    )
                    d2 = (((points - mouse) * scale) ** 2).sum(axis=1)
                d2[~np.isfinite(d2) | (np.abs(points) > extent).any(axis=1)] = np.inf
                i = int(np.argmin(d2))
                if d2[i] <= radius**2 and (best is None or d2[i] < best[0]):
                    best = (d2[i], entry, i)
            if best is not None:
                _, entry, i = best
                spike_id = int(entry.spike_ids[i])
                color = tuple(np.asarray(entry.color, dtype=np.float64).ravel()[:3]) + (1.0,)
                return spike_id, f'spike {spike_id:,}', color
        return None

    def on_mouse_move(self, e):
        """Highlight the hovered spike in every subplot and its waveform in the Waveform View,
        if enabled."""
        self._update_spike_hover(e)

    # Hovered spike
    # -------------------------------------------------------------------------

    def _on_own_spike_hovered(self):
        self._update_hovered_spike_visual()
        if not self._closed:
            self.canvas.update()

    def set_hovered_spike(self, spike_id=None, cluster_id=None):
        """Draw a spike hovered in another view, such as a waveform in the Waveform View, in
        every subplot, in `hovered_spike_color`, or stop drawing it with `spike_id=None`.

        A spike that the view does not display is placed with `spike_features` and
        `spike_attributes`, and is not drawn without them. The spike under the mouse cursor in
        this view takes precedence. `cluster_id` is not used. Nothing is loaded while the view
        is hidden.

        """
        spike_id = None if spike_id is None else int(spike_id)
        if spike_id == self._linked_hover_spike_id:
            return
        self._linked_hover_spike_id = spike_id
        self._update_hovered_spike_visual()
        if not self._closed:
            self.canvas.update()

    def _hovered_marker_size(self):
        return 2 * self._marker_size + 4

    def _spike_subplot_points(self, spike_id):
        """Return the position of a spike in every subplot, a list of Bunch with `box`, `x`,
        `y` and `data_bounds`."""
        out = []
        # A displayed spike: every subplot shows the same spikes of a cluster.
        boxes = set()
        for p in self._hover_points:
            if p.box in boxes:
                continue
            found = np.flatnonzero(np.asarray(p.spike_ids) == spike_id)
            if len(found):
                k = int(found[0])
                boxes.add(p.box)
                # The spike may have no features on the channels of this subplot.
                if not np.isfinite([p.x[k], p.y[k]]).all():
                    continue
                out.append(Bunch(box=p.box, x=p.x[k], y=p.y[k], data_bounds=p.data_bounds))
        if boxes or not self.channel_ids:
            return out
        # Another spike, placed like the lasso preview places the spikes of other views.
        bounds = {}
        for p in self._hover_points:
            # The bounds of the selected clusters, else of the background spikes.
            if p.cluster_id is not None or p.box not in bounds:
                bounds[p.box] = p.data_bounds
        values = {}
        spike_ids = np.array([spike_id], dtype=np.int64)

        def _value(dim):
            if dim not in values:
                try:
                    v = self._spike_axis_data(spike_ids, dim)
                except Exception as e:  # pragma: no cover
                    logger.debug('Could not place spike %d on %s: %s', spike_id, dim, e)
                    v = None
                values[dim] = float(v[0]) if v is not None and np.isfinite(v[0]) else None
            return values[dim]

        for i, j, dim_x, dim_y in self._iter_subplots():
            if (i, j) not in bounds:
                continue
            x, y = _value(dim_x), _value(dim_y)
            if x is None or y is None:
                continue
            out.append(Bunch(box=(i, j), x=x, y=y, data_bounds=bounds[(i, j)]))
        return out

    def _update_hovered_spike_visual(self):
        """Draw the spike under the mouse cursor, or else the spike hovered in another view,
        in every subplot, or nothing."""
        if self._closed:
            return
        visual = self.hover_visual
        spike_id = self._hovered_spike_id
        if spike_id is None:
            spike_id = self._linked_hover_spike_id
        points = []
        if spike_id is not None and getattr(self, '_dock_visible', True):
            points = self._spike_subplot_points(spike_id)
        if not points:
            visual.hide()
            return
        visual.reset_batch()
        for p in points:
            visual.add_batch_data(
                x=np.array([p.x], dtype=np.float64),
                y=np.array([p.y], dtype=np.float64),
                color=self.hovered_spike_color,
                size=self._hovered_marker_size(),
                data_bounds=p.data_bounds,
                box_index=p.box,
            )
        self.canvas.update_visual(visual)
        visual.show()

    # Lasso and split preview
    # -------------------------------------------------------------------------

    def _lasso_box(self):
        """Return the subplot of the lasso, the one of its first point."""
        box = self.canvas.lasso.box
        if box is None:
            box = self.canvas.layout.active_box
        return tuple(int(k) for k in box)

    def _lasso_points(self):
        """Return the displayed points of the selected clusters in the subplot of the lasso."""
        box = self._lasso_box()
        return [p for p in self._hover_points if p.box == box and p.cluster_id is not None]

    @staticmethod
    def _subplot_pos(x, y, data_bounds):
        """Normalize positions like the plot: the lasso polygon is in these coordinates."""
        with np.errstate(all='ignore'):
            return Range(data_bounds).apply(
                np.c_[np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)]
            )

    def _displayed_spikes_in_lasso(self):
        if self.canvas.lasso.count < 3:
            return np.array([], dtype=np.int64)
        spike_ids = [
            np.asarray(p.spike_ids)[self._in_lasso(self._subplot_pos(p.x, p.y, p.data_bounds))]
            for p in self._lasso_points()
        ]
        return np.concatenate(spike_ids) if spike_ids else np.array([], dtype=np.int64)

    def _displayed_spikes_by_cluster(self):
        # Every subplot shows the same spikes of a cluster.
        spike_ids = {
            p.cluster_id: p.spike_ids for p in self._hover_points if p.cluster_id is not None
        }
        return list(spike_ids.items())

    def _show_split_preview(self):
        """Draw the displayed spikes of the split preview in every subplot, over the
        others, in the preview color."""
        visual = self.split_preview_visual
        visual.reset_batch()
        shown = False
        if len(self._split_preview_spike_ids):
            inside_by_cluster = {}
            for p in self._hover_points:
                if p.cluster_id is None:
                    continue
                inside = inside_by_cluster.get(p.cluster_id)
                if inside is None:
                    inside = np.isin(p.spike_ids, self._split_preview_spike_ids)
                    inside_by_cluster[p.cluster_id] = inside
                inside = inside & np.isfinite(p.x) & np.isfinite(p.y)
                if not inside.any():
                    continue
                visual.add_batch_data(
                    x=np.asarray(p.x)[inside],
                    y=np.asarray(p.y)[inside],
                    color=self.split_preview_color,
                    size=self._marker_size,
                    data_bounds=p.data_bounds,
                    box_index=p.box,
                )
                shown = True
        if shown:
            self.canvas.update_visual(visual)
            visual.show()
        else:
            visual.hide()
        self.canvas.update()

    # Seeds
    # -------------------------------------------------------------------------

    def _seed_subplot_points(self, box=None):
        return [
            Bunch(
                box=p.box,
                pos=self._subplot_pos(p.x, p.y, p.data_bounds),
                data_bounds=p.data_bounds,
                spike_ids=p.spike_ids,
                cluster_id=p.cluster_id,
            )
            for p in self._hover_points
            if p.cluster_id is not None and box in (None, p.box)
        ]

    def _seed_group_batches(self):
        """Return the batches of points with the selected clusters divided into the groups around
        the seeds, the smallest group drawn last."""
        batches = [item for item in self._point_batches if item[0] is None]
        labels = {c: self._seed_labels(ids) for c, ids in self._displayed_spikes_by_cluster()}
        # The spikes without features on the channels of the groups are gray.
        groups = [(-1, _get_point_color())]
        for k in np.argsort(-self._seed_groups.counts, kind='stable'):
            groups.append((k, _get_point_color(self._seeds[k].color_index)))
        for k, color in groups:
            for p in self._hover_points:
                if p.cluster_id is None:
                    continue
                shown = (labels[p.cluster_id] == k) & np.isfinite(p.x) & np.isfinite(p.y)
                if not shown.any():
                    continue
                batch = {
                    'x': p.x[shown],
                    'y': p.y[shown],
                    'color': color,
                    'size': self._marker_size,
                    'data_bounds': p.data_bounds,
                    'box_index': p.box,
                }
                batches.append((p.cluster_id, batch))
        return batches

    def _draw_seed_groups(self):
        if self._point_batches:
            self._upload_points()

    def _spike_axis_data(self, spike_ids, dim):
        """Return the values of any spikes on a dimension of the grid, or None if unknown."""
        if dim in self.attributes:
            fun = self.spike_attributes.get(dim, None)
            values = fun(spike_ids) if fun is not None else None
        else:
            if self.spike_features is None:
                return None
            if dim in _JOINT_DIMS:
                fit = self._joint_fit
                if fit is None or fit.pcs is None:
                    return None
                data = self.spike_features(spike_ids, fit.channel_ids)
                if data is not None:
                    data = fit.pcs.transform(data)[:, _JOINT_DIMS.index(dim)]
            else:
                channel_id, pc = self._get_channel_and_pc(dim)
                data = self.spike_features(spike_ids, [channel_id])
                if data is not None:
                    data = np.asarray(data)[:, 0, pc]
            values = None if data is None else self.feature_scaling * data
        if values is None:
            return None
        values = np.asarray(values, dtype=np.float64).ravel()
        return values if len(values) == len(spike_ids) else None

    def spikes_in_lasso(self, spike_ids):
        """Return a boolean array telling which of these spikes are inside the lasso, or None.

        The spikes are placed in the subplot of the lasso with `spike_features` and
        `spike_attributes`, and None is returned without the function needed for one of its
        dimensions. A spike without features is not inside. The positions of the last few spike
        sets are kept until the next plot, so that the lasso can change without loading them
        again.

        """
        if self.canvas.lasso.count < 3 or not self.channel_ids:
            return None
        points = self._lasso_points()
        if not points:
            return None
        spike_ids = np.asarray(spike_ids, dtype=np.int64)
        box = self._lasso_box()
        key = (box, spike_ids.tobytes())
        pos = self._lasso_cache.get(key, None)
        if pos is None:
            dim_x, dim_y = self.grid_dim[box[0]][box[1]].split(',')
            x = self._spike_axis_data(spike_ids, dim_x)
            y = self._spike_axis_data(spike_ids, dim_y) if x is not None else None
            if y is None:
                return None
            pos = self._subplot_pos(x, y, points[0].data_bounds)
            while len(self._lasso_cache) >= self._lasso_cache_size:
                self._lasso_cache.pop(next(iter(self._lasso_cache)))
            self._lasso_cache[key] = pos
        return self._in_lasso(pos)

    def on_request_split(self, sender=None):
        """Return the spikes enclosed by the lasso, or the spikes of the selected clusters divided
        into the groups around the seeds, in a Bunch with `spike_ids` and `spike_clusters_rel`."""
        if self._seeds:
            return self._split_with_seeds()
        if self.canvas.lasso.count < 3 or not len(self.cluster_ids):  # pragma: no cover
            return np.array([], dtype=np.int64)
        assert len(self.channel_ids)
        if self.joint_pcs and (
            self._joint_fit is None or self._joint_fit.cluster_ids != frozenset(self.cluster_ids)
        ):
            # The view is not updated while it is hidden: the lasso is on the joint components of
            # other clusters.
            self.canvas.lasso.clear()
            return np.array([], dtype=np.int64)

        # Get the dimensions of the lassoed subplot, the same as in the preview.
        i, j = self._lasso_box()
        dim = self.grid_dim[i][j]
        dim_x, dim_y = dim.split(',')

        # Get all points from all clusters.
        pos = []
        spike_ids = []

        for cluster_id in self.cluster_ids:
            # Load all spikes.
            if self.joint_pcs:
                bunch = self._get_joint_bunch(cluster_id, load_all=True)
            else:
                bunch = self.features(cluster_id, channel_ids=self.channel_ids, load_all=True)
            if not bunch:
                continue
            px = self._get_axis_data(bunch, dim_x, cluster_id=cluster_id, load_all=True)
            py = self._get_axis_data(bunch, dim_y, cluster_id=cluster_id, load_all=True)
            points = np.c_[px.data, py.data]

            # Normalize the points.
            xmin, xmax = self._get_axis_bounds(dim_x, px)
            ymin, ymax = self._get_axis_bounds(dim_y, py)
            r = Range((xmin, ymin, xmax, ymax))
            points = r.apply(points)

            pos.append(points)
            spike_ids.append(bunch.spike_ids)
        pos = np.vstack(pos)
        spike_ids = np.concatenate(spike_ids)

        # Find lassoed spikes.
        ind = self._in_lasso(pos)
        self.canvas.lasso.clear()
        return np.unique(spike_ids[ind])
