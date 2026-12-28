"""Cell-type scatter view: waveform duration against firing rate, for every cluster."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

import numpy as np

from phy.plot.visuals import LineVisual

from .cluscatter import ClusterScatterView

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Cell-type scatter view
# -----------------------------------------------------------------------------


class CellTypeScatterView(ClusterScatterView):
    """A Cluster Scatter View that opens on the plot used to tell putative cell types apart:
    the trough-to-peak duration of every cluster's waveform against its firing rate, on a
    logarithmic scale.

    The view does not label clusters. Where narrow and broad waveforms separate depends on the
    brain area and the preparation: `set_guide_line()` draws a vertical line at a
    trough-to-peak duration of your choice, as a visual aid only.

    The axes, marker size and color scheme can be changed as in the Cluster Scatter View, and
    `reset_to_cell_type_preset()` brings the preset back.

    Constructor
    -----------

    Same as `ClusterScatterView`. The GUI gives `trough_to_peak_ms` and `half_width_ms` as
    `extra_metrics`.

    """

    # The preset: what the view shows when it is first opened, and after a reset.
    preset = {
        'x_axis': 'trough_to_peak_ms',
        'y_axis': 'fr',
        'size': 'amp',
        'x_axis_log_scale': False,
        'y_axis_log_scale': True,
        'size_log_scale': False,
    }
    preset_color_scheme = 'cluster_group'

    x_axis = preset['x_axis']
    y_axis = preset['y_axis']
    size = preset['size']
    x_axis_log_scale = preset['x_axis_log_scale']
    y_axis_log_scale = preset['y_axis_log_scale']
    size_log_scale = preset['size_log_scale']

    # Trough-to-peak duration of the vertical guide line, in ms. 0: no line.
    guide_line_ms = 0.0
    guide_line_color = (1.0, 1.0, 1.0, 0.6)

    default_snippets = {
        'set_x_axis': 'ctx',
        'set_y_axis': 'cty',
        'set_size': 'cts',
        'set_guide_line': 'ctg',
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_attrs += ('guide_line_ms',)
        self.guide_visual = LineVisual()
        self.canvas.add_visual(self.guide_visual)
        self.guide_visual.hide()

    # Guide line
    # -------------------------------------------------------------------------

    def _plot_guide_line(self):
        """Draw the guide line, if there is one and the x axis is the trough-to-peak duration."""
        value = float(self.guide_line_ms or 0)
        scale = self._axis_scales.get('x_axis', '')
        shown = value > 0 and self.x_axis == 'trough_to_peak_ms' and scale in ('', 'log10')
        bounds = getattr(self, 'data_bounds', None)
        if not shown or bounds is None:
            self.guide_visual.hide()
            return
        x = np.log10(value) if scale == 'log10' else value
        # Longer than the axis, so that the line still crosses the view when zoomed out.
        h = bounds[3] - bounds[1]
        self.guide_visual.set_data(
            pos=[[x, bounds[1] - 10 * h, x, bounds[3] + 10 * h]],
            color=self.guide_line_color,
            data_bounds=bounds,
        )
        self.guide_visual.show()

    def set_guide_line(self, trough_to_peak_ms):
        """Draw a vertical guide line at a trough-to-peak duration in ms (0 removes the line).
        It is a visual aid: no cluster is labelled."""
        try:
            value = float(trough_to_peak_ms)
        except (TypeError, ValueError):
            logger.warning('The guide line needs a duration in ms, such as 0.4.')
            return
        if not np.isfinite(value) or value < 0:
            logger.warning('The guide line needs a duration in ms that is 0 or more.')
            return
        self.guide_line_ms = value
        self._plot_guide_line()
        self.canvas.update()
        self.update_status()

    # Plotting
    # -------------------------------------------------------------------------

    def plot(self, **kwargs):
        """Make the scatter plot, with the guide line."""
        super().plot(**kwargs)
        self._plot_guide_line()
        self.update_status()
        self.canvas.update()

    def reset_to_cell_type_preset(self):
        """Show trough-to-peak duration (ms) against firing rate (log scale) again, colored by
        cluster group."""
        fields = getattr(self, 'fields', None)
        for name, value in self.preset.items():
            # Keep the current binding when the GUI does not have the attribute of the preset.
            if isinstance(value, str) and fields is not None and value not in fields:
                continue
            setattr(self, name, value)
        self._size_min = self._size_max = None
        for dim in self._dims:
            actions = getattr(self, 'actions', None)
            action = actions.get(f'Toggle log scale for {dim}') if actions else None
            if action is not None:
                action.setChecked(getattr(self, f'{dim}_log_scale'))
        if self.preset_color_scheme in self.color_schemes.keys():
            self.color_schemes.set(self.preset_color_scheme)
        if self.all_cluster_ids is not None and len(self.all_cluster_ids):
            self.prepare_data()
            self.plot()

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)
        self.actions.separator()
        self.actions.add(
            self.reset_to_cell_type_preset,
            icon='f2ea',
            tooltip='Show trough-to-peak duration against firing rate again',
        )
        self.actions.add(
            self.set_guide_line,
            prompt=True,
            prompt_default=lambda: f'{self.guide_line_ms:g}',
            icon='f548',
            tooltip='Place the guide line…',
        )

    @property
    def status(self):
        status = (
            f'x: {self.axis_label("x_axis")}. y: {self.axis_label("y_axis")}. '
            f'Size: {self.size}. Color: {self.color_scheme}.'
        )
        if self.guide_line_ms and self.x_axis == 'trough_to_peak_ms':
            status += f' Guide line at {self.guide_line_ms:g} ms.'
        return status + self._hidden_status() + self._hover_status()
