"""Missed spikes view: the spikes of a unit that the detection threshold missed.

This implements the estimate of false negatives from the threshold for detection, `f1n`, of
Hill, Mehta and Kleinfeld (2011), "Quality metrics to accompany spike sorting of extracellular
signals", J. Neurosci. 31(24):8699-8705: a Gaussian is fitted to the histogram of the detection
metric of a unit's spikes, whose tail below the threshold is missing, and the fraction of missing
spikes is the cumulative Gaussian distribution up to the threshold.

"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging

import numpy as np
from phylib.utils import Bunch, connect, unconnect
from scipy.optimize import minimize
from scipy.stats import norm

from phy.cluster._utils import RotatingProperty
from phy.gui.actions import _action_text
from phy.plot.visuals import HistogramVisual, LineVisual, PatchVisual, PlotVisual, TextVisual
from phy.utils.color import selected_cluster_color

from ._text import (
    SUBPLOT_FONT_SIZE,
    SUBPLOT_TEXT_COLOR,
    fit_stacked_text,
    stacked_data_bounds,
)
from .base import ManualClusteringView, SplitSelectionMixin

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Estimate
# -----------------------------------------------------------------------------

# Fewest spikes whose amplitudes are fitted.
MIN_N_SPIKES_FIT = 50

# Bounds of the fit, in units of the standard deviation of the observed amplitudes, from the
# threshold for the mean, and as factors for the standard deviation. A fit reaching one of
# them is reported as uncertain.
_FIT_MU_MIN = -10.0
_FIT_SIGMA_RANGE = (0.05, 10.0)


def fit_truncated_gaussian(values, threshold):
    """Fit a Gaussian to values observed only at or above a threshold.

    The fit maximizes the likelihood of the Gaussian truncated at the threshold, so that the
    mean and the standard deviation are those of the whole distribution, including its missing
    tail below the threshold.

    Parameters
    ----------

    values : array-like
        The observed values, all at or above `threshold`.
    threshold : float

    Returns
    -------

    fit : tuple or None
        `(mu, sigma, at_bound)`, where `at_bound` tells whether the fit reached the bounds of
        its parameters, or None when the values have no spread.

    """
    x = np.asarray(values, dtype=np.float64)
    scale = x.std() if len(x) else 0.0
    if not np.isfinite(scale) or scale <= 0:
        return None
    # Work in units of the observed standard deviation, from the threshold.
    u = (x - threshold) / scale
    n = len(u)

    def negative_log_likelihood(p):
        mu, log_sigma = p
        sigma = np.exp(log_sigma)
        z = (u - mu) / sigma
        # The threshold, 0 in these units, in units of the fitted Gaussian.
        a = -mu / sigma
        log_sf = norm.logsf(a)
        # Hazard function of the normal distribution, pdf / sf, at the threshold.
        h = np.exp(norm.logpdf(a) - log_sf)
        zz = z @ z
        value = 0.5 * zz + n * log_sigma + n * log_sf
        grad_mu = (n * h - z.sum()) / sigma
        grad_log_sigma = n - zz + n * h * a
        return value / n, np.array([grad_mu, grad_log_sigma]) / n

    bounds = [(_FIT_MU_MIN, max(1.0, float(u.max()))), tuple(np.log(_FIT_SIGMA_RANGE))]
    x0 = np.array([np.clip(u.mean(), *bounds[0]), 0.0])
    res = minimize(negative_log_likelihood, x0, jac=True, method='L-BFGS-B', bounds=bounds)
    mu, log_sigma = res.x
    tol = 1e-3
    at_bound = any(
        abs(value - bound) < tol
        for value, bound_pair in zip(res.x, bounds)
        for bound in bound_pair
    )
    return float(threshold + scale * mu), float(scale * np.exp(log_sigma)), at_bound


def estimate_missed_spikes(amplitudes, threshold=None, n_spikes=None, min_n_spikes=None):
    """Estimate the spikes of a unit that the detection threshold missed (Hill et al., 2011).

    A Gaussian is fitted to the amplitudes at or above the threshold by maximum likelihood,
    accounting for its missing tail below the threshold. The fraction of the unit's spikes that
    were missed, `f1n` in the paper, is the fitted cumulative distribution at the threshold.

    Parameters
    ----------

    amplitudes : array-like
        The detection metric of the detected spikes of the unit, or of a sample of them, with
        the threshold in the lower tail. Non-finite values are ignored.
    threshold : float or None
        The detection threshold, in the units of `amplitudes`. By default, the lowest amplitude:
        the detected spikes lie above the threshold. Amplitudes below the threshold are not
        counted.
    n_spikes : int or None
        Number of detected spikes that `amplitudes` represents, when it is a sample. By
        default, the number of amplitudes.
    min_n_spikes : int or None
        Fewest amplitudes to fit, `MIN_N_SPIKES_FIT` by default.

    Returns
    -------

    estimate : Bunch
        `threshold`, `n_detected` (detected spikes at or above the threshold), `fraction`
        (fraction of the unit's spikes below the threshold), `n_missed`, `n_total`
        (`n_detected + n_missed`), `mu` and `sigma` (the fitted Gaussian), and `reliable`
        (False when the fit reached the bounds of its parameters, or the mean lies below the
        threshold, so that most of the distribution is extrapolated). `fraction`, `n_missed`,
        `n_total`, `mu` and `sigma` are None when there are too few amplitudes to fit.

    """
    amplitudes = np.asarray(amplitudes, dtype=np.float64).ravel()
    n_values = len(amplitudes)
    n_spikes = n_values if n_spikes is None else n_spikes
    min_n_spikes = MIN_N_SPIKES_FIT if min_n_spikes is None else min_n_spikes
    values = amplitudes[np.isfinite(amplitudes)]
    if threshold is None and len(values):
        threshold = float(values.min())
    if threshold is not None:
        values = values[values >= threshold]
    n_detected = int(round(n_spikes * len(values) / n_values)) if n_values else 0
    out = Bunch(
        threshold=threshold,
        n_detected=n_detected,
        n_fit=len(values),
        fraction=None,
        n_missed=None,
        n_total=None,
        mu=None,
        sigma=None,
        reliable=False,
    )
    if len(values) < max(min_n_spikes, 2):
        return out
    fit = fit_truncated_gaussian(values, threshold)
    if fit is None:
        return out
    mu, sigma, at_bound = fit
    fraction = float(norm.cdf((threshold - mu) / sigma))
    # The detected spikes are the fraction `1 - fraction` of all of the unit's spikes.
    n_total = n_detected / max(1.0 - fraction, 1e-12)
    out.update(
        mu=mu,
        sigma=sigma,
        fraction=fraction,
        n_total=n_total,
        n_missed=n_total - n_detected,
        reliable=not at_bound and mu >= threshold,
    )
    return out


def _format_count(n):
    if n is None or not np.isfinite(n):
        return '?'
    return f'{int(round(n)):,}'


def _format_estimate(estimate, prefix='', short=False):
    """Return a line of text with the missed spikes of an estimate, or only their percentage if
    it must be `short`."""
    if estimate.fraction is None:
        return f'{prefix}too few spikes' + ('' if short else f' to fit ({estimate.n_fit})')
    percent = f'{100 * estimate.fraction:.1f}%'
    if short:
        text = f'{prefix}missed {percent}'
    else:
        text = (
            f'{prefix}missed ~{_format_count(estimate.n_missed)} of '
            f'{_format_count(estimate.n_total)} ({percent})'
        )
    if not estimate.reliable:
        text += ', uncertain' if short else ', uncertain fit'
    return text


def _amplitude_sign(amplitudes):
    """Return -1 for amplitudes that are mostly negative, so that their magnitude is used, and
    1 otherwise."""
    finite = amplitudes[np.isfinite(amplitudes)]
    return -1.0 if len(finite) and np.median(finite) < 0 else 1.0


# -----------------------------------------------------------------------------
# Missed spikes view
# -----------------------------------------------------------------------------


class MissedSpikesView(SplitSelectionMixin, ManualClusteringView):
    """This view estimates, for every selected cluster, the spikes that the detection threshold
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

    Constructor
    -----------

    amplitudes : dict
        Dictionary `{amplitudes_type: function}`. Each function maps a `cluster_id` to a
        `Bunch(spike_ids, amplitudes, n_spikes)`: a sample of the cluster's spikes, their
        amplitudes, and the number of spikes of the cluster.
    amplitudes_type : str
        The amplitude type shown first.
    spike_amplitudes : function
        Optional function `(spike_ids, amplitudes_type, cluster_id) => amplitudes`, the
        amplitudes of any spikes as the Amplitude View shows them when `cluster_id` is selected,
        or None. It previews the threshold of the Amplitude View.

    """

    max_n_clusters = 8
    defer_hidden_updates = True
    _default_position = 'right'

    # Number of bins of the histograms.
    n_bins = 100

    histogram_alpha = 0.75
    curve_color = (1.0, 1.0, 1.0, 1.0)
    missed_color = (1.0, 1.0, 1.0, 0.3)
    threshold_color = (1.0, 1.0, 0.0, 0.9)
    split_preview_color = (1.0, 0.4, 0.1, 1.0)
    text_color = SUBPLOT_TEXT_COLOR

    # Number of points of the fitted curves.
    n_curve_points = 200

    default_shortcuts = {}

    default_snippets = {
        'set_n_bins': 'msn',
        'set_detection_threshold': 'mst',
    }

    def __init__(self, amplitudes=None, amplitudes_type=None, spike_amplitudes=None, **kwargs):
        super().__init__(**kwargs)
        self.state_attrs += ('amplitudes_type', 'n_bins')
        self.local_state_attrs += ('detection_thresholds',)

        if not isinstance(amplitudes, dict):
            amplitudes = {'amplitude': amplitudes}
        assert amplitudes
        self.amplitudes = amplitudes
        self.amplitudes_types = RotatingProperty()
        for name, value in self.amplitudes.items():
            self.amplitudes_types.add(name, value)
        self.amplitudes_types.set(amplitudes_type)

        # Detection thresholds set by the user, {amplitudes_type: threshold}. A type without
        # one uses the lowest amplitude of each cluster.
        self._detection_thresholds = {}
        self._spike_amplitudes = spike_amplitudes
        # The amplitude threshold of the Amplitude View, `(sender, amplitudes_type, threshold,
        # contains)`, while it is previewed.
        self._amplitude_threshold = None
        self._threshold_amplitudes_cache = {}
        self._bunchs = ()
        # The lines of text of every subplot, and the top of their y axis.
        self._shown_text = []
        self._ylim = 1.0
        self.cluster_ids = ()
        self.data_bounds = None

        self.canvas.set_layout(layout='stacked', n_plots=1)
        self.canvas.enable_axes()

        # The area of the missed spikes, under the histograms.
        self.missed_visual = PatchVisual(primitive_type='triangles')
        self.canvas.add_visual(self.missed_visual)
        # The histogram of all spikes in the preview color, so that the spikes the split would
        # take show above the histogram of the spikes the cluster would keep.
        self.split_hist_visual = HistogramVisual()
        self.canvas.add_visual(self.split_hist_visual)
        self.hist_visual = HistogramVisual()
        self.canvas.add_visual(self.hist_visual)
        self.curve_visual = PlotVisual()
        self.canvas.add_visual(self.curve_visual)
        self.line_visual = LineVisual()
        self.canvas.add_visual(self.line_visual)
        self.text_visual = TextVisual(color=self.text_color, font_size=SUBPLOT_FONT_SIZE)
        self.canvas.add_visual(self.text_visual)

    # Amplitude type and threshold
    # -------------------------------------------------------------------------

    @property
    def amplitudes_type(self):
        """The current amplitude type."""
        return self.amplitudes_types.current

    @amplitudes_type.setter
    def amplitudes_type(self, value):
        self.amplitudes_types.set(value)

    @property
    def detection_thresholds(self):
        """The detection thresholds set by the user, `{amplitudes_type: threshold}`."""
        return dict(self._detection_thresholds)

    @detection_thresholds.setter
    def detection_thresholds(self, value):
        out = {}
        for name, threshold in dict(value or {}).items():
            try:
                threshold = float(threshold)
            except (TypeError, ValueError):
                continue
            if np.isfinite(threshold):
                out[str(name)] = threshold
        self._detection_thresholds = out

    @property
    def detection_threshold(self):
        """The detection threshold of the current amplitude type, or None for the lowest
        amplitude of each cluster."""
        return self._detection_thresholds.get(self.amplitudes_type, None)

    def set_detection_threshold(self, threshold):
        """Set the detection threshold of the current amplitude type, in its units.

        `auto`, None, or a value of 0 or less uses the lowest amplitude of each cluster.

        """
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            threshold = None
        if threshold is None or not np.isfinite(threshold) or threshold <= 0:
            self._detection_thresholds.pop(self.amplitudes_type, None)
        else:
            self._detection_thresholds[self.amplitudes_type] = threshold
        logger.debug(
            'Set the detection threshold of %s amplitudes to %s.',
            self.amplitudes_type,
            self.detection_threshold,
        )
        self.plot()

    def use_lowest_amplitude_as_threshold(self):
        """Use the lowest amplitude of each cluster as its detection threshold."""
        self.set_detection_threshold(None)

    def set_n_bins(self, n_bins):
        """Set the number of bins of the histograms."""
        self.n_bins = max(2, int(n_bins))
        self._draw()

    def next_amplitudes_type(self):
        """Switch to the next amplitudes type."""
        self.amplitudes_types.next()
        self.plot()

    def previous_amplitudes_type(self):
        """Switch to the previous amplitudes type."""
        self.amplitudes_types.previous()
        self.plot()

    @property
    def status(self):
        threshold = self.detection_threshold
        threshold = 'lowest amplitude' if threshold is None else f'{threshold:g}'
        return f'{self.amplitudes_type}, threshold: {threshold}'

    # Data
    # -------------------------------------------------------------------------

    def get_clusters_data(self, load_all=None):
        """Return a Bunch for every selected cluster, with its amplitudes and its estimate of
        missed spikes."""
        bunchs = []
        get_amplitudes = self.amplitudes[self.amplitudes_type]
        for i, cluster_id in enumerate(self.cluster_ids):
            b = get_amplitudes(cluster_id)
            if b is None or b.amplitudes is None:
                continue
            spike_ids = np.asarray(b.spike_ids, dtype=np.int64)
            amplitudes = np.asarray(b.amplitudes, dtype=np.float64).ravel()
            assert spike_ids.shape == amplitudes.shape
            sign = _amplitude_sign(amplitudes)
            n_spikes = b.get('n_spikes', None)
            n_spikes = len(spike_ids) if n_spikes is None else int(n_spikes)
            values = sign * amplitudes
            bunchs.append(
                Bunch(
                    cluster_id=cluster_id,
                    spike_ids=spike_ids,
                    values=values,
                    sign=sign,
                    n_spikes=n_spikes,
                    color=selected_cluster_color(self.cluster_color_index(cluster_id, i)),
                    estimate=estimate_missed_spikes(
                        values, threshold=self.detection_threshold, n_spikes=n_spikes
                    ),
                    preview=None,
                )
            )
        return bunchs

    def _preview_estimate(self, bunch):
        """Return `(split_off, estimate)`: which spikes of a cluster the previewed split
        selection would split off, and the estimate for the spikes the cluster would keep, or
        None without a split preview of this cluster."""
        previewed = self._split_preview_spike_ids
        if not len(previewed) or not len(bunch.spike_ids):
            return None
        split_off = np.isin(bunch.spike_ids, previewed)
        if not split_off.any():
            return None
        kept = ~split_off
        n_kept = int(round(bunch.n_spikes * kept.sum() / len(kept)))
        estimate = estimate_missed_spikes(
            bunch.values[kept], threshold=self.detection_threshold, n_spikes=n_kept
        )
        return split_off, estimate

    # Split preview
    # -------------------------------------------------------------------------

    def _displayed_spikes_by_cluster(self):
        return [(bunch.cluster_id, bunch.spike_ids) for bunch in self._bunchs]

    def _show_split_preview(self):
        """Draw the histograms and estimates again with the new split preview."""
        self._draw()

    def clear_split_selection(self):
        """This view has no split selection of its own."""

    def _threshold_contains(self, sender, amplitudes_type, cluster_id, threshold):
        """Return the function telling which spikes the amplitude threshold of the Amplitude
        View would split off, or None if their amplitudes cannot be computed."""
        if self._spike_amplitudes is None:
            return None
        cache = self._threshold_amplitudes_cache

        def contains(spike_ids):
            spike_ids = np.asarray(spike_ids, dtype=np.int64)
            key = (amplitudes_type, cluster_id, spike_ids.tobytes())
            amplitudes = cache.get(key, None)
            if amplitudes is None:
                amplitudes = self._spike_amplitudes(spike_ids, amplitudes_type, cluster_id)
                if amplitudes is None:
                    return None
                amplitudes = np.asarray(amplitudes, dtype=np.float64).ravel()
                if amplitudes.shape != spike_ids.shape:
                    return None
                cache.clear()
                cache[key] = amplitudes
            inside = np.isfinite(amplitudes) & (amplitudes < threshold)
            # The threshold splits only the cluster selected in the Amplitude View.
            own = [b.spike_ids for b in self._bunchs if b.cluster_id == cluster_id]
            return inside & np.isin(spike_ids, own[0] if own else ())

        return contains

    def on_amplitude_split_preview_changed(
        self, sender, cluster_id=None, amplitudes_type=None, threshold=None
    ):
        """Preview the amplitude threshold of the Amplitude View, or stop previewing it."""
        if sender is self or getattr(sender, 'gui', None) is not self.gui:
            return
        current = self._amplitude_threshold
        if threshold is None:
            # The amplitudes may change before the next threshold: those of features depend on
            # the channel and component that the user selects in other views.
            self._threshold_amplitudes_cache.clear()
            if current is None:
                return
            self._amplitude_threshold = None
            # Stop only this threshold's preview: the lasso of the same view may have
            # replaced it.
            if self._split_preview is not None and self._split_preview[1] is current[3]:
                self._split_preview = None
        else:
            contains = self._threshold_contains(sender, amplitudes_type, cluster_id, threshold)
            if contains is None:
                return
            self._amplitude_threshold = (sender, amplitudes_type, threshold, contains)
            self._split_preview = (sender, contains)
        self._update_split_preview(redraw=False)
        # Draw even if the previewed spikes have not changed, as the threshold line moves.
        self._draw()

    # Plotting
    # -------------------------------------------------------------------------

    def _x_range(self, bunchs):
        """Return the range of the histograms, which shows the fitted tails below the
        thresholds."""
        lo, hi = [], []
        estimates = []
        for bunch in bunchs:
            values = bunch.values[np.isfinite(bunch.values)]
            if not len(values):
                continue
            estimates.append(bunch.estimate)
            if bunch.preview is not None:
                estimates.append(bunch.preview[1])
            lo.append(values.min())
            hi.append(np.quantile(values, 0.999))
            if bunch.estimate.threshold is not None:
                lo.append(bunch.estimate.threshold)
        if not lo:
            return 0.0, 1.0
        x_min, x_max = float(min(lo)), float(max(hi))
        x_max = max(x_max, x_min + 1e-9)
        span = x_max - x_min
        all_positive = all((b.values[np.isfinite(b.values)] >= 0).all() for b in bunchs)
        for estimate in estimates:
            if estimate.fraction is not None and estimate.fraction > 1e-4:
                # Show the fitted tail down to 3 standard deviations, but no further than
                # the observed span.
                x_min = min(x_min, max(estimate.mu - 3 * estimate.sigma, x_min - span))
        if all_positive:
            x_min = max(x_min, 0.0)
        x_max += 0.05 * (x_max - x_min)
        return x_min, x_max

    def _histogram(self, values, x_min, x_max, scale):
        counts, _ = np.histogram(values, bins=self.n_bins, range=(x_min, x_max))
        return counts * scale

    def _curve(self, estimate, x_min, x_max, bin_size):
        """Return the fitted distribution in spikes per bin, `(x, y)`, or None."""
        if estimate.fraction is None or not np.isfinite(estimate.n_total):
            return None
        x = np.linspace(x_min, x_max, self.n_curve_points)
        y = estimate.n_total * bin_size * norm.pdf(x, estimate.mu, estimate.sigma)
        return x, y

    def _missed_patch(self, x, y, threshold):
        """Return the triangles of the area under the fitted curve below the threshold."""
        below = x <= threshold
        if below.sum() < 2:
            return None
        xb, yb = x[below], y[below]
        if xb[-1] < threshold:
            xb = np.r_[xb, threshold]
            yb = np.r_[yb, np.interp(threshold, x, y)]
        x0, x1, y0, y1 = xb[:-1], xb[1:], yb[:-1], yb[1:]
        zero = np.zeros_like(x0)
        # Two triangles per segment, down to the x axis.
        tri = np.stack(
            [
                np.c_[x0, zero],
                np.c_[x1, zero],
                np.c_[x1, y1],
                np.c_[x0, zero],
                np.c_[x1, y1],
                np.c_[x0, y0],
            ],
            axis=1,
        )
        return tri.reshape((-1, 2))

    def _text(self, bunch):
        """Return all the lines of text about a cluster."""
        lines = [f'{bunch.cluster_id}: {bunch.n_spikes:,} spikes']
        lines.append(_format_estimate(bunch.estimate))
        if bunch.preview is not None:
            split_off, estimate = bunch.preview
            lines.append(_format_estimate(estimate, prefix='kept: '))
        return lines

    def _text_candidates(self, bunchs):
        """Return the versions of the text of all clusters, the preferred one first, for
        `StackedText.choose()`."""
        full = [self._text(bunch) for bunch in bunchs]
        one_line = [[', '.join(lines[:2]), *lines[2:]] for lines in full]
        short = []
        for bunch in bunchs:
            lines = [_format_estimate(bunch.estimate, prefix=f'{bunch.cluster_id}: ', short=True)]
            if bunch.preview is not None:
                lines.append(_format_estimate(bunch.preview[1], prefix='kept: ', short=True))
            short.append(lines)
        # The number of spikes, and only the percentage of missed spikes.
        with_count = [
            [f'{lines[0]}, {_format_estimate(bunch.estimate, short=True)}', *short_lines[1:]]
            for bunch, lines, short_lines in zip(bunchs, full, short)
        ]
        shortest = [[', '.join(lines)] for lines in short]
        return [one_line, full, with_count, short, shortest]

    def on_resize(self, e):
        """The room for the text, whose size is fixed, depends on the size of the view."""
        if self._bunchs:
            self._draw(update_preview=False)

    def _draw(self, update_preview=True):
        """Draw the histograms, fits, thresholds and text of the loaded clusters."""
        bunchs = self._bunchs
        if update_preview:
            for bunch in bunchs:
                bunch.preview = self._preview_estimate(bunch)
        n_boxes = max(1, len(bunchs))
        self.canvas.stacked.n_boxes = n_boxes
        x_min, x_max = self._x_range(bunchs)
        bin_size = (x_max - x_min) / self.n_bins

        # Histograms and curves, in spikes per bin.
        for bunch in bunchs:
            scale = bunch.n_spikes / max(1, len(bunch.values))
            bunch.histogram = self._histogram(bunch.values, x_min, x_max, scale)
            bunch.kept_histogram = None
            if bunch.preview is not None:
                split_off = bunch.preview[0]
                bunch.kept_histogram = self._histogram(
                    bunch.values[~split_off], x_min, x_max, scale
                )
            bunch.curves = []
            estimates = [bunch.estimate] if bunch.preview is None else [bunch.preview[1]]
            for estimate in estimates:
                curve = self._curve(estimate, x_min, x_max, bin_size)
                if curve is not None:
                    bunch.curves.append((estimate, curve))
        ymax = 1.0
        for bunch in bunchs:
            ymax = max(ymax, bunch.histogram.max() if len(bunch.histogram) else 0)
            for _, (_, y) in bunch.curves:
                ymax = max(ymax, float(y.max()))
        candidates = self._text_candidates(bunchs)

        def choose(text):
            texts = text.choose(candidates)
            return texts, text.ylim_factor(texts)

        # The y axis gives numbers of spikes per bin with one subplot only.
        show_y = n_boxes == 1
        text, texts, ylim = fit_stacked_text(
            self.canvas, self.text_visual, ymax, choose, y_ticks=show_y
        )
        self._ylim = ylim
        self._x_bounds = (x_min, x_max)
        self._shown_text = texts
        data_bounds = (x_min, 0, x_max, ylim)

        for visual in (
            self.split_hist_visual,
            self.hist_visual,
            self.missed_visual,
            self.curve_visual,
            self.line_visual,
            self.text_visual,
        ):
            visual.reset_batch()
        drawn = set()

        def add(visual, **kwargs):
            visual.add_batch_data(**kwargs)
            drawn.add(visual)

        amplitude_threshold = self._amplitude_threshold
        for box, bunch in enumerate(bunchs):
            color = tuple(bunch.color[:3]) + (self.histogram_alpha,)
            if bunch.kept_histogram is not None:
                add(
                    self.split_hist_visual,
                    hist=bunch.histogram,
                    ylim=ylim,
                    color=self.split_preview_color,
                    box_index=box,
                )
                add(
                    self.hist_visual,
                    hist=bunch.kept_histogram,
                    ylim=ylim,
                    color=color,
                    box_index=box,
                )
            else:
                add(self.hist_visual, hist=bunch.histogram, ylim=ylim, color=color, box_index=box)
            for estimate, (x, y) in bunch.curves:
                patch = self._missed_patch(x, y, estimate.threshold)
                if patch is not None:
                    add(
                        self.missed_visual,
                        pos=patch,
                        color=self.missed_color,
                        data_bounds=data_bounds,
                        box_index=box,
                    )
                add(
                    self.curve_visual,
                    x=x,
                    y=y,
                    color=self.curve_color,
                    data_bounds=data_bounds,
                    box_index=box,
                )
            thresholds = [(bunch.estimate.threshold, self.threshold_color)]
            if bunch.preview is not None:
                thresholds = [(bunch.preview[1].threshold, self.threshold_color)]
            # The threshold of the Amplitude View, when it is in the units of this view.
            if (
                amplitude_threshold is not None
                and bunch.preview is not None
                and amplitude_threshold[1] == self.amplitudes_type
            ):
                thresholds.append((bunch.sign * amplitude_threshold[2], self.split_preview_color))
            for threshold, line_color in thresholds:
                if threshold is None or not (x_min <= threshold <= x_max):
                    continue
                add(
                    self.line_visual,
                    pos=[[threshold, 0, threshold, ymax]],
                    color=line_color,
                    data_bounds=data_bounds,
                    box_index=box,
                )
            add(
                self.text_visual,
                color=self.text_color,
                box_index=box,
                **text.batch_data(texts[box]),
            )

        for visual in (
            self.split_hist_visual,
            self.hist_visual,
            self.missed_visual,
            self.curve_visual,
            self.line_visual,
            self.text_visual,
        ):
            if visual in drawn:
                self.canvas.update_visual(visual)
                visual.show()
            else:
                visual.hide()

        self.data_bounds = stacked_data_bounds(self.canvas.stacked, x_min, x_max, ylim)
        self._update_axes()
        axes = getattr(self.canvas, 'axes', None)
        for name in ('yvisual', 'tyvisual'):
            visual = getattr(axes, name, None)
            if visual is None:
                continue
            if show_y:
                visual.show()
            else:
                visual.hide()
        self.canvas.update()

    def plot(self, **kwargs):
        """Update the view with the current cluster selection."""
        if not len(self.cluster_ids):
            return
        self._threshold_amplitudes_cache.clear()
        self._bunchs = tuple(self.get_clusters_data())
        # Find the spikes of the split preview among the new spikes before drawing them.
        self._update_split_preview(redraw=False)
        self._draw()
        self.update_status()

    def attach(self, gui):
        """Attach the view to the GUI."""
        super().attach(gui)

        def _make_amplitude_action(a):
            def callback():
                self.amplitudes_type = a
                self.plot()

            return callback

        self.actions.add_view_submenu(
            'Change amplitudes type', icon='f012', tooltip='Choose the type of amplitude'
        )
        for a in self.amplitudes_types.keys():
            name = f'Change amplitudes type to {a}'
            self.actions.add(
                _make_amplitude_action(a),
                show_shortcut=False,
                name=name,
                view_submenu='Change amplitudes type',
            )
            # The submenu already says what its items change.
            self.actions.get(name).setText(_action_text(a))
        self.actions.add(
            self.previous_amplitudes_type,
            set_busy=True,
            icon='f012+f0d9',
            tooltip='Previous type of amplitude',
        )
        self.actions.add(
            self.next_amplitudes_type,
            set_busy=True,
            icon='f012+f0da',
            tooltip='Next type of amplitude',
        )
        self.actions.separator()
        self.actions.add(
            self.set_detection_threshold,
            alias='mst',
            prompt=True,
            prompt_default=lambda: (
                'auto' if self.detection_threshold is None else f'{self.detection_threshold:g}'
            ),
            icon='f1de',
            tooltip='Set the detection threshold…',
        )
        self.actions.add(
            self.use_lowest_amplitude_as_threshold,
            show_shortcut=False,
            icon='f1de+f2ea',
            tooltip='Use the lowest amplitude of each cluster as threshold',
        )
        self.actions.add(
            self.set_n_bins,
            alias='msn',
            prompt=True,
            prompt_default=lambda: self.n_bins,
            icon='f080+f292',
            tooltip='Set the number of bins…',
        )
        self.actions.separator()

        @connect(event='amplitude_split_preview_changed')
        def on_amplitude_split_preview_changed(sender, **kwargs):
            self.on_amplitude_split_preview_changed(sender, **kwargs)

        @connect(event='close_view', sender=self)
        def on_close_view(view, gui):
            unconnect(on_amplitude_split_preview_changed)
            unconnect(on_close_view)
