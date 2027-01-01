"""Rules that mark clusters as noise by the value of a Cluster View column, the rule that
takes artifact spikes out of clusters, their dialog, and the panel of the outlier preview."""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

import logging
import operator
from dataclasses import dataclass, replace

import numpy as np

from phy.gui.icons import get_icon
from phy.gui.qt import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    Qt,
    QToolButton,
    QVBoxLayout,
    QWidget,
    _wrap_tooltip,
    pyqtSignal,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Rules
# -----------------------------------------------------------------------------

# Direction of a rule: (symbol, comparison of a value with the threshold).
_DIRECTIONS = {'below': ('<', operator.lt), 'above': ('>', operator.gt)}


@dataclass(frozen=True)
class NoiseRule:
    """Mark as noise the clusters whose `column` value is below or above a threshold."""

    name: str
    column: str
    label: str
    direction: str
    threshold: float
    # Whether the threshold is a whole number.
    integer: bool = False
    # Whether the rule is checked in the dialog.
    enabled: bool = True

    def __post_init__(self):
        if self.direction not in _DIRECTIONS:
            raise ValueError(f'The direction must be one of {", ".join(_DIRECTIONS)}.')
        kind = 'integer' if self.integer else 'number'
        error = f'The {self.label.lower()} threshold must be a positive {kind}.'
        try:
            threshold = float(self.threshold)
        except (TypeError, ValueError):
            raise ValueError(error) from None
        if not 0 < threshold < float('inf') or (self.integer and not threshold.is_integer()):
            raise ValueError(error)
        object.__setattr__(self, 'threshold', int(threshold) if self.integer else threshold)

    @property
    def condition(self):
        """The rule as text, for example `Amplitude < 10`."""
        threshold = self.threshold if self.integer else f'{self.threshold:g}'
        return f'{self.label} {_DIRECTIONS[self.direction][0]} {threshold}'

    def matches(self, value):
        """Whether a value is beyond the threshold. A missing or NaN value never is."""
        return value is not None and _DIRECTIONS[self.direction][1](float(value), self.threshold)


DEFAULT_NOISE_RULES = (
    NoiseRule('low_amplitude', 'Amplitude', 'Amplitude', 'below', 10),
    NoiseRule('high_amplitude', 'Amplitude', 'Amplitude', 'above', 50),
    NoiseRule('few_spikes', 'n_spikes', 'Spike count', 'below', 60, integer=True),
)


def default_noise_rule(name, **changes):
    """Return a default rule with some fields changed."""
    return next(replace(rule, **changes) for rule in DEFAULT_NOISE_RULES if rule.name == name)


def noise_rules_to_state(rules):
    """Return the user's choices as a dictionary for the GUI state."""
    return {
        rule.name: {
            'enabled': rule.enabled,
            'direction': rule.direction,
            'threshold': rule.threshold,
        }
        for rule in rules
    }


def noise_rules_from_state(state):
    """Return the rules with the choices saved in a GUI state.

    A rule with invalid saved choices, or without any, has the default ones.

    """
    saved = state.get('noise_rules', None)
    if saved is None:
        # Development versions saved the threshold of the first rule alone.
        saved = {'low_amplitude': {'threshold': state.get('noise_amplitude_threshold', 10)}}
    rules = []
    for rule in DEFAULT_NOISE_RULES:
        try:
            choices = dict(saved.get(rule.name, {}))
            rule = replace(
                rule,
                enabled=bool(choices.get('enabled', rule.enabled)),
                direction=choices.get('direction', rule.direction),
                threshold=choices.get('threshold', rule.threshold),
            )
        except (AttributeError, TypeError, ValueError) as e:
            logger.warning('Ignoring the invalid saved noise rule `%s`: %s', rule.name, e)
        rules.append(rule)
    return tuple(rules)


# -----------------------------------------------------------------------------
# Artifact spikes
# -----------------------------------------------------------------------------

# Clusters with fewer spikes are not trimmed: their mean and SD are not reliable.
MIN_TRIM_SPIKES = 30
# Number of spikes, evenly spaced in the cluster, that give its mean waveform and SD.
_N_REFERENCE_SPIKES = 1000
# Spikes farther than this from the median waveform, in robust SDs, do not contribute to the
# mean and SD. At least half of the spikes always do.
_MAX_REFERENCE_DEVIATION = 10


# How the distance of a spike to its cluster is measured, with the name shown to the user.
DISTANCE_METHODS = {'rms': 'waveform RMS', 'pca': 'PCA of the features'}
# Number of features loaded at once.
_FEATURE_BATCH_SIZE = 10000

# A spike with a small amplitude is missing only if its amplitude is this many robust SDs below
# the median amplitude of its cluster: in a cluster of small spikes, the amplitudes spread down
# to zero, and a small one tells nothing.
_AMPLITUDE_OUTLIER_SDS = 3

# What the two methods of `DISTANCE_METHODS` compare, for the box that chooses one.
_METHOD_TOOLTIP = (
    'How the distance is measured.\n'
    'Waveform RMS: average (root mean square) difference from the mean waveform, over all '
    'samples and channels. Reads the raw data.\n'
    'PCA of the features: distance between the features (principal components) saved by the '
    'sorter. Faster, and needs no raw data.\n'
    'Each method keeps its own threshold.'
)
_REPEAT_TOOLTIP = (
    'Look for outliers again among the spikes that are left, until there are none.\n'
    'Each pass compares the spikes with the mean waveform without the outliers already found, '
    'which can reveal more of them. All the outliers found are orange, and move to noise '
    'together.\n'
    'Stops before more than half of the spikes of a cluster would be moved.'
)
_SLIDER_TOOLTIP = 'Drag the slider, or scroll the mouse wheel over it.'

# Points of the mean waveform that give the amplitude of a spike: those at this fraction of
# its peak or more, on any channel.
_AMPLITUDE_POINTS = 0.3


@dataclass(frozen=True)
class _Criterion:
    """One way for a spike not to fit the mean waveform of its cluster: the fields of
    `TrimRule` that hold it, and how the dialog and the preview panel show its threshold."""

    name: str
    # Fields of `TrimRule`: whether the criterion is used, and its threshold.
    use: str
    value: str
    label: str
    # What the spinbox and the slider show: the threshold times `scale`, and its unit.
    scale: float
    suffix: str
    # Range and step of the slider, and largest value of the spinbox, in displayed units.
    minimum: float
    maximum: float
    step: float
    spin_maximum: float
    tooltip: str

    def field(self, rule):
        """The field of a rule that holds the threshold: the distance has one by method."""
        if self.name == 'distance' and rule.distance_method == 'pca':
            return 'max_pca_distance'
        return self.value

    def get(self, rule):
        """The threshold of a rule, in displayed units."""
        return getattr(rule, self.field(rule)) * self.scale

    def text(self, rule):
        """The threshold of a rule as shown, for example `25 %`."""
        return f'{self.get(rule):g}{self.suffix}'


TRIM_CRITERIA = (
    _Criterion(
        'amplitude',
        'use_amplitude',
        'min_amplitude',
        'Missing spike: amplitude below',
        scale=100,
        suffix=' %',
        minimum=1,
        maximum=100,
        step=1,
        spin_maximum=100,
        tooltip='Size of the spike compared with the mean waveform of its cluster: 100 % is '
        'the same size, and near 0 % there is probably no spike.\n'
        'Only spikes that are also unusually small for their cluster count, so that clusters '
        'of small spikes keep theirs.',
    ),
    _Criterion(
        'distance',
        'use_distance',
        'max_distance',
        'Whole waveform: distance above',
        scale=1,
        suffix='',
        minimum=1,
        maximum=40,
        step=0.5,
        spin_maximum=1000,
        tooltip='How much the whole spike differs from its cluster, in (robust) standard '
        'deviations above a typical spike, which is at 0.\n'
        'Finds large, slow deflections that no single sample reveals.',
    ),
    _Criterion(
        'peak',
        'use_peak',
        'n_sds',
        'One sample: deviation above',
        scale=1,
        suffix=' SD',
        minimum=3,
        maximum=100,
        step=1,
        spin_maximum=1000,
        tooltip='Largest difference between the spike and the mean waveform of its cluster at '
        'any one sample of one channel, in standard deviations (SD).\n'
        'Below about 15 SD, many of the spikes found are real ones that overlap a spike of '
        'another unit.',
    ),
)


@dataclass(frozen=True)
class TrimRule:
    """Take out of the clusters the spikes that do not fit the mean waveform of their cluster.

    A spike is taken out when it meets one used criterion or more:

    * its amplitude is below `min_amplitude`, a fraction of the mean waveform (the spike is
      missing);
    * its distance to the mean waveform over all samples and channels is above `max_distance`
      (large deflections that last). `distance_method` tells how the distance is measured:
      `rms` on the waveforms, or `pca` on the features that the sorter saved (the principal
      components of the waveforms), which needs no raw data;
    * it is more than `n_sds` standard deviations away from the mean waveform at one sample of
      one channel (a large and short deflection).

    `outlier_scores()` and `feature_distances()` define these values. Unlike a `NoiseRule`,
    this rule does not mark the cluster as noise.

    """

    # Number of standard deviations. The default is high on purpose: at 10 to 15 SDs, many
    # spikes are real ones that overlap with a spike of another unit.
    n_sds: float = 20
    # Whether to trim the selected clusters only.
    selected_only: bool = False
    # Smallest amplitude, as a fraction of the mean waveform.
    min_amplitude: float = 0.25
    # Largest distance, with each method: their values are not comparable.
    max_distance: float = 10
    max_pca_distance: float = 20
    # Criteria that the rule uses.
    use_peak: bool = True
    use_amplitude: bool = True
    use_distance: bool = True
    # How the distance is measured: a key of `DISTANCE_METHODS`.
    distance_method: str = 'rms'

    def __post_init__(self):
        if self.distance_method not in DISTANCE_METHODS:
            raise ValueError(f'The distance must be one of {", ".join(DISTANCE_METHODS)}.')
        for name, error in (
            ('n_sds', 'The number of standard deviations must be a positive number.'),
            ('max_distance', 'The distance must be a positive number.'),
            ('max_pca_distance', 'The distance must be a positive number.'),
            ('min_amplitude', 'The amplitude must be a fraction above 0, and 1 at most.'),
        ):
            try:
                value = float(getattr(self, name))
            except (TypeError, ValueError):
                raise ValueError(error) from None
            if not 0 < value < float('inf') or (name == 'min_amplitude' and value > 1):
                raise ValueError(error)
            object.__setattr__(self, name, value)
        for name in ('selected_only', 'use_peak', 'use_amplitude', 'use_distance'):
            object.__setattr__(self, name, bool(getattr(self, name)))

    @classmethod
    def peak_only(cls, n_sds=20, selected_only=False):
        """The rule with the criterion of the largest deviation at one sample alone."""
        return cls(
            n_sds=n_sds, selected_only=selected_only, use_amplitude=False, use_distance=False
        )

    @property
    def is_used(self):
        """Whether the rule uses one criterion at least."""
        return self.use_peak or self.use_amplitude or self.use_distance

    @property
    def distance_threshold(self):
        """The largest distance with the method of the rule."""
        return self.max_pca_distance if self.distance_method == 'pca' else self.max_distance

    @property
    def needs_waveforms(self):
        """Whether the rule compares the waveforms of the spikes."""
        return (
            self.use_peak or self.use_amplitude or (self.use_distance and not self.needs_features)
        )

    @property
    def needs_features(self):
        """Whether the rule compares the features of the spikes."""
        return self.use_distance and self.distance_method == 'pca'

    @property
    def condition(self):
        """The spikes that the rule takes, as text, for example `beyond 20 SD`."""
        parts = []
        if self.use_amplitude:
            parts.append(f'below {100 * self.min_amplitude:g}% of the amplitude of the cluster')
        if self.use_distance:
            method = ' (PCA)' if self.distance_method == 'pca' else ''
            parts.append(f'at a distance above {self.distance_threshold:g}{method}')
        if self.use_peak:
            parts.append(f'beyond {self.n_sds:g} SD')
        if not parts:
            return 'matching no criterion'
        return ', '.join(parts[:-1]) + (' or ' if parts[:-1] else '') + parts[-1]

    def matches(self, peak=None, amplitude=None, distance=None):
        """Return which spikes the rule takes, from the arrays of `outlier_scores()`, with the
        distance of `distance_method`. A criterion without its array takes no spike."""
        n = max((len(a) for a in (peak, amplitude, distance) if a is not None), default=0)
        out = np.zeros(n, dtype=bool)
        if self.use_peak and peak is not None:
            out |= np.asarray(peak) > self.n_sds
        if self.use_amplitude and amplitude is not None:
            out |= np.asarray(amplitude) < self.min_amplitude
        if self.use_distance and distance is not None:
            out |= np.asarray(distance) > self.distance_threshold
        return out


_TRIM_FIELDS = (
    'n_sds',
    'selected_only',
    'min_amplitude',
    'max_distance',
    'max_pca_distance',
    'use_peak',
    'use_amplitude',
    'use_distance',
    'distance_method',
)


def trim_rule_to_state(rule):
    """Return the user's choices as a dictionary for the GUI state."""
    return {name: getattr(rule, name) for name in _TRIM_FIELDS}


def trim_rule_from_state(state):
    """Return the rule with the choices saved in a GUI state, or the default ones."""
    try:
        saved = dict(state.get('trim_rule', None) or {})
        return TrimRule(**{name: saved[name] for name in _TRIM_FIELDS if name in saved})
    except (TypeError, ValueError) as e:
        logger.warning('Ignoring the invalid saved trim rule: %s', e)
        return TrimRule()


def _reference_waveform(waveforms):
    """Return the mean and SD of some waveforms at every sample and channel, without the
    artifacts among them.

    Artifacts would increase the SD that should reveal them: among `n` spikes, none can be
    farther than `sqrt(n)` SDs from the mean, so that no spike of a small cluster would ever
    reach a high threshold. The median and the median absolute deviation, which a few artifacts
    do not change, tell which spikes to leave out.

    """
    median = np.median(waveforms, axis=0)
    deviation = np.abs(waveforms - median)
    # The factor gives the SD for a normal distribution.
    robust_sd = 1.4826 * np.median(deviation, axis=0)
    deviation = _max_deviation(deviation, robust_sd)
    kept = waveforms[deviation <= max(_MAX_REFERENCE_DEVIATION, np.median(deviation))]
    return kept.mean(axis=0), kept.std(axis=0, ddof=1)


def _max_deviation(deviation, sd):
    """Return the largest deviation of every spike over samples and channels, in SDs. Points
    that do not vary, for example on a dead channel, are ignored."""
    scaled = np.divide(deviation, sd, out=np.zeros_like(deviation), where=sd > 0)
    return scaled.reshape((len(scaled), -1)).max(axis=1)


def _rms_deviation(deviation, sd):
    """Return the root mean square of the deviation of every spike over samples and channels,
    in SDs. Points that do not vary are ignored."""
    varying = sd > 0
    if not varying.any():
        return np.zeros(len(deviation))
    scaled = deviation[:, varying].astype(np.float64) / sd[varying]
    return np.sqrt(np.mean(scaled**2, axis=1))


@dataclass(frozen=True)
class OutlierReference:
    """What the spikes of a cluster are compared with: see `outlier_reference()`."""

    # Mean and SD of the waveforms at every sample and channel, without the artifacts.
    mean: np.ndarray
    sd: np.ndarray
    # The mean waveform at its largest points, and zero elsewhere.
    template: np.ndarray
    # Median and robust SD of the distances of the reference spikes to the mean waveform.
    distance_median: float
    distance_sd: float
    # Amplitude under which a spike of the cluster is unusually small.
    amplitude_floor: float = float('inf')


def _amplitudes(waveforms, template):
    """Return the factor that fits a template to every waveform best, or ones without
    template."""
    template = template.ravel().astype(np.float64)
    norm = float(template @ template)
    if norm <= 0:
        return np.ones(len(waveforms))
    return waveforms.reshape((len(waveforms), -1)) @ template / norm


def outlier_reference(waveforms):
    """Return the `OutlierReference` of a cluster from the waveforms of some of its spikes, a
    `(n_spikes, n_samples, n_channels)` array."""
    waveforms = np.asarray(waveforms)
    mean, sd = _reference_waveform(waveforms)
    large = np.abs(mean) >= _AMPLITUDE_POINTS * np.abs(mean).max()
    template = np.where(large, mean, 0)
    rms = _rms_deviation(np.abs(waveforms - mean), sd)
    median = float(np.median(rms))
    amplitude = _amplitudes(waveforms, template)
    amplitude_median = np.median(amplitude)
    amplitude_sd = 1.4826 * np.median(np.abs(amplitude - amplitude_median))
    return OutlierReference(
        mean=mean,
        sd=sd,
        template=template,
        distance_median=median,
        distance_sd=float(1.4826 * np.median(np.abs(rms - median))),
        amplitude_floor=float(amplitude_median - _AMPLITUDE_OUTLIER_SDS * amplitude_sd),
    )


def outlier_scores(waveforms, reference):
    """Return three values telling how well some spikes fit the mean waveform of their cluster.

    Parameters
    ----------

    waveforms : array
        A `(n_spikes, n_samples, n_channels)` array.
    reference : OutlierReference
        The mean waveform of the cluster, as given by `outlier_reference()`.

    Returns
    -------

    peak : array
        The distance of every spike from the mean waveform, in standard deviations, at the
        sample and channel where it is the largest.
    amplitude : array
        The amplitude of every spike as a fraction of the mean waveform: the factor that fits
        the mean waveform to the spike best (least squares), at the samples and channels where
        the mean waveform reaches 30% of its peak. It is 1 for a spike like the mean waveform,
        and around 0 when the waveform holds no spike of the cluster. A spike that is not
        unusually small for its cluster, less than 3 robust standard deviations below the
        median amplitude, gets the amplitude 1 at least: in a cluster of small spikes, whose
        amplitudes spread down to zero, a small amplitude does not tell a missing spike.
    distance : array
        The root mean square over all samples and channels of the distance of every spike from
        the mean waveform, in standard deviations, as a number of robust standard deviations
        (from the median absolute deviation) above the median of the cluster. Unlike `peak`, it
        is large for a deflection that lasts or spreads over channels without being extreme
        anywhere.

    """
    waveforms = np.asarray(waveforms)
    n = len(waveforms)
    deviation = np.abs(waveforms - reference.mean)
    peak = _max_deviation(deviation, reference.sd)
    amplitude = _amplitudes(waveforms, reference.template)
    usual = amplitude >= reference.amplitude_floor
    amplitude[usual] = np.maximum(amplitude[usual], 1)
    distance = _rms_deviation(deviation, reference.sd) - reference.distance_median
    if reference.distance_sd > 0:
        distance = distance / reference.distance_sd
    else:
        distance = np.zeros(n)
    return peak, amplitude, distance


def iter_outlier_scores(spike_ids, load_waveforms, batch_size=1000):
    """Compute `outlier_scores()` for the spikes of a cluster, batch by batch.

    The reference is the mean waveform of up to 1000 spikes evenly spaced in the cluster.

    Parameters
    ----------

    spike_ids : array
        The spikes of the cluster.
    load_waveforms : function
        Maps an array of spike ids to a `(n_spikes, n_samples, n_channels)` array, or None when
        the waveforms are not available.
    batch_size : int
        The number of waveforms in memory at once.

    Yields
    ------

    spike_ids, peak, amplitude, distance : arrays
        The spikes of the batch and their scores. The scores are None, and nothing follows,
        when the waveforms are not available.

    """
    spike_ids = np.asarray(spike_ids, dtype=np.int64)
    n = len(spike_ids)
    n_reference = min(n, _N_REFERENCE_SPIKES)
    waveforms = load_waveforms(spike_ids[np.arange(n_reference) * n // n_reference])
    if waveforms is None:
        yield spike_ids[:0], None, None, None
        return
    reference = outlier_reference(waveforms)
    for start in range(0, n, batch_size):
        ids = spike_ids[start : start + batch_size]
        # A small cluster is already loaded.
        if not (len(ids) == n == n_reference):
            waveforms = load_waveforms(ids)
        if waveforms is None:
            yield spike_ids[:0], None, None, None
            return
        yield (ids, *outlier_scores(waveforms, reference))


@dataclass(frozen=True)
class FeatureReference:
    """What the features of the spikes of a cluster are compared with: see
    `feature_reference()`."""

    # Median of every feature, and the features compared: those that most spikes have.
    center: np.ndarray
    dims: np.ndarray
    # Inverse of the covariance of the compared features, without the outliers.
    precision: np.ndarray
    # Median and robust SD of the distances of the reference spikes.
    distance_median: float
    distance_sd: float


def _feature_distance(features, center, dims, precision):
    """Return the Mahalanobis distance of the features of every spike to the center of the
    cluster, NaN for a spike without any of the compared features. The distance of a spike that
    lacks some of them is that of its other features, with the covariance of these features
    alone, scaled to the number of compared features."""
    x = np.asarray(features, dtype=np.float64).reshape((len(features), -1))[:, dims] - center
    known = np.isfinite(x)
    x[~known] = 0
    n_known = known.sum(axis=1)
    squared = np.einsum('ij,jk,ik->i', x, precision, x)
    # The full precision matrix takes the missing features to be at the center, which makes the
    # distance too large when the features are correlated.
    partial = np.flatnonzero((n_known > 0) & (n_known < known.shape[1]))
    if len(partial):
        # There are few patterns of missing features: a sorter saves those of a spike on the
        # channels of its template.
        patterns, index = np.unique(known[partial], axis=0, return_inverse=True)
        index = index.reshape(-1)
        for i, has in enumerate(patterns):
            spikes = partial[index == i]
            # Inverse of the covariance of the known features, from the blocks of the precision.
            across = precision[np.ix_(has, ~has)]
            inner = np.linalg.solve(precision[np.ix_(~has, ~has)], across.T)
            marginal = precision[np.ix_(has, has)] - across @ inner
            y = x[np.ix_(spikes, has)]
            squared[spikes] = np.einsum('ij,jk,ik->i', y, marginal, y)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.sqrt(np.maximum(squared, 0) * known.shape[1] / n_known)


def feature_reference(features):
    """Return the `FeatureReference` of a cluster from the features of some of its spikes, a
    `(n_spikes, n_channels, n_pcs)` array with NaN where a spike has no features, or None if
    too few of them have features."""
    x = np.asarray(features, dtype=np.float64).reshape((len(features), -1))
    known = np.isfinite(x)
    # A sorter saves the features of a spike on a few channels, not the same for all spikes.
    dims = known.mean(axis=0) >= 0.5 if len(x) else np.zeros(x.shape[1], dtype=bool)
    n_dims = int(dims.sum())
    x = x[:, dims]
    x = x[np.isfinite(x).all(axis=1)] if n_dims else x[:0]
    if len(x) < max(MIN_TRIM_SPIKES, n_dims + 2):
        return None
    center = np.median(x, axis=0)
    deviation = np.abs(x - center)
    robust_sd = 1.4826 * np.median(deviation, axis=0)
    # As for the waveforms, the outliers must not widen the covariance that reveals them.
    largest = _max_deviation(deviation[:, :, np.newaxis], robust_sd[:, np.newaxis])
    kept = x[largest <= max(_MAX_REFERENCE_DEVIATION, np.median(largest))]
    if len(kept) < n_dims + 2:
        kept = x
    covariance = np.atleast_2d(np.cov((kept - center).T))
    # Features that hardly vary would otherwise dominate the distance.
    covariance += 1e-3 * np.mean(np.diag(covariance)) * np.eye(n_dims)
    try:
        precision = np.linalg.inv(covariance)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(precision).all():
        return None
    distance = _feature_distance(x, center, np.ones(n_dims, dtype=bool), precision)
    median = float(np.median(distance))
    return FeatureReference(
        center=center,
        dims=dims,
        precision=precision,
        distance_median=median,
        distance_sd=float(1.4826 * np.median(np.abs(distance - median))),
    )


def feature_distances(features, reference):
    """Return how far the features of some spikes are from those of their cluster.

    The features are the principal components of the waveforms that the sorter saved, on the
    channels of the cluster. The distance is the Mahalanobis distance to the median features
    of the cluster, with the covariance of the cluster without its outliers, as a number of
    robust standard deviations above the median distance of the cluster: the same unit as the
    `distance` of `outlier_scores()`, so that one threshold serves both. It is 0 for a spike
    without features.

    Parameters
    ----------

    features : array
        A `(n_spikes, n_channels, n_pcs)` array, with NaN where a spike has no features.
    reference : FeatureReference
        As given by `feature_reference()`.

    """
    distance = _feature_distance(features, reference.center, reference.dims, reference.precision)
    distance = distance - reference.distance_median
    if reference.distance_sd > 0:
        distance = distance / reference.distance_sd
    else:
        distance = np.zeros(len(distance))
    distance[~np.isfinite(distance)] = 0
    return distance


def iter_feature_distances(spike_ids, load_features, batch_size=_FEATURE_BATCH_SIZE):
    """Compute `feature_distances()` for the spikes of a cluster, batch by batch.

    The reference is that of up to 1000 spikes evenly spaced in the cluster.

    Parameters
    ----------

    spike_ids : array
        The spikes of the cluster.
    load_features : function
        Maps an array of spike ids to a `(n_spikes, n_channels, n_pcs)` array, with NaN where
        a spike has no features, or None when the features are not available.
    batch_size : int
        The number of spikes in memory at once.

    Yields
    ------

    spike_ids, distance : arrays
        The spikes of the batch and their distances. `distance` is None, and nothing follows,
        when the features are not available or too few spikes have them.

    """
    spike_ids = np.asarray(spike_ids, dtype=np.int64)
    n = len(spike_ids)
    n_reference = min(n, _N_REFERENCE_SPIKES)
    features = load_features(spike_ids[np.arange(n_reference) * n // n_reference])
    reference = feature_reference(features) if features is not None else None
    if reference is None:
        yield spike_ids[:0], None
        return
    for start in range(0, n, batch_size):
        ids = spike_ids[start : start + batch_size]
        if not (len(ids) == n == n_reference):
            features = load_features(ids)
        if features is None:
            yield spike_ids[:0], None
            return
        yield ids, feature_distances(features, reference)


def iter_artifact_spikes(spike_ids, load_waveforms, n_sds, batch_size=1000):
    """Find the spikes of a cluster that are far from its mean waveform, batch by batch.

    A spike is an artifact if its waveform is more than `n_sds` standard deviations away from
    the mean waveform, above or below it, at one sample of one channel at least. The mean and
    the SD are those of the cluster at that sample and channel, without its artifacts.

    Parameters
    ----------

    spike_ids : array
        The spikes of the cluster.
    load_waveforms : function
        Maps an array of spike ids to a `(n_spikes, n_samples, n_channels)` array, or None when
        the waveforms are not available.
    n_sds : float
        The number of standard deviations.
    batch_size : int
        The number of waveforms in memory at once.

    Yields
    ------

    n_tested, artifacts : int, array
        The number of spikes in the batch, and the ids of the artifacts among them. `artifacts`
        is None, and nothing follows, when the waveforms are not available.

    """
    for ids, peak, _, _ in iter_outlier_scores(spike_ids, load_waveforms, batch_size):
        if peak is None:
            yield 0, None
            return
        yield len(ids), ids[peak > n_sds]


class ClusterScores:
    """The values that a `TrimRule` compares, for every spike of one cluster, computed batch by
    batch and only as far as a rule needs them.

    `advance(rule)` computes one more batch of the values from the waveforms or of the
    distances from the features, whichever the rule needs and lacks, and `taken(rule)` returns
    the spikes that the rule takes among those computed so far. `reasons(rule)` tells what the
    rule needs and the cluster cannot give.

    Parameters
    ----------

    cluster_id : int
    spike_ids : array
        The spikes of the cluster.
    load_waveforms, load_features : functions
        They map an array of spike ids to their waveforms `(n_spikes, n_samples, n_channels)`
        and to their features `(n_spikes, n_channels, n_pcs)`, or return None when these are
        not available. Either function can be None.

    """

    def __init__(self, cluster_id, spike_ids, load_waveforms=None, load_features=None):
        self.cluster_id = cluster_id
        self.spike_ids = np.asarray(spike_ids, dtype=np.int64)
        self.n_total = n = len(self.spike_ids)
        self.too_few = n < MIN_TRIM_SPIKES
        self._loaders = {'waveforms': load_waveforms, 'features': load_features}
        self._iterators = {}
        # Number of spikes that have their values, and why the others cannot have them.
        self.n_scored = {'waveforms': 0, 'features': 0}
        self.missing = {}
        self.peak = np.zeros(n)
        self.amplitude = np.ones(n)
        self.distance = np.zeros(n)
        self.feature_distance = np.zeros(n)

    def _needed(self, rule):
        """The kinds of values that the rule needs and that are not all computed."""
        if self.too_few:
            return []
        needs = {'waveforms': rule.needs_waveforms, 'features': rule.needs_features}
        return [
            kind
            for kind, needed in needs.items()
            if needed and kind not in self.missing and self.n_scored[kind] < self.n_total
        ]

    def pending(self, rule):
        """Whether the rule needs values that `advance()` can still compute."""
        return bool(self._needed(rule))

    def progress(self, rule):
        """Return `(n_done, n_total)`: the spikes with values among those that the rule needs,
        counted once for every kind of values."""
        done = total = 0
        for kind, needed in (
            ('waveforms', rule.needs_waveforms),
            ('features', rule.needs_features),
        ):
            if needed and not self.too_few:
                total += self.n_total
                done += self.n_total if kind in self.missing else self.n_scored[kind]
        return done, total

    def reasons(self, rule):
        """Return why the rule cannot be applied to all the spikes of the cluster, if so."""
        if self.too_few:
            return [f'fewer than {MIN_TRIM_SPIKES} spikes']
        needs = {'waveforms': rule.needs_waveforms, 'features': rule.needs_features}
        reasons = [
            self.missing[kind] for kind, needed in needs.items() if needed and kind in self.missing
        ]
        return list(dict.fromkeys(reasons))

    def fail(self, reason):
        """Give up computing the values of the cluster, for a reason shown to the user."""
        self.missing = {'waveforms': reason, 'features': reason}
        self.n_scored = {'waveforms': 0, 'features': 0}
        self._iterators = {}

    def advance(self, rule):
        """Compute one more batch of the values that the rule needs. Return the number of
        spikes of the batch, 0 when there is nothing left to compute."""
        needed = self._needed(rule)
        if not needed:
            return 0
        kind = needed[0]
        load = self._loaders[kind]
        if kind not in self._iterators and load is not None:
            make = iter_outlier_scores if kind == 'waveforms' else iter_feature_distances
            self._iterators[kind] = make(self.spike_ids, load)
        try:
            ids, *values = next(self._iterators[kind]) if load is not None else (None, None)
        except StopIteration:  # pragma: no cover
            ids, values = None, [None]
        if values[0] is None:
            self.missing[kind] = f'no {kind}'
            self.n_scored[kind] = 0
            self._iterators.pop(kind, None)
            return 0
        i = self.n_scored[kind]
        j = i + len(ids)
        if kind == 'waveforms':
            self.peak[i:j], self.amplitude[i:j], self.distance[i:j] = values
        else:
            self.feature_distance[i:j] = values[0]
        self.n_scored[kind] = j
        if j >= self.n_total:
            self._iterators.pop(kind, None)
        return len(ids)

    def taken(self, rule):
        """Return the spikes that the rule takes among those with values, in the order of
        `spike_ids`."""
        taken = np.zeros(self.n_total, dtype=bool)
        n = self.n_scored['waveforms']
        if n and rule.needs_waveforms:
            taken[:n] = rule.matches(
                peak=self.peak[:n],
                amplitude=self.amplitude[:n],
                distance=None if rule.needs_features else self.distance[:n],
            )
        n = self.n_scored['features']
        if n and rule.needs_features:
            taken[:n] |= rule.matches(distance=self.feature_distance[:n])
        return self.spike_ids[taken]


class RepeatedScores:
    """The spikes that a `TrimRule` takes from one cluster when it is applied again and again to
    the spikes that it leaves, until it takes none.

    The spikes taken in a pass no longer count in the mean waveform and in the spread of the
    cluster, so that the next pass can find spikes that they were hiding. The passes give the
    same spikes as moving the outliers to noise by hand until none is left. A pass that would
    bring the spikes taken to more than half of the cluster is left out and ends the passes:
    the rule then takes the cluster apart rather than cleaning it.

    It has the methods of `ClusterScores`. The passes start again when they get another rule.

    Parameters
    ----------

    first : ClusterScores
        The values of all the spikes of the cluster, for the first pass. They are kept when the
        rule changes, unlike those of the next passes.
    new_scores : function
        Maps an array of spike ids to the `ClusterScores` of these spikes.

    """

    def __init__(self, first, new_scores):
        self.first = first
        self.cluster_id = first.cluster_id
        self.n_total = first.n_total
        self.too_few = first.too_few
        self._new_scores = new_scores
        self._rule = None

    def _follow(self, rule):
        """Start the passes again if the rule is not the one that they used."""
        if rule == self._rule:
            return
        self._rule = rule
        # The spikes taken by every pass that took some.
        self._passes = []
        # The values of the current pass, None after the last one, and why the passes stopped
        # although the rule may take more spikes.
        self._current = self.first
        self._stopped = None
        if not self.first.pending(rule):
            self._end_pass()

    def _end_pass(self):
        """Keep the spikes that the current pass takes, and prepare the next pass."""
        scores, rule = self._current, self._rule
        self._current = None
        if self._passes:
            # Such as waveforms that could not be loaded this time.
            reasons = [r for r in scores.reasons(rule) if r not in self.first.reasons(rule)]
            if reasons:
                self._stopped = reasons[0]
                return
        found = scores.taken(rule)
        if not len(found):
            return
        n_taken = sum(map(len, self._passes)) + len(found)
        too_many = 2 * n_taken > self.n_total
        # The first pass is what the rule takes without repeating it: it is always kept.
        if not too_many or not self._passes:
            self._passes.append(found)
        if too_many:
            self._stopped = 'more than half of the spikes would be moved'
            return
        left = scores.spike_ids[~np.isin(scores.spike_ids, found)]
        if len(left) < MIN_TRIM_SPIKES:
            self._stopped = f'fewer than {MIN_TRIM_SPIKES} spikes are left'
            return
        self._current = self._new_scores(left)

    def pending(self, rule):
        """Whether another batch of values, or another pass, is needed."""
        self._follow(rule)
        return self._current is not None

    def progress(self, rule):
        """Return `(n_done, n_total)` for the current pass, as `ClusterScores.progress()`."""
        self._follow(rule)
        if self._current is not None:
            return self._current.progress(rule)
        _, total = self.first.progress(rule)
        return total, total

    def reasons(self, rule):
        """Return why the rule cannot be applied to all the spikes of the cluster, or not until
        it takes none, if so."""
        self._follow(rule)
        reasons = self.first.reasons(rule)
        if self._stopped:
            n = len(self._passes)
            passes = 'pass' if n == 1 else 'passes'
            reasons = [*reasons, f'stopped after {n} {passes}, {self._stopped}']
        return reasons

    def fail(self, reason):
        """Give up computing the values of the current pass."""
        if self._current is not None:
            self._current.fail(reason)

    def advance(self, rule):
        """Compute one more batch of the current pass. Return the number of spikes of the
        batch."""
        self._follow(rule)
        if self._current is None:
            return 0
        n = self._current.advance(rule)
        if not self._current.pending(rule):
            self._end_pass()
        return n

    def taken_by_pass(self, rule):
        """Return the spikes of every pass done so far that took some, or those found so far
        during the first pass."""
        self._follow(rule)
        if self._passes or self._current is None:
            return list(self._passes)
        found = self.first.taken(rule)
        return [found] if len(found) else []

    def taken(self, rule):
        """Return the spikes that the rule takes in the passes done so far."""
        passes = self.taken_by_pass(rule)
        return np.concatenate(passes) if passes else self.first.spike_ids[:0]


# -----------------------------------------------------------------------------
# Dialog
# -----------------------------------------------------------------------------


class _RuleRow:
    """The widgets of one rule: a check box, a direction, a threshold and an apply button."""

    def __init__(self, rule, dialog):
        self._rule = rule

        self.enabled = QCheckBox(rule.label, dialog)
        self.enabled.setChecked(rule.enabled)
        self.enabled.setToolTip('Use this rule when you press "Apply checked rules"')

        self.direction = QComboBox(dialog)
        self.direction.addItems(list(_DIRECTIONS))
        self.direction.setCurrentText(rule.direction)
        self.direction.setToolTip('Mark clusters below or above this threshold')

        if rule.integer:
            self.threshold = QSpinBox(dialog)
            self.threshold.setRange(1, 10**9)
            self.threshold.setSingleStep(10)
        else:
            self.threshold = QDoubleSpinBox(dialog)
            self.threshold.setDecimals(2)
            self.threshold.setRange(0.01, 1e9)
        self.threshold.setValue(rule.threshold)
        self.threshold.setToolTip('Threshold. Clusters exactly at this value are not marked')

        self.apply = QToolButton(dialog)
        self.apply.setIcon(get_icon('noise'))
        self.apply.setAutoRaise(True)

        self.widgets = (self.enabled, self.direction, self.threshold, self.apply)

    def rule(self):
        """Return the rule as entered."""
        return replace(
            self._rule,
            enabled=self.enabled.isChecked(),
            direction=self.direction.currentText(),
            threshold=self.threshold.value(),
        )


def _method_combo(parent):
    """Return a box to choose how the distance is measured."""
    combo = QComboBox(parent)
    combo.addItems(list(DISTANCE_METHODS.values()))
    combo.setToolTip(_wrap_tooltip(_METHOD_TOOLTIP))
    return combo


def _method_index(method):
    return list(DISTANCE_METHODS).index(method)


class _TrimRow:
    """The widgets of the trim rule: a check box and a threshold for every criterion, the
    clusters to trim, an apply button and the button of the outlier preview."""

    _SCOPES = ('all clusters', 'selected clusters')

    def __init__(self, rule, dialog):
        # The check box and the threshold of every criterion, by name.
        self.use = {}
        self.thresholds = {}
        for criterion in TRIM_CRITERIA:
            use = self.use[criterion.name] = QCheckBox(criterion.label, dialog)
            use.setToolTip(_wrap_tooltip(criterion.tooltip))
            spin = self.thresholds[criterion.name] = QDoubleSpinBox(dialog)
            spin.setDecimals(1 if criterion.step < 1 or criterion.name == 'peak' else 0)
            spin.setRange(
                criterion.minimum if criterion.name != 'peak' else 1, criterion.spin_maximum
            )
            spin.setSingleStep(criterion.step)
            spin.setSuffix(criterion.suffix)
            spin.setToolTip(_wrap_tooltip(criterion.tooltip))
            use.toggled.connect(spin.setEnabled)
        self.n_sds = self.thresholds['peak']
        self.method = _method_combo(dialog)
        self.use['distance'].toggled.connect(self.method.setEnabled)
        # The thresholds that are not shown: the distance of the other method.
        self._rule = rule

        self.scope = QComboBox(dialog)
        self.scope.addItems(self._SCOPES)
        self.scope.setToolTip(
            _wrap_tooltip(
                'Which clusters to take spikes from.\n'
                f'Skipped: noise clusters, clusters with fewer than {MIN_TRIM_SPIKES} spikes, '
                'and clusters that would lose more than half of their spikes.'
            )
        )

        self.apply = QToolButton(dialog)
        self.apply.setIcon(get_icon('split'))
        self.apply.setAutoRaise(True)

        self.preview = QPushButton('Preview on the selected clusters', dialog)
        self.preview.setCheckable(True)
        self.preview.setAutoDefault(False)

        self.widgets = (
            *self.use.values(),
            *self.thresholds.values(),
            self.method,
            self.scope,
            self.apply,
            self.preview,
        )
        self.set_rule(rule)

    def set_rule(self, rule):
        """Show a rule, without telling that the user changed it."""
        self._rule = rule
        setters = [
            (self.scope, self.scope.setCurrentIndex, int(rule.selected_only)),
            (self.method, self.method.setCurrentIndex, _method_index(rule.distance_method)),
        ]
        for criterion in TRIM_CRITERIA:
            use, spin = self.use[criterion.name], self.thresholds[criterion.name]
            setters.append((use, use.setChecked, getattr(rule, criterion.use)))
            setters.append((spin, spin.setValue, criterion.get(rule)))
        for widget, set_value, value in setters:
            blocked = widget.blockSignals(True)
            set_value(value)
            widget.blockSignals(blocked)
        for name, use in self.use.items():
            self.thresholds[name].setEnabled(use.isEnabled() and use.isChecked())
        use = self.use['distance']
        self.method.setEnabled(use.isEnabled() and use.isChecked())

    def rule(self):
        """Return the rule as entered."""
        method = list(DISTANCE_METHODS)[self.method.currentIndex()]
        if method != self._rule.distance_method:
            # The threshold shown is that of the other method: show the one of this method.
            self.set_rule(
                replace(self.rule_with(self._rule.distance_method), distance_method=method)
            )
        return self.rule_with(method)

    def rule_with(self, method):
        """Return the rule with the thresholds shown, the distance being that of a method."""
        rule = replace(self._rule, distance_method=method)
        values = {'selected_only': self.scope.currentIndex() == 1}
        for criterion in TRIM_CRITERIA:
            values[criterion.use] = self.use[criterion.name].isChecked()
            values[criterion.field(rule)] = (
                self.thresholds[criterion.name].value() / criterion.scale
            )
        return replace(rule, **values)


class NoiseRulesDialog(QDialog):
    """Edit the noise rules, and apply one of them or all the checked ones. Below them, the trim
    rule takes artifact spikes out of clusters, and is always applied alone.

    The dialog is not modal: the tables and views stay usable while it is open.

    """

    # Emitted with every rule when the user changes one of them.
    rules_changed = pyqtSignal(object)
    # Emitted with the rules to apply.
    apply_requested = pyqtSignal(object)
    # Emitted when the user changes whether the clusters predicted good are left out.
    skip_predicted_good_changed = pyqtSignal(bool)
    # Emitted with the trim rule when the user changes it, and to apply it.
    trim_rule_changed = pyqtSignal(object)
    trim_requested = pyqtSignal(object)
    # Emitted when the user starts or stops the outlier preview, with whether it starts.
    preview_requested = pyqtSignal(bool)

    def __init__(
        self,
        rules,
        trim_rule=None,
        can_trim=True,
        parent=None,
        skip_predicted_good=False,
        has_predictions=False,
    ):
        super().__init__(parent)
        self.setObjectName('noise-rules')
        self.setWindowTitle('Noise rules')
        self.setModal(False)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('Mark clusters as noise by:', self))
        grid = QGridLayout()
        layout.addLayout(grid)
        self.rows = {}
        for i, rule in enumerate(rules):
            row = self.rows[rule.name] = _RuleRow(rule, self)
            for column, widget in enumerate(row.widgets):
                grid.addWidget(widget, i, column)
            row.enabled.toggled.connect(self._on_change)
            row.direction.currentTextChanged.connect(self._on_change)
            row.threshold.valueChanged.connect(self._on_change)
            row.apply.clicked.connect(lambda _, row=row: self.apply_requested.emit((row.rule(),)))

        self.skip_predicted_good = QCheckBox('Only clusters not predicted good', self)
        # Without predictions, the box shows that the rules apply to all clusters.
        self.skip_predicted_good.setChecked(skip_predicted_good and has_predictions)
        self.skip_predicted_good.setEnabled(has_predictions)
        self.skip_predicted_good.setToolTip(
            'Leave out the clusters that the unit classifier predicts to be good (`pred` '
            'column), whichever button applies the rules'
            if has_predictions
            else 'Unavailable: no classifier predictions for this dataset'
        )
        self.skip_predicted_good.toggled.connect(self._on_skip_change)
        layout.addWidget(self.skip_predicted_good)

        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.apply_checked = QPushButton('Apply checked rules', self)
        self.apply_checked.clicked.connect(
            lambda: self.apply_requested.emit(tuple(r for r in self.rules() if r.enabled))
        )
        buttons.addStretch(1)
        buttons.addWidget(self.apply_checked)

        line = QFrame(self)
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        layout.addWidget(line)
        label = QLabel(
            'Move single spikes that do not fit the mean waveform of their cluster to a new '
            'noise cluster. The clusters keep their group. A spike is moved if:',
            self,
        )
        label.setWordWrap(True)
        layout.addWidget(label)
        row = self.trim_row = _TrimRow(trim_rule or TrimRule(), self)
        grid = QGridLayout()
        layout.addLayout(grid)
        for i, criterion in enumerate(TRIM_CRITERIA):
            grid.addWidget(row.use[criterion.name], i, 0)
            grid.addWidget(row.thresholds[criterion.name], i, 1)
            if criterion.name == 'distance':
                grid.addWidget(row.method, i, 2)
            row.use[criterion.name].toggled.connect(self._on_trim_change)
            row.thresholds[criterion.name].valueChanged.connect(self._on_trim_change)
        row.method.currentIndexChanged.connect(self._on_trim_change)
        grid.setColumnStretch(3, 1)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        buttons.addWidget(QLabel('Trim', self))
        buttons.addWidget(row.scope)
        buttons.addWidget(row.apply)
        buttons.addStretch(1)
        buttons.addWidget(row.preview)
        unavailable = 'Unavailable: this dataset has no spike waveforms or features'
        for widget in row.widgets:
            widget.setEnabled(can_trim)
            if not can_trim:
                widget.setToolTip(unavailable)
        row.set_rule(row.rule())
        row.preview.setToolTip(
            'Show the spikes that would be moved in orange, and adjust the thresholds.\n'
            'Nothing changes until you move them.'
            if can_trim
            else unavailable
        )
        row.scope.currentIndexChanged.connect(self._on_trim_change)
        row.apply.clicked.connect(lambda: self.trim_requested.emit(self.trim_row.rule()))
        row.preview.clicked.connect(self.preview_requested.emit)
        self._can_trim = can_trim

        # The result of the last rules applied.
        self.message = QLabel(self)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)

        close = QPushButton('Close', self)
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        buttons.addStretch(1)
        buttons.addWidget(close)
        for button in (self.apply_checked, close):
            # Enter in a threshold box must not press a button.
            button.setAutoDefault(False)
        self._update_buttons()
        if can_trim:
            self._update_trim_button()

    def rules(self):
        """Return every rule as entered."""
        return tuple(row.rule() for row in self.rows.values())

    def _on_change(self, *args):
        self._update_buttons()
        self.rules_changed.emit(self.rules())

    def _on_skip_change(self, checked):
        self._update_buttons()
        self.skip_predicted_good_changed.emit(checked)

    def _on_trim_change(self, *args):
        self._update_trim_button()
        self.trim_rule_changed.emit(self.trim_row.rule())

    def set_trim_rule(self, rule):
        """Show a trim rule changed elsewhere, in the outlier preview."""
        self.trim_row.set_rule(rule)
        if self._can_trim:
            self._update_trim_button()

    def set_preview_checked(self, checked):
        """Show whether the outlier preview is on."""
        self.trim_row.preview.setChecked(checked)

    def _update_trim_button(self):
        row = self.trim_row
        rule = row.rule()
        row.apply.setEnabled(rule.is_used)
        clusters = 'the selected clusters' if rule.selected_only else 'all clusters'
        row.apply.setToolTip(
            f'Move spikes from {clusters} to a new noise cluster, if they are\n{rule.condition}'
            if rule.is_used
            else 'Check at least one criterion first'
        )

    def _update_buttons(self):
        rules = self.rules()
        skipped = ', except those predicted good' if self.skip_predicted_good.isChecked() else ''
        for rule in rules:
            self.rows[rule.name].apply.setToolTip(
                f'Mark every cluster with {rule.condition} as noise{skipped}'
            )
        self.apply_checked.setToolTip(
            f'Mark every cluster that matches at least one checked rule as noise{skipped}'
        )
        self.apply_checked.setEnabled(any(rule.enabled for rule in rules))


# -----------------------------------------------------------------------------
# Outlier preview panel
# -----------------------------------------------------------------------------


class _ThresholdSlider:
    """The widgets of one criterion in the preview panel: a check box, a slider and the
    threshold as text. The slider keeps a threshold outside its range until it is moved."""

    def __init__(self, criterion, panel):
        self.criterion = criterion
        self.use = QCheckBox(criterion.label, panel)
        self.use.setToolTip(_wrap_tooltip(criterion.tooltip))
        self.slider = QSlider(Qt.Horizontal, panel)
        self.slider.setRange(
            0, int(round((criterion.maximum - criterion.minimum) / criterion.step))
        )
        self.slider.setSingleStep(1)
        self.slider.setPageStep(5)
        self.slider.setMinimumWidth(160)
        self.slider.setToolTip(_wrap_tooltip(f'{criterion.tooltip}\n{_SLIDER_TOOLTIP}'))
        self.text = QLabel(panel)
        self.text.setMinimumWidth(48)
        # Keys go to the shortcuts of the main window: these widgets take the mouse only.
        for widget in (self.use, self.slider):
            widget.setFocusPolicy(Qt.NoFocus)
        self.value = None

    def position(self, value):
        """The slider position nearest to a threshold."""
        c = self.criterion
        return int(round((value * c.scale - c.minimum) / c.step))

    def set(self, rule):
        """Show the threshold of a rule."""
        c = self.criterion
        self.value = c.get(rule) / c.scale
        used = getattr(rule, c.use)
        for widget, set_value, value in (
            (self.use, self.use.setChecked, used),
            (self.slider, self.slider.setValue, self.position(self.value)),
        ):
            blocked = widget.blockSignals(True)
            set_value(value)
            widget.blockSignals(blocked)
        self.slider.setEnabled(used)
        self.text.setEnabled(used)
        self.text.setText(c.text(rule))

    def moved(self):
        """Take the threshold from the slider, after the user has moved it."""
        c = self.criterion
        self.value = (c.minimum + self.slider.value() * c.step) / c.scale


class OutlierPreviewPanel(QWidget):
    """The thresholds of the outlier preview, as sliders, with how to use the preview.

    A tool window over the GUI, which never takes the keyboard: the shortcuts of the GUI keep
    working while it is shown. Every slider moves by dragging it or with the mouse wheel over
    it. `adjust()` moves the slider of the target criterion, the last one that the user
    changed, shown in bold, for a gesture made in a view.

    """

    # Emitted with the rule when the user changes a threshold or checks a criterion.
    rule_changed = pyqtSignal(object)
    # Emitted when the user checks or unchecks the box that repeats the rule.
    repeat_changed = pyqtSignal(bool)
    # Emitted when the user asks to move the previewed spikes to noise, and to leave.
    apply_requested = pyqtSignal()
    closed = pyqtSignal()

    def __init__(self, rule, parent=None, toggle_key='', apply_key='', wheel_gesture=''):
        super().__init__(parent, Qt.Tool)
        self.setObjectName('outlier-preview')
        self.setWindowTitle('Outlier preview')
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self._rule = rule
        self.target = TRIM_CRITERIA[0].name
        self._wheel_gesture = wheel_gesture

        layout = QVBoxLayout(self)
        self.instructions = QLabel(self._instructions(toggle_key, apply_key), self)
        self.instructions.setWordWrap(True)
        self.instructions.setTextFormat(Qt.RichText)
        layout.addWidget(self.instructions)

        grid = QGridLayout()
        layout.addLayout(grid)
        self.rows = {}
        for i, criterion in enumerate(TRIM_CRITERIA):
            row = self.rows[criterion.name] = _ThresholdSlider(criterion, self)
            for column, widget in enumerate((row.use, row.slider, row.text)):
                grid.addWidget(widget, i, column)
            row.slider.valueChanged.connect(lambda _, row=row: self._on_moved(row))
            row.use.toggled.connect(lambda _, row=row: self._on_change(row))
        grid.setColumnStretch(1, 1)
        # How the distance is measured, below its slider.
        self.method = _method_combo(self)
        self.method.setFocusPolicy(Qt.NoFocus)
        self.method.currentIndexChanged.connect(self._on_method)
        method = QHBoxLayout()
        layout.addLayout(method)
        method.addWidget(QLabel('Distance measured with the', self))
        method.addWidget(self.method)
        method.addStretch(1)
        self.repeat = QCheckBox('Repeat until no outlier is left', self)
        self.repeat.setToolTip(_wrap_tooltip(_REPEAT_TOOLTIP))
        self.repeat.setFocusPolicy(Qt.NoFocus)
        self.repeat.toggled.connect(self.repeat_changed)
        layout.addWidget(self.repeat)

        # What the rule finds in the selected clusters.
        self.summary = QLabel(self)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.apply = QPushButton(self)
        self.apply.setToolTip(
            'Move the orange spikes to a new noise cluster'
            + (f' ({apply_key})' if apply_key else '')
        )
        self.apply.clicked.connect(self.apply_requested.emit)
        self.leave = QPushButton('Leave the preview', self)
        self.leave.setToolTip(
            'Stop the preview without moving any spike'
            + (f' ({toggle_key})' if toggle_key else '')
        )
        self.leave.clicked.connect(self.close)
        buttons.addWidget(self.apply)
        buttons.addStretch(1)
        buttons.addWidget(self.leave)
        for button in (self.apply, self.leave):
            button.setFocusPolicy(Qt.NoFocus)

        self.set_rule(rule)
        self.set_summary('', 0)

    def _instructions(self, toggle_key, apply_key):
        wheel = (
            f'<li>In the Waveform View, <b>{self._wheel_gesture}</b> changes the threshold in '
            'bold, the last one changed here.</li>'
            if self._wheel_gesture
            else ''
        )
        apply = f' (<b>{apply_key}</b>)' if apply_key else ''
        leave = f'<b>{toggle_key}</b> or ' if toggle_key else ''
        return (
            'The spikes drawn in <b style="color: #ff661a">orange</b> in every view do not fit '
            'the mean waveform of their cluster. Nothing changes until you move them.'
            '<ul style="margin-left: -24px">'
            '<li><b>Drag a slider</b>, or <b>scroll the mouse wheel</b> over it, to change a '
            'threshold. Uncheck a criterion to ignore it.</li>'
            f'{wheel}'
            f'<li><b>Move to noise</b>{apply} moves the orange spikes to a new noise cluster. '
            'Undo puts them back.</li>'
            '<li>The preview follows the selected clusters. Leave it with '
            f'{leave}the button below.</li>'
            '</ul>'
        )

    def rule(self):
        """Return the rule as set."""
        return self._rule

    def set_rule(self, rule):
        """Show a rule, without telling that the user changed it."""
        self._rule = rule
        for row in self.rows.values():
            row.set(rule)
        blocked = self.method.blockSignals(True)
        self.method.setCurrentIndex(_method_index(rule.distance_method))
        self.method.blockSignals(blocked)
        self.method.setEnabled(rule.use_distance)
        self._show_target()

    def set_repeat(self, repeat):
        """Check or uncheck the box that repeats the rule, without telling that the user did."""
        blocked = self.repeat.blockSignals(True)
        self.repeat.setChecked(repeat)
        self.repeat.blockSignals(blocked)

    def set_summary(self, text, n_spikes, can_apply=None):
        """Show what the rule finds, and how many spikes the apply button would move."""
        self.summary.setText(text)
        spikes = 'spike' if n_spikes == 1 else 'spikes'
        self.apply.setText(f'Move {n_spikes:,} {spikes} to noise' if n_spikes else 'Move to noise')
        self.apply.setEnabled(bool(n_spikes) if can_apply is None else bool(can_apply))
        # A window does not follow the height of wrapped text: a long summary would cut the
        # instructions. It only grows, not to jump while the sliders move.
        height = self.layout().totalHeightForWidth(self.width())
        if height > self.height():
            self.resize(self.width(), height)

    def adjust(self, steps, name=None):
        """Move the slider of a criterion, by default the target one, by a number of steps.
        Return whether the threshold changed."""
        row = self.rows[name or self.target]
        if not row.use.isChecked():
            return False
        before = row.slider.value()
        row.slider.setValue(before + int(steps))
        return row.slider.value() != before

    def _show_target(self):
        for name, row in self.rows.items():
            font = row.use.font()
            font.setBold(name == self.target)
            row.use.setFont(font)

    def _on_moved(self, row):
        row.moved()
        self._on_change(row)

    def _on_change(self, row):
        self.target = row.criterion.name
        values = {}
        for other in self.rows.values():
            values[other.criterion.use] = other.use.isChecked()
            values[other.criterion.field(self._rule)] = other.value
        self.set_rule(replace(self._rule, **values))
        self.rule_changed.emit(self._rule)

    def _on_method(self, index):
        self.target = 'distance'
        self.set_rule(replace(self._rule, distance_method=list(DISTANCE_METHODS)[index]))
        self.rule_changed.emit(self._rule)

    def closeEvent(self, e):
        self.closed.emit()
        super().closeEvent(e)
