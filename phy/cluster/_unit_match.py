"""Match the units of two sorted recordings of the same probe (chronic recordings).

Given two datasets sorted separately, for instance two days of a chronic implant, propose which
units are the same neuron. Everything here reads the datasets and returns tables: nothing is
written to either dataset, and no cluster id or group is changed.

Method, for a pair of sessions A and B:

1. Each unit is summarized from the saved curation and the sorter's templates only (no raw
   data): its mean template waveform (templates averaged over its spikes, each scaled by the
   spike's template amplitude), its position (center of mass of the channel positions, weighted
   by the squared peak-to-peak amplitude), its amplitude (largest peak-to-peak amplitude), the
   waveform on its peak channel, its firing rate and its autocorrelogram.
2. Channels are matched between sessions by their positions in µm, not by their indices, so
   sessions with different excluded channels are compared on the channels both have.
3. A rigid shift of the probe between the sessions is estimated: each unit votes with its
   displacement to the unit of the other session whose peak-channel waveform and amplitude
   are most like its own (if that is mutual), and the shift is the median displacement of
   the pairs around the most voted displacement, then of the accepted matches. The shift is removed:
   positions are compared after subtracting it, and the channel of B compared with a channel of
   A is the one nearest to that channel's position plus the shift.
4. Pairs closer than `max_distance_um` are candidates. Each gets a score in [0, 1], the weighted
   mean of the components that could be computed (`DEFAULT_WEIGHTS`).
5. Matches are a one-to-one assignment maximizing the total score
   (`scipy.optimize.linear_sum_assignment`) among candidates scoring at least `threshold`,
   except that two pairs just above it do not replace a much better one (`assign()`). For
   each match the best score of either unit with any other unit, the runner-up, is reported.

`split_half_control()` is a control within one session: the spikes of each unit are split in two
halves in time, and the halves are matched like two sessions.

"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from phylib.utils import Bunch
from scipy.optimize import linear_sum_assignment

from phy.utils._cluster_files import resolve_model_metadata

from ._metrics import estimated_autocorrelogram, waveform_shape_similarity

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------

# Weights of the components of the score. The score of a pair is the mean of its components
# weighted by these, over the components that could be computed for the pair.
DEFAULT_WEIGHTS = {
    # Cosine similarity c of the mean waveforms on the shared channels (shape and footprint),
    # rescaled as 2 c - 1 and clipped at 0: neighbouring neurons recorded on the same channels
    # commonly reach 0.5 to 0.9, so the lower half of the range tells nothing apart.
    'waveform': 0.40,
    # exp(-(d / sigma)^2 / 2) of the distance d between positions, sigma = max_distance_um / 3.
    'distance': 0.25,
    # Correlation of the autocorrelogram shapes (0 to 100 ms).
    'acg': 0.15,
    # Cosine similarity of the waveforms on each unit's own peak channel.
    'peak_shape': 0.10,
    # Smaller amplitude over larger amplitude.
    'amplitude': 0.10,
}
COMPONENTS = tuple(DEFAULT_WEIGHTS)

GROUP_CHOICES = ('good', 'all')

# Autocorrelogram: bins on one side of the center, and their width in seconds.
ACG_N_BINS = 100
ACG_BIN = 1e-3
# Largest expected number of pairs of spikes counted for one autocorrelogram.
ACG_MAX_PAIRS = 1_000_000
# Fewest pairs of spikes in the autocorrelogram for its shape to be compared.
ACG_MIN_PAIRS = 200

# Fewest spikes of a unit for it to take part in the split-half control.
CONTROL_MIN_SPIKES = 40
CONTROL_THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)

# Votes for the probe shift: pairs alike at least this much.
_SHIFT_MIN_PEAK_SHAPE = 0.9
_SHIFT_MIN_AMPLITUDE_RATIO = 0.6
_SHIFT_BIN_UM = 5.0
_SHIFT_MIN_PAIRS = 5


@dataclass(frozen=True)
class MatchParams:
    """Parameters of the matching.

    threshold : float
        Lowest score of an accepted match, between 0 and 1.
    max_distance_um : float
        Largest distance between the positions of two candidate units, after removing the
        probe shift, in µm.
    max_shift_um : float
        Largest probe shift looked for, in µm. 0 means no shift is estimated.
    max_lag_ms : float
        Largest time shift between two waveforms being compared, in ms.
    n_channels : int
        Largest number of channels of each unit, by decreasing amplitude, in a waveform
        comparison.
    weights : dict
        Weight of each component of the score.

    """

    threshold: float = 0.8
    max_distance_um: float = 40.0
    max_shift_um: float = 50.0
    max_lag_ms: float = 0.25
    n_channels: int = 12
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    def __post_init__(self):
        if not 0 <= self.threshold <= 1:
            raise ValueError('The threshold must be between 0 and 1.')
        if not self.max_distance_um > 0:
            raise ValueError('The largest distance must be positive (µm).')
        if self.max_shift_um < 0:
            raise ValueError('The largest probe shift cannot be negative (µm).')
        unknown = set(self.weights) - set(COMPONENTS)
        if unknown:
            raise ValueError(f'Unknown score components: {sorted(unknown)}.')
        if not any(w > 0 for w in self.weights.values()) or any(
            w < 0 for w in self.weights.values()
        ):
            raise ValueError('The weights must be positive or zero, and not all zero.')


# ------------------------------------------------------------------------------
# Units of one session
# ------------------------------------------------------------------------------


@dataclass
class SessionUnits:
    """The units of one session, as the matching sees them.

    label : str
        Short name of the session.
    path : str
        The session's `params.py`, or an empty string.
    unit_ids : array, (n_units,)
    channel_positions : array, (n_channels, 2)
        Positions of the session's channels, in µm.
    sample_rate : float
    channels : list of arrays
        For each unit, the channels of its mean waveform, by decreasing amplitude.
    waveforms : list of arrays, (n_samples, n_unit_channels)
        For each unit, its mean waveform on `channels`.
    n_spikes : array, (n_units,)
    firing_rate : array, (n_units,)
        Spikes per second over the recording. NaN when unknown.
    acg : array, (n_units, ACG_N_BINS)
        Autocorrelogram shapes, NaN for units with too few spikes.
    groups : list
        The group of each unit (`good`, `mua`, `unsorted`, `noise` or None).
    n_without_template : int
        Units left out because the dataset has no template for them.

    """

    label: str
    path: str
    unit_ids: np.ndarray
    channel_positions: np.ndarray
    sample_rate: float
    channels: list
    waveforms: list
    n_spikes: np.ndarray
    firing_rate: np.ndarray
    acg: np.ndarray
    groups: list = field(default_factory=list)
    n_without_template: int = 0

    def __len__(self):
        return len(self.unit_ids)

    @property
    def n_samples(self):
        return self.waveforms[0].shape[0] if self.waveforms else 0

    @property
    def amplitude(self):
        """Largest peak-to-peak amplitude of each unit's mean waveform (template units)."""
        return np.array([np.ptp(w[:, 0]) if w.size else np.nan for w in self.waveforms])

    @property
    def peak_waveforms(self):
        """Each unit's mean waveform on its peak channel, `(n_units, n_samples)`."""
        if not self.waveforms:
            return np.zeros((0, 0))
        return np.stack([w[:, 0] for w in self.waveforms]).astype(np.float64)

    def positions(self, channel_mask=None):
        """Position of each unit in µm: the center of mass of the channel positions, weighted
        by the squared peak-to-peak amplitude, over the unit's channels allowed by
        `channel_mask`. NaN for a unit with no signal on these channels."""
        out = np.full((len(self), 2), np.nan)
        for i, (channels, waveform) in enumerate(zip(self.channels, self.waveforms)):
            weights = np.ptp(waveform, axis=0).astype(np.float64) ** 2
            if channel_mask is not None:
                weights = weights * channel_mask[channels]
            total = weights.sum()
            if total > 0:
                out[i] = weights @ self.channel_positions[channels] / total
        return out

    def dense(self, i, channel_ids):
        """Mean waveform of unit `i` on the given channels; zero where the unit has none."""
        channels, waveform = self.channels[i], self.waveforms[i]
        out = np.zeros((waveform.shape[0], len(channel_ids)), dtype=np.float64)
        column = {int(c): k for k, c in enumerate(channels)}
        for k, c in enumerate(channel_ids):
            if int(c) in column:
                out[:, k] = waveform[:, column[int(c)]]
        return out


def acg_shape(spike_times):
    """Return the shape of a spike train's autocorrelogram from 0 to 100 ms, or None when the
    train has too few spikes for it.

    The autocorrelogram (1 ms bins, estimated from a deterministic random subset of the spikes
    of very large units) is smoothed over three bins and divided by its mean.

    """
    spike_times = np.asarray(spike_times, dtype=np.float64)
    if len(spike_times) < 2:
        return None
    # One more bin on each side: the window stops at the center of the outermost bin, which has
    # half of its pairs only.
    acg = estimated_autocorrelogram(
        spike_times, max_pairs=ACG_MAX_PAIRS, nbins=ACG_N_BINS + 1, tbin=ACG_BIN
    )
    counts = np.asarray(acg.K, dtype=np.float64)[ACG_N_BINS + 2 : -1]
    if counts.sum() < ACG_MIN_PAIRS:
        return None
    smooth = np.convolve(np.pad(counts, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')
    return smooth / smooth.mean()


def _keep_group(group, groups):
    if groups == 'good':
        return group == 'good'
    if groups == 'all':
        return group != 'noise'
    raise ValueError(f'`groups` must be one of {GROUP_CHOICES}, not {groups!r}.')


def _units_from_spikes(model, spike_ids_by_unit, max_channels, template_cache):
    """Mean waveform of each unit: `(channels, waveform)` or None without template."""
    spike_templates = np.asarray(model.spike_templates)
    amplitudes = getattr(model, 'amplitudes', None)
    n_channels = model.n_channels
    sparse = getattr(model, 'sparse_templates', None)
    stored_sparse = sparse is not None and sparse.cols is not None
    all_channels = {} if stored_sparse else {'channel_ids': np.arange(n_channels)}
    out = []
    for spike_ids in spike_ids_by_unit:
        templates = spike_templates[spike_ids]
        weights = None if amplitudes is None else np.asarray(amplitudes[spike_ids], np.float64)
        sums = np.bincount(templates, weights=weights)
        dense = None
        for template_id in np.flatnonzero(sums):
            template_id = int(template_id)
            if template_id not in template_cache:
                # Every channel of a template stored densely: by default the model keeps
                # only the channels of the peak channel's shank that are close to it.
                template_cache[template_id] = model.get_template(template_id, **all_channels)
            template = template_cache[template_id]
            if template is None:
                continue
            if dense is None:
                dense = np.zeros((template.template.shape[0], n_channels), dtype=np.float64)
            dense[:, template.channel_ids] += sums[template_id] * template.template
        if dense is None or len(spike_ids) == 0:
            out.append(None)
            continue
        dense /= len(spike_ids)
        ptp = np.ptp(dense, axis=0)
        order = np.argsort(-ptp, kind='stable')[:max_channels]
        order = order[ptp[order] > 0]
        if not len(order):
            out.append(None)
            continue
        out.append((order.astype(np.int64), dense[:, order].astype(np.float32)))
    return out


def _session(model, label, path, unit_ids, spike_ids_by_unit, groups, max_channels, cache):
    spike_times = np.asarray(model.spike_times, dtype=np.float64)
    duration = float(getattr(model, 'duration', 0) or 0)
    units = _units_from_spikes(model, spike_ids_by_unit, max_channels, cache)
    keep = [k for k, unit in enumerate(units) if unit is not None]
    acg = np.full((len(keep), ACG_N_BINS), np.nan)
    for row, k in enumerate(keep):
        shape = acg_shape(spike_times[spike_ids_by_unit[k]])
        if shape is not None:
            acg[row] = shape
    n_spikes = np.array([len(spike_ids_by_unit[k]) for k in keep], dtype=np.int64)
    return SessionUnits(
        label=label,
        path=path,
        unit_ids=np.array([unit_ids[k] for k in keep], dtype=np.int64),
        channel_positions=np.asarray(model.channel_positions, dtype=np.float64)[:, :2],
        sample_rate=float(model.sample_rate),
        channels=[units[k][0] for k in keep],
        waveforms=[units[k][1] for k in keep],
        n_spikes=n_spikes,
        firing_rate=n_spikes / duration if duration > 0 else np.full(len(keep), np.nan),
        acg=acg,
        groups=[groups[k] for k in keep],
        n_without_template=len(units) - len(keep),
    )


def _selected_units(model, groups, spike_clusters=None, cluster_groups=None):
    """Unit ids, spikes of each unit in time order, and group of each unit."""
    if spike_clusters is None:
        spike_clusters = model.spike_clusters
    spike_clusters = np.asarray(spike_clusters)
    if cluster_groups is None:
        cluster_groups = (getattr(model, 'metadata', None) or {}).get('group', {})
    order = np.argsort(spike_clusters, kind='stable')
    ids, starts = np.unique(spike_clusters[order], return_index=True)
    spikes = np.split(order, starts[1:])
    unit_ids, spike_ids_by_unit, unit_groups = [], [], []
    for cluster_id, spike_ids in zip(ids, spikes):
        group = cluster_groups.get(int(cluster_id), None)
        if _keep_group(group, groups):
            unit_ids.append(int(cluster_id))
            spike_ids_by_unit.append(spike_ids)
            unit_groups.append(group)
    return unit_ids, spike_ids_by_unit, unit_groups


def session_from_model(
    model,
    label=None,
    path='',
    groups='good',
    spike_clusters=None,
    cluster_groups=None,
    max_channels=32,
):
    """Summarize the units of a loaded dataset.

    Parameters
    ----------
    model : TemplateModel
    label : str
        Short name of the session; the name of the dataset's directory by default.
    path : str
        The dataset's `params.py`.
    groups : str
        `good` for the units labelled good, `all` for every unit not labelled noise.
    spike_clusters : array-like
        The cluster of every spike, the saved `spike_clusters.npy` by default. The GUI passes
        its live assignments.
    cluster_groups : dict
        The group of each cluster, the saved `cluster_group.tsv` by default.
    max_channels : int
        Largest number of channels kept for a unit's mean waveform.

    Returns
    -------
    session : SessionUnits

    """
    unit_ids, spike_ids_by_unit, unit_groups = _selected_units(
        model, groups, spike_clusters=spike_clusters, cluster_groups=cluster_groups
    )
    if label is None:
        label = Path(str(getattr(model, 'dir_path', '') or 'session')).name
    return _session(
        model, label, str(path), unit_ids, spike_ids_by_unit, unit_groups, max_channels, {}
    )


def session_halves_from_model(
    model,
    label=None,
    groups='good',
    spike_clusters=None,
    cluster_groups=None,
    max_channels=32,
    min_spikes=None,
):
    """Summarize the first half and the second half of the spikes of each unit, as two sessions
    with the same unit ids, for the split-half control.

    Units with fewer than `min_spikes` spikes (`CONTROL_MIN_SPIKES` by default) are left out.

    Returns
    -------
    first, second : SessionUnits
    n_excluded : int
        Units left out for having too few spikes.

    """
    unit_ids, spike_ids_by_unit, unit_groups = _selected_units(
        model, groups, spike_clusters=spike_clusters, cluster_groups=cluster_groups
    )
    min_spikes = max(2, CONTROL_MIN_SPIKES if min_spikes is None else min_spikes)
    keep = [k for k, spike_ids in enumerate(spike_ids_by_unit) if len(spike_ids) >= min_spikes]
    n_excluded = len(unit_ids) - len(keep)
    unit_ids = [unit_ids[k] for k in keep]
    unit_groups = [unit_groups[k] for k in keep]
    if label is None:
        label = Path(str(getattr(model, 'dir_path', '') or 'session')).name
    cache = {}
    halves = []
    spike_times = np.asarray(model.spike_times)
    in_time = [
        s[np.argsort(spike_times[s], kind='stable')] for s in (spike_ids_by_unit[k] for k in keep)
    ]
    for name, part in (('first half', 0), ('second half', 1)):
        spikes = [(s[: len(s) // 2], s[len(s) // 2 :])[part] for s in in_time]
        halves.append(
            _session(
                model, f'{label} ({name})', '', unit_ids, spikes, unit_groups, max_channels, cache
            )
        )
    first, second = halves
    # The same units in both halves.
    common = np.intersect1d(first.unit_ids, second.unit_ids)
    return _subset(first, common), _subset(second, common), n_excluded


def _subset(session, unit_ids):
    index = [int(np.flatnonzero(session.unit_ids == u)[0]) for u in unit_ids]
    return replace(
        session,
        unit_ids=session.unit_ids[index],
        channels=[session.channels[i] for i in index],
        waveforms=[session.waveforms[i] for i in index],
        n_spikes=session.n_spikes[index],
        firing_rate=session.firing_rate[index],
        acg=session.acg[index],
        groups=[session.groups[i] for i in index],
    )


def read_model(params_path, **kwargs):
    """Load the dataset of a `params.py` without writing anything in its directory.

    `phylib.io.model.load_model()` may create `whitening_mat_inv.npy` and `spike_clusters.npy`
    and change `templates.npy`. The model returned here has the same values without it, see
    `ReadOnlyTemplateModel`.

    """
    from inspect import signature

    from phylib.io.model import get_template_params, load_model

    from phy.utils._read_only_model import ReadOnlyTemplateModel

    if set(kwargs) - set(signature(get_template_params).parameters):  # pragma: no cover
        # Options that only `load_model()` knows.
        return load_model(params_path, **kwargs)
    model = ReadOnlyTemplateModel(**get_template_params(params_path, **kwargs))
    resolve_model_metadata(model)
    return model


def load_session(params_path, label=None, groups='good', model_kwargs=None):
    """Summarize the units of the dataset of a `params.py`, from its saved curation.

    The raw data file is not read and need not exist. Nothing is written.

    """
    params_path = Path(params_path)
    model = read_model(params_path, **(model_kwargs or {}))
    try:
        return session_from_model(
            model,
            label=label or params_path.resolve().parent.name,
            path=params_path,
            groups=groups,
        )
    finally:
        model.close()


def session_labels(paths):
    """Short, distinct names for the sessions of several `params.py` paths: the name of each
    dataset's directory, preceded by as many parent directories as it takes to tell them apart
    (`day1/kilosort4`, `day2/kilosort4`)."""
    parts = [Path(p).resolve().parent.parts for p in paths]
    depth = 1
    while True:
        labels = ['/'.join(p[-depth:]) for p in parts]
        if len(set(labels)) == len(labels) or depth >= max(len(p) for p in parts):
            break
        depth += 1
    if len(set(labels)) < len(labels):
        # The same dataset several times.
        labels = [f'{label} [{k + 1}]' for k, label in enumerate(labels)]
    return labels


# ------------------------------------------------------------------------------
# Comparison of two sessions
# ------------------------------------------------------------------------------


def match_channels(positions_a, positions_b, shift=(0.0, 0.0)):
    """Match the channels of two sessions by position.

    The channel of B matched with a channel of A at position `p` is the channel of B nearest
    to `p + shift`, if it is closer than half the smallest distance between two channels of B.
    When the shift falls between the sites, so that fewer than half of the channels have such a
    match, it can be as far as the shift itself: a channel that both sessions have is never
    further. The closest channels are matched first, and a channel of B is matched once.

    Returns
    -------
    a_to_b : array, (n_channels_a,)
        Index of the matched channel of B, or -1.

    """
    positions_a = np.asarray(positions_a, dtype=np.float64)
    positions_b = np.asarray(positions_b, dtype=np.float64)
    a_to_b = np.full(len(positions_a), -1, dtype=np.int64)
    if not len(positions_a) or not len(positions_b):
        return a_to_b
    if len(positions_b) > 1:
        between = np.linalg.norm(positions_b[:, None] - positions_b[None], axis=2)
        np.fill_diagonal(between, np.inf)
        spacing = between.min()
        tolerance = 0.5 * spacing + 1e-6 if spacing > 0 else 1e-6
    else:
        tolerance = 1.0
    distance = np.linalg.norm(positions_a[:, None] + np.asarray(shift) - positions_b[None], axis=2)
    if (distance.min(axis=1) <= tolerance).sum() < 0.5 * min(distance.shape):
        tolerance = max(tolerance, np.linalg.norm(shift) + 1e-6)
    rows, cols = np.nonzero(distance <= tolerance)
    # Rounded, so that channels at the same distance keep their order.
    order = np.argsort(np.round(distance[rows, cols], 6), kind='stable')
    taken = np.zeros(len(positions_b), dtype=bool)
    for i, j in zip(rows[order].tolist(), cols[order].tolist()):
        if a_to_b[i] < 0 and not taken[j]:
            a_to_b[i] = j
            taken[j] = True
    return a_to_b


def peak_shape_matrix(a, b, max_lag=0):
    """Cosine similarity of every waveform of `a` with every waveform of `b` (one waveform per
    row), maximized over time shifts of up to `max_lag` samples: `waveform_shape_similarity()`
    for all pairs at once."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = np.zeros((len(a), len(b)))
    if not a.size or not b.size:
        return out
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    a = a / np.where(norm_a > 0, norm_a, 1)[:, None]
    b = b / np.where(norm_b > 0, norm_b, 1)[:, None]
    max_lag = max(0, min(int(max_lag), n - 1))
    best = np.full(out.shape, -np.inf)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            dot = a[:, lag:] @ b[:, : n - lag].T
        else:
            dot = a[:, : n + lag] @ b[:, -lag:].T
        best = np.maximum(best, dot)
    best = np.clip(best, -1, 1)
    best[norm_a <= 0, :] = 0
    best[:, norm_b <= 0] = 0
    return best


def estimate_shift(positions_a, positions_b, alike, max_shift_um):
    """Estimate the rigid shift of the unit positions from session A to session B.

    Every pair of units flagged in `alike` and displaced by at most `max_shift_um` votes with
    its displacement `position_b - position_a`. The shift is the median displacement of the
    votes around the most voted displacement (5 µm bins, with the neighbouring bins).

    Returns
    -------
    shift : array, (2,)
        In µm. Zero when there are too few votes.
    n_pairs : int
        Number of pairs the shift is the median of. 0 when no shift was estimated.

    """
    zero = np.zeros(2)
    if max_shift_um <= 0 or not len(positions_a) or not len(positions_b):
        return zero, 0
    d = positions_b[None, :, :] - positions_a[:, None, :]
    with np.errstate(invalid='ignore'):
        ok = alike & (np.linalg.norm(d, axis=2) <= max_shift_um)
    votes = d[ok]
    if len(votes) < _SHIFT_MIN_PAIRS:
        return zero, 0
    n_bins = 2 * int(np.ceil(max_shift_um / _SHIFT_BIN_UM)) + 1
    half = n_bins * _SHIFT_BIN_UM / 2
    edges = np.linspace(-half, half, n_bins + 1)
    hist, _, _ = np.histogram2d(votes[:, 0], votes[:, 1], bins=(edges, edges))
    padded = np.pad(hist, 1)
    smooth = sum(
        padded[1 + i : 1 + i + n_bins, 1 + j : 1 + j + n_bins]
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
    )
    centers = (edges[:-1] + edges[1:]) / 2
    # Among the most voted displacements, the smallest one.
    best = np.argwhere(smooth == smooth.max())
    best = best[np.argmin(np.hypot(centers[best[:, 0]], centers[best[:, 1]]))]
    center = np.array([centers[best[0]], centers[best[1]]])
    near = np.all(np.abs(votes - center) <= 1.5 * _SHIFT_BIN_UM, axis=1)
    if near.sum() < _SHIFT_MIN_PAIRS:
        return zero, 0
    return np.median(votes[near], axis=0), int(near.sum())


def pair_waveforms(a, i, b, j, a_to_b, n_channels=12):
    """Mean waveforms of unit `i` of A and unit `j` of B on the same channels: the union of
    the `n_channels` largest channels of each unit, among the channels both sessions have.

    Returns
    -------
    waveform_a, waveform_b : arrays, (n_samples, n_shared)
    channels_a : array, (n_shared,)
        The channels of A; `a_to_b[channels_a]` are the channels of B.

    """
    b_to_a = np.full(len(b.channel_positions), -1, dtype=np.int64)
    b_to_a[a_to_b[a_to_b >= 0]] = np.flatnonzero(a_to_b >= 0)
    from_a = a.channels[i][a_to_b[a.channels[i]] >= 0][:n_channels]
    from_b = b_to_a[b.channels[j]]
    from_b = from_b[from_b >= 0][:n_channels]
    channels_a = np.array(sorted(set(from_a.tolist()) | set(from_b.tolist())), dtype=np.int64)
    return a.dense(i, channels_a), b.dense(j, a_to_b[channels_a]), channels_a


def _acg_matrix(acg_a, acg_b):
    """Correlation of the autocorrelogram shapes, clipped at 0; NaN where one is missing."""
    out = np.full((len(acg_a), len(acg_b)), np.nan)
    ok_a = np.isfinite(acg_a).all(axis=1) if len(acg_a) else np.zeros(0, bool)
    ok_b = np.isfinite(acg_b).all(axis=1) if len(acg_b) else np.zeros(0, bool)
    if not ok_a.any() or not ok_b.any():
        return out

    def standardize(x):
        x = x - x.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norm > 0, norm, 1)

    r = standardize(acg_a[ok_a]) @ standardize(acg_b[ok_b]).T
    out[np.ix_(ok_a, ok_b)] = np.clip(r, 0, 1)
    return out


def assign(score, candidates, threshold):
    """One-to-one assignment maximizing the total score among the candidate pairs scoring at
    least `threshold`. Returns the list of `(i, j)` matches.

    The total alone would always prefer two pairs just above the threshold to a perfect pair
    that has a unit in common with each. Such a pair is matched first when it is near-perfect
    (it scores closer to 1 than to `threshold`) and the two pairs that take its place are not
    (both score closer to `threshold` than to it).

    """
    usable = np.where(candidates & (score >= threshold), score, 0.0)
    if not usable.size or not usable.any():
        return []
    while True:
        rows, cols = linear_sum_assignment(usable, maximize=True)
        matches = [(int(i), int(j)) for i, j in zip(rows, cols) if usable[i, j] > 0]
        # The score of the match of each unit, infinite without a match.
        score_a = np.full(len(usable), np.inf)
        score_b = np.full(usable.shape[1], np.inf)
        for i, j in matches:
            score_a[i] = score_b[j] = usable[i, j]
        # Of the near-perfect pairs that were left out, match the best one, and the rest again.
        replaced_by = np.maximum(score_a[:, None], score_b[None])
        better = (usable > (1 + threshold) / 2) & (replaced_by < (usable + threshold) / 2 - 1e-9)
        if not better.any():
            return matches
        i, j = np.unravel_index(np.argmax(np.where(better, usable, -1.0)), usable.shape)
        pair_score = usable[i, j]
        usable[i, :] = usable[:, j] = 0
        usable[i, j] = pair_score


def _scores(a, b, params, shift, peak_shape, amplitude_ratio, acg, progress=None):
    """Score matrix and components for a given probe shift."""
    a_to_b = match_channels(a.channel_positions, b.channel_positions, shift)
    mask_a = a_to_b >= 0
    mask_b = np.zeros(len(b.channel_positions), dtype=bool)
    mask_b[a_to_b[mask_a]] = True
    pos_a = a.positions(mask_a)
    pos_b = b.positions(mask_b)
    with np.errstate(invalid='ignore'):
        distance_um = np.linalg.norm(pos_b[None] - pos_a[:, None] - shift, axis=2)
        candidates = distance_um <= params.max_distance_um
    sigma = params.max_distance_um / 3
    distance = np.exp(-0.5 * (distance_um / sigma) ** 2)

    max_lag = int(round(params.max_lag_ms * 1e-3 * a.sample_rate))
    cosine = np.full(candidates.shape, np.nan)
    n_shared = np.zeros(candidates.shape, dtype=np.int64)
    pairs = np.argwhere(candidates)
    for k, (i, j) in enumerate(pairs):
        wa, wb, channels = pair_waveforms(a, i, b, j, a_to_b, params.n_channels)
        n_shared[i, j] = len(channels)
        if len(channels):
            cosine[i, j] = waveform_shape_similarity(wa, wb, max_lag=max_lag)[0]
        if progress is not None and k and k % 2000 == 0:
            progress(f'Comparing waveforms: pair {k + 1:,} of {len(pairs):,}')
    candidates &= np.isfinite(cosine)
    waveform = np.clip(2 * cosine - 1, 0, 1)

    components = {
        'waveform': waveform,
        'distance': distance,
        'acg': acg,
        'peak_shape': np.clip(peak_shape, 0, 1),
        'amplitude': amplitude_ratio,
    }
    total = np.zeros(candidates.shape)
    weight = np.zeros(candidates.shape)
    for name, values in components.items():
        w = params.weights.get(name, 0.0)
        if w <= 0:
            continue
        ok = np.isfinite(values)
        total[ok] += w * values[ok]
        weight[ok] += w
    with np.errstate(invalid='ignore', divide='ignore'):
        score = np.where(candidates & (weight > 0), total / weight, 0.0)
    return Bunch(
        score=score,
        candidates=candidates,
        components=components,
        waveform_cosine=cosine,
        distance_um=distance_um,
        n_shared=n_shared,
        positions_a=pos_a,
        positions_b=pos_b,
        a_to_b=a_to_b,
    )


def _check_comparable(a, b):
    if not len(a) or not len(b):
        return
    if not np.isclose(a.sample_rate, b.sample_rate):
        raise ValueError(
            f'The sessions have different sample rates ({a.sample_rate:g} and '
            f'{b.sample_rate:g} Hz): their waveforms cannot be compared sample by sample.'
        )
    if a.n_samples != b.n_samples:
        raise ValueError(
            f'The templates of the sessions have different lengths ({a.n_samples} and '
            f'{b.n_samples} samples): their waveforms cannot be compared sample by sample.'
        )


def match_sessions(a, b, params=None, estimate_shift_=True, progress=None):
    """Propose which units of session A and session B are the same neurons.

    Parameters
    ----------
    a, b : SessionUnits
    params : MatchParams
    estimate_shift_ : bool
        Whether to estimate and remove a rigid probe shift.
    progress : function
        Called with a short message as the computation advances.

    Returns
    -------
    result : Bunch
        * `a`, `b`, `params`
        * `shift`: estimated shift of the positions from A to B, `(x, y)` in µm.
        * `shift_n_pairs`: number of pairs of units behind the shift, 0 when none was estimated.
        * `score`: matrix of scores, 0 for pairs that are not candidates.
        * `candidates`: matrix of booleans.
        * `components`: dictionary of matrices, NaN where a component is not available.
        * `waveform_cosine`, `distance_um`, `n_shared`: matrices.
        * `matches`: list of dictionaries, one per match (see `MATCH_COLUMNS`).
        * `unmatched_a`, `unmatched_b`: lists of dictionaries with `unit` and `best_score`
          (the best score with any candidate, None without candidate).
        * `a_to_b`: the channel of B matched with each channel of A, or -1.
        * `positions_a`, `positions_b`: positions of the units on the shared channels, in µm.

    """
    params = params or MatchParams()
    _check_comparable(a, b)
    if progress is not None:
        progress(f'Matching {len(a)} units of {a.label} with {len(b)} units of {b.label}')
    max_lag = int(round(params.max_lag_ms * 1e-3 * (a.sample_rate or 0)))
    peak_shape = peak_shape_matrix(a.peak_waveforms, b.peak_waveforms, max_lag=max_lag)
    amp_a, amp_b = a.amplitude, b.amplitude
    if len(a) and len(b):
        with np.errstate(invalid='ignore', divide='ignore'):
            amplitude_ratio = np.minimum(amp_a[:, None], amp_b[None]) / np.maximum(
                amp_a[:, None], amp_b[None]
            )
    else:
        amplitude_ratio = np.zeros((len(a), len(b)))
    acg = _acg_matrix(a.acg, b.acg)

    shift, shift_n_pairs = np.zeros(2), 0
    if estimate_shift_ and params.max_shift_um > 0 and len(a) and len(b):
        pos_a, pos_b = a.positions(), b.positions()
        with np.errstate(invalid='ignore'):
            near = np.linalg.norm(pos_b[None] - pos_a[:, None], axis=2) <= params.max_shift_um
        alike = (
            near
            & (peak_shape >= _SHIFT_MIN_PEAK_SHAPE)
            & (amplitude_ratio >= _SHIFT_MIN_AMPLITUDE_RATIO)
        )
        # One vote per unit: each unit with the unit most like it, if that is mutual.
        likeness = np.where(alike, peak_shape * amplitude_ratio, -1.0)
        rows = np.arange(len(a))
        best_b = likeness.argmax(axis=1)
        mutual = np.zeros_like(alike)
        mutual[rows, best_b] = likeness.argmax(axis=0)[best_b] == rows
        shift, shift_n_pairs = estimate_shift(pos_a, pos_b, alike & mutual, params.max_shift_um)

    s = _scores(a, b, params, shift, peak_shape, amplitude_ratio, acg, progress=progress)
    matches = assign(s.score, s.candidates, params.threshold)
    if estimate_shift_ and params.max_shift_um > 0 and len(matches) >= _SHIFT_MIN_PAIRS:
        # Refine once, with the positions of the accepted matches on the shared channels.
        i, j = np.array(matches).T
        refined = np.median(s.positions_b[j] - s.positions_a[i], axis=0)
        if (
            np.all(np.isfinite(refined))
            and np.linalg.norm(refined) <= params.max_shift_um
            and np.linalg.norm(refined - shift) > 0.5
        ):
            shift, shift_n_pairs = refined, len(matches)
            s = _scores(a, b, params, shift, peak_shape, amplitude_ratio, acg, progress=progress)
            matches = assign(s.score, s.candidates, params.threshold)

    rows = [_match_row(a, b, s, i, j) for i, j in matches]
    rows.sort(key=lambda row: -row['score'])
    matched_a = {i for i, _ in matches}
    matched_b = {j for _, j in matches}

    def best(scores, ok):
        return float(scores[ok].max()) if ok.any() else None

    unmatched_a = [
        {'unit': int(a.unit_ids[i]), 'best_score': best(s.score[i], s.candidates[i])}
        for i in range(len(a))
        if i not in matched_a
    ]
    unmatched_b = [
        {'unit': int(b.unit_ids[j]), 'best_score': best(s.score[:, j], s.candidates[:, j])}
        for j in range(len(b))
        if j not in matched_b
    ]
    return Bunch(
        a=a,
        b=b,
        params=params,
        shift=np.asarray(shift, dtype=np.float64),
        shift_n_pairs=int(shift_n_pairs),
        matches=rows,
        unmatched_a=unmatched_a,
        unmatched_b=unmatched_b,
        **s,
    )


def _optional(value):
    return float(value) if np.isfinite(value) else None


def _match_row(a, b, s, i, j):
    """The row of the match table for units `i` of A and `j` of B."""
    row_scores = np.where(s.candidates[i], s.score[i], -np.inf)
    row_scores[j] = -np.inf
    col_scores = np.where(s.candidates[:, j], s.score[:, j], -np.inf)
    col_scores[i] = -np.inf
    runner_up_score = runner_up_session = runner_up_unit = None
    best_row = row_scores.max() if row_scores.size else -np.inf
    best_col = col_scores.max() if col_scores.size else -np.inf
    if max(best_row, best_col) > -np.inf:
        if best_row >= best_col:
            # Another unit of B that looks like the unit of A.
            runner_up_session, runner_up_unit = b.label, int(b.unit_ids[row_scores.argmax()])
        else:
            runner_up_session, runner_up_unit = a.label, int(a.unit_ids[col_scores.argmax()])
        runner_up_score = float(max(best_row, best_col))
    c = s.components
    amp_a, amp_b = a.amplitude[i], b.amplitude[j]
    return {
        'unit_a': int(a.unit_ids[i]),
        'unit_b': int(b.unit_ids[j]),
        'score': float(s.score[i, j]),
        'waveform': _optional(c['waveform'][i, j]),
        'waveform_cosine': _optional(s.waveform_cosine[i, j]),
        'peak_shape': _optional(c['peak_shape'][i, j]),
        'distance_um': _optional(s.distance_um[i, j]),
        'distance': _optional(c['distance'][i, j]),
        'amplitude_a': _optional(amp_a),
        'amplitude_b': _optional(amp_b),
        'amplitude': _optional(c['amplitude'][i, j]),
        'acg': _optional(c['acg'][i, j]),
        'firing_rate_a': _optional(a.firing_rate[i]),
        'firing_rate_b': _optional(b.firing_rate[j]),
        'n_shared_channels': int(s.n_shared[i, j]),
        'runner_up_score': runner_up_score,
        'runner_up_session': runner_up_session,
        'runner_up_unit': runner_up_unit,
    }


# ------------------------------------------------------------------------------
# Control within one session
# ------------------------------------------------------------------------------


def control_from_halves(first, second, n_excluded=0, params=None, progress=None):
    """Match the two halves of the spikes of each unit of one session.

    Each unit should be matched with itself. For each threshold in `CONTROL_THRESHOLDS`:

    * `found`: fraction of the units whose two halves are matched together.
    * `false_match`: fraction of the units whose first half is matched with another unit.
    * `look_alike`: fraction of the units for which another unit of the session scores at least
      the threshold: units that would be matched wrongly if their true partner were missing.

    The halves of a unit share the sorter's templates, so their waveforms differ only through
    the mix and the amplitudes of the templates of their spikes. This control therefore shows
    how well the units of the session can be told apart, and is optimistic about the stability
    of a neuron's waveform between days.

    Returns
    -------
    control : Bunch
        `label`, `n_units`, `n_excluded`, `thresholds`, `found`, `false_match`, `look_alike`
        (lists, one value per threshold, None when there is no unit), `self_scores` and
        `look_alike_scores` (arrays; NaN for a unit that is not a candidate for itself or
        has no other candidate).

    """
    params = params or MatchParams()
    result = match_sessions(first, second, params, estimate_shift_=False, progress=progress)
    n = len(first)
    score, candidates = result.score, result.candidates
    self_scores = np.full(n, np.nan)
    look_alike_scores = np.full(n, np.nan)
    for i in range(n):
        if candidates[i, i]:
            self_scores[i] = score[i, i]
        along_row = np.flatnonzero(candidates[i])
        along_column = np.flatnonzero(candidates[:, i])
        others = np.concatenate(
            [score[i, along_row[along_row != i]], score[along_column[along_column != i], i]]
        )
        if len(others):
            look_alike_scores[i] = others.max()
    found, false_match, look_alike = [], [], []
    for threshold in CONTROL_THRESHOLDS:
        if not n:
            found.append(None)
            false_match.append(None)
            look_alike.append(None)
            continue
        matches = assign(score, candidates, threshold)
        found.append(sum(i == j for i, j in matches) / n)
        false_match.append(sum(i != j for i, j in matches) / n)
        look_alike.append(float(np.nansum(look_alike_scores >= threshold)) / n)
    label = first.label.replace(' (first half)', '')
    return Bunch(
        label=label,
        n_units=n,
        n_excluded=int(n_excluded),
        thresholds=list(CONTROL_THRESHOLDS),
        found=found,
        false_match=false_match,
        look_alike=look_alike,
        self_scores=self_scores,
        look_alike_scores=look_alike_scores,
    )


def split_half_control(model, label=None, groups='good', params=None, progress=None, **kwargs):
    """Run the split-half control on a loaded dataset. See `control_from_halves()`."""
    first, second, n_excluded = session_halves_from_model(
        model, label=label, groups=groups, **kwargs
    )
    return control_from_halves(first, second, n_excluded, params=params, progress=progress)


def control_at(control, threshold):
    """The control's `(found, false_match, look_alike)` at the tabulated threshold nearest to
    `threshold`, and that threshold."""
    k = int(np.argmin(np.abs(np.array(control.thresholds) - threshold)))
    return control.thresholds[k], control.found[k], control.false_match[k], control.look_alike[k]


# ------------------------------------------------------------------------------
# Several sessions
# ------------------------------------------------------------------------------


def chain_matches(sessions, results):
    """Chain the matches of consecutive sessions into tracked units.

    `results[k]` matches `sessions[k]` with `sessions[k + 1]`. A tracked unit is a chain of
    matched units over consecutive sessions; a unit without a match in the previous session
    starts a new tracked unit.

    Returns
    -------
    tracks : list of dict
        `tracked_id` (from 0, in order of first appearance), `units` (one unit id per session,
        None where the tracked unit is absent) and `n_sessions`.

    """
    assert len(results) == len(sessions) - 1
    tracks = []
    current = {}
    for k, session in enumerate(sessions):
        previous = {m['unit_b']: m['unit_a'] for m in results[k - 1].matches} if k else {}
        following = {}
        for unit in session.unit_ids.tolist():
            if unit in previous and previous[unit] in current:
                track = current[previous[unit]]
            else:
                track = {'tracked_id': len(tracks), 'units': [None] * len(sessions)}
                tracks.append(track)
            track['units'][k] = int(unit)
            following[unit] = track
        current = following
    for track in tracks:
        track['n_sessions'] = sum(u is not None for u in track['units'])
    return tracks


# ------------------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------------------

# Columns of the match table, in the order of `unit_matches.tsv`.
MATCH_COLUMNS = (
    'session_a',
    'path_a',
    'unit_a',
    'session_b',
    'path_b',
    'unit_b',
    'score',
    'waveform',
    'distance',
    'acg',
    'peak_shape',
    'amplitude',
    'waveform_cosine',
    'distance_um',
    'amplitude_a',
    'amplitude_b',
    'firing_rate_a',
    'firing_rate_b',
    'n_shared_channels',
    'runner_up_score',
    'runner_up_session',
    'runner_up_unit',
    'shift_x_um',
    'shift_y_um',
    'shift_n_pairs',
)


def match_rows(result):
    """The matches of a result as rows with all of `MATCH_COLUMNS`."""
    rows = []
    for match in result.matches:
        row = {
            'session_a': result.a.label,
            'path_a': result.a.path,
            'session_b': result.b.label,
            'path_b': result.b.path,
            'shift_x_um': float(result.shift[0]),
            'shift_y_um': float(result.shift[1]),
            'shift_n_pairs': result.shift_n_pairs,
        }
        row.update(match)
        rows.append(row)
    return rows


def _cell(value):
    if value is None:
        return ''
    if isinstance(value, (float, np.floating)):
        return f'{value:.4g}'
    return str(value).replace('\t', ' ').replace('\n', ' ')


def write_tsv(path, rows, columns):
    """Write rows (dictionaries) as a tab-separated file; a missing value is an empty cell."""
    lines = ['\t'.join(columns)]
    lines.extend('\t'.join(_cell(row.get(c)) for c in columns) for row in rows)
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf8')
    return Path(path)


def write_matches_tsv(path, results):
    """Write the matches of one or several results to a tab-separated file."""
    rows = [row for result in results for row in match_rows(result)]
    return write_tsv(path, rows, MATCH_COLUMNS)


def write_tracks_tsv(path, sessions, tracks):
    """Write the tracked units, one row per tracked unit and one column per session."""
    columns = ['tracked_id', 'n_sessions'] + [s.label for s in sessions]
    rows = []
    for track in tracks:
        row = {'tracked_id': track['tracked_id'], 'n_sessions': track['n_sessions']}
        row.update({s.label: unit for s, unit in zip(sessions, track['units'])})
        rows.append(row)
    return write_tsv(path, rows, columns)
