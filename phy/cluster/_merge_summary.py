"""Merge summary: the numbers of some clusters before a merge, and of the cluster after it.

The merge preview (`phy/cluster/_merge_preview.py`) shows this summary while it is on. This
module holds the statistics and the text; it does not use Qt and does not read a dataset:
`phy/apps/_merge_summary.py` gathers the values from a controller.

"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

from html import escape

import numpy as np
from phylib.utils import Bunch

from ._metrics import _kilosort_ccg_metrics, estimated_autocorrelogram

# ------------------------------------------------------------------------------
# Thresholds
# ------------------------------------------------------------------------------

# Sarle's bimodality coefficient of a uniform distribution. A larger coefficient suggests two
# modes, a smaller one a single mode (1/3 for a normal distribution).
BIMODALITY_THRESHOLD = 5 / 9
# Ashman's D above which two normal distributions are cleanly separated.
ASHMAN_D_THRESHOLD = 2.0
# Largest number of spikes of each cluster whose amplitudes are read.
N_SPIKES_AMPLITUDES = 10_000

_FLAG_COLOR = '#ff6b5e'
_MISSING = 'n/a'
_VERDICTS = {
    'same': 'same',
    'different': 'different',
    None: 'too few spikes',
}


# ------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------


def sample_evenly(spike_ids, n=N_SPIKES_AMPLITUDES):
    """Return at most `n` of some spikes, evenly spaced in the given order.

    The sample depends only on the spikes and on `n`.

    """
    spike_ids = np.asarray(spike_ids)
    if n is None or len(spike_ids) <= n:
        return spike_ids
    return spike_ids[np.linspace(0, len(spike_ids) - 1, n).round().astype(np.int64)]


def _finite(values, weights=None):
    values = np.asarray(values, dtype=np.float64).ravel()
    if weights is None:
        weights = np.ones(len(values))
    else:
        weights = np.broadcast_to(np.asarray(weights, dtype=np.float64), values.shape)
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    return values[keep], weights[keep]


def weighted_mean_sd(values, weights=None):
    """Return the mean and the standard deviation of some values, or None without values.

    `weights` gives the number of spikes that each value stands for, when the values are a
    sample. The standard deviation is the population one (it divides by the sum of weights).

    """
    values, weights = _finite(values, weights)
    if not len(values):
        return None
    mean = np.average(values, weights=weights)
    sd = np.sqrt(np.average((values - mean) ** 2, weights=weights))
    return float(mean), float(sd)


def bimodality_coefficient(values, weights=None):
    """Return Sarle's bimodality coefficient of some values, or None.

    The coefficient is `(g1^2 + 1) / (g2 + 3 (n - 1)^2 / ((n - 2) (n - 3)))`, with `g1` the
    skewness, `g2` the excess kurtosis and `n` the number of values. It is 1/3 for a normal
    distribution, 5/9 (`BIMODALITY_THRESHOLD`) for a uniform one, and tends to 1 for two
    narrow, well separated modes of the same size. A value above 5/9 suggests two modes; a
    skewed or heavy-tailed single mode can exceed it too, so compare the coefficient of the
    merged cluster with those of the clusters.

    `weights` gives the number of spikes that each value stands for: the moments are then
    those of the weighted values, and `n` is still the number of values given.

    Return None with fewer than 4 values, or when all values are equal.

    """
    values, weights = _finite(values, weights)
    n = len(values)
    if n < 4:
        return None
    mean = np.average(values, weights=weights)
    centered = values - mean
    m2 = np.average(centered**2, weights=weights)
    if not m2 > 0:
        return None
    g1 = np.average(centered**3, weights=weights) / m2**1.5
    g2 = np.average(centered**4, weights=weights) / m2**2 - 3
    return float((g1**2 + 1) / (g2 + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def ashman_d(mean_1, sd_1, mean_2, sd_2):
    """Return Ashman's D of two distributions, or None.

    `D = sqrt(2) |mean_1 - mean_2| / sqrt(sd_1^2 + sd_2^2)`: the distance between the means
    in units of the distributions' spread. Two normal distributions are cleanly separated
    when `D > 2` (`ASHMAN_D_THRESHOLD`).

    Return None when both standard deviations are 0.

    """
    spread = np.sqrt(sd_1**2 + sd_2**2)
    if not spread > 0:
        return None
    return float(np.sqrt(2) * abs(mean_1 - mean_2) / spread)


def merged_refractoriness(spike_times, max_pairs=None, seed=0):
    """Return Kilosort 4's contamination ratio of a spike train, and whether it is an estimate.

    The ratio is `R12` of `kilosort_refractoriness()`, which Kilosort writes, times 100, as
    `ContamPct`. The autocorrelogram is `estimated_autocorrelogram()`: it counts at most
    about `max_pairs` pairs of spikes, in a random subset of the spikes that depends only on
    the spike times, `max_pairs` and `seed`.

    Returns
    -------
    metrics : tuple or None
        `(ratio, thinned)`, or None, as Kilosort skips such trains, for 10 spikes or fewer or
        when all spikes occur at the same time.

    """
    spike_times = np.asarray(spike_times, dtype=np.float64)
    n = len(spike_times)
    if n <= 10:
        return None
    T = float(spike_times.max() - spike_times.min())
    if T == 0:
        return None
    acg = estimated_autocorrelogram(spike_times, max_pairs=max_pairs, seed=seed)
    ratio, _ = _kilosort_ccg_metrics(acg.K, n, n, T)
    return float(ratio), bool(acg.thinned)


def _percent(ratio):
    """A ratio in percent, rounded to one decimal as Kilosort writes `ContamPct`."""
    return None if ratio is None else float(f'{100 * ratio:.1f}')


# ------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------


def merge_summary(
    cluster_ids,
    n_spikes,
    to=None,
    contamination=None,
    merged_contamination=None,
    pairs=None,
    amplitudes=None,
    amplitude_name=None,
    max_pairs=None,
):
    """Return the numbers of some clusters before a merge, and of the merged cluster.

    Parameters
    ----------
    cluster_ids : list
        The clusters, the first one being the reference of the comparisons of pairs.
    n_spikes : dict
        `{cluster_id: number of spikes}`.
    to : int
        The id of the merged cluster, if known.
    contamination : dict
        `{cluster_id: ratio}`: Kilosort's contamination ratio `R12` of each cluster, or None
        when it cannot be computed.
    merged_contamination : tuple
        `(ratio, thinned)` of the merged cluster, or None when it cannot be computed.
    pairs : dict
        `{other_cluster_id: Bunch}` for the clusters after the first one, each compared with
        the first one: `ccg_ratio` and `verdict` (None for both when the spike trains cannot
        be compared: `computed` is then False), `thinned`, and `shape` and `size`, or None.
    amplitudes : dict
        `{cluster_id: array}`: the amplitudes of at most a sample of the spikes of each
        cluster.
    amplitude_name : str
        What the amplitudes are (`summary.amplitude_name`).
    max_pairs : int
        The largest number of pairs of spikes counted per correlogram, for the notes.

    Returns
    -------
    summary : Bunch
        * `cluster_ids`, `to`
        * `n_spikes`: `{cluster_id: n}`, and `n_spikes_merged`
        * `contam_pct`: `{cluster_id: percent or None}`, and `merged_contam_pct`
        * `pairs`: `{other: Bunch(ccg, verdict, computed, shape, size, ashman_d)}`
        * `amplitude`: `{cluster_id: Bunch(mean, sd, n, bimodality) or None}`, and
          `merged_amplitude`, the same for the merged cluster
        * `flags`: the set of the names of the values that cross a threshold, among
          `'merged_contam_pct'`, `'merged_bimodality'`, `('ccg', other)` and
          `('ashman_d', other)`
        * `notes`: list of sentences on how the values were estimated.

    """
    cluster_ids = [int(c) for c in cluster_ids]
    first = cluster_ids[0]
    contamination = contamination or {}
    pairs_in = pairs or {}
    amplitudes = amplitudes or {}
    flags = set()
    notes = []

    counts = {c: int(n_spikes[c]) for c in cluster_ids}
    out = Bunch(
        cluster_ids=cluster_ids,
        to=None if to is None else int(to),
        n_spikes=counts,
        n_spikes_merged=sum(counts.values()),
        amplitude_name=amplitude_name,
    )

    # Refractory contamination.
    out.contam_pct = {c: _percent(contamination.get(c)) for c in cluster_ids}
    out.has_contam = bool(contamination) or merged_contamination is not None
    thinned = False
    out.merged_contam_pct = None
    if merged_contamination is not None:
        out.merged_contam_pct = _percent(merged_contamination[0])
        thinned = bool(merged_contamination[1])
    before = [v for v in out.contam_pct.values() if v is not None]
    if out.merged_contam_pct is not None and before and out.merged_contam_pct > max(before):
        flags.add('merged_contam_pct')

    # Amplitudes.
    out.amplitude = {}
    values, weights = [], []
    for c in cluster_ids:
        a = amplitudes.get(c)
        a = None if a is None else np.asarray(a, dtype=np.float64).ravel()
        stats = None if a is None else weighted_mean_sd(a)
        if stats is None:
            out.amplitude[c] = None
            continue
        out.amplitude[c] = Bunch(
            mean=stats[0], sd=stats[1], n=len(a), bimodality=bimodality_coefficient(a)
        )
        values.append(a)
        # Each sampled spike stands for as many spikes of its cluster.
        weights.append(np.full(len(a), counts[c] / len(a)))
    out.merged_amplitude = None
    # The merged cluster's amplitudes need those of all its clusters.
    if values and all(out.amplitude[c] is not None for c in cluster_ids):
        values, weights = np.concatenate(values), np.concatenate(weights)
        mean, sd = weighted_mean_sd(values, weights)
        out.merged_amplitude = Bunch(
            mean=mean,
            sd=sd,
            n=len(values),
            bimodality=bimodality_coefficient(values, weights),
        )
        b = out.merged_amplitude.bimodality
        inputs = [out.amplitude[c].bimodality for c in cluster_ids]
        if b is not None and b > BIMODALITY_THRESHOLD and all(i is None or b > i for i in inputs):
            flags.add('merged_bimodality')
    sampled = [c for c in cluster_ids if out.amplitude[c] and out.amplitude[c].n < counts[c]]
    if sampled:
        n = max(out.amplitude[c].n for c in sampled)
        notes.append(
            f'Amplitudes: from {n:,} evenly spaced spikes of '
            f'cluster{"s" if len(sampled) > 1 else ""} {", ".join(map(str, sampled))}.'
        )

    # Pairs with the first cluster.
    out.pairs = {}
    for c in cluster_ids[1:]:
        pair = pairs_in.get(c) or Bunch()
        ccg_ratio = pair.get('ccg_ratio', None)
        verdict = pair.get('verdict', None)
        shape, size = pair.get('shape', None), pair.get('size', None)
        d = None
        a, b = out.amplitude[first], out.amplitude[c]
        if a is not None and b is not None:
            d = ashman_d(a.mean, a.sd, b.mean, b.sd)
        out.pairs[c] = Bunch(
            ccg=_percent(ccg_ratio),
            verdict=verdict,
            computed=ccg_ratio is not None,
            shape=None if shape is None else round(float(shape), 3),
            size=None if size is None else round(float(size), 3),
            ashman_d=d,
        )
        thinned = thinned or bool(pair.get('thinned', False))
        if verdict == 'different':
            flags.add(('ccg', c))
        if d is not None and d > ASHMAN_D_THRESHOLD:
            flags.add(('ashman_d', c))
    out.has_pairs = bool(pairs_in)
    if thinned:
        bound = f' (about {max_pairs:,} pairs per correlogram)' if max_pairs else ''
        notes.insert(
            0,
            f'ccg and merged ContamPct: estimated from a random subset of spikes{bound}.',
        )
    out.flags = flags
    out.notes = notes
    return out


# ------------------------------------------------------------------------------
# Text
# ------------------------------------------------------------------------------


def _number(value, fmt='{:.3g}'):
    return _MISSING if value is None else fmt.format(value)


def _amplitude_decimals(stats):
    """The decimals that give the smallest SD of some amplitudes two significant digits."""
    sds = [a.sd for a in stats if a is not None and a.sd > 0]
    if not sds:
        return 2
    return int(min(6, max(0, 1 - np.floor(np.log10(min(sds))))))


def _amplitude(stats, decimals):
    """The mean and the SD of some amplitudes, as texts."""
    if stats is None:
        return _MISSING, _MISSING
    return f'{stats.mean:.{decimals}f}', f'{stats.sd:.{decimals}f}'


def _verdict(pair):
    # 'same' and 'different' neurons, as `pair_refractoriness()` decides.
    if not pair.computed:
        return _MISSING
    return _VERDICTS.get(pair.verdict, str(pair.verdict))


# The rows of the table, in order, without the cluster they compare with.
_ROW_ORDER = (
    'ccg verdict',
    'ccg',
    'ContamPct (%)',
    'Shape',
    'Size',
    'Amp. D',
    'Amplitude',
    'Amp. SD',
    'Amp. bimodality',
    'Spikes',
)


def summary_rows(summary):
    """Return the summary as a table.

    Returns
    -------
    header : list
        The names of the columns: an empty one, `merged`, and the clusters. The merged
        cluster comes first so that a narrow table cuts the last clusters, not the result.
    rows : list
        List of `(label, cells)`, `cells` being a list of `(text, flagged)` in the order of
        the columns after the first one. The text is empty where a value has no meaning.

    """
    ids = summary.cluster_ids
    first = ids[0]
    flags = summary.flags
    header = ['', 'merged', *map(str, ids)]
    rows = [
        (
            'Spikes',
            [(f'{summary.n_spikes[c]:,}', False) for c in ids]
            + [(f'{summary.n_spikes_merged:,}', False)],
        )
    ]
    if summary.has_contam:
        rows.append(
            (
                'ContamPct (%)',
                [(_number(summary.contam_pct[c], '{:.1f}'), False) for c in ids]
                + [(_number(summary.merged_contam_pct, '{:.1f}'), 'merged_contam_pct' in flags)],
            )
        )
    if any(a is not None for a in summary.amplitude.values()):
        merged = summary.merged_amplitude
        stats = [*(summary.amplitude[c] for c in ids), merged]
        decimals = _amplitude_decimals(stats)
        stats = [_amplitude(a, decimals) for a in stats]
        rows.append(('Amplitude', [(mean, False) for mean, _ in stats]))
        rows.append(('Amp. SD', [(sd, False) for _, sd in stats]))
        rows.append(
            (
                'Amp. bimodality',
                [
                    (_number(getattr(summary.amplitude[c], 'bimodality', None), '{:.2f}'), False)
                    for c in ids
                ]
                + [
                    (
                        _number(getattr(merged, 'bimodality', None), '{:.2f}'),
                        'merged_bimodality' in flags,
                    )
                ],
            )
        )
        if len(ids) > 1:
            rows.append(
                (
                    f'Amp. D vs {first}',
                    [('', False)]
                    + [
                        (_number(summary.pairs[c].ashman_d, '{:.2f}'), ('ashman_d', c) in flags)
                        for c in ids[1:]
                    ]
                    + [('', False)],
                )
            )
    if summary.has_pairs:
        pairs = [summary.pairs[c] for c in ids[1:]]

        def row(label, cells):
            rows.append((label, [('', False), *cells, ('', False)]))

        row(
            f'ccg vs {first} (%)',
            [(_number(p.ccg, '{:.1f}'), ('ccg', c) in flags) for c, p in zip(ids[1:], pairs)],
        )
        row(
            'ccg verdict',
            [(_verdict(p), ('ccg', c) in flags) for c, p in zip(ids[1:], pairs)],
        )
        # Without templates, no pair has a waveform to compare.
        if any(p.shape is not None for p in pairs):
            row(f'Shape vs {first}', [(_number(p.shape, '{:.3f}'), False) for p in pairs])
            row(f'Size vs {first}', [(_number(p.size, '{:.3f}'), False) for p in pairs])
    # What decides a merge comes first: a table too short for all rows cuts the last ones.
    rows.sort(key=lambda row: _ROW_ORDER.index(row[0].split(' vs ')[0]))
    # The rows are built with the merged cluster last.
    return header, [(label, [cells[-1], *cells[:-1]]) for label, cells in rows]


def format_summary_html(summary):
    """Return the summary as an HTML table, for a Qt label or tooltip.

    The values that cross a threshold (`summary.flags`) are colored.

    """
    header, rows = summary_rows(summary)
    cell = 'padding: 1px 5px; white-space: nowrap;'
    lines = ['<table cellspacing="0" style="font-size: 12px; font-weight: normal;">']
    lines.append(
        '<tr>'
        + ''.join(
            f'<th align="{"left" if i == 0 else "right"}" style="{cell}">{escape(name)}</th>'
            for i, name in enumerate(header)
        )
        + '</tr>'
    )
    for label, cells in rows:
        line = f'<tr><td align="left" style="{cell}">{escape(label)}</td>'
        for text, flagged in cells:
            text = escape(text)
            if flagged:
                text = f'<span style="color: {_FLAG_COLOR}; font-weight: bold;">{text}</span>'
            line += f'<td align="right" style="{cell}">{text}</td>'
        lines.append(line + '</tr>')
    lines.append('</table>')
    for note in summary.notes:
        lines.append(f'<div style="font-size: 11px; font-weight: normal;">{escape(note)}</div>')
    return ''.join(lines)


def format_summary_text(summary):
    """Return the summary as an aligned plain-text table; flagged values end with `!`."""
    header, rows = summary_rows(summary)
    table = [header] + [
        [label, *(text + (' !' if flagged else '') for text, flagged in cells)]
        for label, cells in rows
    ]
    widths = [max(len(line[i]) for line in table) for i in range(len(header))]
    lines = [
        '  '.join(
            text.ljust(width) if i == 0 else text.rjust(width)
            for i, (text, width) in enumerate(zip(line, widths))
        ).rstrip()
        for line in table
    ]
    return '\n'.join(lines + summary.notes)


def format_contamination(summary):
    """Return the contamination before and after the merge as a short text, or ''."""
    if not summary.has_contam:
        return ''
    before = ', '.join(_number(summary.contam_pct[c], '{:.1f}') for c in summary.cluster_ids)
    after = _number(summary.merged_contam_pct, '{:.1f}')
    return f'ContamPct {before} → {after}%'


def format_summary_line(summary):
    """Return the summary on one line, for the log."""
    ids = summary.cluster_ids
    parts = [
        f'spikes {" + ".join(str(summary.n_spikes[c]) for c in ids)} = {summary.n_spikes_merged}'
    ]
    contamination = format_contamination(summary)
    if contamination:
        parts.append(contamination)
    if summary.has_pairs:
        for c in ids[1:]:
            p = summary.pairs[c]
            parts.append(
                f'{c} vs {ids[0]}: ccg {_number(p.ccg, "{:.1f}")}% ({_verdict(p)}), '
                f'shape {_number(p.shape, "{:.3f}")}, size {_number(p.size, "{:.3f}")}'
            )
    if summary.merged_amplitude is not None:
        parts.append(
            f'amplitude bimodality {_number(summary.merged_amplitude.bimodality, "{:.2f}")}'
        )
    to = '' if summary.to is None else f' as {summary.to}'
    return f'Merging clusters {" + ".join(map(str, ids))}{to}: ' + '; '.join(parts) + '.'
