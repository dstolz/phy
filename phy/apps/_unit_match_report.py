"""Match the units of several sessions of one probe: tables and a self-contained HTML report.

This is the command `phy match-units`. It reads the datasets and writes only its own output
files; no dataset is modified. The matching is in `phy.cluster._unit_match`; the drawing of a
match (`draw_match()`) is shared with the Unit Match view of the GUI.

"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import base64
import io
import logging
from pathlib import Path

import numpy as np

from phy.cluster import _unit_match as um

from ._classifier_report import _CSS, _RC, GRID, INK_SECONDARY, MUTED, _e, _table

logger = logging.getLogger(__name__)

TSV_NAME = 'unit_matches.tsv'
TRACKS_NAME = 'tracked_units.tsv'
REPORT_NAME = 'unit_matches.html'

# Session A and session B, from the categorical palette of the classifier report.
COLOR_A = '#257de0'
COLOR_B = '#f47230'

LIMITS = (
    "Unit matching compares the sorter's templates, not the raw data, and assumes that the "
    'probe moved rigidly between the sessions and did not drift within a session. The shift '
    'is removed to the nearest recording site, without interpolating waveforms. The score has '
    'not been validated against ground truth: the split-half control only shows how well the '
    'units of one session can be told apart. Matches are propositions to review.'
)


# ------------------------------------------------------------------------------
# Computation
# ------------------------------------------------------------------------------


def no_template_message(session):
    """Why a session has no unit although it has clusters to match, or None."""
    if len(session) or not session.n_without_template:
        return None
    return (
        f'None of the {session.n_without_template} units to match in {session.label} '
        f'({session.path}) has a template: `templates.npy` is missing, cannot be read or does '
        'not have them.'
    )


def _no_units_message(session, groups):
    if no_template_message(session):
        return no_template_message(session)
    if groups == 'good':
        return (
            f'No unit is labelled good in {session.label} ({session.path}). Label good units '
            'and save, or match every unit not labelled noise with `--groups all`.'
        )
    return f'There is no unit to match in {session.label} ({session.path}).'


def compute_matches(
    params_paths, params=None, groups='good', control=True, progress=None, model_kwargs=None
):
    """Match the units of consecutive sessions.

    Parameters
    ----------
    params_paths : list
        The `params.py` of each session, in chronological order. At least two.
    params : MatchParams
    groups : str
        `good` or `all` (every unit not labelled noise).
    control : bool
        Whether to run the split-half control on each session.
    progress : function
        Called with a short message as the computation advances.

    Returns
    -------
    data : dict
        `sessions` (list of SessionUnits), `results` (one per pair of consecutive sessions),
        `controls` (one per session, or an empty list), `tracks` (tracked units), `params`
        and `groups`.

    """
    params = params or um.MatchParams()
    progress = progress or (lambda message: None)
    if len(params_paths) < 2:
        raise ValueError('Unit matching needs at least two sessions.')
    labels = um.session_labels(params_paths)
    sessions, controls = [], []
    for path, label in zip(params_paths, labels):
        progress(f'Reading {label}')
        model = um.read_model(path, **(model_kwargs or {}))
        try:
            session = um.session_from_model(model, label=label, path=path, groups=groups)
            if not len(session):
                raise ValueError(_no_units_message(session, groups))
            sessions.append(session)
            if control:
                progress(f'Split-half control of {label}')
                controls.append(
                    um.split_half_control(model, label=label, groups=groups, params=params)
                )
        finally:
            model.close()
    results = [
        um.match_sessions(a, b, params, progress=progress)
        for a, b in zip(sessions[:-1], sessions[1:])
    ]
    return {
        'sessions': sessions,
        'results': results,
        'controls': controls,
        'tracks': um.chain_matches(sessions, results),
        'params': params,
        'groups': groups,
    }


# ------------------------------------------------------------------------------
# Text
# ------------------------------------------------------------------------------


def _f(value, digits=2):
    return '' if value is None else f'{value:.{digits}f}'


def _pct(value):
    return '–' if value is None else f'{100 * value:.0f}%'


def shift_text(result):
    """The estimated probe shift of a result, in words."""
    if result.shift_n_pairs:
        # Adding 0 turns a rounded -0.0 into 0.0.
        x, y = np.round(result.shift, 1) + 0.0
        return f'x {x:+.1f} µm, y {y:+.1f} µm (median of {result.shift_n_pairs} pairs of units)'
    if result.params.max_shift_um <= 0:
        return 'not estimated (turned off)'
    return 'not estimated: too few alike pairs of units; none removed'


def summary_text(result):
    """One line on a result: counts and shift."""
    return (
        f'{len(result.matches)} matches between {len(result.a)} units of {result.a.label} and '
        f'{len(result.b)} units of {result.b.label} (score ≥ {result.params.threshold:g}). '
        f'Probe shift: {shift_text(result)}.'
    )


def control_text(control, threshold):
    """One line on a split-half control at a threshold."""
    if not control.n_units:
        return f'Control of {control.label}: no unit with at least {um.CONTROL_MIN_SPIKES} spikes.'
    t, found, false_match, look_alike = um.control_at(control, threshold)
    return (
        f'Control of {control.label} (halves of {control.n_units} units, score ≥ {t:g}): '
        f'{_pct(found)} matched with themselves, {_pct(false_match)} with another unit; '
        f'{_pct(look_alike)} have a look-alike unit.'
    )


# ------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------


def _png(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format='png', dpi=90, metadata={'Software': None})
    data = base64.b64encode(buffer.getvalue()).decode('ascii')
    return f'<img alt="" style="max-width:100%;height:auto" src="data:image/png;base64,{data}">'


def _new_figure(width, height):
    from matplotlib.figure import Figure

    return Figure(figsize=(width, height), layout='constrained')


def _spacing(positions):
    """Smallest horizontal and vertical steps between channel positions, in µm."""
    out = []
    for column in positions.T:
        steps = np.diff(np.unique(np.round(column, 3)))
        out.append(float(steps.min()) if len(steps) else 20.0)
    return out


def draw_match(figure, result, match):
    """Draw one match in a matplotlib figure: the two mean waveforms on the shared channels,
    each channel at its position on the probe, and the two autocorrelograms.

    `match` is a row of `result.matches`.

    """
    import matplotlib

    a, b = result.a, result.b
    i = int(np.flatnonzero(a.unit_ids == match['unit_a'])[0])
    j = int(np.flatnonzero(b.unit_ids == match['unit_b'])[0])
    wa, wb, channels = um.pair_waveforms(a, i, b, j, result.a_to_b, result.params.n_channels)
    figure.clear()
    with matplotlib.rc_context(_RC):
        ax, ax_acg = figure.subplots(1, 2, width_ratios=(1.5, 1))
        positions = a.channel_positions[channels]
        dx, dy = _spacing(positions) if len(channels) else (20.0, 20.0)
        peak = max(np.abs(wa).max(initial=0), np.abs(wb).max(initial=0)) or 1.0
        t = np.linspace(-0.4, 0.4, wa.shape[0]) * dx
        for k, (x, y) in enumerate(positions):
            ax.plot(x + t, y + 0.9 * dy * wa[:, k] / peak, color=COLOR_A, lw=1)
            ax.plot(x + t, y + 0.9 * dy * wb[:, k] / peak, color=COLOR_B, lw=1)
        # Positions of the two units, in the coordinates of session A.
        pa = result.positions_a[i]
        pb = result.positions_b[j] - result.shift
        ax.plot(*pa, 'o', color=COLOR_A, ms=7, mfc='none', mew=1.5)
        ax.plot(*pb, 'x', color=COLOR_B, ms=7, mew=1.5)
        ax.set_xlabel(f'x (µm) · {len(channels)} shared channels · ○ × unit positions')
        ax.set_ylabel('y (µm)')
        ax.margins(0.08)

        lags = (np.arange(um.ACG_N_BINS) + 0.5) * um.ACG_BIN * 1e3
        drawn = False
        for session, index, unit, color in (
            (a, i, match['unit_a'], COLOR_A),
            (b, j, match['unit_b'], COLOR_B),
        ):
            values = session.acg[index]
            if np.isfinite(values).all():
                drawn = True
            else:
                values = np.full(um.ACG_N_BINS, np.nan)
            ax_acg.plot(lags, values, color=color, lw=1.2, label=f'{session.label} · {unit}')
        ax_acg.legend(loc='lower right')
        if not drawn:
            ax_acg.text(
                0.5,
                0.6,
                'Too few spikes for\nan autocorrelogram',
                transform=ax_acg.transAxes,
                ha='center',
                va='center',
                color=INK_SECONDARY,
            )
        ax_acg.set_xlabel('Lag (ms)')
        ax_acg.set_ylabel('Autocorrelogram / mean')
        ax_acg.set_xlim(0, um.ACG_N_BINS * um.ACG_BIN * 1e3)
        ax_acg.set_ylim(bottom=0)
        parts = [f'score {match["score"]:.2f}']
        if match.get('runner_up_score') is not None:
            parts.append(f'runner-up {match["runner_up_score"]:.2f}')
        for name, key in (('waveform', 'waveform'), ('ACG', 'acg'), ('amplitude', 'amplitude')):
            if match.get(key) is not None:
                parts.append(f'{name} {match[key]:.2f}')
        if match.get('distance_um') is not None:
            parts.append(f'{match["distance_um"]:.0f} µm apart')
        figure.suptitle(
            f'{a.label} unit {match["unit_a"]}  vs  {b.label} unit {match["unit_b"]}\n'
            + ' · '.join(parts),
            x=0.01,
            ha='left',
            fontsize=9,
        )
    return figure


def _positions_figure(result):
    """Units of both sessions on the probe, matches linked."""
    a, b = result.a, result.b
    figure = _new_figure(4.2, 5.2)
    ax = figure.subplots()
    pa, pb = result.positions_a, result.positions_b - result.shift
    ax.scatter(*a.channel_positions.T, s=6, color=GRID, marker='s', label='channels', zorder=1)
    index_a = {int(u): k for k, u in enumerate(a.unit_ids)}
    index_b = {int(u): k for k, u in enumerate(b.unit_ids)}
    for match in result.matches:
        p, q = pa[index_a[match['unit_a']]], pb[index_b[match['unit_b']]]
        ax.plot([p[0], q[0]], [p[1], q[1]], color=MUTED, lw=0.8, zorder=2)
    ax.scatter(*pa.T, s=22, facecolors='none', edgecolors=COLOR_A, label=a.label, zorder=3)
    ax.scatter(*pb.T, s=22, marker='x', color=COLOR_B, label=f'{b.label}, shift removed', zorder=3)
    ax.set_xlabel('x (µm)')
    ax.set_ylabel('y (µm)')
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.12), borderaxespad=0)
    return figure


def _histogram_figure(groups, threshold, xlabel='Score'):
    """Overlaid histograms of scores. `groups` is a list of `(label, values, color)`."""
    figure = _new_figure(5.2, 2.8)
    ax = figure.subplots()
    bins = np.linspace(0, 1, 41)
    for label, values, color in groups:
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        ax.hist(
            values,
            bins=bins,
            histtype='stepfilled',
            alpha=0.45,
            color=color,
            label=f'{label} ({len(values)})',
        )
    ax.axvline(threshold, color=INK_SECONDARY, lw=1, ls='--')
    ax.text(
        threshold,
        1.0,
        f' threshold {threshold:g}',
        transform=ax.get_xaxis_transform(),
        va='top',
        fontsize=8,
        color=INK_SECONDARY,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Count')
    ax.set_xlim(0, 1)
    ax.legend(loc='upper left')
    return figure


# ------------------------------------------------------------------------------
# HTML
# ------------------------------------------------------------------------------


def _figure_block(title, caption, *markup):
    return (
        f'<figure><h3>{_e(title)}</h3>{"".join(markup)}'
        f'<figcaption>{_e(caption)}</figcaption></figure>'
    )


def _header(data):
    import phy

    params = data['params']
    weights = ', '.join(f'{name} {w:g}' for name, w in params.weights.items() if w > 0)
    groups = 'units labelled good' if data['groups'] == 'good' else 'every unit not labelled noise'
    items = [
        ('phy', phy.__build_label__),
        ('Units', groups),
        ('Score threshold', f'{params.threshold:g}'),
        ('Largest distance', f'{params.max_distance_um:g} µm, after removing the probe shift'),
        (
            'Largest probe shift',
            f'{params.max_shift_um:g} µm' if params.max_shift_um > 0 else 'not estimated',
        ),
        ('Largest time shift', f'{params.max_lag_ms:g} ms'),
        ('Score weights', weights),
    ]
    for session in data['sessions']:
        without = (
            f'; {session.n_without_template} left out for lack of a template'
            if session.n_without_template
            else ''
        )
        items.append(
            (
                f'Session {session.label}',
                f'{len(session)} units, {len(session.channel_positions)} channels{without} — '
                f'{session.path}',
            )
        )
    rows = ''.join(f'<dt>{_e(key)}</dt><dd>{_e(value)}</dd>' for key, value in items)
    return (
        '<h1>Unit matching between sessions</h1>'
        f'<p class="note">{_e(LIMITS)}</p><dl>{rows}</dl>'
        '<p class="note">The score of a pair is the weighted mean of its components, each '
        'between 0 and 1: <b>waveform</b>, 2c − 1 (0 if negative) where c is the cosine '
        'similarity of the mean waveforms on the shared channels; <b>distance</b>, '
        'exp(−d²/2σ²) of the distance d between the unit positions, σ a third of the largest '
        'distance; <b>acg</b>, correlation of the '
        'autocorrelogram shapes from 0 to 100 ms; <b>peak_shape</b>, cosine similarity of the '
        "waveforms on each unit's own peak channel; <b>amplitude</b>, smaller over larger "
        'amplitude. A component that cannot be computed is left out of the mean and its cell '
        'is empty. The runner-up is the best score of either unit with any other unit: a '
        'runner-up close to the score marks an ambiguous match.</p>'
    )


def _match_table(result):
    headers = [
        f'Unit {result.a.label}',
        f'Unit {result.b.label}',
        'Score',
        'Runner-up',
        'Runner-up unit',
        'Waveform',
        'Distance',
        'ACG',
        'Peak shape',
        'Amplitude',
        'Distance (µm)',
        'Shared channels',
        f'Rate {result.a.label} (sp/s)',
        f'Rate {result.b.label} (sp/s)',
    ]
    rows = []
    for m in result.matches:
        runner = (
            f'{m["runner_up_session"]} {m["runner_up_unit"]}'
            if m['runner_up_unit'] is not None
            else ''
        )
        rows.append(
            [
                m['unit_a'],
                m['unit_b'],
                _f(m['score']),
                _f(m['runner_up_score']),
                runner,
                _f(m['waveform']),
                _f(m['distance']),
                _f(m['acg']),
                _f(m['peak_shape']),
                _f(m['amplitude']),
                _f(m['distance_um'], 1),
                m['n_shared_channels'],
                _f(m['firing_rate_a']),
                _f(m['firing_rate_b']),
            ]
        )
    return _table(headers, rows, text_columns=(4,))


def _unmatched(label, units):
    if not units:
        return f'<p>Every unit of {_e(label)} has a match.</p>'
    cells = ', '.join(
        f'{u["unit"]}' + (f' (best {u["best_score"]:.2f})' if u['best_score'] is not None else '')
        for u in units
    )
    return (
        f'<details><summary>{len(units)} units of {_e(label)} without a match</summary>'
        f'<p>{_e(cells)}</p><p class="note">In brackets, the best score with a candidate '
        'unit of the other session; none when no unit is close enough.</p></details>'
    )


def _pair_section(number, result):
    a, b = result.a, result.b
    n_shared = int(np.sum(result.a_to_b >= 0))
    parts = [f'<h2>{number}. {_e(a.label)} → {_e(b.label)}</h2>']
    parts.append(f'<p>{_e(summary_text(result))}</p>')
    parts.append(
        f'<p class="note">{n_shared} channels are in both sessions, of '
        f'{len(a.channel_positions)} and {len(b.channel_positions)}; they are matched by '
        'position.</p>'
    )
    if not n_shared:
        parts.append(
            '<p class="warning">The sessions have no channel at the same position: no pair of '
            'units can be compared. Are these recordings of the same probe?</p>'
        )
    matched = [m['score'] for m in result.matches]
    runner = [m['runner_up_score'] for m in result.matches if m['runner_up_score'] is not None]
    other = result.score[result.candidates]
    histogram = _histogram_figure(
        [
            ('all candidate pairs', other, MUTED),
            ('runner-up of a match', runner, COLOR_B),
            ('matches', matched, COLOR_A),
        ],
        result.params.threshold,
    )
    parts.append(
        _figure_block(
            'Scores',
            'Scores of the accepted matches, of their runners-up, and of every candidate pair '
            '(pairs of units closer than the largest distance). Matches well apart from the '
            'runners-up are unambiguous.',
            _png(histogram),
        )
    )
    parts.append(
        _figure_block(
            'Positions',
            'Unit positions on the shared channels (amplitude-weighted center of mass), with '
            'the estimated shift removed from the second session. Lines link matched units.',
            _png(_positions_figure(result)),
        )
    )
    parts.append(_figure_block('Matches', 'Sorted by decreasing score.', _match_table(result)))
    parts.append(_unmatched(a.label, result.unmatched_a))
    parts.append(_unmatched(b.label, result.unmatched_b))
    if result.matches:
        parts.append('<h3>Each match</h3>')
    figure = _new_figure(7.6, 3.4)
    for match in result.matches:
        parts.append(f'<figure>{_png(draw_match(figure, result, match))}</figure>')
    return ''.join(parts)


def _control_section(number, data):
    controls = data['controls']
    threshold = data['params'].threshold
    parts = [f'<h2>{number}. Control within each session</h2>']
    parts.append(
        '<p class="note">The spikes of each unit are split in two halves in time, and the '
        'halves are matched like two sessions, without probe shift. Each unit should be '
        'matched with itself. <b>Look-alike</b> is the fraction of units for which another '
        'unit of the session scores at least the threshold: these would be matched wrongly if '
        'their true partner were missing from the other session. The two halves share the '
        "sorter's templates, so this control is optimistic about changes between days.</p>"
    )
    for control in controls:
        parts.append(f'<h3>{_e(control.label)}</h3><p>{_e(control_text(control, threshold))}</p>')
        if control.n_excluded:
            parts.append(
                f'<p class="note">{control.n_excluded} units with fewer than '
                f'{um.CONTROL_MIN_SPIKES} spikes are left out of the control.</p>'
            )
        if not control.n_units:
            continue
        rows = [
            [f'{t:g}', _pct(found), _pct(false), _pct(alike)]
            for t, found, false, alike in zip(
                control.thresholds, control.found, control.false_match, control.look_alike
            )
        ]
        table = _table(
            ['Threshold', 'Matched with itself', 'Matched with another unit', 'Look-alike'], rows
        )
        histogram = _histogram_figure(
            [
                ('best other unit', control.look_alike_scores, COLOR_B),
                ('same unit, other half', control.self_scores, COLOR_A),
            ],
            threshold,
        )
        parts.append(
            _figure_block(
                f'Control of {control.label}',
                f'Scores between the two halves of {control.n_units} units: each unit with '
                'itself, and with the best other unit.',
                _png(histogram),
                table,
            )
        )
    return ''.join(parts)


def _tracks_section(number, data):
    sessions, tracks = data['sessions'], data['tracks']
    kept = [t for t in tracks if t['n_sessions'] > 1]
    rows = [
        [t['tracked_id'], t['n_sessions']] + ['' if u is None else u for u in t['units']]
        for t in sorted(kept, key=lambda t: (-t['n_sessions'], t['tracked_id']))
    ]
    table = _table(['Tracked unit', 'Sessions'] + [s.label for s in sessions], rows)
    return (
        f'<h2>{number}. Tracked units</h2>'
        f'<p>{len(kept)} units are followed over at least two consecutive sessions, of '
        f'{len(tracks)} tracked units in all. A unit missing from one session ends its track: '
        'only consecutive sessions are compared.</p>' + table
    )


def render_report(data):
    """Return the report as one HTML document, figures included."""
    import matplotlib

    body = [_header(data)]
    number = 0
    with matplotlib.rc_context(_RC):
        for result in data['results']:
            number += 1
            body.append(_pair_section(number, result))
        if data['controls']:
            number += 1
            body.append(_control_section(number, data))
        if len(data['sessions']) > 2:
            number += 1
            body.append(_tracks_section(number, data))
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Unit matching between sessions</title><style>{_CSS}</style></head>'
        f'<body><main>{"".join(body)}</main></body></html>\n'
    )


# ------------------------------------------------------------------------------
# Command
# ------------------------------------------------------------------------------


def match_units(
    params_paths,
    out_dir=None,
    params=None,
    groups='good',
    control=True,
    echo=print,
    model_kwargs=None,
):
    """Match the units of several sessions and write the match table and the report.

    Writes `unit_matches.tsv` and `unit_matches.html` in `out_dir` (the current directory by
    default), and `tracked_units.tsv` with more than two sessions. Nothing is written in the
    datasets.

    Returns the dictionary of `compute_matches()` with the paths written under `files`.

    """
    out_dir = Path(out_dir) if out_dir else Path.cwd()
    data = compute_matches(
        params_paths,
        params=params,
        groups=groups,
        control=control,
        progress=echo,
        model_kwargs=model_kwargs,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [um.write_matches_tsv(out_dir / TSV_NAME, data['results'])]
    if len(data['sessions']) > 2:
        files.append(um.write_tracks_tsv(out_dir / TRACKS_NAME, data['sessions'], data['tracks']))
    report = out_dir / REPORT_NAME
    report.write_text(render_report(data), encoding='utf8')
    files.append(report)
    data['files'] = files
    for result in data['results']:
        echo(summary_text(result))
    for control_ in data['controls']:
        echo(control_text(control_, data['params'].threshold))
    if len(data['sessions']) > 2:
        n = sum(t['n_sessions'] > 1 for t in data['tracks'])
        echo(f'{n} units are followed over at least two consecutive sessions.')
    for path in files:
        echo(f'Written: {path.resolve()}')
    return data
