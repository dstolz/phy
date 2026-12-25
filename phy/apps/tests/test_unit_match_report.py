"""Tests of the command `phy match-units` and of its report."""

import re

from click.testing import CliRunner
from phylib.io.tests.conftest import _make_dataset
from pytest import approx, fixture, raises

from phy.apps import phycli
from phy.cluster import _unit_match as um
from phy.cluster.tests.test_unit_match import _digest
from phy.cluster.tests.unit_match_data import label_all, make_second_session

from .. import _unit_match_report as report


@fixture
def three_sessions(tempdir):
    """Three sessions of the mock dataset in `<day>/kilosort4`, every cluster good: the second
    has two channels fewer and its probe 20 µm further, the third one channel fewer."""
    day1 = tempdir / 'day1' / 'kilosort4'
    day1.mkdir(parents=True)
    params_1 = _make_dataset(day1, param='dense', has_spike_attributes=False)
    label_all(day1)
    params_2, truth_12 = make_second_session(
        day1,
        tempdir / 'day2' / 'kilosort4',
        seed=1,
        drop_channels=(3, 10),
        position_shift=(0.0, 20.0),
        noise=0.05,
    )
    params_3, truth_23 = make_second_session(
        params_2.parent, tempdir / 'day3' / 'kilosort4', seed=2, drop_channels=(5,), noise=0.05
    )
    return (params_1, params_2, params_3), (truth_12, truth_23)


def _read_tsv(path):
    lines = path.read_text(encoding='utf8').splitlines()
    header = lines[0].split('\t')
    return [dict(zip(header, line.split('\t'))) for line in lines[1:]]


def test_cli_match_units(three_sessions, tempdir, monkeypatch):
    paths, (truth_12, truth_23) = three_sessions
    before = [_digest(p.parent) for p in paths]
    out_dir = tempdir / 'out'
    # The mock units have a handful of spikes each: lower the bar of the control.
    monkeypatch.setattr(um, 'CONTROL_MIN_SPIKES', 6)

    result = CliRunner().invoke(phycli, ['match-units', *map(str, paths), '-o', str(out_dir)])
    assert result.exit_code == 0, result.output
    assert re.search(
        r'6\d matches between 62 units of day1/kilosort4 and 62 units of day2/k', result.output
    )
    assert re.search(
        r'Probe shift: x [+-]0\.\d µm, y \+(19\.[5-9]|20\.[0-5]) µm \(median of \d+ pairs',
        result.output,
    )
    assert 'Control of day3/kilosort4 (halves of' in result.output
    assert sorted(p.name for p in out_dir.iterdir()) == [
        'tracked_units.tsv',
        'unit_matches.html',
        'unit_matches.tsv',
    ]

    # The match table: every unit with its true partner, for both pairs of sessions.
    rows = _read_tsv(out_dir / report.TSV_NAME)
    assert list(rows[0]) == list(um.MATCH_COLUMNS)
    for a, b, truth in (('day1', 'day2', truth_12), ('day2', 'day3', truth_23)):
        pair = [r for r in rows if r['session_a'] == f'{a}/kilosort4']
        assert {r['session_b'] for r in pair} == {f'{b}/kilosort4'}
        found = {int(r['unit_a']): int(r['unit_b']) for r in pair}
        # No wrong match; the few units next to a dropped channel may stay unmatched.
        assert all(truth[unit_a] == unit_b for unit_a, unit_b in found.items())
        assert len(found) >= 60
        assert {r['path_a'] for r in pair} == {str(paths[0 if a == 'day1' else 1])}
        assert all(0.8 <= float(r['score']) <= 1 for r in pair)
        # Too few spikes for an autocorrelogram: an empty cell.
        assert {r['acg'] for r in pair} == {''}
    shifts = {float(r['shift_y_um']) for r in rows if r['session_a'].startswith('day1')}
    assert len(shifts) == 1 and shifts.pop() == approx(20, abs=0.5)

    # Tracked units: units followed over the three sessions, each with its true partners.
    tracks = _read_tsv(out_dir / report.TRACKS_NAME)
    assert len({t['tracked_id'] for t in tracks}) == len(tracks) >= 62
    followed = [t for t in tracks if t['n_sessions'] == '3']
    assert len(followed) >= 58
    for track in followed:
        unit_1 = int(track['day1/kilosort4'])
        assert int(track['day2/kilosort4']) == truth_12[unit_1]
        assert int(track['day3/kilosort4']) == truth_23[truth_12[unit_1]]
    # A unit absent from a session has an empty cell.
    assert all(t['day1/kilosort4'] == '' for t in tracks if t['n_sessions'] == '1')

    # The report is one file with its figures, and loads nothing from the network.
    html = (out_dir / report.REPORT_NAME).read_text(encoding='utf8')
    assert html.startswith('<!DOCTYPE html>')
    assert not re.search(r'(src|href)="(?!data:)', html)
    assert 'http://' not in html and 'https://' not in html
    # Per pair: histogram, positions and one figure per match; per session: control histogram.
    assert html.count('<img ') == 2 * 2 + len(rows) + 3
    for text in ('Control within each session', 'Tracked units', 'Look-alike', 'runner-up'):
        assert text in html
    assert 'not been validated against ground truth' in html

    # Nothing is written in the datasets.
    assert [_digest(p.parent) for p in paths] == before


def test_cli_match_units_options(three_sessions, tempdir, monkeypatch):
    paths, (truth_12, _) = three_sessions
    monkeypatch.chdir(tempdir)
    result = CliRunner().invoke(
        phycli,
        [
            'match-units',
            str(paths[0]),
            str(paths[1]),
            '--threshold',
            '0.9',
            '--max-distance-um',
            '30',
            '--max-shift-um',
            '0',
            '--groups',
            'all',
            '--no-control',
        ],
    )
    assert result.exit_code == 0, result.output
    assert 'score ≥ 0.9' in result.output
    # The probe moved by 20 µm and no shift is removed.
    assert 'Probe shift: not estimated (turned off)' in result.output
    assert 'Control' not in result.output
    # Two sessions: no tracked units file; the files are in the current directory.
    assert (tempdir / report.TSV_NAME).exists() and (tempdir / report.REPORT_NAME).exists()
    assert not (tempdir / report.TRACKS_NAME).exists()
    rows = _read_tsv(tempdir / report.TSV_NAME)
    assert all(float(r['score']) >= 0.9 for r in rows)
    assert all(float(r['distance_um']) <= 30 for r in rows)
    html = (tempdir / report.REPORT_NAME).read_text(encoding='utf8')
    assert 'Control within each session' not in html and 'Tracked units' not in html
    assert 'without a match' in html


def test_cli_match_units_errors(three_sessions, tempdir):
    paths, _ = three_sessions
    runner = CliRunner()
    # One session is not enough.
    result = runner.invoke(phycli, ['match-units', str(paths[0]), '-o', str(tempdir / 'out')])
    assert result.exit_code != 0 and 'at least two sessions' in result.output
    result = runner.invoke(phycli, ['match-units'])
    assert result.exit_code != 0
    result = runner.invoke(phycli, ['match-units', str(paths[0]), str(tempdir / 'missing.py')])
    assert result.exit_code != 0
    result = runner.invoke(phycli, ['match-units', *map(str, paths[:2]), '--threshold', '2'])
    assert result.exit_code != 0

    # No good unit in a session: an explanation, and no output.
    label_all(paths[1].parent, group='mua')
    result = runner.invoke(
        phycli, ['match-units', *map(str, paths[:2]), '-o', str(tempdir / 'out')]
    )
    assert result.exit_code != 0
    assert 'No unit is labelled good in day2/kilosort4' in result.output
    assert '--groups all' in result.output
    assert not (tempdir / 'out').exists()
    with raises(ValueError, match='at least two'):
        report.compute_matches(paths[:1])


def test_report_without_match(three_sessions):
    """A report of sessions that share nothing says so."""
    paths, _ = three_sessions
    data = report.compute_matches(paths[:2], params=um.MatchParams(threshold=1.0), control=False)
    assert data['results'][0].matches == []
    html = report.render_report(data)
    assert '0 matches between' in html
    assert '62 units of day1/kilosort4 without a match' in html
    assert data['results'][0].shift == approx([0, 20], abs=0.5)
    assert 'median of' in report.shift_text(data['results'][0])
