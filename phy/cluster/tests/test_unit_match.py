"""Tests of the matching of units between sessions."""

import hashlib
from pathlib import Path

import numpy as np
from phylib.io.model import load_model
from phylib.io.tests.conftest import _make_dataset
from pytest import approx, fixture, raises

from .. import _unit_match as um
from .._metrics import waveform_shape_similarity
from .unit_match_data import label_all, make_second_session

# ------------------------------------------------------------------------------
# Synthetic sessions
# ------------------------------------------------------------------------------

N_SAMPLES = 61


def _probe(n_rows=30, pitch=20.0):
    """Two columns of sites."""
    return np.array([(x, pitch * row) for row in range(n_rows) for x in (0.0, 20.0)])


def _shape(width, asymmetry):
    t = np.arange(N_SAMPLES) - 20.0
    return -np.exp(-0.5 * (t / width) ** 2) + asymmetry * np.exp(
        -0.5 * ((t - 3 * width) / (2 * width)) ** 2
    )


def _neurons(n, seed=0, y_min=40.0, y_max=540.0):
    """Neurons spread along the probe, away from its ends, alternating sides."""
    rng = np.random.default_rng(seed)
    return [
        {
            'center': np.array([rng.uniform(-5, 25), y_min + (y_max - y_min) * k / max(1, n - 1)]),
            'amplitude': rng.uniform(50, 300),
            'width': rng.uniform(2.0, 6.0),
            'asymmetry': rng.uniform(0.1, 0.7),
            'rate': rng.uniform(2, 20),
            'refractory': rng.uniform(0.002, 0.03),
        }
        for k in range(n)
    ]


def _spike_times(neuron, duration, rng):
    """A renewal process with a neuron-specific refractory period."""
    n = int(neuron['rate'] * duration * 2)
    intervals = neuron['refractory'] + rng.exponential(1 / neuron['rate'], n)
    times = np.cumsum(intervals)
    return times[times < duration]


def _session(
    neurons, unit_ids, positions, label='s', drift=(0.0, 0.0), noise=0.0, seed=0, duration=600.0
):
    """The session in which the given neurons are recorded on the channels at `positions`,
    the probe having moved by `-drift` (the neurons appear `drift` further)."""
    rng = np.random.default_rng(seed)
    channels, waveforms, acg, n_spikes = [], [], [], []
    for neuron in neurons:
        d = np.linalg.norm(positions - (neuron['center'] + np.asarray(drift)), axis=1)
        footprint = neuron['amplitude'] * np.exp(-0.5 * (d / 25.0) ** 2)
        dense = footprint[None, :] * _shape(neuron['width'], neuron['asymmetry'])[:, None]
        dense = dense + noise * rng.standard_normal(dense.shape)
        order = np.argsort(-np.ptp(dense, axis=0))[:16]
        channels.append(order)
        waveforms.append(dense[:, order].astype(np.float32))
        times = _spike_times(neuron, duration, rng)
        n_spikes.append(len(times))
        shape = um.acg_shape(times)
        acg.append(np.full(um.ACG_N_BINS, np.nan) if shape is None else shape)
    n_spikes = np.array(n_spikes)
    return um.SessionUnits(
        label=label,
        path='',
        unit_ids=np.asarray(unit_ids),
        channel_positions=positions,
        sample_rate=30000.0,
        channels=channels,
        waveforms=waveforms,
        n_spikes=n_spikes,
        firing_rate=n_spikes / duration,
        acg=np.array(acg).reshape(len(neurons), um.ACG_N_BINS),
        groups=['good'] * len(neurons),
    )


def _two_sessions(n=20, drift=(0.0, 0.0), drop=(), noise=2.0, only_a=2, only_b=2, seed=0):
    """Two sessions sharing `n` neurons, with `only_a` and `only_b` neurons of their own.

    Returns the sessions and the true correspondence between unit ids."""
    neurons = _neurons(n + only_a + only_b, seed=seed)
    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(len(neurons))
    shared, in_a, in_b = order[:n], order[n : n + only_a], order[n + only_a :]
    positions = _probe()
    index_a = np.concatenate([shared, in_a])
    index_b = rng.permutation(np.concatenate([shared, in_b]))
    a = _session(
        [neurons[k] for k in index_a], index_a, positions, 'A', noise=noise, seed=seed + 2
    )
    keep = np.setdiff1d(np.arange(len(positions)), drop)
    b = _session(
        [neurons[k] for k in index_b],
        1000 + index_b,
        positions[keep],
        'B',
        drift=drift,
        noise=noise,
        seed=seed + 3,
    )
    truth = {int(k): int(1000 + k) for k in shared}
    return a, b, truth


def _check(result, truth, n_missed=0):
    found = {m['unit_a']: m['unit_b'] for m in result.matches}
    wrong = {a: b for a, b in found.items() if truth.get(a) != b}
    assert not wrong
    assert len(found) >= len(truth) - n_missed


# ------------------------------------------------------------------------------
# Building blocks
# ------------------------------------------------------------------------------


def test_params():
    with raises(ValueError):
        um.MatchParams(threshold=1.5)
    with raises(ValueError):
        um.MatchParams(max_distance_um=0)
    with raises(ValueError):
        um.MatchParams(max_shift_um=-1)
    with raises(ValueError):
        um.MatchParams(weights={'nope': 1})
    with raises(ValueError):
        um.MatchParams(weights={'waveform': 0})
    assert sum(um.DEFAULT_WEIGHTS.values()) == approx(1)


def test_match_channels():
    positions = _probe(4)
    # The same channels in another order, some missing.
    keep = np.array([5, 0, 7, 2, 3])
    a_to_b = um.match_channels(positions, positions[keep])
    for a, b in enumerate(a_to_b):
        if a in keep:
            assert keep[b] == a
        else:
            assert b == -1
    # A shift of one row.
    a_to_b = um.match_channels(positions, positions, shift=(0, 20))
    assert list(a_to_b) == [2, 3, 4, 5, 6, 7, -1, -1]
    # A shift smaller than half the pitch keeps the channels.
    assert list(um.match_channels(positions, positions, shift=(0, 7))) == list(range(8))
    # Different probes share no channel.
    assert (um.match_channels(positions, positions + 1000) == -1).all()
    assert len(um.match_channels(positions[:0], positions)) == 0


def test_peak_shape_matrix():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4, 30))
    b = rng.standard_normal((5, 30))
    b[2] = 3 * np.roll(a[1], 2)
    b[4] = 0
    for max_lag in (0, 3):
        m = um.peak_shape_matrix(a, b, max_lag=max_lag)
        for i in range(4):
            for j in range(5):
                expected = waveform_shape_similarity(a[i][:, None], b[j][:, None], max_lag)[0]
                assert m[i, j] == approx(expected, abs=1e-12)
    assert um.peak_shape_matrix(a, b, max_lag=3)[1, 2] > 0.9
    assert um.peak_shape_matrix(a[:0], b).shape == (0, 5)


def test_estimate_shift():
    rng = np.random.default_rng(0)
    pos_a = rng.uniform(0, 400, (30, 2))
    pos_b = pos_a + (3.0, -17.0) + rng.normal(0, 1, (30, 2))
    alike = np.eye(30, dtype=bool)
    # Some wrong votes.
    alike[rng.integers(0, 30, 20), rng.integers(0, 30, 20)] = True
    shift, n = um.estimate_shift(pos_a, pos_b, alike, max_shift_um=50)
    assert shift == approx([3.0, -17.0], abs=1.0)
    assert n >= 25
    # Too few votes, or shift estimation turned off: no shift.
    assert um.estimate_shift(pos_a, pos_b, alike & False, 50)[1] == 0
    shift, n = um.estimate_shift(pos_a[:3], pos_b[:3], np.eye(3, dtype=bool), 50)
    assert (shift == 0).all() and n == 0
    assert um.estimate_shift(pos_a, pos_b, alike, 0)[1] == 0
    # A shift beyond the largest shift is not found.
    assert um.estimate_shift(pos_a, pos_a + (0, 80), np.eye(30, dtype=bool), 50)[1] == 0


def test_assign():
    score = np.array([[0.9, 0.85, 0.0], [0.88, 0.2, 0.0], [0.0, 0.0, 0.6]])
    candidates = score > 0
    # One-to-one: the best total, not each unit's best partner.
    assert assign_set(score, candidates, 0.5) == {(0, 1), (1, 0), (2, 2)}
    assert assign_set(score, candidates, 0.7) == {(0, 1), (1, 0)}
    assert assign_set(score, candidates, 0.95) == set()
    # Pairs that are not candidates are never matched, whatever their score.
    candidates[2, 2] = False
    assert assign_set(score, candidates, 0.5) == {(0, 1), (1, 0)}
    assert um.assign(np.zeros((0, 3)), np.zeros((0, 3), dtype=bool), 0.5) == []


def assign_set(score, candidates, threshold):
    return set(um.assign(score, candidates, threshold))


def test_acg_shape():
    rng = np.random.default_rng(0)
    neuron = {'rate': 10.0, 'refractory': 0.01}
    shape = um.acg_shape(_spike_times(neuron, 600, rng))
    assert shape.shape == (um.ACG_N_BINS,)
    assert shape.mean() == approx(1)
    # Refractory: no pair of spikes closer than 10 ms.
    assert shape[:8].max() < 0.2 < shape[30:].min()
    # Too few spikes: no shape, rather than a noisy one.
    assert um.acg_shape([0.1, 0.2, 5.0]) is None
    assert um.acg_shape([]) is None


def test_session_labels(tempdir):
    paths = [
        tempdir / 'day1' / 'kilosort4' / 'params.py',
        tempdir / 'day2' / 'kilosort4' / 'params.py',
    ]
    assert um.session_labels(paths) == ['day1/kilosort4', 'day2/kilosort4']
    assert um.session_labels([tempdir / 'a' / 'params.py', tempdir / 'b' / 'params.py']) == [
        'a',
        'b',
    ]
    same = um.session_labels([paths[0], paths[0]])
    assert len(set(same)) == 2


# ------------------------------------------------------------------------------
# Matching synthetic sessions
# ------------------------------------------------------------------------------


def test_match_same_neurons():
    a, b, truth = _two_sessions()
    result = um.match_sessions(a, b)
    _check(result, truth)
    assert len(result.matches) == len(truth) == 20
    assert result.shift == approx([0, 0], abs=1.5)
    # The neurons of one session only have no match, and are listed.
    assert len(result.unmatched_a) == 2 and len(result.unmatched_b) == 2
    assert {u['unit'] for u in result.unmatched_a} == set(a.unit_ids.tolist()) - set(truth)
    for match in result.matches:
        assert 0.8 <= match['score'] <= 1
        assert match['waveform'] > 0.8 and match['waveform_cosine'] > 0.9
        assert match['distance_um'] < 5
        assert match['acg'] is not None
        assert match['n_shared_channels'] >= 12
        # The runner-up is another unit, and scores less.
        if match['runner_up_score'] is not None:
            assert match['runner_up_score'] < match['score']
            assert match['runner_up_session'] in ('A', 'B')
            assert match['runner_up_unit'] not in (
                match['unit_b'] if match['runner_up_session'] == 'B' else match['unit_a'],
            )


def test_match_dropped_channels():
    """Sessions with different excluded channels are compared on the channels both have."""
    drop = (3, 10, 11, 20, 33, 40)
    a, b, truth = _two_sessions(drop=drop)
    result = um.match_sessions(a, b)
    assert (result.a_to_b >= 0).sum() == len(a.channel_positions) - len(drop)
    assert (result.a_to_b[list(drop)] == -1).all()
    # Matched by position: the index of a channel differs between the sessions.
    assert result.a_to_b[12] == 12 - 3
    _check(result, truth, n_missed=1)


def test_match_probe_shift():
    """A rigid shift of one row of sites, with dropped channels: the shift is estimated and
    removed, and the waveforms are compared on the shifted channels."""
    a, b, truth = _two_sessions(drift=(0.0, 20.0), drop=(7, 30))
    result = um.match_sessions(a, b)
    assert result.shift == approx([0, 20], abs=2)
    assert result.shift_n_pairs >= 5
    _check(result, truth, n_missed=2)
    # Channel 0 of A, at (0, 0), is compared with the channel of B at (0, 20).
    assert tuple(b.channel_positions[result.a_to_b[0]]) == (0.0, 20.0)

    # Without removing the shift, the same threshold accepts fewer matches.
    result_0 = um.match_sessions(a, b, estimate_shift_=False)
    assert result_0.shift_n_pairs == 0 and (result_0.shift == 0).all()
    assert len(result_0.matches) < len(result.matches)
    turned_off = um.match_sessions(a, b, um.MatchParams(max_shift_um=0))
    assert turned_off.shift_n_pairs == 0


def test_match_sub_pitch_shift():
    a, b, truth = _two_sessions(drift=(0.0, 6.0))
    result = um.match_sessions(a, b)
    assert result.shift == approx([0, 6], abs=2)
    _check(result, truth, n_missed=1)


def test_match_threshold_and_distance():
    a, b, truth = _two_sessions()
    strict = um.match_sessions(a, b, um.MatchParams(threshold=1.0))
    assert strict.matches == []
    assert len(strict.unmatched_a) == len(a)
    # Unmatched units report their best candidate.
    assert all(u['best_score'] is not None for u in strict.unmatched_a if u['unit'] in truth)
    # Only pairs within the largest distance are candidates.
    result = um.match_sessions(a, b, um.MatchParams(max_distance_um=15))
    assert np.nanmax(result.distance_um[result.candidates]) <= 15
    assert (result.score[~result.candidates] == 0).all()


def test_match_missing_acg():
    """A component that cannot be computed is left out of the score, not counted as 0."""
    a, b, truth = _two_sessions(n=8, only_a=0, only_b=0)
    full = um.match_sessions(a, b)
    a.acg[:] = np.nan
    result = um.match_sessions(a, b)
    _check(result, truth)
    assert all(m['acg'] is None for m in result.matches)
    weights = um.DEFAULT_WEIGHTS
    for m in result.matches:
        expected = sum(weights[k] * m[k] for k in weights if k != 'acg') / (1 - weights['acg'])
        assert m['score'] == approx(expected)
    assert len(full.matches) == len(result.matches)


def test_match_weights():
    a, b, truth = _two_sessions(n=8, only_a=0, only_b=0)
    result = um.match_sessions(a, b, um.MatchParams(weights={'waveform': 1.0}))
    for m in result.matches:
        assert m['score'] == approx(m['waveform'])


def test_match_empty_and_incomparable():
    a, b, _ = _two_sessions(n=4, only_a=0, only_b=0)
    empty = um._subset(a, [])
    result = um.match_sessions(empty, b)
    assert result.matches == [] and len(result.unmatched_b) == len(b)
    result = um.match_sessions(a, empty)
    assert result.matches == [] and len(result.unmatched_a) == len(a)

    other_rate = um._subset(b, b.unit_ids)
    other_rate.sample_rate = 25000.0
    with raises(ValueError, match='sample rates'):
        um.match_sessions(a, other_rate)
    shorter = um._subset(b, b.unit_ids)
    shorter.waveforms = [w[:40] for w in shorter.waveforms]
    with raises(ValueError, match='lengths'):
        um.match_sessions(a, shorter)

    # Another probe: no shared channel, no candidate, no match.
    elsewhere = um._subset(b, b.unit_ids)
    elsewhere.channel_positions = b.channel_positions + 5000
    result = um.match_sessions(a, elsewhere)
    assert result.matches == [] and not result.candidates.any()


def test_control_from_halves():
    neurons = _neurons(12, seed=3)
    positions = _probe()
    ids = np.arange(12)
    first = _session(neurons, ids, positions, 'S (first half)', noise=2.0, seed=1)
    second = _session(neurons, ids, positions, 'S (second half)', noise=2.0, seed=2)
    control = um.control_from_halves(first, second, n_excluded=3)
    assert control.label == 'S'
    assert control.n_units == 12 and control.n_excluded == 3
    assert control.thresholds == list(um.CONTROL_THRESHOLDS)
    assert control.found[0] == 1 and control.false_match[0] == 0
    assert np.isfinite(control.self_scores).all()
    t, found, false_match, look_alike = um.control_at(control, 0.81)
    assert t == 0.8 and found == 1 and false_match == 0 and look_alike == 0

    # A duplicate of unit 0 is a look-alike: the control shows it.
    neurons.append(dict(neurons[0]))
    ids = np.arange(13)
    first = _session(neurons, ids, positions, 'S (first half)', noise=2.0, seed=1)
    second = _session(neurons, ids, positions, 'S (second half)', noise=2.0, seed=2)
    control = um.control_from_halves(first, second)
    _, found, false_match, look_alike = um.control_at(control, 0.8)
    assert look_alike == approx(2 / 13)
    assert found + false_match == approx(1)
    assert control.look_alike_scores[0] > 0.9 and control.look_alike_scores[12] > 0.9

    empty = um.control_from_halves(um._subset(first, []), um._subset(second, []))
    assert empty.n_units == 0 and empty.found[0] is None


def test_chain_matches():
    neurons = _neurons(10, seed=5)
    positions = _probe()
    # Neuron 9 is absent from the second session, neuron 0 from the third.
    s1 = _session(neurons, np.arange(10), positions, 's1', noise=2.0, seed=1)
    s2 = _session(neurons[:9], 100 + np.arange(9), positions, 's2', noise=2.0, seed=2)
    s3 = _session(neurons[1:], 201 + np.arange(9), positions, 's3', noise=2.0, seed=3)
    results = [um.match_sessions(s1, s2), um.match_sessions(s2, s3)]
    tracks = um.chain_matches([s1, s2, s3], results)
    by_first = {t['units'][0]: t for t in tracks if t['units'][0] is not None}
    for k in range(1, 9):
        assert by_first[k]['units'] == [k, 100 + k, 200 + k]
        assert by_first[k]['n_sessions'] == 3
    assert by_first[0]['units'] == [0, 100, None]
    assert by_first[9]['units'] == [9, None, None]
    # Neuron 9 is back in the third session, as a new tracked unit: tracks follow
    # consecutive sessions only.
    (again,) = [t for t in tracks if t['units'] == [None, None, 209]]
    assert again['n_sessions'] == 1
    assert sorted(t['tracked_id'] for t in tracks) == list(range(len(tracks)))


def test_tables(tempdir):
    a, b, truth = _two_sessions(n=6, only_a=1, only_b=0)
    a.path, b.path = 'a/params.py', 'b/params.py'
    a.acg[0] = np.nan
    result = um.match_sessions(a, b)
    rows = um.match_rows(result)
    assert all(set(um.MATCH_COLUMNS) <= set(row) for row in rows)
    path = um.write_matches_tsv(tempdir / 'unit_matches.tsv', [result])
    lines = path.read_text(encoding='utf8').splitlines()
    assert lines[0].split('\t') == list(um.MATCH_COLUMNS)
    assert len(lines) == 1 + len(result.matches)
    table = [dict(zip(um.MATCH_COLUMNS, line.split('\t'))) for line in lines[1:]]
    assert {int(r['unit_a']): int(r['unit_b']) for r in table} == truth
    assert {r['session_a'] for r in table} == {'A'} and {r['path_b'] for r in table} == {
        'b/params.py'
    }
    # A missing value is an empty cell, not 0.
    (no_acg,) = [r for r in table if int(r['unit_a']) == int(a.unit_ids[0])]
    assert no_acg['acg'] == ''
    assert all(r['acg'] != '' for r in table if r is not no_acg)

    tracks = um.chain_matches([a, b], [result])
    path = um.write_tracks_tsv(tempdir / 'tracked_units.tsv', [a, b], tracks)
    lines = path.read_text(encoding='utf8').splitlines()
    assert lines[0].split('\t') == ['tracked_id', 'n_sessions', 'A', 'B']
    assert len(lines) == 1 + len(tracks)


# ------------------------------------------------------------------------------
# Datasets
# ------------------------------------------------------------------------------


def _digest(dir_path):
    """Content of every file of a dataset directory."""
    return {
        str(path.relative_to(dir_path)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(dir_path).rglob('*'))
        if path.is_file()
    }


@fixture
def two_datasets(tempdir):
    """The mock dataset, every cluster good but one noise and one mua, and a second session:
    two channels fewer, the probe 20 µm further, noisier templates, other cluster ids."""
    (tempdir / 'day1').mkdir()
    params_a = _make_dataset(tempdir / 'day1', param='dense', has_spike_attributes=False)
    label_all(tempdir / 'day1', other={2: 'noise', 5: 'mua'})
    params_b, truth = make_second_session(
        tempdir / 'day1',
        tempdir / 'day2',
        seed=1,
        drop_channels=(3, 10),
        position_shift=(0.0, 20.0),
        noise=0.05,
    )
    return params_a, params_b, truth


def test_datasets(two_datasets):
    params_a, params_b, truth = two_datasets
    # The second session has no raw data file.
    assert not (params_b.parent / 'sim_binary.dat').exists()
    before = _digest(params_a.parent), _digest(params_b.parent)

    a = um.load_session(params_a)
    b = um.load_session(params_b)
    assert a.label == 'day1' and b.label == 'day2'
    assert len(a.channel_positions) == 32 and len(b.channel_positions) == 30
    # Good units only: not the noise cluster, not the mua cluster.
    assert 2 not in a.unit_ids and 5 not in a.unit_ids
    assert truth[2] not in b.unit_ids and truth[5] not in b.unit_ids
    assert set(a.groups) == {'good'}
    assert len(a) == len(b) == 60

    result = um.match_sessions(a, b)
    assert result.shift == approx([0, 20], abs=1)
    assert (result.a_to_b >= 0).sum() == 30
    found = {m['unit_a']: m['unit_b'] for m in result.matches}
    assert found == {u: truth[u] for u in a.unit_ids.tolist()}
    # The mock recording is too short for autocorrelograms: the component is missing.
    assert all(m['acg'] is None for m in result.matches)

    # Every unit not labelled noise.
    a_all = um.load_session(params_a, groups='all')
    assert 5 in a_all.unit_ids and 2 not in a_all.unit_ids
    assert len(a_all) == 61
    with raises(ValueError):
        um.load_session(params_a, groups='everything')

    # Nothing is written in either dataset.
    assert (_digest(params_a.parent), _digest(params_b.parent)) == before


def test_session_from_live_curation(two_datasets):
    """The GUI passes its live assignments and groups instead of the saved ones."""
    params_a, _, _ = two_datasets
    model = load_model(params_a)
    try:
        spike_clusters = model.spike_clusters.copy()
        spike_clusters[spike_clusters == 1] = 0
        session = um.session_from_model(
            model, spike_clusters=spike_clusters, cluster_groups={0: 'good', 3: 'good', 4: None}
        )
        assert session.unit_ids.tolist() == [0, 3]
        assert session.n_spikes[0] == np.sum(spike_clusters == 0)
        assert session.label == 'day1'
        assert session.firing_rate[0] == approx(session.n_spikes[0] / model.duration)
    finally:
        model.close()


def test_split_half_control_dataset(two_datasets):
    params_a, _, _ = two_datasets
    model = load_model(params_a)
    try:
        # No unit of the mock dataset has enough spikes by default: an empty control, which
        # says so, rather than a control on unreliable halves.
        control = um.split_half_control(model)
        assert control.n_units == 0 and control.n_excluded == 60
        assert control.found == [None] * len(um.CONTROL_THRESHOLDS)

        first, second, n_excluded = um.session_halves_from_model(model, min_spikes=6)
        assert first.unit_ids.tolist() == second.unit_ids.tolist()
        assert len(first) + n_excluded == 60
        counts = np.bincount(model.spike_clusters)
        for unit, n1, n2 in zip(first.unit_ids, first.n_spikes, second.n_spikes):
            assert n1 + n2 == counts[unit] and 0 <= n2 - n1 <= 1
        control = um.split_half_control(model, min_spikes=6)
        assert control.n_units == len(first) > 5
        for found, false_match in zip(control.found, control.false_match):
            assert 0 <= found <= 1 and 0 <= false_match <= 1 and found + false_match <= 1
    finally:
        model.close()


def test_tsv_is_not_cluster_metadata(two_datasets):
    """The match table saved in a dataset directory is not read back as cluster labels."""
    params_a, params_b, _ = two_datasets
    result = um.match_sessions(um.load_session(params_a), um.load_session(params_b))
    model = load_model(params_a)
    fields = set(model.metadata)
    model.close()
    um.write_matches_tsv(params_a.parent / 'unit_matches.tsv', [result])
    model = load_model(params_a)
    try:
        assert set(model.metadata) == fields
    finally:
        model.close()


def test_templates_stored_dense_or_sparse(tempdir):
    """A unit's waveform does not depend on how the dataset stores its templates: stored
    densely, they are read on all channels, not only on those of the peak channel's shank."""
    (tempdir / 'sparse').mkdir()
    params_sparse = _make_dataset(tempdir / 'sparse', param='dense', has_spike_attributes=False)
    label_all(tempdir / 'sparse')
    assert (tempdir / 'sparse' / 'template_ind.npy').exists()
    params_dense, truth = make_second_session(tempdir / 'sparse', tempdir / 'dense', permute=False)
    assert not (tempdir / 'dense' / 'template_ind.npy').exists()
    a, b = um.load_session(params_sparse), um.load_session(params_dense)
    assert a.unit_ids.tolist() == b.unit_ids.tolist()
    for i in range(len(a)):
        n = min(8, len(a.channels[i]), len(b.channels[i]))
        channels = a.channels[i][:n]
        np.testing.assert_allclose(
            a.dense(i, channels), b.dense(i, channels), rtol=1e-4, atol=1e-3
        )
    result = um.match_sessions(a, b)
    assert all(m['score'] > 0.99 for m in result.matches)
    assert len(result.matches) == len(a)
