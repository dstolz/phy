"""Two per-cluster quality metrics computed from a cluster's own spikes.

* `sliding_refractory()`: the sliding refractory period metric of the Steinmetz lab and the
  International Brain Laboratory, which does not assume a refractory period.
* `dip_statistic()` and `dip_test()`: Hartigan's dip test of unimodality, which
  `bimodality_test()` applies to a bounded sample of spike amplitudes or features.

Pure NumPy and SciPy: no Qt, no model. `phy.apps._quality` computes these for the clusters of a
dataset and shows them in the Cluster View.

"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import math

import numpy as np
from phylib.utils import Bunch

from ._dip_table import DIP_NULL_PROBABILITIES, DIP_NULL_QUANTILES, DIP_NULL_SIZES
from ._metrics import _count_pair_bins, _sorted_spike_times

# ------------------------------------------------------------------------------
# Sliding refractory period
# ------------------------------------------------------------------------------

# Defaults of the reference implementation.
RP_MIN = 0.0005  # shortest refractory period tested, in seconds
RP_MAX = 0.010  # longest refractory period tested, in seconds
CONTAMINATION_LEVELS = np.arange(0.5, 35.01, 0.5)  # percent
CONTAMINATION_THRESHOLD = 10.0  # percent
CONFIDENCE_THRESHOLD = 90.0  # percent
# Delays between which pairs of spikes are counted to estimate the firing rate, in seconds.
RATE_LAG_MIN = 1.0
RATE_LAG_MAX = 2.0
# Spikes used at most. A longer train is thinned at random, see `sliding_refractory()`.
RP_MAX_SPIKES = 500_000

RP_PASS = 'pass'
RP_FAIL = 'fail'
RP_TOO_FEW = 'few spikes'


def _poisson_sf(k, mu):
    """Return `P(X > k)` for `X ~ Poisson(mu)`, elementwise."""
    from scipy.special import gammainc

    k = np.asarray(k, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    # P(X <= k) is the regularized upper incomplete gamma function Q(k + 1, mu), so
    # P(X > k) is the lower one, which is accurate where it is small.
    return gammainc(k + 1, mu)


def _poisson_cdf(k, mu):
    """Return `P(X <= k)` for `X ~ Poisson(mu)`, elementwise. Unlike `1 - _poisson_sf()`, it
    tells apart the cases where `P(X > k)` rounds to 1."""
    from scipy.special import gammaincc

    return gammaincc(np.asarray(k, dtype=np.float64) + 1, np.asarray(mu, dtype=np.float64))


def refractory_violations(spike_times, sample_rate, rp_max=RP_MAX):
    """Count the pairs of spikes of a train that are at most some delay apart.

    Parameters
    ----------
    spike_times : array-like
        Spike times in seconds.
    sample_rate : float
        Sampling rate in Hz. Delays are counted in samples.
    rp_max : float
        Longest delay, in seconds.

    Returns
    -------
    durations : ndarray
        Delays in seconds: 1, 2, ... samples, up to `rp_max`.
    violations : ndarray
        `violations[k]` is the number of pairs of spikes, each pair counted once, whose times
        differ by less than `durations[k]`, that is by `k` samples at most.

    """
    st = _sorted_spike_times(spike_times)
    n_lags = int(round(rp_max * sample_rate))
    durations = np.arange(1, n_lags + 1) / sample_rate
    counts = np.zeros(n_lags, dtype=np.int64)
    if len(st) > 1:
        after = np.arange(1, len(st) + 1)
        # Half a sample of margin: times are multiples of the sampling period.
        window = (n_lags - 0.5) / sample_rate
        end = np.maximum(np.searchsorted(st, st + window, side='right'), after)
        binned = _count_pair_bins(st, after, end - after, 1.0 / sample_rate)[:n_lags]
        counts[: len(binned)] = binned
    return durations, np.cumsum(counts)


def _local_firing_rate(st):
    """Return the mean firing rate around the spikes of a sorted train, in spikes per second:
    the rate of the spikes that come `RATE_LAG_MIN` to `RATE_LAG_MAX` after a spike.

    The rate of a steady train is its number of spikes over its duration. For a train whose
    rate changes, this is the rate at which its spikes meet others, which sets how many close
    pairs contamination makes; the silent periods do not count.

    """
    start = np.searchsorted(st, st + RATE_LAG_MIN, side='left')
    end = np.searchsorted(st, st + RATE_LAG_MAX, side='left')
    # The time between these delays that is before the last spike. At least half of it is
    # counted on average, so that a train of a few seconds does not get a huge rate.
    lag = RATE_LAG_MAX - RATE_LAG_MIN
    observed = np.clip(st[-1] - st - RATE_LAG_MIN, 0, lag).sum()
    return float((end - start).sum() / max(observed, 0.5 * lag * len(st)))


def sliding_refractory(
    spike_times,
    sample_rate,
    duration=None,
    rp_min=RP_MIN,
    rp_max=RP_MAX,
    contamination_levels=CONTAMINATION_LEVELS,
    contamination_threshold=CONTAMINATION_THRESHOLD,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    max_spikes=RP_MAX_SPIKES,
    seed=0,
):
    """Return the sliding refractory period metric of a spike train.

    The metric does not assume a refractory period. For every candidate refractory period
    `rp` between `rp_min` and `rp_max`, and every contamination level `c`, a train of `n`
    spikes with rate `r` and a fraction `c` of spikes from other neurons is expected to
    have `2 c r rp n` pairs of spikes closer than `rp`. The confidence that the train is
    less contaminated than `c` is the probability that a Poisson count with this mean is
    larger than the number of pairs observed. The train passes when, for some refractory
    period, the confidence that its contamination is below `contamination_threshold` exceeds
    `confidence_threshold`.

    The rate is the mean rate around the spikes, estimated from the pairs of spikes 1 to 2
    seconds apart, so that a train which is silent, or fires less, during a part of the
    recording is tested at the rate at which it fires. Spikes that are all within a second have
    no such pair: nothing can be told from them.

    This follows the method of the `slidingRefractory` package of the Steinmetz lab
    (https://github.com/SteinmetzLab/slidingRefractory, `slidingRP/metrics.py`), also used by
    the International Brain Laboratory (`brainbox.metrics.single_units`, and "Reproducibility
    of in vivo electrophysiological measurements in mice", IBL et al.), with its expected
    count and its grid of contamination levels. It is written independently from the
    description of the method.

    A train of more than `max_spikes` spikes is thinned: a random subset of `max_spikes`
    spikes, which depends only on the number of spikes and on `seed`, is tested as a train
    of its own. Removing spikes at random keeps both the refractory period and the fraction
    of contaminating spikes, so the test stays valid, with less power.

    Parameters
    ----------
    spike_times : array-like
        Spike times in seconds.
    sample_rate : float
        Sampling rate in Hz.
    duration : float
        Time over which the train was recorded, in seconds, to use the number of spikes
        divided by this time as the rate. By default, the rate is estimated from the pairs of
        spikes 1 to 2 seconds apart, like in the reference package.
    rp_min, rp_max : float
        Range of the refractory periods tested, in seconds.
    contamination_levels : array-like
        Contamination levels tested, in percent, increasing.
    contamination_threshold : float
        Contamination, in percent, below which a train passes.
    confidence_threshold : float
        Confidence, in percent, required to pass.
    max_spikes : int
        Largest number of spikes used, or None to use all.
    seed : int
        Seed of the random subset that `max_spikes` may require.

    Returns
    -------
    result : Bunch
        * `status`: `'pass'`, `'fail'` or `'few spikes'`. The last one means that the train
          does not pass for lack of spikes and not because of close pairs: there is no pair of
          spikes closer than the most favorable refractory period, or not even a train
          without any close pair would pass.
        * `min_contamination`: the smallest contamination level, in percent, below which the
          train is with `confidence_threshold` confidence, or None if there is none among
          `contamination_levels`.
        * `confidence`: the largest confidence, in percent, over the refractory periods, that
          the contamination is below `contamination_threshold`.
        * `rp`: the refractory period, in seconds, that gives `confidence`.
        * `violations`: the number of pairs of spikes closer than `rp`.
        * `max_violations`: the largest number of such pairs with which the train would
          still pass at this `rp` (-1 if no number would).
        * `expected_violations`: the number of such pairs expected at `rp` with
          `contamination_threshold` contamination.
        * `rp_min_contamination`: the refractory period, in seconds, that gives
          `min_contamination`, or None.
        * `n_spikes`: the number of spikes of the train.
        * `n_spikes_used`: the number of spikes used, smaller when the train was thinned.
        * `duration`: the given duration, or the time between the first and last spikes, in
          seconds.
        * `firing_rate`: the rate of the spikes used, in spikes per second.
        * `confidence_matrix`: the confidence in percent, shape
          `(len(contamination_levels), len(durations))`.
        * `durations`: the refractory periods tested, in seconds.
        * `contamination_levels`: in percent.

    """
    st = _sorted_spike_times(spike_times)
    n_total = len(st)
    if max_spikes is not None and n_total > max_spikes:
        rng = np.random.default_rng(seed)
        st = st[np.sort(rng.choice(n_total, max_spikes, replace=False, shuffle=False))]
    n = len(st)
    levels = np.asarray(contamination_levels, dtype=np.float64)
    all_durations, all_violations = refractory_violations(st, sample_rate, rp_max=rp_max)
    tested = all_durations >= rp_min - 0.5 / sample_rate
    durations, violations = all_durations[tested], all_violations[tested]

    steady = duration is not None
    if not steady:
        duration = float(st[-1] - st[0]) if n > 1 else 0.0
    out = Bunch(
        status=RP_TOO_FEW,
        min_contamination=None,
        confidence=None,
        rp=None,
        violations=None,
        max_violations=None,
        expected_violations=None,
        rp_min_contamination=None,
        n_spikes=n_total,
        n_spikes_used=n,
        duration=float(duration),
        firing_rate=None,
        confidence_matrix=None,
        durations=durations,
        contamination_levels=levels,
    )
    if n < 2 or duration <= 0 or not len(durations):
        return out
    rate = n / duration if steady else _local_firing_rate(st)
    out.firing_rate = rate

    def expected(level):
        return 2 * (np.asarray(level) / 100.0) * rate * durations * n

    confidence = 100.0 * _poisson_sf(violations[None, :], expected(levels[:, None]))
    out.confidence_matrix = confidence

    # Confidence that the contamination is below the threshold.
    mu = expected(contamination_threshold)
    at_threshold = 100.0 * _poisson_sf(violations, mu)
    # The most confident period, also among those whose confidence rounds to 100 %.
    best = int(np.argmin(_poisson_cdf(violations, mu)))
    out.confidence = float(at_threshold[best])
    out.rp = float(durations[best])
    out.violations = int(violations[best])
    out.expected_violations = float(mu[best])
    # Largest count that still passes at this refractory period.
    allowed = np.arange(int(math.ceil(mu[best])) + 1)
    passing = 100.0 * _poisson_sf(allowed, mu[best]) > confidence_threshold
    out.max_violations = int(allowed[passing][-1]) if passing.any() else -1

    if out.confidence > confidence_threshold:
        out.status = RP_PASS
    # Without any close pair, the confidence is the largest at the longest period: a train that
    # would not pass even then has too few spikes, and so has one without a single pair closer
    # than its most favorable period, as nothing speaks against it.
    elif out.violations > 0 and 100.0 * _poisson_sf(0, mu[-1]) > confidence_threshold:
        out.status = RP_FAIL

    reached = np.flatnonzero((confidence > confidence_threshold).any(axis=1))
    if len(reached):
        row = int(reached[0])
        out.min_contamination = float(levels[row])
        most_confident = np.argmin(_poisson_cdf(violations, expected(levels[row])))
        out.rp_min_contamination = float(durations[int(most_confident)])
    return out


# ------------------------------------------------------------------------------
# Hartigan's dip test
# ------------------------------------------------------------------------------

# Values used at most by `bimodality_test()`.
DIP_MAX_SAMPLES = 2000
# Fewer values than this are not tested.
DIP_MIN_SAMPLES = 50
DIP_ALPHA = 0.01


def dip_statistic(x):
    """Return Hartigan's dip statistic of a sample.

    The dip is the largest distance between the empirical distribution function of the
    sample and the closest unimodal distribution function. It is `1 / (2 n)` at least, and
    0.25 at most.

    This is the algorithm of Hartigan & Hartigan, "The dip test of unimodality", Annals of
    Statistics 13 (1985), and Hartigan, "Algorithm AS 217", Applied Statistics 34 (1985),
    with the corrections of Maechler's R package `diptest`.

    Parameters
    ----------
    x : array-like
        Sample, in any order. Must not contain NaN.

    Returns
    -------
    dip : float
        Dip statistic, or NaN for an empty sample.

    """
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    n = len(x)
    if n == 0:
        return float('nan')
    if n < 2 or x[0] == x[-1]:
        return 0.5 / n if n < 2 else 0.0

    # Greatest convex minorant: `mn[j]` is the knot before `j`.
    xl = x.tolist()
    mn = [0] * n
    for j in range(1, n):
        mnj = j - 1
        while mnj:
            mnmnj = mn[mnj]
            if (xl[j] - xl[mnj]) * (mnj - mnmnj) < (xl[mnj] - xl[mnmnj]) * (j - mnj):
                break
            mnj = mnmnj
        mn[j] = mnj
    # Least concave majorant: `mj[k]` is the knot after `k`.
    mj = [n - 1] * n
    for k in range(n - 2, -1, -1):
        mjk = k + 1
        while mjk != n - 1:
            mjmjk = mj[mjk]
            if (xl[k] - xl[mjk]) * (mjk - mjmjk) < (xl[mjk] - xl[mjmjk]) * (k - mjk):
                break
            mjk = mjmjk
        mj[k] = mjk

    low, high = 0, n - 1
    dip = 1.0
    while True:
        # Knots of the minorant from `high` down to `low`, and of the majorant from `low`
        # up to `high`.
        gcm = [high]
        while gcm[-1] > low:
            gcm.append(mn[gcm[-1]])
        lcm = [low]
        while lcm[-1] < high:
            lcm.append(mj[lcm[-1]])
        l_gcm, l_lcm = len(gcm) - 1, len(lcm) - 1
        ig, ih = l_gcm, l_lcm
        ix, iv = l_gcm - 1, 1

        # Largest distance between the minorant and the majorant.
        d = 0.0
        if l_gcm != 1 or l_lcm != 1:
            while True:
                gcmix, lcmiv = gcm[ix], lcm[iv]
                if gcmix > lcmiv:
                    gcmi1 = gcm[ix + 1]
                    dx = (lcmiv - gcmi1 + 1) - (xl[lcmiv] - xl[gcmi1]) * (gcmix - gcmi1) / (
                        xl[gcmix] - xl[gcmi1]
                    )
                    iv += 1
                    if dx >= d:
                        d, ig, ih = dx, ix + 1, iv - 1
                else:
                    lcmiv1 = lcm[iv - 1]
                    dx = (xl[gcmix] - xl[lcmiv1]) * (lcmiv - lcmiv1) / (xl[lcmiv] - xl[lcmiv1]) - (
                        gcmix - lcmiv1 - 1
                    )
                    ix -= 1
                    if dx >= d:
                        d, ig, ih = dx, ix + 1, iv
                ix = max(ix, 0)
                iv = min(iv, l_lcm)
                if gcm[ix] == lcm[iv]:
                    break
        if d < dip:
            break

        # Dip of the sample within the modal interval, on both curves.
        dip_l = 0.0
        for j in range(ig, l_gcm):
            jb, je = gcm[j + 1], gcm[j]
            t_max = 1.0
            if je - jb > 1 and xl[je] != xl[jb]:
                c = (je - jb) / (xl[je] - xl[jb])
                t = np.arange(1, je - jb + 2) - (x[jb : je + 1] - xl[jb]) * c
                t_max = max(t_max, float(t.max()))
            dip_l = max(dip_l, t_max)
        dip_u = 0.0
        for j in range(ih, l_lcm):
            jb, je = lcm[j], lcm[j + 1]
            t_max = 1.0
            if je - jb > 1 and xl[je] != xl[jb]:
                c = (je - jb) / (xl[je] - xl[jb])
                t = (x[jb : je + 1] - xl[jb]) * c - np.arange(-1, je - jb)
                t_max = max(t_max, float(t.max()))
            dip_u = max(dip_u, t_max)
        dip = max(dip, dip_l, dip_u)

        if low == gcm[ig] and high == lcm[ih]:
            break
        low, high = gcm[ig], lcm[ih]
    return dip / (2.0 * n)


def simulate_dip_null(n, n_simulations, seed=0):
    """Return the sorted dip statistics of `n_simulations` samples of `n` uniform values.

    The uniform distribution is the unimodal distribution with the largest dips, hence the
    null distribution of the test. `phy/cluster/_dip_table.py` holds quantiles of such
    simulations.

    """
    rng = np.random.default_rng([seed, n])
    return np.sort([dip_statistic(rng.random(n)) for _ in range(n_simulations)])


def dip_pvalue(dip, n):
    """Return the probability that a sample of `n` values of a uniform distribution has a dip
    of `dip` at least.

    The probability is interpolated in a table of Monte-Carlo quantiles of `sqrt(n) * dip`
    (`phy/cluster/_dip_table.py`: sample sizes from 50 to 2000, and a fixed seed, so that it
    is deterministic), linearly in `log(n)` and in the logarithm of the probability. It is
    not smaller than the smallest probability of the table, `dip_pvalue_floor()`, nor larger
    than the largest, and `n` is clipped to the sizes of the table.

    """
    if n < 1 or not np.isfinite(dip):
        return float('nan')
    sizes = np.asarray(DIP_NULL_SIZES, dtype=np.float64)
    probabilities = np.asarray(DIP_NULL_PROBABILITIES, dtype=np.float64)
    table = np.asarray(DIP_NULL_QUANTILES, dtype=np.float64)
    log_n = np.clip(math.log(n), math.log(sizes[0]), math.log(sizes[-1]))
    # Quantiles for this sample size; the probabilities decrease as the quantiles increase.
    quantiles = np.array([np.interp(log_n, np.log(sizes), column) for column in table.T])
    value = math.sqrt(n) * dip
    if value >= quantiles[-1]:
        return float(probabilities[-1])
    if value <= quantiles[0]:
        return float(probabilities[0])
    return float(np.exp(np.interp(value, quantiles, np.log(probabilities))))


def dip_pvalue_floor():
    """Return the smallest probability that `dip_pvalue()` returns."""
    return float(min(DIP_NULL_PROBABILITIES))


def dip_test(x):
    """Return `(dip, p_value)` of Hartigan's dip test of unimodality, see `dip_statistic()`
    and `dip_pvalue()`."""
    x = np.asarray(x, dtype=np.float64).ravel()
    dip = dip_statistic(x)
    return dip, dip_pvalue(dip, len(x))


def regular_subset(n, max_size):
    """Return the indices of `max_size` items at most among `n`, regularly spaced from the
    first to the last, increasing."""
    if n <= max_size:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, max_size)).astype(np.int64))


def bimodality_test(values, max_samples=DIP_MAX_SAMPLES, min_samples=DIP_MIN_SAMPLES):
    """Apply the dip test to a bounded sample of the values of the spikes of a cluster.

    At most `max_samples` values are used, regularly spaced among those given, so that spikes
    given in time order are sampled over the whole recording. Values that are not finite are
    left out.

    Parameters
    ----------
    values : array-like
        One value per spike, such as its amplitude, or None.
    max_samples : int
        Largest number of values tested.
    min_samples : int
        Smallest number of finite values that is tested.

    Returns
    -------
    result : Bunch
        * `dip`: the dip statistic, or None if the test was not done.
        * `p`: its p-value, or None. A small value means that the values are unlikely to
          come from a unimodal distribution.
        * `p_is_floor`: whether the p-value is the smallest that the table can give, in
          which case the real one is this or smaller.
        * `n`: the number of values tested.
        * `reason`: why the test was not done, or None.

    """
    out = Bunch(dip=None, p=None, p_is_floor=False, n=0, reason=None)
    if values is None:
        out.reason = 'not available'
        return out
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[regular_subset(len(values), max_samples)]
    values = values[np.isfinite(values)]
    out.n = len(values)
    if out.n < min_samples:
        out.reason = f'fewer than {min_samples} values'
        return out
    if values.min() == values.max():
        out.reason = 'all values are equal'
        return out
    dip, p = dip_test(values)
    out.dip, out.p = float(dip), float(p)
    out.p_is_floor = p <= dip_pvalue_floor()
    return out
