# Refractory period and bimodality columns

The Template GUI adds four columns to the Cluster View (and to the Similarity and Merge views),
from two tests of each cluster's own spikes:

| Column | Shows | Empty when |
|---|---|---|
| `rp` | `pass`, `fail` or `few spikes`: the sliding refractory period metric | not computed yet |
| `rp_cont` | contamination bound of that metric, in percent | it cannot be told (see below) |
| `dip_p` | smallest p-value of the dip tests of unimodality | no test could be done |
| `split` | `split?` when `dip_p` is below alpha (0.01), `no` otherwise | no test could be done |

They are sortable like any column (click the header), and the filter box takes
`rp == 'fail'` or `split == 'split?'`. They are a help to decide where to look: nothing here
changes a cluster or a label.

## Where to find them

The **Quality** menu has:

| Action | Snippet | What it does |
|---|---|---|
| **Show refractory and bimodality columns** | `:qcols` | Shows or hides the four columns. Shown by default; the choice is remembered. Hidden columns are not computed. |
| **Explain quality metrics for selected cluster** | `:explain` | Opens a window with the numbers behind the columns of the selected cluster, in words. It stays open and follows the selection. |
| **Set bimodality alpha** | `:dipalpha 0.01` | Sets the p-value below which `split` flags a cluster (between 0 and 1). Remembered. |

The columns are shown by default because they cost nothing at startup: the values are computed
after the window opens, a few clusters at a time between your actions, and the cells fill in as
they arrive. The values are cached in `<dataset>/.phy/quality_metrics/metrics.json`, so the next
session shows them at once. After a merge or a split, only the new clusters are computed; undoing
brings back the values of the clusters that come back.

`cluster_info.tsv`, written when you save, contains these columns with the values computed at
that time; cells that were not computed yet, or hidden, are empty.

## Sliding refractory period (`rp`, `rp_cont`)

This is the metric of the Steinmetz lab's
[slidingRefractory](https://github.com/SteinmetzLab/slidingRefractory), also used by the
International Brain Laboratory. Unlike a fixed-window count of refractory period violations, it
does not assume how long the refractory period of the neuron is.

For each candidate refractory period from 0.5 to 10 ms (in steps of one sample) and each
contamination level from 0.5 to 35 % (in steps of 0.5 %), a cluster of `n` spikes firing at `r`
spikes/s with a fraction `c` of spikes from other neurons is expected to have `2 c r t n` pairs of
spikes closer than the period `t`. The confidence that the cluster is *less* contaminated than `c`
is the probability that a Poisson count with this mean exceeds the number of pairs observed.

- `rp` is `pass` when, for at least one refractory period, the confidence that the contamination
  is below 10 % is above 90 %; `fail` otherwise.
- `rp` is `few spikes` when the cluster does not pass for lack of spikes and not because of close
  pairs: either no pair of spikes is closer than its most favorable refractory period, or fewer
  than 2.3 pairs are expected within 10 ms at 10 % contamination, so that not even a cluster
  without any close pair would pass. This is not a failure of the cluster; the reference
  implementation, which has no such state, does not pass it. `rp_cont` still gives the bound that
  the spikes allow.
- `rp_cont` is the smallest contamination level below which the cluster is with 90 % confidence.
  It is empty when no level up to 35 % reaches that confidence, which happens for multi-unit
  activity.

The firing rate is estimated from the pairs of spikes 1 to 2 s apart, as the reference Python
package does from the autocorrelogram. For a steady neuron it is the number of spikes divided by the
time. For a neuron that is silent, or fires less, during a part of the recording, it is the rate at
which the neuron fires around its spikes, so the silent time does not change the verdict. A cluster
whose spikes are all within a second has no such pair and is `few spikes`. phy does not apply the
package's exception that passes a cluster firing above 0.5 spikes/s without any pair closer than
2 ms.

Limits:

- `rp_cont` is the published metric, not an unbiased estimate. It uses the most favorable
  refractory period among those tested, and the expected count above is slightly high for large
  contaminations, so it tends to be a little low: in simulations of a neuron with 30 % of
  contaminating spikes, it was between about 20 and 28 %.
- It assumes that contaminating spikes are independent of the neuron's. Bursts of a neighbor, or
  a sorter that removes spikes closer than a fraction of a millisecond (Kilosort 4 removes
  duplicates within 0.25 ms), change the counts. Periods below 0.5 ms are not tested.
- A cluster of more than 500,000 spikes is tested on a random subset of 500,000 of them, always
  the same one for the same cluster. Thinning at random keeps the refractory period and the
  fraction of contaminating spikes, so the verdict stays valid, with a little less power. The
  explanation window says when this happened.
- Spikes missed by the sorter do not show: a cluster can pass and still be incomplete.

## Bimodality (`dip_p`, `split`)

[Hartigan's dip test](https://doi.org/10.1214/aos/1176346577) measures how far the distribution of
a sample is from the closest distribution with a single mode. phy applies it to two values of the
spikes of a cluster:

1. their **amplitude**, in the unit of the `amp` column, so that spikes of different templates in a
   merged cluster compare: the amplitude of the spike's template, scaled by the spike's value in
   `amplitudes.npy` relative to the mean of the template's spikes (or by the value itself when the
   templates are normalized, as in Kilosort 1 to 3);
2. their **first principal component on the cluster's best channel** (`pc_features.npy`), for the
   spikes that have features on that channel.

`dip_p` is the smaller of the two p-values, and `split` shows `split?` when it is below alpha
(0.01 by default). A test is done on at most 2,000 spikes, regularly spaced over the cluster's
spikes in time, and needs at least 50; with fewer, or without `amplitudes.npy` or features, that
test is left out, and both cells are empty when neither could be done.

`split?` means **look**, not **split**. Two modes can be two neurons, but electrode drift also
makes the amplitudes of a single neuron bimodal, as does a neuron whose bursts have smaller
spikes. Open the Amplitude View and the Feature View: two neurons usually stay apart over the
whole recording, while drift shows as amplitudes that move with time.

Limits:

- The p-value is read from a table simulated once with a fixed seed (200,000 samples of a uniform
  distribution for each of the sizes 50, 100, 200, 500, 1,000 and 2,000, interpolated between
  sizes), so it is the same every time. It is not smaller than 0.0001: a `dip_p` of `0.0001` means
  "0.0001 or less". An alpha at or below 0.0001 therefore flags nothing.
- With two tests per cluster and alpha at 0.01, up to about 2 % of clusters with a single mode are
  flagged by chance.
- The test only sees one dimension at a time. Two neurons that differ on another channel or
  component, or whose amplitudes overlap, are not flagged.
- Amplitudes and features are those of the sorter; they are not recomputed from the raw data.
