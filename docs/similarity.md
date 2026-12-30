# Cluster similarity

The Similarity View ranks clusters that may be useful to compare with the
cluster selected in the Cluster View. It is a navigation aid: a high score is
not, by itself, evidence that two clusters should be merged. Always inspect the
waveforms, correlograms, amplitudes, firing stability, and refractory-period
violations before merging.

## Choosing the similarity

**Select > Similarity metric** lists the available similarities. Choosing one
re-ranks the Similarity View for the current selection, clears the Similarity
View selection, and is remembered across sessions. The Template GUI offers
**Primary channel** (the default), **Merge evidence**, **Peak channel**, **d'**,
and **Template**; plugins can add more. A similarity can add columns to the
Similarity View, after `similarity`: merge evidence and d′ do.

## Primary channel similarity (Template GUI default)

The primary channel similarity compares the mean waveforms of two clusters on the
channels where they are largest.

phy estimates a cluster's mean waveform from its templates, without reading raw
data. Each template is weighted by the number of the cluster's spikes it
contributed. It is also scaled by the mean amplitude of those spikes from
`amplitudes.npy`, relative to all of the template's spikes. When every template
has the same norm, as in Kilosort 1–3, the absolute spike amplitude is used
instead, because the template then carries no size. The estimate therefore
follows merges and splits: two halves of a cluster split by amplitude have the
same shape but different sizes.

A cluster's **primary channel** is the channel where this waveform has the
largest peak-to-peak amplitude. The candidates for the reference cluster are
the clusters whose best channels include its primary channel, or whose own
primary channel is among its channels. Distant clusters are not listed.

For a candidate, the score compares the two waveforms \(a\) and \(b\) on both
primary channels (one channel if they share it):

```text
similarity = 2 <a, b> / (|a|² + |b|²)
```

The score is maximized over time shifts of up to 0.2 ms
(`controller.similarity_max_lag_ms`). It is 1 for identical waveforms. It falls
with differences in shape, in the ratio between the two primary channels, and in
size: a waveform twice as large as the other scores at most 0.8. Opposite
polarities score below 0. The list is sorted by decreasing score and holds at
most 100 clusters.

The score has no merge threshold. Clusters that drift or burst change size, and
different neurons near one channel can look alike there. Check the correlograms,
amplitudes, and other channels before merging.

## Merge evidence

Merge evidence ranks the same candidates as the primary channel similarity by
the shape of their mean waveforms on all their channels, whatever their size. It
then checks the spike trains of the best candidates: two clusters that are parts
of one neuron never fire within a few milliseconds of each other, while two
different neurons do. It adds four columns after `similarity` in the Similarity
View:

| Column | Meaning |
| --- | --- |
| `similarity` | The ranking score: `shape`, halved when the spike trains show that the two clusters are different neurons. |
| `shape` | How alike the two waveforms are in shape, from −1 to 1. 1 is the same shape, even if one waveform is larger; 0 is unrelated; below 0, opposite polarities. |
| `size` | Size of the candidate's waveform relative to the selected cluster's: 0.62 is 62%. |
| `ccg` | The rate of pairs of spikes, one from each cluster, within a few milliseconds of each other, in percent of their rate 10 to 500 ms apart. Near 0 for two parts of one neuron, near 100 for unrelated neurons. |
| `merged_contam` | The `ContamPct` that Kilosort would give the two clusters merged: their refractory period violations, in percent. |

The waveforms are estimated from the templates, as for the primary channel
similarity. `shape` is their cosine similarity on the channels of either
cluster, maximized over time shifts of up to 0.2 ms
(`controller.similarity_max_lag_ms`), and rounded to 3 decimals like `size`.
`ccg` and `merged_contam` follow Kilosort 4's definitions, rounded to 1 decimal
like `ContamPct`. `ccg` is the ratio of the pair's cross-correlogram that
Kilosort's merge test uses.

The cross-correlogram gives a verdict. The two clusters are the same neuron when
`ccg` is below Kilosort's `ccg_threshold` (25%) and so few close pairs are
unlikely by chance. They are different neurons when `ccg` is above the
threshold by more than chance explains. Otherwise there are too few spikes to
tell. Only "different" changes the ranking: it halves a positive `shape`, so
that the candidate ranks below candidates of less similar shape without that
verdict. A negative `shape` is left as it is, since it already ranks last. A
candidate is never promoted. The ranking uses `ccg` rather than
`merged_contam`: merging a small unrelated unit into a large one hardly raises
the merged contamination, while `ccg` is near 100 for unrelated units whatever
their sizes.

Comparing spike trains costs more than comparing waveforms, so only the 10
candidates with the most similar shape get `ccg` and `merged_contam`. The other
rows have empty cells there, and their `similarity` is their `shape`. A
cross-correlogram or an autocorrelogram counts at most 100,000 pairs of spikes:
larger clusters are compared on random subsets of their spikes, always the same
ones for the same clusters. The results are kept during the session. On a
two-hour recording, a cluster whose candidates have 100,000 spikes each takes
about 0.1 s to rank the first time (about 0.2 s with a million spikes each),
and about 10 ms when it is selected again.

The settings are controller attributes:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `merge_evidence_n_candidates` | `10` | Number of candidates, the most similar in shape, whose spike trains are compared. |
| `merge_evidence_max_pairs` | `100000` | Largest number of pairs of spikes that one correlogram counts. |
| `merge_evidence_demotion` | `0.5` | Factor of a positive `shape` when the clusters are different neurons. |
| `kilosort_ccg_threshold` | `0.25` | Kilosort's `ccg_threshold`. |
| `similarity_max_lag_ms` | `0.2` | Largest time shift between two waveforms, shared with the primary channel similarity. |

A plugin can change them:

```python
from phy import IPlugin


class MergeEvidenceSettings(IPlugin):
    def attach_to_controller(self, controller):
        controller.merge_evidence_n_candidates = 20
        controller.merge_evidence_demotion = 0
```

More candidates and more pairs make the ranking slower when a cluster is
selected the first time.

What merge evidence cannot do:

- A unit that drifted across channels during the recording has different mean
  waveforms in its two parts, so they lose shape similarity, and may not be among
  the candidates whose spike trains are compared.
- Sparse units give no verdict. A clear verdict needs about 10 to 20 pairs of
  spikes per millisecond of the cross-correlogram, which is about
  `n1 × n2 × 1 ms / duration`: two clusters of 5,000 spikes over an hour have 7.
  With fewer spikes, `ccg` is uncertain and usually gives no verdict, and
  clusters of 10 spikes or fewer have no `ccg`.
- For large clusters, `ccg` and `merged_contam` are estimated from subsets of
  the spikes and vary by a few percent. Because `ccg` is a minimum over several
  windows, it also reads lower from a subset: unrelated large units often show
  about 90 rather than 100.
- The verdict judges the refractory period only. Two clusters made of the same
  spikes detected twice, or two halves of a contaminated cluster, can show as
  different neurons; two units that never fire close together can show as the
  same. Check the waveforms, amplitudes, and correlograms before merging.

## d′ similarity

d′ tells how far apart two clusters are in the space of the principal
components that the sorter saved for every spike (`pc_features.npy`), in
standard deviations. The spikes of the two clusters are projected on the axis
that separates them best, their Fisher linear discriminant, and d′ is the
distance between the two means divided by the root mean square of the two
standard deviations. It is measured on spikes that were not used to find the
axis. It is the same measure as in the
[Separability View](visualization.md#separability-view), which also shows the
two distributions.

A small d′ means that the two clusters are hard to tell apart, so the ranking
puts the smallest d′ first:

| Column | Meaning |
| --- | --- |
| `similarity` | The overlap of two Gaussian distributions that far apart, `2 Φ(−d′/2)`: 1 for a d′ of 0, 0.62 for 1, 0.32 for 2, 0.05 for 4. |
| `d_prime` | d′, rounded to 2 decimals. |

The [similarity matrix](visualization.md#similarity-matrix-view) writes d′ in
its cells, and colors them by `similarity`.

The candidates are the clusters whose best channels include the best channel of
the selected cluster, or whose own best channel is among its best channels. Two
clusters are compared on at most 4 channels where at least half of the sampled
spikes of both have features, taking the best channels of the two clusters in
turn. d′ is therefore the same whichever cluster comes first. A candidate that
shares no such channel with the selected cluster, or with fewer than 10 spikes
with features on them, is not listed.

The numbers come from a sample of 1,000 spikes of each cluster, evenly spaced
and always the same, and are kept during the session. The settings are
controller attributes:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `d_prime_n_spikes` | `1000` | Number of spikes sampled in each cluster. |
| `d_prime_n_channels` | `4` | Largest number of channels on which two clusters are compared. |

What to keep in mind:

- d′ is relative: it depends on the sorter's features and on the channels. Use it
  to compare pairs of clusters within one recording, not against a fixed
  threshold.
- A low d′ is not enough to merge: two neurons can have the same features. Check
  the correlograms.
- Two parts of one neuron that drifted, or that a sorter split by amplitude, can
  have a high d′.
- The Separability View gives the same d′ for the same pair, unless you change its
  numbers of spikes and channels: it has its own settings.

This similarity needs the features that the sorter saved; it is not offered
without them.

## Template similarity

The sorter normally writes an `n_templates × n_templates` matrix to
`similar_templates.npy`; larger values mean that the sorter considered two
templates more similar. The numerical scale and the way the matrix was computed
depend on the sorter, so phy does not define a universal score threshold for a
merge.

For a cluster containing one original template, phy reads the corresponding
row of this matrix. Manual merges and splits may make a cluster contain spikes
from several original templates. In that case, the score between clusters \(A\)
and \(B\) is:

```text
max(similar_templates[i, j] for i in templates(A) for j in templates(B))
```

In other words, one strongly matching pair of constituent templates determines
the cluster-to-cluster score. The template membership is computed from the live
spike clustering, so it follows merges and splits made during the current
session.

Template similarity ranks every cluster, sorted by decreasing score, and returns
at most 100 clusters. Two halves of a split cluster contain the same templates,
so they have the same template similarity to every other cluster. Sorting and
filtering in the Similarity View can further change which rows are visible.

If `similar_templates.npy` is absent, phylib supplies an all-zero matrix. The
template similarity can still be chosen, but the tied zero scores provide no
meaningful ranking.

## Peak channel similarity

Peak channel similarity returns every cluster whose best-channel set includes
the reference cluster's peak channel, with a score of `1.0`. It is the default
of controllers without templates.

## Adding a metric

A plugin can add a function to `controller.similarity_functions`. The function
takes one cluster ID and returns `(cluster_id, score)` pairs in decreasing score
order. The new similarity appears in **Select > Similarity metric**. To make it
the default, also set `controller.similarity` to its name when the plugin is
attached. A choice saved from the menu in an earlier session takes precedence.
`controller.set_similarity(name)` switches the similarity from code.

The function can also show values in columns of their own, after `similarity`.
It then returns `(cluster_id, score, values)` triples, where `values` is a
dictionary `{column_name: value}`, and the plugin names the columns in
`controller.similarity_columns`:

```python
controller.similarity_functions['mean_waveform'] = mean_waveform_similarity
controller.similarity_columns['mean_waveform'] = ('distance',)
# mean_waveform_similarity(cluster_id) returns [(other_id, score, {'distance': d}), ...]
```

A candidate without a value shows an empty cell. A column whose name the
Similarity View already uses, such as a cluster metric or label, is not shown.

See [Writing a custom cluster similarity metric](plugins.md#writing-a-custom-cluster-similarity-metrics)
for a complete mean-waveform example. Keep custom metric code in a plugin
rather than editing phy: it remains separate from the curation workflow and is
easier to reuse across datasets.

When designing a metric:

- define whether larger values always mean “more similar”;
- document its scale and whether a threshold has a scientific meaning;
- use the live clustering if the result should follow manual merges and splits;
- return a bounded candidate list if computing or displaying every pair is
  expensive;
- cache values per cluster or per pair of clusters rather than whole ranking
  lists: a cluster ID always designates the same spikes, but a list computed
  earlier misses the clusters that later splits and merges create;
- invalidate any plugin cache when the metric or its inputs change.
