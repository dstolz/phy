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
**Primary channel** (the default), **Peak channel**, and **Template**; plugins
can add more.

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
- cache values per cluster rather than whole ranking lists: a cluster ID always
  designates the same spikes, but a list computed earlier misses the clusters
  that later splits and merges create;
- invalidate any plugin cache when the metric or its inputs change.
