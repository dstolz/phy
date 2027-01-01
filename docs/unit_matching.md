# Matching units between sessions

With a chronic implant, the same neurons are recorded on several days and each day is sorted
on its own, so the same neuron has a different cluster id in each dataset. Unit matching
proposes which units of two sorted sessions of the same probe are the same neuron.

It only reads the datasets. Cluster ids and groups are never changed, and the result is a
separate table of matches. Treat the matches as propositions to review: see the
[limits](#limits).

- [From the command line](#from-the-command-line): `phy match-units`, for two or more
  sessions, writes a match table and an HTML report.
- [In the Template GUI](#in-the-template-gui): **Quality > Match units with another
  session…** shows the matches of the open session in a table linked to the other views.

## What is compared

Each session is described from its saved curation (`spike_clusters.npy`, `cluster_group.tsv`)
and the sorter's templates. The raw data file is not read and need not be there. By default
only the units labelled `good` are matched; optionally every unit not labelled `noise`.

For each unit:

- **Mean waveform**: the templates of its spikes, each scaled by the spike's template amplitude
  (`amplitudes.npy`), averaged, on up to 32 channels.
- **Position**: center of mass of the channel positions, weighted by the squared peak-to-peak
  amplitude of the mean waveform.
- **Amplitude**: largest peak-to-peak amplitude of the mean waveform, in template units.
- **Autocorrelogram shape**: 0 to 100 ms in 1 ms bins, smoothed over three bins and divided by
  its mean. Units with fewer than 200 pairs of spikes in that window have none. For very large
  units it is estimated from a fixed random subset of the spikes.
- **Firing rate**: reported in the table, not used in the score.

Channels are matched between sessions **by position in µm, not by index**, so two sessions with
different excluded channels (for instance 54 and 64 of 64) are compared on the channels both
have. `channel_shanks.npy` is not used.

## Probe shift

The probe may have moved along its track between the sessions. A rigid shift is estimated in
two steps:

1. Each unit votes with its displacement to the unit of the other session whose peak-channel
   waveform and amplitude are most like its own, if that choice is mutual and the two are within
   the largest shift (50 µm by default). The first estimate is the median displacement of the
   votes around the most voted displacement.
2. After matching, the shift is the median displacement of the accepted matches, and the
   matching is done once more if it moved by more than 0.5 µm.

The shift is then removed: positions are compared after subtracting it, and a channel of the
first session is compared with the channel of the second session nearest to its position plus
the shift (no interpolation between sites). The estimated shift and the number of pairs behind
it are reported. With fewer than 5 pairs no shift is removed, and the report says so.
`--max-shift-um 0` turns the estimate off.

## Score

Pairs of units closer than the largest distance (40 µm by default, after removing the shift)
are candidates. The score of a pair is the weighted mean of five components, each between 0
and 1:

| Component | Weight | Definition |
|---|---|---|
| `waveform` | 0.40 | `2 c − 1`, or 0 if negative, where `c` is the cosine similarity of the two mean waveforms on the shared channels (the 12 largest channels of each unit), allowing a time shift of up to 0.25 ms. `c` itself is the column `waveform_cosine`. |
| `distance` | 0.25 | `exp(−d² / 2σ²)` of the distance `d` between the positions, with σ a third of the largest distance. |
| `acg` | 0.15 | Correlation of the two autocorrelogram shapes, 0 if negative. |
| `peak_shape` | 0.10 | Cosine similarity of the waveforms on each unit's own peak channel, 0 if negative. |
| `amplitude` | 0.10 | Smaller amplitude divided by larger amplitude. |

A component that cannot be computed (no autocorrelogram for a unit with few spikes) is left
out of the mean, and its cell is empty in the tables. It is not counted as 0.

Matches are a one-to-one assignment that maximizes the total score
(`scipy.optimize.linear_sum_assignment`) among the candidate pairs scoring at least the
threshold (0.8 by default). There is one exception, so that two pairs just above the
threshold do not replace a near-perfect one: a pair that scores closer to 1 than to the threshold
is matched first when both of the pairs that would take its place score closer to the threshold
than to it. For each match the **runner-up** is given: the best score of either unit with any
other unit, and which unit that is. A runner-up close to the score marks an ambiguous match.

The weights, the rescaling of the waveform similarity and the default threshold were chosen
on simulated sessions, not fitted to recordings with known ground truth. Use the control below
and the runner-up to judge the threshold on your own data.

## Control within a session

For each session, the spikes of every unit with at least 40 spikes are split in two halves in
time, and the two halves are matched like two sessions, without probe shift. For a range of
thresholds the report gives:

- **Matched with itself**: units whose two halves are matched together.
- **Matched with another unit**: units whose first half is matched with another unit.
- **Look-alike**: units for which another unit of the session scores at least the threshold.
  Such a unit would be matched wrongly if its true partner were missing from the other session.

This control shows how well the units of one session can be told apart with this score. It is
optimistic about changes between days, because the two halves of a unit share the sorter's
templates: their waveforms differ only through the mix and the amplitudes of the templates of
their spikes.

## From the command line

```bash
phy match-units day1/kilosort4/params.py day2/kilosort4/params.py -o matches
phy match-units day1/params.py day2/params.py day3/params.py --groups all --threshold 0.85
```

Give the sessions in chronological order. Options:

| Option | Default | Meaning |
|---|---|---|
| `-o`, `--out-dir` | current directory | Directory of the output files. |
| `--threshold` | 0.8 | Lowest score of an accepted match, 0 to 1. |
| `--max-distance-um` | 40 | Largest distance between two matched units after removing the shift, in µm. |
| `--max-shift-um` | 50 | Largest probe shift looked for, in µm. 0: none. |
| `--groups` | `good` | `good`, or `all` for every unit not labelled noise. |
| `--no-control` | | Skip the control within each session. |

Sessions are named after their directory, with as many parent directories as it takes to tell
them apart (`day1/kilosort4`, `day2/kilosort4`).

Output files:

- `unit_matches.tsv`: one row per match, with `session_a`, `path_a`, `unit_a`, `session_b`,
  `path_b`, `unit_b`, `score`, the five components, `waveform_cosine`, `distance_um`, the
  amplitudes and firing rates of the two units, `n_shared_channels`, `runner_up_score`,
  `runner_up_session`, `runner_up_unit`, and the estimated shift (`shift_x_um`, `shift_y_um`,
  `shift_n_pairs`). The file has no `cluster_id` column, so phy does not read it as a cluster
  label even if it is saved in a dataset directory.
- `unit_matches.html`: one self-contained file (no network access). For each pair of
  sessions: the estimated shift, the score histogram of matches, runners-up and all candidate
  pairs, the unit positions with matches linked, the match table, the units without a match
  with their best candidate score, and one figure per match with the two mean waveforms
  overlaid on the shared channels, the two positions and the two autocorrelograms. Then the
  control of each session.
- `tracked_units.tsv`, with more than two sessions: consecutive sessions are matched, and the
  matches are chained into tracked units. One row per tracked unit, one column per session,
  empty where the unit is absent. A unit missing from one session ends its track.

## In the Template GUI

**Quality > Match units with another session…** (snippet `:mu`) opens the **Unit Match
view** and asks for the `params.py` of the other session. The last session chosen is
remembered for each dataset. The view can also be added from **View > Add view >
UnitMatchView**.

The matching runs in the background, with its progress in the status bar. The open session is
compared as currently curated in the GUI, saved or not; the other session as saved on disk.

- The table has one row per unit of the open session: its match in the other session, the
  score, the runner-up and its unit, and the components. Units without a match have empty
  cells; their tooltip gives the best candidate score. Click a column header to sort.
- Clicking a row selects the unit in the GUI. Selecting a cluster anywhere in the GUI shows
  its row. Below the table, the two mean waveforms are overlaid on the shared channels, each
  channel at its position, with the two unit positions and the two autocorrelograms.
- The text above the table gives the other session's path, the number of matches, the
  estimated shift, the units without a match and the control of the open session. The dock's
  status line keeps the matched count and the shift.
- **Choose session…**, **Match again** and **Export TSV…** are buttons of the view. The
  view's menu also has **Set score threshold (0 to 1)…**, **Set largest distance between
  matched units (µm)…**, **Set largest probe shift (µm, 0 for none)…** and **Match all units
  not labelled noise**. Changing one runs the matching again.
- After a merge, a split or a change of group, the view is marked **Outdated** until
  **Match again** is pressed.
  It does not recompute by itself.

The view writes nothing to either dataset and adds no cluster label. Saving matches as a
cluster label is not implemented.

## Limits

- **Templates only.** Waveforms come from the sorter's templates, not from the raw data. A
  unit whose template describes it poorly is compared poorly.
- **Rigid shift.** One shift for the whole probe. Shanks that moved differently, or tissue
  that deformed, are not modelled. The shift is removed to the nearest recording site, so a
  shift that is not a multiple of the site spacing lowers the waveform similarity of true
  matches. On a staggered layout such a shift can also bias the estimated shift by several µm
  across the probe.
- **The shift is usually underestimated.** The position of a unit is a center of mass of the
  recording sites, which moves less than the unit does. On simulated sessions of a four-shank
  probe with sites 20 µm apart, a true shift of 6 µm was estimated at 4.2 µm.
- **No drift within a session.** Each unit has one mean waveform and one position per session.
- **Ends of the probe.** A unit near the last sites can leave the probe after a shift; its
  position and waveform are then truncated and its matches are less reliable.
- **Same probe and same sorter settings.** The sessions must have channels at the same
  positions, the same sample rate and templates of the same length; otherwise the command
  stops with a message. Sessions that share no channel position give no match.
- **Consecutive sessions only.** With more than two sessions, a neuron absent from one session
  starts a new tracked unit when it comes back.
- **Not validated against ground truth.** The only built-in check is the control within each
  session, which is optimistic. Review ambiguous matches (runner-up close to the score).
- Loading a dataset for matching writes nothing in it, and works with read-only files. (Opening a
  dataset in the GUI, as always, lets phylib save `whitening_mat_inv.npy` and
  `spike_clusters.npy` when the dataset lacks them.)
