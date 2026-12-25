"""Second sessions with a known correspondence, made from phylib's mock template dataset."""

import shutil
from pathlib import Path

import numpy as np

# Files that index channels in ways the perturbation below does not keep consistent, and the
# raw data, which unit matching must not need.
_NOT_COPIED = (
    'sim_binary.dat',
    'pc_features.npy',
    'pc_feature_ind.npy',
    'pc_feature_spike_ids.npy',
    'template_features.npy',
    'template_feature_ind.npy',
    'template_feature_spike_ids.npy',
    'template_ind.npy',
    'similar_templates.npy',
)


def write_groups(dir_path, groups):
    """Write `cluster_group.tsv` from a dictionary cluster id -> group."""
    lines = ['cluster_id\tgroup'] + [f'{c}\t{g}' for c, g in sorted(groups.items())]
    (Path(dir_path) / 'cluster_group.tsv').write_text('\n'.join(lines) + '\n')


def label_all(dir_path, group='good', other=None):
    """Label every cluster of a dataset `group`, except those of the dictionary `other`."""
    cluster_ids = np.unique(np.load(Path(dir_path) / 'spike_clusters.npy'))
    groups = {int(c): group for c in cluster_ids}
    groups.update(other or {})
    write_groups(dir_path, groups)
    return groups


def make_second_session(
    src_dir,
    dst_dir,
    seed=0,
    drop_channels=(),
    position_shift=(0.0, 0.0),
    noise=0.0,
    permute=True,
):
    """Copy a template dataset as another session of the same probe and the same neurons.

    Parameters
    ----------
    drop_channels : sequence of int
        Channels of the source dataset that the copy does not have.
    position_shift : tuple
        Shift of the probe, in µm: every channel of the copy is this much further.
    noise : float
        Standard deviation of the noise added to the templates, relative to the standard
        deviation of the templates.
    permute : bool
        Whether to renumber the clusters at random.

    Returns
    -------
    params_path : Path
    truth : dict
        Cluster id in the source dataset -> cluster id in the copy.

    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for path in src_dir.iterdir():
        if path.is_file() and path.name not in _NOT_COPIED:
            shutil.copy(path, dst_dir / path.name)

    # Dense templates on the kept channels, with noise.
    templates = np.load(src_dir / 'templates.npy').astype(np.float64)
    n_channels = len(np.load(src_dir / 'channel_map.npy').squeeze())
    if (src_dir / 'template_ind.npy').exists():
        # Sparse templates: column `k` of template `t` is channel `template_ind[t, k]`.
        ind = np.load(src_dir / 'template_ind.npy')
        dense = np.zeros(templates.shape[:2] + (n_channels,))
        for t in range(len(templates)):
            used = ind[t] >= 0
            dense[t][:, ind[t][used]] = templates[t][:, used]
        templates = dense
    keep = np.setdiff1d(np.arange(n_channels), np.asarray(drop_channels, dtype=np.int64))
    if noise:
        templates = templates + noise * templates.std() * rng.standard_normal(templates.shape)
    np.save(dst_dir / 'templates.npy', templates[:, :, keep].astype(np.float32))
    for name in ('channel_map.npy', 'channel_positions.npy', 'channel_shanks.npy'):
        if (src_dir / name).exists():
            arr = np.load(src_dir / name)
            arr = arr[keep]
            if name == 'channel_positions.npy':
                arr = arr + np.asarray(position_shift, dtype=arr.dtype)
            np.save(dst_dir / name, arr)
    for name in ('whitening_mat.npy', 'whitening_mat_inv.npy'):
        if (src_dir / name).exists():
            np.save(dst_dir / name, np.load(src_dir / name)[np.ix_(keep, keep)])

    # Renumber the clusters.
    spike_clusters = np.load(src_dir / 'spike_clusters.npy').squeeze()
    cluster_ids = np.unique(spike_clusters)
    new_ids = rng.permutation(cluster_ids) + 100 if permute else cluster_ids
    truth = {int(a): int(b) for a, b in zip(cluster_ids, new_ids)}
    lookup = np.zeros(cluster_ids.max() + 1, dtype=np.int64)
    lookup[cluster_ids] = new_ids
    np.save(dst_dir / 'spike_clusters.npy', lookup[spike_clusters].astype(spike_clusters.dtype))
    if (src_dir / 'cluster_group.tsv').exists():
        lines = (src_dir / 'cluster_group.tsv').read_text().splitlines()
        groups = dict(line.split('\t')[:2] for line in lines[1:] if line.strip())
        write_groups(dst_dir, {truth[int(c)]: g for c, g in groups.items() if int(c) in truth})
    # Cluster files keyed on the old ids do not describe the copy.
    for path in dst_dir.glob('cluster_*.tsv'):
        if path.name != 'cluster_group.tsv':
            path.unlink()
    return dst_dir / 'params.py', truth
