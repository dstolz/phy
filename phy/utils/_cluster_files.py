"""Cluster metadata read from the CSV and TSV files of a dataset.

phy saves every label in a file of its own, `cluster_<field>.tsv`. phylib reads all the columns of
all the CSV and TSV files of a dataset, and the file read last wins: any other file with a column
of the same name, such as a backup, could replace the values that phy saved.
"""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import csv
import logging
from os.path import normcase
from pathlib import Path

from phylib.io.model import load_metadata

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Cluster metadata
# ------------------------------------------------------------------------------

# A file with all these columns is a copy of `cluster_info.tsv`, in which phy exports the cluster
# view, and which it does not read.
_EXPORT_COLUMNS = {'ch', 'depth', 'fr', 'n_spikes'}


def _read_columns(path):
    """Return `{field: {cluster_id: value}}` for all the columns of a file, including those
    without any value."""
    with path.open('r') as f:
        line = f.readline()
    header = next(csv.reader([line], delimiter='\t' if '\t' in line else ','), [])
    if 'cluster_id' not in header:
        return {}
    columns = {field: {} for field in header if field != 'cluster_id'}
    columns.update(load_metadata(path))
    return columns


def _have_other_values(values, others):
    """Whether two columns have different values for a cluster that they both contain."""
    return any(str(others[c]) != str(value) for c, value in values.items() if c in others)


def _names(names):
    return ', '.join(f'`{name}`' for name in sorted(names))


def resolve_cluster_metadata(dir_path, metadata, computed=(), warn=True):
    """Choose the file of every metadata field that several files of a dataset contain.

    The values of a field are those of `cluster_<field>.tsv`, or else of `cluster_<field>.csv`,
    whatever the other files contain. A field without such a file keeps the values that phylib
    found, except that a copy of `cluster_info.tsv` never replaces another file.

    Parameters
    ----------

    dir_path : str or Path
        The directory of the dataset.
    metadata : dict
        The metadata loaded by phylib, `{field: {cluster_id: value}}`. It is not changed.
    computed : list-like
        Names of columns that phy computes, ignored in the copies of `cluster_info.tsv`.
    warn : bool
        Whether to log a warning about the values that are ignored.

    Returns
    -------

    metadata : dict
    exported : set
        The fields that only exist in copies of `cluster_info.tsv`.

    """
    # The same files as phylib, in the same order.
    files = {}
    for pattern in ('*.csv', '*.tsv'):
        for path in Path(dir_path).glob(pattern):
            if path.stem == 'cluster_info':
                continue
            try:
                files[path] = _read_columns(path)
            except Exception as e:
                # phylib has already warned about this file.
                logger.debug('Could not read %s: %s.', path, e)
    copies = {path for path, columns in files.items() if set(columns) >= _EXPORT_COLUMNS}

    out, exported, ignored = {}, set(), {}
    for field, values in metadata.items():
        sources = [path for path in files if field in files[path]]
        names = {normcase(path.name): path for path in sources}
        own = names.get(
            normcase(f'cluster_{field}.tsv'), names.get(normcase(f'cluster_{field}.csv'))
        )
        # An empty column never replaces another one, as in phylib.
        candidates = [path for path in sources if path not in copies and files[path][field]]
        if own is not None:
            used = own
        elif candidates:
            used = candidates[-1]
        elif sources and field in computed:
            for path in sources:
                ignored.setdefault((path, None), set()).add(field)
            continue
        else:
            if sources:
                exported.add(field)
            out[field] = values
            continue
        out[field] = files[used][field]
        for path in sources:
            # A CSV file is the output of an old sorter, next to the TSV file that phy saved.
            if path == used or (path.suffix == '.csv' and used.suffix == '.tsv'):
                continue
            if _have_other_values(out[field], files[path][field]):
                ignored.setdefault((path, used), set()).add(field)
    if warn:
        for (path, used), fields in ignored.items():
            if used is None:
                logger.warning(
                    '%s is a copy of cluster_info.tsv: its columns %s are ignored.',
                    path.name,
                    _names(fields),
                )
            else:
                logger.warning(
                    'The values of %s are read from %s: the other values in %s are ignored.',
                    _names(fields),
                    used.name,
                    path.name,
                )
    return out, exported


def resolve_model_metadata(model, computed=(), warn=True):
    """Apply `resolve_cluster_metadata()` to a model that phylib loaded, and return the fields
    that only exist in copies of `cluster_info.tsv`."""
    dir_path, metadata = getattr(model, 'dir_path', None), getattr(model, 'metadata', None)
    if dir_path is None or not metadata:
        return set()
    model.metadata, exported = resolve_cluster_metadata(
        dir_path, metadata, computed=computed, warn=warn
    )
    return exported
