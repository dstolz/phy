"""A dataset loaded without phylib's writes on load.

Kept in its own module, imported by the functions that need it: it imports phylib's model.

"""

import logging

import numpy as np
from phylib.io.model import TemplateModel

logger = logging.getLogger(__name__)


class ReadOnlyTemplateModel(TemplateModel):
    """A `TemplateModel` that writes nothing in the directory of its dataset.

    On load, phylib's model saves the inverse of the whitening matrix, copies
    `spike_templates.npy` to a missing `spike_clusters.npy`, and replaces NaN templates by zeros
    in `templates.npy` itself, which it cannot open when it is read-only. This model has the same
    values in memory and leaves the files as they are.

    """

    def _write_array(self, path, arr):
        # The inverse of the whitening matrix.
        logger.debug('Not writing %s: the dataset is only read.', path)

    def _read_array(self, path, mmap_mode=None):
        # Copy-on-write: what phylib changes in a mapped array stays in memory.
        return super()._read_array(path, mmap_mode='c' if mmap_mode == 'r+' else mmap_mode)

    def _load_spike_clusters(self):
        path = self._find_path('spike_clusters.npy', 'spikes.clusters*.npy', mandatory=False)
        if path is None:
            return np.array(self.spike_templates, dtype=np.int32)
        return super()._load_spike_clusters()
