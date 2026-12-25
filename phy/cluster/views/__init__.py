"""Manual clustering views."""


# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------

from .base import ManualClusteringView  # noqa
from .cluscatter import ClusterScatterView  # noqa
from .celltype import CellTypeScatterView  # noqa
from .unit_map import UnitMapView  # noqa
from .amplitude import AmplitudeView  # noqa
from .correlogram import CorrelogramView  # noqa
from .feature import FeatureView  # noqa
from .histogram import HistogramView, ISIView, FiringRateView  # noqa
from .missed_spikes import MissedSpikesView, estimate_missed_spikes  # noqa
from .probe import ProbeView  # noqa
from .raster import RasterView  # noqa
from .scatter import ScatterView  # noqa
from .separability import SeparabilityView  # noqa
from .similarity_matrix import SimilarityMatrixView  # noqa
from .template import TemplateView  # noqa
from .trace import TraceView, TraceImageView, select_traces  # noqa
from .waveform import (  # noqa
    WAVEFORM_ERROR_BANDS,
    WaveformSplitBox,
    WaveformView,
    waveform_error_bands,
)
