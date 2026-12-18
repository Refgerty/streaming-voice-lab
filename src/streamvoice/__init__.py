"""streamvoice - measuring and fixing the two things a caller actually notices
in a streaming voice agent: how long the silence before the first word is, and
whether the audio clicks between chunks.
"""

from .compare import PairedResult, cohen_kappa, paired_bootstrap
from .metrics import Timing, TimingModel, max_abs_step, seam_step
from .schedule import Schedule, fixed, two_phase
from .simulate import VoiceLikeSource, trim_overlap
from .stitch import ChunkStitcher, edge_fade_curve, hann_fade_pair, naive_concat

__version__ = "0.1.0"

__all__ = [
    "ChunkStitcher",
    "PairedResult",
    "Schedule",
    "Timing",
    "TimingModel",
    "VoiceLikeSource",
    "cohen_kappa",
    "edge_fade_curve",
    "fixed",
    "hann_fade_pair",
    "max_abs_step",
    "naive_concat",
    "paired_bootstrap",
    "seam_step",
    "trim_overlap",
    "two_phase",
]
