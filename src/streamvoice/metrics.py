"""Measurements. Every claim in the README comes out of this module.

Two families:

* **Perceptual** - how big is the waveform discontinuity at a chunk seam? A
  click is a step in the sample sequence, so the maximum absolute first
  difference around a seam is a direct, model-free proxy for it.
* **Timing** - time to first audio and real-time factor, derived from an
  explicit decoder cost model rather than from a stopwatch, so results are
  reproducible on any machine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schedule import Schedule

__all__ = ["max_abs_step", "seam_step", "TimingModel", "Timing"]


def max_abs_step(x: np.ndarray) -> float:
    """Largest absolute sample-to-sample change in ``x``."""
    x = np.asarray(x, dtype=np.float32)
    if x.size < 2:
        return 0.0
    return float(np.max(np.abs(np.diff(x))))


def seam_step(audio: np.ndarray, seams: list[int], radius: int = 2) -> float:
    """Largest step found in a small window around each seam position.

    Looking only at the seams keeps the measure honest: speech itself contains
    fast transients, and a whole-signal maximum would be dominated by them
    rather than by the stitching.
    """
    audio = np.asarray(audio, dtype=np.float32)
    worst = 0.0
    for seam in seams:
        lo = max(0, seam - radius)
        hi = min(audio.size, seam + radius + 1)
        if hi - lo >= 2:
            worst = max(worst, max_abs_step(audio[lo:hi]))
    return worst


@dataclass(frozen=True)
class Timing:
    time_to_first_audio_ms: float
    total_compute_ms: float
    audio_duration_ms: float

    @property
    def real_time_factor(self) -> float:
        """Compute time divided by audio produced. Below 1.0 is faster than real time."""
        if self.audio_duration_ms <= 0:
            return float("inf")
        return self.total_compute_ms / self.audio_duration_ms


@dataclass(frozen=True)
class TimingModel:
    """Cost model of a streaming decoder.

    :param frame_ms: audio duration represented by one decoder frame
    :param decode_ms_per_frame: compute time to produce one frame
    :param emit_overhead_ms: fixed cost paid per emitted chunk - vocoder call,
        buffer handover, transport. This is why emitting more often is not free
        and why the two-phase schedule pays for its faster start.
    """

    frame_ms: float = 20.0
    decode_ms_per_frame: float = 4.0
    emit_overhead_ms: float = 18.0

    def run(self, schedule: Schedule, total_frames: int) -> Timing:
        sizes = schedule.chunk_sizes(total_frames)
        if not sizes:
            return Timing(0.0, 0.0, 0.0)
        first_chunk_ms = sizes[0] * self.decode_ms_per_frame + self.emit_overhead_ms
        total_ms = total_frames * self.decode_ms_per_frame + len(sizes) * self.emit_overhead_ms
        return Timing(
            time_to_first_audio_ms=first_chunk_ms,
            total_compute_ms=total_ms,
            audio_duration_ms=total_frames * self.frame_ms,
        )
