"""A stand-in for a streaming TTS model, so the benchmark runs anywhere.

No weights, no GPU, no network. The generator produces a voiced signal with a
moving fundamental, harmonics and a syllable-rate envelope. That is enough to
expose stitching artefacts, because what makes a seam audible is a phase
discontinuity in a periodic signal - and speech is periodic.

Two properties of real streaming decoders are modelled explicitly, because
without them there is nothing to fix:

* **per-chunk phase offset.** Each chunk is decoded from its own local state.
  Consecutive chunks are therefore not phase-continuous, and pasting them
  together steps the waveform. That step is the click.
* **lookahead tail.** A decoder window reaches slightly past the audio it is
  responsible for. That surplus is what a crossfade consumes; a decoder with no
  overlap cannot be stitched, only faded.

Swap ``VoiceLikeSource`` for a real model and the rest of the library is
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["VoiceLikeSource", "trim_overlap"]


@dataclass
class VoiceLikeSource:
    """Deterministic voiced-signal generator, chunkable by frame count.

    :param sample_rate: output rate in Hz
    :param frame_ms: audio duration of one decoder frame
    :param f0: base fundamental frequency in Hz
    :param phase_jitter: radians of decoder-state phase offset per chunk. Zero
        gives a perfectly continuous stream, which no real decoder produces.
    :param seed: fixes vibrato, envelope and jitter, so runs are reproducible
    """

    sample_rate: int = 24_000
    frame_ms: float = 20.0
    f0: float = 128.0
    phase_jitter: float = 0.9
    seed: int = 7

    @property
    def frame_samples(self) -> int:
        return int(round(self.sample_rate * self.frame_ms / 1000.0))

    def _phase(self, n: int) -> np.ndarray:
        """Instantaneous phase of the utterance, sample-aligned from zero."""
        t = np.arange(n, dtype=np.float64) / self.sample_rate
        rng = np.random.default_rng(self.seed)
        drift = 1.0 + 0.06 * np.sin(2 * np.pi * 0.35 * t + rng.uniform(0, 6.283))
        vibrato = 1.0 + 0.015 * np.sin(2 * np.pi * 5.2 * t)
        f_inst = self.f0 * drift * vibrato
        return 2 * np.pi * np.cumsum(f_inst) / self.sample_rate

    def _voice(self, phase: np.ndarray, t: np.ndarray) -> np.ndarray:
        signal = np.zeros(phase.size, dtype=np.float64)
        for harmonic, weight in enumerate((1.0, 0.5, 0.28, 0.16, 0.09), start=1):
            signal += weight * np.sin(harmonic * phase)
        envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 3.1 * t) ** 2
        return signal * envelope

    def render(self, total_frames: int) -> np.ndarray:
        """The reference utterance: one continuous pass, no chunking."""
        n = total_frames * self.frame_samples
        t = np.arange(n, dtype=np.float64) / self.sample_rate
        signal = self._voice(self._phase(n), t)
        peak = np.max(np.abs(signal))
        if peak > 0:
            signal /= peak
        return (0.9 * signal).astype(np.float32)

    def chunks(self, chunk_frames: list[int], overlap: int = 512) -> list[np.ndarray]:
        """Chunks as a streaming decoder would hand them over.

        Chunk *k* covers its own ``frames`` worth of audio plus ``overlap``
        samples of lookahead, and carries an independent phase offset.
        """
        nominal = [f * self.frame_samples for f in chunk_frames]
        total = sum(nominal)
        span = total + overlap
        phase = self._phase(span)
        t = np.arange(span, dtype=np.float64) / self.sample_rate

        reference = self._voice(phase, t)
        peak = np.max(np.abs(reference)) or 1.0

        rng = np.random.default_rng(self.seed + 101)
        out, start = [], 0
        for index, size in enumerate(nominal):
            stop = min(start + size + overlap, span)
            offset = 0.0 if index == 0 else rng.uniform(-self.phase_jitter, self.phase_jitter)
            piece = self._voice(phase[start:stop] + offset, t[start:stop])
            out.append((0.9 * piece / peak).astype(np.float32))
            start += size
        return out

    def seam_positions(self, chunk_frames: list[int]) -> list[int]:
        """Sample indices where consecutive chunks meet in the output stream."""
        positions, cumulative = [], 0
        for frames in chunk_frames[:-1]:
            cumulative += frames * self.frame_samples
            positions.append(cumulative)
        return positions


def trim_overlap(chunks: list[np.ndarray], overlap: int) -> list[np.ndarray]:
    """Drop each chunk's lookahead tail - what you do without a crossfade."""
    return [c[: max(0, c.size - overlap)] if c.size > overlap else c for c in chunks]
