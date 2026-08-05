"""Seam-free stitching of streamed audio chunks.

A streaming TTS model emits audio in chunks. Concatenating them end to end
produces an audible click at every seam: the last sample of chunk *n* and the
first sample of chunk *n+1* are not phase-continuous, so the waveform jumps.

The fix is a constant-power crossfade over a short overlap region, plus fades
at the very start and end of the utterance. The subtlety is ordering: the tail
that gets crossfaded must be *withheld* from the emitted stream, otherwise the
same audio is played twice and the listener hears an echo instead of a click.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["hann_fade_pair", "edge_fade_curve", "ChunkStitcher", "naive_concat"]


def hann_fade_pair(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (fade_out, fade_in) Hann half-windows of length ``n``.

    The pair sums to 1.0 sample-wise, so a crossfade preserves the envelope of
    a signal that is identical in both chunks, and stays free of the amplitude
    dip that a linear crossfade produces on correlated material.

    The grid excludes its right endpoint on purpose: the sample after the
    crossfade region belongs entirely to the incoming chunk, so the curves must
    hand over *just before* reaching 0 and 1, not at them.
    """
    if n <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty.copy()
    t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    fade_out = 0.5 * (1.0 + np.cos(np.pi * t))
    fade_in = 0.5 * (1.0 - np.cos(np.pi * t))
    return fade_out, fade_in


def edge_fade_curve(n: int) -> np.ndarray:
    """Hann fade-in of length ``n`` that reaches exactly 0.0 and 1.0.

    Used at the two ends of an utterance, where the curve has to close fully:
    a fade-out stopping at 3e-5 instead of zero still steps into silence, and
    on a phone line that step is a faint tick at the end of every sentence.
    Reverse it for a fade-out.
    """
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)
    t = np.linspace(0.0, 1.0, n, endpoint=True, dtype=np.float32)
    return (0.5 * (1.0 - np.cos(np.pi * t))).astype(np.float32)


@dataclass
class ChunkStitcher:
    """Stateful stitcher: push chunks in, get click-free audio out.

    Per chunk the order of operations is:

    1. crossfade this chunk's head with the tail withheld from the previous one
    2. apply a fade-in if this is the first chunk of the utterance
    3. withhold this chunk's tail for the next crossfade
    4. emit everything up to the withheld tail

    ``flush()`` releases the final withheld tail with a fade-out.

    :param overlap: crossfade length in samples. Must be shorter than the
        shortest chunk you intend to push.
    :param edge_fade: fade length applied at utterance start and end.
    """

    overlap: int = 512
    edge_fade: int = 256
    _tail: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    _started: bool = False

    def push(self, chunk: np.ndarray) -> np.ndarray:
        """Feed one chunk, return the audio that is safe to emit now."""
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.size == 0:
            return np.zeros(0, dtype=np.float32)

        # An overlap longer than the chunk would consume audio we have not seen.
        overlap = min(self.overlap, chunk.size, max(self._tail.size, 1))
        out = chunk.copy()

        if self._tail.size:
            fade_out, fade_in = hann_fade_pair(overlap)
            head = out[:overlap]
            tail = self._tail[-overlap:]
            out[:overlap] = tail * fade_out + head * fade_in
        elif not self._started:
            n = min(self.edge_fade, out.size)
            out[:n] *= edge_fade_curve(n)

        self._started = True

        # Withhold the tail: the next chunk's head will be blended into it.
        keep = min(self.overlap, out.size)
        self._tail = out[out.size - keep:].copy()
        return out[: out.size - keep]

    def flush(self) -> np.ndarray:
        """Emit the withheld tail with a fade-out. Ends the utterance."""
        if not self._tail.size:
            return np.zeros(0, dtype=np.float32)
        out = self._tail.copy()
        n = min(self.edge_fade, out.size)
        out[out.size - n:] *= edge_fade_curve(n)[::-1]
        self._tail = np.zeros(0, dtype=np.float32)
        self._started = False
        return out

    def reset(self) -> None:
        self._tail = np.zeros(0, dtype=np.float32)
        self._started = False


def naive_concat(chunks) -> np.ndarray:
    """Baseline for comparison: paste chunks together, seams and all."""
    parts = [np.asarray(c, dtype=np.float32) for c in chunks]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts)
