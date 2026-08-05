"""Emission schedules: when does a streaming model hand you audio?

A streaming decoder produces frames one at a time and emits a chunk once it has
accumulated ``emit_every`` of them. That single constant sets a trade-off:

* small  -> the listener hears the first sound sooner, decoding is less efficient
* large  -> better throughput and more decoder context, but a longer silence
  before speech starts

The silence before the *first* sound is what a caller actually notices; the
efficiency of the rest is what the GPU bill notices. A two-phase schedule takes
both: emit the first chunk as early as the decoder allows, then fall back to the
efficient cadence for the remainder of the utterance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

__all__ = ["Schedule", "fixed", "two_phase"]


@dataclass(frozen=True)
class Schedule:
    """Frame counts at which the decoder emits a chunk.

    :param first: frames accumulated before the first emission
    :param rest: frames accumulated before every later emission
    :param switch_after: number of chunks emitted at the ``first`` cadence
        before switching to ``rest``
    """

    first: int
    rest: int
    switch_after: int = 1

    def emissions(self, total_frames: int) -> Iterator[int]:
        """Yield the cumulative frame index of each emission."""
        if self.first <= 0 or self.rest <= 0:
            raise ValueError("emission sizes must be positive")
        produced = 0
        emitted_chunks = 0
        while produced < total_frames:
            step = self.first if emitted_chunks < self.switch_after else self.rest
            produced = min(produced + step, total_frames)
            emitted_chunks += 1
            yield produced

    def chunk_sizes(self, total_frames: int) -> list[int]:
        """Frames per emitted chunk, summing to ``total_frames``."""
        sizes, previous = [], 0
        for cumulative in self.emissions(total_frames):
            sizes.append(cumulative - previous)
            previous = cumulative
        return sizes


def fixed(every: int) -> Schedule:
    """One cadence for the whole utterance - the library default."""
    return Schedule(first=every, rest=every, switch_after=0)


def two_phase(first: int, rest: int, switch_after: int = 1) -> Schedule:
    """Aggressive for the opening chunk, efficient for the rest."""
    return Schedule(first=first, rest=rest, switch_after=switch_after)
