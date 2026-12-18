#!/usr/bin/env python3
"""Reproduce the paired-comparison table in the README.

    python bench/compare_settings.py

Each comparison runs setting A and setting B on the same utterances and
reports the mean difference B - A with a 95% bootstrap interval. A win needs
the whole interval on one side of zero; everything else is a tie.

Timing has no noise of its own in this repo, so the script adds the two kinds
a real deployment has: a machine-load factor per utterance, shared by A and B
because they run back to back, and 15% run-to-run noise drawn separately for
each run.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamvoice import (  # noqa: E402
    ChunkStitcher,
    TimingModel,
    VoiceLikeSource,
    naive_concat,
    paired_bootstrap,
    seam_step,
    trim_overlap,
    two_phase,
)

SEED = 2026
UTTERANCES = 40
SMALL_SAMPLE = 8
F0_RANGE_HZ = (95.0, 230.0)
FRAMES_RANGE = (150, 401)  # 3 to 8 s of speech at 20 ms per frame
LOAD_RANGE = (0.8, 1.4)
RUN_NOISE = 0.15
REST_FRAMES = 12
MS_DECIMALS = 1
STEP_DECIMALS = 5

Voice = Tuple[int, float, int]  # seed, f0 in Hz, frames


def make_voices(rng: np.random.Generator) -> List[Voice]:
    return [
        (seed, float(rng.uniform(*F0_RANGE_HZ)), int(rng.integers(*FRAMES_RANGE)))
        for seed in range(1, UTTERANCES + 1)
    ]


def stitched(chunks: List[np.ndarray], overlap: int) -> np.ndarray:
    stitcher = ChunkStitcher(overlap=overlap)
    parts = [stitcher.push(c) for c in chunks]
    parts.append(stitcher.flush())
    return np.concatenate([p for p in parts if p.size])


def worst_seam(voice: Voice, overlap: int, crossfade: bool) -> float:
    seed, f0, frames = voice
    source = VoiceLikeSource(f0=f0, seed=seed)
    sizes = two_phase(first=5, rest=REST_FRAMES).chunk_sizes(frames)
    chunks = source.chunks(sizes, overlap=overlap)
    audio = stitched(chunks, overlap) if crossfade else naive_concat(trim_overlap(chunks, overlap))
    return seam_step(audio, source.seam_positions(sizes))


def first_audio_ms(voice: Voice, first: int, load: float, noise: float) -> float:
    timing = TimingModel().run(two_phase(first=first, rest=REST_FRAMES), voice[2])
    return timing.time_to_first_audio_ms * load * (1.0 + noise)


def row(label: str, a: List[float], b: List[float], decimals: int) -> str:
    result = paired_bootstrap(a, b, seed=SEED)

    def plain(x: float) -> str:
        return f"{x:.{decimals}f}"

    def signed(x: float) -> str:
        return f"{x:+.{decimals}f}"

    interval = f"{signed(result.mean_diff)} [{signed(result.ci_low)}, {signed(result.ci_high)}]"
    return (
        f"| {label} | {result.n} | {plain(result.mean_a)} | {plain(result.mean_b)} | "
        f"{interval} | {result.verdict} |"
    )


def main() -> int:
    rng = np.random.default_rng(SEED)
    voices = make_voices(rng)
    load = rng.uniform(*LOAD_RANGE, size=UTTERANCES)
    noise_a = rng.normal(0.0, RUN_NOISE, size=UTTERANCES)
    noise_b = rng.normal(0.0, RUN_NOISE, size=UTTERANCES)

    ttfa_a = [first_audio_ms(v, 5, load[i], noise_a[i]) for i, v in enumerate(voices)]
    ttfa_b = [first_audio_ms(v, 4, load[i], noise_b[i]) for i, v in enumerate(voices)]
    naive = [worst_seam(v, 512, crossfade=False) for v in voices]
    fade_512 = [worst_seam(v, 512, crossfade=True) for v in voices]
    fade_256 = [worst_seam(v, 256, crossfade=True) for v in voices]

    small = SMALL_SAMPLE
    print("| B against A | n | A | B | B - A [95% CI] | verdict |")
    print("|---|---|---|---|---|---|")
    print(row("first chunk 4 frames vs 5: time to first audio, ms", ttfa_a[:small], ttfa_b[:small], MS_DECIMALS))
    print(row("same, more utterances", ttfa_a, ttfa_b, MS_DECIMALS))
    print(row("crossfade vs naive concatenation: worst seam step", naive, fade_512, STEP_DECIMALS))
    print(row("crossfade overlap 256 vs 512 samples: worst seam step", fade_512, fade_256, STEP_DECIMALS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
