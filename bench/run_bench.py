#!/usr/bin/env python3
"""Reproduce the numbers in the README.

    python bench/run_bench.py            # markdown tables
    python bench/run_bench.py --wav out  # also write audio to compare by ear
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamvoice import (  # noqa: E402
    ChunkStitcher,
    TimingModel,
    VoiceLikeSource,
    fixed,
    naive_concat,
    seam_step,
    trim_overlap,
    two_phase,
)

TOTAL_FRAMES = 300  # 300 frames x 20 ms = 6 s of speech
OVERLAP = 512  # ~21 ms at 24 kHz


def stitched(chunks: list[np.ndarray], overlap: int) -> np.ndarray:
    stitcher = ChunkStitcher(overlap=overlap)
    parts = [stitcher.push(c) for c in chunks]
    parts.append(stitcher.flush())
    return np.concatenate([p for p in parts if p.size])


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def timing_table() -> str:
    model = TimingModel(frame_ms=20.0, decode_ms_per_frame=4.0, emit_overhead_ms=18.0)
    rows = [
        ("baseline, emit every 12", fixed(12)),
        ("aggressive, emit every 5", fixed(5)),
        ("two-phase, 5 then 12", two_phase(first=5, rest=12)),
    ]
    baseline = model.run(rows[0][1], TOTAL_FRAMES)

    lines = [
        "| schedule | time to first audio | speed-up | RTF | chunks |",
        "|---|---|---|---|---|",
    ]
    for label, schedule in rows:
        timing = model.run(schedule, TOTAL_FRAMES)
        speedup = baseline.time_to_first_audio_ms / timing.time_to_first_audio_ms
        chunks = len(schedule.chunk_sizes(TOTAL_FRAMES))
        lines.append(
            f"| {label} | {timing.time_to_first_audio_ms:.0f} ms | "
            f"{speedup:.2f}x | {timing.real_time_factor:.3f} | {chunks} |"
        )
    return "\n".join(lines)


def seam_table(wav_dir: Path | None) -> str:
    source = VoiceLikeSource()
    schedule = two_phase(first=5, rest=12)
    frames = schedule.chunk_sizes(TOTAL_FRAMES)
    chunks = source.chunks(frames, overlap=OVERLAP)
    seams = source.seam_positions(frames)

    naive = naive_concat(trim_overlap(chunks, OVERLAP))
    smooth = stitched(chunks, OVERLAP)
    reference = source.render(TOTAL_FRAMES)

    results = [
        ("continuous reference (no chunking)", reference),
        ("naive concatenation", naive),
        ("Hann crossfade + overlap trim", smooth),
    ]

    if wav_dir is not None:
        wav_dir.mkdir(parents=True, exist_ok=True)
        for name, audio in zip(("reference", "naive", "crossfade"), (reference, naive, smooth)):
            write_wav(wav_dir / f"{name}.wav", audio, source.sample_rate)

    lines = [
        "| stitching | worst step at a seam | vs naive |",
        "|---|---|---|",
    ]
    naive_worst = seam_step(naive, seams)
    for label, audio in results:
        worst = seam_step(audio, seams)
        share = f"{worst / naive_worst * 100:.1f} %" if naive_worst else "n/a"
        lines.append(f"| {label} | {worst:.4f} | {share} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, default=None, help="directory for .wav output")
    args = parser.parse_args()

    print("## Time to first audio\n")
    print(timing_table())
    print("\n## Seam discontinuity\n")
    print(seam_table(args.wav))
    if args.wav:
        print(f"\nwav files written to {args.wav}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
