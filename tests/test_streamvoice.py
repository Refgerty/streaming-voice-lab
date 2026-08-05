import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from streamvoice import (  # noqa: E402
    ChunkStitcher,
    TimingModel,
    VoiceLikeSource,
    fixed,
    hann_fade_pair,
    max_abs_step,
    naive_concat,
    seam_step,
    trim_overlap,
    two_phase,
)

OVERLAP = 512
TOTAL_FRAMES = 300


def stitch_all(chunks, overlap=OVERLAP):
    stitcher = ChunkStitcher(overlap=overlap)
    parts = [stitcher.push(c) for c in chunks]
    parts.append(stitcher.flush())
    return np.concatenate([p for p in parts if p.size])


# --- crossfade shape ---------------------------------------------------------


def test_hann_pair_is_constant_power():
    fade_out, fade_in = hann_fade_pair(256)
    total = fade_out + fade_in
    assert np.allclose(total, 1.0, atol=1e-6)


def test_hann_pair_endpoints():
    fade_out, fade_in = hann_fade_pair(128)
    assert fade_out[0] == pytest.approx(1.0)
    assert fade_in[0] == pytest.approx(0.0)


def test_hann_pair_handles_zero_length():
    fade_out, fade_in = hann_fade_pair(0)
    assert fade_out.size == 0 and fade_in.size == 0


# --- the property the library exists for -------------------------------------


def test_crossfade_removes_the_seam_step():
    source = VoiceLikeSource()
    frames = two_phase(first=5, rest=12).chunk_sizes(TOTAL_FRAMES)
    chunks = source.chunks(frames, overlap=OVERLAP)
    seams = source.seam_positions(frames)

    naive = seam_step(naive_concat(trim_overlap(chunks, OVERLAP)), seams)
    smooth = seam_step(stitch_all(chunks), seams)

    assert naive > 0.5, "the simulated decoder should produce audible seams"
    assert smooth < naive / 10, f"crossfade only got {naive / smooth:.1f}x, expected >10x"


def test_stitched_audio_stays_in_range():
    source = VoiceLikeSource()
    frames = fixed(12).chunk_sizes(TOTAL_FRAMES)
    out = stitch_all(source.chunks(frames, overlap=OVERLAP))
    assert np.all(np.abs(out) <= 1.0)


def test_no_duplicated_audio_at_the_seam():
    """A crossfade that forgets to trim replays the overlap - an echo."""
    source = VoiceLikeSource()
    frames = fixed(12).chunk_sizes(TOTAL_FRAMES)
    chunks = source.chunks(frames, overlap=OVERLAP)
    nominal = sum(f * source.frame_samples for f in frames)
    out = stitch_all(chunks)
    # Exactly one lookahead tail is kept at the end; anything more is duplication.
    assert out.size == nominal + OVERLAP


# --- stitcher mechanics ------------------------------------------------------


def test_first_chunk_starts_from_silence():
    source = VoiceLikeSource()
    chunks = source.chunks([12, 12, 12], overlap=OVERLAP)
    out = stitch_all(chunks)
    assert abs(float(out[0])) < 1e-6


def test_flush_ends_in_silence():
    source = VoiceLikeSource()
    out = stitch_all(source.chunks([12, 12, 12], overlap=OVERLAP))
    assert abs(float(out[-1])) < 1e-6


def test_empty_chunk_is_ignored():
    stitcher = ChunkStitcher(overlap=OVERLAP)
    assert stitcher.push(np.zeros(0, dtype=np.float32)).size == 0


def test_reset_clears_state():
    source = VoiceLikeSource()
    stitcher = ChunkStitcher(overlap=OVERLAP)
    stitcher.push(source.chunks([12], overlap=OVERLAP)[0])
    stitcher.reset()
    assert stitcher.flush().size == 0


def test_chunk_shorter_than_overlap_does_not_crash():
    stitcher = ChunkStitcher(overlap=OVERLAP)
    tiny = np.linspace(-0.2, 0.2, 64, dtype=np.float32)
    stitcher.push(tiny)
    stitcher.push(tiny)
    assert stitcher.flush().size <= 64


# --- schedules ---------------------------------------------------------------


def test_chunk_sizes_sum_to_total():
    for schedule in (fixed(12), fixed(5), two_phase(5, 12), two_phase(3, 20, switch_after=2)):
        assert sum(schedule.chunk_sizes(TOTAL_FRAMES)) == TOTAL_FRAMES


def test_two_phase_opens_with_the_fast_cadence():
    sizes = two_phase(first=5, rest=12).chunk_sizes(TOTAL_FRAMES)
    assert sizes[0] == 5
    assert sizes[1] == 12


def test_rejects_non_positive_emission_size():
    with pytest.raises(ValueError):
        list(fixed(0).emissions(100))


# --- the trade-off the two-phase schedule is meant to win --------------------


def test_two_phase_matches_fast_start_at_baseline_throughput():
    model = TimingModel()
    baseline = model.run(fixed(12), TOTAL_FRAMES)
    aggressive = model.run(fixed(5), TOTAL_FRAMES)
    hybrid = model.run(two_phase(5, 12), TOTAL_FRAMES)

    # as fast to first audio as the aggressive schedule
    assert hybrid.time_to_first_audio_ms == pytest.approx(aggressive.time_to_first_audio_ms)
    # clearly faster than baseline
    assert hybrid.time_to_first_audio_ms < baseline.time_to_first_audio_ms * 0.7
    # without the throughput penalty the aggressive schedule pays
    assert hybrid.real_time_factor < aggressive.real_time_factor * 0.8
    assert hybrid.real_time_factor < baseline.real_time_factor * 1.05


# --- metrics -----------------------------------------------------------------


def test_max_abs_step_finds_the_jump():
    signal = np.array([0.0, 0.0, 0.9, 0.9], dtype=np.float32)
    assert max_abs_step(signal) == pytest.approx(0.9)


def test_max_abs_step_on_short_input():
    assert max_abs_step(np.array([0.5], dtype=np.float32)) == 0.0


def test_real_time_factor_is_compute_over_audio():
    model = TimingModel(frame_ms=20.0, decode_ms_per_frame=4.0, emit_overhead_ms=0.0)
    timing = model.run(fixed(10), 100)
    assert timing.audio_duration_ms == pytest.approx(2000.0)
    assert timing.real_time_factor == pytest.approx(0.2)


# --- simulator ---------------------------------------------------------------


def test_chunks_carry_the_lookahead_tail():
    source = VoiceLikeSource()
    chunks = source.chunks([12, 12], overlap=OVERLAP)
    assert chunks[0].size == 12 * source.frame_samples + OVERLAP


def test_zero_jitter_means_no_seam():
    source = VoiceLikeSource(phase_jitter=0.0)
    frames = fixed(12).chunk_sizes(120)
    chunks = source.chunks(frames, overlap=OVERLAP)
    seams = source.seam_positions(frames)
    assert seam_step(naive_concat(trim_overlap(chunks, OVERLAP)), seams) < 0.1


def test_source_is_deterministic():
    a = VoiceLikeSource().render(60)
    b = VoiceLikeSource().render(60)
    assert np.array_equal(a, b)
