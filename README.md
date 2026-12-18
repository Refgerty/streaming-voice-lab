# streaming-voice-lab

Two things dominate how a streaming voice agent sounds to the person on the
phone, and neither of them is the model:

1. **how long the silence lasts before the first word**, and
2. **whether the audio clicks between chunks.**

This is a small, dependency-light library that fixes both and, more to the
point, **measures** both. Every number below is produced by the scripts in
`bench/` on a synthetic decoder, so you can reproduce each table with one
command and without a GPU, model weights or a network connection.

```bash
python bench/run_bench.py
```

---

## The first problem: time to first audio

A streaming decoder emits a chunk once it has accumulated `emit_every` frames.
That one constant is a trade-off:

- **small** - the listener hears speech sooner, but the decoder pays its
  per-chunk overhead far more often
- **large** - better throughput, longer silence before speech starts

You do not have to choose. The opening chunk is the only one whose latency the
caller can perceive as *waiting*; every later chunk is hidden behind audio that
is already playing. So run the first chunk aggressively and switch to the
efficient cadence immediately after.

| schedule | time to first audio | speed-up | RTF | chunks |
|---|---|---|---|---|
| baseline, emit every 12 | 66 ms | 1.00x | 0.275 | 25 |
| aggressive, emit every 5 | 38 ms | 1.74x | 0.380 | 60 |
| **two-phase, 5 then 12** | **38 ms** | **1.74x** | **0.278** | 26 |

The aggressive schedule buys the fast start by making the decoder **38 % less
efficient** across the whole utterance. The two-phase schedule gets the same
start for one extra chunk - RTF 0.278 against a baseline of 0.275.

```python
from streamvoice import two_phase, TimingModel

schedule = two_phase(first=5, rest=12)
timing = TimingModel().run(schedule, total_frames=300)
print(timing.time_to_first_audio_ms, timing.real_time_factor)
```

## The second problem: the seam

Chunks are decoded from local state, so consecutive chunks are not
phase-continuous. Concatenating them steps the waveform, and a step in a
periodic signal is a click. It is at every chunk boundary, so the listener hears
it several times per sentence.

The fix is a constant-power Hann crossfade over the decoder's lookahead tail.
The part people get wrong is the ordering: the tail being crossfaded has to be
**withheld** from the output, otherwise the same audio plays twice and the click
becomes an echo. `test_no_duplicated_audio_at_the_seam` pins that down.

Measuring it needs no listening test. A click is a discontinuity, so the largest
absolute sample-to-sample step in a small window around each seam is a direct
proxy:

| stitching | worst step at a seam | vs naive |
|---|---|---|
| continuous reference (no chunking) | 0.0782 | 5.3 % |
| naive concatenation | 1.4886 | 100.0 % |
| **Hann crossfade + overlap trim** | **0.0634** | **4.3 %** |

**23x smaller**, and slightly below the un-chunked reference, because the
crossfade also smooths the signal's own transients at those positions.

```python
from streamvoice import ChunkStitcher

stitcher = ChunkStitcher(overlap=512)      # ~21 ms at 24 kHz
for chunk in decoder_stream():             # each chunk carries a lookahead tail
    play(stitcher.push(chunk))
play(stitcher.flush())                     # releases the tail with a fade-out
```

Hear it for yourself:

```bash
python bench/run_bench.py --wav out
# out/reference.wav  out/naive.wav  out/crossfade.wav
```

## Is the new setting really better?

A faster first chunk or a smoother seam is a claim about every caller, made
from a handful of utterances. Utterances differ from each other far more than
two settings do, so the comparison has to be paired: run A and B on the same
utterances and look at the difference per utterance. `paired_bootstrap` does
that and puts a 95% bootstrap interval on the mean difference. It calls a win
only when the whole interval is on one side of zero. Anything else is a tie.

```bash
python bench/compare_settings.py
```

| B against A | n | A | B | B - A [95% CI] | verdict |
|---|---|---|---|---|---|
| first chunk 4 frames vs 5: time to first audio, ms | 8 | 38.7 | 37.7 | -1.0 [-5.6, +4.6] | tie |
| same, more utterances | 40 | 43.0 | 39.2 | -3.8 [-6.7, -0.8] | B better |
| crossfade vs naive concatenation: worst seam step | 40 | 1.17249 | 0.08784 | -1.08464 [-1.19133, -0.96958] | B better |
| crossfade overlap 256 vs 512 samples: worst seam step | 40 | 0.08784 | 0.08785 | +0.00001 [-0.00001, +0.00002] | tie |

The timing rows use the cost model above plus simulated machine load (shared by
A and B on each utterance) and 15% run-to-run noise, so they show the method,
not a measurement of a real decoder.

- With 8 utterances, a first chunk of 4 frames instead of 5 is a tie: the
  interval runs from about -5.6 to +4.6 ms. With 40 utterances the same change
  is a win of 3.8 ms. Same change, different evidence.
- Halving the crossfade overlap is a tie on the seam metric. That does not mean
  the two sound the same. It means this metric cannot tell them apart, and the
  next step is a listening test, not a headline.

`cohen_kappa` is for that next step: how far an automatic label ("this seam
clicks") agrees with people who listened to the same audio, beyond what two
raters reach by chance. An automatic metric that does not track the listeners
gets dropped, however convenient it is.

---

## What is in here

```
src/streamvoice/
  stitch.py     ChunkStitcher, Hann crossfade, edge fades
  schedule.py   fixed and two-phase emission schedules
  metrics.py    seam discontinuity, time to first audio, real-time factor
  simulate.py   a decoder stand-in: phase jitter and lookahead, no weights
  compare.py    paired comparison with a bootstrap interval, Cohen's kappa
bench/          reproduces the tables above
tests/          37 tests, including the two claims this repo makes
```

Runtime dependency: `numpy`. That is all.

### Design notes

**Why a synthetic decoder.** The library is about stitching and measurement,
not synthesis. A stand-in makes the benchmark reproducible on any laptop and
forces the interesting properties to be explicit: `phase_jitter` is why seams
exist, `overlap` is what makes them fixable. Set `phase_jitter=0.0` and the
seams disappear - `test_zero_jitter_means_no_seam` asserts exactly that. Swap
`VoiceLikeSource` for a real model and nothing else changes.

**Why Hann and not linear.** The two half-windows sum to 1.0 sample-wise. On
correlated material a linear crossfade dips in the middle; this one does not.

**Why two fade helpers.** The crossfade grid excludes its right endpoint, so the
curves hand over just before reaching 0 and 1 - the next sample already belongs
entirely to the incoming chunk. The utterance's outer edges are the opposite
case and have to close fully: a fade-out that stops at 3e-5 instead of zero
still steps into silence, and on a phone line that is a faint tick at the end of
every sentence.

**Why measure the step and not the spectrum.** A click is a discontinuity in the
time domain. Spectral measures see it too, but indirectly and with a threshold
you have to argue about. `max |x[n] - x[n-1]|` around a known seam has no free
parameters.

---

## Background

I built and ran a German-language outbound voice agent in production - the whole
path from telephony and SIP through a self-hosted speech stack to the agent
logic. These two problems cost more perceived quality than anything I changed in
the models themselves, and both turned out to be measurable rather than matters
of taste.

This repository is a clean-room reimplementation of the two techniques, written
from scratch and published under MIT. It contains no employer code,
configuration or data.

## Install

```bash
git clone https://github.com/Refgerty/streaming-voice-lab
cd streaming-voice-lab
pip install -e .
pytest
```

## License

MIT - see [LICENSE](LICENSE).
