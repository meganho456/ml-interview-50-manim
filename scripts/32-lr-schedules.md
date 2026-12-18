# ML Interview 50 #32 — Learning-Rate Schedules & Warmup — Narration Script & Segment Manifest

Video: `ml32_lr_schedules_voiceover.mp4` (117.7s, 1920x1080@30)
Scene: `ml32_lr_schedules.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed twice, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 301 words in 10 segments, written to be spoken. Mixed
loudness-normalized to -16.1 LUFS integrated with true peak -1.4 dB.
Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml32_lr_schedules.srt`
(segment-level).
Thumbnail: `ml32_lr_schedules_thumbnail.png` (1280x720). Contact sheet:
`ml32_lr_schedules_contact_sheet.jpg`.

## Accuracy notes

- The bouncing-vs-settling scenes actually simulate stochastic gradient
  descent in the scene file on the 1-D quadratic f(x) = x² (gradient
  2x + Gaussian noise, sd 1.6, seed 32, x₀ = 2.6, 120 steps). Both runs use
  the same noise sequence, same start, and same peak rate η₀ = 0.22; one
  keeps it constant, the other cosine-decays it to zero. Mean loss over the
  last 30 steps, computed from those trajectories and shown on screen:
  constant 0.148 vs cosine-decayed 0.017.
- All schedule curves are plotted from their formulas: step
  η = η₀·0.5^⌊4t/T⌋, exponential η = η₀·γ^t, cosine
  η = ηmin + ½(η₀−ηmin)(1 + cos πt/T), and warmup+cosine (linear ramp over
  the first 10% as drawn, labelled "shown 10%", then cosine to a floor of
  10% of peak, labelled as an example).
- The no-warmup loss spike (segment 06) and the LR range-test loss curve
  (segment 07) are schematic illustrations, labelled "schematic" on screen;
  they are not measurements from a real model.
- Warmup rationale is stated as the standard heuristic (large early
  gradients, Adam's moving averages not yet reliable, large batch ⇒ large
  peak rate), not as a proven guarantee.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 10.3 | Title / hook: same model, data, peak; only schedule changes | Same model, same data, same peak learning rate. Change only the schedule, and the final result changes too. Schedules and warmup: how big steps should be, and when. |
| 02 | 10.9 | 12.5 | Simulated SGD on x²: constant bounces (0.148), decay settles (0.017) | Constant rate: stochastic gradient descent keeps bouncing around the minimum. Each noisy gradient kicks it again, so it hovers in a noise ball instead of settling. Decay the rate, and the kicks shrink. |
| 03 | 23.8 | 9.9 | Trade-off: position traces, big early / small late | That is the core trade-off. Large steps move fast early, far from the minimum. Small steps late average out noise and let the model settle at lower loss. |
| 04 | 34.1 | 14.0 | Step, exponential, cosine curves + formulas | Three classic decays. Step decay drops the rate by a fixed factor at set milestones. Exponential decay multiplies by a constant factor every step. Cosine decay glides smoothly from peak toward a floor. |
| 05 | 48.4 | 11.7 | Warmup ramp then cosine (transformer recipe) | Transformers usually add warmup first: ramp linearly from near zero to the peak, then cosine decay. Warmup is often a small fraction of total steps, but those early steps matter. |
| 06 | 60.5 | 11.8 | Why warmup: early gradients, Adam stats, large batch (schematic spike) | Why warm up? Early gradients can be large, and Adam's moving averages are still unreliable. Starting at full peak can destabilize training, especially with a large batch and peak rate. |
| 07 | 72.8 | 9.9 | LR range test (schematic loss vs log η) | To choose the peak, use a learning rate range test: increase the rate exponentially in a short run, plot loss against log rate, and pick before divergence. |
| 08 | 83.0 | 10.9 | Traps: decay too early; zero tail wastes steps | Traps: decay too early and you freeze before reaching a good region. Decay all the way to zero too soon, and the final steps barely learn, wasting compute you already paid for. |
| 09 | 94.3 | 11.5 | Schedule tied to total steps T: 10k vs stretched 20k | A schedule is tied to total steps. Cosine over ten thousand steps is not cosine over twenty thousand. If length changes, stretch the schedule; do not continue at zero. |
| 10 | 106.2 | 11.4 | Recap + follow-up: double data after cosine hit zero | Recap: warm up, peak, then decay. Big steps to travel, small steps to settle. Follow-up: you double the training data after cosine already hit zero. What do you change, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.1 LUFS / -1.4 dBTP), and copying the rendered video stream unchanged
(AAC 160k audio).

## Regenerating narration later

Synthesize each segment above as its own file named `01` ... `10`, aiming
roughly for the durations above, then loudness-normalize, place each at its
start time, and re-mux onto the same video — the picture does not need to be
re-rendered. No voice cloning is set up or used. Synthetic-voice disclosure
should accompany any published video.

## Notes

- Keep this manifest with the video: it is the single source of truth for
  what is said, when, and which file replaces which segment.
- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- Review-before-publish only: nothing has been uploaded or published.
