# ML Interview 50 #31 — Momentum, Adam & Adaptive Optimizers — Narration Script & Segment Manifest

Video: `ml31_optimizers_adam_voiceover.mp4` (126.1s, 1920x1080@30)
Scene: `ml31_optimizers_adam.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 296 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "S G D" is spoken, "SGD"
is shown). Mixed loudness-normalized to -16.1 LUFS integrated with true peak
-1.4 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml31_optimizers_adam.srt`
(segment-level).
Thumbnail: `ml31_optimizers_adam_thumbnail.png` (1280x720). Contact sheet:
`ml31_optimizers_adam_contact_sheet.jpg`.

## Accuracy notes

- Everything is simulated in the scene on the ill-conditioned quadratic
  f(x, y) = ½(x² + 50y²) (condition number 50), start (3, 1), gradient
  (x, 50y). Contours are exact level sets of f; the y axis is stretched for
  display (labelled on screen).
- Plain GD: θ ← θ − α∇f with α = 0.035 (stability needs α < 2/50 = 0.04);
  y flips sign each step (1 → −0.75 → 0.56 → −0.42 …) exactly as shown.
- Momentum is heavy-ball form v ← βv + ∇f, θ ← θ − αv with β = 0.9,
  α = 0.01. (The equivalent v ← βv + α∇f convention differs only by rescaling
  α.) "Memory of ~10 steps" is 1/(1−β).
- Adam: m_t = β₁m_(t−1) + (1−β₁)g_t, v_t = β₂v_(t−1) + (1−β₂)g_t²,
  bias correction m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ), update
  θ ← θ − α·m̂/(√v̂ + ε), with β₁ = 0.9, β₂ = 0.999, ε = 1e−8, α = 0.2
  for this toy (α ≈ 1e−3 is shown as the typical default).
- Steps to target = first step with |x| < 0.1 and |y| < 0.05, computed in
  the scene and asserted: **GD 96, momentum 23, Adam 18**. Each α was tuned
  for this toy; that is stated on screen and here — it is not a same-α race.
- Bias-correction numbers are exact: at t = 1, 1−β₁ = 0.1, 1−β₂ = 0.001,
  so without correction the first step is shrunk by √0.001/0.1 ≈ 0.32×;
  with correction m̂₁ = g₁ and v̂₁ = g₁², so the first step is ≈ α·sign(g)
  (0.20 in both coordinates here, despite gradients 3 vs 50, as drawn).
- Traps are qualitative and standard: Adam can generalize worse than tuned
  SGD+momentum; L2-in-Adam is rescaled per parameter, AdamW decouples decay
  (θ ← θ − αλθ − α·m̂/(√v̂+ε) as shown); α still needs tuning.
- No tempo adjustment in the mux: every segment ends before the next starts,
  so all audio is unmodified Kokoro output.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.0 | Title / hook: ravine, GD zigzag preview | Why does gradient descent crawl through a narrow valley, bouncing wall to wall? Momentum rolls through it. Adam gives every parameter its own step size. Here is the race, simulated live. |
| 02 | 12.6 | 12.3 | Ravine f=½(x²+50y²), GD zigzags, 96 steps | Our loss is a ravine: gentle along x, fifty times steeper across y. Gradient descent uses one shared step size, capped by the steep direction, so it zigzags and inches along. |
| 03 | 25.3 | 11.4 | Momentum velocity, heavy ball rolls | Momentum keeps a velocity: ninety percent of the old velocity, plus the new gradient. Parameters move along that velocity, like a heavy ball rolling downhill and building speed. |
| 04 | 37.1 | 11.6 | Race 1: GD 96 vs momentum 23 | Across the valley, gradients flip sign and cancel. Along it, they agree and accumulate. Same ravine, same start: ninety-six steps for gradient descent, twenty-three with momentum. |
| 05 | 49.0 | 11.6 | Adam idea: m + v, gradient-size bars | Adam combines two ideas: a running average of gradients, like momentum, and a running average of squared gradients, so each parameter is scaled by its own typical gradient size. |
| 06 | 61.0 | 12.1 | Formulas, bias correction at t=1 | Formally, m tracks the mean gradient, the first moment. v tracks the mean squared gradient, the second. Both start at zero, so we divide by one minus beta to the t: bias correction. |
| 07 | 73.5 | 14.3 | Update, defaults, first step = α·sign(g) | The update: step size times corrected m, over the square root of corrected v, plus epsilon. Defaults: beta one, zero point nine; beta two, zero point nine nine nine; epsilon, ten to the minus eight. |
| 08 | 88.2 | 10.2 | Race 2: Adam 18 steps | Adam reaches the target box in eighteen steps. Huge y gradients get damped; shallow x gets relatively boosted. That per-parameter scaling is the whole trick. |
| 09 | 99.2 | 13.3 | Traps: generalization, AdamW, tune α | Traps: faster training is not always better generalization; tuned S G D with momentum sometimes wins on test data. Weight decay inside Adam gets rescaled, so Adam W decouples it. |
| 10 | 112.9 | 13.2 | Recap + follow-up: sparse features | Recap: momentum averages gradients over time; Adam also normalizes by gradient size, per parameter. Follow-up: most of your gradients are zero, from sparse features. Why might Adam help? |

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
