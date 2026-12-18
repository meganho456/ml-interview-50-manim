# ML Interview 50 #35 — Vanishing / Exploding Gradients — Narration Script & Segment Manifest

Video: `ml35_vanishing_exploding_voiceover.mp4` (122.5s, 1920x1080@30)
Scene: `ml35_vanishing_exploding.py` (Manim 0.19.1, no LaTeX; draft-inspected
at 480p15, contact sheet reviewed and fixed twice, then rendered 1080p30 and
the final contact sheet re-checked)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 273 words in 10 segments, written to be spoken
(numbers spelled as they should sound; "0.8^20" is shown, "zero point eight"
is spoken — the spelled-out numbers are why the word count sits below the
usual ~290 while the runtime is a full 122.5s). Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.4 dB. Pronunciation was not verified
by ear.
Captions: on-screen caption bar per beat, plus
`ml35_vanishing_exploding.srt` (segment-level).
Thumbnail: `ml35_vanishing_exploding_thumbnail.png` (1280x720). Contact sheet:
`ml35_vanishing_exploding_contact_sheet.jpg`.

## Accuracy notes

- Every power is computed in the scene by multiplying step by step: the live
  counter and one-bar-per-layer strip run n = 1..20 for both factors.
  0.8^5 = 0.328, 0.8^10 = 0.107, 0.8^15 = 0.035, 0.8^20 = 0.012 (0.01153);
  1.2^5 = 2.488, 1.2^10 = 6.192, 1.2^15 = 15.4, 1.2^20 = 38.3 (38.34).
  Vanishing bar height is proportional to gradient size; exploding bar
  height is proportional to its square root (labelled on screen) so early
  bars stay visible — printed values are exact either way.
- Sigmoid and derivative are plotted from σ(x) = 1/(1+e^-x) and
  σ′(x) = σ(x)(1−σ(x)), peaking at σ′(0) = 0.25; saturated tails approach 0.
  0.25^10 ≈ 9.5e-07 is computed in-scene and labelled with its assumption
  (weights ≈ 1, every layer at the derivative peak).
- ReLU derivative shown as 0 for x < 0 and 1 for x > 0.
- Initialization variances are Xavier Var(W) = 2/(fan_in + fan_out) and
  He Var(W) = 2/fan_in. Worked example fan_in = fan_out = 256 is computed
  in-scene: Xavier Var = 0.00391, sd = 0.0625; He Var = 0.00781, sd = 0.0884.
- Residual block uses y = x + F(x), so ∂y/∂x = I + ∂F/∂x: the identity term
  is the gradient highway. Normalization panel shows activations rescaled
  toward mean ≈ 0, variance ≈ 1 (illustrative bar heights).
- Clipping: if ‖g‖ > c then g ← g·c/‖g‖, same direction, norm capped at c;
  the clipped arrow endpoint is computed at exactly the threshold radius.
  Trap stated on screen and in narration: clipping cannot fix vanishing,
  because a tiny gradient is already under the threshold and is left
  unchanged — it never amplifies.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.7 | Title / hook: first layers never learn | Your deep network trains, the loss even falls, but the first layers never learn: vanishing gradients. Their mirror image, exploding gradients, can blow training apart. One multiplication explains both. |
| 02 | 13.3 | 12.1 | Chain: product of Jacobians J = W·σ′ | Backpropagation multiplies, layer after layer: a weight matrix, an activation derivative. The gradient reaching layer one is a long product of Jacobians. Products compound, fast. |
| 03 | 25.8 | 9.1 | Vanishing live: 0.8^n bars + counter to 0.012 | At zero point eight per layer: five layers leave zero point three three, ten leave zero point one one, twenty leave zero point zero one two. |
| 04 | 35.3 | 9.9 | Exploding live: 1.2^n bars + counter to 38.3 | At one point two: five layers give two point five, ten give six point two, twenty give thirty-eight point three. Updates explode; training diverges. |
| 05 | 45.5 | 11.7 | Sigmoid σ′ max 0.25, saturation, 0.25^10 | Sigmoid made this brutal: its derivative peaks at zero point two five, and saturated units have derivatives near zero. Ten layers at that peak shrink a gradient below one millionth. |
| 06 | 57.6 | 12.4 | Fix 1+2: ReLU derivative 1, variance preserved | Fix one: ReLU-family activations. For positive inputs, ReLU's derivative is one, so gradients pass through unshrunk. Fix two: initialize so each layer preserves variance. |
| 07 | 70.4 | 10.4 | Xavier 2/(fan_in+fan_out) vs He 2/fan_in | Xavier sets weight variance to two over fan-in plus fan-out, suiting tanh and sigmoid. He uses two over fan-in, because ReLU switches off about half its units. |
| 08 | 81.2 | 11.9 | Fix 3+4: residual highway, normalization | Fix three: residual connections — the identity shortcut is a gradient highway straight back. Fix four: batch or layer normalization keeps activations and gradients at a healthy scale. |
| 09 | 93.6 | 12.5 | Clipping caps norm; trap: cannot fix vanishing | For exploding gradients, clip the global norm: past a threshold, rescale the gradient down, keeping its direction. Trap: clipping cannot fix vanishing; it never amplifies a tiny signal. |
| 10 | 106.5 | 16.0 | Recap + follow-up: 50-layer sigmoid, which fix? | Recap: long products shrink or explode. Fight vanishing with ReLU, careful initialization, residuals, and normalization; clip only for exploding. Follow-up: your fifty-layer sigmoid network will not train. Which fix first, and why? |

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
