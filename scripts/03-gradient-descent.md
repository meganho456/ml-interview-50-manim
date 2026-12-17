# 3. Gradient Descent & Learning Rate — Narration Script & Segment Manifest

Video: `gradient_descent_voiceover.mp4` (96.3s, 1920×1080@30)
Series: ML Interview 50, pilot batch, #3 / 50.
Voice: a generic synthetic English voice (**Kokoro, af_heart**, speed 1.0).
It is **not** Megan's voice and not a clone of it.
Script: 10 segments, written to be spoken. Mixed loudness-normalized to
−16 LUFS integrated with true peak −1.38 dB (ceiling −1.5 dB).
Pronunciation was not verified by ear. Nothing uploaded.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.4 | 5.74 | Title / hook: loss explodes | Why did the loss explode after one change? Gradient descent, and the learning rate that controls it. |
| 02 | 10.2 | 6.55 | Intuition: downhill in fog | Imagine walking downhill in fog. You cannot see the valley, only feel which way the ground slopes under your feet. |
| 03 | 20.5 | 5.95 | Main: ball, tangent, gradient arrow, step opposite | That slope is the gradient. Here it points uphill, so we step the opposite way, down toward the minimum. |
| 04 | 30.1 | 6.93 | Steps shrink near minimum | Near the bottom, the slope flattens, so each step automatically gets smaller. That is gradient descent settling in. |
| 05 | 40.6 | 7.30 | lr too small: crawl | Now, the learning rate sets the step size. Too small, and training crawls: many tiny steps, still far from the minimum. |
| 06 | 48.8 | 6.19 | lr just right: converge | Just right, and every step makes real progress, shrinking naturally as the slope flattens near the bottom. |
| 07 | 56.4 | 6.46 | lr too big: oscillate / diverge | Too big, and the ball overshoots, bouncing higher each time until the loss explodes. That was our opening bug. |
| 08 | 64.3 | 9.66 | Traps: saddle/local min; feature scaling | Two traps. A gradient of zero can mean a saddle point or a local minimum, not the global best. And unscaled features let one direction dominate. |
| 09 | 75.0 | 8.62 | Formula w := w − lr·dL/dw + Python loop | The update is simple: w becomes w minus learning rate times the gradient. In code, that is one line inside the training loop. |
| 10 | 85.2 | 8.62 | Recap + follow-up (momentum/Adam) | Recap: step opposite the gradient, tune the learning rate, and watch the loss curve. Follow-up: how would momentum or Adam change this picture? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` … `10.mp3`, matching the numbers above. Subtitles:
`gradient_descent.srt` (same starts/durations). The voiced final was made
by delaying each segment to its start time, mixing, two-pass
loudness-normalizing (−16 LUFS, true-peak ceiling −1.5 dB), and copying
the rendered video stream unchanged (AAC 160k audio).

Scene source: `gradient_descent.py` (Manim 0.19.1, no LaTeX; LC_MARK
prints segment marks). Thumbnail `gradient_descent_thumbnail.png`
(1280×720) is a real frame (t=62s, three learning-rate panels) with
ML INTERVIEW 50 / 3/50 badges added in PIL. Contact sheet:
`gradient_descent_contact_sheet.jpg`.

## Notes

- Sync is beat-level; on-screen captions carry the exact beat.
- Synthetic-voice disclosure should accompany any published video.
- Review-before-publish only: nothing has been uploaded or published.
