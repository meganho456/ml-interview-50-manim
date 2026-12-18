# ML Interview 50 #6 — Overfitting, Underfitting & Regularization (L1 vs L2) — Narration Script & Segment Manifest

Video: `ml06_overfitting_regularization_voiceover.mp4` (130.0s, 1920x1080@30)
Scene: `06-overfitting-regularization.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 285 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.5 dB.
Captions: on-screen caption bar per beat, plus `ml06_overfitting_regularization.srt` (segment-level).
Thumbnail: `ml06_overfitting_regularization_thumbnail.png` (1280x720). Contact sheet: `ml06_overfitting_regularization_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original: 15 points around the true curve
  y = 0.55 + 0.36*sin(2.6x) with fixed noise (sigma 0.07), hardcoded in the scene.
- "Underfit" is the least-squares straight line through those points;
  "just right" is the true smooth curve; "overfit" is the true curve plus a
  narrow Gaussian bump per residual, so it chases every point.
- Train MSE is computed against the 15 points (under 0.016, good 0.004,
  over 0.000). Validation MSE is the dense-grid mean squared distance to the
  true curve plus the noise variance 0.07^2 (under 0.017, good 0.005,
  over 0.007) — an expected-error proxy, not a held-out sample.
- Objective shown: minimize Loss(data) + lambda * Penalty(w);
  L2 penalty lambda * sum(w_i^2), L1 penalty lambda * sum(|w_i|).
  (Some libraries fold a 1/2 or 1/n factor into lambda; the dial logic is unchanged.)
- Ridge weight bars use w = w0/(1+lambda) and lasso bars use soft-thresholding
  sign(w)*max(|w|-lambda, 0); both are exact for an orthonormal design and are
  used here as the clean toy case. At lambda=1.0 and 1.6 the small lasso weights
  are exactly 0.00 on screen.
- Constraint-geometry contours are schematic: the L2 circle solution generally
  has both weights nonzero; the L1 diamond corner on the w1 axis gives w2 = 0.
  "L1 tends to pick one of correlated features, L2 shares" is the standard
  qualitative statement, not a guarantee for every dataset.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.1 | Title / hook: train ~0, test terrible — brilliant or memorizing? | Training error near zero. Test error terrible. Is your model brilliant, or is it just memorizing? Overfitting, underfitting, and regularization: L one versus L two. |
| 02 | 12.1 | 10.8 | Underfit: straight line vs bending pattern, MSE bars | Start too simple. A straight line cannot bend with the real pattern, so it misses on training data and on new data alike. That is underfitting: high bias, too little capacity. |
| 03 | 23.1 | 13.6 | Good fit morphs to overfit: chases noise, swings between points | Now go too flexible. The curve chases every noisy point, so training error collapses. But between points it swings wildly, and on unseen data those swings become large errors. That is overfitting. |
| 04 | 36.8 | 12.3 | Diagnose: both high vs train–val gap; morph back to smooth | Diagnose with the gap. Both errors high means underfit: add capacity or better features. Training low but validation high means overfit: get more data, simplify, or regularize. |
| 05 | 49.9 | 12.4 | Formula: Loss + lambda * Penalty; L2/L1 cards | Regularization adds a price for large weights. Minimize data loss plus lambda times a penalty. Lambda is the dial: zero means no restraint; larger means simpler, smoother models. |
| 06 | 64.1 | 12.2 | Lambda slider: ridge weights shrink, too much underfits | Watch the dial turn. As lambda grows, every weight is pulled toward zero. A little shrinkage often trades a tiny training loss for much better generalization. Too much, and you underfit again. |
| 07 | 77.1 | 11.2 | Geometry: L2 circle vs L1 diamond, correlated features | L two, or ridge, penalizes squared weights. It shrinks everything smoothly, rarely to exactly zero, and spreads weight across correlated features instead of picking just one. |
| 08 | 89.1 | 13.3 | Lasso soft-thresholding: weights hit exactly zero | L one, or lasso, penalizes absolute weights. Its diamond-shaped constraint has corners on the axes, so solutions land there: some weights become exactly zero. That is built-in feature selection. |
| 09 | 103.2 | 13.2 | Traps: scale first; tune lambda on validation; leakage stays | Three traps. Scale features first, or the penalty punishes units, not importance. Tune lambda on validation or cross-validation, never the test set. And regularization cannot fix data leakage. |
| 10 | 117.2 | 11.9 | Recap + follow-up: 1,000 features, 200 rows — L1, L2, or both? | Recap: underfit misses the pattern, overfit memorizes noise, and lambda prices complexity. Follow-up: one thousand features, two hundred rows. L one, L two, or both, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.5 dBTP),
and copying the rendered video stream unchanged (AAC 160k audio).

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
