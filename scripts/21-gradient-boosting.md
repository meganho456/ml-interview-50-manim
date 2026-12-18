# ML Interview 50 #21 — Gradient Boosting & XGBoost Intuition — Narration Script & Segment Manifest

Video: `ml21_gradient_boosting_voiceover.mp4` (127.9s, 1920x1080@30)
Scene: `ml21_gradient_boosting.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15, then rendered 1080p30; final contact sheet re-inspected after fixes)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 287 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.4 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml21_gradient_boosting.srt` (segment-level).
Thumbnail: `ml21_gradient_boosting_thumbnail.png` (1280x720). Contact sheet: `ml21_gradient_boosting_contact_sheet.jpg`.

## Accuracy notes

- All curves are computed in the scene file from an original toy dataset:
  24 train / 24 validation points around y = 0.55 + 0.35*sin(2.4x) + 0.12x
  with fixed noise (sigma 0.07), hardcoded in the scene.
- Boosting is a real implementation, not a drawing: depth-2 regression trees
  (exhaustive split search, min leaf 3) fit residuals sequentially with
  shrinkage eta. Main animation (eta = 0.3): train MSE 0.1197 (flat mean) →
  0.0611 (1 tree) → 0.0323 (2) → 0.0174 (3) → 0.0046 (6) → 0.0021 (12).
  Residual stems are point-minus-prediction at each stage.
- Eta curves are computed runs on the same data (depth-2, 50 trees, log MSE):
  eta = 1.0 / 0.3 / 0.1. "Halve eta, roughly double the trees" is the standard
  rule of thumb, stated as approximate on screen.
- Residual = negative gradient is exact for loss ½(y−F)²; the scene notes
  other losses fit the negative gradient instead. (Libraries differ by
  constant factors, e.g. MSE vs ½·MSE; direction is unchanged.)
- XGBoost objective shown is the standard second-order Taylor approximation
  Obj ≈ Σ[gᵢf(xᵢ) + ½hᵢf(xᵢ)²] + Ω(f). Leaf weight w* = −G/(H+λ) with
  G = −12, H = 8, λ = 2 gives exactly 1.20 (λ = 0 would give 1.50).
- Split-gain example is exact arithmetic: G_L = −10, H_L = 4, G_R = 6,
  H_R = 4, λ = 2 → gain before γ = ½[100/6 + 36/6 − 16/10] = 10.53;
  γ = 2 keeps the split (8.53 > 0), γ = 12 prunes it (−1.47 < 0).
- Subsampling grid (subsample = 0.7 rows, colsample = 0.7 columns) is
  illustrative of the mechanism, not a fitted run.
- Early-stopping curve is a computed aggressive run (depth 3, eta = 1.0,
  60 trees) on the toy data, plotted on a zoomed MSE axis (labelled):
  validation MSE minimum 0.0054 at tree 8, rising to 0.0061 by tree 60 while
  train MSE keeps falling to 0.0011. The rise is small because 1-D depth-3
  trees cannot overfit this smooth toy data dramatically; the shape and the
  early-stopping point are real, not exaggerated.
- Bagging-vs-boosting variance/bias summary is the standard qualitative
  statement, not a guarantee for every dataset.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.3 | Title / hook: weak trees fixing mistakes, flat mean morphs to 12-tree sum | One shallow tree is a weak, blocky guess. But hundreds of them, each fixing the last one's mistakes, become gradient boosting, and X G Boost is its famous, regularized form. |
| 02 | 12.4 | 12.3 | The loop: F0 = mean, residuals, F ← F + η·h; residual = negative gradient | Start with a constant, often the mean. Then repeat: compute residuals, actual minus predicted, and fit a small tree to those residuals. For squared error, residuals are the negative gradient. |
| 03 | 25.5 | 10.9 | Animated iterations 0→1→2→3→6→12 trees, residual stems, MSE counter | Watch it learn. Each tree adds a small step function, residuals shrink, and training M S E falls. No single tree is smart; the sum gradually traces the pattern. |
| 04 | 37.3 | 12.1 | Shrinkage: computed log-MSE curves for η = 1.0 / 0.3 / 0.1 vs trees | The learning rate, eta, shrinks every tree's contribution. Small eta learns slowly and usually generalizes better, but needs more trees. Tune eta and number of trees together, never alone. |
| 05 | 50.3 | 13.6 | Stochastic boosting: row subsample + column subsample grid, trees 1–3 | Add randomness for robustness: subsample rows for each tree, and subsample columns when choosing splits. Like bagging's randomness, this decorrelates trees and fights overfitting: stochastic gradient boosting. |
| 06 | 64.7 | 10.8 | XGBoost second-order objective; leaf weight w* = −G/(H+λ) = 1.20 | X G Boost goes further: it approximates the loss with both gradient and curvature, the Hessian. Each leaf gets an optimal weight: minus G over H plus lambda. |
| 07 | 76.4 | 10.9 | λ shrinks leaves, γ tolls splits: gain 10.53, γ=2 keep vs γ=12 prune | Lambda shrinks leaf weights, like ridge. Gamma charges a toll for every split: if a split's gain does not beat gamma, prune it. Regularization is built into tree building. |
| 08 | 88.2 | 14.4 | Bagging (parallel, average, variance ↓) vs boosting (sequential, sum, bias ↓) | Contrast bagging: random forest trees train in parallel, independently, mostly cutting variance. Boosting trees train sequentially, each correcting its predecessors, mostly cutting bias, so errors can also compound. |
| 09 | 103.4 | 11.8 | Trap: train MSE falls, validation turns up; early stop at tree 8 | The trap: keep boosting and training error keeps falling while validation error turns upward. Use early stopping on validation, shallow trees, and shrinkage. More trees is not always better. |
| 10 | 116.0 | 11.0 | Recap + follow-up: halve η, trees needed? | Recap: fit residuals sequentially, shrink each step, subsample, regularize, and stop early. Follow-up: if you halve the learning rate, what happens to the trees you need, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.4 dBTP),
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
