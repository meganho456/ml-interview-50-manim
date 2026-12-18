# ML Interview 50 #13 — Calibration: Predicted Probability vs Reality — Narration Script & Segment Manifest

Video: `ml13_calibration_voiceover.mp4` (128.6s, 1920x1080@30)
Scene: `13-calibration.py` (Manim, no LaTeX; draft-inspected at 480p15, fixes
applied, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 285 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
measured -16.1 LUFS, true peak -1.3 dB.
Captions: on-screen caption bar per beat, plus `ml13_calibration.srt` (segment-level).
Thumbnail: `ml13_calibration_thumbnail.png` (1280x720, 13/50).
Contact sheet: `ml13_calibration_contact_sheet.jpg`.

## Accuracy notes

- Illustrative equal-size bins (n = 100 each): mean predictions
  0.10 / 0.30 / 0.50 / 0.70 / 0.90 with observed positive rates
  0.40 / 0.45 / 0.50 / 0.55 / 0.60, i.e. observed = 0.5 + 0.25·(predicted − 0.5).
  The flattened reliability curve is the signature of overconfidence:
  above the diagonal at low p (happens more than promised), below it at
  high p (happens less).
- ECE for these bins = mean |observed − predicted| (equal weights)
  = (0.30 + 0.15 + 0 + 0.15 + 0.30) / 5 = 0.18.
- Discrimination (AUC) measures ranking only. A strictly increasing remap
  preserves every pairwise ordering, so AUC is exactly unchanged;
  isotonic regression is non-decreasing and stepwise, so it can in
  principle introduce ties (a negligible AUC effect in practice).
- Platt scaling fits logistic regression on the score: p_cal = σ(a·s + b),
  two parameters. The curve drawn is σ(0.18·logit(p)), which maps
  0.90 → ≈0.60 and 0.10 → ≈0.40, matching the illustrative bins.
- Isotonic regression learns any non-decreasing stepwise map; more
  flexible, needs more calibration data, can overfit small samples.
- Calibrators must be fit on held-out predictions (or via cross-validation),
  never on the training predictions the model memorized; distribution
  shift after deployment can break calibration.
- Brier score = mean((p − y)²), lower is better; it rewards calibration
  and sharpness/discrimination together, so it is not a pure calibration
  measure. ECE is binning-dependent.
- Code shown: `CalibratedClassifierCV(model, method="isotonic", cv=5)`;
  `method="sigmoid"` is Platt scaling in sklearn.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.3 | 10.3 | Title / hook: says 90%, happens 60% | Your model says ninety percent. Trust it? If only sixty of a hundred such cases happen, ranking may be fine, but the probability is lying. That is calibration. |
| 02 | 11.7 | 13.7 | Definition: P(y=1 \| p=0.70) ≈ 0.70, diagonal | A model is calibrated when stated probability matches reality. Among cases predicted near seventy percent, about seventy percent should be positive. Plot observed against predicted: perfection is the diagonal. |
| 03 | 25.9 | 10.7 | Binning: mean pred vs observed per bin | To measure it, bin the predictions. Each bin gives a mean predicted probability and the fraction truly positive. Those pairs become points on a reliability diagram. |
| 04 | 37.0 | 11.5 | Overconfident flattened curve | This curve flattens toward one half. Low predictions happen more than promised; high predictions, less. The model is overconfident, pushing probabilities too close to zero and one. |
| 05 | 49.6 | 13.4 | Discrimination/AUC vs calibration; monotonic remap | Discrimination is different: do positives outrank negatives? That is A U C. Calibration asks whether the number means what it says. A strictly increasing remap preserves ranking, so A U C is unchanged. |
| 06 | 64.0 | 10.9 | Platt scaling sigmoid, 2 params | Fix one: Platt scaling. Fit logistic regression on the model score, a sigmoid with two learned parameters. Smooth and parametric, it suits limited calibration data. |
| 07 | 75.3 | 11.4 | Isotonic stepwise map | Fix two: isotonic regression, any non-decreasing stepwise map from score to observed frequency. More flexible for strange curves, but it needs more data and can overfit. |
| 08 | 87.7 | 13.0 | Trap: held-out/CV, shift | The trap is the fitting data. Never calibrate on training predictions the model memorized; they look artificially certain. Use held-out data or cross-validation. Distribution shift can still break it later. |
| 09 | 101.8 | 11.3 | ECE, Brier, CalibratedClassifierCV code | Check with expected calibration error, the size-weighted bin gap, and the Brier score, mean squared probability error. In code, use a calibrated classifier with cross-validation. |
| 10 | 114.1 | 13.1 | Recap + follow-up | Recap: bin, compare promised with observed, recalibrate without changing ranking. Follow-up: A U C is zero point nine five, but ninety means sixty. What do you fit, on what data, and how do you prove it? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above. The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB), and copying the rendered video
stream unchanged (AAC 160k audio).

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
