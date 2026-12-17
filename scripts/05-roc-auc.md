# ML Interview 50 #5 — ROC Curve & AUC — Narration Script & Segment Manifest

Video: `ml05_roc_auc_voiceover.mp4` (124.0s, 1920x1080@30)
Scene: `ml05_roc_auc.py` (Manim, no LaTeX; draft-inspected at 720p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 300 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
about -16 LUFS with true peak at or below -1.1 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml05_roc_auc.srt` (segment-level).
Thumbnail: `ml05_roc_auc_thumbnail.png` (1280x720). Contact sheet: `ml05_roc_auc_contact_sheet.jpg`.

## Accuracy notes

- Score distributions are truncated normals on [0, 1]: negatives mu=0.36,
  positives mu=0.634, sigma=0.15 both — chosen so the exact AUC is 0.900.
  Every (FPR, TPR) point, the traced curve and the shaded area are computed
  from those distributions in the scene code, not drawn freehand
  (e.g. at t=0.50, FPR=0.18 and TPR=0.81; at t=0, FPR=TPR=1).
- TPR = TP/(TP+FN); FPR = FP/(FP+TN).
- AUC = P(score_pos > score_neg) + 0.5 * P(tie) (Mann-Whitney form; the
  tie term matters for discrete scores).
- 1.0 = perfect separation, 0.5 = chance (the diagonal); below 0.5 means
  the scores rank backwards and flipping them beats chance.
- Trap example arithmetic: 10,000 cases, 100 positives, TPR 0.90 gives
  90 TP; FPR 0.05 on 9,900 negatives gives 495 FP; precision 90/585 = 15%.
- Calibration example (predicted 0.90, observed 60%) is illustrative.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 7.9 | Title / hook: AUC 0.9 — what does that actually mean? | A U C equals zero point nine. What does that actually mean? This is the R O C curve, and the answer is a probability. |
| 02 | 9.6 | 12.2 | Setup: score + threshold; negatives left, positives right, overlap | A classifier gives each case a score. Choose a threshold: above it, predict positive; below it, negative. Actual negatives cluster left, actual positives right, but the two groups overlap. |
| 03 | 22.6 | 12.9 | Formulas: TPR = TP/(TP+FN), FPR = FP/(FP+TN); flagged tails | At each threshold, the true positive rate is true positives over all actual positives. The false positive rate is false positives over all actual negatives: catches versus false alarms. |
| 04 | 36.2 | 9.8 | Sweep start: threshold high, both rates near zero (bottom-left) | Now sweep the threshold from high to low. At first almost nothing is flagged, so both rates are near zero, at the bottom-left corner of the R O C plot. |
| 05 | 46.9 | 10.8 | Sweep: lowering t traces (FPR, TPR) points live | Lower it, and more positives are caught, but more negatives slip through too. Each threshold gives one point, false positive rate across and true positive rate up, tracing the curve. |
| 06 | 58.5 | 11.4 | Diagonal = random; bow top-left; flag-all = top-right (1,1) | The diagonal is random guessing. A useful model bows toward the top-left: high true positive rate, low false positive rate. Flag everything, and you reach the top-right corner. |
| 07 | 70.7 | 11.8 | Area: AUC ≈ 0.90; 1.0 perfect, 0.5 chance | A U C is the area under that curve, across every threshold. Here it is about zero point nine zero. One means perfect separation; zero point five means no better than chance. |
| 08 | 83.8 | 11.0 | Interpretation: P(pos outscores neg) + ½ P(tie) | Say it this way in an interview: pick one random positive and one random negative. The probability the positive scores higher, with ties counting one half, is the A U C. |
| 09 | 96.2 | 13.3 | Traps: calibration invisible; rare positives -> precision/PR curve | Two traps. A U C ignores calibration: scores can rank well yet be wrong as probabilities. And when positives are rare, it can look strong while precision is poor, so check the precision-recall curve too. |
| 10 | 111.0 | 11.3 | Recap + follow-up: 1-in-1,000 positives, which curve and why? | Recap: sweep the threshold, plot true positive rate against false positive rate, and read the area. Follow-up: if positives are one in a thousand, which curve would you trust, and why? |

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
