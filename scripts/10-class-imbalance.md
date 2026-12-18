# ML Interview 50 #10 — Class Imbalance: Why Accuracy Lies — Narration Script & Segment Manifest

Video: `ml10_class_imbalance_voiceover.mp4` (129.0s, 1920x1080@30)
Scene: `10-class-imbalance.py` (Manim, no LaTeX; draft-inspected at 720p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 288 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
about -16 LUFS (measured -16.3 LUFS, true peak -1.49 dB).
Captions: on-screen caption bar per beat, plus `ml10_class_imbalance.srt` (segment-level).
Thumbnail: `ml10_class_imbalance_thumbnail.png` (1280x720, badge 10/50).
Contact sheet: `ml10_class_imbalance_contact_sheet.jpg`.

## Accuracy notes (all arithmetic verified)

- Setup: 1,000 transactions, 10 fraud (1%), 990 legitimate. The dot grid is
  exactly 50x20 = 1,000 dots with exactly 10 red.
- Predict-all-legitimate: TP=0, FP=0, FN=10, TN=990.
  Accuracy 990/1,000 = 99%; recall 0/10 = 0; precision undefined (0/0, the
  model never alerts); F1 = 0.
- Majority baseline = 990/1,000 = 99% — accuracy must be compared to this.
- Useful model: TP=8, FN=2, FP=20, TN=970.
  Accuracy 978/1,000 = 97.8% (lower!); precision 8/28 = 28.6%;
  recall 8/10 = 80%; F1 = 16/38 ≈ 42%.
- Balanced class weights: w_fraud = 1000/(2·10) = 50;
  w_legit = 1000/(2·990) ≈ 0.51; ratio 99:1.
- Oversampling fraud 10 → 990 copies; undersampling legitimate 990 → 10.
  SMOTE interpolates synthetic minority points between neighbours — caution:
  duplicated/invented fraud can overfit and may not resemble real fraud.
- PR-curve chance baseline = prevalence = 10/1,000 = 0.01 (vs ROC baseline 0.5).
  The PR curve shape and score-distribution humps are illustrative; the counts
  labelled at t = 0.20 (TP 8/10, FP 20) are the useful-model counts above.
- Trap: resampling before the split leaks copies/synthetic neighbours into the
  test set. Resample inside training only (inside every CV fold); keep the test
  set at real-world prevalence, untouched.
- Code: StratifiedKFold, HistGradientBoostingClassifier(class_weight='balanced'),
  average_precision_score (PR-AUC). Recall = TP/(TP+FN); precision = TP/(TP+FP).

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 10.9 | Title / hook: 99% accuracy, zero fraud caught | Ninety-nine percent accuracy, and it catches zero fraud. How? When fraud is one percent of transactions, accuracy rewards doing nothing. This is class imbalance. |
| 02 | 12.0 | 10.2 | Setup: 1,000 dots, 10 red fraud, 990 legitimate | Here are one thousand transactions. Ten are fraud, shown in red, and nine hundred ninety are legitimate. The positive class is rare, so it barely moves the average. |
| 03 | 22.5 | 14.8 | Predict-all-negative sweep; metrics collapse (recall 0, precision undefined, F1 0) | Predict legitimate every time. You are right nine hundred ninety times: ninety-nine percent accuracy. But true positives are zero, so recall is zero, precision is undefined, and F one is zero. The model is useless. |
| 04 | 38.2 | 14.0 | Majority baseline 99% vs useful model 97.8% (TP8 FP20) | Ninety-nine percent is just the majority baseline: nine ninety over one thousand. A useful model might catch eight of ten frauds, flag twenty good transactions, and score only ninety-seven point eight percent accuracy. |
| 05 | 53.0 | 11.2 | Fix 1: move threshold 0.50 → 0.20, cost trade-off on validation | First fix: move the decision threshold. Lower it to trade more false alarms for higher recall, then choose the point from business costs on validation data, not by accuracy. |
| 06 | 65.0 | 13.7 | Fix 2: class weights (50 vs 0.51), resampling, SMOTE caution | Second, make errors on fraud count more. Class weights, oversampling, or undersampling rebalance training. S M O T E creates synthetic minority points, but duplicated or invented fraud can overfit. |
| 07 | 79.6 | 12.1 | Fix 3: PR-AUC, chance baseline = prevalence 0.01 | Third, measure ranking where it matters. Precision-recall area focuses on the rare positives; its chance baseline is the prevalence, here zero point zero one, not zero point five. |
| 08 | 92.5 | 12.5 | Trap: resample only inside training, never test; test stays real 1% | The trap: resample only inside training, after splitting. Resampling before the split leaks copies into the test set and inflates scores. Keep the test set at real-world prevalence, untouched. |
| 09 | 105.9 | 11.8 | Formula/code: stratified, class_weight balanced, average precision | In code: stratified splits, class weight balanced, and average precision for ranking. Report the confusion matrix, precision, and recall at the chosen threshold, not accuracy alone. |
| 10 | 118.5 | 10.4 | Recap + follow-up: missed fraud = 50 false alarms, threshold? | Recap: beat the majority baseline on recall and precision, not accuracy. Follow-up: if a missed fraud costs fifty false alarms, where do you set the threshold? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above. The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB), and copying the rendered video
stream unchanged (AAC 160k, 48 kHz audio).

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
