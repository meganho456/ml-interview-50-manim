# ML Interview 50 #11 — Cross-Validation (K-Fold, Stratified, Time-Series) — Narration Script & Segment Manifest

Video: `ml11_cross_validation_voiceover.mp4` (111.5s, 1920x1080@30)
Scene: `11-cross-validation.py` (Manim, no LaTeX; draft-inspected at 720p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 250 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
about -16 LUFS with true peak at or below -1.1 dB.
Captions: on-screen caption bar per beat, plus `ml11_cross_validation.srt` (segment-level).
Thumbnail: `ml11_cross_validation_thumbnail.png` (1280x720, 11/50).
Contact sheet: `ml11_cross_validation_contact_sheet.jpg`.

## Accuracy notes

- Fold scores shown: 0.91, 0.88, 0.90, 0.84, 0.89. Mean = 0.884 exactly;
  population std = 0.0242 (shown 0.024), matching numpy/sklearn `.std()`
  default (ddof=0) in the code segment. Both computed in the scene code.
- K-fold: each fold validates exactly once, so every example is tested once.
  Recap card notes K = 5 or 10 as the usual choices.
- Stratified folds preserve the overall class ratio approximately; the
  visual is exact (2 of 20 positive = 10% in every fold, matching the
  90/10 overall bar).
- Time-series split: expanding window — train only on the past, validate
  on the next block; never train on the future (that leaks information
  unavailable at prediction time).
- Preprocessing (scaler/imputer) must be fit on training folds only;
  a sklearn Pipeline makes cross_val_score refit it inside each fold.
- Tuning on the same CV scores optimistically biases the estimate;
  nested CV (inner loop tunes, outer loop evaluates the whole procedure)
  or an untouched held-out test set avoids that.
- Grouped data (e.g. repeated visits per patient): GroupKFold keeps each
  group in a single fold so validation patients are unseen.
- Code: Pipeline(StandardScaler, LogisticRegression) + StratifiedKFold
  (n_splits=5, shuffle=True, random_state=0) + cross_val_score
  scoring="roc_auc"; swap in TimeSeriesSplit / GroupKFold as needed.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 8.9 | Title / hook: 91% on one split — skill or luck? Validation block rotates | Ninety-one percent on one validation split. Good model, or just lucky? Cross-validation tests on several different slices of your data. |
| 02 | 10.2 | 10.9 | Mechanism: K=5 folds, train 4 / validate 1, rotate; each example tested once | Split the data into K folds, say five. Train on four, validate on the fifth, then rotate, so each fold validates once and every example is tested exactly once. |
| 03 | 22.2 | 10.6 | Scores: five fold scores, mean 0.884, std 0.024, range 0.84-0.91 | Five rounds give five scores. Report the mean and the spread: a mean of zero point eight eight four, with scores down to zero point eight four, is a noisy estimate. |
| 04 | 34.0 | 11.0 | Stratified: each fold keeps 90/10 class ratio (2/20 positive) | For classification, use stratified folds, so each fold keeps the full data's class ratio. With ten percent positives, a careless random fold might contain almost none. |
| 05 | 46.2 | 9.7 | Time-series: expanding window, train past / validate next, no future leak | Time series breaks the shuffle. Train on the past, validate on the next chunk, and expand the window forward. Training on the future leaks tomorrow's information. |
| 06 | 57.0 | 10.6 | Trap: preprocessing fit on all data leaks; Pipeline refits inside fold | The classic trap: fitting a scaler or imputer on all the data first leaks validation information. Refit preprocessing inside each training fold, using a pipeline. |
| 07 | 68.8 | 10.1 | Trap: tuning on same CV scores; nested CV inner tune / outer judge | Tuning on the same scores overfits the estimate. Use nested cross-validation: an inner loop picks hyperparameters, an outer loop judges the whole procedure. |
| 08 | 80.0 | 9.3 | Trap: grouped rows (patient visits); GroupKFold keeps patient in one fold | Watch for groups. Random folds can put one patient's visits on both sides, inflating the score. Group K-fold keeps each patient in a single fold. |
| 09 | 90.5 | 10.3 | sklearn code: Pipeline + StratifiedKFold + cross_val_score; splitter swaps | In scikit-learn: a pipeline plus cross-val-score with a stratified splitter. Swap in time-series split for ordered data, or group K-fold for shared identities. |
| 10 | 101.9 | 9.5 | Recap + follow-up: patient visits over time — which splitter, why? | Recap: rotate the fold, average the scores, match the splitter, pipeline inside. Follow-up: repeated patient visits over time: which splitter, and why? |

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
