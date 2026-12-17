# ML Interview 50 — #4 Train / Validation / Test Split & Data Leakage — Narration Script & Segment Manifest

Video: `ml04_train_val_test_leakage_voiceover.mp4` (109.0s, 1920×1080@30)
Voice: a generic synthetic English voice (**Kokoro, af_heart**). It is
**not** Megan's voice and not a clone of it.
Script: 203 words in 10 segments, written to be spoken (numbers spelled
as they should sound). Mixed loudness-normalized to −16.1 LUFS integrated
with true peak −1.48 dBTP (verified on the final file). Pronunciation was
not verified by ear.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.4 | 7.9 | Hook: offline 98% vs production disaster | Train, validation, test, and data leakage. Offline, ninety-eight percent accuracy. In production, a disaster. Why? |
| 02 | 11.7 | 7.6 | Dataset bar splits 70/15/15 | Start with one dataset. Split it before you fit anything: roughly seventy percent train, fifteen validation, fifteen test. |
| 03 | 23.2 | 8.1 | Roles; test locked (lock icon) | Train fits the model. Validation tunes choices and picks the winner. Test is the final exam, locked away until the end. |
| 04 | 36.1 | 7.4 | Leakage: scaler fit on all data | Leakage is when training secretly sees the future. Fit a scaler on all the data, and test statistics leak into training. |
| 05 | 46.4 | 8.0 | Future feature sneaks into training row | Or sneak in a future feature, like refunded within thirty days. At prediction time, that information simply does not exist yet. |
| 06 | 56.3 | 8.4 | Inflated 98% collapses to 61% unseen | So the offline score inflates to ninety-eight. On truly unseen data, it collapses. The model learned the answer key, not the pattern. |
| 07 | 67.1 | 8.7 | Duplicate customer across train/test | Duplicates leak too. The same customer in train and test lets the model memorize, not generalize. Split by group when rows repeat. |
| 08 | 77.3 | 8.4 | Traps: tuning on test; time-series split by time | Two traps: tuning on the test set is leakage, however small. And for time series, split by time, never shuffle the future into the past. |
| 09 | 86.8 | 7.2 | sklearn: split first, Pipeline scaler | In scikit-learn, split first, then put preprocessing inside a Pipeline, so the scaler is fit on training data only. |
| 10 | 97.6 | 7.2 | Recap + interviewer follow-up | Remember: split first, fit on train only, touch test once. Follow-up: how would you split grouped or time-based data? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` … `10.mp3`, matching the numbers above (regenerate with
`synth_narration.py`). The voiced final was made by delaying each segment
to its start time, mixing, two-pass loudness-normalizing (−16 LUFS target,
true-peak ceiling −1.5 dB), and copying the rendered video stream
unchanged (AAC 160k audio). Subtitles: `ml04_train_val_test_leakage.srt`
(same timings/text). Thumbnail: `ml04_thumbnail.png` (1280×720).
Contact sheet: `ml04_contact_sheet.jpg`.

## Notes

- Scene: `ml04_train_val_test_leakage.py` (Manim; draft `-qm`, final
  `-qh --frame_rate 30`; `LC_MARK=1` prints segment start marks).
  Palette/caption/header/title-card adapted from the LeetCode 75 pipeline.
- Draft contact sheet was inspected; two fixes applied before the final
  render (split-bar transition ghosting, duplicate-row label overflow).
- Sync is beat-level; on-screen captions carry the exact beat.
- Synthetic-voice disclosure should accompany any published video.
- Review-before-publish only: nothing has been uploaded or published.
