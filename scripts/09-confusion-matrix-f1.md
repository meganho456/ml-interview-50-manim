# ML Interview 50 #9 — Confusion Matrix, Accuracy & F1 — Narration Script & Segment Manifest

Video: `ml09_confusion_matrix_f1_voiceover.mp4` (123.5s, 1920x1080@30)
Scene: `09-confusion-matrix-f1.py` (Manim, no LaTeX; draft-inspected at 720p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 264 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.4 dB.
Captions: on-screen caption bar per beat, plus `ml09_confusion_matrix_f1.srt` (segment-level).
Thumbnail: `ml09_confusion_matrix_f1_thumbnail.png` (1280x720, "ML INTERVIEW 50", 9/50).
Contact sheet: `ml09_confusion_matrix_f1_contact_sheet.jpg`.

## Accuracy notes (all arithmetic verified)

- Main example, 200 cases (50 actual positive, 150 actual negative):
  TP=40, FN=10, FP=15, TN=135. Cases stream into the cells in three batches
  (cumulative TP/FN/FP/TN: 12/3/4/41 → 26/6/9/79 → 40/10/15/135;
  batch sizes 60+60+80=200), with the on-screen counts updating each batch.
- Accuracy = (TP+TN)/200 = 175/200 = 0.875 (87.5%), diagonal cells highlighted.
- Precision = TP/(TP+FP) = 40/55 = 0.7272… ≈ 0.73, predicted-positive column highlighted.
- Recall = TP/(TP+FN) = 40/50 = 0.80, actual-positive row highlighted.
- F1 = 2PR/(P+R) ≈ 0.76; exactly 2TP/(2TP+FP+FN) = 80/105 = 0.7619….
  (Using rounded P=0.73, R=0.80 on screen: 2(0.73)(0.80)/1.53 = 0.763, also 0.76.)
- Harmonic-mean example: P=1.0, R=0.1 → F1 = 2(0.1)/1.1 = 0.1818… ≈ 0.18,
  while the arithmetic mean is 0.55.
- Minority trap: 1,000 cases, 10 positive (1%), predict all negative →
  TP=0, FN=10, FP=0, TN=990, accuracy 990/1000 = 99%, recall 0
  (precision is undefined, 0/0; F1 = 0 under the usual zero-division rule).
- F1 ignores TN: raising TN 135 → 10,000 with TP/FP/FN fixed leaves F1 = 0.76
  unchanged (accuracy would rise to 10040/10065 ≈ 99.8%).
- Threshold dependence: lowering the threshold trades FN for FP and vice versa;
  every metric shown is at one chosen threshold.
- sklearn `confusion_matrix` layout for labels [0, 1] is [[TN, FP], [FN, TP]]
  = [[135, 15], [10, 40]] here; `accuracy_score` = 0.875.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.3 | 9.0 | Title / hook: 99% accurate, catches 0/10 | Ninety-nine percent accurate, and it catches absolutely nothing. How is that possible? The confusion matrix shows exactly where the mistakes hide. |
| 02 | 11.0 | 10.0 | Rows actual, columns predicted; cases stream in, batch 1 counts 12/3/4/41 | Rows are the actual label; columns are the prediction. Cases stream into four cells: true positive, false positive, false negative, and true negative. |
| 03 | 22.1 | 15.1 | Stream finishes 40/10/15/135; accuracy = diagonal 175/200 = 87.5% | Two hundred cases later: forty true positives, ten false negatives, fifteen false positives, one hundred thirty-five true negatives. Accuracy is the diagonal, one seventy-five over two hundred: eighty-seven point five percent. |
| 04 | 38.2 | 8.4 | Precision = 40/55 ≈ 0.73, predicted-+ column highlighted | Precision asks: when the model says positive, how often is it right? Forty over forty plus fifteen, about zero point seven three. |
| 05 | 47.7 | 7.8 | Recall = 40/50 = 0.80, actual-+ row highlighted | Recall asks the opposite: of the fifty real positives, how many did we catch? Forty over fifty, zero point eight zero. |
| 06 | 56.6 | 8.6 | F1 = 2PR/(P+R) ≈ 0.76; TN not in the formula | Eff one is the harmonic mean of precision and recall: two P R over P plus R. Here, about zero point seven six. |
| 07 | 66.3 | 11.6 | Harmonic penalty: P=1.0, R=0.1 → mean 0.55 vs F1 0.18 (bars) | Why harmonic? Precision one, recall zero point one: the plain average is zero point five five, but eff one is only zero point one eight. Imbalance gets punished. |
| 08 | 79.6 | 16.4 | Traps: accuracy hides minority; F1 ignores TN; threshold-dependent (moving marker) | Three traps. Accuracy hides rare positives: predict all negative when positives are one percent, and you score ninety-nine percent while catching nothing. Eff one ignores true negatives entirely. And every number here depends on the chosen threshold. |
| 09 | 97.7 | 9.7 | sklearn snippet + [[TN,FP],[FN,TP]] layout warning | In scikit-learn, confusion matrix, accuracy score, and classification report give you all of it in a few lines. Check the label order before reading the cells. |
| 10 | 109.2 | 12.1 | Recap + follow-up: FN costs 10× FP, which metric and why? | Recap: read the four cells first, then pick the metric that matches the cost of each error. Follow-up: false negatives cost ten times false positives. Which metric do you optimize, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files already present). The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB; measured -16.1 LUFS, TP -1.4 dB),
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
- Draft inspection caught and fixed a ghost total-label persisting past the
  matrix scenes and overlapping code lines before the final render.
- Review-before-publish only: nothing has been uploaded or published.
