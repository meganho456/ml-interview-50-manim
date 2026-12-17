# ML Interview 50 #2: Precision vs Recall — Narration Script & Segment Manifest

Video: `precision_vs_recall_voiceover.mp4` (107.3s, 1920×1080@30)
Voice: a generic synthetic English voice (**Kokoro, af_heart**, speed 1.0,
en-us). It is **not** Megan's voice and not a clone of it.
Script: 248 words in 10 segments, written to be spoken (numbers and
symbols spelled as they should sound). Mixed loudness-normalized to about
−16 LUFS with true peak at or below −1.1 dB. Pronunciation was not
verified by ear.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.4 | 8.1 | Title / hook: spam filter vs cancer screen | Precision versus recall. A spam filter, or a cancer screen: which error hurts more? That choice decides where you set the threshold. |
| 02 | 9.8 | 8.2 | Intuition: two questions | Precision asks: when the model says positive, how often is it right? Recall asks: of all the real positives, how many did we catch? |
| 03 | 19.4 | 8.5 | Setup: 100 sick + 100 healthy score distributions | Imagine one hundred sick, and one hundred healthy patients, scored by a model. Sick scores sit higher, but the two groups overlap in the middle. |
| 04 | 29.2 | 9.0 | Threshold mid: TP 80, FP 20, FN 20, P = R = 80% | Put the threshold in the middle. We catch eighty of the sick, miss twenty, and falsely flag twenty healthy. Precision and recall are both eighty percent. |
| 05 | 39.5 | 9.7 | Threshold low: TP 95, FP 60, FN 5, P ≈ 61%, R = 95% | Slide the threshold left. Recall jumps to ninety-five percent, but sixty healthy people are flagged too, so precision falls to about sixty-one percent. |
| 06 | 50.4 | 10.4 | Threshold high: TP 50, FP 5, FN 50, P ≈ 91%, R = 50% | Slide it right instead. Only five false alarms remain, and precision rises to about ninety-one percent. But we now miss half the sick: recall, fifty percent. |
| 07 | 62.1 | 11.8 | Formulas P = TP/(TP+FP), R = TP/(TP+FN) | That is the tradeoff. Precision is true positives over all predicted positives. Recall is true positives over all actual positives. One threshold cannot maximize both. |
| 08 | 75.2 | 9.8 | Trap: predict all positive; 10/1000 sick → P = 1%, R = 100% | The trap: predict everyone positive, and recall is a perfect one hundred percent. But if only ten in a thousand are sick, precision collapses to one percent. |
| 09 | 86.3 | 8.9 | F1 harmonic mean; F1 low 75%, mid 80%, high 65% | When you need one number, F one is the harmonic mean of precision and recall. It punishes whichever is low, so a lopsided model cannot hide. |
| 10 | 96.6 | 9.0 | Recap by error cost + next video | So ask which error costs more: false alarms, or misses? Pick the threshold for that cost, and report both numbers. Next: what is overfitting? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` … `10.mp3`, matching the numbers above. The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(−16 LUFS target, true-peak ceiling −1.5 dB in the loudnorm pass), and
copying the rendered video stream unchanged (AAC 160k audio).
Captions: `precision_vs_recall.srt` (one cue per segment, same timings);
on-screen caption bars carry each visual beat.

## Numbers check

Worked example: 100 sick + 100 healthy (illustrative scores, labelled
on screen). Counts are internally consistent at every threshold
(TP + FN = 100, FP + TN = 100):

- Low threshold: TP 95, FP 60, FN 5, TN 40 → P = 95/155 = 61.3%,
  R = 95%, F1 = 74.5% (shown rounded: 61% / 95% / 75%).
- Mid threshold: TP 80, FP 20, FN 20, TN 80 → P = R = F1 = 80%.
- High threshold: TP 50, FP 5, FN 50, TN 95 → P = 50/55 = 90.9%,
  R = 50%, F1 = 64.5% (shown rounded: 91% / 50% / 65%).
- Trap: 10 sick in 1000, predict all positive → P = 10/1000 = 1%,
  R = 10/10 = 100%.

## Regenerating narration later

The numbered segments and this manifest are kept so the narration can be
regenerated with the same (or another) synthetic voice engine if needed:
synthesize each segment above as its own file named `01`, `02`, … `10`,
aiming roughly for the durations above (±1 second is fine), then
loudness-normalize, place each at its start time, and re-mux onto the same
video — the picture does not need to be re-rendered. No voice cloning is
set up or used. Synthetic-voice disclosure should accompany any published
video.

## Notes

- Keep this manifest with the video: it is the single source of truth for
  what is said, when, and which file replaces which segment.
- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- Review-before-publish only: nothing has been uploaded or published.
