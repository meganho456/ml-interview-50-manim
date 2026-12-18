# ML Interview 50 #12 — Precision–Recall Curve & Average Precision — Narration Script & Segment Manifest

Video: `ml12_pr_curve_ap_voiceover.mp4` (128.5s, 1920x1080@30)
Scene: `12-pr-curve-ap.py` (Manim, no LaTeX; draft-inspected at 720p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 303 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.1 LUFS measured, true peak -1.5 dB.
Captions: on-screen caption bar per beat, plus `ml12_pr_curve_ap.srt` (segment-level).
Thumbnail: `ml12_pr_curve_ap_thumbnail.png` (1280x720, 12/50). Contact sheet:
`ml12_pr_curve_ap_contact_sheet.jpg`.

## Accuracy notes

- Synthetic ranked list, computed in the scene code (with asserts): 50 scored
  cases sorted by descending score, 5 positive / 45 negative, positives at
  ranks 1, 3, 6, 11, 19. Prevalence (random-ranking baseline precision)
  = 5/50 = **0.10**, not 0.50.
- Every (recall, precision) point and the traced curve come from those labels:
  e.g. rank 6 → P = 3/6 = 0.50, R = 3/5 = 0.60; rank 19 (last positive) →
  P = 5/19 = 0.26, R = 1.00; flagging all 50 → P = 0.10, R = 1.00.
- **AP = 0.559 → 0.56**: step-wise weighted sum
  AP = Σ ΔRₙ·Pₙ = 0.20 × (1.00 + 0.67 + 0.50 + 0.36 + 0.26), precisions at
  the five positive ranks (1, 2/3, 1/2, 4/11, 5/19). The shaded steps in the
  video are exactly those five terms.
- **ROC AUC = 0.889 → 0.89** on the same ranking (Mann–Whitney: 200 of 225
  positive–negative pairs correctly ordered). Contrast at rank 19:
  FPR = 14/45 = 0.31 vs precision = 5/19 = 0.26 — FPR divides by all 45
  negatives, precision by the flagged set.
- Trap definition: trapezoidal / linearly interpolated PR area over all
  (R, P) points anchored at (0, 1) = **0.522 → 0.52** on this ranking, a
  different number from step-wise AP 0.56; report which definition was used.
- P = TP/(TP+FP); R = TP/(TP+FN). The (0, 1) point is the usual anchor
  convention (precision at zero recall); it does not enter the AP sum.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 10.8 | Title / hook: ROC AUC 0.89 vs AP 0.56, same ranking | Same ranking: R O C A U C zero point eight nine, average precision zero point five six. When positives are rare, those numbers tell very different stories. |
| 02 | 12.0 | 11.0 | Setup: 50 ranked cases, 5 pos / 45 neg, prevalence 10%, threshold = cutoff | Sort fifty cases by score, highest first. Five are truly positive and forty-five negative, so prevalence is ten percent. A threshold is just a cutoff in this list. |
| 03 | 23.4 | 11.0 | Formulas: P = TP/(TP+FP), R = TP/(TP+FN); each cutoff one point | Flag everything above the cutoff. Precision is true positives over everything flagged. Recall is true positives over all five positives. Each cutoff gives one point. |
| 04 | 34.8 | 11.6 | Sweep start: ranks 1, 3, 6 trace the curve live | Sweep the cutoff down. The first case is positive: recall zero point two, precision one. By rank six, three positives caught, precision one half, recall zero point six. |
| 05 | 46.8 | 12.1 | Sweep: rank 11, last positive rank 19 (R=1, P=0.26), dilution to P=0.10 | Keep going. The last positive sits at rank nineteen: recall one, but fourteen false alarms drag precision to zero point two six. Flagging the rest only dilutes it to ten percent. |
| 06 | 59.3 | 11.6 | Baseline: random precision = prevalence 0.10, not 0.50 | That ten percent is the baseline. A random ranking has precision equal to prevalence, here zero point one zero, not zero point five. Always compare A P with prevalence. |
| 07 | 71.2 | 13.2 | AP formula: shaded ΔR×P steps sum to 0.56 | Average precision is the recall-weighted sum of the precisions at each positive found: zero point two times the five precisions shown equals zero point five six. The shaded steps are those terms. |
| 08 | 85.3 | 12.7 | Contrast: ROC AUC 0.89 vs AP 0.56, denominator difference | Why is R O C A U C higher? Its false positive rate divides by all forty-five negatives. Precision divides by the flagged set, where false alarms loom large when positives are rare. |
| 09 | 98.9 | 14.1 | Traps: step AP 0.56 ≠ trapezoidal PR area 0.52; baseline = prevalence | Trap: name your definition. Step-wise A P is zero point five six here; trapezoidal, interpolated P R area gives zero point five two. And the chance baseline is prevalence, not zero point five. |
| 10 | 114.0 | 13.1 | Recap + follow-up: prevalence 0.1%, what happens to AP / baseline / ROC AUC? | Recap: sweep the cutoff, plot precision against recall, and read A P against prevalence. Follow-up: prevalence falls to zero point one percent. What happens to A P, the baseline, and R O C A U C? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates any missing segment). The voiced final was made by delaying each
segment to its start time, mixing, loudness-normalizing (two-pass, -16 LUFS
target, true-peak ceiling -1.5 dB; measured -16.1 LUFS, -1.5 dBTP), and
copying the rendered video stream unchanged (AAC 160k audio).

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
