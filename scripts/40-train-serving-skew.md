# ML Interview 50 #40 — Train/Serving Skew — Narration Script & Segment Manifest

Video: `ml40_train_serving_skew_voiceover.mp4` (126.2s, 1920x1080@30)
Scene: `ml40_train_serving_skew.py` (Manim, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 297 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "A U C" and "K S" are
spoken, "AUC" and "KS" are shown). Mixed loudness-normalized to -16.1 LUFS
integrated with true peak -1.4 dB. No tempo adjustment was applied to any
segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml40_train_serving_skew.srt`
(segment-level).
Thumbnail: `ml40_train_serving_skew_thumbnail.png` (1280x720). Contact sheet:
`ml40_train_serving_skew_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original and every number shown is computed in the scene with
  numpy (seed 40, 4,000 synthetic users, two standardized features, logistic
  weights 2.2/1.8, bias -0.3). Training-style inputs give mean predicted
  probability 0.46 and 46% flagged positive at 0.5; serving the same users
  raw (spend mean 99.6, sd 20.0 as sampled; clicks mean 5, sd 2 by
  construction) into the same weights saturates mean predicted probability
  to 1.00 with 100% flagged. Histogram bars are the actual sampled counts.
  The example user in scene 02 is row 3 of the sample (z = -0.39, raw = 92).
- The 7- vs 30-day window means (7.1 vs 30.5, 4.3x) come from simulated
  daily Poisson purchase counts with per-user gamma rates over 30 days;
  bar heights are proportional to those computed means.
- The missing-feature figure is simulated: 36% of serving click values set
  null and filled with 0 pulls mean clicks from 5.0 to 3.2.
- Detection statistics are computed for a serving distribution shifted
  +0.8 sd from training: PSI = 0.60 (decile bins of the training sample)
  and KS = 0.31 (max CDF gap on a grid). "PSI > 0.25" is labelled on
  screen as a common large-shift heuristic, not a universal threshold.
- Schematic/illustrative only: the opening "offline AUC 0.92, online
  collapse" story and conversion bars, the fresh/stale/null click cards
  (clicks = 8), the timezone-bucket and 30-day label-delay timeline, and
  the shadow/canary traffic split (5% canary). The trap stated throughout
  is the point of the video: the model can be fine while its inputs differ.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 13.9 | Title / hook: offline AUC 0.92, online collapse, same weights | Offline, your model scores zero point nine two A U C. Online, conversions collapse overnight. Same model, same weights. The suspect is train serving skew: production inputs quietly differ from training inputs. |
| 02 | 14.5 | 10.5 | Definition: training vs serving pipelines into one model | Skew means the feature values, timing, or meaning at serving differ from training. The model may be perfectly fine. It is answering a different question than the one it learned. |
| 03 | 25.4 | 12.8 | Source 1 preprocessing: z near 0 vs raw near 100; mean p 0.46 → 1.00 | Source one: preprocessing mismatch. Training standardized spend, mean one hundred, scale twenty, so inputs sat near zero. Serving sends raw spend near one hundred, and scores saturate or vanish. |
| 04 | 38.6 | 13.1 | Source 2 definition drift: 7-day mean 7.1 vs 30-day mean 30.5 | Source two: definition drift. Training counted purchases in the last seven days. Serving quietly counts thirty days, so typical values roughly quadruple, even though user behavior never changed at all. |
| 05 | 52.1 | 11.8 | Source 3 stale/missing: null → 0, mean clicks 5.0 → 3.2 | Source three: stale or missing features. A cache freezes yesterday's value, or a null becomes zero. Zero can look like a real signal, dragging predictions toward one class. |
| 06 | 64.2 | 11.0 | Source 4 timing: timezone bucket shift + delayed labels | Source four: pipeline and label timing. A timezone bug shifts events by a day, while delayed labels make training targets describe last month, not the moment of prediction. |
| 07 | 75.6 | 11.9 | Detection: log serving features, PSI = 0.60, KS = 0.31 | Detect it by logging the exact serving features, then comparing distributions with training. Population stability index or a K S test turns looks different into a number you can alert on. |
| 08 | 87.9 | 11.4 | Shadow scoring, then 5% canary | Then shadow the new pipeline, scoring live traffic without acting on it, and canary a small slice. Compare predictions, feature ranges, and outcomes before every user depends on the change. |
| 09 | 99.7 | 12.4 | Fix: shared code/feature store, point-in-time, logged training, contract tests | Fix the cause: share one feature code path, or use a feature store, enforce point-in-time correctness, train on logged serving features, and add contract tests for ranges, nulls, and definitions. |
| 10 | 112.5 | 13.6 | Recap + follow-up: which 3 distributions first? | Recap: suspect inputs before weights. Match preprocessing, definitions, freshness, and timing. Follow-up: offline A U C is great but online recall halved. What three distributions do you compare first? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.1 LUFS / -1.4 dBTP), and copying the rendered video stream unchanged
(AAC 160k audio).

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
