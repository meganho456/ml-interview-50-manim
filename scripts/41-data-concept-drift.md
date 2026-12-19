# ML Interview 50 #41 — Data Drift & Concept Drift — Narration Script & Segment Manifest

Video: `ml41_drift_voiceover.mp4` (126.3s, 1920x1080@30)
Scene: `ml41_drift.py` (Manim, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 296 words in 10 segments (28-32 words each), written to be spoken
("P of X", "P of Y given X", "P S I", "K S" are spoken; "P(X)", "P(y|X)",
"PSI", "KS" are shown). Mixed loudness-normalized to -16.1 LUFS integrated
with true peak -1.4 dB (target -16 / -1.5). No tempo adjustment was applied
to any segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml41_drift.srt` (segment-level).
Thumbnail: `ml41_drift_thumbnail.png` (1280x720). Contact sheet:
`ml41_drift_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original and every number shown is computed in the scene with
  numpy. Reference feature sample: 2,000 points N(0,1), seed 41; current
  sample: 2,000 points N(0.85,1.15) from the same generator stream. Sample
  means are -0.02 and +0.87; sample sds 1.01 and 1.13, as displayed. The
  distribution curves are normal pdfs fitted to those sample means/sds and
  are flagged on screen as schematic shape; the morph animates between them.
- PSI uses the reference deciles as bin edges, so the expected share is 10%
  per bin by construction; actual shares are the current sample's bin
  shares (top bin 36.5%). PSI = 0.644, displayed as 0.64. The thresholds
  (< 0.10 calm, 0.10-0.25 watch, > 0.25 investigate) are stated on screen
  and in narration as a rule of thumb, with "conventions vary" shown; they
  are a common credit-scoring convention, not a universal standard.
- The KS statistic D = 0.324 (displayed 0.32) is the maximum ECDF gap
  between the two samples, computed exactly; the drawn ECDFs are every
  40th sorted point. No p-value is claimed.
- Concept drift: 160 fixed points (seed 7, sds 1.35/0.95). Old rule
  y = 1[x2 > 0.35 x1]; new rule y = 1[x2 > -0.35 x1 + 0.1]. 31.2% of labels
  flip and the old rule scores 69.4% on the new labels; both computed. The
  challenger rule y = 1[x2 > -0.2 x1 + 0.3] scores 92.5% on the same new
  labels, also computed. X never moves in that scene, as narrated.
- Label rates are Bernoulli samples (n = 1,000 each, seed 410, p = 0.10
  then 0.24): 10.1% and 22.4% as displayed. Recency weights are
  exp(-age/4 weeks) at ages 0-12 weeks (1.00 down to 0.05), computed.
- Schematic/illustrative only (flagged on screen where shown): the title
  90%-and-decaying accuracy curve, the sudden/gradual/recurring timeline
  shapes, the delayed-label true-accuracy curve, the 90/10 traffic split,
  and the irrelevant-feature PSI-vs-accuracy trap lines. Fraud tactics and
  seasonality are named as concept-drift causes, not measured examples.
- Follow-up answer (not stated on screen): concept drift — P(y|X) can
  change while the input distribution P(X) stays identical, so input-only
  monitoring sees nothing; it takes labels/performance to detect it.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.4 | Title / hook: 90% at launch, silent decay; P(X), P(y|X), P(y) | Your model launched at ninety percent accuracy, then decays, with no code change. That is drift: the world moved, so yesterday's training data no longer matches today's reality. |
| 02 | 12.0 | 12.0 | Covariate/data drift: distribution morphs, mean -0.02 -> +0.87 | Covariate drift, also called data drift, means P of X shifts: inputs change, even if the labeling rule stays fixed. The feature mean slides right, so the model sees new territory. |
| 03 | 24.4 | 12.4 | Concept drift: same X, boundary flips, 31% labels flip, old rule 69.4% | Concept drift is sneakier: P of Y given X changes, so the same input deserves a different answer. Fraudsters change tactics, tastes turn seasonal, and the decision boundary points wrong. |
| 04 | 37.2 | 13.6 | Label drift 10.1% -> 22.4%; sudden / gradual / recurring | Label drift means P of Y shifts: positives become more or less common. Name the timing: sudden breaks, gradual slides, or recurring seasonal cycles, because each pattern demands a different response. |
| 05 | 51.1 | 14.0 | PSI formula + decile bins; PSI = 0.64, rule-of-thumb thresholds | To detect drift, compute population stability index, P S I: sum of actual minus expected, times log actual over expected. Rule of thumb: under point one calm, above point two five investigate. |
| 06 | 65.6 | 13.5 | KS ECDF gap D = 0.32; performance monitoring, delayed-label trap | The K S test compares cumulative distributions; its statistic is their largest vertical gap. But also monitor performance, remembering labels may arrive weeks late, so today's dashboard can look healthy. |
| 07 | 79.4 | 11.4 | Retrain schedule/trigger; recency weights exp(-age/4wk) | Respond by retraining on recent data, on a schedule or when drift triggers fire. Weight recent examples heavily, but keep history so one strange week cannot hijack it. |
| 08 | 91.2 | 11.0 | Champion 69.4% vs challenger 92.5%; promote on win, rollback | Before promoting it, run champion versus challenger on live traffic or a recent holdout. Promote only if the challenger wins on the metric that matters, with rollback ready. |
| 09 | 102.6 | 11.8 | Traps: irrelevant-feature drift; retraining on drifted labels | Two traps: irrelevant-feature drift may harm nothing, so tie alarms to performance. Retraining on drifted, noisy, or biased labels can teach the model the very problem you fear. |
| 10 | 114.8 | 11.4 | Recap + follow-up: which drift can input monitoring never see? | Recap: check P of X, P of Y given X, P of Y; detect with P S I and performance; retrain, validate. Follow-up: which drift can input monitoring never see? |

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
