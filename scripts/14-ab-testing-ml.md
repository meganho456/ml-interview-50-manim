# ML Interview 50 #14 — A/B Testing for ML Features — Narration Script & Segment Manifest

Video: `ml14_ab_testing_ml_voiceover.mp4` (127.6s, 1920x1080@30)
Scene: `14-ab-testing-ml.py` (Manim, no LaTeX; draft-inspected at 480p15
under heavy parallel-batch CPU contention, fixes applied, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0,
time-compressed 1.09x** with ffmpeg `atempo` to fit the 90–130s target).
It is **not** Megan's voice and not a clone of it.
Script: 323 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
about -16 LUFS with true peak at or below -1.5 dB.
Captions: on-screen caption bar per beat, plus `ml14_ab_testing_ml.srt` (segment-level).
Thumbnail: `ml14_ab_testing_ml_thumbnail.png` (1280x720, 14/50).
Contact sheet: `ml14_ab_testing_ml_contact_sheet.jpg`.

## Accuracy notes

- Illustrative conversion rates: A = 10.0%, B = 10.4%. Difference
  +0.40 percentage points (pp), which is +4% relative — the video says
  "percentage points" explicitly and the bar axis starts at 0.
- Every confidence interval is computed in the scene code as
  diff ± 1.96·SE, SE = sqrt(pA(1−pA)/n + pB(1−pB)/n), equal arm sizes:
  n=1,000/arm → 95% CI [−2.25, +3.05] pp; n=5,000 → [−0.79, +1.59];
  n=20,000 → [−0.19, +0.99]; n=50,000 → [+0.02, +0.78] pp (just excludes 0).
  Counters are exact at those rates (e.g. 5,000 vs 5,200 conversions at
  n=50,000/arm). CI width shrinks roughly like 1/√n.
- Planned sample size uses the standard two-proportion normal approximation
  n/arm = (1.96 + 0.842)² · (pA(1−pA) + pB(1−pB)) / (pB−pA)² ≈ 89,888/arm
  for two-sided α = 0.05, 80% power, MDE = 0.40 pp — shown as "n ≈ 89,888 / arm".
  Note this is larger than the 50,000/arm illustrative CI path: barely
  excluding 0 in one realised sample is not the same as 80% power by design.
- Randomization balances confounders **in expectation**, not in every
  realised split — stated that way on screen and in narration.
- Peeking: optional stopping at the first p < 0.05 inflates the
  false-positive rate above the nominal 5% (exact inflation depends on the
  checking schedule); fixed-horizon or valid sequential methods are the fix.
  The p-value path is labelled illustrative.
- Novelty decay (+0.90 pp week 1 → ≈+0.2 pp settled) and the guardrail
  dashboard (p95 latency 180→245 ms, complaints 12→19 per 10k, error rate
  0.20%→0.21%) are labelled illustrative.
- Interference: user-level randomization is contaminated when treated users
  affect controls (marketplace, social graph, shared inventory); cluster /
  region / time (switchback) randomization is the standard alternative,
  with analysis accounting for the design.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.3 | 7.9 | Title / hook: offline AUC up — ship it? Not yet | Offline A U C is up. Ship the new model? Not yet. Offline ranking cannot tell you what real users will do, or what breaks in production. |
| 02 | 9.0 | 12.7 | Randomize by stable user ID; A control vs B treatment; confounders balanced in expectation | An A B test randomly assigns users, usually by a stable user I D, to control A, the current model, or treatment B, the new one. Randomization balances known and unknown confounders in expectation. |
| 03 | 22.6 | 12.0 | Pre-register primary metric; 10.0% vs 10.4% = +0.40 pp | Pre-register one primary metric tied to the product goal, say conversion rate. Here A converts at ten point zero percent and B at ten point four: a difference of plus zero point four percentage points. |
| 04 | 35.4 | 11.5 | Mechanism: counters grow, CI narrows like 1/√n, crosses 0 until ~50k/arm | Early on, with few users, the confidence interval for that difference is wide and crosses zero. As the sample grows, its width shrinks roughly like one over the square root of n, so the estimate sharpens. |
| 05 | 47.8 | 11.8 | Guardrails: latency / errors / complaints must not degrade | Conversion is not enough. Watch guardrails that must not degrade: latency, errors, complaints, refunds, or revenue per user. A win that slows every page, or angers users, is not a ship. |
| 06 | 60.4 | 12.2 | Pre-register MDE, α, power → n ≈ 89,888/arm; full business cycles | Before launch, choose the minimum detectable effect, the significance level, and the power. Then compute the sample size and duration, covering full business cycles so weekdays and weekends are both represented. |
| 07 | 73.5 | 12.9 | Trap 1 peeking: optional stopping inflates false positives | Trap one: peeking. Checking every day and stopping the first time p drops below zero point zero five inflates false positives well above five percent. Use a fixed horizon, or a valid sequential method. |
| 08 | 87.3 | 11.8 | Trap 2 novelty: effect decays; new vs returning users | Trap two: novelty. Users may click a new ranking because it is new, then fade, or resist the change at first. Check the effect over time, and for new versus returning users, before extrapolating. |
| 09 | 99.9 | 13.1 | Trap 3 interference: marketplace/social/shared inventory → cluster randomization | Trap three: interference. If treated users affect controls, through a marketplace, a social graph, or shared inventory, user-level randomization is contaminated. Randomize clusters, regions, or time instead. |
| 10 | 113.9 | 12.5 | Recap + follow-up: conversion up, latency up — ship, iterate, or stop? | Recap: randomize, pre-register the primary metric and guardrails, power for a meaningful effect, and do not peek. Follow-up: conversion rises, but latency rises too. Ship, iterate, or stop, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above. The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB, two-pass linear loudnorm), and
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
