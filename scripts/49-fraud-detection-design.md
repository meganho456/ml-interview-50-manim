# ML Interview 50 #49 — ML System Design: Fraud Detection — Narration Script & Segment Manifest

Video: `ml49_fraud_design_voiceover.mp4` (133.3s, 1920x1080@30)
Scene: `ml49_fraud_design.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed — title-note overlap, latency-label
overlap, trap-card strikethroughs, thumbnail clipping — then rendered
1080p30 and re-inspected from the final file)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 292 words in 10 segments, written to be spoken
(numbers spelled as they should sound; "P R A U C" is spoken, "PR-AUC" is
shown in captions/SRT). Mixed loudness-normalized to -16 LUFS integrated
with true peak -1.5 dB (measured -16.09 LUFS / -1.47 dBTP on the final
file). No tempo adjustment was applied to any segment. Pronunciation was
not verified by ear.
Captions: on-screen caption bar per beat, plus `ml49_fraud_design.srt`
(segment-level).
Thumbnail: `ml49_fraud_design_thumbnail.png` (1280x720). Contact sheet:
`ml49_fraud_design_contact_sheet.jpg` (frames from the final voiced file).

## Accuracy notes

- Toy data are original and every number shown is computed in the scene,
  except items labelled illustrative/schematic on screen.
- Velocity example: amounts $12, $18, $25, $40, $75, $180 in the last
  hour; count_1h = 6, sum_1h = $350, previous mean $34, so the current
  amount is 180/34 = 5.3x usual, as displayed.
- Imbalance: 100 fraud in 100,000 transactions = 0.1%; predict-all-legit
  accuracy 99.9% with recall 0. Operating point flags 400 and catches 80:
  recall 80/100 = 80%, precision 80/400 = 20%, 320 false alarms.
- Cost matrix (toy costs): missed fraud $180, false block $15, review $5.
  Break-even block probability 15/(180+15) = 7.7%; at p = 0.2, expected
  cost of allowing is $36 vs $12 for blocking, as displayed.
- Illustrative/schematic only, labelled on screen: ~2,000 TPS peak scale,
  the latency-budget split (35+25+20+10 = 90 ms total, computed), the
  0.2/0.8 score thresholds, the needle-in-haystack dot grid, the
  score-distribution curves, and the device/graph layout. The <100 ms
  latency budget and chargeback label delay (weeks) are stated as design
  assumptions to clarify, not measurements of a specific system.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 13.0 | Title + clarify: pre-auth block, <100 ms, ~2,000 TPS illustrative | Design fraud detection for card payments. First clarify: must we block before authorization, within one hundred milliseconds, at say two thousand transactions per second? Those answers shape everything. |
| 02 | 13.6 | 11.5 | Labels & delay: chargebacks weeks later, matured windows | Labels arrive late. A transaction today may become a chargeback weeks later, so train only on matured windows, and add analyst-confirmed fraud as a faster, noisier label. |
| 03 | 25.4 | 14.0 | Features: velocity computed (6 txns, $350, 5.3x), device/graph | Features must exist at decision time. Velocity counts recent activity: six transactions, three hundred fifty dollars in an hour, latest far above usual. Device and shared-account graph links add context. |
| 04 | 39.9 | 11.8 | Model: GBDT baseline -> sequence, latency budget 90 ms | Start with gradient-boosted trees: strong on tabular features, fast, and easy to debug. Later, a sequence model can read transaction history, if it still fits the latency budget. |
| 05 | 52.1 | 12.4 | Imbalance 0.1%, accuracy 99.9% recall 0, PR-AUC, P@R 20%/80% | Fraud is rare: at zero point one percent, calling everything legitimate is ninety-nine point nine percent accurate and catches nothing. Use P R A U C, and precision at a fixed recall. |
| 06 | 64.8 | 14.0 | Decisioning allow/review/block, cost matrix, break-even 7.7% | A score is not a decision. Allow, review, or block by expected cost: false blocks cost margin, missed fraud costs the transaction. Thresholds come from costs and review capacity, not zero point five. |
| 07 | 79.2 | 13.0 | Feedback loop, selective labels, adversarial drift | Then fraudsters adapt. Blocked transactions never reveal whether they were truly fraud, so feedback is selective. Probe carefully, use analyst outcomes, and expect patterns to shift after every defense. |
| 08 | 92.6 | 13.2 | Monitoring leading signals, retrain/shadow/rollback | Monitor leading signals daily: score distribution, approval and review rates, feature drift. Chargebacks confirm weeks later. Retrain on matured labels, shadow-test challengers, and roll back on regression. |
| 09 | 106.2 | 13.6 | Trap: post-transaction leakage + blocked-only training | The trap is leakage and selective training. Chargeback reasons and analyst notes exist only after the decision; training on blocked cases only teaches yesterday's rules. Enforce point-in-time correctness. |
| 10 | 120.2 | 13.0 | Framework card recap + review-capacity follow-up | Recap the framework: clarify, labels, features, model, metric, thresholds, monitoring. Follow-up: if analysts can review only five hundred cases a day, how exactly do you set the review band? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.09 LUFS / -1.47 dBTP), and copying the rendered video stream unchanged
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
