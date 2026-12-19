# ML Interview 50 #50 FINALE — Feed Ranking + Interview Playbook — Narration Script & Segment Manifest

Video: `ml50_feed_ranking_voiceover.mp4` (135.0s, 1920x1080@30)
Scene: `ml50_feed_ranking.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed — funnel label overflow, position-bias
overlap, A/B chip crowding, arc note collision — then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 282 words in 10 segments, written to be spoken
(numbers spelled as they should sound; "A B" spoken, "A/B" shown).
Mixed loudness-normalized to -16 LUFS integrated with true peak -1.5 dB
(measured -16.07 LUFS / -1.48 dBTP on the final file). No tempo adjustment
was applied to any segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml50_feed_ranking.srt`
(segment-level).
Thumbnail: `ml50_feed_ranking_thumbnail.png` (1280x720). Contact sheet:
`ml50_feed_ranking_contact_sheet.jpg` (frames from the final voiced file).

## Accuracy notes

- Multi-objective scores are computed in the scene from original toy
  predictions with weights click 1.0, like 2.0, dwell 0.5, hide -3.0:
  clickbait post A (0.30/0.02/0.10/0.08) = 0.15; quality post B
  (0.18/0.09/0.60/0.01) = 0.63, with the worked arithmetic shown on screen.
  Dwell is labelled normalized to 0-1. Weights are presented as a chosen
  product decision tuned on experiments, not a universal recipe.
- Illustrative only, flagged on screen and in narration: funnel stage sizes
  (~10M candidates -> ~500 retrieval -> ~50 ranking -> top 10; orders of
  magnitude, not one company), click-rate-by-position bars
  (0.42/0.28/0.19/0.13/0.09), and the 9-exploit/1-explore slot split.
- Series-arc ranges match `CURRICULUM_50.md`: Foundations 1-8, Evaluation &
  Statistics 9-16, Models 17-28, Training & Optimization 29-36, Data 37-42,
  Applied/System 43-50.
- Post headlines are original generic examples; no employer or course material.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.6 | Title FINALE: millions of posts per user, series threads | Design a feed ranking millions of posts per user, in milliseconds. This finale pulls the series together: retrieval, ranking, metrics, experimentation, and one reusable interview playbook. |
| 02 | 13.2 | 14.3 | Funnel animated: candidates ~10M -> retrieval ~500 -> ranking ~50 -> re-rank top 10 (illustrative, flagged) | No model scores everything. A funnel narrows candidates in stages: cheap retrieval cuts millions to hundreds, a heavier ranker reaches tens, then re-ranking adds diversity and policy. Sizes are illustrative. |
| 03 | 27.9 | 12.8 | Multi-objective score, computed: B = 1.0x0.18+2.0x0.09+0.5x0.60-3.0x0.01 = 0.63 | Ranking is multi-objective: predict click, like, dwell, and negative feedback separately, then combine with weights you choose. This quality post scores zero point six three, carried by dwell and likes. |
| 04 | 41.1 | 11.3 | Trap: clicks only -> clickbait A 0.30 beats B 0.18; multi-objective A 0.15 vs B 0.63 | The trap: optimize clicks alone and clickbait wins, zero point three zero over zero point one eight, while hides and regret pile up. The objective is a product decision. |
| 05 | 52.8 | 13.5 | Position bias / logged data: illustrative CTR by position, log propensity, debias, randomize | Logged data lies politely: users click top positions because they are top, so position bias inflates whatever you already show. Log positions and propensities, debias, or randomize a small slice. |
| 06 | 66.7 | 12.8 | Exploration slice: 9 exploit slots + 1 explore (illustrative split) | A feed that never explores never learns. Reserve a small slice for new creators and uncertain items: exploitation earns today's engagement, exploration buys information that protects tomorrow's. |
| 07 | 79.8 | 13.0 | Online A/B decides; guardrails latency/hides/retention; pre-committed rollback | Offline metrics only nominate; online A B tests decide. Ship behind an experiment, watch guardrails: latency, hides, retention, and pre-commit to rollback criteria before results arrive. |
| 08 | 93.2 | 12.2 | Interview playbook card: clarify, metrics, data, features, model, serving, monitor | The playbook for any design prompt: clarify the goal, define metrics, find the data, engineer features, pick the model, design serving, monitor and iterate. Same skeleton, every problem. |
| 09 | 105.8 | 14.6 | Series recap arc: Foundations 1-8 -> Evaluation 9-16 -> Models 17-28 -> Training 29-36 -> Data 37-42 -> Systems 43-50 | That skeleton carried fifty topics: foundations, evaluation, classic models, training, messy data, then recommenders, embeddings, transformers, retrieval pipelines, and system design. Each layer answers the next follow-up. |
| 10 | 120.8 | 14.2 | Closing recap + cold-start follow-up, 50/50 thanks | Recap: funnel first, multi-objective score, debias the logs, explore deliberately, let guarded experiments decide. Practice follow-up: rank for a brand-new user with zero history. Thanks for watching all fifty. |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.07 LUFS / -1.48 dBTP), and copying the rendered video stream unchanged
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
