# ML Interview 50 #44 — Ranking Metrics: NDCG, MAP, MRR — Narration Script & Segment Manifest

Video: `ml44_ranking_metrics_voiceover.mp4` (122.9s, 1920x1080@30, H.264 + AAC 48kHz)
Scene: `ml44_ranking_metrics.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 317 words in 10 segments (31–33 words each), written to be spoken
(acronyms spelled "N D C G", "M A P", "M R R" in the spoken text; "NDCG",
"MAP", "MRR" are shown on screen). Mixed loudness-normalized to -16.1 LUFS
integrated with true peak -1.4 dB (target -16 LUFS / -1.5 dBTP). No tempo
adjustment was applied to any segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml44_ranking_metrics.srt`
(segment-level).
Thumbnail: `ml44_ranking_metrics_thumbnail.png` (1280x720). Contact sheet:
`ml44_ranking_metrics_contact_sheet.jpg` (frames from the final voiced file).

## Accuracy notes

- Every metric value is computed in the scene with numpy from the stated
  graded relevance list rel = [3, 0, 2, 1, 0, 2, 1, 0] (5 relevant items at
  rel ≥ 1). Nothing is typed in.
- Precision@3 = 2/3 = 0.67, Recall@3 = 2/5 = 0.40.
- DCG terms (2^rel − 1)/log2(rank + 1) are 7.00, 0, 1.50, 0.43, 0, 1.07,
  0.33, 0; bar heights are proportional to these terms. DCG = 10.33.
  Ideal order [3, 2, 2, 1, 1, 0, 0, 0] gives ideal DCG = 11.21, so
  NDCG = 10.33/11.21 = 0.92 (0.9217 unrounded).
- AP: precision at hit ranks 1, 3, 4, 6, 7 is 1.00, 0.67, 0.75, 0.67, 0.71;
  AP = 0.76 (0.7595). Q2 = [0,0,1,0,1,1] has AP 0.41, Q3 = [0,1,1,0,1] has
  AP 0.59, so MAP = 0.59 (0.5865). First-hit ranks 1, 3, 2 give RR 1.00,
  0.33, 0.50, so MRR = 0.61 (0.6111). Binary relevance is rel ≥ 1 throughout.
- Swap test: exchanging ranks 2 (rel 0) and 6 (rel 2) gives NDCG 0.995,
  AP 0.94 (0.9429), RR unchanged at 1.00 — all recomputed from the swapped
  list, and the cards visibly swap slots on screen.
- Schematic/illustrative only: the position-bias examination bars in scene 10
  (flagged "schematic, not measured" on screen). The metric-choice cards are
  standard guidance, not measured results.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 10.2 | Title / hook: graded relevance 3/2/1/0 cards | A search page is a ranked list, and hits are not equally good. Grade relevance three, two, one, zero, then build N D C G, M A P, and M R R. |
| 02 | 10.8 | 12.6 | P@3 = 0.67, R@3 = 0.40; order/grade limits | Precision at k asks what fraction of the top k are relevant. Recall at k asks what fraction of all relevant items you found. Both ignore order inside the cutoff, and graded quality. |
| 03 | 23.7 | 13.0 | DCG formula, term-by-term bars, DCG = 10.33 | Discounted cumulative gain fixes both problems. Each position contributes two to the relevance, minus one, divided by log base two of position plus one, so top ranks and strong matches count most. |
| 04 | 37.1 | 11.5 | Ideal sort, ideal DCG = 11.21, NDCG = 0.92 | Sort relevance descending to get the ideal D C G, the best possible score for this query. N D C G is actual divided by ideal, so it lies between zero and one. |
| 05 | 49.0 | 14.0 | Precision at each hit, AP = 0.76 | Average precision uses binary relevance. Every time a relevant item appears, record precision at that rank, then average those values over all relevant items. Early relevant hits raise every later precision. |
| 06 | 63.4 | 11.8 | APs 0.76/0.41/0.59, MAP = 0.59 | One query is noisy, so average average precision across many queries: that is M A P. Each query counts equally, which helps rare queries, but can hide one huge failing query. |
| 07 | 75.6 | 12.0 | First hits circled, RR 1/0.33/0.50, MRR = 0.61 | Mean reciprocal rank cares only about the first relevant result. Rank one scores one, rank two one half, rank three one third. Average that reciprocal across queries to get M R R. |
| 08 | 87.9 | 11.2 | Swap ranks 2↔6: NDCG 0.995, AP 0.94, RR flat | Swap the irrelevant item at rank two with the match at rank six. N D C G and average precision jump, but M R R stays perfect, because rank one never changed. |
| 09 | 99.6 | 10.8 | Choose metric: MRR / NDCG / MAP by task | Choose by the user task. One right answer, like a fact lookup, suits M R R. Graded relevance suits N D C G. Many binary relevant items suit M A P. |
| 10 | 110.8 | 12.0 | Position bias in clicks + recap chips | Clicks are position-biased: top results get clicked because they are seen, so correct labels before trusting them. Recap: graded, N D C G; binary, M A P; first hit, M R R. |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`, MARKs from
the 1080p30 render + 0.2s), mixing, loudness-normalizing (-16 LUFS target,
true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.4 dBTP on the final),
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
- Review-before-publish only: nothing has been uploaded or published.
