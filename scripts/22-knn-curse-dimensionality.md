# ML Interview 50 #22 — k-Nearest Neighbors & the Curse of Dimensionality — Narration Script & Segment Manifest

Video: `ml22_knn_curse_voiceover.mp4` (128.9s, 1920x1080@30)
Scene: `ml22_knn_curse.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15
via contact sheet, fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 291 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Segment audio was
time-compressed 1.06x at mux (atempo; segment files are the uncompressed
originals) to land inside the 130s budget. Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.4 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml22_knn_curse.srt` (segment-level).
Thumbnail: `ml22_knn_curse_thumbnail.png` (1280x720). Contact sheet: `ml22_knn_curse_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original and computed in the scene file: 68 points from two
  Gaussian clusters (seed 22), query at (0.50, 0.52). Its 5 nearest neighbors
  are 3 orange / 2 blue within radius 0.084 data units, so k=5 predicts orange.
- Decision regions are exact k-NN classification of a 96x96 grid against the
  68 points (k=1 jagged islands vs k=25 smooth boundary), drawn as run-length
  rectangles because ImageMobject is broken in this manim/Pillow combination.
- Scaling example: candidate X differs by 15 yr / $500, candidate Y by
  1 yr / $15,000. Raw Euclidean distance 500 vs 15,000 (X nearest); after
  scaling age/10 yr and income/$20,000, distances are 1.50 vs 0.76 (Y nearest).
  The scale factors are illustrative standard deviations, not fitted values.
- Curse, volume: side fraction needed to capture 10% of a unit hypercube is
  0.1^(1/d) — d=1: 10%, d=2: 32%, d=5: 63%, d=10: 79%, d=20: 89%, d=100: 98%.
- Curse, distance concentration: original simulation in the scene file —
  1,000 uniform random points in [0,1]^d, 30 random queries, mean
  nearest/farthest Euclidean distance ratio (seed 7 per d): d=2: 0.02,
  d=10: 0.27, d=50: 0.59, d=100: 0.70, d=500: 0.85, approaching 1 as d grows.
- Lazy-learning cost: exact query is O(n*d); the 10M points x 50 dims =
  500M operations figure is an order-of-magnitude count, not a benchmark.
  KD-trees help in low dimensions; ANN indexes (HNSW/IVF) trade exactness
  for speed in production.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.0 | Title / hook: no weights, just neighbors — until d grows | No weights. No training loop. Just one question: who are your nearest neighbors? k nearest neighbors is beautifully simple, until dimensions multiply and nearest stops meaning anything. |
| 02 | 12.2 | 10.3 | Expanding radius captures k=1, 3, 5; vote 3 orange / 2 blue | Store every training point. For a new query, expand a radius until it captures k neighbors. Here, k equals five: three orange, two blue, so the vote predicts orange. |
| 03 | 23.4 | 11.8 | Decision region k=1 jagged vs k=25 smooth | k is the smoothness dial. k equals one copies a single noisy neighbor, giving a jagged boundary. Larger k averages more votes: smoother, but real local detail can blur away. |
| 04 | 36.1 | 12.7 | Formula: Euclidean; Manhattan / cosine cards | Distance is the whole model. Euclidean squares each feature difference; Manhattan adds absolute differences. For embeddings, cosine compares direction, not magnitude. The metric defines what similar means. |
| 05 | 49.7 | 11.3 | Scaling trap: raw 500 vs 15,000 flips to 1.50 vs 0.76 | Trap: unscaled features hijack distance. Fifteen years plus five hundred dollars beats one year plus fifteen thousand dollars, until scaling flips the nearest neighbor. Always scale first. |
| 06 | 62.0 | 11.5 | Curse 1: side-fraction bars d=1..100, 10% -> 98% | Now add dimensions. Capturing ten percent of the data needs a neighborhood spanning thirty-two percent of each side in two dimensions, but ninety-eight percent in one hundred. Local stops being local. |
| 07 | 74.4 | 13.5 | Curse 2: simulated nearest/farthest ratio 0.02 -> 0.85 | Distances also concentrate. With one thousand random points, nearest over farthest distance rises from zero point zero two in two dimensions to zero point eight five in five hundred. Everyone looks equally far. |
| 08 | 88.8 | 11.9 | Lazy learning O(n*d), 500M ops; KD-tree / ANN | k nearest neighbors is lazy learning: training is just storage, so prediction pays, scanning every point. K D trees help when dimensions are low; production uses approximate neighbor indexes. |
| 09 | 101.6 | 11.4 | Traps: tune k, junk features, class swamping | Three more traps. Tune k by validation, not gut feel. Irrelevant features add pure distance noise. Majority classes can swamp the vote, so try distance weighting or balancing. |
| 10 | 114.0 | 14.0 | Recap + follow-up: 10M users, 50 ms — exact, ANN, or trained? | Recap: neighbors vote, k controls smoothness, scaling defines distance, and high dimensions dissolve locality. Follow-up: ten million users, fifty milliseconds. Exact search, approximate search, or a trained model, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by time-compressing each segment 1.06x (atempo), delaying it to its
start time, mixing, loudness-normalizing (-16 LUFS target, true-peak ceiling
-1.5 dB; measured -16.1 LUFS / -1.4 dBTP), and copying the rendered video
stream unchanged (AAC 160k audio).

## Regenerating narration later

Synthesize each segment above as its own file named `01` ... `10`, aiming
roughly for the durations above (before the 1.06x compression), then
loudness-normalize, place each at its start time, and re-mux onto the same
video — the picture does not need to be re-rendered. No voice cloning is set
up or used. Synthetic-voice disclosure should accompany any published video.

## Notes

- Keep this manifest with the video: it is the single source of truth for
  what is said, when, and which file replaces which segment.
- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- Draft contact-sheet inspection caught and fixed FadeTransform ghost
  copies (k label / note / scaled bars persisting into later scenes) and a
  clipped scaling-table row before the final render.
- Review-before-publish only: nothing has been uploaded or published.
