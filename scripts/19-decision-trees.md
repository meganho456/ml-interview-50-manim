# ML Interview 50 #19 — Decision Trees: Splits & Impurity (Gini/Entropy) — Narration Script & Segment Manifest

Video: `ml19_decision_trees_voiceover.mp4` (128.7s, 1920x1080@30)
Scene: `ml19_decision_trees.py` (Manim 0.19.1, no LaTeX; draft-inspected at 360p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 316 spoken words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.5 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml19_decision_trees.srt` (segment-level).
Thumbnail: `ml19_decision_trees_thumbnail.png` (1280x720). Contact sheet: `ml19_decision_trees_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original: 24 points hardcoded in the scene (11 blue / 13 orange),
  mostly blue top-left and orange top-right, with small opposite corners and one
  orange noise point in the blue region.
- Every impurity number on screen is computed in the scene code from those
  points, never typed in. `best_split()` exhaustively searches every midpoint
  threshold of both features (minimum leaf size 2) and picks the largest Gini
  decrease: root split x1 ≤ 5.15 (parent Gini 0.497, weighted children 0.326,
  decrease 0.170), then x2 ≤ 3.75 on the left and x2 ≤ 4.15 on the right.
- Leaf counts are 2/2 orange, 9/10 blue, 2/2 blue, 10/10 orange; weighted leaf
  Gini 0.075; depth-2 training accuracy 23/24 = 95.8%.
- Sweep bars show exact weighted Gini and class counts for each candidate
  threshold displayed (1.75, 2.75, 3.75, 5.15, 6.25, 7.25, 8.25); the full
  search also covers x2, and x1 ≤ 5.15 is the overall winner.
- Gini examples: pure 12/0 → 0.000, our left child 9 blue / 3 orange → 0.375,
  6/6 mix → 0.500. Entropy for the same mixes: 0.000, 0.811, 1.000 bits.
- XOR example uses explicit quadrant counts (6 pure points per quadrant,
  alternating classes): any first axis split leaves both children 6/6, so the
  decrease is exactly 0.00; the second split makes pure leaves, decrease 0.50.
- The deep-tree panel is schematic: extra splits isolate the one noisy point
  (plus a few pointless cuts), taking training accuracy to 100% by memorization.
  "Gini vs entropy usually agree" is the standard qualitative statement.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.8 | Title / hook: twenty questions — which split first? Gini 0.497 → 0.075 | One question, then another, then another. A decision tree is just twenty questions for data. But which question comes first? That choice is everything. Decision trees: splits and impurity. |
| 02 | 12.3 | 12.8 | Axis-aligned cut x1 ≤ 5.15, recursion preview into rectangles | Picture two features. Every split cuts the space with one straight line, parallel to an axis: is x one below a threshold, or not? Then each side splits again, recursively, carving rectangles. |
| 03 | 25.4 | 12.1 | Candidate sweep across x1 with weighted-Gini bars; best cut wins | How do we pick the cut? Sweep candidate thresholds across each feature. Every candidate divides the points into left and right. Score each division, keep the best, then repeat inside each child. |
| 04 | 37.9 | 13.2 | Gini formula; pure 0.000, left child 0.375, 50/50 mix 0.500 | The score is impurity. Gini impurity is one minus the sum of squared class proportions. A pure node scores zero. A fifty-fifty mix scores one half, the maximum for two classes. Lower is cleaner. |
| 05 | 51.4 | 12.3 | Entropy in bits; decrease = 0.497 − 0.326 = 0.170 | Entropy measures the same messiness in bits: minus the sum of p log p. Either way, choose the split with the largest impurity decrease: parent impurity minus the weighted child impurities. |
| 06 | 64.1 | 10.9 | Tree grows node by node synced to regions; leaf Gini 0.075 | Now watch the tree and the map grow together. Each new node is one rectangle. Each leaf predicts its majority class, so the boundary becomes a staircase of axis-aligned steps. |
| 07 | 75.3 | 12.2 | Depth trap: 95.8% → 100% by memorizing noise; depth/leaf/prune | Here is the trap. Grow deep enough and every leaf holds one point: training error zero, but the tree has memorized noise. Control the depth, require a minimum samples per leaf, or prune. |
| 08 | 87.8 | 12.2 | Greedy ≠ optimal: XOR first-split decrease 0.00, second 0.50 | Remember, greedy is not optimal. Each split is chosen locally, with no lookahead. A weak first split can hide a strong pair, like X O R, where neither feature helps alone but together they decide. |
| 09 | 100.4 | 13.4 | Continuous thresholds, categorical subsets, readable if-then path | Continuous features split at thresholds. Categorical features split by subsets, or one category versus the rest. The payoff is interpretability: every prediction is a readable path of if-then rules. |
| 10 | 114.2 | 14.1 | Recap + follow-up: scaling-proof yet diagonal-blind — why? | Recap: sweep axis-aligned cuts, score with Gini or entropy, take the biggest impurity drop, and stop before memorization. Follow-up: why can a tree ignore feature scaling, yet struggle with diagonal boundaries? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.5 dBTP),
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
