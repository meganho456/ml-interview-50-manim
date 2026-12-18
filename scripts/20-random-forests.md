# ML Interview 50 #20 — Random Forests & Bagging — Narration Script & Segment Manifest

Video: `ml20_random_forests_voiceover.mp4` (127.9s, 1920x1080@30)
Scene: `ml20_random_forests.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 298 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.5 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml20_random_forests.srt` (segment-level).
Thumbnail: `ml20_random_forests_thumbnail.png` (1280x720). Contact sheet: `ml20_random_forests_contact_sheet.jpg`.

## Accuracy notes

- Bootstrap example (segment 02) is a fixed draw of 12 rows with replacement:
  3, 6, 3, 10, 2, 6, 12, 4, 3, 8, 6, 11 — 8 unique rows, rows 3 and 6 appear
  three times each, rows 1, 5, 7, 9 are never drawn.
- P(row never drawn) = (1 - 1/n)^n -> 1/e ≈ 36.8% out-of-bag, 63.2% unique
  in-bag. Table values are computed: n=10 -> OOB 34.9%, n=100 -> 36.6%,
  n=10,000 -> 36.8%.
- Feature subsampling example: p = 16, m = sqrt(16) = 4 features per split
  (the common classification default; regression often uses p/3 — not shown).
- Voting example: 9 tree probabilities 0.92, 0.81, 0.24, 0.88, 0.76, 0.31,
  0.95, 0.42, 0.84; 6 of 9 vote yes and the mean is 0.681 -> shown as 0.68.
- Boundary/OOB simulation is original and computed in the scene file: 140
  training points, class 1 above y = 0.45*sin(2.4x) with 8% label flips
  (seed 20); 4,000 held-out points from the same process (seed 99). Trees are
  depth<=6 CART (Gini, min leaf 2) on bootstrap resamples with 1 of 2 features
  allowed per split (sqrt(2) ≈ 1). Held-out accuracy: 1 tree 74.6%, 5 trees
  78.5%, 25 trees 86.3%, 100 trees 87.8%. OOB accuracy 86.4%, with on average
  36.3 of 100 trees voting per row. Narration rounds these to 75%, 88%, 86%.
- Variance formula: Var(average) = rho*sigma^2 + (1-rho)*sigma^2/B for B
  identically distributed trees with pairwise correlation rho. Bars are in
  units of sigma^2: rho=0.6 gives 1.00 / 0.64 / 0.60 at B = 1 / 10 / 100;
  rho=0.1 gives 1.00 / 0.19 / 0.11.
- Traps are qualitative: impurity-based importance is biased toward
  continuous/high-cardinality features and correlated features share/split
  credit (permutation importance is the usual check); forest predictions are
  averages of training values, so they cannot extrapolate a trend beyond the
  training range; hundreds of deep trees cost memory and scoring latency.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.1 | Title / hook: jumpy trees, stable average | One deep decision tree is jumpy: change a few rows and its splits can change completely. So why does averaging hundreds of jumpy trees work so well? Random forests and bagging. |
| 02 | 11.9 | 11.0 | Bootstrap: 12 draws with replacement, duplicates highlighted, OOB rows greyed | Bagging is bootstrap aggregating. For each tree, draw n rows with replacement from n training rows, then train a deep tree. Duplicates are allowed; some rows never appear. |
| 03 | 23.5 | 11.6 | Formula (1-1/n)^n -> 1/e; 63.2 / 36.8 split bar | A given row misses all n draws with probability one minus one over n, to the n. That tends to one over e: thirty-six point eight percent out of bag, sixty-three point two in. |
| 04 | 35.7 | 13.4 | Feature subsampling: sqrt(p), p=16 -> 4 per split | A random forest also subsamples features. At every split, only a random subset may compete: often square root of p for classification. Trees cannot all chase the same feature, so they decorrelate. |
| 05 | 49.7 | 13.0 | Voting: 6/9 yes, mean probability 0.68; regression averages | Then aggregate. Classification averages tree probabilities or takes a majority vote; regression averages predictions. Here six of nine vote yes; averaged probability is zero point six eight. |
| 06 | 63.2 | 12.2 | Boundary smoothing as trees added: 1 -> 5 -> 25 -> 100, accuracy readout | Watch the boundary as trees are added on this toy problem. One tree is jagged and scores seventy-five percent. Averaging smooths the vote surface, and one hundred trees reach eighty-eight percent. |
| 07 | 76.0 | 12.5 | Variance formula; rho floor bars | Why? The variance of an average is rho sigma squared, plus one minus rho over B, sigma squared. More trees kill only the second term. Decorrelation lowers rho, and that is the real win. |
| 08 | 89.1 | 11.1 | OOB error: vote of trees that never saw the row | The left-out rows give a free estimate. Predict each row using only trees that never saw it: the out-of-bag error. Here it says eighty-six percent, close to the held-out eighty-eight. |
| 09 | 100.7 | 14.5 | Traps: importance bias, no extrapolation, size/latency | Three traps. Impurity importance favors continuous, high-cardinality features, and correlated features split credit. Forests cannot extrapolate beyond training values. Hundreds of deep trees cost memory and latency. |
| 10 | 115.8 | 12.0 | Recap + follow-up: correlated trees, 10x more? | Recap: bootstrap rows, subsample features, average decorrelated trees, check out-of-bag error. Follow-up: if trees are highly correlated, will ten times more fix variance? Why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.5 dBTP),
and copying the rendered video stream unchanged (AAC 160k audio, 48 kHz).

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
