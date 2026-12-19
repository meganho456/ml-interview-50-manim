# ML Interview 50 #37 — Feature Engineering & Encoding Categoricals — Narration Script & Segment Manifest

Video: `ml37_feature_engineering_voiceover.mp4` (123.1s, 1920x1080@30)
Scene: `ml37_feature_engineering.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and overlap/clipping fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 298 words in 10 segments, written to be spoken
(numbers spelled as they should sound; "ten thousand" is spoken, "10,000" is
shown). Mixed loudness-normalized to -16.0 LUFS integrated with true peak
-1.4 dB (measured on the final file). No tempo adjustment was applied to any
segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml37_feature_engineering.srt`
(segment-level).
Thumbnail: `ml37_feature_engineering_thumbnail.png` (1280x720). Contact sheet:
`ml37_feature_engineering_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original and every number shown is computed in the scene with
  numpy. The 4-row table (SF/M/23, NYC/L/9, LA/S/14, SF/L/0) gives the one-hot
  matrix over sorted cities [LA, NYC, SF] exactly as displayed; the unseen
  city "Austin" encodes to [0, 0, 0] against those columns.
- Cardinality arithmetic is exact: 10,000 categories one-hot to 10,000
  columns, each row has one 1 and 9,999 zeros, i.e. 0.01% dense. The bar
  lengths illustrating 3 vs 10,000 columns are schematic (not to scale).
- Ordinal codes are S=0, M=1, L=2 (real order) versus alphabetical city codes
  LA=0, NYC=1, SF=2, which falsely imply equal gaps and SF > NYC > LA.
- Target encoding uses original counts/means (City A n=200 mean 0.30; B n=80
  0.55; C n=10 0.80; D n=1 1.00), global mean 0.39 (0.388), and smoothing
  (n·mean + m·global)/(n + m) with m=10, giving 0.30 / 0.53 / 0.59 / 0.44 as
  displayed. The out-of-fold fallback for the single City D row is the mean of
  all other rows, 0.39 (0.386), computed in-scene.
- Hashing uses a deterministic polynomial hash (v = v·31 + ord, mod 1,000,003)
  into 8 toy buckets: bucket 3 = SF/Miami/Seattle, 5 = LA/Denver,
  6 = Austin/Chicago/Phoenix, 0 = NYC, 4 = Boston, 1/2/7 empty — 3 collision
  buckets, as shown. Real systems use far more buckets; the count is labelled
  "toy" on screen.
- Prices are 600 lognormal points (seed 37, median parameter $400k, log-sd
  0.9); raw skewness 2.93 and log skewness -0.03 and both 8-bin histograms are
  computed from that sample. Binning edges are [500, 750, 1000] ($k), so $850k
  falls in bin 3 of 4 via numpy digitize.
- Ratios are $850k/1,700 sq ft = $500/sq ft and $744k/1,240 = $600/sq ft;
  the interaction example is 3 × 2 = 6. Cyclical hour uses
  (sin(2πh/24), cos(2πh/24)); the chord between hour 23 and hour 0 is 0.26,
  computed, versus a raw numeric gap of 23.
- Schematic/illustrative only: the cardinality bar lengths, the 5-fold
  diagram (fold assignment is illustrative; the fallback mean is computed),
  and the train/freeze/test pipeline boxes.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.4 | Title: raw table (city/size/hour) → numeric matrix | Models eat numbers, but your table says city, size, and hour. Feature engineering turns raw columns into numbers a model can actually use, without inventing patterns that are not really there. |
| 02 | 13.0 | 10.9 | One-hot: city column → is_LA/is_NYC/is_SF matrix, single 1 per row | For a category like city, one-hot encoding makes one column per city. Each row gets a single one in its city column, and zeros everywhere else, so no city looks larger. |
| 03 | 24.3 | 12.8 | Unseen Austin → [0,0,0], unknown bucket; 10,000 cities → 10,000 cols, 0.01% dense | Two traps. An unseen city at test time becomes all zeros, which can confuse the model. And ten thousand cities would create ten thousand mostly empty columns, so cardinality really matters. |
| 04 | 37.5 | 11.5 | Ordinal: S<M<L real order vs LA/NYC/SF fake order and equal gaps | Ordinal encoding assigns integers. That is fine for size, where small, medium, and large have a real order. But coding cities as one, two, three invents order and distance. |
| 05 | 49.4 | 11.9 | Target encoding: counts/means, smoothing m=10, global 0.39, City D 1.00→0.44 | Target encoding replaces each city with its average outcome in training data. One compact number can carry real signal, especially when you smooth rare cities toward the overall mean. |
| 06 | 61.7 | 10.8 | Leakage: single-row city encodes its own label; out-of-fold fallback 0.39 | But compute that average carelessly and the label leaks. A city seen once gets its own answer encoded. Compute target means out of fold, so each row never sees itself. |
| 07 | 72.9 | 12.6 | Hashing: 10 cities → 8 buckets (toy), 3 collision buckets, unseen still lands | Hashing handles huge cardinality differently: hash each category into a fixed number of buckets. Memory stays bounded, unseen categories still work, but different cities can collide and share a bucket. |
| 08 | 85.8 | 12.6 | Numeric: price skew 2.93 → log skew -0.03 histograms; $850k → bin 3 of 4 | Numeric features need work too. A log transform tames a long right tail, like prices. Binning turns a continuous value into ranges, which can capture thresholds but discards detail. |
| 09 | 98.8 | 11.3 | Ratios $500 vs $600/sq ft, bedrooms×bathrooms=6, sin/cos hour chord 0.26 | Ratios and interactions add meaning: price per square foot, or bedrooms times bathrooms. For hour of day, use sine and cosine together, so eleven at night sits near midnight. |
| 10 | 110.5 | 12.5 | Fit on train only, freeze, transform test; follow-up 10,000 cities/50,000 rows | Finally, fit every encoder on training data only, then apply it unchanged to test data. Recap: encode categories honestly, transform numbers thoughtfully, and never let the label leak in. |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.0 LUFS / -1.4 dBTP on the final), and copying the rendered video stream
unchanged (AAC 160k, 48 kHz audio).

## Regenerating narration later

Synthesize each segment above as its own file named `01` ... `10`, aiming
roughly for the durations above, then loudness-normalize, place each at its
start time, and re-mux onto the same video — the picture does not need to be
re-rendered. No voice cloning is set up or used. Synthetic-voice disclosure
should accompany any published video.

## Notes / imperfections

- Keep this manifest with the video: it is the single source of truth for
  what is said, when, and which file replaces which segment.
- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- Pronunciation was not verified by ear (e.g. "one-hot", "cardinality",
  "sine/cosine" are standard words, but no listening check was done).
- Minor visual imperfections in the final render: in scene 03 the small blue
  "3 columns" bar slightly overlaps the word "columns", and in scene 05 the
  side note "City D: 1 row, raw 1.00" is clipped at the right edge to
  "raw 1." (the full 1.00 → 0.44 values are visible in the table itself).
- Review-before-publish only: nothing has been uploaded or published.
