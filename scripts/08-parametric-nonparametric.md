# ML Interview 50 #8 — Parametric vs Non-Parametric Models — Narration Script & Segment Manifest

Video: `ml08_parametric_nonparametric_voiceover.mp4` (125.6s, 1920x1080@30)
Scene: `08-parametric-nonparametric.py` (Manim, no LaTeX; draft-inspected at 720p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 246 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
about -16 LUFS with true peak at or below -1.1 dB.
Captions: on-screen caption bar per beat, plus `ml08_parametric_nonparametric.srt` (segment-level).
Thumbnail: `ml08_parametric_nonparametric_thumbnail.png` (1280x720). Contact sheet: `ml08_parametric_nonparametric_contact_sheet.jpg`.

## Accuracy notes

- Parametric = fixed functional form with a fixed number of parameters,
  independent of training-set size: linear/logistic regression, naive Bayes,
  LDA/QDA, fixed-architecture neural network.
- Non-parametric = effective complexity can grow with the data: kNN stores
  examples, an unpruned tree adds nodes, a random forest is many such trees,
  kernel SVM keeps support vectors (whose count can grow with n).
- Trap: non-parametric still has hyperparameters (k, max_depth,
  min_samples_leaf, bandwidth); what is not fixed in advance is the
  effective complexity.
- Prediction: parametric is a fixed-cost formula; naive kNN searches stored
  examples and memory grows with n (an index can speed search, storage still
  grows). A tree predicts in depth-many splits but stores its nodes.
- Parametric can win with little data and when extrapolating: tree/kNN
  regression predictions stay at leaf/neighbour values beyond the training
  range, while a correctly specified fixed form extends the trend.
- Scatter/boundary drawings are schematic; the kNN colour grids are computed
  by an actual 5-NN vote of the plotted points.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 9.5 | Title / hook: one remembers 3 numbers, the other every point | Same data, two models. One remembers three numbers. The other remembers every training point. Which one should you ship? Parametric versus non-parametric. |
| 02 | 11.4 | 11.4 | Parametric: fixed form, logistic regression, fixed coefficients | A parametric model fixes the form first. Logistic regression is a weighted sum through a sigmoid. Training chooses only a fixed set of coefficients, however much data arrives. |
| 03 | 24.5 | 10.3 | Compression: thousands of points to few params; rigidity | Thousands of points compress into a few parameters. The boundary can tilt and shift, but cannot bend around local pockets. That rigidity is both strength and risk. |
| 04 | 36.5 | 11.9 | Non-parametric: kNN boundary + tree rectangles | A non-parametric model lets complexity grow with data. In kay nearest neighbors, nearby examples build the boundary. A deep decision tree carves space into many small rectangles. |
| 05 | 50.1 | 10.1 | Mechanism: boundary flexes as n grows 20 to 2,000 | Watch data grow. The fixed-form boundary barely changes shape. The flexible boundary follows new clusters, capturing structure the line must average away. |
| 06 | 62.6 | 10.8 | Prediction cost: formula vs search + memory; tree nuance strip | The bill arrives at prediction. Parametric prediction is a quick formula. Kay nearest neighbors searches stored examples, unless indexed, and memory grows with the dataset. |
| 07 | 75.1 | 10.3 | Trap: non-parametric is not no parameters; hyperparameters | Trap: non-parametric does not mean no parameters. Kay, tree depth, and leaf size are hyperparameters. Effective complexity simply is not fixed in advance. |
| 08 | 87.1 | 9.3 | Parametric wins: little data, extrapolation | Flexible is not always better. With little data, or extrapolating beyond the training range, a sensible fixed form can beat a boundary chasing noise. |
| 09 | 98.1 | 13.3 | Examples table, both families | Know the examples. Parametric: linear and logistic regression, naive Bayes, fixed-size neural networks. Non-parametric: kay nearest neighbors, decision trees, random forests, kernel S V M. |
| 10 | 113.1 | 10.4 | Recap + follow-up: far outside training range | Recap: fixed form, few parameters, fast prediction, versus complexity growing with data. Follow-up: predict far outside the training range. Which family, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above. The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB), and copying the rendered video
stream unchanged (AAC 160k audio).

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
