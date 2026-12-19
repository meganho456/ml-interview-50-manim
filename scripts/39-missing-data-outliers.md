# ML Interview 50 #39 — Handling Missing Data & Outliers — Narration Script & Segment Manifest

Video: `ml39_missing_outliers_voiceover.mp4` (128.6s, 1920x1080@30, H.264 + AAC 48kHz)
Scene: `ml39_missing_outliers.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 310 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "I Q R" and "Q one" are
spoken, "IQR" and "Q1" are shown). Mixed loudness-normalized to -16.1 LUFS
integrated with true peak -1.5 dB. No tempo adjustment was applied to any
segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml39_missing_outliers.srt`
(segment-level). Thumbnail: `ml39_missing_outliers_thumbnail.png` (1280x720).
Contact sheet: `ml39_missing_outliers_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original and every number shown is computed in the scene with
  numpy (seed 39 unless noted).
- Drop cost: 200 rows x 6 columns, each cell missing independently with
  p = 0.08. Computed: 8.4% of cells missing, 41.0% of rows incomplete,
  118 complete rows remain. The 100-square grid is a schematic picture drawn
  to the computed 41% rate (labelled as such on screen), not the literal rows.
- MNAR income: 1,000 incomes from a lognormal (median ~$60k, sigma 0.65);
  missing probability is logistic in log-income, so high earners refuse more.
  Computed missing rate by income quintile: 3.5% / 15.0% / 17.0% / 27.5% /
  50.5% (shown rounded as 4/15/17/28/50%). True mean income $75.0k vs
  observed mean $64.2k (shown as $75k / $64k). This is a simulation of the
  mechanism, labelled "(1,000 simulated)" on screen — not survey data.
- Mean imputation: 200 values from N(50, 10), 49 missing (30% missing at
  random by design; 24.5% realized). Observed mean 49.44, observed sd 9.10;
  after filling the 49 blanks with the mean, sd falls to 7.90 — the variance
  shrinkage shown. The histogram spike is the actual filled bin count.
- KNN imputation: 40 age/income points (income = 28 + 0.9*age + noise).
  For a 38-year-old with missing income, the 3 nearest ages are 36.95,
  38.17, 38.34 with incomes $48.7k/$60.3k/$47.9k; their mean, $52.3k
  (shown as $52k), is the imputed value plotted.
- Outliers: 180 lognormal transaction amounts (median ~$33) plus 3 planted
  fraud amounts $850 / $1,200 / $2,100. Computed Q1 $24.3, median $33.6,
  Q3 $47.9, IQR $23.6, upper fence Q3 + 1.5*IQR = $83.2 (shown as $83);
  10 points sit above the fence (7 ordinary tail points + 3 fraud). Lower
  fence is negative (-$11), so no low outliers — only the upper fence is drawn.
  Mean $60.1, sd $185.2, so $850 is only z = 4.3 — the masking point made
  on screen. Amounts are plotted on a labelled log scale so the fraud points
  fit; jitter is cosmetic (seed 4).
- Winsorizing: cap at the computed 98th percentile, $103.6 (shown as $104),
  clips 4 points and brings sd from $185 to $20.9 (shown as $185 -> $21).
- Schematic/illustrative only: the mechanism cards (sensor/app-survey/income
  examples), the title table, the treatment cards' text, and the
  delete-vs-flag chips. "Some tree libraries handle missing values natively"
  refers to XGBoost/LightGBM-style learned default directions, as shown.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 10.7 | Title / hook: blank cell or wild value — error or signal? | A blank cell and a wild outlier can quietly wreck a model, or they can be the signal itself. Handling missing data and outliers starts with asking why they look that way. |
| 02 | 11.3 | 12.6 | MCAR / MAR / MNAR mechanism cards | Missing completely at random means no pattern. Missing at random depends on observed fields, like age. Missing not at random depends on the hidden value itself, so simple fixes can bias everything. |
| 03 | 24.2 | 12.1 | MNAR income trap: quintile bars 4%->50%, $75k true vs $64k observed | Classic trap: high earners skip the income question because income is high. That is missing not at random, and filling in the average systematically understates exactly the people who refused. |
| 04 | 36.7 | 11.7 | Drop cost: 8.4% cells, 41% rows, 118/200 complete | Dropping rows feels clean, but costs data fast. Here only eight percent of cells are missing, yet forty-one percent of rows are incomplete. Dropping a mostly-empty column may be cheaper. |
| 05 | 48.8 | 12.4 | Mean/median/mode + indicator; sd 9.10 -> 7.90 spike | Mean, median, or mode imputation is a fast baseline, but repeated averages shrink variance. Add a missingness indicator, so the model can learn that being missing itself carries information. |
| 06 | 61.6 | 13.8 | KNN ($52k), iterative, model-based, native trees, train-only | Stronger options borrow from other columns: K nearest neighbors, iterative imputation, or a regression model. Some tree libraries handle missing values natively. Whatever you fit, fit it on training data only. |
| 07 | 75.7 | 13.6 | Detect: IQR fence $83 flags 10; $850 is only z = 4.3 | For outliers, start by detecting, not deleting. Z-scores flag points many standard deviations out, while the interquartile range gives fences: Q one minus, and Q three plus, one point five I Q R. |
| 08 | 89.7 | 13.2 | Treat: winsorize $104 / log / robust; delete proven errors only | Then choose a treatment: clip or winsorize extremes, log-transform skewed amounts, or use robust losses and models. Deleting is for proven errors, like a negative age or a duplicated sensor glitch. |
| 09 | 103.3 | 11.6 | Fraud trap: rare is not wrong, flag/model the extremes | But rare is not wrong. In fraud detection, the extreme transaction is the signal you are hunting. Delete every outlier and you may delete the very cases the model exists to catch. |
| 10 | 115.4 | 13.2 | Recap + follow-up: MNAR income, what bias remains? | Recap: diagnose the mechanism, impute inside the pipeline, detect outliers, then treat them deliberately. Follow-up: income is missing mostly for high earners. What do you do, and what bias remains? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`, MARKs from
the final render + 0.2s), mixing, loudness-normalizing (-16 LUFS target,
true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.5 dBTP on the final),
and copying the rendered video stream unchanged (AAC 160k audio).

## Known imperfections

- Pronunciation was not verified by ear (e.g. "winsorize", "MNAR" is never
  spoken as an acronym — the narration spells the mechanisms out).
- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- The KNN target dot overlaps one neighbor dot in the scatter; the label
  and dashed links still identify the three neighbors.
- Narration says "eight percent of cells" while the screen shows the exact
  computed 8.4%.

## Regenerating narration later

Synthesize each segment above as its own file named `01` ... `10`, aiming
roughly for the durations above, then loudness-normalize, place each at its
start time, and re-mux onto the same video — the picture does not need to be
re-rendered. No voice cloning is set up or used. Synthetic-voice disclosure
should accompany any published video.

## Notes

- Keep this manifest with the video: it is the single source of truth for
  what is said, when, and which file replaces which segment.
- Review-before-publish only: nothing has been uploaded or published.
