# ML Interview 50 #17 — Linear Regression & Least Squares — Narration Script & Segment Manifest

Video: `ml17_linear_regression_voiceover.mp4` (114.0s, 1920x1080@30)
Scene: `ml17_linear_regression.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 266 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.3 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml17_linear_regression.srt` (segment-level).
Thumbnail: `ml17_linear_regression_thumbnail.png` (1280x720). Contact sheet: `ml17_linear_regression_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original: 12 points, y = 1.2 + 0.75x + fixed noise
  ([-0.6, 0.5, -0.3, 0.8, -0.7, 0.2, 0.9, -0.5, 0.4, -0.8, 0.6, -0.2]),
  hardcoded in the scene.
- All fit numbers are computed in code, not typed in: slope w = 0.754,
  intercept b = 1.20, SSE = 4.12, mean ȳ = 6.10, SST = 85.4, R² = 0.952.
  Search-scene SSE counter values are likewise computed at each animated
  (w, b): bad guess (0.10, 5.00) SSE 67.69, halfway (0.45, 3.20) SSE 17.33,
  optimum SSE 4.12, overshoot (1.05, 0.20) SSE 26.93.
- Residual squares are drawn with side proportional to |residual|, so their
  areas are proportional to the squared errors (capped at very large
  residuals during the search animation).
- Outlier scene adds one point at (12, 2.0) and refits exactly: slope drops
  0.75 → 0.51, intercept rises 1.20 → 2.26. Its residual against the clean
  line is -8.25, squared 68.0 — versus clean SSE 4.12 for all 12 points.
- "R² near one / near zero" is the in-sample reading; the on-screen note
  flags that R² is not accuracy and can go negative on new data.
- Multicollinearity coefficients (w₁ = +8.2, w₂ = -7.4 for x₂ ≈ x₁) are an
  illustrative example and are labelled "(illustrative)" on screen.
- Normal equation θ = (XᵀX)⁻¹Xᵀy is shown as the exact closed form;
  `np.linalg.lstsq` in practice solves via SVD/QR rather than literally
  inverting XᵀX, which the code strip does not claim otherwise.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 10.1 | Title / hook: one line, twelve points — best by what rule? Line sweeps to fit | One line, twelve points. Which line is best, and best by what rule? Linear regression and least squares, the model interviewers expect you to derive, not just call. |
| 02 | 11.8 | 10.3 | Model ŷ = w·x + b; rise/run triangle, intercept dot, w/b chips | The model: prediction equals slope times x, plus intercept. Slope is how much y moves per unit of x; intercept is the prediction at x equals zero. |
| 03 | 23.0 | 9.9 | Residuals: vertical segments appear, sign chips | For each point, draw the vertical gap to the line. That signed gap is the residual: positive above, negative below. Vertical, because we are predicting y. |
| 04 | 33.9 | 9.9 | Squares grow on residuals; SSE formula + counter; 0.5² vs 2² | Square every residual and add them up. Squaring kills the sign, punishes big misses far more than small ones, and gives a smooth score: sum of squared errors. |
| 05 | 44.7 | 8.7 | Search: line rotates/slides bad → optimum → overshoot → optimum, residuals shrink, SSE counter | Least squares is a search. Rotate and slide the line and watch the total shrink. It bottoms out at one best line; any move away makes it grow. |
| 06 | 54.9 | 10.1 | Normal equation vs gradient descent cards, bowl descent, lstsq code | Two ways to find it. The normal equation solves it exactly in one shot, great for small data. Gradient descent steps downhill, and scales to huge data. |
| 07 | 66.5 | 9.8 | R²: mean baseline vs line, SST/SSE bars, R² = 0.95 | How good is the fit? R squared compares squared errors with just predicting the mean. Near one, the line explains most variance; near zero, it barely helps. |
| 08 | 77.8 | 11.1 | Assumptions: linearity, homoscedasticity (fan), independence (time) mini-panels | Fine print: the relationship should be linear, errors independent, and their spread roughly constant: homoscedasticity. Break these, and coefficients and p-values can mislead. |
| 09 | 90.4 | 11.5 | Traps: outlier drags slope 0.75 → 0.51; multicollinearity strip | Two traps. One outlier gets squared, so it can drag the whole line. And near-duplicate features, multicollinearity, make coefficients swing wildly even when predictions look fine. |
| 10 | 103.4 | 10.6 | Recap cards + follow-up: outlier + duplicate features, check what first? | Recap: residuals, squared, summed, minimized. Follow-up: one huge outlier and two nearly identical features. What do you check first, and what fix do you reach for? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.3 dBTP),
and copying the rendered video stream unchanged (AAC 160k audio).

## YouTube metadata (draft, not uploaded)

## Linear Regression & Least Squares: Residuals, SSE and R² | ML Interview (17/50)

One line, twelve points — which line is "best"? Residuals shrink live as the line rotates to minimize SSE, then the outlier trap drags it away.

Part of ML Interview 50: animated 2-minute explainers for ML/AI interviews and online assessments.
Playlist: https://www.youtube.com/playlist?list=PLF7eZXQjIDdc

Disclosure: The narration is Kokoro (af_heart), a generic synthetic English voice — it is not Megan's voice and is not a clone or imitation of it. Examples are original. This is an independent study project.

Tags: linear regression, least squares, residuals, SSE, R squared, normal equation, gradient descent, multicollinearity, machine learning interview, ML interview, data science interview, AI interview preparation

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
