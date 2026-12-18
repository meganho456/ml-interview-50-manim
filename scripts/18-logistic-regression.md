# ML Interview 50 #18 — Logistic Regression & the Sigmoid — Narration Script & Segment Manifest

Video: `ml18_logistic_regression_voiceover.mp4` (127.8s, 1920x1080@30)
Scene: `ml18_logistic_regression.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 277 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.2 LUFS integrated (measured) with true peak -1.5 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml18_logistic_regression.srt` (segment-level).
Thumbnail: `ml18_logistic_regression_thumbnail.png` (1280x720). Contact sheet: `ml18_logistic_regression_contact_sheet.jpg`.

## Accuracy notes

- Sigmoid p = 1/(1+e^-z), computed in code: z=-3 -> 0.047, z=0 -> 0.500,
  z=+2 -> 0.881. Odds are e^z (z=-2/0/+2 -> 0.14/1.00/7.39, p=0.12/0.50/0.88);
  log-odds log(p/(1-p)) = z exactly, so a unit increase in a feature multiplies
  odds by e^w for that feature's weight w.
- The straight line in segment 02 is y = 0.5 + 0.4x through original toy 0/1
  points, so it reads p=1.70 at x=3 and p=-0.70 at x=-3 — outside [0,1].
- The 2D field is sigmoid(w·x+b) on a 13x13 grid; the yellow segment is the
  exact intersection of w·x+b=0 with the plot box. States: w=(1.1,0.7), b=0;
  then b=-1.6 (shift); then w=(-0.5,1.3), b=0.4 (rotate). Scatter is an
  original seeded toy sample, not fitted.
- Log loss for y=1 is -log(p): p=0.99 -> 0.01, p=0.5 -> 0.69, p=0.01 -> 4.61.
- Segment 07 plots, for y=1, log loss log(1+e^-z) (convex in z, hence in w)
  against MSE (1-sigmoid(z))^2, whose gradient vanishes as z -> -infinity
  (the flat plateau); MSE through a sigmoid is non-convex in general.
- Threshold rates come from two Gaussians over predicted p (negatives
  mu=0.35, positives mu=0.65, sd=0.13) via the normal CDF: threshold 0.5
  catches 88% of positives and flags 12% of negatives; 0.3 catches ~100%
  and flags 65%; 0.7 catches 35% and flags 0.4%.
- Separability: steepening curves are sigmoid(k·z) for k=1/3/8, i.e. scaling
  (w,b) up; on separable data log loss keeps decreasing as ||w|| grows, so
  there is no finite optimum without regularization. The ||w||/loss chips
  (2/0.31, 6/0.05, 16/0.004) are illustrative magnitudes for that scaling,
  not a fit to a specific dataset.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.0 | Title / hook: not regression, a probability | Logistic regression is not really regression. It predicts a probability: spam or not, sick or not, buy or not. The sigmoid turns a score into that probability. |
| 02 | 12.7 | 11.1 | Linear score; line escapes [0,1], outlier drag | Start with a linear score: weights times features, plus bias. But a line can output minus two or one point seven. Those are not probabilities, and one outlier can drag it. |
| 03 | 25.2 | 12.4 | Sigmoid traced: z=-3/0/+2 readouts | The sigmoid squashes any score into zero to one. Z equals minus three: about five percent. Zero: exactly fifty. Plus two: eighty-eight percent. Smooth, and always valid. |
| 04 | 39.1 | 10.6 | 2D boundary shifts (bias) and rotates (weights), probability gradient | In two dimensions, the boundary is where z equals zero, probability one half. Bias shifts it; weights rotate it. Colors show probability fading across the line. |
| 05 | 51.1 | 10.6 | Formula, odds table, code | The formula: p equals one over one plus e to the minus z. Log odds equal z, so each weight adds to log odds and multiplies odds by e to the w. |
| 06 | 63.1 | 14.0 | Log loss curve: 0.99/0.5/0.01 costs | Training minimizes log loss. A true positive at p zero point nine nine costs near zero; at zero point five, zero point six nine; confidently wrong at zero point zero one, four point six. |
| 07 | 78.6 | 10.8 | MSE plateau vs convex log loss | Why not mean squared error? Through a sigmoid it becomes non-convex, with flat plateaus and vanishing gradients. Log loss stays convex, so optimization is reliable. |
| 08 | 90.9 | 10.2 | Threshold 0.5/0.3/0.7 on score distributions | Then choose a threshold. Zero point five is only a default. Lower catches more positives but flags more negatives. Set it from the cost of each mistake. |
| 09 | 102.5 | 11.2 | Separability trap: sigmoid steepens, weights blow up | The trap: perfectly separable data. Growing the weights always improves loss, probabilities saturate, and there is no finite optimum. Regularize, or the weights blow up. |
| 10 | 115.2 | 10.9 | Recap + follow-up: ranking vs calibration | Recap: linear score, sigmoid probability, log loss, chosen threshold. Follow-up: your fraud model ranks perfectly, but every probability is too high. What broke? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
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
