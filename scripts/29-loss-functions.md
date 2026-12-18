# ML Interview 50 #29 — Loss Functions: MSE vs Cross-Entropy — Narration Script & Segment Manifest

Video: `ml29_loss_functions_voiceover.mp4` (120.4s, 1920x1080@30, H.264 + AAC 48kHz)
Scene: `ml29_loss_functions.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**, en-us). It is
**not** Megan's voice and not a clone of it. No tempo adjustment was applied to any segment.
Script: 292 words in 10 segments, written to be spoken
(numbers spelled as they should sound). Mixed loudness-normalized to -16.1 LUFS
integrated with true peak -1.4 dB (target -16 LUFS / -1.5 dBTP). Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml29_loss_functions.srt` (segment-level).
Thumbnail: `ml29_loss_functions_thumbnail.png` (1280x720). Contact sheet:
`ml29_loss_functions_contact_sheet.jpg`.

## Accuracy notes

- Every curve and number is computed in the scene. For true label y=1 and predicted
  probability p: MSE is defined here as (p−y)² (some texts use ½(p−y)², which halves
  its gradient — the comparison's direction is unchanged) and binary cross-entropy is
  −[y·log p + (1−y)·log(1−p)] = −log p, natural log.
- Values shown: p=0.9 → MSE 0.01, CE 0.11; p=0.5 → 0.25, 0.69; p=0.1 → 0.81, 2.30;
  p=0.01 → 0.98, 4.61. CE → ∞ as p→0; MSE ≤ 1 for p, y in [0, 1]. The CE curve is
  drawn for p ≥ 0.01 on an axis capped at loss = 5.
- Gradients are with respect to the logit z, p = sigmoid(z): d(CE)/dz = p − y exactly
  (the p(1−p) sigmoid derivative cancels the 1/p, 1/(1−p) terms), while
  d(MSE)/dz = 2(p−y)·p(1−p). At p=0.01, y=1: −0.99 vs −0.0196, i.e. about 51×
  smaller (narration says "about fifty times"); bar lengths are to that scale.
  Softmax + CE gradient p − y (one-hot y) is the standard multiclass analogue.
- The accuracy panel is the exact step function for y=1 with a 0.5 threshold: slope 0
  almost everywhere, undefined at the jump, hence not usable for gradient descent.
- Illustrative only: the cat/dog example, price/temperature amounts, the
  p = [0.01, 0.97, 0.02] example, label-smoothing targets 0.9/0.1, and the generic
  loss bowl in segment 02. No real data is used.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 10.8 | Title / hook: 99% cat-is-a-dog, MSE 0.98 vs CE 4.61 | Your model is ninety-nine percent sure this cat is a dog. How hard should training punish that? That choice, mean squared error versus cross-entropy, quietly shapes everything it learns. |
| 02 | 11.4 | 10.8 | Intuition: loss scores wrongness, slope teaches | A loss is a score for being wrong: lower is better. Its slope tells gradient descent how to fix the prediction. Same mistake, different loss, very different lesson for the model. |
| 03 | 22.6 | 10.7 | MSE parabola (p−y)² drawn live, dot 0.9→0.5→0.1 | Mean squared error squares the gap between prediction and truth. For a true label of one, predicting point nine costs point zero one; predicting point one costs point eight one. |
| 04 | 33.7 | 11.5 | CE −[y log p+(1−y) log(1−p)] curve, −log p values | Cross-entropy asks a different question: how much probability did you give the truth? Its cost is minus log p, so point nine costs about point one one, not point zero one. |
| 05 | 45.6 | 12.2 | Prediction slider p 0.5→0.1→0.01, CE explodes, MSE caps | Now slide the prediction toward zero while the truth stays one. Squared error flattens out near one. Cross-entropy keeps climbing: at p equals point zero one, it exceeds four point six. |
| 06 | 58.8 | 12.0 | Sigmoid+CE gradient chain rule cancels to p−y | The gradient is where it really matters. With a sigmoid output, cross-entropy's slope simplifies beautifully to p minus y: prediction minus truth, with no extra shrinking factor attached. |
| 07 | 71.2 | 11.8 | Sigmoid+MSE extra p(1−p), gradient bars 0.99 vs 0.020 | Squared error keeps an extra p times one minus p factor. Confidently wrong at p equals point zero one, its gradient is about fifty times smaller, so learning nearly stalls. |
| 08 | 83.4 | 11.1 | When: regression amounts vs classification probabilities | So use squared error for regression, predicting amounts like price or temperature. Use cross-entropy for classification, when outputs should behave like probabilities that sum to one. |
| 09 | 94.8 | 12.2 | Traps: accuracy step not differentiable; noisy labels, smoothing | Traps: accuracy is not differentiable, so it cannot train by gradient descent. And cross-entropy punishes confident errors brutally, so noisy labels may need label smoothing or clipping. |
| 10 | 107.4 | 12.9 | Recap distance vs surprise + follow-up | Recap: squared error measures distance; cross-entropy measures surprise at the truth. Follow-up: your classifier is confident and wrong, yet barely learning. Which loss and gradient would you inspect first? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`, adelay+amix),
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.1 LUFS / -1.4 dBTP on the final file), and copying the rendered video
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
