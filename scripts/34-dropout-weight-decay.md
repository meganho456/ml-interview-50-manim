# ML Interview 50 #34 — Dropout & Weight Decay — Narration Script & Segment Manifest

Video: `ml34_dropout_weight_decay_voiceover.mp4` (127.9s, 1920x1080@30)
Scene: `ml34_dropout_weight_decay.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 294 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "model dot eval" / "Adam W" /
"S G D" / "L two" are spoken, `model.eval()` / AdamW / SGD / L2 are shown).
Mixed loudness-normalized to -16.1 LUFS integrated with true peak -1.5 dB.
Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml34_dropout_weight_decay.srt` (segment-level).
Thumbnail: `ml34_dropout_weight_decay_thumbnail.png` (1280x720). Contact sheet:
`ml34_dropout_weight_decay_contact_sheet.jpg`.

## Accuracy notes

- Dropout masks are illustrative seeded masks applied to hidden units only
  (input/output left on, as stated on screen); each training step shown uses a
  different mask.
- Expected-activation scaling is computed in the scene: activation a = 4,
  p = 0.5, survivor a/(1−p) = 8, E[y] = 0.5·8 + 0.5·0 = 4 = a with inverted
  dropout, versus E[y] = 2 unscaled. Eval uses the full network, y = a.
- Ensemble count is computed: 2^10 = 1,024 masks for n = 10 dropout units;
  the full network at prediction is described as approximating the ensemble
  average (not an exact average).
- Weight shrinkage is simulated in the scene as decay-only
  w ← (1 − ηλ)·w with factor 0.92 per step, gradient step omitted and flagged
  on screen. Starting weights (2.00, −1.50, 0.80, −0.30) become
  (1.32, −0.99, 0.53, −0.20) at step 5, (0.87, −0.65, 0.35, −0.13) at step 10,
  and (0.38, −0.28, 0.15, −0.06) at step 20 — every bar and label is that
  simulation (ghost outlines mark the starting lengths).
- L2 equivalence is stated with the (λ/2)·‖w‖² convention, whose gradient
  contribution is λw, matching SGD weight decay; with Adam the λw term inside
  the gradient is rescaled by adaptive rates, while AdamW applies decay
  directly, decoupled from the gradient.
- "Decay matrices, skip biases and norm scale/shift" is labelled common
  practice, not a universal rule. Eval-trap scores (0.62 / 0.48 / 0.71 vs
  stable 0.78) and the tuning U-curve are flagged illustrative on screen.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.3 | Title / hook: switch neurons off, get stronger? | Randomly switch off neurons during training, and your network gets stronger? Dropout and weight decay are two classic regularizers. One adds noise, the other shrinks weights. Both fight overfitting. |
| 02 | 12.9 | 11.2 | Mechanism: fresh mask each step, keep prob. 1 − p | Dropout: at each training step, keep each unit with probability one minus p, and zero the rest. A fresh random mask every step, so the network that trains keeps changing. |
| 03 | 24.4 | 12.2 | Co-adaptation prevented; redundant robust features | That prevents co-adaptation. No neuron can rely on one partner always being there, so features become redundant and robust, useful alone, not just in one fragile combination. |
| 04 | 37.0 | 12.2 | Ensemble: 2^n masks, 2^10 = 1,024 | Think ensemble. With n dropout units, there are two to the n possible masks, two to the n thinned subnetworks sharing weights. Training samples them; prediction approximates averaging them all. |
| 05 | 49.5 | 14.4 | Inverted scaling: a=4, p=0.5, E[y]=4 | Scaling matters. Inverted dropout divides survivors by one minus p in training. At p equals zero point five, survivors double, so expected activation is unchanged. At test time, use the full network. |
| 06 | 64.3 | 12.5 | Eval trap: model.eval(), batch norm too | The classic trap: forgetting evaluation mode. Leave dropout on at test time and predictions become random and worse. In PyTorch: model dot eval. Batch norm switches behavior there too. |
| 07 | 77.1 | 12.4 | Weight decay: decay-only simulation 0.92/step | Weight decay is simpler: every update also pulls each weight toward zero, in proportion to its size. Big weights shrink fastest in absolute terms. Lambda controls how hard that pull is. |
| 08 | 89.9 | 13.3 | SGD+L2 equivalent; Adam not; AdamW decoupled | For plain S G D, that pull equals an L two penalty. With Adam, it does not: adaptive scaling distorts the decay. Adam W decouples decay from the gradient, which is why it is preferred. |
| 09 | 103.6 | 11.6 | Decay matrices not biases/norm; tune p, λ | Tune both, and choose what to decay. Decay weight matrices, not biases or normalization parameters, as common practice. Too little overfits; too much underfits and slows training. |
| 10 | 115.6 | 12.2 | Recap + follow-up: predictions change every run | Recap: dropout samples subnetworks, inverted scaling calibrates activations, and Adam W decays weights cleanly. Follow-up: predictions change every run. What do you check first? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.1 LUFS / -1.5 dBTP), and copying the rendered video stream unchanged
(AAC 160k audio).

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
