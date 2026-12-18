# ML Interview 50 #33 — Batch Normalization & Layer Normalization — Narration Script & Segment Manifest

Video: `ml33_batch_layer_norm_voiceover.mp4` (130.0s, 1920x1080@30)
Scene: `ml33_batch_layer_norm.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 295 words in 10 segments, written to be spoken
(numbers and Greek letters spelled as they should sound; "γ", "μ = 3.50" etc.
are shown on screen). Mixed loudness-normalized to -16.1 LUFS
integrated with true peak -1.4 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml33_batch_layer_norm.srt` (segment-level).
Thumbnail: `ml33_batch_layer_norm_thumbnail.png` (1280x720). Contact sheet:
`ml33_batch_layer_norm_contact_sheet.jpg`.

## Accuracy notes

- Toy grid is original and fixed in the scene: rows = samples, columns =
  features, X = [[2,1,4,0],[4,3,6,2],[1,5,3,7],[7,2,8,4]].
- Every mean, variance, and normalized value is computed in the scene from
  that grid. Batch norm standardizes feature column f1 = [2,4,1,7] across
  the batch: μ = 3.50, σ² = 5.25 (population variance), σ = 2.29,
  normalized to [-0.65, +0.22, -1.09, +1.53] (mean 0, variance 1).
  Layer norm standardizes sample row s1 = [2,1,4,0] across its features:
  μ = 1.75, σ² = 2.19, σ = 1.48, normalized to
  [+0.17, -0.51, +1.52, -1.18] (mean 0, variance 1).
- Exact form shown: x̂ = (x − μ) / √(σ² + ε), ε ≈ 1e-5, then
  y = γ·x̂ + β with learnable per-feature γ/β (init γ=1, β=0;
  γ=σ, β=μ would undo the normalization, up to ε). The worked example
  uses γ=2, β=1 on the normalized column, giving mean 1 and variance 4.
- Convolutions: batch norm averages per channel over batch × spatial
  positions (stated on screen). Inference uses frozen running averages
  updated during training as μ_run ← (1−m)·μ_run + m·μ_B; forgetting
  eval mode makes predictions depend on batchmates.
- Internal covariate shift is stated carefully: it was the original
  paper's motivation, later work debates it as the mechanism, and the
  safer claims given are smoother optimization, larger usable learning
  rates, and batch-noise regularization for batch norm specifically.
  Distribution and loss-landscape curves are labelled schematics, not data.
- Segments 08 and 09 are tempo-adjusted by 1.05x in the mux only
  (raw Kokoro durations 14.21s and 15.10s); all other segments are
  unmodified Kokoro output.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.8 | Title / hook: same formula, different axis | Why does normalization make deep networks train faster, and why do transformers choose layer norm over batch norm? Same formula, different averaging axis. That axis is the whole interview answer. |
| 02 | 13.4 | 11.7 | Drift/saturation: distribution shifts, flat tails | As lower layers update, inputs to a later layer shift and stretch. Push activations into sigmoid or tanh tails, and gradients nearly vanish. Training chases a moving target. |
| 03 | 25.5 | 13.5 | Formula: x̂ = (x−μ)/√(σ²+ε), mean 0 var 1 | Normalization recenters a group to mean zero, variance one: subtract mu, divide by square root of variance plus epsilon. Epsilon only prevents division by zero. That is the shared core formula. |
| 04 | 39.3 | 12.1 | γ/β: y = γx̂ + β, γ=2 β=1 example | Then learnable gamma and beta rescale and shift: y equals gamma x-hat plus beta. The network can keep a useful scale, or even undo normalization, instead of being forced into it. |
| 05 | 51.8 | 12.7 | BN grid: highlight column f1, μ=3.50 | Batch norm chooses a column: one feature across the batch. This column's mean is three point five, so values are standardized using batchmates. Convolutions also average over spatial positions. |
| 06 | 64.9 | 12.4 | LN grid: highlight row s1, μ=1.75 | Layer norm chooses a row: one sample across its features. This row's mean is one point seven five, with no other sample involved. Same arithmetic, different grouping, different behavior. |
| 07 | 77.7 | 11.8 | Train vs inference running stats trap | The trap is inference. Batch norm trains on batch statistics, but tests on running averages from training. Forget evaluation mode, and predictions depend on whoever else is in the batch. |
| 08 | 89.9 | 13.5 | Choose: small batch / sequences / transformers | Choose by regime. Tiny or correlated batches make batch statistics noisy; variable-length sequences are awkward. Layer norm is batch-independent, so transformers normalize each token across its hidden features. |
| 09 | 103.8 | 14.4 | ICS claim debated; smoother optimization | Careful: the original paper blamed internal covariate shift, but later work debates that mechanism. Safer claims: smoother optimization, larger usable learning rates, and batch-noise regularization for batch norm specifically. |
| 10 | 118.5 | 11.5 | Recap + follow-up: batch size two | Recap: batch norm down a column, layer norm across a row, then gamma and beta rescale. Follow-up: batch size two, predictions change with batchmates. What do you switch, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.1 LUFS / -1.4 dBTP), and copying the rendered video stream unchanged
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
