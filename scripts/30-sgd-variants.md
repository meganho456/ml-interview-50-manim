# ML Interview 50 #30 — Stochastic vs Batch vs Mini-Batch Gradient Descent — Narration Script & Segment Manifest

Video: `ml30_sgd_variants_voiceover.mp4` (128.9s, 1920x1080@30, H.264 + AAC 48kHz)
Scene: `ml30_sgd_variants.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and overlaps fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**, en-us). It is
**not** Megan's voice and not a clone of it. A uniform tempo adjustment of **atempo=1.06**
was applied to every segment at mux time (raw narration totalled 130.8s); no other
audio editing. Mixed loudness-normalized to -16.1 LUFS integrated with true peak
-1.5 dB (target -16 LUFS / -1.5 dBTP, two-pass loudnorm). Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml30_sgd_variants.srt` (segment-level).
Thumbnail: `ml30_sgd_variants_thumbnail.png` (1280x720). Contact sheet:
`ml30_sgd_variants_contact_sheet.jpg`.

## Accuracy notes

- All three descent paths are actually simulated in the scene on an illustrative
  (toy) problem: N=512 examples, per-example loss 0.5·[0.6(x−aᵢ)² + 2.4(y−bᵢ)²],
  aᵢ~N(0,1), bᵢ~N(0,0.5), seed 30. Contours are exact level sets of the full-batch
  loss; optimum at (mean a, mean b) ≈ (0.015, 0.036). All variants start at
  (−2.6, 1.35) with the same constant learning rate η=0.25; batches drawn by
  shuffled epochs without replacement (seeds 1/2/3). This is illustrative, not real data.
- Numbers shown come from those runs: start loss 4.12; after 18 updates full batch
  loss 0.006 (18×512=9,216 example-gradients), mini-batch B=32 loss 0.007
  (18×32=576 examples, 16× fewer), SGD B=1 loss ≈0.007 after 18 examples but keeps
  bouncing around the optimum at constant η (48 steps shown; loss at step 48 ≈0.21,
  i.e. it does not settle without LR decay/averaging).
- Gradient-noise variances are empirical, measured in-scene: 4,000 seeded resampled
  batches at the start point, variance of the x-component of the batch gradient:
  B=1 var 0.368 (sd 0.61), B=8 var 0.044 (sd 0.21), B=32 var 0.011 (sd 0.10),
  B=128 var 0.003 (sd 0.05) — consistent with Var ≈ Var₁/B for i.i.d. sampling
  (finite-population correction ignored, negligible here). "Quadruple B, halve sd"
  follows from sd ∝ 1/√B.
- Updates per epoch at N=512 are exact: 1 (B=512), 16 (B=32), 512 (B=1).
- Illustrative/schematic only, labelled on screen: the diminishing-returns /
  critical-batch-size curve (segment 08), the sharp-vs-flat minima cartoon
  (segment 09), the dot rows in segment 02 (truncated), and the GPU grid.
  Critical batch size and linear LR scaling + warmup are presented as heuristics,
  not laws. The small-batch generalization claim is stated carefully: sometimes
  observed, mechanism debated, confounded by learning rate/schedule/training length.

## Segments

Durations below are after the 1.06 tempo adjustment, as heard in the final.

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.8 | Title / hook: three simulated paths on same contours | Same loss valley, three ways down. Full batch glides, stochastic gradient descent zigzags, and mini-batch splits the difference. The only knob is how many examples estimate each gradient. |
| 02 | 12.6 | 11.2 | Update rule w ← w − η·(1/B)Σ∇Lᵢ, B=1/32/512 rows | Every variant uses the same update: weights minus learning rate times the average gradient over a batch of B examples. Change B, and you change noise, cost, and update frequency. |
| 03 | 24.3 | 11.0 | Full batch B=512 smooth path, 18×512=9,216 example-grads | Full batch: B equals all five hundred twelve examples. The gradient is exact for this dataset, so the path is smooth. But eighteen updates cost over nine thousand example gradients. |
| 04 | 35.9 | 10.8 | SGD B=1 zigzag, 18 examples then constant-η bouncing (48 steps) | Stochastic: B equals one. Each step is dirt cheap, and the path lurches toward the valley in just eighteen examples. But at a constant learning rate it keeps bouncing around the optimum. |
| 05 | 47.3 | 11.8 | Mini-batch B=32 vs faded ghosts, 576 vs 9,216 examples | Mini-batch: B equals thirty-two. Slight wobble, mostly smooth, and eighteen updates use five hundred seventy-six examples, sixteen times fewer than full batch. That middle ground is the default. |
| 06 | 59.7 | 11.5 | Variance ~1/B bars measured in-scene (4,000 resampled batches) | Why? Averaging shrinks gradient noise: variance falls roughly like one over B. Quadruple the batch, halve the noise's standard deviation. Early doublings buy a lot; later ones buy little. |
| 07 | 71.8 | 15.5 | Updates/epoch 1 vs 16 vs 512 + GPU parallelism grid | Count updates per epoch. With five hundred twelve examples: full batch updates once, mini-batch sixteen times, stochastic five hundred twelve times. More updates per pass means faster early progress, and batches parallelize beautifully on a G P U. |
| 08 | 87.8 | 13.2 | Trap: critical batch size (schematic), LR scaling + warmup | Trap: bigger batch is not proportionally better. Past a critical batch size, extra examples barely speed convergence, and you get fewer updates per epoch. Scale the batch up, and scale the learning rate too, often with warmup. |
| 09 | 101.6 | 13.5 | Generalization/flat-minima claim debated (schematic cartoon) | You will hear that small-batch noise finds flatter minima and generalizes better. Sometimes it does in practice, but the mechanism is debated and confounded by learning rate and training length. Treat it as an empirical knob, not a law. |
| 10 | 115.7 | 13.1 | Recap trade-off cards + follow-up B 32→256 | Recap: batch size trades gradient noise against update frequency and parallel efficiency. Follow-up: you raise the batch from thirty-two to two hundred fifty-six, same learning rate, same epochs. What changes first? |

Script: 322 words in 10 segments, written to be spoken (numbers spelled as they
should sound). Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist; segments 01–09 were reused
from a previous interrupted attempt, 10 synthesized in this build). The voiced
final was made by tempo-adjusting (1.06×) and delaying each segment to its start
time (`mux_final.py`, adelay+amix), loudness-normalizing (-16 LUFS target,
true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.5 dBTP on the final file),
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
- Known minor imperfections: the "optimum" label is partly crossed by the
  descent paths in segments 01/04/05; several segments hold a finished frame
  for a few seconds while narration completes.
- Review-before-publish only: nothing has been uploaded or published.
