# ML Interview 50 #42 — Label Noise & Weak Supervision — Narration Script & Segment Manifest

Video: `ml42_label_noise_voiceover.mp4` (124.6s, 1920x1080@30)
Scene: `ml42_label_noise.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 291 words in 10 segments, written to be spoken. Mixed
loudness-normalized toward -16 LUFS integrated, true peak -1.5 dB (measured -16.1 LUFS, -1.4 dBTP; see mux
output). No tempo adjustment was applied to any segment. Pronunciation was
not verified by ear.
Captions: on-screen caption bar per beat, plus `ml42_label_noise.srt`
(segment-level).
Thumbnail: `ml42_label_noise_thumbnail.png` (1280x720). Contact sheet:
`ml42_label_noise_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original and every number shown is computed in the scene with
  numpy. Blobs: 600 train / 2,000 test (seed 42), class centers at x=∓1.1,
  sd 0.9. Flipping 0/10/20% of training labels (seed 7) and scoring a 5-NN
  on the clean test set gives 89.5% / 87.6% / 83.0% — the flexible model
  degrades as it starts fitting the flips.
- Random noise at 20% flips 120 of 600 labels. Systematic noise flips the
  116 true-class-1 examples in the top subgroup (feature 2 > 0.3), modelling
  one biased annotator; the dashed "false boundary" is schematic and is
  labelled as such on screen.
- Detection: 5-fold out-of-fold logistic regression trained on the 20%-flipped
  labels. Flagging examples where P(opposite of given label) > 0.8 flags 34
  of 600, with 97% precision (truly flipped) and 28% recall of all flips —
  the confident-learning intuition: rank by opposite-label probability and
  audit the top.
- Memorization: a toy MLP (64 hidden units, 2 signal + 10 noise features,
  800 train, 20% flips, Adam lr 0.02, 250 epochs) is actually trained in the
  scene file. Loss on flipped examples first rises, then collapses as they
  are memorized; clean validation accuracy peaks at 85% around epoch 15 and
  falls to about 67% by epoch 250. The early-stopping marker sits at the
  computed peak-validation epoch.
- Label smoothing is shown as y_smooth = (1−ε)·y + ε/K with ε=0.1, K=2,
  giving 0.95/0.05 targets. Robust losses named (MAE, symmetric CE) are
  standard options, not fitted in the toy.
- Gold-set sizes ("example: 100k") and the spam-message labeling-function
  examples are illustrative/schematic.
- Weak supervision toy: 200 examples, 3 labeling functions generated with
  cover/accuracy settings (0.65/0.88, 0.55/0.82, 0.45/0.76), seed 42.
  Computed: coverage 90.5%, overlap (2+ firing) 57.0%, conflict 13.5% of all
  examples (14.9% of covered examples). Per-rule coverage/accuracy:
  LF1 66%/89%, LF2 52%/86%, LF3 44%/82%. Majority vote is 86.7% accurate on
  covered examples.
- Snorkel-style label model: weights w = log(acc/(1−acc)) are 2.05/1.79/1.50.
  On screen it is stated that these weights are shown from toy accuracies,
  whereas in practice a generative label model estimates rule accuracies
  from agreement patterns without ground truth. Example votes +1,−1,+1 give
  score 1.76 and P(y=1)=0.85, computed from those weights.
- Trap: correlated/duplicate labeling functions double-count the same
  evidence, so agreement overstates accuracy; fixes shown are deduplication,
  modelling correlation, or down-weighting clusters.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.20 | 10.8 | Title / hook: 20% flips, 5-NN 89.5% → 83.0% | Your model may be fine, but your labels are lying. Flip ten or twenty percent of training labels, and a flexible model starts learning the mistakes, so clean test accuracy falls. |
| 02 | 11.33 | 12.2 | Random (120/600) vs systematic (116, one subgroup) | Random noise is scattered flips with no pattern. Systematic noise is worse: one annotator, subgroup, or rule is consistently wrong, so the model learns a real-looking but false boundary. |
| 03 | 23.88 | 12.8 | 5-fold OOF, flag P(opposite)>0.8: 34 flagged, 97% precision, 28% recall | To find suspect labels, use cross-validation: predict each example from a model that never trained on it. Confident disagreement, where the model strongly predicts the opposite class, flags likely errors. |
| 04 | 37.03 | 12.6 | MLP loss curves, val peak 85% @ epoch 15 → ~67% | Training loss tells the story over time. Models usually learn clean patterns first, then memorize noisy labels late, so early stopping can stop before that memorization damages generalization. |
| 05 | 50.01 | 12.4 | Cleaning vs robust training; smoothing formula | Then choose: relabel or remove the worst suspects, or train robustly. Label smoothing replaces hard targets with softer ones, so one wrong label cannot demand total confidence from the model. |
| 06 | 62.81 | 11.4 | Gold set: validate/test locked, never train | Keep a small gold set: carefully adjudicated, clean labels used only for validation and final measurement. Never train on it, or your compass quietly becomes part of the map. |
| 07 | 74.58 | 12.0 | Labeling functions vote or abstain (spam example) | When labels are scarce, weak supervision turns heuristics into labeling functions: keyword rules, dictionaries, or old models. Each votes for a class, or abstains when it has no opinion. |
| 08 | 86.95 | 12.1 | Coverage 90.5%, overlap 57.0%, conflict 13.5% | Measure three things on unlabeled data: coverage, how often any rule fires; overlap, how often several fire; and conflict, how often firing rules disagree with each other in practice. |
| 09 | 99.45 | 13.0 | Generative label model, log-odds weights, P(y=1)=0.85 | A Snorkel-style label model estimates each rule's accuracy from agreement patterns, without ground truth, then weights votes accordingly and outputs probabilistic labels for training the downstream final model. |
| 10 | 112.81 | 11.7 | Correlated-rules trap + recap | Trap: correlated rules double-count the same evidence, so agreement looks stronger than it is. Recap: audit labels, protect a gold set, and treat weak labels as noisy evidence. |
