# ML Interview 50 #36 — Early Stopping & Checkpointing — Narration Script & Segment Manifest

Video: `ml36_early_stopping_voiceover.mp4` (121.2s, 1920x1080@30, H.264 + AAC 160k 48kHz)
Scene: `ml36_early_stopping.py` (Manim 0.19.1, no LaTeX, Text only; draft-inspected
at 480p15 via contact sheet, overlap/clipping fixes applied, then rendered
1080p30; final contact sheet and spot frames re-inspected)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it. Synthetic-voice disclosure should
accompany any published video.
Script: 291 words in 10 segments, written to be spoken (numbers spelled as they
should sound). Mixed loudness-normalized in two passes to -16 LUFS integrated,
true-peak ceiling -1.5 dB; measured on the final file at -16.1 LUFS / -1.4 dBTP.
No tempo adjustment was applied to any segment. Pronunciation was not verified
by ear.
Captions: on-screen caption bar per beat, plus `ml36_early_stopping.srt`
(segment-level). Thumbnail: `ml36_early_stopping_thumbnail.png` (1280x720).
Contact sheet: `ml36_early_stopping_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original and every number shown is computed in the scene with
  numpy (seed 36, 30 epochs): train loss = 0.08 + 1.35·exp(-0.22·(epoch-1))
  plus Gaussian noise (sd 0.012); validation loss = 0.32 + 0.95·exp(-0.28·
  (epoch-1)) + 0.0016·max(0, epoch-9)^2 plus the same-scale noise. Curves,
  snapshot bars and comparison bars are plotted from those computed values.
- Computed results: validation minimum at epoch 13 (val 0.357, shown 0.36);
  epoch-30 validation 1.026 (shown 1.03, 2.9x the best); epoch-30 train loss
  0.089 (shown 0.09). Snapshot values: epoch 5 train 0.65 / val 0.62, epoch 13
  train 0.17 / val 0.36, epoch 25 train 0.07 / val 0.73.
- The early-stopping rule is actually run on the curve in code (patience 4,
  min_delta 0.01): checkpoints save on epochs 1-10, 12, 13 (epoch 11 does not
  improve, so no save); epochs 14-17 (val 0.394, 0.408, 0.402, 0.422) increment
  the counter to 4/4 and training stops at epoch 17, leaving 13 epochs unrun.
  The grey "epochs 18-30: never run" continuation is the same computed curve,
  drawn faded to show what was avoided.
- Min-delta scene: threshold best - δ = 0.357 - 0.01 = 0.347; the epoch-14
  candidate 0.394 is not below it, so the counter increments, as shown.
- Schematic/illustrative only: the jagged noisy-validation mini-curve in the
  traps scene (drawn shape, no numbers claimed) and the plateau-then-drop
  follow-up scenario in the recap (posed as a question, not plotted data).
  Checkpoint file contents (weights / optimizer / scheduler / RNG / data
  order, best vs latest, atomic save) are standard practice, not measured.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.0 | Title / hook: curves sweep, best epoch 13 val 0.36 vs 1.03 | Training longer is not always training better. Watch validation loss fall, bottom out, then climb while training loss keeps dropping. Early stopping catches that turn and keeps the best model. |
| 02 | 12.6 | 12.2 | Intuition: snapshot cards epochs 5 / 13 / 25 with computed bars | Think of each epoch as a snapshot. Early epochs learn broad patterns that generalize. Later epochs memorize quirks of the training set, so unseen examples start getting worse, not better. |
| 03 | 25.1 | 11.8 | Mechanism: train curve, validation dots sweep, best marked | So split off validation data and score it after every epoch. Here training loss falls toward zero point zero nine, but validation loss bottoms at epoch thirteen, then rises. |
| 04 | 37.2 | 11.9 | Checkpoint timeline epochs 1-17, save ticks, epoch 11 no save | Whenever validation improves, save a checkpoint: the weights, optimizer state, epoch, and best score. That snapshot, not the final weights, is the model you will eventually restore and ship. |
| 05 | 49.5 | 11.4 | Patience counter 1/4 to 4/4, stop at 17, 13 epochs saved | Patience says how many non-improving epochs you tolerate. With patience four, epochs fourteen through seventeen fail to beat the best, so training stops at seventeen instead of thirty. |
| 06 | 61.3 | 11.2 | Min-delta rule: best 0.357, threshold 0.347, candidate 0.394 | Add a minimum delta so tiny wiggles do not reset patience. Improvement must beat best minus delta; otherwise the counter increments, and training stops when it reaches patience. |
| 07 | 72.8 | 11.8 | Restore best: 0.36 vs 0.42 at stop vs 1.03 at epoch 30 | Stopping alone is not enough, because the current weights are already worse. Restore the checkpoint from epoch thirteen: validation loss zero point three six, not one point zero three at thirty. |
| 08 | 85.0 | 11.5 | Traps: test-set leakage, noisy validation, the fix | Traps: never early-stop on the test set, or it stops being a fair test. Noisy validation can stop too soon, so use enough validation data, smoothing, or a sensible patience. |
| 09 | 97.0 | 11.0 | Full checkpoint state, best vs latest, atomic save | Checkpoint the full state, not just weights, if you may resume: optimizer, scheduler, random seeds, and data order matter. Save atomically, and keep the best and latest separately. |
| 10 | 108.3 | 12.8 | Recap + follow-up: plateau then late drop, choose patience | Recap: monitor validation, checkpoint improvements, count patience, restore the best. Follow-up: validation plateaus, then drops again late. How would you choose patience without peeking at the test set? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`, MARKS from the
render log, starts = mark + 0.2s), mixing, loudness-normalizing (-16 LUFS
target, true-peak ceiling -1.5 dB), and copying the rendered video stream
unchanged (AAC 160k audio).

## Regenerating narration later

Synthesize each segment above as its own file named `01` ... `10`, aiming
roughly for the durations above, then loudness-normalize, place each at its
start time, and re-mux onto the same video — the picture does not need to be
re-rendered. No voice cloning is set up or used.

## Notes / imperfections

- Pronunciation was not verified by ear; numbers and terms are spelled as
  spoken in the script, but Kokoro's rendering of e.g. "non-improving" and
  "atomically" is unheard.
- Sync is beat-level: a segment may start a second or so before or after the
  exact visual it describes; on-screen captions carry the exact beat. Some
  scenes hold their final frame for a few seconds while narration finishes
  (notably the recap follow-up).
- The toy loss curves are a constructed example (exponential decay plus a
  quadratic overfitting rise), not a real training run; the rule, counter and
  all displayed numbers are computed from them exactly as described above.
- Review-before-publish only: nothing has been uploaded or published.
