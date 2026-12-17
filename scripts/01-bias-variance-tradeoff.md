# 1. Bias–Variance Tradeoff — Narration Script & Segment Manifest

Video: `ml01_bias_variance_tradeoff_voiceover.mp4` (110.4s, 1920×1080@30)
Series: ML Interview 50, pilot #1 of 50.
Voice: a generic synthetic English voice (**Kokoro, af_heart**, speed 1.0,
en-us). It is **not** any real person's voice and not a clone of one.
Script: 257 words in 10 segments, written to be spoken (numbers and
symbols spelled as they should sound). Mixed loudness-normalized to about
−16 LUFS (measured -16.10 LUFS, true peak -1.37 dB).
Pronunciation was not verified by ear.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.3 | 9.2 | Title / hook: 99% train, 70% test | Your model scores ninety-nine percent on training data, but only seventy on the test set. What happened? That gap has a name: the bias variance tradeoff. |
| 02 | 10.9 | 11.5 | Intuition: bias vs variance | Every model makes two kinds of mistakes. Bias is being systematically wrong, like fitting a straight line to a curve. Variance is being jumpy, changing a lot with each new training set. |
| 03 | 24.3 | 7.6 | Data: points around hidden truth + noise | Here are points scattered around a hidden curved pattern, plus noise. Our job is to recover the curve, not memorize the scatter. |
| 04 | 32.6 | 8.0 | Underfit: straight line, high bias | A straight line is too simple. It misses the bend entirely, on training and test data alike. That is high bias: underfitting. |
| 05 | 41.4 | 8.3 | Good fit: gentle curve, sweet spot | A gentle curve follows the real pattern and ignores most of the noise. Training and test error are both low. This is the sweet spot. |
| 06 | 50.4 | 11.3 | Overfit: wiggle through noise, high variance | But keep adding flexibility, and the curve wiggles through every single point, noise included. Training error hits zero, yet new data lands far away. High variance: overfitting. |
| 07 | 63.1 | 12.1 | Error curves vs complexity, U-shaped total | Plot error against complexity. Bias squared usually falls, variance rises, and total test error is U-shaped. The best model sits at the bottom of the U, not at zero training error. |
| 08 | 76.5 | 10.6 | Traps: noise floor; more data cuts variance not bias | Two traps. First, irreducible noise sets a floor that no model can beat. Second, more data mainly reduces variance; it will not fix a biased model class. |
| 09 | 88.4 | 8.8 | Formula: E[(y-f(x))^2] = bias^2 + variance + noise | Formally, expected squared error equals bias squared, plus variance, plus noise. You cannot minimize all three, so you balance the first two. |
| 10 | 98.6 | 9.8 | Recap diagnosis + follow-up question | So diagnose the gap: high training error means bias; a big train-test gap means variance. Follow-up for you: which one does regularization attack? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` … `10.mp3`, matching the numbers above. The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(−16 LUFS target, true-peak ceiling −1.5 dB), and copying the rendered video
stream unchanged (AAC 160k audio). Captions: `ml01_bias_variance_tradeoff.srt`
(one cue per segment, readable form of the spoken text) plus burned-in
caption bars that follow the same beats.

## Accuracy notes

- The decomposition E[(y − f(x))²] = bias² + variance + noise is the standard
  squared-loss bias–variance decomposition (expectation over training sets
  and noise). "Bias squared usually falls, variance rises" is stated with
  "usually" because it is a heuristic, not a theorem (e.g. double descent).
- More data mainly reduces variance, not the bias of a fixed model class;
  irreducible noise is a floor no model can beat. Error-bar values in the
  fit scenes are labeled illustrative on screen.

## Regenerating narration later

The numbered segments and this manifest are kept so the narration can be
regenerated with the same (or another) synthetic voice engine if needed:
synthesize each segment above as its own file named `01`, `02`, … `10`,
aiming roughly for the durations above (±1 second is fine), then
loudness-normalize, place each at its start time, and re-mux onto the same
video — the picture does not need to be re-rendered. No voice cloning is
set up or used. Synthetic-voice disclosure should accompany any published
video.

## Notes

- Keep this manifest with the video: it is the single source of truth for
  what is said, when, and which file replaces which segment.
- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- Review-before-publish only: nothing has been uploaded or published.
