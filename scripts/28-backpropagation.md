# ML Interview 50 #28 — Backpropagation — Narration Script & Segment Manifest

Video: `ml28_backpropagation_voiceover.mp4` (125.2s, 1920x1080@30)
Scene: `ml28_backpropagation.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and layout overlaps fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 317 words in 10 segments, written to be spoken
("d L by d w" is spoken, "dL/dw" is shown). No tempo adjustment was needed;
every segment fits its beat unmodified. Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.4 dB (target -16 / -1.5, two-pass).
Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml28_backpropagation.srt`
(segment-level). Thumbnail: `ml28_backpropagation_thumbnail.png` (1280x720).
Contact sheet: `ml28_backpropagation_contact_sheet.jpg`.

## Accuracy notes

- Tiny neuron computed in-scene: x=2, w=0.5, b=0, z=wx+b=1,
  a=tanh(z)=0.761594, y=0, L=0.5(a-y)^2=0.290013.
- Gradient chain computed analytically in-scene: dL/da=a-y=0.761594,
  da/dz=1-a^2=0.419974, dL/dz=0.319877, dz/dw=x=2, dL/dw=0.639700
  (shown rounded to 0.762 / 0.420 / 0.320 / 0.640). The scene asserts this
  against a central finite difference (eps=1e-6) at import time; agreement
  to <1e-6.
- Update step recomputed from the same functions: w <- 0.5 - 0.1 x 0.639700
  = 0.436030 (shown 0.436); forward recompute gives L=0.246696 (shown 0.247).
  Loss bars are drawn proportional to these values.
- Branching example computed in-scene: h=1, p=2h=2, q=0.5h^2=0.5, L=pq=1.
  Via p: (dL/dp=q=0.5)(dp/dh=2)=1. Via q: (dL/dq=p=2)(dq/dh=h=1)=2.
  dL/dh=1+2=3, asserted against a central finite difference at import time.
- Per-layer formulas shown are the standard ones for a feed-forward net:
  delta^(l) = (W^(l+1)^T delta^(l+1)) elementwise-times sigma'(z^(l)) and
  dL/dW^(l) = delta^(l) (a^(l-1))^T. The large network diagram is
  illustrative structure only; no values are claimed for it, and the
  "1,000,000 weights" hook is a round illustrative figure.
- Cost comparison is the standard one: one-sided finite differences need
  P+1 forward passes for P parameters (central differences would need 2P);
  reverse-mode backprop gets all P gradients in one forward plus one
  backward pass, at the cost of caching activations (memory), as noted
  on screen.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 10.7 | Title / hook: one loss, a million weights, who gets blame | A network can have a million weights but only one loss number. Which weights caused the error, and by how much? Backpropagation answers that for every weight, in one backward sweep. |
| 02 | 11.3 | 10.5 | Intuition: credit assignment, forward cache, backward local question | The idea is credit assignment. Run forward to compute the loss, then run gradients backward, asking at each step: if this value nudged up, how much would the loss move? |
| 03 | 22.1 | 15.0 | Forward: x=2, w=0.5, z=1, a=tanh(z)=0.762, L=0.290 | Take one tiny neuron. Input x equals two, weight w equals zero point five, so z equals one. Activation a is tanh of z, about zero point seven six. Target zero: loss about zero point two nine. |
| 04 | 37.5 | 11.2 | Formula: dL/dw = (dL/da)(da/dz)(dz/dw), three local pieces | We want d L by d w. The chain rule splits it into three local pieces: loss to activation, activation to z, and z to weight. Each piece is easy alone. |
| 05 | 49.0 | 14.0 | Backward: 0.762 x 0.420 = 0.320, x 2 = gradient 0.640 | Now flow backward. d L by d a is zero point seven six. Multiply by the tanh derivative, zero point four two: zero point three two. Multiply by x, two: gradient zero point six four. |
| 06 | 63.4 | 13.1 | Update: w 0.5 -> 0.436 at lr 0.1, loss 0.290 -> 0.247 | That gradient is the update signal. With learning rate zero point one, w moves from zero point five to zero point four three six. Recompute forward: loss falls to zero point two four seven. |
| 07 | 76.9 | 12.6 | Scaling: cache activations, per-layer delta rule, autodiff bookkeeping | In a big network, nothing changes conceptually. Cache activations on the forward pass, reuse them backward. Every node needs only its local derivative and the gradient arriving from downstream. |
| 08 | 89.9 | 10.8 | Trap: branching node sums paths, contributions 1 + 2 = 3 | Here is the trap. If one value feeds two paths, its gradient is the sum over both paths, never just one. Here the contributions are one and two, so the total is three. |
| 09 | 101.1 | 11.1 | Cost: finite differences P+1 forwards vs 1 forward + 1 backward; gradcheck + memory | That is why backprop beats finite differences. Perturbing each weight needs a fresh forward pass per parameter. Backprop gets all gradients for roughly one forward plus one backward. |
| 10 | 112.6 | 12.6 | Recap + follow-up: shared weight across time steps | Recap: forward to compute and cache, backward multiplying local derivatives, sum at branches, step downhill. Follow-up: one weight is shared across every time step. How is its gradient computed? |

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
