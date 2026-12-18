# ML Interview 50 #27 — Neural Networks: Forward Pass & Activations — Narration Script & Segment Manifest

Video: `ml27_neural_networks_voiceover.mp4` (122.4s, 1920x1080@30)
Scene: `ml27_neural_networks.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 303 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "reh-loo" is spoken,
"ReLU" is shown, "zee" is spoken for z). Mixed loudness-normalized to -16.1 LUFS
integrated with true peak -1.4 dB.
Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml27_neural_networks.srt` (segment-level).
Thumbnail: `ml27_neural_networks_thumbnail.png` (1280x720). Contact sheet:
`ml27_neural_networks_contact_sheet.jpg`.

## Accuracy notes

- Toy network is original: 3 inputs x = (+1.0, +0.5, −1.0), 4 hidden ReLU
  neurons, 2 softmax outputs, with the W1 (4×3), b1, W2 (2×4), b2 weights
  shown on screen. Every number is computed in the scene with numpy:
  z1 = (+0.40, −0.70, +1.35, +1.45), a1 = ReLU(z1) = (0.40, 0.00, 1.35, 1.45),
  z2 = (+1.16, −0.13) (exact −0.125), softmax p = (0.78, 0.22)
  (exact 0.783 / 0.217). The one-neuron scene is hidden neuron 1 of the same
  network, so its z = 0.40 agrees with the layer and forward-pass scenes.
- Activation curves are plotted from their exact definitions over z ∈ [−4, 4]:
  sigmoid σ(z) = 1/(1+exp(−z)) with range (0, 1), tanh with range (−1, 1),
  ReLU(z) = max(0, z) with slope 0 for z < 0 and slope 1 for z > 0
  (gradient at exactly z = 0 is a convention, not shown). "Flat tails ⇒
  gradient ≈ 0" is the vanishing-gradient mechanism for sigmoid/tanh.
- Dead ReLU example is hidden neuron 2 of the toy network (z = −0.70 → a = 0
  on this input). Calling it "dead" is illustrative: a neuron is only truly
  dead if z < 0 for (essentially) every input, which one input cannot prove.
  The Leaky ReLU slope 0.01 shown is a common illustrative value, not a
  universal constant.
- The ring-vs-disk scatter in the nonlinearity scene is an original
  illustrative dataset (seed 27; 16 inner points, 24 outer points). The green
  circle is drawn to show a curved boundary separating the classes; it is
  **not** a trained network's decision boundary, and no network was trained
  for this video. The claim shown is only that no single straight line
  separates a ring from its disk, while a closed curve can.
- Linear-collapse trap is exact algebra, and the merged numbers are computed
  in the scene: W′ = W2 @ W1 = [[+1.16, −0.70, −0.47], [−0.98, +1.65, +0.12]],
  b′ = W2 @ b1 + b2 = [+0.30, −0.41]. Stacking more purely linear layers
  (affine maps) always composes to a single affine map W′x + b′.
- "ReLU or a variant in hidden layers, sigmoid for one probability, softmax
  for competing classes, linear for regression" is standard practice guidance,
  not a theorem; GELU is named on screen as a common variant.
- No tempo adjustment was applied to any segment in the mux; all segments are
  unmodified Kokoro output placed at their start times.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.4 | Title / hook: 100 layers, still a straight line? | Stack a hundred layers of a neural network, and without one small ingredient, you still only have a straight-line model. That ingredient is the activation function. Here is the forward pass. |
| 02 | 12.0 | 11.9 | One neuron: weights, bias, z = 0.40, a = 0.40 | Picture one neuron. It takes numbers in, multiplies each by a learned weight, adds them up, adds a bias, then passes the result through an activation. That is the whole trick, repeated. |
| 03 | 24.3 | 10.8 | Layer formula z = Wx + b, a = f(z), matrices shown | For a whole layer, write it in matrix form. Zee equals W times x plus b: the weighted sums. Then a equals f of zee: apply the activation to each one. |
| 04 | 35.4 | 10.7 | Animated forward pass 3-4-2, softmax 0.78 / 0.22 | Watch a forward pass. Inputs light up, signals flow along the weights, each hidden neuron computes its sum, applies reh-loo, and passes a number onward, until the output appears. |
| 05 | 46.5 | 12.0 | Sigmoid / tanh curves traced, flat tails, vanishing gradients | Classic activations squash. Sigmoid maps any number into zero to one. Tanh maps into minus one to one, centered at zero. Both flatten at the extremes, so gradients can vanish. |
| 06 | 58.9 | 12.8 | ReLU curve, slope 0/1, dead ReLU, Leaky fix | The modern default is reh-loo: keep positives, zero out negatives. It is cheap, and its gradient is one for active neurons. But a neuron stuck negative outputs zero forever: dead reh-loo. |
| 07 | 72.1 | 13.3 | Why nonlinearity: ring vs disk, boundary bends | Why insist on nonlinearity? Each activation bends the space, so stacked layers can carve curved boundaries and compose simple features into complex ones. Straight lines alone cannot bend around data. |
| 08 | 85.8 | 12.1 | Trap: linear layers collapse to W′x + b′, numbers shown | Here is the trap. Stack linear layers and they collapse: W two times, in brackets, W one x plus b one, plus b two, is just one new matrix and bias. Depth adds nothing. |
| 09 | 98.3 | 11.9 | Practice: ReLU hidden, sigmoid, softmax, linear | In practice: reh-loo, or a variant, in hidden layers. Sigmoid for a single probability, softmax for competing classes, and no activation, or linear, for plain regression outputs. |
| 10 | 110.6 | 11.8 | Recap + follow-up: 50 layers, no activations | Recap: weighted sum, bias, activation, repeat layer by layer. Follow-up: your network has fifty layers but no activations. How powerful is it, and what single change fixes it? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.1 LUFS / -1.4 dBTP),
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
- Review-before-publish only: nothing has been uploaded or published.
