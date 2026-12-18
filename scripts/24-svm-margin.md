# ML Interview 50 #24 — Support Vector Machines & the Margin — Narration Script & Segment Manifest

Video: `ml24_svm_margin_voiceover.mp4` (117.5s, 1920x1080@30)
Scene: `ml24_svm_margin.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 261 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.4 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml24_svm_margin.srt` (segment-level).
Thumbnail: `ml24_svm_margin_thumbnail.png` (1280x720). Contact sheet: `ml24_svm_margin_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original, built in (s, t) coordinates with s the signed distance
  along u = (0.8, 0.6): blue points at s >= 0.9, orange at s <= -0.9, exactly
  three points at |s| = 0.9 (the support vectors). The convex-hull gap is
  exactly 1.80, so the max-margin street width is 1.80 = 2/||w|| with w = u/0.9.
  The "narrow" comparison street has width 0.50 and hugs the blue class.
- Hard-margin objective shown: minimize 1/2||w||^2 subject to y(w·x + b) >= 1;
  margin width 2/||w||.
- Hinge loss max(0, 1 - m), m = y·f(x): m = -1, 0, +0.5, +1 give losses
  2.0, 1.0, 0.5, 0.0, computed in-scene.
- Soft margin adds one orange outlier inside the street (s = 0.45). The (w, b)
  shown for C = 0.05 / 0.3 / 10 were solved numerically offline (BFGS on
  1/2||w||^2 + C·sum hinge); street width, total hinge, violations and errors
  on screen are recomputed in-scene from those solutions:
  C = 0.05 → width 3.52, hinge 3.55, 10/13 violations, 1 error;
  C = 0.3 → width 1.99, hinge 1.56, 3/13 violations, 1 error;
  C = 10 → width 1.96, hinge 1.55, 3/13 violations, 1 error.
  The outlier stays misclassified at every C shown — soft margin pays its
  hinge loss instead of obeying it.
- Kernel lift: inner ring r = 0.55 → z = x^2 + y^2 = 0.30; outer ring
  r = 1.55 → z = 2.40; the plane z = 1.2 separates them. Lifted dots have
  small schematic jitter in r/z for visibility.
- RBF contours are the zero level set of sum_i y_i·exp(-gamma·||x - x_i||^2)
  with unit alphas (an SVM-like kernel score, not a fitted dual solution),
  traced on a grid in-scene: gamma = 0.45 gives a smooth loop around the blue
  cluster inside an orange ring; gamma = 4.0 shrinks and scallops onto points.
- Traps: unscaled features (income $0–50,000 vs ratio 0–1) dominate distance,
  so standardize first; boundary distance/score is not a probability —
  calibrate (Platt / isotonic) on held-out data.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 10.3 | Title / hook: many separating lines, widest street | Many lines separate these classes perfectly. Which survives new data? A support vector machine chooses the widest empty street between them. That width is the margin. |
| 02 | 12.0 | 9.3 | Street widening: narrow 0.50 → max margin 1.80 | A line hugging one class leaves no room for noise. Slide and rotate it until the street is widest. Same training accuracy, far more safety. |
| 03 | 22.2 | 11.2 | Support vectors on edges; 2/||w||; far point moves | Only the closest points touch the street edges: the support vectors. They alone define the boundary; move a far point and nothing changes. Width equals two over norm w. |
| 04 | 34.9 | 9.8 | Hinge loss curve and values | Real data overlaps, so charge for intrusions. Hinge loss is zero beyond the margin, then grows linearly inside it. Correct but close still pays. |
| 05 | 46.1 | 11.6 | Soft margin formula; small C, wide street, outlier | Soft margin balances width against violations: one half norm w squared, plus C times total hinge loss. Small C tolerates violations and keeps the street wide. |
| 06 | 58.6 | 11.3 | C slider: street narrows, hinge falls | Raise C and violations get expensive: the street narrows and shifts for awkward points. Too large, and one outlier hijacks the boundary. Tune C by cross-validation. |
| 07 | 71.4 | 9.3 | Kernel lift: ring, z = x^2 + y^2, plane | If no line works, lift the data. A ring around a cluster fails in two dimensions; add height x squared plus y squared, and a plane separates them. |
| 08 | 82.2 | 9.5 | RBF loop; gamma too large hugs points | The kernel trick computes that lift implicitly, through similarities. An R B F boundary curves around clusters, but too much gamma shrinks it into islands. |
| 09 | 93.2 | 10.7 | Traps: scaling; score is not probability | Two traps: unscaled features distort distance, so standardize first. And distance from the boundary is not a probability; calibrate on held-out data if you need one. |
| 10 | 105.4 | 10.6 | Recap + follow-up: overlapping, unscaled — fix first? | Recap: widest street, support vectors on its edges, hinge loss, C sets the price, kernels curve it. Follow-up: overlapping, unscaled data: what do you fix first? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.4 dBTP),
and copying the rendered video stream unchanged (AAC 160k audio;
`make_final.py` reproduces the mux from a rendered
`media/videos/ml24_svm_margin/1080p30/SvmMarginVideo.mp4`).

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
- Draft contact-sheet inspection caught clipped left-panel titles and a
  near-straight RBF boundary; both were fixed (centered/fitted titles,
  cluster-in-ring RBF data) before the final render.
- Review-before-publish only: nothing has been uploaded or published.
