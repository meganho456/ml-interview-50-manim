# ML Interview 50 #25 — K-Means Clustering — Narration Script & Segment Manifest

Video: `ml25_kmeans_voiceover.mp4` (128.1s, 1920x1080@30)
Scene: `ml25_kmeans.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 303 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "k-means plus plus" is
spoken, "k-means++" is shown). Mixed loudness-normalized to -16.1 LUFS
integrated with true peak -1.4 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml25_kmeans.srt` (segment-level).
Thumbnail: `ml25_kmeans_thumbnail.png` (1280x720). Contact sheet:
`ml25_kmeans_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original: 54 points from three Gaussian blobs (seed 25,
  sd 0.6, centers (-2.0, 0.9), (-0.4, -1.2), (2.2, 0.9)), generated in the scene.
- Every assignment, centroid position, and inertia value is computed in the
  scene by actually running Lloyd's algorithm on those points. Inertia is the
  sum of squared Euclidean distances to the assigned centroid, recomputed
  after each assignment step: 249.4 → 69.2 → 36.7 → 36.5 over iterations 1–4
  (the counter shows 249.4, then 69.2 / 36.7 / 36.5 as centroids move).
- Initialization sensitivity is a real second run from starting centroids
  (1.88, 1.25), (-1.87, 1.23), (2.97, 1.55) — two starts inside one blob —
  converging to inertia 92.9 with cluster sizes 13/35/6, versus 36.5 for the
  spread-out start. Ghost markers show the starting centroids.
- K-means++ seeding shown is P(next center = x) ∝ D(x)² with D(x) the distance
  to the nearest already-chosen center; point size/color in that scene encode
  D² to the first chosen center. The three centers shown are the data points
  nearest each blob center, illustrating a spread outcome, not a sampled draw.
- Elbow inertias for K = 1..7 are the best of 25 seeded k-means++ runs per K
  (237.6, 97.7, 36.5, 30.1, 23.9, 19.7, 15.0), computed in the scene.
  Silhouette mean s = 0.62 is computed from the K=3 solution.
- Outlier trap: the before/after centroid markers are the actual means of the
  8 mini points, and of those 8 plus the red outlier.
- Moons are an original two-crescent toy set (84 points, seed 7) clustered
  with K=2 by the same Lloyd code; the dashed line is the perpendicular
  bisector of the converged centroids, and each moon is indeed cut in half
  (42/42 split).
- Segment 03 audio is tempo-adjusted by 1.025x in the mux only, because the
  assign→update scenes run back-to-back with no clear-gap; all other segments
  are unmodified Kokoro output.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.4 | Title / hook: no labels, find the groups | No labels, just points. Can an algorithm find the groups hiding in them? K-means clustering: pick K centers, then repeat two steps until nothing moves. Simple, fast, and easy to misuse. |
| 02 | 13.0 | 11.8 | Formula: inertia J = Σ‖xᵢ − μ(assigned)‖² | K-means minimizes inertia: for every point, the squared distance to its assigned centroid, summed over all points. Lower inertia means tighter clusters, but only for a fixed K. |
| 03 | 25.2 | 12.5 | Assign: nearest centroid, halfway boundaries, J=249.4 | Step one, assign. Each point joins its nearest centroid, using ordinary Euclidean distance. Watch the colors flip as points choose the closest center. The boundaries are just halfway lines. |
| 04 | 37.8 | 11.7 | Update loop: centroids to means, J falls to 36.5 | Step two, update. Each centroid moves to the mean of its assigned points. Then repeat: reassign, move, reassign. Inertia can never increase, and here it falls every iteration. |
| 05 | 49.8 | 10.3 | Local optimum: 36.5 vs 92.9 by initialization | When assignments stop changing, it has converged, but only to a local optimum. Different starting centroids can land in different answers, sometimes visibly worse ones. |
| 06 | 60.5 | 16.9 | K-means++: P(x) ∝ D(x)², repeat runs | K-means plus plus fixes much of that. Choose the first center at random, then pick later centers with probability proportional to squared distance from centers already chosen. Spread starts, better answers, usually. Run it several times and keep the lowest inertia. |
| 07 | 77.7 | 11.4 | Choosing K: elbow at K=3, silhouette 0.62 | Choosing K: plot inertia against K and look for the elbow, where extra clusters stop paying off. Silhouette adds a check: points should be closer to their own cluster than to the next one. |
| 08 | 89.5 | 13.0 | Traps: spherical/equal, scaling, outliers drag | Traps. K-means assumes round, similar-sized clusters, so scale features first, or one unit dominates distance. Outliers are worse: a single far point can drag a centroid away from everyone. |
| 09 | 102.9 | 13.0 | Non-convex moons sliced; spectral/density instead | And shape matters. On two crescent moons, k-means slices straight through both, because nearest-centroid regions are convex. For moons or rings, reach for spectral or density-based clustering instead. |
| 10 | 116.3 | 11.8 | Recap + follow-up: dollars vs years, what breaks? | Recap: assign to nearest, move to the mean, repeat, and watch inertia fall. Follow-up: your clusters look perfect, but one feature is income in dollars and another is age. What breaks first? |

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
