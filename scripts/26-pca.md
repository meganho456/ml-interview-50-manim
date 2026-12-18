# ML Interview 50 #26 — PCA & Dimensionality Reduction — Narration Script & Segment Manifest

Video: `ml26_pca_voiceover.mp4` (129.0s, 1920x1080@30)
Scene: `ml26_pca.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 305 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "P C A" and "P C one" are
spoken, "PCA" and "PC1" are shown). Mixed loudness-normalized to -16.1 LUFS
integrated with true peak -1.4 dB. No tempo adjustment was applied to any
segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml26_pca.srt` (segment-level).
Thumbnail: `ml26_pca_thumbnail.png` (1280x720). Contact sheet:
`ml26_pca_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original and every number shown is computed in the scene with
  numpy. The 2-D cloud is 72 points (seed 26) from a rotated Gaussian
  (major/minor sds 1.6/0.45 at 32°, offset by (0.55, -0.35) so centering is
  visible); sample mean (0.80, -0.22).
- Covariance Σ = (1/(n−1))·XᵀX on the centered cloud is
  [[2.27, 1.34], [1.34, 1.11]] as displayed. Its eigendecomposition gives
  λ₁ = 3.15 (93.3% of variance) and λ₂ = 0.23 (6.7%); PC arrows in the
  diagonalize scene have lengths proportional to √λ (the sd along each PC)
  with a common scale factor, so the length ratio is exact.
- Projection scores are the actual dot products v₁ᵀx_centered; dashed drops
  end at the true PC1 reconstructions. Mean squared reconstruction error
  keeping PC1 only is 0.22, matching λ₂ = 0.23 up to the (n−1)/n factor,
  as the on-screen note says (≈).
- The 8-feature scree example is 400 points (seed 26) with latent sds
  3.0, 2.2, 1.5, 0.9, 0.6, 0.4, 0.3, 0.2 mixed by a random orthogonal matrix,
  centered but not standardized (same-units features, so the covariance
  route shown is the one used). Explained-variance ratios are
  48.6/26.4/16.1/5.0/2.2/0.9/0.5/0.3%; cumulative 91.1% at 3 PCs and 96.1%
  at 4 PCs, so 4 components first pass the 95% target line. Bar heights,
  cumulative dots, and percentages are all computed from those eigenvalues.
- The class-separation trap is two original Gaussian classes (35 + 35,
  seed 5) separated vertically (means ∓0.75, sd 0.28) with large horizontal
  spread (sd 1.8). Its computed PC1 is near-horizontal and holds 74.9% of
  variance (shown as 75%); the 1-D strip shows the actual PC1 scores, where
  the classes overlap.
- Schematic/illustrative only: the "1,000 features" hook, the income-vs-age
  scaling example, and the ring in the traps scene (a drawn ring with a
  dashed flattening line, not a fitted PCA). The SVD remark ("in practice:
  SVD of X, same directions, stabler") is standard practice; the scene
  itself diagonalizes the covariance matrix as narrated.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.9 | Title / hook: 1,000 features, few real directions; PC1 = 93.3% | One thousand features, but maybe only a few real directions of variation. P C A, principal component analysis, finds those directions, so you can keep most of the signal in far fewer numbers. |
| 02 | 13.4 | 11.1 | Intuition: axes rotate to match the stretched cloud | Picture a stretched cloud of points. It is wide along one diagonal and thin across it. P C A rotates your axes to match that shape, instead of forcing the original feature axes. |
| 03 | 24.9 | 12.0 | Center (cloud slides to origin) + standardize mixed units | First, center every feature by subtracting its mean. Then, if features use different units, standardize them too. Otherwise, the feature with the biggest numbers can hijack the first component. |
| 04 | 37.3 | 12.8 | Covariance Σ = (1/(n−1))XᵀX = [[2.27, 1.34], [1.34, 1.11]] | Next, build the covariance matrix. Its diagonal entries are feature variances, and its off-diagonal entries say how features move together. That matrix is the whole geometry P C A needs. |
| 05 | 50.5 | 13.9 | Diagonalize: Σv = λv, λ₁ = 3.15 (93.3%), λ₂ = 0.23 (6.7%) | Now diagonalize it. Each eigenvector is a principal component direction, and its eigenvalue is the variance along that direction. P C one captures the most variance; each next component is orthogonal. |
| 06 | 64.7 | 12.6 | Projection: points drop onto PC1 line, recon. MSE 0.22 ≈ λ₂ | Projecting means taking dot products with those directions. Here, points drop onto the P C one line. The short dashed pieces are reconstruction error: exactly the variance we chose to discard. |
| 07 | 77.7 | 12.8 | Explained variance bars + cumulative; 4 of 8 PCs = 96.1% | Explained variance ratio is each eigenvalue divided by their sum. Plot those bars, add them up, and keep enough components for your target, say ninety-five percent, then check downstream performance. |
| 08 | 90.9 | 13.1 | Traps: linear only, mixed meaning, fit on train only | Traps: P C A is linear, so curved structure can be flattened badly. Components mix original features, so interpretability drops. And fit P C A on training data only, or information leaks. |
| 09 | 104.4 | 12.0 | Variance ≠ useful: PC1 (75%) erases class separation | Also, high variance is not the same as useful. If two classes separate along a low-variance direction, keeping only P C one can erase the separation your classifier needed most. |
| 10 | 116.8 | 12.2 | Recap + follow-up: 3 PCs = 91%, is that enough? | Recap: center, scale, diagonalize covariance, project onto the top eigenvectors. Follow-up: your first three components explain ninety-one percent. How do you decide whether that is enough? |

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
