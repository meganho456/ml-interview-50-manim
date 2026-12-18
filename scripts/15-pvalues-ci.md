# ML Interview 50 #15 — Statistical Significance, p-Values & Confidence Intervals — Narration Script & Segment Manifest

Video: `ml15_pvalues_ci_voiceover.mp4` (123.1s, 1920x1080@30)
Scene: `15-pvalues-ci.py` (Manim, no LaTeX; draft-inspected at 720p, overlaps
fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 10 segments, written to be spoken (numbers spelled as they should
sound). Mixed loudness-normalized to about -16 LUFS with true peak at or
below -1.5 dBTP.
Captions: on-screen caption bar per beat, plus `ml15_pvalues_ci.srt` (segment-level).
Thumbnail: `ml15_pvalues_ci_thumbnail.png` (1280x720, marked 15 / 50).
Contact sheet: `ml15_pvalues_ci_contact_sheet.jpg`.

## Accuracy notes — exact definitions used

- **p-value = P(data at least as extreme as observed | null hypothesis true).**
  Two-sided throughout, so both tails count. On screen verbatim:
  `p = P( data at least as extreme as observed | H0 true )`.
- **p is NOT P(H0 is true), and 1 − p is NOT P(effect is real).** Both
  misreadings are shown crossed out; p conditions on the null and never
  assigns a probability to H0 itself. The hook "p = 0.03 ⇒ 97% chance the
  effect is real" is explicitly answered "No".
- The bell is the standard-normal null distribution of a z-statistic; the
  shaded tail area is computed as 2·(1 − Φ(|z|)), not drawn freehand:
  z = 1.00 → p = 0.317; z = 1.65 → p = 0.099; z = 2.17 → p = 0.030;
  z = 2.58 → p = 0.010. The marker moves outward and the tails shrink live.
- **95% CI ≈ estimate ± 1.96 × SE** (about ± 2 SE, normal approximation).
  Worked example is internally consistent: estimate +1.2 pts, SE 0.55,
  CI [+0.12, +2.28], z = 2.18, two-sided p = 0.029 ≈ the p = 0.03 hook.
  Excluding 0 ⇔ two-sided p < 0.05 is labelled "same test, same model".
- **CI interpretation (frequentist, as stated):** repeat the experiment many
  times and about 95% of intervals constructed this way capture the true
  effect; any single interval either contains it or does not. The
  20-interval picture (19 capture, 1 misses, true effect line shown) is
  labelled "one illustration — about 95% over many repeats", not a
  guarantee of exactly 19 in every 20.
- Trap 1 (significant ≠ important): huge data, effect +0.02 pts,
  95% CI [+0.01, +0.03], p < 0.001 (trivial); small data, effect +3.0 pts,
  95% CI [−0.5, +6.5], p = 0.09 (maybe big). Report effect size + interval.
- Trap 2 (multiple comparisons): 20 tests at α = 0.05, if every null is
  true, expect ≈ 1 false alarm **on average** (20 × 0.05), labelled as such.
  And p = 0.04 ("significant") vs p = 0.06 ("not significant") is nearly
  the same evidence; 0.05 is a convention, not a cliff.
- Setup accuracies (82.0% vs 83.2%, gap +1.2 pts) are illustrative.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.25 | 9.02 | Title / hook: p = 0.03, 97% chance real? No | P equals zero point zero three. Does that mean a ninety-seven percent chance the effect is real? No. That is the classic interview trap. |
| 02 | 10.95 | 10.62 | Setup: new model +1.2 pts; H0 = no difference, just noise | A new model beats the old one. The null hypothesis says there is really no difference, and the gap is just sampling noise. How surprising is this gap, if the null were true? |
| 03 | 23.22 | 9.54 | Definition: P(at least as extreme \| H0 true), two-sided | The p-value is the probability, assuming the null is true, of data at least as extreme as what you observed, in either direction for a two-sided test. |
| 04 | 34.38 | 9.62 | Mechanism: marker moves out, shaded tails = p shrink | Picture the null distribution. Your result is a marker. The shaded tails at least as extreme are the p-value. Further out, smaller tails, smaller p. |
| 05 | 46.38 | 11.18 | NOT P(H0 true); 1−p NOT P(effect real) | So p is not the probability the null is true, and one minus p is not the probability the effect is real. It conditions on the null; it never gives the null a probability. |
| 06 | 59.28 | 10.26 | CI = estimate ± ~2 SE; +1.2, [+0.12, +2.28], excludes 0 | A confidence interval asks which effect sizes fit the data: roughly, the estimate plus or minus about two standard errors, for ninety-five percent confidence. |
| 07 | 71.28 | 9.96 | Repeated CIs: ~95% capture truth; single interval either/or | Repeat the experiment many times, and about ninety-five percent of those intervals capture the true effect. Any single interval either contains it, or it does not. |
| 08 | 82.98 | 10.05 | Trap 1: significant ≠ important; effect size + CI | Trap one: significant is not important. With huge data, a trivial effect can get a tiny p. Report the effect size and its interval, not p alone. |
| 09 | 94.68 | 13.80 | Trap 2: 20 tests ≈ 1 false alarm; 0.04 vs 0.06 no cliff | Trap two: test twenty ideas at the five percent level, and expect about one false alarm. And p of zero point zero four versus zero point zero six is nearly the same evidence, not a cliff. |
| 10 | 110.18 | 12.91 | Recap + follow-up: p = 0.04, trivial gains possible — ship? | Recap: p measures surprise under the null; the interval shows plausible sizes. Follow-up: p equals zero point zero four, but the interval includes trivial gains. Ship it, or not, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above. The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dBTP, two-pass loudnorm), and
copying the rendered video stream unchanged (AAC 160k audio).

## Regenerating narration later

`make_narration.py` synthesizes any missing segment (Kokoro af_heart,
speed 1.0) and skips existing files. `mux.py` re-muxes segments at the
start times in `starts.json` onto a rendered video. No voice cloning is
set up or used. Synthetic-voice disclosure should accompany any published
video.

## Notes

- Keep this manifest with the video: it is the single source of truth for
  what is said, when, and which file replaces which segment.
- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- Review-before-publish only: nothing has been uploaded or published.
