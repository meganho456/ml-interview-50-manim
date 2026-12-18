# ML Interview 50 #23 — Naive Bayes — Narration Script & Segment Manifest

Video: `ml23_naive_bayes_voiceover.mp4` (129.0s, 1920x1080@30)
Scene: `ml23_naive_bayes.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p, fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 297 words in 10 segments, written to be spoken
(numbers spelled as they should sound). Mixed loudness-normalized to
-16.0 LUFS integrated with true peak -1.5 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml23_naive_bayes.srt` (segment-level).
Thumbnail: `ml23_naive_bayes_thumbnail.png` (1280x720). Contact sheet: `ml23_naive_bayes_contact_sheet.jpg`.

## Accuracy notes

- Toy spam example is original. Prior P(spam) = 0.40. Likelihoods
  P(word|spam)/P(word|ham): FREE 0.25/0.05 (×5), prize 0.18/0.03 (×6),
  click 0.20/0.04 (×5), meeting 0.02/0.15 (×0.13).
- Posteriors are computed in code from those numbers, not hardcoded:
  40.0% → 76.9% (FREE) → 95.2% (prize) → 99.0% (click) → 93.0% (meeting).
- Log scores are exact log prior + Σ log likelihoods for the four words:
  spam −9.54, ham −12.13 (shown rounded to 2dp).
- Laplace example: "lottery" counts spam 12 / ham 0, 200 tokens per class,
  vocabulary V = 100, α = 1, so P(lottery|ham) = 1/300 ≈ 0.0033 and
  P(lottery|spam) = 13/300 ≈ 0.0433.
- Calibration scene reuses the FREE likelihoods exactly for duplicate tokens:
  76.9% → 94.3% → 98.8%. The "true ≈ 80% vs NB says 99%" dots in the
  why-it-works scene are schematic and labelled as such on screen.
- "Errors often hit both classes" and "low variance / strong baseline" are the
  standard qualitative statements, not guarantees for every dataset.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.20 | 10.84 | Title / hook: FREE prize click — 99.0% spam, false assumption | This email says free prize, click now. Spam, obviously. But how do three words become a probability, using an assumption everyone knows is false? Naive Bayes. |
| 02 | 11.09 | 11.71 | Bayes theorem: posterior ∝ prior × likelihood, evidence dropped | Start with Bayes theorem. The posterior is proportional to prior times likelihood. The prior is how common spam is before reading; the likelihood is how well each class explains the words. |
| 03 | 22.85 | 12.54 | Naive factorization + likelihood table with ratios | Naive means pretend words are independent once you know the class. Then the likelihood factorizes: multiply one probability per word. Free, prize, and click each vote, multiplicatively. |
| 04 | 35.44 | 12.12 | Posterior bar updating word by word: 40.0→76.9→95.2→99.0→93.0% | Watch the bar. Start at forty percent spam. Free pushes it to seventy-seven, prize to ninety-five, click to ninety-nine. Then meeting pulls it back to ninety-three. Every token is evidence. |
| 05 | 47.61 | 13.87 | Log space: underflow trap, log scores −9.54 vs −12.13 | Multiplying hundreds of tiny probabilities underflows to zero in floating point. So real implementations add log probabilities instead, and pick the largest log score. Same ranking, stable arithmetic. |
| 06 | 61.53 | 13.87 | Trap 1: zero probability, Laplace smoothing 1/300 vs 13/300 | Trap one: an unseen word. If lottery never appeared in legitimate training mail, its probability is zero, and one zero kills the whole product. Laplace smoothing adds one pseudo-count, so nothing is impossible. |
| 07 | 75.44 | 12.86 | Why it works: right side of 50%, errors cancel, low variance | Why does a false assumption work? Classification only needs the right side of fifty percent, not the exact probability. The independence error often hits both classes, while strong signals still dominate. |
| 08 | 88.36 | 13.82 | Trap 2: calibration — duplicate FREE 76.9→94.3→98.8%, overconfident | But do not trust the number. Correlated words get double-counted, so Naive Bayes is notoriously overconfident: ninety-nine percent may not mean ninety-nine percent. Calibrate it if probabilities drive decisions. |
| 09 | 102.23 | 13.08 | Variants: Multinomial counts, Gaussian bells, Bernoulli presence | Match the likelihood to the data. Multinomial Naive Bayes models word counts for text. Gaussian Naive Bayes fits a bell curve per class for continuous features. Bernoulli models presence or absence. |
| 10 | 115.36 | 13.14 | Recap + follow-up: 0.999 — auto-delete on that alone? | Recap: prior times per-word likelihoods, in log space, smoothed: fast, and a brutally strong baseline. Follow-up: your spam filter outputs zero point nine nine nine. Would you auto-delete on that alone? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB; measured -16.0 LUFS / -1.5 dBTP),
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
