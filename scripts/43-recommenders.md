# ML Interview 50 #43 — Recommendation Systems: Collaborative vs Content-Based — Narration Script & Segment Manifest

Video: `ml43_recommenders_voiceover.mp4` (129.2s, 1920x1080@30)
Scene: `ml43_recommenders.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 295 words in 10 segments, written to be spoken
(numbers spelled as they should sound; "forty-two percent" and
"zero point nine eight" are spoken, "41.7%" and "0.98" are shown).
Mixed loudness-normalized to -16.1 LUFS integrated with true peak -1.5 dB
(measured on the final file: -16.06 LUFS, -1.47 dBTP). No tempo adjustment
was applied to any segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml43_recommenders.srt`
(segment-level; numbers/acronyms shown in written form there).
Thumbnail: `ml43_recommenders_thumbnail.png` (1280x720). Contact sheet:
`ml43_recommenders_contact_sheet.jpg` (from the final voiced file).

## Accuracy notes

- Toy data are original invented users/movies. The 6x8 rating matrix has
  20 of 48 cells filled, so density is 20/48 = 41.7% as shown; real
  catalogs are far sparser (stated on screen). Explicit (star ratings) vs
  implicit (clicks, watch time, buys) signals are contrasted in scene 02.
- Collaborative cosines are computed in the scene with numpy over
  co-rated entries only: Ana-Ben 0.98 (3 co-rated), Ana-Cara 0.38
  (2 co-rated), item-item cos(Star Harbor, Velvet Comet) 0.99
  (2 co-ratings), giving the item-item prediction for Fay
  5 x 0.99 = 4.97. The scene flags that two co-ratings is fragile evidence.
- Matrix factorization: latent factor values and biases are schematic
  (flagged on screen); the prediction is computed from them:
  mu 3.2 + b_Fay 0.4 + b_Star 0.3 + p.q (0.90x0.70 + 0.20x0.35 = 0.70)
  = 4.60 stars.
- Content-based: Fay's profile is the computed mean of the feature
  vectors [sci-fi, cozy, drama, fantasy] of Velvet Comet, Midnight Bakery
  and Paper Lanterns = [0.33, 0.57, 0.63, 0.10]. Candidate cosines to that
  profile are computed: Glass Orchestra 0.91, Iron Meadow 0.78,
  Star Harbor 0.60, Clockwork Garden 0.54.
- Hybrid: weights 0.6 collaborative / 0.4 content are schematic (flagged
  on screen), as is Glass Orchestra's collaborative score (3.1/5 = 0.62);
  Star Harbor's collaborative score is the computed item-item prediction
  normalized (4.97/5 = 0.99). Blends are computed: Star Harbor
  0.6x0.99 + 0.4x0.60 = 0.84, Glass Orchestra 0.6x0.62 + 0.4x0.91 = 0.74,
  then re-ranked for diversity, freshness, already-seen and explanation.
- Cold start (new user = empty row, new item = empty column) is shown as
  the classic trap, with onboarding/popularity priors, content features
  and exploration as mitigations.
- Schematic/illustrative only (flagged on screen): the popularity-loop
  hit shares (50% -> 64% -> 74% -> 81% -> 87%, compounded by a fixed
  schematic rule in code) and the position-bias click-through rates by
  rank (32/21/14/10/7%). Evaluation contrasts offline time-based splits
  with Recall@K / NDCG / MAP against online A/B tests.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.20 | 11.52 | Title / hook: predict missing entries, rank top few; density 41.7% | A huge catalog, one user, and only a handful of ratings. A recommender's job is to predict the missing entries, then rank the best few, not merely guess every score accurately. |
| 02 | 12.00 | 12.74 | Sparse 6x8 matrix 20/48; explicit vs implicit | Start with the user-item matrix. Even this toy is only about forty-two percent filled; real catalogs are far sparser. Ratings are explicit; clicks and watch time are implicit and noisier. |
| 03 | 25.03 | 13.72 | Collaborative: Ana-Ben cosine 0.98, Ana-Cara 0.38, item-item 0.99 | Collaborative filtering borrows taste from other people. Ana and Ben rate almost identically, cosine similarity about zero point nine eight, so Ben's favorites become strong candidates for Ana, and vice versa. |
| 04 | 39.03 | 12.10 | Matrix factorization: mu + biases + dot 0.70 = 4.60 | Matrix factorization learns hidden factors for every user and item. Add the global mean, user and item biases, and the dot product of their factor vectors to predict a missing rating. |
| 05 | 51.43 | 13.16 | Content-based: Fay profile, Glass Orchestra cosine 0.91 | Content-based filtering ignores other users. Build a profile from features of items Fay loved, then cosine-score each candidate against it. Similar genres, moods, and creators rise to the top. |
| 06 | 64.87 | 13.93 | Hybrid 0.6/0.4 blend: Star 0.84, Glass 0.74; re-rank | Production systems usually hybridize: blend collaborative and content scores, then re-rank for freshness and diversity. Collaborative finds surprising taste; content explains itself and covers niche items. |
| 07 | 79.07 | 12.20 | Cold start trap: new user / new item, exploration | Cold start is the classic trap: a new user has no history, a new item no ratings. Use onboarding, item features, popularity priors, and exploration until signals accumulate. |
| 08 | 91.57 | 12.44 | Popularity bias / filter bubble feedback loop | Beware popularity bias and filter bubbles. If the model only shows hits, hits collect more data and look even better, while niche tastes starve. The feedback loop quietly narrows what users ever see. |
| 09 | 104.30 | 12.16 | Offline Recall@K vs online A/B; position bias | Evaluate offline with time-based splits and ranking metrics like recall at K, then online with A B tests. Offline wins can vanish because position bias made top items look loved. |
| 10 | 116.73 | 12.42 | Recap + follow-up: brand-new user, what first? | Recap: sparse matrix, collaborative similarity, latent factors, content profiles, hybrid with bias guards. Follow-up: a brand-new user arrives today; what do you show first, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`, MARKS from
the final render's LC_MARK output, starts = marks + 0.2s), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.06 LUFS / -1.47 dBTP on the final), and copying the rendered video
stream unchanged (AAC 160k, 48 kHz audio).

## Regenerating narration later

Synthesize each segment above as its own file named `01` ... `10`, aiming
roughly for the durations above, then loudness-normalize, place each at its
start time, and re-mux onto the same video — the picture does not need to be
re-rendered. No voice cloning is set up or used. Synthetic-voice disclosure
should accompany any published video.

## Notes / imperfections

- Keep this manifest with the video: it is the single source of truth for
  what is said, when, and which file replaces which segment.
- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- Pronunciation was not verified by ear (e.g. "hybridize", movie titles);
  the voice is generic synthetic, not Megan's and not a clone.
- Matrix column labels are shortened on screen (Star, Velvet, Clock,
  Silent, Bakery, Iron, Glass, Paper) to fit the grid; full titles appear
  in the collaborative/content/hybrid scenes.
- Review-before-publish only: nothing has been uploaded or published.
