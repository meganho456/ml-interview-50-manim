# ML Interview 50 #7 — Supervised vs Unsupervised vs Reinforcement Learning — Narration Script & Segment Manifest

Video: `ml07_supervised_unsupervised_rl_voiceover.mp4` (121.2s, 1920x1080@30)
Scene: `07-supervised-unsupervised-rl.py` (Manim, no LaTeX; draft-inspected at 720p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 259 words in 10 segments, written to be spoken.
Mixed loudness-normalized to about -16 LUFS with true peak at or below -1.1 dB
(measured values in the delivery report).
Captions: on-screen caption bar per beat, plus `ml07_supervised_unsupervised_rl.srt` (segment-level).
Thumbnail: `ml07_supervised_unsupervised_rl_thumbnail.png` (1280x720).
Contact sheet: `ml07_supervised_unsupervised_rl_contact_sheet.jpg`.

## Accuracy notes

- All examples are original and illustrative (spam emails, $412k house price,
  customer segments, gridworld).
- Supervised boundary: the three lines shown misclassify exactly 7, then 3,
  then 0 of the 20 labeled points drawn (counted from those coordinates).
- Unsupervised: 24 unlabeled points in three groups; points are colored by
  nearest centroid, centroids move to the true group means, points recolor —
  one k-means-style iteration, ending with every point in its own group.
- Gridworld rewards: -1 per step, -5 pit, +10 goal. Episode 1 path
  (through the pit) returns -1-1-5-1-1-1-1+10 = -1; episode 20 path
  (around the pit) returns seven -1 steps then +10 = +3. Both sums are shown
  accumulating step by step on screen.
- Semi-supervised = few labels + many unlabeled; self-supervised = labels
  derived from the data itself (e.g. predict a masked word). Reward hacking
  = optimizing the stated reward in a way that defeats the intended goal.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 8.7 | Title / hook: three paradigms, one question — what feedback? | Supervised, unsupervised, or reinforcement learning? In an interview, start with one question: what feedback does the model actually get? |
| 02 | 9.8 | 11.0 | Supervised: labeled (x, y) emails; boundary moves, errors 7 → 3 → 0 | Supervised learning gets labeled examples: inputs with known answers. Here, blue and orange emails are already marked, so the model learns a boundary that separates them. |
| 03 | 21.7 | 9.7 | Supervised: new email classified; classification vs regression; held-out judging | Then it predicts labels for new cases, like spam or not spam, or a number, like house price. We judge it on held-out labeled data it never trained on. |
| 04 | 32.3 | 9.7 | Unsupervised: gray unlabeled points; centroids guessed, moved, clusters form | Unsupervised learning gets no labels. These points arrive gray and unnamed, so the model finds structure itself, grouping nearby points into clusters. |
| 05 | 42.9 | 10.9 | Unsupervised uses: segments, anomaly flagged, compression; stability + usefulness | Use it for customer segments, anomaly detection, or compressing many features into a few. There is no single right answer, so judge stability and whether the structure is useful. |
| 06 | 54.7 | 10.5 | RL: agent/environment loop; gridworld episode 1 through the pit, return -1 | Reinforcement learning is different again. An agent acts in an environment, receives rewards or penalties, and learns which actions lead to the best long-term return. |
| 07 | 66.1 | 12.5 | RL: episode 20 policy arrows, return +3; delayed-reward timeline | Early on it explores and wastes steps. Over episodes, its policy improves: fewer detours, more reward. The catch is delayed reward: credit for a good outcome may arrive many steps later. |
| 08 | 79.5 | 14.0 | Comparison table: feedback / goal / example for all three | So compare the feedback. Supervised: labeled answers, predict. Unsupervised: no labels, find structure. Reinforcement: rewards from actions, learn a policy. Same data, different signal, different problem. |
| 09 | 94.4 | 14.1 | Traps: semi/self-supervised blur; reward-hacking coin loop; unsupervised still evaluated | Watch the blurry edges. Semi-supervised and self-supervised methods mix signals. In reinforcement learning, a badly designed reward invites reward hacking. And unsupervised does not mean unevaluated. |
| 10 | 109.4 | 10.9 | Recap feedback → paradigm; follow-up: scarce labels, clicks/ignores — which and why? | Recap: ask what feedback exists, then name the paradigm. Follow-up: labels are scarce, but users click or ignore recommendations. Which approach would you choose, and why? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above. The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB), and copying the rendered video
stream unchanged (AAC 160k audio).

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
