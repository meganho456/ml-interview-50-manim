# ML Interview 50 #16 — Offline vs Online Metrics — Narration Script & Segment Manifest

Video: `ml16_offline_online_metrics_voiceover.mp4` (122.6s, 1920x1080@30)
Scene: `ml16_offline_online_metrics.py` (Manim 0.19.1, no LaTeX; draft-inspected at 720p, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 293 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound). Mixed loudness-normalized to
-16.1 LUFS integrated with true peak -1.4 dB. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml16_offline_online_metrics.srt` (segment-level).
Thumbnail: `ml16_offline_online_metrics_thumbnail.png` (1280x720). Contact sheet: `ml16_offline_online_metrics_contact_sheet.jpg`.

Suggested title/description (batch-2 style, not uploaded):
**Offline vs Online Metrics: AUC Up, Clicks Down | ML Interview (16/50)** —
AUC 0.81 → 0.84 offline, CTR 4.20% → 4.02% online. Distribution shift,
feedback loops, Goodhart's law, and the shadow → interleaving → A/B bridge.
Part of ML Interview 50. Playlist: https://www.youtube.com/playlist?list=PLF7eZXQjIDdc
Disclosure: The narration is Kokoro (af_heart), a generic synthetic English
voice — it is not Megan's voice and is not a clone or imitation of it.
Examples are original. This is an independent study project.
Tags: offline metrics, online metrics, AUC, A/B testing, Goodhart's law,
machine learning interview, ML interview, data science interview, AI interview preparation

## Accuracy notes

- Toy launch numbers are original and internally consistent, hardcoded in
  the scene: offline AUC 0.81 → 0.84 (+0.03), log loss 0.412 → 0.389
  (lower is better). AUC is glossed as P(score of a click > score of a
  non-click), ignoring ties.
- Online, per 100,000 impressions, old → new: clicks 4,200 (CTR 4.20%) →
  4,020 (CTR 4.02%, −4.3% relative); purchases 420 (10.0% of clicks) → 386
  (9.6% of clicks, rounded); revenue at $45/order $18,900 → $17,370;
  p95 latency 180 ms → 216 ms (+20%, used in the follow-up).
- The Goodhart panel (CTR 4.2% → 5.1% while 30-day retention falls
  62% → 54%) is a separate illustrative proxy-optimization scenario, not
  the same launch. Position-bias click shares (32/21/14/9/6%) and the
  novelty/shift curves are schematic shapes with labelled endpoints.
- Segment 8's correlation is computed in the scene code from the 12 plotted
  (ΔAUC, Δrevenue %) launch points: r = −0.18, a weak bridge. The Python
  shown (`np.corrcoef(d_auc, d_revenue)[0, 1]`) is the standard Pearson r.
- Shadow mode (score without serving), interleaving (blend two rankers in
  one list for a sensitive comparison), and a small guarded A/B test are
  presented as a risk ladder; interleaving sensitivity is the standard
  qualitative claim, not a power calculation.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.1 | Title / hook: AUC 0.81→0.84, CTR 4.20%→4.02% dashboards | Your offline A U C jumped from zero point eight one to zero point eight four. You shipped it, and clicks fell. How can a better model do worse? Offline versus online metrics. |
| 02 | 12.2 | 12.1 | Offline: frozen log rows, AUC + log-loss cards | Offline metrics grade a model on frozen, held-out history: A U C for ranking, log loss for probabilities. Fast, cheap, and repeatable, before any real user sees the change. |
| 03 | 25.2 | 11.0 | Online: impressions→clicks→purchases→revenue funnel, KPIs + guardrails | Online metrics grade the whole product on real users: click-through rate, conversion, revenue, and retention, plus guardrails like latency and errors that must not get worse. |
| 04 | 37.1 | 11.7 | Distribution shift: distribution morphs, ghost of old | First, the world moved. Held-out data is yesterday's users, items, and prices. Under distribution shift, today's traffic can reward a different ranking than last month's log did. |
| 05 | 49.7 | 11.4 | Feedback loop dot travels the cycle; position-bias bars | Second, your model wrote the log. It placed items on top, users clicked what they saw, and retraining on those clicks teaches it to repeat itself: position bias feeding a feedback loop. |
| 06 | 62.0 | 11.3 | Goodhart trap: CTR curve rises, retention falls, clickbait card | Third, the proxy is not the goal. Optimize clicks alone and clickbait wins: clicks rise while trust and retention fall. That is Goodhart's law, and it is the trap interviewers probe. |
| 07 | 74.2 | 11.4 | Novelty spike decays; delayed-label timeline day 0/7/30 | Add two timing traps. Novelty effects inflate week one, then fade. And delayed labels, like refunds thirty days later, mean an early online win can quietly reverse. |
| 08 | 86.4 | 11.4 | ΔAUC vs Δrevenue scatter, r = −0.18, corrcoef code | So validate the bridge. Across past launches, does an A U C gain actually predict a revenue gain? If that correlation is weak, fix the offline metric before tuning the model. |
| 09 | 98.7 | 10.7 | Ladder: shadow → interleaving → A/B, guardrail gate | Then climb the ladder: shadow mode scores live traffic without serving it, interleaving compares two rankers sensitively, and a small A B test with guardrails decides the rollout. |
| 10 | 110.3 | 11.5 | Recap chips + follow-up: AUC up, revenue flat, latency +20% | Recap: offline is a cheap filter, online is the verdict, and guardrails can veto. Follow-up: A U C up, revenue flat, latency up twenty percent. Ship, iterate, or kill? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(-16 LUFS target, true-peak ceiling -1.5 dB; measured -16.1 LUFS / -1.4 dBTP),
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
