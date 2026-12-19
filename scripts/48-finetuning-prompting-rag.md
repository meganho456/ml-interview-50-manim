# ML Interview 50 #48 — Fine-Tuning vs Prompting vs RAG — Narration Script & Segment Manifest

Video: `ml48_finetuning_rag_voiceover.mp4` (133.4s, 1920x1080@30)
Scene: `ml48_finetuning_rag.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed, then rendered 1080p30 and
re-inspected from the final file)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 316 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "R A G" is spoken,
"RAG" is shown). Mixed loudness-normalized to -16 LUFS integrated with
true-peak ceiling -1.5 dB (measured -16.09 LUFS / -1.43 dBTP on the final
file). No tempo adjustment was applied to any segment. Pronunciation was
not verified by ear.
Captions: on-screen caption bar per beat, plus `ml48_finetuning_rag.srt`
(segment-level).
Thumbnail: `ml48_finetuning_rag_thumbnail.png` (1280x720). Contact sheet:
`ml48_finetuning_rag_contact_sheet.jpg`.

## Accuracy notes

- LoRA parameter counts are computed in the scene: one 4096x4096 weight
  matrix = 16,777,216 parameters; rank-8 adapters A (8x4096) + B (4096x8)
  = 2*4096*8 = 65,536 trainable, i.e. 0.39% of that matrix, 256x fewer.
  The 16x16 dot grid shows exactly 1 orange dot in 256. This is per adapted
  matrix; whole-model fractions depend on how many matrices are adapted.
- Cost/latency bars (scene 7) are **illustrative units, labelled on screen
  as "not benchmarks"**: setup Prompt 1 / RAG 4 / Fine-tune 9; per-call
  overhead Prompt 6 / RAG 5 / Fine-tune 3. They encode the qualitative
  upfront-vs-per-call tradeoff only, not measured prices or latencies.
- Decision-matrix ratings (scene 6) are qualitative guidance, footnoted on
  screen; "low serving overhead" for fine-tuning assumes the tuned model
  can use shorter prompts than the few-shot/RAG alternatives.
- Schematic/illustrative only, labelled on screen: the stale-price example
  ($49 trained in January vs $59 in June), the catastrophic-forgetting skill
  bars (before-tick vs after-bar), the weight-dot shift, and the example
  support replies. "10k example replies" is an order-of-magnitude
  illustration, not a requirement.
- Claims kept general and standard: prompting leaves weights frozen and
  repeats example tokens per request; RAG knowledge is external, updatable
  without retraining, and citable; fine-tuning changes weights so behavior
  becomes default but updates require retraining/evaluation/redeployment;
  fine-tuning on facts risks staleness, confident hallucination, and
  catastrophic forgetting.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 11.6 | Hook: wrong tone / stale policy / broken format, three levers | Your model has the wrong tone, misses last week's policy, and ignores your format. Prompt it, give it retrieval, or fine-tune it? Three levers, three failure modes. Picking wrong is costly. |
| 02 | 12.2 | 13.9 | Prompting: few-shot in context, frozen weights, tokens paid per request | Prompting changes only the input. Instructions and a few worked examples, called few-shot, steer the frozen model in context. Zero training, instant to try, but every request pays those example tokens again. |
| 03 | 26.5 | 14.5 | RAG: external docs, retrieve top-k into context, citations, updatable | Retrieval augmented generation, R A G, fetches relevant documents at query time and pastes them into context. Knowledge stays external, updatable without retraining, and answers can cite the exact source passages. |
| 04 | 41.4 | 14.0 | Fine-tuning: weights move, style/format/behavior becomes default | Fine-tuning moves the weights themselves, training on many examples until style, format, or behavior becomes the default. No long prompt needed, but each update means retraining, evaluating, and redeploying the model. |
| 05 | 55.8 | 12.8 | LoRA: freeze base, rank-8 adapters, 65,536 vs 16,777,216 (0.39%, 256x fewer, computed) | LoRA makes tuning cheaper: freeze the base weights and train two small adapter matrices per layer. At rank eight, that is a tiny fraction of the parameters, computed here, and adapters can swap. |
| 06 | 68.9 | 12.9 | Decision matrix: freshness / style / data needs / serving overhead | Now the decision matrix. Fresh or private knowledge points to retrieval. Consistent style or format points to tuning. Fast experiments with little data point to prompting. Match the row to your pain. |
| 07 | 82.1 | 13.2 | Cost/latency bars, illustrative units flagged on screen | Cost and latency differ too, and these figures are illustrative only. Prompting adds input tokens every call; retrieval adds a search step; tuning pays upfront, then can shorten prompts at serving time. |
| 08 | 95.7 | 12.0 | Trap: fine-tuning for facts, staleness, hallucination, catastrophic forgetting | The classic trap is fine-tuning to teach facts. Facts go stale, the model still hallucinates confidently, and heavy training can cause catastrophic forgetting of skills you never meant to lose at all. |
| 09 | 108.1 | 12.6 | Framework: prompt first, RAG for knowledge, tune for behavior | So use this order: prompt first, because it is cheapest to test. Add retrieval for knowledge. Fine-tune for behavior, once examples prove prompting cannot hold the style or format reliably enough. |
| 10 | 121.1 | 12.3 | Recap (steer/inform/reshape) + follow-up: prices and tone | Recap: prompting steers, retrieval informs, tuning reshapes. Match the lever to the failure. Follow-up: your support bot needs today's prices and a strict tone. Which two levers, and in what order? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.09 LUFS / -1.43 dBTP), and copying the rendered video stream unchanged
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
