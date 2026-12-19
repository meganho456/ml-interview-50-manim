# ML Interview 50 #47 — RAG Pipelines End to End — Narration Script & Segment Manifest

Video: `ml47_rag_voiceover.mp4` (130.5s, 1920x1080@30)
Scene: `ml47_rag.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 298 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "R A G" and
"B M twenty-five" are spoken, "RAG" and "BM25" are shown). Mixed
loudness-normalized to -16 LUFS integrated with true peak -1.5 dB
(measured -16.07 LUFS / -1.24 dBTP on the final file). No tempo adjustment
was applied to any segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml47_rag.srt` (segment-level).
Thumbnail: `ml47_rag_thumbnail.png` (1280x720). Contact sheet:
`ml47_rag_contact_sheet.jpg`.

## Accuracy notes

- Chunking table is computed in the scene for a 10,000-token toy document:
  200/20 → 56 chunks (+12% stored), 500/50 → 23 chunks (+15%),
  1000/100 → 11 chunks (+10%). "500/50 as a starting point" is a common
  heuristic, presented as a tunable starting point, not a universal optimum.
- Retrieval cosine scores are computed from schematic 2-D chunk directions
  (labelled on screen): exchange steps 0.99, refund policy 0.98,
  shipping times 0.88, warranty terms 0.60.
- Reranker scores (0.94 / 0.61 / 0.43 / 0.18) are **illustrative** and
  labelled as such on screen; they show reordering/dropping, not a measured
  cross-encoder.
- Prompt token budget is computed in code: 200 + 3×500 + 30 + 500 = 2,230.
- Evaluation percentages are computed from an illustrative labelled audit
  (labelled on screen): recall@5 = 17/20 = 85%, faithfulness = 36/40 = 90%.
- The refund-policy example (30 days, policy.pdf) is invented for teaching;
  the hallucinated "90 days" answers are shown as wrong on screen.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.4 | Hook: LLM doesn't know your docs, hallucinates "90 days" | A language model does not know your private documents, and without evidence it may invent a confident answer. Retrieval augmented generation, or R A G, grounds it in your own sources first. |
| 02 | 12.9 | 13.2 | Offline: docs → chunking, computed size/overlap table | Offline, start with documents, then chunk them. Five hundred token chunks with fifty overlap balance context and precision; smaller chunks sharpen matching, larger chunks keep more surrounding evidence together. |
| 03 | 26.5 | 11.7 | Offline: embed chunks → vector index + metadata | Embed every chunk with one model, and store vectors plus metadata like source, date, and permissions in a vector index. That index is your searchable memory, built before any question arrives. |
| 04 | 38.5 | 11.3 | Online: query embed → top-4 cosine shortlist (computed) | Online, embed the question with the same model, compare cosine similarity against the index, and retrieve the top kay chunks as a shortlist, not yet the final evidence for answering. |
| 05 | 50.2 | 12.7 | Rerank (illustrative scores) → prompt assembly, 2,230 tokens | Retrieval is fast but rough, so a reranker reads query and chunk together and reorders the shortlist. Then assemble a prompt: instructions, the best chunks, citations, and the question, within budget. |
| 06 | 63.3 | 12.2 | Generate with citations [1], verify/debug, say not found | The model now answers from evidence, not memory: refunds are available within thirty days, citing chunk one. Citations let users verify, and let you debug which source produced each claim. |
| 07 | 75.9 | 12.7 | Evaluation: recall@5 85%, faithfulness 90% (illustrative audit) | Evaluate retrieval and generation separately. Recall at kay asks whether the right chunk was found; faithfulness asks whether every generated claim is supported by the retrieved evidence you supplied. |
| 08 | 88.9 | 12.4 | Trap: garbage retrieval, confident wrong, split answer | The trap: garbage retrieval produces confident wrong answers. Chunk boundaries can split the answer, irrelevant chunks can outrank it, and the model may still sound certain while citing weak evidence. |
| 09 | 101.7 | 14.6 | Stale index + framework card (offline/online/evaluate) | Also keep the index fresh: stale documents retrieve yesterday's policy. In interviews, frame it clearly: offline ingestion, online retrieval and generation, then evaluation, freshness, and access control throughout. |
| 10 | 116.7 | 13.6 | Recap pipeline + hybrid BM25+vector follow-up | Recap: chunk, embed, index, retrieve, rerank, prompt, generate, evaluate. Follow-up: when would you add hybrid search, combining B M twenty-five keywords with vectors, instead of using vectors alone? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB), and
copying the rendered video stream unchanged (AAC 160k audio).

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
