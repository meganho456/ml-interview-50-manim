# ML Interview 50 #45 — Embeddings & Vector Search — Narration Script & Segment Manifest

Video: `ml45_embeddings_voiceover.mp4` (129.6s, 1920x1080@30)
Scene: `ml45_embeddings.py` (Manim 0.19.1, no LaTeX; draft-inspected at 480p15,
contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 287 words in 10 segments, written to be spoken
(numbers and acronyms spelled as they should sound; "A N N", "I V F" and
"H N S W" are spoken, "ANN", "IVF" and "HNSW" are shown). Mixed
loudness-normalized to -16.1 LUFS integrated with true peak -1.5 dB
(measured -16.05 LUFS / -1.45 dBTP on the final file). No tempo adjustment
was applied to any segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml45_embeddings.srt` (segment-level).
Thumbnail: `ml45_embeddings_thumbnail.png` (1280x720). Contact sheet:
`ml45_embeddings_contact_sheet.jpg`.

## Accuracy notes

- Toy data are original and every number shown is computed in the scene with
  numpy, except items labelled schematic on screen. Cosine values come from
  a=(3,1), b=(2,2), c=(-1,2): cos(a,b)=0.89, cos(a,c)=-0.14; normalized
  â=(0.95,0.32), b̂=(0.71,0.71), and â·b̂=0.89 as displayed.
- Query/top-k item directions are schematic, but their cosine scores and
  ranking are computed (dog training 1.00, puppy care 0.95, vet visits 0.93).
- Exact-search cost is computed in code: 10,000,000 x 768 = 7.68 billion
  multiply-adds per query; float32 storage 30.7 GB before any index.
- The recall bars are computed from a 320-point, 8-cluster toy (seed 45,
  sd 0.45): exact Euclidean top-10 vs IVF probing 1/2/3/all nearest
  centroids gives recall@10 of 40/70/90/100% while scanning
  12/25/37/100% of points, as displayed.
- Hybrid list contents are schematic; fusion scores are reciprocal-rank
  fusion 1/(60+rank) computed from the shown ranks (top: refund policy,
  0.0323, present in both lists).
- Schematic/illustrative only: the 2-D cluster map positions and labels
  (labelled on screen as a schematic projection), the HNSW graph layout and
  hop path, the version-card vector values, and the chunk bars/overlap.
  "768 numbers (typical)" is a typical embedding size, not a claim about a
  specific model.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.8 | Title: text/item/user -> dense vector, meaning as geometry | A document, product, or user becomes a dense vector, often hundreds of numbers long. Similar meaning lands nearby, so search becomes geometry: find closest vectors, not just matching words. |
| 02 | 13.4 | 12.3 | Semantic cluster map (schematic 2-D projection), query neighborhood | Picture items as points on a map. Dogs, puppies, and vets cluster together; cars and engines sit elsewhere. Training shapes neighborhoods, so distance becomes a proxy for semantic similarity. |
| 03 | 26.1 | 14.7 | Cosine similarity: cos(a,b)=0.89, cos(a,c)=-0.14, normalize then dot | Cosine similarity compares direction, ignoring length. Normalize each vector to unit length, then similarity is their dot product: one means aligned, zero unrelated, negative means opposite directions entirely. |
| 04 | 41.2 | 11.1 | Query embedding, rank by cosine, top-3 retrieved (1.00/0.95/0.93) | At query time, embed the question with the same model, compare against stored vectors, rank by similarity, and return the top kay neighbors as retrieved candidates for final ranking. |
| 05 | 52.7 | 13.0 | Exact search O(N*d): 10M x 768 = 7.68B multiply-adds, 30.7 GB float32 | Exact search checks every vector. Ten million items times seven hundred sixty-eight dimensions is seven point seven billion multiply-adds per query. Accurate, but too slow at real production scale. |
| 06 | 66.1 | 11.5 | ANN: IVF probe nearby clusters; HNSW greedy graph hops (schematic) | Approximate nearest neighbor search, A N N, trades accuracy for speed. I V F probes nearby clusters; H N S W hops through a layered neighbor graph toward the query. |
| 07 | 78.0 | 11.9 | Recall vs latency trap: computed toy IVF recall@10 40/70/90/100% | The trap is tuning only for speed. Probe more clusters or widen graph search and recall rises, but latency climbs. Report recall at kay alongside latency, never alone. |
| 08 | 90.3 | 12.8 | Hybrid keyword+vector, RRF fusion, rerank | Hybrid search combines both: keywords nail exact names, codes, and rare terms, while vectors catch paraphrases and meaning. Fuse both ranked lists, then rerank the strongest candidates carefully. |
| 09 | 103.5 | 12.2 | Model/version mismatch trap: re-embed, version index, sync train/serve | A silent trap: embeddings from different model versions are not comparable, even with equal dimensions. Re-embed the corpus, version every index, and keep training and serving models in sync. |
| 10 | 116.1 | 13.4 | Chunking for RAG teaser + follow-up on chunk size/overlap | For retrieval augmented generation, chunk documents before embedding: too large dilutes meaning, too small loses context. Next, we build that pipeline. Follow-up: how choose chunk size and overlap? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.5 dB; measured
-16.05 LUFS / -1.45 dBTP), and copying the rendered video stream unchanged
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
