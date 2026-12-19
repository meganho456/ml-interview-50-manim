# ML Interview 50 #46 — Transformers & Attention (Interview Version) — Narration Script & Segment Manifest

Video: `ml46_transformers_voiceover.mp4` (128.7s, 1920x1080@30)
Scene: `ml46_transformers.py` (Manim 0.19.1, no LaTeX; draft-inspected at
480p15, contact sheet reviewed and fixed, then rendered 1080p30)
Voice: a generic synthetic English voice (**Kokoro, af_heart, speed 1.0**). It is
**not** Megan's voice and not a clone of it.
Script: 311 words in 10 segments, written to be spoken
("d k" and "K V" are spoken, "d_k" and "KV" are shown). Mixed
loudness-normalized to -16 LUFS integrated (measured -16.16 LUFS,
true peak -1.83 dBTP on the final file; mux ceiling set to -1.9 dB so the
AAC encode stays under -1.4 dBTP). No tempo adjustment
was applied to any segment. Pronunciation was not verified by ear.
Captions: on-screen caption bar per beat, plus `ml46_transformers.srt` (segment-level).
Thumbnail: `ml46_transformers_thumbnail.png` (1280x720). Contact sheet:
`ml46_transformers_contact_sheet.jpg`.

## Accuracy notes

- The sentence "the animal didn't cross because it was tired" is the classic
  coreference example, reworded here; all vectors are original and hand-set.
  Toy Q_it=(2,1,0,1), d_k=4, and the 8 keys / 8 values in the scene file are
  **illustrative** (labelled on screen); scaled scores (animal 2.50, cross
  1.50, tired 1.00, it 0.75, didn't 0.50, rest 0.00), softmax weights
  (animal 47%, cross 17%, tired 10%, it 8%, didn't 6%, rest 4% each) and the
  weighted value sum out_it=(0.95, 0.46) are computed in-scene with numpy,
  not typed in. A real trained model need not give these weights.
- Multi-head example is computed: d_model=512, 8 heads → d_k=64 each; only
  4 heads are drawn and their roles (coreference/syntax/nearby/position) are
  illustrative specializations, not guaranteed properties of trained heads.
- "Attention alone is permutation invariant" is stated for self-attention
  without positional information or masking (strictly, permutation
  equivariant at the token level); the on-screen wording is the interview
  shorthand and the fix (learned or sinusoidal positions) is shown.
- Causal mask grid is schematic (first 5 tokens, columns numbered 1–5 in the
  same order); masked scores → −∞ before softmax → weight exactly 0.
- Cost bars are computed n² score counts per head: n=1,024 → 1.0M,
  2,048 → 4.2M, 4,096 → 16.8M. KV-cache memory is computed from the stated
  assumptions: 2 (K and V) × 32 layers × 4,096 tokens × 4,096 dims × 2 bytes
  (fp16) ≈ 2.15 GB, growing linearly with context; real figures vary with
  grouped-query attention, head count and precision.
- The √d_k rationale (Var(Q·K) ≈ d_k for independent unit-variance
  components, scaling keeps variance ≈ 1 and avoids softmax saturation /
  vanishing gradients) is the standard argument from the original paper.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.2 | 12.0 | Hook: what does "it" refer to; no recurrence/convolution | Interview question: in, the animal didn't cross because it was tired, how does a transformer know what it refers to? No recurrence, no convolution: every token can look at every other token. |
| 02 | 12.5 | 12.1 | Self-attention intuition: embeddings gather context in parallel | That is self-attention. Each token starts as an embedding, then gathers context from the whole sequence in parallel, building a new representation informed by the tokens most relevant to it. |
| 03 | 25.0 | 11.5 | Q/K/V projections and their roles | Every token makes three projections. Its query asks what am I looking for, its key advertises what I contain, and its value carries the content it will actually pass along if selected. |
| 04 | 36.9 | 11.2 | Scaled scores + softmax computed; animal 47% | For the token it, dot its query with every key, divide by the square root of d k, and softmax. In this toy example, animal wins with about forty-seven percent of the attention. |
| 05 | 48.4 | 11.1 | Weighted value sum out_it=(0.95,0.46) + formula card | Then output is the weighted sum of values: mostly animal, some cross and tired. That is the whole formula: softmax of Q K transpose over root d k, times V. |
| 06 | 59.9 | 12.2 | Multi-head: parallel heads, concat, W_O; 512/8=64 | Multi-head attention runs several of these in parallel. Different heads can track coreference, syntax, or nearby words; their outputs are concatenated and mixed by one final learned projection. |
| 07 | 72.5 | 13.5 | Permutation-invariance trap + positional encoding fix | But attention alone is permutation invariant: shuffle the tokens and nothing changes. So we add positional information, learned or sinusoidal, letting the model use word order, not just word identity. |
| 08 | 86.3 | 14.0 | Causal mask: future → −∞ → weight 0 | Decoders also need a causal mask. When generating, each position may attend only to itself and earlier tokens; future positions get minus infinity before softmax, so their weight becomes exactly zero. |
| 09 | 100.7 | 13.5 | O(n²·d) cost bars + KV cache memory ≈2.15 GB | The cost trap: attention scores grow as n squared times d. Double the context, quadruple the score matrix. A K V cache avoids recomputing past keys and values, but its memory grows with context. |
| 10 | 114.5 | 14.1 | Recap + follow-up: why divide by √d_k | Recap: queries match keys, softmax makes weights, values get mixed. Likely follow-up: why divide by root d k? It keeps dot products at unit-ish variance, avoiding saturated softmax and vanishing gradients. |

Audio for each segment is in `narration_segments_kokoro/`
as `01.mp3` ... `10.mp3`, matching the numbers above (`synth_narration.py`
regenerates them, skipping files that already exist). The voiced final was
made by delaying each segment to its start time (`mux_final.py`), mixing,
loudness-normalizing (-16 LUFS target, true-peak ceiling -1.9 dB in mux; measured -16.16 LUFS / -1.83 dBTP), and
copying the rendered video stream unchanged (AAC 160k audio).

## Regenerating narration later

Synthesize each segment above as its own file named `01` ... `10`, aiming
roughly for the durations above, then loudness-normalize, place each at its
start time, and re-mux onto the same video — the picture does not need to be
re-rendered. No voice cloning is set up or used. Synthetic-voice disclosure
should accompany any published video.

## Imperfections / notes

- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- Pronunciation was not verified by ear (e.g. "d k", "K V", "unit-ish").
- Toy attention weights are hand-set to make "animal" win; flagged
  illustrative on screen and above.
- Review-before-publish only: nothing has been uploaded or published.
