"""
ML Interview 50, #47: RAG Pipelines End to End.

Draft:  manim -ql ml47_rag.py RagVideo
Final:  manim -qh --frame_rate 30 ml47_rag.py RagVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: chunk counts/overlap overhead for a 10,000-token document, cosine
scores for the retrieved chunks, the prompt token budget, and the evaluation
percentages are computed in this file from original toy data. Reranker scores,
the 2-D chunk directions, and the evaluation audit counts are explicitly
labelled illustrative/schematic on screen. The refund-policy example is
invented for teaching.
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Rectangle,
    RoundedRectangle, Scene, Text, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments. (filled after synthesis)
SEG = [12.19, 12.98, 11.53, 11.13, 12.51, 12.0, 12.47, 12.17, 14.41, 13.39]


def txt(s, size=30, color=INK, weight=None, font=SANS):
    return Text(s, font=font, font_size=size, color=color,
                weight=weight if weight else "NORMAL")


def panel(w, h):
    return RoundedRectangle(corner_radius=0.18, width=w, height=h,
                            stroke_color=PANEL_EDGE, stroke_width=2,
                            fill_color=PANEL, fill_opacity=0.92)


def caption_bar(text):
    bar = RoundedRectangle(corner_radius=0.16, width=12.4, height=0.66,
                           stroke_color=PANEL_EDGE, stroke_width=1.5,
                           fill_color="#0E1528", fill_opacity=0.95)
    bar.move_to([0, -3.42, 0])
    t = txt(text, size=27)
    if t.width > 11.9:
        t.scale_to_fit_width(11.9)
    t.move_to(bar.get_center())
    return VGroup(bar, t)


def header(kicker, title):
    k = txt(kicker, size=22, color=YELLOW, weight=BOLD)
    k.to_edge(LEFT, buff=0.65).shift(UP * 3.32)
    t = txt(title, size=40, weight=BOLD)
    if t.width > 12.4:
        t.scale_to_fit_width(12.4)
    t.next_to(k, DOWN, buff=0.12, aligned_edge=LEFT)
    rule = Line(LEFT * 6.45, RIGHT * 6.45, color=PANEL_EDGE, stroke_width=2)
    rule.next_to(t, DOWN, buff=0.22)
    return VGroup(k, t, rule)


def chip(value, color, w=2.2, h=0.66, size=27):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.12:
        lab.scale_to_fit_width(w - 0.12)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


def card(x, y, w, h, lines, edge=PANEL_EDGE):
    """lines: list of (text, size, color, bold, mono)"""
    box = RoundedRectangle(corner_radius=0.16, width=w, height=h,
                           stroke_color=edge, stroke_width=2.5,
                           fill_color=PANEL, fill_opacity=0.95)
    box.move_to([x, y, 0])
    rows = VGroup()
    for s, size, col, bold, mono in lines:
        rows.add(txt(s, size=size, color=col,
                     weight=BOLD if bold else None,
                     font=MONO if mono else SANS))
    rows.arrange(DOWN, buff=0.16)
    if rows.width > w - 0.35:
        rows.scale_to_fit_width(w - 0.35)
    if rows.height > h - 0.25:
        rows.scale_to_fit_height(h - 0.25)
    rows.move_to(box.get_center())
    return VGroup(box, rows)


def arrow(x1, y1, x2, y2, col=YELLOW):
    return Arrow([x1, y1, 0], [x2, y2, 0], color=col, stroke_width=6,
                 buff=0.05, max_tip_length_to_length_ratio=0.25)


# ---- toy data (computed) ----------------------------------------------------
DOC_TOKENS = 10_000
CHUNK_ROWS = []          # (size, overlap, n_chunks, stored_tokens, overhead)
for _size, _ov in [(200, 20), (500, 50), (1000, 100)]:
    _n = math.ceil((DOC_TOKENS - _size) / (_size - _ov)) + 1
    CHUNK_ROWS.append((_size, _ov, _n, _n * _size, _n * _size / DOC_TOKENS - 1))

QUERY = np.array([2.4, 1.8])   # schematic direction
CHUNKS = [("refund policy: 30 days", np.array([2.7, 1.3])),
          ("exchange steps", np.array([2.0, 1.9])),
          ("shipping times", np.array([1.2, 2.6])),
          ("warranty terms", np.array([0.0, 2.8])),
          ("password reset", np.array([-2.4, 1.2])),
          ("office snacks", np.array([-0.6, -2.6]))]
def _cos(u, v):
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
RANKED = sorted([(n, _cos(QUERY, v), v) for n, v in CHUNKS], key=lambda r: -r[1])
TOP4 = RANKED[:4]
# illustrative cross-encoder rerank scores (labelled on screen)
RERANK = {"refund policy: 30 days": 0.94, "exchange steps": 0.61,
          "shipping times": 0.43, "warranty terms": 0.18}
RERANKED = sorted(TOP4, key=lambda r: -RERANK[r[0]])

PROMPT_PARTS = [("system instructions", 200), ("[1] refund chunk", 500),
                ("[2] exchange chunk", 500), ("[3] shipping chunk", 500),
                ("question", 30), ("answer reserve", 500)]
PROMPT_TOTAL = sum(n for _, n in PROMPT_PARTS)

RECALL_HITS, RECALL_QS = 17, 20        # illustrative labelled audit
FAITH_OK, FAITH_CLAIMS = 36, 40        # illustrative claim audit


class BaseVideo(Scene):
    def mark(self, label):
        self.seg_start = self.time
        if os.environ.get("LC_MARK"):
            print(f"MARK {label} {self.time:.2f}", flush=True)

    def finish(self, idx):
        remaining = self.seg_start + SEG[idx - 1] - self.time
        if remaining > 0.05:
            self.wait(remaining)

    def say(self, text, run_time=0.45):
        new = caption_bar(text)
        if self.caption is None:
            self.play(FadeIn(new, shift=UP * 0.15), run_time=run_time)
        else:
            self.play(FadeTransform(self.caption, new), run_time=run_time)
        self.caption = new

    def clear(self, *groups, run_time=0.6):
        anims = [FadeOut(g, shift=UP * 0.2) for g in groups if g is not None]
        if self.caption is not None:
            anims.append(FadeOut(self.caption))
            self.caption = None
        if anims:
            self.play(*anims, run_time=run_time)


class RagVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.hook_scene()       # 01 LLM doesn't know your docs
        self.chunk_scene()      # 02 offline: docs -> chunking tradeoff
        self.index_scene()      # 03 offline: embed -> vector index
        self.retrieve_scene()   # 04 online: query -> top-k cosine
        self.rerank_scene()     # 05 rerank -> prompt assembly
        self.generate_scene()   # 06 generate with citations
        self.eval_scene()       # 07 recall@k + faithfulness
        self.trap_scene()       # 08 garbage retrieval / split answer
        self.framework_scene()  # 09 stale index + framework card
        self.recap_scene()      # 10 recap + hybrid follow-up

    # -- 01 hook --------------------------------------------------------------
    def hook_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50  •  #47", size=23, color=YELLOW,
                    weight=BOLD).move_to([0, 3.05, 0])
        title = txt("RAG Pipelines End to End", size=50, weight=BOLD)
        if title.width > 11.5:
            title.scale_to_fit_width(11.5)
        title.move_to([0, 2.38, 0])
        hook = txt("The LLM doesn't know your documents. Retrieve first, then generate.",
                   size=29, color=MUTED)
        if hook.width > 12.2:
            hook.scale_to_fit_width(12.2)
        hook.move_to([0, 1.68, 0])
        q = card(-4.25, 0.15, 3.9, 1.55,
                 [("“What's our", 27, INK, True, False),
                  ("refund window?”", 27, INK, True, False),
                  ("private policy doc", 21, MUTED, False, True)], edge=BLUE)
        llm = card(0, 0.15, 2.7, 1.55,
                   [("LLM", 32, YELLOW, True, True),
                    ("no docs given", 21, MUTED, False, True)], edge=YELLOW)
        ans = card(4.25, 0.15, 3.9, 1.55,
                   [("“90 days.”", 30, RED, True, False),
                    ("confident · invented ✗", 22, RED, True, True)], edge=RED)
        a1, a2 = arrow(-2.2, 0.15, -1.45, 0.15), arrow(1.45, 0.15, 2.2, 0.15)
        note = txt("trained on public text  ≠  your policy, tickets, or wiki",
                   size=24, color=MUTED, font=MONO).move_to([0, -1.05, 0])
        fix = chip("RAG = retrieve evidence → then generate", GREEN,
                   w=8.2, h=0.74, size=27).move_to([0, -1.95, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(q), run_time=0.8)
        self.say("Ask about a private document the model never saw…")
        self.play(Create(a1), FadeIn(llm), Create(a2), FadeIn(ans), run_time=1.0)
        self.play(FadeIn(note), run_time=0.6)
        self.say("…and it may hallucinate a confident, wrong answer.")
        self.play(FadeIn(fix, shift=UP * 0.12), run_time=0.7)
        self.wait(1.4)
        self.finish(1)
        self.clear(badge, title, hook, q, llm, ans, a1, a2, note, fix)

    # -- 02 chunking ------------------------------------------------------------
    def chunk_scene(self):
        self.mark("02")
        head = header("OFFLINE · 1 OF 2", "Documents → chunks: size vs overlap")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        doc = card(-3.45, 1.35, 5.9, 0.95,
                   [("policy.pdf · wiki · tickets", 24, INK, True, True),
                    ("one 10,000-token document (toy)", 21, MUTED, False, True)],
                   edge=BLUE)
        self.play(FadeIn(doc, shift=UP * 0.12), run_time=0.7)
        self.say("Offline ingestion starts by splitting documents into chunks.")
        cols = [BLUE, ORANGE, GREEN, PURPLE]
        chunks = VGroup()
        for i in range(4):
            box = RoundedRectangle(corner_radius=0.12, width=4.6, height=0.62,
                                   stroke_color=cols[i], stroke_width=3,
                                   fill_color=cols[i], fill_opacity=0.18)
            box.move_to([-3.85 + (i % 2) * 0.8, 0.35 - i * 0.72, 0])
            lab = txt(f"chunk {i+1} · 500 tokens", size=22, color=cols[i],
                      weight=BOLD, font=MONO).move_to(box.get_center())
            chunks.add(VGroup(box, lab))
        ov = txt("50-token overlap at each seam", size=22, color=MUTED,
                 font=MONO).move_to([-3.45, -2.62, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in chunks],
                              lag_ratio=0.2, run_time=1.1))
        self.play(FadeIn(ov), run_time=0.5)
        # computed table, right
        rows = VGroup(txt("10,000-token doc (computed)", size=23, color=YELLOW,
                          weight=BOLD, font=MONO))
        for size, overlap, n, stored, overhead in CHUNK_ROWS:
            star = "  ← start" if size == 500 else ""
            col = GREEN if size == 500 else INK
            rows.add(txt(f"{size:>4}/{overlap:<3} → {n:>2} chunks (+{overhead:.0%}){star}",
                         size=26, color=col, weight=BOLD if size == 500 else None, font=MONO))
        rows.add(txt("small: precise, thin context", size=24, color=BLUE))
        rows.add(txt("large: rich, diluted match", size=24, color=ORANGE))
        rows.arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([3.35, -0.35, 0])
        if rows.width > 6.0:
            rows.scale_to_fit_width(6.0)
        self.play(FadeIn(rows, shift=UP * 0.12), run_time=0.8)
        self.say("500 with 50 overlap is a starting point — tune it, don't guess.")
        self.wait(1.6)
        self.finish(2)
        self.clear(head, doc, chunks, ov, rows)

    # -- 03 embed + index ---------------------------------------------------------
    def index_scene(self):
        self.mark("03")
        head = header("OFFLINE · 2 OF 2", "Embed every chunk → vector index")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        c1 = chip("chunk 1", BLUE, w=1.8, h=0.62, size=24).move_to([-5.5, 1.15, 0])
        c2 = chip("chunk 2", ORANGE, w=1.8, h=0.62, size=24).move_to([-5.5, 0.35, 0])
        c3 = chip("chunk 3", GREEN, w=1.8, h=0.62, size=24).move_to([-5.5, -0.45, 0])
        enc = card(-2.85, 0.35, 2.4, 1.5,
                   [("embedding", 25, YELLOW, True, True),
                    ("model", 25, YELLOW, True, True),
                    ("one model, pinned", 20, MUTED, False, True)], edge=YELLOW)
        vec = chip("[0.21, −0.84, 0.37, …]", PURPLE, w=3.9, h=0.7, size=26)
        vec.move_to([0.75, 0.35, 0])
        a1, a2 = arrow(-4.55, 0.35, -4.1, 0.35), arrow(-1.6, 0.35, -1.25, 0.35)
        ann = chip("ANN index: HNSW / IVF", GREEN, w=3.4, h=0.7, size=24).move_to([4.75, 0.35, 0])
        a_ann = arrow(2.75, 0.35, 3.0, 0.35, col=GREEN)
        self.play(FadeIn(c1), FadeIn(c2), FadeIn(c3), run_time=0.7)
        self.say("The same embedding model encodes every chunk.")
        self.play(Create(a1), FadeIn(enc), Create(a2), FadeIn(vec), Create(a_ann), FadeIn(ann), run_time=1.0)
        idx = panel(11.6, 1.85).move_to([0, -1.75, 0])
        idx_t = txt("VECTOR INDEX  +  metadata", size=24, color=GREEN,
                    weight=BOLD, font=MONO).move_to([-3.15, -1.12, 0])
        meta = VGroup(
            txt("id  vector        source        updated     access", size=21,
                color=MUTED, font=MONO),
            txt("c1  [0.21, …]     policy.pdf    2026-12     all staff", size=21,
                font=MONO),
            txt("c2  [−0.44, …]    wiki/returns  2026-11     support", size=21,
                font=MONO),
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([0.4, -2.05, 0])
        if meta.width > 11.0:
            meta.scale_to_fit_width(11.0)
        a3 = arrow(0.75, -0.1, 0.75, -0.75, col=GREEN)
        self.play(Create(a3), FadeIn(idx), FadeIn(idx_t), FadeIn(meta), run_time=0.9)
        self.say("Store metadata too: source, date, and who may see it.")
        self.wait(1.6)
        self.finish(3)
        self.clear(head, c1, c2, c3, enc, vec, ann, a_ann, a1, a2, a3, idx, idx_t, meta)

    # -- 04 retrieve ----------------------------------------------------------------
    def retrieve_scene(self):
        self.mark("04")
        head = header("ONLINE · RETRIEVE", "Embed the query, take the top-k")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        q = chip("“refund window?” → query vector", YELLOW, w=6.4, h=0.68, size=25)
        q.move_to([-3.3, 1.62, 0])
        self.play(FadeIn(q, shift=UP * 0.12), run_time=0.6)
        self.say("Same model embeds the question — same space, comparable vectors.")
        lpan = panel(6.1, 3.9).move_to([-3.3, -0.75, 0])
        cx, cy, sc = -3.3, -0.9, 0.58
        def mp(v):
            return [cx + sc * float(v[0]), cy + sc * float(v[1]), 0]
        top4 = {n for n, _, _ in TOP4}
        dots_g, labs, links = VGroup(), VGroup(), VGroup()
        offsets = {"refund policy: 30 days": (0.25, -0.45), "exchange steps": (1.1, -0.5),
                   "shipping times": (-1.2, 0.12), "warranty terms": (1.0, 0.42),
                   "password reset": (0.3, -0.4), "office snacks": (0.8, 0.18)}
        for name, score, v in RANKED:
            col = GREEN if name in top4 else GREY
            dots_g.add(Dot(mp(v), radius=0.1, color=col))
            # top-cluster labels would collide; the ranked list names them
            if name not in ("shipping times", "warranty terms", "exchange steps"):
                short = name.split(":")[0]
                t = txt(short, size=19, color=col, font=MONO)
                o = offsets[name]
                t.move_to([mp(v)[0] + o[0], mp(v)[1] + o[1], 0])
                labs.add(t)
            if name in top4:
                links.add(DashedLine(mp(QUERY), mp(v), color=GREEN,
                                     stroke_width=2.5, dash_length=0.09))
        qarrow = Arrow(mp([0, 0]), mp(QUERY), color=YELLOW, stroke_width=6,
                       buff=0, max_tip_length_to_length_ratio=0.14)
        qlab = txt("query", size=23, color=YELLOW, weight=BOLD, font=MONO)
        qlab.move_to([mp(QUERY)[0] - 0.85, mp(QUERY)[1] + 0.42, 0])
        schem = txt("schematic 2-D directions · scores computed", size=19,
                    color=MUTED, font=MONO).move_to([-3.3, -2.95, 0])
        self.play(FadeIn(lpan), FadeIn(dots_g), FadeIn(labs), FadeIn(schem),
                  run_time=0.8)
        self.play(Create(qarrow), FadeIn(qlab), run_time=0.7)
        self.play(LaggedStart(*[Create(l) for l in links], lag_ratio=0.2,
                              run_time=1.0))
        self.say("Rank every chunk by cosine similarity; keep the top four.")
        rows = VGroup(txt("top-4 shortlist (cosine)", size=24, color=YELLOW,
                          weight=BOLD, font=MONO))
        for i, (name, score, _) in enumerate(TOP4, 1):
            rows.add(txt(f"{i}. {name:<24} {score:.2f}", size=24, color=GREEN,
                         weight=BOLD, font=MONO))
        rows.add(txt("fast + rough → rerank next", size=23, color=MUTED))
        rows.arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([3.45, -0.55, 0])
        if rows.width > 5.9:
            rows.scale_to_fit_width(5.9)
        self.play(FadeIn(rows, shift=UP * 0.12), run_time=0.8)
        self.wait(1.6)
        self.finish(4)
        self.clear(head, q, lpan, dots_g, labs, links, qarrow, qlab, schem, rows)

    # -- 05 rerank + prompt ------------------------------------------------------------
    def rerank_scene(self):
        self.mark("05")
        head = header("ONLINE · RERANK + PROMPT", "Rerank the shortlist, assemble the prompt")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.0, 4.6).move_to([-3.35, -0.25, 0])
        before = VGroup(txt("vector order (cosine)", size=22, color=MUTED,
                            weight=BOLD, font=MONO))
        for i, (name, score, _) in enumerate(TOP4, 1):
            before.add(txt(f"{i}. {name.split(':')[0]:<16} {score:.2f}",
                           size=22, color=GREY, font=MONO))
        before.arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([-3.35, 0.92, 0])
        self.play(FadeIn(lpan), FadeIn(before), run_time=0.7)
        self.say("Cosine put 'exchange steps' first — close, but not the answer.")
        down = arrow(-3.35, -0.05, -3.35, -0.5, col=ORANGE)
        after = VGroup(txt("reranked (illustrative scores)", size=22, color=ORANGE,
                           weight=BOLD, font=MONO))
        for i, (name, _, _) in enumerate(RERANKED, 1):
            col = GREEN if i <= 3 else RED
            keep = "keep" if i <= 3 else "drop"
            after.add(txt(f"{i}. {name.split(':')[0]:<16} {RERANK[name]:.2f}  {keep}",
                          size=22, color=col, weight=BOLD if i == 1 else None, font=MONO))
        after.arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([-3.35, -1.5, 0])
        self.play(Create(down), FadeIn(after, shift=UP * 0.12), run_time=0.9)
        self.say("A cross-encoder reranker reads query + chunk together.")
        rpan = panel(5.6, 4.6).move_to([3.55, -0.25, 0])
        prows = VGroup(txt("PROMPT (tokens)", size=23, color=BLUE, weight=BOLD,
                           font=MONO))
        for name, n in PROMPT_PARTS:
            prows.add(txt(f"{name:<22} {n:>4}", size=22, font=MONO))
        prows.add(txt(f"{'total':<22} {PROMPT_TOTAL:>4}", size=24, color=GREEN,
                      weight=BOLD, font=MONO))
        prows.add(txt("cite [1][2][3] · evidence only", size=21, color=YELLOW,
                      font=MONO))
        prows.arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([3.55, -0.25, 0])
        if prows.width > 5.2:
            prows.scale_to_fit_width(5.2)
        self.play(FadeIn(rpan), FadeIn(prows, shift=UP * 0.12), run_time=0.8)
        self.say("Assemble instructions, best chunks, and question — within budget.")
        self.wait(1.4)
        self.finish(5)
        self.clear(head, lpan, before, down, after, rpan, prows)

    # -- 06 generate ---------------------------------------------------------------------
    def generate_scene(self):
        self.mark("06")
        head = header("ONLINE · GENERATE", "Answer from evidence, with citations")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        ev = card(-3.9, 0.55, 4.9, 2.2,
                  [("[1] refund policy", 24, GREEN, True, True),
                   ("“Refunds are available", 25, INK, False, False),
                   ("within 30 days of delivery.”", 25, INK, False, False),
                   ("source: policy.pdf", 21, MUTED, False, True)], edge=GREEN)
        self.play(FadeIn(ev, shift=UP * 0.12), run_time=0.7)
        self.say("The prompt carries the evidence and its source labels.")
        llm = card(0.15, 0.55, 2.3, 1.5,
                   [("LLM", 32, YELLOW, True, True),
                    ("grounded", 21, MUTED, False, True)], edge=YELLOW)
        ans = card(4.15, 0.55, 4.3, 2.2,
                   [("“You can get a refund", 25, INK, True, False),
                    ("within 30 days [1].”", 25, GREEN, True, False),
                    ("every claim → a chunk", 21, MUTED, False, True)], edge=GREEN)
        a1, a2 = arrow(-1.35, 0.55, -1.05, 0.55), arrow(1.35, 0.55, 1.95, 0.55)
        self.play(Create(a1), FadeIn(llm), Create(a2), FadeIn(ans), run_time=1.0)
        self.say("Now the answer cites chunk one — verifiable, not invented.")
        chips = VGroup(chip("users can verify", BLUE, w=3.6, h=0.66, size=24),
                       chip("debug bad answers", ORANGE, w=3.9, h=0.66, size=24),
                       chip("say “not found” if weak", PURPLE, w=4.3, h=0.66, size=24))
        chips.arrange(RIGHT, buff=0.3).move_to([0, -1.55, 0])
        if chips.width > 12.4:
            chips.scale_to_fit_width(12.4)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.25, run_time=1.0))
        self.say("No good evidence? The model should say so, not guess.")
        self.wait(1.4)
        self.finish(6)
        self.clear(head, ev, llm, ans, a1, a2, chips)

    # -- 07 evaluation ---------------------------------------------------------------------
    def eval_scene(self):
        self.mark("07")
        head = header("EVALUATION", "Measure retrieval and generation separately")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        sub = txt("illustrative labelled audit · percentages computed", size=22,
                  color=MUTED, font=MONO).move_to([0, 1.7, 0])
        self.play(FadeIn(sub), run_time=0.5)

        def metric(x, title, frac_text, value, col, lines):
            pan = panel(5.7, 3.9).move_to([x, -0.55, 0])
            rows = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                          txt(frac_text, size=30, weight=BOLD, font=MONO))
            for s in lines:
                rows.add(txt(s, size=23, color=MUTED))
            rows.arrange(DOWN, buff=0.26).move_to([x, 0.15, 0])
            if rows.width > 5.3:
                rows.scale_to_fit_width(5.3)
            bg = Rectangle(width=4.6, height=0.42, stroke_color=PANEL_EDGE,
                           stroke_width=2, fill_color=PANEL, fill_opacity=1)
            bg.move_to([x, -1.85, 0])
            fill = Rectangle(width=4.6 * value, height=0.42, stroke_color=col,
                             stroke_width=2, fill_color=col, fill_opacity=0.8)
            fill.move_to([x - 2.3 + 4.6 * value / 2, -1.85, 0])
            return VGroup(pan, rows, bg, fill)

        left = metric(-3.25, "recall@5  (retrieval)",
                      f"{RECALL_HITS}/{RECALL_QS} = {RECALL_HITS/RECALL_QS:.0%}",
                      RECALL_HITS / RECALL_QS, BLUE,
                      ["right chunk in the top-5?", "miss here = answer can't recover"])
        right = metric(3.25, "faithfulness  (generation)",
                       f"{FAITH_OK}/{FAITH_CLAIMS} = {FAITH_OK/FAITH_CLAIMS:.0%}",
                       FAITH_OK / FAITH_CLAIMS, GREEN,
                       ["claims supported by evidence?", "unsupported claim = hallucination"])
        self.play(FadeIn(left, shift=UP * 0.12), run_time=0.8)
        self.say("Recall at k: did retrieval even find the right chunk?")
        self.play(FadeIn(right, shift=UP * 0.12), run_time=0.8)
        self.say("Faithfulness: is every claim supported by what was retrieved?")
        self.wait(1.6)
        self.finish(7)
        self.clear(head, sub, left, right)

    # -- 08 trap ------------------------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE TRAP", "Garbage retrieval → confident wrong answer")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        bad = card(-4.1, 0.95, 4.4, 1.5,
                   [("retrieved: office snacks,", 23, RED, True, True),
                    ("password reset, warranty", 23, RED, True, True),
                    ("refund chunk never ranked", 21, MUTED, False, True)], edge=RED)
        llm = card(0, 0.95, 2.3, 1.5,
                   [("LLM", 30, YELLOW, True, True),
                    ("still answers", 20, MUTED, False, True)], edge=YELLOW)
        ans = card(4.1, 0.95, 4.4, 1.5,
                   [("“90 days [2].”", 27, RED, True, False),
                    ("fluent · cited · wrong ✗", 22, RED, True, True)], edge=RED)
        a1, a2 = arrow(-1.8, 0.95, -1.25, 0.95), arrow(1.25, 0.95, 1.8, 0.95)
        self.play(FadeIn(bad), Create(a1), FadeIn(llm), Create(a2), FadeIn(ans),
                  run_time=1.0)
        self.say("Bad chunks in, polished wrong answer out — citation included.")
        split_t = txt("chunk boundary splits the answer:", size=24, color=ORANGE,
                      weight=BOLD, font=MONO).move_to([0, -0.35, 0])
        s1 = card(-3.25, -1.35, 5.9, 1.05,
                  [("chunk A: “…refunds are available within”", 23, INK, False, True)],
                  edge=ORANGE)
        s2 = card(3.25, -1.35, 5.9, 1.05,
                  [("chunk B: “30 days of delivery, except…”", 23, INK, False, True)],
                  edge=ORANGE)
        fix = txt("fix: overlap · structure-aware splits · check recall@k first",
                  size=24, color=GREEN, weight=BOLD, font=MONO).move_to([0, -2.45, 0])
        if fix.width > 12.2:
            fix.scale_to_fit_width(12.2)
        self.play(FadeIn(split_t), FadeIn(s1), FadeIn(s2), run_time=0.9)
        self.say("And a boundary can cut the one sentence you needed in half.")
        self.play(FadeIn(fix), run_time=0.6)
        self.wait(1.4)
        self.finish(8)
        self.clear(head, bad, llm, ans, a1, a2, split_t, s1, s2, fix)

    # -- 09 stale + framework --------------------------------------------------------------------
    def framework_scene(self):
        self.mark("09")
        head = header("FRAMEWORK CARD", "Offline · online · evaluate — and stay fresh")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        stale = chip("stale index = yesterday's policy, retrieved confidently",
                     RED, w=10.6, h=0.7, size=25).move_to([0, 1.5, 0])
        self.play(FadeIn(stale, shift=UP * 0.12), run_time=0.6)
        self.say("Documents change: re-ingest, expire, and version the index.")
        cols = [
            ("OFFLINE", BLUE, ["parse + clean docs", "chunk + overlap",
                               "embed (pinned model)", "index + metadata"]),
            ("ONLINE", GREEN, ["embed query", "top-k retrieve",
                               "rerank shortlist", "prompt → cite → answer"]),
            ("EVALUATE", ORANGE, ["recall@k", "faithfulness",
                                  "latency + cost", "freshness + access"]),
        ]
        cards = VGroup()
        for i, (title, col, items) in enumerate(cols):
            x = -4.25 + i * 4.25
            pan = panel(3.95, 3.5).move_to([x, -0.85, 0])
            rows = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO))
            for it in items:
                rows.add(txt("· " + it, size=23))
            rows.arrange(DOWN, buff=0.3, aligned_edge=LEFT)
            if rows.width > 3.55:
                rows.scale_to_fit_width(3.55)
            rows.move_to(pan.get_center())
            cards.add(VGroup(pan, rows))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Say it in this order and the system design stays coherent.")
        self.wait(1.6)
        self.finish(9)
        self.clear(head, stale, cards)

    # -- 10 recap -----------------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Chunk → embed → index → retrieve → answer")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = ["chunk", "embed", "index", "retrieve",
                 "rerank", "prompt", "generate", "evaluate"]
        pipe = VGroup()
        for i, s in enumerate(steps):
            col = GREEN if i >= 6 else (ORANGE if i >= 3 else BLUE)
            pipe.add(chip(s, col, w=2.55, h=0.68, size=25))
            if i < len(steps) - 1 and i != 3:
                pipe.add(txt("→", size=26, color=YELLOW, weight=BOLD))
        # two rows of four
        row1 = VGroup(*pipe[:7]).arrange(RIGHT, buff=0.16).move_to([0, 1.25, 0])
        row2 = VGroup(*pipe[7:]).arrange(RIGHT, buff=0.16).move_to([0, 0.3, 0])
        for r in (row1, row2):
            if r.width > 12.4:
                r.scale_to_fit_width(12.4)
        self.play(FadeIn(row1, shift=UP * 0.12), run_time=0.8)
        self.say("Offline builds the memory; online retrieves and answers.")
        self.play(FadeIn(row2, shift=UP * 0.12), run_time=0.8)
        hybrid = card(0, -1.15, 10.8, 1.35,
                      [("hybrid search:  BM25 keywords  +  vector meaning  →  fuse, then rerank",
                        25, PURPLE, True, True),
                       ("exact codes and names are where pure vectors stumble",
                        22, MUTED, False, False)], edge=PURPLE)
        self.play(FadeIn(hybrid, shift=UP * 0.12), run_time=0.8)
        self.say("Keywords catch exact terms that vectors can blur past.")
        q = txt("Follow-up: when do you add hybrid search over vectors alone?",
                size=28, weight=BOLD)
        if q.width > 12.2:
            q.scale_to_fit_width(12.2)
        q.move_to([0, -2.45, 0])
        self.play(FadeIn(q, shift=UP * 0.12), run_time=0.6)
        self.finish(10)
        self.clear(head, row1, row2, hybrid, q, run_time=0.6)
        self.wait(0.2)
