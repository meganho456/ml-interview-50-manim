"""
ML Interview 50, #45: Embeddings & Vector Search.

Draft:  manim -ql ml45_embeddings.py EmbeddingsVideo
Final:  manim -qh --frame_rate 30 ml45_embeddings.py EmbeddingsVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: numbers are computed in this file with numpy from original toy
data, except items explicitly labelled schematic on screen (the 2-D cluster
map positions/labels, HNSW graph layout, hybrid list contents, chunk bars).
Cosine values come from toy vectors a=(3,1), b=(2,2), c=(-1,2). Exact-search
cost is 10,000,000 x 768 computed in code, plus float32 storage. The
recall-vs-scanned bars are computed from a 320-point, 8-cluster toy
(seed 45, sd 0.45): exact Euclidean top-10 vs IVF probing 1/2/3/all
nearest centroids. Hybrid fusion scores are reciprocal-rank fusion
1/(60+rank) computed from the shown ranks.
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Rectangle,
    RoundedRectangle, Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments.
SEG = [12.6, 12.11, 14.54, 10.87, 12.79, 11.3, 11.75, 12.64, 12.0, 13.2]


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


# ---- toy data (numpy) -------------------------------------------------------
_rng = np.random.default_rng(45)
CLUSTER_CENTERS = [np.array([-1.7, 0.95]), np.array([1.55, 0.85]),
                   np.array([0.05, -1.35])]
CLUSTER_COLORS = [BLUE, ORANGE, GREEN]
CLUSTERS = [_rng.normal(c, [0.42, 0.34], size=(18, 2))
            for c in CLUSTER_CENTERS]

A = np.array([3.0, 1.0]); B = np.array([2.0, 2.0]); C = np.array([-1.0, 2.0])
def _cos(u, v):
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
COS_AB, COS_AC = _cos(A, B), _cos(A, C)
A_HAT, B_HAT = A / np.linalg.norm(A), B / np.linalg.norm(B)

# query / top-k toy: item vectors (schematic directions), cosine computed
ITEMS = [("puppy care", np.array([2.9, 1.0])), ("dog training", np.array([2.3, 1.7])),
         ("vet visits", np.array([1.5, 2.5])), ("car repair", np.array([-2.4, 1.2])),
         ("pasta recipe", np.array([-0.6, -2.6])), ("stock tips", np.array([0.4, -2.8]))]
QUERY = np.array([2.4, 1.8])
ITEM_SCORES = sorted([(name, _cos(QUERY, v), v) for name, v in ITEMS],
                     key=lambda r: -r[1])

N_ITEMS, DIM = 10_000_000, 768
EXACT_OPS = N_ITEMS * DIM                       # multiply-adds per query
EXACT_GB = N_ITEMS * DIM * 4 / 1e9              # float32 storage, GB

# IVF recall toy: 320 points, 8 clusters, exact top-10 vs probing
_rng2 = np.random.default_rng(45)
IVF_CENTERS = np.array([[-2.2, 1.2], [-0.7, 1.5], [0.9, 1.3], [2.3, 0.9],
                        [-1.4, -1.1], [0.6, -1.3], [2.2, -1.0], [-2.4, -0.2]])
IVF_PTS = np.vstack([_rng2.normal(c, 0.45, size=(40, 2)) for c in IVF_CENTERS])
IVF_Q = np.array([-1.0, 0.2])
_d = np.linalg.norm(IVF_PTS - IVF_Q, axis=1)
_exact10 = set(np.argsort(_d)[:10].tolist())
_assign = np.argmin(np.linalg.norm(IVF_PTS[:, None] - IVF_CENTERS[None], axis=2), axis=1)
_order = np.argsort(np.linalg.norm(IVF_CENTERS - IVF_Q, axis=1))
IVF_ROWS = []                                   # (probes, scanned, recall@10)
for _p in [1, 2, 3, 8]:
    _cand = np.where(np.isin(_assign, _order[:_p]))[0]
    _top = _cand[np.argsort(_d[_cand])[:10]]
    IVF_ROWS.append((_p, len(_cand), len(set(_top.tolist()) & _exact10) / 10))

# hybrid RRF toy (list contents schematic; fusion scores computed)
KW_LIST = ["SKU-4821 guide", "refund policy", "shipping FAQ", "warranty terms"]
VEC_LIST = ["returns help", "refund policy", "exchange steps", "shipping FAQ"]
def _rrf(name):
    s = 0.0
    if name in KW_LIST:
        s += 1.0 / (60 + KW_LIST.index(name) + 1)
    if name in VEC_LIST:
        s += 1.0 / (60 + VEC_LIST.index(name) + 1)
    return s
FUSED = sorted(set(KW_LIST + VEC_LIST), key=lambda n: -_rrf(n))


def mapper(cx, cy, scale):
    return lambda p: [cx + scale * float(p[0]), cy + scale * float(p[1]), 0]


def dots(pts, mp, radius=0.07, color=GREY):
    return VGroup(*[Dot(mp(p), radius=radius, color=color) for p in pts])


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


class EmbeddingsVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()      # 01 item -> dense vector
        self.cluster_scene()    # 02 semantic neighbors
        self.cosine_scene()     # 03 cosine similarity
        self.query_scene()      # 04 query -> top-k
        self.exact_scene()      # 05 exact search cost
        self.ann_scene()        # 06 IVF + HNSW
        self.recall_scene()     # 07 recall vs latency trap
        self.hybrid_scene()     # 08 hybrid search
        self.version_scene()    # 09 model/version mismatch
        self.chunk_scene()      # 10 chunking + RAG teaser

    def cluster_map(self, cx, cy, scale, labels=True, radius=0.065):
        mp = mapper(cx, cy, scale)
        groups = [dots(pts, mp, radius=radius, color=col)
                  for pts, col in zip(CLUSTERS, CLUSTER_COLORS)]
        labs = VGroup()
        if labels:
            for words, center, col in [
                    ("dog · puppy · vet", CLUSTER_CENTERS[0], BLUE),
                    ("car · engine · road", CLUSTER_CENTERS[1], ORANGE),
                    ("recipe · pasta · chef", CLUSTER_CENTERS[2], GREEN)]:
                t = txt(words, size=23, color=col, weight=BOLD, font=MONO)
                t.move_to([cx + scale * center[0],
                           cy + scale * center[1] + 0.62, 0])
                labs.add(t)
        return VGroup(*groups), labs

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50  •  #45", size=23, color=YELLOW,
                    weight=BOLD).move_to([0, 3.05, 0])
        title = txt("Embeddings & Vector Search", size=50, weight=BOLD)
        if title.width > 11.5:
            title.scale_to_fit_width(11.5)
        title.move_to([0, 2.38, 0])
        hook = txt("Meaning becomes geometry: similar items, nearby vectors.",
                   size=30, color=MUTED).move_to([0, 1.68, 0])
        card = panel(4.3, 1.5).move_to([-3.9, 0.15, 0])
        card_t = VGroup(txt('"best puppy food"', size=28, weight=BOLD),
                        txt("text · item · user", size=23, color=MUTED, font=MONO))
        card_t.arrange(DOWN, buff=0.18).move_to(card.get_center())
        arrow = Arrow([-1.55, 0.15, 0], [-0.35, 0.15, 0], color=YELLOW,
                      stroke_width=6, buff=0.05, max_tip_length_to_length_ratio=0.22)
        enc = txt("embedding\nmodel", size=23, color=YELLOW, weight=BOLD,
                  font=MONO).move_to([-0.95, 0.95, 0])
        vec = chip("[0.21, −0.84, 0.37, … ]", BLUE, w=4.6, h=0.78, size=29)
        vec.move_to([2.85, 0.55, 0])
        dim = txt("768 numbers (typical)", size=24, color=GREEN, weight=BOLD,
                  font=MONO).move_to([2.85, -0.28, 0])
        cmap, _ = self.cluster_map(2.9, -1.75, 0.52, labels=False, radius=0.055)
        note = txt("dense vector → point in space", size=24, color=MUTED,
                   font=MONO).move_to([-3.9, -1.15, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(card), FadeIn(card_t),
                  run_time=0.8)
        self.say("Text, item, or user in — a dense vector out.")
        self.play(Create(arrow), FadeIn(enc), FadeIn(vec, shift=RIGHT * 0.15),
                  FadeIn(dim), run_time=1.0)
        self.play(FadeIn(cmap), FadeIn(note), run_time=0.8)
        self.say("Search becomes geometry, not just matching words.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, title, hook, card, card_t, arrow, enc, vec, dim,
                   cmap, note)

    # -- 02 semantic clusters -------------------------------------------------
    def cluster_scene(self):
        self.mark("02")
        head = header("THE MAP", "Semantic neighbors cluster together")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.6, 4.7).move_to([-2.35, -0.1, 0])
        cmap, labs = self.cluster_map(-2.35, -0.25, 1.15)
        schem = txt("schematic 2-D projection of a high-D space", size=20,
                    color=MUTED, font=MONO).move_to([-2.35, -2.18, 0])
        self.play(FadeIn(lpan), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(g) for g in cmap], lag_ratio=0.3,
                              run_time=1.2))
        self.play(FadeIn(labs), FadeIn(schem), run_time=0.7)
        self.say("Dogs, puppies, and vets land in one neighborhood.")
        # query star + neighbor ring on the pet cluster
        mp = mapper(-2.35, -0.25, 1.15)
        qpos = mp([-1.55, 1.05])
        star = Dot(qpos, radius=0.13, color=YELLOW)
        ring = Circle(radius=0.72, color=YELLOW, stroke_width=3)
        ring.move_to(mp(CLUSTER_CENTERS[0]))
        qlab = txt("query", size=23, color=YELLOW, weight=BOLD, font=MONO)
        qlab.move_to([qpos[0] + 0.85, qpos[1] - 0.15, 0])
        self.play(FadeIn(star, scale=0.5), Create(ring), FadeIn(qlab),
                  run_time=0.9)
        self.say("Distance is a proxy for semantic similarity.")
        notes = VGroup(
            txt("training shapes\nthe neighborhoods", size=26, color=BLUE,
                weight=BOLD, font=MONO),
            txt("similar meaning\n→ nearby points", size=24, color=MUTED),
            txt("unrelated meaning\n→ far apart", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([4.35, -0.1, 0])
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(2)
        self.clear(head, lpan, cmap, labs, schem, star, ring, qlab, notes)

    # -- 03 cosine --------------------------------------------------------------
    def cosine_scene(self):
        self.mark("03")
        head = header("SIMILARITY", "Cosine: compare direction, ignore length")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("cos(a, b)  =  (a · b) / (|a| |b|)", size=36,
                      color=YELLOW, weight=BOLD, font=MONO).move_to([0, 1.62, 0])
        self.play(Write(formula), run_time=1.0)
        lpan = panel(6.1, 3.9).move_to([-3.3, -0.75, 0])
        origin = [-5.15, -1.85, 0]
        sc = 0.78
        def arrow_to(v, col):
            return Arrow(origin, [origin[0] + sc * v[0], origin[1] + sc * v[1], 0],
                         color=col, stroke_width=6, buff=0,
                         max_tip_length_to_length_ratio=0.13)
        aa, ab, ac = arrow_to(A, BLUE), arrow_to(B, GREEN), arrow_to(C, RED)
        la = txt("a = (3, 1)", size=24, color=BLUE, weight=BOLD, font=MONO)
        la.move_to([origin[0] + sc * 3 + 0.15, origin[1] + sc * 1 - 0.32, 0])
        lb = txt("b = (2, 2)", size=24, color=GREEN, weight=BOLD, font=MONO)
        lb.move_to([origin[0] + sc * 2 + 0.72, origin[1] + sc * 2 + 0.18, 0])
        lc = txt("c = (−1, 2)", size=24, color=RED, weight=BOLD, font=MONO)
        lc.move_to([origin[0] - sc + 0.05, origin[1] + sc * 2 + 0.32, 0])
        self.play(FadeIn(lpan), Create(aa), Create(ab), FadeIn(la), FadeIn(lb),
                  run_time=1.0)
        self.say("a and b point the same way: similarity near one.")
        chip1 = chip(f"cos(a, b) = {COS_AB:.2f}", GREEN, w=4.1, h=0.72, size=28)
        chip1.move_to([3.55, 0.75, 0])
        self.play(FadeIn(chip1), run_time=0.6)
        self.play(Create(ac), FadeIn(lc), run_time=0.8)
        chip2 = chip(f"cos(a, c) = {COS_AC:.2f}", RED, w=4.1, h=0.72, size=28)
        chip2.move_to([3.55, -0.2, 0])
        self.play(FadeIn(chip2), run_time=0.6)
        self.say("c points elsewhere: similarity near zero, or negative.")
        norm = VGroup(
            txt("normalize first:  â = a / |a|", size=26, color=YELLOW,
                weight=BOLD, font=MONO),
            txt(f"â = ({A_HAT[0]:.2f}, {A_HAT[1]:.2f})   "
                f"b̂ = ({B_HAT[0]:.2f}, {B_HAT[1]:.2f})",
                size=23, color=MUTED, font=MONO),
            txt(f"then cos = â · b̂ = {float(A_HAT @ B_HAT):.2f}  (plain dot product)",
                size=23, color=GREEN, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.24, aligned_edge=LEFT).move_to([3.55, -1.55, 0])
        if norm.width > 5.6:
            norm.scale_to_fit_width(5.6)
        self.play(FadeIn(norm, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(3)
        self.clear(head, formula, lpan, aa, ab, ac, la, lb, lc, chip1, chip2, norm)

    # -- 04 query top-k -----------------------------------------------------------
    def query_scene(self):
        self.mark("04")
        head = header("RETRIEVAL", "Embed the query, return the top-k")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        mp = mapper(-3.3, -0.15, 0.72)
        origin = mp([0, 0])
        qarrow = Arrow(origin, mp(QUERY), color=YELLOW, stroke_width=6, buff=0,
                       max_tip_length_to_length_ratio=0.14)
        qlab = txt("query", size=24, color=YELLOW, weight=BOLD, font=MONO)
        qlab.move_to([mp(QUERY)[0] + 0.62, mp(QUERY)[1] + 0.42, 0])
        top3 = {name for name, _, _ in ITEM_SCORES[:3]}
        item_dots, item_labs, links = VGroup(), VGroup(), VGroup()
        for name, score, v in ITEM_SCORES:
            col = GREEN if name in top3 else GREY
            item_dots.add(Dot(mp(v), radius=0.1, color=col))
            t = txt(name, size=20, color=col, font=MONO)
            off = {"vet visits": (-0.55, 0.34), "dog training": (0.72, -0.05),
                   "puppy care": (0.35, -0.38)}.get(name, (0, -0.34))
            t.move_to([mp(v)[0] + off[0], mp(v)[1] + off[1], 0])
            item_labs.add(t)
            if name in top3:
                links.add(DashedLine(mp(QUERY), mp(v), color=GREEN,
                                     stroke_width=2.5, dash_length=0.09))
        self.play(FadeIn(lpan), FadeIn(item_dots), FadeIn(item_labs), run_time=0.8)
        self.say("Same model embeds the question and the items.")
        self.play(Create(qarrow), FadeIn(qlab), run_time=0.8)
        self.play(LaggedStart(*[Create(l) for l in links], lag_ratio=0.25,
                              run_time=1.0))
        self.say("Rank by cosine similarity; keep the top-k neighbors.")
        rows = VGroup(txt("top-3 retrieved (cosine)", size=24, color=YELLOW,
                          weight=BOLD, font=MONO))
        for i, (name, score, _) in enumerate(ITEM_SCORES[:3], 1):
            rows.add(txt(f"{i}. {name:<14} {score:.2f}", size=26, color=GREEN,
                         weight=BOLD, font=MONO))
        rows.add(txt("…then rerank / generate", size=23, color=MUTED))
        rows.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([3.55, -0.1, 0])
        self.play(FadeIn(rows, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(4)
        self.clear(head, lpan, item_dots, item_labs, links, qarrow, qlab, rows)

    # -- 05 exact search cost -------------------------------------------------------
    def exact_scene(self):
        self.mark("05")
        head = header("THE PROBLEM", "Exact search checks every vector")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("cost per query  =  O(N · d)", size=38, color=YELLOW,
                      weight=BOLD, font=MONO).move_to([0, 1.62, 0])
        self.play(Write(formula), run_time=1.0)
        self.say("Exact search compares the query against all N items.")
        # grid of vectors being scanned (schematic)
        grid = VGroup()
        for r in range(5):
            for cidx in range(9):
                grid.add(Dot([-5.6 + cidx * 0.55, 0.55 - r * 0.55, 0],
                             radius=0.09, color=GREY))
        scan = Rectangle(width=0.5, height=2.9, stroke_color=YELLOW,
                         stroke_width=3, fill_color=YELLOW, fill_opacity=0.12)
        scan.move_to([-5.6, -0.55, 0])
        glab = txt("scan all N …", size=23, color=MUTED, font=MONO)
        glab.move_to([-3.4, -2.35, 0])
        self.play(FadeIn(grid), FadeIn(scan), FadeIn(glab), run_time=0.8)
        self.play(scan.animate.move_to([-1.2, -0.55, 0]), run_time=1.6)
        calc = VGroup(
            txt("N = 10,000,000 items", size=27, color=BLUE, weight=BOLD, font=MONO),
            txt("d = 768 dimensions", size=27, color=BLUE, weight=BOLD, font=MONO),
            txt(f"N·d = {EXACT_OPS/1e9:.2f} billion multiply-adds / query",
                size=27, color=RED, weight=BOLD, font=MONO),
            txt(f"storage ≈ {EXACT_GB:.1f} GB in float32, before any index",
                size=24, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.35, 0.15, 0])
        if calc.width > 6.1:
            calc.scale_to_fit_width(6.1)
        self.play(FadeIn(calc, shift=UP * 0.12), run_time=0.9)
        self.say("Ten million by seven sixty-eight: billions of operations, per query.")
        verdict = chip("exact = accurate, but too slow at scale", ORANGE,
                       w=7.6, h=0.72, size=27).move_to([0, -2.35, 0])
        self.play(FadeIn(verdict), FadeOut(glab), run_time=0.6)
        self.wait(1.6)
        self.finish(5)
        self.clear(head, formula, grid, scan, calc, verdict)

    # -- 06 ANN: IVF + HNSW ------------------------------------------------------------
    def ann_scene(self):
        self.mark("06")
        head = header("THE FIX · ANN", "Approximate search: IVF clusters, HNSW hops")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # left: IVF
        lpan = panel(6.0, 4.3).move_to([-3.35, -0.35, 0])
        ltitle = txt("IVF: probe nearby clusters", size=24, color=BLUE,
                     weight=BOLD, font=MONO).move_to([-3.35, 1.42, 0])
        mp = mapper(-3.35, -0.55, 0.95)
        cmap, _ = self.cluster_map(-3.35, -0.55, 0.95, labels=False, radius=0.06)
        cents = VGroup(*[Dot(mp(c), radius=0.11, color=YELLOW)
                         for c in CLUSTER_CENTERS])
        ring = Circle(radius=0.85, color=YELLOW, stroke_width=3)
        ring.move_to(mp(CLUSTER_CENTERS[0]))
        dim1 = txt("other clusters:\nskipped", size=22, color=MUTED, font=MONO)
        dim1.move_to([-1.25, -1.9, 0])
        self.play(FadeIn(lpan), FadeIn(ltitle), FadeIn(cmap), FadeIn(cents),
                  run_time=0.9)
        self.say("I V F: cluster the index, probe only the nearest clusters.")
        self.play(Create(ring), FadeIn(dim1), run_time=0.8)
        # right: HNSW graph (schematic layout)
        rpan = panel(6.0, 4.3).move_to([3.35, -0.35, 0])
        rtitle = txt("HNSW: hop the neighbor graph", size=24, color=ORANGE,
                     weight=BOLD, font=MONO).move_to([3.35, 1.42, 0])
        nodes = [(1.3, 0.6), (2.4, 1.0), (3.5, 0.7), (4.6, 1.0), (5.5, 0.55),
                 (1.8, -0.55), (3.0, -0.35), (4.2, -0.6), (5.3, -0.5),
                 (2.5, -1.6), (3.9, -1.55), (5.1, -1.65)]
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (1, 6), (2, 6),
                 (3, 7), (4, 8), (5, 6), (6, 7), (7, 8), (5, 9), (6, 9),
                 (6, 10), (7, 10), (8, 11), (9, 10), (10, 11)]
        eg = VGroup(*[Line([nodes[i][0], nodes[i][1], 0],
                           [nodes[j][0], nodes[j][1], 0],
                           color=PANEL_EDGE, stroke_width=2.5)
                      for i, j in edges])
        ng = VGroup(*[Dot([x, y, 0], radius=0.09, color=GREY) for x, y in nodes])
        target = Dot([5.1, -1.65, 0], radius=0.13, color=GREEN)
        tlab = txt("nearest", size=22, color=GREEN, weight=BOLD, font=MONO)
        tlab.move_to([5.1, -2.08, 0])
        self.play(FadeIn(rpan), FadeIn(rtitle), FadeIn(eg), FadeIn(ng),
                  FadeIn(target), FadeIn(tlab), run_time=0.9)
        self.say("H N S W: greedy hops through a layered neighbor graph.")
        path_idx = [0, 1, 2, 6, 10, 11]
        walker = Dot([nodes[0][0], nodes[0][1], 0], radius=0.14, color=YELLOW)
        self.play(FadeIn(walker, scale=0.5), run_time=0.4)
        for idx in path_idx[1:]:
            self.play(walker.animate.move_to([nodes[idx][0], nodes[idx][1], 0]),
                      run_time=0.42)
        note = txt("schematic graph · both trade a little accuracy for speed",
                   size=21, color=MUTED, font=MONO).move_to([0, -2.72, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.wait(1.4)
        self.finish(6)
        self.clear(head, lpan, ltitle, cmap, cents, ring, dim1, rpan, rtitle,
                   eg, ng, target, tlab, walker, note)

    # -- 07 recall vs latency -------------------------------------------------------------
    def recall_scene(self):
        self.mark("07")
        head = header("THE TRADEOFF TRAP", "Recall vs latency: never tune speed alone")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        sub = txt("toy IVF (320 pts, 8 clusters): recall@10 vs scanned (computed)", size=23, color=MUTED, font=MONO)
        if sub.width > 12.2:
            sub.scale_to_fit_width(12.2)
        sub.move_to([0, 1.66, 0])
        self.play(FadeIn(sub), run_time=0.6)
        labels = ["probe 1", "probe 2", "probe 3", "probe all 8"]
        colors = [RED, ORANGE, BLUE, GREEN]
        ox, oy, bw, gap, maxh = -5.9, -2.0, 1.05, 0.85, 2.7
        axis = Line([ox - 0.4, oy, 0], [ox + 4 * (bw + gap) - 0.2, oy, 0],
                    color=PANEL_EDGE, stroke_width=3)
        self.play(FadeIn(axis), run_time=0.4)
        bars, blabs = [], VGroup()
        for i, ((p, scanned, recall), lab, col) in enumerate(
                zip(IVF_ROWS, labels, colors)):
            h = max(recall * maxh, 0.08)
            bar = Rectangle(width=bw, height=h, stroke_color=col, stroke_width=2,
                            fill_color=col, fill_opacity=0.75)
            bar.move_to([ox + i * (bw + gap) + bw / 2, oy + h / 2, 0])
            bars.append(bar)
            blabs.add(txt(lab, size=22, color=MUTED, font=MONO)
                      .move_to([ox + i * (bw + gap) + bw / 2, oy - 0.32, 0]))
            blabs.add(txt(f"{recall:.0%}", size=25, color=col, weight=BOLD,
                          font=MONO)
                      .move_to([ox + i * (bw + gap) + bw / 2, oy + h + 0.3, 0]))
            blabs.add(txt(f"scan {scanned/320:.0%}", size=20, color=MUTED,
                          font=MONO)
                      .move_to([ox + i * (bw + gap) + bw / 2, oy - 0.68, 0]))
        self.play(FadeIn(blabs), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.25) for b in bars],
                              lag_ratio=0.2, run_time=1.4))
        self.say("Probe more: recall rises, but you scan — and wait — more.")
        notes = VGroup(
            txt("recall@k", size=28, color=GREEN, weight=BOLD, font=MONO),
            txt("fraction of true\ntop-k you actually find", size=23, color=MUTED),
            txt("report it WITH latency\n+ memory, never alone", size=24,
                color=RED, weight=BOLD),
            txt("knobs: nprobe (IVF),\nefSearch (HNSW)", size=23, color=MUTED,
                font=MONO),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([4.15, -0.65, 0])
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(7)
        self.clear(head, sub, axis, blabs, notes, *bars)

    # -- 08 hybrid ---------------------------------------------------------------------------
    def hybrid_scene(self):
        self.mark("08")
        head = header("HYBRID SEARCH", "Keywords for exact, vectors for meaning")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        def list_card(x, title, items, col):
            card = panel(3.7, 3.6).move_to([x, -0.15, 0])
            rows = VGroup(txt(title, size=25, color=col, weight=BOLD, font=MONO))
            for i, name in enumerate(items, 1):
                rows.add(txt(f"{i}. {name}", size=23, font=MONO))
            rows.arrange(DOWN, buff=0.3, aligned_edge=LEFT)
            if rows.width > 3.35:
                rows.scale_to_fit_width(3.35)
            rows.move_to(card.get_center())
            return VGroup(card, rows)
        kw = list_card(-4.35, "KEYWORD (BM25)", KW_LIST, ORANGE)
        vec = list_card(0.0, "VECTOR", VEC_LIST, BLUE)
        self.play(FadeIn(kw, shift=UP * 0.15), run_time=0.7)
        self.say("Keywords nail exact names, codes, and rare terms.")
        self.play(FadeIn(vec, shift=UP * 0.15), run_time=0.7)
        self.say("Vectors catch paraphrases: 'returns' finds 'refund'.")
        fused_card = panel(3.7, 3.6).move_to([4.35, -0.15, 0])
        rows = VGroup(txt("FUSED (RRF)", size=25, color=GREEN, weight=BOLD,
                          font=MONO))
        for i, name in enumerate(FUSED[:4], 1):
            rows.add(txt(f"{i}. {name}", size=23, color=GREEN, font=MONO))
        rows.arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        if rows.width > 3.35:
            rows.scale_to_fit_width(3.35)
        rows.move_to(fused_card.get_center())
        fused = VGroup(fused_card, rows)
        a1 = Arrow([-2.4, -0.15, 0], [-1.95, -0.15, 0], color=YELLOW,
                   stroke_width=5, buff=0, max_tip_length_to_length_ratio=0.3)
        a2 = Arrow([1.95, -0.15, 0], [2.4, -0.15, 0], color=YELLOW,
                   stroke_width=5, buff=0, max_tip_length_to_length_ratio=0.3)
        self.play(Create(a1), Create(a2), FadeIn(fused, shift=UP * 0.15),
                  run_time=0.9)
        self.say("Fuse both ranked lists, then rerank the strongest candidates.")
        note = txt(f"RRF score = Σ 1/(60 + rank) · top: {FUSED[0]} "
                   f"({_rrf(FUSED[0]):.4f}) — in both lists",
                   size=23, color=MUTED, font=MONO).move_to([0, -2.5, 0])
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.6)
        self.finish(8)
        self.clear(head, kw, vec, fused, a1, a2, note)

    # -- 09 version mismatch ---------------------------------------------------------------------
    def version_scene(self):
        self.mark("09")
        head = header("THE SILENT TRAP", "Different model versions don't mix")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        def version_card(x, title, vec_text, col):
            card = panel(5.2, 2.9).move_to([x, 0.35, 0])
            rows = VGroup(
                txt(title, size=27, color=col, weight=BOLD, font=MONO),
                txt(vec_text, size=24, font=MONO),
                txt("768 dims", size=23, color=MUTED, font=MONO))
            rows.arrange(DOWN, buff=0.32).move_to(card.get_center())
            return VGroup(card, rows)
        v1 = version_card(-3.35, "INDEX · model v1", "[0.21, −0.84, 0.37, …]", BLUE)
        v2 = version_card(3.35, "QUERY · model v2", "[−0.55, 0.12, 0.91, …]", ORANGE)
        self.play(FadeIn(v1, shift=UP * 0.15), run_time=0.7)
        self.say("Your index was embedded with model version one.")
        self.play(FadeIn(v2, shift=UP * 0.15), run_time=0.7)
        self.say("Serving quietly upgraded to version two. Same size — wrong space.")
        cross = VGroup(
            Line([-0.45, 0.8, 0], [0.45, -0.1, 0], color=RED, stroke_width=8),
            Line([-0.45, -0.1, 0], [0.45, 0.8, 0], color=RED, stroke_width=8))
        neq = txt("≠ comparable", size=25, color=RED, weight=BOLD, font=MONO)
        neq.move_to([0, -0.55, 0])
        self.play(Create(cross), FadeIn(neq), run_time=0.7)
        fixes = VGroup(
            chip("re-embed the whole corpus", GREEN, w=4.6, h=0.68, size=25),
            chip("version every index", GREEN, w=4.6, h=0.68, size=25),
            chip("train / serve in sync", GREEN, w=4.6, h=0.68, size=25),
        ).arrange(RIGHT, buff=0.35).move_to([0, -1.95, 0])
        if fixes.width > 12.4:
            fixes.scale_to_fit_width(12.4)
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.12) for f in fixes],
                              lag_ratio=0.25, run_time=1.0))
        self.say("Fix: re-embed everything, version the index, keep models in sync.")
        self.wait(1.6)
        self.finish(9)
        self.clear(head, v1, v2, cross, neq, fixes)

    # -- 10 chunking + RAG teaser ------------------------------------------------------------------
    def chunk_scene(self):
        self.mark("10")
        head = header("NEXT · RAG", "Chunk first, then embed")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # document bar split into overlapping chunks (schematic)
        doc = panel(11.6, 1.15).move_to([0, 1.25, 0])
        doc_t = txt("one long document …", size=25, color=MUTED, font=MONO)
        doc_t.move_to(doc.get_center())
        self.play(FadeIn(doc), FadeIn(doc_t), run_time=0.7)
        self.say("For RAG, documents are chunked before they are embedded.")
        chunks = VGroup()
        cols = [BLUE, ORANGE, GREEN, PURPLE]
        for i in range(4):
            box = RoundedRectangle(corner_radius=0.12, width=3.1, height=0.85,
                                   stroke_color=cols[i], stroke_width=3,
                                   fill_color=cols[i], fill_opacity=0.18)
            box.move_to([-4.35 + i * 2.9, 0.05, 0])
            lab = txt(f"chunk {i+1}", size=24, color=cols[i], weight=BOLD,
                      font=MONO).move_to(box.get_center())
            chunks.add(VGroup(box, lab))
        overlap = txt("small overlap keeps context at the seams", size=23,
                      color=MUTED, font=MONO).move_to([0, -0.72, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in chunks],
                              lag_ratio=0.2, run_time=1.1))
        self.play(FadeIn(overlap), run_time=0.5)
        self.say("Too large dilutes meaning; too small loses context.")
        pipe = VGroup()
        steps = ["chunk", "embed", "index", "retrieve", "generate"]
        for i, s in enumerate(steps):
            pipe.add(chip(s, GREEN if i == 4 else BLUE, w=2.15, h=0.66, size=25))
            if i < 4:
                pipe.add(txt("→", size=28, color=YELLOW, weight=BOLD))
        pipe.arrange(RIGHT, buff=0.18).move_to([0, -1.55, 0])
        if pipe.width > 12.4:
            pipe.scale_to_fit_width(12.4)
        self.play(FadeIn(pipe, shift=UP * 0.12), run_time=0.8)
        q = txt("Follow-up: how do you choose chunk size and overlap?",
                size=28, weight=BOLD).move_to([0, -2.45, 0])
        if q.width > 12.2:
            q.scale_to_fit_width(12.2)
        self.play(FadeIn(q, shift=UP * 0.12), run_time=0.6)
        self.say("Next: the full RAG pipeline. How would you pick chunk size?")
        end = txt("Embeddings & Vector Search — 45 / 50", size=23, color=MUTED,
                  font=MONO).move_to([0, -3.0, 0])
        # keep end line above caption bar
        end.move_to([0, -2.98, 0])
        self.finish(10)
        self.clear(head, doc, doc_t, chunks, overlap, pipe, q, run_time=0.6)
        self.wait(0.2)
