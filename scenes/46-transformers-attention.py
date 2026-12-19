"""
ML Interview 50, #46: Transformers & Attention (Interview Version).

Draft:  manim -ql ml46_transformers.py TransformersVideo
Final:  manim -qh --frame_rate 30 ml46_transformers.py TransformersVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: attention numbers are computed in this file with numpy from
original, hand-set toy Q/K/V vectors (labelled illustrative on screen):
Q_it=(2,1,0,1), d_k=4, keys/values below; scaled scores, softmax weights
(animal 46.6%) and the weighted value sum are all computed, not typed in.
Multi-head (512/8=64), score-matrix sizes (n^2) and the KV-cache memory
example (2 x 32 layers x 4096 tokens x 4096 dims x 2 bytes) are computed
in code from the stated assumptions. Head roles, mask grid and positional
rows are schematic.
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, CurvedArrow, DashedLine,
    Dot, FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Rectangle,
    RoundedRectangle, Scene, Text, VGroup,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments. (filled after synthesis)
SEG = [11.77, 11.85, 11.34, 10.98, 10.94, 12.05, 13.26, 13.77, 13.28, 13.94]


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


# ---- toy attention data (numpy, hand-set illustrative vectors) -------------
TOKENS = ["the", "animal", "didn't", "cross", "because", "it", "was", "tired"]
D_K = 4
Q_IT = np.array([2.0, 1.0, 0.0, 1.0])
KEYS = np.array([[0, 0, 1, 0], [2, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 1],
                 [0, 0, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 1, 0],
                 [1, 0, 1, 0]], dtype=float)
VALUES = np.array([[0, 1], [2, 0], [0, -1], [0, 2],
                   [1, 1], [1, 0], [0, 0], [-1, 1]], dtype=float)
RAW = KEYS @ Q_IT
SCALED = RAW / math.sqrt(D_K)
_w = np.exp(SCALED - SCALED.max())
WEIGHTS = _w / _w.sum()
OUT_VEC = WEIGHTS @ VALUES
ORDER = np.argsort(-WEIGHTS)

D_MODEL, HEADS = 512, 8
HEAD_DIM = D_MODEL // HEADS
CTX = [1024, 2048, 4096]
SCORE_COUNTS = [n * n for n in CTX]
KV_GB = 2 * 32 * 4096 * 4096 * 2 / 1e9   # K and V, 32 layers, fp16


def token_row(y, highlight=None, order=None, w=1.42, size=23):
    toks = [TOKENS[i] for i in order] if order else TOKENS
    row = VGroup()
    x0 = -w * (len(toks) - 1) / 2 - 0.09 * (len(toks) - 1) / 2
    for i, t in enumerate(toks):
        col = GREY
        if highlight and t in highlight:
            col = highlight[t]
        c = chip(t, col, w=w, h=0.62, size=size)
        c.move_to([x0 + i * (w + 0.09), y, 0])
        row.add(c)
    return row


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


class TransformersVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01 hook: what does "it" refer to?
        self.intuition_scene()   # 02 every token gathers context
        self.qkv_scene()         # 03 Q / K / V projections
        self.scores_scene()      # 04 scaled scores + softmax (computed)
        self.formula_scene()     # 05 weighted values + formula card
        self.heads_scene()       # 06 multi-head attention
        self.position_scene()    # 07 positional encoding / permutation trap
        self.mask_scene()        # 08 causal mask
        self.cost_scene()        # 09 O(n^2 d) + KV cache
        self.recap_scene()       # 10 recap + sqrt(d_k) follow-up

    # -- 01 title / hook -----------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50  •  #46", size=23, color=YELLOW,
                    weight=BOLD).move_to([0, 3.05, 0])
        title = txt("Transformers & Attention", size=50, weight=BOLD)
        title.move_to([0, 2.38, 0])
        hook = txt("How does the model know what “it” refers to?",
                   size=30, color=MUTED).move_to([0, 1.82, 0])
        row = token_row(0.35, highlight={"animal": GREEN, "it": YELLOW})
        # arc from "it" (index 5) back to "animal" (index 1)
        p_it = row[5].get_top() + UP * 0.08
        p_an = row[1].get_top() + UP * 0.08
        arc = CurvedArrow(p_it, p_an, angle=0.55, color=GREEN,
                          stroke_width=5, tip_length=0.22)
        arc_lab = txt("it → animal ?", size=26, color=GREEN, weight=BOLD,
                      font=MONO).move_to([0.4, -0.7, 0])
        notes = VGroup(
            chip("no recurrence", BLUE, w=3.4, h=0.66, size=25),
            chip("no convolution", ORANGE, w=3.6, h=0.66, size=25),
            chip("every token ↔ every token", GREEN, w=4.6, h=0.66, size=25),
        ).arrange(RIGHT, buff=0.3).move_to([0, -1.65, 0])
        if notes.width > 12.4:
            notes.scale_to_fit_width(12.4)
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(FadeIn(title, shift=UP * 0.15), run_time=0.9)
        self.play(FadeIn(hook), run_time=0.6)
        self.say("“The animal didn't cross because it was tired.”")
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in row],
                              lag_ratio=0.08, run_time=1.1))
        self.play(Create(arc), FadeIn(arc_lab), run_time=0.9)
        self.say("What does “it” refer to — and how would a model know?")
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.wait(1.4)
        self.finish(1)
        self.clear(badge, title, hook, row, arc, arc_lab, notes)

    # -- 02 intuition ----------------------------------------------------------
    def intuition_scene(self):
        self.mark("02")
        head = header("THE IDEA", "Self-attention: gather context in parallel")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        row = token_row(1.45, highlight={"animal": GREEN, "it": YELLOW})
        self.play(FadeIn(row), run_time=0.8)
        self.say("Each token starts as an embedding vector.")
        center = chip("new “it”  =  context mix", YELLOW, w=4.9, h=0.8, size=27)
        center.move_to([0, -1.15, 0])
        lines = VGroup()
        for i, c in enumerate(row):
            col = GREEN if TOKENS[i] == "animal" else PANEL_EDGE
            wid = 5 if TOKENS[i] == "animal" else 2.5
            lines.add(Line(c.get_bottom(), center.get_top() + LEFT * 1.6
                           + RIGHT * (i * 0.46), color=col, stroke_width=wid))
        self.play(LaggedStart(*[Create(l) for l in lines], lag_ratio=0.08,
                              run_time=1.3))
        self.play(FadeIn(center, scale=0.9), run_time=0.7)
        self.say("“It” pulls in context from the whole sequence at once.")
        notes = VGroup(
            txt("all positions computed in parallel", size=25, color=BLUE,
                weight=BOLD, font=MONO),
            txt("relevance is learned, not hand-coded", size=25, color=MUTED),
        ).arrange(DOWN, buff=0.3).move_to([0, -2.35, 0])
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.wait(1.4)
        self.finish(2)
        self.clear(head, row, lines, center, notes)

    # -- 03 Q/K/V ---------------------------------------------------------------
    def qkv_scene(self):
        self.mark("03")
        head = header("THE MECHANISM", "One token, three projections: Q, K, V")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        x = chip("x_it  (embedding)", YELLOW, w=3.5, h=0.85, size=27)
        x.move_to([-4.35, -0.1, 0])
        self.play(FadeIn(x, shift=RIGHT * 0.15), run_time=0.7)
        self.say("Start with one token's embedding, x.")
        rows = [
            ("× W_Q", "Q  query", "“what am I looking for?”", BLUE, 1.25),
            ("× W_K", "K  key", "“what do I contain?”", ORANGE, -0.1),
            ("× W_V", "V  value", "“content I pass along”", GREEN, -1.45),
        ]
        groups = []
        for mat, name, role, col, y in rows:
            a = Arrow([-2.55, -0.1, 0], [-1.25, y, 0], color=col,
                      stroke_width=5, buff=0.05,
                      max_tip_length_to_length_ratio=0.18)
            m = txt(mat, size=24, color=col, weight=BOLD, font=MONO)
            m.move_to([-1.9, (y - 0.1) / 2 + 0.38, 0])
            card = chip(name, col, w=2.7, h=0.78, size=28)
            card.move_to([0.55, y, 0])
            r = txt(role, size=26, color=MUTED)
            r.move_to([4.15, y, 0])
            groups.append(VGroup(a, m, card, r))
        for g, cap in zip(groups, [
                "Query: what this token is looking for.",
                "Key: what each token advertises about itself.",
                "Value: the content actually passed along."]):
            self.play(FadeIn(g, shift=RIGHT * 0.12), run_time=0.8)
            self.say(cap)
        note = txt("W_Q, W_K, W_V are learned matrices — same for every position",
                   size=23, color=MUTED, font=MONO).move_to([0, -2.5, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.2)
        self.finish(3)
        self.clear(head, x, note, *groups)

    # -- 04 scores + softmax ------------------------------------------------------
    def scores_scene(self):
        self.mark("04")
        head = header("SCORES", "Match Q against every K, then softmax")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt(f"score = (Q_it · K) / √d_k      d_k = {D_K},  √d_k = 2",
                      size=30, color=YELLOW, weight=BOLD, font=MONO)
        formula.move_to([0, 1.78, 0])
        self.play(FadeIn(formula), run_time=0.7)
        self.say("Dot the query of “it” with every token's key.")
        rows = VGroup()
        for i, tok in enumerate(TOKENS):
            y = 0.95 - i * 0.47
            col = GREEN if tok == "animal" else (YELLOW if tok == "it" else MUTED)
            lab = txt(tok, size=24, color=col, weight=BOLD, font=MONO)
            lab.move_to([-4.9, y, 0], aligned_edge=LEFT)
            sc = txt(f"{SCALED[i]:.2f}", size=23, color=MUTED, font=MONO)
            sc.move_to([-2.75, y, 0])
            bw = max(WEIGHTS[i] * 6.4, 0.06)
            bar = Rectangle(width=bw, height=0.3, stroke_color=col,
                            stroke_width=2, fill_color=col,
                            fill_opacity=0.8 if tok == "animal" else 0.45)
            bar.move_to([-1.85 + bw / 2, y, 0])
            pct = txt(f"{WEIGHTS[i]:.0%}", size=24, color=col, weight=BOLD,
                      font=MONO)
            pct.move_to([-1.55 + bw, y, 0], aligned_edge=LEFT)
            rows.add(VGroup(lab, sc, bar, pct))
        hdr = txt("token        scaled score      softmax weight", size=21,
                  color=MUTED, font=MONO).move_to([-1.2, 1.28, 0])
        self.play(FadeIn(hdr), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in rows],
                              lag_ratio=0.1, run_time=1.8))
        self.say(f"Softmax: “animal” wins — {WEIGHTS[1]:.0%} of the attention.")
        note = txt("toy Q/K vectors (illustrative) · scores & weights computed in-scene",
                   size=21, color=MUTED, font=MONO).move_to([0, -2.72, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.wait(1.6)
        self.finish(4)
        self.clear(head, formula, hdr, rows, note)

    # -- 05 weighted values + formula card -----------------------------------------
    def formula_scene(self):
        self.mark("05")
        head = header("THE OUTPUT", "Mix the values by those weights")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        top = [int(i) for i in ORDER[:3]]
        terms = "  +  ".join(f"{WEIGHTS[i]:.2f}·V_{TOKENS[i]}" for i in top)
        mix = txt(f"out_it  ≈  {terms}  +  …", size=30, color=GREEN,
                  weight=BOLD, font=MONO)
        if mix.width > 12.2:
            mix.scale_to_fit_width(12.2)
        mix.move_to([0, 1.35, 0])
        self.play(FadeIn(mix, shift=UP * 0.12), run_time=0.8)
        self.say("Output: a weighted sum of value vectors.")
        out = chip(f"out_it = ({OUT_VEC[0]:.2f}, {OUT_VEC[1]:.2f})  — mostly “animal”",
                   GREEN, w=7.4, h=0.78, size=27)
        out.move_to([0, 0.45, 0])
        self.play(FadeIn(out), run_time=0.7)
        self.say("So the new “it” representation carries animal's content.")
        card = panel(11.8, 1.9).move_to([0, -1.35, 0])
        f = txt("Attention(Q, K, V)  =  softmax( Q Kᵀ / √d_k ) V",
                size=38, color=YELLOW, weight=BOLD, font=MONO)
        if f.width > 11.2:
            f.scale_to_fit_width(11.2)
        f.move_to([0, -1.05, 0])
        shapes = txt("Q, K: n × d_k      V: n × d_v      weights: n × n",
                     size=23, color=MUTED, font=MONO).move_to([0, -1.78, 0])
        self.play(FadeIn(card), FadeIn(f), FadeIn(shapes), run_time=0.9)
        self.say("That one line is scaled dot-product attention.")
        self.wait(1.6)
        self.finish(5)
        self.clear(head, mix, out, card, f, shapes)

    # -- 06 multi-head ---------------------------------------------------------------
    def heads_scene(self):
        self.mark("06")
        head = header("MULTI-HEAD", "Many attentions in parallel, different jobs")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        x = chip("x  (all tokens)", YELLOW, w=3.2, h=0.8, size=26)
        x.move_to([-4.7, -0.1, 0])
        self.play(FadeIn(x), run_time=0.6)
        self.say("Run several attention heads side by side.")
        head_defs = [("head 1 · coreference", GREEN, 1.35),
                     ("head 2 · syntax", BLUE, 0.45),
                     ("head 3 · nearby words", ORANGE, -0.45),
                     ("head 4 · position", PURPLE, -1.35)]
        groups = []
        for name, col, y in head_defs:
            a = Arrow([-3.0, -0.1, 0], [-1.7, y, 0], color=col,
                      stroke_width=4, buff=0.05,
                      max_tip_length_to_length_ratio=0.2)
            card = chip(name, col, w=4.3, h=0.68, size=25)
            card.move_to([0.55, y, 0])
            a2 = Arrow([2.8, y, 0], [3.9, -0.1, 0], color=col,
                       stroke_width=4, buff=0.05,
                       max_tip_length_to_length_ratio=0.2)
            groups.append(VGroup(a, card, a2))
        self.play(LaggedStart(*[FadeIn(g) for g in groups], lag_ratio=0.18,
                              run_time=1.6))
        self.say("Heads can specialize: coreference, syntax, locality…")
        out = VGroup(chip("concat", BLUE, w=2.2, h=0.68, size=25),
                     txt("→  × W_O  →", size=24, color=YELLOW, weight=BOLD,
                         font=MONO),
                     chip("output", GREEN, w=2.0, h=0.68, size=25))
        out.arrange(DOWN, buff=0.22).move_to([5.15, -0.1, 0])
        self.play(FadeIn(out), run_time=0.8)
        note = txt(f"e.g. d_model = {D_MODEL}, {HEADS} heads → d_k = {HEAD_DIM} each "
                   f"(4 shown, roles illustrative)",
                   size=23, color=MUTED, font=MONO)
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        note.move_to([0, -2.45, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.say("Concatenate the heads, mix with one learned projection.")
        self.wait(1.4)
        self.finish(6)
        self.clear(head, x, note, out, *groups)

    # -- 07 positional -----------------------------------------------------------------
    def position_scene(self):
        self.mark("07")
        head = header("THE ORDER TRAP", "Attention alone can't see word order")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        row1 = token_row(1.35, highlight={"animal": GREEN, "it": YELLOW})
        shuffled = [5, 3, 0, 7, 1, 4, 6, 2]
        row2 = token_row(0.35, highlight={"animal": GREEN, "it": YELLOW},
                         order=shuffled)
        self.play(FadeIn(row1), run_time=0.7)
        self.say("Shuffle the tokens…")
        self.play(FadeIn(row2, shift=DOWN * 0.15), run_time=0.8)
        eq = txt("same set → same attention (permutation invariant!)",
                 size=27, color=RED, weight=BOLD, font=MONO)
        eq.move_to([0, -0.45, 0])
        self.play(FadeIn(eq), run_time=0.7)
        self.say("Without positions, attention sees a set, not a sequence.")
        fix = VGroup(
            chip("token embedding", BLUE, w=3.8, h=0.72, size=26),
            txt("+", size=32, color=YELLOW, weight=BOLD),
            chip("positional encoding", ORANGE, w=4.3, h=0.72, size=26),
            txt("=", size=32, color=YELLOW, weight=BOLD),
            chip("input", GREEN, w=1.9, h=0.72, size=26),
        ).arrange(RIGHT, buff=0.22).move_to([0, -1.55, 0])
        if fix.width > 12.4:
            fix.scale_to_fit_width(12.4)
        self.play(FadeIn(fix, shift=UP * 0.12), run_time=0.9)
        note = txt("learned positions, or sinusoidal sin/cos of position",
                   size=23, color=MUTED, font=MONO).move_to([0, -2.4, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.say("Fix: add positional information to every embedding.")
        self.wait(1.4)
        self.finish(7)
        self.clear(head, row1, row2, eq, fix, note)

    # -- 08 causal mask ------------------------------------------------------------------
    def mask_scene(self):
        self.mark("08")
        head = header("DECODERS", "Causal mask: no peeking at the future")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        toks = TOKENS[:5]
        cell, x0, y0 = 0.78, -4.55, 1.15
        grid = VGroup()
        for r in range(5):
            lab = txt(toks[r], size=23, color=YELLOW if r == 4 else MUTED,
                      weight=BOLD, font=MONO)
            lab.move_to([x0 - 0.25, y0 - r * cell, 0], aligned_edge=RIGHT)
            grid.add(lab)
            for c in range(5):
                allowed = c <= r
                col = GREEN if allowed else RED
                sq = Rectangle(width=cell - 0.08, height=cell - 0.08,
                               stroke_color=col, stroke_width=2,
                               fill_color=col,
                               fill_opacity=0.55 if allowed else 0.14)
                sq.move_to([x0 + c * cell, y0 - r * cell, 0])
                mark = txt("✓" if allowed else "✗", size=26, color=col,
                           weight=BOLD, font=MONO).move_to(sq.get_center())
                grid.add(VGroup(sq, mark))
        for c in range(5):
            lab = txt(str(c + 1), size=22, color=MUTED, weight=BOLD, font=MONO)
            lab.move_to([x0 + c * cell, y0 + 0.62, 0])
            grid.add(lab)
        axes = txt("rows attend → columns 1–5 (same token order)", size=22, color=MUTED,
                   font=MONO).move_to([-2.95, -2.55, 0])
        self.play(FadeIn(grid), FadeIn(axes), run_time=1.0)
        self.say("Each position may attend only to itself and earlier tokens.")
        notes = VGroup(
            txt("future score → −∞", size=28, color=RED, weight=BOLD,
                font=MONO),
            txt("before softmax…", size=25, color=MUTED),
            txt("…so its weight = 0 exactly", size=27, color=GREEN,
                weight=BOLD, font=MONO),
            txt("training stays parallel;\ngeneration stays honest",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([3.6, -0.35, 0])
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.9)
        self.say("Masked scores become minus infinity; softmax gives zero.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, grid, axes, notes)

    # -- 09 cost + KV cache ----------------------------------------------------------------
    def cost_scene(self):
        self.mark("09")
        head = header("THE COST TRAP", "Scores grow as O(n² · d)")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("scores per head  =  n × n", size=30,
                      color=YELLOW, weight=BOLD, font=MONO).move_to([-3.1, 1.6, 0])
        self.play(FadeIn(formula), run_time=0.7)
        self.say("Every token scores every token: n squared scores.")
        ox, oy, bw, gap, maxh = -5.7, -2.0, 1.0, 0.95, 2.6
        axis = Line([ox - 0.4, oy, 0], [ox + 3 * (bw + gap) - 0.3, oy, 0],
                    color=PANEL_EDGE, stroke_width=3)
        self.play(FadeIn(axis), run_time=0.4)
        bars, labs = [], VGroup()
        cols = [BLUE, ORANGE, RED]
        for i, (n, cnt, col) in enumerate(zip(CTX, SCORE_COUNTS, cols)):
            h = cnt / SCORE_COUNTS[-1] * maxh
            bar = Rectangle(width=bw, height=max(h, 0.07), stroke_color=col,
                            stroke_width=2, fill_color=col, fill_opacity=0.75)
            bar.move_to([ox + i * (bw + gap) + bw / 2, oy + max(h, 0.07) / 2, 0])
            bars.append(bar)
            labs.add(txt(f"n={n:,}", size=22, color=MUTED, font=MONO)
                     .move_to([ox + i * (bw + gap) + bw / 2, oy - 0.34, 0]))
            labs.add(txt(f"{cnt/1e6:.1f}M", size=24, color=col, weight=BOLD,
                         font=MONO)
                     .move_to([ox + i * (bw + gap) + bw / 2,
                               oy + max(h, 0.07) + 0.32, 0]))
        self.play(FadeIn(labs), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bars],
                              lag_ratio=0.2, run_time=1.3))
        self.say("Double the context, quadruple the score matrix.")
        card = panel(5.6, 3.9).move_to([3.55, -0.35, 0])
        rows = VGroup(
            txt("KV CACHE (decoding)", size=26, color=GREEN, weight=BOLD,
                font=MONO),
            txt("cache past K, V per layer\n→ don't recompute them", size=24),
            txt(f"memory ≈ {KV_GB:.2f} GB", size=28, color=ORANGE,
                weight=BOLD, font=MONO),
            txt("32 layers · n=4096 · d=4096 · fp16\n(computed; grows with n)",
                size=21, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.34).move_to(card.get_center())
        if rows.width > 5.2:
            rows.scale_to_fit_width(5.2)
        self.play(FadeIn(card), FadeIn(rows), run_time=0.9)
        self.say("A K V cache saves recompute — but memory grows with context.")
        self.wait(1.4)
        self.finish(9)
        self.clear(head, formula, axis, labs, card, rows, *bars)

    # -- 10 recap + follow-up ---------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Queries match keys; values get mixed")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = VGroup(
            chip("Q · Kᵀ  match", BLUE, w=3.5, h=0.78, size=27),
            txt("→", size=30, color=YELLOW, weight=BOLD),
            chip("softmax  weights", ORANGE, w=3.9, h=0.78, size=27),
            txt("→", size=30, color=YELLOW, weight=BOLD),
            chip("Σ w·V  mix", GREEN, w=3.2, h=0.78, size=27),
        ).arrange(RIGHT, buff=0.2).move_to([0, 1.35, 0])
        if steps.width > 12.4:
            steps.scale_to_fit_width(12.4)
        self.play(FadeIn(steps, shift=UP * 0.12), run_time=0.9)
        self.say("Recap: match, normalize, mix — plus positions and masks.")
        card = panel(11.8, 2.2).move_to([0, -0.55, 0])
        q = txt("Follow-up: why divide by √d_k?", size=32, color=YELLOW,
                weight=BOLD).move_to([0, 0.08, 0])
        a = txt("Var(Q·K) ≈ d_k  →  scaling keeps variance ≈ 1,\n"
                "so softmax doesn't saturate and gradients don't vanish",
                size=26, color=INK, font=MONO)
        if a.width > 11.0:
            a.scale_to_fit_width(11.0)
        a.move_to([0, -0.95, 0])
        self.play(FadeIn(card), FadeIn(q), run_time=0.8)
        self.say("Likely follow-up: why divide by root d k?")
        self.play(FadeIn(a, shift=UP * 0.1), run_time=0.8)
        self.say("It stops softmax saturating — and gradients vanishing.")
        end = txt("Transformers & Attention — 46 / 50", size=23, color=MUTED,
                  font=MONO).move_to([0, -2.35, 0])
        self.play(FadeIn(end), run_time=0.5)
        self.finish(10)
        self.clear(head, steps, card, q, a, end, run_time=0.6)
        self.wait(0.2)
