"""
ML Interview 50, #19: Decision Trees — Splits & Impurity (Gini/Entropy).

Draft:  manim -ql ml19_decision_trees.py DecisionTreesVideo
Final:  manim -qh --frame_rate 30 ml19_decision_trees.py DecisionTreesVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: the 24 points are an original toy dataset (11 blue / 13 orange).
Every impurity number on screen is computed in this file from those points:
best_split() searches every midpoint threshold of both features (min leaf 2)
and picks the largest Gini decrease; the sweep bars, node Gini values, leaf
counts, entropy values, train accuracy and the XOR example are likewise
computed from explicit counts, never typed in. The deep-tree panel is a
schematic of an extra split isolating the one noisy point.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Rectangle, RoundedRectangle,
    Scene, Text, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [11.78, 12.76, 12.14, 13.16, 12.29, 10.88, 12.18, 12.25, 13.38, 14.14]  # Kokoro durations

# ---- toy data: (x1, x2, class)  class 0 = blue, 1 = orange ----------------
PTS = [
    # top-left: mostly blue, one orange noise point
    (1.0, 8.0, 0), (2.0, 9.0, 0), (1.5, 6.5, 0), (2.5, 7.5, 0),
    (3.0, 8.5, 0), (2.0, 5.5, 0), (3.5, 6.0, 0), (4.0, 7.0, 0),
    (4.5, 8.2, 0), (3.2, 8.8, 1),
    # bottom-left: orange
    (1.5, 2.0, 1), (3.5, 1.8, 1),
    # bottom-right: blue
    (7.5, 2.0, 0), (8.8, 2.8, 0),
    # top-right: orange
    (5.8, 7.2, 1), (6.5, 6.5, 1), (7.0, 9.0, 1), (7.5, 6.0, 1),
    (8.0, 7.5, 1), (8.5, 5.5, 1), (9.0, 8.5, 1), (6.0, 8.6, 1),
    (8.8, 6.8, 1), (9.2, 5.8, 1),
]
assert len(PTS) == 24 and sum(p[2] for p in PTS) == 13


def counts(pts):
    return (sum(1 for p in pts if p[2] == 0), sum(1 for p in pts if p[2] == 1))


def gini_counts(c):
    n = sum(c)
    return 1.0 - sum((k / n) ** 2 for k in c) if n else 0.0


def entropy_counts(c):
    n = sum(c)
    return max(0.0, -sum((k / n) * math.log2(k / n) for k in c if k)) if n else 0.0


def gini(pts):
    return gini_counts(counts(pts))


def weighted_gini(left, right):
    n = len(left) + len(right)
    return (len(left) * gini(left) + len(right) * gini(right)) / n


def split_at(pts, feat, thr):
    return ([p for p in pts if p[feat] <= thr],
            [p for p in pts if p[feat] > thr])


def best_split(pts, min_leaf=2):
    """Exhaustive search: every midpoint threshold of both features."""
    base, best = gini(pts), None
    for feat in (0, 1):
        vals = sorted(set(p[feat] for p in pts))
        for a, b in zip(vals, vals[1:]):
            thr = (a + b) / 2
            left, right = split_at(pts, feat, thr)
            if min(len(left), len(right)) < min_leaf:
                continue
            dec = base - weighted_gini(left, right)
            if best is None or dec > best[0]:
                best = (dec, feat, thr, left, right)
    return best


ROOT_DEC, ROOT_FEAT, ROOT_THR, LEFT_PTS, RIGHT_PTS = best_split(PTS)
L_DEC, L_FEAT, L_THR, BL_PTS, TL_PTS = best_split(LEFT_PTS)
R_DEC, R_FEAT, R_THR, BR_PTS, TR_PTS = best_split(RIGHT_PTS)
LEAVES = [BL_PTS, TL_PTS, BR_PTS, TR_PTS]
LEAF_WGINI = sum(len(s) * gini(s) for s in LEAVES) / len(PTS)
TRAIN_ACC = sum(max(counts(s)) for s in LEAVES) / len(PTS)
SWEEP_THR = [1.75, 2.75, 3.75, ROOT_THR, 6.25, 7.25, 8.25]
assert ROOT_FEAT == 0 and L_FEAT == 1 and R_FEAT == 1

# plot geometry (data 0..10 on both axes)
PX0, PX1, PY0, PY1 = -6.05, -1.15, -2.0, 1.9


def px(x):
    return PX0 + x / 10 * (PX1 - PX0)


def py(y):
    return PY0 + y / 10 * (PY1 - PY0)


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


def chip(value, color, w=2.3, h=0.68, size=27):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.12:
        lab.scale_to_fit_width(w - 0.12)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


def points_mobj(r=0.09):
    return VGroup(*[Dot([px(x), py(y), 0], radius=r,
                        color=BLUE if c == 0 else ORANGE,
                        stroke_color=INK, stroke_width=1.2)
                    for x, y, c in PTS])


def region(xa, xb, ya, yb, color, opacity=0.15):
    r = Rectangle(width=px(xb) - px(xa), height=py(yb) - py(ya),
                  stroke_width=0, fill_color=color, fill_opacity=opacity)
    r.move_to([(px(xa) + px(xb)) / 2, (py(ya) + py(yb)) / 2, 0])
    return r


def plot_frame():
    g = VGroup(
        panel(5.9, 4.7).move_to([-3.6, 0.05, 0]),
        Line([PX0, PY0, 0], [PX1, PY0, 0], color=PANEL_EDGE, stroke_width=3),
        Line([PX0, PY0, 0], [PX0, PY1, 0], color=PANEL_EDGE, stroke_width=3),
        txt("x1 →", size=21, color=MUTED, font=MONO).move_to([-3.6, PY0 - 0.3, 0]),
        txt("x2", size=21, color=MUTED, font=MONO).move_to([PX0 - 0.32, PY1 - 0.1, 0]),
        txt("feature space", size=23, color=YELLOW, weight=BOLD).move_to([-4.85, 2.12, 0]),
    )
    return g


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

    def clear(self, *groups, run_time=0.35):
        anims = [FadeOut(g, shift=UP * 0.2) for g in groups if g is not None]
        cap = self.caption
        if cap is not None:
            anims.append(FadeOut(cap))
            self.caption = None
        if anims:
            self.play(*anims, run_time=run_time)
        # guarantee removal (some filled VGroups linger after FadeOut)
        self.remove(*[g for g in groups if g is not None])
        if cap is not None:
            self.remove(cap)


class DecisionTreesVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.axis_scene()        # 02
        self.sweep_scene()       # 03
        self.gini_scene()        # 04
        self.entropy_scene()     # 05
        self.growth_scene()      # 06
        self.trap_scene()        # 07
        self.greedy_scene()      # 08
        self.types_scene()       # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   TREE MODELS", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("19.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Decision Trees — Splits & Impurity", size=46, weight=BOLD)
        if title.width > 11.0:
            title.scale_to_fit_width(11.0)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Twenty questions for data — but which question comes first?",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        # mini feature space, bottom-left
        ox, oy, w, h = -5.9, -2.3, 4.9, 3.1

        def mx(x):
            return ox + x / 10 * w

        def my(y):
            return oy + y / 10 * h

        regs = VGroup()
        for (xa, xb, ya, yb, col) in [
                (0, ROOT_THR, L_THR, 10, BLUE), (0, ROOT_THR, 0, L_THR, ORANGE),
                (ROOT_THR, 10, 0, R_THR, BLUE), (ROOT_THR, 10, R_THR, 10, ORANGE)]:
            r = Rectangle(width=mx(xb) - mx(xa), height=my(yb) - my(ya),
                          stroke_width=0, fill_color=col, fill_opacity=0.16)
            r.move_to([(mx(xa) + mx(xb)) / 2, (my(ya) + my(yb)) / 2, 0])
            regs.add(r)
        axes = VGroup(Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
                      Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3))
        dots = VGroup(*[Dot([mx(x), my(y), 0], radius=0.075,
                            color=BLUE if c == 0 else ORANGE) for x, y, c in PTS])
        vline = Line([mx(ROOT_THR), oy, 0], [mx(ROOT_THR), oy + h, 0],
                     color=YELLOW, stroke_width=5)
        hlines = VGroup(
            Line([ox, my(L_THR), 0], [mx(ROOT_THR), my(L_THR), 0],
                 color=YELLOW, stroke_width=4),
            Line([mx(ROOT_THR), my(R_THR), 0], [ox + w, my(R_THR), 0],
                 color=YELLOW, stroke_width=4))
        c1 = chip("which split first?", YELLOW, w=3.4, h=0.78, size=29).move_to([3.3, 0.45, 0])
        c2 = chip(f"Gini {gini(PTS):.3f} → {LEAF_WGINI:.3f}", GREEN, w=3.4, h=0.78,
                  size=29).move_to([3.3, -0.6, 0])
        sub = txt("Gini · entropy · greedy search", size=26, color=MUTED)
        sub.move_to([3.3, -1.55, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(axes), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.03, run_time=0.9))
        self.play(Create(vline), run_time=0.8)
        self.play(Create(hlines), FadeIn(regs), run_time=0.9)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.7)
        self.say("Which question comes first? That choice is everything.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, axes, dots, regs, vline, hlines, c1, c2, sub)

    # -- 02 axis-aligned splits ---------------------------------------------
    def axis_scene(self):
        self.mark("02")
        head = header("THE IDEA", "One feature, one threshold, one cut")
        frame = plot_frame()
        rpan = panel(5.7, 4.7).move_to([3.55, 0.05, 0])
        dots = points_mobj()
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(frame), FadeIn(rpan), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.03, run_time=0.9))
        self.say("Two features, two classes — blue and orange.")
        # root cut
        shade = VGroup(region(0, ROOT_THR, 0, 10, BLUE, 0.10),
                       region(ROOT_THR, 10, 0, 10, ORANGE, 0.10))
        vline = Line([px(ROOT_THR), PY0, 0], [px(ROOT_THR), PY1, 0],
                     color=YELLOW, stroke_width=5)
        vlab = txt(f"x1 ≤ {ROOT_THR:g} ?", size=26, color=YELLOW, weight=BOLD,
                   font=MONO).move_to([px(ROOT_THR) + 0.55, PY1 + 0.28, 0])
        q = chip(f"x1 ≤ {ROOT_THR:g} ?", YELLOW, w=2.6, h=0.8, size=30)
        q.move_to([3.55, 1.55, 0])
        yes = chip("YES → left", BLUE, w=2.4, h=0.7, size=26).move_to([2.15, 0.35, 0])
        no = chip("NO → right", ORANGE, w=2.4, h=0.7, size=26).move_to([4.95, 0.35, 0])
        edges = VGroup(Line([3.2, 1.15, 0], [2.3, 0.72, 0], color=MUTED, stroke_width=3),
                       Line([3.9, 1.15, 0], [4.8, 0.72, 0], color=MUTED, stroke_width=3))
        note = txt("axis-aligned: the cut is\nparallel to the x2 axis",
                   size=25, color=MUTED).move_to([3.55, -0.85, 0])
        self.play(Create(vline), FadeIn(shade), run_time=1.0)
        self.play(FadeIn(q, shift=UP * 0.12), Create(edges),
                  FadeIn(yes), FadeIn(no), FadeIn(note), run_time=0.9)
        self.say("Every split asks one yes/no question about one feature.")
        self.wait(1.2)
        # recursion preview: dashed cuts inside each side
        dash = VGroup(
            DashedLine([PX0, py(L_THR), 0], [px(ROOT_THR), py(L_THR), 0],
                       color=YELLOW, stroke_width=4, dash_length=0.12),
            DashedLine([px(ROOT_THR), py(R_THR), 0], [PX1, py(R_THR), 0],
                       color=YELLOW, stroke_width=4, dash_length=0.12))
        note2 = txt("then each side splits again —\nrecursively, into rectangles",
                    size=25, color=GREEN, weight=BOLD).move_to([3.55, -1.95, 0])
        self.play(Create(dash), FadeIn(note2, shift=UP * 0.12), run_time=1.0)
        self.say("Then each side splits again, carving rectangles.")
        self.wait(1.4)
        self.finish(2)
        self.clear(head, frame, rpan, dots, shade, vline, vlab, q, yes, no,
                   edges, note, dash, note2)

    # -- 03 candidate sweep ---------------------------------------------------
    def sweep_readout(self, thr):
        left, right = split_at(PTS, 0, thr)
        wg = weighted_gini(left, right)
        dec = gini(PTS) - wg
        best = abs(thr - ROOT_THR) < 1e-9
        col = GREEN if best else YELLOW
        g = VGroup()
        t = txt(f"candidate  x1 ≤ {thr:.2f}", size=29, color=col, weight=BOLD,
                font=MONO).move_to([3.55, 1.78, 0])
        g.add(t)
        lc, rc = counts(left), counts(right)
        for j, (lab, c) in enumerate([("left ", lc), ("right", rc)]):
            y = 1.12 - j * 0.62
            name = txt(f"{lab}  n={sum(c):2d}", size=24, color=MUTED, font=MONO)
            name.move_to([1.72, y, 0])
            # stacked class bar, width proportional to n (max 24 -> 2.6)
            bw = 2.6 * sum(c) / len(PTS)
            bfrac = c[0] / sum(c) if sum(c) else 0
            bar_b = Rectangle(width=max(bw * bfrac, 0.01), height=0.36,
                              stroke_width=0, fill_color=BLUE, fill_opacity=0.9)
            bar_b.move_to([3.0 + bw * bfrac / 2, y, 0])
            bar_o = Rectangle(width=max(bw * (1 - bfrac), 0.01), height=0.36,
                              stroke_width=0, fill_color=ORANGE, fill_opacity=0.9)
            bar_o.move_to([3.0 + bw * bfrac + bw * (1 - bfrac) / 2, y, 0])
            lab2 = txt(f"{c[0]}B / {c[1]}O", size=22, color=INK, font=MONO)
            lab2.move_to([5.95, y, 0])
            g.add(name, bar_b, bar_o, lab2)
        # weighted impurity bar (scale 0..0.5 -> 3.4 wide)
        y = -0.35
        name = txt("weighted Gini", size=21, color=MUTED, font=MONO)
        name.move_to([1.60, y, 0])
        bg = RoundedRectangle(corner_radius=0.08, width=3.4, height=0.44,
                              stroke_color=PANEL_EDGE, stroke_width=1.5,
                              fill_color=BG, fill_opacity=1).move_to([4.65, y, 0])
        bw = max(0.05, wg / 0.5 * 3.4)
        bar = RoundedRectangle(corner_radius=0.08, width=bw, height=0.44,
                               stroke_width=0, fill_color=col, fill_opacity=0.92)
        bar.move_to([4.65 - 1.7 + bw / 2, y, 0])
        val = txt(f"{wg:.3f}", size=26, color=col, weight=BOLD, font=MONO)
        val.move_to([4.65, y - 0.55, 0])
        dlab = txt(f"decrease {dec:+.3f}", size=24,
                   color=GREEN if dec > 0.03 else MUTED, weight=BOLD, font=MONO)
        dlab.move_to([4.65, y - 1.08, 0])
        g.add(name, bg, bar, val, dlab)
        if best:
            g.add(txt("★ lowest so far", size=24, color=GREEN, weight=BOLD)
                  .move_to([3.55, -2.15, 0]))
        return g

    def sweep_scene(self):
        self.mark("03")
        head = header("CHOOSING THE CUT", "Sweep every candidate, score each one")
        frame = plot_frame()
        rpan = panel(5.7, 4.7).move_to([3.55, 0.05, 0])
        dots = points_mobj()
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(frame), FadeIn(rpan), FadeIn(dots), run_time=0.7)
        self.say("Sweep candidate thresholds across the feature…")
        line = None
        read = None
        for thr in SWEEP_THR:
            nl = Line([px(thr), PY0, 0], [px(thr), PY1, 0],
                      color=GREEN if abs(thr - ROOT_THR) < 1e-9 else YELLOW,
                      stroke_width=5)
            nr = self.sweep_readout(thr)
            if line is None:
                self.play(Create(nl), FadeIn(nr), run_time=0.7)
            else:
                self.play(FadeTransform(line, nl), FadeTransform(read, nr),
                          run_time=0.65)
            line, read = nl, nr
            self.wait(0.12)
        self.say("…score each division, and keep the best.")
        # return to the winner
        nl = Line([px(ROOT_THR), PY0, 0], [px(ROOT_THR), PY1, 0],
                  color=GREEN, stroke_width=6)
        nr = self.sweep_readout(ROOT_THR)
        note = txt("also swept x2 — x1 wins overall", size=24, color=GREEN,
                   weight=BOLD).move_to([-3.6, -2.62, 0])
        self.play(FadeTransform(line, nl), FadeTransform(read, nr),
                  FadeIn(note, shift=UP * 0.12), run_time=1.0)
        line, read = nl, nr
        self.say(f"Best first cut: x1 at {ROOT_THR:g}. Then repeat in each child.")
        self.wait(1.2)
        self.finish(3)
        self.clear(head, frame, rpan, dots, line, read, note)

    # -- 04 Gini --------------------------------------------------------------
    def mix_card(self, cx, title, c, color):
        card = panel(3.85, 3.3).move_to([cx, -0.25, 0])
        g = VGroup(card)
        t = txt(title, size=26, color=color, weight=BOLD, font=MONO)
        t.move_to([cx, 1.02, 0])
        g.add(t)
        # stacked proportion bar
        bw = 3.0
        bfrac = c[0] / sum(c)
        if bfrac > 0:
            b = Rectangle(width=bw * bfrac, height=0.5, stroke_width=0,
                          fill_color=BLUE, fill_opacity=0.92)
            b.move_to([cx - bw / 2 + bw * bfrac / 2, 0.42, 0])
            g.add(b)
        if bfrac < 1:
            o = Rectangle(width=bw * (1 - bfrac), height=0.5, stroke_width=0,
                          fill_color=ORANGE, fill_opacity=0.92)
            o.move_to([cx - bw / 2 + bw * bfrac + bw * (1 - bfrac) / 2, 0.42, 0])
            g.add(o)
        lab = txt(f"{c[0]} blue / {c[1]} orange", size=23, color=MUTED, font=MONO)
        lab.move_to([cx, -0.08, 0])
        gv = gini_counts(c)
        name = txt("Gini", size=23, color=MUTED, font=MONO).move_to([cx - 1.15, -0.72, 0])
        bg = RoundedRectangle(corner_radius=0.07, width=1.7, height=0.4,
                              stroke_color=PANEL_EDGE, stroke_width=1.5,
                              fill_color=BG, fill_opacity=1).move_to([cx + 0.35, -0.72, 0])
        bw2 = max(0.04, gv / 0.5 * 1.7)
        bar = RoundedRectangle(corner_radius=0.07, width=bw2, height=0.4,
                               stroke_width=0, fill_color=color, fill_opacity=0.92)
        bar.move_to([cx + 0.35 - 0.85 + bw2 / 2, -0.72, 0])
        val = txt(f"{gv:.3f}", size=30, color=color, weight=BOLD, font=MONO)
        val.move_to([cx, -1.38, 0])
        g.add(lab, name, bg, bar, val)
        return g

    def gini_scene(self):
        self.mark("04")
        head = header("IMPURITY", "Gini: how mixed is this node?")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("Gini  =  1  −  Σ pₖ²        (pₖ = class proportions)",
                      size=38, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.72, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("Gini impurity: one minus the sum of squared proportions.")
        cards = [
            self.mix_card(-4.15, "PURE", (12, 0), GREEN),
            self.mix_card(0.0, "OUR LEFT CHILD", counts(LEFT_PTS), YELLOW),
            self.mix_card(4.15, "50 / 50 MIX", (6, 6), RED),
        ]
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("A pure node scores zero. Perfectly clean.")
        self.wait(0.8)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        lc = counts(LEFT_PTS)
        self.say(f"{lc[0]} blue, {lc[1]} orange: Gini {gini(LEFT_PTS):.3f}.")
        self.wait(0.8)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.8)
        self.say("Fifty-fifty is the maximum for two classes: one half.")
        self.wait(1.4)
        self.finish(4)
        self.clear(head, formula, *cards)

    # -- 05 entropy + decrease --------------------------------------------------
    def entropy_scene(self):
        self.mark("05")
        head = header("IMPURITY, IN BITS", "Entropy — and the decrease we maximize")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("Entropy  H  =  − Σ pₖ log₂ pₖ      (bits)",
                      size=38, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.72, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("Entropy measures the same messiness, in bits.")
        rows = []
        for j, (lab, c) in enumerate([("pure 12/0", (12, 0)),
                                      (f"child {counts(LEFT_PTS)[0]}/{counts(LEFT_PTS)[1]}",
                                       counts(LEFT_PTS)),
                                      ("mix 6/6", (6, 6))]):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 1.5).move_to([x, 0.62, 0])
            g = VGroup(txt(lab, size=24, color=MUTED, font=MONO),
                       txt(f"H = {entropy_counts(c):.3f}", size=30, weight=BOLD,
                           font=MONO,
                           color=GREEN if j == 0 else (YELLOW if j == 1 else RED)))
            g.arrange(DOWN, buff=0.16).move_to(card.get_center())
            rows.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.15) for r in rows],
                              lag_ratio=0.25, run_time=1.1))
        self.say("Zero when pure, one bit at fifty-fifty. Same story as Gini.")
        self.wait(1.2)
        wg = weighted_gini(LEFT_PTS, RIGHT_PTS)
        eq = txt(f"decrease  =  parent {gini(PTS):.3f}  −  weighted children {wg:.3f}"
                 f"  =  {ROOT_DEC:.3f}",
                 size=32, color=GREEN, weight=BOLD, font=MONO)
        if eq.width > 12.2:
            eq.scale_to_fit_width(12.2)
        eq.move_to([0, -0.85, 0])
        note = txt("pick the split with the LARGEST decrease  ·  "
                   "Gini vs entropy usually agree", size=25, color=MUTED)
        note.move_to([0, -1.62, 0])
        self.play(Write(eq), run_time=1.1)
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("Either way: maximize the impurity decrease.")
        self.wait(1.6)
        self.finish(5)
        self.clear(head, formula, eq, note, *rows)

    # -- 06 tree growth synced to regions ---------------------------------------
    def node(self, cx, cy, lines, color, w=1.95, h=0.82, size=21):
        box = RoundedRectangle(corner_radius=0.13, width=w, height=h,
                               stroke_color=color, stroke_width=3,
                               fill_color=color, fill_opacity=0.15)
        box.move_to([cx, cy, 0])
        g = VGroup(*[txt(s, size=size, weight=BOLD if i == 0 else None,
                         font=MONO, color=INK if i == 0 else MUTED)
                     for i, s in enumerate(lines)])
        g.arrange(DOWN, buff=0.06)
        if g.width > w - 0.14:
            g.scale_to_fit_width(w - 0.14)
        g.move_to(box.get_center())
        return VGroup(box, g)

    def growth_scene(self):
        self.mark("06")
        head = header("GROWING THE TREE", "Each node is one rectangle")
        frame = plot_frame()
        rpan = panel(5.7, 4.7).move_to([3.55, 0.05, 0])
        rt = txt("the tree", size=23, color=YELLOW, weight=BOLD).move_to([1.35, 2.12, 0])
        dots = points_mobj()
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(frame), FadeIn(rpan), FadeIn(rt), FadeIn(dots), run_time=0.7)
        # root
        root = self.node(3.55, 1.55, [f"x1 ≤ {ROOT_THR:g} ?",
                                      f"n=24 · G={gini(PTS):.3f}"], YELLOW, w=2.5)
        self.play(FadeIn(root, shift=UP * 0.12), run_time=0.8)
        self.say("Root question first: the best split we found.")
        # root split: line + halves + children
        vline = Line([px(ROOT_THR), PY0, 0], [px(ROOT_THR), PY1, 0],
                     color=YELLOW, stroke_width=5)
        halves = VGroup(region(0, ROOT_THR, 0, 10, BLUE, 0.10),
                        region(ROOT_THR, 10, 0, 10, ORANGE, 0.10))
        lc, rc = counts(LEFT_PTS), counts(RIGHT_PTS)
        child_l = self.node(2.15, 0.28, [f"x2 ≤ {L_THR:g} ?",
                                         f"{lc[0]}B/{lc[1]}O · G={gini(LEFT_PTS):.3f}"],
                            BLUE, w=2.35)
        child_r = self.node(4.95, 0.28, [f"x2 ≤ {R_THR:g} ?",
                                         f"{rc[0]}B/{rc[1]}O · G={gini(RIGHT_PTS):.3f}"],
                            ORANGE, w=2.35)
        e1 = VGroup(Line([3.15, 1.14, 0], [2.35, 0.72, 0], color=MUTED, stroke_width=3),
                    Line([3.95, 1.14, 0], [4.75, 0.72, 0], color=MUTED, stroke_width=3))
        self.play(Create(vline), FadeIn(halves), Create(e1),
                  FadeIn(child_l), FadeIn(child_r), run_time=1.1)
        self.say("One cut, two children — each now splits on x2.")
        self.wait(0.8)
        # leaves
        leaf_defs = [(1.42, BL_PTS, ORANGE), (2.88, TL_PTS, BLUE),
                     (4.22, BR_PTS, BLUE), (5.68, TR_PTS, ORANGE)]
        leaves = []
        for cx, pts_, col in leaf_defs:
            c = counts(pts_)
            maj = "BLUE" if c[0] > c[1] else "ORANGE"
            leaves.append(self.node(cx, -1.15,
                                    [maj, f"{max(c)}/{sum(c)} correct"],
                                    col, w=1.38, h=0.78, size=20))
        e2 = VGroup(
            Line([1.85, -0.14, 0], [1.5, -0.74, 0], color=MUTED, stroke_width=3),
            Line([2.45, -0.14, 0], [2.8, -0.74, 0], color=MUTED, stroke_width=3),
            Line([4.65, -0.14, 0], [4.3, -0.74, 0], color=MUTED, stroke_width=3),
            Line([5.25, -0.14, 0], [5.6, -0.74, 0], color=MUTED, stroke_width=3))
        hlines = VGroup(
            Line([PX0, py(L_THR), 0], [px(ROOT_THR), py(L_THR), 0],
                 color=YELLOW, stroke_width=4),
            Line([px(ROOT_THR), py(R_THR), 0], [PX1, py(R_THR), 0],
                 color=YELLOW, stroke_width=4))
        quads = VGroup(region(0, ROOT_THR, L_THR, 10, BLUE, 0.17),
                       region(0, ROOT_THR, 0, L_THR, ORANGE, 0.17),
                       region(ROOT_THR, 10, 0, R_THR, BLUE, 0.17),
                       region(ROOT_THR, 10, R_THR, 10, ORANGE, 0.17))
        self.play(Create(hlines), FadeTransform(halves, quads), Create(e2),
                  LaggedStart(*[FadeIn(l, shift=UP * 0.1) for l in leaves],
                              lag_ratio=0.18, run_time=1.2))
        self.say("Leaves predict their majority class.")
        chip_ = chip(f"weighted leaf Gini {LEAF_WGINI:.3f}", GREEN, w=3.9,
                     h=0.66, size=25).move_to([3.55, -2.15, 0])
        self.play(FadeIn(chip_, shift=UP * 0.12), run_time=0.6)
        self.say("The boundary is a staircase of axis-aligned steps.")
        self.wait(1.4)
        self.finish(6)
        self.clear(head, frame, rpan, rt, dots, vline, halves, quads, hlines, root,
                   child_l, child_r, e1, e2, chip_, *leaves)

    # -- 07 depth trap ------------------------------------------------------------
    def trap_scene(self):
        self.mark("07")
        head = header("THE TRAP", "Deep trees memorize")
        frame = plot_frame()
        rpan = panel(5.7, 4.7).move_to([3.55, 0.05, 0])
        dots = points_mobj()
        quads = VGroup(region(0, ROOT_THR, L_THR, 10, BLUE, 0.14),
                       region(0, ROOT_THR, 0, L_THR, ORANGE, 0.14),
                       region(ROOT_THR, 10, 0, R_THR, BLUE, 0.14),
                       region(ROOT_THR, 10, R_THR, 10, ORANGE, 0.14))
        base_lines = VGroup(
            Line([px(ROOT_THR), PY0, 0], [px(ROOT_THR), PY1, 0],
                 color=YELLOW, stroke_width=4),
            Line([PX0, py(L_THR), 0], [px(ROOT_THR), py(L_THR), 0],
                 color=YELLOW, stroke_width=4),
            Line([px(ROOT_THR), py(R_THR), 0], [PX1, py(R_THR), 0],
                 color=YELLOW, stroke_width=4))
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(frame), FadeIn(rpan), FadeIn(quads), FadeIn(dots),
                  FadeIn(base_lines), run_time=0.8)
        acc = chip(f"depth 2 · train acc {TRAIN_ACC:.1%}", GREEN, w=4.3,
                   h=0.74, size=27).move_to([3.55, 1.62, 0])
        self.play(FadeIn(acc, shift=UP * 0.12), run_time=0.6)
        self.say(f"Depth two already gets {TRAIN_ACC:.0%} of training points.")
        self.wait(0.8)
        # extra splits isolating the two noise points (schematic)
        extra = VGroup()
        for (nx, ny) in [(3.2, 8.8)]:
            extra.add(
                Line([px(nx - 0.55), py(ny - 0.75), 0], [px(nx + 0.55), py(ny - 0.75), 0],
                     color=RED, stroke_width=4),
                Line([px(nx - 0.55), py(ny - 0.75), 0], [px(nx - 0.55), py(10), 0],
                     color=RED, stroke_width=4),
                Line([px(nx + 0.55), py(ny - 0.75), 0], [px(nx + 0.55), py(10), 0],
                     color=RED, stroke_width=4))
        # a few more pointless cuts
        for (xa, xb, yy) in [(0, ROOT_THR, 6.9), (ROOT_THR, 10, 6.9),
                             (0, ROOT_THR, 1.75), (ROOT_THR, 10, 2.4)]:
            extra.add(DashedLine([px(xa), py(yy), 0], [px(xb), py(yy), 0],
                                 color=RED, stroke_width=3, dash_length=0.1))
        acc2 = chip("deep · train acc 100%", RED, w=4.3, h=0.74, size=27)
        acc2.move_to([3.55, 0.68, 0])
        warn = txt("every leaf pure —\nincluding the noisy point", size=26, color=RED,
                   weight=BOLD).move_to([3.55, -0.25, 0])
        self.play(Create(extra), FadeIn(acc2, shift=UP * 0.12), run_time=1.3)
        self.play(FadeIn(warn, shift=UP * 0.12), run_time=0.6)
        self.say("Grow deeper and it memorizes the noisy point too.")
        self.wait(0.9)
        fixes = VGroup(
            chip("max_depth", BLUE, w=2.55, h=0.62, size=24).move_to([2.18, -1.35, 0]),
            chip("min_samples_leaf", BLUE, w=2.85, h=0.62, size=24).move_to([5.0, -1.35, 0]),
            chip("prune (cost-complexity)", GREEN, w=4.6, h=0.62, size=24)
            .move_to([3.55, -2.18, 0]))
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.1) for f in fixes],
                              lag_ratio=0.25, run_time=1.0))
        self.say("Control depth, leaf size — or prune it back.")
        self.wait(1.4)
        self.finish(7)
        self.clear(head, frame, rpan, dots, quads, base_lines, extra, acc,
                   acc2, warn, fixes)

    # -- 08 greedy / XOR ------------------------------------------------------------
    def greedy_scene(self):
        self.mark("08")
        head = header("GREEDY ≠ OPTIMAL", "The XOR trap: no good first split")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # XOR quadrants, 6 pure points each (counts drive the numbers)
        quad_counts = [(0, 6), (6, 0), (6, 0), (0, 6)]  # BL, TL, BR, TR
        frame = plot_frame()
        rpan = panel(5.7, 4.7).move_to([3.55, 0.05, 0])
        quads = VGroup(region(0, 5, 5, 10, BLUE, 0.2), region(5, 10, 5, 10, ORANGE, 0.2),
                       region(0, 5, 0, 5, ORANGE, 0.2), region(5, 10, 0, 5, BLUE, 0.2))
        rng = [(1.5, 8), (2.5, 7), (3.5, 8.8), (7, 8), (8.5, 7), (6.5, 8.8),
               (2, 2), (3.5, 3), (1.5, 3.8), (7.5, 2), (8.8, 3.2), (6.5, 3.8)]
        cols = [BLUE] * 3 + [ORANGE] * 3 + [ORANGE] * 3 + [BLUE] * 3
        dots = VGroup(*[Dot([px(x), py(y), 0], radius=0.1, color=c,
                            stroke_color=INK, stroke_width=1.2)
                        for (x, y), c in zip(rng, cols)])
        self.play(FadeIn(frame), FadeIn(rpan), FadeIn(quads), FadeIn(dots),
                  run_time=0.9)
        self.say("XOR: blue on one diagonal, orange on the other.")
        # any first split: both children 6B/6O -> decrease 0 (computed)
        parent = gini_counts((12, 12))
        child = gini_counts((6, 6))
        dec1 = parent - child
        dec2 = child - 0.0
        vline = Line([px(5), PY0, 0], [px(5), PY1, 0], color=YELLOW, stroke_width=5)
        row1 = VGroup(
            txt("split x1 first:", size=26, color=MUTED, font=MONO),
            txt(f"decrease = {dec1:.2f}", size=30, color=RED, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([3.55, 1.45, 0])
        note1 = txt("each side is still 6 blue / 6 orange", size=24, color=MUTED)
        note1.move_to([3.55, 0.62, 0])
        self.play(Create(vline), FadeIn(row1, shift=UP * 0.12), FadeIn(note1),
                  run_time=1.0)
        self.say("Either first split gains nothing. Decrease: zero.")
        self.wait(0.9)
        hlines = VGroup(Line([PX0, py(5), 0], [px(5), py(5), 0],
                             color=GREEN, stroke_width=5),
                        Line([px(5), py(5), 0], [PX1, py(5), 0],
                             color=GREEN, stroke_width=5))
        row2 = VGroup(
            txt("then split x2:", size=26, color=MUTED, font=MONO),
            txt(f"decrease = {dec2:.2f}  → pure", size=30, color=GREEN,
                weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([3.55, -0.45, 0])
        note2 = txt("greedy sees one step — no lookahead", size=25, color=YELLOW,
                    weight=BOLD).move_to([3.55, -1.5, 0])
        self.play(Create(hlines), FadeIn(row2, shift=UP * 0.12), FadeIn(note2),
                  run_time=1.0)
        self.say("But the second split finishes the job perfectly.")
        self.wait(0.9)
        fix = txt("fixes: allow depth · interaction features · lookahead",
                  size=24, color=MUTED)
        if fix.width > 12.2:
            fix.scale_to_fit_width(12.2)
        fix.move_to([0, -2.72, 0])
        self.play(FadeIn(fix, shift=UP * 0.12), run_time=0.6)
        self.say("Greedy is fast, but it is not optimal.")
        self.wait(1.2)
        self.finish(8)
        self.clear(head, frame, rpan, quads, dots, vline, hlines, row1, note1,
                   row2, note2, fix)

    # -- 09 feature types + interpretability -----------------------------------------
    def types_scene(self):
        self.mark("09")
        head = header("FEATURE TYPES", "Thresholds, subsets, readable rules")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("CONTINUOUS", "age ≤ 30 ?", "one threshold,\nsweep the midpoints", BLUE),
            ("CATEGORICAL", "{A, C} vs {B, D}", "subset split, or\none category vs rest", ORANGE),
            ("WATCH OUT", "ID-like categories", "many levels can\nmemorize — encode carefully", RED),
        ]
        for j, (title, big, note, col) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.7).move_to([x, 0.78, 0])
            g = VGroup(txt(title, size=25, color=col, weight=BOLD, font=MONO),
                       txt(big, size=29, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("Continuous features split at a threshold.")
        self.wait(0.7)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("Categorical features split by subsets of categories.")
        self.wait(0.7)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.8)
        self.say("But high-cardinality categories can memorize.")
        self.wait(0.8)
        # readable path from our tree
        tl = counts(TL_PTS)
        path = VGroup(
            chip(f"x1 ≤ {ROOT_THR:g}", YELLOW, w=2.2, h=0.68, size=27),
            txt("→", size=34, color=MUTED),
            chip(f"x2 > {L_THR:g}", YELLOW, w=2.2, h=0.68, size=27),
            txt("→", size=34, color=MUTED),
            chip(f"BLUE  ({tl[0]}/{sum(tl)})", BLUE, w=2.9, h=0.68, size=27),
        ).arrange(RIGHT, buff=0.28).move_to([0, -1.55, 0])
        plab = txt("every prediction = one readable if-then path",
                   size=26, color=GREEN, weight=BOLD).move_to([0, -2.42, 0])
        self.play(FadeIn(path, shift=UP * 0.12), FadeIn(plab), run_time=0.9)
        self.say("The payoff: predictions you can read as rules.")
        self.wait(1.4)
        self.finish(9)
        self.clear(head, path, plab, *cards)

    # -- 10 recap ----------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Sweep, score, stop in time")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("SWEEP", "axis-aligned cuts,\nevery candidate", BLUE),
            ("SCORE", "Gini / entropy:\nbiggest decrease wins", YELLOW),
            ("STOP", "depth · leaf size ·\npruning vs memorization", GREEN),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=28, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Sweep the cuts, score impurity, stop before memorization.")
        self.wait(2.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Why do trees ignore feature scaling, yet struggle with diagonal boundaries?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: scaling-proof, but diagonal-blind — why?")
        end = txt("Decision Trees — 19 / 50", size=24, color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.35)
        self.wait(0.2)
