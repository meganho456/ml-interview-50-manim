"""
ML Interview 50, #20: Random Forests & Bagging.

Draft:  manim -qm ml20_random_forests.py RandomForestsVideo
Final:  manim -qh --frame_rate 30 ml20_random_forests.py RandomForestsVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: all numbers are computed in this file. The boundary/OOB simulation
is an original toy problem (140 train points, class 1 above
y = 0.45*sin(2.4x) with 8% label flips; 4,000 held-out points from the same
process, seed 99). Trees are depth<=6 CART (Gini, min leaf 2) trained on
bootstrap resamples with 1 of 2 features allowed per split (sqrt(2) ~ 1),
seed 20. Held-out accuracy and OOB accuracy are computed from those trees,
not asserted. Bootstrap fractions use (1-1/n)^n; variance bars use
rho + (1-rho)/B in units of sigma^2.
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, RoundedRectangle,
    Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [11.24, 11.13, 11.68, 13.5, 13.07, 12.26, 12.6, 11.19, 14.63, 12.09]  # measured Kokoro durations + 0.1s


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


def chip(value, color, w=1.5, h=0.62, size=27):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.12:
        lab.scale_to_fit_width(w - 0.12)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


def mini_tree(cx, cy, s=1.0, color=GREEN, root_label=None):
    """Small 2-level tree icon centred near (cx, cy)."""
    pts = [(cx, cy + 0.55 * s), (cx - 0.5 * s, cy), (cx + 0.5 * s, cy),
           (cx - 0.78 * s, cy - 0.55 * s), (cx - 0.24 * s, cy - 0.55 * s),
           (cx + 0.24 * s, cy - 0.55 * s), (cx + 0.78 * s, cy - 0.55 * s)]
    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    g = VGroup(*[Line([pts[a][0], pts[a][1], 0], [pts[b][0], pts[b][1], 0],
                      color=PANEL_EDGE, stroke_width=3) for a, b in edges])
    for i, (x, y) in enumerate(pts):
        g.add(Dot([x, y, 0], radius=0.11 * s,
                  color=color if i == 0 else BLUE))
    if root_label:
        g.add(txt(root_label, size=20, color=YELLOW, weight=BOLD, font=MONO)
              .move_to([cx, cy + 0.92 * s, 0]))
    return g


# ---- toy forest simulation (computed, seed-fixed) --------------------------
def _gen(n, rng):
    x = rng.uniform(-1, 1, n); y = rng.uniform(-1, 1, n)
    lab = (y > 0.45 * np.sin(2.4 * x)).astype(int)
    flip = rng.random(n) < 0.08
    return np.c_[x, y], np.where(flip, 1 - lab, lab)


class _Node:
    __slots__ = ("feat", "thr", "left", "right", "prob")

    def __init__(self, p):
        self.prob = p; self.feat = -1


def _build(X, y, rng, depth=0):
    node = _Node(float(y.mean()))
    if depth >= 6 or len(y) < 4 or y.min() == y.max():
        return node
    f = int(rng.integers(0, 2))
    order = np.argsort(X[:, f]); xs = X[order, f]; ys = y[order].astype(float)
    c = np.cumsum(ys); nl = np.arange(1, len(y)); nr = len(y) - nl
    pl = c[:-1] / nl; pr = (c[-1] - c[:-1]) / nr
    g = (nl * pl * (1 - pl) + nr * pr * (1 - pr)) / len(y)
    g[(nl < 2) | (nr < 2) | (xs[:-1] == xs[1:])] = 9
    i = int(np.argmin(g))
    if g[i] >= y.mean() * (1 - y.mean()) - 1e-9:
        return node
    thr = (xs[i] + xs[i + 1]) / 2; m = X[:, f] <= thr
    node.feat = f; node.thr = float(thr)
    node.left = _build(X[m], y[m], rng, depth + 1)
    node.right = _build(X[~m], y[~m], rng, depth + 1)
    return node


def _pred(node, X):
    out = np.empty(len(X))

    def rec(nd, idx):
        if nd.feat < 0 or len(idx) == 0:
            out[idx] = nd.prob; return
        m = X[idx, nd.feat] <= nd.thr
        rec(nd.left, idx[m]); rec(nd.right, idx[~m])

    rec(node, np.arange(len(X)))
    return out


_rng = np.random.default_rng(20)
X_TRAIN, Y_TRAIN = _gen(140, _rng)
X_TEST, Y_TEST = _gen(4000, np.random.default_rng(99))
_GX = np.linspace(-1, 1, 26); _GY = np.linspace(-1, 1, 18)
_GRID = np.array([[x, y] for y in _GY for x in _GX])
STAGES = []          # (n_trees, grid_prob, heldout_acc)
_cum_test = np.zeros(len(Y_TEST)); _cum_grid = np.zeros(len(_GRID))
_oob_sum = np.zeros(len(Y_TRAIN)); _oob_cnt = np.zeros(len(Y_TRAIN))
for _b in range(100):
    _idx = _rng.integers(0, len(Y_TRAIN), len(Y_TRAIN))
    _tr = _build(X_TRAIN[_idx], Y_TRAIN[_idx], _rng)
    _cum_test += _pred(_tr, X_TEST); _cum_grid += _pred(_tr, _GRID)
    _oob = np.ones(len(Y_TRAIN), bool); _oob[np.unique(_idx)] = False
    _oob_sum[_oob] += _pred(_tr, X_TRAIN[_oob]); _oob_cnt[_oob] += 1
    if _b + 1 in (1, 5, 25, 100):
        STAGES.append((_b + 1, (_cum_grid / (_b + 1)).copy(),
                       float((((_cum_test / (_b + 1)) > 0.5) == Y_TEST).mean())))
OOB_ACC = float((((_oob_sum / _oob_cnt) > 0.5) == Y_TRAIN).mean())
OOB_PER_ROW = float(_oob_cnt.mean())


def _lerp_color(p):
    """Blue (class 0) -> panel -> orange (class 1)."""
    def rgb(h):
        return [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    a, mid, b = rgb(BLUE), rgb("#232F4D"), rgb(ORANGE)
    if p < 0.5:
        t = p * 2; c = [a[i] + (mid[i] - a[i]) * t for i in range(3)]
    else:
        t = (p - 0.5) * 2; c = [mid[i] + (b[i] - mid[i]) * t for i in range(3)]
    return "#%02X%02X%02X" % tuple(int(round(v)) for v in c)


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

    def clear(self, *groups, run_time=0.5):
        anims = [FadeOut(g, shift=UP * 0.2) for g in groups if g is not None]
        if self.caption is not None:
            anims.append(FadeOut(self.caption))
            self.caption = None
        if anims:
            self.play(*anims, run_time=run_time)


class RandomForestsVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.bootstrap_scene()   # 02
        self.oob_fraction_scene()  # 03
        self.features_scene()    # 04
        self.voting_scene()      # 05
        self.boundary_scene()    # 06
        self.variance_scene()    # 07
        self.oob_scene()         # 08
        self.trap_scene()        # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   MODELS", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("20.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Random Forests & Bagging", size=46, weight=BOLD)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Hundreds of jumpy trees — why is the average stable?",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        trees = VGroup(*[mini_tree(-4.9 + 1.75 * i, -0.15, s=1.05,
                                   color=[RED, ORANGE, YELLOW][i])
                         for i in range(3)])
        dots = txt("···", size=40, color=MUTED, font=MONO).move_to([-0.35, -0.15, 0])
        arrow = Arrow([0.15, -0.15, 0], [1.35, -0.15, 0], color=YELLOW,
                      stroke_width=5, buff=0.05)
        # smooth averaged curve in a small panel
        pan = panel(3.9, 2.3).move_to([3.65, -0.15, 0])
        curve = VMobject()
        curve.set_points_smoothly(
            [[2.05 + i / 60 * 3.2, -0.15 + 0.62 * math.sin(i / 60 * 3.6 - 1.2), 0]
             for i in range(61)])
        curve.set_stroke(color=GREEN, width=6)
        lab = txt("average vote", size=23, color=GREEN, weight=BOLD, font=MONO)
        lab.move_to([3.65, -1.62, 0])
        sub = txt("bootstrap rows  ·  subsample features  ·  average",
                  size=25, color=MUTED).move_to([0, -2.35, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.15) for t in trees],
                              lag_ratio=0.25, run_time=1.2))
        self.say("One deep tree is jumpy — small changes, different splits.")
        self.play(FadeIn(dots), Create(arrow), FadeIn(pan), run_time=0.7)
        self.play(Create(curve), FadeIn(lab), FadeIn(sub), run_time=1.0)
        self.say("Average hundreds of them, and the vote stabilizes.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, trees, dots, arrow, pan, curve, lab, sub)

    # -- 02 bootstrap -------------------------------------------------------
    def bootstrap_scene(self):
        self.mark("02")
        head = header("BAGGING = BOOTSTRAP AGGREGATING",
                      "Resample the rows, with replacement")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        draws = [3, 6, 3, 10, 2, 6, 12, 4, 3, 8, 6, 11]
        oob = [i for i in range(1, 13) if i not in draws]
        orig_lab = txt("original training rows  (n = 12)", size=24,
                       color=YELLOW, weight=BOLD).move_to([-3.4, 1.78, 0])
        orig = VGroup()
        for i in range(1, 13):
            x = -5.5 + (i - 1) * 1.0
            is_oob = i in oob
            c = Circle(radius=0.36, stroke_color=MUTED if is_oob else BLUE,
                       stroke_width=3, fill_color=MUTED if is_oob else BLUE,
                       fill_opacity=0.10 if is_oob else 0.22)
            c.move_to([x, 1.05, 0])
            orig.add(VGroup(c, txt(str(i), size=24, weight=BOLD, font=MONO,
                                   color=MUTED if is_oob else INK)
                            .move_to([x, 1.05, 0])))
        arrow = Arrow([0, 0.48, 0], [0, -0.08, 0], color=YELLOW,
                      stroke_width=5, buff=0.05)
        draw_lab = txt("draw 12 rows, with replacement  →  train one deep tree",
                       size=24, color=YELLOW, weight=BOLD).move_to([0, 0.22, 0])
        # shift arrow label aside: keep arrow left of label
        arrow.move_to([-5.9, 0.2, 0])
        boot = VGroup()
        for j, v in enumerate(draws):
            x = -5.5 + j * 1.0
            dup = draws.count(v) > 1
            c = Circle(radius=0.36, stroke_color=YELLOW if dup else GREEN,
                       stroke_width=4 if dup else 3,
                       fill_color=YELLOW if dup else GREEN,
                       fill_opacity=0.28 if dup else 0.20)
            c.move_to([x, -0.75, 0])
            boot.add(VGroup(c, txt(str(v), size=24, weight=BOLD, font=MONO)
                            .move_to([x, -0.75, 0])))
        self.play(FadeIn(orig_lab), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(o, scale=0.6) for o in orig],
                              lag_ratio=0.05, run_time=1.0))
        self.say("Start with n training rows. Here, twelve.")
        self.play(FadeIn(draw_lab, shift=UP * 0.1), Create(arrow), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, scale=0.6) for b in boot],
                              lag_ratio=0.09, run_time=1.6))
        self.say("Draw n rows with replacement — duplicates allowed.")
        chips = VGroup(
            chip("3 and 6 appear ×3", YELLOW, w=3.1, size=24),
            chip("unique: 8 / 12", GREEN, w=2.7, size=24),
            chip("never drawn: 1, 5, 7, 9", ORANGE, w=3.9, size=24),
        ).arrange(RIGHT, buff=0.4).move_to([0, -1.95, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.25, run_time=1.0))
        self.say("Some rows repeat. Some never appear — remember those.")
        self.wait(1.8)
        self.finish(2)
        self.clear(head, orig_lab, orig, arrow, draw_lab, boot, chips)

    # -- 03 63.2 / 36.8 -----------------------------------------------------
    def oob_fraction_scene(self):
        self.mark("03")
        head = header("THE 63.2% RULE", "About a third of rows sit out each tree")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("P(row never drawn)  =  (1 − 1/n)ⁿ   →   1/e  ≈  36.8%",
                      size=38, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.55, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("A row must miss every one of the n draws.")
        # proportional split bar
        x0, total_w, y = -5.5, 11.0, 0.35
        w_in = total_w * 0.632; w_oob = total_w - w_in
        bar_in = RoundedRectangle(corner_radius=0.1, width=w_in, height=0.85,
                                  stroke_width=0, fill_color=GREEN, fill_opacity=0.85)
        bar_in.move_to([x0 + w_in / 2, y, 0])
        bar_oob = RoundedRectangle(corner_radius=0.1, width=w_oob, height=0.85,
                                   stroke_width=0, fill_color=ORANGE, fill_opacity=0.9)
        bar_oob.move_to([x0 + w_in + w_oob / 2, y, 0])
        lab_in = txt("in-bag  ≈ 63.2% unique rows", size=26, weight=BOLD, font=MONO)
        lab_in.move_to(bar_in.get_center())
        lab_oob = txt("out-of-bag ≈ 36.8%", size=26, weight=BOLD, font=MONO)
        lab_oob.move_to(bar_oob.get_center())
        self.play(FadeIn(bar_in, shift=RIGHT * 0.2), FadeIn(lab_in), run_time=0.8)
        self.play(FadeIn(bar_oob, shift=LEFT * 0.2), FadeIn(lab_oob), run_time=0.8)
        self.say("So each tree sees about sixty-three percent of the rows.")
        rows = []
        for n in (10, 100, 10000):
            oob_pct = (1 - 1 / n) ** n * 100
            rows.append(txt(f"n = {n:>6,}   →   OOB {oob_pct:.1f}%   ·   "
                            f"unique {100 - oob_pct:.1f}%",
                            size=25, color=MUTED, font=MONO))
        table = VGroup(*rows).arrange(DOWN, buff=0.28).move_to([0, -1.55, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows],
                              lag_ratio=0.3, run_time=1.1))
        self.say("It barely depends on n — the limit is one over e.")
        self.wait(1.8)
        self.finish(3)
        self.clear(head, formula, bar_in, bar_oob, lab_in, lab_oob, table)

    # -- 04 feature subsampling ---------------------------------------------
    def features_scene(self):
        self.mark("04")
        head = header("THE RANDOM IN RANDOM FOREST",
                      "Subsample features at every split")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        note = txt("classification default:  m ≈ √p      p = 16  →  m = 4 features per split",
                   size=27, color=YELLOW, weight=BOLD, font=MONO)
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        note.move_to([0, 1.85, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.7)
        subsets = [("tree A", [2, 5, 9, 14], GREEN),
                   ("tree B", [1, 4, 11, 16], BLUE),
                   ("tree C", [3, 7, 10, 13], ORANGE)]
        row_groups = []
        for r, (name, feats, col) in enumerate(subsets):
            y = 0.75 - r * 1.25
            g = VGroup(mini_tree(-5.3, y + 0.05, s=0.62, color=col),
                       txt(name, size=24, color=col, weight=BOLD, font=MONO)
                       .move_to([-3.95, y, 0]))
            for j, f in enumerate(feats):
                hot = f == 1
                g.add(chip(f"x{f}" + (" ★" if hot else ""),
                           YELLOW if hot else col, w=1.55, h=0.66, size=25)
                      .move_to([-2.1 + j * 1.85, y, 0]))
            row_groups.append(g)
        self.play(FadeIn(row_groups[0], shift=UP * 0.12), run_time=0.8)
        self.say("At each split, only a random few features may compete.")
        self.play(FadeIn(row_groups[1], shift=UP * 0.12), run_time=0.8)
        self.say("The dominant feature, x-one, is usually not even available.")
        self.play(FadeIn(row_groups[2], shift=UP * 0.12), run_time=0.8)
        bottom = txt("different features available  →  different splits  →  decorrelated trees",
                     size=26, color=GREEN, weight=BOLD)
        if bottom.width > 12.2:
            bottom.scale_to_fit_width(12.2)
        bottom.move_to([0, -2.35, 0])
        self.play(FadeIn(bottom, shift=UP * 0.12), run_time=0.6)
        self.say("That decorrelation is what bagging alone cannot give you.")
        self.wait(1.6)
        self.finish(4)
        self.clear(head, note, bottom, *row_groups)

    # -- 05 voting ----------------------------------------------------------
    def voting_scene(self):
        self.mark("05")
        head = header("AGGREGATE", "Average the votes, not the trees' egos")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        probs = [0.92, 0.81, 0.24, 0.88, 0.76, 0.31, 0.95, 0.42, 0.84]
        cards = VGroup()
        for i, p in enumerate(probs):
            cx = -5.1 + (i % 3) * 2.05; cy = 1.15 - (i // 3) * 1.55
            yes = p > 0.5
            col = GREEN if yes else RED
            card = panel(1.85, 1.35).move_to([cx, cy, 0])
            cards.add(VGroup(
                card, mini_tree(cx - 0.42, cy + 0.08, s=0.52, color=col),
                txt(f"{p:.2f}", size=25, color=col, weight=BOLD, font=MONO)
                .move_to([cx + 0.48, cy + 0.22, 0]),
                txt("YES" if yes else "NO", size=21, color=col, weight=BOLD,
                    font=MONO).move_to([cx + 0.48, cy - 0.28, 0])))
        rpan = panel(5.2, 4.55).move_to([3.85, -0.05, 0])
        mean_p = sum(probs) / len(probs)
        rlines = VGroup(
            txt("majority vote", size=24, color=MUTED, font=MONO),
            txt("6 YES  ·  3 NO", size=34, color=GREEN, weight=BOLD, font=MONO),
            txt("averaged probability", size=24, color=MUTED, font=MONO),
            txt("(0.92 + ··· + 0.84) / 9", size=24, font=MONO),
            txt(f"= {mean_p:.2f}  →  YES", size=34, color=YELLOW,
                weight=BOLD, font=MONO),
            txt("regression: average the\npredicted numbers instead",
                size=23, color=MUTED),
        ).arrange(DOWN, buff=0.3).move_to(rpan.get_center())
        self.play(LaggedStart(*[FadeIn(c, scale=0.8) for c in cards],
                              lag_ratio=0.09, run_time=1.6))
        self.say("Nine trees vote on one new row. Six say yes.")
        self.play(FadeIn(rpan), FadeIn(rlines, shift=UP * 0.12), run_time=0.9)
        self.say("Average their probabilities: zero point six eight.")
        self.wait(2.2)
        self.finish(5)
        self.clear(head, cards, rpan, rlines)

    # -- 06 boundary smoothing ----------------------------------------------
    def _heatmap(self, probs, cx=-3.35, cy=-0.05, w=5.7, h=3.9):
        nx, ny = 26, 18
        cw, ch = w / nx, h / ny
        cells = VGroup()
        for j in range(ny):
            for i in range(nx):
                p = float(probs[j * nx + i])
                rect = RoundedRectangle(
                    corner_radius=0.02, width=cw * 0.96, height=ch * 0.96,
                    stroke_width=0, fill_color=_lerp_color(p), fill_opacity=0.95)
                rect.move_to([cx - w / 2 + cw * (i + 0.5),
                              cy - h / 2 + ch * (j + 0.5), 0])
                cells.add(rect)
        return cells

    def boundary_scene(self):
        self.mark("06")
        head = header("WATCH IT SMOOTH", "More trees, smoother vote surface")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        pan = panel(6.3, 4.55).move_to([-3.35, -0.05, 0])
        # true boundary overlay
        cx, cy, w, h = -3.35, -0.05, 5.7, 3.9
        truth = VMobject()
        truth.set_points_smoothly(
            [[cx + (-1 + 2 * i / 80) * w / 2,
              cy + 0.45 * math.sin(2.4 * (-1 + 2 * i / 80)) * h / 2, 0]
             for i in range(81)])
        truth.set_stroke(color=INK, width=3, opacity=0.75)
        pts = VGroup()
        for (x, y), lab in zip(X_TRAIN[::2], Y_TRAIN[::2]):
            pts.add(Dot([cx + x * w / 2, cy + y * h / 2, 0], radius=0.04,
                        color=INK, fill_opacity=0.85))
        note = txt("toy: 140 train rows · depth ≤ 6 · 1 feature / split\n"
                   "white curve = true boundary · dots = train rows",
                   size=21, color=MUTED).move_to([-3.35, -2.62, 0])

        def readout(b, acc):
            g = VGroup(
                txt(f"B = {b} tree" + ("s" if b > 1 else ""), size=36,
                    color=YELLOW, weight=BOLD, font=MONO),
                txt("held-out accuracy", size=23, color=MUTED, font=MONO),
                txt(f"{acc * 100:.1f}%", size=52, color=GREEN, weight=BOLD,
                    font=MONO),
                txt("4,000 held-out rows,\nsame toy process", size=22,
                    color=MUTED),
            ).arrange(DOWN, buff=0.32).move_to([3.7, 0.15, 0])
            return g

        b0, p0, a0 = STAGES[0]
        heat = self._heatmap(p0)
        read = readout(b0, a0)
        self.play(FadeIn(pan), FadeIn(heat), FadeIn(note), run_time=0.8)
        self.play(FadeIn(truth), FadeIn(pts), FadeIn(read, shift=UP * 0.12),
                  run_time=0.8)
        self.say("One tree: jagged blocks, seventy-five percent held out.")
        caps = {5: "Five trees: the blocks start to soften.",
                25: "Twenty-five: a smooth vote surface emerges.",
                100: "One hundred trees: eighty-eight percent, and stable."}
        for b, p, acc in STAGES[1:]:
            new_heat = self._heatmap(p)
            new_read = readout(b, acc)
            self.play(FadeTransform(heat, new_heat),
                      FadeTransform(read, new_read), run_time=1.6)
            heat, read = new_heat, new_read
            self.say(caps[b])
            self.wait(0.7)
        self.finish(6)
        self.clear(head, pan, heat, truth, pts, note, read)

    # -- 07 variance formula --------------------------------------------------
    def variance_scene(self):
        self.mark("07")
        head = header("WHY AVERAGING WORKS", "Variance: correlation is the floor")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("Var(average)  =  ρσ²  +  (1 − ρ)σ² / B",
                      size=40, color=YELLOW, weight=BOLD, font=MONO)
        formula.move_to([0, 1.7, 0])
        sub = txt("B trees · each variance σ² · correlation ρ · bars = Var / σ²",
                  size=24, color=MUTED, font=MONO).move_to([0, 1.08, 0])
        self.play(Write(formula), FadeIn(sub), run_time=1.2)
        self.say("The variance of an average has two terms. Watch both.")
        # grouped bars: rho=0.6 (red) vs rho=0.1 (green), B = 1, 10, 100
        base_y, scale = -2.3, 1.95
        axis = Line([-5.6, base_y, 0], [5.6, base_y, 0], color=PANEL_EDGE,
                    stroke_width=3)
        bars = VGroup(axis)
        labels = VGroup()
        for gi, b in enumerate((1, 10, 100)):
            gx = -3.7 + gi * 3.7
            for k, (rho, col) in enumerate(((0.6, RED), (0.1, GREEN))):
                v = rho + (1 - rho) / b
                bh = v * scale
                bar = RoundedRectangle(corner_radius=0.07, width=1.05,
                                       height=bh, stroke_width=0,
                                       fill_color=col, fill_opacity=0.9)
                bar.move_to([gx - 0.62 + k * 1.24, base_y + bh / 2, 0])
                bars.add(bar)
                labels.add(txt(f"{v:.2f}", size=23, color=col, weight=BOLD,
                                font=MONO)
                           .move_to([gx - 0.62 + k * 1.24, base_y + bh + 0.28, 0]))
            labels.add(txt(f"B = {b}", size=24, color=MUTED, font=MONO)
                       .move_to([gx, base_y - 0.38, 0]))
        legend = VGroup(chip("ρ = 0.6  correlated", RED, w=3.3, size=23),
                        chip("ρ = 0.1  decorrelated", GREEN, w=3.7, size=23)
                        ).arrange(RIGHT, buff=0.5).move_to([0, 0.52, 0])
        # values are in units of sigma^2; note it
        self.play(FadeIn(legend), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in bars],
                              lag_ratio=0.08, run_time=1.4), FadeIn(labels))
        self.say("More trees shrink only the second term, toward rho.")
        floor = DashedLine([-5.6, base_y + 0.6 * scale, 0],
                           [5.6, base_y + 0.6 * scale, 0], color=RED,
                           stroke_width=3, dash_length=0.14)
        floor_lab = txt("ρσ² floor", size=22, color=RED,
                        weight=BOLD).move_to([5.55, base_y + 0.6 * scale + 0.32, 0])
        self.play(Create(floor), FadeIn(floor_lab), run_time=0.8)
        self.say("Decorrelate the trees, and the floor itself drops.")
        self.wait(1.8)
        self.finish(7)
        self.clear(head, formula, sub, bars, labels, legend, floor,
                   floor_lab)

    # -- 08 OOB error ---------------------------------------------------------
    def oob_scene(self):
        self.mark("08")
        head = header("FREE VALIDATION", "Out-of-bag error: no holdout needed")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        row_chip = chip("row i", BLUE, w=1.7, h=0.8, size=28).move_to([-5.2, 0.9, 0])
        # 10 tree chips: 6 saw the row (grey), 4 did not (green, they vote)
        tree_chips = VGroup()
        for i in range(10):
            cx = -3.3 + (i % 5) * 1.55; cy = 1.35 - (i // 5) * 1.15
            oob = i in (1, 4, 6, 8)
            tree_chips.add(VGroup(
                mini_tree(cx, cy + 0.12, s=0.55,
                          color=GREEN if oob else MUTED),
                txt("OOB ✓" if oob else "saw it", size=19,
                    color=GREEN if oob else MUTED, weight=BOLD, font=MONO)
                .move_to([cx, cy - 0.52, 0])))
        arrow = Arrow([3.6, 0.9, 0], [4.5, 0.9, 0], color=YELLOW,
                      stroke_width=5, buff=0.05)
        pred = chip("vote of\nOOB trees", GREEN, w=1.9, h=1.05, size=23)
        pred.move_to([5.45, 0.9, 0])
        self.play(FadeIn(row_chip, shift=RIGHT * 0.15), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(t, scale=0.8) for t in tree_chips],
                              lag_ratio=0.08, run_time=1.4))
        self.say("For each row, keep only trees that never saw it.")
        self.play(Create(arrow), FadeIn(pred, shift=UP * 0.12), run_time=0.7)
        self.say("Those trees vote. The row is honestly held out for them.")
        formula = txt("OOB error  =  average loss over all rows' OOB votes",
                      size=27, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, -1.05, 0])
        results = VGroup(
            chip(f"toy OOB accuracy  {OOB_ACC * 100:.1f}%", GREEN, w=4.6, size=25),
            chip(f"held-out  {STAGES[-1][2] * 100:.1f}%", BLUE, w=3.4, size=25),
            chip(f"≈{OOB_PER_ROW:.0f} of 100 trees vote / row", ORANGE, w=4.4, size=25),
        ).arrange(RIGHT, buff=0.35).move_to([0, -1.95, 0])
        self.play(FadeIn(formula, shift=UP * 0.12), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in results],
                              lag_ratio=0.25, run_time=1.0))
        self.say("On the toy problem: eighty-six out-of-bag, eighty-eight held out.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, row_chip, tree_chips, arrow, pred, formula, results)

    # -- 09 traps -------------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAPS", "Where forests mislead or lose")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        traps = [
            ("1 · IMPORTANCE BIAS",
             "impurity importance favors\ncontinuous, high-cardinality\nfeatures; correlated ones\nsplit the credit", ORANGE),
            ("2 · NO EXTRAPOLATION",
             "predictions are averages of\ntraining values — flat beyond\nthe training range,\nnever a trend", RED),
            ("3 · SIZE & LATENCY",
             "500 deep trees = big model,\nslow scoring; tune depth /\ntrees, or distill", BLUE),
        ]
        cards = []
        for j, (title, note, col) in enumerate(traps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.3).move_to([x, 0.35, 0])
            g = VGroup(txt(title, size=24, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            g.arrange(DOWN, buff=0.4).move_to(card.get_center())
            cards.append(VGroup(card, g))
        caps = ["Trap one: impurity importance is biased. Prefer permutation.",
                "Trap two: a forest cannot extrapolate a trend.",
                "Trap three: hundreds of deep trees cost memory and latency."]
        for card, cap in zip(cards, caps):
            self.play(FadeIn(card, shift=UP * 0.15), run_time=0.7)
            self.say(cap)
            self.wait(1.9)
        self.finish(9)
        self.clear(head, *cards)

    # -- 10 recap ---------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Bootstrap, subsample, average")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("BOOTSTRAP", "resample rows\n63.2% in, 36.8% OOB", GREEN),
            ("SUBSAMPLE", "√p features / split\ndecorrelates trees", BLUE),
            ("AVERAGE", "vote or mean\nvariance ↓, check OOB", ORANGE),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Bootstrap rows, subsample features, average the trees.")
        self.wait(2.4)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Trees highly correlated — will 10× more trees fix variance? Why?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: correlated trees — do ten times more help?")
        end = txt("Random Forests & Bagging — 20 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
