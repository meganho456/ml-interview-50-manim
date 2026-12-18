"""
ML Interview 50, #21: Gradient Boosting & XGBoost Intuition.

Draft:  manim -qm ml21_gradient_boosting.py GradientBoostingVideo
Final:  manim -qh --frame_rate 30 ml21_gradient_boosting.py GradientBoostingVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments. That voice is generic
synthetic, not Megan's voice and not a clone of it.

Accuracy: all curves are computed in this file from an original toy dataset
(24 train / 24 validation points around y=0.55+0.35*sin(2.4x)+0.12x, fixed
noise, hardcoded below). Boosting is a real implementation: depth-2
regression trees (exhaustive split search, min leaf 3) fit residuals
sequentially with shrinkage eta. MSE counters, eta curves and the
early-stopping curve are computed from those runs, not drawn by hand.
XGBoost leaf-weight and split-gain numbers are exact arithmetic on the
stated G/H/lambda/gamma values. Subsampling grid is illustrative.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, RoundedRectangle,
    Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#B388FF"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [11.81, 12.83, 11.44, 12.64, 14.07, 11.27, 11.44, 14.86, 12.28, 11.51]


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


def chip(value, color, w=2.3, h=0.72, size=28):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.12:
        lab.scale_to_fit_width(w - 0.12)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


# ---- toy data + real gradient boosting ------------------------------------
PTS = [(-1.0, 0.248), (-0.913, 0.248), (-0.826, 0.077), (-0.739, 0.059),
       (-0.652, 0.148), (-0.565, 0.262), (-0.478, 0.203), (-0.391, 0.142),
       (-0.304, 0.229), (-0.217, 0.348), (-0.13, 0.494), (-0.043, 0.51),
       (0.043, 0.569), (0.13, 0.66), (0.217, 0.764), (0.304, 0.771),
       (0.391, 0.882), (0.478, 0.947), (0.565, 1.074), (0.652, 0.976),
       (0.739, 1.05), (0.826, 0.901), (0.913, 1.005), (1.0, 0.92)]
VPTS = [(-0.96, 0.14), (-0.873, 0.143), (-0.786, 0.187), (-0.699, 0.098),
        (-0.612, 0.201), (-0.525, 0.26), (-0.438, 0.307), (-0.351, 0.36),
        (-0.264, 0.226), (-0.177, 0.41), (-0.09, 0.419), (-0.003, 0.614),
        (0.083, 0.637), (0.17, 0.727), (0.257, 0.818), (0.344, 0.811),
        (0.431, 0.912), (0.518, 0.897), (0.605, 1.116), (0.692, 0.953),
        (0.779, 0.982), (0.866, 0.841), (0.953, 0.829), (1.04, 0.83)]
F0 = sum(y for _, y in PTS) / len(PTS)


def fit_tree(data, depth=2, minleaf=3):
    mean = sum(r for _, r in data) / len(data)
    if depth == 0 or len(data) < 2 * minleaf:
        return ("leaf", mean)
    s = sorted(data)
    best = None
    for i in range(minleaf, len(s) - minleaf + 1):
        if s[i][0] == s[i - 1][0]:
            continue
        left, right = s[:i], s[i:]
        ml = sum(r for _, r in left) / len(left)
        mr = sum(r for _, r in right) / len(right)
        sse = (sum((r - ml) ** 2 for _, r in left)
               + sum((r - mr) ** 2 for _, r in right))
        if best is None or sse < best[0]:
            best = (sse, (s[i - 1][0] + s[i][0]) / 2, left, right)
    if best is None:
        return ("leaf", mean)
    _, thr, left, right = best
    return ("split", thr, fit_tree(left, depth - 1, minleaf),
            fit_tree(right, depth - 1, minleaf))


def tree_pred(tree, x):
    while tree[0] == "split":
        tree = tree[2] if x <= tree[1] else tree[3]
    return tree[1]


def boost_run(eta, n, depth=2):
    """Return (trees, hist) with hist[m] = (train MSE, val MSE) after m trees."""
    preds = [F0] * len(PTS)
    vpreds = [F0] * len(VPTS)
    trees = []

    def mse(ps, data):
        return sum((p - y) ** 2 for p, (_, y) in zip(ps, data)) / len(data)

    hist = [(mse(preds, PTS), mse(vpreds, VPTS))]
    for _ in range(n):
        res = [(x, y - p) for (x, y), p in zip(PTS, preds)]
        tree = fit_tree(res, depth)
        trees.append(tree)
        preds = [p + eta * tree_pred(tree, x) for (x, _), p in zip(PTS, preds)]
        vpreds = [p + eta * tree_pred(tree, x) for (x, _), p in zip(VPTS, vpreds)]
        hist.append((mse(preds, PTS), mse(vpreds, VPTS)))
    return trees, hist


TREES, HIST = boost_run(0.3, 25, depth=2)          # main animation, eta=0.3
_, HIST_E1 = boost_run(1.0, 50, depth=2)
_, HIST_E03 = boost_run(0.3, 50, depth=2)
_, HIST_E01 = boost_run(0.1, 50, depth=2)
_, HIST_TRAP = boost_run(1.0, 60, depth=3)         # aggressive: no shrinkage
BEST_M = min(range(1, 61), key=lambda m: HIST_TRAP[m][1])


def pred_at(m, x, eta=0.3):
    return F0 + eta * sum(tree_pred(t, x) for t in TREES[:m])


# plot geometry (left stage)
PX0, PX1, PY0, PY1 = -6.15, -1.05, -1.75, 1.85


def px(x):
    return PX0 + (x + 1.05) / 2.1 * (PX1 - PX0)


def py(y):
    return PY0 + y / 1.2 * (PY1 - PY0)


def step_mobj(m, color, width=5):
    pts = [[px(-1.05 + 2.1 * i / 220), py(pred_at(m, -1.05 + 2.1 * i / 220)), 0]
           for i in range(221)]
    mob = VMobject()
    mob.set_points_as_corners(pts)
    mob.set_stroke(color=color, width=width)
    return mob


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
        if self.caption is not None:
            anims.append(FadeOut(self.caption))
            self.caption = None
        if anims:
            self.play(*anims, run_time=run_time)


class GradientBoostingVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.formula_scene()     # 02 residuals = negative gradient
        self.iterate_scene()     # 03 animated residual fitting + MSE counter
        self.eta_scene()         # 04 learning rate vs n_estimators
        self.subsample_scene()   # 05 row / column subsampling
        self.xgboost_scene()     # 06 second-order leaf weight
        self.prune_scene()       # 07 lambda / gamma
        self.bagging_scene()     # 08 bagging contrast
        self.trap_scene()        # 09 overfitting + early stopping
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   TREE ENSEMBLES", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("21.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Gradient Boosting & XGBoost Intuition",
                    size=46, weight=BOLD)
        if title.width > 11.0:
            title.scale_to_fit_width(11.0)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Weak trees, each fixing the last one's mistakes.",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        ox, oy, w, h = -5.9, -2.15, 5.9, 2.9

        def mx(x):
            return ox + (x + 1.05) / 2.1 * w

        def my(y):
            return oy + y / 1.2 * h

        axes = VGroup(Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
                      Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3))
        dots = VGroup(*[Dot([mx(x), my(y), 0], radius=0.065, color=BLUE)
                        for x, y in PTS])

        def mini(m, color):
            mob = VMobject()
            mob.set_points_as_corners(
                [[mx(-1.05 + 2.1 * i / 220), my(pred_at(m, -1.05 + 2.1 * i / 220)), 0]
                 for i in range(221)])
            mob.set_stroke(color=color, width=5)
            return mob

        curve = mini(0, ORANGE)
        c1 = chip("1 tree: weak", ORANGE, w=2.9).move_to([3.55, 0.35, 0])
        c2 = chip("sum: strong", GREEN, w=2.9).move_to([3.55, -0.65, 0])
        sub = txt("sequential · shallow\nresidual-fitting", size=27, color=MUTED)
        sub.move_to([3.55, -1.7, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(axes), FadeIn(dots),
                  run_time=0.7)
        self.play(Create(curve), FadeIn(c1, shift=UP * 0.12), run_time=0.9)
        self.play(Transform(curve, mini(12, GREEN)), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=1.6)
        self.say("One weak tree — hundreds fixing mistakes become strong.")
        self.wait(1.8)
        self.finish(1)
        self.clear(badge, row, hook, axes, dots, curve, c1, c2, sub)

    # -- 02 formula ---------------------------------------------------------
    def formula_scene(self):
        self.mark("02")
        head = header("THE LOOP", "Fit the residuals, again and again")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("F₀(x) = mean(y)", "start: one constant", BLUE),
            ("rᵢ = yᵢ − F(xᵢ)", "residuals = what is left", ORANGE),
            ("h fits r  →  F += η·h", "small tree,\nsmall step", GREEN),
        ]
        cards = []
        for j, (form, note, col) in enumerate(steps):
            y = 1.45 - 1.35 * j
            card = panel(7.5, 1.12).move_to([-2.15, y, 0])
            f = txt(form, size=34, color=col, weight=BOLD, font=MONO)
            f.move_to([-3.75, y, 0])
            if f.width > 4.2:
                f.scale_to_fit_width(5.4)
                f.move_to([-3.75, y, 0])
            n = txt(note, size=22, color=MUTED).move_to([0.35, y, 0])
            cards.append(VGroup(card, f, n))
        grad = panel(3.9, 3.9).move_to([4.55, 0.1, 0])
        gtxt = VGroup(
            txt("WHY “GRADIENT”?", size=22, color=YELLOW, weight=BOLD, font=MONO),
            txt("loss ½(y − F)²", size=27, weight=BOLD, font=MONO),
            txt("−∂L/∂F = y − F = r", size=24, color=GREEN, weight=BOLD, font=MONO),
            txt("residual = negative\ngradient (squared error)\nother losses: fit\n−gradient instead", size=22, color=MUTED),
        ).arrange(DOWN, buff=0.3).move_to(grad.get_center())
        for j, card in enumerate(cards):
            self.play(FadeIn(card, shift=UP * 0.15), run_time=0.7)
            if j == 0:
                self.say("Start with a constant — often just the mean.")
            elif j == 1:
                self.say("Residuals: actual minus predicted, what is left.")
            self.wait(1.1)
        self.play(FadeIn(grad), FadeIn(gtxt, shift=UP * 0.12), run_time=0.8)
        self.say("Squared error: residuals ARE the negative gradient.")
        self.wait(2.0)
        self.finish(2)
        self.clear(head, grad, gtxt, *cards)

    # -- 03 animated iterations ---------------------------------------------
    def counter(self, m):
        g = VGroup()
        t = txt(f"after {m} tree{'s' if m != 1 else ''}", size=30,
                color=YELLOW, weight=BOLD, font=MONO).move_to([3.55, 1.72, 0])
        g.add(t)
        mse = HIST[m][0]
        lab = txt("train MSE", size=23, color=MUTED, font=MONO).move_to([2.0, 0.95, 0])
        val = txt(f"{mse:.4f}", size=44, color=GREEN if m else RED,
                  weight=BOLD, font=MONO).move_to([4.35, 0.95, 0])
        g.add(lab, val)
        # log-scale bar: MSE from 0.12 down to 0.001
        frac = max(0.04, min(1.0, (math.log10(mse) + 3) / (math.log10(0.12) + 3)))
        bg = RoundedRectangle(corner_radius=0.08, width=4.6, height=0.42,
                              stroke_color=PANEL_EDGE, stroke_width=1.5,
                              fill_color=BG, fill_opacity=1).move_to([3.55, 0.15, 0])
        bw = 4.6 * frac
        bar = RoundedRectangle(corner_radius=0.08, width=bw, height=0.42,
                               stroke_width=0,
                               fill_color=RED if m == 0 else ORANGE if m < 6 else GREEN,
                               fill_opacity=0.9).move_to([3.55 - 2.3 + bw / 2, 0.15, 0])
        g.add(bg, bar, txt("log scale", size=19, color=MUTED).move_to([3.55, -0.32, 0]))
        note = {0: "flat mean: big residuals\neverywhere",
                1: "tree 1 fits residuals:\nfirst big correction",
                2: "tree 2 fits what tree 1\nstill missed",
                3: "each step smaller,\ncurve taking shape",
                6: "residual stems shrinking\ntoward the points",
                12: "sum of 12 weak trees\ntraces the pattern"}[m]
        g.add(txt(note, size=24, color=MUTED).move_to([3.55, -1.35, 0]))
        return g

    def stems(self, m):
        return VGroup(*[Line([px(x), py(pred_at(m, x)), 0], [px(x), py(y), 0],
                             color=RED, stroke_width=2.5) for x, y in PTS])

    def iterate_scene(self):
        self.mark("03")
        head = header("WATCH IT LEARN", "Residuals shrink, MSE falls (η = 0.3)")
        lpan = panel(6.0, 4.7).move_to([-3.6, 0.05, 0])
        rpan = panel(5.7, 4.7).move_to([3.55, 0.05, 0])
        lt = txt("points · prediction · residual stems", size=23,
                 color=YELLOW, weight=BOLD).move_to([-3.6, 2.12, 0])
        axes = VGroup(
            Line([PX0, PY0, 0], [PX1, PY0, 0], color=PANEL_EDGE, stroke_width=3),
            Line([PX0, PY0, 0], [PX0, PY1, 0], color=PANEL_EDGE, stroke_width=3),
            txt("x →", size=21, color=MUTED).move_to([-3.6, PY0 - 0.32, 0]),
            txt("y", size=21, color=MUTED).move_to([PX0 - 0.3, PY1 - 0.1, 0]))
        dots = VGroup(*[Dot([px(x), py(y), 0], radius=0.07, color=BLUE)
                        for x, y in PTS])
        curve = step_mobj(0, ORANGE)
        stems = self.stems(0)
        read = self.counter(0)
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(axes),
                  FadeIn(dots), run_time=0.6)
        self.play(Create(curve), FadeIn(stems), FadeIn(read), run_time=0.8)
        self.say(f"Start: flat mean, train MSE {HIST[0][0]:.3f}.", run_time=0.4)
        self.wait(0.45)
        caps = {1: "Tree 1 fits the residuals — first correction.",
                2: "Tree 2 fits what is still missed.",
                3: "Smaller steps, curve taking shape.",
                6: "Six trees: residual stems keep shrinking.",
                12: f"Twelve weak trees: MSE down to {HIST[12][0]:.4f}."}
        for m in (1, 2, 3, 6, 12):
            ncol = ORANGE if m < 6 else GREEN
            new_stems, new_read = self.stems(m), self.counter(m)
            self.play(Transform(curve, step_mobj(m, ncol)),
                      FadeTransform(stems, new_stems),
                      FadeTransform(read, new_read), run_time=1.0)
            stems, read = new_stems, new_read
            self.say(caps[m], run_time=0.4)
            self.wait(0.3)
        self.finish(3)
        self.clear(head, lpan, rpan, lt, axes, dots, curve, stems, read)

    # -- 04 eta tradeoff ------------------------------------------------------
    def eta_scene(self):
        self.mark("04")
        head = header("SHRINKAGE", "η vs n_estimators: tune them together")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        ox, oy, w, h = -5.9, -1.95, 7.3, 3.9
        lo, hi = -3.1, -0.85  # log10 MSE range

        def ex(m):
            return ox + m / 50 * w

        def ey(mse):
            return oy + (math.log10(mse) - lo) / (hi - lo) * h

        axes = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("trees →", size=21, color=MUTED).move_to([ox + w / 2, oy - 0.68, 0]),
            txt("train MSE\n(log)", size=20, color=MUTED).move_to([ox - 0.42, oy + h - 0.3, 0]))
        for m in (0, 10, 25, 50):
            axes.add(txt(str(m), size=19, color=MUTED, font=MONO)
                     .move_to([ex(m), oy - 0.32, 0]))
        self.play(FadeIn(axes), run_time=0.6)
        series = [(HIST_E1, ORANGE, "η = 1.0  fast, risky"),
                  (HIST_E03, GREEN, "η = 0.3"),
                  (HIST_E01, BLUE, "η = 0.1  slow, needs trees")]
        curves = []
        for hist, col, lab in series:
            mob = VMobject()
            mob.set_points_smoothly([[ex(m), ey(hist[m][0]), 0] for m in range(51)])
            mob.set_stroke(color=col, width=5)
            curves.append(mob)
            self.play(Create(mob), run_time=0.85)
        leg = VGroup(*[txt(lab, size=24, color=col, weight=BOLD, font=MONO)
                       for _, col, lab in series]).arrange(DOWN, buff=0.32,
                                                            aligned_edge=LEFT)
        leg.move_to([4.15, 1.25, 0])
        note = txt("same data, depth-2 trees\nsmaller η = smoother path,\nmore trees to get there\n(and usually better\nvalidation error)",
                   size=23, color=MUTED).move_to([4.15, -0.85, 0])
        self.play(FadeIn(leg, shift=UP * 0.12), FadeIn(note), run_time=0.7)
        self.say("Small eta: slower, smoother — but needs more trees.")
        self.wait(2.2)
        self.say("Halve eta, roughly double the trees. Tune together.")
        self.wait(1.6)
        self.finish(4)
        self.clear(head, axes, leg, note, *curves)

    # -- 05 subsampling -------------------------------------------------------
    def subsample_scene(self):
        self.mark("05")
        head = header("STOCHASTIC BOOSTING", "Subsample rows and columns")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)

        def grid(rows_on, cols_on):
            g = VGroup()
            for r in range(10):
                for c in range(6):
                    on = r in rows_on and c in cols_on
                    cell = RoundedRectangle(
                        corner_radius=0.05, width=0.52, height=0.34,
                        stroke_color=PANEL_EDGE, stroke_width=1.2,
                        fill_color=GREEN if on else PANEL,
                        fill_opacity=0.85 if on else 0.5)
                    cell.move_to([-4.9 + c * 0.62, 1.55 - r * 0.42, 0])
                    g.add(cell)
            g.add(txt("features →", size=20, color=MUTED).move_to([-3.35, 1.95, 0]),
                  txt("rows ↓", size=20, color=MUTED).move_to([-5.75, -0.35, 0]))
            return g

        combos = [({0, 1, 3, 4, 6, 7, 9}, {0, 1, 3, 4}, "tree 1"),
                  ({1, 2, 4, 5, 7, 8, 9}, {1, 2, 4, 5}, "tree 2"),
                  ({0, 2, 3, 5, 6, 8, 9}, {0, 2, 3, 5}, "tree 3")]
        g = grid(combos[0][0], combos[0][1])
        lab = chip(combos[0][2], GREEN, w=2.2).move_to([-3.35, -2.55, 0])
        cards = []
        for j, (title, note, col) in enumerate([
                ("subsample = 0.7", "each tree sees 70%\nof rows, drawn fresh", BLUE),
                ("colsample = 0.7", "each split considers\n70% of features", ORANGE),
                ("WHY", "decorrelates trees,\nless overfitting,\nfaster training", GREEN)]):
            y = 1.45 - 1.5 * j
            card = panel(5.5, 1.32).move_to([3.35, y, 0])
            body = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                          txt(note, size=22, color=MUTED)).arrange(
                              DOWN, buff=0.12).move_to(card.get_center())
            cards.append(VGroup(card, body))
        self.play(FadeIn(g), FadeIn(lab), run_time=0.7)
        self.say("Each tree trains on a fresh 70% of rows.")
        self.play(FadeIn(cards[0], shift=UP * 0.12), run_time=0.6)
        self.wait(1.0)
        for rows_on, cols_on, name in combos[1:]:
            ng = grid(rows_on, cols_on)
            nlab = chip(name, GREEN, w=2.2).move_to([-3.35, -2.55, 0])
            self.play(FadeTransform(g, ng), FadeTransform(lab, nlab),
                      run_time=0.9)
            g, lab = ng, nlab
            self.wait(0.7)
        self.play(FadeIn(cards[1], shift=UP * 0.12), run_time=0.6)
        self.say("And each split only considers a subset of columns.")
        self.play(FadeIn(cards[2], shift=UP * 0.12), run_time=0.6)
        self.wait(1.8)
        self.finish(5)
        self.clear(head, g, lab, *cards)

    # -- 06 XGBoost second order ---------------------------------------------
    def xgboost_scene(self):
        self.mark("06")
        head = header("XGBOOST", "Second-order: gradient + curvature")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("Obj ≈ Σ [ gᵢ·f(xᵢ) + ½·hᵢ·f(xᵢ)² ] + Ω(f)",
                      size=38, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.7, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("X G Boost approximates loss with gradient and Hessian.")
        cards = []
        for j, (title, note, col) in enumerate([
                ("gᵢ = ∂L/∂F", "gradient:\nwhich way is downhill", BLUE),
                ("hᵢ = ∂²L/∂F²", "Hessian:\nhow curved is the loss", ORANGE),
                ("Ω(f)", "complexity penalty:\nleaves + leaf weights", PURPLE)]):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 1.9).move_to([x, 0.35, 0])
            body = VGroup(txt(title, size=29, color=col, weight=BOLD, font=MONO),
                          txt(note, size=23, color=MUTED)).arrange(
                              DOWN, buff=0.2).move_to(card.get_center())
            cards.append(VGroup(card, body))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.1))
        self.wait(1.4)
        leaf = txt("optimal leaf weight   w* = −G / (H + λ)      "
                   "G = −12, H = 8, λ = 2  →  w* = 1.20",
                   size=29, color=GREEN, weight=BOLD, font=MONO)
        if leaf.width > 12.2:
            leaf.scale_to_fit_width(12.2)
        leaf.move_to([0, -1.55, 0])
        sub = txt("G, H = gradient / Hessian sums in the leaf · "
                  "λ = 0 would give 1.50 — λ shrinks it",
                  size=23, color=MUTED).move_to([0, -2.2, 0])
        self.play(FadeIn(leaf, shift=UP * 0.12), FadeIn(sub), run_time=0.7)
        self.say("Leaf weight: minus G over H plus lambda.")
        self.wait(2.0)
        self.finish(6)
        self.clear(head, formula, leaf, sub, *cards)

    # -- 07 lambda / gamma pruning -------------------------------------------
    def prune_scene(self):
        self.mark("07")
        head = header("BUILT-IN REGULARIZATION", "λ shrinks leaves, γ tolls splits")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("Gain = ½[ G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ) ] − γ",
                      size=33, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.4:
            formula.scale_to_fit_width(12.4)
        formula.move_to([0, 1.75, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("A split must earn its keep: gain minus gamma.")
        ex = txt("example: G_L=−10, H_L=4 · G_R=6, H_R=4 · λ=2   →   "
                 "gain before γ = 10.53", size=26, color=MUTED, font=MONO)
        if ex.width > 12.2:
            ex.scale_to_fit_width(12.2)
        ex.move_to([0, 1.05, 0])
        self.play(FadeIn(ex), run_time=0.6)

        def tree_card(cx, title, col, note, split):
            g = VGroup(panel(5.5, 3.1).move_to([cx, -0.85, 0]),
                       txt(title, size=27, color=col, weight=BOLD, font=MONO)
                       .move_to([cx, 0.35, 0]))
            root = Dot([cx, -0.35, 0], radius=0.14, color=INK)
            g.add(root)
            if split:
                for dx in (-1.1, 1.1):
                    g.add(Line([cx, -0.35, 0], [cx + dx, -1.15, 0],
                               color=col, stroke_width=4),
                          Dot([cx + dx, -1.15, 0], radius=0.14, color=col))
            else:
                g.add(txt("✕ split pruned", size=24, color=RED, weight=BOLD)
                      .move_to([cx, -1.15, 0]))
            g.add(txt(note, size=23, color=MUTED).move_to([cx, -1.95, 0]))
            return g

        keep = tree_card(-3.2, "γ = 2 → gain 8.53 > 0", GREEN,
                         "split pays its toll: keep", True)
        prune = tree_card(3.2, "γ = 12 → gain −1.47 < 0", RED,
                          "split too weak: prune it", False)
        self.play(FadeIn(keep, shift=UP * 0.15), run_time=0.8)
        self.say("Gamma two: the split earns more than the toll.")
        self.wait(1.2)
        self.play(FadeIn(prune, shift=UP * 0.15), run_time=0.8)
        self.say("Gamma twelve: same split, pruned. Lambda shrinks leaves.")
        self.wait(2.0)
        self.finish(7)
        self.clear(head, formula, ex, keep, prune)

    # -- 08 bagging contrast ---------------------------------------------------
    def bagging_scene(self):
        self.mark("08")
        head = header("BAGGING vs BOOSTING", "Parallel average vs sequential fix")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)

        def mini_tree(cx, cy, col, scale=1.0):
            g = VGroup(Dot([cx, cy, 0], radius=0.11 * scale, color=col))
            for dx in (-0.42, 0.42):
                g.add(Line([cx, cy, 0], [cx + dx * scale, cy - 0.55 * scale, 0],
                           color=col, stroke_width=3.5),
                      Dot([cx + dx * scale, cy - 0.55 * scale, 0],
                          radius=0.1 * scale, color=col))
            return g

        # left: bagging
        lpan = panel(5.9, 4.55).move_to([-3.3, -0.05, 0])
        lt = txt("BAGGING · random forest", size=26, color=BLUE,
                 weight=BOLD, font=MONO).move_to([-3.3, 1.85, 0])
        bag = VGroup(*[mini_tree(-5.0 + 1.7 * j, 0.95, BLUE) for j in range(3)],
                     txt("bootstrap samples · deep trees · independent",
                         size=21, color=MUTED).move_to([-3.3, 0.05, 0]),
                     txt("average  →  variance ↓", size=27, color=BLUE,
                         weight=BOLD, font=MONO).move_to([-3.3, -0.75, 0]),
                     txt("trees can train in parallel", size=23, color=MUTED)
                     .move_to([-3.3, -1.45, 0]))
        # right: boosting chain
        rpan = panel(5.9, 4.55).move_to([3.3, -0.05, 0])
        rt = txt("BOOSTING · sequential", size=26, color=GREEN,
                 weight=BOLD, font=MONO).move_to([3.3, 1.85, 0])
        chain = VGroup()
        for j in range(3):
            cx = 1.55 + 1.75 * j
            chain.add(mini_tree(cx, 0.95, GREEN, scale=0.85))
            if j < 2:
                chain.add(Arrow([cx + 0.55, 0.8, 0], [cx + 1.2, 0.8, 0],
                                color=YELLOW, stroke_width=4, buff=0.05))
        chain.add(txt("each fits predecessors' residuals · shallow",
                      size=21, color=MUTED).move_to([3.3, 0.05, 0]),
                  txt("sum  →  bias ↓", size=27, color=GREEN,
                      weight=BOLD, font=MONO).move_to([3.3, -0.75, 0]),
                  txt("sequential: errors can compound", size=23, color=ORANGE)
                  .move_to([3.3, -1.45, 0]))
        self.play(FadeIn(lpan), FadeIn(lt), FadeIn(bag, shift=UP * 0.12),
                  run_time=0.9)
        self.say("Bagging: independent deep trees, averaged — variance down.")
        self.wait(1.6)
        self.play(FadeIn(rpan), FadeIn(rt), FadeIn(chain, shift=UP * 0.12),
                  run_time=0.9)
        self.say("Boosting: sequential corrections — bias down, errors compound.")
        self.wait(2.0)
        self.finish(8)
        self.clear(head, lpan, lt, bag, rpan, rt, chain)

    # -- 09 trap: early stopping ---------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAP", "More trees ≠ better: stop early")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        ox, oy, w, h = -5.9, -1.95, 7.3, 3.9
        lo, hi = 0.0005, 0.0080  # zoomed MSE axis

        def ex(m):
            return ox + (m - 1) / 59 * w

        def ey(v):
            return oy + (v - lo) / (hi - lo) * h

        axes = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("trees →  (depth 3, η = 1.0 — aggressive)", size=21, color=MUTED)
            .move_to([ox + w / 2, oy - 0.68, 0]),
            txt("MSE\n(zoomed)", size=20, color=MUTED).move_to([ox - 0.42, oy + h - 0.3, 0]))
        for m in (1, 20, 40, 60):
            axes.add(txt(str(m), size=19, color=MUTED, font=MONO)
                     .move_to([ex(m), oy - 0.32, 0]))
        self.play(FadeIn(axes), run_time=0.6)

        def curve(idx, col):
            mob = VMobject()
            mob.set_points_smoothly(
                [[ex(m), ey(min(HIST_TRAP[m][idx], hi)), 0] for m in range(1, 61)])
            mob.set_stroke(color=col, width=5)
            return mob

        train_c, val_c = curve(0, BLUE), curve(1, ORANGE)
        self.play(Create(train_c), run_time=0.9)
        self.say("Training MSE keeps falling with every tree…")
        self.play(Create(val_c), run_time=0.9)
        best_v = HIST_TRAP[BEST_M][1]
        dash = DashedLine([ex(BEST_M), oy, 0], [ex(BEST_M), ey(best_v), 0],
                          color=GREEN, stroke_width=3, dash_length=0.1)
        dot = Dot([ex(BEST_M), ey(best_v), 0], radius=0.13, color=GREEN)
        blab = txt(f"early stop\ntree {BEST_M} · val {best_v:.4f}", size=23,
                   color=GREEN, weight=BOLD, font=MONO).move_to(
                       [ex(BEST_M) + 1.55, ey(best_v) + 0.72, 0])
        leg = VGroup(txt("— train MSE", size=24, color=BLUE, weight=BOLD, font=MONO),
                     txt("— validation MSE", size=24, color=ORANGE, weight=BOLD, font=MONO),
                     txt(f"val rises to {HIST_TRAP[60][1]:.4f}\nby tree 60", size=23,
                         color=MUTED)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        leg.move_to([4.15, 0.9, 0])
        note = txt("shallow trees + shrinkage\n+ early stopping on\nvalidation, never test",
                   size=23, color=MUTED).move_to([4.15, -1.15, 0])
        self.play(FadeIn(leg), FadeIn(dash), FadeIn(dot), FadeIn(blab), run_time=0.8)
        self.say("…but validation turns upward. Stop at its minimum.")
        self.play(FadeIn(note), run_time=0.6)
        self.wait(2.0)
        self.finish(9)
        self.clear(head, axes, train_c, val_c, dash, dot, blab, leg, note)

    # -- 10 recap ---------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Sequential fixes, carefully shrunk")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("FIT RESIDUALS", "shallow trees,\none after another", ORANGE),
            ("SHRINK + SAMPLE", "η, row/column\nsubsampling", BLUE),
            ("REGULARIZE + STOP", "λ, γ, early stopping\non validation", GREEN),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            body = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                          txt(note, size=24, color=MUTED)).arrange(
                              DOWN, buff=0.3).move_to(card.get_center())
            if body.width > 3.55:
                body.scale_to_fit_width(3.55)
                body.move_to(card.get_center())
            cards.append(VGroup(card, body))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Fit residuals, shrink, subsample, regularize, stop early.")
        self.wait(2.4)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Halve η — what happens to the trees you need, and why?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: halve the learning rate — trees needed?")
        end = txt("Gradient Boosting & XGBoost — 21 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.4)
        self.wait(0.2)
