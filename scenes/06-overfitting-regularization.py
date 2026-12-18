"""
ML Interview 50, #6: Overfitting, Underfitting & Regularization (L1 vs L2).

Draft:  manim -qm 06-overfitting-regularization.py OverfittingRegularizationVideo
Final:  manim -qh --frame_rate 30 06-overfitting-regularization.py OverfittingRegularizationVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: points are an original toy dataset around y=0.55+0.36*sin(2.6x)
with fixed noise. "Under" is the least-squares line through those points;
"good" is the true smooth curve; "over" adds a narrow Gaussian bump per
residual so it chases every point. Train MSE is computed against the points;
validation MSE is the dense-grid mean squared distance to the true curve
plus the noise variance (0.07^2). Ridge bars use w=w0/(1+lambda) and lasso
bars use soft-thresholding sign(w)*max(|w|-lambda,0) -- both exact for an
orthonormal design. Constraint contours are schematic.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    Ellipse, FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Polygon,
    RoundedRectangle, Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [11.34, 10.95, 13.77, 12.51, 13.57, 12.45, 11.38, 13.49, 13.41, 12.08]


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


# ---- toy data and fits ----------------------------------------------------
PTS = [(-0.92, 0.307), (-0.789, 0.326), (-0.657, 0.279), (-0.526, 0.162),
       (-0.394, 0.221), (-0.263, 0.286), (-0.131, 0.469), (0.0, 0.546),
       (0.131, 0.723), (0.263, 0.648), (0.394, 0.967), (0.526, 0.896),
       (0.657, 0.954), (0.789, 0.860), (0.92, 0.769)]
NOISE_VAR = 0.07 ** 2


def true_f(x):
    return 0.55 + 0.36 * math.sin(2.6 * x)


_n = len(PTS); _sx = sum(p[0] for p in PTS); _sy = sum(p[1] for p in PTS)
_sxx = sum(p[0] ** 2 for p in PTS); _sxy = sum(p[0] * p[1] for p in PTS)
_SLOPE = (_n * _sxy - _sx * _sy) / (_n * _sxx - _sx ** 2)
_INTER = (_sy - _SLOPE * _sx) / _n


def under_f(x):
    return _INTER + _SLOPE * x


def over_f(x):
    return true_f(x) + sum(
        (y - true_f(px)) * math.exp(-((x - px) / 0.09) ** 2) for px, y in PTS)


FITS = {"under": under_f, "good": true_f, "over": over_f}


def train_mse(f):
    return sum((f(x) - y) ** 2 for x, y in PTS) / len(PTS)


def val_mse(f):
    n = 400
    return (sum((f(-1 + 2 * i / n) - true_f(-1 + 2 * i / n)) ** 2
                for i in range(n + 1)) / (n + 1) + NOISE_VAR)


# plot geometry
PX0, PX1, PY0, PY1 = -6.15, -1.05, -1.75, 1.85


def px(x):
    return PX0 + (x + 1) / 2 * (PX1 - PX0)


def py(y):
    return PY0 + y / 1.05 * (PY1 - PY0)


def curve_mobj(f, color, width=5):
    m = VMobject()
    m.set_points_smoothly([[px(-1 + 2 * i / 140), py(f(-1 + 2 * i / 140)), 0]
                           for i in range(141)])
    m.set_stroke(color=color, width=width)
    return m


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


class OverfittingRegularizationVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()
        self.fit_scenes()       # 02 under, 03 over, 04 diagnose
        self.formula_scene()    # 05
        self.lambda_scene()     # 06
        self.geometry_scene()   # 07 L2 vs L1 shapes
        self.lasso_scene()      # 08 weights hitting zero
        self.trap_scene()       # 09
        self.recap_scene()      # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   MODEL COMPLEXITY", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("6.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Overfitting, Underfitting & Regularization",
                    size=46, weight=BOLD)
        if title.width > 11.0:
            title.scale_to_fit_width(11.0)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Train error ≈ 0, test error terrible — brilliant, or memorizing?",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        # mini plot: smooth truth vs wiggly fit
        ox, oy, w, h = -5.6, -2.15, 5.6, 2.9
        axes = VGroup(Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
                      Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3))

        def mini(f, color, width=5):
            m = VMobject()
            m.set_points_smoothly(
                [[ox + (i / 140) * w, oy + f(-1 + 2 * i / 140) / 1.05 * h, 0]
                 for i in range(141)])
            m.set_stroke(color=color, width=width)
            return m

        dots = VGroup(*[Dot([ox + (x + 1) / 2 * w, oy + y / 1.05 * h, 0],
                            radius=0.07, color=BLUE) for x, y in PTS])
        smooth = mini(true_f, GREEN)
        wiggly = mini(over_f, RED)
        c1 = chip("train ≈ 0", GREEN, w=2.3, h=0.72, size=30).move_to([3.4, 0.35, 0])
        c2 = chip("test = bad", RED, w=2.3, h=0.72, size=30).move_to([3.4, -0.65, 0])
        sub = txt("L1 vs L2 — which restraint,\nand how much?", size=27, color=MUTED)
        sub.move_to([3.4, -1.65, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(axes), FadeIn(dots), run_time=0.7)
        self.play(Create(smooth), run_time=0.9)
        self.play(Transform(smooth, wiggly), run_time=1.3)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.7)
        self.say("Brilliant model — or just memorizing the training data?")
        self.wait(2.0)
        self.finish(1)
        self.clear(badge, row, hook, axes, dots, smooth, c1, c2, sub)

    # -- shared fit stage ---------------------------------------------------
    def readout(self, key, title, color, note):
        f = FITS[key]
        g = VGroup()
        t = txt(title, size=31, color=color, weight=BOLD, font=MONO)
        t.move_to([3.55, 1.72, 0])
        g.add(t)
        for j, (lab, val, col) in enumerate(
                [("train MSE", train_mse(f), BLUE),
                 ("val MSE", val_mse(f), ORANGE)]):
            y = 0.95 - j * 0.95
            name = txt(lab, size=23, color=MUTED, font=MONO)
            name.move_to([1.75, y, 0])
            bg = RoundedRectangle(corner_radius=0.08, width=2.3, height=0.42,
                                  stroke_color=PANEL_EDGE, stroke_width=1.5,
                                  fill_color=BG, fill_opacity=1)
            bg.move_to([3.80, y, 0])
            bw = max(0.06, min(2.3, val * 135))
            bar = RoundedRectangle(corner_radius=0.08, width=bw, height=0.42,
                                   stroke_width=0, fill_color=col, fill_opacity=0.9)
            bar.move_to([3.80 - 1.15 + bw / 2, y, 0])
            num = txt(f"{val:.3f}", size=24, color=col, weight=BOLD, font=MONO)
            num.move_to([5.65, y, 0])
            g.add(name, bg, bar, num)
        n = txt(note, size=24, color=MUTED)
        if n.width > 5.2:
            n.scale_to_fit_width(5.2)
        n.move_to([3.55, -1.35, 0])
        g.add(n)
        return g

    def fit_scenes(self):
        # 02 underfit
        self.mark("02")
        head = header("TOO SIMPLE", "Underfitting: the line cannot bend")
        lpan = panel(6.0, 4.7).move_to([-3.6, 0.05, 0])
        rpan = panel(5.7, 4.7).move_to([3.55, 0.05, 0])
        lt = txt("training points + fit", size=24, color=YELLOW, weight=BOLD)
        lt.move_to([-4.7, 2.12, 0])
        axes = VGroup(
            Line([PX0, PY0, 0], [PX1, PY0, 0], color=PANEL_EDGE, stroke_width=3),
            Line([PX0, PY0, 0], [PX0, PY1, 0], color=PANEL_EDGE, stroke_width=3),
            txt("x →", size=21, color=MUTED).move_to([-3.6, PY0 - 0.32, 0]),
            txt("y", size=21, color=MUTED).move_to([PX0 - 0.3, PY1 - 0.1, 0]))
        dots = VGroup(*[Dot([px(x), py(y), 0], radius=0.075, color=BLUE)
                        for x, y in PTS])
        truth = curve_mobj(true_f, GREEN, width=3)
        truth.set_stroke(opacity=0.45)
        tlab = txt("real pattern", size=21, color=GREEN)
        tlab.move_to([px(-0.52), py(0.94), 0])
        fit = curve_mobj(under_f, ORANGE)
        read = self.readout("under", "UNDERFIT", ORANGE,
                            "high bias · too little capacity\nmisses train AND new data")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(axes), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.05, run_time=0.9))
        self.play(Create(truth), FadeIn(tlab), run_time=0.9)
        self.say("The real pattern bends — a straight line cannot follow it.")
        self.play(Create(fit), FadeIn(read, shift=UP * 0.12), run_time=1.1)
        self.say("Underfitting: high error everywhere. Too little capacity.")
        self.wait(2.4)
        self.finish(2)

        # 03 good briefly, then overfit morph
        self.mark("03")
        head2 = header("TOO FLEXIBLE", "Overfitting: chasing every noisy point")
        self.play(FadeTransform(head, head2), run_time=0.6)
        head = head2
        good = curve_mobj(true_f, GREEN)
        read_g = self.readout("good", "JUST RIGHT", GREEN,
                              "captures the pattern,\nignores the noise")
        self.play(Transform(fit, good), FadeTransform(read, read_g), run_time=1.6)
        read = read_g
        self.say("A smooth fit captures the pattern and ignores noise.")
        self.wait(1.4)
        over = curve_mobj(over_f, RED)
        read_o = self.readout("over", "OVERFIT", RED,
                              "train error ≈ 0, but wild\nswings between points")
        self.play(Transform(fit, over), FadeTransform(read, read_o), run_time=2.0)
        read = read_o
        self.say("Too flexible: it memorizes noise, swings between points.")
        self.wait(2.2)
        self.finish(3)

        # 04 diagnose by the gap
        self.mark("04")
        head3 = header("DIAGNOSE", "Read the train–validation gap")
        rules = VGroup(
            txt("both errors high", size=26, color=ORANGE, weight=BOLD, font=MONO),
            txt("→ underfit: more capacity,\n   better features", size=24, color=MUTED),
            txt("train low, val high", size=26, color=RED, weight=BOLD, font=MONO),
            txt("→ overfit: more data, simplify,\n   or regularize", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT)
        if rules.width > 5.1:
            rules.scale_to_fit_width(5.1)
        rules.move_to([3.55, 0.15, 0])
        self.play(FadeTransform(head, head3), FadeTransform(read, rules), run_time=0.8)
        head, read = head3, rules
        self.say("Both high: underfit. Big gap: overfit. That is the diagnosis.")
        self.wait(3.2)
        good2 = curve_mobj(true_f, GREEN)
        self.play(Transform(fit, good2), run_time=1.8)
        self.say("Fix overfitting by restraining complexity — regularization.")
        self.wait(1.6)
        self.finish(4)
        self.clear(head, lpan, rpan, lt, axes, dots, truth, tlab, fit, read)

    # -- 05 formula ---------------------------------------------------------
    def formula_scene(self):
        self.mark("05")
        head = header("REGULARIZATION", "Pay a price for large weights")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("minimize   Loss(data)  +  λ · Penalty(w)",
                      size=42, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.55, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("Loss plus lambda times a penalty on the weights.")
        cards = []
        for j, (name, form, note, col) in enumerate([
                ("L2 · RIDGE", "λ · Σ wᵢ²", "squared weights", BLUE),
                ("L1 · LASSO", "λ · Σ |wᵢ|", "absolute weights", ORANGE)]):
            x = -3.2 + 6.4 * j
            card = panel(5.6, 2.1).move_to([x, -0.35, 0])
            g = VGroup(txt(name, size=28, color=col, weight=BOLD, font=MONO),
                       txt(form, size=36, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            g.arrange(DOWN, buff=0.2).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.3, run_time=1.1))
        dial = VGroup(
            txt("λ = 0: no restraint", size=24, color=GREEN, font=MONO),
            txt("λ large: simpler, smoother", size=24, color=RED, font=MONO),
        ).arrange(RIGHT, buff=1.1).move_to([0, -2.15, 0])
        self.play(FadeIn(dial, shift=UP * 0.12), run_time=0.6)
        self.say("Lambda is the dial: zero is free, large is simple.")
        self.wait(2.6)
        self.finish(5)
        self.clear(head, formula, dial, *cards)

    # -- weight bars --------------------------------------------------------
    def weight_bars(self, weights, labels, color, cx=0.0, top=1.55, scale=1.55):
        g = VGroup()
        zero = DashedLine([cx, top + 0.45, 0], [cx, top - 0.72 * len(weights), 0],
                          color=PANEL_EDGE, stroke_width=2, dash_length=0.09)
        g.add(zero)
        for j, (w, lab) in enumerate(zip(weights, labels)):
            y = top - 0.72 * j
            name = txt(lab, size=23, color=MUTED, font=MONO)
            name.move_to([cx - 3.35, y, 0])
            bw = max(0.03, abs(w) * scale)
            bar = RoundedRectangle(corner_radius=0.07, width=bw, height=0.44,
                                   stroke_width=0,
                                   fill_color=color if abs(w) > 1e-9 else PANEL_EDGE,
                                   fill_opacity=0.92)
            bar.move_to([cx + (bw / 2 if w >= 0 else -bw / 2), y, 0])
            val = txt(f"{w:+.2f}" if abs(w) > 1e-9 else "0.00", size=23,
                      color=YELLOW if abs(w) <= 1e-9 else INK,
                      weight=BOLD, font=MONO)
            val.move_to([cx + 3.35, y, 0])
            g.add(name, bar, val)
        return g

    def slider(self, frac, lam_text):
        x0, x1, y = -4.2, 4.2, -2.25
        track = Line([x0, y, 0], [x1, y, 0], color=PANEL_EDGE, stroke_width=6)
        fill = Line([x0, y, 0], [x0 + frac * (x1 - x0), y, 0],
                    color=YELLOW, stroke_width=6)
        knob = Dot([x0 + frac * (x1 - x0), y, 0], radius=0.17, color=YELLOW)
        ring = Dot([x0 + frac * (x1 - x0), y, 0], radius=0.27, color=YELLOW,
                   fill_opacity=0, stroke_width=3)
        lab = txt(lam_text, size=27, color=YELLOW, weight=BOLD, font=MONO)
        lab.move_to([0, y + 0.52, 0])
        lo = txt("λ = 0", size=21, color=MUTED, font=MONO).move_to([x0, y - 0.42, 0])
        hi = txt("λ large", size=21, color=MUTED, font=MONO).move_to([x1, y - 0.42, 0])
        return VGroup(track, fill, ring, knob, lab, lo, hi)

    # -- 06 lambda slider ---------------------------------------------------
    def lambda_scene(self):
        self.mark("06")
        head = header("THE DIAL", "Turn λ up, watch the weights shrink")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        w0 = [2.40, -1.80, 1.20, -0.70, 0.45]
        labels = ["w1", "w2", "w3", "w4", "w5"]
        bars = self.weight_bars(w0, labels, BLUE)
        sld = self.slider(0.0, "λ = 0")
        self.play(FadeIn(bars, shift=UP * 0.12), FadeIn(sld), run_time=0.8)
        self.say("No penalty yet: weights are as large as they like.")
        self.wait(1.2)
        steps = [(0.5, "a little shrinkage often generalizes better"),
                 (1.5, "weights keep shrinking toward zero"),
                 (6.0, "too much lambda — back to underfitting")]
        for lam, cap in steps:
            ws = [w / (1 + lam) for w in w0]  # ridge, orthonormal design
            nb = self.weight_bars(ws, labels, BLUE)
            ns = self.slider(min(1.0, lam / 6.0), f"λ = {lam:g}")
            self.play(FadeTransform(bars, nb), FadeTransform(sld, ns), run_time=1.7)
            bars, sld = nb, ns
            self.say(cap + ".")
            self.wait(0.9)
        self.finish(6)
        self.clear(head, bars, sld)

    # -- 07 constraint geometry ---------------------------------------------
    def constraint_panel(self, cx, kind, color, title, note):
        g = VGroup(panel(5.7, 4.55).move_to([cx, -0.05, 0]))
        t = txt(title, size=28, color=color, weight=BOLD, font=MONO)
        t.move_to([cx, 1.88, 0])
        g.add(t)
        ox, oy = cx - 0.55, -0.55
        g.add(Line([ox - 1.9, oy, 0], [ox + 2.15, oy, 0], color=PANEL_EDGE, stroke_width=2.5),
              Line([ox, oy - 1.55, 0], [ox, oy + 1.95, 0], color=PANEL_EDGE, stroke_width=2.5),
              txt("w1", size=21, color=MUTED, font=MONO).move_to([ox + 2.3, oy, 0]),
              txt("w2", size=21, color=MUTED, font=MONO).move_to([ox - 0.35, oy + 1.95, 0]))
        # loss contours around the unregularized optimum
        ccx, ccy = ox + 1.55, oy + 1.05
        for rw, rh in [(0.5, 0.34), (0.95, 0.64), (1.4, 0.95)]:
            e = Ellipse(width=2 * rw, height=2 * rh, color=MUTED, stroke_width=2)
            e.set_stroke(opacity=0.55).move_to([ccx, ccy, 0])
            g.add(e)
        g.add(Dot([ccx, ccy, 0], radius=0.08, color=MUTED),
              txt("unregularized\n optimum", size=19, color=MUTED).move_to(
                  [ccx + 0.85, ccy + 0.38, 0]))
        if kind == "L2":
            shape = Circle(radius=1.28, color=color, stroke_width=5)
            shape.set_fill(color=color, opacity=0.13).move_to([ox, oy, 0])
            sol = (ox + 1.04, oy + 0.75)
        else:
            r = 1.62
            shape = Polygon([ox + r, oy, 0], [ox, oy + r, 0], [ox - r, oy, 0],
                            [ox, oy - r, 0], color=color, stroke_width=5)
            shape.set_fill(color=color, opacity=0.13)
            sol = (ox + r, oy)
        g.add(shape, Dot([sol[0], sol[1], 0], radius=0.12, color=YELLOW),
              txt("solution", size=21, color=YELLOW, weight=BOLD).move_to(
                  [sol[0] - 0.05, sol[1] - 0.45, 0]))
        n = txt(note, size=22, color=MUTED)
        if n.width > 5.2:
            n.scale_to_fit_width(5.2)
        n.move_to([cx, -2.02, 0])
        g.add(n)
        return g

    def geometry_scene(self):
        self.mark("07")
        head = header("L2 vs L1 GEOMETRY", "Circle versus diamond")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        left = self.constraint_panel(
            -3.25, "L2", BLUE, "L2 · RIDGE  Σ wᵢ²",
            "round constraint: solution sits\nanywhere — rarely exactly zero")
        self.play(FadeIn(left, shift=UP * 0.15), run_time=0.9)
        self.say("L2 is a circle: weights shrink smoothly, rarely to zero.")
        self.wait(2.6)
        right = self.constraint_panel(
            3.25, "L1", ORANGE, "L1 · LASSO  Σ |wᵢ|",
            "diamond corners sit on the axes:\nw2 = 0 exactly — sparsity")
        self.play(FadeIn(right, shift=UP * 0.15), run_time=0.9)
        self.say("L1 is a diamond: corners on the axes give exact zeros.")
        corr = txt("correlated features?  L2 shares the weight · L1 tends to pick one",
                   size=24, color=YELLOW, weight=BOLD)
        if corr.width > 12.2:
            corr.scale_to_fit_width(12.2)
        corr.move_to([0, -2.72, 0])
        self.play(FadeIn(corr, shift=UP * 0.12), run_time=0.6)
        self.wait(2.2)
        self.finish(7)
        self.clear(head, left, right, corr)

    # -- 08 lasso soft-thresholding -----------------------------------------
    def lasso_scene(self):
        self.mark("08")
        head = header("L1 IN ACTION", "Soft-thresholding: weights hit zero")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        w0 = [2.40, -1.80, 1.20, -0.70, 0.45]
        labels = ["w1", "w2", "w3", "w4", "w5"]
        bars = self.weight_bars(w0, labels, ORANGE)
        sld = self.slider(0.0, "λ = 0")
        self.play(FadeIn(bars, shift=UP * 0.12), FadeIn(sld), run_time=0.8)
        self.say("Same weights, now with the L1 penalty.")
        self.wait(1.0)
        steps = [(0.5, "small weights are pushed all the way to zero"),
                 (1.0, "another feature is switched off entirely"),
                 (1.6, "only the strongest weights survive: feature selection")]
        for lam, cap in steps:
            ws = [math.copysign(max(abs(w) - lam, 0.0), w) for w in w0]
            nb = self.weight_bars(ws, labels, ORANGE)
            ns = self.slider(lam / 2.0, f"λ = {lam:g}")
            self.play(FadeTransform(bars, nb), FadeTransform(sld, ns), run_time=1.7)
            bars, sld = nb, ns
            self.say(cap + ".")
            self.wait(0.9)
        self.finish(8)
        self.clear(head, bars, sld)

    # -- 09 traps -----------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAPS", "Regularization is not magic")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        traps = [
            ("1 · SCALE FIRST", "penalty punishes units,\nnot importance", ORANGE),
            ("2 · TUNE λ HONESTLY", "validation / cross-val,\nnever the test set", BLUE),
            ("3 · LEAKAGE STAYS", "no penalty fixes a\nleaked future feature", RED),
        ]
        cards = []
        for j, (title, note, col) in enumerate(traps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.9).move_to([x, 0.55, 0])
            g = VGroup(txt(title, size=25, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.35).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Trap 1: scale features first — units are not importance.")
        self.wait(2.2)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Trap 2: tune lambda on validation, never on test.")
        self.wait(2.2)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.say("Trap 3: regularization cannot fix data leakage.")
        self.wait(2.0)
        self.finish(9)
        self.clear(head, *cards)

    # -- 10 recap -----------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Miss, memorize, or pay for complexity")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("UNDERFIT", "too simple:\nhigh bias", ORANGE),
            ("OVERFIT", "too flexible:\nmemorizes noise", RED),
            ("REGULARIZE", "λ prices weights\nL1 sparse · L2 smooth", GREEN),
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
        self.say("Underfit misses, overfit memorizes, lambda restrains.")
        self.wait(2.8)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("1,000 features, 200 rows — L1, L2, or both (elastic net)? Why?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: 1,000 features, 200 rows — L1, L2, or both?")
        end = txt("Overfitting & Regularization — 6 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
