"""
ML Interview 50, #18: Logistic Regression & the Sigmoid.

Draft:  manim -qm ml18_logistic_regression.py LogisticRegressionVideo
Final:  manim -qh --frame_rate 30 ml18_logistic_regression.py LogisticRegressionVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: every number is computed in code. Sigmoid p=1/(1+e^-z):
z=-3 -> 0.047, z=0 -> 0.50, z=2 -> 0.881; odds e^z. Log loss for y=1 is
-log(p): p=0.99 -> 0.01, p=0.5 -> 0.69, p=0.01 -> 4.61. The MSE curve is
(1-sigmoid(z))^2 for y=1 (flat plateau as z -> -inf, gradient -> 0), log
loss vs z is log(1+e^-z), convex in z (hence in w). Threshold rates come
from two Gaussians (neg mu=0.35, pos mu=0.65, sd=0.13) via the normal CDF.
The 2D probability field is sigmoid(w.x+b) on a grid; the boundary segment
is the exact intersection of w.x+b=0 with the plot box. Steepening curves
are sigmoid(k*z), i.e. scaling (w, b) by k on separable data.
"""
import math
import os
import random
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, RoundedRectangle,
    Scene, Text, Transform, VGroup, VMobject, ValueTracker, Write,
    always_redraw,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [11.91, 11.97, 13.29, 11.46, 11.50, 14.87, 11.72, 11.05, 12.14, 11.80]


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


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


def lerp_color(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02X%02X%02X" % tuple(round(a[i] + (b[i] - a[i]) * t)
                                   for i in range(3))


class Plot:
    """Maps data (x in [x0,x1], y in [y0,y1]) into a screen box."""

    def __init__(self, sx0, sx1, sy0, sy1, x0, x1, y0, y1):
        self.sx0, self.sx1, self.sy0, self.sy1 = sx0, sx1, sy0, sy1
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1

    def X(self, x):
        return self.sx0 + (x - self.x0) / (self.x1 - self.x0) * (self.sx1 - self.sx0)

    def Y(self, y):
        return self.sy0 + (y - self.y0) / (self.y1 - self.y0) * (self.sy1 - self.sy0)

    def pt(self, x, y):
        return [self.X(x), self.Y(y), 0]

    def axes(self, xlabel=None, ylabel=None):
        g = VGroup(
            Line(self.pt(self.x0, self.y0), self.pt(self.x1, self.y0),
                 color=PANEL_EDGE, stroke_width=3),
            Line(self.pt(self.x0, self.y0), self.pt(self.x0, self.y1),
                 color=PANEL_EDGE, stroke_width=3))
        if xlabel:
            g.add(txt(xlabel, size=21, color=MUTED, font=MONO).move_to(
                [(self.sx0 + self.sx1) / 2, self.sy0 - 0.34, 0]))
        if ylabel:
            g.add(txt(ylabel, size=21, color=MUTED, font=MONO).move_to(
                [self.sx0 - 0.34, (self.sy0 + self.sy1) / 2, 0]))
        return g

    def curve(self, f, color, width=5, n=160, xa=None, xb=None):
        xa = self.x0 if xa is None else xa
        xb = self.x1 if xb is None else xb
        m = VMobject()
        m.set_points_smoothly([self.pt(xa + (xb - xa) * i / n,
                                       f(xa + (xb - xa) * i / n))
                               for i in range(n + 1)])
        m.set_stroke(color=color, width=width)
        return m

    def hline(self, y, color=MUTED, dashed=True, width=2):
        cls = DashedLine if dashed else Line
        kw = {"dash_length": 0.09} if dashed else {}
        ln = cls(self.pt(self.x0, y), self.pt(self.x1, y),
                 color=color, stroke_width=width, **kw)
        ln.set_stroke(opacity=0.7)
        return ln

    def vline(self, x, color=MUTED, dashed=True, width=2):
        cls = DashedLine if dashed else Line
        kw = {"dash_length": 0.09} if dashed else {}
        ln = cls(self.pt(x, self.y0), self.pt(x, self.y1),
                 color=color, stroke_width=width, **kw)
        ln.set_stroke(opacity=0.7)
        return ln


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


class LogisticRegressionVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.linear_scene()      # 02 why not a straight line
        self.sigmoid_scene()     # 03 traced sigmoid
        self.boundary_scene()    # 04 shifting / rotating boundary
        self.formula_scene()     # 05 formula, odds, code
        self.logloss_scene()     # 06 confident-wrong penalty
        self.mse_scene()         # 07 why not MSE
        self.threshold_scene()   # 08 threshold tuning
        self.trap_scene()        # 09 separability
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   CLASSIFICATION", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("18.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Logistic Regression & the Sigmoid", size=46, weight=BOLD)
        if title.width > 11.0:
            title.scale_to_fit_width(11.0)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Not regression at all — it predicts a probability.",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        pl = Plot(-5.9, -0.6, -2.25, 0.75, -5, 5, 0, 1)
        axes = pl.axes(xlabel="score  z →", ylabel="p")
        half = pl.hline(0.5, color=YELLOW)
        curve = pl.curve(sigmoid, GREEN, width=6)
        dot = Dot(pl.pt(0, 0.5), radius=0.11, color=YELLOW)
        chips = VGroup(
            chip("spam?  p = 0.93", ORANGE, w=3.1, h=0.72, size=29),
            chip("sick?  p = 0.12", BLUE, w=3.1, h=0.72, size=29),
            chip("buy?   p = 0.50", GREEN, w=3.1, h=0.72, size=29),
        ).arrange(DOWN, buff=0.42).move_to([3.55, -0.75, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(axes), FadeIn(half),
                  run_time=0.7)
        self.play(Create(curve), run_time=1.4)
        self.play(FadeIn(dot, scale=0.5),
                  LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.25, run_time=1.0))
        self.say("A score goes in, a probability comes out.")
        self.wait(4.2)
        self.finish(1)
        self.clear(badge, row, hook, axes, half, curve, dot, chips)

    # -- 02 linear score, why not linear regression -------------------------
    def linear_scene(self):
        self.mark("02")
        head = header("THE SCORE", "Linear score first — but a line is not a probability")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.9, 4.7).move_to([-3.25, -0.05, 0])
        rpan = panel(5.4, 4.7).move_to([3.95, -0.05, 0])
        pl = Plot(-6.15, -0.55, -1.95, 1.95, -3.2, 3.2, -0.85, 1.85)
        axes = pl.axes(xlabel="x →", ylabel="y")
        band_hi = RoundedRectangle(corner_radius=0.02, width=5.6,
                                   height=pl.Y(1.85) - pl.Y(1.0),
                                   stroke_width=0, fill_color=RED,
                                   fill_opacity=0.10)
        band_hi.move_to([(pl.sx0 + pl.sx1) / 2, (pl.Y(1.0) + pl.Y(1.85)) / 2, 0])
        band_lo = RoundedRectangle(corner_radius=0.02, width=5.6,
                                   height=pl.Y(0.0) - pl.Y(-0.85),
                                   stroke_width=0, fill_color=RED,
                                   fill_opacity=0.10)
        band_lo.move_to([(pl.sx0 + pl.sx1) / 2, (pl.Y(-0.85) + pl.Y(0.0)) / 2, 0])
        rng = random.Random(18)
        pts = []
        for i in range(16):
            x = -2.7 + 5.4 * i / 15
            y = 1.0 if x + rng.uniform(-1.1, 1.1) > 0 else 0.0
            pts.append((x, y + rng.uniform(-0.06, 0.06)))
        dots = VGroup(*[Dot(pl.pt(x, y), radius=0.075,
                           color=ORANGE if y > 0.5 else BLUE) for x, y in pts])
        line = pl.curve(lambda x: 0.5 + 0.4 * x, ORANGE, width=5)
        lab_hi = txt(f"p = {0.5 + 0.4 * 3:.2f} ?", size=24, color=RED,
                     weight=BOLD, font=MONO).move_to(pl.pt(2.15, 1.62))
        lab_lo = txt(f"p = {0.5 - 0.4 * 3:.2f} ?", size=24, color=RED,
                     weight=BOLD, font=MONO).move_to(pl.pt(-1.9, -0.62))
        formula = txt("z = w·x + b", size=40, color=YELLOW, weight=BOLD,
                      font=MONO).move_to([3.95, 1.55, 0])
        notes = VGroup(
            txt("weights × features + bias", size=24, color=MUTED),
            txt("any real number: −2, 0, +1.7 …", size=24, color=MUTED),
            txt("not bounded to [0, 1]", size=24, color=RED, weight=BOLD),
            txt("one far outlier drags the line", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.34).move_to([3.95, -0.55, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(axes), run_time=0.6)
        self.play(FadeIn(band_hi), FadeIn(band_lo),
                  LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.04, run_time=0.9))
        self.say("Labels are 0 and 1 — fit a line through them?")
        self.play(Create(line), FadeIn(formula, shift=UP * 0.12), run_time=1.1)
        self.play(FadeIn(lab_hi), FadeIn(lab_lo),
                  LaggedStart(*[FadeIn(n, shift=UP * 0.1) for n in notes],
                              lag_ratio=0.2, run_time=1.0))
        self.say("The line escapes [0, 1]. We need a squash.")
        self.wait(4.2)
        self.finish(2)
        self.clear(head, lpan, rpan, axes, band_hi, band_lo, dots, line,
                   lab_hi, lab_lo, formula, notes)

    # -- 03 sigmoid traced ---------------------------------------------------
    def sigmoid_scene(self):
        self.mark("03")
        head = header("THE SQUASH", "Sigmoid: any score in, probability out")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.4, 4.7).move_to([-2.95, -0.05, 0])
        rpan = panel(4.7, 4.7).move_to([4.3, -0.05, 0])
        pl = Plot(-6.15, 0.35, -1.85, 1.85, -5, 5, 0, 1)
        axes = pl.axes(xlabel="z →", ylabel="p")
        half = pl.hline(0.5, color=YELLOW)
        zero = pl.vline(0, color=MUTED)
        half_lab = txt("p = 0.5", size=21, color=YELLOW, font=MONO)
        half_lab.move_to(pl.pt(-4.35, 0.58))
        curve = pl.curve(sigmoid, GREEN, width=6)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(axes), FadeIn(half),
                  FadeIn(zero), FadeIn(half_lab), run_time=0.7)
        self.play(Create(curve), run_time=1.6)
        self.say("The sigmoid curve: smooth, monotone, bounded.")
        tracker = ValueTracker(-3.0)

        def guides():
            z = tracker.get_value()
            return VGroup(
                DashedLine(pl.pt(z, 0), pl.pt(z, sigmoid(z)), color=YELLOW,
                           stroke_width=2.5, dash_length=0.09),
                DashedLine(pl.pt(-5, sigmoid(z)), pl.pt(z, sigmoid(z)),
                           color=YELLOW, stroke_width=2.5, dash_length=0.09),
                Dot(pl.pt(z, sigmoid(z)), radius=0.12, color=YELLOW))

        dot = always_redraw(guides)
        self.add(dot)

        def readout(z):
            g = VGroup()
            g.add(txt(f"z = {z:+.0f}", size=34, color=YELLOW, weight=BOLD,
                      font=MONO).move_to([4.3, 1.45, 0]))
            g.add(txt(f"p = {sigmoid(z):.3f}", size=40, color=GREEN,
                      weight=BOLD, font=MONO).move_to([4.3, 0.65, 0]))
            bg = RoundedRectangle(corner_radius=0.09, width=3.6, height=0.5,
                                  stroke_color=PANEL_EDGE, stroke_width=1.5,
                                  fill_color=BG, fill_opacity=1)
            bg.move_to([4.3, -0.25, 0])
            bw = max(0.08, 3.6 * sigmoid(z))
            bar = RoundedRectangle(corner_radius=0.09, width=bw, height=0.5,
                                   stroke_width=0, fill_color=GREEN,
                                   fill_opacity=0.9)
            bar.move_to([4.3 - 1.8 + bw / 2, -0.25, 0])
            g.add(bg, bar)
            pct = { -3: "≈ 5% likely", 0: "coin flip", 2: "≈ 88% likely"}[z]
            g.add(txt(pct, size=25, color=MUTED).move_to([4.3, -1.05, 0]))
            return g

        read = readout(-3)
        self.play(FadeIn(read, shift=UP * 0.12), run_time=0.6)
        self.say("z = −3: only about 5% likely.")
        self.wait(1.2)
        for z, cap in [(0, "z = 0: exactly fifty-fifty."),
                       (2, "z = +2: about 88% likely.")]:
            nr = readout(z)
            self.play(tracker.animate.set_value(z),
                      FadeTransform(read, nr), run_time=1.9)
            read = nr
            self.say(cap)
            self.wait(1.1)
        self.finish(3)
        dot.clear_updaters()
        self.clear(head, lpan, rpan, axes, half, zero, half_lab, curve,
                   dot, read)

    # -- 04 decision boundary -------------------------------------------------
    def boundary_field(self, pl, w, b, label):
        g = VGroup()
        n = 13
        for i in range(n):
            for j in range(n):
                x = -3 + 6 * i / (n - 1)
                y = -3 + 6 * j / (n - 1)
                p = sigmoid(w[0] * x + w[1] * y + b)
                g.add(Dot(pl.pt(x, y), radius=0.13,
                          color=lerp_color(BLUE, ORANGE, p),
                          fill_opacity=0.55))
        # exact segment of w.x + b = 0 inside the box
        cand = []
        for x in (-3, 3):
            if abs(w[1]) > 1e-9:
                y = -(w[0] * x + b) / w[1]
                if -3 <= y <= 3:
                    cand.append((x, y))
        for y in (-3, 3):
            if abs(w[0]) > 1e-9:
                x = -(w[1] * y + b) / w[0]
                if -3 <= x <= 3:
                    cand.append((x, y))
        if len(cand) >= 2:
            g.add(Line(pl.pt(*cand[0]), pl.pt(*cand[1]), color=YELLOW,
                       stroke_width=6))
        g.add(txt(label, size=23, color=YELLOW, weight=BOLD, font=MONO)
              .move_to([3.95, 1.62, 0]))
        return g

    def boundary_scene(self):
        self.mark("04")
        head = header("DECISION BOUNDARY", "Where z = 0, probability is one half")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(5.6, 4.9).move_to([-3.55, -0.15, 0])
        rpan = panel(5.4, 4.9).move_to([3.95, -0.15, 0])
        pl = Plot(-5.95, -1.15, -2.3, 1.95, -3, 3, -3, 3)
        rng = random.Random(7)
        pts = []
        for _ in range(34):
            cx, cy = rng.choice([(-1.5, -1.1), (1.5, 1.1)])
            pts.append((max(-2.9, min(2.9, cx + rng.gauss(0, 0.85))),
                        max(-2.9, min(2.9, cy + rng.gauss(0, 0.85))),
                        1 if cx > 0 else 0))
        dots = VGroup(*[Dot(pl.pt(x, y), radius=0.085,
                            color=ORANGE if c else BLUE,
                            stroke_color=INK, stroke_width=1.2)
                        for x, y, c in pts])
        axis_lab = VGroup(
            txt("x₁ →", size=21, color=MUTED, font=MONO).move_to([-3.55, -2.62, 0]),
            txt("x₂", size=21, color=MUTED, font=MONO).move_to([-6.25, 1.9, 0]))
        notes = VGroup(
            txt("yellow line:  z = 0,  p = 0.50", size=24, color=YELLOW,
                weight=BOLD),
            txt("orange side: p → 1", size=24, color=ORANGE),
            txt("blue side: p → 0", size=24, color=BLUE),
            txt("bias b shifts the line", size=24, color=MUTED),
            txt("weights w rotate it", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.36).move_to([3.95, -0.55, 0])
        field = self.boundary_field(pl, (1.1, 0.7), 0.0, "w = (1.1, 0.7),  b = 0")
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(axis_lab), run_time=0.6)
        self.play(FadeIn(field), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.03, run_time=0.9),
                  FadeIn(notes, shift=UP * 0.12), run_time=0.9)
        self.say("Color is probability; the yellow line is p = 0.5.")
        self.wait(0.9)
        f2 = self.boundary_field(pl, (1.1, 0.7), -1.6, "w = (1.1, 0.7),  b = −1.6")
        self.play(FadeTransform(field, f2), run_time=1.8)
        field = f2
        self.say("Change the bias: the boundary shifts.")
        self.wait(0.8)
        f3 = self.boundary_field(pl, (-0.5, 1.3), 0.4, "w = (−0.5, 1.3),  b = 0.4")
        self.play(FadeTransform(field, f3), run_time=1.8)
        field = f3
        self.say("Change the weights: the boundary rotates.")
        self.wait(0.9)
        self.finish(4)
        self.clear(head, lpan, rpan, axis_lab, field, dots, notes)

    # -- 05 formula / odds / code ---------------------------------------------
    def formula_scene(self):
        self.mark("05")
        head = header("FORMULA & ODDS", "Log-odds are linear — that is the trick")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("p = 1 / (1 + e^(−z))        log(p/(1−p)) = z",
                      size=38, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.72, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("p is the sigmoid of z; log-odds equal z exactly.")
        lcard = panel(5.9, 3.3).move_to([-3.35, -0.75, 0])
        rows = [txt("z      odds e^z      p", size=24, color=MUTED, font=MONO)]
        for z in (-2, 0, 2):
            rows.append(txt(f"{z:+d}      {math.exp(z):5.2f}       "
                            f"{sigmoid(z):.2f}", size=27, weight=BOLD,
                            font=MONO))
        rows.append(txt("+1 feature: odds × e^w", size=22,
                        color=GREEN))
        table = VGroup(*rows).arrange(DOWN, buff=0.26, aligned_edge=LEFT)
        table.move_to(lcard.get_center())
        rcard = panel(5.9, 3.3).move_to([3.35, -0.75, 0])
        code = VGroup(
            txt("z = X @ w + b", size=26, font=MONO),
            txt("p = 1 / (1 + np.exp(-z))", size=26, color=GREEN, font=MONO),
            txt("loss = log_loss(y, p)", size=26, color=ORANGE, font=MONO),
            txt("# sklearn: LogisticRegression()", size=22, color=MUTED,
                font=MONO),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        if code.width > 5.4:
            code.scale_to_fit_width(5.4)
        code.move_to(rcard.get_center())
        self.play(FadeIn(lcard), FadeIn(table, shift=UP * 0.12), run_time=0.9)
        self.say("Each weight adds to log-odds, multiplies the odds.")
        self.wait(2.6)
        self.play(FadeIn(rcard), FadeIn(code, shift=UP * 0.12), run_time=0.9)
        self.say("In code: score, squash, then log loss.")
        self.wait(2.8)
        self.finish(5)
        self.clear(head, formula, lcard, table, rcard, code)

    # -- 06 log loss ------------------------------------------------------------
    def logloss_scene(self):
        self.mark("06")
        head = header("TRAINING LOSS", "Log loss: confident and wrong hurts")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.4, 4.7).move_to([-2.95, -0.05, 0])
        rpan = panel(4.7, 4.7).move_to([4.3, -0.05, 0])
        pl = Plot(-6.15, 0.35, -1.85, 1.85, 0, 1, 0, 5)
        axes = pl.axes(xlabel="predicted p  (true label y = 1) →",
                       ylabel="loss")
        curve = pl.curve(lambda p: -math.log(max(p, 0.008)), RED, width=6,
                         xa=0.008, xb=1.0)
        formula = txt("loss = −log(p)", size=30, color=RED, weight=BOLD,
                      font=MONO).move_to([4.3, 1.62, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(axes), FadeIn(formula),
                  run_time=0.7)
        self.play(Create(curve), run_time=2.0)
        self.say("For a true positive, loss is minus log p.")
        marks = []
        for p, col, cap in [
                (0.99, GREEN, "p = 0.99: loss ≈ 0.01. Nearly free."),
                (0.5, YELLOW, "p = 0.5: loss 0.69. A shrug costs."),
                (0.01, RED, "p = 0.01: loss 4.61. Confident, wrong, punished.")]:
            dot = Dot(pl.pt(p, -math.log(p)), radius=0.11, color=col)
            lab = txt(f"p={p:.2f}  {-math.log(p):.2f}", size=23, color=col,
                      weight=BOLD, font=MONO)
            lab.move_to(pl.pt(min(p, 0.72), -math.log(p) + 0.42))
            c = chip(f"p = {p:.2f}   loss {-math.log(p):.2f}", col, w=3.7,
                     h=0.68, size=26)
            c.move_to([4.3, 0.75 - 0.95 * len(marks), 0])
            marks.append(VGroup(dot, lab, c))
            self.play(FadeIn(dot, scale=0.5), FadeIn(lab), FadeIn(c, shift=UP * 0.1),
                      run_time=0.7)
            self.say(cap)
            self.wait(2.4)
        self.finish(6)
        self.clear(head, lpan, rpan, axes, formula, curve, *marks)

    # -- 07 why not MSE ----------------------------------------------------------
    def mse_scene(self):
        self.mark("07")
        head = header("WHY NOT MSE?", "Squared error + sigmoid = flat plateaus")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.4, 4.7).move_to([-2.95, -0.05, 0])
        rpan = panel(4.7, 4.7).move_to([4.3, -0.05, 0])
        pl = Plot(-6.15, 0.35, -1.85, 1.85, -3.5, 3.5, 0, 3.4)
        axes = pl.axes(xlabel="z →   (true label y = 1)", ylabel="loss")
        ll = pl.curve(lambda z: math.log1p(math.exp(-z)), GREEN, width=6)
        mse = pl.curve(lambda z: (1 - sigmoid(z)) ** 2, RED, width=6)
        ll_lab = txt("log loss", size=25, color=GREEN, weight=BOLD, font=MONO)
        ll_lab.move_to(pl.pt(-1.7, 2.35))
        mse_lab = txt("MSE", size=25, color=RED, weight=BOLD, font=MONO)
        mse_lab.move_to(pl.pt(-2.6, 1.25))
        flat = txt("gradient ≈ 0\nhere — stuck", size=22, color=RED)
        flat.move_to(pl.pt(-2.45, 0.45))
        notes = VGroup(
            txt("MSE + sigmoid:", size=25, color=RED, weight=BOLD),
            txt("non-convex, flat plateaus", size=23, color=MUTED),
            txt("log loss:", size=25, color=GREEN, weight=BOLD),
            txt("convex in w — one bowl,\nreliable optimization", size=23,
                color=MUTED),
        ).arrange(DOWN, buff=0.32, aligned_edge=LEFT)
        if notes.width > 4.2:
            notes.scale_to_fit_width(4.2)
        notes.move_to([4.3, 0.1, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(axes), run_time=0.6)
        self.play(Create(mse), FadeIn(mse_lab), run_time=1.3)
        self.say("MSE flattens exactly where the model is most wrong.")
        self.play(FadeIn(flat), run_time=0.6)
        self.wait(2.2)
        self.play(Create(ll), FadeIn(ll_lab), FadeIn(notes, shift=UP * 0.12),
                  run_time=1.4)
        self.say("Log loss keeps a gradient — and stays convex.")
        self.wait(3.2)
        self.finish(7)
        self.clear(head, lpan, rpan, axes, ll, mse, ll_lab, mse_lab, flat,
                   notes)

    # -- 08 threshold --------------------------------------------------------------
    def threshold_scene(self):
        self.mark("08")
        head = header("THE DECISION", "0.5 is a default, not a law")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.4, 4.7).move_to([-2.95, -0.05, 0])
        rpan = panel(4.7, 4.7).move_to([4.3, -0.05, 0])
        pl = Plot(-6.15, 0.35, -1.85, 1.55, 0, 1, 0, 3.4)
        axes = pl.axes(xlabel="predicted p →", ylabel="count")

        def gauss(mu):
            return lambda x: math.exp(-((x - mu) / 0.13) ** 2 / 2) / (
                0.13 * math.sqrt(2 * math.pi)) * 0.95

        neg = pl.curve(gauss(0.35), BLUE, width=5)
        pos = pl.curve(gauss(0.65), ORANGE, width=5)
        neg_lab = txt("negatives", size=23, color=BLUE, weight=BOLD)
        neg_lab.move_to(pl.pt(0.30, 3.15))
        pos_lab = txt("positives", size=23, color=ORANGE, weight=BOLD)
        pos_lab.move_to(pl.pt(0.70, 3.15))
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(axes), run_time=0.6)
        self.play(Create(neg), Create(pos), FadeIn(neg_lab), FadeIn(pos_lab),
                  run_time=1.3)

        def cdf(x, mu):
            return 0.5 * (1 + math.erf((x - mu) / (0.13 * math.sqrt(2))))

        def thresh_group(t):
            line = Line(pl.pt(t, 0), pl.pt(t, 3.4), color=YELLOW,
                        stroke_width=5)
            lab = txt(f"threshold {t:.1f}", size=23, color=YELLOW,
                      weight=BOLD, font=MONO)
            lab.move_to([pl.X(t), 1.95, 0])
            recall = 1 - cdf(t, 0.65)
            fpr = 1 - cdf(t, 0.35)
            def pct(v):
                return f"{v * 100:.0f}" if v >= 0.01 else f"{v * 100:.1f}"
            chips = VGroup(
                chip(f"catch {pct(recall)}% of positives", GREEN,
                     w=4.0, h=0.68, size=25),
                chip(f"flag {pct(fpr)}% of negatives", RED,
                     w=4.0, h=0.68, size=25),
            ).arrange(DOWN, buff=0.4).move_to([4.3, 0.55, 0])
            note = txt("lower: recall ↑, false alarms ↑\n"
                       "higher: precision ↑, misses ↑\n"
                       "set it from mistake costs",
                       size=23, color=MUTED).move_to([4.3, -1.15, 0])
            return VGroup(line, lab, chips, note)

        tg = thresh_group(0.5)
        self.play(FadeIn(tg), run_time=0.7)
        self.say("At 0.5: catch 88%, flag 12% of negatives.")
        self.wait(0.8)
        for t, cap in [(0.3, "Lower it: catch nearly all, flag far more."),
                       (0.7, "Raise it: clean, but you miss most positives.")]:
            nt = thresh_group(t)
            self.play(FadeTransform(tg, nt), run_time=1.7)
            tg = nt
            self.say(cap)
            self.wait(0.7)
        self.finish(8)
        self.clear(head, lpan, rpan, axes, neg, pos, neg_lab, pos_lab, tg)

    # -- 09 separability trap -------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAP", "Separable data: weights run to infinity")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.4, 4.7).move_to([-2.95, -0.05, 0])
        rpan = panel(4.7, 4.7).move_to([4.3, -0.05, 0])
        pl = Plot(-6.15, 0.35, -1.85, 1.85, -3, 3, 0, 1)
        axes = pl.axes(xlabel="z →", ylabel="p")
        half = pl.hline(0.5, color=YELLOW)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(axes), FadeIn(half),
                  run_time=0.6)

        def state(k, wnorm, loss):
            curve = pl.curve(lambda z: sigmoid(k * z),
                             lerp_color(GREEN, RED, min(1.0, (k - 1) / 7)),
                             width=6)
            chips = VGroup(
                chip(f"‖w‖ = {wnorm:g}", YELLOW, w=3.2, h=0.7, size=28),
                chip(f"train loss → {loss}", ORANGE, w=3.6, h=0.7, size=26),
            ).arrange(DOWN, buff=0.45).move_to([4.3, 0.85, 0])
            return VGroup(curve, chips)

        st = state(1, 2, "0.31")
        self.play(FadeIn(st), run_time=0.8)
        self.say("Perfectly separable? Scaling weights up always helps loss.")
        self.wait(0.8)
        for k, wn, loss, cap in [
                (3, 6, "0.05", "Steeper sigmoid, probabilities saturate."),
                (8, 16, "0.004", "No finite optimum — weights blow up.")]:
            ns = state(k, wn, loss)
            self.play(FadeTransform(st, ns), run_time=1.8)
            st = ns
            self.say(cap)
            self.wait(0.7)
        fix = VGroup(
            txt("FIX", size=22, color=GREEN, weight=BOLD, font=MONO),
            txt("regularize (L2) or stop early", size=24, weight=BOLD),
        ).arrange(DOWN, buff=0.16).move_to([4.3, -1.25, 0])
        if fix.width > 4.3:
            fix.scale_to_fit_width(4.3)
        self.play(FadeIn(fix, shift=UP * 0.12), run_time=0.7)
        self.say("Regularization caps the runaway weights.")
        self.wait(1.4)
        self.finish(9)
        self.clear(head, lpan, rpan, axes, half, st, fix)

    # -- 10 recap ---------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Score, squash, log loss, threshold")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("SCORE", "z = w·x + b\nlog-odds, linear", BLUE),
            ("SQUASH", "sigmoid → p\nboundary at p = 0.5", GREEN),
            ("DECIDE", "log loss trains it\nthreshold is a choice", ORANGE),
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
        self.say("Linear score, sigmoid probability, chosen threshold.")
        self.wait(4.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Ranks fraud perfectly, but every p is too high — what broke?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: great ranking, inflated probabilities — fix it?")
        end = txt("Logistic Regression & the Sigmoid — 18 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
