"""
ML Interview 50, #17: Linear Regression & Least Squares.

Draft:  manim -qm ml17_linear_regression.py LinearRegressionVideo
Final:  manim -qh --frame_rate 30 ml17_linear_regression.py LinearRegressionVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: 12 original toy points, y = 1.2 + 0.75x + fixed noise. The fitted
slope/intercept, residuals, SSE, SST and R^2 are all computed in code below
(slope 0.754, intercept 1.20, SSE 4.12, R^2 0.952). The outlier scene adds
one point at (12, 2.0) and refits exactly (slope 0.51, intercept 2.26); its
residual against the clean line is -8.25, squared 68.0. Residual squares are
drawn with side proportional to |residual|, so their areas are proportional
to the squared errors. Multicollinearity coefficients (+8.2 / -7.4) are an
illustrative near-duplicate-feature example, labelled as such on screen.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Polygon, RoundedRectangle,
    Scene, Text, Transform, VGroup, VMobject, ValueTracker, Write, always_redraw,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [11.0, 11.25, 10.85, 10.8, 9.6, 11.0, 10.75, 12.0, 12.4, 11.5]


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


# ---- toy data and exact least-squares fit ---------------------------------
XS = list(range(1, 13))
NOISE = [-0.6, 0.5, -0.3, 0.8, -0.7, 0.2, 0.9, -0.5, 0.4, -0.8, 0.6, -0.2]
PTS = [(x, round(1.2 + 0.75 * x + n, 2)) for x, n in zip(XS, NOISE)]


def fit(pts):
    n = len(pts)
    sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
    sxx = sum(p[0] ** 2 for p in pts); sxy = sum(p[0] * p[1] for p in pts)
    w = (n * sxy - sx * sy) / (n * sxx - sx ** 2)
    return w, (sy - w * sx) / n


W, B = fit(PTS)
SSE = sum((y - (W * x + B)) ** 2 for x, y in PTS)
YMEAN = sum(y for _, y in PTS) / len(PTS)
SST = sum((y - YMEAN) ** 2 for _, y in PTS)
R2 = 1 - SSE / SST
OUTLIER = (12, 2.0)
W_OUT, B_OUT = fit(PTS + [OUTLIER])
OUT_RES = OUTLIER[1] - (W * OUTLIER[0] + B)


def sse_at(w, b):
    return sum((y - (w * x + b)) ** 2 for x, y in PTS)


# plot geometry: x in [0,13], y in [0,12]
PX0, PX1, PY0, PY1 = -6.05, -1.15, -1.85, 1.95


def px(x):
    return PX0 + x / 13 * (PX1 - PX0)


def py(y):
    return PY0 + y / 12 * (PY1 - PY0)


def fit_line(w, b, color=ORANGE, width=5):
    return Line([px(0), py(b), 0], [px(13), py(w * 13 + b), 0],
                color=color, stroke_width=width)


def residuals(w, b, color=YELLOW, width=3.5, opacity=0.95):
    g = VGroup()
    for x, y in PTS:
        seg = Line([px(x), py(w * x + b), 0], [px(x), py(y), 0],
                   color=color, stroke_width=width)
        seg.set_stroke(opacity=opacity)
        g.add(seg)
    return g


def error_squares(w, b):
    """Square per point, side proportional to |residual| (area ~ r^2)."""
    g = VGroup()
    for x, y in PTS:
        r = y - (w * x + b)
        side = min(0.62, abs(r) * (PY1 - PY0) / 12 * 0.85)
        if side < 0.02:
            continue
        x0, y0 = px(x), py(y)
        sq = Polygon([x0, y0, 0], [x0 + side, y0, 0],
                     [x0 + side, y0 - side if r > 0 else y0 + side, 0],
                     [x0, y0 - side if r > 0 else y0 + side, 0],
                     color=ORANGE, stroke_width=2)
        sq.set_fill(color=ORANGE, opacity=0.30)
        g.add(sq)
    return g


def axes_group():
    return VGroup(
        Line([PX0, PY0, 0], [PX1, PY0, 0], color=PANEL_EDGE, stroke_width=3),
        Line([PX0, PY0, 0], [PX0, PY1, 0], color=PANEL_EDGE, stroke_width=3),
        txt("x →", size=21, color=MUTED).move_to([(PX0 + PX1) / 2, PY0 - 0.32, 0]),
        txt("y", size=21, color=MUTED).move_to([PX0 - 0.3, PY1 - 0.1, 0]))


def dots_group(pts=PTS, color=BLUE, radius=0.075):
    return VGroup(*[Dot([px(x), py(y), 0], radius=radius, color=color)
                    for x, y in pts])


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


class LinearRegressionVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()      # 01
        self.stage_scenes()     # 02 model, 03 residuals, 04 squares, 05 search
        self.solve_scene()      # 06 closed form vs gradient descent
        self.r2_scene()         # 07
        self.assumptions_scene()  # 08
        self.trap_scene()       # 09 outlier + multicollinearity
        self.recap_scene()      # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   MODELS", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("17.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Linear Regression & Least Squares", size=46, weight=BOLD)
        if title.width > 11.0:
            title.scale_to_fit_width(11.0)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("One line, twelve points — which line is “best”, and by what rule?",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        ox, oy, wdt, hgt = -5.9, -2.15, 5.9, 2.9

        def mx(x):
            return ox + x / 13 * wdt

        def my(y):
            return oy + y / 12 * hgt

        axes = VGroup(Line([ox, oy, 0], [ox + wdt, oy, 0], color=PANEL_EDGE, stroke_width=3),
                      Line([ox, oy, 0], [ox, oy + hgt, 0], color=PANEL_EDGE, stroke_width=3))
        dots = VGroup(*[Dot([mx(x), my(y), 0], radius=0.07, color=BLUE)
                        for x, y in PTS])
        wt, bt = ValueTracker(0.05), ValueTracker(5.2)
        line = always_redraw(lambda: Line(
            [mx(0), my(bt.get_value()), 0],
            [mx(13), my(wt.get_value() * 13 + bt.get_value()), 0],
            color=ORANGE, stroke_width=5))
        c1 = chip("best = ?", YELLOW, w=2.5, h=0.72, size=30).move_to([3.6, 0.35, 0])
        c2 = chip("min Σ residual²", GREEN, w=3.4, h=0.72, size=28).move_to([3.6, -0.65, 0])
        sub = txt("derive it, don’t just\ncall the library", size=27, color=MUTED)
        sub.move_to([3.6, -1.7, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(FadeIn(row, shift=UP * 0.15), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(axes), FadeIn(dots), run_time=0.7)
        self.add(line)
        self.play(wt.animate.set_value(W), bt.animate.set_value(B), run_time=2.6)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.7)
        self.say("Which line is best — and best by what rule?")
        self.wait(3.2)
        self.finish(1)
        line.clear_updaters()
        self.remove(line)
        self.clear(badge, row, hook, axes, dots, c1, c2, sub)

    # -- 02-05 shared stage ---------------------------------------------------
    def stage_scenes(self):
        # 02 the model
        self.mark("02")
        head = header("THE MODEL", "A line: slope and intercept")
        lpan = panel(6.0, 4.7).move_to([-3.6, 0.05, 0])
        rpan = panel(5.7, 4.7).move_to([3.55, 0.05, 0])
        lt = txt("twelve points, one line", size=24, color=YELLOW, weight=BOLD)
        lt.move_to([-4.55, 2.12, 0])
        axes = axes_group()
        dots = dots_group()
        line = fit_line(W, B)
        formula = txt("ŷ = w·x + b", size=44, color=YELLOW, weight=BOLD, font=MONO)
        formula.move_to([3.55, 1.55, 0])
        wchip = chip(f"w = {W:.2f}", ORANGE, w=2.2, h=0.66, size=27).move_to([2.35, 0.62, 0])
        bchip = chip(f"b = {B:.2f}", BLUE, w=2.2, h=0.66, size=27).move_to([4.85, 0.62, 0])
        note = txt("slope w: y gained per unit x\nintercept b: prediction at x = 0",
                   size=24, color=MUTED).move_to([3.55, -0.45, 0])
        # rise/run triangle between x=4 and x=8 on the line
        tri = VGroup(
            Line([px(4), py(W * 4 + B), 0], [px(8), py(W * 4 + B), 0],
                 color=GREEN, stroke_width=3.5),
            Line([px(8), py(W * 4 + B), 0], [px(8), py(W * 8 + B), 0],
                 color=GREEN, stroke_width=3.5),
            txt("Δx", size=20, color=GREEN, font=MONO).move_to(
                [(px(4) + px(8)) / 2, py(W * 4 + B) - 0.28, 0]),
            txt("w·Δx", size=20, color=GREEN, font=MONO).move_to(
                [px(8) + 0.48, py(W * 6 + B), 0]))
        idot = Dot([px(0), py(B), 0], radius=0.11, color=BLUE)
        ilab = txt("b", size=24, color=BLUE, weight=BOLD, font=MONO)
        ilab.move_to([px(0) + 0.32, py(B) + 0.3, 0])
        right = VGroup(formula, wchip, bchip, note)
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(axes), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.05, run_time=0.9))
        self.play(Create(line), FadeIn(formula, shift=UP * 0.12), run_time=1.0)
        self.say("Prediction equals slope times x, plus intercept.")
        self.wait(1.0)
        self.play(Create(tri), FadeIn(wchip, shift=UP * 0.1), run_time=0.8)
        self.say(f"Slope w = {W:.2f}: each extra unit of x adds that much y.")
        self.play(FadeIn(idot, scale=0.5), FadeIn(ilab), FadeIn(bchip, shift=UP * 0.1),
                  FadeIn(note), run_time=0.8)
        self.say(f"Intercept b = {B:.2f}: the prediction when x is zero.")
        self.wait(2.6)
        self.finish(2)

        # 03 residuals
        self.mark("03")
        head2 = header("RESIDUALS", "The vertical gap to the line")
        res = residuals(W, B)
        rtitle = txt("residual  r = y − ŷ", size=34, color=YELLOW,
                     weight=BOLD, font=MONO).move_to([3.55, 1.55, 0])
        pos = chip("above: r > 0", GREEN, w=2.9, h=0.64, size=25).move_to([3.55, 0.68, 0])
        neg = chip("below: r < 0", RED, w=2.9, h=0.64, size=25).move_to([3.55, -0.18, 0])
        rnote = txt("vertical, because we predict y —\nnot the shortest distance",
                    size=24, color=MUTED).move_to([3.55, -1.25, 0])
        right2 = VGroup(rtitle, pos, neg, rnote)
        self.play(FadeTransform(head, head2), FadeOut(tri), FadeOut(idot),
                  FadeOut(ilab), FadeTransform(right, right2), run_time=0.8)
        head, right = head2, right2
        self.play(LaggedStart(*[Create(s) for s in res], lag_ratio=0.06, run_time=1.4))
        self.say("Each point gets a vertical gap: its residual.")
        self.wait(3.0)
        self.say("Above the line positive, below it negative.")
        self.wait(3.2)
        self.finish(3)

        # 04 square and sum
        self.mark("04")
        head3 = header("LEAST SQUARES", "Square every residual, then add")
        squares = error_squares(W, B)
        stitle = txt("SSE = Σ (y − ŷ)²", size=36, color=YELLOW,
                     weight=BOLD, font=MONO).move_to([3.55, 1.55, 0])
        counter = chip(f"SSE = {SSE:.2f}", ORANGE, w=3.1, h=0.74, size=30)
        counter.move_to([3.55, 0.62, 0])
        cmp_note = VGroup(
            txt("r = 0.5  →  r² = 0.25", size=25, color=GREEN, font=MONO),
            txt("r = 2.0  →  r² = 4.00", size=25, color=RED, font=MONO),
            txt("4× the miss, 16× the price", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.28).move_to([3.55, -0.95, 0])
        right3 = VGroup(stitle, counter, cmp_note)
        self.play(FadeTransform(head, head3), FadeTransform(right, right3), run_time=0.8)
        head, right = head3, right3
        self.play(LaggedStart(*[FadeIn(s, scale=0.4) for s in squares],
                              lag_ratio=0.06, run_time=1.6))
        self.say("Square each residual: the squares are the price of missing.")
        self.wait(2.8)
        self.say("Big misses cost far more — and the score is smooth.")
        self.wait(3.2)
        self.finish(4)

        # 05 animated search: rotate/slide, residuals shrink, SSE counter
        self.mark("05")
        head4 = header("THE SEARCH", "Rotate, slide, watch SSE shrink")
        self.play(FadeTransform(head, head4), run_time=0.6)
        head = head4
        wt, bt = ValueTracker(W), ValueTracker(B)
        dyn = always_redraw(lambda: VGroup(
            error_squares(wt.get_value(), bt.get_value()),
            residuals(wt.get_value(), bt.get_value()),
            fit_line(wt.get_value(), bt.get_value())))
        # LaggedStart added submobjects individually: remove each
        self.remove(line, *res, *squares)
        self.add(dyn)
        self.bring_to_front(dots)

        def counter_at(w, b, color=ORANGE):
            c = chip(f"SSE = {sse_at(w, b):.2f}", color, w=3.1, h=0.74, size=30)
            c.move_to([3.55, 0.62, 0])
            return c

        steps = [
            (0.10, 5.00, "Start with a bad guess: SSE is huge.", ORANGE),
            (0.45, 3.20, "Rotate and slide toward the points…", ORANGE),
            (W, B, "Residuals shrink. This is the bottom.", GREEN),
            (1.05, 0.20, "Overshoot — SSE climbs again.", RED),
            (W, B, f"Best line: w = {W:.2f}, b = {B:.2f}, SSE = {SSE:.2f}.", GREEN),
        ]
        for w2, b2, cap, col in steps:
            nc = counter_at(w2, b2, col)
            self.play(wt.animate.set_value(w2), bt.animate.set_value(b2),
                      FadeTransform(counter, nc), run_time=1.05)
            counter = nc
            self.say(cap, run_time=0.35)
            self.wait(0.2)
        self.finish(5)
        dyn.clear_updaters()
        self.remove(dyn)
        self.clear(head, lpan, rpan, lt, axes, dots, stitle, counter, cmp_note)

    # -- 06 closed form vs gradient descent -----------------------------------
    def solve_scene(self):
        self.mark("06")
        head = header("SOLVING IT", "Exact formula, or step downhill")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("NORMAL EQUATION", "θ = (XᵀX)⁻¹ Xᵀy",
             "exact, one shot\ngreat when features are few", BLUE),
            ("GRADIENT DESCENT", "θ ← θ − η·∇SSE",
             "iterative steps downhill\nscales to huge / streaming data", ORANGE),
        ]
        for j, (name, form, note, col) in enumerate(specs):
            x = -3.2 + 6.4 * j
            card = panel(5.6, 2.5).move_to([x, 0.85, 0])
            g = VGroup(txt(name, size=26, color=col, weight=BOLD, font=MONO),
                       txt(form, size=34, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            g.arrange(DOWN, buff=0.24).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("The normal equation solves least squares exactly.")
        self.wait(2.0)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("Gradient descent steps downhill until SSE bottoms out.")
        # mini bowl with descending dots under the GD card
        ox, oy = 2.05, -2.15
        bowl_pts = [[ox + 0.16 * i, oy + 0.11 * (i - 10) ** 2 / 10, 0]
                    for i in range(21)]
        bowl = VMobject()
        bowl.set_points_smoothly(bowl_pts)
        bowl.set_stroke(color=GREEN, width=4)
        steps_dots = VGroup(*[Dot(bowl_pts[i], radius=0.09, color=YELLOW)
                              for i in (0, 3, 6, 8, 10)])
        code = txt("theta = np.linalg.lstsq(X, y, rcond=None)[0]",
                   size=22, color=GREEN, font=MONO)
        if code.width > 5.9:
            code.scale_to_fit_width(5.9)
        code.move_to([-3.25, -1.55, 0])
        code_note = txt("in practice: one library call —\nknow what it solves",
                        size=22, color=MUTED).move_to([-3.25, -2.25, 0])
        self.play(Create(bowl), FadeIn(code, shift=UP * 0.1),
                  FadeIn(code_note), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(d, scale=0.4) for d in steps_dots],
                              lag_ratio=0.35, run_time=1.2))
        self.say("Small data: exact. Huge data: descend.")
        self.wait(1.8)
        self.finish(6)
        self.clear(head, bowl, steps_dots, code, code_note, *cards)

    # -- 07 R^2 ----------------------------------------------------------------
    def r2_scene(self):
        self.mark("07")
        head = header("HOW GOOD?", "R²: beating the mean, by how much?")
        lpan = panel(6.0, 4.7).move_to([-3.6, 0.05, 0])
        rpan = panel(5.7, 4.7).move_to([3.55, 0.05, 0])
        lt = txt("mean vs fitted line", size=24, color=YELLOW, weight=BOLD)
        lt.move_to([-4.55, 2.12, 0])
        axes = axes_group()
        dots = dots_group()
        mean_line = DashedLine([px(0), py(YMEAN), 0], [px(13), py(YMEAN), 0],
                               color=MUTED, stroke_width=3.5)
        mean_res = VGroup()
        for x, y in PTS:
            s = Line([px(x), py(YMEAN), 0], [px(x), py(y), 0],
                     color=MUTED, stroke_width=2.5)
            s.set_stroke(opacity=0.55)
            mean_res.add(s)
        mean_lab = txt(f"mean ȳ = {YMEAN:.2f}", size=22, color=MUTED, font=MONO)
        mean_lab.move_to([px(10.6), py(YMEAN) + 0.34, 0])
        line = fit_line(W, B)
        res = residuals(W, B)
        formula = txt("R² = 1 − SSE / SST", size=36, color=YELLOW,
                      weight=BOLD, font=MONO).move_to([3.55, 1.6, 0])
        bars = VGroup()
        for j, (lab, val, col) in enumerate(
                [("SST (mean)", SST, MUTED), ("SSE (line)", SSE, ORANGE)]):
            y = 0.78 - j * 0.82
            name = txt(lab, size=22, color=MUTED, font=MONO)
            name.move_to([1.95, y, 0])
            bw = max(0.08, val / SST * 2.0)
            bar = RoundedRectangle(corner_radius=0.07, width=bw, height=0.4,
                                   stroke_width=0, fill_color=col, fill_opacity=0.9)
            bar.move_to([3.35 + bw / 2, y, 0])
            num = txt(f"{val:.1f}", size=21, color=col, weight=BOLD, font=MONO)
            num.move_to([5.95, y, 0])
            bars.add(name, bar, num)
        big = chip(f"R² = {R2:.2f}", GREEN, w=2.9, h=0.8, size=34)
        big.move_to([3.55, -1.05, 0])
        warn = txt("not accuracy · can go negative\non new data", size=22, color=MUTED)
        warn.move_to([3.55, -1.85, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(axes),
                  FadeIn(dots), run_time=0.6)
        self.play(Create(mean_line), FadeIn(mean_lab),
                  LaggedStart(*[Create(s) for s in mean_res],
                              lag_ratio=0.04, run_time=1.0))
        self.say("Baseline: ignore x, just predict the mean.")
        self.wait(1.8)
        self.play(Create(line), LaggedStart(*[Create(s) for s in res],
                                            lag_ratio=0.04, run_time=1.1),
                  FadeIn(formula, shift=UP * 0.12), FadeIn(bars), run_time=1.1)
        self.say("The line's squared errors are a sliver of the mean's.")
        self.play(FadeIn(big, scale=0.85), FadeIn(warn), run_time=0.7)
        self.say(f"R squared {R2:.2f}: most of the variance explained.")
        self.wait(2.0)
        self.finish(7)
        self.clear(head, lpan, rpan, lt, axes, dots, mean_line, mean_res,
                   mean_lab, line, res, formula, bars, big, warn)

    # -- 08 assumptions ---------------------------------------------------------
    def assumptions_scene(self):
        self.mark("08")
        head = header("FINE PRINT", "Three assumptions to say out loud")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)

        def mini(cx, title, sub, draw):
            card = panel(3.85, 3.6).move_to([cx, 0.15, 0])
            t = txt(title, size=24, color=YELLOW, weight=BOLD, font=MONO)
            t.move_to([cx, 1.55, 0])
            s = txt(sub, size=21, color=MUTED)
            if s.width > 3.5:
                s.scale_to_fit_width(3.5)
            s.move_to([cx, -1.28, 0])
            ox, oy = cx - 1.45, -0.85
            ax = VGroup(
                Line([ox, oy, 0], [ox + 2.9, oy, 0], color=PANEL_EDGE, stroke_width=2.5),
                Line([ox, oy, 0], [ox, oy + 1.95, 0], color=PANEL_EDGE, stroke_width=2.5))
            return VGroup(card, t, s, ax, draw(ox, oy))

        def draw_curve(ox, oy):
            pts = [(ox + 0.29 * i, oy + 0.16 * i + 0.028 * (i - 5) ** 2, 0)
                   for i in range(11)]
            g = VGroup(Line([ox, oy + 0.25, 0], [ox + 2.9, oy + 1.85, 0],
                            color=ORANGE, stroke_width=4))
            g.add(*[Dot(p, radius=0.065, color=BLUE) for p in pts])
            g.add(txt("curve ≠ line", size=20, color=RED, weight=BOLD)
                  .move_to([ox + 1.45, oy + 2.02, 0]))
            return g

        def draw_fan(ox, oy):
            g = VGroup(Line([ox, oy + 0.35, 0], [ox + 2.9, oy + 1.45, 0],
                            color=ORANGE, stroke_width=4))
            offs = [0.05, -0.08, 0.18, -0.25, 0.42, -0.55, 0.68, -0.8, 0.9]
            for i, o in enumerate(offs):
                x = ox + 0.32 * i
                g.add(Dot([x, oy + 0.35 + 1.1 * (0.32 * i) / 2.9 + o, 0],
                          radius=0.065, color=BLUE))
            g.add(txt("fan = bad", size=20, color=RED, weight=BOLD)
                  .move_to([ox + 1.45, oy + 2.02, 0]))
            return g

        def draw_time(ox, oy):
            ys = [0.5, 0.62, 0.78, 0.95, 1.1, 0.92, 0.72, 0.55, 0.42, 0.5]
            pts = [[ox + 0.3 * i, oy + y, 0] for i, y in enumerate(ys)]
            g = VGroup()
            for a, b in zip(pts, pts[1:]):
                g.add(Line(a, b, color=BLUE, stroke_width=3))
            g.add(*[Dot(p, radius=0.06, color=BLUE) for p in pts])
            g.add(txt("time → correlated", size=20, color=RED, weight=BOLD)
                  .move_to([ox + 1.45, oy + 2.02, 0]))
            return g

        cards = [
            mini(-4.15, "1 · LINEARITY", "relationship is\nactually a line", draw_curve),
            mini(0.0, "2 · HOMOSCEDASTICITY", "error spread stays\nroughly constant", draw_fan),
            mini(4.15, "3 · INDEPENDENCE", "errors don't copy\ntheir neighbours", draw_time),
        ]
        caps = ["Linearity: a curve forced into a line biases everything.",
                "Homoscedasticity: constant error spread, no fan shape.",
                "Independence: correlated errors break p-values and intervals."]
        for card, cap in zip(cards, caps):
            self.play(FadeIn(card, shift=UP * 0.15), run_time=0.7)
            self.say(cap)
            self.wait(2.3)
        self.finish(8)
        self.clear(head, *cards)

    # -- 09 traps ----------------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAPS", "Outliers drag, duplicates confuse")
        lpan = panel(6.0, 3.9).move_to([-3.6, 0.55, 0])
        rpan = panel(5.7, 3.9).move_to([3.55, 0.55, 0])
        lt = txt("add one outlier at (12, 2)", size=24, color=YELLOW, weight=BOLD)
        lt.move_to([-4.35, 2.18, 0])

        def fx(x):
            return -6.0 + x / 13 * 4.8

        def fy(y):
            return -1.15 + y / 12 * 3.1

        axes = VGroup(
            Line([fx(0), fy(0), 0], [fx(13), fy(0), 0], color=PANEL_EDGE, stroke_width=3),
            Line([fx(0), fy(0), 0], [fx(0), fy(12), 0], color=PANEL_EDGE, stroke_width=3),
            txt("x →", size=20, color=MUTED).move_to([fx(6.5), fy(0) - 0.3, 0]))
        dots = VGroup(*[Dot([fx(x), fy(y), 0], radius=0.07, color=BLUE)
                        for x, y in PTS])
        clean = Line([fx(0), fy(B), 0], [fx(13), fy(W * 13 + B), 0],
                     color=GREEN, stroke_width=5)
        dash = DashedLine([fx(0), fy(B), 0], [fx(13), fy(W * 13 + B), 0],
                          color=GREEN, stroke_width=3.5)
        out_dot = Dot([fx(OUTLIER[0]), fy(OUTLIER[1]), 0], radius=0.13, color=RED)
        out_ring = Dot([fx(OUTLIER[0]), fy(OUTLIER[1]), 0], radius=0.24,
                       color=RED, fill_opacity=0, stroke_width=3)
        slope_chip = chip(f"slope {W:.2f}", GREEN, w=2.6, h=0.66, size=26)
        slope_chip.move_to([3.55, 1.95, 0])
        price = VGroup(
            txt(f"outlier residual {OUT_RES:.2f}", size=25, color=RED, font=MONO),
            txt(f"squared: {OUT_RES ** 2:.1f}", size=30, color=RED,
                weight=BOLD, font=MONO),
            txt(f"clean SSE for all 12: {SSE:.2f}", size=24, color=MUTED, font=MONO),
            txt("one point outweighs\nthe whole dataset", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.26).move_to([3.55, 0.35, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(axes),
                  FadeIn(dots), Create(clean), run_time=0.8)
        self.say("Clean fit, slope about zero point seven five.")
        self.wait(1.2)
        wt, bt = ValueTracker(W), ValueTracker(B)
        dyn = always_redraw(lambda: Line(
            [fx(0), fy(bt.get_value()), 0],
            [fx(13), fy(wt.get_value() * 13 + bt.get_value()), 0],
            color=ORANGE, stroke_width=5))
        self.play(FadeIn(out_dot, scale=0.4), FadeIn(out_ring, scale=0.4),
                  FadeIn(slope_chip, shift=UP * 0.1), run_time=0.7)
        self.say("One outlier, far below the line…")
        self.remove(clean)
        self.add(dash, dyn)
        self.bring_to_front(dots, out_dot, out_ring)
        new_chip = chip(f"slope {W_OUT:.2f}", RED, w=2.6, h=0.66, size=26)
        new_chip.move_to([3.55, 1.95, 0])
        self.play(wt.animate.set_value(W_OUT), bt.animate.set_value(B_OUT),
                  FadeTransform(slope_chip, new_chip), FadeIn(price), run_time=1.9)
        slope_chip = new_chip
        self.say("Squared, it drags the whole line toward itself.")
        self.wait(1.4)
        strip = panel(12.3, 1.3).move_to([0, -2.25, 0])
        coll = VGroup(
            VGroup(txt("MULTICOLLINEARITY", size=24, color=YELLOW, weight=BOLD, font=MONO),
                   txt("x₂ ≈ x₁  →  w₁ = +8.2, w₂ = −7.4  (illustrative)", size=26, font=MONO),
                   ).arrange(RIGHT, buff=0.6),
            txt("predictions fine · coefficients meaningless", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.16)
        if coll.width > 11.8:
            coll.scale_to_fit_width(11.8)
        coll.move_to(strip.get_center())
        self.play(FadeIn(strip), FadeIn(coll, shift=UP * 0.12), run_time=0.7)
        self.say("Near-duplicate features: coefficients swing, predictions hide it.")
        self.wait(1.6)
        self.finish(9)
        dyn.clear_updaters()
        self.remove(dyn)
        self.clear(head, lpan, rpan, lt, axes, dots, dash, out_dot, out_ring,
                   slope_chip, price, strip, coll)

    # -- 10 recap ------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Residuals, squared, summed, minimized")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("RESIDUALS", "vertical gaps\ny − ŷ", BLUE),
            ("SQUARE + SUM", "SSE punishes\nbig misses", ORANGE),
            ("MINIMIZE", "normal equation\nor gradient descent", GREEN),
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
        self.say("Residuals, squared and summed, then minimized.")
        self.wait(3.8)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("One huge outlier + two nearly identical features — check what first?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: outlier plus duplicate features — what first?")
        self.wait(1.6)
        end = txt("Linear Regression & Least Squares — 17 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
