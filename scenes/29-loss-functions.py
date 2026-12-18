"""
ML Interview 50, #29: Loss Functions: MSE vs Cross-Entropy.

Draft:  manim -qm ml29_loss_functions.py LossFunctionsVideo
Final:  manim -qh --frame_rate 30 ml29_loss_functions.py LossFunctionsVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: every curve and number is computed in this file. For true label
y=1 and predicted probability p: MSE here is (p-y)^2 (some texts use
1/2(p-y)^2, which halves its gradient) and binary cross-entropy is
-[y log p + (1-y) log(1-p)] = -log p, natural log. With p=sigmoid(z),
d(CE)/dz = p-y exactly, while d(MSE)/dz = 2(p-y)p(1-p). At p=0.01, y=1
those are -0.99 and -0.0196 (about 50x apart). The CE curve is drawn for
p>=0.01 on an axis capped at loss=5; it tends to infinity as p->0.
Cat/dog, price/temperature and label-smoothing targets are illustrative
examples, not data.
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
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments. Filled after synthesis.
SEG = [10.62, 10.62, 10.51, 11.28, 12.05, 11.81, 11.62, 10.89, 12.00, 12.75]


def mse(p, y=1.0):
    return (p - y) ** 2


def ce(p, y=1.0):
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def grad_ce(p, y=1.0):       # dL/dz, p = sigmoid(z)
    return p - y


def grad_mse(p, y=1.0):      # dL/dz, p = sigmoid(z), MSE=(p-y)^2
    return 2 * (p - y) * p * (1 - p)


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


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


def chip(value, color, w=2.6, h=0.66, size=27):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.12:
        lab.scale_to_fit_width(w - 0.12)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


# ---- loss plot: p in [0,1] on x, loss in [0,ymax] on y --------------------
class LossPlot:
    def __init__(self, cx, cy, w=5.6, h=3.9, ymax=5.0):
        self.ox, self.oy = cx - w / 2, cy - h / 2
        self.w, self.h, self.ymax = w, h, ymax

    def pt(self, p, loss):
        return [self.ox + p * self.w,
                self.oy + min(loss, self.ymax) / self.ymax * self.h, 0]

    def axes(self, ylab="loss"):
        g = VGroup(
            Line([self.ox, self.oy, 0], [self.ox + self.w, self.oy, 0],
                 color=PANEL_EDGE, stroke_width=3),
            Line([self.ox, self.oy, 0], [self.ox, self.oy + self.h, 0],
                 color=PANEL_EDGE, stroke_width=3),
            txt(ylab, size=21, color=MUTED, font=MONO)
            .move_to([self.ox + 0.42, self.oy + self.h + 0.3, 0]),
            txt("p (prob. of true class) →", size=20, color=MUTED, font=MONO)
            .move_to([self.ox + self.w / 2, self.oy - 0.38, 0]),
        )
        for p in (0.0, 0.5, 1.0):
            g.add(txt(f"{p:g}", size=19, color=MUTED, font=MONO)
                  .move_to([self.ox + p * self.w, self.oy - 0.38, 0])
                  .shift(LEFT * (self.w / 2 + 0.0) * 0))  # placeholder replaced below
        # redo x tick labels cleanly (drop the three just added)
        g = VGroup(*g.submobjects[:4])
        for p in (0.0, 0.5, 1.0):
            g.add(txt(f"{p:g}", size=19, color=MUTED, font=MONO)
                  .move_to([self.ox + p * self.w, self.oy + 0.22, 0]))
        for v in range(0, int(self.ymax) + 1):
            y = self.oy + v / self.ymax * self.h
            g.add(txt(str(v), size=18, color=MUTED, font=MONO)
                  .move_to([self.ox - 0.3, y, 0]))
            if v:
                grid = DashedLine([self.ox, y, 0], [self.ox + self.w, y, 0],
                                  color=PANEL_EDGE, stroke_width=1.2,
                                  dash_length=0.08)
                grid.set_stroke(opacity=0.4)
                g.add(grid)
        return g

    def curve(self, fn, color, pmin=0.0, n=140):
        pts = []
        for i in range(n + 1):
            p = pmin + (1.0 - pmin) * i / n
            pts.append(self.pt(p, fn(min(max(p, 1e-9), 1 - 1e-9))))
        c = VMobject()
        c.set_points_smoothly(pts)
        c.set_stroke(color=color, width=6)
        return c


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


class LossFunctionsVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.intuition_scene()   # 02
        self.mse_scene()         # 03
        self.ce_scene()          # 04
        self.slider_scene()      # 05
        self.grad_ce_scene()     # 06
        self.grad_mse_scene()    # 07
        self.when_scene()        # 08
        self.trap_scene()        # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   TRAINING OBJECTIVES", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("29.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Loss Functions: MSE vs Cross-Entropy", size=46, weight=BOLD)
        if title.width > 11.6:
            title.scale_to_fit_width(11.6)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("99% sure this cat is a dog — how hard should training punish that?",
                   size=30, color=MUTED)
        if hook.width > 12.4:
            hook.scale_to_fit_width(12.4)
        hook.move_to([0, 1.62, 0])
        card = panel(5.4, 3.0).move_to([-3.35, -0.55, 0])
        truth = VGroup(
            txt("TRUE LABEL", size=21, color=GREEN, weight=BOLD, font=MONO),
            txt("CAT   y = 1", size=40, weight=BOLD, font=MONO),
            txt("model says  p(cat) = 0.01", size=26, color=RED, weight=BOLD, font=MONO),
            txt("confidently wrong", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.3)
        if truth.width > 4.9:
            truth.scale_to_fit_width(4.9)
        truth.move_to(card.get_center())
        c1 = chip(f"MSE = {mse(0.01):.2f}", BLUE, w=3.4, h=0.78, size=30)
        c1.move_to([3.35, 0.35, 0])
        c2 = chip(f"CE = {ce(0.01):.2f}", ORANGE, w=3.4, h=0.78, size=30)
        c2.move_to([3.35, -0.75, 0])
        sub = txt("same mistake, two punishments", size=25, color=MUTED, font=MONO)
        sub.move_to([3.35, -1.7, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.7)
        self.play(FadeIn(card), FadeIn(truth, shift=UP * 0.12), run_time=0.8)
        self.wait(1.0)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.8)
        self.say("How hard should training punish a confident mistake?")
        self.wait(3.6)
        self.finish(1)
        self.clear(badge, row, hook, card, truth, c1, c2, sub)

    # -- 02 intuition ---------------------------------------------------------
    def intuition_scene(self):
        self.mark("02")
        head = header("THE IDEA", "A loss scores wrongness; its slope teaches")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        # generic bowl: loss = (w-0.4)^2 + 0.15, drawn computed
        ox, oy, w, h = -5.9, -1.9, 5.2, 3.6
        def bp(x):
            return [ox + (x + 1) / 2 * w, oy + ((x - 0.4) ** 2 + 0.15) / 2.2 * h, 0]
        bowl = VMobject()
        bowl.set_points_smoothly([bp(-1 + 2 * i / 80) for i in range(81)])
        bowl.set_stroke(color=BLUE, width=6)
        axes = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("loss", size=21, color=MUTED, font=MONO).move_to([ox + 0.4, oy + h + 0.28, 0]),
            txt("parameter →", size=20, color=MUTED, font=MONO).move_to([ox + w / 2, oy - 0.38, 0]),
        )
        ball = Dot(bp(-0.75), radius=0.14, color=YELLOW)
        # tangent at x=-0.75: slope 2(x-0.4) = -2.3 in data units
        tang = Line(bp(-0.95), bp(-0.55), color=ORANGE, stroke_width=4)
        step = Arrow(bp(-0.75), bp(-0.25), color=GREEN, stroke_width=6,
                     buff=0.18, max_tip_length_to_length_ratio=0.18)
        side = VGroup(
            txt("loss = score for being wrong", size=27, color=BLUE, weight=BOLD),
            txt("lower is better", size=24, color=MUTED),
            txt("slope = gradient", size=27, color=ORANGE, weight=BOLD),
            txt("steep slope ⇒ big correction\nflat slope ⇒ barely learns", size=24, color=MUTED),
            txt("the loss you pick decides\nwhat “wrong” even means", size=25, color=GREEN, weight=BOLD),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.55, -0.05, 0])
        if side.width > 5.3:
            side.scale_to_fit_width(5.3)
        self.play(FadeIn(lpan), FadeIn(axes), run_time=0.7)
        self.play(Create(bowl), FadeIn(ball, scale=0.6), run_time=1.2)
        self.say("A loss is a score for being wrong. Lower is better.")
        self.wait(1.0)
        self.play(Create(tang), FadeIn(side, shift=UP * 0.12), run_time=0.9)
        self.say("Its slope tells gradient descent how to fix the prediction.")
        self.play(ball.animate.move_to(bp(-0.25)), FadeIn(step), run_time=1.0)
        self.say("Same mistake, different loss — a very different lesson.")
        self.wait(3.4)
        self.finish(2)
        self.clear(head, lpan, axes, bowl, ball, tang, step, side)

    # -- 03 MSE ----------------------------------------------------------------
    def mse_scene(self):
        self.mark("03")
        head = header("MEAN SQUARED ERROR", "Square the gap between prediction and truth")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("MSE  =  (p − y)²        y = 1", size=40, color=BLUE,
                      weight=BOLD, font=MONO).move_to([0, 1.72, 0])
        self.play(Write(formula), run_time=1.0)
        lpan = panel(6.3, 4.35).move_to([-3.2, -0.9, 0])
        plot = LossPlot(-3.2, -0.78, w=5.0, h=3.35, ymax=1.0)
        axes = plot.axes()
        curve = plot.curve(lambda p: mse(p), BLUE)
        dot = Dot(plot.pt(0.9, mse(0.9)), radius=0.13, color=YELLOW)
        side = VGroup(
            txt("p = 0.9  →  (0.1)² = 0.01", size=27, color=GREEN, weight=BOLD, font=MONO),
            txt("p = 0.5  →  (0.5)² = 0.25", size=27, color=YELLOW, weight=BOLD, font=MONO),
            txt("p = 0.1  →  (0.9)² = 0.81", size=27, color=RED, weight=BOLD, font=MONO),
            txt("a parabola: gentle near\nthe truth, capped at 1\nfor p, y in [0, 1]", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.42, aligned_edge=LEFT).move_to([3.6, -0.7, 0])
        if side.width > 5.2:
            side.scale_to_fit_width(5.2)
        self.play(FadeIn(lpan), FadeIn(axes), run_time=0.7)
        self.play(Create(curve), run_time=1.4)
        self.say("Squared error squares the gap: prediction minus truth.")
        self.play(FadeIn(dot, scale=0.6), FadeIn(side.submobjects[0]), run_time=0.7)
        self.wait(0.9)
        self.play(dot.animate.move_to(plot.pt(0.5, mse(0.5))),
                  FadeIn(side.submobjects[1]), run_time=1.0)
        self.play(dot.animate.move_to(plot.pt(0.1, mse(0.1))),
                  FadeIn(side.submobjects[2]), FadeIn(side.submobjects[3]),
                  run_time=1.1)
        self.say("Point nine costs point zero one; point one costs point eight one.")
        self.wait(1.8)
        self.finish(3)
        self.clear(head, formula, lpan, axes, curve, dot, side)

    # -- 04 cross-entropy -------------------------------------------------------
    def ce_scene(self):
        self.mark("04")
        head = header("CROSS-ENTROPY", "How much probability did you give the truth?")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("CE  =  −[ y·log p + (1−y)·log(1−p) ]", size=38, color=ORANGE,
                      weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.72, 0])
        sub = txt("y = 1  ⇒  CE = −log p        (natural log)", size=25,
                  color=MUTED, font=MONO).move_to([0, 1.24, 0])
        self.play(Write(formula), FadeIn(sub), run_time=1.1)
        lpan = panel(6.3, 3.95).move_to([-3.2, -1.0, 0])
        plot = LossPlot(-3.2, -0.92, w=5.0, h=2.95, ymax=5.0)
        axes = plot.axes()
        curve = plot.curve(lambda p: ce(p), ORANGE, pmin=0.01)
        dot = Dot(plot.pt(0.9, ce(0.9)), radius=0.13, color=YELLOW)
        rows = []
        for p, col in [(0.9, GREEN), (0.5, YELLOW), (0.1, RED)]:
            rows.append(txt(f"p = {p:g}  →  −log p = {ce(p):.2f}", size=27,
                            color=col, weight=BOLD, font=MONO))
        side = VGroup(*rows,
                      txt("surprise at the truth:\nnear 1, almost free;\nnear 0, explodes",
                          size=24, color=MUTED))
        side.arrange(DOWN, buff=0.42, aligned_edge=LEFT).move_to([3.6, -0.95, 0])
        if side.width > 5.2:
            side.scale_to_fit_width(5.2)
        self.play(FadeIn(lpan), FadeIn(axes), run_time=0.7)
        self.play(Create(curve), run_time=1.5)
        self.say("Cross-entropy asks: how much probability did you give the truth?")
        self.play(FadeIn(dot, scale=0.6), FadeIn(side.submobjects[0]), run_time=0.7)
        self.wait(0.8)
        self.play(dot.animate.move_to(plot.pt(0.5, ce(0.5))),
                  FadeIn(side.submobjects[1]), run_time=1.0)
        self.play(dot.animate.move_to(plot.pt(0.1, ce(0.1))),
                  FadeIn(side.submobjects[2]), FadeIn(side.submobjects[3]),
                  run_time=1.1)
        self.say("Point nine costs about point one one — not point zero one.")
        self.wait(1.8)
        self.finish(4)
        self.clear(head, formula, sub, lpan, axes, curve, dot, side)

    # -- 05 slider: confident wrong ---------------------------------------------
    def slider_scene(self):
        self.mark("05")
        head = header("CONFIDENT AND WRONG", "Slide p to zero: one loss explodes, one caps")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.6, 4.7).move_to([-3.05, -0.1, 0])
        plot = LossPlot(-3.05, 0.02, w=5.3, h=3.55, ymax=5.0)
        axes = plot.axes()
        mse_c = plot.curve(lambda p: mse(p), BLUE)
        ce_c = plot.curve(lambda p: ce(p), ORANGE, pmin=0.01)
        leg = VGroup(
            txt("— cross-entropy  −log p", size=24, color=ORANGE, weight=BOLD, font=MONO),
            txt("— MSE  (p − 1)²", size=24, color=BLUE, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([-2.15, 1.35, 0])
        # slider track under the plot
        tx0, tx1, ty = -5.7, -0.4, -2.42
        track = Line([tx0, ty, 0], [tx1, ty, 0], color=PANEL_EDGE, stroke_width=8)
        knob = Dot([tx0 + 0.9 * (tx1 - tx0), ty, 0], radius=0.17, color=YELLOW)
        tlab = txt("prediction slider:  p", size=21, color=MUTED, font=MONO)
        tlab.move_to([(tx0 + tx1) / 2, ty - 0.42, 0])
        dot_m = Dot(plot.pt(0.9, mse(0.9)), radius=0.12, color=BLUE)
        dot_c = Dot(plot.pt(0.9, ce(0.9)), radius=0.12, color=ORANGE)
        rpan = panel(5.3, 4.7).move_to([3.75, -0.1, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(axes), run_time=0.7)
        self.play(Create(ce_c), Create(mse_c), FadeIn(leg), run_time=1.4)
        self.play(FadeIn(track), FadeIn(knob, scale=0.7), FadeIn(tlab),
                  FadeIn(dot_m), FadeIn(dot_c), run_time=0.7)
        self.say("Slide the prediction toward zero; the truth stays one.")
        readout = None
        for p, note, col in [
                (0.5, "both punish a coin flip", YELLOW),
                (0.1, "CE pulls away fast", ORANGE),
                (0.01, "CE → ∞ as p → 0\nMSE never passes 1", RED)]:
            new = VGroup(
                txt(f"p = {p:g}", size=36, color=YELLOW, weight=BOLD, font=MONO),
                chip(f"MSE  {mse(p):.2f}", BLUE, w=3.6, h=0.8, size=31),
                chip(f"CE   {ce(p):.2f}", ORANGE, w=3.6, h=0.8, size=31),
                txt(note, size=25, color=col, weight=BOLD),
            ).arrange(DOWN, buff=0.42).move_to([3.75, -0.05, 0])
            anims = [knob.animate.move_to([tx0 + p * (tx1 - tx0), ty, 0]),
                     dot_m.animate.move_to(plot.pt(p, mse(p))),
                     dot_c.animate.move_to(plot.pt(p, ce(p)))]
            if readout is None:
                anims.append(FadeIn(new, shift=UP * 0.12))
            else:
                anims.append(FadeTransform(readout, new))
            self.play(*anims, run_time=1.25)
            readout = new
            if p == 0.1:
                self.say("Squared error flattens near one. Cross-entropy keeps climbing.")
            self.wait(0.7)
        self.say("At p equals point zero one, cross-entropy exceeds four point six.")
        self.wait(1.9)
        self.finish(5)
        self.clear(head, lpan, rpan, axes, mse_c, ce_c, leg, track, knob,
                   tlab, dot_m, dot_c, readout)

    # -- 06 gradient: CE ----------------------------------------------------------
    def grad_ce_scene(self):
        self.mark("06")
        head = header("THE GRADIENT", "Sigmoid + cross-entropy: the clean p − y")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("p = sigmoid(z)", "z = raw score (logit)", BLUE),
            ("d(CE)/dp = −y/p + (1−y)/(1−p)", "differentiate −log terms", ORANGE),
            ("dp/dz = p(1−p)", "sigmoid derivative", PURPLE),
        ]
        cards = []
        for j, (f, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.15).move_to([x, 1.05, 0])
            g = VGroup(txt(f, size=25, color=col, weight=BOLD, font=MONO),
                       txt(note, size=22, color=MUTED))
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("With a sigmoid output, watch what the gradient does.")
        self.wait(0.9)
        self.play(FadeIn(cards[1], shift=UP * 0.15), FadeIn(cards[2], shift=UP * 0.15),
                  run_time=0.8)
        self.say("Chain rule: the messy terms cancel exactly.")
        result = VGroup(
            txt("d(CE)/dz  =  p − y", size=48, color=GREEN, weight=BOLD, font=MONO),
            txt("prediction − truth: wrong by 0.99 ⇒ gradient −0.99, full strength",
                size=26, color=MUTED),
        ).arrange(DOWN, buff=0.3).move_to([0, -1.05, 0])
        if result.width > 12.2:
            result.scale_to_fit_width(12.2)
        ring = RoundedRectangle(corner_radius=0.2, width=result.submobjects[0].width + 0.7, height=1.25,
                                stroke_color=GREEN, stroke_width=4,
                                fill_color=GREEN, fill_opacity=0.10)
        ring.move_to(result.submobjects[0].get_center())
        self.play(FadeIn(ring), Write(result.submobjects[0]), run_time=1.1)
        self.play(FadeIn(result.submobjects[1], shift=UP * 0.12), run_time=0.6)
        self.say("It simplifies to p minus y — no extra shrinking factor.")
        self.wait(4.6)
        self.finish(6)
        self.clear(head, ring, result, *cards)

    # -- 07 gradient: MSE saturates ------------------------------------------------
    def grad_mse_scene(self):
        self.mark("07")
        head = header("THE GRADIENT", "Sigmoid + MSE: the extra factor that stalls")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("d(MSE)/dz  =  2(p − y) · p(1−p)", size=42, color=BLUE,
                      weight=BOLD, font=MONO).move_to([0, 1.78, 0])
        self.play(Write(formula), run_time=1.0)
        self.say("Squared error keeps an extra p times one minus p factor.")
        # sigmoid curve, flat tails
        lpan = panel(5.9, 3.7).move_to([-3.35, -0.85, 0])
        ox, oy, w, h = -5.75, -2.25, 4.8, 2.75
        def sp(z):
            return [ox + (z + 6) / 12 * w, oy + sigmoid(z) * h, 0]
        sig = VMobject()
        sig.set_points_smoothly([sp(-6 + 12 * i / 100) for i in range(101)])
        sig.set_stroke(color=PURPLE, width=6)
        axes = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("p = sigmoid(z)", size=22, color=PURPLE, weight=BOLD, font=MONO)
            .move_to([ox + w / 2, oy + h + 0.32, 0]),
            txt("flat tail: p(1−p) ≈ 0.01", size=22, color=RED, weight=BOLD, font=MONO)
            .move_to([ox + 1.75, oy + 0.55, 0]),
        )
        z01 = math.log(0.01 / 0.99)
        dot = Dot(sp(z01), radius=0.13, color=RED)
        # gradient magnitude bars at p=0.01 (computed)
        bx, bw = 1.35, 4.6
        bars = VGroup(txt("|gradient| at p = 0.01, y = 1", size=25, color=YELLOW,
                          weight=BOLD, font=MONO).move_to([3.65, 0.72, 0]))
        for j, (lab, val, col) in enumerate([
                ("CE", abs(grad_ce(0.01)), ORANGE),
                ("MSE", abs(grad_mse(0.01)), BLUE)]):
            y = -0.05 - 1.15 * j
            bars.add(txt(lab, size=26, color=col, weight=BOLD, font=MONO)
                     .move_to([bx - 0.45, y, 0]))
            bg = RoundedRectangle(corner_radius=0.08, width=bw, height=0.52,
                                  stroke_color=PANEL_EDGE, stroke_width=2,
                                  fill_color=PANEL, fill_opacity=0.9)
            bg.move_to([bx + bw / 2, y, 0])
            fill = RoundedRectangle(corner_radius=0.08,
                                    width=max(bw * val, 0.09), height=0.52,
                                    stroke_color=col, stroke_width=2,
                                    fill_color=col, fill_opacity=0.85)
            fill.move_to([bx + max(bw * val, 0.09) / 2, y, 0])
            bars.add(bg, fill,
                     txt(f"{val:.3f}" if val < 0.1 else f"{val:.2f}", size=26,
                         color=col, weight=BOLD, font=MONO)
                     .move_to([bx + max(bw * val, 0.09) + 0.55, y, 0]))
        ratio = abs(grad_ce(0.01) / grad_mse(0.01))
        verdict = txt(f"≈ {ratio:.0f}× smaller ⇒ learning nearly stalls",
                      size=27, color=RED, weight=BOLD)
        verdict.move_to([3.65, -2.05, 0])
        self.play(FadeIn(lpan), FadeIn(axes), run_time=0.7)
        self.play(Create(sig), FadeIn(dot, scale=0.6), run_time=1.2)
        self.say("In the flat tail, that factor is almost zero.")
        self.play(FadeIn(bars, shift=UP * 0.12), run_time=0.9)
        self.wait(1.0)
        self.play(FadeIn(verdict, shift=UP * 0.12), run_time=0.7)
        self.say("Confidently wrong, its gradient is about fifty times smaller.")
        self.wait(3.6)
        self.finish(7)
        self.clear(head, formula, lpan, axes, sig, dot, bars, verdict)

    # -- 08 when to use which -------------------------------------------------------
    def when_scene(self):
        self.mark("08")
        head = header("WHEN TO USE WHICH", "Amounts get MSE; probabilities get CE")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [
            ("MSE", "REGRESSION", BLUE,
             "predict an amount\nprice · temperature · age",
             "ŷ = 412k,  y = 400k\nerror is a distance"),
            ("CROSS-ENTROPY", "CLASSIFICATION", ORANGE,
             "predict probabilities\ncat / dog / bird",
             "p = [0.01, 0.97, 0.02]\nsums to 1, truth is cat"),
        ]
        cards = []
        for j, (name, kind, col, note, ex) in enumerate(specs):
            x = -3.25 + 6.5 * j
            card = panel(6.0, 4.3).move_to([x, -0.15, 0])
            g = VGroup(
                txt(name, size=36, color=col, weight=BOLD, font=MONO),
                txt(kind, size=23, color=YELLOW, weight=BOLD, font=MONO),
                txt(note, size=26, color=INK),
                txt(ex, size=24, color=MUTED, font=MONO),
            ).arrange(DOWN, buff=0.42).move_to(card.get_center())
            if g.width > 5.5:
                g.scale_to_fit_width(5.5)
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("Use squared error for regression: price, temperature, amounts.")
        self.wait(1.4)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("Use cross-entropy for classification, when outputs are probabilities.")
        foot = txt("softmax + CE is the same story, many classes: gradient p − y",
                   size=25, color=GREEN, weight=BOLD, font=MONO)
        if foot.width > 12.2:
            foot.scale_to_fit_width(12.2)
        foot.move_to([0, -2.62, 0])
        self.play(FadeIn(foot, shift=UP * 0.1), run_time=0.6)
        self.wait(4.2)
        self.finish(8)
        self.clear(head, foot, *cards)

    # -- 09 traps ---------------------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAPS", "Accuracy can't train; CE trusts your labels")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # left: accuracy step function
        lpan = panel(6.0, 4.55).move_to([-3.3, -0.15, 0])
        ox, oy, w, h = -5.85, -1.75, 5.1, 3.1
        def ap(p):
            return [ox + p * w, oy + (1.0 if p >= 0.5 else 0.0) * h * 0.82, 0]
        step = VMobject()
        step.set_points_as_corners([ap(0), ap(0.499), ap(0.5), ap(1.0)])
        step.set_stroke(color=RED, width=6)
        axes = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("accuracy vs p (y=1)", size=23, color=RED, weight=BOLD, font=MONO)
            .move_to([ox + w / 2, oy + h + 0.3, 0]),
            txt("flat, flat, jump:\nslope 0 almost everywhere", size=22, color=MUTED)
            .move_to([ox + 1.3, oy + 0.62, 0]),
        )
        # right: noisy labels / smoothing
        rpan = panel(5.9, 4.55).move_to([3.5, -0.15, 0])
        right = VGroup(
            txt("CE + NOISY LABELS", size=26, color=ORANGE, weight=BOLD, font=MONO),
            txt("one mislabeled example\ncan dominate the loss", size=25, color=INK),
            txt("label smoothing:", size=25, color=GREEN, weight=BOLD, font=MONO),
            txt("target 1 / 0  →  0.9 / 0.1", size=27, color=YELLOW, weight=BOLD, font=MONO),
            txt("clip p away from 0 and 1\nin code: log(0) is −∞", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.4).move_to(rpan.get_center())
        if right.width > 5.4:
            right.scale_to_fit_width(5.4)
        self.play(FadeIn(lpan), FadeIn(axes), run_time=0.7)
        self.play(Create(step), run_time=1.1)
        self.say("Accuracy is not differentiable — it cannot train by gradient descent.")
        self.wait(1.2)
        self.play(FadeIn(rpan), FadeIn(right, shift=UP * 0.12), run_time=0.9)
        self.say("And cross-entropy punishes confident errors brutally.")
        self.wait(1.0)
        self.say("Noisy labels? Label smoothing or clipping can save you.")
        self.wait(4.4)
        self.finish(9)
        self.clear(head, lpan, axes, step, rpan, right)

    # -- 10 recap -----------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Distance versus surprise")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("MSE = (p−y)²", "measures distance;\nregression's default", BLUE),
            ("CE = −log p", "measures surprise;\nclassification's default", ORANGE),
            ("GRADIENT p−y", "sigmoid+CE stays strong\nwhen confidently wrong", GREEN),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3)
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Squared error measures distance; cross-entropy measures surprise.")
        self.wait(4.4)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Confident, wrong, and barely learning — which loss do you inspect first?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: confident, wrong, barely learning — inspect what first?")
        end = txt("Loss Functions: MSE vs Cross-Entropy — 29 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.wait(3.4)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
