"""
ML Interview 50, #35: Vanishing / Exploding Gradients.

Draft:  manim -qm ml35_vanishing_exploding.py VanishingExplodingVideo
Final:  manim -qh --frame_rate 30 ml35_vanishing_exploding.py VanishingExplodingVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: every power shown (0.8^n, 1.2^n, 0.25^10) is computed in this file
from the stated per-layer factor; the live counter multiplies step by step.
Sigmoid and its derivative sigma'(x) = sigma(x)(1-sigma(x)) are plotted from
the formula, peaking at 0.25 at x = 0. Initialization variances are Xavier
Var(W) = 2/(fan_in + fan_out) and He Var(W) = 2/fan_in, with the worked
example fan_in = fan_out = 256 computed in-scene. Residual derivative uses
y = x + F(x) so dy/dx = I + dF/dx. Clipping rescales g to norm c when
||g|| > c, preserving direction; it cannot amplify a vanishing gradient.
"""
import math
import os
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
# gives a ~0.4s breath between spoken segments. Total ~123s.
SEG = [12.54, 11.92, 8.87, 9.66, 11.51, 12.2, 10.21, 11.75, 12.32, 15.78]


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


def curve(pts, color, width=5):
    m = VMobject()
    m.set_points_smoothly([ [x, y, 0] for x, y in pts ])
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


class VanishingExplodingVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.chain_scene()       # 02
        self.power_scene(3, 0.8, BLUE, "VANISHING",
                         "× 0.8 per layer: twenty layers, almost nothing left",
                         "Each layer keeps only 80% of the gradient…",
                         "0.8²⁰ ≈ 0.012 — early layers barely move.")
        self.power_scene(4, 1.2, RED, "EXPLODING",
                         "× 1.2 per layer: twenty layers, thirty-eight times bigger",
                         "Each layer amplifies the gradient by 20%…",
                         "1.2²⁰ ≈ 38.3 — updates explode; training diverges.")
        self.sigmoid_scene()     # 05
        self.relu_scene()        # 06
        self.init_scene()        # 07
        self.residual_scene()    # 08
        self.clip_scene()        # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   DEEP LEARNING", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("35.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Vanishing / Exploding Gradients", size=50, weight=BOLD)
        if title.width > 11.0:
            title.scale_to_fit_width(11.0)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("The loss falls — but the first layers never learn.",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.7)
        # deep net: 8 layer columns, gradient arrow shrinking right -> left
        cols = VGroup()
        xs = [-5.25 + 1.5 * i for i in range(8)]
        for i, x in enumerate(xs):
            for j, y in enumerate([-0.15, -0.95, -1.75]):
                cols.add(Dot([x, y, 0], radius=0.13,
                             color=BLUE if i < 7 else GREEN))
            cols.add(txt(f"L{i+1}" if i < 7 else "loss", size=20,
                         color=MUTED, font=MONO).move_to([x, 0.35, 0]))
        links = VGroup()
        for i in range(7):
            for y1 in (-0.15, -0.95, -1.75):
                for y2 in (-0.15, -0.95, -1.75):
                    ln = Line([xs[i] + 0.14, y1, 0], [xs[i + 1] - 0.14, y2, 0],
                              color=PANEL_EDGE, stroke_width=1.2)
                    ln.set_stroke(opacity=0.55)
                    links.add(ln)
        self.play(FadeIn(links), FadeIn(cols), run_time=0.9)
        arrows = VGroup()
        for i in range(7):
            w = 2 + 9 * (0.72 ** (6 - i))  # thick near loss, thin at L1
            ar = Arrow([xs[i + 1] - 0.25, -2.35, 0], [xs[i] + 0.25, -2.35, 0],
                       color=ORANGE, stroke_width=w, buff=0.05,
                       max_tip_length_to_length_ratio=0.3)
            arrows.add(ar)
        grad_lab = txt("gradient flowing back  ←", size=23, color=ORANGE,
                       weight=BOLD, font=MONO).move_to([3.6, -2.72, 0])
        tiny = txt("…almost nothing\nreaches L1", size=23, color=RED,
                   weight=BOLD).move_to([-4.9, -2.82, 0])
        self.play(LaggedStart(*[FadeIn(a) for a in reversed(arrows)],
                              lag_ratio=0.18, run_time=1.4),
                  FadeIn(grad_lab))
        self.play(FadeIn(tiny, shift=UP * 0.1), run_time=0.6)
        self.say("Vanishing gradients — and their mirror image, exploding ones.")
        self.wait(3.2)
        self.finish(1)
        self.clear(badge, row, hook, cols, links, arrows, grad_lab, tiny)

    # -- 02 chain of Jacobians ----------------------------------------------
    def chain_scene(self):
        self.mark("02")
        head = header("WHY IT HAPPENS", "Backprop is one long multiplication")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("∂L/∂h₁  =  J₂₀ · J₁₉ · … · J₂ · J₁  ·  ∂L/∂h₂₀",
                      size=40, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.65, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("The gradient to layer one is a product of Jacobians.")
        boxes = VGroup()
        labels = ["J₁", "J₂", "J₃", "…", "J₁₉", "J₂₀"]
        for i, lab in enumerate(labels):
            x = -5.0 + 2.0 * i
            b = panel(1.65, 1.5).move_to([x, -0.35, 0])
            inner = VGroup(
                txt(lab, size=34, color=BLUE, weight=BOLD, font=MONO),
                txt("W · σ′" if lab != "…" else "×  ×  ×",
                    size=22, color=MUTED, font=MONO),
            ).arrange(DOWN, buff=0.18).move_to([x, -0.35, 0])
            boxes.add(VGroup(b, inner))
            if i < 5:
                boxes.add(txt("×", size=34, color=YELLOW, weight=BOLD,
                              font=MONO).move_to([x + 1.0, -0.35, 0]))
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in boxes],
                              lag_ratio=0.12, run_time=1.3))
        notes = VGroup(
            txt("each J = weights × activation derivative", size=26,
                color=ORANGE, weight=BOLD, font=MONO),
            txt("typical factor < 1  ⇒  product → 0      factor > 1  ⇒  product → ∞",
                size=26, color=INK, font=MONO),
        ).arrange(DOWN, buff=0.3).move_to([0, -1.95, 0])
        if notes.width > 12.2:
            notes.scale_to_fit_width(12.2)
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.say("Below one, products die. Above one, they blow up.")
        self.wait(3.4)
        self.finish(2)
        self.clear(head, formula, boxes, notes)

    # -- 03/04 live power ----------------------------------------------------
    def power_scene(self, idx, factor, color, kicker, title, cap1, cap2):
        self.mark(f"{idx:02d}")
        head = header(kicker, title)
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.6, 4.7).move_to([-2.55, -0.1, 0])
        rpan = panel(4.9, 4.7).move_to([4.0, -0.1, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), run_time=0.6)
        # bar strip: one bar per layer, height on a shared readable scale.
        # vanishing: linear in value (max 1). exploding: sqrt scale so the
        # early bars stay visible; exact values are printed, scale labelled.
        base_y, max_h = -1.95, 3.35
        def bar_h(v):
            if factor < 1:
                return max(0.03, v * max_h)
            return max(0.03, math.sqrt(v) / math.sqrt(factor ** 20) * max_h)
        axis = Line([-6.05, base_y, 0], [0.95, base_y, 0],
                    color=PANEL_EDGE, stroke_width=3)
        scale_note = txt("bar height ∝ gradient size" if factor < 1
                         else "bar height ∝ √(gradient size) — values exact",
                         size=20, color=MUTED, font=MONO)
        scale_note.move_to([-2.55, 1.95, 0])
        xlab = txt("layers of backprop  →", size=20, color=MUTED,
                   font=MONO).move_to([-2.55, -2.35, 0])
        self.play(FadeIn(axis), FadeIn(scale_note), FadeIn(xlab), run_time=0.5)
        self.say(cap1)
        # live counter + growing strip, multiplying step by step
        counter = txt(f"{factor:g}⁰ = 1.000", size=38, color=color,
                      weight=BOLD, font=MONO).move_to([4.0, 1.35, 0])
        nlab = txt("after 0 layers", size=24, color=MUTED,
                   font=MONO).move_to([4.0, 0.72, 0])
        self.play(FadeIn(counter), FadeIn(nlab), run_time=0.5)
        bars = VGroup()
        value = 1.0
        checkpoints = {}
        for n in range(1, 21):
            value *= factor
            x = -5.85 + (n - 1) * 0.345
            h = bar_h(value)
            bar = Rectangle(width=0.26, height=h, stroke_width=0,
                            fill_color=color, fill_opacity=0.9)
            bar.move_to([x, base_y + h / 2, 0])
            bars.add(bar)
            new_counter = txt(f"{factor:g}^{n} = {value:.3f}" if value < 10
                              else f"{factor:g}^{n} = {value:.1f}",
                              size=38, color=color, weight=BOLD,
                              font=MONO).move_to([4.0, 1.35, 0])
            new_nlab = txt(f"after {n} layer" + ("s" if n > 1 else ""),
                           size=24, color=MUTED, font=MONO).move_to([4.0, 0.72, 0])
            if n in (5, 10, 15, 20):
                checkpoints[n] = value
            self.play(FadeIn(bar, shift=UP * 0.05),
                      Transform(counter, new_counter),
                      Transform(nlab, new_nlab),
                      run_time=0.22 if n % 5 == 0 else 0.13)
        rows = VGroup()
        for n in (5, 10, 15, 20):
            v = checkpoints[n]
            rows.add(txt(f"{factor:g}^{n:<3} = {v:.3f}" if v < 10
                         else f"{factor:g}^{n:<3} = {v:.1f}",
                         size=27, color=INK, font=MONO))
        rows.arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([4.0, -0.55, 0])
        verdict = chip("≈ 0.012 left" if factor < 1 else "≈ 38× bigger",
                       color, w=3.4, h=0.72, size=28).move_to([4.0, -2.05, 0])
        self.play(FadeIn(rows, shift=UP * 0.1), FadeIn(verdict), run_time=0.8)
        self.say(cap2)
        self.wait(1.6)
        self.finish(idx)
        self.clear(head, lpan, rpan, axis, scale_note, xlab, bars,
                   counter, nlab, rows, verdict)

    # -- 05 sigmoid -----------------------------------------------------------
    def sigmoid_scene(self):
        self.mark("05")
        head = header("THE CLASSIC CULPRIT", "Sigmoid's derivative peaks at just 0.25")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.3, 4.7).move_to([-2.7, -0.1, 0])
        self.play(FadeIn(lpan), run_time=0.5)
        # plot x in [-6,6] -> screen, y in [0,1] -> screen
        def mp(x, y):
            return (-2.7 + x * 0.52, -1.95 + y * 3.3)
        axis = VGroup(
            Line([mp(-6, 0)[0], mp(-6, 0)[1], 0], [mp(6, 0)[0], mp(6, 0)[1], 0],
                 color=PANEL_EDGE, stroke_width=3),
            Line([mp(0, 0)[0], mp(0, 0)[1], 0], [mp(0, 1.05)[0], mp(0, 1.05)[1], 0],
                 color=PANEL_EDGE, stroke_width=3),
            txt("x", size=22, color=MUTED, font=MONO).move_to([mp(6, 0)[0] + 0.3, mp(6, 0)[1], 0]),
        )
        xs = [-6 + 0.2 * i for i in range(61)]
        sig = lambda x: 1 / (1 + math.exp(-x))
        sig_curve = curve([mp(x, sig(x)) for x in xs], BLUE, 5)
        der_curve = curve([mp(x, sig(x) * (1 - sig(x)) * 4 * 0.25) for x in xs],
                          ORANGE, 5)  # true derivative, max 0.25
        peak = Dot([mp(0, 0.25)[0], mp(0, 0.25)[1], 0], radius=0.1, color=YELLOW)
        peak_lab = txt("σ′(0) = 0.25  (the max!)", size=25, color=YELLOW,
                       weight=BOLD, font=MONO).move_to([-1.8, -0.42, 0])
        leg = VGroup(
            txt("σ(x)", size=26, color=BLUE, weight=BOLD, font=MONO),
            txt("σ′(x) = σ(x)(1 − σ(x))", size=26, color=ORANGE,
                weight=BOLD, font=MONO),
        )
        if leg.width > 3.7:
            leg.scale_to_fit_width(3.7)
        leg.arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([-4.35, 1.55, 0])
        sat_l = txt("saturated\nσ′ ≈ 0", size=22, color=RED, weight=BOLD,
                    font=MONO).move_to([mp(-4.6, 0)[0], -1.32, 0])
        sat_r = txt("saturated\nσ′ ≈ 0", size=22, color=RED, weight=BOLD,
                    font=MONO).move_to([mp(4.6, 0)[0], -1.32, 0])
        self.play(FadeIn(axis), Create(sig_curve), FadeIn(leg), run_time=1.1)
        self.say("Sigmoid squashes everything into zero to one.")
        self.play(Create(der_curve), FadeIn(peak, scale=0.6),
                  FadeIn(peak_lab), run_time=1.1)
        self.play(FadeIn(sat_l), FadeIn(sat_r), run_time=0.6)
        self.say("Its derivative never exceeds a quarter — often far less.")
        side = VGroup(
            txt("even at the peak:", size=25, color=MUTED),
            txt(f"0.25¹⁰ ≈ {0.25**10:.1e}", size=30, color=RED,
                weight=BOLD, font=MONO),
            txt("ten layers shrink the\ngradient below a millionth\n(weights ≈ 1 assumed)",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([3.95, 0.15, 0])
        if side.width > 4.6:
            side.scale_to_fit_width(4.6)
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(5)
        self.clear(head, lpan, axis, sig_curve, der_curve, peak, peak_lab,
                   leg, sat_l, sat_r, side)

    # -- 06 ReLU + variance preservation --------------------------------------
    def relu_scene(self):
        self.mark("06")
        head = header("FIX 1 + 2", "ReLU passes gradients; init preserves variance")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        rpan = panel(5.6, 4.7).move_to([3.55, -0.1, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), run_time=0.6)
        # ReLU plot: x in [-3,3], y in [0,3] scaled
        def mp(x, y):
            return (-3.3 + x * 0.78, -1.75 + y * 1.05)
        axis = VGroup(
            Line([mp(-3, 0)[0], mp(-3, 0)[1], 0], [mp(3, 0)[0], mp(3, 0)[1], 0],
                 color=PANEL_EDGE, stroke_width=3),
            Line([mp(0, 0)[0], mp(0, 0)[1], 0], [mp(0, 3.2)[0], mp(0, 3.2)[1], 0],
                 color=PANEL_EDGE, stroke_width=3),
        )
        relu = VMobject()
        relu.set_points_as_corners([[mp(-3, 0)[0], mp(-3, 0)[1], 0],
                                    [mp(0, 0)[0], mp(0, 0)[1], 0],
                                    [mp(3, 3)[0], mp(3, 3)[1], 0]])
        relu.set_stroke(color=GREEN, width=6)
        d_lab = VGroup(
            txt("ReLU(x) = max(0, x)", size=27, color=GREEN, weight=BOLD,
                font=MONO),
            txt("derivative:  0  (x < 0)    1  (x > 0)", size=25,
                color=YELLOW, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.25).move_to([-3.3, 1.75, 0])
        if d_lab.width > 5.7:
            d_lab.scale_to_fit_width(5.7)
        self.play(FadeIn(axis), Create(relu), FadeIn(d_lab), run_time=1.1)
        self.say("ReLU's derivative is exactly one for positive inputs.")
        # variance bars: in = out when init is right
        bars = VGroup()
        for i, (lab, h, col) in enumerate([
                ("Var in", 1.9, BLUE), ("good\ninit", 1.9, GREEN),
                ("too\nsmall", 0.55, RED), ("too\nbig", 3.0, ORANGE)]):
            x = 1.75 + 1.25 * i
            bar = Rectangle(width=0.72, height=h, stroke_width=0,
                            fill_color=col, fill_opacity=0.9)
            bar.move_to([x, -1.55 + h / 2, 0])
            bars.add(bar)
            bars.add(txt(lab, size=19, color=MUTED, font=MONO)
                     .move_to([x, -2.05, 0]))
        base = Line([1.15, -1.55, 0], [6.0, -1.55, 0],
                    color=PANEL_EDGE, stroke_width=3)
        rtitle = txt("goal: variance in = variance out,\nevery layer",
                     size=26, color=INK, weight=BOLD)
        if rtitle.width > 5.2:
            rtitle.scale_to_fit_width(5.2)
        rtitle.move_to([3.55, 1.7, 0])
        self.play(FadeIn(rtitle), FadeIn(base),
                  LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in bars],
                              lag_ratio=0.1, run_time=1.1))
        self.say("And initialize so each layer preserves variance.")
        self.wait(3.6)
        self.finish(6)
        self.clear(head, lpan, rpan, axis, relu, d_lab, bars, base, rtitle)

    # -- 07 Xavier / He ---------------------------------------------------------
    def init_scene(self):
        self.mark("07")
        head = header("CAREFUL INITIALIZATION", "Xavier for tanh/sigmoid, He for ReLU")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        fan_in = fan_out = 256
        xavier = 2 / (fan_in + fan_out)
        he = 2 / fan_in
        cards = []
        specs = [
            ("XAVIER / GLOROT", BLUE,
             "Var(W) = 2 / (fan_in + fan_out)",
             "balances forward + backward\nvariance · tanh, sigmoid",
             f"256→256: Var = {xavier:.5f}\nsd = {math.sqrt(xavier):.4f}"),
            ("HE / KAIMING", GREEN,
             "Var(W) = 2 / fan_in",
             "ReLU zeroes ~half the units,\nso double the variance · ReLU",
             f"256→256: Var = {he:.5f}\nsd = {math.sqrt(he):.4f}"),
        ]
        for j, (title, col, formula, note, example) in enumerate(specs):
            x = -3.25 + 6.5 * j
            card = panel(6.0, 4.3).move_to([x, -0.25, 0])
            g = VGroup(
                txt(title, size=28, color=col, weight=BOLD, font=MONO),
                txt(formula, size=31, color=YELLOW, weight=BOLD, font=MONO),
                txt(note, size=25, color=MUTED),
                txt(example, size=26, color=INK, font=MONO),
            ).arrange(DOWN, buff=0.42)
            if g.width > 5.5:
                g.scale_to_fit_width(5.5)
            g.move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.9)
        self.say("Xavier: variance two over fan-in plus fan-out.")
        self.wait(1.4)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.9)
        self.say("He: two over fan-in, because ReLU halves the units.")
        self.wait(3.0)
        self.finish(7)
        self.clear(head, *cards)

    # -- 08 residual + normalization --------------------------------------------
    def residual_scene(self):
        self.mark("08")
        head = header("FIX 3 + 4", "Residual highways and normalization")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.6, 4.7).move_to([-3.05, -0.1, 0])
        rpan = panel(5.1, 4.7).move_to([3.8, -0.1, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), run_time=0.6)
        # residual block diagram
        xin = Dot([-5.7, -0.5, 0], radius=0.14, color=BLUE)
        xlab = txt("x", size=30, color=BLUE, weight=BOLD, font=MONO).move_to([-5.7, -0.05, 0])
        fbox = panel(1.9, 1.15).move_to([-3.55, -1.25, 0])
        flab = txt("F(x)", size=30, color=ORANGE, weight=BOLD, font=MONO).move_to([-3.55, -1.25, 0])
        plus = Circle(radius=0.34, color=GREEN, stroke_width=4)
        plus.set_fill(color=BG, opacity=0.9).move_to([-1.35, -0.5, 0])
        plab = txt("+", size=34, color=GREEN, weight=BOLD, font=MONO).move_to([-1.35, -0.5, 0])
        ylab = txt("y = x + F(x)", size=28, color=GREEN, weight=BOLD,
                   font=MONO).move_to([-0.55, 0.15, 0])
        a1 = Arrow([-5.5, -0.95, 0], [-4.6, -1.2, 0], color=ORANGE,
                   stroke_width=5, buff=0.05, max_tip_length_to_length_ratio=0.25)
        a2 = Arrow([-2.55, -1.2, 0], [-1.65, -0.75, 0], color=ORANGE,
                   stroke_width=5, buff=0.05, max_tip_length_to_length_ratio=0.25)
        highway = Arrow([-5.55, -0.5, 0], [-1.75, -0.5, 0], color=GREEN,
                        stroke_width=9, buff=0.05, max_tip_length_to_length_ratio=0.12)
        hlab = txt("identity shortcut = gradient highway", size=24,
                   color=GREEN, weight=BOLD, font=MONO).move_to([-3.05, 0.55, 0])
        if hlab.width > 6.1:
            hlab.scale_to_fit_width(6.1)
        deriv = txt("∂y/∂x = I + ∂F/∂x   →   gradient always has\nthe identity path back",
                    size=24, color=YELLOW, weight=BOLD, font=MONO).move_to([-3.05, -2.08, 0])
        if deriv.width > 6.1:
            deriv.scale_to_fit_width(6.1)
        self.play(FadeIn(xin), FadeIn(xlab), FadeIn(fbox), FadeIn(flab),
                  FadeIn(a1), FadeIn(a2), run_time=0.8)
        self.play(Create(highway), FadeIn(plus), FadeIn(plab), FadeIn(ylab),
                  FadeIn(hlab), run_time=1.0)
        self.say("Residuals give gradients an identity highway back.")
        self.play(FadeIn(deriv, shift=UP * 0.1), run_time=0.7)
        # normalization panel: wild activations -> standardized
        ntitle = txt("NORMALIZATION", size=26, color=PURPLE, weight=BOLD,
                     font=MONO).move_to([3.8, 1.75, 0])
        wild = VGroup()
        heights = [0.5, 2.6, 0.9, 3.1, 0.35]
        for i, h in enumerate(heights):
            bar = Rectangle(width=0.42, height=h * 0.55, stroke_width=0,
                            fill_color=RED, fill_opacity=0.85)
            bar.move_to([2.15 + 0.62 * i, -0.55 + h * 0.55 / 2, 0])
            wild.add(bar)
        calm = VGroup()
        for i in range(5):
            bar = Rectangle(width=0.42, height=0.85, stroke_width=0,
                            fill_color=GREEN, fill_opacity=0.9)
            bar.move_to([2.15 + 0.62 * i, -0.55 + 0.425, 0])
            calm.add(bar)
        nbase = Line([1.8, -0.55, 0], [5.85, -0.55, 0],
                     color=PANEL_EDGE, stroke_width=3)
        nnote = txt("batch / layer norm:\nmean ≈ 0, variance ≈ 1\nat every layer",
                    size=25, color=MUTED).move_to([3.8, -1.75, 0])
        self.play(FadeIn(ntitle), FadeIn(nbase), FadeIn(wild), run_time=0.8)
        self.play(Transform(wild, calm), FadeIn(nnote), run_time=1.0)
        self.say("Normalization keeps every layer at a healthy scale.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, lpan, rpan, xin, xlab, fbox, flab, plus, plab, ylab,
                   a1, a2, highway, hlab, deriv, ntitle, wild, nbase, nnote)

    # -- 09 clipping + trap -------------------------------------------------------
    def clip_scene(self):
        self.mark("09")
        head = header("EXPLODING? CLIP.  VANISHING? NOT CLIPPING.",
                      "Gradient clipping caps size — it cannot amplify")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.6, 4.7).move_to([-3.05, -0.1, 0])
        rpan = panel(5.1, 4.7).move_to([3.8, -0.1, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), run_time=0.6)
        origin = [-4.85, -1.2, 0]
        thresh = Circle(radius=1.15, color=YELLOW, stroke_width=3)
        thresh.move_to(origin)
        tlab = txt("‖g‖ = c", size=24, color=YELLOW, weight=BOLD,
                   font=MONO).move_to([-3.45, 0.3, 0])
        big = Arrow(origin, [-1.0, 0.55, 0], color=RED, stroke_width=8,
                    buff=0.0, max_tip_length_to_length_ratio=0.1)
        # clipped endpoint: same direction, length = threshold radius
        d = math.hypot(-1.0 - origin[0], 0.55 - origin[1])
        end = [origin[0] + (-1.0 - origin[0]) / d * 1.15,
               origin[1] + (0.55 - origin[1]) / d * 1.15, 0]
        clipped = Arrow(origin, end, color=GREEN, stroke_width=8,
                        buff=0.0, max_tip_length_to_length_ratio=0.18)
        glab = txt("g  (‖g‖ ≫ c)", size=26, color=RED, weight=BOLD,
                   font=MONO).move_to([-1.7, 1.0, 0])
        formula = txt("if ‖g‖ > c:   g ← g · c / ‖g‖", size=29, color=YELLOW,
                      weight=BOLD, font=MONO)
        if formula.width > 3.6:
            formula.scale_to_fit_width(3.6)
        formula.move_to([-1.6, -1.9, 0])
        self.play(FadeIn(thresh), FadeIn(tlab), Create(big), FadeIn(glab),
                  run_time=1.0)
        self.say("Exploding? Rescale the gradient down to the threshold.")
        self.play(Transform(big, clipped), FadeIn(formula), run_time=1.1)
        self.say("Same direction, capped norm. Training survives the spike.")
        trap = VGroup(
            txt("THE TRAP", size=27, color=RED, weight=BOLD, font=MONO),
            txt("clipping ≠ vanishing fix", size=29, color=INK, weight=BOLD),
            txt("a tiny gradient is already\nunder the threshold —\nclipping leaves it tiny", size=25, color=MUTED),
        ).arrange(DOWN, buff=0.38).move_to([3.8, 0.75, 0])
        if trap.width > 4.6:
            trap.scale_to_fit_width(4.6)
        tiny_arrow = Arrow([2.6, -1.2, 0], [3.05, -1.2, 0], color=BLUE,
                           stroke_width=5, buff=0.0,
                           max_tip_length_to_length_ratio=0.4)
        tiny_lab = txt("‖g‖ ≈ 0.012  →  unchanged ✗", size=24, color=BLUE,
                       weight=BOLD, font=MONO)
        if tiny_lab.width > 4.5:
            tiny_lab.scale_to_fit_width(4.5)
        tiny_lab.move_to([3.8, -1.8, 0])
        self.play(FadeIn(trap, shift=UP * 0.12), run_time=0.8)
        self.play(FadeIn(tiny_arrow), FadeIn(tiny_lab), run_time=0.6)
        self.say("Trap: clipping never amplifies a vanishing signal.")
        self.wait(3.2)
        self.finish(9)
        self.clear(head, lpan, rpan, thresh, tlab, big, glab, formula,
                   trap, tiny_arrow, tiny_lab)

    # -- 10 recap ------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Shrink or explode — fight the product")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("THE PRODUCT", "0.8²⁰ ≈ 0.012\n1.2²⁰ ≈ 38.3", BLUE),
            ("VANISHING FIXES", "ReLU · Xavier/He init\nresiduals · normalization", GREEN),
            ("EXPLODING FIX", "clip the global norm\n(same direction, capped)", ORANGE),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.35, run_time=2.0))
        self.say("ReLU, init, residuals, norm for vanishing; clip for exploding.")
        self.wait(4.0)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Your 50-layer sigmoid network won't train. Which fix first — and why?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: fifty sigmoid layers, no learning. Which fix first?")
        self.wait(3.0)
        end = txt("Vanishing / Exploding Gradients — 35 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
