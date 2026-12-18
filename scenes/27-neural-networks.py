"""
ML Interview 50, #27: Neural Networks: Forward Pass & Activations.

Draft:  manim -qm ml27_neural_networks.py NeuralNetworksVideo
Final:  manim -qh --frame_rate 30 ml27_neural_networks.py NeuralNetworksVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: the 3-4-2 network, weights, biases, every z / a value, the softmax
output, and the collapsed W' = W2 @ W1, b' = W2 @ b1 + b2 in the trap scene
are computed in this file with numpy from the stated original toy weights.
Activation curves are plotted from their exact definitions (sigmoid, tanh,
ReLU = max(0, z)). The ring-vs-disk scatter in the nonlinearity scene is an
original illustrative dataset showing a boundary a single straight line
cannot separate but a closed curve can; it is not a trained model's output.
"""
import math
import os
import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, AnimationGroup, Arrow, Circle, Create,
    DashedLine, Dot, Ellipse, FadeIn, FadeOut, FadeTransform, LaggedStart,
    Line, MoveAlongPath, RoundedRectangle, Scene, Text, Transform, VGroup,
    VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments.
SEG = [11.17, 11.73, 10.59, 10.53, 11.79, 12.64, 13.11, 11.85, 11.75, 11.60]

# ---- toy network, computed with numpy -------------------------------------
X = np.array([1.0, 0.5, -1.0])
W1 = np.array([[0.8, -0.4, 0.3],
               [-0.5, 1.2, 0.6],
               [0.2, 0.9, -0.7],
               [1.1, -0.3, -0.2]])
B1 = np.array([0.1, -0.2, 0.0, 0.3])
Z1 = W1 @ X + B1
A1 = np.maximum(0.0, Z1)                       # ReLU
W2 = np.array([[0.7, -0.6, 0.4, 0.2],
               [-0.3, 0.8, 0.5, -0.4]])
B2 = np.array([0.05, -0.1])
Z2 = W2 @ A1 + B2
P2 = np.exp(Z2 - Z2.max()); P2 = P2 / P2.sum()  # softmax
WP = W2 @ W1                                    # collapsed linear map
BP = W2 @ B1 + B2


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


def chip(value, color, w=2.2, h=0.66, size=27):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.12:
        lab.scale_to_fit_width(w - 0.12)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


def neuron(pos, r, color, value=None, size=24):
    c = Circle(radius=r, color=color, stroke_width=4)
    c.set_fill(color=color, opacity=0.18).move_to(pos)
    g = VGroup(c)
    if value is not None:
        lab = txt(value, size=size, weight=BOLD, font=MONO)
        if lab.width > 2 * r - 0.08:
            lab.scale_to_fit_width(2 * r - 0.08)
        lab.move_to(pos)
        g.add(lab)
    return g


def edges_between(left_pos, right_pos, color=GREY, opacity=0.32, width=2.5):
    g = VGroup()
    for a in left_pos:
        for b in right_pos:
            ln = Line(a, b, color=color, stroke_width=width)
            ln.set_stroke(opacity=opacity)
            g.add(ln)
    return g


def pulses(left_pos, right_pos, color, r=0.075):
    """Dots that travel along every left->right edge; fade the dots after."""
    anims, dots = [], VGroup()
    for a in left_pos:
        for b in right_pos:
            d = Dot(a, radius=r, color=color)
            dots.add(d)
            anims.append(MoveAlongPath(d, Line(a, b)))
    return anims, dots


def curve(points, color, width=5):
    vm = VMobject()
    vm.set_points_smoothly([np.array(p, dtype=float) for p in points])
    vm.set_stroke(color=color, width=width)
    return vm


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


class NeuralNetworksVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.neuron_scene()      # 02
        self.formula_scene()     # 03
        self.forward_scene()     # 04
        self.squash_scene()      # 05 sigmoid / tanh
        self.relu_scene()        # 06 ReLU + dead ReLU
        self.bend_scene()        # 07 why nonlinearity
        self.trap_scene()        # 08 linear collapse
        self.practice_scene()    # 09 choosing activations
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   DEEP LEARNING", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.15, 0])
        num = txt("27.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Neural Networks: Forward Pass & Activations",
                    size=46, weight=BOLD)
        if title.width > 11.6:
            title.scale_to_fit_width(11.6)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.45, 0])
        hook = txt("A hundred layers, no activation — still just a straight line?",
                   size=30, color=MUTED).move_to([0, 1.72, 0])
        in_pos = [[-4.9, y, 0] for y in (0.35, -0.7, -1.75)]
        hid_pos = [[-2.7, y, 0] for y in (0.7, -0.25, -1.2, -2.15)]
        out_pos = [[-0.5, y, 0] for y in (-0.25, -1.35)]
        e1 = edges_between(in_pos, hid_pos)
        e2 = edges_between(hid_pos, out_pos)
        nodes = VGroup(
            *[neuron(p, 0.34, BLUE) for p in in_pos],
            *[neuron(p, 0.34, ORANGE) for p in hid_pos],
            *[neuron(p, 0.34, GREEN) for p in out_pos],
        )
        c1 = chip("z = Wx + b", BLUE, w=3.1, h=0.78, size=32).move_to([3.6, 0.45, 0])
        c2 = chip("a = f(z)", ORANGE, w=3.1, h=0.78, size=32).move_to([3.6, -0.65, 0])
        sub = txt("weighted sum → bend → repeat", size=26, color=MUTED, font=MONO)
        sub.move_to([3.6, -1.65, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(e1), FadeIn(e2),
                  FadeIn(nodes), run_time=0.9)
        anims, dots = pulses(in_pos, hid_pos, BLUE)
        self.play(LaggedStart(*anims, lag_ratio=0.05, run_time=1.3))
        self.play(FadeOut(dots), run_time=0.2)
        anims, dots = pulses(hid_pos, out_pos, ORANGE)
        self.play(LaggedStart(*anims, lag_ratio=0.05, run_time=1.1))
        self.play(FadeOut(dots), run_time=0.2)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.7)
        self.say("The activation function is the small ingredient that matters.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, e1, e2, nodes, c1, c2, sub)

    # -- 02 one neuron --------------------------------------------------------
    def neuron_scene(self):
        self.mark("02")
        head = header("ONE NEURON", "Weighted sum, plus bias, then bend it")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        in_pos = [[-5.1, y, 0] for y in (1.05, 0.0, -1.05)]
        in_chips = VGroup(*[
            chip(f"x{i+1} = {X[i]:+.1f}", BLUE, w=2.3, h=0.72, size=28)
            .move_to(p) for i, p in enumerate(in_pos)])
        center = [-1.1, 0.0, 0]
        node = neuron(center, 0.78, ORANGE, "Σ + b", size=30)
        arrows = VGroup()
        wlabs = VGroup()
        for i, p in enumerate(in_pos):
            ar = Arrow([p[0] + 1.25, p[1], 0], [center[0] - 0.85, center[1], 0],
                       color=BLUE, stroke_width=4, buff=0.05,
                       max_tip_length_to_length_ratio=0.12)
            arrows.add(ar)
            mid = [(p[0] + 1.25 + center[0] - 0.85) / 2 - 0.15,
                   (p[1] + center[1]) / 2 + 0.38, 0]
            wlabs.add(txt(f"w{i+1}={W1[0][i]:+.1f}", size=24, color=YELLOW,
                          weight=BOLD, font=MONO).move_to(mid))
        bias = chip(f"bias b = {B1[0]:+.1f}", PURPLE, w=2.6, h=0.66, size=26)
        bias.move_to([-1.1, 1.65, 0])
        bias_ar = Arrow([-1.1, 1.28, 0], [-1.1, 0.85, 0], color=PURPLE,
                        stroke_width=4, buff=0.02,
                        max_tip_length_to_length_ratio=0.3)
        act = panel(2.5, 1.5).move_to([1.75, 0.0, 0])
        act_lab = VGroup(txt("activation", size=24, color=MUTED),
                         txt("f(z)", size=38, color=ORANGE, weight=BOLD, font=MONO))
        act_lab.arrange(DOWN, buff=0.12).move_to(act.get_center())
        a1 = Arrow([-0.25, 0, 0], [0.45, 0, 0], color=ORANGE, stroke_width=5,
                   buff=0.02, max_tip_length_to_length_ratio=0.25)
        a2 = Arrow([3.05, 0, 0], [3.85, 0, 0], color=GREEN, stroke_width=5,
                   buff=0.02, max_tip_length_to_length_ratio=0.25)
        out = neuron([4.85, 0, 0], 0.62, GREEN, f"{A1[0]:.2f}", size=30)
        out_lab = txt("a = ReLU(z)", size=24, color=GREEN, weight=BOLD,
                      font=MONO).move_to([4.85, -1.05, 0])
        calc = txt(f"z = 0.8(1.0) − 0.4(0.5) + 0.3(−1.0) + 0.1 = {Z1[0]:.2f}"
                   f"      a = max(0, z) = {A1[0]:.2f}",
                   size=29, color=YELLOW, weight=BOLD, font=MONO)
        if calc.width > 12.2:
            calc.scale_to_fit_width(12.2)
        calc.move_to([0, -2.25, 0])
        self.play(FadeIn(in_chips, shift=RIGHT * 0.15), run_time=0.7)
        self.say("Inputs in, each multiplied by a learned weight.")
        self.play(Create(arrows), FadeIn(wlabs), FadeIn(node, scale=0.7),
                  run_time=1.0)
        self.play(FadeIn(bias), Create(bias_ar), run_time=0.6)
        self.say("Add them up, add a bias — that sum is z.")
        self.play(Create(a1), FadeIn(act), FadeIn(act_lab), run_time=0.7)
        self.play(Create(a2), FadeIn(out, scale=0.7), FadeIn(out_lab), run_time=0.7)
        self.say("Then the activation bends z into the output a.")
        self.play(FadeIn(calc, shift=UP * 0.12), run_time=0.7)
        self.wait(1.8)
        self.finish(2)
        self.clear(head, in_chips, arrows, wlabs, node, bias, bias_ar,
                   act, act_lab, a1, a2, out, out_lab, calc)

    # -- 03 layer formula -------------------------------------------------------
    def formula_scene(self):
        self.mark("03")
        head = header("ONE LAYER, MATRIX FORM", "z = Wx + b, then a = f(z)")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("z = Wx + b        a = f(z)  (element by element)",
                      size=40, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.7, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("Zee equals W x plus b. Then a equals f of zee.")

        def vec_box(x, label, values, color, w=1.35, fmt="{:+.2f}"):
            pan = panel(w, 2.9).move_to([x, -0.75, 0])
            rows = VGroup(*[txt(fmt.format(v), size=25, color=color,
                                weight=BOLD, font=MONO) for v in values])
            rows.arrange(DOWN, buff=0.28).move_to(pan.get_center())
            lab = txt(label, size=26, color=color, weight=BOLD, font=MONO)
            lab.move_to([x, 0.95, 0])
            return VGroup(pan, rows, lab)

        wpan = panel(3.3, 2.9).move_to([-4.7, -0.75, 0])
        wrows = VGroup(*[txt(" ".join(f"{v:+.1f}" for v in row), size=23,
                             color=BLUE, weight=BOLD, font=MONO) for row in W1])
        wrows.arrange(DOWN, buff=0.28).move_to(wpan.get_center())
        wlab = txt("W  (4×3)", size=26, color=BLUE, weight=BOLD, font=MONO)
        wlab.move_to([-4.7, 0.95, 0])
        wbox = VGroup(wpan, wrows, wlab)
        xbox = vec_box(-2.4, "x", X, BLUE, w=1.15, fmt="{:+.1f}")
        # x has 3 entries; nudge its rows to centre of the taller panel
        plus = txt("+", size=40, color=MUTED, weight=BOLD, font=MONO)
        plus.move_to([-1.45, -0.75, 0])
        bbox = vec_box(-0.55, "b", B1, PURPLE, w=1.2, fmt="{:+.1f}")
        eq = txt("=", size=40, color=MUTED, weight=BOLD, font=MONO)
        eq.move_to([0.35, -0.75, 0])
        zbox = vec_box(1.35, "z", Z1, YELLOW, w=1.45)
        farrow = VGroup(
            Arrow([2.25, -0.75, 0], [3.25, -0.75, 0], color=ORANGE,
                  stroke_width=5, buff=0.02, max_tip_length_to_length_ratio=0.25),
            txt("ReLU", size=24, color=ORANGE, weight=BOLD, font=MONO)
            .move_to([2.75, -0.25, 0]),
        )
        abox = vec_box(4.25, "a = f(z)", A1, GREEN, w=1.55)
        note = txt("negative z → a = 0", size=24, color=RED, weight=BOLD,
                   font=MONO).move_to([4.25, -2.55, 0])
        self.play(FadeIn(wbox, shift=UP * 0.12), FadeIn(xbox, shift=UP * 0.12),
                  run_time=0.8)
        self.play(FadeIn(plus), FadeIn(bbox, shift=UP * 0.12), run_time=0.6)
        self.play(FadeIn(eq), FadeIn(zbox, shift=UP * 0.12), run_time=0.7)
        self.say("Four neurons, four weighted sums, computed at once.")
        self.play(Create(farrow[0]), FadeIn(farrow[1]), run_time=0.6)
        self.play(FadeIn(abox, shift=UP * 0.12), FadeIn(note), run_time=0.7)
        self.say("ReLU keeps positives, zeroes the negative one.")
        self.wait(1.8)
        self.finish(3)
        self.clear(head, formula, wbox, xbox, plus, bbox, eq, zbox, farrow,
                   abox, note)

    # -- 04 animated forward pass ----------------------------------------------
    def forward_scene(self):
        self.mark("04")
        head = header("FORWARD PASS", "Signals flow, neurons light up")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        in_pos = [[-4.7, y, 0] for y in (1.0, 0.0, -1.0)]
        hid_pos = [[0.0, y, 0] for y in (1.5, 0.5, -0.5, -1.5)]
        out_pos = [[4.7, y, 0] for y in (0.85, -0.85)]
        e1 = edges_between(in_pos, hid_pos)
        e2 = edges_between(hid_pos, out_pos)
        layer_labs = VGroup(
            txt("input x", size=25, color=BLUE, weight=BOLD, font=MONO)
            .move_to([-4.7, 2.05, 0]),
            txt("hidden · ReLU", size=25, color=ORANGE, weight=BOLD, font=MONO)
            .move_to([0.0, 2.3, 0]),
            txt("output · softmax", size=25, color=GREEN, weight=BOLD, font=MONO)
            .move_to([4.7, 1.9, 0]),
        )
        in_nodes = VGroup(*[neuron(p, 0.46, GREY) for p in in_pos])
        hid_nodes = VGroup(*[neuron(p, 0.46, GREY) for p in hid_pos])
        out_nodes = VGroup(*[neuron(p, 0.46, GREY) for p in out_pos])
        self.play(FadeIn(e1), FadeIn(e2), FadeIn(layer_labs),
                  FadeIn(in_nodes), FadeIn(hid_nodes), FadeIn(out_nodes),
                  run_time=0.8)
        in_lit = VGroup(*[neuron(p, 0.46, BLUE, f"{X[i]:+.1f}", size=26)
                          for i, p in enumerate(in_pos)])
        self.play(Transform(in_nodes, in_lit), run_time=0.6)
        self.say("Inputs light up: one, a half, minus one.")
        anims, dots = pulses(in_pos, hid_pos, BLUE)
        self.play(LaggedStart(*anims, lag_ratio=0.04, run_time=1.5))
        self.play(FadeOut(dots), run_time=0.2)
        hid_lit = VGroup()
        zlabs = VGroup()
        for i, p in enumerate(hid_pos):
            col = RED if A1[i] == 0 else ORANGE
            hid_lit.add(neuron(p, 0.46, col, f"{A1[i]:.2f}", size=26))
            zlabs.add(txt(f"z={Z1[i]:+.2f}", size=21, color=MUTED, font=MONO)
                      .move_to([p[0] + 1.25, p[1], 0]))
        self.play(Transform(hid_nodes, hid_lit), FadeIn(zlabs), run_time=0.9)
        self.say("Each hidden neuron sums, applies ReLU, passes a number on.")
        anims, dots = pulses(hid_pos, out_pos, ORANGE)
        self.play(LaggedStart(*anims, lag_ratio=0.04, run_time=1.4))
        self.play(FadeOut(dots), run_time=0.2)
        out_lit = VGroup(*[neuron(p, 0.46, GREEN, f"{P2[i]:.2f}", size=26)
                           for i, p in enumerate(out_pos)])
        olabs = VGroup(*[
            txt(f"z={Z2[i]:+.2f} → p={P2[i]:.2f}", size=22, color=GREEN,
                weight=BOLD, font=MONO).move_to([4.95, p[1] - 0.75, 0])
            for i, p in enumerate(out_pos)])
        self.play(Transform(out_nodes, out_lit), FadeIn(olabs), run_time=0.9)
        self.say("Softmax turns the output scores into probabilities.")
        self.wait(1.6)
        self.finish(4)
        self.clear(head, e1, e2, layer_labs, in_nodes, hid_nodes, out_nodes,
                   zlabs, olabs)

    # -- 05 sigmoid / tanh --------------------------------------------------------
    def _curve_panel(self, cx, title, formula_s, func, ymin, ymax, color,
                     y_ticks):
        pan = panel(5.9, 4.45).move_to([cx, -0.15, 0])
        title_t = txt(title, size=30, color=color, weight=BOLD, font=MONO)
        title_t.move_to([cx, 1.68, 0])
        form = txt(formula_s, size=24, color=MUTED, font=MONO)
        if form.width > 5.4:
            form.scale_to_fit_width(5.4)
        form.move_to([cx, 1.22, 0])
        ox, oy, w, h = cx - 2.25, -1.75, 4.5, 2.55
        def mp(z, y):
            return [ox + (z + 4) / 8 * w,
                    oy + (y - ymin) / (ymax - ymin) * h, 0]
        axes = VGroup(
            Line(mp(-4, ymin), mp(4, ymin), color=PANEL_EDGE, stroke_width=3),
            Line(mp(0, ymin), mp(0, ymax), color=PANEL_EDGE, stroke_width=2),
        )
        if ymin < 0 < ymax:
            zero = DashedLine(mp(-4, 0), mp(4, 0), color=MUTED,
                              stroke_width=2, dash_length=0.09)
            zero.set_stroke(opacity=0.5)
            axes.add(zero)
        for zv in (-4, 0, 4):
            axes.add(txt(str(zv), size=20, color=MUTED, font=MONO)
                     .move_to([mp(zv, ymin)[0], oy - 0.32, 0]))
        for yv, lab in y_ticks:
            axes.add(txt(lab, size=20, color=MUTED, font=MONO)
                     .move_to([ox - 0.42, mp(0, yv)[1], 0]))
        pts = [mp(z, func(z)) for z in np.linspace(-4, 4, 81)]
        crv = curve(pts, color)
        dot = Dot(pts[-1], radius=0.09, color=color)
        return VGroup(pan, title_t, form, axes), crv, dot, mp

    def squash_scene(self):
        self.mark("05")
        head = header("CLASSIC ACTIVATIONS", "Sigmoid and tanh squash the signal")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        left, sig_curve, sig_dot, _ = self._curve_panel(
            -3.25, "sigmoid σ(z)", "1 / (1 + exp(−z))  →  (0, 1)",
            sigmoid, 0.0, 1.0, BLUE, [(0.0, "0"), (1.0, "1")])
        right, tanh_curve, tanh_dot, _ = self._curve_panel(
            3.25, "tanh(z)", "→  (−1, 1), centered at 0",
            math.tanh, -1.0, 1.0, ORANGE, [(-1.0, "−1"), (0.0, "0"), (1.0, "1")])
        flat = txt("flat tails ⇒ gradient ≈ 0 ⇒ vanishing gradients",
                   size=26, color=RED, weight=BOLD, font=MONO)
        if flat.width > 12.0:
            flat.scale_to_fit_width(12.0)
        flat.move_to([0, -2.72, 0])
        self.play(FadeIn(left), FadeIn(right), run_time=0.7)
        self.play(Create(sig_curve), run_time=1.5)
        self.play(FadeIn(sig_dot, scale=0.6), run_time=0.3)
        self.say("Sigmoid squashes any number into zero to one.")
        self.play(Create(tanh_curve), run_time=1.5)
        self.play(FadeIn(tanh_dot, scale=0.6), run_time=0.3)
        self.say("Tanh squashes into minus one to one, centered at zero.")
        self.play(FadeIn(flat, shift=UP * 0.12), run_time=0.6)
        self.say("Both flatten at the extremes — gradients can vanish.")
        self.wait(1.6)
        self.finish(5)
        self.clear(head, left, right, sig_curve, sig_dot, tanh_curve,
                   tanh_dot, flat)

    # -- 06 ReLU ------------------------------------------------------------------
    def relu_scene(self):
        self.mark("06")
        head = header("THE MODERN DEFAULT", "ReLU: keep positives, zero negatives")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        left, relu_curve, relu_dot, mp = self._curve_panel(
            -3.25, "ReLU(z) = max(0, z)", "slope 0 for z<0 · slope 1 for z>0",
            lambda z: max(0.0, z), 0.0, 4.0, GREEN,
            [(0.0, "0"), (4.0, "4")])
        g0 = txt("slope 0", size=23, color=RED, weight=BOLD, font=MONO)
        g0.move_to([mp(-2.4, 0)[0], mp(-2.4, 0)[1] + 0.42, 0])
        g1 = txt("slope 1", size=23, color=GREEN, weight=BOLD, font=MONO)
        g1.move_to([mp(2.2, 2.2)[0] - 0.85, mp(2.2, 2.2)[1] + 0.15, 0])
        rpan = panel(5.6, 4.45).move_to([3.45, -0.15, 0])
        dead_title = txt("DEAD ReLU", size=28, color=RED, weight=BOLD, font=MONO)
        dead_title.move_to([3.45, 1.68, 0])
        dead_node = neuron([3.45, 0.55, 0], 0.55, RED, "0.00", size=28)
        dead_calc = VGroup(
            txt(f"z = {Z1[1]:+.2f}  →  a = 0", size=27, color=YELLOW,
                weight=BOLD, font=MONO),
            txt("gradient 0 ⇒ weights never update", size=24, color=MUTED),
            txt("stuck off for every input = dead", size=24, color=RED),
        ).arrange(DOWN, buff=0.28).move_to([3.45, -0.75, 0])
        if dead_calc.width > 5.2:
            dead_calc.scale_to_fit_width(5.2)
        variant = chip("fix: Leaky ReLU, slope 0.01 for z<0", BLUE,
                       w=5.1, h=0.66, size=23).move_to([3.45, -1.95, 0])
        self.play(FadeIn(left), run_time=0.7)
        self.play(Create(relu_curve), run_time=1.5)
        self.play(FadeIn(relu_dot, scale=0.6), FadeIn(g0), FadeIn(g1),
                  run_time=0.5)
        self.say("ReLU: cheap, and slope one for active neurons.")
        self.wait(1.2)
        self.play(FadeIn(rpan), FadeIn(dead_title), FadeIn(dead_node, scale=0.7),
                  run_time=0.8)
        self.play(FadeIn(dead_calc, shift=UP * 0.12), run_time=0.7)
        self.say("But stuck negative, it outputs zero forever: dead ReLU.")
        self.play(FadeIn(variant, shift=UP * 0.12), run_time=0.6)
        self.wait(1.6)
        self.finish(6)
        self.clear(head, left, relu_curve, relu_dot, g0, g1, rpan, dead_title,
                   dead_node, dead_calc, variant)

    # -- 07 why nonlinearity ---------------------------------------------------------
    def bend_scene(self):
        self.mark("07")
        head = header("WHY NONLINEARITY?", "Activations let layers bend the boundary")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        rng = np.random.default_rng(27)
        inner = []
        for _ in range(16):
            r = 0.52 * math.sqrt(rng.random()); t = rng.random() * 2 * math.pi
            inner.append((r * math.cos(t), r * math.sin(t)))
        outer = []
        for _ in range(24):
            r = 1.18 + 0.28 * rng.random(); t = rng.random() * 2 * math.pi
            outer.append((r * math.cos(t), r * math.sin(t)))

        def scatter(cx, cy, scale=1.05):
            g = VGroup()
            for x, y in inner:
                g.add(Dot([cx + scale * x, cy + scale * y, 0],
                          radius=0.085, color=BLUE))
            for x, y in outer:
                g.add(Dot([cx + scale * x, cy + scale * y, 0],
                          radius=0.085, color=ORANGE))
            return g

        lpan = panel(5.9, 4.45).move_to([-3.25, -0.15, 0])
        rpan = panel(5.9, 4.45).move_to([3.25, -0.15, 0])
        lt = txt("linear only: one straight cut", size=26, color=RED,
                 weight=BOLD, font=MONO).move_to([-3.25, 1.68, 0])
        rt = txt("with activations: boundary bends", size=26, color=GREEN,
                 weight=BOLD, font=MONO).move_to([3.25, 1.68, 0])
        for t_ in (lt, rt):
            if t_.width > 5.5:
                t_.scale_to_fit_width(5.5)
        lpts = scatter(-3.25, -0.45)
        rpts = scatter(3.25, -0.45)
        straight = Line([-5.1, -1.95, 0], [-1.4, 1.05, 0], color=RED,
                        stroke_width=5)
        ring = Ellipse(width=2 * 0.88 * 1.05, height=2 * 0.88 * 1.05,
                       color=GREEN, stroke_width=5).move_to([3.25, -0.45, 0])
        lnote = txt("classes stay mixed ✗", size=24, color=RED, weight=BOLD,
                    font=MONO).move_to([-3.25, -2.18, 0])
        rnote = txt("inner vs outer, separated ✓", size=24, color=GREEN,
                    weight=BOLD, font=MONO).move_to([3.25, -2.18, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(rt),
                  FadeIn(lpts), FadeIn(rpts), run_time=0.8)
        self.say("A ring around a disk: no straight line separates them.")
        self.play(Create(straight), FadeIn(lnote), run_time=0.9)
        self.wait(1.2)
        self.play(Create(ring), FadeIn(rnote), run_time=1.1)
        self.say("Each activation bends space, so layers can curve around data.")
        self.wait(3.2)
        self.finish(7)
        self.clear(head, lpan, rpan, lt, rt, lpts, rpts, straight, ring,
                   lnote, rnote)

    # -- 08 trap: linear collapse ------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE TRAP", "Stacked linear layers collapse into one")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        boxes = []
        specs = [("layer 1", "W₁x + b₁", BLUE), ("layer 2", "W₂(·) + b₂", ORANGE),
                 ("layer 3", "W₃(·) + b₃", PURPLE)]
        for j, (lab, expr, col) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.6, 1.9).move_to([x, 1.05, 0])
            g = VGroup(txt(lab, size=23, color=MUTED, font=MONO),
                       txt(expr, size=36, color=col, weight=BOLD, font=MONO),
                       txt("no activation ✗", size=23, color=RED, weight=BOLD,
                           font=MONO))
            g.arrange(DOWN, buff=0.18).move_to(card.get_center())
            boxes.append(VGroup(card, g))
        arrows = VGroup(*[
            Arrow([-4.15 + 4.15 * j + 1.9, 1.05, 0],
                  [-4.15 + 4.15 * (j + 1) - 1.9, 1.05, 0],
                  color=MUTED, stroke_width=5, buff=0.02,
                  max_tip_length_to_length_ratio=0.3) for j in range(2)])
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in boxes],
                              lag_ratio=0.25, run_time=1.1), FadeIn(arrows))
        self.say("Fifty linear layers, no activations anywhere.")
        algebra = VGroup(
            txt("W₂(W₁x + b₁) + b₂  =  (W₂W₁)x + (W₂b₁ + b₂)",
                size=36, color=YELLOW, weight=BOLD, font=MONO),
            txt("=  W′x + b′      one matrix, one bias",
                size=32, color=GREEN, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.3).move_to([0, -0.55, 0])
        if algebra.width > 12.2:
            algebra.scale_to_fit_width(12.2)
        self.play(FadeIn(algebra[0], shift=UP * 0.12), run_time=0.8)
        self.say("Expand it: products of matrices are just another matrix.")
        self.play(FadeIn(algebra[1], shift=UP * 0.12), run_time=0.7)
        wprows = "   ".join("[" + " ".join(f"{v:+.2f}" for v in row) + "]"
                             for row in WP)
        merged = chip(f"W′ = {wprows}   b′ = [{BP[0]:+.2f} {BP[1]:+.2f}]",
                      GREEN, w=11.4, h=0.78, size=26).move_to([0, -2.15, 0])
        self.play(FadeOut(VGroup(*boxes), shift=DOWN * 0.15), FadeOut(arrows),
                  run_time=0.7)
        self.play(FadeIn(merged, shift=UP * 0.12), run_time=0.7)
        self.say("Depth added nothing. That is why activations are not optional.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, algebra, merged)

    # -- 09 in practice ------------------------------------------------------------------
    def practice_scene(self):
        self.mark("09")
        head = header("IN PRACTICE", "Pick the activation for the job")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [
            ("HIDDEN", "ReLU", "or Leaky ReLU /\nGELU variant", BLUE),
            ("BINARY", "sigmoid", "one probability\nin (0, 1)", GREEN),
            ("MULTICLASS", "softmax", "probabilities\nsum to 1", ORANGE),
            ("REGRESSION", "linear", "no activation:\nany real value", YELLOW),
        ]
        cards = []
        for j, (lab, name, note, col) in enumerate(specs):
            x = -4.65 + 3.1 * j
            card = panel(2.9, 3.5).move_to([x, -0.05, 0])
            g = VGroup(txt(lab, size=22, color=MUTED, weight=BOLD, font=MONO),
                       txt(name, size=34, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            if g.width > 2.6:
                g.scale_to_fit_width(2.6)
            g.arrange(DOWN, buff=0.42).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Hidden layers: ReLU, or a close variant.")
        self.wait(1.6)
        self.play(FadeIn(cards[1], shift=UP * 0.15),
                  FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.say("Sigmoid for one probability, softmax for competing classes.")
        self.wait(1.6)
        self.play(FadeIn(cards[3], shift=UP * 0.15), run_time=0.7)
        self.say("Regression output: leave it linear.")
        self.wait(2.4)
        self.finish(9)
        self.clear(head, *cards)

    # -- 10 recap ---------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Weighted sum, bias, activation, repeat")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("z = Wx + b", "weighted sum\nplus bias", BLUE),
            ("a = f(z)", "activation bends it:\nReLU by default", ORANGE),
            ("REPEAT", "layer by layer;\nno f ⇒ collapses", GREEN),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=30, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Weighted sum, bias, activation — repeat layer by layer.")
        self.wait(2.0)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Fifty layers, zero activations — how powerful is it, and what fixes it?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: fifty layers, no activations. What breaks?")
        end = txt("Neural Networks: Forward Pass & Activations — 27 / 50",
                  size=24, color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
