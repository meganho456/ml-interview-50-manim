"""
ML Interview 50, #28: Backpropagation, Animated.

Draft:  manim -qm ml28_backpropagation.py BackpropVideo
Final:  manim -qh --frame_rate 30 ml28_backpropagation.py BackpropVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: the tiny neuron (x=2, w=0.5, b=0, a=tanh(wx+b), y=0,
L=0.5*(a-y)^2) and the branching example (h=1, p=2h, q=0.5*h^2, L=p*q)
are computed analytically in this file and asserted against central finite
differences at import time. The weight update and the post-update loss are
recomputed from the same functions. The large network in segment 07 is
illustrative structure only (no values claimed for it).
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, Dot, FadeIn, FadeOut,
    FadeTransform, LaggedStart, Line, Rectangle, RoundedRectangle, Scene,
    Text, Transform, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments.
SEG = [10.49, 10.27, 14.8, 10.96, 13.77, 12.9, 12.41, 10.59, 10.91, 12.41]

# ---- exact toy computations, finite-difference verified -------------------
X, W0, B, Y = 2.0, 0.5, 0.0, 0.0
LR = 0.1


def neuron(w):
    z = w * X + B
    a = math.tanh(z)
    return z, a, 0.5 * (a - Y) ** 2


Z, A, LOSS = neuron(W0)
DL_DA = A - Y
DA_DZ = 1.0 - A * A
DZ_DW = X
DL_DZ = DL_DA * DA_DZ
DL_DW = DL_DZ * DZ_DW
W1 = W0 - LR * DL_DW
Z1, A1, LOSS1 = neuron(W1)

_eps = 1e-6
_fd = (neuron(W0 + _eps)[2] - neuron(W0 - _eps)[2]) / (2 * _eps)
assert abs(_fd - DL_DW) < 1e-6, (_fd, DL_DW)


def branch(h):
    p = 2.0 * h
    q = 0.5 * h * h
    return p, q, p * q


H = 1.0
P, Q, BL = branch(H)
CONTRIB_P = Q * 2.0        # (dL/dp = q) * (dp/dh = 2)
CONTRIB_Q = P * H          # (dL/dq = p) * (dq/dh = h)
DL_DH = CONTRIB_P + CONTRIB_Q
_fd_b = (branch(H + _eps)[2] - branch(H - _eps)[2]) / (2 * _eps)
assert abs(_fd_b - DL_DH) < 1e-6, (_fd_b, DL_DH)
print(f"neuron z={Z:.4f} a={A:.4f} L={LOSS:.4f} dL/da={DL_DA:.4f} "
      f"da/dz={DA_DZ:.4f} dL/dz={DL_DZ:.4f} dL/dw={DL_DW:.4f} "
      f"w1={W1:.4f} L1={LOSS1:.4f} branch {CONTRIB_P}+{CONTRIB_Q}={DL_DH}")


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


def node(pos, label, sub=None, color=BLUE, r=0.58, size=32):
    c = Circle(radius=r, color=color, stroke_width=4)
    c.set_fill(color=PANEL, opacity=1.0).move_to(pos)
    if sub:
        g = VGroup(txt(label, size=size, weight=BOLD, font=MONO),
                   txt(sub, size=size - 8, color=color, weight=BOLD, font=MONO))
        g.arrange(DOWN, buff=0.05).move_to(pos)
    else:
        g = txt(label, size=size, weight=BOLD, font=MONO).move_to(pos)
    if g.width > 2 * r - 0.08:
        g.scale_to_fit_width(2 * r - 0.08)
        g.move_to(pos)
    return VGroup(c, g)


def edge(a, b, color=BLUE, width=5, buff=0.62):
    return Arrow(a, b, color=color, stroke_width=width, buff=buff,
                 max_tip_length_to_length_ratio=0.16)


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


def layer_net(cx, cy, layers, dx=1.9, dy=0.95, r=0.27):
    """Nodes+edges for a layered net; returns (edges, nodes, positions)."""
    pos = []
    for li, n in enumerate(layers):
        col = []
        for i in range(n):
            col.append([cx + (li - (len(layers) - 1) / 2) * dx,
                        cy + (i - (n - 1) / 2) * dy, 0])
        pos.append(col)
    edges = VGroup()
    for li in range(len(layers) - 1):
        for a in pos[li]:
            for b in pos[li + 1]:
                ln = Line(a, b, color=BLUE, stroke_width=2)
                ln.set_stroke(opacity=0.30)
                edges.add(ln)
    nodes = VGroup()
    cols = [BLUE, PURPLE, ORANGE, GREEN, RED]
    for li, col in enumerate(pos):
        for p in col:
            c = Circle(radius=r, color=cols[li % len(cols)], stroke_width=3.5)
            c.set_fill(color=PANEL, opacity=1.0).move_to(p)
            nodes.add(c)
    return edges, nodes, pos


class BackpropVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.intuition_scene()   # 02
        self.forward_scene()     # 03
        self.formula_scene()     # 04
        self.backward_scene()    # 05
        self.update_scene()      # 06
        self.big_scene()         # 07
        self.branch_scene()      # 08
        self.cost_scene()        # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   NEURAL NETWORKS", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("28.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Backpropagation", size=52, weight=BOLD)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.32, 0])
        hook = txt("One loss number — who gets the blame, and by how much?",
                   size=31, color=MUTED).move_to([0, 1.58, 0])
        edges, nodes, pos = layer_net(-0.9, -0.35, [3, 4, 4, 1], dx=2.0, dy=0.85)
        loss = chip("loss L", RED, w=2.0, h=0.74, size=30).move_to([5.15, -0.35, 0])
        larrow = edge(pos[3][0], [4.05, -0.35, 0], color=RED, buff=0.32)
        # one highlighted backward path, right to left
        path_pts = [pos[3][0], pos[2][1], pos[1][2], pos[0][1]]
        back = VGroup(*[edge(path_pts[i], path_pts[i + 1], color=ORANGE,
                             width=7, buff=0.34) for i in range(3)])
        c1 = chip("1,000,000 weights", BLUE, w=3.9, h=0.72, size=28)
        c1.move_to([-3.4, -2.52, 0])
        c2 = chip("1 backward sweep", ORANGE, w=3.9, h=0.72, size=28)
        c2.move_to([1.15, -2.52, 0])
        c3 = chip("every gradient", GREEN, w=3.2, h=0.72, size=28)
        c3.move_to([5.0, -2.52, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(edges), FadeIn(nodes),
                  run_time=0.9)
        self.play(FadeIn(loss, scale=0.8), Create(larrow), run_time=0.7)
        self.say("A million weights, one loss: which caused the error?")
        self.wait(1.4)
        self.play(LaggedStart(*[Create(a) for a in back], lag_ratio=0.35,
                              run_time=1.6))
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(c3, shift=UP * 0.12), run_time=0.8)
        self.say("Backpropagation: every gradient, in one backward sweep.")
        self.wait(1.8)
        self.finish(1)
        self.clear(badge, row, hook, edges, nodes, loss, larrow, back, c1, c2, c3)

    # -- 02 intuition ---------------------------------------------------------
    def intuition_scene(self):
        self.mark("02")
        head = header("THE IDEA", "Credit assignment, one local question at a time")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        xs = [-5.2, -2.6, 0.0, 2.6, 5.2]
        labels = ["x", "z", "a", "ŷ", "L"]
        cols = [BLUE, PURPLE, ORANGE, GREEN, RED]
        nodes = VGroup(*[node([x, 0.85, 0], lab, color=c, r=0.52)
                         for x, lab, c in zip(xs, labels, cols)])
        fwd = VGroup(*[edge([xs[i], 1.12, 0], [xs[i + 1], 1.12, 0],
                            color=BLUE, buff=0.55) for i in range(4)])
        flab = txt("FORWARD: compute values →", size=27, color=BLUE,
                   weight=BOLD, font=MONO).move_to([0, 1.95, 0])
        bwd = VGroup(*[edge([xs[i + 1], 0.30, 0], [xs[i], 0.30, 0],
                            color=ORANGE, buff=0.55) for i in range(4)])
        blab = txt("← BACKWARD: how much would L move?", size=27, color=ORANGE,
                   weight=BOLD, font=MONO).move_to([0, -0.42, 0])
        cards = []
        for j, (t, note, c) in enumerate([
                ("cache", "keep forward values\nfor the way back", BLUE),
                ("local derivative", "each node knows how\nits output responds", ORANGE),
                ("multiply + pass on", "chain rule, edge by\nedge, right to left", GREEN)]):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 1.55).move_to([x, -1.85, 0])
            g = VGroup(txt(t, size=26, color=c, weight=BOLD, font=MONO),
                       txt(note, size=22, color=MUTED))
            g.arrange(DOWN, buff=0.18).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(nodes), run_time=0.7)
        self.play(LaggedStart(*[Create(a) for a in fwd], lag_ratio=0.25,
                              run_time=1.3), FadeIn(flab))
        self.say("Forward: compute the loss, caching values on the way.")
        self.wait(1.6)
        self.play(LaggedStart(*[Create(a) for a in reversed(list(bwd))],
                              lag_ratio=0.25, run_time=1.5), FadeIn(blab))
        self.say("Backward: if this nudged up, how much would L move?")
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in cards],
                              lag_ratio=0.25, run_time=1.1))
        self.wait(2.0)
        self.finish(2)
        self.clear(head, nodes, fwd, flab, bwd, blab, *cards)

    # -- 03 forward pass --------------------------------------------------------
    def forward_scene(self):
        self.mark("03")
        head = header("FORWARD PASS", "One tiny neuron, with real numbers")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        xs = [-4.9, -1.65, 1.65, 4.9]
        specs = [("x", f"{X:.1f}", BLUE), ("z", f"{Z:.2f}", PURPLE),
                 ("a", f"{A:.3f}", ORANGE), ("L", f"{LOSS:.3f}", RED)]
        nodes = [node([x, 0.95, 0], lab, sub, color=c, r=0.66, size=36)
                 for x, (lab, sub, c) in zip(xs, specs)]
        ops = ["× w + b", "tanh", "½(a − y)²"]
        arrows = [edge([xs[i], 0.95, 0], [xs[i + 1], 0.95, 0], color=BLUE,
                       buff=0.72) for i in range(3)]
        oplabs = [txt(ops[i], size=27, color=YELLOW, weight=BOLD, font=MONO)
                  .move_to([(xs[i] + xs[i + 1]) / 2, 1.45, 0]) for i in range(3)]
        steps = [
            f"z = w·x + b = {W0} × {X:.0f} + {B:.0f} = {Z:.1f}",
            f"a = tanh(z) = tanh({Z:.1f}) ≈ {A:.3f}",
            f"L = ½(a − y)² = ½({A:.3f} − {Y:.0f})² ≈ {LOSS:.3f}",
        ]
        caps = ["Input x = 2, weight w = 0.5: z = w·x + b = 1.",
                "Activation a = tanh(z) ≈ 0.762. Cache it.",
                "Target y = 0, so the loss L ≈ 0.290."]
        given = chip("w = 0.5    b = 0    y = 0", YELLOW, w=5.2, h=0.72, size=28)
        given.move_to([0, 2.02, 0])
        self.play(FadeIn(given, shift=UP * 0.12), FadeIn(nodes[0], scale=0.8),
                  run_time=0.8)
        eq = None
        for i in range(3):
            new_eq = txt(steps[i], size=34, color=INK, weight=BOLD, font=MONO)
            if new_eq.width > 11.5:
                new_eq.scale_to_fit_width(11.5)
            new_eq.move_to([0, -1.15, 0])
            anims = [Create(arrows[i]), FadeIn(oplabs[i]),
                     FadeIn(nodes[i + 1], scale=0.8)]
            if eq is None:
                anims.append(FadeIn(new_eq, shift=UP * 0.12))
            else:
                anims.append(FadeTransform(eq, new_eq))
            self.play(*anims, run_time=1.0)
            eq = new_eq
            self.say(caps[i])
            self.wait(1.5)
        note = txt("every intermediate value is cached for the backward pass",
                   size=25, color=MUTED).move_to([0, -2.15, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.4)
        self.finish(3)
        self.clear(head, given, eq, note, *nodes, *arrows, *oplabs)

    # -- 04 chain-rule formula --------------------------------------------------
    def formula_scene(self):
        self.mark("04")
        head = header("THE CHAIN RULE", "Split one hard derivative into easy pieces")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        goal = txt("goal:   dL/dw   =   ?", size=40, color=YELLOW, weight=BOLD,
                   font=MONO).move_to([0, 1.95, 0])
        self.play(Write(goal), run_time=0.9)
        self.say("We want dL by dw: how the loss responds to the weight.")
        self.wait(1.2)
        factors = [
            ("dL/da", "loss → activation", "a − y", RED),
            ("da/dz", "activation → z", "1 − a²", ORANGE),
            ("dz/dw", "z → weight", "x", BLUE),
        ]
        cards = []
        for j, (f, meaning, local, c) in enumerate(factors):
            x = -4.15 + 4.15 * j
            card = panel(3.7, 2.5).move_to([x, 0.05, 0])
            g = VGroup(txt(f, size=44, color=c, weight=BOLD, font=MONO),
                       txt(meaning, size=24, color=MUTED),
                       txt(f"= {local}", size=32, color=INK, weight=BOLD,
                           font=MONO))
            g.arrange(DOWN, buff=0.28).move_to(card.get_center())
            cards.append(VGroup(card, g))
        times = VGroup(txt("×", size=44, weight=BOLD, font=MONO)
                       .move_to([-2.07, 0.05, 0]),
                       txt("×", size=44, weight=BOLD, font=MONO)
                       .move_to([2.07, 0.05, 0]))
        formula = txt("dL/dw  =  (dL/da) · (da/dz) · (dz/dw)", size=38,
                      color=GREEN, weight=BOLD, font=MONO)
        if formula.width > 11.8:
            formula.scale_to_fit_width(11.8)
        formula.move_to([0, -1.85, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.3, run_time=1.5), FadeIn(times))
        self.say("Three local pieces, each one easy on its own.")
        self.play(Write(formula), run_time=1.1)
        note = txt("backprop is just this, organized: chain rule + bookkeeping",
                   size=26, color=MUTED).move_to([0, -2.55, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.8)
        self.finish(4)
        self.clear(head, goal, times, formula, note, *cards)

    # -- 05 backward pass ---------------------------------------------------------
    def backward_scene(self):
        self.mark("05")
        head = header("BACKWARD PASS", "Gradients flow right to left, multiplying")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        xs = [-4.9, -1.65, 1.65, 4.9]
        specs = [("w", f"{W0}", BLUE), ("z", f"{Z:.1f}", PURPLE),
                 ("a", f"{A:.3f}", ORANGE), ("L", f"{LOSS:.3f}", RED)]
        nodes = VGroup(*[node([x, 1.05, 0], lab, sub, color=c, r=0.64, size=34)
                         for x, (lab, sub, c) in zip(xs, specs)])
        self.play(FadeIn(nodes), run_time=0.8)
        # (arrow from node i+1 to i, gradient chip, equation, caption)
        stages = [
            (2, f"dL/da = {DL_DA:.3f}", RED,
             f"dL/da = a − y = {A:.3f} − {Y:.0f} = {DL_DA:.3f}",
             "Start at the loss: dL by da is 0.762."),
            (1, f"dL/dz = {DL_DZ:.3f}", ORANGE,
             f"× da/dz = (1 − a²) = {DA_DZ:.3f}   →   {DL_DA:.3f} × {DA_DZ:.3f} = {DL_DZ:.3f}",
             "Multiply by the tanh derivative, 0.420: now 0.320."),
            (0, f"dL/dw = {DL_DW:.3f}", GREEN,
             f"× dz/dw = x = {X:.0f}   →   {DL_DZ:.3f} × {X:.0f} = {DL_DW:.3f}",
             "Multiply by x, which is 2: gradient 0.640."),
        ]
        shown = []
        eq = None
        for idx, chip_text, col, eq_text, cap in stages:
            arr = edge([xs[idx + 1], 0.55, 0], [xs[idx], 0.55, 0],
                       color=ORANGE, width=7, buff=0.70)
            c = chip(chip_text, col, w=3.0, h=0.72, size=28)
            c.move_to([xs[idx], -0.55, 0])
            new_eq = txt(eq_text, size=31, weight=BOLD, font=MONO)
            if new_eq.width > 11.8:
                new_eq.scale_to_fit_width(11.8)
            new_eq.move_to([0, -1.85, 0])
            anims = [Create(arr), FadeIn(c, scale=0.85)]
            anims.append(FadeIn(new_eq, shift=UP * 0.12) if eq is None
                         else FadeTransform(eq, new_eq))
            self.play(*anims, run_time=1.05)
            eq = new_eq
            shown += [arr, c]
            self.say(cap)
            self.wait(1.5)
        note = txt("positive gradient ⇒ increasing w increases L ⇒ step w down",
                   size=26, color=YELLOW, weight=BOLD).move_to([0, -2.58, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.4)
        self.finish(5)
        self.clear(head, nodes, eq, note, *shown)

    # -- 06 update step ------------------------------------------------------------
    def update_scene(self):
        self.mark("06")
        head = header("THE UPDATE", "Step downhill, then recompute")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        eq = txt(f"w  ←  w − η · dL/dw  =  {W0} − {LR} × {DL_DW:.3f}  =  {W1:.3f}",
                 size=38, color=YELLOW, weight=BOLD, font=MONO)
        if eq.width > 12.2:
            eq.scale_to_fit_width(12.2)
        eq.move_to([0, 1.85, 0])
        self.play(Write(eq), run_time=1.2)
        self.say("Learning rate 0.1: w moves from 0.5 to 0.436.")
        # number line for w
        lo, hi, y = 0.30, 0.60, 0.55
        def wx(v):
            return -5.6 + (v - lo) / (hi - lo) * 6.4
        line = Line([wx(lo), y, 0], [wx(hi), y, 0], color=PANEL_EDGE,
                    stroke_width=4)
        ticks = VGroup()
        for v in (0.3, 0.4, 0.5, 0.6):
            ticks.add(Line([wx(v), y - 0.14, 0], [wx(v), y + 0.14, 0],
                           color=MUTED, stroke_width=3))
            ticks.add(txt(f"{v:.1f}", size=22, color=MUTED, font=MONO)
                      .move_to([wx(v), y - 0.48, 0]))
        dot0 = Dot([wx(W0), y, 0], radius=0.14, color=BLUE)
        lab0 = txt(f"w = {W0}", size=26, color=BLUE, weight=BOLD, font=MONO)
        lab0.move_to([wx(W0) + 0.62, y + 0.52, 0])
        dot1 = Dot([wx(W1), y, 0], radius=0.14, color=GREEN)
        lab1 = txt(f"w = {W1:.3f}", size=26, color=GREEN, weight=BOLD, font=MONO)
        lab1.move_to([wx(W1) - 0.62, y + 0.52, 0])
        move = edge([wx(W0), y - 0.02, 0], [wx(W1), y - 0.02, 0],
                    color=ORANGE, width=7, buff=0.18)
        wlab = txt("weight w", size=24, color=MUTED, font=MONO)
        wlab.move_to([-2.4, y - 1.05, 0])
        self.play(FadeIn(line), FadeIn(ticks), FadeIn(dot0), FadeIn(lab0),
                  FadeIn(wlab), run_time=0.8)
        self.wait(0.8)
        self.play(Create(move), FadeIn(dot1, scale=0.7), FadeIn(lab1),
                  run_time=1.1)
        # loss bars, right side; heights proportional to loss
        base_y, scale = -1.55, 6.0
        bars = []
        for j, (val, lab, c) in enumerate([(LOSS, "before", RED),
                                           (LOSS1, "after", GREEN)]):
            x = 3.1 + 2.2 * j
            h = val * scale
            bar = Rectangle(width=1.35, height=h, stroke_color=c,
                            stroke_width=3, fill_color=c, fill_opacity=0.35)
            bar.move_to([x, base_y + h / 2, 0])
            bars.append(VGroup(
                bar,
                txt(f"{val:.3f}", size=28, color=c, weight=BOLD, font=MONO)
                .move_to([x, base_y + h + 0.38, 0]),
                txt(lab, size=24, color=MUTED).move_to([x, base_y - 0.42, 0])))
        blab = txt("loss L (recomputed forward)", size=24, color=MUTED)
        blab.move_to([4.2, 1.05, 0])
        self.play(FadeIn(bars[0], shift=UP * 0.12), FadeIn(blab), run_time=0.8)
        self.say("Recompute forward with the new w…")
        self.play(FadeIn(bars[1], shift=UP * 0.12), run_time=0.8)
        self.say("…and the loss falls: 0.290 to 0.247.")
        note = txt("η too large can overshoot — the gradient is only local",
                   size=25, color=MUTED).move_to([-2.4, -2.35, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.6)
        self.finish(6)
        self.clear(head, eq, line, ticks, dot0, lab0, dot1, lab1, move, wlab,
                   blab, note, *bars)

    # -- 07 big network / autodiff --------------------------------------------------
    def big_scene(self):
        self.mark("07")
        head = header("SCALING UP", "Same rule at every node: that is autodiff")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        edges, nodes, pos = layer_net(-3.55, -0.25, [3, 5, 5, 2], dx=1.75, dy=0.80,
                                      r=0.25)
        cache = VGroup()
        for li, lab in enumerate(["cache a⁽⁰⁾", "cache a⁽¹⁾", "cache a⁽²⁾", "ŷ"]):
            c = txt(lab, size=20, color=BLUE, weight=BOLD, font=MONO)
            c.move_to([pos[li][0][0], -2.35, 0])
            cache.add(c)
        flab = txt("forward →", size=25, color=BLUE, weight=BOLD, font=MONO)
        flab.move_to([-3.55, 2.02, 0])
        self.play(FadeIn(edges), FadeIn(nodes), FadeIn(flab), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in cache],
                              lag_ratio=0.25, run_time=1.0))
        self.say("Forward pass: cache every layer's activations.")
        self.wait(1.2)
        # backward arrows between layer columns
        back = VGroup()
        for li in range(3):
            y = 1.62
            back.add(edge([pos[li + 1][0][0] - 0.15, y, 0],
                          [pos[li][0][0] + 0.15, y, 0],
                          color=ORANGE, width=6, buff=0.05))
        blab = txt("← gradients δ", size=25, color=ORANGE, weight=BOLD, font=MONO)
        blab.move_to([-3.55, 2.02, 0])
        self.play(LaggedStart(*[Create(a) for a in reversed(list(back))],
                              lag_ratio=0.3, run_time=1.2),
                  FadeTransform(flab, blab))
        self.say("Backward: each node reuses its cache, multiplies locally.")
        rpan = panel(5.7, 4.35).move_to([3.7, -0.15, 0])
        formulas = VGroup(
            txt("per layer:", size=25, color=YELLOW, weight=BOLD, font=MONO),
            txt("δ⁽ˡ⁾ = (W⁽ˡ⁺¹⁾ᵀ δ⁽ˡ⁺¹⁾) ⊙ σ′(z⁽ˡ⁾)", size=27,
                weight=BOLD, font=MONO),
            txt("dL/dW⁽ˡ⁾ = δ⁽ˡ⁾ · (a⁽ˡ⁻¹⁾)ᵀ", size=27,
                weight=BOLD, font=MONO),
            txt("upstream gradient × local\nderivative, at every node", size=24,
                color=MUTED),
            txt("reverse-mode autodiff does\nthis bookkeeping for you", size=24,
                color=GREEN, weight=BOLD),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT)
        if formulas.width > 5.25:
            formulas.scale_to_fit_width(5.25)
        formulas.move_to(rpan.get_center())
        self.play(FadeIn(rpan), FadeIn(formulas, shift=UP * 0.12), run_time=0.9)
        self.say("No new idea — just bookkeeping, done by autodiff.")
        self.wait(1.8)
        self.finish(7)
        self.clear(head, edges, nodes, cache, back, blab, rpan, formulas)

    # -- 08 branching trap -------------------------------------------------------------
    def branch_scene(self):
        self.mark("08")
        head = header("THE TRAP", "A branching node sums its gradient paths")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        hpos, ppos, qpos, lpos = ([-4.9, 0.15, 0], [-0.6, 1.30, 0],
                                   [-0.6, -1.00, 0], [3.9, 0.15, 0])
        nodes = VGroup(
            node(hpos, "h", f"{H:.0f}", color=BLUE, r=0.62, size=34),
            node(ppos, "p", f"{P:.0f}", color=PURPLE, r=0.62, size=34),
            node(qpos, "q", f"{Q}", color=ORANGE, r=0.62, size=34),
            node(lpos, "L", f"{BL:.0f}", color=RED, r=0.62, size=34))
        fwd = VGroup(edge(hpos, ppos, color=BLUE, buff=0.68),
                     edge(hpos, qpos, color=BLUE, buff=0.68),
                     edge(ppos, lpos, color=BLUE, buff=0.68),
                     edge(qpos, lpos, color=BLUE, buff=0.68))
        oplabs = VGroup(
            txt("p = 2h", size=26, color=YELLOW, weight=BOLD, font=MONO)
            .move_to([-2.75, 1.20, 0]),
            txt("q = ½h²", size=26, color=YELLOW, weight=BOLD, font=MONO)
            .move_to([-2.75, -1.00, 0]),
            txt("L = p·q", size=26, color=YELLOW, weight=BOLD, font=MONO)
            .move_to([1.65, 0.15, 0]))
        self.play(FadeIn(nodes), run_time=0.7)
        self.play(LaggedStart(*[Create(a) for a in fwd], lag_ratio=0.2,
                              run_time=1.2), FadeIn(oplabs))
        self.say("h feeds two paths: p equals 2h, q equals half h squared.")
        self.wait(0.6)
        # backward contributions, one path at a time
        back_p = VGroup(edge(lpos, ppos, color=ORANGE, width=7, buff=0.72),
                        edge(ppos, hpos, color=ORANGE, width=7, buff=0.72))
        cp = chip(f"via p:  {Q} × 2 = {CONTRIB_P:.0f}", PURPLE, w=3.9, h=0.72,
                  size=28).move_to([3.4, 1.95, 0])
        self.play(LaggedStart(*[Create(a) for a in back_p], lag_ratio=0.3,
                              run_time=1.1), FadeIn(cp, scale=0.9))
        self.say("Via p: dL by dp is q, times dp by dh: contribution 1.")
        self.wait(0.5)
        back_q = VGroup(edge(lpos, qpos, color=GREEN, width=7, buff=0.72),
                        edge(qpos, hpos, color=GREEN, width=7, buff=0.72))
        cq = chip(f"via q:  {P:.0f} × {H:.0f} = {CONTRIB_Q:.0f}", GREEN, w=3.9,
                  h=0.72, size=28).move_to([-1.6, -2.05, 0])
        self.play(LaggedStart(*[Create(a) for a in back_q], lag_ratio=0.3,
                              run_time=1.1), FadeIn(cq, scale=0.9))
        self.say("Via q: dL by dq is p, times dq by dh: contribution 2.")
        total = chip(f"dL/dh = {CONTRIB_P:.0f} + {CONTRIB_Q:.0f} = {DL_DH:.0f}  ✓",
                     YELLOW, w=4.6, h=0.82, size=32).move_to([3.9, -2.05, 0])
        self.play(FadeIn(total, scale=0.85), run_time=0.8)
        self.say("Sum both paths — never pick one, never average.")
        self.wait(0.8)
        self.finish(8)
        self.clear(head, nodes, fwd, oplabs, back_p, back_q, cp, cq, total)

    # -- 09 cost vs finite differences ---------------------------------------------------
    def cost_scene(self):
        self.mark("09")
        head = header("WHY IT WINS", "All gradients for about one extra pass")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("FINITE DIFFERENCES", RED,
             "perturb one weight,\nre-run forward, repeat",
             "P parameters ⇒ P+1\nforward passes"),
            ("BACKPROPAGATION", GREEN,
             "one forward (cache),\none backward sweep",
             "P parameters ⇒ all P\ngradients at once"),
        ]
        for j, (title, c, note, cost) in enumerate(specs):
            x = -3.25 + 6.5 * j
            card = panel(6.0, 3.3).move_to([x, 0.35, 0])
            g = VGroup(txt(title, size=28, color=c, weight=BOLD, font=MONO),
                       txt(note, size=25, color=MUTED),
                       txt(cost, size=29, color=c, weight=BOLD, font=MONO))
            g.arrange(DOWN, buff=0.36).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("Finite differences: a fresh forward pass per weight.")
        self.wait(1.6)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("Backprop: one forward, one backward, every gradient.")
        note = VGroup(
            txt("still gradient-check a few weights numerically when you write your own layer",
                size=25, color=YELLOW, weight=BOLD),
            txt("the price: memory — cached activations for the backward pass",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.22).move_to([0, -1.95, 0])
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.7)
        self.wait(2.2)
        self.finish(9)
        self.clear(head, note, *cards)

    # -- 10 recap ---------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Forward, cache; backward, multiply and sum")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("FORWARD", "compute values,\ncache activations", BLUE),
            ("BACKWARD", "multiply local\nderivatives; sum\nat branches", ORANGE),
            ("UPDATE", "w ← w − η·dL/dw\nstep downhill", GREEN),
        ]
        cards = []
        for j, (title, note, c) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=27, color=c, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Forward and cache; backward, multiply, sum; step downhill.")
        self.wait(2.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("One weight is shared across every time step. How is its gradient computed?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: a weight shared across time steps — its gradient?")
        end = txt("Backpropagation — 28 / 50", size=24, color=MUTED,
                  font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
