"""
ML Interview 50, #34: Dropout & Weight Decay.

Draft:  manim -qm ml34_dropout_weight_decay.py DropoutWeightDecayVideo
Final:  manim -qh --frame_rate 30 ml34_dropout_weight_decay.py DropoutWeightDecayVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: dropout masks are seeded illustrative masks on hidden units only
(input/output always on). Expected-activation numbers are computed in-scene:
a=4, p=0.5, survivor a/(1-p)=8, E=0.5*8+0.5*0=4 (unscaled E=2). Ensemble
count 2^10=1024 is computed. Weight shrinkage is simulated in-scene as
decay-only w <- (1-eta*lambda) w with factor 0.92/step (gradient omitted,
flagged on screen); every bar/value shown is that simulation. Eval-trap
scores and the tuning U-curve are flagged illustrative on screen.
"""
import math
import os
import random
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Rectangle,
    RoundedRectangle, Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"
LCOL = [BLUE, ORANGE, PURPLE, GREEN]

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments.
SEG = [12.11, 10.96, 11.96, 11.96, 14.18, 12.28, 12.15, 13.11, 11.41, 12.05]

P_DROP = 0.5
ACT = 4.0
SURVIVOR = ACT / (1 - P_DROP)                 # 8.0
EXP_SCALED = (1 - P_DROP) * SURVIVOR + P_DROP * 0.0   # 4.0
EXP_UNSCALED = (1 - P_DROP) * ACT + P_DROP * 0.0      # 2.0
ENSEMBLE_N = 10
ENSEMBLE_COUNT = 2 ** ENSEMBLE_N              # 1024

W0 = [2.0, -1.5, 0.8, -0.3]
DECAY_FACTOR = 0.92                            # 1 - eta*lambda, per step
DECAY_STEPS = [0, 5, 10, 20]


def weights_at(step):
    return [w * DECAY_FACTOR ** step for w in W0]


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


# ---- network diagram --------------------------------------------------------
# masks: set of (layer_index, unit_index) switched OFF; hidden layers only.
MASKS = [
    {(1, 1), (1, 4), (2, 0), (2, 3), (2, 5)},
    {(1, 0), (1, 3), (1, 5), (2, 2), (2, 4)},
    {(1, 2), (1, 5), (2, 1), (2, 3), (2, 4)},
    {(1, 0), (1, 2), (2, 0), (2, 5)},
    set(),
]


def network(cx, cy, counts=(4, 6, 6, 3), dx=1.55, dy=0.62, r=0.21, off=frozenset()):
    pos = []
    x0 = cx - dx * (len(counts) - 1) / 2
    for li, n in enumerate(counts):
        layer = []
        for ui in range(n):
            layer.append([x0 + li * dx, cy + (ui - (n - 1) / 2) * dy, 0])
        pos.append(layer)
    edges = VGroup()
    for li in range(len(counts) - 1):
        for ui, a in enumerate(pos[li]):
            for vi, b in enumerate(pos[li + 1]):
                dead = (li, ui) in off or (li + 1, vi) in off
                ln = Line(a, b, color=GREY, stroke_width=1.6)
                ln.set_stroke(opacity=0.10 if dead else 0.42)
                edges.add(ln)
    nodes = VGroup()
    for li, layer in enumerate(pos):
        for ui, p in enumerate(layer):
            is_off = (li, ui) in off
            c = Circle(radius=r, color=GREY if is_off else LCOL[li % 4],
                       stroke_width=3)
            c.set_fill(color="#232C47" if is_off else LCOL[li % 4],
                       opacity=0.55 if is_off else 0.92)
            c.move_to(p)
            nodes.add(c)
            if is_off:
                x = txt("×", size=26, color=RED, weight=BOLD, font=MONO)
                x.move_to(p)
                nodes.add(x)
            else:
                nodes.add(Dot(p, radius=0.001, color=BG))  # keep structure stable
    return VGroup(edges, nodes)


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


class DropoutWeightDecayVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.mechanism_scene()   # 02
        self.coadapt_scene()     # 03
        self.ensemble_scene()    # 04
        self.scaling_scene()     # 05
        self.eval_trap_scene()   # 06
        self.decay_scene()       # 07
        self.adamw_scene()       # 08
        self.tuning_scene()      # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   REGULARIZATION", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("34.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Dropout & Weight Decay", size=52, weight=BOLD)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Switch neurons off at random — and get stronger?",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        net = network(-3.1, -0.85, dx=1.35, dy=0.55, r=0.20)
        c1 = chip("dropout: random masks", ORANGE, w=4.3, h=0.72, size=27).move_to([3.45, 0.35, 0])
        c2 = chip("weight decay: w → 0", BLUE, w=4.3, h=0.72, size=27).move_to([3.45, -0.65, 0])
        sub = txt("both fight overfitting", size=26, color=MUTED, font=MONO)
        sub.move_to([3.45, -1.6, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(net), run_time=0.8)
        self.wait(0.8)
        for m in MASKS[:2]:
            self.play(Transform(net, network(-3.1, -0.85, dx=1.35, dy=0.55,
                                             r=0.20, off=m)), run_time=0.85)
            self.wait(0.45)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.7)
        self.say("One adds noise, the other shrinks weights. Both fight overfitting.")
        self.wait(1.4)
        self.finish(1)
        self.clear(badge, row, hook, net, c1, c2, sub)

    # -- 02 mechanism ---------------------------------------------------------
    def mechanism_scene(self):
        self.mark("02")
        head = header("DROPOUT", "A fresh random mask every training step")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        pan = panel(8.1, 4.7).move_to([-2.15, -0.1, 0])
        net = network(-2.15, -0.1, dx=1.75, dy=0.66, r=0.23, off=MASKS[0])
        side = VGroup(
            txt("p = drop prob.", size=27, color=YELLOW, weight=BOLD, font=MONO),
            txt("keep each hidden unit\nwith prob. 1 − p", size=25, color=INK),
            txt("zero the rest  (×)", size=25, color=RED, font=MONO),
            txt("input / output:\nusually left on", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([4.45, 0.25, 0])
        step = chip("step 1", ORANGE, w=2.4, size=28).move_to([4.45, -2.05, 0])
        self.play(FadeIn(pan), FadeIn(net), FadeIn(side, shift=UP * 0.12), run_time=0.8)
        self.say("Keep each hidden unit with probability one minus p; zero the rest.")
        self.wait(1.0)
        for i, m in enumerate(MASKS[1:4], start=2):
            new_step = chip(f"step {i}", ORANGE, w=2.4, size=28).move_to([4.45, -2.05, 0])
            self.play(Transform(net, network(-2.15, -0.1, dx=1.75, dy=0.66,
                                             r=0.23, off=m)),
                      FadeTransform(step, new_step), run_time=0.95)
            step = new_step
            if i == 2:
                self.say("New mask, new thinned network — every single step.")
            self.wait(0.9)
        self.finish(2)
        self.clear(head, pan, net, side, step)

    # -- 03 co-adaptation -------------------------------------------------------
    def coadapt_scene(self):
        self.mark("03")
        head = header("WHY IT WORKS", "No neuron can rely on one partner")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # left: fragile chain
        lpan = panel(5.9, 4.55).move_to([-3.25, -0.15, 0])
        rpan = panel(5.9, 4.55).move_to([3.25, -0.15, 0])
        lt = txt("WITHOUT DROPOUT", size=25, color=RED, weight=BOLD, font=MONO).move_to([-3.25, 1.68, 0])
        rt = txt("WITH DROPOUT", size=25, color=GREEN, weight=BOLD, font=MONO).move_to([3.25, 1.68, 0])
        # fragile: A-B thick, others faint; B crossed out at the end
        a_pos, b_pos, out_pos = [-5.2, 0.55, 0], [-3.25, 0.55, 0], [-1.35, 0.55, 0]
        faint = VGroup()
        for y in (-0.75, -1.45):
            faint.add(Circle(radius=0.24, color=GREY, stroke_width=3)
                      .set_fill(GREY, opacity=0.35).move_to([-3.25, y, 0]))
            faint.add(Line(a_pos, [-3.25, y, 0], color=GREY, stroke_width=2)
                      .set_stroke(opacity=0.3))
            faint.add(Line([-3.25, y, 0], out_pos, color=GREY, stroke_width=2)
                      .set_stroke(opacity=0.3))
        thick = VGroup(
            Line(a_pos, b_pos, color=ORANGE, stroke_width=9),
            Line(b_pos, out_pos, color=ORANGE, stroke_width=9),
            Circle(radius=0.27, color=BLUE, stroke_width=3).set_fill(BLUE, 0.92).move_to(a_pos),
            Circle(radius=0.27, color=ORANGE, stroke_width=3).set_fill(ORANGE, 0.92).move_to(b_pos),
            Circle(radius=0.27, color=GREEN, stroke_width=3).set_fill(GREEN, 0.92).move_to(out_pos),
            txt("one fragile path", size=24, color=RED, font=MONO).move_to([-3.25, -2.05, 0]),
        )
        # robust: many medium paths, one crossed
        robust = VGroup()
        ra, rout = [1.3, 0.0, 0], [5.2, 0.0, 0]
        mids = [[3.25, 1.1, 0], [3.25, 0.35, 0], [3.25, -0.4, 0], [3.25, -1.15, 0]]
        for j, mp_ in enumerate(mids):
            dead = (j == 1)
            col = GREY if dead else PURPLE
            robust.add(Line(ra, mp_, color=col, stroke_width=4).set_stroke(opacity=0.25 if dead else 0.85))
            robust.add(Line(mp_, rout, color=col, stroke_width=4).set_stroke(opacity=0.25 if dead else 0.85))
            c = Circle(radius=0.24, color=col, stroke_width=3)
            c.set_fill("#232C47" if dead else PURPLE, opacity=0.6 if dead else 0.92).move_to(mp_)
            robust.add(c)
            if dead:
                robust.add(txt("×", size=26, color=RED, weight=BOLD, font=MONO).move_to(mp_))
        robust.add(Circle(radius=0.27, color=BLUE, stroke_width=3).set_fill(BLUE, 0.92).move_to(ra))
        robust.add(Circle(radius=0.27, color=GREEN, stroke_width=3).set_fill(GREEN, 0.92).move_to(rout))
        robust.add(txt("redundant, robust features", size=24, color=GREEN, font=MONO).move_to([3.25, -2.05, 0]))
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(rt), run_time=0.7)
        self.play(FadeIn(faint), FadeIn(thick), run_time=0.9)
        self.say("Without dropout, units co-adapt into one fragile combination.")
        self.wait(1.2)
        cross = VGroup(
            txt("×", size=54, color=RED, weight=BOLD, font=MONO).move_to(b_pos),
            txt("partner gone ⇒ path broken", size=23, color=RED, weight=BOLD).move_to([-3.25, 1.12, 0]),
        )
        self.play(FadeIn(cross, scale=0.7), run_time=0.7)
        self.wait(1.0)
        self.play(FadeIn(robust), run_time=0.9)
        self.say("With dropout, features must work on their own — redundancy wins.")
        self.wait(1.6)
        self.finish(3)
        self.clear(head, lpan, rpan, lt, rt, faint, thick, cross, robust)

    # -- 04 ensemble ------------------------------------------------------------
    def ensemble_scene(self):
        self.mark("04")
        head = header("ENSEMBLE VIEW", "2ⁿ masks = 2ⁿ thinned subnetworks")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        minis = VGroup()
        rng = random.Random(34)
        for j in range(4):
            cx = -4.85 + 3.25 * j
            off = {(li, ui) for li in (1, 2) for ui in range(4) if rng.random() < 0.5}
            pan = panel(3.0, 2.9).move_to([cx, 0.75, 0])
            net = network(cx, 0.85, counts=(3, 4, 4, 2), dx=0.62, dy=0.5, r=0.14, off=off)
            lab = txt(f"mask {j + 1}", size=22, color=MUTED, font=MONO).move_to([cx, -0.42, 0])
            minis.add(VGroup(pan, net, lab))
        self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.15) for m in minis],
                              lag_ratio=0.25, run_time=1.4))
        self.say("Each mask is a different thinned subnetwork, sharing weights.")
        formula = txt(f"n = {ENSEMBLE_N} units  ⇒  2^{ENSEMBLE_N} = {ENSEMBLE_COUNT:,} masks",
                      size=36, color=YELLOW, weight=BOLD, font=MONO).move_to([0, -1.35, 0])
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        note = txt("train: sample masks  •  predict: full net ≈ average of all",
                   size=26, color=GREEN, font=MONO)
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        note.move_to([0, -2.15, 0])
        self.play(Write(formula), run_time=1.1)
        self.say(f"Ten units already give {ENSEMBLE_COUNT:,} possible subnetworks.")
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.7)
        self.wait(1.8)
        self.finish(4)
        self.clear(head, minis, formula, note)

    # -- 05 inverted scaling ------------------------------------------------------
    def scaling_scene(self):
        self.mark("05")
        head = header("INVERTED DROPOUT", "Scale survivors so the mean survives")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("train:  y = mask · a / (1 − p)        eval:  y = a",
                      size=34, color=YELLOW, weight=BOLD, font=MONO).move_to([0, 1.98, 0])
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        self.play(Write(formula), run_time=1.1)
        self.say("Inverted dropout divides survivors by one minus p, in training.")
        cols = []
        specs = [
            ("NO SCALING", RED,
             [f"keep (½):  {ACT:.0f}", "drop (½):  0",
              f"E[y] = {EXP_UNSCALED:.0f}  ≠ a"]),
            ("INVERTED  ✓", GREEN,
             [f"keep (½):  {ACT:.0f}/(1−½) = {SURVIVOR:.0f}", "drop (½):  0",
              f"E[y] = ½·{SURVIVOR:.0f} = {EXP_SCALED:.0f} = a"]),
            ("EVAL", BLUE,
             ["all units on", f"y = a = {ACT:.0f}", "no rescaling needed"]),
        ]
        for j, (title, col, lines) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.1).move_to([x, -0.55, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       *[txt(s, size=25, color=INK if i < 2 else col,
                             weight=BOLD if i == 2 else None, font=MONO)
                         for i, s in enumerate(lines)])
            g.arrange(DOWN, buff=0.34)
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            g.move_to(card.get_center())
            cols.append(VGroup(card, g))
        ahead = txt(f"example: activation a = {ACT:.0f},  p = {P_DROP}",
                    size=25, color=MUTED, font=MONO).move_to([0, 1.32, 0])
        self.play(FadeIn(ahead), run_time=0.5)
        self.play(FadeIn(cols[0], shift=UP * 0.15), run_time=0.7)
        self.say("Unscaled, the expected activation halves — a train-test mismatch.")
        self.wait(0.9)
        self.play(FadeIn(cols[1], shift=UP * 0.15), run_time=0.7)
        self.say("Survivors double, the expectation is unchanged, eval stays clean.")
        self.play(FadeIn(cols[2], shift=UP * 0.15), run_time=0.7)
        self.wait(1.6)
        self.finish(5)
        self.clear(head, formula, ahead, *cols)

    # -- 06 eval trap ---------------------------------------------------------------
    def eval_trap_scene(self):
        self.mark("06")
        head = header("THE CLASSIC TRAP", "Forgetting eval mode at test time")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(5.9, 4.55).move_to([-3.25, -0.15, 0])
        rpan = panel(5.9, 4.55).move_to([3.25, -0.15, 0])
        lt = txt("model.train()  ✗", size=27, color=RED, weight=BOLD, font=MONO).move_to([-3.25, 1.68, 0])
        rt = txt("model.eval()  ✓", size=27, color=GREEN, weight=BOLD, font=MONO).move_to([3.25, 1.68, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(rt), run_time=0.7)
        net_l = network(-3.25, 0.28, counts=(3, 5, 5, 2), dx=1.05, dy=0.46, r=0.17, off=MASKS[0])
        # masks above index layer sizes 6; rebuild a mask valid for 5-wide layers
        masks5 = [{(1, 1), (1, 4), (2, 0), (2, 3)},
                  {(1, 0), (1, 3), (2, 2), (2, 4)},
                  {(1, 2), (2, 1), (2, 4)}]
        net_l = network(-3.25, 0.28, counts=(3, 5, 5, 2), dx=1.05, dy=0.46, r=0.17, off=masks5[0])
        scores = [0.62, 0.48, 0.71]   # illustrative, flagged on screen
        score_chip = chip(f"same input → {scores[0]:.2f}", RED, w=4.2, size=27).move_to([-3.25, -1.55, 0])
        self.play(FadeIn(net_l), FadeIn(score_chip), run_time=0.8)
        self.say("Dropout still on at test time? Predictions turn random.")
        for i in (1, 2):
            new_chip = chip(f"same input → {scores[i]:.2f}", RED, w=4.2, size=27).move_to([-3.25, -1.55, 0])
            self.play(Transform(net_l, network(-3.25, 0.28, counts=(3, 5, 5, 2),
                                               dx=1.05, dy=0.46, r=0.17, off=masks5[i])),
                      FadeTransform(score_chip, new_chip), run_time=0.9)
            score_chip = new_chip
            self.wait(0.7)
        net_r = network(3.25, 0.28, counts=(3, 5, 5, 2), dx=1.05, dy=0.46, r=0.17)
        stable = chip("same input → 0.78, every run", GREEN, w=5.0, size=26).move_to([3.25, -1.55, 0])
        note = txt("scores illustrative  •  batch norm switches in eval() too",
                   size=23, color=MUTED, font=MONO).move_to([0, -2.62, 0])
        self.play(FadeIn(net_r), FadeIn(stable), run_time=0.8)
        self.say("Model dot eval: all units on, deterministic. Check batch norm too.")
        self.play(FadeIn(note), run_time=0.5)
        self.wait(1.6)
        self.finish(6)
        self.clear(head, lpan, rpan, lt, rt, net_l, score_chip, net_r, stable, note)

    # -- 07 weight decay --------------------------------------------------------------
    def decay_bars(self, step):
        ws = weights_at(step)
        x_zero, scale = -1.4, 1.55
        g = VGroup()
        for i, (w, w_init) in enumerate(zip(ws, W0)):
            y = 1.05 - i * 0.78
            col = BLUE if w >= 0 else ORANGE
            bar = Rectangle(width=max(abs(w) * scale, 0.02), height=0.44,
                            stroke_color=col, stroke_width=2,
                            fill_color=col, fill_opacity=0.75)
            bar.move_to([x_zero + (abs(w) * scale / 2) * (1 if w >= 0 else -1), y, 0])
            g.add(bar)
            lab = txt(f"w{i+1} = {w:+.2f}", size=25, color=INK, font=MONO)
            lab.move_to([3.55, y, 0])
            g.add(lab)
        return g

    def decay_scene(self):
        self.mark("07")
        head = header("WEIGHT DECAY", "Every update also pulls weights to zero")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("w  ←  w − η·λ·w   =   (1 − ηλ)·w      (+ gradient step)",
                      size=33, color=YELLOW, weight=BOLD, font=MONO).move_to([0, 2.0, 0])
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        self.play(Write(formula), run_time=1.1)
        axis = Line([-1.4, 1.55, 0], [-1.4, -1.75, 0], color=PANEL_EDGE, stroke_width=3)
        zero = txt("0", size=24, color=MUTED, font=MONO).move_to([-1.68, 1.42, 0])
        # ghost outlines at initial lengths
        ghosts = VGroup()
        for i, w in enumerate(W0):
            y = 1.05 - i * 0.78
            gh = Rectangle(width=abs(w) * 1.55, height=0.44, stroke_color=GREY,
                           stroke_width=2, fill_opacity=0)
            gh.set_stroke(opacity=0.55)
            gh.move_to([-1.4 + (abs(w) * 1.55 / 2) * (1 if w >= 0 else -1), y, 0])
            ghosts.add(gh)
        bars = self.decay_bars(0)
        step_chip = chip("step 0", BLUE, w=2.4, size=28).move_to([-5.2, 0.55, 0])
        note = txt("decay-only simulation\nfactor 0.92/step\n(gradient omitted;\nλ sets the pull)",
                   size=23, color=MUTED).move_to([-5.2, -1.05, 0])
        if note.width > 2.45:
            note.scale_to_fit_width(2.45)
        self.play(FadeIn(axis), FadeIn(zero), FadeIn(ghosts), FadeIn(bars),
                  FadeIn(step_chip), FadeIn(note), run_time=0.9)
        self.say("Decay pulls each weight toward zero, in proportion to its size.")
        self.wait(0.9)
        for step in DECAY_STEPS[1:]:
            new_chip = chip(f"step {step}", BLUE, w=2.4, size=28).move_to([-5.2, 0.55, 0])
            self.play(Transform(bars, self.decay_bars(step)),
                      FadeTransform(step_chip, new_chip), run_time=1.15)
            step_chip = new_chip
            if step == 10:
                self.say("Big weights shrink fastest in absolute terms; signs stay.")
            self.wait(0.8)
        self.finish(7)
        self.clear(head, formula, axis, zero, ghosts, bars, step_chip, note)

    # -- 08 L2 / Adam / AdamW ------------------------------------------------------------
    def adamw_scene(self):
        self.mark("08")
        head = header("L2, ADAM, ADAMW", "Equivalent for SGD — not for Adam")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [
            ("SGD + L2  ✓", GREEN,
             ["loss + (λ/2)·‖w‖²", "gradient gains + λw", "= weight decay"]),
            ("ADAM + L2  ✗", RED,
             ["λw enters the gradient", "then gets rescaled", "by adaptive rates"]),
            ("AdamW  ✓", BLUE,
             ["decay applied directly:", "w −= η·λ·w", "decoupled from gradient"]),
        ]
        cards = []
        for j, (title, col, lines) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.3).move_to([x, 0.15, 0])
            g = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                       *[txt(s, size=24, color=INK, font=MONO) for s in lines])
            g.arrange(DOWN, buff=0.36)
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            g.move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("For plain S G D, weight decay equals an L two penalty.")
        self.wait(1.1)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("With Adam it does not: adaptive scaling distorts the decay.")
        self.wait(1.1)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        note = txt("interview line: “AdamW = Adam + decoupled weight decay”",
                   size=27, color=YELLOW, weight=BOLD).move_to([0, -2.15, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("Adam W decouples decay from the gradient — that is the fix.")
        self.wait(1.4)
        self.finish(8)
        self.clear(head, note, *cards)

    # -- 09 tuning / what to decay ---------------------------------------------------------
    def tuning_scene(self):
        self.mark("09")
        head = header("IN PRACTICE", "Decay matrices; tune p and λ")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        rows = VGroup(
            txt("DECAY  ✓", size=26, color=GREEN, weight=BOLD, font=MONO),
            txt("weight matrices", size=26, color=INK),
            txt("SKIP  (common practice)", size=26, color=ORANGE, weight=BOLD, font=MONO),
            txt("biases", size=26, color=INK),
            txt("norm scale / shift (γ, β)", size=26, color=INK),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([-3.6, 0.35, 0])
        lpan = panel(5.6, 4.4).move_to([-3.6, 0.1, 0])
        # illustrative U-curve: val error vs regularization strength
        rpan = panel(6.3, 4.4).move_to([3.25, 0.1, 0])
        ox, oy, w, h = 0.85, -1.45, 4.7, 3.1
        axes = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("val error", size=22, color=MUTED, font=MONO).move_to([ox + 0.75, oy + h + 0.25, 0]),
            txt("regularization →", size=22, color=MUTED, font=MONO).move_to([ox + w / 2, oy - 0.42, 0]),
            txt("overfit", size=23, color=RED, weight=BOLD, font=MONO).move_to([ox + 1.0, oy + 2.45, 0]),
            txt("underfit", size=23, color=RED, weight=BOLD, font=MONO).move_to([ox + w - 1.0, oy + 2.45, 0]),
            txt("sweet spot", size=23, color=GREEN, weight=BOLD, font=MONO).move_to([ox + w / 2, oy + 0.9, 0]),
        )
        pts = []
        for i in range(41):
            t = i / 40
            yv = 0.18 + 2.6 * (t - 0.5) ** 2     # illustrative parabola
            pts.append([ox + t * w, oy + yv * h, 0])
        curve = VMobject()
        curve.set_points_smoothly(pts)
        curve.set_stroke(color=YELLOW, width=5)
        best = Dot([ox + w / 2, oy + 0.18 * h, 0], radius=0.1, color=GREEN)
        ill = txt("curve illustrative", size=21, color=MUTED, font=MONO).move_to([4.9, 1.95, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(rows, shift=UP * 0.12), run_time=0.8)
        self.say("Common practice: decay weight matrices, not biases or norm parameters.")
        self.play(FadeIn(axes), Create(curve), FadeIn(best), FadeIn(ill), run_time=1.3)
        self.say("Too little overfits; too much underfits. Tune p and lambda.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, lpan, rpan, rows, axes, curve, best, ill)

    # -- 10 recap ----------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Random masks, calibrated scale, shrinking weights")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("DROPOUT", "fresh mask each step;\nensemble of subnetworks", ORANGE),
            ("INVERTED SCALE", "survivors ÷ (1 − p);\neval: all on, model.eval()", GREEN),
            ("WEIGHT DECAY", "w pulled to 0;\nAdamW decouples it", BLUE),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3)
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            g.move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Dropout masks, inverted scaling, decay with Adam W.")
        self.wait(2.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Validation predictions change every run. What do you check first?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: predictions change every run — what do you check first?")
        end = txt("Dropout & Weight Decay — 34 / 50", size=24, color=MUTED,
                  font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
