"""
ML Interview 50, #32: Learning-Rate Schedules & Warmup.

Draft:  manim -qm ml32_lr_schedules.py LRSchedulesVideo
Final:  manim -qh --frame_rate 30 ml32_lr_schedules.py LRSchedulesVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: the bouncing-vs-settling scenes actually simulate stochastic
gradient descent in this file on the 1-D quadratic f(x) = x^2 (gradient
2x + Gaussian noise, sd 1.6, seed 32, x0 = 2.6, 120 steps). Both runs use
the SAME noise sequence and the same peak rate eta0 = 0.22; one keeps it
constant, the other cosine-decays it to zero. Mean loss over the last 30
steps is computed from those trajectories and shown on screen. All schedule
curves (step, exponential, cosine, warmup+cosine) are plotted from their
formulas. The no-warmup spike (scene 06) and the LR range-test loss curve
(scene 07) are schematic illustrations, labelled as such on screen; they are
not measurements from a real model.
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

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments.
SEG = [10.15, 12.28, 9.68, 13.77, 11.53, 11.64, 9.66, 10.72, 11.34, 11.19]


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


# ---- actual SGD simulation on f(x) = x^2 -----------------------------------
ETA0, NOISE_SD, STEPS, X0 = 0.22, 1.6, 120, 2.6
_rng = random.Random(32)
NOISES = [_rng.gauss(0, NOISE_SD) for _ in range(STEPS)]


def simulate(schedule):
    """schedule(t) -> eta. Returns [x0, x1, ..., x_STEPS]."""
    x, xs = X0, [X0]
    for t, n in enumerate(NOISES):
        x = x - schedule(t) * (2 * x + n)
        xs.append(x)
    return xs


XS_CONST = simulate(lambda t: ETA0)
XS_COS = simulate(lambda t: ETA0 * 0.5 * (1 + math.cos(math.pi * t / (STEPS - 1))))


def mean_tail_loss(xs, k=30):
    return sum(x * x for x in xs[-k:]) / k


LOSS_CONST, LOSS_COS = mean_tail_loss(XS_CONST), mean_tail_loss(XS_COS)


# ---- schedule formulas (normalized peak = 1) --------------------------------
def eta_step(u):        # u = t/T in [0,1], halve at quarters
    return 0.5 ** min(3, int(u * 4))


def eta_exp(u):         # gamma^t with gamma chosen so eta(T) ~ 0.05
    return 0.05 ** u


def eta_cos(u, floor=0.1):
    return floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * u))


def eta_warm_cos(u, warm=0.10, floor=0.1):
    if u < warm:
        return u / warm
    return eta_cos((u - warm) / (1 - warm), floor)


# ---- plot helpers ------------------------------------------------------------
def curve(pts, color, width=5, smooth=True):
    m = VMobject()
    if smooth:
        m.set_points_smoothly(pts)
    else:
        m.set_points_as_corners(pts)
    m.set_stroke(color=color, width=width)
    return m


def plot_pts(fn, ox, oy, w, h, n=120, umax=1.0, ymax=1.08):
    return [[ox + (i / n) * w, oy + fn((i / n) * umax) / ymax * h, 0]
            for i in range(n + 1)]


def axes(ox, oy, w, h, xlabel=None, ylabel=None):
    g = VGroup(
        Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
        Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
    )
    if xlabel:
        g.add(txt(xlabel, size=21, color=MUTED, font=MONO)
              .move_to([ox + w / 2, oy - 0.34, 0]))
    if ylabel:
        lab = txt(ylabel, size=21, color=MUTED, font=MONO)
        lab.move_to([ox + 0.42, oy + h + 0.30, 0])
        g.add(lab)
    return g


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


class LRSchedulesVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.bounce_scene()      # 02
        self.tradeoff_scene()    # 03
        self.decays_scene()      # 04
        self.warmup_scene()      # 05
        self.why_warmup_scene()  # 06
        self.range_test_scene()  # 07
        self.traps_scene()       # 08
        self.budget_scene()      # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   OPTIMIZATION", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("32.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Learning-Rate Schedules & Warmup", size=50, weight=BOLD)
        if title.width > 11.4:
            title.scale_to_fit_width(11.4)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Same model, same data, same peak — only the schedule changes.",
                   size=30, color=MUTED).move_to([0, 1.62, 0])
        chips = VGroup(
            chip("same model", BLUE, w=2.7, h=0.7, size=27),
            chip("same data", PURPLE, w=2.7, h=0.7, size=27),
            chip("same peak η", ORANGE, w=2.9, h=0.7, size=27),
        ).arrange(RIGHT, buff=0.45).move_to([0, 0.78, 0])
        # two mini schedule curves
        ox, oy, w, h = -3.4, -1.95, 6.8, 1.85
        ax = axes(ox, oy, w, h, xlabel="step →", ylabel="η")
        flat = curve([[ox, oy + h / 1.08, 0], [ox + w, oy + h / 1.08, 0]],
                     RED, width=5, smooth=False)
        warm = curve(plot_pts(eta_warm_cos, ox, oy, w, h), GREEN, width=6)
        lab1 = txt("constant", size=24, color=RED, weight=BOLD, font=MONO)
        lab1.move_to([ox + w - 0.95, oy + h / 1.08 + 0.34, 0])
        lab2 = txt("warmup → cosine", size=24, color=GREEN, weight=BOLD, font=MONO)
        lab2.move_to([ox + 1.7, oy + 0.35, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.25, run_time=0.9))
        self.say("Change only the schedule, and the final result changes too.")
        self.play(FadeIn(ax), Create(flat), FadeIn(lab1), run_time=1.0)
        self.play(Create(warm), FadeIn(lab2), run_time=1.3)
        self.say("How big should steps be — and when?")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, chips, ax, flat, warm, lab1, lab2)

    # -- 02 constant bounces, decay settles (simulated) -----------------------
    def bounce_scene(self):
        self.mark("02")
        head = header("CONSTANT vs DECAYED", "Noisy gradients keep kicking you around")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        panels, balls, trails, titles = [], [], [], []
        specs = [(XS_CONST, "constant  η = 0.22", ORANGE),
                 (XS_COS, "cosine decay  0.22 → 0", GREEN)]
        for j, (xs, title, col) in enumerate(specs):
            cx = -3.25 + 6.5 * j
            pan = panel(6.0, 4.55).move_to([cx, -0.15, 0])
            panels.append(pan)
            t = txt(title, size=26, color=col, weight=BOLD, font=MONO)
            t.move_to([cx, 1.78, 0])
            titles.append(t)

            def mp(x, cx=cx):
                return [cx + 0.82 * x, -2.0 + 0.36 * x * x, 0]

            bowl = curve([mp(-2.9 + 5.8 * i / 80) for i in range(81)], BLUE, width=4)
            minlab = txt("minimum", size=21, color=MUTED, font=MONO)
            minlab.move_to([cx, -2.32, 0])
            panels.append(VGroup(bowl, minlab))
            ball = Dot(mp(xs[0]), radius=0.13, color=col)
            balls.append((ball, mp, xs))
            trails.append(VGroup(*[Dot(mp(xs[i]), radius=0.07, color=col)
                                   .set_fill(opacity=0.75)
                                   for i in range(0, STEPS + 1, 3)]))
        note = txt("SGD on f(x) = x² · same noise, same start, same peak η",
                   size=21, color=MUTED, font=MONO).move_to([0, -2.72, 0])
        self.play(FadeIn(note), *[FadeIn(p) for p in panels],
                  *[FadeIn(t) for t in titles],
                  *[FadeIn(b[0]) for b in balls], run_time=0.8)
        self.say("Constant rate: SGD keeps bouncing around the minimum.")
        # animate both balls through the simulated trajectories in chunks
        nchunks = 10
        shown = [0, 0]
        for c in range(nchunks):
            upto = int((c + 1) / nchunks * STEPS)
            anims = []
            for j, (ball, mp, xs) in enumerate(balls):
                new_ball = Dot(mp(xs[upto]), radius=0.13,
                               color=ORANGE if j == 0 else GREEN)
                anims.append(Transform(ball, new_ball))
                lo = shown[j] // 3
                hi = upto // 3
                if hi > lo:
                    anims.append(FadeIn(VGroup(*trails[j][lo:hi])))
                shown[j] = upto
            self.play(*anims, run_time=0.62)
            if c == 4:
                self.say("Each noisy gradient kicks it again — a noise ball.")
        c1 = chip(f"mean loss, last 30: {LOSS_CONST:.3f}", ORANGE, w=4.2, size=24)
        c1.move_to([-3.25, 1.25, 0])
        c2 = chip(f"mean loss, last 30: {LOSS_COS:.3f}", GREEN, w=4.2, size=24)
        c2.move_to([3.25, 1.25, 0])
        # chips sit inside panels; nudge bowls' labels are below them
        self.play(FadeIn(c1, shift=UP * 0.1), FadeIn(c2, shift=UP * 0.1), run_time=0.7)
        self.say("Decay the rate, and the kicks shrink. It settles.")
        self.wait(1.8)
        self.finish(2)
        self.clear(head, note, c1, c2, *panels, *titles,
                   *[b[0] for b in balls], *trails)

    # -- 03 tradeoff: position traces -----------------------------------------
    def tradeoff_scene(self):
        self.mark("03")
        head = header("THE TRADE-OFF", "Big steps to travel, small steps to settle")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.6, 4.7).move_to([-2.35, -0.1, 0])
        ox, oy, w, h = -5.75, -2.35, 6.7, 4.1   # y: x in [-1.2, 2.9]
        def yp(x):
            return oy + (x + 1.2) / 4.1 * h
        ax = axes(ox, oy, w, h, xlabel="step →  (120 steps)", ylabel="x")
        zero = DashedLine([ox, yp(0), 0], [ox + w, yp(0), 0], color=MUTED,
                          stroke_width=2, dash_length=0.1)
        zero.set_stroke(opacity=0.6)
        zlab = txt("minimum x = 0", size=21, color=MUTED, font=MONO)
        zlab.move_to([ox + 1.25, oy + 0.30, 0])

        def trace(xs, col):
            return curve([[ox + i / STEPS * w, yp(xs[i]), 0]
                          for i in range(STEPS + 1)], col, width=4)

        tr_c, tr_d = trace(XS_CONST, ORANGE), trace(XS_COS, GREEN)
        cards = VGroup(
            txt("EARLY", size=26, color=BLUE, weight=BOLD, font=MONO),
            txt("large η: move fast,\nfar from the minimum", size=24, color=MUTED),
            txt("LATE", size=26, color=GREEN, weight=BOLD, font=MONO),
            txt("small η: average out\nnoise, settle precisely", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([4.35, 0.55, 0])
        fchip = chip("η(t): peak → floor", YELLOW, w=3.6, h=0.72, size=26)
        fchip.move_to([4.35, -1.95, 0])
        self.play(FadeIn(lpan), FadeIn(ax), FadeIn(zero), FadeIn(zlab), run_time=0.7)
        self.play(Create(tr_c), run_time=1.6)
        self.say("Constant rate: the position never stops jittering.")
        self.play(Create(tr_d), run_time=1.6)
        self.say("Decayed: same start, but the jitter dies away.")
        self.play(FadeIn(cards, shift=UP * 0.12), FadeIn(fchip), run_time=0.8)
        self.say("Large steps early. Small steps late. Lower loss.")
        self.wait(2.0)
        self.finish(3)
        self.clear(head, lpan, ax, zero, zlab, tr_c, tr_d, cards, fchip)

    # -- 04 three decays --------------------------------------------------------
    def decays_scene(self):
        self.mark("04")
        head = header("THREE CLASSIC DECAYS", "Step, exponential, cosine")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [
            ("STEP", eta_step, BLUE, "η = η₀ · 0.5^⌊4t/T⌋",
             "halve at set\nmilestones", False),
            ("EXPONENTIAL", eta_exp, PURPLE, "η = η₀ · γ^t",
             "multiply by γ < 1\nevery step", True),
            ("COSINE", eta_cos, GREEN, "η = ηmin + ½(η₀−ηmin)\n      · (1 + cos πt/T)",
             "smooth glide\nto a floor", True),
        ]
        groups = []
        for j, (name, fn, col, formula, note, smooth) in enumerate(specs):
            cx = -4.15 + 4.15 * j
            pan = panel(3.85, 4.7).move_to([cx, -0.1, 0])
            ox, oy, w, h = cx - 1.45, -0.55, 2.9, 1.95
            ax = axes(ox, oy, w, h, xlabel="t →")
            if name == "STEP":
                pts = []
                for i in range(121):
                    u = i / 120
                    pts.append([ox + u * w, oy + eta_step(u) / 1.08 * h, 0])
                crv = curve(pts, col, width=5, smooth=False)
            else:
                crv = curve(plot_pts(fn, ox, oy, w, h), col, width=5)
            form = txt(formula, size=22, color=YELLOW, font=MONO)
            if form.width > 3.55:
                form.scale_to_fit_width(3.55)
            form.move_to([cx, -1.35, 0])
            g = VGroup(pan,
                       txt(name, size=27, color=col, weight=BOLD, font=MONO)
                       .move_to([cx, 1.95, 0]),
                       ax, crv,
                       form,
                       txt(note, size=23, color=MUTED).move_to([cx, -2.05, 0]))
            groups.append(g)
        self.play(FadeIn(groups[0], shift=UP * 0.15), run_time=0.9)
        self.say("Step decay: drop by a fixed factor at milestones.")
        self.wait(1.4)
        self.play(FadeIn(groups[1], shift=UP * 0.15), run_time=0.9)
        self.say("Exponential: multiply by a constant factor every step.")
        self.wait(1.4)
        self.play(FadeIn(groups[2], shift=UP * 0.15), run_time=0.9)
        self.say("Cosine: glide smoothly from peak toward a floor.")
        self.wait(2.2)
        self.finish(4)
        self.clear(head, *groups)

    # -- 05 warmup + cosine ------------------------------------------------------
    def warmup_scene(self):
        self.mark("05")
        head = header("THE TRANSFORMER RECIPE", "Warmup, then cosine decay")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.6, 4.7).move_to([-2.35, -0.1, 0])
        ox, oy, w, h = -5.75, -2.0, 6.7, 3.55
        ax = axes(ox, oy, w, h, xlabel="step →  (total budget T)", ylabel="η")
        crv = curve(plot_pts(eta_warm_cos, ox, oy, w, h), GREEN, width=6)
        peak_x = ox + 0.10 * w
        peak_y = oy + 1.0 / 1.08 * h
        peak_dot = Dot([peak_x, peak_y, 0], radius=0.1, color=YELLOW)
        peak_lab = txt("peak η₀", size=24, color=YELLOW, weight=BOLD, font=MONO)
        peak_lab.move_to([peak_x + 1.15, peak_y + 0.08, 0])
        warm_lab = txt("warmup\n(shown 10%)", size=22, color=BLUE, weight=BOLD, font=MONO)
        warm_lab.move_to([ox + 1.20, oy + 1.35, 0])
        floor_y = oy + 0.1 / 1.08 * h
        floor_line = DashedLine([ox, floor_y, 0], [ox + w, floor_y, 0],
                                color=MUTED, stroke_width=2, dash_length=0.1)
        floor_line.set_stroke(opacity=0.55)
        floor_lab = txt("floor, e.g. 10% of peak", size=22, color=MUTED, font=MONO)
        floor_lab.move_to([ox + 2.7, floor_y + 0.38, 0])
        side = VGroup(
            txt("1 · WARMUP", size=26, color=BLUE, weight=BOLD, font=MONO),
            txt("linear ramp\n0 → peak", size=24, color=MUTED),
            txt("2 · COSINE", size=26, color=GREEN, weight=BOLD, font=MONO),
            txt("decay to a floor\nover the rest of T", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([4.35, 0.35, 0])
        self.play(FadeIn(lpan), FadeIn(ax), FadeIn(floor_line), run_time=0.7)
        self.play(Create(crv), run_time=2.0)
        self.say("Ramp linearly to the peak, then cosine decay.")
        self.play(FadeIn(peak_dot, scale=0.6), FadeIn(peak_lab),
                  FadeIn(warm_lab), FadeIn(floor_lab), run_time=0.8)
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.8)
        self.say("Warmup is a small fraction of steps — but they matter.")
        self.wait(2.2)
        self.finish(5)
        self.clear(head, lpan, ax, crv, peak_dot, peak_lab, warm_lab,
                   floor_line, floor_lab, side)

    # -- 06 why warmup -------------------------------------------------------------
    def why_warmup_scene(self):
        self.mark("06")
        head = header("WHY WARM UP?", "Early training is the unstable part")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        ox, oy, w, h = -5.85, -2.0, 5.0, 3.55
        ax = axes(ox, oy, w, h, xlabel="step →", ylabel="loss")
        # schematic curves (labelled on screen)
        def loss_warm(u):
            return 0.15 + 0.85 * math.exp(-4.5 * u)
        def loss_nowarm(u):
            base = 0.15 + 0.85 * math.exp(-4.5 * u)
            spike = 0.95 / (1 + math.exp(-(u - 0.16) * 40)) if u > 0.05 else 0.0
            return base + spike * (0.55 + 0.45 * u)
        cw = curve(plot_pts(loss_warm, ox, oy, w, h, ymax=1.25), GREEN, width=5)
        cn = curve(plot_pts(loss_nowarm, ox, oy, w, h, ymax=1.25), RED, width=5)
        lab_w = txt("with warmup", size=23, color=GREEN, weight=BOLD, font=MONO)
        lab_w.move_to([ox + w - 1.25, oy + 0.85, 0])
        lab_n = txt("no warmup: spike", size=23, color=RED, weight=BOLD, font=MONO)
        lab_n.move_to([ox + w - 1.95, oy + h - 0.18, 0])
        schem = txt("schematic", size=21, color=MUTED, font=MONO)
        schem.move_to([-3.3, 1.95, 0])
        cards = VGroup(
            txt("• early gradients can be large", size=25, color=ORANGE),
            txt("• Adam's averages (m, v) are\n   still unreliable", size=25, color=PURPLE),
            txt("• large batch ⇒ large peak η\n   ⇒ bigger first kicks", size=25, color=BLUE),
        ).arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to([3.55, 0.35, 0])
        if cards.width > 5.4:
            cards.scale_to_fit_width(5.4)
        self.play(FadeIn(lpan), FadeIn(ax), FadeIn(schem), run_time=0.7)
        self.play(Create(cw), FadeIn(lab_w), run_time=1.2)
        self.say("With warmup, early steps are small and safe.")
        self.play(Create(cn), FadeIn(lab_n), run_time=1.2)
        self.say("At full peak immediately, training can destabilize.")
        self.play(FadeIn(cards, shift=UP * 0.12), run_time=0.9)
        self.say("Large gradients, shaky Adam statistics, large batches.")
        self.wait(2.0)
        self.finish(6)
        self.clear(head, lpan, ax, cw, cn, lab_w, lab_n, schem, cards)

    # -- 07 LR range test ------------------------------------------------------------
    def range_test_scene(self):
        self.mark("07")
        head = header("CHOOSING THE PEAK", "The learning-rate range test")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.6, 4.7).move_to([-2.35, -0.1, 0])
        ox, oy, w, h = -5.75, -2.0, 6.7, 3.55
        ax = axes(ox, oy, w, h, xlabel="log₁₀ η  →   (η grows exponentially)",
                  ylabel="loss")
        # schematic loss vs log10 eta, u in [-5,-1]
        def loss(u):
            return 0.55 + 0.16 * (u + 2.3) ** 2 + 0.55 / (1 + math.exp(-(u + 1.55) * 5))
        pts = [[ox + (i / 120) * w,
                oy + loss(-5 + 4 * i / 120) / 2.6 * h, 0] for i in range(121)]
        crv = curve(pts, BLUE, width=6)
        # pick zone u in [-3.1,-2.4]
        zx0 = ox + (1.9 / 4) * w
        zx1 = ox + (2.6 / 4) * w
        zone = Rectangle(width=zx1 - zx0, height=h, stroke_width=0,
                         fill_color=GREEN, fill_opacity=0.16)
        zone.move_to([(zx0 + zx1) / 2, oy + h / 2, 0])
        zlab = txt("pick peak\nhere", size=23, color=GREEN, weight=BOLD, font=MONO)
        zlab.move_to([(zx0 + zx1) / 2, oy + h - 0.55, 0])
        dlab = txt("diverges", size=23, color=RED, weight=BOLD, font=MONO)
        dlab.move_to([ox + w - 0.85, oy + h - 0.35, 0])
        schem = txt("schematic", size=21, color=MUTED, font=MONO)
        schem.move_to([-2.35, 1.95, 0])
        steps = VGroup(
            txt("1 · short run, η ↑ exp.", size=25, color=BLUE, font=MONO),
            txt("2 · plot loss vs log η", size=25, color=PURPLE, font=MONO),
            txt("3 · peak below upturn,\n     before divergence", size=25, color=GREEN, font=MONO),
        ).arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to([4.35, 0.35, 0])
        if steps.width > 4.6:
            steps.scale_to_fit_width(4.6)
        self.play(FadeIn(lpan), FadeIn(ax), FadeIn(schem), run_time=0.7)
        self.play(Create(crv), run_time=1.8)
        self.say("Increase the rate exponentially; watch the loss.")
        self.play(FadeIn(zone), FadeIn(zlab), FadeIn(dlab), run_time=0.8)
        self.say("Loss falls, bottoms out, then turns up and diverges.")
        self.play(FadeIn(steps, shift=UP * 0.12), run_time=0.8)
        self.say("Pick the peak before that upturn.")
        self.wait(1.8)
        self.finish(7)
        self.clear(head, lpan, ax, crv, zone, zlab, dlab, schem, steps)

    # -- 08 traps -----------------------------------------------------------------------
    def traps_scene(self):
        self.mark("08")
        head = header("THE TRAPS", "Too early, or all the way to zero")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [
            ("1 · DECAY TOO EARLY", RED,
             lambda u: eta_cos(min(1.0, u / 0.4), floor=0.0),
             "η collapses before the\nmodel reaches a good\nregion — frozen in place"),
            ("2 · ZERO TAIL WASTES STEPS", ORANGE,
             lambda u: eta_cos(min(1.0, u / 0.7), floor=0.0),
             "final steps at η ≈ 0\nbarely learn — compute\npaid for, nothing gained"),
        ]
        groups = []
        for j, (name, col, fn, note) in enumerate(specs):
            cx = -3.25 + 6.5 * j
            pan = panel(6.0, 4.7).move_to([cx, -0.1, 0])
            ox, oy, w, h = cx - 2.35, -0.75, 4.7, 2.05
            ax = axes(ox, oy, w, h, xlabel="step →")
            crv = curve(plot_pts(fn, ox, oy, w, h), col, width=6)
            tail_x = ox + (0.4 if j == 0 else 0.7) * w
            shade = Rectangle(width=ox + w - tail_x, height=h, stroke_width=0,
                              fill_color=col, fill_opacity=0.13)
            shade.move_to([(tail_x + ox + w) / 2, oy + h / 2, 0])
            slab = txt("η ≈ 0", size=23, color=col, weight=BOLD, font=MONO)
            slab.move_to([(tail_x + ox + w) / 2, oy + h - 0.4, 0])
            g = VGroup(pan, shade,
                       txt(name, size=26, color=col, weight=BOLD, font=MONO)
                       .move_to([cx, 1.95, 0]),
                       ax, crv, slab,
                       txt(note, size=24, color=MUTED).move_to([cx, -1.85, 0]))
            groups.append(g)
        self.play(FadeIn(groups[0], shift=UP * 0.15), run_time=0.9)
        self.say("Decay too early, and you freeze before getting anywhere good.")
        self.wait(1.8)
        self.play(FadeIn(groups[1], shift=UP * 0.15), run_time=0.9)
        self.say("Hit zero too soon, and the last steps barely learn.")
        self.wait(2.4)
        self.finish(8)
        self.clear(head, *groups)

    # -- 09 budget -------------------------------------------------------------------------
    def budget_scene(self):
        self.mark("09")
        head = header("TIED TO THE BUDGET", "A schedule is defined over total steps T")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(8.6, 4.7).move_to([-1.85, -0.1, 0])
        ox, oy, w, h = -5.65, -2.0, 7.6, 3.55
        ax = axes(ox, oy, w, h, ylabel="η")
        ticks = VGroup()
        for lab, u in [("0", 0), ("10k", 0.5), ("20k", 1.0)]:
            ticks.add(txt(lab, size=21, color=MUTED, font=MONO)
                      .move_to([ox + u * w, oy - 0.68, 0]))
        # cosine over 10k, then flat zero (dashed red continuation)
        c10 = curve(plot_pts(lambda u: eta_warm_cos(min(1.0, u / 0.5), warm=0.1, floor=0.0)
                             if u <= 0.5 else 0.0, ox, oy, w, h), ORANGE, width=6)
        flat0 = DashedLine([ox + 0.5 * w, oy + 0.02, 0], [ox + w, oy + 0.02, 0],
                           color=RED, stroke_width=5, dash_length=0.14)
        c20 = curve(plot_pts(lambda u: eta_warm_cos(u, warm=0.05, floor=0.1),
                             ox, oy, w, h), GREEN, width=6)
        lab10 = txt("cosine over 10k", size=24, color=ORANGE, weight=BOLD, font=MONO)
        lab10.move_to([ox + 3.15, oy + h - 0.12, 0])
        lab20 = txt("stretched over 20k", size=24, color=GREEN, weight=BOLD, font=MONO)
        lab20.move_to([ox + w - 1.85, oy + 1.55, 0])
        lab0 = txt("continue at η = 0:\nnothing learns", size=23, color=RED,
                   weight=BOLD, font=MONO)
        lab0.move_to([ox + 0.78 * w, oy + 0.42, 0])
        side = VGroup(
            txt("T changes ⇒", size=27, color=YELLOW, weight=BOLD, font=MONO),
            txt("stretch the\nwhole schedule", size=25, color=MUTED),
            txt("warmup fraction\nscales too", size=25, color=MUTED),
        ).arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to([4.85, 0.35, 0])
        self.play(FadeIn(lpan), FadeIn(ax), FadeIn(ticks), run_time=0.7)
        self.play(Create(c10), FadeIn(lab10), run_time=1.5)
        self.say("Cosine over ten thousand steps ends at ten thousand.")
        self.play(Create(flat0), FadeIn(lab0), run_time=0.9)
        self.say("Continuing at zero teaches the model nothing.")
        self.play(Create(c20), FadeIn(lab20), FadeIn(side, shift=UP * 0.12),
                  run_time=1.5)
        self.say("Double the budget? Stretch the schedule to match.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, lpan, ax, ticks, c10, flat0, c20, lab10, lab20, lab0, side)

    # -- 10 recap ----------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Warm up, peak, then decay")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("WARM UP", "ramp 0 → peak;\nearly steps stay safe", BLUE),
            ("PEAK", "chosen by range test,\nbelow divergence", YELLOW),
            ("DECAY", "cosine to a floor;\nsmall steps settle", GREEN),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=28, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Warm up, peak, then decay.")
        self.wait(2.0)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("You double the data after cosine hit zero. What do you change, and why?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: double the data after zero — what changes?")
        end = txt("Learning-Rate Schedules & Warmup — 32 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
