"""
ML Interview 50, #30: Stochastic vs Batch vs Mini-Batch Gradient Descent.

Draft:  manim -qm ml30_sgd_variants.py SGDVVideo
Final:  manim -qh --frame_rate 30 ml30_sgd_variants.py SGDVVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: paths are actually simulated in this file. Toy problem (illustrative):
N=512 examples, per-example loss 0.5*[0.6*(x-a_i)^2 + 2.4*(y-b_i)^2] with
a_i ~ N(0,1), b_i ~ N(0,0.5), seed 30. Full-batch optimum is at
(mean a, mean b); contours are exact level sets of the full-batch loss.
All three variants start at (-2.6, 1.35) with the same constant learning
rate 0.25; batches are drawn by shuffled epochs without replacement
(seeds 1/2/3). Losses and example counts shown are computed from the runs.
Gradient-noise variances are empirical: 4000 seeded resampled batches at the
start point, variance of the x-component of the batch gradient.
The diminishing-returns curve (08) and sharp/flat minima cartoon (09) are
labelled schematic, not measured data.
"""
import math
import os
import random
import statistics
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, Dot, Ellipse,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Rectangle,
    RoundedRectangle, Scene, Text, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [11.77, 11.15, 11.05, 10.81, 11.83, 11.45, 15.46, 13.22, 13.5, 13.12]  # = mp3 dur / 1.06 tempo (mux), disclosed in manifest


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


# ---- simulated toy problem -------------------------------------------------
_rng = random.Random(30)
N, P, Q, LR = 512, 0.6, 2.4, 0.25
START = (-2.6, 1.35)
A = [_rng.gauss(0, 1.0) for _ in range(N)]
B = [_rng.gauss(0, 0.5) for _ in range(N)]
OPT = (sum(A) / N, sum(B) / N)


def loss(w):
    return 0.5 * (P * (w[0] - OPT[0]) ** 2 + Q * (w[1] - OPT[1]) ** 2)


def run(batch, steps, seed):
    r = random.Random(seed)
    w = list(START)
    path = [tuple(w)]
    idx = list(range(N)); r.shuffle(idx); pos = 0
    for _ in range(steps):
        if batch >= N:
            sel = list(range(N))
        else:
            if pos + batch > N:
                r.shuffle(idx); pos = 0
            sel = idx[pos:pos + batch]; pos += batch
        gx = P * (w[0] - sum(A[i] for i in sel) / batch)
        gy = Q * (w[1] - sum(B[i] for i in sel) / batch)
        w = [w[0] - LR * gx, w[1] - LR * gy]
        path.append(tuple(w))
    return path


FULL = run(512, 18, 1)
SGD = run(1, 48, 2)
MINI = run(32, 18, 3)


def grad_var(batch):
    r = random.Random(99)
    gs = []
    for _ in range(4000):
        sel = [r.randrange(N) for _ in range(batch)]
        gs.append(P * (START[0] - sum(A[i] for i in sel) / batch))
    return statistics.pvariance(gs)


VARS = {b: grad_var(b) for b in (1, 8, 32, 128)}


# ---- contour plot helpers ---------------------------------------------------
def mapper(cx, cy, sx=1.02, sy=1.45):
    return lambda p: [cx + sx * p[0], cy + sy * p[1], 0]


def contours(mp, sx=1.02, sy=1.45):
    g = VGroup()
    for c in (0.05, 0.2, 0.5, 1.2, 2.5, 4.0):
        rx, ry = math.sqrt(2 * c / P), math.sqrt(2 * c / Q)
        e = Ellipse(width=2 * rx * sx, height=2 * ry * sy,
                    color=PANEL_EDGE, stroke_width=2)
        e.set_stroke(opacity=0.9).move_to(mp(OPT))
        g.add(e)
    star = txt("★", size=30, color=YELLOW).move_to(mp(OPT))
    lab = txt("optimum", size=20, color=MUTED, font=MONO)
    lab.next_to(star, DOWN, buff=0.02)
    start = Dot(mp(START), radius=0.09, color=INK)
    slab = txt("start", size=20, color=MUTED, font=MONO)
    slab.next_to(start, UP, buff=0.08)
    return VGroup(g, star, lab, start, slab)


def path_obj(path, mp, color, width=5, opacity=1.0):
    m = VMobject()
    m.set_points_as_corners([mp(p) for p in path])
    m.set_stroke(color=color, width=width, opacity=opacity)
    return m


def path_dots(path, mp, color, r=0.055):
    return VGroup(*[Dot(mp(p), radius=r, color=color) for p in path])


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


class SGDVVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()    # 01
        self.formula_scene()  # 02
        self.full_scene()     # 03
        self.sgd_scene()      # 04
        self.mini_scene()     # 05
        self.variance_scene()  # 06
        self.epoch_scene()    # 07
        self.trap_scene()     # 08
        self.general_scene()  # 09
        self.recap_scene()    # 10

    def side_info(self, title, color, lines, chip_text, chip_color):
        g = VGroup(txt(title, size=30, color=color, weight=BOLD, font=MONO),
                   *[txt(s, size=24, color=MUTED) for s in lines])
        g.arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        if g.width > 4.9:
            g.scale_to_fit_width(4.9)
        g.move_to([3.75, 0.95, 0])
        c = chip(chip_text, chip_color, w=4.6, h=0.78, size=27)
        c.move_to([3.75, -1.55, 0])
        return g, c

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   TRAINING & OPTIMIZATION", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("30.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Batch vs Stochastic vs Mini-Batch GD", size=44, weight=BOLD)
        if title.width > 10.6:
            title.scale_to_fit_width(10.6)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Same loss valley — three ways down it.",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        mp = mapper(-3.15, -0.95, 0.92, 1.25)
        cont = contours(mp, 0.92, 1.25)
        pf = path_obj(FULL, mp, BLUE)
        ps = path_obj(SGD[:19], mp, RED)
        pm = path_obj(MINI, mp, GREEN)
        chips = VGroup(
            chip("B=512 · smooth, pricey", BLUE, w=4.5, h=0.7, size=26),
            chip("B=1 · cheap, zigzag", RED, w=4.5, h=0.7, size=26),
            chip("B=32 · the default", GREEN, w=4.5, h=0.7, size=26),
        ).arrange(DOWN, buff=0.32).move_to([3.55, -0.75, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(cont), run_time=0.8)
        self.play(Create(pf), run_time=1.3)
        self.play(Create(ps), run_time=1.3)
        self.play(Create(pm), FadeIn(chips, shift=UP * 0.12), run_time=1.2)
        self.say("One knob: how many examples estimate each gradient?")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, cont, pf, ps, pm, chips)

    # -- 02 formula ----------------------------------------------------------
    def formula_scene(self):
        self.mark("02")
        head = header("ONE UPDATE, THREE BATCH SIZES", "Average the gradient over B examples")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("w  ←  w  −  η · (1/B) Σᵢ∈batch ∇Lᵢ(w)",
                      size=40, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.6, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("Weights minus learning rate times the batch-average gradient.")
        rows = []
        specs = [("B = 1", "stochastic", 1, RED),
                 ("B = 32", "mini-batch", 16, GREEN),
                 ("B = 512 = N", "full batch", 32, BLUE)]
        for j, (blab, name, ndots, col) in enumerate(specs):
            y = 0.55 - 1.05 * j
            lab = VGroup(txt(blab, size=27, color=col, weight=BOLD, font=MONO),
                         txt(name, size=23, color=MUTED))
            lab.arrange(DOWN, buff=0.08, aligned_edge=LEFT).move_to([-4.9, y, 0])
            dots = VGroup(*[Dot([-2.6 + 0.28 * (i % 16), y + 0.16 - 0.32 * (i // 16), 0],
                                radius=0.075, color=col) for i in range(ndots)])
            note = ["1 example per update", "32 examples per update",
                    "every example, every update"][j]
            nt = txt(note, size=23, color=MUTED).move_to([4.55, y, 0])
            rows.append(VGroup(lab, dots, nt))
        schem = txt("dots are schematic (mini/full rows truncated)",
                    size=21, color=GREY, font=MONO).move_to([0, -2.35, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in rows],
                              lag_ratio=0.3, run_time=1.6))
        self.play(FadeIn(schem), run_time=0.5)
        self.say("Change B: noise, cost, and update frequency all change.")
        self.wait(2.0)
        self.finish(2)
        self.clear(head, formula, schem, *rows)

    # -- shared path scene scaffold -------------------------------------------
    def path_scene(self, idx, kicker, title, path, color, side, chip_text,
                   cap1, cap2, extra_path=None):
        self.mark(f"{idx:02d}")
        head = header(kicker, title)
        lpan = panel(7.1, 4.7).move_to([-2.85, -0.1, 0])
        mp = mapper(-2.85, -0.15)
        cont = contours(mp)
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(cont), run_time=0.7)
        self.say(cap1)
        p = path_obj(path, mp, color)
        d = path_dots(path, mp, color)
        self.play(Create(p), run_time=3.2)
        self.play(FadeIn(d), run_time=0.6)
        info, c = self.side_info(*side, chip_text, color)
        self.play(FadeIn(info, shift=UP * 0.12), FadeIn(c), run_time=0.8)
        self.say(cap2)
        objs = [head, lpan, cont, p, d, info, c]
        if extra_path is not None:
            ep = path_obj(extra_path, mp, color, width=4, opacity=0.75)
            ed = path_dots(extra_path[1:], mp, color, r=0.045)
            self.play(Create(ep), FadeIn(ed), run_time=2.2)
            objs += [ep, ed]
        self.wait(1.4)
        self.finish(idx)
        self.clear(*objs)

    # -- 03 full batch ---------------------------------------------------------
    def full_scene(self):
        self.path_scene(
            3, "FULL BATCH · B = 512", "Exact gradient, smooth path, expensive steps",
            FULL, BLUE,
            ("B = N = 512", BLUE,
             ["gradient = exact average", "over the whole dataset",
              "no sampling noise", "18 updates shown"]),
            f"18 × 512 = {18*512:,} example-grads",
            "Full batch: every example, every single step.",
            f"Smooth descent — loss {loss(START):.2f} → {loss(FULL[-1]):.3f}. But pricey.")

    # -- 04 SGD ------------------------------------------------------------------
    def sgd_scene(self):
        self.path_scene(
            4, "STOCHASTIC · B = 1", "Dirt-cheap steps, noisy zigzag",
            SGD[:19], RED,
            ("B = 1", RED,
             ["one example per update", "gradient = one noisy sample",
              "reaches the valley fast…", "…then bounces (constant η)"]),
            "18 updates = 18 examples",
            "Stochastic: one example, one update, repeat.",
            "Near the optimum in 18 examples — watch it keep bouncing.",
            extra_path=SGD[18:])

    # -- 05 mini-batch -------------------------------------------------------------
    def mini_scene(self):
        self.mark("05")
        head = header("MINI-BATCH · B = 32", "Slight wobble, mostly smooth — the default")
        lpan = panel(7.1, 4.7).move_to([-2.85, -0.1, 0])
        mp = mapper(-2.85, -0.15)
        cont = contours(mp)
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(cont), run_time=0.7)
        self.say("Mini-batch: thirty-two examples per update.")
        ghost_f = path_obj(FULL, mp, BLUE, width=3, opacity=0.45)
        ghost_s = path_obj(SGD[:19], mp, RED, width=3, opacity=0.45)
        pm = path_obj(MINI, mp, GREEN)
        dm = path_dots(MINI, mp, GREEN)
        self.play(FadeIn(ghost_f), FadeIn(ghost_s), run_time=0.7)
        self.play(Create(pm), run_time=3.0)
        self.play(FadeIn(dm), run_time=0.5)
        info, c = self.side_info(
            "B = 32", GREEN,
            ["18 updates, 576 examples", "16× fewer than full batch",
             f"loss {loss(START):.2f} → {loss(MINI[-1]):.3f}",
             "faded ghosts: full / SGD"],
            "576 vs 9,216 example-grads", GREEN)
        self.play(FadeIn(info, shift=UP * 0.12), FadeIn(c), run_time=0.8)
        self.say("Nearly full-batch quality at a sixteenth of the examples.")
        self.wait(1.6)
        self.finish(5)
        self.clear(head, lpan, cont, ghost_f, ghost_s, pm, dm, info, c)

    # -- 06 variance ---------------------------------------------------------------
    def variance_scene(self):
        self.mark("06")
        head = header("WHY AVERAGING HELPS", "Gradient-noise variance falls like 1/B")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("Var(g_B) ≈ Var(g₁) / B    sd ∝ 1/√B",
                      size=32, color=YELLOW, weight=BOLD, font=MONO)
        formula.move_to([-2.35, 2.02, 0])
        self.play(Write(formula), run_time=1.0)
        self.say("Averaging B samples cuts variance by about B.")
        # bars of sd, empirical from simulation
        ox, oy = -5.6, -2.05
        axis = Line([ox, oy, 0], [0.6, oy, 0], color=PANEL_EDGE, stroke_width=3)
        bars = VGroup(axis)
        cols = [RED, ORANGE, GREEN, BLUE]
        for j, b in enumerate((1, 8, 32, 128)):
            sd = math.sqrt(VARS[b])
            h = 0.25 + sd / math.sqrt(VARS[1]) * 2.55
            x = ox + 0.75 + 1.5 * j
            bar = Rectangle(width=0.95, height=h, stroke_color=cols[j],
                            stroke_width=3, fill_color=cols[j], fill_opacity=0.35)
            bar.move_to([x, oy + h / 2, 0])
            bars.add(bar,
                     txt(f"B={b}", size=24, color=cols[j], weight=BOLD, font=MONO)
                     .move_to([x, oy - 0.38, 0]),
                     txt(f"sd {sd:.2f}", size=22, color=INK, font=MONO)
                     .move_to([x, oy + h + 0.32, 0]),
                     txt(f"var {VARS[b]:.3f}", size=20, color=MUTED, font=MONO)
                     .move_to([x, oy + h + 0.68, 0]))
        note = VGroup(
            txt("measured in-scene:", size=24, color=YELLOW, weight=BOLD, font=MONO),
            txt("4,000 resampled batches\nat the start point", size=24, color=MUTED),
            txt("B ×4  ⇒  sd ÷2", size=28, color=GREEN, weight=BOLD, font=MONO),
            txt("early doublings buy a lot;\nlater ones buy little", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.85, 0.1, 0])
        self.play(FadeIn(bars, shift=UP * 0.12), run_time=1.2)
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.8)
        self.say("Quadruple the batch, halve the noise. Diminishing returns.")
        self.wait(2.0)
        self.finish(6)
        self.clear(head, formula, bars, note)

    # -- 07 epochs / GPU -------------------------------------------------------------
    def epoch_scene(self):
        self.mark("07")
        head = header("UPDATES PER EPOCH", "One pass over the data, very different update counts")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Same epoch, wildly different numbers of updates.")
        rows = []
        specs = [("full batch", "B=512", "1 update / epoch", BLUE),
                 ("mini-batch", "B=32", "16 updates / epoch", GREEN),
                 ("stochastic", "B=1", "512 updates / epoch", RED)]
        for j, (name, blab, upd, col) in enumerate(specs):
            y = 1.25 - 1.15 * j
            card = panel(8.2, 0.95).move_to([-2.3, y, 0])
            g = VGroup(card,
                       txt(name, size=27, color=col, weight=BOLD, font=MONO)
                       .move_to([-5.15, y, 0]),
                       txt(blab, size=25, color=MUTED, font=MONO)
                       .move_to([-3.3, y, 0]),
                       txt(upd, size=26, weight=BOLD, font=MONO)
                       .move_to([-0.45, y, 0]))
            rows.append(g)
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in rows],
                              lag_ratio=0.3, run_time=1.6))
        # GPU parallelism mini-diagram
        gpu_title = txt("ON A GPU", size=25, color=YELLOW, weight=BOLD, font=MONO)
        gpu_title.move_to([4.05, 1.75, 0])
        grid = VGroup(*[Dot([3.05 + 0.34 * (i % 8), 1.15 - 0.34 * (i // 8), 0],
                            radius=0.11, color=GREY) for i in range(32)])
        gpu_note = txt("32 examples' gradients\ncomputed in parallel;\nB=1 leaves the GPU idle",
                       size=23, color=MUTED).move_to([4.05, -1.35, 0])
        self.play(FadeIn(gpu_title), FadeIn(grid), run_time=0.7)
        lit = VGroup(*[Dot(d.get_center(), radius=0.11, color=GREEN) for d in grid])
        self.play(FadeIn(lit), run_time=0.9)
        self.play(FadeIn(gpu_note, shift=UP * 0.12), run_time=0.7)
        self.say("Mini-batches update often and parallelize on a GPU.")
        self.wait(2.0)
        self.finish(7)
        self.clear(head, gpu_title, grid, lit, gpu_note, *rows)

    # -- 08 trap -----------------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE TRAP", "Bigger batch ≠ proportionally better")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Trap: doubling the batch does not double progress.")
        # schematic diminishing-returns curve
        lpan = panel(6.4, 4.55).move_to([-3.15, -0.2, 0])
        ox, oy, w, h = -5.85, -1.95, 5.2, 3.3
        axes = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("convergence\nspeed-up", size=21, color=MUTED, font=MONO)
            .move_to([ox + 0.85, oy + h + 0.32, 0]),
            txt("batch size B →", size=21, color=MUTED, font=MONO)
            .move_to([ox + w - 0.7, oy - 0.38, 0]),
            txt("schematic — not measured", size=20, color=GREY, font=MONO)
            .move_to([-1.15, 1.72, 0]),
        )
        pts = []
        for i in range(41):
            f = i / 40
            pts.append([ox + f * w, oy + h * (1 - math.exp(-3.2 * f)), 0])
        curve = VMobject()
        curve.set_points_smoothly(pts)
        curve.set_stroke(color=ORANGE, width=5)
        crit_x = ox + 0.55 * w
        crit = Line([crit_x, oy, 0], [crit_x, oy + h * 0.95, 0],
                    color=RED, stroke_width=3)
        crit_lab = txt("critical\nbatch size", size=22, color=RED, weight=BOLD,
                       font=MONO).move_to([crit_x + 0.95, oy + h * 0.62, 0])
        self.play(FadeIn(lpan), FadeIn(axes), run_time=0.7)
        self.play(Create(curve), run_time=1.6)
        self.play(Create(crit), FadeIn(crit_lab), run_time=0.8)
        side = VGroup(
            txt("past the critical size:", size=25, color=RED, weight=BOLD, font=MONO),
            txt("extra examples barely\nspeed convergence", size=24, color=MUTED),
            txt("and updates per epoch fall", size=24, color=MUTED),
            txt("B ↑  ⇒  η ↑ too", size=29, color=GREEN, weight=BOLD, font=MONO),
            txt("linear-scaling heuristic\n+ warmup (not a law)", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([3.8, 0.0, 0])
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.9)
        self.say("Scale batch up? Scale learning rate too, with warmup.")
        self.wait(2.0)
        self.finish(8)
        self.clear(head, lpan, axes, curve, crit, crit_lab, side)

    # -- 09 generalization debate ---------------------------------------------------------
    def general_scene(self):
        self.mark("09")
        head = header("THE GENERALIZATION CLAIM", "Small-batch noise: helpful, or just folklore?")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("You will hear: noise finds flatter, better minima.")
        # schematic sharp vs flat minima
        lpan = panel(6.4, 4.55).move_to([-3.15, -0.2, 0])
        def valley(cx, depth, width, col, lab):
            pts = []
            for i in range(41):
                f = (i / 40 - 0.5) * 2
                pts.append([cx + f * width, 0.75 - depth * math.exp(-2.6 * f * f), 0])
            m = VMobject(); m.set_points_smoothly(pts)
            m.set_stroke(color=col, width=5)
            return VGroup(m, txt(lab, size=23, color=col, weight=BOLD, font=MONO)
                          .move_to([cx, -1.55, 0]))
        sharp = valley(-4.7, 2.0, 0.85, RED, "sharp minimum")
        flat = valley(-1.65, 1.15, 1.35, GREEN, "flat minimum")
        schem = txt("cartoon — schematic only", size=20, color=GREY, font=MONO)
        schem.move_to([-3.15, 1.72, 0])
        self.play(FadeIn(lpan), FadeIn(schem), run_time=0.6)
        self.play(Create(sharp[0]), FadeIn(sharp[1]), run_time=1.1)
        self.play(Create(flat[0]), FadeIn(flat[1]), run_time=1.1)
        side = VGroup(
            txt("sometimes observed ✓", size=25, color=GREEN, weight=BOLD, font=MONO),
            txt("mechanism debated", size=25, color=ORANGE, weight=BOLD, font=MONO),
            txt("confounded by η,\nepochs, schedule", size=24, color=MUTED),
            txt("treat B as an\nempirical knob", size=26, color=YELLOW, weight=BOLD),
            txt("validate, don't recite", size=24, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.8, 0.0, 0])
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.9)
        self.say("Debated and confounded — an empirical knob, not a law.")
        self.wait(2.0)
        self.finish(9)
        self.clear(head, lpan, schem, sharp, flat, side)

    # -- 10 recap ----------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Batch size trades noise, updates, and parallelism")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("B = 1 · SGD", "cheap, noisy,\n512 updates/epoch", RED),
            ("B = 32 · MINI", "the default:\nwobble + GPU-friendly", GREEN),
            ("B = N · FULL", "exact, smooth,\n1 update/epoch", BLUE),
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
                              lag_ratio=0.25, run_time=1.2))
        self.say("Noise versus update frequency versus parallel efficiency.")
        self.wait(2.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Batch 32 → 256, same η, same epochs. What changes first?",
                size=28, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: batch thirty-two to two fifty-six — what changes?")
        end = txt("Batch vs Stochastic vs Mini-Batch GD — 30 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
