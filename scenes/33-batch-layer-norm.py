"""
ML Interview 50, #33: Batch Normalization & Layer Normalization.

Draft:  manim -qm ml33_batch_layer_norm.py BatchLayerNormVideo
Final:  manim -qh --frame_rate 30 ml33_batch_layer_norm.py BatchLayerNormVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: the 4x4 toy grid X (rows = samples, columns = features) is original
and fixed below. Every mean, variance, and normalized value shown is computed
in this file from X: batch norm standardizes feature column 1 across the
4 samples; layer norm standardizes sample row 1 across its 4 features.
Normalization is x-hat = (x - mu) / sqrt(sigma^2 + eps) with population
variance over the highlighted group, then y = gamma * x-hat + beta with
learnable per-feature gamma/beta. The gamma/beta example uses gamma=2,
beta=1 on the normalized column, so its mean/variance become 1 and 4.
Distribution and loss-landscape curves are labelled schematics, not data.
Internal covariate shift is presented as the original motivation, debated
as the mechanism; smoother optimization / larger learning rates are the
safer claim.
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
EPS = 1e-5

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments.
SEG = [12.60, 11.49, 13.30, 11.87, 12.51, 12.22, 11.58, 13.33, 14.18, 11.26]
# segments 08/09 are tempo-adjusted 1.05x in the mux (14.21s/15.10s raw)

# toy grid: rows = samples, columns = features
X = [[2, 1, 4, 0],
     [4, 3, 6, 2],
     [1, 5, 3, 7],
     [7, 2, 8, 4]]


def stats(vals):
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)  # population variance
    return mu, var


def normalize(vals):
    mu, var = stats(vals)
    return [(v - mu) / math.sqrt(var + EPS) for v in vals]


COL = [row[0] for row in X]          # feature 1 across the batch
ROW = list(X[0])                     # sample 1 across its features
COL_MU, COL_VAR = stats(COL)
ROW_MU, ROW_VAR = stats(ROW)
COL_N = normalize(COL)
ROW_N = normalize(ROW)
GAMMA, BETA = 2.0, 1.0
COL_Y = [GAMMA * v + BETA for v in COL_N]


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


def curve(points, color, width=5):
    m = VMobject()
    m.set_points_as_corners(points)
    m.set_stroke(color=color, width=width)
    return m


def gauss_curve(cx, cy, sx, sy, mu, sd, color):
    pts = []
    for i in range(81):
        x = -3.2 + 6.4 * i / 80
        y = math.exp(-0.5 * ((x - mu) / sd) ** 2) / sd
        pts.append([cx + sx * x, cy + sy * y, 0])
    return curve(pts, color)


def make_grid(cx, cy, values=None, highlight=None, hl_color=BLUE,
              dim_others=False, cell_w=0.98, cell_h=0.80, fmt="{:.0f}"):
    """4x4 grid; highlight=('col',j) or ('row',i). values: 4x4 numbers or
    preformatted strings."""
    values = X if values is None else values
    g = VGroup()
    x0 = cx - 1.5 * cell_w
    y0 = cy + 1.5 * cell_h
    # axis labels
    for j in range(4):
        g.add(txt(f"f{j+1}", size=21, color=MUTED, font=MONO)
              .move_to([x0 + j * cell_w, y0 + cell_h * 0.78, 0]))
    for i in range(4):
        g.add(txt(f"s{i+1}", size=21, color=MUTED, font=MONO)
              .move_to([x0 - cell_w * 0.82, y0 - i * cell_h, 0]))
    for i in range(4):
        for j in range(4):
            hl = highlight is not None and (
                (highlight[0] == "col" and highlight[1] == j) or
                (highlight[0] == "row" and highlight[1] == i) or
                (highlight[0] == "both" and (j == 0 or i == 0)))
            col = hl_color if hl else PANEL_EDGE
            if highlight is not None and highlight[0] == "both" and hl:
                col = BLUE if j == 0 else ORANGE
            cell = RoundedRectangle(
                corner_radius=0.09, width=cell_w - 0.10, height=cell_h - 0.10,
                stroke_color=col, stroke_width=4 if hl else 2,
                fill_color=col if hl else PANEL,
                fill_opacity=0.30 if hl else 0.85)
            cell.move_to([x0 + j * cell_w, y0 - i * cell_h, 0])
            v = values[i][j]
            label = v if isinstance(v, str) else fmt.format(v)
            tcol = INK if hl else (GREY if dim_others else MUTED)
            t = txt(label, size=(20 if len(label) >= 5 else 27) if hl else 25,
                    color=tcol, weight=BOLD if hl else None, font=MONO)
            t.move_to(cell.get_center())
            g.add(cell, t)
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


class BatchLayerNormVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.drift_scene()       # 02
        self.formula_scene()     # 03
        self.gamma_beta_scene()  # 04
        self.batch_norm_scene()  # 05
        self.layer_norm_scene()  # 06
        self.inference_scene()   # 07
        self.choose_scene()      # 08
        self.mechanism_scene()   # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   DEEP LEARNING", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("33.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Batch Norm vs Layer Norm", size=50, weight=BOLD)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Same formula — different averaging axis",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        grid = make_grid(-3.35, -0.95, highlight=("both", 0),
                         cell_w=0.86, cell_h=0.70)
        glab = txt("rows = samples · columns = features", size=22,
                   color=MUTED, font=MONO).move_to([-3.35, -2.62, 0])
        c1 = chip("BN: down a column", BLUE, w=4.3, h=0.74, size=28).move_to([3.25, 0.55, 0])
        c2 = chip("LN: across a row", ORANGE, w=4.3, h=0.74, size=28).move_to([3.25, -0.45, 0])
        sub = txt("x̂ = (x − μ) / √(σ² + ε)\nthen  y = γx̂ + β",
                  size=28, color=MUTED, font=MONO)
        sub.move_to([3.25, -1.55, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(grid), FadeIn(glab),
                  run_time=0.9)
        self.say("Why do transformers choose layer norm over batch norm?")
        self.wait(1.4)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.8)
        self.say("Same formula, different axis — that axis is the answer.")
        self.wait(2.0)
        self.finish(1)
        self.clear(badge, row, hook, grid, glab, c1, c2, sub)

    # -- 02 drift / saturation ----------------------------------------------
    def drift_scene(self):
        self.mark("02")
        head = header("THE PROBLEM", "Layer inputs keep shifting under you")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        rpan = panel(5.6, 4.7).move_to([3.55, -0.1, 0])
        lt = txt("activation distribution (schematic)", size=19, color=MUTED,
                 font=MONO).move_to([-3.3, 1.85, 0])
        axis = Line([-5.95, -1.75, 0], [-0.65, -1.75, 0],
                    color=PANEL_EDGE, stroke_width=3)
        bell = gauss_curve(-3.3, -1.75, 0.78, 1.55, -0.9, 0.55, BLUE)
        stage = txt("early training", size=25, color=BLUE, weight=BOLD,
                    font=MONO).move_to([-3.3, -2.18, 0])
        # sigmoid panel
        rt = txt("sigmoid / tanh", size=23, color=MUTED, font=MONO)
        rt.move_to([3.55, 1.85, 0])
        pts = []
        for i in range(81):
            x = -3.4 + 6.8 * i / 80
            y = 1 / (1 + math.exp(-x))
            pts.append([3.55 + 0.68 * x, -1.45 + 2.7 * y, 0])
        sig = curve(pts, GREEN)
        sat_r = Rectangle(width=1.35, height=3.3, stroke_width=0,
                          fill_color=RED, fill_opacity=0.14)
        sat_r.move_to([5.62, -0.1, 0])
        sat_l = Rectangle(width=1.35, height=3.3, stroke_width=0,
                          fill_color=RED, fill_opacity=0.14)
        sat_l.move_to([1.48, -0.1, 0])
        sat_lab = txt("flat tail:\ngradient ≈ 0", size=22, color=RED,
                      weight=BOLD, font=MONO).move_to([4.95, 0.95, 0])
        dot = Dot([3.55, -0.1, 0], radius=0.11, color=YELLOW)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(rt),
                  FadeIn(axis), run_time=0.7)
        self.play(Create(bell), FadeIn(stage), Create(sig), FadeIn(dot),
                  run_time=1.1)
        self.say("Lower layers update, so a later layer's inputs move.")
        self.wait(1.0)
        bell2 = gauss_curve(-3.3, -1.75, 0.78, 1.55, 0.35, 0.85, ORANGE)
        stage2 = txt("mean and spread drift →", size=25, color=ORANGE,
                     weight=BOLD, font=MONO).move_to([-3.3, -2.18, 0])
        self.play(Transform(bell, bell2), FadeTransform(stage, stage2),
                  dot.animate.move_to([4.75, 0.72, 0]), run_time=1.5)
        stage = stage2
        self.say("The distribution shifts and stretches as training goes.")
        bell3 = gauss_curve(-3.3, -1.75, 0.78, 1.55, 1.55, 1.30, RED)
        stage3 = txt("pushed into the tails", size=25, color=RED,
                     weight=BOLD, font=MONO).move_to([-3.3, -2.18, 0])
        self.play(Transform(bell, bell3), FadeTransform(stage, stage3),
                  FadeIn(sat_l), FadeIn(sat_r), FadeIn(sat_lab),
                  dot.animate.move_to([5.85, 1.16, 0]), run_time=1.5)
        stage = stage3
        self.say("In the flat tails, gradients nearly vanish.")
        self.wait(2.0)
        self.finish(2)
        self.clear(head, lpan, rpan, lt, rt, axis, bell, stage, sig, dot,
                   sat_l, sat_r, sat_lab)

    # -- 03 core formula ------------------------------------------------------
    def formula_scene(self):
        self.mark("03")
        head = header("THE SHARED CORE", "Recenter to mean 0, rescale to variance 1")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("x̂  =  (x − μ) / √(σ² + ε)", size=46, color=YELLOW,
                      weight=BOLD, font=MONO).move_to([0, 1.72, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("Subtract mu, divide by the square root of variance plus epsilon.")
        # number line: column values before -> after
        y = -0.35
        line = Line([-5.6, y, 0], [5.6, y, 0], color=PANEL_EDGE, stroke_width=3)
        ticks = VGroup()
        for v in range(-2, 9):
            x = -4.9 + v * 1.18
            ticks.add(Line([x, y - 0.12, 0], [x, y + 0.12, 0],
                           color=PANEL_EDGE, stroke_width=2),
                      txt(str(v), size=20, color=MUTED, font=MONO)
                      .move_to([x, y - 0.42, 0]))
        def pos(v):
            return [-4.9 + v * 1.18, y + 0.55, 0]
        dots = VGroup(*[Dot(pos(v), radius=0.13, color=BLUE) for v in COL])
        vlabs = VGroup(*[txt(f"{v:.0f}", size=24, color=BLUE, weight=BOLD,
                             font=MONO).move_to([pos(v)[0], y + 1.02, 0])
                         for v in COL])
        before = chip(f"before:  μ={COL_MU:.2f}   σ²={COL_VAR:.2f}", BLUE,
                      w=5.2, h=0.72, size=27).move_to([-3.1, -1.85, 0])
        eps_note = txt("ε ≈ 1e-5: only stops ÷0", size=24, color=MUTED,
                       font=MONO).move_to([3.55, -1.85, 0])
        self.play(FadeIn(line), FadeIn(ticks), FadeIn(dots), FadeIn(vlabs),
                  FadeIn(before), run_time=0.9)
        self.say(f"Take one group: mean {COL_MU:.1f}, variance {COL_VAR:.2f}.")
        self.wait(1.2)
        dots2 = VGroup(*[Dot(pos(v), radius=0.13, color=GREEN) for v in COL_N])
        vlabs2 = VGroup(*[txt(f"{v:+.2f}", size=23, color=GREEN, weight=BOLD,
                              font=MONO).move_to(
                                  [pos(v)[0], y + (1.42 if i in (1, 2) else 1.02), 0])
                          for i, v in enumerate(COL_N)])
        mu_n, var_n = stats(COL_N)
        after = chip(f"after:  mean={abs(mu_n):.2f}   var={var_n:.2f}", GREEN,
                     w=5.2, h=0.72, size=27).move_to([-3.1, -1.85, 0])
        self.play(Transform(dots, dots2), Transform(vlabs, vlabs2),
                  FadeTransform(before, after), FadeIn(eps_note), run_time=1.6)
        before = after
        self.say("Now mean zero, variance one — whatever it started as.")
        self.wait(2.0)
        self.finish(3)
        self.clear(head, formula, line, ticks, dots, vlabs, before, eps_note)

    # -- 04 gamma / beta --------------------------------------------------------
    def gamma_beta_scene(self):
        self.mark("04")
        head = header("THEN UNDO IT — LEARNABLY", "γ and β rescale and shift it back")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("y  =  γ · x̂  +  β", size=48, color=YELLOW,
                      weight=BOLD, font=MONO).move_to([0, 1.72, 0])
        self.play(Write(formula), run_time=1.0)
        self.say("Learnable gamma scales, beta shifts: y equals gamma x-hat plus beta.")
        y = -0.35
        line = Line([-5.6, y, 0], [5.6, y, 0], color=PANEL_EDGE, stroke_width=3)
        ticks = VGroup()
        for v in range(-2, 6):
            x = -4.2 + v * 1.25
            ticks.add(Line([x, y - 0.12, 0], [x, y + 0.12, 0],
                           color=PANEL_EDGE, stroke_width=2),
                      txt(str(v), size=20, color=MUTED, font=MONO)
                      .move_to([x, y - 0.42, 0]))
        def pos(v):
            return [-4.2 + v * 1.25, y + 0.55, 0]
        dots = VGroup(*[Dot(pos(v), radius=0.13, color=GREEN) for v in COL_N])
        vlabs = VGroup(*[txt(f"{v:+.2f}", size=23, color=GREEN, weight=BOLD,
                             font=MONO).move_to([pos(v)[0], y + 1.02, 0])
                         for v in COL_N])
        state = chip("x̂:  mean 0   var 1", GREEN, w=4.4, h=0.72, size=27)
        state.move_to([-3.4, -1.85, 0])
        gb = chip(f"γ = {GAMMA:.0f}    β = {BETA:.0f}", PURPLE, w=3.4,
                  h=0.72, size=28).move_to([2.9, -1.85, 0])
        self.play(FadeIn(line), FadeIn(ticks), FadeIn(dots), FadeIn(vlabs),
                  FadeIn(state), run_time=0.9)
        self.wait(1.2)
        dots2 = VGroup(*[Dot(pos(v), radius=0.13, color=PURPLE) for v in COL_Y])
        vlabs2 = VGroup(*[txt(f"{v:+.2f}", size=23, color=PURPLE, weight=BOLD,
                              font=MONO).move_to([pos(v)[0], y + 1.02, 0])
                          for v in COL_Y])
        mu_y, var_y = stats(COL_Y)
        state2 = chip(f"y:  mean {mu_y:.0f}   var {var_y:.0f}", PURPLE,
                      w=4.4, h=0.72, size=27).move_to([-3.4, -1.85, 0])
        self.play(FadeIn(gb), Transform(dots, dots2), Transform(vlabs, vlabs2),
                  FadeTransform(state, state2), run_time=1.6)
        state = state2
        self.say("Gamma two, beta one: mean one, variance four.")
        note = txt("per feature · init γ=1, β=0 · γ=σ, β=μ would undo it",
                   size=24, color=MUTED, font=MONO).move_to([0, -2.62, 0])
        self.play(FadeIn(note, shift=UP * 0.1), run_time=0.6)
        self.say("The network chooses its scale — normalization is not forced.")
        self.wait(1.8)
        self.finish(4)
        self.clear(head, formula, line, ticks, dots, vlabs, state, gb, note)

    # -- 05 batch norm: column --------------------------------------------------
    def batch_norm_scene(self):
        self.mark("05")
        head = header("BATCH NORM", "One feature, across the whole batch")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        grid = make_grid(-3.35, -0.45)
        arrow = Arrow([-6.25, 1.55, 0], [-6.25, -1.95, 0], color=BLUE,
                      stroke_width=6, buff=0.05,
                      max_tip_length_to_length_ratio=0.08)
        alab = txt("average down ↓", size=23, color=BLUE, weight=BOLD,
                   font=MONO).move_to([-5.15, 1.95, 0])
        self.play(FadeIn(grid), run_time=0.8)
        self.say("Batch norm chooses a column: one feature, every sample.")
        grid_hl = make_grid(-3.35, -0.45, highlight=("col", 0), hl_color=BLUE,
                            dim_others=True)
        self.play(FadeTransform(grid, grid_hl), FadeIn(arrow), FadeIn(alab),
                  run_time=1.0)
        grid = grid_hl
        side = VGroup(
            txt("feature f1, batch of 4", size=27, color=BLUE, weight=BOLD,
                font=MONO),
            txt(f"values  {COL}", size=25, color=MUTED, font=MONO),
            txt(f"μ = {COL_MU:.2f}    σ² = {COL_VAR:.2f}", size=28,
                color=YELLOW, weight=BOLD, font=MONO),
            txt(f"σ = {math.sqrt(COL_VAR):.2f}", size=25, color=MUTED,
                font=MONO),
        ).arrange(DOWN, buff=0.34).move_to([3.35, 0.95, 0])
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.8)
        self.say("This column's mean is three point five — batchmates set the scale.")
        self.wait(1.0)
        vals = [[f"{COL_N[i]:+.2f}"] + [str(X[i][j]) for j in range(1, 4)]
                for i in range(4)]
        grid_n = make_grid(-3.35, -0.45, values=vals, highlight=("col", 0),
                           hl_color=GREEN, dim_others=True)
        out = chip("f1 now: mean 0, var 1", GREEN, w=4.6, h=0.72, size=27)
        out.move_to([3.35, -1.15, 0])
        conv = txt("convolutions: batch × spatial positions,\nper channel",
                   size=24, color=MUTED).move_to([3.35, -2.05, 0])
        self.play(FadeTransform(grid, grid_n), FadeIn(out), run_time=1.4)
        grid = grid_n
        self.say("Each value is standardized using its batchmates.")
        self.play(FadeIn(conv, shift=UP * 0.1), run_time=0.6)
        self.wait(1.6)
        self.finish(5)
        self.clear(head, grid, arrow, alab, side, out, conv)

    # -- 06 layer norm: row -------------------------------------------------------
    def layer_norm_scene(self):
        self.mark("06")
        head = header("LAYER NORM", "One sample, across all its features")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        grid = make_grid(-3.35, -0.45)
        arrow = Arrow([-5.15, 1.62, 0], [-1.55, 1.62, 0], color=ORANGE,
                      stroke_width=6, buff=0.05,
                      max_tip_length_to_length_ratio=0.08)
        alab = txt("average across →", size=23, color=ORANGE, weight=BOLD,
                   font=MONO).move_to([-3.35, 1.98, 0])
        self.play(FadeIn(grid), run_time=0.8)
        self.say("Layer norm chooses a row: one sample, all its features.")
        grid_hl = make_grid(-3.35, -0.45, highlight=("row", 0),
                            hl_color=ORANGE, dim_others=True)
        self.play(FadeTransform(grid, grid_hl), FadeIn(arrow), FadeIn(alab),
                  run_time=1.0)
        grid = grid_hl
        side = VGroup(
            txt("sample s1, 4 features", size=27, color=ORANGE, weight=BOLD,
                font=MONO),
            txt(f"values  {ROW}", size=25, color=MUTED, font=MONO),
            txt(f"μ = {ROW_MU:.2f}    σ² = {ROW_VAR:.2f}", size=28,
                color=YELLOW, weight=BOLD, font=MONO),
            txt(f"σ = {math.sqrt(ROW_VAR):.2f}", size=25, color=MUTED,
                font=MONO),
        ).arrange(DOWN, buff=0.34).move_to([3.35, 0.95, 0])
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.8)
        self.say("This row's mean is one point seven five. No batchmates involved.")
        self.wait(1.0)
        vals = [[f"{v:+.2f}" for v in ROW_N]] + \
               [[str(v) for v in X[i]] for i in range(1, 4)]
        grid_n = make_grid(-3.35, -0.45, values=vals, highlight=("row", 0),
                           hl_color=GREEN, dim_others=True)
        out = chip("s1 now: mean 0, var 1", GREEN, w=4.6, h=0.72, size=27)
        out.move_to([3.35, -1.15, 0])
        solo = txt("works for a single sample,\nsame at train and test time",
                   size=24, color=MUTED).move_to([3.35, -2.05, 0])
        self.play(FadeTransform(grid, grid_n), FadeIn(out), run_time=1.4)
        grid = grid_n
        self.say("Same arithmetic, different grouping, different behavior.")
        self.play(FadeIn(solo, shift=UP * 0.1), run_time=0.6)
        self.wait(1.6)
        self.finish(6)
        self.clear(head, grid, arrow, alab, side, out, solo)

    # -- 07 train vs inference ------------------------------------------------------
    def inference_scene(self):
        self.mark("07")
        head = header("THE TRAP", "Batch norm behaves differently at test time")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("TRAIN", BLUE,
             "use this batch's μ_B, σ²_B\n\nand update running averages:\nμ_run ← (1−m)·μ_run + m·μ_B"),
            ("INFERENCE", GREEN,
             "freeze μ_run, σ²_run\nfrom training\n\none sample at a time is fine"),
        ]
        for j, (title, col, body) in enumerate(specs):
            x = -3.3 + 6.6 * j
            card = panel(6.0, 3.3).move_to([x, 0.35, 0])
            g = VGroup(txt(title, size=28, color=col, weight=BOLD, font=MONO),
                       txt(body, size=24, color=MUTED, font=MONO))
            g.arrange(DOWN, buff=0.35).move_to(card.get_center())
            if g.width > 5.5:
                g.scale_to_fit_width(5.5)
                g.move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("Training uses batch statistics, and tracks running averages.")
        self.wait(1.6)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("Inference freezes those running averages instead.")
        self.wait(1.6)
        trap = panel(11.6, 1.35).move_to([0, -1.95, 0])
        trap.set_stroke(color=RED, width=3)
        tq = VGroup(
            txt("FORGET eval()  →", size=25, color=RED, weight=BOLD, font=MONO),
            txt("predictions depend on whoever else is in the batch",
                size=26, weight=BOLD),
        ).arrange(RIGHT, buff=0.35)
        if tq.width > 11.1:
            tq.scale_to_fit_width(11.1)
        tq.move_to(trap.get_center())
        self.play(FadeIn(trap), FadeIn(tq, shift=UP * 0.1), run_time=0.7)
        self.say("Forget evaluation mode, and batchmates change your prediction.")
        self.wait(2.0)
        self.finish(7)
        self.clear(head, trap, tq, *cards)

    # -- 08 choosing ------------------------------------------------------------------
    def choose_scene(self):
        self.mark("08")
        head = header("CHOOSING", "Match the axis to the regime")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [
            ("SMALL BATCH", RED,
             "batch of 2, or correlated\nsamples ⇒ μ, σ² are noisy\nestimates. BN wobbles."),
            ("SEQUENCES", ORANGE,
             "variable lengths, padding,\nrecurrence ⇒ batch stats\nare awkward to define."),
            ("TRANSFORMERS", GREEN,
             "layer norm per token,\nacross hidden features.\nBatch-independent."),
        ]
        cards = []
        for j, (title, col, body) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.5).move_to([x, 0.25, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       txt(body, size=23, color=MUTED))
            g.arrange(DOWN, buff=0.35)
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.move_to([x, 0.55, 0])
            cards.append(VGroup(card, g))
        # token rows inside transformer card
        toks = VGroup()
        for i, w in enumerate([2.5, 2.5, 2.5]):
            bar = RoundedRectangle(corner_radius=0.08, width=w, height=0.34,
                                   stroke_color=GREEN, stroke_width=2,
                                   fill_color=GREEN, fill_opacity=0.25)
            bar.move_to([4.15, -0.55 - i * 0.48, 0])
            toks.add(bar, txt(f"token {i+1} → LN", size=19, color=GREEN,
                              font=MONO).move_to(bar.get_center()))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Tiny or correlated batches make batch statistics noisy.")
        self.wait(1.4)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Variable-length sequences make them awkward, too.")
        self.wait(1.4)
        self.play(FadeIn(cards[2], shift=UP * 0.15), FadeIn(toks), run_time=0.8)
        self.say("Layer norm is batch-independent — hence transformers.")
        note = txt("large-batch CNNs still often love batch norm",
                   size=24, color=MUTED, font=MONO).move_to([0, -2.25, 0])
        self.play(FadeIn(note, shift=UP * 0.1), run_time=0.6)
        self.wait(1.8)
        self.finish(8)
        self.clear(head, toks, note, *cards)

    # -- 09 mechanism, carefully ---------------------------------------------------------
    def mechanism_scene(self):
        self.mark("09")
        head = header("WHY IT HELPS — CAREFULLY", "The original story is debated")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lcard = panel(5.7, 3.6).move_to([-3.45, -0.1, 0])
        lg = VGroup(
            txt("ORIGINAL MOTIVATION", size=25, color=ORANGE, weight=BOLD,
                font=MONO),
            txt("“internal covariate shift”:\nlayer inputs keep moving", size=25),
            txt("later work: BN can help even\nwhen shift is not reduced", size=24,
                color=MUTED),
            txt("⇒ mechanism not settled", size=25, color=RED, weight=BOLD,
                font=MONO),
        ).arrange(DOWN, buff=0.36).move_to(lcard.get_center())
        if lg.width > 5.25:
            lg.scale_to_fit_width(5.25)
            lg.move_to(lcard.get_center())
        rpan = panel(6.1, 3.6).move_to([3.35, -0.1, 0])
        rt = txt("loss landscape (schematic)", size=23, color=MUTED, font=MONO)
        rt.move_to([3.35, 1.35, 0])
        rough_pts, smooth_pts = [], []
        for i in range(61):
            x = i / 60
            rough_pts.append([0.95 + 4.8 * x,
                              -1.35 + 1.9 * (1 - x) + 0.34 * math.sin(x * 34)
                              * (1 - x), 0])
            smooth_pts.append([0.95 + 4.8 * x, -1.35 + 1.9 * (1 - x) ** 1.6, 0])
        rough = curve(rough_pts, RED, width=4)
        smooth = curve(smooth_pts, GREEN, width=5)
        rlab = txt("rough", size=22, color=RED, font=MONO).move_to([1.55, 1.0, 0])
        slab = txt("smoother with norm", size=22, color=GREEN, font=MONO)
        slab.move_to([4.55, -1.62, 0])
        self.play(FadeIn(lcard), FadeIn(lg, shift=UP * 0.12), run_time=0.9)
        self.say("The original paper blamed internal covariate shift.")
        self.wait(1.6)
        self.play(FadeIn(rpan), FadeIn(rt), Create(rough), FadeIn(rlab),
                  run_time=1.0)
        self.say("Later work debates that as the mechanism.")
        self.play(Create(smooth), FadeIn(slab), run_time=1.1)
        chips = VGroup(
            chip("larger learning rates", GREEN, w=4.0, h=0.66, size=25),
            chip("BN: batch-noise regularization", BLUE, w=5.2, h=0.66, size=25),
        ).arrange(RIGHT, buff=0.4).move_to([0, -2.35, 0])
        self.play(FadeIn(chips, shift=UP * 0.1), run_time=0.7)
        self.say("Safer: smoother optimization, bigger steps, some regularization.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, lcard, lg, rpan, rt, rough, smooth, rlab, slab, chips)

    # -- 10 recap ---------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Column, row, then γ and β")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("BATCH NORM", "down a column:\none feature,\nacross the batch", BLUE),
            ("LAYER NORM", "across a row:\none sample,\nacross features", ORANGE),
            ("γ, β", "learnable scale\nand shift, per\nfeature", PURPLE),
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
        self.say("Batch norm down a column, layer norm across a row.")
        self.wait(2.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Batch size two, and predictions change with batchmates. Switch to what — why?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: batch size two, predictions shift. What do you switch?")
        end = txt("Batch Norm vs Layer Norm — 33 / 50", size=24, color=MUTED,
                  font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
