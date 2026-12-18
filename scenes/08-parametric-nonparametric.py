"""
ML Interview 50, #8: Parametric vs Non-Parametric Models.

Render a draft (720p) from the folder containing this file:
    manim -qm 08-parametric-nonparametric.py ParametricVideo
Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 08-parametric-nonparametric.py ParametricVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is shown
as on-screen captions. The voiced final muxes the generic synthetic
(Kokoro af_heart, speed 1.0) narration segments in the manifest onto this
render. That voice is not Megan's voice and not a clone of it.

Accuracy notes: "parametric" = fixed functional form with a fixed number of
parameters, independent of training-set size (linear/logistic regression,
naive Bayes, fixed-architecture neural net). "Non-parametric" = effective
complexity can grow with the data (kNN stores examples; an unpruned tree adds
nodes; kernel SVM keeps support vectors; random forest = many such trees).
Non-parametric models still have hyperparameters (k, depth, leaf size).
kNN prediction searches stored examples (an index can speed the search);
memory grows with n. Tree/kNN regression cannot extrapolate a trend beyond
the training range (predictions stay at leaf/neighbour values), while a
correctly specified fixed form can. Scatter/boundary drawings are schematic
illustrations of these mechanisms, computed from the plotted points where a
nearest-neighbour grid is shown.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Polygon, Rectangle,
    RoundedRectangle, Scene, Star, SurroundingRectangle, Text, VGroup,
    VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# Segment durations (s), tuned to the Kokoro segment lengths + a short beat.
SEG = [10.6, 12.5, 11.4, 13.0, 11.9, 11.9, 11.4, 10.4, 14.4, 11.5]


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
    t.next_to(k, DOWN, buff=0.12, aligned_edge=LEFT)
    if t.width > 12.4:
        t.scale_to_fit_width(12.4)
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


def rnd(i, salt=0):
    """Deterministic pseudo-random in [0,1)."""
    v = math.sin(i * 127.1 + salt * 311.7) * 43758.5453
    return v - math.floor(v)


def scatter(cx, cy, w, h, n_blue, n_orange, seed=0, pocket=0, r=0.075):
    """Two diagonal clusters in a box; optional orange pocket inside blue."""
    g = VGroup()
    pts = []
    for i in range(n_blue):
        x = cx - w / 2 + w * (0.08 + 0.52 * rnd(i, seed + 1))
        y = cy - h / 2 + h * (0.08 + 0.55 * rnd(i, seed + 2))
        # keep blue mostly below-left of diagonal
        if (x - cx) / w + (y - cy) / h > 0.18:
            y -= h * 0.35
        pts.append((x, y, BLUE))
    for i in range(n_orange):
        x = cx - w / 2 + w * (0.40 + 0.52 * rnd(i, seed + 3))
        y = cy - h / 2 + h * (0.38 + 0.55 * rnd(i, seed + 4))
        if (x - cx) / w + (y - cy) / h < -0.18:
            y += h * 0.35
        pts.append((x, y, ORANGE))
    for i in range(pocket):
        x = cx - w * 0.30 + w * 0.16 * (rnd(i, seed + 5) - 0.5)
        y = cy + h * 0.28 + h * 0.16 * (rnd(i, seed + 6) - 0.5)
        pts.append((x, y, ORANGE))
    for x, y, c in pts:
        g.add(Dot([x, y, 0], radius=r, color=c))
    return g, pts


def boundary_line(cx, cy, w, h, slope=-0.85, shift=0.0, color=GREEN, width=5):
    # line through centre with given dy/dx in data units, clipped roughly
    x0, x1 = cx - w / 2, cx + w / 2
    y0 = cy + shift - slope * w / 2 * (h / w) * 1.6
    y1 = cy + shift + slope * w / 2 * (h / w) * 1.6
    # slope negative => y falls as x rises for our diagonal clusters? use direct:
    y0 = cy + shift + abs(slope) * h / 2
    y1 = cy + shift - abs(slope) * h / 2
    return Line([x0, y0, 0], [x1, y1, 0], color=color, stroke_width=width)


def knn_grid(cx, cy, w, h, pts, cols=18, rows=13, k=5):
    """Colour each cell by kNN vote of the plotted points (computed)."""
    g = VGroup()
    cw, ch = w / cols, h / rows
    for ix in range(cols):
        for iy in range(rows):
            x = cx - w / 2 + cw * (ix + 0.5)
            y = cy - h / 2 + ch * (iy + 0.5)
            near = sorted(pts, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)[:k]
            votes = sum(1 for p in near if p[2] == ORANGE)
            c = ORANGE if votes * 2 > k else BLUE
            cell = Rectangle(width=cw * 1.02, height=ch * 1.02,
                             stroke_width=0, fill_color=c, fill_opacity=0.20)
            cell.move_to([x, y, 0])
            g.add(cell)
    return g


def wavy_boundary(cx, cy, w, h, amp, freq, color=GREEN, width=5):
    pts = []
    for i in range(61):
        t = i / 60
        x = cx - w / 2 + w * t
        y = cy + h * 0.42 - h * 0.84 * t + amp * math.sin(freq * t * 6.283)
        pts.append([x, max(cy - h / 2, min(cy + h / 2, y)), 0])
    m = VMobject()
    m.set_points_smoothly(pts)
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

    def title_card(self, badge_text, num_text, title_text, hook_text):
        badge = txt(badge_text, size=23, color=YELLOW, weight=BOLD)
        badge.move_to([0, 2.95, 0])
        num = txt(num_text, size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt(title_text, size=50, weight=BOLD)
        if title.width > 10.5:
            title.scale_to_fit_width(10.5)
        title_row = VGroup(num, title).arrange(RIGHT, buff=0.35)
        title_row.move_to([0, 2.15, 0])
        hook = txt(hook_text, size=32, color=MUTED)
        if hook.width > 12.2:
            hook.scale_to_fit_width(12.2)
        hook.move_to([0, 1.38, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title_row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        return badge, title_row, hook


class ParametricVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()
        self.form_scene()
        self.compress_scene()
        self.nonparam_scene()
        self.growing_scene()
        self.predict_scene()
        self.trap_scene()
        self.wins_scene()
        self.examples_scene()
        self.recap_scene()

    # -- 01 title / hook ----------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge, title_row, hook = self.title_card(
            "ML INTERVIEW 50   •   MODEL FAMILIES", "8.",
            "Parametric vs Non-Parametric",
            "One remembers 3 numbers. The other, every point.")
        lp = panel(5.6, 3.1).move_to([-3.15, -1.05, 0])
        rp = panel(5.6, 3.1).move_to([3.15, -1.05, 0])
        lt = txt("PARAMETRIC", size=25, color=BLUE, weight=BOLD, font=MONO)
        lt.move_to([-3.15, 0.18, 0])
        rt = txt("NON-PARAMETRIC", size=25, color=ORANGE, weight=BOLD, font=MONO)
        rt.move_to([3.15, 0.18, 0])
        dots_l, _ = scatter(-3.15, -1.25, 4.6, 2.2, 16, 16, seed=11, r=0.07)
        line_l = boundary_line(-3.15, -1.25, 4.6, 2.2)
        chips = VGroup(*[chip(s, BLUE, w=1.05, h=0.52, size=24)
                         for s in ("w1", "w2", "b")]).arrange(RIGHT, buff=0.22)
        chips.move_to([-3.15, -2.28, 0])
        dots_r, pts_r = scatter(3.15, -1.25, 4.6, 2.2, 34, 34, seed=21,
                                pocket=7, r=0.07)
        grid_r = knn_grid(3.15, -1.25, 4.6, 2.2, pts_r, cols=20, rows=10, k=5)
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(lt), FadeIn(rt), run_time=0.6)
        self.play(FadeIn(dots_l), Create(line_l), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.25, run_time=0.8))
        self.say("Same data, two models — which one should you ship?")
        self.play(FadeIn(grid_r), FadeIn(dots_r), run_time=0.9)
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, title_row, hook, lp, rp, lt, rt, dots_l, line_l,
                   chips, grid_r, dots_r)

    # -- 02 parametric: fixed form ------------------------------------------
    def form_scene(self):
        self.mark("02")
        head = header("PARAMETRIC", "Fix the form first, then fit the coefficients")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lp = panel(6.1, 4.6).move_to([-3.25, -0.25, 0])
        rp = panel(6.1, 4.6).move_to([3.25, -0.25, 0])
        self.play(FadeIn(lp), FadeIn(rp), run_time=0.5)
        dots, _ = scatter(-3.25, -0.25, 5.2, 3.9, 26, 26, seed=31)
        self.play(FadeIn(dots), run_time=0.7)
        line = boundary_line(-3.25, -0.25, 5.2, 3.9, shift=0.55)
        self.play(Create(line), run_time=0.8)
        self.say("Logistic regression: a weighted sum through a sigmoid.")
        for sh in (0.0, -0.35, 0.0):
            new = boundary_line(-3.25, -0.25, 5.2, 3.9, shift=sh)
            self.play(FadeTransform(line, new), run_time=1.1)
            line = new
            self.wait(0.35)
        form = VGroup(
            txt("p = sigmoid(w1·x1 + w2·x2 + b)", size=30, color=YELLOW,
                weight=BOLD, font=MONO),
            txt("form fixed before training", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.22)
        if form.width > 5.6:
            form.scale_to_fit_width(5.6)
        form.move_to([3.25, 1.15, 0])
        self.play(FadeIn(form, shift=UP * 0.12), run_time=0.7)
        rows = VGroup(
            txt("learned:  w1, w2, b   (3 numbers)", size=25, color=BLUE,
                weight=BOLD, font=MONO),
            txt("not learned: the shape itself", size=25, color=MUTED),
            txt("more data → same # of parameters", size=25, color=GREEN,
                weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT)
        if rows.width > 5.6:
            rows.scale_to_fit_width(5.6)
        rows.move_to([3.25, -0.85, 0])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in rows],
                              lag_ratio=0.3, run_time=1.2))
        self.say("Training only chooses a fixed set of coefficients.")
        self.wait(2.2)
        self.finish(2)
        self.clear(head, lp, rp, dots, line, form, rows)

    # -- 03 compression / rigidity ------------------------------------------
    def compress_scene(self):
        self.mark("03")
        head = header("PARAMETRIC", "Thousands of points compress into a few numbers")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lp = panel(6.1, 4.6).move_to([-3.25, -0.25, 0])
        rp = panel(6.1, 4.6).move_to([3.25, -0.25, 0])
        self.play(FadeIn(lp), FadeIn(rp), run_time=0.5)
        dots, _ = scatter(-3.25, -0.05, 5.2, 3.6, 55, 55, seed=41, pocket=12,
                          r=0.065)
        line = boundary_line(-3.25, -0.05, 5.2, 3.6)
        ring = SurroundingRectangle(
            VGroup(Dot([-5.20, 0.60, 0], radius=0.01),
                   Dot([-4.40, 1.32, 0], radius=0.01)),
            color=RED, stroke_width=3, buff=0.12, corner_radius=0.15)
        pocket_lab = txt("local pocket", size=22, color=RED, weight=BOLD)
        pocket_lab.move_to([-4.80, 1.58, 0])
        self.play(FadeIn(dots), Create(line), run_time=0.9)
        self.say("The boundary can tilt and shift — it cannot bend.")
        self.play(Create(ring), FadeIn(pocket_lab), run_time=0.7)
        arrow = Arrow([-0.05, 0.55, 0], [0.95, 0.55, 0], color=YELLOW,
                      stroke_width=5, buff=0.05)
        self.play(Create(arrow), run_time=0.5)
        chips = VGroup(*[chip(s, BLUE, w=1.25, h=0.66, size=28)
                         for s in ("w1", "w2", "b")]).arrange(RIGHT, buff=0.28)
        chips.move_to([3.25, 1.05, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=LEFT * 0.15) for c in chips],
                              lag_ratio=0.25, run_time=0.9))
        counter = chip("n = 100   →   3 params", GREEN, w=3.6, h=0.7, size=27)
        counter.move_to([3.25, 0.05, 0])
        self.play(FadeIn(counter), run_time=0.5)
        self.say("n grows; the parameter count does not.")
        new_counter = chip("n = 10,000   →   3 params", GREEN, w=4.1, h=0.7,
                           size=27)
        new_counter.move_to([3.25, 0.05, 0])
        self.play(FadeTransform(counter, new_counter), run_time=0.9)
        counter = new_counter
        note = txt("rigidity = strength (stable)\nand risk (misses structure)",
                   size=25, color=MUTED)
        note.move_to([3.25, -1.25, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("That rigidity is both the strength and the risk.")
        self.wait(2.0)
        self.finish(3)
        self.clear(head, lp, rp, dots, line, ring, pocket_lab, arrow, chips,
                   counter, note)

    # -- 04 non-parametric mechanisms ---------------------------------------
    def nonparam_scene(self):
        self.mark("04")
        head = header("NON-PARAMETRIC", "Complexity grows with the data")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lp = panel(6.1, 4.6).move_to([-3.25, -0.25, 0])
        rp = panel(6.1, 4.6).move_to([3.25, -0.25, 0])
        lt = txt("k-nearest neighbours", size=26, color=ORANGE, weight=BOLD)
        lt.move_to([-3.25, 1.68, 0])
        rt = txt("decision tree", size=26, color=ORANGE, weight=BOLD)
        rt.move_to([3.25, 1.68, 0])
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(lt), FadeIn(rt), run_time=0.5)
        dots, pts = scatter(-3.25, -0.55, 5.2, 3.6, 30, 30, seed=51, pocket=8,
                            r=0.07)
        grid = knn_grid(-3.25, -0.55, 5.2, 3.6, pts, cols=20, rows=14, k=5)
        self.play(FadeIn(grid), FadeIn(dots), run_time=0.9)
        self.say("kNN: the boundary is built from nearby examples.")
        star = Star(n=5, outer_radius=0.22, inner_radius=0.10, color=YELLOW,
                    fill_opacity=1, stroke_width=0)
        star.move_to([-2.2, 0.15, 0])
        near = sorted(pts, key=lambda p: (p[0] + 2.2) ** 2 + (p[1] - 0.15) ** 2)[:5]
        links = VGroup(*[DashedLine(star.get_center(), [p[0], p[1], 0],
                                    color=YELLOW, stroke_width=2.5,
                                    dash_length=0.08) for p in near])
        self.play(FadeIn(star), Create(links), run_time=0.8)
        self.wait(1.4)
        # tree rectangles: recursive partition, coloured by majority (schematic)
        rects = VGroup()
        boxes = [
            (0.85, -2.35, 2.55, 1.05, BLUE), (3.40, -2.35, 2.55, 1.05, ORANGE),
            (0.85, -1.30, 1.25, 1.05, BLUE), (2.10, -1.30, 1.30, 1.05, BLUE),
            (3.40, -1.30, 2.55, 1.05, ORANGE),
            (0.85, -0.25, 1.25, 1.15, BLUE), (2.10, -0.25, 1.30, 1.15, ORANGE),
            (3.40, -0.25, 1.25, 1.15, BLUE), (4.65, -0.25, 1.30, 1.15, ORANGE),
            (0.85, 0.90, 2.55, 0.45, ORANGE), (3.40, 0.90, 2.55, 0.45, ORANGE),
        ]
        # boxes given as (x_left, y_bottom, w, h, colour) in scene coords
        for x, y, w, h, c in boxes:
            r = Rectangle(width=w, height=h, stroke_color=PANEL_EDGE,
                          stroke_width=2, fill_color=c, fill_opacity=0.22)
            r.move_to([x + w / 2, y + h / 2, 0])
            rects.add(r)
        dots_r, _ = scatter(3.25, -0.55, 5.2, 3.6, 30, 30, seed=61, pocket=8,
                            r=0.07)
        self.play(FadeIn(rects), FadeIn(dots_r), run_time=0.9)
        self.say("A deep tree carves space into many small rectangles.")
        self.wait(2.2)
        self.finish(4)
        self.clear(head, lp, rp, lt, rt, grid, dots, star, links, rects,
                   dots_r)

    # -- 05 growing data (main animation) -----------------------------------
    def growing_scene(self):
        self.mark("05")
        head = header("AS DATA GROWS", "Fixed form vs flexible boundary")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lp = panel(6.1, 4.35).move_to([-3.25, -0.45, 0])
        rp = panel(6.1, 4.35).move_to([3.25, -0.45, 0])
        lt = txt("parametric: same shape", size=24, color=BLUE, weight=BOLD)
        lt.move_to([-3.25, 1.55, 0])
        rt = txt("non-parametric: more detail", size=25, color=ORANGE,
                 weight=BOLD)
        rt.move_to([3.25, 1.55, 0])
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(lt), FadeIn(rt), run_time=0.5)
        stages = [
            # n label, dots per class, line shift, wave amp, wave freq
            ("n = 20", 10, 0.45, 0.10, 0.7),
            ("n = 200", 45, 0.10, 0.30, 1.6),
            ("n = 2,000", 95, 0.0, 0.45, 2.8),
        ]
        counter = None
        left_g = right_g = None
        captions = [
            "Little data: both boundaries are rough guesses.",
            "More data: the line settles; the flexible one bends.",
            "Lots of data: new clusters get captured, not averaged away.",
        ]
        for idx, (lab, nd, shift, amp, freq) in enumerate(stages):
            dots_l, _ = scatter(-3.25, -0.65, 5.2, 3.5, nd, nd,
                                seed=71 + idx * 7, pocket=max(2, nd // 6),
                                r=0.06 if nd > 50 else 0.075)
            line_l = boundary_line(-3.25, -0.65, 5.2, 3.5, shift=shift)
            new_left = VGroup(dots_l, line_l)
            dots_r, pts_r = scatter(3.25, -0.65, 5.2, 3.5, nd, nd,
                                    seed=71 + idx * 7, pocket=max(2, nd // 6),
                                    r=0.06 if nd > 50 else 0.075)
            grid_r = knn_grid(3.25, -0.65, 5.2, 3.5, pts_r,
                              cols=14 + idx * 6, rows=10 + idx * 4, k=5)
            wave = wavy_boundary(3.25, -0.65, 5.2, 3.5, amp, freq)
            new_right = VGroup(grid_r, dots_r, wave)
            new_counter = chip(lab, YELLOW, w=2.2, h=0.62, size=28)
            new_counter.move_to([0, 2.02, 0])
            if counter is None:
                self.play(FadeIn(new_counter), FadeIn(new_left),
                          FadeIn(new_right), run_time=0.9)
            else:
                self.play(FadeTransform(counter, new_counter),
                          FadeOut(left_g), FadeOut(right_g),
                          FadeIn(new_left), FadeIn(new_right), run_time=1.3)
            counter, left_g, right_g = new_counter, new_left, new_right
            self.say(captions[idx])
            self.wait(1.9)
        self.finish(5)
        self.clear(head, lp, rp, lt, rt, counter, left_g, right_g)

    # -- 06 prediction-time cost --------------------------------------------
    def predict_scene(self):
        self.mark("06")
        head = header("PREDICTION TIME", "Where the bill arrives")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lp = panel(6.1, 3.9).move_to([-3.25, 0.05, 0])
        rp = panel(6.1, 3.9).move_to([3.25, 0.05, 0])
        lt = txt("parametric", size=26, color=BLUE, weight=BOLD, font=MONO)
        lt.move_to([-3.25, 1.62, 0])
        rt = txt("kNN (non-parametric)", size=26, color=ORANGE, weight=BOLD,
                 font=MONO)
        rt.move_to([3.25, 1.62, 0])
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(lt), FadeIn(rt), run_time=0.5)
        formula = txt("predict:  w·x + b", size=34, color=YELLOW, weight=BOLD,
                      font=MONO)
        formula.move_to([-3.25, 0.85, 0])
        self.play(FadeIn(formula, shift=UP * 0.12), run_time=0.6)
        self.say("Parametric prediction is one quick formula.")
        # memory bars
        def mem_bar(cx, frac, color, label):
            bg = RoundedRectangle(corner_radius=0.09, width=4.6, height=0.5,
                                  stroke_color=PANEL_EDGE, stroke_width=2,
                                  fill_color=PANEL, fill_opacity=1)
            bg.move_to([cx, -0.15, 0])
            fill = RoundedRectangle(corner_radius=0.09, width=4.6 * frac,
                                    height=0.5, stroke_width=0,
                                    fill_color=color, fill_opacity=0.9)
            fill.move_to([cx - 2.3 + 4.6 * frac / 2, -0.15, 0])
            lab = txt(label, size=23, color=MUTED, font=MONO)
            lab.move_to([cx, -0.68, 0])
            return VGroup(bg, fill, lab)
        mem_l = mem_bar(-3.25, 0.13, BLUE, "memory: a few numbers")
        fast = chip("fast, fixed cost", GREEN, w=3.0, h=0.62, size=26)
        fast.move_to([-3.25, -1.45, 0])
        self.play(FadeIn(mem_l), FadeIn(fast), run_time=0.7)
        dots, pts = scatter(3.25, 0.75, 5.0, 1.7, 34, 34, seed=81, r=0.065)
        star = Star(n=5, outer_radius=0.24, inner_radius=0.11, color=YELLOW,
                    fill_opacity=1, stroke_width=0)
        star.move_to([3.25, 0.75, 0])
        links = VGroup(*[DashedLine(star.get_center(), [p[0], p[1], 0],
                                    color=MUTED, stroke_width=1.6,
                                    dash_length=0.07) for p in pts[::3]])
        self.play(FadeIn(dots), FadeIn(star), run_time=0.7)
        self.say("kNN must search the stored examples.")
        self.play(Create(links), run_time=1.0)
        mem_r = mem_bar(3.25, 0.92, ORANGE, "memory: grows with n")
        self.play(FadeIn(mem_r), run_time=0.6)
        self.say("An index can speed the search — storage still grows.")
        strip = panel(12.4, 0.85).move_to([0, -2.45, 0])
        strip_t = txt("nuance: a tree predicts by following depth-many splits — but stores its nodes",
                      size=24, color=MUTED)
        if strip_t.width > 11.9:
            strip_t.scale_to_fit_width(11.9)
        strip_t.move_to(strip.get_center())
        self.play(FadeIn(strip), FadeIn(strip_t), run_time=0.6)
        self.wait(1.8)
        self.finish(6)
        self.clear(head, lp, rp, lt, rt, formula, mem_l, fast, dots, star,
                   links, mem_r, strip, strip_t)

    # -- 07 trap -------------------------------------------------------------
    def trap_scene(self):
        self.mark("07")
        head = header("THE TRAP", "“Non-parametric” does not mean “no parameters”")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        big = txt("non-parametric  ≠  no parameters", size=42, color=RED,
                  weight=BOLD, font=MONO)
        if big.width > 12.2:
            big.scale_to_fit_width(12.2)
        big.move_to([0, 1.75, 0])
        self.play(Write(big), run_time=1.0)
        self.say("Trap: non-parametric does not mean no parameters.")
        chips = VGroup(*[chip(s, YELLOW, w=2.75, h=0.72, size=26) for s in
                         ("k = 5", "max_depth", "min_samples_leaf",
                          "bandwidth")]).arrange(RIGHT, buff=0.35)
        if chips.width > 12.4:
            chips.scale_to_fit_width(12.4)
        chips.move_to([0, 0.75, 0])
        lab = txt("hyperparameters — you still choose these", size=25,
                  color=MUTED)
        lab.move_to([0, 0.12, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.22, run_time=1.1))
        self.play(FadeIn(lab), run_time=0.5)
        # complexity bars: fixed vs growing
        lp = panel(5.85, 2.5).move_to([-3.15, -1.55, 0])
        rp = panel(5.85, 2.5).move_to([3.15, -1.55, 0])
        lt = txt("parametric complexity", size=24, color=BLUE, weight=BOLD)
        lt.move_to([-3.15, -0.68, 0])
        rt = txt("non-parametric complexity", size=24, color=ORANGE,
                 weight=BOLD)
        rt.move_to([3.15, -0.68, 0])
        bars_l = VGroup()
        for i in range(3):
            b = Rectangle(width=0.75, height=0.85, stroke_width=0,
                          fill_color=BLUE, fill_opacity=0.85)
            b.move_to([-4.35 + i * 1.2, -1.95, 0])
            bars_l.add(b)
        bars_r = VGroup()
        for i, hgt in enumerate((0.35, 0.6, 0.9, 1.25)):
            b = Rectangle(width=0.75, height=hgt, stroke_width=0,
                          fill_color=ORANGE, fill_opacity=0.85)
            b.move_to([1.55 + i * 1.08, -2.38 + hgt / 2, 0])
            bars_r.add(b)
        nl = txt("n →", size=22, color=MUTED, font=MONO)
        nl.move_to([-1.55, -2.55, 0])
        nr = txt("n →", size=22, color=MUTED, font=MONO)
        nr.move_to([5.35, -2.55, 0])
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(lt), FadeIn(rt), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in bars_l],
                              lag_ratio=0.2, run_time=0.8),
                  LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in bars_r],
                              lag_ratio=0.2, run_time=0.8))
        self.play(FadeIn(nl), FadeIn(nr), run_time=0.4)
        self.say("Effective complexity is not fixed in advance.")
        self.wait(2.0)
        self.finish(7)
        self.clear(head, big, chips, lab, lp, rp, lt, rt, bars_l, bars_r, nl,
                   nr)

    # -- 08 when parametric wins ---------------------------------------------
    def wins_scene(self):
        self.mark("08")
        head = header("WHEN PARAMETRIC WINS", "Flexible is not always better")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lp = panel(6.1, 4.6).move_to([-3.25, -0.25, 0])
        rp = panel(6.1, 4.6).move_to([3.25, -0.25, 0])
        lt = txt("little data", size=26, color=YELLOW, weight=BOLD)
        lt.move_to([-3.25, 1.68, 0])
        rt = txt("extrapolation (regression)", size=26, color=YELLOW,
                 weight=BOLD)
        rt.move_to([3.25, 1.68, 0])
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(lt), FadeIn(rt), run_time=0.5)
        dots, _ = scatter(-3.25, -0.55, 5.2, 3.6, 9, 9, seed=91, r=0.09)
        wiggle = wavy_boundary(-3.25, -0.55, 5.2, 3.6, 0.55, 3.2, color=RED)
        line = boundary_line(-3.25, -0.55, 5.2, 3.6, color=GREEN)
        self.play(FadeIn(dots), run_time=0.6)
        self.play(Create(wiggle), run_time=0.9)
        self.say("With little data, flexibility chases noise.")
        self.play(Create(line), run_time=0.8)
        leg = VGroup(
            txt("— flexible: overfits", size=22, color=RED, font=MONO),
            txt("— fixed form: steadier", size=22, color=GREEN, font=MONO),
        ).arrange(RIGHT, buff=0.45)
        if leg.width > 6.0:
            leg.scale_to_fit_width(6.0)
        leg.move_to([-3.25, -2.82, 0])
        self.play(FadeIn(leg), run_time=0.5)
        # regression extrapolation: train range shaded, trend continues
        shade = Rectangle(width=3.1, height=3.6, stroke_width=0,
                          fill_color=BLUE, fill_opacity=0.10)
        shade.move_to([2.05, -0.55, 0])
        shade_lab = txt("training\nrange", size=21, color=MUTED)
        shade_lab.move_to([2.05, 0.95, 0])
        axis = Line([0.85, -2.15, 0], [5.75, -2.15, 0], color=PANEL_EDGE,
                    stroke_width=3)
        pts = VGroup()
        for i in range(16):
            x = 1.05 + 2.5 * rnd(i, 101)
            y = -1.95 + (x - 0.85) * 0.62 + 0.35 * (rnd(i, 102) - 0.5)
            pts.add(Dot([x, y, 0], radius=0.075, color=BLUE))
        trend = Line([0.95, -1.88, 0], [3.65, -0.21, 0], color=GREEN,
                     stroke_width=5)
        trend_ext = DashedLine([3.65, -0.21, 0], [5.65, 1.03, 0],
                               color=GREEN, stroke_width=5, dash_length=0.12)
        flat = DashedLine([3.65, -0.21, 0], [5.65, -0.21, 0], color=ORANGE,
                          stroke_width=5, dash_length=0.12)
        self.play(FadeIn(shade), FadeIn(shade_lab), FadeIn(axis),
                  FadeIn(pts), run_time=0.7)
        self.play(Create(trend), run_time=0.7)
        self.say("Beyond the training range, the fixed form extends the trend.")
        self.play(Create(trend_ext), Create(flat), run_time=0.9)
        gl = txt("linear: extends", size=23, color=GREEN, weight=BOLD,
                 font=MONO)
        gl.move_to([4.55, 0.88, 0])
        ol = txt("tree / kNN: flat", size=23, color=ORANGE, weight=BOLD,
                 font=MONO)
        ol.move_to([4.55, -0.62, 0])
        self.play(FadeIn(gl), FadeIn(ol), run_time=0.5)
        self.say("Tree and kNN predictions stay at leaf or neighbour values.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, lp, rp, lt, rt, dots, wiggle, line, leg, shade,
                   shade_lab, axis, pts, trend, trend_ext, flat, gl, ol)

    # -- 09 examples table ----------------------------------------------------
    def examples_scene(self):
        self.mark("09")
        head = header("EXAMPLES", "Know which family each model belongs to")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lp = panel(6.1, 4.6).move_to([-3.25, -0.25, 0])
        rp = panel(6.1, 4.6).move_to([3.25, -0.25, 0])
        lt = txt("PARAMETRIC — fixed # of params", size=25, color=BLUE,
                 weight=BOLD, font=MONO)
        lt.move_to([-3.25, 1.68, 0])
        rt = txt("NON-PARAMETRIC — grows with n", size=25, color=ORANGE,
                 weight=BOLD, font=MONO)
        rt.move_to([3.25, 1.68, 0])
        if lt.width > 5.8:
            lt.scale_to_fit_width(5.8)
        if rt.width > 5.8:
            rt.scale_to_fit_width(5.8)
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(lt), FadeIn(rt), run_time=0.5)
        left_rows = [
            ("linear / logistic regression", "coefficients only"),
            ("naive Bayes", "class priors + feature stats"),
            ("fixed-size neural network", "weights set by architecture"),
            ("LDA / QDA", "means + covariances"),
        ]
        right_rows = [
            ("k-nearest neighbours", "stores the training set"),
            ("decision tree", "nodes added as data grows"),
            ("random forest", "many deep trees"),
            ("kernel SVM", "keeps support vectors"),
        ]

        def rows(data, cx, color):
            g = VGroup()
            for i, (name, why) in enumerate(data):
                y = 0.95 - i * 0.92
                n = txt(name, size=26, weight=BOLD)
                if n.width > 5.5:
                    n.scale_to_fit_width(5.5)
                n.move_to([cx, y, 0])
                w = txt(why, size=22, color=MUTED, font=MONO)
                w.move_to([cx, y - 0.36, 0])
                g.add(VGroup(n, w))
            return g

        lg = rows(left_rows, -3.25, BLUE)
        rg = rows(right_rows, 3.25, ORANGE)
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in lg],
                              lag_ratio=0.25, run_time=1.4))
        self.say("Parametric: regression, naive Bayes, fixed-size networks.")
        self.wait(2.6)
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in rg],
                              lag_ratio=0.25, run_time=1.4))
        self.say("Non-parametric: kNN, trees, forests, kernel SVM.")
        self.wait(2.4)
        self.finish(9)
        self.clear(head, lp, rp, lt, rt, lg, rg)

    # -- 10 recap -------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Fixed form vs growing complexity")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("PARAMETRIC", "fixed form\nfew parameters\nfast prediction", BLUE),
            ("NON-PARAMETRIC", "complexity grows\nwith data\nstores structure", ORANGE),
            ("CHOOSE BY", "data size, structure,\nand where you\nmust predict", YELLOW),
        ]
        cards = []
        for j, (title, note, color) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            t = txt(title, size=26, color=color, weight=BOLD, font=MONO)
            if t.width > 3.55:
                t.scale_to_fit_width(3.55)
            t.move_to([x, 1.68, 0])
            n = txt(note, size=24, color=MUTED)
            n.move_to([x, 0.68, 0])
            cards.append(VGroup(card, t, n))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Fixed form, few parameters — versus complexity that grows.")
        self.wait(3.0)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("You must predict far outside the training range. Which family, and why?",
                size=26, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: far outside the training range — which family?")
        end = txt("Parametric vs Non-Parametric — 8 / 50", size=24,
                  color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.9)
        self.wait(0.4)
