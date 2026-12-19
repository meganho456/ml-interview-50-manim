"""
ML Interview 50, #38: Scaling: Standardization vs Normalization.

Draft:  manim -ql ml38_scaling.py ScalingVideo
Final:  manim -qh --frame_rate 30 ml38_scaling.py ScalingVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: all numbers are computed in this file with numpy from original toy
data. Ages/incomes are 8 invented people; means/sds, raw and standardized
Euclidean distances, z-scores, min-max values (incl. an out-of-range test
value), and robust (median/IQR) values for [10,12,14,16,18,100] are computed,
not typed in. Bar lengths for raw age-vs-income and the loss-contour ellipses
are schematic (flagged on screen); every printed number is computed.
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    Ellipse, FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Rectangle,
    RoundedRectangle, Scene, Text, Transform, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments.
SEG = [13.05, 11.68, 11.90, 12.79, 12.43, 11.36, 12.34, 13.26, 11.79, 12.17]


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


# ---- toy data + computed scaling (numpy) -----------------------------------
AGES = np.array([22, 28, 30, 35, 40, 45, 52, 60], dtype=float)
INCOMES = np.array([32, 45, 50, 58, 65, 72, 85, 120], dtype=float) * 1000
AGE_MEAN, AGE_SD = AGES.mean(), AGES.std(ddof=1)
INC_MEAN, INC_SD = INCOMES.mean(), INCOMES.std(ddof=1)
SDS = np.array([AGE_SD, INC_SD])
Q = np.array([30.0, 50000.0]); A = np.array([31.0, 70000.0]); B = np.array([50.0, 51000.0])
RAW_A, RAW_B = np.linalg.norm(A - Q), np.linalg.norm(B - Q)
STD_A, STD_B = np.linalg.norm((A - Q) / SDS), np.linalg.norm((B - Q) / SDS)
DIFF_A, DIFF_B = (A - Q) / SDS, (B - Q) / SDS
AGE_Z = (AGES - AGE_MEAN) / AGE_SD
INC_MM = (INCOMES - INCOMES.min()) / (INCOMES.max() - INCOMES.min())
TEST_MM = (150000 - INCOMES.min()) / (INCOMES.max() - INCOMES.min())
X_OUT = np.array([10, 12, 14, 16, 18, 100], dtype=float)
OUT_MM = (X_OUT - X_OUT.min()) / (X_OUT.max() - X_OUT.min())
MED = np.median(X_OUT); Q1, Q3 = np.percentile(X_OUT, [25, 75]); IQR = Q3 - Q1
OUT_ROB = (X_OUT - MED) / IQR
OUT_Z = (X_OUT - X_OUT.mean()) / X_OUT.std(ddof=1)
SPLIT_Z = (50000 - INC_MEAN) / INC_SD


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


def strip(values, x0, x1, vmin, vmax, y, color, radius=0.09):
    pts = []
    for v in values:
        x = x0 + (float(v) - vmin) / (vmax - vmin) * (x1 - x0)
        pts.append(Dot([x, y, 0], radius=radius, color=color))
    return VGroup(*pts)


class ScalingVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.raw_scene()         # 02 raw distance picks B
        self.std_dist_scene()    # 03 standardized flips to A
        self.standardize_scene() # 04 z-score
        self.minmax_scene()      # 05 min-max
        self.outlier_scene()     # 06 outlier squashes
        self.robust_scene()      # 07 robust scaling
        self.when_scene()        # 08 when needed (+ gradient contours)
        self.trees_scene()       # 09 trees + leakage
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   #38", size=23, color=YELLOW,
                    weight=BOLD).move_to([0, 3.05, 0])
        num = txt("38.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Scaling: Standardization vs Normalization", size=44, weight=BOLD)
        if title.width > 10.8:
            title.scale_to_fit_width(10.8)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Income shouts in dollars. Age whispers in years.",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        # schematic raw-magnitude bars (flagged): income bar dwarfs age bar
        base_y = -1.55
        inc_bar = Rectangle(width=1.15, height=2.3, stroke_color=ORANGE,
                            stroke_width=2, fill_color=ORANGE, fill_opacity=0.75)
        inc_bar.move_to([-4.3, base_y + 1.15, 0])
        age_bar = Rectangle(width=1.15, height=0.06, stroke_color=BLUE,
                            stroke_width=2, fill_color=BLUE, fill_opacity=0.9)
        age_bar.move_to([-2.3, base_y + 0.03, 0])
        inc_lab = txt("income 50,000", size=24, color=ORANGE, weight=BOLD,
                      font=MONO).move_to([-4.3, 1.08, 0])
        age_lab = txt("age\n30", size=25, color=BLUE, weight=BOLD,
                      font=MONO).move_to([-2.3, -0.75, 0])
        flag = txt("(bar heights schematic)", size=20, color=MUTED,
                   font=MONO).move_to([-3.3, -2.05, 0])
        c1 = chip("z = (x − mean) / sd", BLUE, w=4.5, h=0.74, size=28).move_to([3.2, 0.55, 0])
        c2 = chip("min-max → [0, 1]", ORANGE, w=4.5, h=0.74, size=28).move_to([3.2, -0.5, 0])
        sub = txt("not interchangeable", size=24,
                  color=GREEN, weight=BOLD, font=MONO).move_to([3.2, -1.45, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.7)
        self.play(FadeIn(inc_bar, shift=UP * 0.3), FadeIn(age_bar),
                  FadeIn(inc_lab), FadeIn(age_lab), FadeIn(flag), run_time=0.9)
        self.say("Raw numbers let the biggest unit dominate.")
        self.wait(1.0)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.8)
        self.say("Two scalers, two different promises.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, inc_bar, age_bar, inc_lab, age_lab, flag, c1, c2, sub)

    # -- 02 raw distance ------------------------------------------------------
    def _people_table(self, highlight=None):
        rows = []
        data = [("query Q", "30", "50,000", YELLOW),
                ("A", "31", "70,000", BLUE),
                ("B", "50", "51,000", ORANGE)]
        head = txt("person      age      income", size=22, color=MUTED,
                   font=MONO).move_to([-3.3, 1.55, 0])
        rows.append(head)
        for i, (name, age, inc, col) in enumerate(data):
            y = 0.85 - i * 0.85
            r = txt(f"{name:<9} {age:>4}     {inc:>7}", size=26, color=col,
                    weight=BOLD, font=MONO).move_to([-3.3, y, 0])
            rows.append(r)
            if highlight == name:
                box = RoundedRectangle(corner_radius=0.12, width=5.6, height=0.72,
                                       stroke_color=GREEN, stroke_width=3,
                                       fill_color=GREEN, fill_opacity=0.12)
                box.move_to([-3.3, y, 0])
                rows.append(box)
        return VGroup(*rows)

    def raw_scene(self):
        self.mark("02")
        head = header("THE PROBLEM", "Raw distance: dollars decide the neighbour")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.3, 3.6).move_to([-3.3, 0.35, 0])
        table = self._people_table()
        self.play(FadeIn(lpan), FadeIn(table), run_time=0.8)
        self.say("A: one year older. B: twenty years older.")
        self.wait(1.4)
        da = chip(f"d(Q,A) = {RAW_A:,.0f}", BLUE, w=4.3, h=0.74, size=29).move_to([3.5, 1.0, 0])
        db = chip(f"d(Q,B) = {RAW_B:,.0f}  ← nearest", ORANGE, w=4.9, h=0.74, size=29).move_to([3.5, 0.0, 0])
        note = VGroup(
            txt("√(1²+20,000²) vs √(20²+1,000²)", size=22, color=MUTED, font=MONO),
            txt("the 1 vs 20 years barely register:\n20,000 dollars swamp them", size=24, color=RED),
        ).arrange(DOWN, buff=0.3).move_to([3.5, -1.35, 0])
        self.play(FadeIn(da, shift=UP * 0.12), run_time=0.7)
        self.play(FadeIn(db, shift=UP * 0.12), FadeIn(note), run_time=0.8)
        self.say("Raw Euclidean distance picks B — by units, not similarity.")
        self.wait(2.0)
        self.finish(2)
        self.clear(head, lpan, table, da, db, note)

    # -- 03 standardized distance ---------------------------------------------
    def std_dist_scene(self):
        self.mark("03")
        head = header("THE FIX", "Divide by each sd — the verdict flips")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        sds = txt(f"fitted sds:  age {AGE_SD:.1f} yr   •   income ${INC_SD:,.0f}",
                  size=26, color=YELLOW, weight=BOLD, font=MONO).move_to([0, 1.72, 0])
        self.play(FadeIn(sds), run_time=0.7)
        # computed standardized-diff bars
        groups = []
        for i, (name, diff, total, col) in enumerate(
                [("A", DIFF_A, STD_A, BLUE), ("B", DIFF_B, STD_B, ORANGE)]):
            y = 0.75 - i * 1.55
            lab = txt(f"{name}: Δage/sd = {diff[0]:.2f}   Δinc/sd = {diff[1]:.2f}",
                      size=26, color=col, weight=BOLD, font=MONO).move_to([-2.85, y + 0.42, 0])
            bars = VGroup()
            for j, v in enumerate(diff):
                w = max(abs(v) * 2.2, 0.05)
                bar = Rectangle(width=w, height=0.34, stroke_color=[BLUE, ORANGE][j],
                                stroke_width=2, fill_color=[BLUE, ORANGE][j],
                                fill_opacity=0.75)
                bar.move_to([-5.9 + w / 2, y - 0.15 - j * 0.45, 0])
                bars.add(bar)
            groups.append(VGroup(lab, bars))
        self.play(FadeIn(groups[0], shift=UP * 0.12), run_time=0.8)
        self.say("A differs by 0.08 sd of age, 0.73 sd of income.")
        self.play(FadeIn(groups[1], shift=UP * 0.12), run_time=0.8)
        self.say("B differs by 1.56 sd of age — now that counts.")
        da = chip(f"d(Q,A) = {STD_A:.2f}  ← nearest", BLUE, w=4.9, h=0.74, size=29).move_to([3.6, 0.75, 0])
        db = chip(f"d(Q,B) = {STD_B:.2f}", ORANGE, w=4.3, h=0.74, size=29).move_to([3.6, -0.25, 0])
        note = txt("same people, same formula —\nonly the units changed", size=24,
                   color=GREEN).move_to([3.6, -1.45, 0])
        self.play(FadeIn(da), FadeIn(db), FadeIn(note), run_time=0.8)
        self.wait(1.8)
        self.finish(3)
        self.clear(head, sds, da, db, note, *groups)

    # -- 04 standardization -----------------------------------------------------
    def standardize_scene(self):
        self.mark("04")
        head = header("STANDARDIZATION", "z = (x − mean) / sd")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = chip(f"ages: mean {AGE_MEAN:.0f}, sd {AGE_SD:.1f}  →  z-scores",
                       YELLOW, w=6.4, h=0.74, size=28).move_to([0, 1.72, 0])
        self.play(FadeIn(formula), run_time=0.7)
        # age strip -> z strip (animated transform of the same dots)
        axis1 = Line([-5.6, 0.75, 0], [5.6, 0.75, 0], color=PANEL_EDGE, stroke_width=3)
        lab1 = txt("age (years): 22 … 60", size=24, color=MUTED, font=MONO).move_to([-3.9, 1.18, 0])
        dots1 = strip(AGES, -5.6, 5.6, 18, 64, 0.75, BLUE)
        self.play(FadeIn(axis1), FadeIn(lab1), FadeIn(dots1), run_time=0.8)
        self.say("Subtract the mean, divide by the standard deviation.")
        axis2 = Line([-5.6, -0.85, 0], [5.6, -0.85, 0], color=PANEL_EDGE, stroke_width=3)
        zero = Line([0, -1.15, 0], [0, -0.55, 0], color=YELLOW, stroke_width=4)
        zlab = txt("z:  −1.32 … +1.64      0 = average", size=24, color=YELLOW,
                   weight=BOLD, font=MONO).move_to([-2.6, -0.42, 0])
        dots2 = strip(AGE_Z, -5.6, 5.6, -2.24, 2.24, -0.85, GREEN)
        self.play(FadeIn(axis2), FadeIn(zero), FadeIn(zlab), run_time=0.6)
        self.play(Transform(dots1, dots2), run_time=1.6)
        self.say("Mean zero, sd one — but z itself is unbounded.")
        cards = VGroup(
            chip("mean(z) = 0", BLUE, w=3.2, h=0.68, size=27),
            chip("sd(z) = 1", BLUE, w=3.2, h=0.68, size=27),
            chip("z = 3 is legal", ORANGE, w=3.6, h=0.68, size=27),
        ).arrange(RIGHT, buff=0.4).move_to([0, -1.95, 0])
        self.play(FadeIn(cards, shift=UP * 0.12), run_time=0.8)
        self.say("z = 3 just means three sds above the mean.")
        self.wait(1.8)
        self.finish(4)
        self.clear(head, formula, axis1, lab1, dots1, axis2, zero, zlab, cards)

    # -- 05 min-max ---------------------------------------------------------------
    def minmax_scene(self):
        self.mark("05")
        head = header("NORMALIZATION", "Min-max: squeeze into [0, 1]")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = chip("x' = (x − min) / (max − min)", YELLOW, w=6.2, h=0.74,
                       size=29).move_to([0, 1.72, 0])
        self.play(FadeIn(formula), run_time=0.7)
        axis1 = Line([-5.6, 0.75, 0], [5.6, 0.75, 0], color=PANEL_EDGE, stroke_width=3)
        lab1 = txt("income: $32k … $120k (training)", size=24, color=MUTED,
                   font=MONO).move_to([-3.2, 1.18, 0])
        dots1 = strip(INCOMES / 1000, -5.6, 5.6, 24, 128, 0.75, ORANGE)
        self.play(FadeIn(axis1), FadeIn(lab1), FadeIn(dots1), run_time=0.8)
        self.say("Minimum maps to zero, maximum maps to one.")
        axis2 = Line([-5.6, -0.85, 0], [5.6, -0.85, 0], color=PANEL_EDGE, stroke_width=3)
        ticks = VGroup(
            txt("0", size=24, color=YELLOW, weight=BOLD, font=MONO).move_to([-5.6, -1.28, 0]),
            txt("1", size=24, color=YELLOW, weight=BOLD, font=MONO).move_to([5.6, -1.28, 0]),
            txt("normalized income", size=24, color=YELLOW, weight=BOLD,
                font=MONO).move_to([-3.9, -0.42, 0]),
        )
        dots2 = strip(INC_MM, -5.6, 5.6, 0, 1, -0.85, GREEN)
        self.play(FadeIn(axis2), FadeIn(ticks), run_time=0.6)
        self.play(Transform(dots1, dots2), run_time=1.6)
        self.say("Everything in training now lives between 0 and 1.")
        test = VGroup(
            Dot([5.6 + (TEST_MM - 1) * 11.2, -0.85, 0], radius=0.11, color=RED),
            txt(f"test $150k → {TEST_MM:.2f}  (outside!)", size=24, color=RED,
                weight=BOLD, font=MONO).move_to([3.4, -1.95, 0]),
        )
        # keep the red dot on-canvas: place at right edge with arrow instead
        test[0].move_to([6.25, -0.85, 0])
        self.play(FadeIn(test), run_time=0.7)
        self.say("Beyond the training range? Outside [0, 1], unless clipped.")
        self.wait(1.6)
        self.finish(5)
        self.clear(head, formula, axis1, lab1, dots1, axis2, ticks, test)

    # -- 06 outlier squash ----------------------------------------------------------
    def outlier_scene(self):
        self.mark("06")
        head = header("THE OUTLIER TRAP", "One big value squashes everyone else")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        vals = txt("values:  10, 12, 14, 16, 18, 100", size=30, color=YELLOW,
                   weight=BOLD, font=MONO).move_to([0, 1.72, 0])
        self.play(FadeIn(vals), run_time=0.7)
        axis1 = Line([-5.6, 0.75, 0], [5.6, 0.75, 0], color=PANEL_EDGE, stroke_width=3)
        lab1 = txt("raw", size=24, color=MUTED, font=MONO).move_to([-5.9, 1.15, 0])
        cols = [BLUE] * 5 + [RED]
        dots1 = VGroup(*[Dot([-5.6 + (v / 100) * 11.2, 0.75, 0], radius=0.1, color=c)
                         for v, c in zip(X_OUT, cols)])
        self.play(FadeIn(axis1), FadeIn(lab1), FadeIn(dots1), run_time=0.8)
        self.say("Five ordinary values, one outlier at a hundred.")
        axis2 = Line([-5.6, -0.85, 0], [5.6, -0.85, 0], color=PANEL_EDGE, stroke_width=3)
        lab2 = txt("min-max → [0, 1]", size=24, color=ORANGE, weight=BOLD,
                   font=MONO).move_to([-4.35, -0.42, 0])
        dots2 = VGroup(*[Dot([-5.6 + v * 11.2, -0.85, 0], radius=0.1, color=c)
                         for v, c in zip(OUT_MM, cols)])
        self.play(FadeIn(axis2), FadeIn(lab2), run_time=0.6)
        self.play(Transform(dots1, dots2), run_time=1.6)
        self.say("Eighteen becomes 0.09. The rest huddle near zero.")
        note = VGroup(
            chip(f"18 → {OUT_MM[4]:.2f}", RED, w=2.9, h=0.68, size=28),
            txt("ordinary differences (10 vs 18) shrink to 0.09 of the axis;\n"
                "standardization squashes too: z from "
                f"{OUT_Z[0]:.2f} to {OUT_Z[4]:.2f}", size=23, color=MUTED),
        ).arrange(RIGHT, buff=0.45).move_to([0, -1.95, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.8)
        self.wait(2.0)
        self.finish(6)
        self.clear(head, vals, axis1, lab1, dots1, axis2, lab2, note)

    # -- 07 robust --------------------------------------------------------------------
    def robust_scene(self):
        self.mark("07")
        head = header("ROBUST SCALING", "Median and IQR shrug off outliers")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = chip("x' = (x − median) / IQR", YELLOW, w=5.4, h=0.74,
                       size=27).move_to([-3.55, 1.72, 0])
        stats = txt(f"median {MED:.0f}   Q1 {Q1:.1f}   Q3 {Q3:.1f}   IQR {IQR:.1f}",
                    size=22, color=GREEN, weight=BOLD, font=MONO).move_to([3.35, 1.72, 0])
        self.play(FadeIn(formula), FadeIn(stats), run_time=0.7)
        axis = Line([-5.6, 0.55, 0], [5.6, 0.55, 0], color=PANEL_EDGE, stroke_width=3)
        zero = Line([-5.6 + (0 - (-1.6)) / 3.2 * 11.2, 0.25, 0],
                    [-5.6 + (0 - (-1.6)) / 3.2 * 11.2, 0.85, 0],
                    color=YELLOW, stroke_width=4)
        lab = txt("robust ordinary: −1.0 … +0.6",
                  size=24, color=GREEN, weight=BOLD, font=MONO).move_to([-3.4, 1.05, 0])
        cols = [BLUE] * 5 + [RED]
        dots_r = VGroup(*[Dot([-5.6 + (v + 1.6) / 3.2 * 11.2, 0.55, 0],
                              radius=0.1, color=c)
                          for v, c in zip(OUT_ROB[:5], cols[:5])])
        arrow = Arrow([5.0, 0.55, 0], [6.3, 0.55, 0], color=RED,
                      stroke_width=5, buff=0, max_tip_length_to_length_ratio=0.25)
        out_lab = txt(f"100 → {OUT_ROB[5]:.0f} off chart", size=24, color=RED,
                      weight=BOLD, font=MONO).move_to([4.55, 1.05, 0])
        self.play(FadeIn(axis), FadeIn(zero), FadeIn(lab), run_time=0.6)
        self.play(FadeIn(dots_r, shift=UP * 0.12), run_time=0.8)
        self.say("Ordinary values keep their spacing: −1 to +0.6.")
        self.play(Create(arrow), FadeIn(out_lab), run_time=0.7)
        self.say("The outlier is still far — but it stops dictating the scale.")
        note = VGroup(
            txt("median/IQR barely move when one value explodes;\n"
                "mean, sd, min and max all chase the outlier", size=24, color=MUTED),
            chip("heavy tails → robust", GREEN, w=4.2, h=0.68, size=27),
        ).arrange(DOWN, buff=0.35).move_to([0, -1.35, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(7)
        self.clear(head, formula, stats, axis, zero, lab, dots_r, arrow, out_lab, note)

    # -- 08 when needed -----------------------------------------------------------------
    def when_scene(self):
        self.mark("08")
        head = header("WHEN IS IT NEEDED?", "Anything comparing magnitudes")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [("kNN", "distances", BLUE), ("SVM", "margins", ORANGE),
                 ("Neural nets", "gradients", GREEN),
                 ("Ridge / Lasso", "penalties", PURPLE), ("PCA", "variance", YELLOW)]
        cards = []
        for j, (name, why, col) in enumerate(specs):
            x = -5.2 + j * 2.6
            card = panel(2.45, 1.7).move_to([x, 1.05, 0])
            g = VGroup(txt(name, size=26, color=col, weight=BOLD, font=MONO),
                       txt(why, size=22, color=MUTED))
            if g.width > 2.25:
                g.scale_to_fit_width(2.25)
            g.arrange(DOWN, buff=0.22).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.18, run_time=1.4))
        self.say("kNN, SVM, neural nets, regularized linear models, PCA.")
        # gradient contours: schematic elongated vs circular
        left_c = VGroup(*[Ellipse(width=2.6 * s, height=0.55 * s,
                                  stroke_color=RED, stroke_width=3)
                          .move_to([-3.4, -1.35, 0]) for s in (1.0, 0.68, 0.4)])
        right_c = VGroup(*[Circle(radius=0.85 * s, stroke_color=GREEN,
                                  stroke_width=3).move_to([3.4, -1.35, 0])
                           for s in (1.0, 0.68, 0.4)])
        llab = txt("unscaled: stretched loss contours,\ngradient descent zigzags (schematic)",
                   size=22, color=RED).move_to([-3.4, -2.55, 0])
        rlab = txt("scaled: rounder contours,\nsteps go downhill (schematic)",
                   size=22, color=GREEN).move_to([3.4, -2.55, 0])
        self.play(Create(left_c), FadeIn(llab), run_time=0.9)
        self.say("Unscaled features stretch the loss surface; steps zigzag.")
        self.play(Create(right_c), FadeIn(rlab), run_time=0.9)
        self.say("Scaling rounds it out — one learning rate fits all.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, left_c, right_c, llab, rlab, *cards)

    # -- 09 trees + leakage ---------------------------------------------------------------
    def trees_scene(self):
        self.mark("09")
        head = header("EXCEPTIONS & LEAKAGE", "Trees don't care. Fitting scope does.")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.3).move_to([-3.3, -0.05, 0])
        tree = VGroup(
            txt("decision tree split", size=26, color=GREEN, weight=BOLD, font=MONO),
            txt("income > 50,000 ?", size=28, weight=BOLD, font=MONO),
            txt("⇕  same split, rescaled", size=23, color=MUTED, font=MONO),
            txt(f"z_income > {SPLIT_Z:.2f} ?", size=28, color=BLUE, weight=BOLD, font=MONO),
            txt("ordering unchanged →\nsame partitions, same tree", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.3).move_to([-3.3, -0.05, 0])
        self.play(FadeIn(lpan), FadeIn(tree, shift=UP * 0.12), run_time=0.9)
        self.say("Trees split on ordering; monotonic scaling changes nothing.")
        self.wait(1.2)
        pipe = VGroup(
            chip("fit scaler on TRAIN", GREEN, w=4.6, h=0.72, size=27),
            txt("↓  then transform", size=24, color=MUTED, font=MONO),
            chip("apply to test", BLUE, w=4.6, h=0.72, size=27),
            txt("fit on all data = test statistics\nleak into training ✗", size=24, color=RED),
        ).arrange(DOWN, buff=0.32).move_to([3.55, -0.05, 0])
        self.play(FadeIn(pipe, shift=UP * 0.12), run_time=0.9)
        self.say("Fit the scaler on training data only — inside the pipeline.")
        self.wait(2.0)
        self.finish(9)
        self.clear(head, lpan, tree, pipe)

    # -- 10 recap ----------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Pick the scaler by its failure mode")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("STANDARDIZE", "default choice;\nmean 0, sd 1,\nunbounded", BLUE),
            ("MIN-MAX", "need [0, 1] and\nno big outliers;\nclip new values", ORANGE),
            ("ROBUST", "heavy tails;\nmedian / IQR\nprotects spacing", GREEN),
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
        self.say("Standardize by default; normalize bounded; robust for tails.")
        self.wait(1.4)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Test income far beyond training: what breaks, and what do you do?",
                size=28, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: an out-of-range test income — what breaks?")
        end = txt("Scaling: Standardization vs Normalization — 38 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
