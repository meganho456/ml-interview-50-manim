"""
ML Interview 50, #37: Feature Engineering & Encoding Categoricals.

Draft:  manim -qm ml37_feature_engineering.py FeatureEngineeringVideo
Final:  manim -qh --frame_rate 30 ml37_feature_engineering.py FeatureEngineeringVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: all numbers are computed in this file with numpy from original toy
data. The 4-row table, its one-hot matrix, ordinal codes, target-encoding
counts/means with smoothing (m=10), the out-of-fold fallback mean, the
polynomial-hash buckets (mod 8), the lognormal price sample (600 points,
seed 37) with raw/log skewness and histograms, price-per-area ratios, and
the cyclical sin/cos hour coordinates and chord distance are all computed,
not typed in. Schematic only: the 10,000-city cardinality illustration
(density arithmetic is exact), the 5-fold diagram, and the train/test
pipeline boxes.
"""
import math
import os

import numpy as np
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
SEG = [12.24, 10.68, 12.58, 11.34, 11.70, 10.59, 12.37, 12.39, 11.11, 12.32]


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


# ---- toy data + computed encodings (numpy) ---------------------------------
ROWS = [("SF", "M", 850, 23), ("NYC", "L", 1200, 9),
        ("LA", "S", 620, 14), ("SF", "L", 980, 0)]          # city, size, $k, hour
CITIES = sorted({r[0] for r in ROWS})                        # LA, NYC, SF
ONEHOT = np.array([[1 if r[0] == c else 0 for c in CITIES] for r in ROWS])
UNSEEN = np.array([1 if "Austin" == c else 0 for c in CITIES])
SIZE_CODE = {"S": 0, "M": 1, "L": 2}
CITY_CODE = {c: i for i, c in enumerate(CITIES)}
N_CITIES_BIG = 10_000
DENSITY_PCT = 100.0 / N_CITIES_BIG                           # one 1 per row

# target encoding: counts and raw means per city, smoothed toward global mean
T_CITIES = ["City A", "City B", "City C", "City D"]
T_N = np.array([200, 80, 10, 1], dtype=float)
T_MEAN = np.array([0.30, 0.55, 0.80, 1.00])
T_GLOBAL = float((T_N * T_MEAN).sum() / T_N.sum())
SMOOTH_M = 10.0
T_SMOOTH = (T_N * T_MEAN + SMOOTH_M * T_GLOBAL) / (T_N + SMOOTH_M)
# out-of-fold fallback for the single City D row: mean of all other rows
OOF_FALLBACK = float(((T_N * T_MEAN).sum() - 1.0) / (T_N.sum() - 1.0))

# hashing: deterministic polynomial hash into 8 buckets (toy size)
HASH_CITIES = ["SF", "NYC", "LA", "Austin", "Miami",
               "Denver", "Boston", "Seattle", "Chicago", "Phoenix"]
N_BUCKETS = 8


def hash_bucket(s, buckets=N_BUCKETS):
    v = 0
    for ch in s:
        v = (v * 31 + ord(ch)) % 1_000_003
    return v % buckets


BUCKETS = {c: hash_bucket(c) for c in HASH_CITIES}

# numeric: lognormal prices ($k), raw vs log skewness + histograms
_rng = np.random.default_rng(37)
PRICES = np.exp(_rng.normal(np.log(400), 0.9, 600))


def _skew(x):
    z = (x - x.mean()) / x.std()
    return float((z ** 3).mean())


SKEW_RAW, SKEW_LOG = _skew(PRICES), _skew(np.log(PRICES))
HIST_RAW = np.histogram(PRICES, bins=8)[0]
HIST_LOG = np.histogram(np.log(PRICES), bins=8)[0]
BIN_EDGES = np.array([500, 750, 1000])
BIN_OF_850 = int(np.digitize(850, BIN_EDGES))                # 0-based bin index

# ratios / interactions / cyclical hour
RATIO_A = 850_000 / 1_700
RATIO_B = 744_000 / 1_240
INTERACTION = 3 * 2                                          # bedrooms x bathrooms


def hour_pt(h):
    return np.array([math.sin(2 * math.pi * h / 24),
                     math.cos(2 * math.pi * h / 24)])


CHORD_23_0 = float(np.linalg.norm(hour_pt(23) - hour_pt(0)))


def cell(value, w=1.15, h=0.62, color=INK, edge=PANEL_EDGE, size=26, bold=False):
    box = RoundedRectangle(corner_radius=0.09, width=w, height=h,
                           stroke_color=edge, stroke_width=2,
                           fill_color=PANEL, fill_opacity=0.95)
    lab = txt(str(value), size=size, color=color,
              weight=BOLD if bold else None, font=MONO)
    if lab.width > w - 0.1:
        lab.scale_to_fit_width(w - 0.1)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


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


class FeatureEngineeringVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01 raw table -> numbers
        self.onehot_scene()      # 02 one-hot matrix
        self.unseen_scene()      # 03 unseen category + cardinality
        self.ordinal_scene()     # 04 ordinal: real vs fake order
        self.target_scene()      # 05 target encoding + smoothing
        self.leakage_scene()     # 06 leakage trap, out-of-fold
        self.hashing_scene()     # 07 hashing / high cardinality
        self.numeric_scene()     # 08 log skew + binning
        self.ratio_scene()       # 09 ratios, interactions, cyclical
        self.recap_scene()       # 10 fit on train only + recap

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   #37   •   FEATURES", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.15, 0])
        num = txt("37.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Feature Engineering & Encoding", size=46, weight=BOLD)
        if title.width > 10.8:
            title.scale_to_fit_width(10.8)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.45, 0])
        hook = txt("Models eat numbers. Your table says “SF”, “M”, 11pm.",
                   size=30, color=MUTED).move_to([0, 1.78, 0])
        # raw table (left)
        raw = VGroup()
        heads = ["city", "size", "hour"]
        for j, htxt in enumerate(heads):
            c = cell(htxt, w=1.25, color=YELLOW, size=24, bold=True)
            c.move_to([-5.55 + j * 1.38, 0.85, 0]); raw.add(c)
        for i, r in enumerate(ROWS):
            for j, v in enumerate([r[0], r[1], r[3]]):
                c = cell(v, w=1.25, color=ORANGE if j < 2 else INK, size=26)
                c.move_to([-5.55 + j * 1.38, 0.08 - i * 0.74, 0]); raw.add(c)
        raw_lab = txt("raw table", size=23, color=MUTED, font=MONO)
        raw_lab.move_to([-4.17, 1.42, 0])
        arrow = Arrow([-2.15, -0.35, 0], [-1.15, -0.35, 0], color=GREEN,
                      stroke_width=6, buff=0.05, max_tip_length_to_length_ratio=0.22)
        # numeric matrix (right): one-hot city + size code + hour
        mat = VGroup()
        mheads = CITIES + ["size", "hour"]
        for j, htxt in enumerate(mheads):
            c = cell(htxt, w=1.05, color=YELLOW, size=22, bold=True)
            c.move_to([-0.35 + j * 1.16, 0.85, 0]); mat.add(c)
        for i, r in enumerate(ROWS):
            vals = list(ONEHOT[i]) + [SIZE_CODE[r[1]], r[3]]
            for j, v in enumerate(vals):
                col = GREEN if (j < 3 and v == 1) else (GREY if j < 3 else INK)
                c = cell(v, w=1.05, color=col, size=26, bold=(j < 3 and v == 1))
                c.move_to([-0.35 + j * 1.16, 0.08 - i * 0.74, 0]); mat.add(c)
        mat_lab = txt("numeric features", size=23, color=GREEN, font=MONO)
        mat_lab.move_to([1.97, 1.42, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=0.9)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        self.play(FadeIn(raw_lab), LaggedStart(
            *[FadeIn(c, scale=0.9) for c in raw], lag_ratio=0.05, run_time=1.1))
        self.say("City, size, hour — none of that is a number yet.")
        self.play(Create(arrow), FadeIn(mat_lab), LaggedStart(
            *[FadeIn(c, scale=0.9) for c in mat], lag_ratio=0.04, run_time=1.2))
        self.say("Encode honestly: no invented order, no leaked label.")
        sub = txt("every encoding choice is a modelling assumption",
                  size=25, color=YELLOW, weight=BOLD, font=MONO).move_to([0, -2.62, 0])
        self.play(FadeIn(sub, shift=UP * 0.12), run_time=0.6)
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, raw, raw_lab, arrow, mat, mat_lab, sub)

    # -- 02 one-hot -----------------------------------------------------------
    def onehot_scene(self):
        self.mark("02")
        head = header("ML INTERVIEW 50 • #37  ·  ONE-HOT",
                      "One column per category, a single 1 per row")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        left = VGroup()
        for i, r in enumerate(ROWS):
            c = cell(r[0], w=1.7, h=0.72, color=ORANGE, size=30, bold=True)
            c.move_to([-4.9, 1.05 - i * 0.9, 0]); left.add(c)
        left_lab = txt("city", size=25, color=MUTED, font=MONO).move_to([-4.9, 1.78, 0])
        arrow = Arrow([-3.75, -0.3, 0], [-2.75, -0.3, 0], color=GREEN,
                      stroke_width=6, buff=0.05, max_tip_length_to_length_ratio=0.22)
        self.play(FadeIn(left_lab), LaggedStart(
            *[FadeIn(c, shift=RIGHT * 0.15) for c in left], lag_ratio=0.15,
            run_time=1.0))
        self.say("Start with the city column: four rows, three cities.")
        mat = VGroup()
        for j, cname in enumerate(CITIES):
            c = cell(f"is_{cname}", w=1.55, h=0.72, color=YELLOW, size=25, bold=True)
            c.move_to([-1.55 + j * 1.72, 1.78, 0]); mat.add(c)
        rows_g = []
        for i in range(len(ROWS)):
            rg = VGroup()
            for j in range(3):
                v = int(ONEHOT[i, j])
                c = cell(v, w=1.55, h=0.72,
                         color=GREEN if v else GREY,
                         edge=GREEN if v else PANEL_EDGE, size=32, bold=bool(v))
                c.move_to([-1.55 + j * 1.72, 1.05 - i * 0.9, 0]); rg.add(c)
            rows_g.append(rg)
        self.play(Create(arrow), FadeIn(mat), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows_g],
                              lag_ratio=0.3, run_time=1.6))
        self.say("Each row lights exactly one column: its own city.")
        notes = VGroup(
            txt("no order,\nno distance", size=26, color=GREEN, weight=BOLD, font=MONO),
            txt("SF is not “more”\nthan NYC or LA", size=24, color=MUTED),
            txt("linear model: one\nweight per city", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([5.15, 0.35, 0])
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.wait(2.0)
        self.finish(2)
        self.clear(head, left, left_lab, arrow, mat, notes, *rows_g)

    # -- 03 unseen + cardinality ----------------------------------------------
    def unseen_scene(self):
        self.mark("03")
        head = header("ML INTERVIEW 50 • #37  ·  ONE-HOT TRAPS",
                      "Unseen categories and cardinality blow-up")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        new = cell("Austin", w=2.0, h=0.72, color=RED, edge=RED, size=29, bold=True)
        new.move_to([-4.9, 1.15, 0])
        new_lab = txt("unseen at test time", size=23, color=RED, font=MONO)
        new_lab.move_to([-4.9, 1.82, 0])
        arrow = Arrow([-3.7, 1.15, 0], [-2.7, 1.15, 0], color=RED,
                      stroke_width=6, buff=0.05, max_tip_length_to_length_ratio=0.22)
        zeros = VGroup()
        for j, cname in enumerate(CITIES):
            c = cell(f"is_{cname}", w=1.45, h=0.6, color=YELLOW, size=23, bold=True)
            c.move_to([-1.75 + j * 1.6, 1.82, 0]); zeros.add(c)
            v = cell(int(UNSEEN[j]), w=1.45, h=0.72, color=RED, edge=RED,
                     size=32, bold=True)
            v.move_to([-1.75 + j * 1.6, 1.15, 0]); zeros.add(v)
        fix = chip("fix: “unknown” bucket", GREEN, w=4.4, h=0.68, size=26)
        fix.move_to([4.35, 1.45, 0])
        fix2 = txt("train it on rare cities\nso it is not a surprise", size=23, color=MUTED)
        fix2.move_to([4.35, 0.62, 0])
        self.play(FadeIn(new_lab), FadeIn(new, scale=0.9), run_time=0.7)
        self.play(Create(arrow), FadeIn(zeros), run_time=0.9)
        self.say("Unseen city: all zeros — no column claims this row.")
        self.play(FadeIn(fix), FadeIn(fix2), run_time=0.7)
        # cardinality blow-up bars (log-ish schematic widths, exact counts)
        lab_a = txt("3 cities → 3 columns", size=26, color=BLUE, weight=BOLD, font=MONO)
        lab_a.move_to([-4.55, -0.55, 0])
        bar_a = Rectangle(width=0.7, height=0.5, stroke_color=BLUE, stroke_width=2,
                          fill_color=BLUE, fill_opacity=0.75).move_to([-2.15, -0.55, 0])
        lab_b = txt(f"{N_CITIES_BIG:,} cities → {N_CITIES_BIG:,} columns",
                    size=24, color=RED, weight=BOLD, font=MONO)
        lab_b.move_to([-4.05, -1.5, 0])
        bar_b = Rectangle(width=5.0, height=0.5, stroke_color=RED, stroke_width=2,
                          fill_color=RED, fill_opacity=0.35).move_to([2.85, -1.5, 0])
        dens = txt(f"each row: one 1, {N_CITIES_BIG - 1:,} zeros "
                   f"({DENSITY_PCT:.2f}% dense)",
                   size=25, color=YELLOW, weight=BOLD, font=MONO).move_to([0, -2.35, 0])
        self.play(FadeIn(lab_a), FadeIn(bar_a, shift=RIGHT * 0.2), run_time=0.7)
        self.play(FadeIn(lab_b), FadeIn(bar_b, shift=RIGHT * 0.3), run_time=0.9)
        self.say("And cardinality explodes: ten thousand cities, ten thousand columns.")
        self.play(FadeIn(dens, shift=UP * 0.12), run_time=0.6)
        self.wait(1.6)
        self.finish(3)
        self.clear(head, new, new_lab, arrow, zeros, fix, fix2,
                   lab_a, bar_a, lab_b, bar_b, dens)

    # -- 04 ordinal -------------------------------------------------------------
    def ordinal_scene(self):
        self.mark("04")
        head = header("ML INTERVIEW 50 • #37  ·  ORDINAL",
                      "Integers only when the order is real")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(5.9, 4.55).move_to([-3.35, -0.15, 0])
        rpan = panel(5.9, 4.55).move_to([3.35, -0.15, 0])
        ltitle = txt("size: order is real  ✓", size=28, color=GREEN,
                     weight=BOLD, font=MONO).move_to([-3.35, 1.68, 0])
        rtitle = txt("city: order is fake  ✗", size=28, color=RED,
                     weight=BOLD, font=MONO).move_to([3.35, 1.68, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(ltitle), FadeIn(rtitle),
                  run_time=0.8)
        steps = VGroup()
        for i, s in enumerate(["S", "M", "L"]):
            c = cell(f"{s} → {SIZE_CODE[s]}", w=2.3, h=0.72,
                     color=GREEN, edge=GREEN, size=30, bold=True)
            c.move_to([-4.55 + i * 1.2, -0.85 + i * 0.85, 0]); steps.add(c)
        lnote = txt("S < M < L: a split at 1.5\nmeans “large vs the rest”",
                    size=24, color=MUTED).move_to([-3.35, -1.85, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in steps],
                              lag_ratio=0.3, run_time=1.2))
        self.play(FadeIn(lnote), run_time=0.6)
        self.say("Size has a real order, so zero, one, two is honest.")
        codes = VGroup()
        for i, cname in enumerate(CITIES):
            c = cell(f"{cname} → {CITY_CODE[cname]}", w=2.5, h=0.72,
                     color=RED, edge=RED, size=29, bold=True)
            c.move_to([3.35, 0.85 - i * 0.92, 0]); codes.add(c)
        rnote = txt("implies SF − NYC = NYC − LA,\nand SF > NYC > LA. Invented!",
                    size=24, color=RED).move_to([3.35, -1.85, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in codes],
                              lag_ratio=0.3, run_time=1.2))
        self.play(FadeIn(rnote), run_time=0.6)
        self.say("City codes invent order and equal gaps. Trees can still split, painfully.")
        self.wait(1.8)
        self.finish(4)
        self.clear(head, lpan, rpan, ltitle, rtitle, steps, lnote, codes, rnote)

    # -- 05 target encoding -------------------------------------------------------
    def target_scene(self):
        self.mark("05")
        head = header("ML INTERVIEW 50 • #37  ·  TARGET ENCODING",
                      "Replace the category with its mean outcome")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt(f"smoothed = (n·mean + m·global) / (n + m),   "
                      f"m = {int(SMOOTH_M)},  global = {T_GLOBAL:.2f}",
                      size=29, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.72, 0])
        self.play(Write(formula), run_time=1.0)
        self.say("Each city becomes its average outcome — smoothed if rare.")
        heads = ["city", "n", "raw mean", "smoothed"]
        xs = [-4.6, -2.55, -0.55, 1.75]
        table = VGroup()
        for j, htxt in enumerate(heads):
            c = cell(htxt, w=1.95, h=0.62, color=YELLOW, size=25, bold=True)
            c.move_to([xs[j], 0.95, 0]); table.add(c)
        rows_g, smooth_cells = [], []
        for i in range(4):
            rg = VGroup()
            vals = [T_CITIES[i], int(T_N[i]), f"{T_MEAN[i]:.2f}"]
            cols = [ORANGE, INK, INK]
            for j, v in enumerate(vals):
                c = cell(v, w=1.95, h=0.68, color=cols[j], size=28,
                         bold=(j == 0))
                c.move_to([xs[j], 0.18 - i * 0.82, 0]); rg.add(c)
            sc = cell(f"{T_SMOOTH[i]:.2f}", w=1.95, h=0.68, color=GREEN,
                      edge=GREEN, size=30, bold=True)
            sc.move_to([xs[3], 0.18 - i * 0.82, 0])
            rows_g.append(rg); smooth_cells.append(sc)
        self.play(FadeIn(table), LaggedStart(
            *[FadeIn(r, shift=RIGHT * 0.15) for r in rows_g], lag_ratio=0.25,
            run_time=1.3))
        self.play(LaggedStart(*[FadeIn(c, scale=0.85) for c in smooth_cells],
                              lag_ratio=0.25, run_time=1.2))
        notes = VGroup(
            txt("one number\nper city", size=26, color=GREEN, weight=BOLD, font=MONO),
            txt(f"City D: 1 row, raw {T_MEAN[3]:.2f}\n→ smoothed {T_SMOOTH[3]:.2f}",
                size=24, color=MUTED, font=MONO),
            txt("rare categories get\npulled to the global mean", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([5.2, -0.25, 0])
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.say("City D's perfect one shrinks toward the global mean.")
        self.wait(1.8)
        self.finish(5)
        self.clear(head, formula, table, notes, *rows_g, *smooth_cells)

    # -- 06 leakage -----------------------------------------------------------------
    def leakage_scene(self):
        self.mark("06")
        head = header("ML INTERVIEW 50 • #37  ·  THE LEAKAGE TRAP",
                      "Target encoding can smuggle in the answer")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(5.9, 4.55).move_to([-3.35, -0.15, 0])
        rpan = panel(5.9, 4.55).move_to([3.35, -0.15, 0])
        ltitle = txt("naive: all rows  ✗", size=27, color=RED,
                     weight=BOLD, font=MONO).move_to([-3.35, 1.68, 0])
        rtitle = txt("out-of-fold encoding  ✓", size=27, color=GREEN,
                     weight=BOLD, font=MONO).move_to([3.35, 1.68, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(ltitle), FadeIn(rtitle),
                  run_time=0.8)
        row_c = cell("City D row:  y = 1", w=3.6, h=0.72, color=INK, size=28, bold=True)
        row_c.move_to([-3.35, 0.75, 0])
        enc_c = cell("encoding = 1.00", w=3.6, h=0.72, color=RED, edge=RED,
                     size=30, bold=True)
        enc_c.move_to([-3.35, -0.35, 0])
        loop = Arrow([-1.85, 0.45, 0], [-1.85, -0.05, 0], color=RED,
                     stroke_width=6, buff=0.05, max_tip_length_to_length_ratio=0.3)
        lnote = txt("the row's own label IS\nits feature. Validation lies.",
                    size=24, color=RED).move_to([-3.35, -1.55, 0])
        self.play(FadeIn(row_c), run_time=0.6)
        self.play(Create(loop), FadeIn(enc_c, scale=0.9), FadeIn(lnote), run_time=0.9)
        self.say("Seen once, labelled one: its encoding is the answer itself.")
        folds = VGroup()
        for i in range(5):
            held = (i == 2)
            c = cell(f"fold {i + 1}" + (" ★" if held else ""), w=1.62, h=0.66,
                     color=YELLOW if held else BLUE,
                     edge=YELLOW if held else BLUE, size=23, bold=held)
            c.move_to([1.15 + (i % 3) * 1.78, 0.85 - (i // 3) * 0.85, 0])
            folds.add(c)
        rnote = txt(f"★ encoded from other folds\n"
                    f"→ fallback {OOF_FALLBACK:.2f}, not 1.00",
                    size=24, color=GREEN, font=MONO).move_to([3.35, -1.35, 0])
        self.play(LaggedStart(*[FadeIn(c, scale=0.9) for c in folds],
                              lag_ratio=0.18, run_time=1.1))
        self.play(FadeIn(rnote), run_time=0.7)
        self.say("Out of fold: each row is encoded by data it never saw.")
        self.wait(1.8)
        self.finish(6)
        self.clear(head, lpan, rpan, ltitle, rtitle, row_c, enc_c, loop,
                   lnote, folds, rnote)

    # -- 07 hashing -------------------------------------------------------------------
    def hashing_scene(self):
        self.mark("07")
        head = header("ML INTERVIEW 50 • #37  ·  HASHING",
                      "Fixed buckets for unlimited categories")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt(f"bucket = hash(city) mod {N_BUCKETS}      (toy bucket count)",
                      size=32, color=YELLOW, weight=BOLD, font=MONO)
        formula.move_to([0, 1.72, 0])
        self.play(Write(formula), run_time=0.9)
        self.say("Hash each city into one of a fixed number of buckets.")
        # bucket boxes with computed members
        members = {b: [c for c in HASH_CITIES if BUCKETS[c] == b]
                   for b in range(N_BUCKETS)}
        bucket_g = []
        for b in range(N_BUCKETS):
            x = -5.25 + (b % 4) * 3.5
            y = 0.72 - (b // 4) * 1.85
            collide = len(members[b]) > 1
            edge = ORANGE if collide else PANEL_EDGE
            box = panel(3.25, 1.6).move_to([x, y, 0])
            box.set_stroke(color=edge, width=3 if collide else 2)
            title = txt(f"bucket {b}", size=23,
                        color=ORANGE if collide else MUTED, weight=BOLD, font=MONO)
            title.move_to([x, y + 0.52, 0])
            names = txt(", ".join(members[b]) if members[b] else "—",
                        size=25, color=INK, font=MONO)
            if names.width > 3.0:
                names.scale_to_fit_width(3.0)
            names.move_to([x, y - 0.18, 0])
            bucket_g.append(VGroup(box, title, names))
        self.play(LaggedStart(*[FadeIn(g, shift=UP * 0.15) for g in bucket_g],
                              lag_ratio=0.14, run_time=1.5))
        n_collide = sum(1 for b in range(N_BUCKETS) if len(members[b]) > 1)
        note = txt(f"{len(HASH_CITIES)} cities → {N_BUCKETS} buckets · "
                   f"{n_collide} collision buckets (orange) · unseen still lands",
                   size=25, color=YELLOW, weight=BOLD, font=MONO)
        if note.width > 12.3:
            note.scale_to_fit_width(12.3)
        note.move_to([0, -2.15, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.7)
        self.say("Collisions share a bucket: bounded memory, blurred identity.")
        self.wait(1.9)
        self.finish(7)
        self.clear(head, formula, note, *bucket_g)

    # -- 08 numeric transforms ----------------------------------------------------------
    def numeric_scene(self):
        self.mark("08")
        head = header("ML INTERVIEW 50 • #37  ·  NUMERIC FEATURES",
                      "Log the skew, bin the thresholds")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)

        def hist(counts, ox, oy, color, maxh=1.85):
            g = VGroup()
            scale = maxh / counts.max()
            for i, n in enumerate(counts):
                h = max(n * scale, 0.05)
                bar = Rectangle(width=0.42, height=h, stroke_color=color,
                                stroke_width=2, fill_color=color, fill_opacity=0.75)
                bar.move_to([ox + i * 0.56, oy + h / 2, 0]); g.add(bar)
            g.add(Line([ox - 0.35, oy, 0], [ox + 8 * 0.56, oy, 0],
                       color=PANEL_EDGE, stroke_width=3))
            return g

        ltitle = txt(f"price ($k): skew = {SKEW_RAW:.2f}", size=27, color=ORANGE,
                     weight=BOLD, font=MONO).move_to([-3.9, 1.78, 0])
        rtitle = txt(f"log price: skew = {SKEW_LOG:.2f}", size=27, color=GREEN,
                     weight=BOLD, font=MONO).move_to([3.55, 1.78, 0])
        lh = hist(HIST_RAW, -5.75, -0.55, ORANGE)
        rh = hist(HIST_LOG, 1.65, -0.55, GREEN)
        arrow = Arrow([-0.95, 0.45, 0], [0.35, 0.45, 0], color=GREEN,
                      stroke_width=6, buff=0.05, max_tip_length_to_length_ratio=0.25)
        log_lab = txt("log", size=27, color=GREEN, weight=BOLD, font=MONO)
        log_lab.move_to([-0.3, 0.95, 0])
        self.play(FadeIn(ltitle), LaggedStart(
            *[FadeIn(b, shift=UP * 0.2) for b in lh], lag_ratio=0.08, run_time=1.1))
        self.say("Prices have a long right tail: skewness near three.")
        self.play(Create(arrow), FadeIn(log_lab), FadeIn(rtitle), LaggedStart(
            *[FadeIn(b, shift=UP * 0.2) for b in rh], lag_ratio=0.08, run_time=1.2))
        self.say("Log compresses the tail; the distribution looks symmetric.")
        # binning strip
        bins = VGroup()
        labels = ["< 500", "500–750", "750–1000", "1000+"]
        for i, lab in enumerate(labels):
            hit = (i == BIN_OF_850)
            c = cell(lab, w=2.35, h=0.66, color=GREEN if hit else GREY,
                     edge=GREEN if hit else PANEL_EDGE, size=26, bold=hit)
            c.move_to([-4.35 + i * 2.9, -1.75, 0]); bins.add(c)
        bin_lab = txt(f"binning: $850k → bin {BIN_OF_850 + 1} of 4 (exact value dropped)",
                      size=25, color=YELLOW, weight=BOLD, font=MONO)
        bin_lab.move_to([0, -2.5, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in bins],
                              lag_ratio=0.18, run_time=1.0))
        self.play(FadeIn(bin_lab), run_time=0.6)
        self.say("Binning keeps thresholds, but throws away exact values.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, ltitle, rtitle, lh, rh, arrow, log_lab, bins, bin_lab)

    # -- 09 ratios / interactions / cyclical ----------------------------------------------
    def ratio_scene(self):
        self.mark("09")
        head = header("ML INTERVIEW 50 • #37  ·  ENGINEERED FEATURES",
                      "Ratios, interactions, and cyclical time")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.3, 4.55).move_to([-3.3, -0.15, 0])
        rpan = panel(5.7, 4.55).move_to([3.55, -0.15, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), run_time=0.7)
        ratio = VGroup(
            txt("price / area", size=28, color=BLUE, weight=BOLD, font=MONO),
            txt(f"$850k/1,700 = ${RATIO_A:,.0f}/sq ft", size=25, font=MONO),
            txt(f"$744k/1,240 = ${RATIO_B:,.0f}/sq ft", size=25, font=MONO),
            txt("bedrooms × bathrooms", size=28, color=ORANGE, weight=BOLD, font=MONO),
            txt(f"3 × 2 = {INTERACTION}  (effect depends\non both together)",
                size=24, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([-3.35, 0.05, 0])
        self.play(FadeIn(ratio, shift=UP * 0.12), run_time=0.9)
        self.say("Ratios add meaning raw columns hide: price per square foot.")
        # cyclical clock
        center = np.array([3.55, 0.55, 0.0])
        circ = Circle(radius=1.25, color=PANEL_EDGE, stroke_width=3)
        circ.move_to(center)
        clock = VGroup(circ)
        for h in [0, 6, 12, 18]:
            p = center + np.array([hour_pt(h)[0] * 1.25, hour_pt(h)[1] * 1.25, 0])
            clock.add(Dot(p, radius=0.07, color=GREY))
            lab = txt(str(h), size=23, color=MUTED, font=MONO)
            lab.move_to(center + np.array([hour_pt(h)[0] * 1.58,
                                           hour_pt(h)[1] * 1.58, 0]))
            clock.add(lab)
        p23 = center + np.array([hour_pt(23)[0] * 1.25, hour_pt(23)[1] * 1.25, 0])
        p0 = center + np.array([hour_pt(0)[0] * 1.25, hour_pt(0)[1] * 1.25, 0])
        d23 = Dot(p23, radius=0.11, color=YELLOW)
        d0 = Dot(p0, radius=0.11, color=GREEN)
        lab23 = txt("23", size=25, color=YELLOW, weight=BOLD, font=MONO)
        lab23.move_to(p23 + np.array([-0.42, 0.28, 0]))
        chord = Line(p23, p0, color=YELLOW, stroke_width=4)
        cyc_note = txt(f"sin/cos(hour): 23 neighbours 0\n"
                       f"(chord {CHORD_23_0:.2f}, not a gap of 23)",
                       size=23, color=GREEN, font=MONO).move_to([3.55, -1.72, 0])
        self.play(FadeIn(clock), run_time=0.8)
        self.play(FadeIn(d23, scale=1.4), FadeIn(d0, scale=1.4), FadeIn(lab23),
                  Create(chord), run_time=0.9)
        self.play(FadeIn(cyc_note), run_time=0.6)
        self.say("Sine and cosine wrap the clock: eleven pm neighbours midnight.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, lpan, rpan, ratio, clock, d23, d0, lab23, chord, cyc_note)

    # -- 10 fit on train only + recap -------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("ML INTERVIEW 50 • #37  ·  RECAP",
                      "Fit encoders on train only — then freeze them")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("TRAIN", "fit: categories,\nmeans, bin edges", BLUE),
            ("FREEZE", "same mapping,\nunknown → bucket", ORANGE),
            ("TEST", "transform only;\nnever refit", GREEN),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.15).move_to([x, 1.0, 0])
            g = VGroup(txt(title, size=29, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.28).move_to(card.get_center())
            cards.append(VGroup(card, g))
        arrows = VGroup(
            Arrow([-2.1, 1.0, 0], [-1.55, 1.0, 0], color=YELLOW, stroke_width=5,
                  buff=0.02, max_tip_length_to_length_ratio=0.35),
            Arrow([2.05, 1.0, 0], [2.6, 1.0, 0], color=YELLOW, stroke_width=5,
                  buff=0.02, max_tip_length_to_length_ratio=0.35),
        )
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.play(FadeIn(arrows), run_time=0.5)
        self.say("Fit on training data only; apply unchanged to test.")
        warn = txt("fitting on all data leaks test categories, means and edges",
                   size=26, color=RED, weight=BOLD, font=MONO).move_to([0, -0.55, 0])
        self.play(FadeIn(warn, shift=UP * 0.12), run_time=0.6)
        qcard = panel(11.6, 1.5).move_to([0, -1.72, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("10,000 cities, 50,000 rows: one-hot, hashing, or target encoding?",
                size=28, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: ten thousand cities — which encoding, and why?")
        end = txt("Feature Engineering & Encoding Categoricals — 37 / 50",
                  size=24, color=MUTED, font=MONO).move_to([0, -2.72, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, arrows, warn, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
