"""
ML Interview 50, #39: Handling Missing Data & Outliers.

Draft:  manim -ql ml39_missing_outliers.py MissingOutliersVideo
Final:  manim -qh --frame_rate 30 ml39_missing_outliers.py MissingOutliersVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments. That voice is generic
synthetic, not Megan's voice and not a clone of it.

Accuracy: all numbers are computed in this file with numpy from original
toy data (seed 39 unless noted).
- Drop cost: 200x6 cells, each missing independently with p=0.08; computed
  cell-missing rate and share of incomplete rows are shown.
- MNAR income: 1,000 incomes lognormal(median ~$60k, sigma 0.65); missing
  probability is logistic in log-income, so high earners refuse more.
  Quintile missing rates and true vs observed mean are computed.
- Mean imputation: 200 values N(50,10), 30% missing at random; observed
  mean/sd and post-imputation sd are computed (variance shrinkage).
- KNN: 40 age/income points; the 3 nearest ages to a 38-year-old with
  missing income and their mean income are computed.
- Outliers: 180 lognormal amounts (median ~$33) plus 3 planted fraud
  amounts $850/$1,200/$2,100. Quartiles, IQR fences, mean/sd, z-scores and
  the 98th-percentile winsorizing cap are computed. Amounts are plotted on
  a log scale (labelled) so the fraud points fit on screen.
Schematic only: the 100-square drop-cost picture (drawn to the computed
41% rate), mechanism cards, and treatment cards.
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
SEG = [10.47, 12.37, 11.90, 11.47, 12.24, 13.56, 13.41, 13.01, 11.45, 13.01]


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


# ---- toy data (numpy, computed) -------------------------------------------
# drop cost
_rng = np.random.default_rng(39)
MASK = _rng.random((200, 6)) < 0.08
CELL_MISS = float(MASK.mean() * 100)
ROW_INCOMPLETE = float(MASK.any(axis=1).mean() * 100)
N_COMPLETE = int((~MASK.any(axis=1)).sum())

# MNAR income
_rng = np.random.default_rng(39)
INC = _rng.lognormal(mean=11.0, sigma=0.65, size=1000) / 1000.0  # $k
_z = (np.log(INC) - np.log(60.0)) / 0.65
_p_miss = 1.0 / (1.0 + np.exp(-(-1.6 + 1.1 * _z)))
INC_MISS = _rng.random(1000) < _p_miss
TRUE_MEAN = float(INC.mean()); OBS_MEAN = float(INC[~INC_MISS].mean())
_qs = np.quantile(INC, [0, .2, .4, .6, .8, 1.0])
QUINT_MISS = []
for _i in range(5):
    _m = (INC >= _qs[_i]) & (INC <= _qs[_i + 1] if _i == 4 else INC < _qs[_i + 1])
    QUINT_MISS.append(float(INC_MISS[_m].mean() * 100))

# mean imputation variance shrinkage
_rng = np.random.default_rng(39)
X_IMP = _rng.normal(50, 10, 200)
MISS_IMP = _rng.random(200) < 0.30
OBS = X_IMP[~MISS_IMP]
IMP_MEAN = float(OBS.mean()); OBS_SD = float(OBS.std(ddof=1))
_filled = X_IMP.copy(); _filled[MISS_IMP] = IMP_MEAN
FILLED_SD = float(_filled.std(ddof=1)); N_MISS_IMP = int(MISS_IMP.sum())
HIST_EDGES = np.linspace(20, 80, 13)
HIST_OBS, _ = np.histogram(OBS, bins=HIST_EDGES)
HIST_FILLED, _ = np.histogram(_filled, bins=HIST_EDGES)

# KNN imputation
_rng = np.random.default_rng(39)
AGE = _rng.normal(42, 11, 40)
KINC = 28 + 0.9 * AGE + _rng.normal(0, 9, 40)
TARGET_AGE = 38.0
KNN_IDX = np.argsort(np.abs(AGE - TARGET_AGE))[:3]
KNN_VALUE = float(KINC[KNN_IDX].mean())

# outliers / fraud
_rng = np.random.default_rng(39)
AMT = _rng.lognormal(mean=3.5, sigma=0.55, size=180)
FRAUD = np.array([850.0, 1200.0, 2100.0])
ALL_AMT = np.concatenate([AMT, FRAUD])
Q1, MED, Q3 = [float(v) for v in np.percentile(ALL_AMT, [25, 50, 75])]
IQR = Q3 - Q1
FENCE_LO = Q1 - 1.5 * IQR; FENCE_HI = Q3 + 1.5 * IQR
N_ABOVE = int((ALL_AMT > FENCE_HI).sum())
AMT_MEAN = float(ALL_AMT.mean()); AMT_SD = float(ALL_AMT.std(ddof=1))
Z_FRAUD = (FRAUD - AMT_MEAN) / AMT_SD
CAP98 = float(np.percentile(ALL_AMT, 98))
_wins = np.minimum(ALL_AMT, CAP98)
WINS_SD = float(_wins.std(ddof=1)); N_CLIPPED = int((ALL_AMT > CAP98).sum())


def logx(v, x0=-5.6, x1=5.6, lo=8.0, hi=3000.0):
    """Map an amount to screen x on a log scale."""
    return x0 + (math.log10(max(v, lo)) - math.log10(lo)) / \
        (math.log10(hi) - math.log10(lo)) * (x1 - x0)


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


class MissingOutliersVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.mechanism_scene()   # 02 MCAR / MAR / MNAR
        self.mnar_scene()        # 03 income trap, computed
        self.drop_scene()        # 04 drop rows/cols cost
        self.impute_scene()      # 05 mean/median/mode + indicator
        self.stronger_scene()    # 06 KNN/iterative/native, train only
        self.detect_scene()      # 07 z-score / IQR fences
        self.treat_scene()       # 08 winsorize/log/robust vs delete
        self.fraud_scene()       # 09 rare != wrong
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   DATA CLEANING", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.15, 0])
        num = txt("39.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Handling Missing Data & Outliers", size=46, weight=BOLD)
        if title.width > 10.8:
            title.scale_to_fit_width(10.8)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.45, 0])
        hook = txt("A blank cell — or a wild value: error, or signal?",
                   size=31, color=MUTED).move_to([0, 1.72, 0])
        # left: table with ? cells
        cells = VGroup()
        rng = np.random.default_rng(39)
        miss_cells = {(0, 2), (1, 0), (2, 3), (3, 1), (4, 2)}
        for r in range(5):
            for c in range(4):
                x, y = -5.3 + c * 1.05, 0.75 - r * 0.62
                box = RoundedRectangle(corner_radius=0.08, width=0.95, height=0.52,
                                       stroke_color=PANEL_EDGE, stroke_width=2,
                                       fill_color=PANEL, fill_opacity=0.95)
                box.move_to([x, y, 0])
                if (r, c) in miss_cells:
                    lab = txt("?", size=28, color=RED, weight=BOLD, font=MONO)
                else:
                    lab = txt(f"{rng.integers(10, 99)}", size=24, color=GREY,
                              font=MONO)
                lab.move_to(box.get_center())
                cells.add(VGroup(box, lab))
        tlab = txt("missing values", size=24, color=RED, weight=BOLD, font=MONO)
        tlab.move_to([-3.72, -2.32, 0])
        # right: outlier strip (log scale, computed amounts)
        strip_y = -0.15
        axis = Line([0.7, strip_y, 0], [6.0, strip_y, 0],
                    color=PANEL_EDGE, stroke_width=3)
        pts = VGroup()
        rng2 = np.random.default_rng(4)
        for v in AMT[::3]:
            x = logx(v, x0=0.7, x1=6.0)
            pts.add(Dot([x, strip_y + rng2.normal(0, 0.22), 0],
                        radius=0.055, color=GREY))
        fraud_pts = VGroup(*[Dot([logx(v, x0=0.7, x1=6.0), strip_y + 0.55, 0],
                                 radius=0.11, color=RED) for v in FRAUD])
        flab = txt("$850  $1,200  $2,100", size=24, color=RED, weight=BOLD,
                   font=MONO).move_to([4.9, 0.95, 0])
        olab = txt("outliers (log scale)", size=24, color=ORANGE, weight=BOLD,
                   font=MONO).move_to([3.35, -2.32, 0])
        c1 = chip("blank ≠ zero", BLUE, w=2.9, h=0.7, size=28).move_to([2.0, -1.25, 0])
        c2 = chip("rare ≠ wrong", ORANGE, w=2.9, h=0.7, size=28).move_to([5.05, -1.25, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(c, scale=0.85) for c in cells],
                              lag_ratio=0.03, run_time=1.2),
                  FadeIn(tlab), run_time=1.2)
        self.say("Blank cells and wild values: error, or signal?")
        self.play(FadeIn(axis), FadeIn(pts), run_time=0.8)
        self.play(FadeIn(fraud_pts, scale=1.6), FadeIn(flab), FadeIn(olab),
                  run_time=0.8)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  run_time=0.7)
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, cells, tlab, axis, pts, fraud_pts, flab,
                   olab, c1, c2)

    # -- 02 mechanisms -------------------------------------------------------
    def mechanism_scene(self):
        self.mark("02")
        head = header("ML INTERVIEW 50 • #39", "First: why is it missing?")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [
            ("MCAR", "missing completely\nat random", BLUE,
             "a sensor drops\nreadings at random", "no pattern:\ndropping is safe-ish"),
            ("MAR", "missing at random", ORANGE,
             "older users skip\nthe app survey", "depends on observed\nfields (age)"),
            ("MNAR", "missing not\nat random", RED,
             "high earners skip\nthe income question", "depends on the\nhidden value itself"),
        ]
        cards = []
        for j, (name, full, col, ex, note) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 4.15).move_to([x, -0.35, 0])
            g = VGroup(
                txt(name, size=40, color=col, weight=BOLD, font=MONO),
                txt(full, size=23, color=MUTED),
                txt(ex, size=24),
                txt(note, size=23, color=col, weight=BOLD),
            ).arrange(DOWN, buff=0.34).move_to([x, -0.35, 0])
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("MCAR: no pattern at all — the safest case.")
        self.wait(1.0)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("MAR: missingness depends on fields you can see.")
        self.wait(1.0)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.say("MNAR: it depends on the hidden value itself.")
        self.wait(1.8)
        self.finish(2)
        self.clear(head, *cards)

    # -- 03 MNAR income trap ---------------------------------------------------
    def mnar_scene(self):
        self.mark("03")
        head = header("THE MNAR TRAP", "High earners refuse the income question")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # bars: missing % by income quintile (computed)
        ox, oy, bw, gap, maxh = -5.9, -2.0, 0.78, 0.34, 3.1
        scale_h = maxh / 55.0
        axis = Line([ox - 0.3, oy, 0], [ox + 5 * (bw + gap) + 0.2, oy, 0],
                    color=PANEL_EDGE, stroke_width=3)
        axlab = txt("income quintile →  (1,000 simulated)",
                    size=22, color=MUTED, font=MONO)
        if axlab.width > 5.4:
            axlab.scale_to_fit_width(5.4)
        axlab.move_to([-3.15, oy - 0.72, 0])
        bars, labs = [], VGroup()
        for i, pct in enumerate(QUINT_MISS):
            h = max(pct * scale_h, 0.07)
            col = GREEN if i == 0 else (RED if i == 4 else ORANGE)
            bar = Rectangle(width=bw, height=h, stroke_color=col, stroke_width=2,
                            fill_color=col, fill_opacity=0.8)
            bar.move_to([ox + i * (bw + gap) + bw / 2, oy + h / 2, 0])
            bars.append(bar)
            labs.add(txt(f"{pct:.0f}%", size=24, color=col, weight=BOLD, font=MONO)
                     .move_to([ox + i * (bw + gap) + bw / 2, oy + h + 0.3, 0]))
            labs.add(txt(f"Q{i+1}", size=21, color=MUTED, font=MONO)
                     .move_to([ox + i * (bw + gap) + bw / 2, oy - 0.28, 0]))
        ylab = txt("% missing", size=22, color=MUTED, font=MONO)
        ylab.move_to([-5.55, 1.55, 0])
        self.play(FadeIn(axis), FadeIn(axlab), FadeIn(ylab), run_time=0.6)
        self.say("Missingness climbs with income itself.")
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.3) for b in bars],
                              lag_ratio=0.18, run_time=1.6),
                  FadeIn(labs), run_time=1.6)
        right = VGroup(
            txt(f"true mean income  ${TRUE_MEAN:.0f}k", size=27, color=GREEN,
                weight=BOLD, font=MONO),
            txt(f"observed mean      ${OBS_MEAN:.0f}k", size=27, color=RED,
                weight=BOLD, font=MONO),
            txt("fill with the average and\nyou bake in that gap:\nthe refusers were the\nrich ones", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([3.9, 0.25, 0])
        if right.width > 5.0:
            right.scale_to_fit_width(5.0)
        self.play(FadeIn(right, shift=UP * 0.12), run_time=0.8)
        self.say("Average-filling understates exactly who refused.")
        self.wait(2.0)
        self.finish(3)
        self.clear(head, axis, axlab, ylab, labs, right, *bars)

    # -- 04 dropping cost -------------------------------------------------------
    def drop_scene(self):
        self.mark("04")
        head = header("OPTION 1 · DROP", "Dropping rows costs more than you think")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # 100 squares = picture of computed incomplete-row rate
        n_red = int(round(ROW_INCOMPLETE))
        squares = VGroup()
        order = np.random.default_rng(39).permutation(100)
        red_set = set(order[:n_red].tolist())
        for i in range(100):
            r, c = divmod(i, 10)
            sq = RoundedRectangle(corner_radius=0.05, width=0.36, height=0.36,
                                  stroke_width=0,
                                  fill_color=RED if i in red_set else GREEN,
                                  fill_opacity=0.85)
            sq.move_to([-5.85 + c * 0.52, 1.5 - r * 0.44, 0])
            squares.add(sq)
        slab = txt("100-row picture of the computed rate", size=21, color=MUTED,
                   font=MONO).move_to([-3.5, -2.82, 0])
        if slab.width > 5.2:
            slab.scale_to_fit_width(5.2)
        self.play(LaggedStart(*[FadeIn(s, scale=0.7) for s in squares],
                              lag_ratio=0.012, run_time=1.4),
                  FadeIn(slab), run_time=1.4)
        self.say("Red rows have at least one blank cell.")
        reds = VGroup(*[squares[i] for i in sorted(red_set)])
        self.play(reds.animate.set_opacity(0.13), run_time=1.1)
        self.say("Drop them, and that share of data is gone.")
        right = VGroup(
            chip(f"{CELL_MISS:.1f}% of cells missing", BLUE, w=4.6, h=0.74, size=28),
            chip(f"{ROW_INCOMPLETE:.0f}% of rows incomplete", RED, w=4.6, h=0.74, size=28),
            txt(f"200 rows × 6 cols\n→ {N_COMPLETE} complete rows left",
                size=25, color=MUTED, font=MONO),
            txt("drop rows: only if MCAR\n+ data to spare\ndrop a column: mostly\nempty or low-value",
                size=25, color=MUTED),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([3.55, 0.0, 0])
        if right.width > 5.4:
            right.scale_to_fit_width(5.4)
        self.play(FadeIn(right, shift=UP * 0.12), run_time=0.8)
        self.wait(2.0)
        self.finish(4)
        self.clear(head, squares, slab, right)

    # -- 05 simple imputation -----------------------------------------------------
    def impute_scene(self):
        self.mark("05")
        head = header("OPTION 2 · IMPUTE (SIMPLE)", "Mean / median / mode — fast, but shrinks variance")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # histogram: observed bars, then filled spike at the mean
        ox, oy, bw, gap = -6.05, -1.95, 0.38, 0.09
        maxh = 3.0
        scale_h = maxh / max(HIST_FILLED.max(), 1)
        axis = Line([ox - 0.25, oy, 0], [ox + 12 * (bw + gap) + 0.15, oy, 0],
                    color=PANEL_EDGE, stroke_width=3)
        axlab = txt("value  (200 points, 49 missing)", size=22, color=MUTED,
                    font=MONO).move_to([-3.35, oy - 0.5, 0])
        obs_bars, spike = [], None
        mean_bin = int(np.searchsorted(HIST_EDGES, IMP_MEAN) - 1)
        for i in range(12):
            h = max(HIST_OBS[i] * scale_h, 0.04)
            bar = Rectangle(width=bw, height=h, stroke_color=BLUE, stroke_width=1.5,
                            fill_color=BLUE, fill_opacity=0.75)
            bar.move_to([ox + i * (bw + gap) + bw / 2, oy + h / 2, 0])
            obs_bars.append(bar)
            if i == mean_bin:
                h2 = HIST_FILLED[i] * scale_h
                spike = Rectangle(width=bw, height=h2, stroke_color=ORANGE,
                                  stroke_width=2, fill_color=ORANGE, fill_opacity=0.9)
                spike.move_to([ox + i * (bw + gap) + bw / 2, oy + h2 / 2, 0])
        spike_lab = txt(f"49 copies of\nthe mean {IMP_MEAN:.1f}", size=23,
                        color=ORANGE, weight=BOLD, font=MONO)
        spike_lab.move_to([ox + mean_bin * (bw + gap) + 0.4, 1.55, 0])
        self.play(FadeIn(axis), FadeIn(axlab), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in obs_bars],
                              lag_ratio=0.08, run_time=1.2))
        self.say("Observed values spread out naturally.")
        self.play(Transform(obs_bars[mean_bin], spike), FadeIn(spike_lab),
                  run_time=1.1)
        self.say("Mean-filling stacks a spike at the average.")
        right = VGroup(
            txt("mean: numeric, outlier-sensitive", size=24, color=MUTED),
            txt("median: numeric, robust", size=24, color=MUTED),
            txt("mode: categorical", size=24, color=MUTED),
            chip(f"sd {OBS_SD:.2f} → {FILLED_SD:.2f}", RED, w=3.9, h=0.72, size=29),
            txt("+ was_missing indicator (0/1):\nmissingness itself can predict",
                size=24, color=GREEN, weight=BOLD),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.75, 0.0, 0])
        if right.width > 5.2:
            right.scale_to_fit_width(5.2)
        self.play(FadeIn(right, shift=UP * 0.12), run_time=0.8)
        self.wait(2.0)
        self.finish(5)
        self.clear(head, axis, axlab, spike_lab, right, *obs_bars)

    # -- 06 stronger imputation -----------------------------------------------------
    def stronger_scene(self):
        self.mark("06")
        head = header("OPTION 3 · IMPUTE (SMARTER)", "Borrow from other columns — fit on train only")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])

        def mp(age, inc):
            return [-5.95 + (age - 18) / 52.0 * 5.3,
                    -2.05 + (inc - 25) / 75.0 * 3.9, 0]
        pts = VGroup(*[Dot(mp(a, i), radius=0.07, color=GREY)
                       for a, i in zip(AGE, KINC)])
        xlab = txt("age →", size=22, color=MUTED, font=MONO).move_to([-3.3, -2.28, 0])
        ylab = txt("income", size=22, color=MUTED, font=MONO).move_to([-5.75, 1.95, 0])
        self.play(FadeIn(lpan), FadeIn(pts), FadeIn(xlab), FadeIn(ylab), run_time=0.8)
        self.say("Age predicts income: use the neighbors.")
        target = Dot(mp(TARGET_AGE, KNN_VALUE), radius=0.13, color=RED)
        tlab = txt(f"age 38, income ?\n→ ${KNN_VALUE:.0f}k", size=24, color=RED,
                   weight=BOLD, font=MONO)
        tlab.move_to([-4.75, 1.35, 0])
        neigh = VGroup(*[Dot(mp(AGE[i], KINC[i]), radius=0.12, color=GREEN)
                         for i in KNN_IDX])
        links = VGroup(*[DashedLine(mp(TARGET_AGE, KNN_VALUE), mp(AGE[i], KINC[i]),
                                    color=GREEN, stroke_width=2.5, dash_length=0.09)
                         for i in KNN_IDX])
        self.play(FadeIn(target, scale=1.5), FadeIn(tlab), run_time=0.7)
        self.play(Create(links), FadeIn(neigh, scale=1.4), run_time=1.0)
        self.say("KNN: average the three nearest ages' incomes.")
        right = VGroup(
            txt("KNN imputation", size=26, color=GREEN, weight=BOLD, font=MONO),
            txt("iterative: predict each column\nfrom the others, round-robin", size=24, color=MUTED),
            txt("model-based: regression / RF imputer", size=24, color=MUTED),
            txt("native: XGBoost / LightGBM trees\nroute missing values themselves", size=24, color=BLUE),
            chip("fit imputer on TRAIN only", RED, w=4.7, h=0.72, size=27),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.55, -0.05, 0])
        if right.width > 5.4:
            right.scale_to_fit_width(5.4)
        self.play(FadeIn(right, shift=UP * 0.12), run_time=0.8)
        self.say("Fit on training data only — no leakage.")
        self.wait(1.8)
        self.finish(6)
        self.clear(head, lpan, pts, xlab, ylab, target, tlab, neigh, links, right)

    # -- 07 detect outliers ------------------------------------------------------------
    def detect_scene(self):
        self.mark("07")
        head = header("OUTLIERS · DETECT FIRST", "Z-scores and IQR fences")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # boxplot + jittered points on log scale
        by = 0.55
        axis = Line([-5.9, by - 1.15, 0], [5.9, by - 1.15, 0],
                    color=PANEL_EDGE, stroke_width=3)
        ticks = VGroup()
        for v in [10, 30, 100, 300, 1000, 2100]:
            x = logx(v, x0=-5.9, x1=5.9)
            ticks.add(Line([x, by - 1.28, 0], [x, by - 1.02, 0],
                           color=MUTED, stroke_width=2))
            ticks.add(txt(f"${v:,}", size=21, color=MUTED, font=MONO)
                      .move_to([x, by - 1.62, 0]))
        axlab = txt("transaction amount (log scale)", size=22, color=MUTED,
                    font=MONO).move_to([0, by - 2.0, 0])
        rng = np.random.default_rng(4)
        pts = VGroup()
        for v in ALL_AMT:
            col = RED if v > FENCE_HI else GREY
            pts.add(Dot([logx(v, x0=-5.9, x1=5.9), by + 0.85 + rng.normal(0, 0.17), 0],
                        radius=0.06 if v <= FENCE_HI else 0.09, color=col))
        box = Rectangle(width=logx(Q3, -5.9, 5.9) - logx(Q1, -5.9, 5.9), height=0.85,
                        stroke_color=BLUE, stroke_width=3,
                        fill_color=BLUE, fill_opacity=0.25)
        box.move_to([(logx(Q1, -5.9, 5.9) + logx(Q3, -5.9, 5.9)) / 2, by, 0])
        med_line = Line([logx(MED, -5.9, 5.9), by - 0.42, 0],
                        [logx(MED, -5.9, 5.9), by + 0.42, 0],
                        color=YELLOW, stroke_width=5)
        whisker = Line([logx(max(FENCE_LO, 8), -5.9, 5.9), by, 0],
                       [logx(FENCE_HI, -5.9, 5.9), by, 0],
                       color=BLUE, stroke_width=3)
        fence = DashedLine([logx(FENCE_HI, -5.9, 5.9), by - 0.75, 0],
                           [logx(FENCE_HI, -5.9, 5.9), by + 1.35, 0],
                           color=RED, stroke_width=3.5, dash_length=0.11)
        flab = txt(f"upper fence ${FENCE_HI:.0f}", size=24, color=RED,
                   weight=BOLD, font=MONO)
        flab.move_to([0.75, by + 1.62, 0])
        blab = txt(f"Q1 ${Q1:.0f} · median ${MED:.0f} · Q3 ${Q3:.0f}", size=23,
                   color=BLUE, weight=BOLD, font=MONO).move_to([-4.15, by + 1.62, 0])
        self.play(FadeIn(axis), FadeIn(ticks), FadeIn(axlab), run_time=0.6)
        self.play(FadeIn(pts), run_time=0.8)
        self.say("Most amounts cluster; a few sit far right.")
        self.play(Create(whisker), FadeIn(box), Create(med_line), FadeIn(blab),
                  run_time=1.0)
        self.play(Create(fence), FadeIn(flab), run_time=0.8)
        self.say(f"IQR fence flags {N_ABOVE} points above ${FENCE_HI:.0f}.")
        formula = VGroup(
            txt(f"IQR = Q3 − Q1 = ${IQR:.0f}    fence = Q3 + 1.5·IQR", size=27,
                color=YELLOW, weight=BOLD, font=MONO),
            txt(f"z = (x − mean)/sd: $850 is only z = {Z_FRAUD[0]:.1f} — outliers inflate sd and mask themselves",
                size=24, color=ORANGE),
        ).arrange(DOWN, buff=0.22).move_to([0, -2.42, 0])
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        self.play(FadeIn(formula, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(7)
        self.clear(head, axis, ticks, axlab, pts, box, med_line, whisker,
                   fence, flab, blab, formula)

    # -- 08 treat outliers ----------------------------------------------------------------
    def treat_scene(self):
        self.mark("08")
        head = header("OUTLIERS · TREAT", "Clip, transform, go robust — delete last")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [
            ("CLIP / WINSORIZE", ORANGE,
             f"cap at 98th pct = ${CAP98:.0f}\n{N_CLIPPED} points clipped\nsd ${AMT_SD:.0f} → ${WINS_SD:.0f}"),
            ("LOG TRANSFORM", BLUE,
             "skewed amounts:\nlog($2,100) vs log($33)\nis a gap models\ncan actually use"),
            ("ROBUST METHODS", GREEN,
             "median / IQR scaling\nHuber or MAE loss\ntree models split\npast the extremes"),
        ]
        cards = []
        for j, (title, col, note) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.15).move_to([x, 0.55, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.34).move_to(card.get_center())
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Winsorize: cap extremes, keep the rows.")
        self.wait(0.9)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Log-transform: compress a skewed tail.")
        self.wait(0.9)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.say("Or use losses and models that shrug at extremes.")
        banner = panel(11.6, 1.15).move_to([0, -1.95, 0])
        btxt = txt("DELETE only proven errors:  negative age · sensor glitch · duplicated row",
                   size=27, color=RED, weight=BOLD)
        if btxt.width > 11.1:
            btxt.scale_to_fit_width(11.1)
        btxt.move_to(banner.get_center())
        self.play(FadeIn(banner), FadeIn(btxt, shift=UP * 0.1), run_time=0.7)
        self.wait(1.8)
        self.finish(8)
        self.clear(head, banner, btxt, *cards)

    # -- 09 fraud trap ------------------------------------------------------------------------
    def fraud_scene(self):
        self.mark("09")
        head = header("THE TRAP", "Rare is not wrong — don't delete the signal")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        strip_y = 0.35
        axis = Line([-5.9, strip_y - 0.85, 0], [5.9, strip_y - 0.85, 0],
                    color=PANEL_EDGE, stroke_width=3)
        ticks = VGroup()
        for v in [10, 30, 100, 300, 1000, 2100]:
            x = logx(v, x0=-5.9, x1=5.9)
            ticks.add(txt(f"${v:,}", size=21, color=MUTED, font=MONO)
                      .move_to([x, strip_y - 1.25, 0]))
        rng = np.random.default_rng(4)
        normal = VGroup(*[Dot([logx(v, x0=-5.9, x1=5.9),
                               strip_y + rng.normal(0, 0.3), 0],
                              radius=0.06, color=GREY) for v in AMT])
        nlab = txt("180 ordinary transactions", size=24, color=MUTED, font=MONO)
        nlab.move_to([-3.6, 1.55, 0])
        fraud_pts = VGroup(*[Dot([logx(v, x0=-5.9, x1=5.9), strip_y + 0.45, 0],
                                 radius=0.14, color=RED) for v in FRAUD])
        flab = txt("3 fraud cases:\n$850 · $1,200 · $2,100", size=26, color=RED,
                   weight=BOLD, font=MONO).move_to([4.35, 1.65, 0])
        self.play(FadeIn(axis), FadeIn(ticks), FadeIn(normal), FadeIn(nlab),
                  run_time=0.9)
        self.say("Ordinary transactions cluster at small amounts.")
        self.play(FadeIn(fraud_pts, scale=1.7), FadeIn(flab), run_time=0.9)
        self.say("The extremes are exactly the fraud you hunt.")
        del_chip = chip("delete outliers ✗", RED, w=3.6, h=0.74, size=28)
        del_chip.move_to([-2.6, -2.05, 0])
        cross = VGroup(
            Line([-4.15, -2.38, 0], [-1.05, -1.72, 0], color=RED, stroke_width=6),
            Line([-4.15, -1.72, 0], [-1.05, -2.38, 0], color=RED, stroke_width=6),
        )
        keep = chip("flag · review · model them ✓", GREEN, w=5.2, h=0.74, size=28)
        keep.move_to([2.75, -2.05, 0])
        self.play(FadeIn(del_chip), run_time=0.6)
        self.play(Create(cross), run_time=0.6)
        self.play(FadeIn(keep, shift=UP * 0.12), run_time=0.7)
        self.say("Flag and model them — never silently delete.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, axis, ticks, normal, nlab, fraud_pts, flab, del_chip,
                   cross, keep)

    # -- 10 recap --------------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Diagnose, impute in-pipeline, treat deliberately")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · DIAGNOSE", "MCAR / MAR / MNAR?\nwhy is it missing?", BLUE),
            ("2 · IMPUTE", "baseline + indicator,\nor KNN / iterative;\nfit on train only", ORANGE),
            ("3 · DETECT", "IQR fences, z-scores\n— flag, don't delete", PURPLE),
            ("4 · TREAT", "clip, log, robust loss;\nkeep genuine rare\nsignal (fraud!)", GREEN),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.65 + 3.1 * j
            card = panel(2.9, 2.6).move_to([x, 0.85, 0])
            g = VGroup(txt(title, size=25, color=col, weight=BOLD, font=MONO),
                       txt(note, size=22, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            if g.width > 2.65:
                g.scale_to_fit_width(2.65)
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.22, run_time=1.2))
        self.say("Diagnose, impute, detect, then treat deliberately.")
        self.wait(1.4)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Income missing mostly for high earners — what bias remains?",
                size=28, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: MNAR income — what bias remains?")
        end = txt("Handling Missing Data & Outliers — 39 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
