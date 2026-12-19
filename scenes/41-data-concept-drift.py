"""
ML Interview 50, #41: Data Drift & Concept Drift.

Draft:  manim -ql ml41_drift.py DriftVideo
Final:  manim -qh --frame_rate 30 ml41_drift.py DriftVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: numbers are computed in this file with numpy from original toy
data. Reference feature sample: 2,000 points N(0,1), seed 41; current sample:
2,000 points N(0.85,1.15), same generator stream. Displayed means/sds are the
sample values. PSI uses the reference deciles as bin edges (expected share
10% per bin by construction) and the current sample's bin shares. The KS
statistic is the max ECDF gap between the two samples. Distribution curves
are normal pdfs fitted to the sample mean/sd (flagged on screen). Concept
drift: 160 fixed points (seed 7); old rule y = 1[x2 > 0.35 x1], new rule
y = 1[x2 > -0.35 x1 + 0.1]; old-rule accuracy on new labels and the
challenger rule y = 1[x2 > -0.2 x1 + 0.3] accuracy are computed. Label
rates are Bernoulli samples (n=1,000 each, seed 410, p=0.10 then 0.24).
Recency weights are exp(-age/4 weeks). Schematic only (flagged): the title
accuracy decay, sudden/gradual/recurring timeline shapes, the delayed-label
performance curve, the 90/10 traffic split, and the irrelevant-feature trap.
PSI thresholds are stated as a rule of thumb; conventions vary.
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
SEG = [11.21, 11.77, 12.22, 13.37, 13.84, 13.28, 11.17, 10.81, 11.64, 11.23]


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


# ---- toy data + computed drift statistics (numpy) ---------------------------
_rng = np.random.default_rng(41)
REF = _rng.normal(0.0, 1.0, 2000)
CUR = _rng.normal(0.85, 1.15, 2000)
REF_MEAN, CUR_MEAN = float(REF.mean()), float(CUR.mean())
REF_SD, CUR_SD = float(REF.std(ddof=1)), float(CUR.std(ddof=1))

_edges = np.quantile(REF, np.linspace(0, 1, 11))
_edges[0], _edges[-1] = -np.inf, np.inf
EXP_SHARE = np.histogram(REF, _edges)[0] / len(REF)   # 0.10 per bin
ACT_SHARE = np.histogram(CUR, _edges)[0] / len(CUR)
PSI = float(np.sum((ACT_SHARE - EXP_SHARE) * np.log(ACT_SHARE / EXP_SHARE)))

_xs = np.sort(np.concatenate([REF, CUR]))
_cdf_r = np.searchsorted(np.sort(REF), _xs, side="right") / len(REF)
_cdf_c = np.searchsorted(np.sort(CUR), _xs, side="right") / len(CUR)
_ki = int(np.argmax(np.abs(_cdf_r - _cdf_c)))
KS_D = float(abs(_cdf_r[_ki] - _cdf_c[_ki]))
KS_X = float(_xs[_ki]); KS_R = float(_cdf_r[_ki]); KS_C = float(_cdf_c[_ki])

# concept drift: same X, labeling rule changes
_rngc = np.random.default_rng(7)
XC = _rngc.normal(size=(160, 2)) * np.array([1.35, 0.95])
Y_OLD = (XC[:, 1] > 0.35 * XC[:, 0]).astype(int)
Y_NEW = (XC[:, 1] > -0.35 * XC[:, 0] + 0.1).astype(int)
Y_CHAL = (XC[:, 1] > -0.2 * XC[:, 0] + 0.3).astype(int)
ACC_OLD_ON_NEW = float((Y_OLD == Y_NEW).mean())
ACC_CHAL = float((Y_CHAL == Y_NEW).mean())
FLIP_FRAC = float((Y_OLD != Y_NEW).mean())

# label drift: positive rate samples
_rngl = np.random.default_rng(410)
RATE_REF = float((_rngl.random(1000) < 0.10).mean())
RATE_CUR = float((_rngl.random(1000) < 0.24).mean())

AGES = np.arange(0, 13, 2)                 # weeks
WEIGHTS = np.exp(-AGES / 4.0)              # recency weights


def curve(pts, color, width=5):
    m = VMobject()
    m.set_points_smoothly([np.array(p, dtype=float) for p in pts])
    m.set_stroke(color=color, width=width)
    return m


def pdf_pts(mean, sd, cx, cy, sx, sy):
    xs = np.linspace(-3.2, 3.6, 90)
    pdf = np.exp(-0.5 * ((xs - mean) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    return [[cx + sx * x, cy + sy * p, 0] for x, p in zip(xs, pdf)]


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


class DriftVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.covariate_scene()   # 02 P(X) shifts
        self.concept_scene()     # 03 P(y|X) changes
        self.label_scene()       # 04 P(y) + timing patterns
        self.psi_scene()         # 05 PSI detection
        self.ks_scene()          # 06 KS + delayed labels
        self.retrain_scene()     # 07 retrain + recency weighting
        self.champion_scene()    # 08 champion-challenger
        self.trap_scene()        # 09 traps
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50 • #41", size=23, color=YELLOW,
                    weight=BOLD).move_to([0, 3.05, 0])
        title = txt("Data Drift & Concept Drift", size=52, weight=BOLD)
        if title.width > 11.5:
            title.scale_to_fit_width(11.5)
        title.move_to([0, 2.32, 0])
        hook = txt("No code changed. The world did.", size=31, color=MUTED)
        hook.move_to([0, 1.58, 0])
        # schematic accuracy decay (flagged)
        ox, oy = -5.9, -1.9
        axis = VGroup(
            Line([ox, oy, 0], [ox + 5.6, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + 2.5, 0], color=PANEL_EDGE, stroke_width=3),
            txt("accuracy (schematic)", size=21, color=MUTED, font=MONO)
            .move_to([ox + 1.55, oy + 2.78, 0]),
            txt("months in production →", size=21, color=MUTED, font=MONO)
            .move_to([ox + 2.8, oy - 0.42, 0]),
            txt("90%", size=23, color=GREEN, weight=BOLD, font=MONO)
            .move_to([ox - 0.55, oy + 2.25, 0]),
        )
        decay = curve([[ox + 5.6 * t, oy + 0.35 + 1.9 * math.exp(-2.6 * t), 0]
                       for t in np.linspace(0, 1, 50)], RED, width=6)
        chips = VGroup(
            chip("P(X)  inputs", BLUE, w=3.6, h=0.72, size=28),
            chip("P(y|X)  rule", ORANGE, w=3.6, h=0.72, size=28),
            chip("P(y)  labels", PURPLE, w=3.6, h=0.72, size=28),
        ).arrange(DOWN, buff=0.34).move_to([3.55, -0.55, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(axis), run_time=0.8)
        self.play(Create(decay), run_time=1.6)
        self.say("Launched at ninety percent — then quietly decaying.")
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.25, run_time=1.0))
        self.say("Three things can move: inputs, rule, or labels.")
        self.wait(1.8)
        self.finish(1)
        self.clear(badge, title, hook, axis, decay, chips)

    # -- 02 covariate / data drift -------------------------------------------
    def covariate_scene(self):
        self.mark("02")
        head = header("COVARIATE DRIFT · DATA DRIFT", "P(X) shifts: inputs move")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.3, 4.7).move_to([-2.75, -0.1, 0])
        cx, cy, sx, sy = -2.95, -1.85, 0.92, 6.4
        base = Line([cx - 3.2 * sx, cy, 0], [cx + 3.6 * sx, cy, 0],
                    color=PANEL_EDGE, stroke_width=3)
        ref_curve = curve(pdf_pts(REF_MEAN, REF_SD, cx, cy, sx, sy), BLUE, 6)
        cur_curve = curve(pdf_pts(CUR_MEAN, CUR_SD, cx, cy, sx, sy), ORANGE, 6)
        ref_lab = txt("training (reference)", size=23, color=BLUE,
                      weight=BOLD, font=MONO).move_to([-4.3, 1.55, 0])
        cur_lab = txt("today (current)", size=23, color=ORANGE,
                      weight=BOLD, font=MONO).move_to([-0.7, 1.55, 0])
        mean_mark = DashedLine([cx + sx * REF_MEAN, cy, 0],
                               [cx + sx * REF_MEAN, cy + 2.75, 0],
                               color=YELLOW, stroke_width=4, dash_length=0.12)
        note = txt("curves: fitted normals (schematic shape)", size=20,
                   color=MUTED, font=MONO).move_to([-2.75, -2.28, 0])
        ghost = curve(pdf_pts(REF_MEAN, REF_SD, cx, cy, sx, sy), BLUE, 3)
        ghost.set_stroke(opacity=0.35)
        self.play(FadeIn(lpan), FadeIn(base), FadeIn(ghost), Create(ref_curve),
                  FadeIn(ref_lab), FadeIn(mean_mark), FadeIn(note), run_time=1.0)
        self.say("Training inputs: one familiar distribution.")
        self.wait(1.0)
        # distribution actually morphs; mean marker slides with it
        self.play(Transform(ref_curve, cur_curve),
                  mean_mark.animate.shift(RIGHT * sx * (CUR_MEAN - REF_MEAN)),
                  FadeIn(cur_lab), run_time=2.0)
        self.say("Today the whole distribution has slid right.")
        right = VGroup(
            txt("P(X) changed", size=30, color=BLUE, weight=BOLD, font=MONO),
            txt(f"mean {REF_MEAN:+.2f} → {CUR_MEAN:+.2f}", size=27,
                color=YELLOW, weight=BOLD, font=MONO),
            txt(f"sd {REF_SD:.2f} → {CUR_SD:.2f}", size=25, color=MUTED, font=MONO),
            txt("labeling rule: unchanged\nmodel now extrapolates\ninto new territory", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.95, -0.1, 0])
        self.play(FadeIn(right, shift=UP * 0.12), run_time=0.8)
        self.wait(2.0)
        self.finish(2)
        self.clear(head, lpan, base, ghost, ref_curve, ref_lab, cur_lab, mean_mark,
                   note, right)

    # -- 03 concept drift -------------------------------------------------------
    def concept_scene(self):
        self.mark("03")
        head = header("CONCEPT DRIFT", "P(y|X) changes: same X, new answer")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.3, 4.7).move_to([-2.75, -0.1, 0])
        cx, cy, s = -2.75, -0.1, 0.85
        def mp(p):
            return [cx + s * float(p[0]), cy + s * float(p[1]), 0]
        def dots_for(y):
            return VGroup(*[Dot(mp(p), radius=0.065,
                                color=BLUE if v == 0 else ORANGE)
                            for p, v in zip(XC, y)])
        old_dots, new_dots = dots_for(Y_OLD), dots_for(Y_NEW)
        def boundary(a, b, color):
            return Line(mp([-2.55, a * -2.55 + b]), mp([2.55, a * 2.55 + b]),
                        color=color, stroke_width=6)
        old_line = boundary(0.35, 0.0, YELLOW)
        new_line = boundary(-0.35, 0.1, RED)
        blab = txt("decision boundary", size=22, color=YELLOW, weight=BOLD,
                   font=MONO).move_to([-4.55, 1.78, 0])
        self.play(FadeIn(lpan), FadeIn(old_dots), Create(old_line),
                  FadeIn(blab), run_time=1.0)
        self.say("Same inputs, old rule: boundary fits the colors.")
        self.wait(1.2)
        # boundary flips; labels (colors) flip with the new rule, X fixed
        self.play(Transform(old_line, new_line), run_time=1.6)
        self.play(Transform(old_dots, new_dots), run_time=1.6)
        self.say("Fraud tactics change — the boundary must flip too.")
        right = VGroup(
            txt("P(y|X) changed", size=30, color=ORANGE, weight=BOLD, font=MONO),
            txt("X distribution: same", size=25, color=MUTED, font=MONO),
            txt(f"{FLIP_FRAC*100:.0f}% of labels flip", size=26,
                color=YELLOW, weight=BOLD, font=MONO),
            txt(f"old rule accuracy now\n{ACC_OLD_ON_NEW*100:.1f}% on new labels",
                size=24, color=RED),
            txt("also: seasonality,\ntastes, policy changes", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([3.95, -0.1, 0])
        self.play(FadeIn(right, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(3)
        self.clear(head, lpan, old_dots, old_line, blab, right)

    # -- 04 label drift + timing -------------------------------------------------
    def label_scene(self):
        self.mark("04")
        head = header("LABEL DRIFT + TIMING", "P(y) shifts — and how fast?")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(5.3, 4.7).move_to([-3.85, -0.1, 0])
        oy, maxh = -1.85, 3.1
        bars = VGroup()
        for j, (rate, col, lab) in enumerate([
                (RATE_REF, BLUE, "training"), (RATE_CUR, PURPLE, "today")]):
            h = rate / 0.30 * maxh
            x = -5.15 + j * 2.55
            bar = Rectangle(width=1.35, height=h, stroke_color=col,
                            stroke_width=2, fill_color=col, fill_opacity=0.75)
            bar.move_to([x, oy + h / 2, 0])
            bars.add(VGroup(
                bar,
                txt(f"{rate*100:.1f}%", size=28, color=col, weight=BOLD,
                    font=MONO).move_to([x, oy + h + 0.35, 0]),
                txt(lab, size=23, color=MUTED, font=MONO).move_to([x, oy - 0.38, 0]),
            ))
        plab = txt("positive rate  P(y = 1)", size=25, color=PURPLE,
                   weight=BOLD, font=MONO).move_to([-3.85, 1.78, 0])
        self.play(FadeIn(lpan), FadeIn(plab), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bars],
                              lag_ratio=0.3, run_time=1.1))
        self.say("Positives got twice as common: P of Y moved.")
        # three timing patterns (schematic shapes, flagged in manifest)
        rows = []
        specs = [
            ("sudden", RED, lambda t: 0.15 if t < 0.5 else 0.95),
            ("gradual", ORANGE, lambda t: 0.15 + 0.8 * t),
            ("recurring", GREEN, lambda t: 0.55 + 0.4 * math.sin(4 * math.pi * t)),
        ]
        for j, (name, col, f) in enumerate(specs):
            y0 = 1.15 - j * 1.45
            x0 = 0.35
            axis = Line([x0, y0 - 0.42, 0], [x0 + 4.3, y0 - 0.42, 0],
                        color=PANEL_EDGE, stroke_width=2)
            pts = [[x0 + 4.3 * t, y0 - 0.42 + 0.85 * f(t), 0]
                   for t in np.linspace(0, 1, 80)]
            rows.append(VGroup(
                txt(name, size=25, color=col, weight=BOLD, font=MONO)
                .move_to([x0 + 0.85, y0 + 0.62, 0]),
                axis, curve(pts, col, 5)))
        self.play(FadeIn(rows[0], shift=UP * 0.1), run_time=0.7)
        self.say("Sudden: a break — new product, new policy.")
        self.play(FadeIn(rows[1], shift=UP * 0.1), run_time=0.7)
        self.say("Gradual: a slow slide, easy to miss.")
        self.play(FadeIn(rows[2], shift=UP * 0.1), run_time=0.7)
        self.say("Recurring: seasonal cycles that come back.")
        self.wait(1.6)
        self.finish(4)
        self.clear(head, lpan, plab, bars, *rows)

    # -- 05 PSI ---------------------------------------------------------------------
    def psi_scene(self):
        self.mark("05")
        head = header("DETECTION · PSI", "Population Stability Index, bin by bin")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("PSI = Σ (actual − expected) · ln(actual / expected)",
                      size=33, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.66, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("Bin the feature; compare shares, reference versus today.")
        oy, maxh = -2.0, 2.9
        scale = maxh / 0.40
        groups, labs = [], VGroup()
        for i in range(10):
            x = -6.0 + i * 0.92
            for k, (share, col) in enumerate([(EXP_SHARE[i], BLUE),
                                              (ACT_SHARE[i], ORANGE)]):
                h = max(share * scale, 0.05)
                bar = Rectangle(width=0.4, height=h, stroke_color=col,
                                stroke_width=1.5, fill_color=col, fill_opacity=0.8)
                bar.move_to([x + (k - 0.5) * 0.44, oy + h / 2, 0])
                groups.append(bar)
            labs.add(txt(f"{i+1}", size=19, color=MUTED, font=MONO)
                     .move_to([x, oy - 0.3, 0]))
        legend = VGroup(
            txt("expected 10% / bin (ref. deciles)", size=22, color=BLUE, font=MONO),
            txt("actual share today", size=22, color=ORANGE, font=MONO),
        ).arrange(RIGHT, buff=0.7).move_to([-1.55, 1.02, 0])
        binlab = txt("bins →", size=21, color=MUTED, font=MONO)
        binlab.move_to([3.15, oy - 0.3, 0])
        self.play(FadeIn(legend), FadeIn(labs), FadeIn(binlab), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in groups],
                              lag_ratio=0.05, run_time=1.6))
        self.say("Mass piled into the top bin: shares no longer match.")
        psi_chip = chip(f"PSI = {PSI:.2f}", RED, w=3.1, h=0.78, size=32)
        psi_chip.move_to([5.05, 0.75, 0])
        rules = VGroup(
            txt("rule of thumb*", size=23, color=YELLOW, weight=BOLD, font=MONO),
            txt("< 0.10  calm", size=24, color=GREEN, font=MONO),
            txt("0.10–0.25  watch", size=24, color=ORANGE, font=MONO),
            txt("> 0.25  investigate", size=24, color=RED, font=MONO),
            txt("*conventions vary", size=20, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([5.05, -0.95, 0])
        self.play(FadeIn(psi_chip, scale=0.85), FadeIn(rules), run_time=0.8)
        self.say("Point six four: well past investigate territory.")
        self.wait(1.8)
        self.finish(5)
        self.clear(head, formula, legend, labs, binlab, psi_chip, rules, *groups)

    # -- 06 KS + performance / delayed labels -----------------------------------------
    def ks_scene(self):
        self.mark("06")
        head = header("DETECTION · KS + PERFORMANCE", "Largest ECDF gap — then check reality")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.3, 4.7).move_to([-3.25, -0.1, 0])
        cx, cy, sx, sy = -3.2, -1.95, 0.82, 3.55
        def ecdf_pts(sample):
            xs = np.sort(sample)[::40]
            ys = np.arange(40, len(sample) + 1, 40) / len(sample)
            return [[cx + sx * float(x), cy + sy * float(y), 0]
                    for x, y in zip(xs, ys)]
        ref_ecdf = curve(ecdf_pts(REF), BLUE, 5)
        cur_ecdf = curve(ecdf_pts(CUR), ORANGE, 5)
        gap = Line([cx + sx * KS_X, cy + sy * KS_C, 0],
                   [cx + sx * KS_X, cy + sy * KS_R, 0],
                   color=YELLOW, stroke_width=7)
        glab = txt(f"D = {KS_D:.2f}", size=27, color=YELLOW, weight=BOLD,
                   font=MONO).move_to([cx + sx * KS_X + 1.05,
                                       cy + sy * (KS_R + KS_C) / 2, 0])
        elab = VGroup(
            txt("ECDF reference", size=22, color=BLUE, font=MONO),
            txt("ECDF current", size=22, color=ORANGE, font=MONO),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([-5.15, 1.5, 0])
        self.play(FadeIn(lpan), Create(ref_ecdf), Create(cur_ecdf),
                  FadeIn(elab), run_time=1.2)
        self.say("K S: the biggest vertical gap between cumulative curves.")
        self.play(Create(gap), FadeIn(glab), run_time=0.8)
        self.wait(1.2)
        # delayed-label performance trap (schematic curve, flagged)
        rpan = panel(5.6, 4.7).move_to([3.55, -0.1, 0])
        ox, oy = 1.35, -1.75
        shade = Rectangle(width=1.55, height=3.3, stroke_width=0,
                          fill_color=RED, fill_opacity=0.14)
        shade.move_to([ox + 4.35 - 0.775, oy + 1.65, 0])
        perf = curve([[ox + 4.35 * t, oy + 0.45 + 2.55 * math.exp(-1.9 * t), 0]
                      for t in np.linspace(0, 1, 50)], GREEN, 6)
        rlab = VGroup(
            txt("true accuracy (schematic)", size=22, color=GREEN, font=MONO)
            .move_to([3.55, 1.72, 0]),
            txt("labels not\narrived yet", size=22, color=RED, weight=BOLD,
                font=MONO).move_to([ox + 3.58, oy + 2.55, 0]),
            txt("weeks →", size=21, color=MUTED, font=MONO)
            .move_to([3.55, oy - 0.42, 0]),
        )
        self.play(FadeIn(rpan), FadeIn(shade), Create(perf), FadeIn(rlab),
                  run_time=1.1)
        self.say("But labels lag: the dashboard still looks healthy.")
        self.wait(2.0)
        self.finish(6)
        self.clear(head, lpan, ref_ecdf, cur_ecdf, gap, glab, elab,
                   rpan, shade, perf, rlab)

    # -- 07 retrain + recency weighting -------------------------------------------------
    def retrain_scene(self):
        self.mark("07")
        head = header("RESPONSE · RETRAIN", "Recent data, weighted — on a trigger")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("SCHEDULE", "retrain weekly /\nmonthly, like\nclockwork", BLUE),
            ("TRIGGER", "PSI or accuracy\ncrosses a line\n→ retrain now", RED),
        ]
        for j, (title, note, col) in enumerate(specs):
            x = -4.7 + j * 3.35
            card = panel(3.1, 2.7).move_to([x, 0.75, 0])
            g = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Retrain on a schedule, before decay bites.")
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Or let drift and accuracy triggers fire it.")
        # recency weights exp(-age/4wk), computed
        oy, maxh = -2.15, 2.3
        bars, labs = [], VGroup()
        for i, (age, w) in enumerate(zip(AGES, WEIGHTS)):
            x = 1.15 + i * 0.78
            h = max(w * maxh, 0.06)
            col = GREEN if i < 3 else GREY
            bar = Rectangle(width=0.56, height=h, stroke_color=col,
                            stroke_width=2, fill_color=col, fill_opacity=0.8)
            bar.move_to([x, oy + h / 2, 0])
            bars.append(bar)
            labs.add(txt(f"{age}w", size=19, color=MUTED, font=MONO)
                     .move_to([x, oy - 0.3, 0]))
            if i in (0, 3, 6):
                labs.add(txt(f"{w:.2f}", size=20, color=col, weight=BOLD,
                             font=MONO).move_to([x, oy + h + 0.26, 0]))
        wlab = VGroup(
            txt("recency weight  exp(−age / 4wk)", size=24, color=GREEN,
                weight=BOLD, font=MONO).move_to([3.5, 1.78, 0]),
            txt("age of training example →", size=21, color=MUTED, font=MONO)
            .move_to([3.5, oy - 0.72, 0]),
        )
        keep = txt("keep some history:\none odd week ≠ new world", size=23,
                   color=YELLOW).move_to([-3.05, -1.55, 0])
        self.play(FadeIn(wlab), FadeIn(labs), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bars],
                              lag_ratio=0.15, run_time=1.2))
        self.play(FadeIn(keep, shift=UP * 0.1), run_time=0.6)
        self.say("Weight recent examples more; don't erase history.")
        self.wait(1.8)
        self.finish(7)
        self.clear(head, wlab, labs, keep, *cards, *bars)

    # -- 08 champion-challenger -------------------------------------------------------------
    def champion_scene(self):
        self.mark("08")
        head = header("RESPONSE · VALIDATE", "Champion vs challenger, then promote")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        oy, maxh = -1.95, 3.0
        entries = [
            ("CHAMPION", "current model", ACC_OLD_ON_NEW, GREY, -3.6),
            ("CHALLENGER", "retrained, recent data", ACC_CHAL, GREEN, 0.6),
        ]
        groups = []
        for name, sub, acc, col, x in entries:
            h = acc * maxh
            card = panel(3.7, 4.5).move_to([x, -0.05, 0])
            bar = Rectangle(width=1.25, height=h, stroke_color=col,
                            stroke_width=2, fill_color=col, fill_opacity=0.8)
            bar.move_to([x, oy + h / 2, 0])
            groups.append(VGroup(
                card, bar,
                txt(name, size=27, color=col, weight=BOLD, font=MONO)
                .move_to([x, 1.78, 0]),
                txt(sub, size=21, color=MUTED).move_to([x, 1.32, 0]),
                txt(f"{acc*100:.1f}%", size=32, color=BG if acc > 0.85 else col,
                    weight=BOLD, font=MONO)
                .move_to([x, oy + h - 0.38 if acc > 0.85 else oy + h + 0.42, 0]),
            ))
        vs = txt("vs", size=34, color=YELLOW, weight=BOLD, font=MONO)
        vs.move_to([-1.5, -0.1, 0])
        self.play(FadeIn(groups[0], shift=UP * 0.15), run_time=0.8)
        self.say("Champion: yesterday's model, on today's labels.")
        self.play(FadeIn(vs), FadeIn(groups[1], shift=UP * 0.15), run_time=0.8)
        self.say("Challenger: retrained — it must earn promotion.")
        side = VGroup(
            txt("recent holdout\nor live traffic split", size=24, color=MUTED),
            txt("90 / 10 (schematic)", size=24, color=BLUE, weight=BOLD, font=MONO),
            txt("promote only on a win\nin the metric that matters", size=24, color=GREEN),
            txt("rollback ready", size=24, color=YELLOW, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([4.55, -0.05, 0])
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.8)
        self.wait(2.0)
        self.finish(8)
        self.clear(head, vs, side, *groups)

    # -- 09 traps -------------------------------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAPS", "Alarms ≠ harm; labels can lie")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("1 · IRRELEVANT DRIFT", ORANGE, -3.25),
            ("2 · DRIFTED LABELS", RED, 3.25),
        ]
        for title, col, x in specs:
            card = panel(5.9, 4.4).move_to([x, -0.05, 0])
            t = txt(title, size=27, color=col, weight=BOLD, font=MONO)
            t.move_to([x, 1.72, 0])
            cards.append(VGroup(card, t))
        # trap 1: PSI spikes, accuracy flat (schematic)
        ox, oy = -5.55, -1.55
        psi_line = curve([[ox + 4.6 * t, oy + 0.25 + 2.2 / (1 + math.exp(-9 * (t - 0.45))), 0]
                          for t in np.linspace(0, 1, 50)], ORANGE, 6)
        acc_line = Line([ox, oy + 1.15, 0], [ox + 4.6, oy + 1.15, 0],
                        color=GREEN, stroke_width=6)
        lab1 = VGroup(
            txt("feature PSI ↑↑", size=24, color=ORANGE, weight=BOLD, font=MONO)
            .move_to([-4.35, 0.95, 0]),
            txt("accuracy — flat", size=24, color=GREEN, weight=BOLD, font=MONO)
            .move_to([-4.35, -0.75, 0]),
            txt("model never used it.\nTie alarms to performance.", size=23,
                color=MUTED).move_to([-3.25, -1.78, 0]),
        )
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.play(Create(psi_line), Create(acc_line), FadeIn(lab1), run_time=1.1)
        self.say("Drift in an unused feature harms nothing.")
        self.wait(1.0)
        # trap 2: retraining loop on bad labels
        loop = VGroup(
            chip("noisy / biased labels", RED, w=4.3, h=0.72, size=26)
            .move_to([3.25, 0.95, 0]),
            Arrow([3.25, 0.5, 0], [3.25, -0.05, 0], color=RED, stroke_width=6,
                  buff=0.05, max_tip_length_to_length_ratio=0.25),
            chip("retrain on them", ORANGE, w=4.3, h=0.72, size=26)
            .move_to([3.25, -0.5, 0]),
            Arrow([3.25, -0.95, 0], [3.25, -1.45, 0], color=RED, stroke_width=6,
                  buff=0.05, max_tip_length_to_length_ratio=0.25),
            txt("model learns the problem", size=24, color=RED, weight=BOLD)
            .move_to([3.25, -1.85, 0]),
        )
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.play(FadeIn(loop, shift=UP * 0.1), run_time=0.9)
        self.say("Retrain on bad labels, and you teach the problem.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, psi_line, acc_line, lab1, loop, *cards)

    # -- 10 recap -----------------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Name it, detect it, retrain, validate")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("P(X)", "covariate drift\nPSI · KS on inputs", BLUE),
            ("P(y|X)", "concept drift\nperformance, labels", ORANGE),
            ("P(y)", "label drift\npositive-rate watch", PURPLE),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=32, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Inputs, rule, labels — check all three.")
        self.wait(1.4)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Which drift can input monitoring never see — and why?",
                size=30, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: which drift is invisible to input monitoring?")
        end = txt("Data Drift & Concept Drift — 41 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
