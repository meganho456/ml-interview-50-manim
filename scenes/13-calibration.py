"""
ML Interview 50, #13: Calibration: Predicted Probability vs Reality.

Render draft:  manim -qm 13-calibration.py CalibrationVideo
Render final:  manim -qh --frame_rate 30 13-calibration.py CalibrationVideo

No LaTeX, no TTS in-scene: narration is on-screen captions; the voiced final
muxes Kokoro af_heart (generic synthetic voice, not Megan's, not a clone).

Accuracy: illustrative equal-size bins (100 cases each), mean predictions
0.10/0.30/0.50/0.70/0.90 with observed positive rates
0.40/0.45/0.50/0.55/0.60, i.e. observed = 0.5 + 0.25*(predicted - 0.5).
ECE for these bins = mean |gap| = 0.18. A strictly increasing remap preserves
all pairwise orderings, hence AUC; isotonic (non-decreasing, stepwise) can in
principle create ties. Platt curve shown: sigmoid(0.18 * logit(p)).
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Polygon, RoundedRectangle,
    Scene, Text, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [10.8, 14.2, 11.1, 12.0, 13.8, 11.3, 11.8, 13.5, 11.7, 13.5]

PRED = [0.10, 0.30, 0.50, 0.70, 0.90]
OBS = [0.40, 0.45, 0.50, 0.55, 0.60]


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


def chip(value, color, w=2.2, h=0.68, size=28):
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
    m.set_points_smoothly([p for p in points])
    m.set_stroke(color=color, width=width)
    return m


# Main reliability plot geometry (left half).
PX0, PX1, PY0, PY1 = -5.75, -1.15, -1.85, 1.95


def px(v):
    return PX0 + v * (PX1 - PX0)


def py(v):
    return PY0 + v * (PY1 - PY0)


def plot_frame(xlab="predicted probability →", ylab="observed frequency →", title_text="reliability diagram"):
    pan = panel(5.85, 4.85).move_to([-3.45, 0.05, 0])
    title = txt(title_text, size=25, color=YELLOW, weight=BOLD)
    title.move_to([-4.62, 2.32, 0])
    axes = VGroup(
        Line([PX0, PY0, 0], [PX1, PY0, 0], color=PANEL_EDGE, stroke_width=3),
        Line([PX0, PY0, 0], [PX0, PY1, 0], color=PANEL_EDGE, stroke_width=3),
    )
    grid = VGroup()
    for v in (0.5, 1.0):
        grid.add(DashedLine([px(v), PY0, 0], [px(v), PY1, 0], color=PANEL_EDGE,
                            stroke_width=1.5, dash_length=0.08))
        grid.add(DashedLine([PX0, py(v), 0], [PX1, py(v), 0], color=PANEL_EDGE,
                            stroke_width=1.5, dash_length=0.08))
        a = txt(f"{v:.1f}", size=20, color=MUTED, font=MONO)
        a.move_to([px(v), PY0 - 0.28, 0])
        b = txt(f"{v:.1f}", size=20, color=MUTED, font=MONO)
        b.move_to([PX0 - 0.34, py(v), 0])
        grid.add(a, b)
    zero = txt("0", size=20, color=MUTED, font=MONO)
    zero.move_to([PX0 - 0.34, PY0 - 0.28, 0])
    grid.add(zero)
    xl = txt(xlab, size=22, color=MUTED)
    xl.move_to([-3.45, PY0 - 0.58, 0])
    yl = txt(ylab, size=22, color=MUTED)
    yl.rotate(1.5708).move_to([PX0 - 0.72, 0.05, 0])
    diag = DashedLine([PX0, PY0, 0], [PX1, PY1, 0], color=GREEN,
                      stroke_width=3, dash_length=0.12)
    dlab = txt("perfect", size=22, color=GREEN, weight=BOLD)
    dlab.rotate(0.688).move_to([px(0.17), py(0.29), 0])
    return VGroup(pan, title, axes, grid, xl, yl, diag, dlab)


def bin_points(color=ORANGE, r=0.11, xs=None, ys=None):
    xs = PRED if xs is None else xs
    ys = OBS if ys is None else ys
    return VGroup(*[Dot([px(x), py(y), 0], radius=r, color=color)
                    for x, y in zip(xs, ys)])


def bin_curve(color=ORANGE, width=5):
    return curve([[px(x), py(y), 0] for x, y in zip(PRED, OBS)], color, width)


def right_panel(title, color=YELLOW):
    pan = panel(5.85, 4.85).move_to([3.45, 0.05, 0])
    t = txt(title, size=25, color=color, weight=BOLD)
    t.move_to([3.45, 2.32, 0])
    if t.width > 5.4:
        t.scale_to_fit_width(5.4)
    return VGroup(pan, t)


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


class CalibrationVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()
        self.definition_scene()
        self.binning_scene()
        self.overconfident_scene()
        self.discrimination_scene()
        self.platt_scene()
        self.isotonic_scene()
        self.trap_scene()
        self.formula_scene()
        self.recap_scene()

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   CLASSIFICATION METRICS", size=23,
                    color=YELLOW, weight=BOLD)
        badge.move_to([0, 2.95, 0])
        num = txt("13.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Calibration", size=54, weight=BOLD)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.15, 0])
        hook = txt("Predicted probability vs reality — model says 90%, trust it?",
                   size=31, color=MUTED)
        if hook.width > 12.2:
            hook.scale_to_fit_width(12.2)
        hook.move_to([0, 1.38, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        ox, oy, s = -4.9, -2.35, 3.0
        axes = VGroup(
            Line([ox, oy, 0], [ox + s, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + s, 0], color=PANEL_EDGE, stroke_width=3),
            DashedLine([ox, oy, 0], [ox + s, oy + s, 0], color=GREEN,
                       stroke_width=2.5, dash_length=0.12),
        )
        pts = [[ox + x * s, oy + y * s, 0] for x, y in zip(PRED, OBS)]
        line = curve(pts, ORANGE, width=5)
        dots = VGroup(*[Dot(p, radius=0.09, color=ORANGE) for p in pts])
        c1 = chip("says 90%", YELLOW, w=2.6, h=0.78, size=34).move_to([2.6, 0.05, 0])
        c2 = chip("happens 60%", RED, w=3.1, h=0.78, size=34).move_to([2.6, -1.05, 0])
        sub = txt("the probability is lying", size=28, color=MUTED)
        sub.move_to([2.6, -1.85, 0])
        self.play(FadeIn(axes), run_time=0.5)
        self.play(Create(line), FadeIn(dots), run_time=1.2)
        self.play(FadeIn(c1, shift=UP * 0.15), run_time=0.6)
        self.say("Model says 90% — but it happens 60% of the time.")
        self.play(FadeIn(c2, shift=UP * 0.15), FadeIn(sub), run_time=0.7)
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, axes, line, dots, c1, c2, sub)

    # -- 02 definition ------------------------------------------------------
    def definition_scene(self):
        self.mark("02")
        head = header("THE DEFINITION", "Stated probability = observed frequency")
        plot = plot_frame()
        rp = right_panel("what calibrated means")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(plot), FadeIn(rp), run_time=0.7)
        self.head, self.plot = head, plot
        pt = Dot([px(0.70), py(0.70), 0], radius=0.14, color=YELLOW)
        ring = Dot([px(0.70), py(0.70), 0], radius=0.23, color=YELLOW,
                   fill_opacity=0, stroke_width=3)
        guides = VGroup(
            DashedLine([px(0.70), PY0, 0], [px(0.70), py(0.70), 0],
                       color=YELLOW, stroke_width=2.5, dash_length=0.09),
            DashedLine([PX0, py(0.70), 0], [px(0.70), py(0.70), 0],
                       color=YELLOW, stroke_width=2.5, dash_length=0.09),
        )
        eq = txt("P(y = 1 | p = 0.70) ≈ 0.70", size=31, color=YELLOW,
                 weight=BOLD, font=MONO)
        if eq.width > 5.3:
            eq.scale_to_fit_width(5.3)
        eq.move_to([3.45, 1.35, 0])
        note = txt("of 100 cases scored ≈ 0.70,\nabout 70 are positive",
                   size=26, color=MUTED)
        note.move_to([3.45, 0.35, 0])
        # 10x10-ish dot strip: 7 of 10 filled, scaled story
        strip = VGroup()
        for i in range(10):
            strip.add(Dot([1.55 + i * 0.42, -0.85, 0], radius=0.14,
                          color=GREEN if i < 7 else PANEL_EDGE))
        slab = txt("7 of 10 positive", size=23, color=GREEN, font=MONO)
        slab.move_to([3.45, -1.45, 0])
        self.play(FadeIn(guides), FadeIn(ring), FadeIn(pt), run_time=0.8)
        self.say("Predicted 0.70 should mean: 70% actually positive.")
        self.play(FadeIn(eq, shift=UP * 0.12), FadeIn(note), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(d) for d in strip], lag_ratio=0.08,
                              run_time=1.0), FadeIn(slab))
        self.say("On the diagonal, the number means what it says.")
        self.wait(1.8)
        self.finish(2)
        self.def_extra = VGroup(rp, guides, ring, pt, eq, note, strip, slab)

    # -- 03 binning ---------------------------------------------------------
    def binning_scene(self):
        self.mark("03")
        head2 = header("THE MECHANISM", "Bin predictions, compare with reality")
        rp = right_panel("one point per bin  (n = 100 each)")
        self.play(FadeTransform(self.head, head2), FadeOut(self.def_extra),
                  run_time=0.7)
        self.head = head2
        self.play(FadeIn(rp), run_time=0.5)
        rows, dots = [], []
        ranges = ["0.0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]
        for i, (r, p, o) in enumerate(zip(ranges, PRED, OBS)):
            y = 1.55 - i * 0.78
            row = txt(f"{r}   pred {p:.2f}   obs {o:.2f}", size=26,
                      color=ORANGE if i in (0, 4) else INK, font=MONO)
            if row.width > 5.3:
                row.scale_to_fit_width(5.3)
            row.move_to([3.45, y, 0])
            rows.append(row)
            dots.append(Dot([px(p), py(o), 0], radius=0.12, color=ORANGE))
        self.say("Bin by predicted probability; count what really happened.")
        for row, dot in zip(rows, dots):
            self.play(FadeIn(row, shift=LEFT * 0.15), FadeIn(dot), run_time=0.75)
        line = bin_curve()
        self.play(Create(line), run_time=1.0)
        self.say("Mean prediction vs observed rate: the reliability curve.")
        self.wait(1.4)
        self.finish(3)
        self.bin_extra = VGroup(rp, line, *rows, *dots)

    # -- 04 overconfident ---------------------------------------------------
    def overconfident_scene(self):
        self.mark("04")
        head2 = header("THE DIAGNOSIS", "Flattened curve = overconfident")
        rp = right_panel("too extreme, both ends", color=RED)
        self.play(FadeTransform(self.head, head2), FadeOut(self.bin_extra),
                  run_time=0.7)
        self.head = head2
        # gap shading between curve and diagonal
        gap_pts = [[px(x), py(y), 0] for x, y in zip(PRED, OBS)]
        gap_pts += [[px(x), py(x), 0] for x in reversed(PRED)]
        gap = Polygon(*gap_pts, stroke_width=0, fill_color=RED, fill_opacity=0.18)
        line, dots = bin_curve(), bin_points()
        self.play(FadeIn(rp), FadeIn(gap), Create(line), FadeIn(dots), run_time=0.9)
        a1 = Arrow([px(0.10), py(0.40), 0], [px(0.10), py(0.16), 0],
                   color=RED, stroke_width=4, buff=0.08)
        a2 = Arrow([px(0.90), py(0.60), 0], [px(0.90), py(0.84), 0],
                   color=RED, stroke_width=4, buff=0.08)
        self.play(Create(a1), Create(a2), run_time=0.8)
        lines = VGroup(
            txt("pred 0.10 → obs 0.40", size=27, color=BLUE, weight=BOLD, font=MONO),
            txt("happens MORE than promised", size=24, color=MUTED),
            txt("pred 0.90 → obs 0.60", size=27, color=RED, weight=BOLD, font=MONO),
            txt("happens LESS than promised", size=24, color=MUTED),
            txt("probabilities pushed toward 0 and 1", size=24, color=YELLOW),
        ).arrange(DOWN, buff=0.34)
        if lines.width > 5.35:
            lines.scale_to_fit_width(5.35)
        lines.move_to([3.45, -0.05, 0])
        self.say("Above the diagonal at low p, below it at high p.")
        self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.1) for m in lines],
                              lag_ratio=0.18, run_time=1.4))
        self.say("That S-flattening is overconfidence.")
        self.wait(1.6)
        self.finish(4)
        self.clear(self.head, self.plot, rp, gap, line, dots, a1, a2, lines)

    # -- 05 discrimination vs calibration -----------------------------------
    def discrimination_scene(self):
        self.mark("05")
        head = header("DON'T CONFUSE THEM", "Discrimination ranks; calibration means")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lp = panel(5.85, 4.35).move_to([-3.15, -0.15, 0])
        lt = txt("DISCRIMINATION  ·  AUC", size=26, color=GREEN, weight=BOLD, font=MONO)
        lt.move_to([-3.15, 1.62, 0])
        rank = VGroup(
            txt("pos  0.90   0.70   0.50", size=27, color=GREEN, font=MONO),
            txt("neg  0.30   0.20   0.10", size=27, color=BLUE, font=MONO),
            txt("every positive outranks\nevery negative", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.36)
        rank.move_to([-3.15, 0.05, 0])
        auc = chip("AUC = 1.00 here", GREEN, w=3.3, h=0.66, size=27)
        auc.move_to([-3.15, -1.55, 0])
        left = VGroup(lp, lt, rank, auc)
        rp = panel(5.85, 4.35).move_to([3.15, -0.15, 0])
        rt = txt("CALIBRATION  ·  MEANING", size=26, color=ORANGE, weight=BOLD, font=MONO)
        rt.move_to([3.15, 1.62, 0])
        remap = VGroup(
            txt("0.10 → 0.40", size=29, font=MONO),
            txt("0.50 → 0.50", size=29, font=MONO),
            txt("0.90 → 0.60", size=29, color=YELLOW, weight=BOLD, font=MONO),
            txt("order preserved ⇒ AUC unchanged", size=23, color=GREEN),
        ).arrange(DOWN, buff=0.32)
        if remap.width > 5.3:
            remap.scale_to_fit_width(5.3)
        remap.move_to([3.15, -0.05, 0])
        right = VGroup(rp, rt, remap)
        self.play(FadeIn(left, shift=UP * 0.15), run_time=0.8)
        self.say("AUC only asks: do positives outrank negatives?")
        self.wait(2.2)
        self.play(FadeIn(right, shift=UP * 0.15), run_time=0.8)
        self.say("Recalibrate monotonically: ranking, and AUC, stay put.")
        self.wait(2.6)
        self.finish(5)
        self.clear(head, left, right)

    # -- 06 Platt -----------------------------------------------------------
    def platt_scene(self):
        self.mark("06")
        head = header("FIX 1 · PLATT SCALING", "A two-parameter sigmoid pulls it in")
        plot = plot_frame(xlab="raw score →", ylab="calibrated probability →", title_text="score → calibrated map")
        rp = right_panel("logistic regression on the score")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(plot), FadeIn(rp), run_time=0.7)
        self.head, self.plot = head, plot

        def sigmoid(z):
            return 1.0 / (1.0 + math.exp(-z))

        def platt(p):
            p = min(max(p, 0.001), 0.999)
            return sigmoid(0.18 * math.log(p / (1 - p)))

        identity = curve([[px(i / 40), py(i / 40), 0] for i in range(41)],
                         MUTED, width=4)
        sig_curve = curve([[px(i / 40), py(platt(i / 40)), 0] for i in range(41)],
                          BLUE, width=5)
        raw_dots = bin_points(color=MUTED, xs=PRED, ys=PRED)
        cal_dots = bin_points(color=BLUE, xs=PRED, ys=[platt(p) for p in PRED])
        formula = txt("p_cal = σ(a·s + b)", size=34, color=BLUE, weight=BOLD,
                      font=MONO)
        formula.move_to([3.45, 1.30, 0])
        notes = VGroup(
            txt("s = model score (or logit)", size=25, color=MUTED),
            txt("only 2 parameters: a, b", size=26, color=YELLOW, weight=BOLD),
            txt("smooth · parametric", size=25, color=MUTED),
            txt("good with limited data", size=25, color=GREEN),
        ).arrange(DOWN, buff=0.36)
        notes.move_to([3.45, -0.35, 0])
        self.play(Create(identity), FadeIn(raw_dots), run_time=0.9)
        self.say("Platt scaling fits a sigmoid to the raw score.")
        self.play(FadeTransform(identity, sig_curve),
                  FadeTransform(raw_dots, cal_dots), run_time=1.8)
        self.play(FadeIn(formula, shift=UP * 0.12),
                  LaggedStart(*[FadeIn(n, shift=UP * 0.1) for n in notes],
                              lag_ratio=0.15, run_time=1.2))
        self.say("Extreme scores shrink toward one half.")
        self.wait(1.4)
        self.finish(6)
        self.platt_extra = VGroup(rp, sig_curve, cal_dots, formula, notes)

    # -- 07 isotonic --------------------------------------------------------
    def isotonic_scene(self):
        self.mark("07")
        head2 = header("FIX 2 · ISOTONIC REGRESSION", "Any non-decreasing stepwise map")
        rp = right_panel("flexible, data-hungry", color=GREEN)
        self.play(FadeTransform(self.head, head2), FadeOut(self.platt_extra),
                  run_time=0.7)
        self.head = head2
        self.play(FadeIn(rp), run_time=0.5)
        # stepwise map through bin points
        edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        steps = VGroup()
        for i, o in enumerate(OBS):
            steps.add(Line([px(edges[i]), py(o), 0], [px(edges[i + 1]), py(o), 0],
                           color=GREEN, stroke_width=6))
            if i < 4:
                steps.add(Line([px(edges[i + 1]), py(o), 0],
                               [px(edges[i + 1]), py(OBS[i + 1]), 0],
                               color=GREEN, stroke_width=3))
        dots = bin_points(color=GREEN)
        self.say("Isotonic regression learns a monotone staircase.")
        self.play(LaggedStart(*[Create(s) for s in steps], lag_ratio=0.12,
                              run_time=1.8), FadeIn(dots))
        notes = VGroup(
            txt("non-decreasing, by construction", size=25, color=GREEN, weight=BOLD),
            txt("fits stranger curves than Platt", size=25, color=MUTED),
            txt("needs more calibration data", size=25, color=YELLOW),
            txt("small samples → overfits the bins", size=25, color=RED),
        ).arrange(DOWN, buff=0.40)
        if notes.width > 5.35:
            notes.scale_to_fit_width(5.35)
        notes.move_to([3.45, 0.05, 0])
        self.play(LaggedStart(*[FadeIn(n, shift=UP * 0.1) for n in notes],
                              lag_ratio=0.18, run_time=1.3))
        # recalibrated points land on the diagonal
        diag_dots = bin_points(color=YELLOW, xs=OBS, ys=OBS)
        self.play(FadeTransform(dots, diag_dots), run_time=1.4)
        self.say("Recalibrated points land on the diagonal.")
        self.wait(1.2)
        self.finish(7)
        self.clear(self.head, self.plot, rp, steps, dots, notes)

    # -- 08 trap ------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE TRAP", "Calibrate on data the model hasn't memorized")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("TRAINING DATA", "model memorized it\nscores look certain", RED, "✗  biased"),
            ("HELD-OUT / CV", "unseen predictions\nfit Platt / isotonic here", GREEN, "✓  use this"),
            ("AFTER DEPLOYMENT", "distribution shift\ncalibration can drift", ORANGE, "!  monitor"),
        ]
        for j, (t, note, color, verdict) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.1).move_to([x, 0.35, 0])
            title = txt(t, size=25, color=color, weight=BOLD, font=MONO)
            if title.width > 3.5:
                title.scale_to_fit_width(3.5)
            title.move_to([x, 1.45, 0])
            n = txt(note, size=24, color=MUTED)
            n.move_to([x, 0.55, 0])
            v = chip(verdict, color, w=2.5, h=0.62, size=26)
            v.move_to([x, -0.65, 0])
            cards.append(VGroup(card, title, n, v))
        self.say("Never fit the calibrator on training predictions.")
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.wait(1.8)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("Use held-out predictions, or cross-validation.")
        self.wait(1.8)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.8)
        self.say("And re-check after deployment: shift breaks calibration.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, *cards)

    # -- 09 formulas / code -------------------------------------------------
    def formula_scene(self):
        self.mark("09")
        head = header("MEASURE IT", "ECE, Brier score, and three lines of code")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lp = panel(5.85, 4.35).move_to([-3.15, -0.15, 0])
        formulas = VGroup(
            txt("ECE = Σ (n_b/N)·|obs_b − pred_b|", size=27, color=YELLOW,
                weight=BOLD, font=MONO),
            txt("our bins: ECE = 0.18", size=25, color=MUTED, font=MONO),
            txt("Brier = mean( (p − y)² )", size=29, color=BLUE, weight=BOLD,
                font=MONO),
            txt("lower is better; rewards\ncalibration + sharpness", size=24,
                color=MUTED),
        ).arrange(DOWN, buff=0.40)
        if formulas.width > 5.35:
            formulas.scale_to_fit_width(5.35)
        formulas.move_to([-3.15, 0.05, 0])
        left = VGroup(lp, formulas)
        rp = panel(5.85, 4.35).move_to([3.15, -0.15, 0])
        code = VGroup(
            txt("from sklearn.calibration import", size=23, color=MUTED, font=MONO),
            txt("    CalibratedClassifierCV", size=23, color=MUTED, font=MONO),
            txt("cal = CalibratedClassifierCV(", size=24, font=MONO),
            txt('    model, method="isotonic", cv=5)', size=24, color=GREEN,
                font=MONO),
            txt("cal.fit(X, y)", size=24, font=MONO),
            txt('# method="sigmoid" → Platt', size=23, color=YELLOW, font=MONO),
        ).arrange(DOWN, buff=0.26, aligned_edge=LEFT)
        if code.width > 5.35:
            code.scale_to_fit_width(5.35)
        code.move_to([3.15, 0.05, 0])
        right = VGroup(rp, code)
        self.play(FadeIn(left, shift=UP * 0.15), run_time=0.8)
        self.say("ECE weights each bin's gap; Brier scores every probability.")
        self.wait(2.4)
        self.play(FadeIn(right, shift=UP * 0.15), run_time=0.8)
        self.say("In sklearn: CalibratedClassifierCV, cross-validated.")
        self.wait(2.0)
        self.finish(9)
        self.clear(head, left, right)

    # -- 10 recap -----------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Bin, compare, recalibrate")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · BIN", "group predictions,\ncount reality", BLUE),
            ("2 · COMPARE", "reliability curve\nvs the diagonal", ORANGE),
            ("3 · RECALIBRATE", "Platt or isotonic,\nheld-out data", GREEN),
        ]
        cards = []
        for j, (title, note, color) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            t = txt(title, size=27, color=color, weight=BOLD, font=MONO)
            t.move_to([x, 1.62, 0])
            n = txt(note, size=24, color=MUTED)
            n.move_to([x, 0.72, 0])
            cards.append(VGroup(card, t, n))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Bin, compare promised with observed, recalibrate.")
        self.wait(2.6)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("AUC 0.95, but 90% means 60%. What do you fit, on what data, how do you prove it?",
                size=26, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: great AUC, lying probabilities — your fix?")
        end = txt("Calibration — 13 / 50", size=24, color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.9)
        self.wait(0.4)
