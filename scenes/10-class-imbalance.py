"""
ML Interview 50, #10: Class Imbalance: Why Accuracy Lies.

Render draft:  manim -qm 10-class-imbalance.py ClassImbalanceVideo
Render final:  manim -qh --frame_rate 30 10-class-imbalance.py ClassImbalanceVideo

No LaTeX, no TTS in scene. Voiced final muxes Kokoro af_heart segments.
Voice is generic synthetic, not Megan's voice and not a clone.

Arithmetic (verified):
  1,000 transactions, 10 fraud (1%), 990 legitimate.
  Predict-all-legitimate: TP=0 FP=0 FN=10 TN=990,
    accuracy 990/1000 = 99%, recall 0/10 = 0,
    precision undefined (0/0, never alerts), F1 = 0.
  Majority baseline = 990/1000 = 99%.
  Useful model: TP=8 FN=2 FP=20 TN=970,
    accuracy 978/1000 = 97.8%, precision 8/28 = 28.6%,
    recall 8/10 = 80%, F1 = 16/38 = 42.1%.
  Balanced class weights: w_pos = 1000/(2*10) = 50,
    w_neg = 1000/(2*990) = 0.505 (ratio 99:1).
  PR-curve chance baseline = prevalence = 10/1000 = 0.01.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Polygon, Rectangle,
    RoundedRectangle, Scene, Text, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [11.20, 10.48, 15.11, 14.25, 11.46, 13.95, 12.37, 12.76, 12.08, 10.71]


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


def curve(points, color, width=4):
    m = VMobject()
    m.set_points_smoothly(points)
    m.set_stroke(color=color, width=width)
    return m


FRAUD_IDX = {37, 123, 208, 311, 402, 517, 634, 729, 856, 941}


def dot_grid(cols=50, rows=20, cx=0.0, cy=0.25, sx=0.205, sy=0.185):
    """Exactly 1,000 dots; exactly 10 red (fraud)."""
    legit, fraud = VGroup(), VGroup()
    for i in range(cols * rows):
        x = cx + (i % cols - (cols - 1) / 2) * sx
        y = cy + ((rows - 1) / 2 - i // cols) * sy
        if i in FRAUD_IDX:
            fraud.add(Dot([x, y, 0], radius=0.062, color=RED))
        else:
            legit.add(Dot([x, y, 0], radius=0.045, color=BLUE,
                          fill_opacity=0.75))
    return legit, fraud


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


class ClassImbalanceVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()
        self.dots_scene()       # 02 + 03 (grid persists)
        self.contrast_scene()   # 04
        self.threshold_scene()  # 05
        self.fixes_scene()      # 06
        self.pr_scene()         # 07
        self.trap_scene()       # 08
        self.code_scene()       # 09
        self.recap_scene()      # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   EVALUATION & STATISTICS",
                    size=23, color=YELLOW, weight=BOLD).move_to([0, 2.95, 0])
        num = txt("10.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Class Imbalance: Why Accuracy Lies", size=46, weight=BOLD)
        if title.width > 10.6:
            title.scale_to_fit_width(10.6)
        title_row = VGroup(num, title).arrange(RIGHT, buff=0.35)
        title_row.move_to([0, 2.15, 0])
        hook = txt("99% accuracy — and it catches no fraud at all",
                   size=32, color=MUTED).move_to([0, 1.38, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title_row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        big = chip("accuracy = 99%", GREEN, w=3.6, h=0.95, size=38)
        big.move_to([-2.6, -0.35, 0])
        zero = chip("fraud caught = 0", RED, w=3.9, h=0.95, size=38)
        zero.move_to([2.75, -0.35, 0])
        vs = txt("vs", size=30, color=MUTED, weight=BOLD).move_to([0.05, -0.35, 0])
        legit, fraud = dot_grid(cols=50, rows=4, cy=-1.75, sx=0.19, sy=0.19)
        # mini strip is illustrative only; keep exactly 2 red visible
        self.play(FadeIn(big, shift=UP * 0.15), FadeIn(vs),
                  FadeIn(zero, shift=UP * 0.15), run_time=0.8)
        self.play(FadeIn(legit), FadeIn(fraud), run_time=0.8)
        sub = txt("when the positive class is 1%, doing nothing looks great",
                  size=26, color=MUTED).move_to([0, -2.62, 0])
        self.play(FadeIn(sub), run_time=0.5)
        self.say("99% accuracy, zero fraud caught. How?")
        self.finish(1)
        self.clear(badge, title_row, hook, big, zero, vs, legit, fraud, sub)

    # -- 02 setup + 03 predict-all-negative ---------------------------------
    def dots_scene(self):
        self.mark("02")
        head = header("THE SETUP", "1,000 transactions, only 10 are fraud")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        legit, fraud = dot_grid(cy=0.22)
        self.play(FadeIn(legit), run_time=1.2)
        self.say("1,000 transactions — mostly legitimate.")
        self.play(FadeIn(fraud), run_time=0.7)
        # pulse the fraud dots by scaling copies
        rings = VGroup(*[Dot(d.get_center(), radius=0.13, color=RED,
                            fill_opacity=0, stroke_width=3) for d in fraud])
        self.play(FadeIn(rings), run_time=0.5)
        lab_b = chip("990 legitimate", BLUE, w=3.1, h=0.66, size=27)
        lab_b.move_to([-2.9, -1.95, 0])
        lab_r = chip("10 fraud = 1%", RED, w=3.1, h=0.66, size=27)
        lab_r.move_to([2.9, -1.95, 0])
        self.play(FadeIn(lab_b, shift=UP * 0.12),
                  FadeIn(lab_r, shift=UP * 0.12), run_time=0.6)
        self.say("The positive class is rare: 10 in 1,000.")
        self.finish(2)

        # 03: predict-all-negative sweep across the grid
        self.mark("03")
        head2 = header("THE LAZY MODEL", "Predict “legitimate” every single time")
        self.play(FadeTransform(head, head2), FadeOut(rings),
                  FadeOut(lab_b), FadeOut(lab_r), run_time=0.6)
        head = head2
        sweep = Rectangle(width=0.55, height=4.15, stroke_width=0,
                          fill_color=YELLOW, fill_opacity=0.28)
        sweep.move_to([-5.35, 0.22, 0])
        stamp = txt("PREDICT: LEGITIMATE", size=26, color=YELLOW,
                    weight=BOLD, font=MONO).move_to([0, 2.28, 0])
        self.play(FadeIn(stamp), FadeIn(sweep), run_time=0.5)
        self.say("Predict legitimate — for every transaction.")
        self.play(sweep.animate.move_to([5.35, 0.22, 0]), run_time=2.6)
        self.play(FadeOut(sweep), run_time=0.4)
        # fraud dots get crossed out (missed)
        crosses = VGroup()
        for d in fraud:
            c = d.get_center()
            crosses.add(Line(c + LEFT * 0.11 + UP * 0.11,
                             c + RIGHT * 0.11 + DOWN * 0.11,
                             color=YELLOW, stroke_width=4))
            crosses.add(Line(c + LEFT * 0.11 + DOWN * 0.11,
                             c + RIGHT * 0.11 + UP * 0.11,
                             color=YELLOW, stroke_width=4))
        self.play(Create(crosses), run_time=0.8)
        metrics = VGroup(
            chip("accuracy 990/1000 = 99%", GREEN, w=4.15, h=0.68, size=26),
            chip("recall 0/10 = 0", RED, w=3.15, h=0.68, size=26),
            chip("precision undefined", ORANGE, w=3.55, h=0.68, size=26),
            chip("F1 = 0", RED, w=1.55, h=0.68, size=26),
        ).arrange(RIGHT, buff=0.28)
        if metrics.width > 12.5:
            metrics.scale_to_fit_width(12.5)
        metrics.move_to([0, -1.95, 0])
        self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.12) for m in metrics],
                              lag_ratio=0.22, run_time=1.2))
        self.say("99% accurate. Recall zero. Completely useless.")
        note = txt("TP = 0   FP = 0   FN = 10   TN = 990", size=25,
                   color=MUTED, weight=BOLD, font=MONO).move_to([0, -2.62, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.finish(3)
        self.clear(head, legit, fraud, crosses, stamp, metrics, note)

    # -- 04 majority baseline vs useful model -------------------------------
    def contrast_scene(self):
        self.mark("04")
        head = header("THE BASELINE", "Accuracy you get for doing nothing")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("majority baseline = 990 / 1,000 = 99%",
                       size=32, color=YELLOW, weight=BOLD, font=MONO)
        formula.move_to([0, 1.78, 0])
        self.play(FadeIn(formula, shift=UP * 0.12), run_time=0.6)
        self.say("99% is just the majority-class baseline.")
        cards = []
        data = [
            ("DO NOTHING", RED, ["TP 0 · FN 10 · FP 0 · TN 990",
                                 "accuracy 99.0%", "recall 0%   precision —"]),
            ("USEFUL MODEL", GREEN, ["TP 8 · FN 2 · FP 20 · TN 970",
                                     "accuracy 97.8%  ↓", "recall 80%   precision 28.6%"]),
        ]
        for j, (name, color, lines) in enumerate(data):
            x = -3.2 + 6.4 * j
            card = panel(5.9, 2.9).move_to([x, -0.35, 0])
            t = txt(name, size=28, color=color, weight=BOLD, font=MONO)
            t.move_to([x, 0.72, 0])
            body = VGroup(*[txt(s, size=25, font=MONO,
                                color=INK if i else MUTED)
                            for i, s in enumerate(lines)]
                          ).arrange(DOWN, buff=0.24)
            if body.width > 5.4:
                body.scale_to_fit_width(5.4)
            body.move_to([x, -0.55, 0])
            cards.append(VGroup(card, t, body))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.wait(1.6)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Lower accuracy — but it catches 8 of 10 frauds.")
        note = txt("F1 = 16/38 ≈ 42%   ·   always ask: “compared to what baseline?”",
                   size=25, color=MUTED)
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        note.move_to([0, -2.35, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.finish(4)
        self.clear(head, formula, note, *cards)

    # -- 05 threshold move ----------------------------------------------------
    def threshold_scene(self):
        self.mark("05")
        head = header("FIX 1 · THRESHOLD", "Lower the bar, catch more fraud")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # score axis with two humps (illustrative shapes, exact counts labelled)
        x0, x1, y0 = -5.6, 5.6, -1.55

        def sx(s):
            return x0 + s * (x1 - x0)

        def hump(mu, sig, peak, color, fill_op):
            pts = []
            for i in range(81):
                s = i / 80
                pts.append([sx(s), y0 + peak * math.exp(
                    -0.5 * ((s - mu) / sig) ** 2), 0])
            area = Polygon(*(pts + [[x1, y0, 0], [x0, y0, 0]]),
                           stroke_width=0, fill_color=color,
                           fill_opacity=fill_op)
            return VGroup(area, curve(pts, color, width=4.5))

        legit_h = hump(0.22, 0.13, 2.9, BLUE, 0.20)
        fraud_h = hump(0.62, 0.17, 1.55, RED, 0.30)
        axis = Line([x0, y0, 0], [x1, y0, 0], color=PANEL_EDGE, stroke_width=3)
        ticks = VGroup()
        for v in (0.0, 0.5, 1.0):
            lab = txt(f"{v:.1f}", size=20, color=MUTED, font=MONO)
            lab.move_to([sx(v), y0 - 0.32, 0])
            ticks.add(lab)
        ax_lab = txt("fraud score →", size=22, color=MUTED)
        ax_lab.move_to([0, y0 - 0.72, 0])
        lab_b = txt("990 legitimate", size=24, color=BLUE, weight=BOLD)
        lab_b.move_to([sx(0.09), 1.72, 0])
        lab_r = txt("10 fraud", size=24, color=RED, weight=BOLD)
        lab_r.move_to([sx(0.68), 0.55, 0])
        self.play(FadeIn(axis), FadeIn(ticks), FadeIn(ax_lab), run_time=0.5)
        self.play(FadeIn(legit_h), FadeIn(lab_b), run_time=0.8)
        self.play(FadeIn(fraud_h), FadeIn(lab_r), run_time=0.8)

        def state(t, readout):
            shade = Rectangle(width=x1 - sx(t), height=3.55, stroke_width=0,
                              fill_color=YELLOW, fill_opacity=0.10)
            shade.move_to([(sx(t) + x1) / 2, y0 + 1.775, 0])
            line = DashedLine([sx(t), y0, 0], [sx(t), 2.15, 0], color=YELLOW,
                              stroke_width=4, dash_length=0.13)
            lab = txt(f"t = {t:.2f}", size=25, color=YELLOW, weight=BOLD,
                      font=MONO).move_to([sx(t), 2.28, 0])
            read = txt(readout, size=27, weight=BOLD, font=MONO)
            read.move_to([0, -2.72, 0])
            flag = txt("flagged →", size=22, color=YELLOW, weight=BOLD)
            flag.move_to([min(sx(t) + 1.15, 4.9), -1.05, 0])
            return VGroup(shade, line, lab, flag, read)

        st = state(0.50, "t = 0.50   catches few frauds, few false alarms")
        self.play(FadeIn(st), run_time=0.7)
        self.say("Default threshold 0.5 is rarely the right operating point.")
        self.wait(1.8)
        st2 = state(0.20, "t = 0.20   TP = 8/10 fraud   FP = 20 false alarms")
        self.play(FadeTransform(st, st2), run_time=2.2)
        st = st2
        self.say("Lower it: recall up, false alarms up — a cost trade-off.")
        note = txt("choose t on validation data, from business costs",
                   size=24, color=MUTED).move_to([0, -2.28, 0])
        # readout sits at -2.72; note above caption would collide -> skip if tight
        self.finish(5)
        self.clear(head, legit_h, fraud_h, axis, ticks, ax_lab, lab_b, lab_r, st)

    # -- 06 weights / resampling / SMOTE --------------------------------------
    def fixes_scene(self):
        self.mark("06")
        head = header("FIX 2 · REBALANCE TRAINING", "Make fraud errors count more")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("CLASS WEIGHTS", BLUE,
             ["w_fraud = 1000/20 = 50",
              "w_legit = 1000/1980 ≈ 0.51",
              "one missed fraud ≈ 99×",
              "a legitimate error"]),
            ("RESAMPLING", GREEN,
             ["oversample fraud:", "10 → 990 copies",
              "or undersample legit:", "990 → 10 (data loss!)"]),
            ("SMOTE  ⚠", ORANGE,
             ["synthetic points between",
              "fraud neighbours",
              "invented fraud may not",
              "look like real fraud"]),
        ]
        for j, (name, color, lines) in enumerate(specs):
            x = -4.2 + 4.2 * j
            card = panel(3.95, 3.9).move_to([x, -0.25, 0])
            t = txt(name, size=26, color=color, weight=BOLD, font=MONO)
            t.move_to([x, 1.28, 0])
            body = VGroup(*[txt(s, size=23, font=MONO) for s in lines]
                          ).arrange(DOWN, buff=0.22)
            if body.width > 3.6:
                body.scale_to_fit_width(3.6)
            body.move_to([x, -0.15, 0])
            cards.append(VGroup(card, t, body))
        # SMOTE mini-diagram inside third card
        a = Dot([3.55, -1.55, 0], radius=0.09, color=RED)
        b = Dot([4.95, -1.15, 0], radius=0.09, color=RED)
        link = DashedLine(a.get_center(), b.get_center(), color=ORANGE,
                          stroke_width=3, dash_length=0.09)
        synth = Dot([4.25, -1.35, 0], radius=0.09, color=YELLOW)
        synth_lab = txt("synthetic", size=19, color=YELLOW, font=MONO)
        synth_lab.move_to([4.25, -1.85, 0])
        smote_diagram = VGroup(link, a, b, synth, synth_lab)
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Class weights: a missed fraud costs about 99 errors.")
        self.wait(2.2)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Or resample — but copies and data loss have prices.")
        self.wait(2.0)
        self.play(FadeIn(cards[2], shift=UP * 0.15),
                  FadeIn(smote_diagram), run_time=0.7)
        self.say("SMOTE invents minority points. Treat with caution.")
        self.finish(6)
        self.clear(head, smote_diagram, *cards)

    # -- 07 PR-AUC --------------------------------------------------------------
    def pr_scene(self):
        self.mark("07")
        head = header("FIX 3 · MEASURE RIGHT", "Precision–recall area, not accuracy")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        ox, oy, w, h = -5.3, -2.05, 5.6, 4.1
        axes = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
        )
        # PR curve: precision falls as recall rises (illustrative shape)
        pts = []
        for i in range(61):
            r = i / 60
            p = 0.92 * math.exp(-2.1 * r) + 0.01
            pts.append([ox + r * w, oy + min(p, 1.0) * h, 0])
        area = Polygon(*(pts + [[ox + w, oy, 0], [ox, oy, 0]]),
                       stroke_width=0, fill_color=GREEN, fill_opacity=0.22)
        line = curve(pts, GREEN, width=5)
        base = DashedLine([ox, oy + 0.01 * h, 0], [ox + w, oy + 0.01 * h, 0],
                          color=RED, stroke_width=3, dash_length=0.12)
        xlab = txt("recall →", size=23, color=MUTED, weight=BOLD)
        xlab.move_to([ox + w / 2, oy - 0.42, 0])
        ylab = txt("precision →", size=23, color=MUTED, weight=BOLD)
        ylab.rotate(1.5708).move_to([ox - 0.55, oy + h / 2, 0])
        base_lab = txt("chance = prevalence = 0.01", size=22, color=RED,
                       weight=BOLD, font=MONO)
        base_lab.move_to([ox + w / 2, oy + 0.38, 0])
        self.play(FadeIn(axes), FadeIn(xlab), FadeIn(ylab), run_time=0.6)
        self.play(FadeIn(area), Create(line), run_time=1.4)
        self.say("The precision–recall curve zooms in on the rare class.")
        self.play(Create(base), FadeIn(base_lab), run_time=0.7)
        facts = VGroup(
            chip("PR baseline = 0.01", RED, w=3.9, h=0.72, size=27),
            chip("ROC baseline = 0.50", BLUE, w=3.9, h=0.72, size=27),
            txt("ROC can look great while\nprecision is still poor",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.42)
        facts.move_to([3.55, 0.35, 0])
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.12) for f in facts],
                              lag_ratio=0.25, run_time=1.1))
        self.say("Chance here is 0.01 — the prevalence, not 0.5.")
        self.finish(7)
        self.clear(head, axes, area, line, base, xlab, ylab, base_lab, facts)

    # -- 08 trap ------------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE TRAP", "Resample before the split = leakage")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)

        def box(x, y, w, h, label, color, size=24):
            card = panel(w, h).move_to([x, y, 0])
            edge = RoundedRectangle(corner_radius=0.18, width=w, height=h,
                                    stroke_color=color, stroke_width=3,
                                    fill_opacity=0).move_to([x, y, 0])
            t = txt(label, size=size, color=color, weight=BOLD, font=MONO)
            if t.width > w - 0.25:
                t.scale_to_fit_width(w - 0.25)
            t.move_to([x, y, 0])
            return VGroup(card, edge, t)

        # Wrong pipeline (top)
        wrong_lab = txt("✗ WRONG", size=25, color=RED, weight=BOLD, font=MONO)
        wrong_lab.move_to([-5.80, 1.55, 0])
        w1 = box(-3.15, 1.55, 3.1, 0.95, "resample all data", RED)
        w2 = box(0.25, 1.55, 2.5, 0.95, "then split", RED)
        w3 = box(3.85, 1.55, 3.5, 0.95, "test has copies → inflated", RED, size=21)
        wa1 = Arrow([-1.50, 1.55, 0], [-1.15, 1.55, 0], color=RED, buff=0.02)
        wa2 = Arrow([1.60, 1.55, 0], [1.95, 1.55, 0], color=RED, buff=0.02)
        wrong = VGroup(wrong_lab, w1, w2, w3, wa1, wa2)
        self.play(FadeIn(wrong, shift=UP * 0.12), run_time=0.8)
        self.say("Resample first, and copies leak into the test set.")
        self.wait(2.4)
        # Right pipeline (bottom)
        right_lab = txt("✓ RIGHT", size=25, color=GREEN, weight=BOLD, font=MONO)
        right_lab.move_to([-5.80, -0.75, 0])
        r1 = box(-3.15, -0.75, 3.1, 0.95, "split first (stratified)", GREEN, size=21)
        r2 = box(0.25, -0.75, 2.5, 0.95, "resample TRAIN only", GREEN, size=20)
        r3 = box(3.85, -0.75, 3.5, 0.95, "test: real 1%, untouched", GREEN, size=21)
        ra1 = Arrow([-1.50, -0.75, 0], [-1.15, -0.75, 0], color=GREEN, buff=0.02)
        ra2 = Arrow([1.60, -0.75, 0], [1.95, -0.75, 0], color=GREEN, buff=0.02)
        right = VGroup(right_lab, r1, r2, r3, ra1, ra2)
        self.play(FadeIn(right, shift=UP * 0.12), run_time=0.8)
        self.say("Split first. Resample training only. Test stays real.")
        note = txt("same rule inside every cross-validation fold",
                   size=25, color=YELLOW, weight=BOLD)
        note.move_to([0, -2.15, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.finish(8)
        self.clear(head, wrong, right, note)

    # -- 09 formula + code ---------------------------------------------------------
    def code_scene(self):
        self.mark("09")
        head = header("IN CODE", "Stratify, weight, report precision & recall")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        card = panel(8.1, 4.35).move_to([-2.05, -0.25, 0])
        lines = [
            "import sklearn.model_selection as ms",
            "import sklearn.ensemble as ens",
            "import sklearn.metrics as met",
            "",
            "cv = ms.StratifiedKFold(5, shuffle=True)",
            "clf = ens.HistGradientBoostingClassifier(",
            "    class_weight='balanced')",
            "clf.fit(X_train, y_train)",
            "proba = clf.predict_proba(X_test)[:, 1]",
            "ap = met.average_precision_score(y_test, proba)",
        ]
        code = VGroup()
        y = 1.45
        for s in lines:
            if not s:
                y -= 0.22
                continue
            t = txt(s, size=23, font=MONO,
                    color=GREEN if s.startswith(("cv", "clf", "ap", "proba"))
                    else INK)
            if t.width > 7.55:
                t.scale_to_fit_width(7.55)
            t.move_to([-5.85 + t.width / 2, y, 0])
            code.add(t)
            y -= 0.40
        self.play(FadeIn(card), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(l) for l in code],
                              lag_ratio=0.12, run_time=1.6))
        self.say("Stratified folds keep the 1% in every split.")
        formulas = VGroup(
            chip("recall = TP/(TP+FN)", GREEN, w=3.7, h=0.68, size=24),
            chip("precision = TP/(TP+FP)", BLUE, w=3.7, h=0.68, size=24),
            chip("report the confusion\nmatrix, not accuracy", YELLOW,
                 w=3.7, h=1.05, size=23),
        ).arrange(DOWN, buff=0.4)
        formulas.move_to([4.35, -0.25, 0])
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.12) for f in formulas],
                              lag_ratio=0.25, run_time=1.1))
        self.say("Report precision and recall at your chosen threshold.")
        self.finish(9)
        self.clear(head, card, code, formulas)

    # -- 10 recap -------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Beat the baseline where it matters")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · BASELINE", "majority rate first\n99% can mean nothing", RED),
            ("2 · REBALANCE", "threshold · weights\nresample train only", BLUE),
            ("3 · MEASURE", "precision · recall\nPR-AUC, baseline 0.01", GREEN),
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
        self.say("Baseline first, rebalance training, measure precision–recall.")
        self.wait(2.6)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("A missed fraud costs 50 false alarms. Where do you set the threshold?",
                size=26, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: missed fraud = 50 false alarms. Threshold?")
        end = txt("Class Imbalance — 10 / 50", size=24, color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.9)
        self.wait(0.4)
