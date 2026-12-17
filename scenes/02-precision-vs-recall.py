"""
ML Interview 50 #2: Precision vs Recall.

Render draft (720p):  manim -qm 02-precision-vs-recall.py PrecisionVsRecallVideo
Render final 1080p30: manim -qh --frame_rate 30 02-precision-vs-recall.py PrecisionVsRecallVideo

No LaTeX. Narration (generic synthetic Kokoro af_heart, not a clone of any
person) is muxed onto this render per precision_vs_recall_narration_script.md.
Segment start times below match that manifest; pad() holds each beat until
the next segment begins.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, FadeIn, FadeOut,
    FadeTransform, LaggedStart, Line, Polygon, Rectangle, RoundedRectangle,
    Scene, SurroundingRectangle, Text, VGroup, Write,
)
BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# Narration segment start times (s), from the manifest.
STARTS = [0.4, 9.83, 19.36, 29.17, 39.45, 50.44, 62.09, 75.23, 86.32, 96.56]
END_TIME = 107.32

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
    bar.move_to([0, -3.42, 0]); t = txt(text, size=27)
    if t.width > 11.9: t.scale_to_fit_width(11.9)
    t.move_to(bar.get_center()); return VGroup(bar, t)

def header(kicker, title):
    k = txt(kicker, size=22, color=YELLOW, weight=BOLD)
    k.to_edge(LEFT, buff=0.65).shift(UP * 3.32)
    t = txt(title, size=40, weight=BOLD); t.next_to(k, DOWN, buff=0.12, aligned_edge=LEFT)
    if t.width > 12.4: t.scale_to_fit_width(12.4)
    rule = Line(LEFT * 6.45, RIGHT * 6.45, color=PANEL_EDGE, stroke_width=2)
    rule.next_to(t, DOWN, buff=0.22)
    return VGroup(k, t, rule)

class BaseVideo(Scene):
    def mark(self, label):
        if os.environ.get("LC_MARK"):
            print(f"MARK {label} {self.time:.2f}", flush=True)
    def pad(self, t):
        if self.time < t: self.wait(t - self.time)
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
            anims.append(FadeOut(self.caption)); self.caption = None
        if anims: self.play(*anims, run_time=run_time)
    def title_card(self, badge_text, num_text, title_text, hook_text):
        badge = txt(badge_text, size=23, color=YELLOW, weight=BOLD)
        badge.move_to([0, 2.95, 0])
        num = txt(num_text, size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt(title_text, size=52, weight=BOLD)
        if title.width > 10.5: title.scale_to_fit_width(10.5)
        title_row = VGroup(num, title).arrange(RIGHT, buff=0.35)
        title_row.move_to([0, 2.12, 0])
        hook = txt(hook_text, size=31, color=MUTED)
        if hook.width > 12.2: hook.scale_to_fit_width(12.2)
        hook.move_to([0, 1.32, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title_row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        return badge, title_row, hook

# ---- main plot geometry -------------------------------------------------
# score s in [0,1] -> x ; baseline y
def sx(s): return -6.05 + 6.35 * s
BASE = -2.05
def bell(mean, sd, color, peak=3.05):
    pts = []
    for i in range(81):
        s = i / 80
        y = BASE + peak * math.exp(-0.5 * ((s - mean) / sd) ** 2)
        pts.append([sx(s), y, 0])
    poly = Polygon(*pts, [sx(1), BASE, 0], [sx(0), BASE, 0],
                   stroke_color=color, stroke_width=3.5,
                   fill_color=color, fill_opacity=0.30)
    return poly

# threshold states: (score, TP, FP, FN, TN) out of 100 sick + 100 healthy.
# Precision/recall derived: low 95/155=61%, 95% | mid 80%, 80% | high 50/55=91%, 50%.
STATES = {
    "mid":  (0.50, 80, 20, 20, 80),
    "low":  (0.27, 95, 60, 5, 40),
    "high": (0.68, 50, 5, 50, 95),
}

def count_chip(label, value, color, w=1.52):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=1.02,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.15)
    lab = txt(label, size=21, color=color, weight=BOLD, font=MONO)
    val = txt(str(value), size=38, weight=BOLD, font=MONO)
    inner = VGroup(lab, val).arrange(DOWN, buff=0.05)
    inner.move_to(box.get_center())
    return VGroup(box, inner)

def metric_bar(label, pct, color, y):
    lab = txt(label, size=20, color=color, weight=BOLD, font=MONO)
    lab.move_to([1.72, y, 0]); lab.shift(RIGHT * lab.width / 2 - RIGHT * 0.0)
    lab.move_to([1.28 + lab.width / 2, y, 0])
    track = RoundedRectangle(corner_radius=0.09, width=2.55, height=0.42,
                             stroke_color=PANEL_EDGE, stroke_width=2,
                             fill_color="#0E1528", fill_opacity=1)
    track.move_to([4.22, y, 0])
    fill_w = max(2.55 * pct / 100, 0.06)
    fill = RoundedRectangle(corner_radius=0.09, width=fill_w, height=0.42,
                            stroke_width=0, fill_color=color, fill_opacity=0.9)
    fill.move_to([4.22 - 2.55 / 2 + fill_w / 2, y, 0])
    val = txt(f"{pct}%", size=29, color=color, weight=BOLD, font=MONO)
    val.move_to([5.98, y, 0])
    return VGroup(lab, track, fill, val)

class PrecisionVsRecallVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG; self.caption = None
        self.title_scene()      # 01
        self.intuition_scene()  # 02
        self.plot_scene()       # 03-06
        self.formula_scene()    # 07
        self.trap_scene()       # 08
        self.f1_scene()         # 09
        self.recap_scene()      # 10
        self.pad(END_TIME)

    # 01 ------------------------------------------------------------------
    def title_scene(self):
        self.mark("01"); self.pad(STARTS[0])
        badge, title_row, hook = self.title_card(
            "ML INTERVIEW 50   •   CLASSIFICATION METRICS", "2.",
            "Precision vs Recall",
            "Spam filter or cancer screen — which error hurts?")
        cards = []
        specs = [("SPAM FILTER", "a false alarm buries\nreal mail", BLUE),
                 ("CANCER SCREEN", "a miss can cost\na life", ORANGE)]
        for j, (t, n, c) in enumerate(specs):
            x = -3.1 + 6.2 * j
            card = panel(5.4, 2.35).move_to([x, -0.85, 0])
            tt = txt(t, size=29, color=c, weight=BOLD); tt.move_to([x, -0.32, 0])
            nn = txt(n, size=27, color=MUTED); nn.move_to([x, -1.22, 0])
            g = VGroup(card, tt, nn); cards.append(g)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.18) for c in cards],
                              lag_ratio=0.3, run_time=1.2))
        self.say("Which error hurts more? That sets the threshold.")
        self.pad(STARTS[1] - 0.7)
        self.clear(badge, title_row, hook, *cards)

    # 02 ------------------------------------------------------------------
    def intuition_scene(self):
        self.mark("02")
        head = header("THE INTUITION", "Two different questions")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [("PRECISION", BLUE,
                  "“When the model says positive,\nhow often is it right?”",
                  "trust in a positive call"),
                 ("RECALL", ORANGE,
                  "“Of all the real positives,\nhow many did we catch?”",
                  "coverage of the real cases")]
        for j, (t, c, q, n) in enumerate(specs):
            x = -3.1 + 6.2 * j
            card = panel(5.6, 3.15).move_to([x, -0.25, 0])
            tt = txt(t, size=34, color=c, weight=BOLD); tt.move_to([x, 0.82, 0])
            qq = txt(q, size=26); qq.move_to([x, -0.18, 0])
            nn = txt(n, size=24, color=MUTED); nn.move_to([x, -1.28, 0])
            g = VGroup(card, tt, qq, nn); cards.append(g)
            self.play(FadeIn(g, shift=UP * 0.18), run_time=0.75)
            self.wait(1.4)
        self.say("Precision: trust a positive. Recall: catch them all.")
        self.pad(STARTS[2] - 0.7)
        self.clear(head, *cards)

    # 03-06 ---------------------------------------------------------------
    def plot_scene(self):
        head = header("THE THRESHOLD", "One line, two errors trading places")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.mark("03")
        healthy = bell(0.31, 0.22, BLUE)
        sick = bell(0.68, 0.21, ORANGE)
        axis = Line([sx(0) - 0.25, BASE, 0], [sx(1) + 0.25, BASE, 0],
                    color=PANEL_EDGE, stroke_width=3)
        axis_lab = txt("model score →", size=22, color=MUTED, font=MONO)
        axis_lab.move_to([-5.45, BASE - 0.42, 0])
        h_lab = txt("100 healthy", size=26, color=BLUE, weight=BOLD)
        h_lab.move_to([sx(0.20), 1.28, 0])
        s_lab = txt("100 sick", size=26, color=ORANGE, weight=BOLD)
        s_lab.move_to([sx(0.81), 1.28, 0])
        note = txt("illustrative", size=19, color=MUTED, font=MONO)
        note.move_to([-5.85, 1.95, 0])
        self.play(Create(axis), FadeIn(axis_lab), run_time=0.7)
        self.play(FadeIn(healthy, shift=UP * 0.15), FadeIn(h_lab), run_time=0.9)
        self.play(FadeIn(sick, shift=UP * 0.15), FadeIn(s_lab), FadeIn(note),
                  run_time=0.9)
        self.say("100 sick, 100 healthy — scores overlap in the middle.")
        # right panel shell
        rpanel = panel(5.35, 4.35).move_to([3.62, -0.32, 0])
        rtitle = txt("at this threshold", size=24, color=YELLOW, weight=BOLD,
                     font=MONO)
        rtitle.move_to([3.62, 1.55, 0])
        self.play(FadeIn(rpanel), FadeIn(rtitle), run_time=0.6)
        self.pad(STARTS[3] - 0.2)

        # threshold line + state widgets, built per state
        def build_state(name):
            score, tp, fp, fn, tn = STATES[name]
            prec = round(100 * tp / (tp + fp)); rec = round(100 * tp / (tp + fn))
            line = DashedLine([sx(score), BASE - 0.15, 0], [sx(score), 1.72, 0],
                              color=YELLOW, stroke_width=4, dash_length=0.14)
            tlab = txt("threshold", size=22, color=YELLOW, weight=BOLD, font=MONO)
            tlab.move_to([sx(score), 1.92, 0])
            if tlab.get_right()[0] > 0.85: tlab.shift(LEFT * (tlab.get_right()[0] - 0.85))
            if tlab.get_left()[0] < -6.45: tlab.shift(RIGHT * (-6.45 - tlab.get_left()[0]))
            pred = txt("predict + →", size=21, color=GREEN, weight=BOLD, font=MONO)
            pred.move_to([min(sx(score) + 0.95, -0.35), BASE - 0.42, 0])
            chips = VGroup(
                count_chip("TP caught", tp, GREEN),
                count_chip("FP alarm", fp, RED),
                count_chip("FN missed", fn, YELLOW),
            ).arrange(RIGHT, buff=0.18)
            chips.move_to([3.62, 0.72, 0])
            tn_lab = txt(f"TN correct rejections: {tn}", size=22, color=MUTED,
                         font=MONO)
            tn_lab.move_to([3.62, -0.08, 0])
            bars = VGroup(metric_bar("PRECISION", prec, BLUE, -0.78),
                          metric_bar("RECALL", rec, ORANGE, -1.52))
            return VGroup(line, tlab, pred, chips, tn_lab, bars)

        # 04 mid
        self.mark("04")
        cur = build_state("mid")
        self.play(FadeIn(cur[0]), FadeIn(cur[1]), FadeIn(cur[2]), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in cur[3]],
                              lag_ratio=0.2, run_time=1.0), FadeIn(cur[4]))
        self.say("Middle: TP 80, FP 20, FN 20.")
        self.play(FadeIn(cur[5], shift=UP * 0.12), run_time=0.8)
        self.say("Precision 80% and recall 80% — balanced, for now.")
        self.pad(STARTS[4] - 0.2)

        # 05 low: sweep left
        self.mark("05")
        nxt = build_state("low")
        self.say("Slide left: catch almost every sick patient…")
        self.play(FadeTransform(cur, nxt), run_time=2.2)
        cur = nxt
        self.say("Recall 95% — but 60 false alarms: precision 61%.")
        self.pad(STARTS[5] - 0.2)

        # 06 high: sweep right across
        self.mark("06")
        nxt = build_state("high")
        self.say("Slide right: almost no false alarms…")
        self.play(FadeTransform(cur, nxt), run_time=2.6)
        cur = nxt
        self.say("Precision 91% — but half the sick missed: recall 50%.")
        self.pad(STARTS[6] - 0.7)
        self.clear(head, healthy, sick, axis, axis_lab, h_lab, s_lab, note,
                   rpanel, rtitle, cur)

    # 07 ------------------------------------------------------------------
    def formula_scene(self):
        self.mark("07")
        head = header("THE FORMULAS", "Same numerator, different denominator")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [("PRECISION", BLUE, "P = TP / (TP + FP)",
                  "of everything flagged,\nhow much was real"),
                 ("RECALL", ORANGE, "R = TP / (TP + FN)",
                  "of everything real,\nhow much we flagged")]
        for j, (t, c, f, n) in enumerate(specs):
            x = -3.1 + 6.2 * j
            card = panel(5.6, 3.0).move_to([x, 0.05, 0])
            tt = txt(t, size=30, color=c, weight=BOLD); tt.move_to([x, 1.05, 0])
            ff = txt(f, size=37, weight=BOLD, font=MONO); ff.move_to([x, 0.28, 0])
            nn = txt(n, size=25, color=MUTED); nn.move_to([x, -0.72, 0])
            g = VGroup(card, tt, ff, nn); cards.append(g)
            self.play(FadeIn(g, shift=UP * 0.18), run_time=0.75)
            self.wait(1.6)
        warn = txt("Lowering the threshold buys recall with precision — and vice versa.",
                   size=28, color=YELLOW, weight=BOLD)
        if warn.width > 12.4: warn.scale_to_fit_width(12.4)
        warn.move_to([0, -2.05, 0])
        self.play(FadeIn(warn, shift=UP * 0.12), run_time=0.6)
        self.say("P = TP/(TP+FP).   R = TP/(TP+FN).")
        self.pad(STARTS[7] - 0.7)
        self.clear(head, *cards, warn)

    # 08 ------------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE TRAP", "Perfect recall, useless model")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        big = txt("predict EVERYONE positive", size=38, color=RED, weight=BOLD,
                  font=MONO)
        big.move_to([0, 1.15, 0])
        self.play(FadeIn(big, shift=UP * 0.15), run_time=0.7)
        self.say("Flag everyone: recall is a perfect 100%.")
        # stacked bar: 10 sick vs 990 healthy out of 1000
        bar_y = -0.15; x0, total_w = -5.6, 11.2
        sick_w = total_w * 10 / 1000
        sick_seg = Rectangle(width=max(sick_w, 0.09), height=0.85,
                             stroke_width=0, fill_color=GREEN, fill_opacity=0.95)
        sick_seg.move_to([x0 + sick_w / 2, bar_y, 0])
        heal_seg = Rectangle(width=total_w - sick_w, height=0.85,
                             stroke_width=0, fill_color=RED, fill_opacity=0.55)
        heal_seg.move_to([x0 + sick_w + (total_w - sick_w) / 2, bar_y, 0])
        frame = SurroundingRectangle(VGroup(sick_seg, heal_seg), color=PANEL_EDGE,
                                     buff=0.0, stroke_width=2)
        lab1 = txt("10 sick ✓", size=24, color=GREEN, weight=BOLD, font=MONO)
        lab1.move_to([x0 + 0.75, bar_y + 0.85, 0])
        lab2 = txt("990 healthy, all falsely flagged", size=26, color=RED,
                   weight=BOLD)
        lab2.move_to([0.4, bar_y, 0])
        self.play(FadeIn(heal_seg), FadeIn(sick_seg), Create(frame), run_time=0.9)
        self.play(FadeIn(lab1), FadeIn(lab2), run_time=0.6)
        math_line = txt("precision = 10 / 1000 = 1%      recall = 10 / 10 = 100%",
                        size=31, weight=BOLD, font=MONO)
        if math_line.width > 12.4: math_line.scale_to_fit_width(12.4)
        math_line.move_to([0, -1.55, 0])
        self.play(FadeIn(math_line, shift=UP * 0.12), run_time=0.7)
        self.say("But precision collapses to 1%. Rare positives bite.")
        self.pad(STARTS[8] - 0.7)
        self.clear(head, big, sick_seg, heal_seg, frame, lab1, lab2, math_line)

    # 09 ------------------------------------------------------------------
    def f1_scene(self):
        self.mark("09")
        head = header("ONE NUMBER?", "F1: the harmonic mean")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("F1 = 2 · P · R / (P + R)", size=44, color=YELLOW,
                      weight=BOLD, font=MONO)
        formula.move_to([0, 1.25, 0])
        self.play(FadeIn(formula, shift=UP * 0.15), run_time=0.7)
        self.say("F1 is the harmonic mean of precision and recall.")
        # F1 at the three thresholds: low 74.5%, mid 80%, high 64.5% (rounded)
        rows = [("threshold low    P 61%  R 95%", 75, BLUE),
                ("threshold mid    P 80%  R 80%", 80, GREEN),
                ("threshold high   P 91%  R 50%", 65, ORANGE)]
        groups = []
        for j, (lab, f1, c) in enumerate(rows):
            y = 0.25 - 0.95 * j
            lt = txt(lab, size=26, font=MONO); lt.move_to([-3.55, y, 0])
            lt.shift(RIGHT * (lt.width / 2) - RIGHT * 2.6)
            lt.move_to([-6.15 + lt.width / 2, y, 0])
            track = RoundedRectangle(corner_radius=0.09, width=3.4, height=0.44,
                                     stroke_color=PANEL_EDGE, stroke_width=2,
                                     fill_color="#0E1528", fill_opacity=1)
            track.move_to([2.75, y, 0])
            fill = RoundedRectangle(corner_radius=0.09, width=3.4 * f1 / 100,
                                    height=0.44, stroke_width=0, fill_color=c,
                                    fill_opacity=0.9)
            fill.move_to([2.75 - 1.7 + 1.7 * f1 / 100, y, 0])
            vt = txt(f"F1 {f1}%", size=28, color=c, weight=BOLD, font=MONO)
            vt.move_to([5.55, y, 0])
            g = VGroup(lt, track, fill, vt); groups.append(g)
            self.play(FadeIn(g, shift=RIGHT * 0.15), run_time=0.7)
            self.wait(0.8)
        note = txt("The low side drags F1 down — lopsided cannot hide.",
                   size=28, color=MUTED)
        note.move_to([0, -2.45, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("Here F1 peaks in the middle: 80%.")
        self.pad(STARTS[9] - 0.7)
        self.clear(head, formula, *groups, note)

    # 10 ------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Choose by the cost of each error")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        rows = [("Miss is costly  →  favour recall", ORANGE,
                 "cancer screen: lower the threshold"),
                ("False alarm is costly  →  favour precision", BLUE,
                 "spam filter: raise the threshold"),
                ("Always report both numbers", GREEN,
                 "one metric alone can be gamed")]
        groups = []
        for j, (t, c, n) in enumerate(rows):
            y = 0.95 - 1.12 * j
            card = panel(10.6, 0.98).move_to([0, y, 0])
            tt = txt(t, size=29, color=c, weight=BOLD)
            tt.move_to([-5.0 + tt.width / 2, y + 0.17, 0])
            nn = txt(n, size=24, color=MUTED)
            nn.move_to([-5.0 + nn.width / 2, y - 0.26, 0])
            g = VGroup(card, tt, nn); groups.append(g)
            self.play(FadeIn(g, shift=UP * 0.15), run_time=0.7)
            self.wait(1.1)
        self.say("Ask which error costs more — then set the threshold.")
        nxt = txt("Next in ML Interview 50:  What is overfitting?",
                  size=29, color=YELLOW, weight=BOLD)
        nxt.move_to([0, -2.55, 0])
        self.play(FadeIn(nxt, shift=UP * 0.12), run_time=0.6)
        self.pad(END_TIME - 1.0)
        self.clear(head, *groups, nxt, run_time=0.9)
