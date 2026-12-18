"""
ML Interview 50, #11: Cross-Validation (K-Fold, Stratified, Time-Series).

Render a draft (720p) from the folder containing this file:
    manim -qm 11-cross-validation.py CrossValidationVideo
Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 11-cross-validation.py CrossValidationVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is shown
as on-screen captions. The voiced final muxes the generic synthetic
(Kokoro af_heart, speed 1.0) narration segments in the manifest onto this
render. That voice is not Megan's voice and not a clone of it.

Accuracy notes: the five fold scores shown (0.91, 0.88, 0.90, 0.84, 0.89)
have mean 0.884 and population std 0.024 (numpy/sklearn .std() default,
ddof=0); both are computed in code below, not typed freehand. Stratified
folds preserve the overall class ratio approximately (exactly here: each
fold shows 2 of 20 positive = 10%). Time-series split trains only on the
past and validates on the next block (expanding window).
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Rectangle, RoundedRectangle,
    Scene, SurroundingRectangle, Text, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# Segment durations (s), tuned to the Kokoro segment lengths + a short beat.
SEG = [9.4, 11.45, 11.17, 11.56, 10.26, 11.13, 10.62, 9.87, 10.81, 10.69]

SCORES = [0.91, 0.88, 0.90, 0.84, 0.89]
MEAN = sum(SCORES) / len(SCORES)
STD = math.sqrt(sum((s - MEAN) ** 2 for s in SCORES) / len(SCORES))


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


def block(x, y, w=1.72, h=0.62, color=BLUE, label=None, size=22):
    r = RoundedRectangle(corner_radius=0.09, width=w, height=h,
                         stroke_color=color, stroke_width=2.5,
                         fill_color=color, fill_opacity=0.30)
    r.move_to([x, y, 0])
    if label is None:
        return VGroup(r)
    t = txt(label, size=size, weight=BOLD, font=MONO)
    if t.width > w - 0.1:
        t.scale_to_fit_width(w - 0.1)
    t.move_to(r.get_center())
    return VGroup(r, t)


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



class CrossValidationVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()
        self.rotate_scene()
        self.scores_scene()
        self.stratified_scene()
        self.timeseries_scene()
        self.preprocess_scene()
        self.nested_scene()
        self.grouped_scene()
        self.code_scene()
        self.recap_scene()

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge, title_row, hook = self.title_card(
            "ML INTERVIEW 50   •   EVALUATION & STATISTICS", "11.",
            "Cross-Validation",
            "K-fold, stratified, time-series — is 91% skill, or luck?")
        # One row of 5 folds; the orange validation block rotates across.
        xs = [-3.9 + 1.95 * i for i in range(5)]

        cur = VGroup(*[block(x, -0.55, color=BLUE, label="train") for x in xs])
        overlay = block(xs[0], -0.55, color=ORANGE, label="validate")
        overlay[0].set_fill(ORANGE, opacity=0.95)
        lab = txt("one split can flatter you — test on every slice",
                  size=27, color=MUTED)
        lab.move_to([0, -1.65, 0])
        big = chip("91% ?", YELLOW, w=2.1, h=0.78, size=36)
        big.move_to([0, 0.35, 0])
        self.play(FadeIn(big, shift=UP * 0.15), run_time=0.6)
        self.play(FadeIn(cur, shift=UP * 0.15), FadeIn(overlay), FadeIn(lab), run_time=0.7)
        self.say("91% on one split — good model, or just lucky?")
        for v in (1, 2, 3, 4):
            self.play(overlay.animate.move_to([xs[v], -0.55, 0]), run_time=0.85)
            self.wait(0.35)
        self.say("Cross-validation tests on several different slices.")
        self.finish(1)
        self.clear(badge, title_row, hook, cur, overlay, lab, big)

    # -- 02 rotation mechanism ----------------------------------------------
    def rotate_scene(self):
        self.mark("02")
        head = header("THE MECHANISM", "K-fold: every fold validates once")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        xs = [-3.85 + 1.78 * i for i in range(5)]
        rows = []
        for r in range(5):
            y = 1.55 - 0.82 * r
            g = VGroup()
            rl = txt(f"round {r + 1}", size=22, color=MUTED, font=MONO)
            rl.move_to([-5.55, y, 0])
            g.add(rl)
            for c, x in enumerate(xs):
                if c == r:
                    g.add(block(x, y, w=1.66, h=0.60, color=ORANGE,
                                label="validate", size=20))
                else:
                    g.add(block(x, y, w=1.66, h=0.60, color=BLUE,
                                label="train", size=20))
            sc = txt(f"score {SCORES[r]:.2f}", size=22, color=ORANGE,
                     weight=BOLD, font=MONO)
            sc.move_to([5.62, y, 0])
            g.add(sc)
            rows.append(g)
        legend = VGroup(
            block(-3.4, -2.62, w=0.55, h=0.34, color=BLUE),
            txt("train on 4 folds", size=23, color=BLUE),
            block(0.35, -2.62, w=0.55, h=0.34, color=ORANGE),
            txt("validate on 1", size=23, color=ORANGE),
        )
        legend[1].next_to(legend[0], RIGHT, buff=0.18)
        legend[3].next_to(legend[2], RIGHT, buff=0.18)
        self.say("Split into K folds — here K = 5.")
        for r, g in enumerate(rows):
            self.play(FadeIn(g, shift=RIGHT * 0.25), run_time=0.85)
            if r == 0:
                self.say("Train on four, validate on the fifth.")
            if r == 2:
                self.say("Rotate: each fold validates exactly once.")
            self.wait(0.55)
        self.play(FadeIn(legend), run_time=0.5)
        self.say("Every example is tested once — none is wasted.")
        self.finish(2)
        self.clear(head, legend, *rows)

    # -- 03 scores: mean + spread -------------------------------------------
    def scores_scene(self):
        self.mark("03")
        head = header("THE ESTIMATE", "Five scores: report mean and spread")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # Dot plot on a 0.80..0.95 axis.
        x0, x1, y = -4.9, 4.9, 0.05

        def sx(v):
            return x0 + (v - 0.80) / 0.15 * (x1 - x0)

        axis = Line([x0, y, 0], [x1, y, 0], color=PANEL_EDGE, stroke_width=3)
        ticks = VGroup()
        for v in (0.80, 0.85, 0.90, 0.95):
            t = txt(f"{v:.2f}", size=21, color=MUTED, font=MONO)
            t.move_to([sx(v), y - 0.42, 0])
            ticks.add(t, Line([sx(v), y - 0.12, 0], [sx(v), y + 0.12, 0],
                              color=PANEL_EDGE, stroke_width=2))
        axlab = txt("validation score →", size=23, color=MUTED)
        axlab.move_to([0, y - 0.95, 0])
        self.play(FadeIn(axis), FadeIn(ticks), FadeIn(axlab), run_time=0.6)
        dots = VGroup()
        label_h = [1.92, 0.95, 1.55, 0.95, 1.25]
        for i, s in enumerate(SCORES):
            d = Dot([sx(s), y + 0.55, 0], radius=0.14, color=ORANGE)
            lab = txt(f"{s:.2f}", size=22, color=ORANGE, weight=BOLD, font=MONO)
            lab.move_to([sx(s), y + label_h[i], 0])
            g = VGroup(d, lab)
            dots.add(g)
            self.play(FadeIn(g, shift=DOWN * 0.15), run_time=0.55)
            if i == 0:
                self.say("Five rounds give five scores, not one.")
        # Mean line + ±1 std band.
        band = Rectangle(width=sx(MEAN + STD) - sx(MEAN - STD), height=1.75,
                         stroke_width=0, fill_color=GREEN, fill_opacity=0.14)
        band.move_to([sx(MEAN), y + 0.72, 0])
        mline = DashedLine([sx(MEAN), y - 0.15, 0], [sx(MEAN), y + 1.55, 0],
                           color=GREEN, stroke_width=4, dash_length=0.11)
        mlab = txt(f"mean = {MEAN:.3f}", size=27, color=GREEN, weight=BOLD,
                   font=MONO)
        mlab.move_to([sx(MEAN) - 1.55, y + 1.95, 0])
        self.play(FadeIn(band), Create(mline), FadeIn(mlab), run_time=0.8)
        self.say(f"Mean {MEAN:.3f} — but look at the spread around it.")
        chips = VGroup(
            chip(f"mean {MEAN:.3f}", GREEN, w=2.5, h=0.66, size=27),
            chip(f"std {STD:.3f}", YELLOW, w=2.3, h=0.66, size=27),
            chip("range 0.84–0.91", ORANGE, w=3.1, h=0.66, size=27),
        ).arrange(RIGHT, buff=0.35).move_to([0, -2.35, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.25, run_time=1.0))
        self.say("A wide spread means a noisy estimate, not an exact truth.")
        self.finish(3)
        self.clear(head, axis, ticks, axlab, dots, band, mline, mlab, chips)

    # -- 04 stratified --------------------------------------------------------
    def stratified_scene(self):
        self.mark("04")
        head = header("STRATIFIED K-FOLD", "Keep the class ratio in every fold")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # Overall ratio bar: 90% negative (blue) / 10% positive (orange).
        bar_y = 1.52
        neg = Rectangle(width=8.1, height=0.55, stroke_width=0,
                        fill_color=BLUE, fill_opacity=0.55)
        neg.move_to([-4.5 + 8.1 / 2, bar_y, 0])
        pos = Rectangle(width=0.9, height=0.55, stroke_width=0,
                        fill_color=ORANGE, fill_opacity=0.9)
        pos.move_to([3.6 + 0.45, bar_y, 0])
        blab = txt("all data:  90% negative   ·   10% positive", size=25,
                   weight=BOLD, font=MONO)
        blab.move_to([0, bar_y + 0.62, 0])
        self.play(FadeIn(blab), FadeIn(neg), FadeIn(pos), run_time=0.7)
        self.say("Suppose only 10% of cases are positive.")
        # Five folds, each 20 dots with exactly 2 orange.
        fold_groups = []
        for r in range(5):
            y = 0.72 - 0.68 * r
            g = VGroup()
            fl = txt(f"fold {r + 1}", size=22, color=MUTED, font=MONO)
            fl.move_to([-5.35, y, 0])
            g.add(fl)
            orange_at = {2 + 3 * r, 11 + 2 * r}
            for i in range(20):
                d = Dot([-4.35 + 0.42 * i, y, 0], radius=0.115,
                        color=ORANGE if i in orange_at else BLUE)
                g.add(d)
            ratio = txt("10% positive", size=22, color=ORANGE,
                        weight=BOLD, font=MONO)
            ratio.move_to([5.25, y, 0])
            g.add(ratio)
            fold_groups.append(g)
        for r, g in enumerate(fold_groups):
            self.play(FadeIn(g, shift=RIGHT * 0.2), run_time=0.6)
            if r == 1:
                self.say("Stratified: each fold mirrors the 90 / 10 ratio.")
            self.wait(0.3)
        note = txt("a careless random fold could hold almost no positives",
                   size=25, color=YELLOW, weight=BOLD)
        note.move_to([0, -2.68, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.5)
        self.say("No fold starves for positives — scores stay comparable.")
        self.finish(4)
        self.clear(head, blab, neg, pos, note, *fold_groups)

    # -- 05 time series -------------------------------------------------------
    def timeseries_scene(self):
        self.mark("05")
        head = header("TIME-SERIES SPLIT", "Train on the past, test on the future")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        xs = [-4.55 + 1.52 * i for i in range(7)]
        rows = []
        for r in range(4):
            y = 1.45 - 0.88 * r
            g = VGroup()
            rl = txt(f"split {r + 1}", size=22, color=MUTED, font=MONO)
            rl.move_to([-6.05, y, 0])
            g.add(rl)
            for c, x in enumerate(xs):
                if c < 3 + r:
                    g.add(block(x, y, w=1.38, h=0.62, color=BLUE,
                                label="train", size=19))
                elif c == 3 + r:
                    g.add(block(x, y, w=1.38, h=0.62, color=ORANGE,
                                label="validate", size=17))
                else:
                    g.add(block(x, y, w=1.38, h=0.62, color=MUTED,
                                label="future", size=19))
            rows.append(g)
        arrow = Arrow([-4.55, -2.15, 0], [4.55, -2.15, 0], color=YELLOW,
                      stroke_width=4, buff=0)
        alab = txt("time →", size=24, color=YELLOW, weight=BOLD, font=MONO)
        alab.move_to([0, -2.55, 0])
        self.say("Ordered data? Never shuffle time away.")
        for r, g in enumerate(rows):
            self.play(FadeIn(g, shift=RIGHT * 0.2), run_time=0.8)
            if r == 0:
                self.say("Train on the past, validate on the next chunk.")
            if r == 2:
                self.say("Then expand the training window forward.")
            self.wait(0.45)
        self.play(Create(arrow), FadeIn(alab), run_time=0.6)
        self.say("Training on the future leaks tomorrow's information.")
        self.finish(5)
        self.clear(head, arrow, alab, *rows)

    # -- 06 trap: preprocessing ----------------------------------------------
    def preprocess_scene(self):
        self.mark("06")
        head = header("THE TRAP", "Preprocessing must live inside the fold")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)

        def side(cx, title, color, steps, verdict):
            card = panel(5.85, 4.15).move_to([cx, -0.05, 0])
            t = txt(title, size=28, color=color, weight=BOLD)
            t.move_to([cx, 1.55, 0])
            g = VGroup(card, t)
            y = 0.85
            for s, c in steps:
                b = block(cx, y, w=4.7, h=0.62, color=c, label=s, size=22)
                g.add(b)
                y -= 0.92
            v = txt(verdict, size=24, color=color, weight=BOLD)
            v.move_to([cx, -1.72, 0])
            g.add(v)
            return g

        wrong = side(-3.15, "✗  fit scaler on ALL data first", RED,
                     [("scaler.fit(all X)", RED),
                      ("then split into folds", MUTED),
                      ("validate", ORANGE)],
                     "validation stats leaked in")
        right = side(3.15, "✓  Pipeline inside each fold", GREEN,
                     [("split into folds", MUTED),
                      ("scaler.fit(train folds)", GREEN),
                      ("validate", ORANGE)],
                     "refit cleanly every round")
        self.play(FadeIn(wrong, shift=UP * 0.15), run_time=0.8)
        self.say("Trap: fit the scaler on everything, then split.")
        self.wait(2.6)
        self.play(FadeIn(right, shift=UP * 0.15), run_time=0.8)
        self.say("Fix: a Pipeline refits preprocessing inside each fold.")
        self.finish(6)
        self.clear(head, wrong, right)

    # -- 07 nested CV ---------------------------------------------------------
    def nested_scene(self):
        self.mark("07")
        head = header("TUNING TRAP", "Nested CV: tune inside, judge outside")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        outer = panel(8.6, 3.9).move_to([-1.55, -0.15, 0])
        olab = txt("OUTER loop — honest evaluation", size=26, color=GREEN,
                   weight=BOLD, font=MONO)
        olab.move_to([-1.55, 1.42, 0])
        inner = RoundedRectangle(corner_radius=0.16, width=6.4, height=2.15,
                                 stroke_color=YELLOW, stroke_width=2.5,
                                 fill_color=YELLOW, fill_opacity=0.07)
        inner.move_to([-1.55, -0.35, 0])
        ilab = txt("INNER loop — tune hyperparameters", size=22, color=YELLOW,
                   weight=BOLD, font=MONO)
        ilab.move_to([-1.55, 0.32, 0])
        cells = VGroup()
        for i in range(4):
            cells.add(block(-3.85 + 1.55 * i, -0.85, w=1.38, h=0.58,
                            color=YELLOW, label=f"try {i + 1}", size=19))
        self.play(FadeIn(outer), FadeIn(olab), run_time=0.7)
        self.say("Picking the best score you tuned on is optimistic.")
        self.play(FadeIn(inner), FadeIn(ilab),
                  LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in cells],
                              lag_ratio=0.2, run_time=0.9))
        self.say("Inner loop tunes; outer loop judges the whole procedure.")
        side = VGroup(
            chip("tune ≠ evaluate", RED, w=3.0, h=0.7, size=26),
            txt("or keep a held-out\ntest set untouched", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.35).move_to([4.85, -0.15, 0])
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.6)
        self.say("Never report the same scores you optimized against.")
        self.finish(7)
        self.clear(head, outer, olab, inner, ilab, cells, side)

    # -- 08 grouped -----------------------------------------------------------
    def grouped_scene(self):
        self.mark("08")
        head = header("GROUPED DATA", "Same patient on both sides? Score lies")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)

        def side(cx, title, color, train_labels, val_labels, verdict):
            card = panel(5.85, 4.15).move_to([cx, -0.05, 0])
            t = txt(title, size=26, color=color, weight=BOLD)
            if t.width > 5.35:
                t.scale_to_fit_width(5.35)
            t.move_to([cx, 1.55, 0])
            g = VGroup(card, t)
            for j, (lab, labels, c) in enumerate(
                    [("train", train_labels, BLUE),
                     ("validate", val_labels, ORANGE)]):
                y = 0.72 - 1.25 * j
                lt = txt(lab, size=20, color=c, weight=BOLD, font=MONO)
                lt.move_to([cx - 2.02, y, 0])
                g.add(lt)
                for i, s in enumerate(labels):
                    g.add(block(cx - 0.62 + 1.28 * i, y, w=1.14, h=0.58,
                                color=c, label=s, size=19))
            v = txt(verdict, size=23, color=color, weight=BOLD)
            v.move_to([cx, -1.72, 0])
            g.add(v)
            return g

        wrong = side(-3.15, "✗  random folds split patients", RED,
                     ["A·v1", "B·v1", "C·v1"], ["A·v2", "B·v2", "D·v1"],
                     "model has seen patient A already")
        right = side(3.15, "✓  GroupKFold: patients stay whole", GREEN,
                     ["A·v1", "A·v2", "B·v1"], ["C·v1", "D·v1", "E·v1"],
                     "validate on unseen patients")
        self.play(FadeIn(wrong, shift=UP * 0.15), run_time=0.8)
        self.say("Rows from one patient in train and validation inflate it.")
        self.wait(2.6)
        self.play(FadeIn(right, shift=UP * 0.15), run_time=0.8)
        self.say("Group K-fold keeps each patient in a single fold.")
        self.finish(8)
        self.clear(head, wrong, right)

    # -- 09 code --------------------------------------------------------------
    def code_scene(self):
        self.mark("09")
        head = header("IN SKLEARN", "Pipeline + splitter + cross_val_score")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        card = panel(11.9, 4.35).move_to([0, -0.12, 0])
        lines = [
            ("from sklearn.pipeline import Pipeline", MUTED),
            ("from sklearn.preprocessing import StandardScaler", MUTED),
            ("from sklearn.linear_model import LogisticRegression", MUTED),
            ("from sklearn.model_selection import cross_val_score, StratifiedKFold", MUTED),
            ('pipe = Pipeline([("scale", StandardScaler()),', INK),
            ('                 ("clf", LogisticRegression(max_iter=1000))])', INK),
            ("cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)", YELLOW),
            ('scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")', GREEN),
            ("print(scores.mean(), scores.std())   # 0.884  0.024", ORANGE),
        ]
        code = VGroup()
        for s, c in lines:
            t = txt(s, size=21, color=c, font=MONO)
            code.add(t)
        code.arrange(DOWN, buff=0.17, aligned_edge=LEFT)
        if code.width > 11.3:
            code.scale_to_fit_width(11.3)
        if code.height > 3.95:
            code.scale_to_fit_height(3.95)
        code.move_to(card.get_center())
        self.play(FadeIn(card), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(l, shift=RIGHT * 0.12) for l in code],
                              lag_ratio=0.12, run_time=1.6))
        self.say("A pipeline, a stratified splitter, cross-val-score.")
        swap = VGroup(
            chip("TimeSeriesSplit", BLUE, w=2.9, h=0.62, size=23),
            chip("GroupKFold", ORANGE, w=2.4, h=0.62, size=23),
            txt("← swap the splitter", size=23, color=MUTED),
        ).arrange(RIGHT, buff=0.3).move_to([0, -2.62, 0])
        self.play(FadeIn(swap, shift=UP * 0.12), run_time=0.6)
        self.say("Swap the splitter for time-ordered or grouped rows.")
        self.finish(9)
        self.clear(head, card, code, swap)

    # -- 10 recap -------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Rotate, average, match the splitter")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · ROTATE", "each fold validates\nonce (K = 5 or 10)", BLUE),
            ("2 · AVERAGE", "mean ± spread,\nnot one lucky split", GREEN),
            ("3 · MATCH", "stratified · time ·\ngrouped — fit the data", YELLOW),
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
        self.say("Rotate, average, match the splitter, pipeline inside.")
        self.wait(2.8)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Repeated patient visits over time — which splitter do you choose, and why?",
                size=26, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: patient visits over time — which splitter?")
        end = txt("Cross-Validation — 11 / 50", size=24, color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.9)
        self.wait(0.4)
