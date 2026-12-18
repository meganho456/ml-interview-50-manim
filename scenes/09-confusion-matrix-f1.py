"""
ML Interview 50, #9: Confusion Matrix, Accuracy & F1.

Render a draft (720p) from the folder containing this file:
    manim -qm 09-confusion-matrix-f1.py ConfusionMatrixF1Video
Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 09-confusion-matrix-f1.py ConfusionMatrixF1Video

No LaTeX and no voiceover/TTS in the scene itself: English narration is shown
as on-screen captions. The voiced final muxes the generic synthetic
(Kokoro af_heart, speed 1.0) narration segments in the manifest onto this
render. That voice is not Megan's voice and not a clone of it.

Accuracy notes (all arithmetic verified):
  Main example, 200 cases (50 actual positive, 150 actual negative):
  TP=40, FN=10, FP=15, TN=135.
  Accuracy  = (TP+TN)/200 = 175/200 = 0.875.
  Precision = TP/(TP+FP)  = 40/55   = 0.7272... ~ 0.73.
  Recall    = TP/(TP+FN)  = 40/50   = 0.80.
  F1 = 2PR/(P+R) = 2TP/(2TP+FP+FN) = 80/105 = 0.7619... ~ 0.76.
  Streaming batches (TP,FN,FP,TN): (12,3,4,41) + (14,3,5,38) + (14,4,6,56)
  = (40,10,15,135); batch sizes 60+60+80 = 200.
  Harmonic-mean example: P=1.0, R=0.1 -> F1 = 2*0.1/1.1 = 0.1818 ~ 0.18,
  while the arithmetic mean is 0.55.
  Minority trap: 1,000 cases, 10 positive (1%), predict all negative ->
  TP=0, FN=10, FP=0, TN=990, accuracy 990/1000 = 99%, recall 0
  (precision undefined, 0/0; F1 = 0 under the usual zero-division rule).
  F1 ignores TN: raising TN 135 -> 10,000 with TP/FP/FN fixed leaves
  F1 = 0.76 unchanged (accuracy would rise to 10040/10065 ~ 99.8%).
  sklearn confusion_matrix layout for labels [0, 1] is [[TN, FP], [FN, TP]]
  = [[135, 15], [10, 40]] here.
"""
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Create, DashedLine, Dot, FadeIn, FadeOut,
    FadeTransform, LaggedStart, Line, RoundedRectangle, Scene,
    SurroundingRectangle, Text, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# Segment durations (s), tuned to the Kokoro segment lengths + a short beat.
SEG = [10.1, 11.1, 16.2, 9.5, 8.9, 9.7, 12.7, 17.5, 10.9, 13.2]

TP, FN, FP, TN = 40, 10, 15, 135
BATCHES = [(12, 3, 4, 41), (26, 6, 9, 79), (40, 10, 15, 135)]  # cumulative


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


# Matrix geometry: columns = predicted +/-, rows = actual +/-.
COL_X = [-4.55, -2.05]
ROW_Y = [0.95, -0.85]
CELL_W, CELL_H = 2.35, 1.65
CELLS = {  # key: (col, row, color, descriptor)
    "TP": (0, 0, GREEN, "caught it"),
    "FN": (1, 0, RED, "missed it"),
    "FP": (0, 1, ORANGE, "false alarm"),
    "TN": (1, 1, BLUE, "correctly cleared"),
}


def cell_center(key):
    c, r, _, _ = CELLS[key]
    return [COL_X[c], ROW_Y[r], 0]


def cell_box(key):
    _, _, color, desc = CELLS[key]
    box = RoundedRectangle(corner_radius=0.14, width=CELL_W, height=CELL_H,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.15)
    box.move_to(cell_center(key))
    name = txt(key, size=27, color=color, weight=BOLD, font=MONO)
    name.move_to([COL_X[CELLS[key][0]] - CELL_W / 2 + 0.42,
                  ROW_Y[CELLS[key][1]] + CELL_H / 2 - 0.30, 0])
    d = txt(desc, size=20, color=MUTED)
    d.move_to([COL_X[CELLS[key][0]], ROW_Y[CELLS[key][1]] - CELL_H / 2 + 0.27, 0])
    return VGroup(box, name, d)


def count_text(key, value):
    t = txt(str(value), size=52, weight=BOLD, font=MONO)
    t.move_to([COL_X[CELLS[key][0]], ROW_Y[CELLS[key][1]] + 0.02, 0])
    return t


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


class ConfusionMatrixF1Video(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()
        self.build_matrix()
        self.stream_scene()      # 02
        self.accuracy_scene()    # 03 (stream finishes, then accuracy)
        self.precision_scene()   # 04
        self.recall_scene()      # 05
        self.f1_scene()          # 06
        self.harmonic_scene()    # 07
        self.trap_scene()        # 08
        self.code_scene()        # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge, title_row, hook = self.title_card(
            "ML INTERVIEW 50   •   CLASSIFICATION METRICS", "9.",
            "Confusion Matrix, Accuracy & F1",
            "99% accurate — and it catches absolutely nothing?")
        # Mini all-negative matrix: TP=0 FN=10 / FP=0 TN=990.
        vals = [("TP", "0", GREEN), ("FN", "10", RED),
                ("FP", "0", ORANGE), ("TN", "990", BLUE)]
        mini = VGroup()
        for i, (name, v, color) in enumerate(vals):
            x = -4.35 + (i % 2) * 2.05
            y = -0.15 - (i // 2) * 1.45
            box = RoundedRectangle(corner_radius=0.13, width=1.9, height=1.3,
                                   stroke_color=color, stroke_width=3,
                                   fill_color=color, fill_opacity=0.15)
            box.move_to([x, y, 0])
            lab = txt(name, size=22, color=color, weight=BOLD, font=MONO)
            lab.move_to([x - 0.58, y + 0.42, 0])
            num = txt(v, size=40, weight=BOLD, font=MONO)
            num.move_to([x, y - 0.12, 0])
            mini.add(VGroup(box, lab, num))
        c1 = chip("accuracy = 99%", YELLOW, w=3.3, h=0.8, size=34)
        c1.move_to([3.1, 0.15, 0])
        c2 = chip("positives caught = 0 / 10", RED, w=4.3, h=0.8, size=32)
        c2.move_to([3.1, -1.05, 0])
        sub = txt("the mistakes are hiding in one cell", size=26, color=MUTED)
        sub.move_to([3.1, -1.95, 0])
        self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.12) for m in mini],
                              lag_ratio=0.18, run_time=1.1))
        self.play(FadeIn(c1, shift=UP * 0.15), run_time=0.6)
        self.play(FadeIn(c2, shift=UP * 0.15), FadeIn(sub), run_time=0.6)
        self.say("99% accurate, catches nothing — how?")
        self.wait(3.2)
        self.finish(1)
        self.clear(badge, title_row, hook, mini, c1, c2, sub)

    # -- shared matrix stage --------------------------------------------------
    def build_matrix(self):
        self.head = header("THE SETUP", "Rows: actual. Columns: predicted.")
        lpan = panel(6.6, 4.9).move_to([-3.3, -0.1, 0])
        rpan = panel(6.0, 4.9).move_to([3.55, -0.1, 0])
        col_lab = VGroup(
            txt("predicted +", size=24, color=YELLOW, weight=BOLD, font=MONO),
            txt("predicted −", size=24, color=MUTED, weight=BOLD, font=MONO),
        )
        col_lab[0].move_to([COL_X[0], 2.02, 0])
        col_lab[1].move_to([COL_X[1], 2.02, 0])
        row_lab = VGroup()
        for r, s in enumerate(("actual +", "actual −")):
            t = txt(s, size=22, color=MUTED, weight=BOLD, font=MONO)
            t.rotate(1.5708).move_to([-6.28, ROW_Y[r], 0])
            row_lab.add(t)
        self.cells = {k: cell_box(k) for k in CELLS}
        self.counts = {k: count_text(k, 0) for k in CELLS}
        self.total_lab = txt("cases so far: 0", size=24, color=MUTED, font=MONO)
        self.total_lab.move_to([-3.3, -2.18, 0])
        self.stage = VGroup(lpan, rpan, col_lab, row_lab,
                            *self.cells.values(), self.total_lab)
        self.rpan = rpan

    def stream_tokens(self, keys, run_time=1.6):
        """Dots fly from the incoming queue (right panel) into their cells."""
        starts = [[5.9, 1.85 - 0.32 * (i % 4), 0] for i in range(len(keys))]
        tokens = VGroup()
        for key, st in zip(keys, starts):
            color = CELLS[key][2]
            dot = Dot(st, radius=0.13, color=color)
            ring = Dot(st, radius=0.21, color=color, fill_opacity=0,
                       stroke_width=3)
            tokens.add(VGroup(ring, dot))
        self.play(FadeIn(tokens), run_time=0.4)
        anims = []
        for tok, key in zip(tokens, keys):
            anims.append(tok.animate.move_to(cell_center(key)).set_opacity(0))
        self.play(LaggedStart(*anims, lag_ratio=0.16, run_time=run_time))
        self.remove(tokens)

    def set_counts(self, values, total_text, run_time=0.7):
        new_counts = {k: count_text(k, v) for k, v in zip(
            ("TP", "FN", "FP", "TN"), values)}
        new_total = txt(total_text, size=24, color=MUTED, font=MONO)
        new_total.move_to([-3.3, -2.18, 0])
        self.play(
            *[FadeTransform(self.counts[k], new_counts[k]) for k in CELLS],
            FadeTransform(self.total_lab, new_total), run_time=run_time)
        self.counts = new_counts
        self.total_lab = new_total

    def right_card(self, lines, y=0.0):
        """lines: list of (text, size, color, bold, mono)."""
        group = VGroup()
        for s, size, color, bold, mono in lines:
            group.add(txt(s, size=size, color=color,
                          weight=BOLD if bold else None,
                          font=MONO if mono else SANS))
        group.arrange(DOWN, buff=0.30)
        if group.width > 5.5:
            group.scale_to_fit_width(5.5)
        group.move_to([3.55, y, 0])
        return group

    def highlights(self, keys, color=YELLOW):
        return VGroup(*[
            SurroundingRectangle(self.cells[k][0], color=color,
                                 stroke_width=5, buff=0.07,
                                 corner_radius=0.16) for k in keys])

    # -- 02 stream in ---------------------------------------------------------
    def stream_scene(self):
        self.mark("02")
        self.play(FadeIn(self.head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(self.stage), FadeIn(VGroup(*self.counts.values())),
                  run_time=0.7)
        queue = VGroup(
            txt("incoming cases →", size=25, color=YELLOW, weight=BOLD),
            txt("each case lands in exactly\none of the four cells",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.25).move_to([3.55, -0.9, 0])
        self.play(FadeIn(queue, shift=UP * 0.12), run_time=0.6)
        self.say("Rows: actual label. Columns: prediction.")
        self.stream_tokens(["TP", "TN", "FP", "TP", "TN", "FN", "TN", "TP"])
        self.set_counts(BATCHES[0], "cases so far: 60")
        self.say("Every case lands in exactly one cell.")
        self.wait(3.6)
        self.queue = queue
        self.finish(2)

    # -- 03 stream finishes + accuracy ----------------------------------------
    def accuracy_scene(self):
        self.mark("03")
        self.stream_tokens(["TN", "TP", "TN", "FP", "TN", "FN", "TP", "TN"])
        self.set_counts(BATCHES[1], "cases so far: 120")
        self.wait(1.8)
        self.stream_tokens(["TP", "TN", "FN", "TN", "FP", "TN", "TP", "TN"])
        self.set_counts(BATCHES[2], "200 cases · 50 actual + · 150 actual −")
        self.say("200 cases: TP 40, FN 10, FP 15, TN 135.")
        self.wait(1.6)
        head2 = header("ACCURACY", "The diagonal, over everything")
        self.play(FadeTransform(self.head, head2), FadeOut(self.queue),
                  run_time=0.6)
        self.head = head2
        hl = self.highlights(["TP", "TN"])
        card = self.right_card([
            ("accuracy = (TP + TN) / all", 31, YELLOW, True, True),
            ("= (40 + 135) / 200", 30, INK, False, True),
            ("= 175 / 200", 30, INK, False, True),
        ], y=0.75)
        big = chip("accuracy = 87.5%", GREEN, w=3.6, h=0.8, size=34)
        big.move_to([3.55, -1.15, 0])
        self.play(Create(hl), FadeIn(card, shift=UP * 0.12), run_time=0.9)
        self.say("Accuracy = correct diagonal / all cases = 87.5%.")
        self.play(FadeIn(big, shift=UP * 0.15), run_time=0.6)
        self.wait(2.6)
        self.hl = hl
        self.right = VGroup(card, big)
        self.finish(3)

    # -- 04 precision -----------------------------------------------------------
    def precision_scene(self):
        self.mark("04")
        head = header("PRECISION", "When it says positive, is it right?")
        hl = self.highlights(["TP", "FP"])
        card = self.right_card([
            ("precision = TP / (TP + FP)", 31, ORANGE, True, True),
            ("= 40 / (40 + 15) = 40 / 55", 29, INK, False, True),
            ("of 55 predicted +, 40 were real", 24, MUTED, False, False),
        ], y=0.75)
        big = chip("precision ≈ 0.73", ORANGE, w=3.6, h=0.8, size=34)
        big.move_to([3.55, -1.15, 0])
        self.play(FadeTransform(self.head, head),
                  FadeTransform(self.hl, hl),
                  FadeOut(self.right), run_time=0.6)
        self.head, self.hl = head, hl
        self.play(FadeIn(card, shift=UP * 0.12), run_time=0.7)
        self.say("Precision: of predicted positives, how many are real?")
        self.play(FadeIn(big, shift=UP * 0.15), run_time=0.6)
        self.wait(4.4)
        self.right = VGroup(card, big)
        self.finish(4)

    # -- 05 recall ---------------------------------------------------------------
    def recall_scene(self):
        self.mark("05")
        head = header("RECALL", "Of the real positives, how many caught?")
        hl = self.highlights(["TP", "FN"])
        card = self.right_card([
            ("recall = TP / (TP + FN)", 31, GREEN, True, True),
            ("= 40 / (40 + 10) = 40 / 50", 29, INK, False, True),
            ("10 of the 50 real positives slipped by", 24, MUTED, False, False),
        ], y=0.75)
        big = chip("recall = 0.80", GREEN, w=3.6, h=0.8, size=34)
        big.move_to([3.55, -1.15, 0])
        self.play(FadeTransform(self.head, head),
                  FadeTransform(self.hl, hl),
                  FadeOut(self.right), run_time=0.6)
        self.head, self.hl = head, hl
        self.play(FadeIn(card, shift=UP * 0.12), run_time=0.7)
        self.say("Recall: of the 50 real positives, 40 caught.")
        self.play(FadeIn(big, shift=UP * 0.15), run_time=0.6)
        self.wait(4.4)
        self.right = VGroup(card, big)
        self.finish(5)

    # -- 06 F1 ---------------------------------------------------------------------
    def f1_scene(self):
        self.mark("06")
        head = header("F1 SCORE", "One number balancing precision and recall")
        hl = self.highlights(["TP", "FP", "FN"])
        card = self.right_card([
            ("F1 = 2 · P · R / (P + R)", 33, YELLOW, True, True),
            ("= 2(0.73)(0.80) / (0.73 + 0.80)", 27, INK, False, True),
            ("also = 2TP / (2TP + FP + FN) = 80 / 105", 24, MUTED, False, True),
        ], y=0.75)
        big = chip("F1 ≈ 0.76", YELLOW, w=3.2, h=0.8, size=36)
        big.move_to([3.55, -1.15, 0])
        self.play(FadeTransform(self.head, head),
                  FadeTransform(self.hl, hl),
                  FadeOut(self.right), run_time=0.6)
        self.head, self.hl = head, hl
        self.play(FadeIn(card, shift=UP * 0.12), run_time=0.7)
        self.say("F1: the harmonic mean of precision and recall.")
        self.play(FadeIn(big, shift=UP * 0.15), run_time=0.6)
        note = txt("note: TN is not in the formula", size=23, color=RED,
                   weight=BOLD)
        note.move_to([3.55, -2.0, 0])
        self.play(FadeIn(note, shift=UP * 0.1), run_time=0.5)
        self.wait(4.6)
        self.right = VGroup(card, big, note)
        self.finish(6)

    # -- 07 harmonic mean ------------------------------------------------------------
    def harmonic_scene(self):
        self.mark("07")
        head = header("WHY HARMONIC?", "Imbalance gets punished")
        matrix_all = VGroup(self.stage, *self.counts.values(), self.hl,
                            self.right, self.total_lab)
        self.play(FadeTransform(self.head, head), FadeOut(matrix_all),
                  run_time=0.7)
        self.head = head
        # Horizontal bars: P=1.00, R=0.10, arithmetic mean 0.55, F1 0.18.
        rows = [("precision P", 1.00, ORANGE, "1.00"),
                ("recall R", 0.10, GREEN, "0.10"),
                ("plain average", 0.55, MUTED, "0.55"),
                ("F1 (harmonic)", 0.18, YELLOW, "0.18")]
        x0, max_w = -2.6, 6.4
        bars = VGroup()
        for i, (label, val, color, vlab) in enumerate(rows):
            y = 1.55 - i * 0.95
            lab = txt(label, size=26, color=color, weight=BOLD, font=MONO)
            lab.move_to([x0 - 0.25 - lab.width / 2, y, 0])
            bg = RoundedRectangle(corner_radius=0.09, width=max_w, height=0.52,
                                  stroke_color=PANEL_EDGE, stroke_width=2,
                                  fill_color=PANEL, fill_opacity=1)
            bg.move_to([x0 + max_w / 2, y, 0])
            bar = RoundedRectangle(corner_radius=0.09,
                                   width=max(0.18, max_w * val), height=0.52,
                                   stroke_width=0, fill_color=color,
                                   fill_opacity=0.85)
            bar.move_to([x0 + max(0.18, max_w * val) / 2, y, 0])
            v = txt(vlab, size=27, color=color, weight=BOLD, font=MONO)
            v.move_to([x0 + max_w + 0.55, y, 0])
            bars.add(VGroup(lab, bg, bar, v))
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.15) for b in bars[:2]],
                              lag_ratio=0.25, run_time=1.0))
        self.say("Precision 1.0, recall 0.1 — great and terrible.")
        self.wait(1.8)
        self.play(FadeIn(bars[2], shift=RIGHT * 0.15), run_time=0.7)
        self.say("The plain average, 0.55, hides the failure.")
        self.wait(1.6)
        self.play(FadeIn(bars[3], shift=RIGHT * 0.15), run_time=0.7)
        self.say("F1 = 0.18: it leans toward the smaller number.")
        note = txt("F1 = 2(1.0)(0.1) / 1.1 ≈ 0.18 — both must be good",
                   size=26, color=YELLOW, weight=BOLD, font=MONO)
        note.move_to([0, -2.45, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.wait(2.8)
        self.finish(7)
        self.clear(head, bars, note)

    # -- 08 traps -----------------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE TRAPS", "What these numbers do not tell you")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        # 1: accuracy hides the minority.
        c1 = panel(3.95, 4.35).move_to([-4.2, -0.15, 0])
        t1 = txt("1 · Accuracy hides\nrare positives", size=27, color=RED,
                 weight=BOLD).move_to([-4.2, 1.45, 0])
        b1 = VGroup(
            txt("1,000 cases · 10 positive", size=22, font=MONO),
            txt("predict ALL negative", size=22, color=ORANGE, font=MONO),
            txt("TP 0 · FN 10 · TN 990", size=22, font=MONO),
            txt("accuracy 99% · recall 0", size=23, color=YELLOW,
                weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.28).move_to([-4.2, -0.55, 0])
        if b1.width > 3.6:
            b1.scale_to_fit_width(3.6)
        cards.append(VGroup(c1, t1, b1))
        # 2: F1 ignores TN.
        c2 = panel(3.95, 4.35).move_to([0, -0.15, 0])
        t2 = txt("2 · F1 ignores\ntrue negatives", size=27, color=ORANGE,
                 weight=BOLD).move_to([0, 1.45, 0])
        b2 = VGroup(
            txt("TN: 135 → 10,000", size=23, color=BLUE, font=MONO),
            txt("TP / FP / FN unchanged", size=22, font=MONO),
            txt("F1 stays 0.76", size=25, color=YELLOW, weight=BOLD,
                font=MONO),
            txt("great when TN is meaningless,\nblind when it is not",
                size=21, color=MUTED),
        ).arrange(DOWN, buff=0.28).move_to([0, -0.55, 0])
        if b2.width > 3.6:
            b2.scale_to_fit_width(3.6)
        cards.append(VGroup(c2, t2, b2))
        # 3: threshold-dependent, with a moving marker.
        c3 = panel(3.95, 4.35).move_to([4.2, -0.15, 0])
        t3 = txt("3 · One threshold\nonly", size=27, color=YELLOW,
                 weight=BOLD).move_to([4.2, 1.45, 0])
        axis = Line([2.75, 0.25, 0], [5.65, 0.25, 0], color=PANEL_EDGE,
                    stroke_width=3)
        marker = DashedLine([5.1, -0.15, 0], [5.1, 0.65, 0], color=YELLOW,
                            stroke_width=4, dash_length=0.1)
        tlab = txt("threshold t", size=21, color=YELLOW, font=MONO)
        tlab.move_to([4.2, 0.85, 0])
        b3 = VGroup(
            txt("lower t: FN ↓ · FP ↑", size=22, font=MONO),
            txt("raise t: FP ↓ · FN ↑", size=22, font=MONO),
            txt("every metric moves with t", size=21, color=MUTED),
        ).arrange(DOWN, buff=0.26).move_to([4.2, -1.15, 0])
        cards.append(VGroup(c3, t3, axis, marker, tlab, b3))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("Trap 1: 99% accuracy, zero positives caught.")
        self.wait(4.2)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("Trap 2: F1 never sees true negatives.")
        self.wait(3.8)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.8)
        self.say("Trap 3: change the threshold, every number moves.")
        self.play(marker.animate.shift(LEFT * 1.7), run_time=1.9)
        self.play(marker.animate.shift(RIGHT * 1.7), run_time=1.9)
        self.finish(8)
        self.clear(head, *cards)

    # -- 09 code ---------------------------------------------------------------------------
    def code_scene(self):
        self.mark("09")
        head = header("IN CODE", "scikit-learn, three calls")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        code_panel = panel(8.3, 4.35).move_to([-2.05, -0.15, 0])
        code_lines = [  # (indent, text, color)
            (0, "from sklearn.metrics import (", INK),
            (1, "confusion_matrix, accuracy_score,", INK),
            (1, "classification_report)", INK),
            (0, "", INK),
            (0, "cm = confusion_matrix(y_true, y_pred)", GREEN),
            (0, "print(cm)   # [[135  15]", MUTED),
            (3, "#  [ 10  40]]", MUTED),
            (0, "print(accuracy_score(y_true, y_pred))", GREEN),
            (0, "# 0.875", MUTED),
            (0, "print(classification_report(y_true, y_pred))", GREEN),
        ]
        code = VGroup()
        for i, (indent, s, color) in enumerate(code_lines):
            if not s:
                continue
            line = txt(s, size=24, color=color, font=MONO)
            if line.width > 7.7:
                line.scale_to_fit_width(7.7)
            line.move_to([-5.85 + indent * 0.42 + line.width / 2,
                          1.72 - i * 0.42, 0])
            code.add(line)
        out_panel = panel(3.9, 4.35).move_to([4.25, -0.15, 0])
        out = VGroup(
            txt("layout, labels [0, 1]:", size=22, color=YELLOW, weight=BOLD),
            txt("[[TN, FP],", size=27, font=MONO),
            txt(" [FN, TP]]", size=27, font=MONO),
            txt("rows = actual\ncols = predicted", size=22, color=MUTED),
            txt("check the label order!", size=23, color=RED, weight=BOLD),
        ).arrange(DOWN, buff=0.30).move_to(out_panel.get_center())
        if out.width > 3.55:
            out.scale_to_fit_width(3.55)
        self.play(FadeIn(code_panel), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(l, shift=RIGHT * 0.1) for l in code],
                              lag_ratio=0.12, run_time=1.8))
        self.say("confusion_matrix, accuracy_score, classification_report.")
        self.wait(1.4)
        self.play(FadeIn(out_panel), FadeIn(out, shift=UP * 0.12), run_time=0.8)
        self.say("Layout is [[TN, FP], [FN, TP]] — check label order.")
        self.wait(3.4)
        self.finish(9)
        self.clear(head, code_panel, code, out_panel, out)

    # -- 10 recap ----------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Cells first, metric second")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · READ CELLS", "TP · FP · FN · TN\nwhere do errors live?", BLUE),
            ("2 · MATCH COSTS", "accuracy, precision,\nrecall or F1?", GREEN),
            ("3 · MIND TRAPS", "rare positives · TN-blind\nF1 · one threshold", YELLOW),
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
        self.say("Read the four cells, then pick the metric by error cost.")
        self.wait(4.6)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("False negatives cost 10× false positives. Which metric do you optimize, and why?",
                size=26, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: FN costs 10× FP — which metric, and why?")
        self.wait(2.2)
        end = txt("Confusion Matrix, Accuracy & F1 — 9 / 50", size=24,
                  color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.9)
        self.wait(0.4)
