"""
ML Interview 50, #36: Early Stopping & Checkpointing.

Draft:  manim -ql --media_dir .draft_media ml36_early_stopping.py EarlyStoppingVideo
Final:  manim -qh --frame_rate 30 --media_dir .final_media ml36_early_stopping.py EarlyStoppingVideo

No LaTeX, Text only. Narration is Kokoro af_heart speed 1.0, a generic
synthetic voice, not Megan's voice and not a clone of it.

Accuracy: all loss numbers are computed in this file with numpy from an
original toy run (seed 36, 30 epochs): train loss decays exponentially,
validation loss decays then rises quadratically after epoch 9, both with
small Gaussian noise. Best epoch, best/final losses, checkpoint-save epochs,
and the patience/min-delta stopping epoch are computed by running the
early-stopping rule on those curves, not typed in. Snapshot bars, curve
points and comparison bars use the same computed values. Schematic only:
the noisy-validation mini-curve in the traps scene and the plateau-then-drop
mini-curve in the recap follow-up (drawn shapes, no numbers claimed).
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
SEG = [11.77, 11.96, 11.55, 11.66, 11.21, 10.98, 11.60, 11.34, 10.79, 12.58]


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


# ---- toy training run + actual early-stopping rule (numpy) -----------------
_rng = np.random.default_rng(36)
EPOCHS = np.arange(1, 31)
TRAIN = 0.08 + 1.35 * np.exp(-0.22 * (EPOCHS - 1)) + _rng.normal(0, 0.012, 30)
VAL = (0.32 + 0.95 * np.exp(-0.28 * (EPOCHS - 1))
       + 0.0016 * np.maximum(0, EPOCHS - 9) ** 2 + _rng.normal(0, 0.012, 30))
BEST_IDX = int(np.argmin(VAL))
BEST_EPOCH = int(EPOCHS[BEST_IDX]); BEST_VAL = float(VAL[BEST_IDX])
FINAL_VAL = float(VAL[-1]); FINAL_TRAIN = float(TRAIN[-1])
PATIENCE = 4; MIN_DELTA = 0.01

def run_rule(patience=PATIENCE, min_delta=MIN_DELTA):
    best, best_ep, bad, saves, stop = float("inf"), None, 0, [], None
    counters = {}
    for e, v in zip(EPOCHS, VAL):
        if v < best - min_delta:
            best, best_ep, bad = float(v), int(e), 0
            saves.append(int(e))
        else:
            bad += 1
            counters[int(e)] = bad
            if bad >= patience:
                stop = int(e)
                break
    return best_ep, best, saves, counters, stop

RULE_BEST_EPOCH, RULE_BEST, SAVE_EPOCHS, COUNTERS, STOP_EPOCH = run_rule()
STOP_VAL = float(VAL[STOP_EPOCH - 1])
SAVED_EPOCHS = 30 - STOP_EPOCH


def curve(values, ox, oy, w, h, ymax=1.5, color=BLUE, width=5, upto=30):
    pts = [[ox + w * (i / 29.0), oy + h * float(values[i]) / ymax, 0]
           for i in range(upto)]
    line = VMobject()
    line.set_points_as_corners(pts)
    line.set_stroke(color=color, width=width)
    return line, pts


def axes(ox, oy, w, h, ymax=1.5):
    g = VGroup(
        Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
        Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
        txt("epoch 1", size=20, color=MUTED, font=MONO).move_to([ox + 0.45, oy - 0.32, 0]),
        txt("epoch 30", size=20, color=MUTED, font=MONO).move_to([ox + w - 0.55, oy - 0.32, 0]),
        txt(f"loss {ymax:.1f}", size=20, color=MUTED, font=MONO).move_to([ox + 0.55, oy + h + 0.28, 0]),
    )
    return g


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


class EarlyStoppingVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.snapshot_scene()    # 02 intuition
        self.curves_scene()      # 03 monitor validation
        self.checkpoint_scene()  # 04 save on improvement
        self.patience_scene()    # 05 patience counter
        self.delta_scene()       # 06 min_delta rule
        self.restore_scene()     # 07 restore best
        self.trap_scene()        # 08 traps
        self.state_scene()       # 09 full checkpoint state
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50 • #36", size=23, color=YELLOW,
                    weight=BOLD).move_to([0, 3.05, 0])
        title = txt("Early Stopping & Checkpointing", size=50, weight=BOLD)
        if title.width > 11.8:
            title.scale_to_fit_width(11.8)
        title.move_to([0, 2.32, 0])
        hook = txt("Training longer is not always training better.",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        ox, oy, w, h = -5.9, -2.15, 6.3, 2.9
        ax = axes(ox, oy, w, h)
        tr, _ = curve(TRAIN, ox, oy, w, h, color=BLUE)
        va, vpts = curve(VAL, ox, oy, w, h, color=ORANGE)
        best_dot = Dot(vpts[BEST_IDX], radius=0.13, color=GREEN)
        ring = Circle(radius=0.26, color=GREEN, stroke_width=4).move_to(vpts[BEST_IDX])
        lab_tr = txt("train loss ↓", size=24, color=BLUE, weight=BOLD, font=MONO)
        lab_tr.move_to([ox + w - 0.85, oy + 0.55, 0])
        lab_va = txt("validation loss ↑", size=24, color=ORANGE, weight=BOLD, font=MONO)
        lab_va.move_to([ox + w - 1.25, oy + h - 0.25, 0])
        c1 = chip(f"best: epoch {BEST_EPOCH}", GREEN, w=3.4, h=0.72, size=28).move_to([3.85, 0.55, 0])
        c2 = chip(f"val {BEST_VAL:.2f} → {FINAL_VAL:.2f}", RED, w=3.4, h=0.72, size=28).move_to([3.85, -0.45, 0])
        sub = txt("catch the turn,\nkeep the best model", size=26, color=MUTED)
        sub.move_to([3.85, -1.55, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title), FadeIn(hook, shift=UP * 0.15), run_time=1.0)
        self.play(FadeIn(ax), run_time=0.5)
        self.play(Create(tr), run_time=1.9)
        self.play(Create(va), run_time=2.1)
        self.wait(0.8)
        self.play(FadeIn(lab_tr), FadeIn(lab_va), FadeIn(best_dot), Create(ring), run_time=0.7)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.7)
        self.say("Validation bottoms out, then climbs. Keep the best.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, title, hook, ax, tr, va, best_dot, ring, lab_tr, lab_va, c1, c2, sub)

    # -- 02 intuition: snapshots ---------------------------------------------
    def snapshot_scene(self):
        self.mark("02")
        head = header("ML INTERVIEW 50 • #36", "Each epoch is a snapshot")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        snaps = [(5, "learns broad\npatterns", BLUE),
                 (BEST_EPOCH, "generalizes\nbest here", GREEN),
                 (25, "memorizes\ntraining quirks", RED)]
        cards = []
        for j, (ep, note, col) in enumerate(snaps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 4.15).move_to([x, -0.15, 0])
            title = txt(f"EPOCH {ep}", size=28, color=col, weight=BOLD, font=MONO)
            title.move_to([x, 1.45, 0])
            # computed train/val bars (loss scale 0..1.0 -> height 1.35)
            bars = VGroup()
            for k, (val, bc, bl) in enumerate([(TRAIN[ep-1], BLUE, "train"),
                                               (VAL[ep-1], ORANGE, "val")]):
                bh = max(0.08, float(val) * 1.35)
                bx = x - 0.62 + k * 1.24
                bar = Rectangle(width=0.78, height=bh, stroke_color=bc,
                                stroke_width=2, fill_color=bc, fill_opacity=0.8)
                bar.move_to([bx, -0.75 + bh / 2, 0])
                bars.add(bar,
                         txt(f"{val:.2f}", size=22, weight=BOLD, font=MONO).move_to([bx, -0.75 + bh + 0.28, 0]),
                         txt(bl, size=20, color=MUTED, font=MONO).move_to([bx, -1.08, 0]))
            note_t = txt(note, size=24, color=MUTED).move_to([x, -1.78, 0])
            cards.append(VGroup(card, title, bars, note_t))
        arrow = Arrow([-5.6, 2.0, 0], [5.6, 2.0, 0], color=YELLOW,
                      stroke_width=5, buff=0.1, max_tip_length_to_length_ratio=0.05)
        self.play(Create(arrow), run_time=0.8)
        self.say("Early: broad patterns. Late: memorized quirks.")
        for j, c in enumerate(cards):
            self.play(FadeIn(c, shift=UP * 0.18), run_time=0.75)
            self.wait(1.5)
        self.say("Unseen examples get worse, even as training improves.")
        self.wait(1.6)
        self.finish(2)
        self.clear(head, arrow, *cards)

    # -- 03 monitor validation -------------------------------------------------
    def curves_scene(self):
        self.mark("03")
        head = header("ML INTERVIEW 50 • #36", "Score validation after every epoch")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        ox, oy, w, h = -6.0, -2.1, 7.6, 3.55
        ax = axes(ox, oy, w, h)
        self.play(FadeIn(ax), run_time=0.5)
        tr, tpts = curve(TRAIN, ox, oy, w, h, color=BLUE)
        va, vpts = curve(VAL, ox, oy, w, h, color=ORANGE)
        self.play(Create(tr), run_time=1.8)
        lab_tr = txt(f"train → {FINAL_TRAIN:.2f}", size=25, color=BLUE,
                     weight=BOLD, font=MONO).move_to([ox + w - 1.15, oy + 0.62, 0])
        self.play(FadeIn(lab_tr), run_time=0.5)
        self.say("Training loss keeps falling toward zero.")
        # validation dots sweep epoch by epoch, then connect
        dots = VGroup(*[Dot(p, radius=0.065, color=ORANGE) for p in vpts])
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.06, run_time=2.0))
        self.play(Create(va), run_time=1.2)
        best_dot = Dot(vpts[BEST_IDX], radius=0.13, color=GREEN)
        ring = Circle(radius=0.27, color=GREEN, stroke_width=4).move_to(vpts[BEST_IDX])
        blab = txt(f"best epoch {BEST_EPOCH}\nval {BEST_VAL:.2f}", size=24,
                   color=GREEN, weight=BOLD, font=MONO)
        blab.move_to([vpts[BEST_IDX][0] + 0.35, vpts[BEST_IDX][1] + 1.05, 0])
        flab = txt(f"epoch 30\nval {FINAL_VAL:.2f}", size=24, color=RED,
                   weight=BOLD, font=MONO).move_to([ox + w - 0.75, oy + h - 0.55, 0])
        side = VGroup(
            txt("validation split", size=27, color=ORANGE, weight=BOLD, font=MONO),
            txt("never trained on;\nscored each epoch", size=24, color=MUTED),
            txt("the turn is the\nsignal to act on", size=24, color=YELLOW),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([4.35, 0.1, 0])
        self.play(FadeIn(best_dot), Create(ring), FadeIn(blab), FadeIn(flab),
                  FadeIn(side, shift=UP * 0.12), run_time=0.9)
        self.say(f"Validation bottoms at epoch {BEST_EPOCH}, then rises.")
        self.wait(1.8)
        self.finish(3)
        self.clear(head, ax, tr, va, dots, lab_tr, best_dot, ring, blab, flab, side)

    # -- 04 checkpoint on improvement -------------------------------------------
    def checkpoint_scene(self):
        self.mark("04")
        head = header("ML INTERVIEW 50 • #36", "Improved? Save a checkpoint")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # timeline epochs 1..17
        x0, dx, y = -6.0, 0.72, 1.35
        line = Line([x0, y, 0], [x0 + dx * 16, y, 0], color=PANEL_EDGE, stroke_width=4)
        self.play(Create(line), run_time=0.7)
        self.say("Every validation improvement overwrites the checkpoint.")
        marks = VGroup()
        for ep in range(1, STOP_EPOCH + 1):
            x = x0 + dx * (ep - 1)
            saved = ep in SAVE_EPOCHS
            col = GREEN if saved else GREY
            d = Dot([x, y, 0], radius=0.13 if saved else 0.10, color=col)
            lab = txt(str(ep), size=19, color=MUTED, font=MONO).move_to([x, y - 0.38, 0])
            tick = txt("save" if saved else "—", size=17, color=col,
                       weight=BOLD, font=MONO).move_to([x, y + 0.42, 0])
            marks.add(VGroup(d, lab, tick))
        self.play(LaggedStart(*[FadeIn(m, scale=0.6) for m in marks],
                              lag_ratio=0.09, run_time=3.2))
        note11 = txt("epoch 11: no improvement, no save", size=23, color=GREY, font=MONO)
        note11.move_to([-2.6, 0.28, 0])
        self.play(FadeIn(note11), run_time=0.6)
        self.wait(0.9)
        box = panel(7.6, 2.15).move_to([-2.35, -1.35, 0])
        items = VGroup(
            txt("CHECKPOINT", size=26, color=GREEN, weight=BOLD, font=MONO),
            txt("weights  •  optimizer state", size=27, font=MONO),
            txt(f"epoch {BEST_EPOCH}  •  best val {BEST_VAL:.2f}", size=27,
                color=YELLOW, font=MONO),
        ).arrange(DOWN, buff=0.3)
        if items.width > 7.1:
            items.scale_to_fit_width(7.1)
        items.move_to(box.get_center())
        ship = chip("ship this,\nnot the final", YELLOW, w=2.9, h=1.25, size=27)
        ship.move_to([4.35, -1.35, 0])
        arrow = Arrow([1.75, -1.35, 0], [2.75, -1.35, 0], color=YELLOW,
                      stroke_width=6, buff=0.08, max_tip_length_to_length_ratio=0.25)
        self.play(FadeIn(box), FadeIn(items, shift=UP * 0.12), run_time=0.8)
        self.play(Create(arrow), FadeIn(ship, shift=RIGHT * 0.15), run_time=0.8)
        self.say("That snapshot is the model you restore and ship.")
        self.wait(1.8)
        self.finish(4)
        self.clear(head, line, marks, note11, box, items, ship, arrow)

    # -- 05 patience ---------------------------------------------------------------
    def patience_scene(self):
        self.mark("05")
        head = header("ML INTERVIEW 50 • #36", f"Patience = {PATIENCE}: count the failures")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        ox, oy, w, h = -6.0, -2.05, 6.9, 3.3
        ax = axes(ox, oy, w, h)
        va, vpts = curve(VAL, ox, oy, w, h, color=ORANGE, upto=STOP_EPOCH)
        best_y = vpts[BEST_IDX][1]
        best_line = DashedLine([ox, best_y, 0], [ox + w * 16 / 29, best_y, 0],
                               color=GREEN, stroke_width=3, dash_length=0.12)
        blab = txt(f"best {BEST_VAL:.2f} (epoch {BEST_EPOCH})", size=23, color=GREEN,
                   weight=BOLD, font=MONO).move_to([ox + 1.85, best_y + 0.42, 0])
        ghost, _ = curve(VAL, ox, oy, w, h, color=GREY, width=3)
        ghost.set_stroke(opacity=0.35)
        glab = txt("epochs 18-30: never run", size=21, color=GREY, font=MONO)
        glab.move_to([ox + w - 0.95, oy + h - 0.75, 0])
        self.play(FadeIn(ax), FadeIn(ghost), FadeIn(glab), Create(va),
                  Create(best_line), FadeIn(blab), run_time=1.6)
        self.say("After the best epoch, each failure increments patience.")
        counter = chip("counter 0 / 4", YELLOW, w=3.0, h=0.78, size=30).move_to([4.35, 1.15, 0])
        self.play(FadeIn(counter), run_time=0.6)
        fail_dots = VGroup()
        for ep in range(BEST_EPOCH + 1, STOP_EPOCH + 1):
            d = Dot(vpts[ep - 1], radius=0.12, color=RED)
            fail_dots.add(d)
            new_counter = chip(f"counter {COUNTERS[ep]} / {PATIENCE}",
                               RED if COUNTERS[ep] == PATIENCE else YELLOW,
                               w=3.0, h=0.78, size=30).move_to([4.35, 1.15, 0])
            elab = txt(f"epoch {ep}: val {VAL[ep-1]:.2f} ✗", size=24, color=RED,
                       weight=BOLD, font=MONO).move_to([4.05, 0.25, 0])
            self.play(FadeIn(d, scale=1.6), Transform(counter, new_counter),
                      FadeIn(elab), run_time=0.65)
            self.wait(0.3)
            self.play(FadeOut(elab), run_time=0.25)
        stop = chip(f"STOP at epoch {STOP_EPOCH}", RED, w=3.6, h=0.8, size=29).move_to([4.35, -0.35, 0])
        saved = txt(f"{SAVED_EPOCHS} epochs of compute\nnever spent", size=25, color=GREEN)
        saved.move_to([4.35, -1.45, 0])
        self.play(FadeIn(stop, scale=0.85), FadeIn(saved), run_time=0.8)
        self.say(f"Four failures: stop at {STOP_EPOCH}, not thirty.")
        self.wait(0.9)
        self.finish(5)
        self.clear(head, ax, va, ghost, glab, best_line, blab, counter, fail_dots, stop, saved)

    # -- 06 min_delta rule ------------------------------------------------------------
    def delta_scene(self):
        self.mark("06")
        head = header("ML INTERVIEW 50 • #36", "Minimum delta: ignore tiny wiggles")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt(f"improve only if  val  <  best − δ     (δ = {MIN_DELTA:.2f})",
                      size=34, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.72, 0])
        self.play(Write(formula), run_time=1.1)
        # threshold bar: best vs threshold vs epoch-14 candidate (computed)
        thresh = BEST_VAL - MIN_DELTA
        rows = [(f"best (epoch {BEST_EPOCH})", BEST_VAL, GREEN),
                ("must beat: best − δ", thresh, YELLOW),
                (f"epoch {BEST_EPOCH+1} candidate", float(VAL[BEST_EPOCH]), RED)]
        row_groups = []
        for j, (lab, val, col) in enumerate(rows):
            y = 0.72 - j * 0.92
            name = txt(lab, size=25, color=col, weight=BOLD, font=MONO)
            name.move_to([-4.55, y, 0])
            bw = val * 5.2
            bar = Rectangle(width=bw, height=0.52, stroke_color=col, stroke_width=2,
                            fill_color=col, fill_opacity=0.75)
            bar.move_to([-1.9 + bw / 2, y, 0])
            num = txt(f"{val:.3f}", size=26, weight=BOLD, font=MONO)
            num.move_to([-1.9 + bw + 0.75, y, 0])
            row_groups.append(VGroup(name, bar, num))
        for g in row_groups:
            self.play(FadeIn(g, shift=RIGHT * 0.15), run_time=0.65)
            self.wait(0.5)
        verdict = txt(f"{VAL[BEST_EPOCH]:.3f} is not below {thresh:.3f}  →  counter += 1",
                      size=27, color=RED, weight=BOLD, font=MONO).move_to([0, -2.25, 0])
        self.play(FadeIn(verdict, shift=UP * 0.12), run_time=0.7)
        self.say("Beat best minus delta, or the counter increments.")
        pseudo = VGroup(
            txt("val < best − δ → save, reset", size=21, color=GREEN, font=MONO),
            txt("else → counter += 1", size=21, color=ORANGE, font=MONO),
            txt("counter ≥ patience → stop", size=21, color=RED, font=MONO),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([4.3, -0.2, 0])
        # move verdict left so pseudo fits right-bottom without overlap
        self.play(verdict.animate.move_to([0, -2.5, 0]).scale(0.9),
                  FadeIn(pseudo, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(6)
        self.clear(head, formula, verdict, pseudo, *row_groups)

    # -- 07 restore best -----------------------------------------------------------------
    def restore_scene(self):
        self.mark("07")
        head = header("ML INTERVIEW 50 • #36", "Stopping is not enough: restore")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [(f"CHECKPOINT\nepoch {BEST_EPOCH}", BEST_VAL, GREEN, "restore this ✓"),
                 (f"CURRENT\nat stop, epoch {STOP_EPOCH}", STOP_VAL, ORANGE, "already worse"),
                 ("IF YOU RAN\nto epoch 30", FINAL_VAL, RED, "far worse")]
        cards = []
        for j, (title, val, col, note) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.5).move_to([x, 0.28, 0])
            t = txt(title, size=26, color=col, weight=BOLD, font=MONO).move_to([x, 1.55, 0])
            bh = max(0.12, val * 1.55)
            bar = Rectangle(width=1.15, height=bh, stroke_color=col, stroke_width=2,
                            fill_color=col, fill_opacity=0.8)
            bar.move_to([x, -0.82 + bh / 2, 0])
            num = txt(f"val {val:.2f}", size=28, weight=BOLD, font=MONO)
            num.move_to([x, min(-0.82 + bh + 0.35, 0.88), 0])
            note_t = txt(note, size=23, color=col, font=MONO).move_to([x, -1.18, 0])
            cards.append(VGroup(card, t, bar, num, note_t))
        self.play(FadeIn(cards[1], shift=UP * 0.15), FadeIn(cards[2], shift=UP * 0.15),
                  run_time=0.9)
        self.say("Current weights are already worse than the best.")
        self.wait(2.2)
        self.play(FadeIn(cards[0], shift=DOWN * 0.2), run_time=0.8)
        arrow = Arrow([-0.2, -1.92, 0], [-3.9, -1.92, 0], color=GREEN,
                      stroke_width=7, buff=0.1, max_tip_length_to_length_ratio=0.12)
        rlab = txt("restore_best_weights", size=23, color=GREEN, weight=BOLD, font=MONO)
        rlab.move_to([-2.05, -1.62, 0])
        self.wait(0.8)
        self.play(Create(arrow), FadeIn(rlab), run_time=1.1)
        gap = txt(f"final val is {FINAL_VAL / BEST_VAL:.1f}× the best — restore, don't ship the tail",
                  size=26, color=YELLOW, weight=BOLD, font=MONO).move_to([0, -2.55, 0])
        if gap.width > 12.2:
            gap.scale_to_fit_width(12.2)
        self.play(FadeIn(gap, shift=UP * 0.12), run_time=0.7)
        self.say(f"Restore epoch {BEST_EPOCH}: {BEST_VAL:.2f}, not {FINAL_VAL:.2f}.")
        self.wait(1.8)
        self.finish(7)
        self.clear(head, arrow, rlab, gap, *cards)

    # -- 08 traps ----------------------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("ML INTERVIEW 50 • #36", "The traps")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [("1 · NEVER THE TEST SET", "early-stop on test and\nit stops being a fair\ntest — you tuned on it", RED),
                 ("2 · NOISY VALIDATION", "a small validation set\njitters; one bad epoch\ncan stop you too soon", ORANGE),
                 ("3 · THE FIX", "enough validation data,\nsmoothing, and a\nsensible patience", GREEN)]
        cards = []
        for j, (title, note, col) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.35).move_to([x, 0.32, 0])
            g = VGroup(txt(title, size=24, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.35).move_to([x, 0.68 if j == 1 else 0.32, 0])
            cards.append(VGroup(card, g))
        # schematic jagged mini-curve inside card 2 (no numbers claimed)
        rng = np.random.default_rng(7)
        pts = [[-1.3 + i * 0.29, -0.95 + 0.28 * math.sin(i * 1.7) + rng.normal(0, 0.09), 0]
               for i in range(10)]
        jag = VMobject(); jag.set_points_as_corners(pts)
        jag.set_stroke(color=ORANGE, width=4)
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Trap one: never early-stop on the test set.")
        self.wait(1.1)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.play(Create(jag), run_time=0.9)
        self.say("Trap two: noisy validation stops you too soon.")
        self.wait(1.1)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.say("Fix: more validation data, smoothing, sensible patience.")
        self.wait(1.8)
        self.finish(8)
        self.clear(head, jag, *cards)

    # -- 09 full state ---------------------------------------------------------------------------
    def state_scene(self):
        self.mark("09")
        head = header("ML INTERVIEW 50 • #36", "Checkpoint the full state")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        box = panel(5.6, 3.9).move_to([-3.35, -0.15, 0])
        title = txt("CHECKPOINT FILE", size=27, color=GREEN, weight=BOLD, font=MONO)
        title.move_to([-3.35, 1.42, 0])
        self.play(FadeIn(box), FadeIn(title), run_time=0.7)
        items = [("weights", BLUE), ("optimizer state", ORANGE),
                 ("scheduler + epoch", YELLOW), ("RNG seeds + data order", PURPLE),
                 (f"best val {BEST_VAL:.2f}", GREEN)]
        rows = []
        for j, (lab, col) in enumerate(items):
            c = chip(lab, col, w=4.5, h=0.58, size=25)
            c.move_to([-3.35, 0.78 - j * 0.72, 0])
            rows.append(c)
        self.say("Weights alone cannot resume training faithfully.")
        for c in rows:
            self.play(FadeIn(c, shift=RIGHT * 0.25), run_time=0.65)
            self.wait(0.35)
        side = VGroup(
            txt("keep two files", size=27, color=YELLOW, weight=BOLD, font=MONO),
            txt("best.ckpt  → ship it", size=25, color=GREEN, font=MONO),
            txt("latest.ckpt → resume", size=25, color=BLUE, font=MONO),
            txt("save atomically:\nwrite temp, then rename\n— a crash mid-save\ncannot corrupt the best",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.7, -0.05, 0])
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.9)
        self.say("Best and latest, saved atomically. Then resume safely.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, box, title, side, *rows)

    # -- 10 recap -----------------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("ML INTERVIEW 50 • #36", "Monitor, checkpoint, restore")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [("MONITOR", "validation loss\nevery epoch", BLUE),
                 ("CHECKPOINT", "save on improvement\n(patience + δ rule)", ORANGE),
                 ("RESTORE BEST", f"epoch {BEST_EPOCH}, val {BEST_VAL:.2f}\nnot the final weights", GREEN)]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.35).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Monitor validation, checkpoint improvements, restore the best.")
        self.wait(3.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Validation plateaus, then drops again late. How do you choose patience?",
                size=28, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.wait(1.6)
        self.say("Follow-up: choose patience without peeking at test.")
        end = txt("Early Stopping & Checkpointing — 36 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
