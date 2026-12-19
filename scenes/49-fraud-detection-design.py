"""
ML Interview 50, #49: ML System Design: Fraud Detection.

Draft:  manim -ql ml49_fraud_design.py FraudDesignVideo
Final:  manim -qh --frame_rate 30 ml49_fraud_design.py FraudDesignVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: every number shown is computed in this file from original toy
data, except items explicitly labelled illustrative on screen (latency
budget split, 2,000 TPS scale, label-maturation window, score thresholds).
Velocity example: amounts [12,18,25,40,75,180] in the last hour.
Imbalance: 100 fraud in 100,000 transactions; operating point catches
80 fraud while flagging 400. Costs: missed fraud $180, false block $15,
review $5; break-even p = 15/(180+15).
"""
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Rectangle,
    RoundedRectangle, Scene, Text, VGroup,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments. (Filled after synthesis.)
SEG = [12.79, 11.28, 13.84, 11.62, 12.17, 13.77, 12.77, 13.05, 13.41, 12.83]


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


def card(x, y, w, h, lines):
    """lines: list of (text, size, color, bold)."""
    box = panel(w, h).move_to([x, y, 0])
    rows = VGroup(*[txt(s, size=sz, color=col, weight=BOLD if b else None,
                       font=MONO) for s, sz, col, b in lines])
    rows.arrange(DOWN, buff=0.26)
    if rows.width > w - 0.35:
        rows.scale_to_fit_width(w - 0.35)
    rows.move_to(box.get_center())
    return VGroup(box, rows)


# ---- toy data (computed) -----------------------------------------------------
AMOUNTS = np.array([12, 18, 25, 40, 75, 180], dtype=float)   # last hour, $
VEL_COUNT = len(AMOUNTS)                                     # 6
VEL_SUM = AMOUNTS.sum()                                      # 350
PREV_MEAN = AMOUNTS[:-1].mean()                              # 34
AMOUNT_RATIO = AMOUNTS[-1] / PREV_MEAN                       # 5.29x

N_TXN, N_FRAUD = 100_000, 100                                # 0.1% fraud
FRAUD_RATE = N_FRAUD / N_TXN
ALL_LEGIT_ACC = 1 - FRAUD_RATE                               # 99.9%
TP, FLAGGED = 80, 400                                        # operating point
FP = FLAGGED - TP                                            # 320
RECALL = TP / N_FRAUD                                        # 80%
PRECISION = TP / FLAGGED                                     # 20%

COST_FN, COST_FP, COST_REVIEW = 180.0, 15.0, 5.0
BREAK_EVEN = COST_FP / (COST_FN + COST_FP)                   # 7.7%
P_EX = 0.20
EXP_ALLOW = P_EX * COST_FN                                   # $36
EXP_BLOCK = (1 - P_EX) * COST_FP                             # $12

LATENCY = [("features", 35), ("model", 25), ("rules", 20), ("net", 10)]
LATENCY_TOTAL = sum(v for _, v in LATENCY)                   # 90 ms < 100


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


class FraudDesignVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()      # 01 prompt + clarify
        self.labels_scene()     # 02 labels & delay
        self.features_scene()   # 03 velocity + device/graph
        self.model_scene()      # 04 GBDT -> sequence, latency budget
        self.imbalance_scene()  # 05 0.1% fraud, PR-AUC
        self.decision_scene()   # 06 thresholds + cost matrix
        self.feedback_scene()   # 07 selective labels, adversarial drift
        self.monitoring_scene() # 08 monitoring / retraining
        self.trap_scene()       # 09 leakage + blocked-only training
        self.recap_scene()      # 10 framework card + follow-up

    # -- 01 title + clarify ---------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50  •  #49  •  SYSTEM DESIGN", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        title = txt("Fraud Detection", size=54, weight=BOLD).move_to([0, 2.35, 0])
        hook = txt("Score every transaction before it is authorized.",
                   size=30, color=MUTED).move_to([0, 1.62, 0])
        # pipeline: txn -> score -> three decisions
        txn = chip("transaction", BLUE, w=2.7, h=0.78, size=27).move_to([-4.9, 0.45, 0])
        model = chip("risk score", YELLOW, w=2.7, h=0.78, size=27).move_to([-1.35, 0.45, 0])
        a1 = Arrow([-3.45, 0.45, 0], [-2.85, 0.45, 0], color=YELLOW,
                   stroke_width=6, buff=0.02, max_tip_length_to_length_ratio=0.3)
        outs = VGroup(
            chip("allow", GREEN, w=2.3, h=0.62, size=26).move_to([2.6, 1.15, 0]),
            chip("review", ORANGE, w=2.3, h=0.62, size=26).move_to([2.6, 0.4, 0]),
            chip("block", RED, w=2.3, h=0.62, size=26).move_to([2.6, -0.35, 0]),
        )
        arrows = VGroup(*[Arrow([0.1, 0.45, 0], [1.35, y, 0], color=GREY,
                                stroke_width=4, buff=0.02,
                                max_tip_length_to_length_ratio=0.25)
                          for y in (1.15, 0.4, -0.35)])
        note = txt("in the payment path", size=23, color=MUTED,
                   font=MONO).move_to([2.6, -0.98, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(FadeIn(title, shift=UP * 0.15), FadeIn(hook), run_time=0.9)
        self.play(FadeIn(txn), Create(a1), FadeIn(model), run_time=0.8)
        self.play(Create(arrows), FadeIn(outs), FadeIn(note), run_time=0.8)
        self.say("First, clarify the problem before modeling anything.")
        asks = VGroup(
            chip("block pre-auth?", BLUE, w=3.6, h=0.7, size=25),
            chip("latency < 100 ms", ORANGE, w=3.6, h=0.7, size=25),
            chip("~2,000 TPS peak*", PURPLE, w=3.6, h=0.7, size=25),
        ).arrange(RIGHT, buff=0.35).move_to([0, -1.55, 0])
        foot = txt("* illustrative scale — ask, don't assume", size=22,
                   color=MUTED, font=MONO).move_to([0, -2.3, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in asks],
                              lag_ratio=0.25, run_time=1.1))
        self.play(FadeIn(foot), run_time=0.5)
        self.say("Latency, scale, and who acts on the score shape the design.")
        self.wait(1.4)
        self.finish(1)
        self.clear(badge, title, hook, txn, model, a1, outs, arrows, note,
                   asks, foot)

    # -- 02 labels & delay ------------------------------------------------------
    def labels_scene(self):
        self.mark("02")
        head = header("LABELS", "The truth arrives weeks late")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # timeline day 0 -> chargeback weeks later
        axis = Arrow([-5.9, 0.9, 0], [5.9, 0.9, 0], color=PANEL_EDGE,
                     stroke_width=4, buff=0, max_tip_length_to_length_ratio=0.04)
        events = [(-5.2, "day 0", "transaction\nscored + allowed", BLUE),
                  (-1.6, "days later", "cardholder\nnotices?", MUTED),
                  (2.2, "weeks later", "chargeback\n= fraud label", RED),
                  (5.2, "matured", "safe to\ntrain on", GREEN)]
        dots, labs = VGroup(), VGroup()
        for x, when, what, col in events:
            dots.add(Dot([x, 0.9, 0], radius=0.13, color=col))
            labs.add(txt(when, size=24, color=col, weight=BOLD, font=MONO)
                     .move_to([x, 1.45, 0]))
            labs.add(txt(what, size=23, color=MUTED).move_to([x, 0.05, 0]))
        self.play(Create(axis), FadeIn(dots), FadeIn(labs), run_time=1.0)
        self.say("A chargeback label can land weeks after the transaction.")
        warn = chip("recent data: fraud labels still missing", RED, w=7.4,
                    h=0.72, size=27).move_to([0, -1.15, 0])
        self.play(FadeIn(warn), run_time=0.6)
        self.say("Train on it anyway and fraud looks rarer than it is.")
        fixes = VGroup(
            chip("train on matured windows only", GREEN, w=5.9, h=0.68, size=25),
            chip("+ analyst-confirmed (faster, noisier)", ORANGE, w=5.9, h=0.68, size=25),
        ).arrange(RIGHT, buff=0.35).move_to([0, -2.25, 0])
        if fixes.width > 12.4:
            fixes.scale_to_fit_width(12.4)
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.12) for f in fixes],
                              lag_ratio=0.3, run_time=1.0))
        self.wait(1.6)
        self.finish(2)
        self.clear(head, axis, dots, labs, warn, fixes)

    # -- 03 features --------------------------------------------------------------
    def features_scene(self):
        self.mark("03")
        head = header("FEATURES", "Velocity, device, and graph signals")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.3, 4.5).move_to([-2.55, -0.35, 0])
        ltitle = txt("one card, last 60 minutes", size=24, color=BLUE,
                     weight=BOLD, font=MONO).move_to([-2.55, 1.62, 0])
        self.play(FadeIn(lpan), FadeIn(ltitle), run_time=0.6)
        # amount bars, computed heights
        bars, blabs = VGroup(), VGroup()
        base_y, max_h = -1.85, 2.5
        for i, amt in enumerate(AMOUNTS):
            h = max(amt / AMOUNTS.max() * max_h, 0.12)
            col = RED if i == len(AMOUNTS) - 1 else BLUE
            bar = Rectangle(width=0.72, height=h, stroke_color=col,
                            stroke_width=2, fill_color=col, fill_opacity=0.75)
            x = -5.35 + i * 1.12
            bar.move_to([x, base_y + h / 2, 0])
            bars.add(bar)
            blabs.add(txt(f"${amt:.0f}", size=22, color=col, weight=BOLD,
                          font=MONO).move_to([x, base_y + h + 0.28, 0]))
            blabs.add(txt("now" if i == len(AMOUNTS) - 1 else f"-{52 - i * 10}m",
                          size=19, color=MUTED, font=MONO)
                      .move_to([x, base_y - 0.3, 0]))
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bars],
                              lag_ratio=0.15, run_time=1.3))
        self.play(FadeIn(blabs), run_time=0.5)
        self.say("Velocity: how much, how often, how unusual — right now.")
        stats = VGroup(
            txt(f"count_1h = {VEL_COUNT}", size=27, color=YELLOW, weight=BOLD, font=MONO),
            txt(f"sum_1h = ${VEL_SUM:.0f}", size=27, color=YELLOW, weight=BOLD, font=MONO),
            txt(f"amount / usual = ${AMOUNTS[-1]:.0f} / ${PREV_MEAN:.0f} "
                f"= {AMOUNT_RATIO:.1f}x", size=25, color=RED, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([3.9, 0.95, 0])
        if stats.width > 4.9:
            stats.scale_to_fit_width(4.9)
        self.play(FadeIn(stats, shift=UP * 0.12), run_time=0.8)
        # device / graph mini-diagram
        nodes = [(2.2, -1.15), (3.6, -0.75), (5.0, -1.15), (3.6, -1.95)]
        names = ["card A", "device", "card B", "account"]
        cols = [BLUE, ORANGE, RED, PURPLE]
        edges = [(0, 1), (2, 1), (0, 3), (2, 3)]
        eg = VGroup(*[Line([nodes[i][0], nodes[i][1], 0],
                           [nodes[j][0], nodes[j][1], 0],
                           color=PANEL_EDGE, stroke_width=3) for i, j in edges])
        ng, nl = VGroup(), VGroup()
        for (x, y), name, col in zip(nodes, names, cols):
            ng.add(Dot([x, y, 0], radius=0.14, color=col))
            nl.add(txt(name, size=20, color=col, weight=BOLD, font=MONO)
                   .move_to([x, y + 0.34, 0]))
        glab = txt("shared device links cards", size=22, color=MUTED,
                   font=MONO).move_to([3.6, -2.55, 0])
        self.play(FadeIn(eg), FadeIn(ng), FadeIn(nl), FadeIn(glab), run_time=0.8)
        self.say("Plus device fingerprints and shared-account graph links.")
        self.wait(1.5)
        self.finish(3)
        self.clear(head, lpan, ltitle, bars, blabs, stats, eg, ng, nl, glab)

    # -- 04 model -------------------------------------------------------------------
    def model_scene(self):
        self.mark("04")
        head = header("MODEL", "GBDT baseline first, sequence model later")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        gbdt = card(-3.5, 0.55, 5.6, 2.7, [
            ("gradient-boosted trees", 28, GREEN, True),
            ("strong on tabular velocity features", 23, INK, False),
            ("fast · debuggable · calibratable", 23, MUTED, False),
        ])
        seq = card(3.5, 0.55, 5.6, 2.7, [
            ("sequence model (later)", 28, PURPLE, True),
            ("reads raw transaction history", 23, INK, False),
            ("only if it beats GBDT in budget", 23, MUTED, False),
        ])
        arrow = Arrow([-0.55, 0.55, 0], [0.55, 0.55, 0], color=YELLOW,
                      stroke_width=6, buff=0.02,
                      max_tip_length_to_length_ratio=0.3)
        self.play(FadeIn(gbdt, shift=UP * 0.15), run_time=0.7)
        self.say("Baseline: gradient-boosted trees on engineered features.")
        self.play(Create(arrow), FadeIn(seq, shift=UP * 0.15), run_time=0.8)
        self.say("A sequence model is an upgrade, not the starting point.")
        # latency budget bar (illustrative split, computed total)
        blab = txt("latency budget (illustrative split)", size=23, color=MUTED,
                   font=MONO).move_to([-3.4, -1.25, 0])
        segs, slabs = VGroup(), VGroup()
        x = -6.0
        cols = [BLUE, GREEN, ORANGE, PURPLE]
        for (name, ms), col in zip(LATENCY, cols):
            w = ms / 100 * 9.0
            box = Rectangle(width=w, height=0.62, stroke_color=col,
                            stroke_width=2, fill_color=col, fill_opacity=0.55)
            box.move_to([x + w / 2, -1.95, 0])
            segs.add(box)
            slabs.add(txt(f"{name}\n{ms} ms", size=20, color=col, weight=BOLD,
                          font=MONO).move_to([x + w / 2, -2.62, 0]))
            x += w
        total = chip(f"total {LATENCY_TOTAL} ms < 100 ms", YELLOW, w=4.3,
                     h=0.7, size=26).move_to([4.35, -1.95, 0])
        self.play(FadeIn(blab), FadeIn(segs), FadeIn(slabs), FadeIn(total),
                  run_time=0.9)
        self.say("Every feature fetch and model call spends the same budget.")
        self.wait(1.5)
        self.finish(4)
        self.clear(head, gbdt, seq, arrow, blab, segs, slabs, total)

    # -- 05 imbalance -----------------------------------------------------------------
    def imbalance_scene(self):
        self.mark("05")
        head = header("IMBALANCE", "0.1% fraud: accuracy is a lie")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # dot grid: 10x10 schematic of rate, one red per 1000 -> label computed
        grid = VGroup()
        for r in range(8):
            for c in range(14):
                col = RED if (r, c) == (3, 9) else GREY
                grid.add(Dot([-5.9 + c * 0.42, 1.15 - r * 0.42, 0],
                             radius=0.1 if col == RED else 0.07, color=col))
        glab = txt("schematic: fraud is a needle", size=22, color=MUTED,
                   font=MONO).move_to([-3.15, -2.15, 0])
        self.play(FadeIn(grid), FadeIn(glab), run_time=0.8)
        calc = VGroup(
            txt(f"{N_FRAUD} fraud / {N_TXN:,} transactions = {FRAUD_RATE:.1%}",
                size=26, color=BLUE, weight=BOLD, font=MONO),
            txt(f"predict all legit: accuracy {ALL_LEGIT_ACC:.1%}",
                size=26, color=RED, weight=BOLD, font=MONO),
            txt("recall = 0  ·  fraud caught = 0", size=26, color=RED,
                weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.3, 1.05, 0])
        if calc.width > 6.2:
            calc.scale_to_fit_width(6.2)
        self.play(FadeIn(calc, shift=UP * 0.12), run_time=0.8)
        self.say("Ninety-nine point nine percent accurate, zero fraud caught.")
        op = card(3.3, -1.25, 6.3, 2.15, [
            (f"flag {FLAGGED}, catch {TP} of {N_FRAUD} fraud", 26, YELLOW, True),
            (f"recall {TP}/{N_FRAUD} = {RECALL:.0%} · precision {TP}/{FLAGGED} = {PRECISION:.0%}", 26, GREEN, True),
            (f"({FP} false alarms to review or block)", 22, MUTED, False),
        ])
        self.play(FadeIn(op, shift=UP * 0.12), run_time=0.8)
        self.say("Report P R A U C, and precision at a fixed recall.")
        self.wait(1.5)
        self.finish(5)
        self.clear(head, grid, glab, calc, op)

    # -- 06 decisioning ------------------------------------------------------------------
    def decision_scene(self):
        self.mark("06")
        head = header("DECISIONING", "Thresholds come from costs, not 0.5")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # score band allow / review / block (illustrative thresholds)
        bands = [("allow", 0.0, 0.2, GREEN), ("review", 0.2, 0.8, ORANGE),
                 ("block", 0.8, 1.0, RED)]
        band_g, band_l = VGroup(), VGroup()
        for name, lo, hi, col in bands:
            w = (hi - lo) * 11.6
            box = Rectangle(width=w, height=0.85, stroke_color=col,
                            stroke_width=3, fill_color=col, fill_opacity=0.3)
            box.move_to([-5.8 + (lo + hi) / 2 * 11.6, 1.35, 0])
            band_g.add(box)
            band_l.add(txt(name, size=26, color=col, weight=BOLD, font=MONO)
                       .move_to(box.get_center()))
        ticks = VGroup(*[txt(f"{v:.1f}", size=21, color=MUTED, font=MONO)
                         .move_to([-5.8 + v * 11.6, 0.68, 0])
                         for v in (0.0, 0.2, 0.8, 1.0)])
        blab = txt("fraud score →   (thresholds illustrative; set from costs + review capacity)",
                   size=22, color=MUTED, font=MONO).move_to([0, 2.05, 0])
        if blab.width > 12.2:
            blab.scale_to_fit_width(12.2)
        self.play(FadeIn(blab), FadeIn(band_g), FadeIn(band_l), FadeIn(ticks),
                  run_time=0.9)
        self.say("Allow, review, or block: three actions, two thresholds.")
        matrix = card(-3.4, -1.15, 6.1, 2.5, [
            ("cost matrix (per case)", 24, YELLOW, True),
            (f"miss fraud (allow):  −${COST_FN:.0f}", 24, RED, True),
            (f"false block (legit): −${COST_FP:.0f}", 24, ORANGE, True),
            (f"analyst review:      −${COST_REVIEW:.0f}", 24, BLUE, True),
        ])
        self.play(FadeIn(matrix, shift=UP * 0.12), run_time=0.8)
        math_g = VGroup(
            txt(f"block when p·${COST_FN:.0f} > (1−p)·${COST_FP:.0f}",
                size=25, color=INK, weight=BOLD, font=MONO),
            txt(f"break-even p = {COST_FP:.0f}/({COST_FN:.0f}+{COST_FP:.0f}) "
                f"= {BREAK_EVEN:.1%}", size=25, color=GREEN, weight=BOLD, font=MONO),
            txt(f"at p = {P_EX:.1f}: allow −${EXP_ALLOW:.0f} expected, "
                f"block −${EXP_BLOCK:.0f}", size=24, color=MUTED, font=MONO),
            txt("review band sized to analyst capacity", size=23, color=ORANGE,
                weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([3.55, -1.15, 0])
        if math_g.width > 5.9:
            math_g.scale_to_fit_width(5.9)
        self.play(FadeIn(math_g, shift=UP * 0.12), run_time=0.8)
        self.say("Missed fraud costs far more, so the block bar sits low.")
        self.wait(1.5)
        self.finish(6)
        self.clear(head, blab, band_g, band_l, ticks, matrix, math_g)

    # -- 07 feedback + adversarial drift ----------------------------------------------------
    def feedback_scene(self):
        self.mark("07")
        head = header("FEEDBACK LOOP", "Fraudsters adapt; labels go selective")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [("you block\npattern X", RED), ("fraudsters\nprobe + shift", ORANGE),
                 ("new pattern\nslips through", PURPLE), ("labels arrive\nweeks later", BLUE)]
        boxes, arrows = VGroup(), VGroup()
        for i, (label, col) in enumerate(steps):
            x = -4.65 + i * 3.1
            boxes.add(chip(label, col, w=2.7, h=1.25, size=25).move_to([x, 0.95, 0]))
            if i < 3:
                arrows.add(Arrow([x + 1.45, 0.95, 0], [x + 1.68, 0.95, 0],
                                 color=YELLOW, stroke_width=6, buff=0,
                                 max_tip_length_to_length_ratio=0.45))
        loop = DashedLine([4.65, 0.2, 0], [-4.65, 0.2, 0], color=YELLOW,
                          stroke_width=3, dash_length=0.14)
        loop_lab = txt("adversarial drift: the data fights back", size=24,
                       color=YELLOW, weight=BOLD, font=MONO).move_to([0, -0.25, 0])
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.12) for b in boxes],
                              lag_ratio=0.2, run_time=1.2))
        self.play(Create(arrows), Create(loop), FadeIn(loop_lab), run_time=0.8)
        self.say("Every defense teaches attackers what to change next.")
        notes = VGroup(
            chip("blocked ≠ confirmed fraud (no label!)", RED, w=6.1, h=0.7, size=25),
            chip("probe: allow a tiny slice to learn", GREEN, w=6.1, h=0.7, size=25),
        ).arrange(RIGHT, buff=0.35).move_to([0, -1.55, 0])
        if notes.width > 12.4:
            notes.scale_to_fit_width(12.4)
        sub = txt("selective labels: you only learn from what you let through + analyst reviews",
                  size=22, color=MUTED, font=MONO).move_to([0, -2.35, 0])
        if sub.width > 12.2:
            sub.scale_to_fit_width(12.2)
        self.play(FadeIn(notes), FadeIn(sub), run_time=0.8)
        self.say("And blocked cases never reveal the true label.")
        self.wait(1.5)
        self.finish(7)
        self.clear(head, boxes, arrows, loop, loop_lab, notes, sub)

    # -- 08 monitoring -----------------------------------------------------------------------
    def monitoring_scene(self):
        self.mark("08")
        head = header("MONITORING", "Leading signals now, chargebacks later")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # two schematic score-distribution curves as polylines
        def curve(cx, cy, shift, col):
            pts = []
            for i in range(41):
                x = -1.6 + i * 0.08
                y = 1.5 * np.exp(-((x - shift) ** 2) / 0.55)
                pts.append([cx + x, cy + y, 0])
            g = VGroup()
            for a, b in zip(pts[:-1], pts[1:]):
                g.add(Line(a, b, color=col, stroke_width=4))
            return g
        lpan = panel(6.1, 3.9).move_to([-3.3, -0.25, 0])
        ltitle = txt("score distribution (schematic)", size=23, color=BLUE,
                     weight=BOLD, font=MONO).move_to([-3.3, 1.42, 0])
        base = Line([-5.5, -1.55, 0], [-1.1, -1.55, 0], color=PANEL_EDGE,
                    stroke_width=3)
        c_old = curve(-3.3, -1.55, -0.55, GREY)
        c_new = curve(-3.3, -1.55, 0.45, RED)
        lab_old = txt("last month", size=21, color=GREY, font=MONO).move_to([-4.6, 0.35, 0])
        lab_new = txt("today: shifted!", size=21, color=RED, weight=BOLD,
                      font=MONO).move_to([-2.0, 0.35, 0])
        self.play(FadeIn(lpan), FadeIn(ltitle), FadeIn(base), run_time=0.6)
        self.play(Create(c_old), FadeIn(lab_old), run_time=0.9)
        self.play(Create(c_new), FadeIn(lab_new), run_time=0.9)
        self.say("Watch the score distribution move before losses confirm it.")
        notes = VGroup(
            txt("daily: approval / review / block rates", size=24, color=GREEN,
                weight=BOLD, font=MONO),
            txt("daily: feature drift + missing values", size=24, color=BLUE,
                weight=BOLD, font=MONO),
            txt("weekly+: precision on reviewed cases", size=24, color=ORANGE,
                weight=BOLD, font=MONO),
            txt("weeks later: chargeback rate (truth)", size=24, color=RED,
                weight=BOLD, font=MONO),
            txt("retrain matured · shadow · rollback",
                size=22, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([3.45, -0.25, 0])
        if notes.width > 6.1:
            notes.scale_to_fit_width(6.1)
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.say("Retrain on matured labels; shadow-test before switching.")
        self.wait(1.5)
        self.finish(8)
        self.clear(head, lpan, ltitle, base, c_old, c_new, lab_old, lab_new, notes)

    # -- 09 trap -------------------------------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAP", "Leakage + training only on blocked cases")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        leak = card(-3.4, 0.45, 6.0, 3.1, [
            ("post-transaction features", 26, RED, True),
            ("chargeback_reason", 25, INK, True),
            ("analyst_notes · refund_flag", 25, INK, True),
            ("exist only AFTER the decision", 23, RED, True),
            ("offline: looks perfect · live: absent", 22, MUTED, False),
        ])
        blocked = card(3.4, 0.45, 6.0, 3.1, [
            ("train on blocked only", 26, ORANGE, True),
            ("labels = yesterday's rules", 25, INK, True),
            ("allowed fraud never sampled", 25, INK, True),
            ("model learns to imitate the old system", 22, MUTED, False),
        ])
        self.play(FadeIn(leak, shift=UP * 0.15), run_time=0.7)
        self.say("Chargeback reasons leak the answer from the future.")
        self.play(FadeIn(blocked, shift=UP * 0.15), run_time=0.7)
        self.say("Blocked-only training just clones the old rules.")
        cross = VGroup()
        for cx in (-0.85, 5.95):
            cross.add(Line([cx - 0.28, 2.28, 0], [cx + 0.28, 1.72, 0],
                           color=RED, stroke_width=8))
            cross.add(Line([cx - 0.28, 1.72, 0], [cx + 0.28, 2.28, 0],
                           color=RED, stroke_width=8))
        fix = chip("point-in-time correct features + representative labels",
                   GREEN, w=10.6, h=0.75, size=27).move_to([0, -1.95, 0])
        self.play(Create(cross), run_time=0.7)
        self.play(FadeIn(fix), run_time=0.6)
        self.say("Fix: features as of decision time, labels from all traffic.")
        self.wait(1.4)
        self.finish(9)
        self.clear(head, leak, blocked, cross, fix)

    # -- 10 recap ---------------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("FRAMEWORK RECAP", "Say it in this order")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [("1 clarify", "latency · scale", BLUE),
                 ("2 labels", "delay · maturity", PURPLE),
                 ("3 features", "velocity · graph", ORANGE),
                 ("4 model", "GBDT → sequence", GREEN),
                 ("5 metric", "PR-AUC · P@R", YELLOW),
                 ("6 thresholds", "costs · capacity", RED),
                 ("7 monitor", "drift · retrain", BLUE)]
        row = VGroup()
        for i, (name, sub, col) in enumerate(steps):
            box = panel(1.68, 1.85)
            rows = VGroup(txt(name, size=23, color=col, weight=BOLD, font=MONO),
                          txt(sub, size=18, color=MUTED, font=MONO))
            rows.arrange(DOWN, buff=0.22)
            if rows.width > 1.55:
                rows.scale_to_fit_width(1.55)
            rows.move_to(box.get_center())
            row.add(VGroup(box, rows))
            if i < len(steps) - 1:
                row.add(txt("→", size=26, color=YELLOW, weight=BOLD))
        row.arrange(RIGHT, buff=0.12).move_to([0, 0.85, 0])
        if row.width > 12.6:
            row.scale_to_fit_width(12.6)
        self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.12) for s in row],
                              lag_ratio=0.12, run_time=1.6))
        self.say("Clarify, labels, features, model, metric, thresholds, monitor.")
        trap = chip("name the trap: leakage + selective labels", RED, w=9.2,
                    h=0.72, size=27).move_to([0, -0.55, 0])
        self.play(FadeIn(trap), run_time=0.6)
        q = txt("Follow-up: analysts can review only 500 cases/day —\n"
                "how exactly do you set the review band?",
                size=29, weight=BOLD).move_to([0, -1.75, 0])
        if q.width > 12.2:
            q.scale_to_fit_width(12.2)
        self.play(FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("How would you size the review band to analyst capacity?")
        end = txt("Fraud Detection — 49 / 50", size=23, color=MUTED,
                  font=MONO).move_to([0, -2.85, 0])
        self.play(FadeIn(end), run_time=0.5)
        self.finish(10)
        self.clear(head, row, trap, q, end, run_time=0.6)
        self.wait(0.2)
