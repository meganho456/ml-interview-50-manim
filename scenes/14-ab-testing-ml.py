"""
ML Interview 50, #14: A/B Testing for ML Features.

Render a draft (720p) from the folder containing this file:
    manim -qm 14-ab-testing-ml.py AbTestingVideo
Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 14-ab-testing-ml.py AbTestingVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is shown
as on-screen captions. The voiced final muxes the generic synthetic
(Kokoro af_heart, speed 1.0, time-compressed 1.09x) narration segments in the manifest onto this
render. That voice is not Megan's voice and not a clone of it.

Accuracy notes: illustrative conversion rates pA=10.0%, pB=10.4%
(difference +0.40 percentage points = +4% relative). Every confidence
interval shown is computed in code as diff +/- 1.96*SE with
SE = sqrt(pA(1-pA)/n + pB(1-pB)/n) for equal arm sizes n. The planned
sample size uses the standard two-proportion normal approximation
n/arm = (1.96+0.842)^2 * (pA(1-pA)+pB(1-pB)) / (pB-pA)^2  (~90k/arm)
for two-sided alpha=0.05 and 80% power. Guardrail, p-value-path and
novelty numbers are labelled illustrative.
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

# Segment durations (s), tuned to the Kokoro segment lengths + a short beat.
SEG = [8.15, 12.95, 12.25, 11.75, 12.05, 12.5, 13.15, 12.05, 13.4, 12.75]

PA, PB = 0.100, 0.104
DIFF_PP = (PB - PA) * 100  # +0.40 percentage points


def ci_pp(n):
    """95% CI for the difference, in percentage points, n users per arm."""
    se = math.sqrt(PA * (1 - PA) / n + PB * (1 - PB) / n)
    half = 1.96 * se * 100
    return DIFF_PP - half, DIFF_PP + half


def planned_n():
    return (1.96 + 0.842) ** 2 * (PA * (1 - PA) + PB * (1 - PB)) / (PB - PA) ** 2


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


class AbTestingVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()
        self.randomize_scene()
        self.metric_scene()
        self.ci_scene()
        self.guardrail_scene()
        self.power_scene()
        self.peeking_scene()
        self.novelty_scene()
        self.interference_scene()
        self.recap_scene()

    # -- 01 title / hook ----------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge, title_row, hook = self.title_card(
            "ML INTERVIEW 50   •   EXPERIMENTATION", "14.",
            "A/B Testing for ML Features",
            "Offline AUC is up — ship the new model?")
        auc = chip("AUC 0.90 → 0.92", GREEN, w=3.4, h=0.8, size=33)
        auc.move_to([-3.6, -0.35, 0])
        sub = txt("offline, logged data", size=24, color=MUTED)
        sub.move_to([-3.6, -1.15, 0])
        arrow = Arrow([-1.55, -0.35, 0], [-0.35, -0.35, 0], color=YELLOW,
                      stroke_width=5, buff=0)
        ship = chip("SHIP IT?", YELLOW, w=2.2, h=0.8, size=33)
        ship.move_to([1.15, -0.35, 0])
        notyet = chip("NOT YET", RED, w=2.2, h=0.8, size=33)
        notyet.move_to([3.85, -0.35, 0])
        cross = VGroup(
            Line([0.25, -0.78, 0], [2.05, 0.08, 0], color=RED, stroke_width=6),
            Line([0.25, 0.08, 0], [2.05, -0.78, 0], color=RED, stroke_width=6),
        )
        note = txt("real users can still say no",
                   size=25, color=MUTED)
        note.move_to([2.45, -1.15, 0])
        self.play(FadeIn(auc, shift=UP * 0.15), FadeIn(sub), run_time=0.7)
        self.play(Create(arrow), FadeIn(ship, shift=UP * 0.15), run_time=0.7)
        self.play(Create(cross), FadeIn(notyet, shift=UP * 0.15),
                  FadeIn(note), run_time=0.7)
        self.say("Offline AUC is up. Ship it? Not yet.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, title_row, hook, auc, sub, arrow, ship, notyet,
                   cross, note)

    # -- 02 randomization ----------------------------------------------------
    def randomize_scene(self):
        self.mark("02")
        head = header("THE SETUP", "Randomize users: A = current, B = new model")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # user pool, left
        pool_lab = txt("incoming users", size=24, color=MUTED, weight=BOLD)
        pool_lab.move_to([-5.15, 1.95, 0])
        pool = VGroup()
        for r in range(4):
            for c in range(4):
                pool.add(Dot([-5.85 + c * 0.47, 1.35 - r * 0.47, 0],
                             radius=0.13, color=MUTED))
        hash_box = panel(2.5, 1.05).move_to([-5.15, -1.15, 0])
        hash_lab = VGroup(
            txt("hash(user_id)", size=25, color=YELLOW, weight=BOLD, font=MONO),
            txt("stable assignment", size=20, color=MUTED),
        ).arrange(DOWN, buff=0.1).move_to(hash_box.get_center())
        self.play(FadeIn(pool_lab), LaggedStart(
            *[FadeIn(d) for d in pool], lag_ratio=0.04, run_time=0.9))
        self.say("Randomly assign each user — usually by a stable user ID.")
        self.play(FadeIn(hash_box), FadeIn(hash_lab, shift=UP * 0.1),
                  run_time=0.6)
        # A / B panels
        groups = []
        for x, name, sub, color in [
                (-0.85, "A · CONTROL", "current model", BLUE),
                (3.85, "B · TREATMENT", "new ML feature", GREEN)]:
            p = panel(4.1, 3.9).move_to([x, 0.05, 0])
            t = txt(name, size=27, color=color, weight=BOLD, font=MONO)
            t.move_to([x, 1.62, 0])
            s = txt(sub, size=22, color=MUTED)
            s.move_to([x, 1.18, 0])
            dots = VGroup()
            for r in range(4):
                for c in range(6):
                    dots.add(Dot([x - 1.35 + c * 0.54, 0.55 - r * 0.54, 0],
                                 radius=0.14, color=color))
            groups.append(VGroup(p, t, s, dots))
        arr_a = Arrow([-3.75, 0.75, 0], [-3.05, 0.75, 0], color=BLUE,
                      stroke_width=5, buff=0)
        arr_b = Arrow([-3.75, -0.55, 0], [1.65, -0.55, 0], color=GREEN,
                      stroke_width=5, buff=0)
        # route B arrow under A panel visually via elbow
        arr_b = VGroup(
            Line([-3.85, -1.15, 0], [-3.85, -2.18, 0], color=GREEN,
                 stroke_width=5),
            Line([-3.85, -2.18, 0], [3.85, -2.18, 0], color=GREEN,
                 stroke_width=5),
            Arrow([3.85, -2.18, 0], [3.85, -1.92, 0], color=GREEN,
                  stroke_width=5, buff=0),
        )
        self.play(FadeIn(groups[0][0]), FadeIn(groups[0][1]),
                  FadeIn(groups[0][2]), Create(arr_a), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(d) for d in groups[0][3]],
                              lag_ratio=0.03, run_time=0.9))
        self.play(FadeIn(groups[1][0]), FadeIn(groups[1][1]),
                  FadeIn(groups[1][2]), Create(arr_b), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(d) for d in groups[1][3]],
                              lag_ratio=0.03, run_time=0.9))
        note = txt("randomization balances confounders — in expectation",
                   size=24, color=YELLOW, weight=BOLD)
        note.move_to([0.9, -2.68, 0])
        self.play(FadeIn(note, shift=UP * 0.1), run_time=0.5)
        self.say("A sees the current model, B the new one — groups comparable.")
        self.wait(3.2)
        self.finish(2)
        self.clear(head, pool_lab, pool, hash_box, hash_lab, arr_a, arr_b,
                   note, *groups)

    # -- 03 primary metric ---------------------------------------------------
    def metric_scene(self):
        self.mark("03")
        head = header("PRIMARY METRIC", "Pre-register one metric that matters")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # bars on a 0-12% scale, x from -5.6 to 0.4
        x0, scale = -5.6, 6.0 / 12.0
        axis = Line([x0, -1.55, 0], [x0 + 12 * scale, -1.55, 0],
                    color=PANEL_EDGE, stroke_width=3)
        ticks = VGroup()
        for v in (0, 4, 8, 12):
            lab = txt(f"{v}%", size=20, color=MUTED, font=MONO)
            lab.move_to([x0 + v * scale, -1.88, 0])
            ticks.add(lab, Line([x0 + v * scale, -1.62, 0],
                                [x0 + v * scale, -1.48, 0],
                                color=PANEL_EDGE, stroke_width=2))
        axlab = txt("conversion rate (axis from 0 — no zoom trick)",
                    size=21, color=MUTED)
        axlab.move_to([-2.6, -2.35, 0])
        bars = []
        for y, name, rate, color in [(1.05, "A", 10.0, BLUE),
                                     (-0.15, "B", 10.4, GREEN)]:
            bar = RoundedRectangle(corner_radius=0.08, width=rate * scale,
                                   height=0.72, stroke_width=0,
                                   fill_color=color, fill_opacity=0.85)
            bar.move_to([x0 + rate * scale / 2, y, 0])
            lab = txt(f"{name}  {rate:.1f}%", size=25, color=color,
                      weight=BOLD, font=MONO)
            lab.move_to([x0 + rate * scale + 1.02, y, 0])
            bars.append(VGroup(bar, lab))
        self.play(FadeIn(axis), FadeIn(ticks), FadeIn(axlab), run_time=0.5)
        self.play(FadeIn(bars[0], shift=RIGHT * 0.2), run_time=0.7)
        self.say("One primary metric, chosen in advance: conversion rate.")
        self.wait(1.8)
        self.play(FadeIn(bars[1], shift=RIGHT * 0.2), run_time=0.7)
        card = panel(4.6, 3.3).move_to([3.95, 0.35, 0])
        lines = VGroup(
            txt("difference", size=22, color=MUTED),
            txt("+0.40 pp", size=44, color=GREEN, weight=BOLD, font=MONO),
            txt("percentage points", size=22, color=MUTED),
            txt("= +4% relative", size=25, color=YELLOW, font=MONO),
            txt("10.4% − 10.0%", size=23, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.16).move_to(card.get_center())
        self.play(FadeIn(card), FadeIn(lines, shift=UP * 0.12), run_time=0.7)
        self.say("10.4% vs 10.0% is +0.40 percentage points.")
        self.wait(3.2)
        self.finish(3)
        self.clear(head, axis, ticks, axlab, card, lines, *bars)

    # -- 04 CI narrowing (main moving mechanism) -----------------------------
    def ci_state(self, n):
        lo, hi = ci_pp(n)
        conv_a, conv_b = int(round(n * PA)), int(round(n * PB))
        # left: counters
        rows = VGroup(
            txt(f"n / arm     {n:,}", size=27, weight=BOLD, font=MONO),
            txt(f"A conv.     {conv_a:,}  (10.0%)", size=25, color=BLUE,
                font=MONO),
            txt(f"B conv.     {conv_b:,}  (10.4%)", size=25, color=GREEN,
                font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT)
        rows.move_to([-3.85, 0.55, 0])
        # right: CI plot, x maps -3..+3 pp to 1.15..5.95
        def cx(v):
            return 3.55 + v * 0.80
        y = 0.55
        col = GREEN if lo > 0 else ORANGE
        interval = VGroup(
            Line([cx(lo), y, 0], [cx(hi), y, 0], color=col, stroke_width=9),
            Line([cx(lo), y - 0.28, 0], [cx(lo), y + 0.28, 0], color=col,
                 stroke_width=5),
            Line([cx(hi), y - 0.28, 0], [cx(hi), y + 0.28, 0], color=col,
                 stroke_width=5),
            Dot([cx(DIFF_PP), y, 0], radius=0.13, color=YELLOW),
        )
        lab = txt(f"95% CI  [{lo:+.2f}, {hi:+.2f}] pp", size=26, color=col,
                  weight=BOLD, font=MONO)
        lab.move_to([3.55, 1.30, 0])
        verdict = txt("crosses 0 — not conclusive" if lo <= 0
                      else "excludes 0 — at this n",
                      size=23, color=col)
        verdict.move_to([4.35, -0.35, 0])
        return VGroup(rows, interval, lab, verdict)

    def ci_scene(self):
        self.mark("04")
        head = header("THE MECHANISM", "More users → a sharper estimate")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(5.5, 3.9).move_to([-3.85, 0.25, 0])
        rpan = panel(5.5, 3.9).move_to([3.55, 0.25, 0])
        lt = txt("live counters", size=24, color=YELLOW, weight=BOLD)
        lt.move_to([-5.15, 1.92, 0])
        rt = txt("difference B − A", size=24, color=YELLOW, weight=BOLD)
        rt.move_to([2.35, 1.92, 0])

        def cx(v):
            return 3.55 + v * 0.80
        axis = Line([cx(-3), -1.15, 0], [cx(3), -1.15, 0],
                    color=PANEL_EDGE, stroke_width=3)
        zero = DashedLine([cx(0), -1.15, 0], [cx(0), 1.75, 0], color=RED,
                          stroke_width=3, dash_length=0.11)
        zlab = txt("0 = no effect", size=20, color=RED, font=MONO)
        zlab.move_to([cx(0), -1.5, 0])
        ticks = VGroup()
        for v in (-3, 3):
            lab = txt(f"{v:+.1f}", size=19, color=MUTED, font=MONO)
            lab.move_to([cx(v), -1.5, 0])
            ticks.add(lab)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), FadeIn(rt),
                  FadeIn(axis), FadeIn(zero), FadeIn(zlab), FadeIn(ticks),
                  run_time=0.6)
        state = self.ci_state(1000)
        self.play(FadeIn(state), run_time=0.7)
        self.say("With 1,000 users per arm, the interval is wide.")
        for n in (5000, 20000, 50000):
            new = self.ci_state(n)
            self.play(FadeTransform(state, new), run_time=1.7)
            state = new
            self.wait(0.45)
            if n == 20000:
                self.say("Width shrinks like 1 / √n as users accumulate.")
        self.say("At 50,000 per arm it just excludes zero.")
        note = txt("illustrative path at fixed 10.0% vs 10.4%",
                   size=20, color=MUTED)
        note.move_to([-3.85, -1.35, 0])
        self.play(FadeIn(note), run_time=0.4)
        self.finish(4)
        self.clear(head, lpan, rpan, lt, rt, axis, zero, zlab, ticks, note,
                   state)

    # -- 05 guardrails --------------------------------------------------------
    def guardrail_scene(self):
        self.mark("05")
        head = header("GUARDRAILS", "A primary-metric win can still be a no-ship")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards_data = [
            ("conversion", "+0.40 pp", "primary ✓", GREEN),
            ("p95 latency", "180 → 245 ms", "guardrail ✗", RED),
            ("error rate", "0.20% → 0.21%", "watch ~", ORANGE),
            ("complaints /10k", "12 → 19", "guardrail ✗", RED),
        ]
        cards = []
        for j, (name, val, tag, color) in enumerate(cards_data):
            x = -4.72 + j * 3.15
            card = panel(2.95, 3.15).move_to([x, 0.25, 0])
            t = txt(name, size=23, color=MUTED, weight=BOLD)
            if t.width > 2.7:
                t.scale_to_fit_width(2.7)
            t.move_to([x, 1.35, 0])
            v = txt(val, size=27, color=color, weight=BOLD, font=MONO)
            if v.width > 2.7:
                v.scale_to_fit_width(2.7)
            v.move_to([x, 0.45, 0])
            g = chip(tag, color, w=2.15, h=0.58, size=22)
            g.move_to([x, -0.65, 0])
            cards.append(VGroup(card, t, v, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.22, run_time=1.4))
        self.say("Guardrails must not degrade: latency, errors, complaints.")
        note = txt("illustrative dashboard — thresholds set before launch",
                   size=22, color=MUTED)
        note.move_to([0, -1.85, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.wait(4.2)
        self.say("Slower for everyone? That win is not a ship.")
        self.wait(2.6)
        self.finish(5)
        self.clear(head, note, *cards)

    # -- 06 power / pre-registration -----------------------------------------
    def power_scene(self):
        self.mark("06")
        head = header("BEFORE LAUNCH", "Pre-register: metric, MDE, duration")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        items = [
            ("primary metric", "conversion rate", BLUE),
            ("MDE", "0.40 pp", GREEN),
            ("α / power", "0.05 / 80%", YELLOW),
            ("guardrails", "latency+complaints", ORANGE),
        ]
        cards = []
        for j, (name, val, color) in enumerate(items):
            x = -4.72 + j * 3.15
            card = panel(2.95, 1.95).move_to([x, 1.25, 0])
            t = txt(name, size=22, color=MUTED, weight=BOLD)
            t.move_to([x, 1.78, 0])
            v = txt(val, size=25, color=color, weight=BOLD, font=MONO)
            if v.width > 2.7:
                v.scale_to_fit_width(2.7)
            v.move_to([x, 1.08, 0])
            cards.append(VGroup(card, t, v))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.2, run_time=1.2))
        self.say("Choose the smallest effect worth detecting — the MDE.")
        self.wait(1.8)
        n_req = planned_n()
        big = chip(f"n ≈ {n_req:,.0f} / arm", YELLOW, w=4.3, h=0.85, size=36)
        big.move_to([-3.3, -0.55, 0])
        formula = txt("small effects need big samples", size=23, color=MUTED)
        formula.move_to([-3.3, -1.35, 0])
        self.play(FadeIn(big, shift=UP * 0.12), FadeIn(formula), run_time=0.7)
        # calendar week
        days = VGroup()
        for j, d in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
            x = 1.55 + j * 0.72
            box = RoundedRectangle(corner_radius=0.09, width=0.64, height=0.72,
                                   stroke_color=YELLOW if j >= 5 else PANEL_EDGE,
                                   stroke_width=2.5,
                                   fill_color=YELLOW if j >= 5 else PANEL,
                                   fill_opacity=0.22 if j >= 5 else 0.92)
            box.move_to([x, -0.55, 0])
            lab = txt(d, size=18, color=YELLOW if j >= 5 else MUTED,
                      weight=BOLD, font=MONO)
            lab.move_to(box.get_center())
            days.add(VGroup(box, lab))
        dlab = txt("cover full cycles — weekdays + weekend", size=22,
                   color=MUTED)
        dlab.move_to([3.7, -1.35, 0])
        self.play(LaggedStart(*[FadeIn(d) for d in days], lag_ratio=0.1,
                              run_time=1.0))
        self.play(FadeIn(dlab), run_time=0.4)
        self.say("Then fix sample size and duration before you start.")
        self.wait(3.4)
        self.finish(6)
        self.clear(head, big, formula, days, dlab, *cards)

    # -- 07 trap: peeking ------------------------------------------------------
    def peeking_scene(self):
        self.mark("07")
        head = header("TRAP 1 · PEEKING", "Stop at the first p < 0.05 and you lie to yourself")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # plot: x day 1..14 -> -5.6..2.2 ; y p 0..0.4 -> -1.7..1.75
        def px(d):
            return -5.6 + (d - 1) / 13 * 7.8

        def py(p):
            return -1.7 + p / 0.4 * 3.45
        axis = VGroup(
            Line([px(1), py(0), 0], [px(14), py(0), 0], color=PANEL_EDGE,
                 stroke_width=3),
            Line([px(1), py(0), 0], [px(1), py(0.4), 0], color=PANEL_EDGE,
                 stroke_width=3),
        )
        thresh = DashedLine([px(1), py(0.05), 0], [px(14), py(0.05), 0],
                            color=RED, stroke_width=3, dash_length=0.12)
        tlab = txt("p = 0.05", size=21, color=RED, weight=BOLD, font=MONO)
        tlab.move_to([px(12.6), py(0.05) + 0.3, 0])
        xlab = txt("day of experiment →", size=21, color=MUTED)
        xlab.move_to([0.95, -2.15, 0])
        ylab = txt("p-value", size=21, color=MUTED)
        ylab.rotate(1.5708).move_to([-6.05, 0.05, 0])
        self.play(FadeIn(axis), FadeIn(thresh), FadeIn(tlab), FadeIn(xlab),
                  FadeIn(ylab), run_time=0.6)
        pvals = [0.34, 0.27, 0.31, 0.19, 0.11, 0.043, 0.08, 0.14,
                 0.09, 0.16, 0.12, 0.18, 0.15, 0.21]
        pts = [[px(d + 1), py(p), 0] for d, p in enumerate(pvals)]
        line = curve(pts, YELLOW, width=5)
        dots = VGroup(*[Dot(p, radius=0.075, color=YELLOW) for p in pts])
        self.play(Create(line), FadeIn(dots), run_time=1.8)
        self.say("Check daily, and p wanders — sometimes below 0.05.")
        self.wait(1.6)
        stop = chip("STOP! p=0.043", RED, w=2.7, h=0.68, size=26)
        stop.move_to([px(6), py(0.043) - 0.75, 0])
        ring = Dot(pts[5], radius=0.22, color=RED, fill_opacity=0,
                   stroke_width=4)
        self.play(FadeIn(ring), FadeIn(stop, shift=UP * 0.12), run_time=0.6)
        self.wait(1.2)
        card = panel(3.9, 3.5).move_to([4.35, 0.15, 0])
        lines = VGroup(
            txt("false-positive", size=25, color=RED, weight=BOLD),
            txt("rate  >>  5%", size=34, color=RED, weight=BOLD, font=MONO),
            txt("fixed horizon, or", size=22, color=MUTED),
            txt("sequential testing", size=22, color=MUTED),
            txt("(illustrative p path)", size=19, color=MUTED),
        ).arrange(DOWN, buff=0.18).move_to(card.get_center())
        self.play(FadeIn(card), FadeIn(lines, shift=UP * 0.12), run_time=0.7)
        self.say("Optional stopping inflates false positives well above 5%.")
        self.wait(3.2)
        self.finish(7)
        self.clear(head, axis, thresh, tlab, xlab, ylab, line, dots, stop,
                   ring, card, lines)

    # -- 08 trap: novelty ------------------------------------------------------
    def novelty_scene(self):
        self.mark("08")
        head = header("TRAP 2 · NOVELTY", "New can look better — briefly")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # plot effect pp 0..1.0 over weeks 1..6 ; x -5.6..1.6, y -1.6..1.8
        def px(w):
            return -5.6 + (w - 1) / 5 * 7.2

        def py(e):
            return -1.6 + e / 1.0 * 3.4
        axis = VGroup(
            Line([px(1), py(0), 0], [px(6), py(0), 0], color=PANEL_EDGE,
                 stroke_width=3),
            Line([px(1), py(0), 0], [px(1), py(1.0), 0], color=PANEL_EDGE,
                 stroke_width=3),
            DashedLine([px(1), py(0.2), 0], [px(6), py(0.2), 0], color=MUTED,
                       stroke_width=2.5, dash_length=0.11),
        )
        xlab = txt("week →", size=21, color=MUTED)
        xlab.move_to([-2.0, -2.05, 0])
        ylab = txt("effect (pp)", size=21, color=MUTED)
        ylab.rotate(1.5708).move_to([-6.05, 0.1, 0])
        stable = txt("settled effect ≈ +0.2 pp", size=21, color=MUTED)
        stable.move_to([px(4.55), py(0.2) - 0.38, 0])
        self.play(FadeIn(axis), FadeIn(xlab), FadeIn(ylab), FadeIn(stable),
                  run_time=0.6)
        eff = [0.9, 0.65, 0.45, 0.32, 0.24, 0.2]
        pts = [[px(w + 1), py(e), 0] for w, e in enumerate(eff)]
        line = curve(pts, ORANGE, width=5)
        dots = VGroup(*[Dot(p, radius=0.09, color=ORANGE) for p in pts])
        self.play(Create(line), FadeIn(dots), run_time=1.6)
        self.say("Week one says +0.9 — that can be novelty, not value.")
        self.wait(1.4)
        w1 = chip("week 1: +0.90 pp", ORANGE, w=3.1, h=0.62, size=24)
        w1.move_to([px(1.7), py(0.9) + 0.55, 0])
        self.play(FadeIn(w1, shift=UP * 0.1), run_time=0.5)
        card = panel(4.15, 3.5).move_to([4.15, 0.15, 0])
        lines = VGroup(
            txt("check before", size=24, color=YELLOW, weight=BOLD),
            txt("extrapolating:", size=24, color=YELLOW, weight=BOLD),
            txt("effect over time", size=23),
            txt("new vs returning users", size=23),
            txt("(illustrative decay)", size=19, color=MUTED),
        ).arrange(DOWN, buff=0.2).move_to(card.get_center())
        self.play(FadeIn(card), FadeIn(lines, shift=UP * 0.12), run_time=0.7)
        self.say("Track the effect over time, and new vs returning users.")
        self.wait(3.0)
        self.finish(8)
        self.clear(head, axis, xlab, ylab, stable, line, dots, w1, card,
                   lines)

    # -- 09 trap: interference -------------------------------------------------
    def interference_scene(self):
        self.mark("09")
        head = header("TRAP 3 · INTERFERENCE", "When B users change A's outcome")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # network of mixed A/B nodes with crossing edges, left
        pos = [(-5.3, 1.3), (-4.1, 1.65), (-2.9, 1.25), (-5.5, 0.15),
               (-4.2, 0.35), (-3.0, 0.0), (-5.2, -1.05), (-4.0, -0.85),
               (-2.9, -1.2)]
        cols = [BLUE, GREEN, BLUE, GREEN, BLUE, GREEN, GREEN, BLUE, GREEN]
        edges = VGroup()
        for a, b in [(0, 1), (1, 2), (0, 3), (1, 4), (2, 5), (3, 4), (4, 5),
                     (3, 6), (4, 7), (5, 8), (6, 7), (7, 8), (1, 5), (3, 7)]:
            edges.add(Line([*pos[a], 0], [*pos[b], 0], color=PANEL_EDGE,
                           stroke_width=2.5))
        nodes = VGroup()
        for (x, y), c in zip(pos, cols):
            nodes.add(Dot([x, y, 0], radius=0.24, color=c))
            lab = txt("A" if c == BLUE else "B", size=20, color=BG,
                      weight=BOLD, font=MONO)
            lab.move_to([x, y, 0])
            nodes.add(lab)
        nlab = txt("marketplace · social graph · shared inventory",
                   size=21, color=MUTED)
        if nlab.width > 5.2:
            nlab.scale_to_fit_width(5.2)
        nlab.move_to([-4.0, -1.85, 0])
        self.play(Create(edges), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(n) for n in nodes], lag_ratio=0.05,
                              run_time=0.9))
        self.play(FadeIn(nlab), run_time=0.4)
        self.say("If treated users affect controls, A is contaminated.")
        self.wait(1.8)
        # right: cluster randomization
        arrow = Arrow([-2.15, 0.15, 0], [-1.35, 0.15, 0], color=YELLOW,
                      stroke_width=5, buff=0)
        self.play(Create(arrow), run_time=0.5)
        clusters = []
        for j, (name, color) in enumerate([("region 1", BLUE),
                                           ("region 2", GREEN),
                                           ("region 3", GREEN),
                                           ("region 4", BLUE)]):
            x = 0.35 + (j % 2) * 3.3
            y = 1.05 - (j // 2) * 2.15
            box = panel(3.0, 1.85).move_to([x, y, 0])
            t = txt(name, size=22, color=color, weight=BOLD, font=MONO)
            t.move_to([x, y + 0.58, 0])
            dots = VGroup(*[Dot([x - 0.85 + c * 0.57, y - 0.28, 0],
                                radius=0.13, color=color) for c in range(4)])
            clusters.append(VGroup(box, t, dots))
        clab = txt("randomize clusters / regions / time instead",
                   size=22, color=YELLOW, weight=BOLD)
        if clab.width > 6.2:
            clab.scale_to_fit_width(6.2)
        clab.move_to([2.0, -2.48, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in clusters],
                              lag_ratio=0.2, run_time=1.2))
        self.play(FadeIn(clab), run_time=0.4)
        self.say("Then randomize clusters, regions, or time — not users.")
        self.wait(3.4)
        self.finish(9)
        self.clear(head, edges, nodes, nlab, arrow, clab, *clusters)

    # -- 10 recap ---------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Randomize, pre-register, power, don't peek")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · RANDOMIZE", "stable user ID\nA vs B", BLUE),
            ("2 · PRE-REGISTER", "primary metric\n+ guardrails", GREEN),
            ("3 · POWER IT", "MDE → n, duration\nfull cycles", YELLOW),
            ("4 · DON'T PEEK", "fixed horizon\nwatch novelty", ORANGE),
        ]
        cards = []
        for j, (title, note, color) in enumerate(steps):
            x = -4.72 + j * 3.15
            card = panel(2.95, 2.5).move_to([x, 0.95, 0])
            t = txt(title, size=24, color=color, weight=BOLD, font=MONO)
            if t.width > 2.75:
                t.scale_to_fit_width(2.75)
            t.move_to([x, 1.68, 0])
            n = txt(note, size=22, color=MUTED)
            n.move_to([x, 0.72, 0])
            cards.append(VGroup(card, t, n))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.22, run_time=1.2))
        self.say("Randomize, pre-register, power for a meaningful effect.")
        self.wait(4.6)
        qcard = panel(11.6, 1.55).move_to([0, -1.15, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Conversion rises, but latency rises too. Ship, iterate, or stop — and why?",
                size=26, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: conversion up, latency up — ship or stop?")
        end = txt("A/B Testing for ML Features — 14 / 50", size=24,
                  color=MUTED, font=MONO)
        end.move_to([0, -2.45, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.9)
        self.wait(0.4)
