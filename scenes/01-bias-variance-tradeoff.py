"""
ML Interview 50, #1: Bias-Variance Tradeoff (pilot).

Render a draft (720p) from the folder containing this file:
    manim -qm 01-bias-variance-tradeoff.py BiasVarianceVideo

Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 01-bias-variance-tradeoff.py BiasVarianceVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is
shown as on-screen captions, so this renders anywhere Manim + FFmpeg are
installed. The voiced final muxes generic synthetic (Kokoro af_heart)
narration segments (see narration manifest) onto this render; that voice
is not any real person's voice and not a clone. Segment timings below are
the measured Kokoro segment durations plus a fixed inter-segment gap, so
picture and narration stay in sync beat by beat.
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Rectangle, RoundedRectangle,
    Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# Measured Kokoro af_heart segment durations (seconds), segments 01..10.
SEG_DUR = [9.19, 11.50, 7.59, 8.00, 8.28, 11.35, 12.10, 10.56, 8.83, 9.77]
GAP = 0.75  # silence between narration segments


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


def curve_obj(points, color, width=5):
    """Smooth polyline through 2D points (list of [x, y])."""
    m = VMobject()
    m.set_points_smoothly([np.array([x, y, 0.0]) for x, y in points])
    m.set_stroke(color=color, width=width)
    m.set_fill(opacity=0)
    return m


class BaseVideo(Scene):
    def mark(self, label):
        if os.environ.get("LC_MARK"):
            print(f"MARK {label} {self.time:.2f}", flush=True)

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

    def begin_seg(self, idx):
        """idx is 1-based. Records segment start; narration starts here."""
        self.mark(f"{idx:02d}")
        self.seg_t0 = self.time
        self.seg_idx = idx

    def end_seg(self):
        """Pad with a hold so the segment lasts SEG_DUR + GAP in total."""
        target = self.seg_t0 + SEG_DUR[self.seg_idx - 1] + GAP
        remaining = target - self.time
        if remaining > 0.05:
            self.wait(remaining)

    def title_card(self, badge_text, num_text, title_text, hook_text):
        badge = txt(badge_text, size=23, color=YELLOW, weight=BOLD)
        badge.move_to([0, 2.95, 0])
        num = txt(num_text, size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt(title_text, size=50, weight=BOLD)
        if title.width > 10.5:
            title.scale_to_fit_width(10.5)
        title_row = VGroup(num, title).arrange(RIGHT, buff=0.35)
        title_row.move_to([0, 2.15, 0])
        hook = txt(hook_text, size=30, color=MUTED)
        if hook.width > 12.2:
            hook.scale_to_fit_width(12.2)
        hook.move_to([0, 1.38, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title_row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        return badge, title_row, hook


# ---- shared data for the fit scenes (segments 03-06) -----------------------
# Plot box: x in [PX0, PX1], y in [PY0, PY1]; data u in [0,1], v in [0,1].
PX0, PX1, PY0, PY1 = -5.9, 0.7, -2.35, 1.75


def px(u):
    return PX0 + u * (PX1 - PX0)


def py(v):
    return PY0 + v * (PY1 - PY0)


def truth(u):
    return 0.52 + 0.34 * math.sin(2 * math.pi * (u - 0.06))


_rng = np.random.default_rng(7)
DATA_U = np.linspace(0.05, 0.95, 14)
DATA_V = np.array([truth(u) for u in DATA_U]) + _rng.normal(0, 0.075, 14)
DATA_V = np.clip(DATA_V, 0.04, 0.96)


def sampled(fn, n=160):
    us = np.linspace(0.02, 0.98, n)
    return [[px(u), py(float(np.clip(fn(u), -0.05, 1.05)))] for u in us]


def catmull_rom(xs, ys, n=220):
    """Smooth interpolant through every data point (the overfit wiggle)."""
    pts = [(xs[0] - (xs[1] - xs[0]), ys[0])] + list(zip(xs, ys)) + \
          [(xs[-1] + (xs[-1] - xs[-2]), ys[-1])]
    out = []
    segs = len(xs) - 1
    for i in range(segs):
        p0, p1, p2, p3 = pts[i], pts[i + 1], pts[i + 2], pts[i + 3]
        steps = max(2, n // segs)
        for j in range(steps):
            t = j / steps
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t +
                       (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                       (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
                       (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                       (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append([px(x), py(float(np.clip(y, -0.05, 1.05)))])
    out.append([px(xs[-1]), py(ys[-1])])
    return out


class BiasVarianceVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_hook()
        self.seg_intuition()
        self.seg_data_and_fits()   # segments 03-06, one continuous plot
        self.seg_error_curves()    # 07
        self.seg_traps()           # 08
        self.seg_formula()         # 09
        self.seg_recap()           # 10

    # -- 01: hook ------------------------------------------------------------
    def seg_hook(self):
        self.begin_seg(1)
        badge, title_row, hook = self.title_card(
            "ML INTERVIEW 50   •   CORE CONCEPTS", "1.",
            "Bias–Variance Tradeoff",
            "Your model is 99% on train, 70% on test — what happened?")
        cards = []
        for x, label, big, color in [(-3.1, "TRAIN ACCURACY", "99%", GREEN),
                                     (3.1, "TEST ACCURACY", "70%", RED)]:
            card = panel(4.6, 2.1).move_to([x, -0.75, 0])
            lab = txt(label, size=24, color=MUTED, weight=BOLD)
            lab.move_to([x, -0.18, 0])
            val = txt(big, size=64, color=color, weight=BOLD, font=MONO)
            val.move_to([x, -1.05, 0])
            cards.append(VGroup(card, lab, val))
        self.play(FadeIn(cards[0], shift=UP * 0.2), run_time=0.7)
        self.say("99% on training data…")
        self.play(FadeIn(cards[1], shift=UP * 0.2), run_time=0.7)
        self.say("…but only 70% on the test set. What happened?")
        arrow = Arrow([-0.7, -0.75, 0], [0.7, -0.75, 0], color=YELLOW,
                      stroke_width=5, buff=0.05)
        gap = txt("the gap", size=24, color=YELLOW, weight=BOLD)
        gap.move_to([0, -0.28, 0])
        self.play(Create(arrow), FadeIn(gap, shift=UP * 0.1), run_time=0.7)
        self.say("That gap has a name: the bias–variance tradeoff.")
        self.end_seg()
        self.clear(badge, title_row, hook, cards[0], cards[1], arrow, gap)

    # -- 02: intuition --------------------------------------------------------
    def seg_intuition(self):
        self.begin_seg(2)
        head = header("THE INTUITION", "Two kinds of mistakes")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Every model makes two kinds of mistakes.")

        def mini_axes(cx, cy):
            ax = Line([cx - 1.7, cy - 0.85, 0], [cx + 1.7, cy - 0.85, 0],
                      color=PANEL_EDGE, stroke_width=3)
            ay = Line([cx - 1.7, cy - 0.85, 0], [cx - 1.7, cy + 0.95, 0],
                      color=PANEL_EDGE, stroke_width=3)
            return VGroup(ax, ay)

        # Bias card: straight line vs curved truth
        bx = -3.15
        bcard = panel(5.5, 3.9).move_to([bx, -0.35, 0])
        btitle = txt("BIAS — systematically wrong", size=27, color=ORANGE,
                     weight=BOLD).move_to([bx, 1.18, 0])
        bnote = txt("a straight line fitted to a curve", size=24, color=MUTED)
        if bnote.width > 5.0:
            bnote.scale_to_fit_width(5.0)
        bnote.move_to([bx, -1.95, 0])
        truth_mini = curve_obj(
            [[bx - 1.55 + 3.1 * u,
              -0.55 + 0.95 * (truth(u) - 0.18)] for u in np.linspace(0, 1, 60)],
            MUTED, width=3)
        line_mini = Line([bx - 1.55, -0.62, 0], [bx + 1.55, -0.30, 0],
                         color=ORANGE, stroke_width=5)
        bias_g = VGroup(bcard, btitle, bnote, mini_axes(bx, -0.45),
                        truth_mini, line_mini)
        self.play(FadeIn(bias_g, shift=UP * 0.18), run_time=0.8)
        self.say("Bias: systematically wrong — a line fitted to a curve.")
        self.wait(1.2)

        # Variance card: many jumpy fits from different training sets
        vx = 3.15
        vcard = panel(5.5, 3.9).move_to([vx, -0.35, 0])
        vtitle = txt("VARIANCE — jumpy", size=27, color=BLUE, weight=BOLD)
        vtitle.move_to([vx, 1.18, 0])
        vnote = txt("changes a lot with each training set", size=24, color=MUTED)
        if vnote.width > 5.0:
            vnote.scale_to_fit_width(5.0)
        vnote.move_to([vx, -1.95, 0])
        rng = np.random.default_rng(3)
        jumpy = VGroup()
        for k in range(5):
            ph = rng.uniform(-0.5, 0.5)
            amp = rng.uniform(0.55, 1.15)
            jumpy.add(curve_obj(
                [[vx - 1.55 + 3.1 * u,
                  -0.55 + 0.95 * (0.52 + 0.34 * amp *
                                   math.sin(2 * math.pi * (u - 0.06) + ph)
                                   - 0.18)]
                 for u in np.linspace(0, 1, 60)], BLUE, width=3))
        for c in jumpy:
            c.set_stroke(opacity=0.55)
            c.set_fill(opacity=0)
        var_g = VGroup(vcard, vtitle, vnote, mini_axes(vx, -0.45), jumpy)
        self.play(FadeIn(var_g, shift=UP * 0.18), run_time=0.8)
        self.say("Variance: jumpy — a different fit for every training set.")
        self.end_seg()
        self.clear(head, bias_g, var_g)

    # -- 03-06: data + morphing fits -----------------------------------------
    def _status_card(self, stage, train_err, test_err, color, level=0):
        """Right-hand status card: stage label + train/test error bars."""
        cx = 3.85
        card = panel(5.3, 4.3).move_to([cx, -0.3, 0])
        title = txt(stage, size=30, color=color, weight=BOLD)
        title.move_to([cx, 1.35, 0])
        if title.width > 4.9:
            title.scale_to_fit_width(4.9)
        parts = [card, title]
        for i, (lab, err, c) in enumerate(
                [("train error", train_err, BLUE),
                 ("test error", test_err, RED)]):
            y = 0.55 - i * 1.15
            l = txt(lab, size=24, color=MUTED).move_to([cx - 1.55, y + 0.42, 0])
            track = Rectangle(width=3.6, height=0.34, stroke_color=PANEL_EDGE,
                              stroke_width=2, fill_color="#0E1528",
                              fill_opacity=1)
            track.move_to([cx - 0.55, y, 0])
            w = 0.06 if err is None else max(0.06, 3.6 * err)
            bar = Rectangle(width=w, height=0.34, stroke_width=0,
                            fill_color=c, fill_opacity=0.9)
            bar.move_to([cx - 0.55 - 1.8 + w / 2, y, 0])
            val = txt("—" if err is None else f"{err:.2f}", size=24, color=c,
                      weight=BOLD, font=MONO)
            val.move_to([cx + 1.85, y, 0])
            parts += [l, track, bar, val]
        flex_lab = txt("flexibility", size=24, color=MUTED)
        flex_lab.move_to([cx - 1.55, -1.35, 0])
        parts.append(flex_lab)
        for k in range(3):
            d = Dot([cx - 0.15 + k * 0.62, -1.35, 0], radius=0.16,
                    color=color if k < level else PANEL_EDGE)
            if k >= level:
                d.set_fill(opacity=0.25)
            parts.append(d)
        note = txt("error values are illustrative", size=20, color=MUTED)
        note.move_to([cx, -1.95, 0])
        parts.append(note)
        return VGroup(*parts)

    def seg_data_and_fits(self):
        head = header("THE MECHANISM", "One dataset, three levels of flexibility")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)

        axes = VGroup(
            Line([PX0, PY0, 0], [PX1, PY0, 0], color=PANEL_EDGE, stroke_width=3),
            Line([PX0, PY0, 0], [PX0, PY1, 0], color=PANEL_EDGE, stroke_width=3),
            txt("x", size=24, color=MUTED, font=MONO).move_to([PX1 + 0.05, PY0 - 0.32, 0]),
            txt("y", size=24, color=MUTED, font=MONO).move_to([PX0 - 0.3, PY1, 0]),
        )
        # 03: points + hidden truth
        self.begin_seg(3)
        self.play(FadeIn(axes), run_time=0.5)
        dots = VGroup(*[Dot([px(u), py(v), 0], radius=0.075, color=INK)
                        for u, v in zip(DATA_U, DATA_V)])
        self.say("Points scattered around a hidden curved pattern, plus noise.")
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.07, run_time=1.4))
        truth_curve = curve_obj(sampled(truth), MUTED, width=3)
        truth_curve.set_stroke(opacity=0.85)
        tlab = txt("hidden truth", size=23, color=MUTED, weight=BOLD)
        tlab.move_to([px(0.30), py(0.93), 0])
        self.play(Create(truth_curve), FadeIn(tlab), run_time=1.2)
        self.say("Recover the curve — don't memorize the scatter.")
        status = self._status_card("the data — no model yet", None, None, MUTED)
        self.play(FadeIn(status, shift=LEFT * 0.2), run_time=0.7)
        self.end_seg()

        # 04: underfit straight line
        self.begin_seg(4)
        coef1 = np.polyfit(DATA_U, DATA_V, 1)
        fit = curve_obj(sampled(lambda u: np.polyval(coef1, u)), ORANGE, width=6)
        new_status = self._status_card("UNDERFIT · high bias", 0.42, 0.45, ORANGE, level=1)
        self.say("A straight line is too simple — it misses the bend entirely.")
        self.play(Create(fit), Transform(status, new_status), run_time=1.3)
        # residual guides on a few points
        resid = VGroup()
        for u, v in zip(DATA_U[::3], DATA_V[::3]):
            resid.add(DashedLine([px(u), py(v), 0],
                                 [px(u), py(float(np.polyval(coef1, u))), 0],
                                 color=ORANGE, stroke_width=2.5))
        self.play(Create(resid), run_time=0.8)
        self.say("Bad on train and test alike: high bias, underfitting.")
        self.end_seg()

        # 05: good gentle curve
        self.begin_seg(5)
        coef5 = np.polyfit(DATA_U, DATA_V, 4)
        good = curve_obj(sampled(lambda u: np.polyval(coef5, u)), GREEN, width=6)
        new_status = self._status_card("GOOD FIT · sweet spot", 0.08, 0.10, GREEN, level=2)
        self.say("A gentle curve follows the real pattern, ignoring most noise.")
        self.play(FadeOut(resid), Transform(fit, good),
                  Transform(status, new_status), run_time=1.6)
        self.say("Train and test error both low — the sweet spot.")
        self.end_seg()

        # 06: overfit wiggle through every point
        self.begin_seg(6)
        wiggle = curve_obj(catmull_rom(DATA_U, DATA_V), RED, width=5)
        new_status = self._status_card("OVERFIT · high variance", 0.0, 0.38, RED, level=3)
        self.say("Keep adding flexibility and it wiggles through every point…")
        self.play(Transform(fit, wiggle), Transform(status, new_status),
                  run_time=1.8)
        rings = VGroup(*[Dot([px(u), py(v), 0], radius=0.13, color=YELLOW)
                         .set_fill(opacity=0).set_stroke(color=YELLOW, width=3)
                         for u, v in zip(DATA_U, DATA_V)])
        self.play(FadeIn(rings), run_time=0.6)
        self.say("…noise included. Train error zero; new data lands far away.")
        self.play(FadeOut(rings), run_time=0.5)
        self.say("That is high variance: overfitting.")
        self.end_seg()
        self.clear(head, axes, dots, truth_curve, tlab, fit, status)

    # -- 07: error curves ------------------------------------------------------
    def seg_error_curves(self):
        self.begin_seg(7)
        head = header("THE TRADEOFF", "Error vs model complexity")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        ex0, ex1, ey0, ey1 = -5.6, 2.6, -2.35, 1.7

        def ex(u):
            return ex0 + u * (ex1 - ex0)

        def ey(v):
            return ey0 + v * (ey1 - ey0)

        axes = VGroup(
            Line([ex0, ey0, 0], [ex1, ey0, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ex0, ey0, 0], [ex0, ey1, 0], color=PANEL_EDGE, stroke_width=3),
            txt("model complexity →", size=24, color=MUTED)
            .move_to([(ex0 + ex1) / 2, ey0 - 0.38, 0]),
            txt("error", size=24, color=MUTED).move_to([ex0 - 0.55, ey1 - 0.1, 0]),
            txt("simple", size=21, color=MUTED).move_to([ex(0.07), ey(1.02), 0]),
            txt("flexible", size=21, color=MUTED).move_to([ex(0.93), ey(0.97), 0]),
        )
        self.play(FadeIn(axes), run_time=0.5)
        self.say("Plot error against complexity.")

        def bias2(u):
            return 0.78 * math.exp(-3.2 * u) + 0.03

        def var(u):
            return 0.03 + 0.72 / (1 + math.exp(-7 * (u - 0.78)))

        noise = 0.14
        us = np.linspace(0, 1, 120)
        curves = [
            ("bias²", ORANGE, bias2, "Bias squared usually falls…"),
            ("variance", BLUE, var, "…variance rises…"),
        ]
        drawn = []
        for name, color, fn, cap in curves:
            c = curve_obj([[ex(u), ey(fn(u))] for u in us], color, width=5)
            lab = txt(name, size=26, color=color, weight=BOLD)
            if name == "bias²":
                lab.move_to([ex(0.20), ey(0.55), 0])
            else:
                lab.move_to([ex(0.97) + 0.75, ey(fn(0.97)), 0])
            self.say(cap)
            self.play(Create(c), FadeIn(lab), run_time=1.1)
            drawn += [c, lab]
        noise_line = DashedLine([ex0, ey(noise), 0], [ex1, ey(noise), 0],
                                color=MUTED, stroke_width=3)
        nlab = txt("noise floor", size=24, color=MUTED, weight=BOLD)
        nlab.move_to([ex(0.97) + 0.95, ey(noise), 0])
        self.play(Create(noise_line), FadeIn(nlab), run_time=0.8)
        drawn += [noise_line, nlab]

        total_fn = lambda u: bias2(u) + var(u) + noise
        total = curve_obj([[ex(u), ey(total_fn(u))] for u in us], GREEN, width=6)
        tlab = txt("total test error", size=26, color=GREEN, weight=BOLD)
        tlab.move_to([ex(0.97) + 1.35, ey(total_fn(0.97)), 0])
        self.say("…and total test error is U-shaped.")
        self.play(Create(total), FadeIn(tlab), run_time=1.2)
        drawn += [total, tlab]

        u_min = min(us, key=total_fn)
        dot = Dot([ex(u_min), ey(total_fn(u_min)), 0], radius=0.11, color=YELLOW)
        vline = DashedLine([ex(u_min), ey0, 0],
                           [ex(u_min), ey(total_fn(u_min)), 0],
                           color=YELLOW, stroke_width=3)
        mlab = txt("best model", size=25, color=YELLOW, weight=BOLD)
        mlab.move_to([ex(u_min) - 0.9, ey(total_fn(u_min)) + 0.55, 0])
        self.play(Create(vline), FadeIn(dot, scale=0.5), FadeIn(mlab),
                  run_time=0.9)
        self.say("Best model: bottom of the U — not zero training error.")
        drawn += [dot, vline, mlab]
        self.end_seg()
        self.clear(head, axes, *drawn)

    # -- 08: traps -------------------------------------------------------------
    def seg_traps(self):
        self.begin_seg(8)
        head = header("WATCH OUT", "Two traps that catch candidates")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Two traps.")

        # Trap 1: noise floor
        cx = -3.15
        card1 = panel(5.5, 3.9).move_to([cx, -0.35, 0])
        t1 = txt("TRAP 1 · noise floor", size=27, color=RED, weight=BOLD)
        t1.move_to([cx, 1.18, 0])
        floor = DashedLine([cx - 1.9, -0.95, 0], [cx + 1.9, -0.95, 0],
                           color=MUTED, stroke_width=3)
        flab = txt("irreducible noise", size=22, color=MUTED)
        flab.move_to([cx, -1.28, 0])
        rng = np.random.default_rng(11)
        pts = VGroup(*[Dot([cx + rng.uniform(-1.8, 1.8),
                            -0.15 + rng.normal(0, 0.28), 0],
                           radius=0.06, color=INK) for _ in range(22)])
        n1 = txt("no model can beat it", size=24, color=MUTED)
        n1.move_to([cx, -1.95, 0])
        g1 = VGroup(card1, t1, floor, flab, pts, n1)
        self.play(FadeIn(g1, shift=UP * 0.18), run_time=0.8)
        self.say("Irreducible noise sets a floor no model can beat.")
        self.wait(1.0)

        # Trap 2: more data
        cx = 3.15
        card2 = panel(5.5, 3.9).move_to([cx, -0.35, 0])
        t2 = txt("TRAP 2 · more data", size=27, color=ORANGE, weight=BOLD)
        t2.move_to([cx, 1.18, 0])
        rows = VGroup(
            txt("more data  →  variance ↓", size=27, color=GREEN, weight=BOLD,
                font=MONO),
            txt("more data  →  bias  ✗ stays", size=27, color=RED, weight=BOLD,
                font=MONO),
        ).arrange(DOWN, buff=0.55)
        if rows.width > 5.0:
            rows.scale_to_fit_width(5.0)
        rows.move_to([cx, -0.35, 0])
        n2 = txt("data won't fix a wrong model class", size=24, color=MUTED)
        if n2.width > 5.0:
            n2.scale_to_fit_width(5.0)
        n2.move_to([cx, -1.95, 0])
        g2 = VGroup(card2, t2, rows, n2)
        self.play(FadeIn(g2, shift=UP * 0.18), run_time=0.8)
        self.say("More data mainly cuts variance — it won't fix bias.")
        self.end_seg()
        self.clear(head, g1, g2)

    # -- 09: formula -------------------------------------------------------------
    def seg_formula(self):
        self.begin_seg(9)
        head = header("THE FORMULA", "Expected squared error, decomposed")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("Formally, expected squared error equals…")

        terms = [
            ("E[(y − f(x))²]", INK, "expected\nsquared error"),
            ("=", MUTED, ""),
            ("bias²", ORANGE, "systematically\nwrong"),
            ("+", MUTED, ""),
            ("variance", BLUE, "jumpy across\ntraining sets"),
            ("+", MUTED, ""),
            ("noise", RED, "irreducible\nfloor"),
        ]
        row = VGroup()
        subs = []
        for s, c, sub in terms:
            t = txt(s, size=44, color=c, weight=BOLD, font=MONO)
            row.add(t)
            subs.append(sub)
        row.arrange(RIGHT, buff=0.32)
        if row.width > 12.4:
            row.scale_to_fit_width(12.4)
        row.move_to([0, 0.55, 0])
        sub_group = VGroup()
        for t, (s, c, sub) in zip(row, terms):
            if sub:
                st = txt(sub, size=22, color=MUTED)
                st.move_to([t.get_center()[0], -0.55, 0])
                sub_group.add(st)
        caps = [None, None, "…bias squared…", None, "…plus variance…",
                None, "…plus noise."]
        for t, cap in zip(row, caps):
            self.play(FadeIn(t, shift=UP * 0.15), run_time=0.55)
            if cap:
                self.say(cap)
        self.play(FadeIn(sub_group), run_time=0.7)
        note = txt("You can't minimize all three — balance the first two.",
                   size=29, color=YELLOW, weight=BOLD)
        note.move_to([0, -1.85, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("You cannot minimize all three; balance the first two.")
        self.end_seg()
        self.clear(head, row, sub_group, note)

    # -- 10: recap + follow-up ---------------------------------------------------
    def seg_recap(self):
        self.begin_seg(10)
        head = header("RECAP", "Diagnose the gap")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.say("So diagnose the gap.")
        rows_spec = [
            ("high TRAIN error", "→", "bias: model too simple", ORANGE),
            ("big TRAIN–TEST gap", "→", "variance: model too flexible", BLUE),
        ]
        rows = []
        for i, (a, arrow, b, c) in enumerate(rows_spec):
            y = 1.05 - i * 1.15
            card = panel(11.4, 0.95).move_to([0, y, 0])
            ta = txt(a, size=25, color=c, weight=BOLD, font=MONO)
            ta.move_to([-5.35 + ta.width / 2, y, 0])
            tar = txt(arrow, size=30, color=YELLOW, weight=BOLD)
            tar.move_to([-0.9, y, 0])
            tb = txt(b, size=27, weight=BOLD)
            tb.move_to([-0.25 + tb.width / 2, y, 0])
            g = VGroup(card, ta, tar, tb)
            rows.append(g)
            self.play(FadeIn(g, shift=UP * 0.15), run_time=0.7)
            self.say("High training error means bias." if i == 0
                     else "A big train–test gap means variance.")
            self.wait(0.7)

        qcard = panel(11.4, 1.35).move_to([0, -1.55, 0])
        q = txt("Follow-up: which one does regularization attack?",
                size=30, color=YELLOW, weight=BOLD)
        q.move_to([0, -1.55, 0])
        self.play(FadeIn(qcard, shift=UP * 0.15), FadeIn(q), run_time=0.7)
        self.say("Follow-up for you: which one does regularization attack?")
        end = txt("Bias–Variance Tradeoff — 1 / 50", size=24, color=MUTED,
                  font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end), run_time=0.5)
        self.end_seg()
        self.clear(head, rows[0], rows[1], qcard, q, end, run_time=0.9)
        self.wait(0.4)
