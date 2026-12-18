"""
ML Interview 50, #15: Statistical Significance, p-Values & Confidence Intervals.

Render a draft (720p) from the folder containing this file:
    manim -qm 15-pvalues-ci.py PValuesCiVideo
Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 15-pvalues-ci.py PValuesCiVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is shown
as on-screen captions. The voiced final muxes the generic synthetic
(Kokoro af_heart, speed 1.0) narration segments in the manifest onto this
render. That voice is not Megan's voice and not a clone of it.

Accuracy notes (definitions used, verbatim in spirit on screen):
- p-value = P(data at least as extreme as observed | null hypothesis true).
  Two-sided here, so both tails count. It is NOT P(null true) and
  1 - p is NOT P(effect is real).
- The bell is the standard-normal null distribution of a z-statistic;
  shaded tail area = 2 * (1 - Phi(|z|)), computed, not drawn freehand
  (z=1.00 -> p=0.317, z=1.65 -> p=0.099, z=2.17 -> p=0.030, z=2.58 -> p=0.010).
- 95% CI shown as estimate +/- 1.96*SE (approx +/- 2 SE, normal approx).
  Worked example: estimate +1.2 pts, SE 0.55 -> CI [+0.12, +2.28], z=2.18,
  two-sided p=0.029, consistent with the p=0.03 hook.
- CI interpretation: over many repeated samples, about 95% of intervals
  constructed this way capture the true parameter. A single interval either
  contains it or does not. The 20-interval picture (19 capture, 1 misses)
  is one illustration, labelled as such -- not a guarantee for every 20.
- Multiple comparisons: 20 tests at alpha=0.05, if all nulls are true,
  expect 20*0.05 = 1 false positive on average (not exactly one each time).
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
SEG = [10.1, 11.7, 10.6, 10.9, 12.3, 11.4, 11.1, 11.1, 14.9, 13.9]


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


# ---- normal null distribution ---------------------------------------------
def phi_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def p_two_sided(z):
    return 2.0 * (1.0 - phi_cdf(abs(z)))


def npdf(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


ZMAX = 3.6


def bell_state(cx, cy, w, h, z_obs, readout=True):
    """Null bell centred (cx, cy baseline), width w, peak height h.

    Both tails beyond +/-z_obs are shaded; their total area is the
    two-sided p-value. Returns a transformable VGroup.
    """
    def X(z):
        return cx + z / ZMAX * (w / 2)

    def Y(z):
        return cy + npdf(z) / npdf(0) * h

    n = 72
    pts = [[X(-ZMAX + 2 * ZMAX * i / n), Y(-ZMAX + 2 * ZMAX * i / n), 0]
           for i in range(n + 1)]
    fill = Polygon(*(pts + [[X(ZMAX), cy, 0], [X(-ZMAX), cy, 0]]),
                   stroke_width=0, fill_color=BLUE, fill_opacity=0.16)
    curve = VMobject()
    curve.set_points_smoothly(pts)
    curve.set_stroke(color=BLUE, width=4.5)

    def tail(z_from, z_to):
        m = 28
        tp = [[X(z_from + (z_to - z_from) * i / m),
               Y(z_from + (z_to - z_from) * i / m), 0] for i in range(m + 1)]
        tp += [[X(z_to), cy, 0], [X(z_from), cy, 0]]
        return Polygon(*tp, stroke_width=0, fill_color=RED, fill_opacity=0.55)

    axis = Line([X(-ZMAX), cy, 0], [X(ZMAX), cy, 0],
                color=PANEL_EDGE, stroke_width=3)
    zero = DashedLine([X(0), cy, 0], [X(0), cy + h + 0.18, 0], color=MUTED,
                      stroke_width=2.5, dash_length=0.1)
    zero_lab = txt("0", size=21, color=MUTED, font=MONO)
    zero_lab.move_to([X(0), cy - 0.3, 0])
    marker = Line([X(z_obs), cy, 0], [X(z_obs), Y(z_obs) + 0.34, 0],
                  color=YELLOW, stroke_width=5)
    mirror = DashedLine([X(-z_obs), cy, 0], [X(-z_obs), Y(z_obs) + 0.34, 0],
                        color=YELLOW, stroke_width=3, dash_length=0.1)
    dot = Dot([X(z_obs), Y(z_obs), 0], radius=0.1, color=YELLOW)
    obs_lab = txt("observed", size=22, color=YELLOW, weight=BOLD)
    obs_lab.move_to([min(X(z_obs) + 0.55, cx + w / 2 - 0.55),
                     Y(z_obs) + 0.62, 0])
    group = VGroup(axis, fill, tail(z_obs, ZMAX), tail(-ZMAX, -z_obs),
                   curve, zero, zero_lab, mirror, marker, dot, obs_lab)
    if readout:
        r = txt(f"z = {z_obs:.2f}     p = {p_two_sided(z_obs):.3f}  (both tails)",
                size=27, weight=BOLD, font=MONO)
        r.move_to([cx, cy - 0.78, 0])
        group.add(r)
    return group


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


class PValuesCiVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()
        self.setup_scene()
        self.definition_scene()
        self.mechanism_scene()
        self.not_scene()
        self.ci_scene()
        self.repeated_ci_scene()
        self.trap_size_scene()
        self.trap_multi_scene()
        self.recap_scene()

    # -- 01 title / hook ----------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge, title_row, hook = self.title_card(
            "ML INTERVIEW 50   •   STATISTICS", "15.",
            "p-Values & Confidence Intervals",
            "p = 0.03 — a 97% chance the effect is real?")
        bell = bell_state(-2.9, -2.15, 5.6, 2.5, 2.17, readout=False)
        big = chip("p = 0.03", RED, w=2.3, h=0.78, size=34)
        big.move_to([3.3, -0.45, 0])
        no = txt("✗  NO — that is the trap", size=31, color=RED, weight=BOLD)
        no.move_to([3.3, -1.35, 0])
        sub = txt("here is what p actually says", size=26, color=MUTED)
        sub.move_to([3.3, -1.95, 0])
        self.play(FadeIn(bell), run_time=1.0)
        self.play(FadeIn(big, shift=UP * 0.15), run_time=0.6)
        self.say("p = 0.03 — 97% chance the effect is real?")
        self.wait(1.6)
        self.play(FadeIn(no, shift=UP * 0.12), FadeIn(sub), run_time=0.6)
        self.say("No. That sentence is the classic interview trap.")
        self.wait(2.2)
        self.finish(1)
        self.clear(badge, title_row, hook, bell, big, no, sub)

    # -- 02 setup -----------------------------------------------------------
    def setup_scene(self):
        self.mark("02")
        head = header("THE SETUP", "A gap appears. Is it real, or noise?")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # Two model bars (illustrative accuracies).
        base_y = -1.9
        bars = []
        for x, lab, val, color in ((-4.3, "old model", 82.0, BLUE),
                                   (-1.5, "new model", 83.2, GREEN)):
            hgt = (val - 78.0) * 0.52
            bar = RoundedRectangle(corner_radius=0.08, width=1.7, height=hgt,
                                   stroke_width=0, fill_color=color,
                                   fill_opacity=0.85)
            bar.move_to([x, base_y + hgt / 2, 0])
            v = txt(f"{val:.1f}%", size=30, color=color, weight=BOLD, font=MONO)
            v.move_to([x, base_y + hgt + 0.38, 0])
            l = txt(lab, size=24, color=MUTED)
            l.move_to([x, base_y - 0.38, 0])
            bars.append(VGroup(bar, v, l))
        axis = Line([-5.6, base_y, 0], [-0.2, base_y, 0],
                    color=PANEL_EDGE, stroke_width=3)
        self.play(FadeIn(axis), run_time=0.4)
        self.play(FadeIn(bars[0], shift=UP * 0.2), run_time=0.7)
        self.play(FadeIn(bars[1], shift=UP * 0.2), run_time=0.7)
        gap = chip("gap = +1.2 pts", YELLOW, w=2.9, h=0.7, size=28)
        gap.move_to([-2.9, 1.95, 0])
        self.play(FadeIn(gap, shift=UP * 0.12), run_time=0.5)
        self.say("The new model looks better by 1.2 points.")
        # Null hypothesis card.
        card = panel(5.6, 3.5).move_to([3.35, 0.15, 0])
        ct = txt("NULL HYPOTHESIS  H0", size=25, color=ORANGE, weight=BOLD,
                 font=MONO)
        ct.move_to([3.35, 1.45, 0])
        body = VGroup(
            txt("true difference = 0", size=32, weight=BOLD, font=MONO),
            txt("the gap is just\nsampling noise", size=26, color=MUTED),
        ).arrange(DOWN, buff=0.28).move_to([3.35, 0.35, 0])
        q = txt("how surprising is +1.2, if H0 is true?",
                size=24, color=YELLOW, weight=BOLD)
        if q.width > 5.2:
            q.scale_to_fit_width(5.2)
        q.move_to([3.35, -1.28, 0])
        self.play(FadeIn(card), FadeIn(ct), FadeIn(body, shift=UP * 0.12),
                  run_time=0.8)
        self.say("Null hypothesis: no real difference — just noise.")
        self.wait(2.2)
        self.play(FadeIn(q, shift=UP * 0.12), run_time=0.5)
        self.say("How surprising is this gap, if the null were true?")
        self.wait(2.6)
        self.finish(2)
        self.clear(head, axis, gap, card, ct, body, q, *bars)

    # -- 03 definition ------------------------------------------------------
    def definition_scene(self):
        self.mark("03")
        head = header("THE DEFINITION", "Say it exactly like this")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        card = panel(11.8, 2.5).move_to([0, 0.85, 0])
        line1 = txt("p = P( data at least as extreme as observed  |  H0 true )",
                    size=34, weight=BOLD, font=MONO)
        if line1.width > 11.2:
            line1.scale_to_fit_width(11.2)
        line1.move_to([0, 1.28, 0])
        line2 = txt("probability of the data — given the null",
                    size=26, color=YELLOW)
        line2.move_to([0, 0.48, 0])
        self.play(FadeIn(card), run_time=0.5)
        self.play(Write(line1), run_time=1.2)
        self.say("p: probability of data at least this extreme…")
        self.play(FadeIn(line2, shift=UP * 0.12), run_time=0.5)
        self.say("…assuming the null hypothesis is true.")
        self.wait(1.8)
        # Two-sided note with arrows.
        note = panel(11.8, 1.5).move_to([0, -1.45, 0])
        nt = txt("two-sided test: extreme in either direction counts",
                 size=28, color=MUTED)
        nt.move_to([0, -1.15, 0])
        arr_l = Arrow([-0.5, -1.78, 0], [-3.4, -1.78, 0], color=RED,
                      stroke_width=5, buff=0)
        arr_r = Arrow([0.5, -1.78, 0], [3.4, -1.78, 0], color=RED,
                      stroke_width=5, buff=0)
        mid = txt("observed", size=22, color=YELLOW, weight=BOLD)
        mid.move_to([0, -1.78, 0])
        self.play(FadeIn(note), FadeIn(nt), Create(arr_l), Create(arr_r),
                  FadeIn(mid), run_time=0.8)
        self.say("Two-sided: extreme in either direction counts.")
        self.wait(2.8)
        self.finish(3)
        self.clear(head, card, line1, line2, note, nt, arr_l, arr_r, mid)

    # -- 04 mechanism: moving marker, shrinking tails -----------------------
    def mechanism_scene(self):
        self.mark("04")
        head = header("THE MECHANISM", "The tails are the p-value")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lab = txt("null distribution of the test statistic",
                  size=25, color=BLUE, weight=BOLD)
        lab.move_to([0, 2.02, 0])
        self.play(FadeIn(lab), run_time=0.5)
        state = bell_state(0, -1.55, 10.6, 2.9, 1.00)
        self.play(FadeIn(state), run_time=0.8)
        self.say("Under the null, results scatter around zero.")
        self.wait(1.4)
        for z in (1.65, 2.17):
            new = bell_state(0, -1.55, 10.6, 2.9, z)
            self.play(FadeTransform(state, new), run_time=1.7)
            state = new
            self.wait(0.8)
            if z == 1.65:
                self.say("Shaded tails: at least as extreme — that area is p.")
        new = bell_state(0, -1.55, 10.6, 2.9, 2.58)
        self.play(FadeTransform(state, new), run_time=1.7)
        state = new
        self.say("Further out, smaller tails, smaller p.")
        self.finish(4)
        self.clear(head, lab, state)

    # -- 05 what p is NOT ---------------------------------------------------
    def not_scene(self):
        self.mark("05")
        head = header("THE MISREADING", "What p does not mean")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            (-3.15, "p  =  P(H0 is true)", RED, "✗  never computed"),
            (3.15, "1 − p  =  P(effect is real)", RED, "✗  also not this"),
        ]
        for x, formula, color, verdict in specs:
            card = panel(5.85, 2.1).move_to([x, 0.95, 0])
            f = txt(formula, size=30, color=color, weight=BOLD, font=MONO)
            if f.width > 5.3:
                f.scale_to_fit_width(5.3)
            f.move_to([x, 1.32, 0])
            cross = VGroup(
                Line([x - 2.55, 0.72, 0], [x + 2.55, 1.92, 0], color=RED,
                     stroke_width=6),
            )
            v = txt(verdict, size=25, color=RED, weight=BOLD)
            v.move_to([x, 0.32, 0])
            cards.append(VGroup(card, f, cross, v))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("p is not the probability the null is true.")
        self.wait(1.6)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("And 1 − p is not the probability the effect is real.")
        self.wait(1.6)
        good_card = panel(11.8, 1.6).move_to([0, -1.55, 0])
        good = VGroup(
            txt("p conditions ON the null:   P(extreme data | H0)",
                size=30, color=GREEN, weight=BOLD, font=MONO),
            txt("it never assigns a probability to H0 itself",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.16)
        if good.width > 11.2:
            good.scale_to_fit_width(11.2)
        good.move_to(good_card.get_center())
        self.play(FadeIn(good_card), FadeIn(good, shift=UP * 0.12),
                  run_time=0.7)
        self.say("It conditions on the null — never the reverse.")
        self.wait(3.6)
        self.finish(5)
        self.clear(head, good_card, good, *cards)

    # -- 06 confidence interval construction --------------------------------
    def ci_scene(self):
        self.mark("06")
        head = header("CONFIDENCE INTERVAL", "Which effect sizes fit the data?")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("95% CI  ≈  estimate  ±  1.96 × SE   (about ± 2 SE)",
                      size=32, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.95, 0])
        self.play(Write(formula), run_time=1.0)
        self.say("Estimate plus or minus about two standard errors.")
        # Number line: effect in points, -1..3 mapped to x -5.2..5.2.
        def X(v):
            return -5.2 + (v + 1.0) / 4.0 * 10.4
        y = -0.35
        axis = Line([X(-1), y, 0], [X(3), y, 0], color=PANEL_EDGE,
                    stroke_width=3)
        ticks = VGroup()
        for v in (-1, 0, 1, 2, 3):
            t = txt(f"{v:+d}" if v else "0", size=21, color=MUTED, font=MONO)
            t.move_to([X(v), y - 0.42, 0])
            ticks.add(t)
        zero_line = DashedLine([X(0), y - 0.75, 0], [X(0), y + 1.15, 0],
                               color=RED, stroke_width=3, dash_length=0.1)
        zero_lab = txt("no effect (0)", size=23, color=RED, weight=BOLD)
        zero_lab.move_to([X(0), y + 1.42, 0])
        ax_lab = txt("true effect (points) →", size=22, color=MUTED)
        ax_lab.move_to([0, y - 0.85, 0])
        self.play(FadeIn(axis), FadeIn(ticks), FadeIn(ax_lab),
                  Create(zero_line), FadeIn(zero_lab), run_time=0.7)
        est, lo, hi = 1.2, 0.12, 2.28
        ci_line = Line([X(lo), y, 0], [X(hi), y, 0], color=GREEN,
                       stroke_width=9)
        caps = VGroup(
            Line([X(lo), y - 0.28, 0], [X(lo), y + 0.28, 0], color=GREEN,
                 stroke_width=6),
            Line([X(hi), y - 0.28, 0], [X(hi), y + 0.28, 0], color=GREEN,
                 stroke_width=6),
        )
        dot = Dot([X(est), y, 0], radius=0.14, color=YELLOW)
        est_lab = txt("estimate +1.2", size=25, color=YELLOW, weight=BOLD,
                      font=MONO)
        est_lab.move_to([X(est), y + 1.02, 0])
        lo_lab = txt("+0.12", size=23, color=GREEN, font=MONO)
        lo_lab.move_to([X(lo) - 0.15, y + 0.55, 0])
        hi_lab = txt("+2.28", size=23, color=GREEN, font=MONO)
        hi_lab.move_to([X(hi) + 0.15, y + 0.55, 0])
        self.play(FadeIn(dot), FadeIn(est_lab), run_time=0.6)
        self.play(Create(ci_line), FadeIn(caps), FadeIn(lo_lab),
                  FadeIn(hi_lab), run_time=1.0)
        self.say("Here: +1.2 points, interval +0.12 to +2.28.")
        self.wait(1.8)
        note = txt("excludes 0  ⇔  two-sided p < 0.05  (same test, same model)",
                   size=25, color=MUTED, font=MONO)
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        note.move_to([0, -2.35, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("Excluding zero matches p below 0.05.")
        self.wait(2.8)
        self.finish(6)
        self.clear(head, formula, axis, ticks, ax_lab, zero_line, zero_lab,
                   ci_line, caps, dot, est_lab, lo_lab, hi_lab, note)

    # -- 07 repeated intervals ----------------------------------------------
    def repeated_ci_scene(self):
        self.mark("07")
        head = header("THE 95% MEANING", "It is about the procedure, repeated")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # True effect = 1.0; x maps -0.6..2.6 to -4.6..3.4.
        def X(v):
            return -4.6 + (v + 0.6) / 3.2 * 8.0
        top, row_h = 1.72, 0.215
        true_line = DashedLine([X(1.0), top + 0.25, 0],
                               [X(1.0), top - 19 * row_h - 0.25, 0],
                               color=YELLOW, stroke_width=3.5, dash_length=0.1)
        true_lab = txt("true effect", size=23, color=YELLOW, weight=BOLD)
        true_lab.move_to([X(1.0), top + 0.52, 0])
        self.play(Create(true_line), FadeIn(true_lab), run_time=0.6)
        centers = [1.05, 0.82, 1.28, 0.95, 1.42, 0.71, 1.12, 0.88, 1.35,
                   1.85, 0.64, 1.18, 0.99, 1.25, 0.77, 1.08, 1.31, 0.92,
                   1.15, 0.85]
        half = 0.7
        rows = []
        for i, c in enumerate(centers):
            y = top - i * row_h
            hit = (c - half) <= 1.0 <= (c + half)
            color = GREEN if hit else RED
            line = Line([X(c - half), y, 0], [X(c + half), y, 0],
                        color=color, stroke_width=5)
            dot = Dot([X(c), y, 0], radius=0.055, color=color)
            rows.append(VGroup(line, dot))
        self.say("Repeat the experiment, build an interval each time.")
        self.play(LaggedStart(*[FadeIn(r) for r in rows], lag_ratio=0.12,
                              run_time=3.2))
        counter = chip("19 / 20 capture it", GREEN, w=3.2, h=0.8, size=30)
        counter.move_to([4.8, 0.95, 0])
        miss = txt("1 misses ✗", size=26, color=RED, weight=BOLD)
        miss.move_to([4.8, 0.18, 0])
        caveat = txt("one illustration —\nabout 95% over\nmany repeats",
                     size=23, color=MUTED)
        caveat.move_to([4.8, -0.95, 0])
        self.play(FadeIn(counter, shift=UP * 0.12), FadeIn(miss),
                  FadeIn(caveat), run_time=0.7)
        self.say("About 95% of those intervals capture the truth.")
        self.wait(2.0)
        single = txt("this one interval: contains it, or it does not",
                     size=25, color=YELLOW, weight=BOLD)
        single.move_to([0, -2.62, 0])
        self.play(FadeIn(single, shift=UP * 0.12), run_time=0.5)
        self.say("Any single interval either contains it, or not.")
        self.wait(1.6)
        self.finish(7)
        self.clear(head, true_line, true_lab, counter, miss, caveat, single,
                   *rows)

    # -- 08 trap: significant != important ----------------------------------
    def trap_size_scene(self):
        self.mark("08")
        head = header("TRAP 1", "Significant is not the same as important")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        rows_spec = [
            (1.15, "huge data", "+0.02 pts", "[+0.01, +0.03]", "p < 0.001",
             RED, "significant…\nand trivial"),
            (-0.95, "small data", "+3.0 pts", "[−0.5, +6.5]", "p = 0.09",
             ORANGE, "not significant…\nmaybe big"),
        ]
        groups = []
        for y, lab, eff, ci, p, color, verdict in rows_spec:
            card = panel(11.8, 1.85).move_to([0, y, 0])
            l = txt(lab, size=24, color=MUTED, weight=BOLD)
            l.move_to([-4.85, y + 0.42, 0])
            e = txt(eff, size=34, weight=BOLD, font=MONO)
            e.move_to([-4.55, y - 0.32, 0])
            c = txt(f"95% CI {ci}", size=26, color=GREEN, font=MONO)
            c.move_to([-1.45, y, 0])
            pp = chip(p, color, w=2.15, h=0.66, size=27)
            pp.move_to([1.85, y, 0])
            v = txt(verdict, size=24, color=color, weight=BOLD)
            if v.width > 2.7:
                v.scale_to_fit_width(2.7)
            v.move_to([4.65, y, 0])
            groups.append(VGroup(card, l, e, c, pp, v))
        self.play(FadeIn(groups[0], shift=UP * 0.15), run_time=0.8)
        self.say("Huge data: a trivial effect, a tiny p.")
        self.wait(2.0)
        self.play(FadeIn(groups[1], shift=UP * 0.15), run_time=0.8)
        self.say("Small data: a maybe-big effect, p = 0.09.")
        self.wait(1.8)
        note = txt("always report effect size + interval, not p alone",
                   size=27, color=YELLOW, weight=BOLD)
        note.move_to([0, -2.55, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.5)
        self.say("Report the effect size and its interval.")
        self.wait(2.4)
        self.finish(8)
        self.clear(head, note, *groups)

    # -- 09 trap: multiple comparisons + the 0.05 cliff ---------------------
    def trap_multi_scene(self):
        self.mark("09")
        head = header("TRAP 2", "Many tests, and the 0.05 cliff")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # Left: 20 tests, one expected false alarm.
        lc = panel(5.85, 4.35).move_to([-3.15, -0.15, 0])
        lt = txt("20 tests at α = 0.05", size=28, color=ORANGE, weight=BOLD,
                 font=MONO)
        lt.move_to([-3.15, 1.62, 0])
        dots = VGroup()
        for i in range(20):
            col, row = i % 5, i // 5
            x = -4.85 + col * 0.85
            y = 1.05 - row * 0.55
            color = RED if i == 13 else BLUE
            dots.add(Dot([x, y, 0], radius=0.17, color=color))
        lnote = VGroup(
            txt("if every null is true:", size=23, color=MUTED),
            txt("expect ≈ 1 false alarm", size=26, color=RED, weight=BOLD),
            txt("(20 × 0.05 — on average)", size=21, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.12).move_to([-3.15, -1.55, 0])
        left = VGroup(lc, lt, dots, lnote)
        # Right: 0.04 vs 0.06.
        rc = panel(5.85, 4.35).move_to([3.15, -0.15, 0])
        rt = txt("the cliff that isn't", size=28, color=YELLOW, weight=BOLD)
        rt.move_to([3.15, 1.62, 0])
        # p axis 0..0.10 mapped to x 0.95..5.35
        def PX(p):
            return 0.95 + p / 0.10 * 4.4
        axis = Line([PX(0), 0.15, 0], [PX(0.10), 0.15, 0],
                    color=PANEL_EDGE, stroke_width=3)
        alpha = DashedLine([PX(0.05), -0.55, 0], [PX(0.05), 0.95, 0],
                           color=YELLOW, stroke_width=3, dash_length=0.1)
        alpha_lab = txt("α = 0.05", size=22, color=YELLOW, font=MONO)
        alpha_lab.move_to([PX(0.05), 1.18, 0])
        d1 = Dot([PX(0.04), 0.15, 0], radius=0.16, color=GREEN)
        l1 = VGroup(txt("p = 0.04", size=25, color=GREEN, weight=BOLD,
                        font=MONO),
                    txt("“significant”", size=21, color=GREEN)).arrange(
                        DOWN, buff=0.08)
        l1.move_to([PX(0.04) - 0.62, -0.72, 0])
        d2 = Dot([PX(0.06), 0.15, 0], radius=0.16, color=MUTED)
        l2 = VGroup(txt("p = 0.06", size=25, color=MUTED, weight=BOLD,
                        font=MONO),
                    txt("“not significant”", size=21, color=MUTED)).arrange(
                        DOWN, buff=0.08)
        l2.move_to([PX(0.06) + 0.72, -0.72, 0])
        rnote = txt("nearly the same evidence", size=25, color=YELLOW,
                    weight=BOLD)
        rnote.move_to([3.15, -1.68, 0])
        right = VGroup(rc, rt, axis, alpha, alpha_lab, d1, l1, d2, l2, rnote)
        self.play(FadeIn(left, shift=UP * 0.15), run_time=0.8)
        self.say("Twenty tests: expect about one false alarm.")
        self.wait(4.4)
        self.play(FadeIn(right, shift=UP * 0.15), run_time=0.8)
        self.say("p = 0.04 vs 0.06 — nearly the same evidence.")
        self.wait(2.2)
        self.say("0.05 is a convention, not a cliff.")
        self.wait(3.4)
        self.finish(9)
        self.clear(head, left, right)

    # -- 10 recap -----------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Surprise, size, context")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · SURPRISE", "p = P(extreme data\n| null true)", BLUE),
            ("2 · SIZE", "effect + CI:\nhow big, how sure", GREEN),
            ("3 · CONTEXT", "many tests?\n0.04 ≈ 0.06", YELLOW),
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
        self.say("p: surprise under the null. Interval: plausible sizes.")
        self.wait(5.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("p = 0.04, but the interval includes trivial gains. Ship it — or not, and why?",
                size=26, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: p = 0.04, trivial gains possible. Ship it?")
        self.wait(2.6)
        end = txt("p-Values & Confidence Intervals — 15 / 50", size=24,
                  color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.9)
        self.wait(0.4)
