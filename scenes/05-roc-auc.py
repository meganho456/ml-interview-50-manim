"""
ML Interview 50, #5: ROC Curve & AUC.

Render a draft (720p) from the folder containing this file:
    manim -qm 05-roc-auc.py RocAucVideo
Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 05-roc-auc.py RocAucVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is shown
as on-screen captions. The voiced final muxes the generic synthetic
(Kokoro af_heart, speed 1.0) narration segments in the manifest onto this
render. That voice is not Megan's voice and not a clone of it.

Accuracy notes: score distributions are truncated normals on [0, 1]
(negatives mu=0.36, positives mu=0.634, sigma=0.15 both), chosen so the
exact AUC is 0.900. Every TPR/FPR point, the traced ROC curve and the
shaded area are computed from those distributions, not drawn freehand.
AUC = P(score_pos > score_neg) + 0.5 * P(tie).
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Polygon, RoundedRectangle,
    Scene, SurroundingRectangle, Text, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# Segment durations (s), tuned to the Kokoro segment lengths + a short beat.
SEG = [8.7, 13.0, 13.7, 10.6, 11.6, 12.2, 12.6, 11.8, 14.1, 12.0]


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


# ---- distributions -------------------------------------------------------
MU_N, MU_P, SIG = 0.36, 0.634, 0.15


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def surv(x, mu):
    """P(score >= x) for the normal truncated to [0, 1]."""
    lo, hi = _phi((0 - mu) / SIG), _phi((1 - mu) / SIG)
    return 1.0 - (_phi((x - mu) / SIG) - lo) / (hi - lo)


def pdf(x, mu):
    lo, hi = _phi((0 - mu) / SIG), _phi((1 - mu) / SIG)
    return math.exp(-0.5 * ((x - mu) / SIG) ** 2) / (SIG * math.sqrt(2 * math.pi) * (hi - lo))


def fpr(t):
    return surv(t, MU_N)


def tpr(t):
    return surv(t, MU_P)


# Main-stage geometry: distributions left, ROC right.
DX0, DX1, DY0, DPEAK = -5.95, -1.05, -1.85, 1.22  # pdf peak ~2.7 -> peak y ~1.44   # score 0..1, baseline, peak scale
RX0, RX1, RY0, RY1 = 1.55, 5.45, -1.85, 2.05       # FPR 0..1, TPR 0..1


def dx(s):
    return DX0 + s * (DX1 - DX0)


def dy(s, mu):
    return DY0 + pdf(s, mu) * DPEAK


def rx(f):
    return RX0 + f * (RX1 - RX0)


def ry(t):
    return RY0 + t * (RY1 - RY0)


def curve(points, color, width=4, fill=None, fill_opacity=0.0):
    m = VMobject()
    m.set_points_smoothly([p for p in points])
    m.set_stroke(color=color, width=width)
    if fill is not None:
        m.set_fill(color=fill, opacity=fill_opacity)
    return m


def dist_curve(mu, color):
    pts = [[dx(s / 60), dy(s / 60, mu), 0] for s in range(61)]
    return curve(pts, color, width=4.5)


def dist_fill(mu, color, t_from=0.0, opacity=0.20):
    n = 48
    pts = [[dx(t_from + (1 - t_from) * i / n),
            dy(t_from + (1 - t_from) * i / n, mu), 0] for i in range(n + 1)]
    pts += [[DX1, DY0, 0], [dx(t_from), DY0, 0]]
    return Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=opacity)


def roc_points(t_low):
    """ROC points for thresholds swept from 1.0 down to t_low."""
    n = max(2, int(round((1.0 - t_low) * 100)))
    return [[rx(fpr(1.0 - i / 100)), ry(tpr(1.0 - i / 100)), 0]
            for i in range(n + 1)]


def roc_trace(t_low, color=GREEN, width=5):
    pts = roc_points(t_low)
    if len(pts) < 3:
        pts = pts + [pts[-1]]
    return curve(pts, color, width=width)


def roc_area():
    pts = roc_points(0.0)
    pts += [[RX1, RY0, 0], [RX0, RY0, 0]]
    return Polygon(*pts, stroke_width=0, fill_color=GREEN, fill_opacity=0.22)


class BaseVideo(Scene):
    def mark(self, label):
        self.seg_start = self.time
        if os.environ.get("LC_MARK"):
            print(f"MARK {label} {self.time:.2f}", flush=True)

    def finish(self, idx):
        """Wait until this segment has lasted SEG[idx-1] seconds."""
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


class RocAucVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()
        self.stage = self.build_stage()
        self.setup_scene()
        self.formula_scene()
        self.sweep_scene()
        self.area_scene()
        self.interpret_scene()
        self.trap_scene()
        self.recap_scene()

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge, title_row, hook = self.title_card(
            "ML INTERVIEW 50   •   CLASSIFICATION METRICS", "5.",
            "ROC Curve & AUC",
            "AUC 0.9 — what does that actually mean?")
        # Mini ROC with shaded area, centred under the hook.
        ox, oy, s = -1.55, -2.35, 3.1
        axes = VGroup(
            Line([ox, oy, 0], [ox + s, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + s, 0], color=PANEL_EDGE, stroke_width=3),
            DashedLine([ox, oy, 0], [ox + s, oy + s, 0], color=MUTED,
                       stroke_width=2.5, dash_length=0.12),
        )
        pts = [[ox + fpr(1 - i / 60) * s, oy + tpr(1 - i / 60) * s, 0]
               for i in range(61)]
        area = Polygon(*(pts + [[ox + s, oy, 0], [ox, oy, 0]]),
                       stroke_width=0, fill_color=GREEN, fill_opacity=0.22)
        line = curve(pts, GREEN, width=5)
        big = chip("AUC = 0.90", GREEN, w=2.5, h=0.78, size=34)
        big.move_to([3.15, -0.55, 0])
        sub = txt("the answer is a probability", size=28, color=MUTED)
        sub.move_to([3.15, -1.35, 0])
        self.play(FadeIn(axes), run_time=0.5)
        self.play(FadeIn(area), Create(line), run_time=1.2)
        self.play(FadeIn(big, shift=UP * 0.15), FadeIn(sub), run_time=0.7)
        self.say("AUC = 0.9 — what does that actually mean?")
        self.wait(2.2)
        self.finish(1)
        self.clear(badge, title_row, hook, axes, area, line, big, sub)

    # -- shared stage -------------------------------------------------------
    def build_stage(self):
        head = header("THE SETUP", "A score, a threshold, two overlapping groups")
        lpan = panel(5.85, 4.85).move_to([-3.5, 0.05, 0])
        rpan = panel(5.85, 4.85).move_to([3.5, 0.05, 0])
        lt = txt("score distributions", size=25, color=YELLOW, weight=BOLD)
        lt.move_to([-4.85, 2.32, 0])
        rt = txt("ROC space", size=25, color=YELLOW, weight=BOLD)
        rt.move_to([2.15, 2.32, 0])
        # distribution axes + ticks
        daxis = Line([DX0, DY0, 0], [DX1, DY0, 0], color=PANEL_EDGE, stroke_width=3)
        dticks = VGroup()
        for v in (0.0, 0.5, 1.0):
            lab = txt(f"{v:.1f}", size=20, color=MUTED, font=MONO)
            lab.move_to([dx(v), DY0 - 0.28, 0])
            dticks.add(lab)
        dlab = txt("model score →", size=22, color=MUTED)
        dlab.move_to([-3.5, DY0 - 0.55, 0])
        # ROC axes, grid, ticks
        raxes = VGroup(
            Line([RX0, RY0, 0], [RX1, RY0, 0], color=PANEL_EDGE, stroke_width=3),
            Line([RX0, RY0, 0], [RX0, RY1, 0], color=PANEL_EDGE, stroke_width=3),
        )
        grid = VGroup()
        for v in (0.5, 1.0):
            grid.add(DashedLine([rx(v), RY0, 0], [rx(v), RY1, 0], color=PANEL_EDGE,
                                stroke_width=1.5, dash_length=0.08))
            grid.add(DashedLine([RX0, ry(v), 0], [RX1, ry(v), 0], color=PANEL_EDGE,
                                stroke_width=1.5, dash_length=0.08))
            a = txt(f"{v:.1f}", size=20, color=MUTED, font=MONO)
            a.move_to([rx(v), RY0 - 0.28, 0])
            b = txt(f"{v:.1f}", size=20, color=MUTED, font=MONO)
            b.move_to([RX0 - 0.34, ry(v), 0])
            grid.add(a, b)
        zero = txt("0", size=20, color=MUTED, font=MONO)
        zero.move_to([RX0 - 0.34, RY0 - 0.28, 0])
        grid.add(zero)
        rlab_x = txt("FPR →", size=23, color=RED, weight=BOLD, font=MONO)
        rlab_x.move_to([3.5, RY0 - 0.55, 0])
        rlab_y = txt("TPR →", size=23, color=GREEN, weight=BOLD, font=MONO)
        rlab_y.rotate(1.5708).move_to([RX0 - 0.78, 0.1, 0])
        diag = DashedLine([RX0, RY0, 0], [RX1, RY1, 0], color=MUTED,
                          stroke_width=2.5, dash_length=0.12)
        return dict(head=head, lpan=lpan, rpan=rpan, lt=lt, rt=rt, daxis=daxis,
                    dticks=dticks, dlab=dlab, raxes=raxes, grid=grid,
                    rlab_x=rlab_x, rlab_y=rlab_y, diag=diag)

    def threshold_group(self, t):
        line = DashedLine([dx(t), DY0, 0], [dx(t), 1.72, 0], color=YELLOW,
                          stroke_width=4, dash_length=0.13)
        lab = txt(f"t = {t:.2f}", size=24, color=YELLOW, weight=BOLD, font=MONO)
        lab.move_to([min(max(dx(t), DX0 + 0.62), DX1 - 0.62), 1.92, 0])
        return VGroup(line, lab)

    def readout(self, t):
        s = f"t = {t:.2f}    FPR = {fpr(t):.2f}    TPR = {tpr(t):.2f}"
        r = txt(s, size=26, weight=BOLD, font=MONO)
        r.move_to([0, -2.84, 0])
        return r

    def sweep_state(self, t):
        """All moving parts at threshold t, as one transformable group."""
        thr = self.threshold_group(t)
        shade_p = dist_fill(MU_P, GREEN, t_from=t, opacity=0.38)
        shade_n = dist_fill(MU_N, RED, t_from=t, opacity=0.38)
        trace = roc_trace(t)
        dot = Dot([rx(fpr(t)), ry(tpr(t)), 0], radius=0.11, color=YELLOW)
        ring = Dot([rx(fpr(t)), ry(tpr(t)), 0], radius=0.19, color=YELLOW,
                   fill_opacity=0, stroke_width=3)
        return VGroup(shade_n, shade_p, thr, trace, ring, dot, self.readout(t))

    # -- 02 setup -----------------------------------------------------------
    def setup_scene(self):
        self.mark("02")
        st = self.stage
        self.play(FadeIn(st["head"], shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(st["lpan"]), FadeIn(st["rpan"]),
                  FadeIn(st["lt"]), FadeIn(st["rt"]), run_time=0.6)
        neg_f = dist_fill(MU_N, BLUE, opacity=0.20)
        pos_f = dist_fill(MU_P, GREEN, opacity=0.20)
        neg_c = dist_curve(MU_N, BLUE)
        pos_c = dist_curve(MU_P, GREEN)
        self.neg = VGroup(neg_f, neg_c)
        self.pos = VGroup(pos_f, pos_c)
        self.play(FadeIn(st["daxis"]), FadeIn(st["dticks"]), FadeIn(st["dlab"]),
                  FadeIn(st["raxes"]), FadeIn(st["grid"]),
                  FadeIn(st["rlab_x"]), FadeIn(st["rlab_y"]), run_time=0.6)
        self.play(Create(neg_c), FadeIn(neg_f), run_time=1.0)
        neg_lab = txt("actual negatives", size=24, color=BLUE, weight=BOLD)
        neg_lab.move_to([-5.05, 1.58, 0])
        self.play(FadeIn(neg_lab, shift=UP * 0.12), run_time=0.5)
        self.play(Create(pos_c), FadeIn(pos_f), run_time=1.0)
        pos_lab = txt("actual positives", size=24, color=GREEN, weight=BOLD)
        pos_lab.move_to([-1.95, 1.58, 0])
        self.play(FadeIn(pos_lab, shift=UP * 0.12), run_time=0.5)
        self.labels = VGroup(neg_lab, pos_lab)
        self.say("Score above the threshold → predict positive.")
        thr = self.threshold_group(0.50)
        pred_n = txt("predict\nnegative", size=21, color=MUTED)
        pred_n.move_to([dx(0.17), -1.18, 0])
        pred_p = txt("predict\npositive", size=21, color=YELLOW)
        pred_p.move_to([dx(0.83), -1.18, 0])
        self.pred = VGroup(pred_n, pred_p)
        self.play(Create(thr[0]), FadeIn(thr[1]), FadeIn(self.pred), run_time=0.8)
        self.thr_static = thr
        self.say("Negatives cluster left, positives right — but they overlap.")
        self.wait(3.4)
        self.finish(2)

    # -- 03 formulas --------------------------------------------------------
    def formula_scene(self):
        self.mark("03")
        st = self.stage
        # Highlight the flagged tails at t = 0.50 and put formulas on the right.
        shade_p = dist_fill(MU_P, GREEN, t_from=0.50, opacity=0.42)
        shade_n = dist_fill(MU_N, RED, t_from=0.50, opacity=0.42)
        self.play(FadeOut(self.pred), FadeIn(shade_n), FadeIn(shade_p),
                  FadeOut(st["raxes"]), FadeOut(st["grid"]),
                  FadeOut(st["rlab_x"]), FadeOut(st["rlab_y"]),
                  run_time=0.7)
        self.shades = VGroup(shade_n, shade_p)
        card_t = panel(4.9, 1.72).move_to([3.5, 1.05, 0])
        f_t = VGroup(
            txt("TPR = TP / (TP + FN)", size=31, color=GREEN, weight=BOLD, font=MONO),
            txt("fraction of real positives caught", size=22, color=MUTED),
        ).arrange(DOWN, buff=0.16).move_to(card_t.get_center())
        card_f = panel(4.9, 1.72).move_to([3.5, -0.95, 0])
        f_f = VGroup(
            txt("FPR = FP / (FP + TN)", size=31, color=RED, weight=BOLD, font=MONO),
            txt("fraction of real negatives flagged", size=22, color=MUTED),
        ).arrange(DOWN, buff=0.16).move_to(card_f.get_center())
        self.formulas = VGroup(card_t, f_t, card_f, f_f)
        self.play(FadeIn(card_t), FadeIn(f_t, shift=UP * 0.12), run_time=0.7)
        self.say("TPR: of all real positives, how many did we catch?")
        self.wait(3.6)
        self.play(FadeIn(card_f), FadeIn(f_f, shift=UP * 0.12), run_time=0.7)
        self.say("FPR: of all real negatives, how many did we flag?")
        note = txt("green tail = TPR      red tail = FPR", size=23,
                   color=YELLOW, weight=BOLD, font=MONO)
        note.move_to([0, -2.84, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.5)
        self.note = note
        self.wait(2.6)
        self.finish(3)

    # -- 04-06 threshold sweep (main animation) -----------------------------
    def sweep_scene(self):
        st = self.stage
        # 04: reset to a high threshold; ROC point starts bottom-left.
        self.mark("04")
        head2 = header("THE SWEEP", "Move the threshold, trace the curve")
        self.play(FadeTransform(st["head"], head2),
                  FadeOut(self.formulas), FadeOut(self.note),
                  FadeOut(self.shades), FadeOut(self.thr_static),
                  run_time=0.7)
        st["head"] = head2
        self.play(FadeIn(st["raxes"]), FadeIn(st["grid"]),
                  FadeIn(st["rlab_x"]), FadeIn(st["rlab_y"]),
                  FadeIn(st["diag"]), run_time=0.5)
        state = self.sweep_state(0.95)
        self.play(FadeIn(state), run_time=0.8)
        self.say("Threshold high: almost nothing is flagged.")
        self.wait(1.2)
        for t in (0.85, 0.75):
            new = self.sweep_state(t)
            self.play(FadeTransform(state, new), run_time=1.5)
            state = new
            self.wait(0.7)
        self.say("Both rates near zero — the bottom-left corner.")
        self.finish(4)

        # 05: keep lowering; the point climbs and bows left.
        self.mark("05")
        self.say("Lower the threshold: TPR climbs, FPR follows.")
        for t in (0.65, 0.55, 0.45, 0.35):
            new = self.sweep_state(t)
            self.play(FadeTransform(state, new), run_time=1.6)
            state = new
            self.wait(0.55)
            if t == 0.55:
                self.say("Each threshold is one (FPR, TPR) point.")
        self.say("Together, the points trace the ROC curve.")
        self.finish(5)

        # 06: diagonal = random; finish the sweep to the top-right.
        self.mark("06")
        diag_lab = txt("random guessing", size=22, color=MUTED)
        diag_lab.rotate(0.785).move_to([rx(0.62), ry(0.50), 0])
        top_lab = txt("top-left = better", size=24, color=GREEN, weight=BOLD)
        top_lab.move_to([rx(0.42), ry(0.86), 0])
        self.play(FadeIn(diag_lab), FadeIn(top_lab), run_time=0.6)
        self.say("The diagonal is random guessing; bow top-left to win.")
        for t in (0.25, 0.15, 0.05, 0.00):
            new = self.sweep_state(t)
            self.play(FadeTransform(state, new), run_time=1.4)
            state = new
            self.wait(0.5)
        self.say("Flag everything: FPR = TPR = 1, the top-right corner.")
        self.state = state
        self.diag_lab = VGroup(diag_lab, top_lab)
        self.finish(6)

    # -- 07 area ------------------------------------------------------------
    def area_scene(self):
        self.mark("07")
        st = self.stage
        head3 = header("THE AREA", "AUC: one number for every threshold")
        area = roc_area()
        full = roc_trace(0.0)
        self.play(FadeTransform(st["head"], head3), FadeOut(self.state),
                  FadeOut(self.neg), FadeOut(self.pos), FadeOut(self.labels),
                  FadeOut(st["daxis"]), FadeOut(st["dticks"]), FadeOut(st["dlab"]),
                  FadeOut(st["lt"]),
                  run_time=0.7)
        st["head"] = head3
        self.play(FadeIn(area), Create(full), run_time=1.1)
        self.area_group = VGroup(area, full)
        big = chip("AUC ≈ 0.90", GREEN, w=2.7, h=0.82, size=36)
        big.move_to([rx(0.72), ry(0.30), 0])
        self.play(FadeIn(big, shift=UP * 0.15), run_time=0.6)
        self.say("AUC is the shaded area under the whole curve.")
        self.wait(3.2)
        c1 = chip("1.0 = perfect", BLUE, w=2.45, h=0.62, size=25)
        c1.move_to([-3.5, 1.35, 0])
        c2 = chip("0.5 = chance", ORANGE, w=2.45, h=0.62, size=25)
        c2.move_to([-3.5, 0.45, 0])
        c3 = txt("below 0.5? flip the\nscores and it beats chance",
                 size=22, color=MUTED)
        c3.move_to([-3.5, -0.55, 0])
        self.play(LaggedStart(FadeIn(c1, shift=UP * 0.12),
                              FadeIn(c2, shift=UP * 0.12),
                              FadeIn(c3, shift=UP * 0.12),
                              lag_ratio=0.25, run_time=1.1))
        self.say("1.0 is perfect separation; 0.5 is no better than chance.")
        self.wait(2.4)
        self.scale_chips = VGroup(c1, c2, c3, big)
        self.finish(7)
        # clear the whole stage for the interpretation scene
        stage_all = VGroup(*[v for v in st.values()])
        self.clear(stage_all,
                   self.area_group, self.scale_chips, self.diag_lab)

    # -- 08 interpretation --------------------------------------------------
    def interpret_scene(self):
        self.mark("08")
        head = header("THE INTERPRETATION", "Say this sentence in the interview")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # Score axis with sampled positive/negative pairs.
        ax_y = -0.55
        axis = Line([-5.6, ax_y, 0], [5.6, ax_y, 0], color=PANEL_EDGE,
                    stroke_width=3)
        ticks = VGroup()
        for v in (0.0, 0.5, 1.0):
            lab = txt(f"{v:.1f}", size=20, color=MUTED, font=MONO)
            lab.move_to([-5.6 + v * 11.2, ax_y - 0.32, 0])
            ticks.add(lab)
        ax_lab = txt("model score →", size=22, color=MUTED)
        ax_lab.move_to([0, ax_y - 0.72, 0])
        self.play(FadeIn(axis), FadeIn(ticks), FadeIn(ax_lab), run_time=0.6)
        pairs = [(0.78, 0.30), (0.62, 0.44), (0.88, 0.52), (0.55, 0.71)]
        pair_groups = []
        for i, (p, n) in enumerate(pairs):
            y = 1.55 - i * 0.52
            pd = Dot([-5.6 + p * 11.2, y, 0], radius=0.13, color=GREEN)
            nd = Dot([-5.6 + n * 11.2, y, 0], radius=0.13, color=BLUE)
            link = DashedLine(nd.get_center(), pd.get_center(),
                              color=GREEN if p > n else RED, stroke_width=2.5,
                              dash_length=0.09)
            verdict = txt("pos > neg ✓" if p > n else "pos < neg ✗",
                          size=21, color=GREEN if p > n else RED,
                          weight=BOLD, font=MONO)
            verdict.move_to([5.50, y, 0])
            g = VGroup(link, nd, pd, verdict)
            pair_groups.append(g)
            self.play(FadeIn(g, shift=UP * 0.1), run_time=0.65)
            if i == 0:
                self.say("Pick one random positive and one random negative.")
        legend = VGroup(
            Dot([-5.45, 2.02, 0], radius=0.11, color=GREEN),
            txt("random positive", size=22, color=GREEN),
            Dot([-2.55, 2.02, 0], radius=0.11, color=BLUE),
            txt("random negative", size=22, color=BLUE),
        )
        legend[1].next_to(legend[0], RIGHT, buff=0.18)
        legend[3].next_to(legend[2], RIGHT, buff=0.18)
        self.play(FadeIn(legend), run_time=0.5)
        formula = txt("AUC = P(score_pos > score_neg) + ½·P(tie) ≈ 0.90",
                      size=32, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, -2.15, 0])
        self.play(FadeIn(formula, shift=UP * 0.12), run_time=0.6)
        self.say("P(positive outscores negative) — that is the AUC.")
        self.wait(3.2)
        self.finish(8)
        self.clear(head, axis, ticks, ax_lab, legend, formula, *pair_groups)

    # -- 09 traps -----------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAPS", "What AUC does not tell you")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # Left: calibration.
        lc = panel(5.85, 4.35).move_to([-3.15, -0.15, 0])
        lt = txt("1 · Calibration is invisible", size=28, color=ORANGE,
                 weight=BOLD)
        lt.move_to([-3.15, 1.62, 0])
        bar_bg = RoundedRectangle(corner_radius=0.1, width=4.3, height=0.52,
                                  stroke_color=PANEL_EDGE, stroke_width=2,
                                  fill_color=PANEL, fill_opacity=1)
        bar_bg.move_to([-3.15, 0.72, 0])
        bar_pred = RoundedRectangle(corner_radius=0.1, width=4.3 * 0.9,
                                    height=0.52, stroke_width=0,
                                    fill_color=YELLOW, fill_opacity=0.85)
        bar_pred.move_to([-3.15 - 4.3 / 2 + 4.3 * 0.9 / 2, 0.72, 0])
        bar_obs = RoundedRectangle(corner_radius=0.1, width=4.3 * 0.6,
                                   height=0.52, stroke_width=0,
                                   fill_color=RED, fill_opacity=0.85)
        bar_obs.move_to([-3.15 - 4.3 / 2 + 4.3 * 0.6 / 2, -0.08, 0])
        lab_pred = txt("predicted 0.90", size=23, color=YELLOW, font=MONO)
        lab_pred.move_to([-3.15, 1.12, 0])
        lab_obs = txt("actually positive 60%", size=23, color=RED, font=MONO)
        lab_obs.move_to([-3.15, -0.52, 0])
        lnote = txt("ranking can be perfect while\nthe probabilities are wrong",
                    size=23, color=MUTED)
        lnote.move_to([-3.15, -1.55, 0])
        left = VGroup(lc, lt, bar_bg, bar_pred, lab_pred, bar_obs, lab_obs,
                      lnote)
        # Right: class imbalance / precision.
        rc = panel(5.85, 4.35).move_to([3.15, -0.15, 0])
        rt = txt("2 · Rare positives hide in FPR", size=28, color=RED,
                 weight=BOLD)
        rt.move_to([3.15, 1.62, 0])
        lines = VGroup(
            txt("10,000 cases · 100 positive (1%)", size=24, font=MONO),
            txt("TPR 0.90 → 90 true positives", size=24, color=GREEN, font=MONO),
            txt("FPR 0.05 → 495 false positives", size=24, color=RED, font=MONO),
            txt("precision = 90 / 585 ≈ 15%", size=27, color=YELLOW,
                weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.30, aligned_edge=LEFT)
        if lines.width > 5.15:
            lines.scale_to_fit_width(5.15)
        lines.move_to([3.15, 0.25, 0])
        rnote = txt("also check the precision–recall curve",
                    size=23, color=MUTED)
        rnote.move_to([3.15, -1.62, 0])
        right = VGroup(rc, rt, lines, rnote)
        self.play(FadeIn(left, shift=UP * 0.15), run_time=0.8)
        self.say("Trap 1: AUC ignores calibration — ranking is not probability.")
        self.wait(4.2)
        self.play(FadeIn(right, shift=UP * 0.15), run_time=0.8)
        self.say("Trap 2: rare positives — check precision–recall too.")
        self.wait(3.6)
        self.finish(9)
        self.clear(head, left, right)

    # -- 10 recap -----------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Sweep, plot, read the area")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · SWEEP", "every threshold\non the score", BLUE),
            ("2 · PLOT", "TPR against FPR\n— the ROC curve", GREEN),
            ("3 · READ", "area = AUC =\nP(pos outscores neg)", YELLOW),
        ]
        cards = []
        for j, (title, note, color) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            t = txt(title, size=27, color=color, weight=BOLD, font=MONO)
            t.move_to([x, 1.62, 0])
            n = txt(note, size=24, color=MUTED)
            n.move_to([x, 0.72, 0])
            g = VGroup(card, t, n)
            cards.append(g)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Sweep the threshold, plot TPR vs FPR, read the area.")
        self.wait(3.4)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Positives are 1 in 1,000. ROC or precision–recall — which do you trust, and why?",
                size=26, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: 1-in-1,000 positives — which curve, and why?")
        end = txt("ROC Curve & AUC — 5 / 50", size=24, color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.9)
        self.wait(0.4)
