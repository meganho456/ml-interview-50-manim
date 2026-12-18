"""
ML Interview 50, #12: Precision-Recall Curve & Average Precision.

Render a draft (720p) from the folder containing this file:
    manim -qm 12-pr-curve-ap.py PrCurveApVideo
Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 12-pr-curve-ap.py PrCurveApVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is shown
as on-screen captions. The voiced final muxes the generic synthetic
(Kokoro af_heart, speed 1.0) narration segments in the manifest onto this
render. That voice is not Megan's voice and not a clone of it.

Accuracy notes: the synthetic ranked list is 50 scored cases, 5 positive and
45 negative (prevalence 0.10), positives at ranks 1, 3, 6, 11, 19 when sorted
by descending score. Every precision/recall point, the traced PR curve, the
AP step rectangles, the ROC curve and both summary numbers are computed from
those labels/scores in this file, not drawn freehand:
  AP  = sum_n (R_n - R_{n-1}) * P_n = 0.20*(1 + 2/3 + 1/2 + 4/11 + 5/19)
      = 0.5587 -> 0.56
  ROC AUC (Mann-Whitney pairs) = 200/225 = 0.8889 -> 0.89
  Trapezoidal PR area (straight lines between all (R, P) points, anchored
  at (0, 1)) = 0.5216 -> 0.52, a different definition from step-wise AP.
  Random-ranking baseline precision = prevalence = 5/50 = 0.10, not 0.50.
"""
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Create, DashedLine, Dot, FadeIn, FadeOut,
    FadeTransform, LaggedStart, Line, Polygon, Rectangle, RoundedRectangle,
    Scene, Text, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# Segment durations (s), tuned to the Kokoro segment lengths + a short beat.
SEG = [11.2, 11.4, 11.4, 12.0, 12.5, 11.9, 13.5, 13.0, 14.5, 13.5]

# ---- synthetic data: 50 scored cases sorted by descending score ----------
POS_RANKS = [1, 3, 6, 11, 19]           # 1-based ranks of the positives
LABELS = [1 if (i + 1) in POS_RANKS else 0 for i in range(50)]
SCORES = [round(0.99 - 0.018 * i, 3) for i in range(50)]  # strictly decreasing
N_POS = sum(LABELS)                      # 5
N_NEG = len(LABELS) - N_POS              # 45
PREVALENCE = N_POS / len(LABELS)         # 0.10


def counts(k):
    """TP, FP when the top-k ranked cases are flagged (k from 0 to 50)."""
    tp = sum(LABELS[:k])
    return tp, k - tp


def precision(k):
    tp, fp = counts(k)
    return tp / (tp + fp) if k else 1.0  # (0, 1) anchor convention


def recall(k):
    return counts(k)[0] / N_POS


PR_POINTS = [(recall(k), precision(k)) for k in range(51)]  # k=0 -> (0, 1)
PREC_AT_POS = [precision(r) for r in POS_RANKS]
AP = sum((1.0 / N_POS) * p for p in PREC_AT_POS)
ROC_POINTS = [(counts(k)[1] / N_NEG, counts(k)[0] / N_POS) for k in range(51)]
ROC_AUC = sum(1 for i, y in enumerate(LABELS) if y
              for j, z in enumerate(LABELS) if not z and i < j) / (N_POS * N_NEG)
TRAP_PR = sum((PR_POINTS[i + 1][0] - PR_POINTS[i][0])
              * (PR_POINTS[i + 1][1] + PR_POINTS[i][1]) / 2
              for i in range(len(PR_POINTS) - 1))

assert SCORES == sorted(SCORES, reverse=True) and len(set(SCORES)) == 50
assert (N_POS, N_NEG) == (5, 45) and abs(PREVALENCE - 0.10) < 1e-12
assert abs(AP - 0.5586921850079745) < 1e-12, AP
assert abs(ROC_AUC - 200 / 225) < 1e-12, ROC_AUC
assert abs(TRAP_PR - 0.5215683147262095) < 1e-12, TRAP_PR
assert abs(precision(19) - 5 / 19) < 1e-12 and recall(19) == 1.0
print(f"AP={AP:.4f} ROC_AUC={ROC_AUC:.4f} TRAP_PR={TRAP_PR:.4f} "
      f"prevalence={PREVALENCE:.2f} prec_at_pos="
      f"{[round(p, 4) for p in PREC_AT_POS]}", flush=True)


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


def corner_line(points, color, width=5):
    m = VMobject()
    m.set_points_as_corners(points)
    m.set_stroke(color=color, width=width)
    return m


# Main-stage geometry: ranked list left, PR space right (as pilot #5).
RX0, RX1, RY0, RY1 = 1.55, 5.45, -1.85, 2.05   # recall 0..1, precision 0..1
GRID_X0, GRID_DX = -6.02, 0.565                 # 10 columns
GRID_Y0, GRID_DY = 1.55, 0.60                   # 5 rows, rank order wraps


def rx(r):
    return RX0 + r * (RX1 - RX0)


def ry(p):
    return RY0 + p * (RY1 - RY0)


def grid_pos(rank):
    i = rank - 1
    return [GRID_X0 + (i % 10) * GRID_DX, GRID_Y0 - (i // 10) * GRID_DY, 0]


def pr_trace(k, color=GREEN, width=5):
    pts = [[rx(r), ry(p), 0] for r, p in PR_POINTS[:k + 1]]
    if len(pts) < 2:
        pts = pts + [pts[-1]]
    return corner_line(pts, color, width=width)


def ap_rectangles(opacity=0.30):
    """One shaded step per positive: width dR = 0.20, height P at that rank."""
    rects = VGroup()
    for i, p in enumerate(PREC_AT_POS):
        x0, x1 = rx(i / N_POS), rx((i + 1) / N_POS)
        rect = Rectangle(width=x1 - x0, height=ry(p) - RY0,
                         stroke_color=GREEN, stroke_width=2,
                         fill_color=GREEN if i % 2 == 0 else BLUE,
                         fill_opacity=opacity)
        rect.move_to([(x0 + x1) / 2, (RY0 + ry(p)) / 2, 0])
        lab = txt(f"{p:.2f}", size=21, color=INK, weight=BOLD, font=MONO)
        lab.move_to([(x0 + x1) / 2, ry(p) - 0.24, 0])
        rects.add(VGroup(rect, lab))
    return rects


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


class PrCurveApVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.stage = self.build_stage()
        self.setup_scene()       # 02
        self.formula_scene()     # 03
        self.sweep_scene()       # 04-05
        self.baseline_scene()    # 06
        self.ap_scene()          # 07
        self.contrast_scene()    # 08
        self.trap_scene()        # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge, title_row, hook = self.title_card(
            "ML INTERVIEW 50   •   CLASSIFICATION METRICS", "12.",
            "Precision–Recall Curve & AP",
            "ROC AUC 0.89, AP 0.56 — same ranking, different story")
        ox, oy, s = -4.55, -2.55, 3.1
        axes = VGroup(
            Line([ox, oy, 0], [ox + s, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + s, 0], color=PANEL_EDGE, stroke_width=3),
            DashedLine([ox, oy + PREVALENCE * s, 0],
                       [ox + s, oy + PREVALENCE * s, 0], color=ORANGE,
                       stroke_width=3, dash_length=0.12),
        )
        rects = VGroup()
        for i, p in enumerate(PREC_AT_POS):
            r = Rectangle(width=s / N_POS, height=p * s, stroke_width=0,
                          fill_color=GREEN if i % 2 == 0 else BLUE,
                          fill_opacity=0.30)
            r.move_to([ox + (i + 0.5) * s / N_POS, oy + p * s / 2, 0])
            rects.add(r)
        pts = [[ox + r * s, oy + p * s, 0] for r, p in PR_POINTS]
        line = corner_line(pts, GREEN, width=5)
        base_lab = txt("baseline = prevalence = 0.10", size=22, color=ORANGE,
                       weight=BOLD, font=MONO)
        base_lab.move_to([ox + s / 2, oy - 0.32, 0])
        big = chip("AP = 0.56", GREEN, w=2.6, h=0.82, size=36)
        big.move_to([2.55, 0.05, 0])
        sub = txt("positives are rare: 5 of 50", size=28, color=MUTED)
        sub.move_to([2.55, -0.75, 0])
        sub2 = txt("judge AP against 0.10, not 0.50", size=28, color=YELLOW)
        sub2.move_to([2.55, -1.35, 0])
        self.play(FadeIn(axes), run_time=0.5)
        self.play(FadeIn(rects), Create(line), FadeIn(base_lab), run_time=1.2)
        self.play(FadeIn(big, shift=UP * 0.15), FadeIn(sub), FadeIn(sub2),
                  run_time=0.7)
        self.say("ROC AUC 0.89, AP 0.56 — rare positives change the story.")
        self.wait(2.0)
        self.finish(1)
        self.clear(badge, title_row, hook, axes, rects, line, base_lab,
                   big, sub, sub2)

    # -- shared stage -------------------------------------------------------
    def build_stage(self):
        head = header("THE SETUP", "Sort by score: a threshold is a cutoff")
        lpan = panel(5.85, 4.85).move_to([-3.5, 0.05, 0])
        rpan = panel(5.85, 4.85).move_to([3.5, 0.05, 0])
        lt = txt("ranked list · score high → low", size=25, color=YELLOW,
                 weight=BOLD)
        lt.move_to([-6.35 + lt.width / 2, 2.32, 0])
        rt = txt("precision–recall space", size=25, color=YELLOW, weight=BOLD)
        rt.move_to([0.95 + rt.width / 2, 2.32, 0])
        raxes = VGroup(
            Line([RX0, RY0, 0], [RX1, RY0, 0], color=PANEL_EDGE, stroke_width=3),
            Line([RX0, RY0, 0], [RX0, RY1, 0], color=PANEL_EDGE, stroke_width=3),
        )
        grid = VGroup()
        for v in (0.5, 1.0):
            grid.add(DashedLine([rx(v), RY0, 0], [rx(v), RY1, 0],
                                color=PANEL_EDGE, stroke_width=1.5,
                                dash_length=0.08))
            grid.add(DashedLine([RX0, ry(v), 0], [RX1, ry(v), 0],
                                color=PANEL_EDGE, stroke_width=1.5,
                                dash_length=0.08))
            a = txt(f"{v:.1f}", size=20, color=MUTED, font=MONO)
            a.move_to([rx(v), RY0 - 0.28, 0])
            b = txt(f"{v:.1f}", size=20, color=MUTED, font=MONO)
            b.move_to([RX0 - 0.34, ry(v), 0])
            grid.add(a, b)
        zero = txt("0", size=20, color=MUTED, font=MONO)
        zero.move_to([RX0 - 0.34, RY0 - 0.28, 0])
        grid.add(zero)
        rlab_x = txt("recall →", size=23, color=ORANGE, weight=BOLD, font=MONO)
        rlab_x.move_to([3.5, RY0 - 0.55, 0])
        rlab_y = txt("precision →", size=23, color=GREEN, weight=BOLD, font=MONO)
        rlab_y.rotate(1.5708).move_to([RX0 - 0.80, 0.1, 0])
        legend = VGroup(
            txt("+  positive (5)", size=24, color=GREEN, weight=BOLD, font=MONO),
            txt("−  negative (45)", size=24, color=BLUE, weight=BOLD, font=MONO),
        ).arrange(RIGHT, buff=0.55)
        legend.move_to([-3.5, -1.52, 0])
        note = txt("prevalence = 5 / 50 = 0.10", size=25, color=YELLOW,
                   weight=BOLD, font=MONO)
        note.move_to([-3.5, -2.08, 0])
        return dict(head=head, lpan=lpan, rpan=rpan, lt=lt, rt=rt,
                    raxes=raxes, grid=grid, rlab_x=rlab_x, rlab_y=rlab_y,
                    legend=legend, note=note)

    def readout(self, k):
        tp, fp = counts(k)
        s = (f"flag top {k}    TP {tp}    FP {fp}    "
             f"P = {precision(k):.2f}    R = {recall(k):.2f}")
        r = txt(s, size=26, weight=BOLD, font=MONO)
        r.move_to([0, -2.84, 0])
        return r

    def sweep_state(self, k, readout=True):
        """Ranked-list chips + traced PR curve at cutoff k, one group."""
        chips = VGroup()
        for rank in range(1, 51):
            pos = LABELS[rank - 1] == 1
            flagged = rank <= k
            if flagged:
                color = GREEN if pos else RED
                fill_op, sym_color = 0.38, INK
            else:
                color = GREEN if pos else BLUE
                fill_op, sym_color = 0.05, color
            box = RoundedRectangle(corner_radius=0.09, width=0.50, height=0.50,
                                   stroke_color=color,
                                   stroke_width=3 if flagged else 2,
                                   fill_color=color, fill_opacity=fill_op)
            box.move_to(grid_pos(rank))
            sym = txt("+" if pos else "−", size=26, color=sym_color,
                      weight=BOLD, font=MONO)
            sym.move_to(grid_pos(rank))
            chips.add(VGroup(box, sym))
        parts = [chips, pr_trace(k)]
        if k >= 1:
            ring = RoundedRectangle(corner_radius=0.12, width=0.62, height=0.62,
                                    stroke_color=YELLOW, stroke_width=4,
                                    fill_opacity=0)
            ring.move_to(grid_pos(k))
            dot = Dot([rx(recall(k)), ry(precision(k)), 0], radius=0.11,
                      color=YELLOW)
            parts += [ring, dot]
        if readout:
            parts.append(self.readout(k))
        return VGroup(*parts)

    # -- 02 setup -----------------------------------------------------------
    def setup_scene(self):
        self.mark("02")
        st = self.stage
        self.play(FadeIn(st["head"], shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(st["lpan"]), FadeIn(st["rpan"]),
                  FadeIn(st["lt"]), FadeIn(st["rt"]), run_time=0.6)
        self.play(FadeIn(st["raxes"]), FadeIn(st["grid"]),
                  FadeIn(st["rlab_x"]), FadeIn(st["rlab_y"]), run_time=0.6)
        self.state = self.sweep_state(0, readout=False)
        self.play(FadeIn(self.state), run_time=0.9)
        self.say("50 cases sorted by score: 5 positive, 45 negative.")
        self.wait(2.2)
        self.play(FadeIn(st["legend"], shift=UP * 0.12), run_time=0.5)
        self.play(FadeIn(st["note"], shift=UP * 0.12), run_time=0.5)
        self.say("Prevalence is 10% — a threshold is a cutoff in this list.")
        self.wait(2.6)
        self.finish(2)

    # -- 03 formulas --------------------------------------------------------
    def formula_scene(self):
        self.mark("03")
        cards = []
        specs = [("PRECISION", GREEN, "P = TP / (TP + FP)",
                  "of everything flagged, how much was real"),
                 ("RECALL", ORANGE, "R = TP / (TP + FN)",
                  "of all 5 positives, how many we flagged")]
        for j, (t, c, f, n) in enumerate(specs):
            x = -3.1 + 6.2 * j
            card = panel(5.85, 0.88).move_to([x, -2.68, 0])
            ff = txt(f, size=27, color=c, weight=BOLD, font=MONO)
            ff.move_to([x, -2.52, 0])
            nn = txt(n, size=20, color=MUTED)
            nn.move_to([x, -2.86, 0])
            g = VGroup(card, ff, nn)
            cards.append(g)
        self.play(FadeIn(cards[0], shift=UP * 0.12), run_time=0.6)
        self.say("Precision: true positives over everything flagged.")
        self.wait(3.8)
        self.play(FadeIn(cards[1], shift=UP * 0.12), run_time=0.6)
        self.say("Recall: true positives over all five positives.")
        self.wait(3.8)
        self.formula_cards = VGroup(*cards)
        self.finish(3)

    # -- 04-05 threshold sweep (main animation) -----------------------------
    def sweep_scene(self):
        st = self.stage
        self.mark("04")
        head2 = header("THE SWEEP", "Move the cutoff, trace the curve")
        self.play(FadeTransform(st["head"], head2),
                  FadeOut(self.formula_cards), run_time=0.7)
        st["head"] = head2
        for k, cap in [(1, "Rank 1 is positive: R = 0.20, P = 1.00."),
                       (3, "Rank 3: another positive, P = 0.67, R = 0.40."),
                       (6, "Rank 6: 3 caught, P = 0.50, R = 0.60.")]:
            new = self.sweep_state(k)
            self.play(FadeTransform(self.state, new), run_time=1.7)
            self.state = new
            self.say(cap)
            self.wait(1.1)
        self.finish(4)

        self.mark("05")
        for k, cap in [(11, "Rank 11: R = 0.80, but P down to 0.36."),
                       (19, "Last positive, rank 19: R = 1, P = 0.26."),
                       (35, "Recall stays 1 — precision keeps diluting."),
                       (50, "Flag everything: P = 5/50 = 0.10.")]:
            new = self.sweep_state(k)
            self.play(FadeTransform(self.state, new), run_time=1.7)
            self.state = new
            self.say(cap)
            self.wait(0.9)
        self.finish(5)

    # -- 06 baseline --------------------------------------------------------
    def baseline_scene(self):
        self.mark("06")
        st = self.stage
        head3 = header("THE BASELINE", "Chance is prevalence, not 0.50")
        base = DashedLine([RX0, ry(PREVALENCE), 0], [RX1, ry(PREVALENCE), 0],
                          color=ORANGE, stroke_width=4, dash_length=0.14)
        base_lab = txt("random ranking: P = prevalence = 0.10", size=23,
                       color=ORANGE, weight=BOLD, font=MONO)
        base_lab.move_to([rx(0.52), ry(PREVALENCE) + 0.34, 0])
        self.play(FadeTransform(st["head"], head3), run_time=0.6)
        st["head"] = head3
        self.play(Create(base), FadeIn(base_lab, shift=UP * 0.12), run_time=0.9)
        self.say("A random ranking sits at precision = prevalence = 0.10.")
        self.wait(3.0)
        big = chip("baseline 0.10  ≠  0.50", ORANGE, w=4.3, h=0.78, size=32)
        big.move_to([-3.5, -1.80, 0])
        self.play(FadeOut(st["legend"]), FadeOut(st["note"]),
                  FadeIn(big, shift=UP * 0.15), run_time=0.7)
        self.say("Judge AP against 0.10 — 0.50 is the ROC baseline.")
        self.wait(2.8)
        self.baseline_group = VGroup(base, base_lab, big)
        self.baseline_fade = VGroup(base_lab, big)
        self.finish(6)

    # -- 07 AP as weighted sum ----------------------------------------------
    def ap_scene(self):
        self.mark("07")
        st = self.stage
        head4 = header("AVERAGE PRECISION", "Precision, weighted by recall gained")
        rects = ap_rectangles()
        self.play(FadeTransform(st["head"], head4),
                  FadeOut(self.baseline_fade), run_time=0.6)
        st["head"] = head4
        self.play(LaggedStart(*[FadeIn(r) for r in rects], lag_ratio=0.22,
                              run_time=1.6))
        self.say("Each positive adds a step: width ΔR = 0.20, height = P.")
        self.wait(2.6)
        formula = VGroup(
            txt("AP = Σ ΔRₙ · Pₙ", size=30, color=YELLOW, weight=BOLD,
                font=MONO),
            txt("= 0.20 × (1.00 + 0.67 + 0.50 + 0.36 + 0.26) = 0.56",
                size=24, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.16)
        if formula.width > 5.6:
            formula.scale_to_fit_width(5.6)
        formula.move_to([-3.5, -1.80, 0])
        self.play(FadeIn(formula, shift=UP * 0.12), run_time=0.7)
        self.say("AP = 0.20 × (1.00 + 0.67 + 0.50 + 0.36 + 0.26) = 0.56.")
        self.wait(3.0)
        self.ap_group = VGroup(rects, formula)
        self.finish(7)
        stage_all = VGroup(*[v for v in st.values()
                             if v is not st["legend"] and v is not st["note"]])
        self.clear(stage_all, self.state, self.baseline_group, self.ap_group)

    # -- 08 contrast with ROC ------------------------------------------------
    def contrast_scene(self):
        self.mark("08")
        head = header("THE CONTRAST", "Same ranking: ROC 0.89, AP 0.56")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        panels = []
        for j, (title, color) in enumerate([("ROC curve", BLUE),
                                            ("PR curve", GREEN)]):
            x = -3.15 + 6.3 * j
            card = panel(5.85, 3.9).move_to([x, 0.35, 0])
            tt = txt(title, size=28, color=color, weight=BOLD)
            tt.move_to([x, 1.95, 0])
            ox, oy, s = x - 1.35, -1.15, 2.7
            axes = VGroup(
                Line([ox, oy, 0], [ox + s, oy, 0], color=PANEL_EDGE,
                     stroke_width=3),
                Line([ox, oy, 0], [ox, oy + s, 0], color=PANEL_EDGE,
                     stroke_width=3),
            )
            if j == 0:
                pts = [[ox + f * s, oy + t * s, 0] for f, t in ROC_POINTS]
                area = Polygon(*(pts + [[ox + s, oy, 0], [ox, oy, 0]]),
                               stroke_width=0, fill_color=BLUE,
                               fill_opacity=0.22)
                diag = DashedLine([ox, oy, 0], [ox + s, oy + s, 0],
                                  color=MUTED, stroke_width=2.5,
                                  dash_length=0.12)
                curve = corner_line(pts, BLUE, width=5)
                extra = VGroup(diag, area, curve)
                big = chip("AUC = 0.89", BLUE, w=2.4, h=0.7, size=30)
                note = txt("baseline 0.50", size=23, color=MUTED, font=MONO)
            else:
                rects = VGroup()
                for i, p in enumerate(PREC_AT_POS):
                    r = Rectangle(width=s / N_POS, height=p * s,
                                  stroke_width=0,
                                  fill_color=GREEN if i % 2 == 0 else BLUE,
                                  fill_opacity=0.30)
                    r.move_to([ox + (i + 0.5) * s / N_POS, oy + p * s / 2, 0])
                    rects.add(r)
                pts = [[ox + r * s, oy + p * s, 0] for r, p in PR_POINTS]
                base = DashedLine([ox, oy + PREVALENCE * s, 0],
                                  [ox + s, oy + PREVALENCE * s, 0],
                                  color=ORANGE, stroke_width=3,
                                  dash_length=0.12)
                curve = corner_line(pts, GREEN, width=5)
                extra = VGroup(rects, base, curve)
                big = chip("AP = 0.56", GREEN, w=2.4, h=0.7, size=30)
                note = txt("baseline 0.10", size=23, color=ORANGE, font=MONO)
            big.move_to([x + 1.55, 0.95, 0])
            note.move_to([x + 1.55, 0.25, 0])
            g = VGroup(card, tt, axes, extra, big, note)
            panels.append(g)
            self.play(FadeIn(g, shift=UP * 0.15), run_time=0.85)
            self.wait(0.9)
        self.say("ROC divides by all 45 negatives; precision by the flagged set.")
        strip = txt("at rank 19:   FPR = 14/45 = 0.31      precision = 5/19 = 0.26",
                    size=27, color=YELLOW, weight=BOLD, font=MONO)
        if strip.width > 12.2:
            strip.scale_to_fit_width(12.2)
        strip.move_to([0, -2.15, 0])
        self.play(FadeIn(strip, shift=UP * 0.12), run_time=0.6)
        self.say("False alarms loom large in precision when positives are rare.")
        self.wait(2.6)
        self.finish(8)
        self.clear(head, strip, *panels)

    # -- 09 traps ------------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAPS", "Name your definition, know your baseline")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # Left: step AP vs trapezoidal interpolation on the same points.
        lc = panel(5.85, 4.35).move_to([-3.15, -0.15, 0])
        lt = txt("1 · AP ≠ interpolated PR-AUC", size=27, color=ORANGE,
                 weight=BOLD)
        lt.move_to([-3.15, 1.62, 0])
        ox, oy, s = -5.35, -1.55, 2.55
        axes = VGroup(
            Line([ox, oy, 0], [ox + s, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + s, 0], color=PANEL_EDGE, stroke_width=3),
        )
        rects = VGroup()
        for i, p in enumerate(PREC_AT_POS):
            r = Rectangle(width=s / N_POS, height=p * s, stroke_color=GREEN,
                          stroke_width=2,
                          fill_color=GREEN if i % 2 == 0 else BLUE,
                          fill_opacity=0.25)
            r.move_to([ox + (i + 0.5) * s / N_POS, oy + p * s / 2, 0])
            rects.add(r)
        trap_pts = [[ox + r * s, oy + p * s, 0] for r, p in PR_POINTS]
        trap_line = corner_line(trap_pts, ORANGE, width=4)
        trap_line.set_stroke(opacity=0.95)
        lab_step = txt("step AP = 0.56", size=24, color=GREEN, weight=BOLD,
                       font=MONO)
        lab_step.move_to([-1.55, 0.85, 0])
        lab_trap = txt("trapezoid = 0.52", size=24, color=ORANGE, weight=BOLD,
                       font=MONO)
        lab_trap.move_to([-1.55, 0.25, 0])
        lnote = txt("straight lines between points\nare a different definition",
                    size=22, color=MUTED)
        lnote.move_to([-3.15, -1.98, 0])
        left = VGroup(lc, lt, axes, rects, trap_line, lab_step, lab_trap,
                      lnote)
        # Right: baseline is prevalence.
        rc = panel(5.85, 4.35).move_to([3.15, -0.15, 0])
        rt = txt("2 · Baseline is prevalence", size=27, color=RED, weight=BOLD)
        rt.move_to([3.15, 1.62, 0])
        bx0, bx1, by0, by1 = 1.15, 5.15, -1.55, 1.0
        baxes = VGroup(
            Line([bx0, by0, 0], [bx1, by0, 0], color=PANEL_EDGE, stroke_width=3),
            Line([bx0, by0, 0], [bx0, by1, 0], color=PANEL_EDGE, stroke_width=3),
        )
        y_half = by0 + 0.5 * (by1 - by0)
        y_prev = by0 + PREVALENCE * (by1 - by0)
        half = DashedLine([bx0, y_half, 0], [bx1, y_half, 0], color=MUTED,
                          stroke_width=3, dash_length=0.12)
        cross = VGroup(
            Line([bx1 - 0.55, y_half - 0.22, 0], [bx1 - 0.11, y_half + 0.22, 0],
                 color=RED, stroke_width=5),
            Line([bx1 - 0.55, y_half + 0.22, 0], [bx1 - 0.11, y_half - 0.22, 0],
                 color=RED, stroke_width=5),
        )
        half_lab = txt("0.50 — ROC baseline", size=23, color=MUTED, font=MONO)
        half_lab.move_to([3.15, y_half + 0.38, 0])
        prev = DashedLine([bx0, y_prev, 0], [bx1, y_prev, 0], color=ORANGE,
                          stroke_width=4, dash_length=0.14)
        prev_lab = txt("0.10 = prevalence — PR baseline", size=23,
                       color=ORANGE, weight=BOLD, font=MONO)
        if prev_lab.width > 5.3:
            prev_lab.scale_to_fit_width(5.3)
        prev_lab.move_to([3.15, y_prev + 0.38, 0])
        rnote = txt("AP 0.56 vs baseline 0.10 is strong;\nvs 0.50 it only looks mediocre",
                    size=22, color=MUTED)
        rnote.move_to([3.15, -1.95, 0])
        right = VGroup(rc, rt, baxes, half, cross, half_lab, prev, prev_lab,
                       rnote)
        self.play(FadeIn(left, shift=UP * 0.15), run_time=0.8)
        self.say("Trap 1: step AP 0.56 ≠ trapezoidal PR area 0.52.")
        self.wait(3.6)
        self.play(FadeIn(right, shift=UP * 0.15), run_time=0.8)
        self.say("Trap 2: the chance baseline is prevalence, not 0.50.")
        self.wait(3.2)
        self.finish(9)
        self.clear(head, left, right)

    # -- 10 recap ------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Sweep, plot, read AP against prevalence")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · SWEEP", "cutoff down the\nranked list", BLUE),
            ("2 · PLOT", "precision against\nrecall", GREEN),
            ("3 · READ", "AP = Σ ΔR·P,\nbaseline = prevalence", YELLOW),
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
        self.say("Sweep the cutoff, plot P vs R, read AP vs prevalence.")
        self.wait(3.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Prevalence falls to 0.1%. What happens to AP, the baseline, and ROC AUC?",
                size=26, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: prevalence 0.1% — AP, baseline, ROC AUC?")
        end = txt("Precision–Recall Curve & AP — 12 / 50", size=24,
                  color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.9)
        self.wait(0.4)
