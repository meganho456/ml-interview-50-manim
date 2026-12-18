"""
ML Interview 50, #16: Offline vs Online Metrics.

Draft:  manim -qm ml16_offline_online_metrics.py OfflineOnlineMetricsVideo
Final:  manim -qh --frame_rate 30 ml16_offline_online_metrics.py OfflineOnlineMetricsVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy / internal consistency (original toy launch, hardcoded):
  Offline: AUC 0.81 -> 0.84 (+0.03), log loss 0.412 -> 0.389 (lower better).
  Online per 100,000 impressions, old -> new:
    clicks 4,200 (CTR 4.20%) -> 4,020 (CTR 4.02%, -4.3% relative);
    purchases 420 (10.0% of clicks) -> 386 (9.6% of clicks, rounded);
    revenue at $45/order: $18,900 -> $17,370.
    p95 latency 180 ms -> 216 ms (+20%).
  Goodhart panel is a separate illustrative proxy-optimization scenario
  (CTR 4.2% -> 5.1% while 30-day retention 62% -> 54%), not the same launch.
  Correlation r in segment 8 is computed in code from the 12 plotted
  (delta-AUC, delta-revenue %) launch points. Curves are schematic shapes
  with labelled endpoints, not fitted data.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine,
    DecimalNumber, Dot, FadeIn, FadeOut, FadeTransform, LaggedStart, Line,
    MoveAlongPath, Polygon, RoundedRectangle, Scene, Text, Transform,
    ValueTracker, VGroup, VMobject, Write, always_redraw,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# segment slot durations (narration duration + pause), filled from manifest
SEG = [11.35, 12.42, 11.29, 11.99, 11.71, 11.59, 11.67, 11.69, 11.03, 11.82]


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


def chip(value, color, w=1.5, h=0.62, size=27):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.12:
        lab.scale_to_fit_width(w - 0.12)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


def curve(points, color, width=5):
    m = VMobject()
    m.set_points_smoothly([[x, y, 0] for x, y in points])
    m.set_stroke(color=color, width=width)
    return m


def axes(x0, y0, w, h):
    return VGroup(
        Line([x0, y0, 0], [x0 + w, y0, 0], color=PANEL_EDGE, stroke_width=3),
        Line([x0, y0, 0], [x0, y0 + h, 0], color=PANEL_EDGE, stroke_width=3))


# 12 past launches: (delta AUC, delta revenue %)
LAUNCHES = [(0.010, 0.8), (0.020, -0.4), (0.015, 1.2), (0.030, -0.9),
            (0.005, 0.2), (0.025, 0.6), (0.040, -1.5), (0.012, -0.2),
            (0.035, 0.9), (0.020, 0.1), (0.008, -0.7), (0.028, 1.4)]


def pearson(pts):
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    num = sum((x - mx) * (y - my) for x, y in pts)
    den = math.sqrt(sum((x - mx) ** 2 for x, y in pts) *
                    sum((y - my) ** 2 for x, y in pts))
    return num / den


R_CORR = pearson(LAUNCHES)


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


class OfflineOnlineMetricsVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()      # 01 hook
        self.offline_scene()    # 02
        self.online_scene()     # 03 funnel
        self.shift_scene()      # 04 distribution shift
        self.loop_scene()       # 05 feedback loop / position bias
        self.goodhart_scene()   # 06 proxy trap
        self.timing_scene()     # 07 novelty + delayed labels
        self.corr_scene()       # 08 validate the bridge
        self.ladder_scene()     # 09 shadow / interleaving / A-B
        self.recap_scene()      # 10

    # -- 01 title / hook -----------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   EVALUATION", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.08, 0])
        num = txt("16.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Offline vs Online Metrics", size=50, weight=BOLD)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.38, 0])
        hook = txt("AUC up, clicks down — how can a better model do worse?",
                   size=30, color=MUTED).move_to([0, 1.66, 0])

        def dash(cx, name, color, old, new, unit, up):
            p = panel(5.3, 3.1).move_to([cx, -0.75, 0])
            lab = txt(name, size=27, color=color, weight=BOLD, font=MONO)
            lab.move_to([cx, 0.42, 0])
            # bar chart: old vs new heights
            base = -1.95
            h_old, h_new = (1.02, 1.42) if up else (1.42, 0.96)
            b1 = RoundedRectangle(corner_radius=0.06, width=1.05, height=h_old,
                                  stroke_width=0, fill_color=MUTED,
                                  fill_opacity=0.75)
            b1.move_to([cx - 1.25, base + h_old / 2, 0])
            b2 = RoundedRectangle(corner_radius=0.06, width=1.05, height=0.08,
                                  stroke_width=0, fill_color=color,
                                  fill_opacity=0.95)
            b2.move_to([cx + 0.55, base + 0.04, 0])
            b2_full = RoundedRectangle(corner_radius=0.06, width=1.05,
                                       height=h_new, stroke_width=0,
                                       fill_color=color, fill_opacity=0.95)
            b2_full.move_to([cx + 0.55, base + h_new / 2, 0])
            v1 = txt(old, size=26, color=MUTED, font=MONO)
            v1.move_to([cx - 1.25, base + h_old + 0.28, 0])
            v2 = txt(new, size=30, color=color, weight=BOLD, font=MONO)
            v2.move_to([cx + 0.55, base + h_new + 0.3, 0])
            arrow = Arrow([cx + 1.55, base + 0.35, 0],
                          [cx + 1.55, base + (1.55 if up else 0.35), 0]
                          if up else [cx + 1.55, base + 0.35, 0],
                          color=color, stroke_width=7, buff=0)
            if not up:
                arrow = Arrow([cx + 1.55, base + 1.55, 0],
                              [cx + 1.55, base + 0.35, 0],
                              color=color, stroke_width=7, buff=0)
            unit_t = txt(unit, size=22, color=MUTED).move_to([cx, -2.18, 0])
            return (VGroup(p, lab, b1, v1, unit_t),
                    VGroup(b2, v2, arrow), b2, b2_full)

        left_static, left_dyn, lb, lb_full = dash(
            -3.35, "OFFLINE  AUC", GREEN, "0.81", "0.84", "held-out history", True)
        right_static, right_dyn, rb, rb_full = dash(
            3.35, "ONLINE  CTR", RED, "4.20%", "4.02%", "real users, live", False)
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.6)
        self.play(FadeIn(left_static), FadeIn(right_static), run_time=0.8)
        self.play(Transform(lb, lb_full), Transform(rb, rb_full),
                  FadeIn(left_dyn[1]), FadeIn(left_dyn[2]),
                  FadeIn(right_dyn[1]), FadeIn(right_dyn[2]), run_time=1.6)
        self.say("Offline says better. Online says worse. Which one is lying?")
        self.wait(2.2)
        self.finish(1)
        self.clear(badge, row, hook, left_static, left_dyn,
                   right_static, right_dyn)

    # -- 02 offline ----------------------------------------------------------
    def offline_scene(self):
        self.mark("02")
        head = header("OFFLINE = FROZEN HISTORY",
                      "Grade the model before anyone sees it")
        # log panel with rows streaming in
        p = panel(6.1, 4.3).move_to([-3.3, -0.55, 0])
        plab = txt("logged data  •  last month", size=24, color=BLUE,
                   weight=BOLD, font=MONO).move_to([-3.3, 1.28, 0])
        rows = VGroup()
        for i in range(6):
            y = 0.78 - i * 0.44
            dots = VGroup(*[Dot([-5.75 + j * 0.62, y, 0], radius=0.075,
                                color=BLUE if (i + j) % 3 else ORANGE)
                            for j in range(6)])
            bar = Line([-1.85, y, 0], [-1.05, y, 0], color=PANEL_EDGE,
                       stroke_width=6)
            rows.add(VGroup(dots, bar))
        split_lab = txt("train  |  held-out test", size=23, color=MUTED,
                        font=MONO).move_to([-3.3, -2.48, 0])
        freeze = chip("FROZEN", BLUE, w=1.9, h=0.6, size=25)
        freeze.move_to([-3.3, -1.95, 0])
        # metric cards right
        c1 = panel(5.2, 1.85).move_to([3.5, 0.95, 0])
        c1t = txt("AUC  (ranking)", size=25, color=GREEN, weight=BOLD,
                  font=MONO).move_to([3.55, 1.48, 0])
        c1v = txt("0.81  →  0.84", size=38, weight=BOLD, font=MONO)
        c1v.move_to([3.55, 0.88, 0])
        c1n = txt("P(score of a click  >  score of a non-click)",
                  size=21, color=MUTED).move_to([3.55, 0.32, 0])
        c2 = panel(5.2, 1.85).move_to([3.5, -1.25, 0])
        c2t = txt("log loss  (probabilities)", size=23, color=BLUE,
                  weight=BOLD, font=MONO).move_to([3.55, -0.72, 0])
        c2v = txt("0.412  →  0.389", size=38, weight=BOLD, font=MONO)
        c2v.move_to([3.55, -1.32, 0])
        c2n = txt("lower is better  •  punishes confident errors",
                  size=21, color=MUTED).move_to([3.55, -1.88, 0])
        note = txt("fast • cheap • repeatable", size=24, color=YELLOW,
                   weight=BOLD).move_to([3.55, -2.5, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(p), FadeIn(plab), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.3) for r in rows],
                              lag_ratio=0.12), run_time=1.6)
        self.play(FadeIn(split_lab), FadeIn(freeze, shift=UP * 0.12),
                  run_time=0.7)
        self.play(FadeIn(c1), FadeIn(c1t), FadeIn(c1v), FadeIn(c1n),
                  run_time=0.8)
        self.play(FadeIn(c2), FadeIn(c2t), FadeIn(c2v), FadeIn(c2n),
                  FadeIn(note), run_time=0.8)
        self.say("Offline: AUC for ranking, log loss for probabilities — on frozen data.")
        self.wait(1.8)
        self.finish(2)
        self.clear(head, p, plab, rows, split_lab, freeze,
                   c1, c1t, c1v, c1n, c2, c2t, c2v, c2n, note)

    # -- 03 online funnel ----------------------------------------------------
    def online_scene(self):
        self.mark("03")
        head = header("ONLINE = REAL USERS, WHOLE PRODUCT",
                      "The funnel the business actually feels")
        stages = [("100,000 impressions", 6.6, BLUE),
                  ("4,200 clicks  ·  CTR 4.20%", 5.7, GREEN),
                  ("420 purchases  ·  10% of clicks", 4.9, ORANGE),
                  ("$18,900  ·  $45 / order", 4.0, YELLOW)]
        funnel = VGroup()
        labels = VGroup()
        for i, (lab, w, col) in enumerate(stages):
            y = 1.35 - i * 1.02
            w_next = stages[i + 1][1] if i + 1 < len(stages) else w - 0.7
            trap = Polygon([-3.35 - w / 2, y + 0.42, 0], [-3.35 + w / 2, y + 0.42, 0],
                           [-3.35 + w_next / 2, y - 0.42, 0],
                           [-3.35 - w_next / 2, y - 0.42, 0],
                           stroke_color=col, stroke_width=2.5,
                           fill_color=col, fill_opacity=0.22)
            funnel.add(trap)
            t = txt(lab, size=23, weight=BOLD, font=MONO)
            t.move_to([-3.35, y, 0])
            labels.add(t)
        # KPI + guardrail chips right
        kpi_t = txt("primary KPIs", size=25, color=GREEN, weight=BOLD)
        kpi_t.move_to([3.7, 1.7, 0])
        kpis = VGroup(*[chip(s, GREEN, w=3.6, h=0.62, size=25).move_to(
            [3.7, 1.18 - i * 0.72, 0])
            for i, s in enumerate(["CTR 4.20%", "conversion", "revenue",
                                   "retention"])])
        guard_t = txt("guardrails — must not worsen", size=25, color=RED,
                      weight=BOLD).move_to([3.7, -1.66, 0])
        guards = VGroup(
            chip("p95 latency 180 ms", RED, w=3.6, h=0.55, size=24)
            .move_to([3.7, -2.14, 0]),
            chip("error rate • unsubscribes", RED, w=3.6, h=0.55, size=22)
            .move_to([3.7, -2.76, 0]))
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        for i in range(4):
            self.play(FadeIn(funnel[i], shift=DOWN * 0.25),
                      FadeIn(labels[i]), run_time=0.75)
        self.play(FadeIn(kpi_t), LaggedStart(
            *[FadeIn(c, shift=LEFT * 0.25) for c in kpis], lag_ratio=0.15),
            run_time=1.2)
        self.play(FadeIn(guard_t), FadeIn(guards, shift=UP * 0.15),
                  run_time=0.8)
        self.say("Online: clicks, conversion, revenue, retention — plus guardrails.")
        self.wait(1.6)
        self.finish(3)
        self.clear(head, funnel, labels, kpi_t, kpis, guard_t, guards)

    # -- 04 distribution shift ----------------------------------------------
    def shift_scene(self):
        self.mark("04")
        head = header("WHY THEY DIVERGE  •  1 OF 3",
                      "Distribution shift: the world moved")
        x0, y0, w, h = -6.2, -2.2, 7.4, 3.9
        ax = axes(x0, y0, w, h)
        xlab = txt("user / item mix  →", size=23, color=MUTED)
        xlab.move_to([x0 + w / 2, y0 - 0.38, 0])

        def bell(mu, sig, amp, color):
            pts = []
            for i in range(121):
                x = i / 120
                y = amp * math.exp(-((x - mu) / sig) ** 2)
                pts.append((x0 + x * w, y0 + y * h))
            return curve(pts, color, width=6)

        old = bell(0.34, 0.16, 0.82, BLUE)
        new = bell(0.63, 0.20, 0.68, ORANGE)
        old_lab = txt("held-out log\n(last month)", size=24, color=BLUE,
                      weight=BOLD).move_to([-4.9, 1.55, 0])
        new_lab = txt("live traffic\n(today)", size=24, color=ORANGE,
                      weight=BOLD).move_to([-0.6, 1.55, 0])
        # right: what changed
        items = [("new users ↑", BLUE), ("catalogue changed", ORANGE),
                 ("prices / season moved", YELLOW),
                 ("AUC 0.84 was earned\non the blue world", GREEN)]
        cards = VGroup()
        for i, (s, col) in enumerate(items):
            c = chip(s, col, w=4.3, h=0.78 if "\n" not in s else 1.05, size=24)
            c.move_to([3.95, 1.45 - i * 1.12, 0])
            cards.add(c)
        self.play(FadeIn(head, shift=DOWN * 0.15), FadeIn(ax), FadeIn(xlab),
                  run_time=0.7)
        self.play(Create(old), FadeIn(old_lab), run_time=1.1)
        ghost = old.copy().set_stroke(opacity=0.35)
        self.add(ghost)
        self.play(Transform(old, new), FadeIn(new_lab), run_time=1.8)
        self.play(LaggedStart(*[FadeIn(c, shift=LEFT * 0.25) for c in cards],
                              lag_ratio=0.18), run_time=1.4)
        self.say("Yesterday's log cannot grade today's traffic.")
        self.wait(1.8)
        self.finish(4)
        self.clear(head, ax, xlab, old, ghost, old_lab, new_lab, cards)

    # -- 05 feedback loop ----------------------------------------------------
    def loop_scene(self):
        self.mark("05")
        head = header("WHY THEY DIVERGE  •  2 OF 3",
                      "Feedback loops: your model wrote the log")
        boxes_data = [("model ranks\nitems", BLUE, [-4.6, 1.15]),
                      ("users see\nthe top", GREEN, [-0.9, 1.15]),
                      ("clicks get\nlogged", ORANGE, [-0.9, -1.55]),
                      ("retrain on\nthose clicks", YELLOW, [-4.6, -1.55])]
        boxes = VGroup()
        for s, col, pos in boxes_data:
            b = panel(2.9, 1.35).move_to([pos[0], pos[1], 0])
            t = txt(s, size=25, color=col, weight=BOLD).move_to([pos[0], pos[1], 0])
            boxes.add(VGroup(b, t))
        arrows = VGroup(
            Arrow([-3.05, 1.15, 0], [-2.5, 1.15, 0], color=MUTED,
                  stroke_width=6, buff=0),
            Arrow([-0.9, 0.38, 0], [-0.9, -0.78, 0], color=MUTED,
                  stroke_width=6, buff=0),
            Arrow([-2.5, -1.55, 0], [-3.05, -1.55, 0], color=MUTED,
                  stroke_width=6, buff=0),
            Arrow([-4.6, -0.78, 0], [-4.6, 0.38, 0], color=MUTED,
                  stroke_width=6, buff=0))
        # travelling dot around the loop
        loop_path = VMobject()
        loop_path.set_points_smoothly(
            [[-4.6, 1.15, 0], [-0.9, 1.15, 0], [-0.9, -1.55, 0],
             [-4.6, -1.55, 0], [-4.6, 1.15, 0]])
        dot = Dot([-4.6, 1.15, 0], radius=0.13, color=RED)
        # position bias bars right
        pb_t = txt("clicks by position shown", size=25, color=ORANGE,
                   weight=BOLD).move_to([3.9, 1.72, 0])
        bars = VGroup()
        probs = [0.32, 0.21, 0.14, 0.09, 0.06]
        for i, pr in enumerate(probs):
            x = 2.15 + i * 0.88
            bh = pr / 0.32 * 2.5
            b = RoundedRectangle(corner_radius=0.05, width=0.62, height=bh,
                                 stroke_width=0, fill_color=ORANGE,
                                 fill_opacity=0.9)
            b.move_to([x, -1.85 + bh / 2, 0])
            v = txt(f"{int(pr*100)}%", size=21, color=ORANGE, font=MONO)
            v.move_to([x, -1.85 + bh + 0.26, 0])
            pos = txt(f"#{i+1}", size=21, color=MUTED, font=MONO)
            pos.move_to([x, -2.18, 0])
            bars.add(VGroup(b, v, pos))
        pb_n = txt("seen ≠ best — position bias", size=23, color=MUTED)
        pb_n.move_to([3.9, -2.62, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.15),
                  FadeIn(arrows), run_time=1.2)
        self.play(FadeIn(dot), run_time=0.3)
        self.play(MoveAlongPath(dot, loop_path), run_time=2.6)
        self.play(FadeIn(pb_t), LaggedStart(
            *[FadeIn(b, shift=UP * 0.2) for b in bars], lag_ratio=0.12),
            FadeIn(pb_n), run_time=1.3)
        self.play(MoveAlongPath(dot, loop_path), run_time=2.2)
        self.say("It repeats itself — and the log calls that success.")
        self.finish(5)
        self.clear(head, boxes, arrows, dot, pb_t, bars, pb_n)

    # -- 06 Goodhart trap ----------------------------------------------------
    def goodhart_scene(self):
        self.mark("06")
        head = header("WHY THEY DIVERGE  •  3 OF 3  —  THE TRAP",
                      "Proxy mismatch: optimizing the wrong target")
        x0, y0, w, h = -6.2, -2.25, 7.6, 3.9
        ax = axes(x0, y0, w, h)
        xlab = txt("weeks after optimizing clicks only  →", size=23,
                   color=MUTED).move_to([x0 + w / 2, y0 - 0.38, 0])
        ctr_pts = [(x0 + t * w, y0 + (0.25 + 0.62 * (1 - math.exp(-3 * t))) * h)
                   for t in [i / 60 for i in range(61)]]
        ret_pts = [(x0 + t * w, y0 + (0.78 - 0.55 * t ** 1.4) * h)
                   for t in [i / 60 for i in range(61)]]
        ctr = curve(ctr_pts, GREEN, width=6)
        ret = curve(ret_pts, RED, width=6)
        ctr_lab = txt("CTR 4.2% → 5.1%  ↑", size=26, color=GREEN,
                      weight=BOLD, font=MONO).move_to([-2.6, 1.62, 0])
        ret_lab = txt("retention 62% → 54%  ↓", size=26, color=RED,
                      weight=BOLD, font=MONO).move_to([-2.6, -2.62 + 0.0, 0])
        ret_lab.move_to([-2.1, -1.78, 0])
        # clickbait card right
        card = panel(4.2, 2.5).move_to([4.15, 0.55, 0])
        bait = txt("“You won't BELIEVE\nwhat happens next!!”", size=27,
                   color=YELLOW, weight=BOLD).move_to([4.15, 0.95, 0])
        bait_n = txt("clickbait wins the proxy,\nloses the user", size=24,
                     color=MUTED).move_to([4.15, -0.05, 0])
        law = chip("Goodhart's law", YELLOW, w=3.4, h=0.72, size=27)
        law.move_to([4.15, -1.55, 0])
        law_n = txt("a measure turned target\nstops measuring the goal",
                    size=23, color=MUTED).move_to([4.15, -2.42, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), FadeIn(ax), FadeIn(xlab),
                  run_time=0.7)
        self.play(Create(ctr), FadeIn(ctr_lab), run_time=1.5)
        self.play(Create(ret), FadeIn(ret_lab), run_time=1.5)
        self.play(FadeIn(card), FadeIn(bait), FadeIn(bait_n), run_time=0.8)
        self.play(FadeIn(law, shift=UP * 0.12), FadeIn(law_n), run_time=0.8)
        self.say("The trap: win the proxy, lose the product.")
        self.wait(1.6)
        self.finish(6)
        self.clear(head, ax, xlab, ctr, ret, ctr_lab, ret_lab,
                   card, bait, bait_n, law, law_n)

    # -- 07 novelty + delayed labels ----------------------------------------
    def timing_scene(self):
        self.mark("07")
        head = header("TIMING TRAPS",
                      "Novelty fades, delayed labels bite")
        # left: novelty curve
        x0, y0, w, h = -6.3, -1.9, 5.6, 3.4
        ax1 = axes(x0, y0, w, h)
        nov = curve([(x0 + t * w,
                      y0 + (0.30 + 0.62 * math.exp(-4.5 * t) *
                            (1 - math.exp(-14 * t))) * h)
                     for t in [i / 80 for i in range(81)]], ORANGE, width=6)
        nov_t = txt("novelty effect", size=26, color=ORANGE, weight=BOLD)
        nov_t.move_to([-3.5, 1.78, 0])
        nov_n = txt("week 1 spike → fades\nto the real effect", size=23,
                    color=MUTED).move_to([-3.5, -2.62, 0])
        wk = txt("weeks →", size=21, color=MUTED).move_to([-3.5, -2.02, 0])
        # right: delayed label timeline
        del_t = txt("delayed labels", size=26, color=BLUE, weight=BOLD)
        del_t.move_to([3.6, 1.78, 0])
        line = Line([1.15, 0.55, 0], [6.05, 0.55, 0], color=PANEL_EDGE,
                    stroke_width=4)
        events = [(1.55, "day 0\nbuy +$45", GREEN),
                  (3.6, "day 7\nA/B: WIN?", YELLOW),
                  (5.65, "day 30\nrefund −$45", RED)]
        ev = VGroup()
        for x, s, col in events:
            d = Dot([x, 0.55, 0], radius=0.12, color=col)
            t = txt(s, size=23, color=col, weight=BOLD, font=MONO)
            t.move_to([x, 1.18, 0])
            ev.add(VGroup(d, t))
        net = txt("net revenue:  +$45  →  $0", size=27, color=RED,
                  weight=BOLD, font=MONO).move_to([3.6, -0.55, 0])
        net_n = txt("read too early and the\n“win” quietly reverses",
                    size=23, color=MUTED).move_to([3.6, -1.55, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(ax1), FadeIn(nov_t), FadeIn(wk), run_time=0.6)
        self.play(Create(nov), FadeIn(nov_n), run_time=1.7)
        self.play(FadeIn(del_t), FadeIn(line), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(e, shift=UP * 0.2) for e in ev],
                              lag_ratio=0.35), run_time=1.6)
        self.play(FadeIn(net, shift=UP * 0.12), FadeIn(net_n), run_time=0.8)
        self.say("Wait out novelty — and wait for the labels to mature.")
        self.wait(1.6)
        self.finish(7)
        self.clear(head, ax1, nov, nov_t, nov_n, wk, del_t, line, ev,
                   net, net_n)

    # -- 08 correlation bridge ----------------------------------------------
    def corr_scene(self):
        self.mark("08")
        head = header("THE BRIDGE",
                      "Does offline gain predict online gain?")
        x0, y0, w, h = -6.2, -2.25, 6.9, 3.95
        ax = axes(x0, y0, w, h)
        zero = DashedLine([x0, y0 + h / 2, 0], [x0 + w, y0 + h / 2, 0],
                          color=PANEL_EDGE, stroke_width=2.5)
        xlab = txt("Δ AUC per launch  →", size=23, color=MUTED)
        xlab.move_to([x0 + w / 2, y0 - 0.38, 0])
        ylab = txt("Δ revenue %", size=23, color=MUTED)
        ylab.move_to([x0 + 0.85, y0 + h + 0.28, 0])
        dots = VGroup()
        for dx, dy in LAUNCHES:
            px = x0 + 0.35 + (dx / 0.045) * (w - 0.7)
            py = y0 + h / 2 + (dy / 2.0) * (h / 2 - 0.25)
            dots.add(Dot([px, py, 0], radius=0.1,
                         color=GREEN if dy >= 0 else RED))
        # code card right
        card = panel(5.1, 2.6).move_to([3.8, 0.72, 0])
        code = txt("import numpy as np\n"
                   "r = np.corrcoef(\n"
                   "    d_auc, d_revenue)[0, 1]\n"
                   f"# r = {R_CORR:.2f}  →  weak!",
                   size=22, color=INK, font=MONO)
        code.move_to([3.8, 0.72, 0])
        verdict = chip(f"r = {R_CORR:.2f} — weak bridge", ORANGE,
                       w=4.3, h=0.72, size=26).move_to([3.85, -1.25, 0])
        fix = txt("fix the offline metric:\nreweight, slice, add guardrails",
                  size=24, color=MUTED).move_to([3.85, -2.25, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), FadeIn(ax), FadeIn(zero),
                  FadeIn(xlab), FadeIn(ylab), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.08), run_time=1.5)
        self.play(FadeIn(card), Write(code), run_time=1.4)
        self.play(FadeIn(verdict, shift=UP * 0.12), FadeIn(fix), run_time=0.8)
        self.say("Weak correlation? Fix the metric, not just the model.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, ax, zero, xlab, ylab, dots, card, code, verdict, fix)

    # -- 09 ladder -----------------------------------------------------------
    def ladder_scene(self):
        self.mark("09")
        head = header("THE BRIDGE  •  CLIMB THE LADDER",
                      "Shadow → interleaving → A/B test")
        steps = [
            ("1  SHADOW MODE", BLUE,
             "score live traffic,\nserve nothing\n0% user risk"),
            ("2  INTERLEAVING", ORANGE,
             "blend both rankers\nin one list\nsensitive, fast signal"),
            ("3  A/B TEST", GREEN,
             "small % of users\nprimary KPI +\nguardrails decide"),
        ]
        cards = VGroup()
        for i, (name, col, body) in enumerate(steps):
            cx = -4.35 + i * 4.35
            cy = -0.8 + i * 0.5
            p = panel(3.9, 3.0).move_to([cx, cy, 0])
            t = txt(name, size=27, color=col, weight=BOLD, font=MONO)
            t.move_to([cx, cy + 1.05, 0])
            b = txt(body, size=25, color=INK).move_to([cx, cy - 0.3, 0])
            cards.add(VGroup(p, t, b))
        arrows = VGroup(*[
            Arrow([-4.35 + i * 4.35 + 2.05, -0.35 + i * 0.55, 0],
                  [-4.35 + (i + 1) * 4.35 - 2.05, 0.2 + i * 0.55, 0],
                  color=YELLOW, stroke_width=7, buff=0) for i in range(2)])
        gate = chip("guardrail breach = stop, whatever AUC says", RED,
                    w=7.6, h=0.62, size=25).move_to([0, -2.66, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        for i in range(3):
            anims = [FadeIn(cards[i], shift=UP * 0.3)]
            if i > 0:
                anims.append(FadeIn(arrows[i - 1]))
            self.play(*anims, run_time=1.0)
        self.play(FadeIn(gate, shift=UP * 0.12), run_time=0.8)
        self.say("Cheap and safe first — real users last, with guardrails.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, cards, arrows, gate)

    # -- 10 recap ------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Offline filters, online decides")
        chips = VGroup(
            chip("offline = cheap filter", BLUE, w=4.0, h=0.78, size=26)
            .move_to([-4.35, 1.25, 0]),
            chip("online = the verdict", GREEN, w=4.0, h=0.78, size=26)
            .move_to([0, 1.25, 0]),
            chip("guardrails can veto", RED, w=4.0, h=0.78, size=26)
            .move_to([4.35, 1.25, 0]))
        card = panel(9.6, 2.9).move_to([0, -0.95, 0])
        fq = txt("Follow-up:  AUC ↑   revenue flat   "
                 "p95 latency 180 → 216 ms (+20%)",
                 size=29, weight=BOLD, font=MONO).move_to([0, -0.28, 0])
        if fq.width > 9.2:
            fq.scale_to_fit_width(9.2)
        fq2 = txt("Ship, iterate, or kill — and what do you check first?",
                  size=28, color=YELLOW, weight=BOLD).move_to([0, -1.05, 0])
        btns = VGroup(
            chip("SHIP", GREEN, w=2.2, h=0.66, size=26).move_to([-2.7, -1.85, 0]),
            chip("ITERATE", ORANGE, w=2.6, h=0.66, size=26).move_to([0, -1.85, 0]),
            chip("KILL", RED, w=2.2, h=0.66, size=26).move_to([2.7, -1.85, 0]))
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in chips],
                              lag_ratio=0.18), run_time=1.2)
        self.play(FadeIn(card), FadeIn(fq), FadeIn(fq2), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in btns],
                              lag_ratio=0.18), run_time=1.0)
        self.say("Offline filters, online decides, guardrails veto.")
        self.wait(2.4)
        self.finish(10)
        self.clear(head, chips, card, fq, fq2, btns, run_time=0.8)
