"""
ML Interview 50, #25: K-Means Clustering.

Draft:  manim -qm ml25_kmeans.py KMeansVideo
Final:  manim -qh --frame_rate 30 ml25_kmeans.py KMeansVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: points are an original toy dataset, 54 points from three Gaussian
blobs (seed 25, sd 0.6). Every assignment, centroid, and inertia value shown
is computed in this file by actually running Lloyd's algorithm (assign to
nearest centroid, move centroid to the mean) on those points. Inertia is
the sum of squared Euclidean distances to the assigned centroid, recomputed
after each assignment step. The bad-initialization panel is a real run from
the stated starting centroids that converges to a worse local optimum.
Elbow inertias are the best of 25 seeded k-means++ runs per K; the silhouette
mean is computed from the K=3 solution. Moons are an original two-crescent
toy set clustered with K=2 by the same code.
"""
import math
import os
import random
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, RoundedRectangle,
    Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"
CCOL = [BLUE, ORANGE, GREEN, PURPLE, RED, YELLOW, "#4DD0E1"]

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments. Total ~129s.
SEG = [12.24, 11.55, 12.62, 11.47, 10.08, 16.65, 11.19, 12.81, 12.79, 11.62]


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


# ---- toy data + actual k-means -------------------------------------------
_rng = random.Random(25)
TRUE_C = [(-2.0, 0.9), (-0.4, -1.2), (2.2, 0.9)]
PTS = []
for _cx, _cy in TRUE_C:
    for _ in range(18):
        PTS.append((_rng.gauss(_cx, 0.6), _rng.gauss(_cy, 0.6)))


def assign(pts, cents):
    return [min(range(len(cents)),
                key=lambda k: (x - cents[k][0]) ** 2 + (y - cents[k][1]) ** 2)
            for x, y in pts]


def inertia(pts, cents, lab):
    return sum((x - cents[l][0]) ** 2 + (y - cents[l][1]) ** 2
               for (x, y), l in zip(pts, lab))


def update(pts, cents, lab):
    out = []
    for k in range(len(cents)):
        m = [p for p, l in zip(pts, lab) if l == k]
        out.append((sum(p[0] for p in m) / len(m),
                    sum(p[1] for p in m) / len(m)) if m else cents[k])
    return out


def run_history(pts, cents):
    """[(centroids, labels, inertia_after_assign), ...] until stable."""
    cents = list(cents)
    hist = []
    for _ in range(30):
        lab = assign(pts, cents)
        hist.append((list(cents), lab, inertia(pts, cents, lab)))
        new = update(pts, cents, lab)
        if max(abs(new[k][0] - cents[k][0]) + abs(new[k][1] - cents[k][1])
               for k in range(len(cents))) < 1e-9:
            break
        cents = new
    return hist


INIT = [(-3.0, -1.8), (-0.4, 2.0), (3.2, -0.6)]
HIST = run_history(PTS, INIT)
BAD_INIT = [(1.88, 1.25), (-1.87, 1.23), (2.97, 1.55)]
BAD_HIST = run_history(PTS, BAD_INIT)


def best_inertia(k, seeds=25):
    best = float("inf")
    for seed in range(seeds):
        r = random.Random(seed * 7 + k)
        cents = [PTS[r.randrange(len(PTS))]]
        while len(cents) < k:  # k-means++ seeding
            d2 = [min((x - cx) ** 2 + (y - cy) ** 2 for cx, cy in cents)
                  for x, y in PTS]
            u, acc = r.random() * sum(d2), 0.0
            for p, d in zip(PTS, d2):
                acc += d
                if acc >= u:
                    cents.append(p)
                    break
        h = run_history(PTS, cents)
        best = min(best, h[-1][2])
    return best


ELBOW = [(k, best_inertia(k)) for k in range(1, 8)]


def silhouette_mean(pts, lab, k=3):
    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])
    ss = []
    for i, p in enumerate(pts):
        same = [dist(p, q) for j, q in enumerate(pts)
                if lab[j] == lab[i] and j != i]
        a = sum(same) / len(same)
        b = min(sum(dist(p, q) for q, l in zip(pts, lab) if l == kk)
                / lab.count(kk) for kk in range(k) if kk != lab[i])
        ss.append((b - a) / max(a, b))
    return sum(ss) / len(ss)


SIL = silhouette_mean(PTS, HIST[-1][1])

# moons
_mr = random.Random(7)
MOONS = []
for _i in range(42):
    _t = math.pi * _i / 41
    MOONS.append((math.cos(_t) * 1.6, math.sin(_t) * 1.1 - 0.35 + _mr.gauss(0, 0.07)))
for _i in range(42):
    _t = math.pi * _i / 41
    MOONS.append((1.0 - math.cos(_t) * 1.6, -math.sin(_t) * 1.1 + 0.35 + _mr.gauss(0, 0.07)))
MOON_HIST = run_history(MOONS, [(-1.6, 0.6), (1.8, -0.6)])


# ---- plot helpers ----------------------------------------------------------
def mapper(cx, cy, scale):
    return lambda p: [cx + scale * p[0], cy + scale * p[1], 0]


def dots(pts, mp, labels=None, radius=0.075, color=GREY):
    return VGroup(*[Dot(mp(p), radius=radius,
                        color=CCOL[labels[i]] if labels is not None else color)
                    for i, p in enumerate(pts)])


def centroid_mark(pos, color, r=0.16):
    ring = Circle(radius=r, color=color, stroke_width=4)
    ring.set_fill(color=BG, opacity=0.85).move_to(pos)
    a = r * 0.62
    x1 = Line([pos[0] - a, pos[1] - a, 0], [pos[0] + a, pos[1] + a, 0],
              color=color, stroke_width=4)
    x2 = Line([pos[0] - a, pos[1] + a, 0], [pos[0] + a, pos[1] - a, 0],
              color=color, stroke_width=4)
    return VGroup(ring, x1, x2)


def centroid_marks(cents, mp, r=0.16):
    return VGroup(*[centroid_mark(mp(c), CCOL[k], r) for k, c in enumerate(cents)])


def bisector(a, b, mp, rect=(-3.7, 3.9, -2.7, 2.7)):
    """Perpendicular bisector of a,b clipped to rect, in data coords."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    c = (b[0] ** 2 + b[1] ** 2 - a[0] ** 2 - a[1] ** 2) / 2
    pts = []
    x0, x1, y0, y1 = rect
    if abs(dy) > 1e-9:
        for x in (x0, x1):
            y = (c - dx * x) / dy
            if y0 <= y <= y1:
                pts.append((x, y))
    if abs(dx) > 1e-9:
        for y in (y0, y1):
            x = (c - dy * y) / dx
            if x0 <= x <= x1:
                pts.append((x, y))
    if len(pts) < 2:
        return None
    line = DashedLine(mp(pts[0]), mp(pts[1]), color=MUTED,
                      stroke_width=2, dash_length=0.09)
    line.set_stroke(opacity=0.45)
    return line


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


class KMeansVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.formula_scene()     # 02
        self.loop_scenes()       # 03 assign, 04 update/converge
        self.init_scene()        # 05 local optimum
        self.plusplus_scene()    # 06 k-means++
        self.choose_k_scene()    # 07 elbow + silhouette
        self.trap_scene()        # 08 spherical / scaling / outliers
        self.moons_scene()       # 09 non-convex
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   UNSUPERVISED LEARNING", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("25.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("K-Means Clustering", size=52, weight=BOLD)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("No labels, just points — can an algorithm find the groups?",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        mp = mapper(-3.1, -0.85, 0.62)
        grey = dots(PTS, mp, radius=0.07)
        cents, lab, _ = HIST[-1]
        colored = dots(PTS, mp, labels=lab, radius=0.07)
        marks = centroid_marks(cents, mp, r=0.17)
        c1 = chip("no labels", BLUE, w=2.5, h=0.72, size=29).move_to([3.3, 0.45, 0])
        c2 = chip("K = 3 centers", ORANGE, w=3.0, h=0.72, size=29).move_to([3.3, -0.55, 0])
        sub = txt("assign → move the mean → repeat", size=26, color=MUTED, font=MONO)
        sub.move_to([3.3, -1.55, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(grey), run_time=0.8)
        self.wait(1.2)
        self.play(Transform(grey, colored), FadeIn(marks, scale=0.6), run_time=1.4)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.7)
        self.say("Pick K centers, then repeat two steps until nothing moves.")
        self.wait(2.0)
        self.finish(1)
        self.clear(badge, row, hook, grey, marks, c1, c2, sub)

    # -- 02 formula / inertia ------------------------------------------------
    def formula_scene(self):
        self.mark("02")
        head = header("THE OBJECTIVE", "Minimize inertia: squared distance, summed")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("inertia  J  =  Σᵢ  ‖ xᵢ − μ(assigned) ‖²",
                      size=42, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.55, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("For every point: squared distance to its centroid, summed.")
        # left: one cluster, dashed spokes to centroid
        lpan = panel(5.9, 3.1).move_to([-3.25, -0.75, 0])
        mp = mapper(-3.25, -0.75, 0.62)
        cents, lab, iner = HIST[-1]
        spokes = VGroup()
        for p, l in zip(PTS, lab):
            d = DashedLine(mp(p), mp(cents[l]), color=CCOL[l],
                           stroke_width=1.4, dash_length=0.07)
            d.set_stroke(opacity=0.38)
            spokes.add(d)
        pts_g = dots(PTS, mp, labels=lab, radius=0.065)
        marks = centroid_marks(cents, mp, r=0.14)
        notes = VGroup(
            txt("squared ⇒ far points", size=26, color=ORANGE, weight=BOLD, font=MONO),
            txt("count much, much more", size=24, color=MUTED),
            txt("lower J = tighter clusters", size=26, color=GREEN, weight=BOLD, font=MONO),
            txt("…but only compare at the same K", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([3.35, -0.55, 0])
        jchip = chip(f"J = {iner:.1f}  (K=3)", GREEN, w=3.2, size=27)
        jchip.move_to([3.35, -2.15, 0])
        self.play(FadeIn(lpan), FadeIn(pts_g), FadeIn(marks), run_time=0.7)
        self.play(LaggedStart(*[Create(s) for s in spokes], lag_ratio=0.06,
                              run_time=1.1))
        self.play(FadeIn(notes, shift=UP * 0.12), FadeIn(jchip), run_time=0.7)
        self.say("Lower inertia means tighter clusters — at a fixed K.")
        self.wait(2.2)
        self.finish(2)
        self.clear(head, formula, lpan, spokes, pts_g, marks, notes, jchip)

    # -- 03 assign, 04 update loop -------------------------------------------
    def loop_scenes(self):
        mp = mapper(-3.3, -0.15, 0.72)
        # 03 assign
        self.mark("03")
        head = header("STEP 1 · ASSIGN", "Each point joins its nearest centroid")
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        rpan = panel(5.6, 4.7).move_to([3.55, -0.1, 0])
        cents0, lab0, iner0 = HIST[0]
        grey = dots(PTS, mp, radius=0.075)
        marks = centroid_marks(cents0, mp)
        bounds = VGroup(*[b for b in (bisector(cents0[i], cents0[j], mp)
                                      for i, j in [(0, 1), (0, 2), (1, 2)])
                          if b is not None])
        side = VGroup(
            txt("iteration 1", size=30, color=YELLOW, weight=BOLD, font=MONO),
            txt("ASSIGN", size=26, color=BLUE, weight=BOLD, font=MONO),
            txt("nearest centroid wins\n(Euclidean distance)", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.32).move_to([3.55, 1.15, 0])
        ichip = chip(f"inertia  {iner0:.1f}", RED, w=3.6, h=0.78, size=30)
        ichip.move_to([3.55, -0.85, 0])
        inote = txt("starting centroids are\nnowhere near the groups", size=23, color=MUTED)
        inote.move_to([3.55, -1.75, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(grey), FadeIn(marks), run_time=0.7)
        self.say("Step one: assign each point to its nearest centroid.")
        self.wait(1.0)
        colored = dots(PTS, mp, labels=lab0, radius=0.075)
        self.play(Transform(grey, colored), FadeIn(bounds), run_time=1.4)
        self.play(FadeIn(side, shift=UP * 0.12), FadeIn(ichip), FadeIn(inote), run_time=0.7)
        self.say("Colors flip to the closest center; boundaries are halfway lines.")
        self.wait(2.0)
        self.finish(3)

        # 04 update + iterate to convergence
        self.mark("04")
        head2 = header("STEP 2 · UPDATE, THEN REPEAT", "Centroids move to the mean of their points")
        self.play(FadeTransform(head, head2), FadeOut(bounds), run_time=0.6)
        head = head2
        self.say("Step two: each centroid moves to the mean of its points.")
        for step in range(1, len(HIST)):
            cents, lab, iner = HIST[step]
            new_marks = centroid_marks(cents, mp)
            new_colored = dots(PTS, mp, labels=lab, radius=0.075)
            new_side = VGroup(
                txt(f"iteration {step + 1}", size=30, color=YELLOW, weight=BOLD, font=MONO),
                txt("UPDATE → ASSIGN", size=26, color=ORANGE, weight=BOLD, font=MONO),
                txt("mean of assigned points,\nthen reassign", size=24, color=MUTED),
            ).arrange(DOWN, buff=0.32).move_to([3.55, 1.15, 0])
            col = GREEN if step == len(HIST) - 1 else ORANGE
            new_chip = chip(f"inertia  {iner:.1f}", col, w=3.6, h=0.78, size=30)
            new_chip.move_to([3.55, -0.85, 0])
            self.play(Transform(marks, new_marks), run_time=1.15)
            self.play(Transform(grey, new_colored),
                      FadeTransform(side, new_side),
                      FadeTransform(ichip, new_chip), run_time=0.85)
            side, ichip = new_side, new_chip
            if step == 1:
                homing = txt("centroids are homing in\non their groups",
                             size=23, color=MUTED).move_to([3.55, -1.75, 0])
                self.play(FadeTransform(inote, homing), run_time=0.5)
                inote = homing
                self.say("Then repeat: reassign, move, reassign.")
            elif step == len(HIST) - 1:
                self.say("Inertia falls every iteration — it can never rise.")
        done = txt("assignments stable ⇒ converged ✓", size=25, color=GREEN,
                   weight=BOLD, font=MONO)
        done.move_to([3.55, -1.75, 0])
        self.play(FadeTransform(inote, done), run_time=0.6)
        inote = done
        self.wait(1.6)
        self.finish(4)
        self.clear(head, lpan, rpan, grey, marks, side, ichip, inote)

    # -- 05 initialization sensitivity ----------------------------------------
    def init_scene(self):
        self.mark("05")
        head = header("CONVERGED ≠ CORRECT", "A local optimum depends on where you start")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        panels = []
        for j, (hist, init, title, col) in enumerate([
                (HIST, INIT, "spread-out start", GREEN),
                (BAD_HIST, BAD_INIT, "two starts in one blob", RED)]):
            cx = -3.25 + 6.5 * j
            pan = panel(6.0, 4.55).move_to([cx, -0.15, 0])
            mp = mapper(cx, -0.35, 0.60)
            cents, lab, iner = hist[-1]
            g = VGroup(pan,
                       txt(title, size=26, color=col, weight=BOLD, font=MONO)
                       .move_to([cx, 1.72, 0]),
                       dots(PTS, mp, labels=lab, radius=0.07),
                       centroid_marks(cents, mp, r=0.14))
            ghost = VGroup(*[centroid_mark(mp(c), MUTED, r=0.11) for c in init])
            ghost.set_stroke(opacity=0.85)
            g.add(ghost)
            c = chip(f"inertia  {iner:.1f}", col, w=3.3, size=28)
            c.move_to([cx, -2.05, 0])
            g.add(c)
            panels.append(g)
        self.play(FadeIn(panels[0], shift=UP * 0.15), run_time=0.9)
        self.say("Assignments stopped changing: converged — to a local optimum.")
        self.wait(1.8)
        self.play(FadeIn(panels[1], shift=UP * 0.15), run_time=0.9)
        self.say("Same data, different starts: one blob split, two merged. Worse.")
        self.wait(2.4)
        self.finish(5)
        self.clear(head, *panels)

    # -- 06 k-means++ ----------------------------------------------------------
    def plusplus_scene(self):
        self.mark("06")
        head = header("K-MEANS++", "Spread the starting centers on purpose")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        mp = mapper(-3.3, -0.15, 0.72)
        # centers: actual data points nearest each true blob center
        chosen = [min(PTS, key=lambda p: (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2)
                  for c in TRUE_C]
        grey = dots(PTS, mp, radius=0.075)
        formula = txt("P(next center = x)  ∝  D(x)²", size=34, color=YELLOW,
                      weight=BOLD, font=MONO)
        if formula.width > 5.6:
            formula.scale_to_fit_width(5.6)
        formula.move_to([3.55, 1.92, 0])
        steps = VGroup(
            txt("1 · first center: random point", size=25, color=BLUE, font=MONO),
            txt("2 · D(x) = distance to nearest\n     chosen center", size=25, color=ORANGE, font=MONO),
            txt("3 · far points are much more\n     likely to be picked next", size=25, color=GREEN, font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.55, 0.05, 0])
        note = txt("then run Lloyd as usual;\nrepeat runs, keep lowest inertia",
                   size=24, color=MUTED).move_to([3.55, -1.85, 0])
        self.play(FadeIn(lpan), FadeIn(grey), run_time=0.7)
        m1 = centroid_mark(mp(chosen[0]), BLUE, r=0.19)
        ring = Circle(radius=0.55, color=BLUE, stroke_width=3)
        ring.set_stroke(opacity=0.6).move_to(mp(chosen[0]))
        self.play(FadeIn(m1, scale=0.6), Create(ring), run_time=0.8)
        self.say("K-means plus plus: first center at random.")
        # recolor points by D^2 to first center (near=muted, far=red)
        d2 = [(p[0] - chosen[0][0]) ** 2 + (p[1] - chosen[0][1]) ** 2 for p in PTS]
        dmax = max(d2)
        heat = VGroup()
        for p, d in zip(PTS, d2):
            f = d / dmax
            col = RED if f > 0.55 else (ORANGE if f > 0.25 else GREY)
            heat.add(Dot(mp(p), radius=0.075 + 0.05 * f, color=col))
        self.play(Transform(grey, heat), FadeIn(formula), run_time=1.2)
        self.say("Later centers: probability proportional to squared distance.")
        self.wait(1.2)
        m2 = centroid_mark(mp(chosen[2]), GREEN, r=0.19)
        m3 = centroid_mark(mp(chosen[1]), ORANGE, r=0.19)
        self.play(FadeIn(m2, scale=0.6), run_time=0.7)
        self.say("Far points win, so starts spread across the blobs.")
        self.play(FadeIn(m3, scale=0.6), FadeIn(steps, shift=UP * 0.12),
                  FadeIn(note), run_time=0.9)
        self.say("Run it several times; keep the lowest inertia.")
        self.wait(1.8)
        self.finish(6)
        self.clear(head, lpan, grey, m1, m2, m3, ring, formula, steps, note)

    # -- 07 choosing K ---------------------------------------------------------
    def choose_k_scene(self):
        self.mark("07")
        head = header("CHOOSING K", "Elbow in inertia, checked by silhouette")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        rpan = panel(5.6, 4.7).move_to([3.55, -0.1, 0])
        # elbow plot: K 1..7, inertia scaled
        ox, oy, w, h = -5.85, -1.85, 4.9, 3.55
        imax = ELBOW[0][1]
        def ep(k, v):
            return [ox + (k - 1) / 6 * w, oy + v / imax * h, 0]
        axes = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("inertia", size=22, color=MUTED, font=MONO).move_to([ox + 0.55, oy + h + 0.28, 0]),
            txt("K →", size=22, color=MUTED, font=MONO).move_to([ox + w + 0.34, oy - 0.35, 0]),
        )
        for k, _ in ELBOW:
            axes.add(txt(str(k), size=20, color=MUTED, font=MONO)
                     .move_to([ep(k, 0)[0], oy - 0.35, 0]))
        line = VMobject()
        line.set_points_as_corners([ep(k, v) for k, v in ELBOW])
        line.set_stroke(color=BLUE, width=5)
        edots = VGroup(*[Dot(ep(k, v), radius=0.085,
                             color=YELLOW if k == 3 else BLUE) for k, v in ELBOW])
        elbow_ring = Circle(radius=0.34, color=YELLOW, stroke_width=4)
        elbow_ring.move_to(ep(3, ELBOW[2][1]))
        elab = txt(f"elbow: K=3\nJ={ELBOW[2][1]:.1f}", size=24, color=YELLOW,
                   weight=BOLD, font=MONO).move_to([ep(3, ELBOW[2][1])[0] + 1.15,
                                                     ep(3, ELBOW[2][1])[1] + 0.55, 0])
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(axes), run_time=0.7)
        self.play(Create(line), FadeIn(edots), run_time=1.4)
        self.say("Plot inertia against K; look for the elbow.")
        self.play(Create(elbow_ring), FadeIn(elab), run_time=0.8)
        self.say("Past K equals three, extra clusters stop paying off.")
        self.wait(1.0)
        sil = VGroup(
            txt("SILHOUETTE", size=27, color=GREEN, weight=BOLD, font=MONO),
            txt("s = (b − a) / max(a, b)", size=30, color=YELLOW, weight=BOLD, font=MONO),
            txt("a = distance to own cluster\nb = distance to nearest other", size=24, color=MUTED),
            txt(f"mean s here (K=3) = {SIL:.2f}", size=27, color=GREEN,
                weight=BOLD, font=MONO),
            txt("near 1: well matched · near 0:\non a boundary · negative: wrong", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.36).move_to([3.55, 0.05, 0])
        if sil.width > 5.2:
            sil.scale_to_fit_width(5.2)
        self.play(FadeIn(sil, shift=UP * 0.12), run_time=0.9)
        self.say("Silhouette checks: closer to your own cluster than the next?")
        self.wait(2.2)
        self.finish(7)
        self.clear(head, lpan, rpan, axes, line, edots, elbow_ring, elab, sil)

    # -- 08 traps ---------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE TRAPS", "Round, equal, scaled — or it breaks")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("1 · ROUND & EQUAL", "assumes spherical,\nsimilar-sized clusters;\nlong or tiny groups\n get split or swallowed", ORANGE),
            ("2 · SCALE FIRST", "distance mixes units:\nincome in dollars\ncrushes age in years", BLUE),
            ("3 · OUTLIERS DRAG", "squared distance gives\none far point huge\npull on the mean", RED),
        ]
        for j, (title, note, col) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.15).move_to([x, 0.35, 0])
            g = VGroup(txt(title, size=25, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.35).move_to([x, 0.85 if j == 2 else 0.35, 0])
            cards.append(VGroup(card, g))
        # outlier mini-diagram inside card 3: mean before/after, computed
        base = [(0.0, 0.0), (0.25, 0.18), (-0.22, 0.15), (0.15, -0.2),
                (-0.18, -0.16), (0.05, 0.28), (-0.05, -0.28), (0.28, -0.05)]
        out_p = (1.9, 0.75)
        mean0 = (sum(p[0] for p in base) / len(base),
                 sum(p[1] for p in base) / len(base))
        allp = base + [out_p]
        mean1 = (sum(p[0] for p in allp) / len(allp),
                 sum(p[1] for p in allp) / len(allp))
        mp = mapper(3.55, -1.15, 0.62)
        mini = VGroup(dots(base, mp, radius=0.06, color=BLUE),
                      Dot(mp(out_p), radius=0.09, color=RED),
                      centroid_mark(mp(mean0), GREEN, r=0.11),
                      centroid_mark(mp(mean1), RED, r=0.11),
                      Arrow(mp(mean0), mp(mean1), color=RED, stroke_width=4,
                            buff=0.12, max_tip_length_to_length_ratio=0.25))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Trap one: it assumes round, similar-sized clusters.")
        self.wait(1.6)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Trap two: scale features, or one unit dominates distance.")
        self.wait(1.6)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.play(FadeIn(mini), run_time=0.8)
        self.say("Trap three: one outlier drags the centroid away.")
        self.wait(2.0)
        self.finish(8)
        self.clear(head, mini, *cards)

    # -- 09 moons ----------------------------------------------------------------
    def moons_scene(self):
        self.mark("09")
        head = header("SHAPE MATTERS", "Two moons, sliced straight through")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.3, 4.7).move_to([-2.55, -0.1, 0])
        mp = mapper(-3.05, -0.1, 1.05)
        cents, lab, _ = MOON_HIST[-1]
        grey = dots(MOONS, mp, radius=0.07)
        colored = dots(MOONS, mp, labels=lab, radius=0.07)
        marks = centroid_marks(cents, mp, r=0.16)
        bound = bisector(cents[0], cents[1], mp, rect=(-2.2, 3.2, -2.0, 2.0))
        side = VGroup(
            txt("K = 2 on two crescents", size=26, color=YELLOW, weight=BOLD, font=MONO),
            txt("nearest-centroid regions\nare convex (halfway lines)", size=24, color=MUTED),
            txt("so each moon is cut in half\nand halves are glued together", size=24, color=RED),
            txt("use spectral or\ndensity-based clustering", size=25, color=GREEN, weight=BOLD),
        ).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([4.15, 0.0, 0])
        if side.width > 4.3:
            side.scale_to_fit_width(4.3)
        self.play(FadeIn(lpan), FadeIn(grey), run_time=0.7)
        self.say("Two crescent moons: obvious groups, no labels.")
        self.wait(1.4)
        self.play(Transform(grey, colored), FadeIn(marks, scale=0.7),
                  FadeIn(bound), run_time=1.4)
        self.say("K-means slices straight through both moons.")
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.8)
        self.say("Convex regions cannot bend. Use spectral or density-based instead.")
        self.wait(2.2)
        self.finish(9)
        self.clear(head, lpan, grey, marks, bound, side)

    # -- 10 recap ------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Assign, move to the mean, repeat")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("ASSIGN", "nearest centroid\nwins the point", BLUE),
            ("UPDATE", "centroid = mean\nof its points", ORANGE),
            ("WATCH J FALL", "inertia never rises;\nstart spread, scale first", GREEN),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Assign to nearest, move to the mean, watch inertia fall.")
        self.wait(2.4)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Clusters look perfect — but income is in dollars, age in years. What breaks?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: income in dollars, age in years — what breaks first?")
        end = txt("K-Means Clustering — 25 / 50", size=24, color=MUTED,
                  font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
