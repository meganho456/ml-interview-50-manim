"""
ML Interview 50, #7: Supervised vs Unsupervised vs Reinforcement Learning.

Render a draft (720p) from the folder containing this file:
    manim -qm 07-supervised-unsupervised-rl.py SupervisedUnsupervisedRLVideo
Render the final at 1080p, 30 fps:
    manim -qh --frame_rate 30 07-supervised-unsupervised-rl.py SupervisedUnsupervisedRLVideo

No LaTeX and no voiceover/TTS in the scene itself: English narration is shown
as on-screen captions. The voiced final muxes the generic synthetic
(Kokoro af_heart, speed 1.0) narration segments in the manifest onto this
render. That voice is not Megan's voice and not a clone of it.

Accuracy notes: all examples are original and illustrative. The supervised
boundary is drawn to separate the two labeled groups shown (error counts are
counted from those exact points). The unsupervised clusters are three groups
of points colored by nearest centroid, iterated once. Gridworld rewards are
-1 per step, -5 for the pit, +10 at the goal; episode returns shown
(-1, then +3) are the exact sums for the paths drawn.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    Ellipse, FadeIn, FadeOut, LaggedStart, Line, Polygon, Rectangle,
    RoundedRectangle, Scene, Square, SurroundingRectangle, Text, Transform,
    VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; GRAY = "#8B95AD"; SANS = "Noto Sans"
MONO = "DejaVu Sans Mono"

# Segment durations (s), tuned to the Kokoro segment lengths + a short beat.
SEG = [9.6, 11.9, 10.6, 10.6, 11.8, 11.4, 13.4, 14.9, 15.0, 11.8]


def txt(s, size=30, color=INK, weight=None, font=SANS):
    return Text(s, font=font, font_size=size, color=color,
                weight=weight if weight else "NORMAL")


def panel(w, h, edge=PANEL_EDGE):
    return RoundedRectangle(corner_radius=0.18, width=w, height=h,
                            stroke_color=edge, stroke_width=2,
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


def header(title):
    k = txt("ML INTERVIEW 50  •  #7", size=22, color=YELLOW, weight=BOLD)
    k.to_edge(LEFT, buff=0.65).shift(UP * 3.32)
    t = txt(title, size=40, weight=BOLD)
    t.next_to(k, DOWN, buff=0.12, aligned_edge=LEFT)
    if t.width > 12.4:
        t.scale_to_fit_width(12.4)
    rule = Line(LEFT * 6.45, RIGHT * 6.45, color=PANEL_EDGE, stroke_width=2)
    rule.next_to(t, DOWN, buff=0.22)
    return VGroup(k, t, rule)


def chip(value, color, w=2.2, h=0.62, size=26):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.14:
        lab.scale_to_fit_width(w - 0.14)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


def dots(points, color, radius=0.085):
    return VGroup(*[Dot([x, y, 0], radius=radius, color=color)
                    for x, y in points])


# Labeled example points (plot coords, x in [-5.5, 0.3], y in [-2.1, 1.5]).
BLUE_PTS = [(-5.1, -0.9), (-4.8, -1.5), (-4.6, -0.3), (-4.3, -1.2),
            (-4.1, -1.8), (-3.9, -0.7), (-3.7, -1.4), (-3.5, -0.2),
            (-3.3, -1.0), (-3.0, -1.7)]
ORANGE_PTS = [(-2.6, 0.6), (-2.3, -0.1), (-2.1, 1.0), (-1.9, 0.3),
              (-1.7, 1.3), (-1.4, -0.3), (-1.2, 0.7), (-0.9, 1.1),
              (-0.7, 0.2), (-0.4, 0.9)]

# Unlabeled points: three loose groups (same plot area).
CLUSTERS = [
    [(-5.0, 0.9), (-4.6, 1.3), (-4.4, 0.6), (-4.1, 1.1), (-4.8, 0.2),
     (-4.2, 0.1), (-3.9, 0.7), (-4.5, 1.55)],
    [(-2.9, -1.5), (-2.5, -1.0), (-2.2, -1.7), (-2.0, -1.2), (-2.7, -0.7),
     (-1.8, -1.6), (-2.4, -1.95), (-1.6, -0.9)],
    [(-0.9, 0.8), (-0.6, 1.25), (-0.35, 0.55), (-0.15, 1.05), (-0.7, 0.25),
     (-0.25, 1.5), (0.05, 0.7), (-1.05, 1.3)],
]
CLUSTER_COLORS = [BLUE, ORANGE, GREEN]


class BaseVideo(Scene):
    def mark(self, label):
        self.seg_start = self.time
        if os.environ.get("LC_MARK"):
            print(f"MARK {label} {self.time:.2f}", flush=True)

    def finish(self, idx):
        """Hold, then fade everything out inside this segment's budget."""
        remaining = self.seg_start + SEG[idx - 1] - 0.4 - self.time
        if remaining > 0:
            self.wait(remaining)
        if self.mobjects:
            self.play(FadeOut(*self.mobjects), run_time=0.4)

    def open_seg(self, idx, title, caption):
        self.mark(f"seg{idx:02d}")
        self.add(header(title), caption_bar(caption))


class SupervisedUnsupervisedRLVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.seg01(); self.seg02(); self.seg03(); self.seg04(); self.seg05()
        self.seg06(); self.seg07(); self.seg08(); self.seg09(); self.seg10()

    # -- 1: hook ----------------------------------------------------------
    def seg01(self):
        self.mark("seg01")
        kick = txt("ML INTERVIEW 50  •  7 / 50", size=26, color=YELLOW,
                   weight=BOLD).move_to([0, 3.25, 0])
        title = txt("Supervised vs Unsupervised\nvs Reinforcement Learning",
                    size=54, weight=BOLD).move_to([0, 2.15, 0])
        self.play(FadeIn(kick, shift=DOWN * 0.2), Write(title), run_time=1.7)

        cards = []
        specs = [("SUPERVISED", BLUE, "labeled answers"),
                 ("UNSUPERVISED", ORANGE, "no labels"),
                 ("REINFORCEMENT", GREEN, "rewards")]
        for i, (name, color, sub) in enumerate(specs):
            cx = -4.25 + i * 4.25
            box = panel(3.9, 2.5, edge=color).move_to([cx, -0.55, 0])
            lab = txt(name, size=30, color=color, weight=BOLD)
            lab.move_to([cx, 0.32, 0])
            if lab.width > 3.6:
                lab.scale_to_fit_width(3.6)
            sub_t = txt(sub, size=25, color=MUTED).move_to([cx, -1.42, 0])
            cards.append(VGroup(box, lab, sub_t))
        # mini art: labeled dots + boundary / gray clusters / grid + agent
        art1 = VGroup(
            dots([(x * 0.32 - 5.55, y * 0.32 - 0.55) for x, y in
                  [(-1, -1), (-0.5, -1.3), (-1.2, -0.4), (0.8, 0.9),
                   (1.2, 0.4), (0.4, 1.2)]], BLUE, 0.07))
        # recolor the orange half of art1
        for d in list(art1)[3:]:
            d.set_color(ORANGE)
        art1.add(Line([-5.75, -1.15, 0], [-4.75, 0.05, 0], color=YELLOW,
                      stroke_width=4))
        art2 = dots([(-0.9, -0.2), (-0.6, 0.05), (-0.75, -0.5), (0.55, -0.75),
                     (0.85, -0.45), (0.7, -1.0), (0.1, 0.0)], GRAY, 0.075)
        grid = VGroup()
        for r in range(3):
            for c in range(4):
                sq = Square(side_length=0.34, stroke_color=PANEL_EDGE,
                            stroke_width=2, fill_color="#101830",
                            fill_opacity=1)
                sq.move_to([3.85 + c * 0.36, -1.05 + r * 0.36, 0])
                grid.add(sq)
        agent = Dot([3.85, -1.05, 0], radius=0.11, color=YELLOW)
        goal = Dot([4.93, -0.33, 0], radius=0.11, color=GREEN)
        art3 = VGroup(grid, agent, goal)
        for card, art in zip(cards, [art1, art2, art3]):
            self.play(FadeIn(card, shift=UP * 0.25), FadeIn(art),
                      run_time=1.15)
        q = txt("What feedback does the model actually get?", size=36,
                color=YELLOW, weight=BOLD).move_to([0, -2.55, 0])
        self.play(FadeIn(q, shift=UP * 0.2), run_time=0.9)
        self.wait(0.7)
        self.add(caption_bar("Start with the feedback, not the algorithm name."))
        self.finish(1)

    # -- 2: supervised mechanism ------------------------------------------
    def plot_frame(self):
        box = panel(6.6, 4.3).move_to([-2.6, -0.35, 0])
        ax = VGroup(
            Line([-5.6, -2.2, 0], [0.4, -2.2, 0], color=MUTED, stroke_width=2),
            Line([-5.6, -2.2, 0], [-5.6, 1.55, 0], color=MUTED, stroke_width=2),
        )
        return VGroup(box, ax)

    def seg02(self):
        self.open_seg(2, "Supervised: learn from labeled answers",
                      "Labeled examples in — a boundary that separates them out.")
        frame = self.plot_frame()
        blue = dots(BLUE_PTS, BLUE); orange = dots(ORANGE_PTS, ORANGE)
        bl = txt("not spam", size=25, color=BLUE, weight=BOLD)
        bl.move_to([-4.55, -1.98, 0])
        ol = txt("spam", size=25, color=ORANGE, weight=BOLD)
        ol.move_to([-0.75, 1.45, 0])
        side = VGroup(
            txt("each example:", size=27, color=MUTED).move_to([3.6, 1.55, 0]),
            chip("input  x", BLUE, w=3.4).move_to([3.6, 0.9, 0]),
            txt("+ known answer", size=25, color=MUTED).move_to([3.6, 0.32, 0]),
            chip("label  y", ORANGE, w=3.4).move_to([3.6, -0.28, 0]),
            txt("thousands of (x, y) pairs", size=25, color=MUTED)
            .move_to([3.6, -1.0, 0]),
        )
        self.play(FadeIn(frame), LaggedStart(*[FadeIn(d, scale=0.4)
                    for d in list(blue) + list(orange)], lag_ratio=0.05),
                  FadeIn(bl), FadeIn(ol), FadeIn(side), run_time=2.2)
        # Boundary starts badly placed, then rotates/shifts to separate.
        # Error counts are counted against the points above for each line.
        stages = [((-4.4, -2.2), (-4.4, 1.55), "errors: 7"),
                  ((-2.0, -2.2), (-2.0, 1.55), "errors: 3"),
                  ((-1.2, -2.2), (-4.03, 1.55), "errors: 0")]
        line = Line([*stages[0][0], 0], [*stages[0][1], 0], color=YELLOW,
                    stroke_width=5)
        err = chip(stages[0][2], RED, w=2.6).move_to([3.6, -1.85, 0])
        self.play(Create(line), FadeIn(err), run_time=0.8)
        for (a, b, label) in stages[1:]:
            new_line = Line([*a, 0], [*b, 0], color=YELLOW, stroke_width=5)
            new_err = chip(label, GREEN if "0" in label[-1] else YELLOW,
                           w=2.6).move_to([3.6, -1.85, 0])
            self.play(Transform(line, new_line), Transform(err, new_err),
                      run_time=2.2)
            self.wait(0.8)
        note = txt("training = adjust until labeled\npoints are separated",
                   size=26, color=INK).move_to([3.45, -2.55, 0])
        self.play(FadeIn(note, shift=UP * 0.15), run_time=0.7)
        self.finish(2)

    # -- 3: supervised prediction + evaluation ----------------------------
    def seg03(self):
        self.open_seg(3, "Supervised: predict, then prove it on held-out data",
                      "New case in, prediction out — judged on data it never saw.")
        frame = self.plot_frame()
        blue = dots(BLUE_PTS, BLUE); orange = dots(ORANGE_PTS, ORANGE)
        line = Line([-1.2, -2.2, 0], [-4.03, 1.55, 0], color=YELLOW,
                    stroke_width=5)
        self.play(FadeIn(frame), FadeIn(blue), FadeIn(orange), Create(line),
                  run_time=1.0)
        star = Dot([2.2, 1.1, 0], radius=0.16, color=YELLOW)
        star_lab = txt("new email", size=25, color=YELLOW, weight=BOLD)
        star_lab.next_to(star, UP, buff=0.15)
        self.play(FadeIn(star, scale=0.3), FadeIn(star_lab), run_time=0.6)
        self.play(star.animate.move_to([-0.55, 0.15, 0]),
                  star_lab.animate.move_to([-0.35, -0.42, 0]), run_time=2.0)
        pred = chip("predict: SPAM", ORANGE, w=3.2).move_to([3.9, 1.35, 0])
        self.play(FadeIn(pred, shift=UP * 0.2), run_time=0.6)

        cls = VGroup(panel(4.6, 1.35).move_to([3.9, 0.25, 0]),
                     txt("classification: a category", size=26, weight=BOLD)
                     .move_to([3.9, 0.52, 0]),
                     txt("spam / not spam", size=24, color=MUTED)
                     .move_to([3.9, -0.02, 0]))
        reg_pts = [(2.15 + 0.32 * i, -2.02 + 0.13 * i + (0.06 if i % 2 else -0.04))
                   for i in range(7)]
        reg = VGroup(panel(4.6, 1.65).move_to([3.9, -1.35, 0]),
                     txt("regression: a number", size=26, weight=BOLD)
                     .move_to([3.9, -0.82, 0]),
                     dots(reg_pts, BLUE, 0.06),
                     Line([2.05, -2.1, 0], [4.25, -1.28, 0], color=YELLOW,
                          stroke_width=4),
                     chip("$412k", GREEN, w=1.5, h=0.52, size=24)
                     .move_to([5.35, -1.55, 0]))
        self.wait(0.5)
        self.play(FadeIn(cls, shift=UP * 0.2), run_time=1.0)
        self.play(FadeIn(reg, shift=UP * 0.2), run_time=1.0)
        held = chip("score on held-out labeled data", GREEN, w=6.2)
        held.move_to([-2.6, -2.62, 0])
        self.play(FadeIn(held, shift=UP * 0.15), run_time=0.7)
        self.finish(3)

    # -- 4: unsupervised mechanism ----------------------------------------
    def seg04(self):
        self.open_seg(4, "Unsupervised: find structure without labels",
                      "No labels given — the model groups what looks alike.")
        frame = self.plot_frame()
        all_pts = [p for group in CLUSTERS for p in group]
        gray = dots(all_pts, GRAY)
        nolab = chip("labels: none", ORANGE, w=3.0).move_to([3.6, 1.45, 0])
        side = txt("points arrive\nunnamed", size=28, color=MUTED)
        side.move_to([3.6, 0.55, 0])
        self.play(FadeIn(frame),
                  LaggedStart(*[FadeIn(d, scale=0.4) for d in gray],
                              lag_ratio=0.04),
                  FadeIn(nolab), FadeIn(side), run_time=1.8)
        # Centroids start misplaced, points color by nearest, centroids move
        # to the true group centers, points recolor: one k-means-like sweep.
        centers0 = [(-3.4, 0.9), (-4.3, -1.2), (-1.1, -0.5)]
        centers1 = [(-4.44, 0.81), (-2.26, -1.32), (-0.49, 0.93)]
        cents = VGroup(*[txt("×", size=44, color=c, weight=BOLD)
                         .move_to([x, y, 0])
                         for (x, y), c in zip(centers0, CLUSTER_COLORS)])
        clab = txt("guess 3 centers (×)", size=26, color=INK)
        clab.move_to([3.6, -0.35, 0])
        self.play(FadeIn(cents, scale=0.5), FadeIn(clab), run_time=0.8)

        def nearest(pt, centers):
            return min(range(3), key=lambda i: (pt[0] - centers[i][0]) ** 2
                       + (pt[1] - centers[i][1]) ** 2)

        self.play(*[d.animate.set_color(CLUSTER_COLORS[nearest(p, centers0)])
                    for d, p in zip(gray, all_pts)], run_time=1.2)
        move_lab = txt("move centers to\ntheir groups, repeat", size=26)
        move_lab.move_to([3.6, -1.25, 0])
        self.play(*[c.animate.move_to([x, y, 0])
                    for c, (x, y) in zip(cents, centers1)],
                  FadeIn(move_lab), run_time=1.6)
        self.play(*[d.animate.set_color(CLUSTER_COLORS[nearest(p, centers1)])
                    for d, p in zip(gray, all_pts)], run_time=1.2)
        rings = VGroup(*[Ellipse(width=1.9, height=1.7, color=c,
                                 stroke_width=3).move_to([x, y, 0])
                         for (x, y), c in zip(centers1, CLUSTER_COLORS)])
        done = chip("structure found — names come later", GREEN, w=5.6)
        done.move_to([3.6, -2.35, 0])
        self.play(Create(rings), FadeIn(done), run_time=1.0)
        self.finish(4)

    # -- 5: unsupervised uses + evaluation --------------------------------
    def seg05(self):
        self.open_seg(5, "Unsupervised: segments, anomalies, compression",
                      "No single right answer — judge stability and usefulness.")
        cards = []
        titles = [("customer segments", BLUE), ("anomaly detection", RED),
                  ("compression", GREEN)]
        subs = ["group similar users", "flag the odd one out",
                "many features → a few"]
        for i, ((t, c), s) in enumerate(zip(titles, subs)):
            cx = -4.25 + i * 4.25
            cards.append(VGroup(
                panel(3.9, 3.1, edge=c).move_to([cx, 0.15, 0]),
                txt(t, size=29, color=c, weight=BOLD).move_to([cx, 1.28, 0]),
                txt(s, size=24, color=MUTED).move_to([cx, -1.05, 0])))
            if cards[-1][1].width > 3.6:
                cards[-1][1].scale_to_fit_width(3.6)
        seg_art = VGroup(
            dots([(-5.3, 0.55), (-5.0, 0.85), (-4.75, 0.4), (-5.05, 0.15)],
                 BLUE, 0.08),
            dots([(-3.85, -0.35), (-3.55, -0.1), (-3.7, -0.65)], ORANGE, 0.08),
            dots([(-4.55, -0.55), (-4.3, -0.3)], GREEN, 0.08))
        anom_pts = [(-0.75, 0.35), (-0.4, 0.6), (-0.1, 0.3), (0.25, 0.55),
                    (-0.55, 0.05), (-0.15, -0.05), (0.3, 0.1)]
        anom_art = dots(anom_pts, GRAY, 0.08)
        outlier = Dot([0.15, 0.35, 0], radius=0.11, color=RED)
        bars = VGroup(*[Rectangle(width=0.22, height=0.35 + 0.14 * (i % 4),
                                  stroke_width=0, fill_color=BLUE,
                                  fill_opacity=0.85)
                        .move_to([3.35 + 0.3 * i,
                                  -0.55 + (0.35 + 0.14 * (i % 4)) / 2, 0])
                        for i in range(6)])
        arrow = Arrow([5.05, 0.35, 0], [5.55, 0.35, 0], color=YELLOW,
                      stroke_width=5, buff=0.05)
        comp_art = VGroup(bars, arrow,
                          dots([(5.75, 0.55), (5.95, 0.3), (5.8, 0.05)],
                               GREEN, 0.07))
        for card, art in zip(cards, [seg_art, VGroup(anom_art, outlier),
                                     comp_art]):
            self.play(FadeIn(card, shift=UP * 0.25), FadeIn(art), run_time=1.25)
            self.wait(0.4)
        # The outlier drifts away from the pack and gets flagged.
        ring = Circle(radius=0.26, color=RED, stroke_width=4)
        ring.move_to([1.3, 0.5, 0])
        flag = txt("flagged", size=24, color=RED, weight=BOLD)
        flag.move_to([1.3, 0.98, 0])
        self.play(outlier.animate.move_to([1.3, 0.5, 0]), run_time=1.7)
        self.play(Create(ring), FadeIn(flag), run_time=0.8)
        self.play(ring.animate.scale(1.18), run_time=0.45)
        self.play(ring.animate.scale(1 / 1.18), run_time=0.45)
        judge = VGroup(
            chip("stable if rerun?", YELLOW, w=3.6).move_to([-2.3, -2.35, 0]),
            chip("useful for a decision?", GREEN, w=4.4).move_to([2.3, -2.35, 0]))
        self.play(FadeIn(judge, shift=UP * 0.15), run_time=0.8)
        self.finish(5)

    # -- gridworld helpers --------------------------------------------------
    def gridworld(self, ox=-5.9, oy=-2.15, cell=0.92):
        """6x4 grid; returns (group, cell_center(col,row))."""
        g = VGroup()
        for r in range(4):
            for c in range(6):
                sq = Square(side_length=cell - 0.06, stroke_color=PANEL_EDGE,
                            stroke_width=2, fill_color="#101830",
                            fill_opacity=1)
                sq.move_to([ox + c * cell, oy + r * cell, 0])
                g.add(sq)

        def center(c, r):
            return [ox + c * cell, oy + r * cell, 0]

        pit = VGroup(Square(side_length=cell - 0.06, stroke_color=RED,
                            stroke_width=3, fill_color=RED, fill_opacity=0.25)
                     .move_to(center(2, 1)),
                     txt("pit\n-5", size=22, color=RED, weight=BOLD)
                     .move_to(center(2, 1)))
        goal = VGroup(Square(side_length=cell - 0.06, stroke_color=GREEN,
                             stroke_width=3, fill_color=GREEN, fill_opacity=0.25)
                      .move_to(center(5, 3)),
                      txt("goal\n+10", size=22, color=GREEN, weight=BOLD)
                      .move_to(center(5, 3)))
        start = txt("start", size=19, color=MUTED).move_to(
            [center(0, 0)[0] - 0.18, center(0, 0)[1] + 0.3, 0])
        return VGroup(g, pit, goal, start), center

    def run_path(self, agent, center, path, ret_chip, returns, step_time=0.5):
        """Move agent along path, updating the return chip after each step."""
        trail = VGroup()
        for (c, r), total in zip(path[1:], returns):
            seg = Line(agent.get_center(), center(c, r), color=YELLOW,
                       stroke_width=4)
            trail.add(seg)
            new_chip = chip(f"return: {total:+d}", YELLOW, w=3.0)
            new_chip.move_to(ret_chip.get_center())
            self.play(agent.animate.move_to(center(c, r)), Create(seg),
                      Transform(ret_chip, new_chip), run_time=step_time)
        return trail

    # -- 6: RL mechanism ----------------------------------------------------
    def seg06(self):
        self.open_seg(6, "Reinforcement: learn from rewards, not answers",
                      "Act, get a reward, adjust — repeat over many episodes.")
        grid, center = self.gridworld()
        agent = VGroup(Circle(radius=0.3, color=YELLOW, stroke_width=4,
                              fill_color=YELLOW, fill_opacity=0.25),
                       txt("A", size=30, color=YELLOW, weight=BOLD))
        agent.move_to(center(0, 0))
        loop = VGroup(
            chip("agent", YELLOW, w=2.4).move_to([3.1, 1.5, 0]),
            chip("environment", BLUE, w=3.2).move_to([5.0, -0.35, 0]),
        )
        a1 = Arrow([4.0, 1.3, 0], [5.2, 0.05, 0], color=MUTED,
                   stroke_width=4, buff=0.08)
        a1_lab = txt("action", size=23, color=MUTED).move_to([4.85, 1.15, 0])
        a2 = Arrow([4.15, -0.65, 0], [3.2, 1.05, 0], color=GREEN,
                   stroke_width=4, buff=0.08)
        a2_lab = txt("reward +\nnext state", size=23, color=GREEN)
        a2_lab.move_to([2.75, 0.15, 0])
        rule = txt("each step -1  •  pit -5  •  goal +10", size=25,
                   color=MUTED).move_to([-3.6, 1.78, 0])
        ret = chip("return: +0", YELLOW, w=3.0).move_to([4.1, -1.55, 0])
        ep = txt("episode 1: exploring", size=27, color=YELLOW, weight=BOLD)
        ep.move_to([4.1, -2.3, 0])
        self.play(FadeIn(grid), FadeIn(agent, scale=0.5), FadeIn(rule),
                  run_time=1.0)
        self.play(FadeIn(loop), Create(a1), FadeIn(a1_lab), Create(a2),
                  FadeIn(a2_lab), run_time=1.2)
        self.play(FadeIn(ret), FadeIn(ep), run_time=0.6)
        # Episode 1: through the pit. Rewards -1,-1,-5,-1,-1,-1,-1,+10 = -1.
        path = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (3, 3),
                (4, 3), (5, 3)]
        returns = [-1, -2, -7, -8, -9, -10, -11, -1]
        self.run_path(agent, center, path, ret, returns, step_time=0.62)
        self.wait(0.6)
        self.finish(6)

    # -- 7: policy improves + delayed reward --------------------------------
    def seg07(self):
        self.open_seg(7, "Reinforcement: the policy improves over episodes",
                      "Explore early, exploit later — but reward can be delayed.")
        grid, center = self.gridworld()
        agent = VGroup(Circle(radius=0.3, color=YELLOW, stroke_width=4,
                              fill_color=YELLOW, fill_opacity=0.25),
                       txt("A", size=30, color=YELLOW, weight=BOLD))
        agent.move_to(center(0, 0))
        ep = txt("episode 20: policy learned", size=27, color=GREEN,
                 weight=BOLD).move_to([4.1, 1.62, 0])
        ret = chip("return: +0", YELLOW, w=3.0).move_to([4.1, 0.95, 0])
        versus = txt("episode 1 return was -1", size=25, color=MUTED)
        versus.move_to([4.1, 0.32, 0])
        self.play(FadeIn(grid), FadeIn(agent, scale=0.5), FadeIn(ep),
                  FadeIn(ret), FadeIn(versus), run_time=1.0)
        # Episode 20: around the pit. Rewards -1 x7 then +10 = +3.
        path = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3),
                (4, 3), (5, 3)]
        returns = [-1, -2, -3, -4, -5, -6, -7, 3]
        self.run_path(agent, center, path, ret, returns, step_time=0.68)
        # Policy arrows along the learned route.
        arrows = VGroup()
        for (c1, r1), (c2, r2) in zip(path[:-1], path[1:]):
            a = Arrow(center(c1, r1), center(c2, r2), color=GREEN,
                      stroke_width=5, buff=0.28)
            arrows.add(a)
        pol = chip("policy: best action per state", GREEN, w=5.2)
        pol.move_to([4.1, -0.55, 0])
        self.play(LaggedStart(*[Create(a) for a in arrows], lag_ratio=0.12),
                  FadeIn(pol), run_time=2.2)
        self.wait(0.5)
        # Delayed reward timeline.
        tl_y = -1.75
        tl = VGroup(Line([1.9, tl_y, 0], [6.15, tl_y, 0], color=MUTED,
                         stroke_width=3))
        for i in range(8):
            x = 2.1 + i * 0.55
            tl.add(Dot([x, tl_y, 0], radius=0.07,
                       color=GREEN if i == 7 else GRAY))
        tl.add(txt("-1 -1 -1 ...", size=22, color=MUTED)
               .move_to([3.35, tl_y + 0.38, 0]),
               txt("+10", size=24, color=GREEN, weight=BOLD)
               .move_to([5.95, tl_y + 0.4, 0]),
               txt("which early move earned the +10?", size=25, color=YELLOW)
               .move_to([4.1, tl_y - 0.55, 0]))
        self.play(FadeIn(tl), run_time=0.9)
        self.finish(7)

    # -- 8: comparison table --------------------------------------------------
    def seg08(self):
        self.open_seg(8, "Compare the feedback, and the paradigm follows",
                      "Same data can be three different problems.")
        cols = [(-4.9, 3.4), (-1.55, 3.1), (1.55, 3.1), (4.75, 3.3)]
        heads = ["", "feedback", "goal", "example"]
        rows = [
            ("SUPERVISED", BLUE, "labeled answers", "predict y",
             "spam filter"),
            ("UNSUPERVISED", ORANGE, "no labels", "find structure",
             "customer segments"),
            ("REINFORCEMENT", GREEN, "reward from actions",
             "learn a policy", "game agent"),
        ]
        head_g = VGroup()
        for (cx, _), h in zip(cols, heads):
            if h:
                head_g.add(txt(h, size=25, color=MUTED, weight=BOLD)
                           .move_to([cx, 1.62, 0]))
        self.play(FadeIn(head_g), run_time=0.6)
        for i, (name, color, feed, goal, ex) in enumerate(rows):
            y = 0.82 - i * 1.22
            row = VGroup(panel(12.9, 1.08, edge=color).move_to([0, y, 0]))
            name_t = txt(name, size=27, color=color, weight=BOLD)
            name_t.move_to([cols[0][0], y, 0])
            if name_t.width > cols[0][1] - 0.45:
                name_t.scale_to_fit_width(cols[0][1] - 0.45)
            row.add(name_t)
            for (cx, w), val in zip(cols[1:], [feed, goal, ex]):
                t = txt(val, size=27).move_to([cx, y, 0])
                if t.width > w - 0.1:
                    t.scale_to_fit_width(w - 0.1)
                row.add(t)
            self.play(FadeIn(row, shift=RIGHT * 0.3), run_time=1.4)
            self.wait(1.9)
        note = chip("different signal  =  different problem", YELLOW, w=6.4)
        note.move_to([0, -2.58, 0])
        self.play(FadeIn(note, shift=UP * 0.15), run_time=0.7)
        self.finish(8)

    # -- 9: traps -------------------------------------------------------------
    def seg09(self):
        self.open_seg(9, "Traps: blurry edges and gamed rewards",
                      "Semi / self-supervised blur, reward hacking, evaluation.")
        cards = []
        specs = [("the blur zone", BLUE), ("reward hacking", RED),
                 ("still evaluated", ORANGE)]
        for i, (t, c) in enumerate(specs):
            cx = -4.25 + i * 4.25
            cards.append(VGroup(
                panel(3.9, 3.5, edge=c).move_to([cx, -0.05, 0]),
                txt(t, size=30, color=c, weight=BOLD).move_to([cx, 1.35, 0])))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.25) for c in cards],
                              lag_ratio=0.25), run_time=1.2)
        blur = VGroup(
            txt("semi-supervised:", size=25, weight=BOLD)
            .move_to([-4.25, 0.72, 0]),
            txt("few labels, many unlabeled", size=22, color=MUTED)
            .move_to([-4.25, 0.3, 0]),
            dots([(-5.35, -0.35), (-5.0, -0.6)], BLUE, 0.08),
            dots([(-4.5, -0.3), (-4.1, -0.55), (-3.7, -0.35), (-4.3, -0.85),
                  (-3.85, -0.8)], GRAY, 0.08),
            txt("self-supervised:", size=25, weight=BOLD)
            .move_to([-4.25, -1.35, 0]),
            txt("labels from the data itself\n(predict the masked word)",
                size=22, color=MUTED).move_to([-4.25, -1.85, 0]),
        )
        self.play(FadeIn(blur), run_time=1.3)
        self.wait(0.9)
        # Agent loops between two +1 coins, never heading for the goal.
        cells = VGroup(*[Square(side_length=0.78, stroke_color=PANEL_EDGE,
                                stroke_width=2, fill_color="#101830",
                                fill_opacity=1).move_to([x, 0.25, 0])
                         for x in (-1.05, -0.2, 0.65, 1.5)])
        coins = VGroup(txt("+1", size=26, color=YELLOW, weight=BOLD)
                       .move_to([-1.05, 0.25, 0]),
                       txt("+1", size=26, color=YELLOW, weight=BOLD)
                       .move_to([0.65, 0.25, 0]),
                       txt("goal", size=22, color=GREEN, weight=BOLD)
                       .move_to([1.5, 0.25, 0]))
        looper = Dot([-1.05, 0.25, 0], radius=0.17, color=YELLOW)
        hack_lab = txt("agent farms coins,\nignores the goal",
                       size=24, color=MUTED).move_to([0, -1.15, 0])
        score = chip("score: +0", RED, w=2.6).move_to([0, -2.05, 0])
        self.play(FadeIn(cells), FadeIn(coins), FadeIn(looper),
                  FadeIn(hack_lab), FadeIn(score), run_time=0.9)
        total = 0
        for target in (0.65, -1.05, 0.65, -1.05, 0.65, -1.05):
            total += 1
            new = chip(f"score: +{total}", RED, w=2.6).move_to([0, -2.05, 0])
            self.play(looper.animate.move_to([target, 0.25, 0]),
                      Transform(score, new), run_time=0.78)
        ev = VGroup(
            txt("unsupervised ≠ unevaluated", size=25, weight=BOLD)
            .move_to([4.25, 0.72, 0]),
            txt("rerun it: do the same\nclusters come back?", size=24,
                color=MUTED).move_to([4.25, 0.05, 0]),
            chip("stability", ORANGE, w=2.6).move_to([4.25, -0.72, 0]),
            chip("downstream use", GREEN, w=3.2).move_to([4.25, -1.45, 0]),
        )
        if ev[0].width > 3.6:
            ev[0].scale_to_fit_width(3.6)
        self.play(FadeIn(ev), run_time=1.3)
        self.finish(9)

    # -- 10: recap + follow-up ------------------------------------------------
    def seg10(self):
        self.open_seg(10, "Recap: ask what feedback exists",
                      "Labels? Structure? Rewards? Then name the paradigm.")
        rows = [("labeled answers", "SUPERVISED", BLUE),
                ("no labels, find structure", "UNSUPERVISED", ORANGE),
                ("rewards from actions", "REINFORCEMENT", GREEN)]
        for i, (feed, name, color) in enumerate(rows):
            y = 1.35 - i * 0.92
            left = chip(feed, MUTED, w=4.6).move_to([-3.1, y, 0])
            arr = Arrow([-0.55, y, 0], [0.35, y, 0], color=color,
                        stroke_width=5, buff=0.05)
            right = chip(name, color, w=4.2).move_to([2.85, y, 0])
            self.play(FadeIn(left, shift=RIGHT * 0.2), Create(arr),
                      FadeIn(right, shift=RIGHT * 0.2), run_time=1.25)
            self.wait(0.45)
        box = panel(11.6, 1.75, edge=YELLOW).move_to([0, -1.95, 0])
        q = txt("Follow-up: labels are scarce, but users click or ignore\n"
                "recommendations. Which approach — and why?",
                size=31, color=YELLOW, weight=BOLD).move_to([0, -1.95, 0])
        self.play(FadeIn(box), FadeIn(q), run_time=1.3)
        self.wait(1.6)
        self.finish(10)
