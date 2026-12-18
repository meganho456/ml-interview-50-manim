"""
ML Interview 50, #22: k-Nearest Neighbors & the Curse of Dimensionality.

Draft:  manim -qm ml22_knn_curse.py KnnCurseVideo
Final:  manim -qh --frame_rate 30 ml22_knn_curse.py KnnCurseVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: all numbers are computed in this file from original toy setups.
- Scatter: 68 points, two Gaussian clusters (seed 22); query (0.50, 0.52).
  Its 5 nearest are 3 orange / 2 blue (radius 0.084 in data units).
- Decision regions are exact k-NN classification of a 96x96 grid against
  those 68 points, for k=1 and k=25.
- Scaling example: candidate X differs by 15 yr / $500, candidate Y by
  1 yr / $15,000. Raw Euclidean: 500.2 vs 15,000.0 (X wins). After scaling
  age/10 yr and income/$20,000: 1.50 vs 0.76 (Y wins).
- Curse (volume): side fraction needed to capture 10% of a unit hypercube
  is 0.1**(1/d): d=2 -> 0.316, d=100 -> 0.977.
- Curse (concentration): simulation, 1,000 uniform points in [0,1]^d,
  30 random queries, mean nearest/farthest distance ratio (seed 7 per d):
  d=2 -> 0.02, d=10 -> 0.27, d=50 -> 0.59, d=100 -> 0.70, d=500 -> 0.85.
- Lazy cost example: 10M points x 50 dims = 500M feature operations per
  exact query (order-of-magnitude count, not a benchmark).
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Circle, Create, DashedLine, Dot, FadeIn,
    FadeOut, FadeTransform, LaggedStart, Line, Polygon, Rectangle,
    RoundedRectangle, Scene, Text, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [11.38, 10.65, 12.14, 13.01, 11.66, 11.88, 13.81, 12.22, 11.74, 14.32]  # narration durations /1.06 (atempo) + 0.35s margin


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


def chip(value, color, w=2.3, h=0.72, size=28):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.14:
        lab.scale_to_fit_width(w - 0.14)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


# ---- toy data (seed 22) ---------------------------------------------------
_rng = np.random.default_rng(22)
_blue = _rng.normal([0.32, 0.38], 0.16, (34, 2))
_orange = _rng.normal([0.68, 0.64], 0.16, (34, 2))
PTS = np.clip(np.vstack([_blue, _orange]), 0.03, 0.97)
LABELS = np.array([0] * 34 + [1] * 34)  # 0 blue, 1 orange
QUERY = np.array([0.50, 0.52])
_qd = np.linalg.norm(PTS - QUERY, axis=1)
ORDER = np.argsort(_qd)
NEAREST5 = ORDER[:5]
RADIUS5 = float(_qd[NEAREST5[-1]])  # 0.084

# plot geometry: square, data [0,1]x[0,1] -> 3.6 x 3.6 scene units
PX0, PY0, PS = -5.65, -1.70, 3.60


def px(x):
    return PX0 + x * PS


def py(y):
    return PY0 + y * PS


def scatter_dots(radius=0.075):
    return VGroup(*[
        Dot([px(p[0]), py(p[1]), 0], radius=radius,
            color=BLUE if lab == 0 else ORANGE)
        for p, lab in zip(PTS, LABELS)])


def query_marker():
    c = [px(QUERY[0]), py(QUERY[1]), 0]
    ring = Circle(radius=0.17, color=YELLOW, stroke_width=4).move_to(c)
    dot = Dot(c, radius=0.07, color=YELLOW)
    lab = txt("query ?", size=22, color=YELLOW, weight=BOLD)
    lab.next_to(ring, UP, buff=0.10)
    return VGroup(ring, dot, lab)


def decision_region(k, n=96):
    """Exact k-NN decision region on an n x n grid, as run-length rectangles.

    (ImageMobject is broken in this manim/Pillow combo, hence rectangles.)
    """
    xs = np.linspace(0, 1, n)
    gx, gy = np.meshgrid(xs, xs[::-1])  # row 0 = top (y=1)
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
    d = np.linalg.norm(grid[:, None, :] - PTS[None, :, :], axis=2)
    nn = np.argsort(d, axis=1)[:, :k]
    pred = (LABELS[nn].mean(axis=1) > 0.5).reshape(n, n)
    cell = PS / n
    rects = []
    for r in range(n):
        y = PY0 + PS - (r + 0.5) * cell
        c = 0
        while c < n:
            c2 = c
            while c2 + 1 < n and pred[r, c2 + 1] == pred[r, c]:
                c2 += 1
            w = (c2 - c + 1) * cell
            rect = Rectangle(width=w + 0.004, height=cell + 0.004,
                             stroke_width=0,
                             fill_color="#5E3412" if pred[r, c] else "#12365C",
                             fill_opacity=1)
            rect.move_to([PX0 + c * cell + w / 2, y, 0])
            rects.append(rect)
            c = c2 + 1
    return VGroup(*rects)


def side_fraction(d, frac=0.10):
    return frac ** (1.0 / d)


def concentration_ratio(d, n=1000, trials=30):
    rng = np.random.default_rng(7)
    ratios = []
    for _ in range(trials):
        x = rng.random((n, d))
        q = rng.random(d)
        dist = np.linalg.norm(x - q, axis=1)
        ratios.append(dist.min() / dist.max())
    return float(np.mean(ratios))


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


class KnnCurseVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()      # 01 hook
        self.radius_scene()     # 02 expanding radius + vote
        self.k_scene()          # 03 k small vs large boundary
        self.metric_scene()     # 04 distance formula / metrics
        self.scaling_scene()    # 05 feature-scaling trap
        self.volume_scene()     # 06 curse: volume / side fraction bars
        self.concentration_scene()  # 07 curse: distance concentration sim
        self.lazy_scene()       # 08 lazy learning, KD-tree / ANN
        self.trap_scene()       # 09 traps
        self.recap_scene()      # 10 recap + follow-up

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   INSTANCE-BASED LEARNING", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("22.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("k-Nearest Neighbors & the Curse of Dimensionality",
                    size=44, weight=BOLD)
        if title.width > 11.2:
            title.scale_to_fit_width(11.2)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("No weights, no training loop — just ask who your neighbors are.",
                   size=30, color=MUTED).move_to([0, 1.62, 0])
        dots = scatter_dots()
        dots.shift(RIGHT * 1.85 + DOWN * 0.55)
        qm = query_marker().shift(RIGHT * 1.85 + DOWN * 0.55)
        circle = Circle(radius=RADIUS5 * PS, color=YELLOW, stroke_width=4)
        circle.set_fill(color=YELLOW, opacity=0.10)
        circle.move_to([px(QUERY[0]) + 1.85, py(QUERY[1]) - 0.55, 0])
        c1 = chip("no weights", GREEN, w=2.6).move_to([3.9, 0.55, 0])
        c2 = chip("just neighbors", BLUE, w=2.9).move_to([3.9, -0.35, 0])
        c3 = chip("until d grows…", RED, w=2.9).move_to([3.9, -1.25, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.1)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(dots), run_time=0.8)
        self.play(FadeIn(qm, scale=0.6), run_time=0.6)
        self.play(Create(circle), run_time=1.2)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(c3, shift=UP * 0.12), run_time=0.8)
        self.say("Beautifully simple — until dimensions multiply.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, dots, qm, circle, c1, c2, c3)

    # -- 02 expanding radius + vote -----------------------------------------
    def radius_scene(self):
        self.mark("02")
        head = header("THE ALGORITHM", "Expand the radius, take the vote")
        lpan = panel(4.9, 4.7).move_to([-3.85, 0.05, 0])
        rpan = panel(6.9, 4.7).move_to([2.85, 0.05, 0])
        lt = txt("stored training points", size=24, color=YELLOW, weight=BOLD)
        lt.move_to([-3.85, 2.12, 0])
        dots = scatter_dots()
        qm = query_marker()
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(lt), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots],
                              lag_ratio=0.012, run_time=0.9))
        self.play(FadeIn(qm, scale=0.6), run_time=0.6)
        self.say("Training = storing points. A query arrives: who is near?")
        # expanding radius capturing 1, then 3, then 5 neighbors
        qc = [px(QUERY[0]), py(QUERY[1]), 0]
        rings = VGroup()
        counts = []
        circle = None
        for step, k in enumerate([1, 3, 5]):
            r = float(_qd[ORDER[k - 1]]) * PS
            new_circle = Circle(radius=max(r, 0.12), color=YELLOW, stroke_width=4)
            new_circle.set_fill(color=YELLOW, opacity=0.10).move_to(qc)
            new_rings = VGroup(*[
                Circle(radius=0.14, color=YELLOW, stroke_width=3).move_to(
                    [px(PTS[i][0]), py(PTS[i][1]), 0])
                for i in ORDER[:k]])
            cnt = txt(f"k = {k} captured", size=30, color=YELLOW,
                      weight=BOLD, font=MONO).move_to([2.85, 1.75, 0])
            if circle is None:
                self.play(Create(new_circle), FadeIn(new_rings),
                          FadeIn(cnt), run_time=1.1)
            else:
                self.play(FadeTransform(circle, new_circle),
                          FadeTransform(rings, new_rings),
                          FadeTransform(counts[-1], cnt), run_time=1.1)
            circle, rings = new_circle, new_rings
            counts.append(cnt)
            self.wait(0.30)
        # vote tally on the right
        votes = LABELS[NEAREST5]
        n_orange, n_blue = int((votes == 1).sum()), int((votes == 0).sum())
        lines = VGroup(*[
            Line(qc, [px(PTS[i][0]), py(PTS[i][1]), 0],
                 color=YELLOW, stroke_width=2).set_stroke(opacity=0.55)
            for i in NEAREST5])
        tally = VGroup()
        for j, (lab, n, col) in enumerate(
                [("orange", n_orange, ORANGE), ("blue", n_blue, BLUE)]):
            y = 0.85 - j * 0.95
            name = txt(lab, size=26, color=col, weight=BOLD, font=MONO)
            name.move_to([0.85, y, 0])
            for s in range(n):
                sq = RoundedRectangle(corner_radius=0.08, width=0.52, height=0.52,
                                      stroke_width=0, fill_color=col,
                                      fill_opacity=0.92)
                sq.move_to([2.05 + s * 0.68, y, 0])
                tally.add(sq)
            num = txt(str(n), size=30, color=col, weight=BOLD, font=MONO)
            num.move_to([4.55, y, 0])
            tally.add(name, num)
        pred = chip("predict: ORANGE", ORANGE, w=3.6, h=0.8, size=30)
        pred.move_to([2.85, -1.25, 0])
        self.play(FadeIn(lines), LaggedStart(
            *[FadeIn(m, scale=0.5) for m in tally], lag_ratio=0.08,
            run_time=1.0))
        self.say("Five neighbors: 3 orange, 2 blue — majority wins.")
        self.play(FadeIn(pred, shift=UP * 0.12), run_time=0.6)
        self.wait(0.8)
        self.finish(2)
        self.clear(head, lpan, rpan, lt, dots, qm, circle, rings,
                   counts[-1], lines, tally, pred)

    # -- 03 k small vs large --------------------------------------------------
    def k_scene(self):
        self.mark("03")
        head = header("THE k DIAL", "Small k memorizes, large k smooths")
        lpan = panel(4.9, 4.7).move_to([-3.85, 0.05, 0])
        rpan = panel(6.9, 4.7).move_to([2.85, 0.05, 0])
        img1 = decision_region(1)
        img25 = decision_region(25)
        dots = scatter_dots(radius=0.055)
        frame = RoundedRectangle(corner_radius=0.06, width=PS, height=PS,
                                 stroke_color=PANEL_EDGE, stroke_width=2)
        frame.move_to([PX0 + PS / 2, PY0 + PS / 2, 0])
        klabel = txt("k = 1", size=34, color=RED, weight=BOLD, font=MONO)
        klabel.move_to([-3.85, 2.12, 0])
        note1 = VGroup(
            txt("k = 1", size=30, color=RED, weight=BOLD, font=MONO),
            txt("copies one noisy neighbor\njagged islands · high variance",
                size=25, color=MUTED),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([2.85, 1.15, 0])
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(lpan), FadeIn(rpan), FadeIn(klabel), run_time=0.6)
        self.add(img1)
        self.play(FadeIn(frame), FadeIn(dots), run_time=0.9)
        self.play(FadeIn(note1, shift=UP * 0.12), run_time=0.6)
        self.say("k = 1: every point rules its own jagged island.")
        self.wait(1.8)
        klabel2 = txt("k = 25", size=34, color=GREEN, weight=BOLD, font=MONO)
        klabel2.move_to([-3.85, 2.12, 0])
        note2 = VGroup(
            txt("k = 25", size=30, color=GREEN, weight=BOLD, font=MONO),
            txt("25 votes averaged\nsmooth boundary · higher bias",
                size=25, color=MUTED),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([2.85, 1.15, 0])
        self.remove(img1)
        self.add(img25)
        self.bring_to_front(frame, dots)
        self.play(FadeTransform(klabel, klabel2),
                  FadeTransform(note1, note2), run_time=1.8)
        klabel, note1 = klabel2, note2  # clear() must fade the live copies
        self.say("Larger k smooths — but real local detail can blur away.")
        warn = txt("too large: the minority class\nnever wins a vote",
                   size=25, color=YELLOW, weight=BOLD)
        warn.move_to([2.85, -1.15, 0])
        self.play(FadeIn(warn, shift=UP * 0.12), run_time=0.6)
        self.wait(1.6)
        self.finish(3)
        self.remove(img25)
        self.clear(head, lpan, rpan, frame, dots, klabel, note1, warn)

    # -- 04 distance metrics --------------------------------------------------
    def metric_scene(self):
        self.mark("04")
        head = header("DISTANCE = THE MODEL", "Choose what “similar” means")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("d(x, z) = √( Σ (xᵢ − zᵢ)² )", size=44, color=YELLOW,
                      weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.55, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("Euclidean distance: square each difference, sum, root.")
        cards = []
        for j, (name, form, note, col) in enumerate([
                ("EUCLIDEAN", "√ Σ (xᵢ−zᵢ)²", "straight-line distance\ndefault for numeric features", BLUE),
                ("MANHATTAN", "Σ |xᵢ−zᵢ|", "grid / taxi-cab distance\nrobust to one big gap", ORANGE),
                ("COSINE", "1 − cos θ", "angle, not magnitude\ntext & embeddings", GREEN)]):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.75).move_to([x, -0.55, 0])
            g = VGroup(txt(name, size=26, color=col, weight=BOLD, font=MONO),
                       txt(form, size=32, weight=BOLD, font=MONO),
                       txt(note, size=22, color=MUTED))
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            g.arrange(DOWN, buff=0.28).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.3, run_time=1.4))
        self.say("Manhattan for grids, cosine for direction. Metric = bias.")
        self.wait(2.2)
        self.finish(4)
        self.clear(head, formula, *cards)

    # -- 05 scaling trap --------------------------------------------------------
    def scaling_scene(self):
        self.mark("05")
        head = header("THE SCALING TRAP", "Big units hijack the distance")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # candidate X: dAge 15, dIncome $500 ; Y: dAge 1, dIncome $15,000
        cand = [("X", 15, 500), ("Y", 1, 15000)]
        raw = [math.hypot(a, i) for _, a, i in cand]                    # 500.2, 15000
        scaled = [math.hypot(a / 10, i / 20000) for _, a, i in cand]    # 1.50, 0.76
        sub = txt("two candidates vs the query — who is nearest?",
                  size=26, color=MUTED).move_to([0, 1.95, 0])
        self.play(FadeIn(sub), run_time=0.5)
        rows = VGroup()
        for j, (name, da, di) in enumerate(cand):
            y = 1.05 - j * 1.15
            row = txt(f"{name}:  Δage {da} yr   Δincome ${di:,}",
                      size=28, weight=BOLD, font=MONO)
            if row.width > 5.7:
                row.scale_to_fit_width(5.7)
            rows.add(row.move_to([-3.35, y, 0]))
        self.play(FadeIn(rows, shift=UP * 0.12), run_time=0.7)
        self.say("X differs in age, Y differs in income. Who is closer?")

        def bars(values, labels, winner, title, title_col):
            g = VGroup(txt(title, size=26, color=title_col, weight=BOLD,
                           font=MONO).move_to([3.35, 1.62, 0]))
            vmax = max(values)
            for j, (v, lab) in enumerate(zip(values, labels)):
                y = 1.05 - j * 1.15
                bw = max(0.06, v / vmax * 3.1)
                bg = RoundedRectangle(corner_radius=0.08, width=3.1, height=0.46,
                                      stroke_color=PANEL_EDGE, stroke_width=1.5,
                                      fill_color=BG, fill_opacity=1)
                bg.move_to([3.35, y, 0])
                bar = RoundedRectangle(corner_radius=0.08, width=bw, height=0.46,
                                       stroke_width=0,
                                       fill_color=GREEN if j == winner else RED,
                                       fill_opacity=0.92)
                bar.move_to([3.35 - 1.55 + bw / 2, y, 0])
                num = txt(lab, size=25, weight=BOLD, font=MONO,
                          color=GREEN if j == winner else RED)
                num.move_to([5.65, y, 0])
                g.add(bg, bar, num)
            return g

        raw_bars = bars(raw, [f"{raw[0]:,.0f}", f"{raw[1]:,.0f}"], 0,
                        "RAW distance", RED)
        self.play(FadeIn(raw_bars, shift=UP * 0.12), run_time=0.8)
        self.say("Raw: dollars crush years — X wins by a landslide.")
        self.wait(1.2)
        scaled_bars = bars(scaled, [f"{scaled[0]:.2f}", f"{scaled[1]:.2f}"], 1,
                           "SCALED distance", GREEN)
        note = txt("scale: age ÷ 10 yr · income ÷ $20,000  →  nearest neighbor FLIPS to Y",
                   size=26, color=YELLOW, weight=BOLD)
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        note.move_to([0, -1.85, 0])
        self.play(FadeTransform(raw_bars, scaled_bars), run_time=1.4)
        raw_bars = scaled_bars  # clear() must fade the live copy
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("Scaled, Y is nearest. Always scale features first.")
        self.wait(1.6)
        self.finish(5)
        self.clear(head, sub, rows, raw_bars, note)

    # -- 06 curse: volume -------------------------------------------------------
    def volume_scene(self):
        self.mark("06")
        head = header("CURSE OF DIMENSIONALITY · 1", "“Local” stops being local")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        sub = txt("side length a neighborhood needs to capture 10% of the data",
                  size=26, color=MUTED).move_to([0, 1.95, 0])
        self.play(FadeIn(sub), run_time=0.5)
        dims = [1, 2, 5, 10, 20, 100]
        bars = VGroup()
        x0, x1 = -3.9, 3.6
        for j, d in enumerate(dims):
            y = 1.15 - j * 0.62
            frac = side_fraction(d)
            lab = txt(f"d = {d}", size=24, color=MUTED, weight=BOLD, font=MONO)
            lab.move_to([-5.15, y, 0])
            bg = RoundedRectangle(corner_radius=0.08, width=x1 - x0, height=0.42,
                                  stroke_color=PANEL_EDGE, stroke_width=1.5,
                                  fill_color=BG, fill_opacity=1)
            bg.move_to([(x0 + x1) / 2, y, 0])
            col = GREEN if d <= 2 else (YELLOW if d <= 10 else RED)
            bw = frac * (x1 - x0)
            bar = RoundedRectangle(corner_radius=0.08, width=bw, height=0.42,
                                   stroke_width=0, fill_color=col, fill_opacity=0.92)
            bar.move_to([x0 + bw / 2, y, 0])
            num = txt(f"{frac * 100:.0f}%", size=25, color=col, weight=BOLD,
                      font=MONO)
            num.move_to([4.45, y, 0])
            bars.add(VGroup(lab, bg, bar, num))
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.15) for b in bars],
                              lag_ratio=0.35, run_time=2.6))
        self.say("In 100-D, your “neighborhood” spans 98% of every feature.")
        note = txt("volume explodes with d — data gets sparse, neighbors get far",
                   size=26, color=YELLOW, weight=BOLD).move_to([0, -2.55, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.wait(1.8)
        self.finish(6)
        self.clear(head, sub, bars, note)

    # -- 07 curse: concentration ------------------------------------------------
    def concentration_scene(self):
        self.mark("07")
        head = header("CURSE OF DIMENSIONALITY · 2", "All distances look the same")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        sub = txt("nearest ÷ farthest distance  (simulation: 1,000 random points, 30 queries)",
                  size=25, color=MUTED)
        if sub.width > 12.2:
            sub.scale_to_fit_width(12.2)
        sub.move_to([0, 1.95, 0])
        self.play(FadeIn(sub), run_time=0.5)
        dims = [2, 10, 50, 100, 500]
        ratios = [concentration_ratio(d) for d in dims]
        x0, x1 = -3.9, 3.6
        # dashed reference at ratio = 1
        ref = DashedLine([x1, 1.45, 0], [x1, -1.75, 0], color=RED,
                         stroke_width=3, dash_length=0.12)
        ref_lab = txt("1.0 = equally far", size=22, color=RED, weight=BOLD,
                      font=MONO).move_to([4.85, 1.45, 0])
        self.play(FadeIn(ref), FadeIn(ref_lab), run_time=0.6)
        bars = VGroup()
        for j, (d, r) in enumerate(zip(dims, ratios)):
            y = 1.05 - j * 0.68
            lab = txt(f"d = {d}", size=24, color=MUTED, weight=BOLD, font=MONO)
            lab.move_to([-5.15, y, 0])
            bg = RoundedRectangle(corner_radius=0.08, width=x1 - x0, height=0.44,
                                  stroke_color=PANEL_EDGE, stroke_width=1.5,
                                  fill_color=BG, fill_opacity=1)
            bg.move_to([(x0 + x1) / 2, y, 0])
            col = GREEN if d == 2 else (YELLOW if d <= 50 else RED)
            bw = max(0.07, r * (x1 - x0))
            bar = RoundedRectangle(corner_radius=0.08, width=bw, height=0.44,
                                   stroke_width=0, fill_color=col, fill_opacity=0.92)
            bar.move_to([x0 + bw / 2, y, 0])
            num = txt(f"{r:.2f}", size=25, color=col, weight=BOLD, font=MONO)
            num.move_to([x0 + bw + 0.55, y, 0])
            bars.add(VGroup(lab, bg, bar, num))
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.15) for b in bars],
                              lag_ratio=0.4, run_time=2.8))
        self.say("0.02 in 2-D, 0.85 in 500-D: nearest ≈ farthest.")
        note = txt("distance contrast → 0, so “nearest” carries almost no signal",
                   size=26, color=YELLOW, weight=BOLD).move_to([0, -2.55, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.wait(1.8)
        self.finish(7)
        self.clear(head, sub, ref, ref_lab, bars, note)

    # -- 08 lazy learning / indexing --------------------------------------------
    def lazy_scene(self):
        self.mark("08")
        head = header("LAZY LEARNING", "Free training, expensive prediction")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("TRAIN", "just store the data\nno parameters learned", GREEN),
            ("PREDICT", "scan every point\nO(n · d) per query", RED),
            ("INDEX IT", "KD-tree (low d)\nANN: HNSW / IVF (high d)", BLUE),
        ]
        for j, (name, note, col) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.6).move_to([x, 0.75, 0])
            g = VGroup(txt(name, size=28, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            g.arrange(DOWN, buff=0.32).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Training is free: memorize the dataset, learn nothing.")
        self.wait(1.0)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        cost = chip("10M pts × 50 dims = 500M ops / query", RED, w=6.4, h=0.78,
                    size=27).move_to([0, -1.35, 0])
        self.play(FadeIn(cost, shift=UP * 0.12), run_time=0.6)
        self.say("Prediction pays: half a billion operations per query.")
        self.wait(1.0)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.say("KD-trees for low d; approximate search in production.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, cost, *cards)

    # -- 09 traps -----------------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAPS", "Where k-NN quietly fails")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        traps = [
            ("1 · TUNE k HONESTLY", "validation / cross-val,\nnot gut feel", ORANGE),
            ("2 · JUNK FEATURES", "irrelevant dims add\npure distance noise", BLUE),
            ("3 · CLASS SWAMPING", "majority floods the vote:\nweight by distance", RED),
        ]
        cards = []
        for j, (title, note, col) in enumerate(traps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.9).move_to([x, 0.55, 0])
            g = VGroup(txt(title, size=25, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.35).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Trap 1: tune k on validation, never by gut feel.")
        self.wait(1.8)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Trap 2: junk features are pure distance noise.")
        self.wait(1.8)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.say("Trap 3: majority class swamps the vote — weight it.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, *cards)

    # -- 10 recap -------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Neighbors vote — until locality dissolves")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("VOTE", "k nearest neighbors\nmajority (or weighted)", BLUE),
            ("SCALE + k", "scaling defines distance\nk defines smoothness", GREEN),
            ("CURSE", "high d: nearest ≈ farthest\nuse ANN / reduce dims", RED),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Vote, scale, tune k — and respect the curse.")
        self.wait(2.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("10M users, 50 ms budget — exact k-NN, ANN, or a trained model? Why?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: 10M users, 50 ms — exact, ANN, or trained?")
        end = txt("k-Nearest Neighbors & Curse of Dimensionality — 22 / 50",
                  size=24, color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
