"""
ML Interview 50, #31: Momentum, Adam & Adaptive Optimizers.

Draft:  manim -qm ml31_optimizers_adam.py OptimizersVideo
Final:  manim -qh --frame_rate 30 ml31_optimizers_adam.py OptimizersVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: everything is simulated in this file on the ill-conditioned
quadratic f(x,y) = 0.5*(x^2 + 50*y^2) (condition number 50), start (3, 1),
gradient (x, 50y). Plain GD uses alpha=0.035, heavy-ball momentum
v <- 0.9*v + grad, theta <- theta - 0.01*v, Adam uses alpha=0.2,
beta1=0.9, beta2=0.999, eps=1e-8 with bias correction -- each step size
tuned for this toy. "Steps to target" = first step with |x|<0.1 and
|y|<0.05: GD 96, momentum 23, Adam 18 (computed below, asserted).
Contours are exact level sets of f; the y axis is stretched for display.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, Dot, Ellipse,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, MoveAlongPath,
    Rectangle, RoundedRectangle, Scene, Text, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s (updated after synthesis).
SEG = [11.81, 12.11, 11.17, 11.38, 11.38, 11.94, 14.05, 10.04, 13.09, 12.96]

# ---- simulation ------------------------------------------------------------
K = 50.0
START = (3.0, 1.0)


def grad(p):
    return (p[0], K * p[1])


def run_gd(alpha=0.035, n=140):
    p, traj = START, [START]
    for _ in range(n):
        g = grad(p)
        p = (p[0] - alpha * g[0], p[1] - alpha * g[1])
        traj.append(p)
    return traj


def run_momentum(alpha=0.01, beta=0.9, n=60):
    p, v, traj = START, (0.0, 0.0), [START]
    for _ in range(n):
        g = grad(p)
        v = (beta * v[0] + g[0], beta * v[1] + g[1])
        p = (p[0] - alpha * v[0], p[1] - alpha * v[1])
        traj.append(p)
    return traj


def run_adam(alpha=0.2, b1=0.9, b2=0.999, eps=1e-8, n=40):
    p, m, v, traj = START, (0.0, 0.0), (0.0, 0.0), [START]
    for t in range(1, n + 1):
        g = grad(p)
        m = (b1 * m[0] + (1 - b1) * g[0], b1 * m[1] + (1 - b1) * g[1])
        v = (b2 * v[0] + (1 - b2) * g[0] ** 2,
             b2 * v[1] + (1 - b2) * g[1] ** 2)
        mh = (m[0] / (1 - b1 ** t), m[1] / (1 - b1 ** t))
        vh = (v[0] / (1 - b2 ** t), v[1] / (1 - b2 ** t))
        p = (p[0] - alpha * mh[0] / (math.sqrt(vh[0]) + eps),
             p[1] - alpha * mh[1] / (math.sqrt(vh[1]) + eps))
        traj.append(p)
    return traj


def steps_to_target(traj):
    for i, (x, y) in enumerate(traj):
        if abs(x) < 0.1 and abs(y) < 0.05:
            return i
    return None


GD, MOM, ADAM = run_gd(), run_momentum(), run_adam()
S_GD, S_MOM, S_ADAM = (steps_to_target(t) for t in (GD, MOM, ADAM))
assert (S_GD, S_MOM, S_ADAM) == (96, 23, 18), (S_GD, S_MOM, S_ADAM)


# ---- helpers ---------------------------------------------------------------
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


def chip(value, color, w=2.6, h=0.66, size=27):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.12:
        lab.scale_to_fit_width(w - 0.12)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


class Ravine:
    """Exact contours of f=.5(x^2+50y^2); y axis stretched for display."""

    def __init__(self, cx, cy, sx=0.92, sy=1.45):
        self.cx, self.cy, self.sx, self.sy = cx, cy, sx, sy

    def mp(self, p):
        return [self.cx + self.sx * p[0], self.cy + self.sy * p[1], 0]

    def contours(self, levels=(0.25, 1.0, 2.5, 6.0, 12.0, 22.0, 29.5)):
        g = VGroup()
        for c in levels:
            rx, ry = math.sqrt(2 * c), math.sqrt(2 * c / K)
            e = Ellipse(width=2 * rx * self.sx, height=2 * ry * self.sy,
                        color=BLUE, stroke_width=2)
            e.set_stroke(opacity=0.4).move_to([self.cx, self.cy, 0])
            g.add(e)
        g.add(Dot(self.mp((0, 0)), radius=0.07, color=GREEN))
        g.add(txt("optimum", size=20, color=GREEN, font=MONO)
              .move_to([self.cx + 0.75, self.cy - 0.32, 0]))
        g.add(Dot(self.mp(START), radius=0.09, color=YELLOW))
        g.add(txt("start (3, 1)", size=20, color=YELLOW, font=MONO)
              .move_to([self.cx + self.sx * 3 - 0.55,
                        self.cy + self.sy * 1 + 0.35, 0]))
        return g

    def path(self, traj, color, width=5, upto=None):
        pts = [self.mp(p) for p in traj[:upto]]
        vm = VMobject()
        vm.set_points_as_corners(pts)
        vm.set_stroke(color=color, width=width)
        return vm

    def dots(self, traj, color, upto=None, r=0.05):
        return VGroup(*[Dot(self.mp(p), radius=r, color=color)
                        for p in traj[:upto]])

    def target_box(self):
        b = Rectangle(width=0.2 * self.sx, height=0.1 * self.sy,
                      color=GREEN, stroke_width=3)
        b.move_to([self.cx, self.cy, 0])
        return b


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


class OptimizersVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()      # 01
        self.gd_scene()         # 02
        self.momentum_scene()   # 03
        self.race1_scene()      # 04
        self.adam_idea_scene()  # 05
        self.adam_formula_scene()  # 06
        self.adam_update_scene()   # 07
        self.race2_scene()      # 08
        self.trap_scene()       # 09
        self.recap_scene()      # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   TRAINING & OPTIMIZATION", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("31.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Momentum, Adam & Adaptive Optimizers", size=46,
                    weight=BOLD)
        if title.width > 11.2:
            title.scale_to_fit_width(11.2)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("Gradient descent bounces wall to wall — who rolls through?",
                   size=30, color=MUTED).move_to([0, 1.62, 0])
        rv = Ravine(-3.2, -0.95, sx=0.78, sy=1.3)
        cont = rv.contours()
        gd_path = rv.path(GD, RED, width=4, upto=40)
        chips = VGroup(
            chip("GD: zigzag", RED, w=3.1, size=27),
            chip("momentum: rolls", ORANGE, w=3.6, size=27),
            chip("Adam: per-parameter α", GREEN, w=4.3, size=27),
        ).arrange(DOWN, buff=0.35).move_to([3.45, -0.55, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(cont), run_time=0.8)
        self.say("A narrow valley: gradient descent bounces wall to wall.")
        self.play(Create(gd_path), run_time=2.2)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.3, run_time=1.2))
        self.say("Momentum rolls through; Adam scales every parameter.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, cont, gd_path, chips)

    # -- 02 plain GD in the ravine -------------------------------------------
    def gd_scene(self):
        self.mark("02")
        head = header("THE RAVINE", "One step size, capped by the steep direction")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.3, 4.7).move_to([-2.55, -0.1, 0])
        rv = Ravine(-2.85, -0.15, sx=0.95, sy=1.5)
        cont = rv.contours()
        side = VGroup(
            txt("f(x, y) = ½(x² + 50y²)", size=29, color=YELLOW,
                weight=BOLD, font=MONO),
            txt("∇f = (x, 50y)   curvature ratio 50 : 1", size=24,
                color=MUTED, font=MONO),
            txt("θ ← θ − α∇f ,   α = 0.035", size=28, color=BLUE,
                weight=BOLD, font=MONO),
            txt("α must stay < 2/50 = 0.04\nor y explodes", size=24, color=RED),
            txt("y flips sign every step:\n1 → −0.75 → 0.56 → −0.42 …", size=24,
                color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([4.15, 0.35, 0])
        if side.width > 4.3:
            side.scale_to_fit_width(4.3)
        note = txt("y axis stretched for display", size=20, color=MUTED,
                   font=MONO).move_to([-2.55, -2.15, 0])
        self.play(FadeIn(lpan), FadeIn(cont), FadeIn(note), run_time=0.7)
        self.say("Gentle along x, fifty times steeper across y.")
        path = rv.path(GD, RED, upto=31)
        ball = Dot(rv.mp(START), radius=0.1, color=RED)
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.8)
        self.say("One shared α, capped by the steep direction.")
        self.play(Create(path), MoveAlongPath(ball, path), run_time=3.2)
        self.say("So it zigzags across, and inches along the valley.")
        c = chip(f"GD: {S_GD} steps to target", RED, w=4.1, size=26)
        c.move_to([4.15, -1.95, 0])
        self.play(FadeIn(c, shift=UP * 0.12), run_time=0.6)
        self.wait(1.4)
        self.finish(2)
        self.clear(head, lpan, cont, note, side, path, ball, c)

    # -- 03 momentum ----------------------------------------------------------
    def momentum_scene(self):
        self.mark("03")
        head = header("MOMENTUM", "Keep a velocity, like a heavy ball")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = VGroup(
            txt("v ← β·v + ∇f(θ)", size=40, color=ORANGE, weight=BOLD,
                font=MONO),
            txt("θ ← θ − α·v        β = 0.9 ,  α = 0.01", size=34,
                color=YELLOW, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.3).move_to([0, 1.45, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("Velocity: ninety percent of the old, plus the gradient.")
        lpan = panel(7.3, 3.1).move_to([-2.55, -1.15, 0])
        rv = Ravine(-2.85, -1.15, sx=0.95, sy=1.05)
        cont = rv.contours(levels=(1.0, 6.0, 22.0, 29.5))
        notes = VGroup(
            txt("β = 0.9 ⇒ memory of ~10 steps", size=25, color=ORANGE,
                weight=BOLD, font=MONO),
            txt("consistent gradients\nbuild up speed", size=24, color=MUTED),
            txt("flipping gradients\ncancel out", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([4.15, -1.0, 0])
        self.play(FadeIn(lpan), FadeIn(cont), run_time=0.7)
        path = rv.path(MOM, ORANGE, upto=S_MOM + 1)
        ball = Dot(rv.mp(START), radius=0.11, color=ORANGE)
        self.play(FadeIn(ball, scale=0.6), run_time=0.4)
        self.say("Parameters move along the velocity, building speed.")
        self.play(Create(path), MoveAlongPath(ball, path), run_time=3.0)
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.say("A heavy ball rolling downhill through the ravine.")
        self.wait(1.4)
        self.finish(3)
        self.clear(head, formula, lpan, cont, path, ball, notes)

    # -- 04 race GD vs momentum ------------------------------------------------
    def race1_scene(self):
        self.mark("04")
        head = header("THE RACE, PART 1", "Zigzags cancel, progress accumulates")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.3, 4.7).move_to([-2.55, -0.1, 0])
        rv = Ravine(-2.85, -0.15, sx=0.95, sy=1.5)
        cont = rv.contours()
        box = rv.target_box()
        blab = txt("target |x|<0.1, |y|<0.05", size=20, color=GREEN,
                   font=MONO).move_to([-2.85, -2.15, 0])
        self.play(FadeIn(lpan), FadeIn(cont), FadeIn(box), FadeIn(blab),
                  run_time=0.7)
        self.say("Across the valley gradients flip; along it, they agree.")
        gd_path = rv.path(GD, RED, width=4, upto=S_GD + 1)
        mom_path = rv.path(MOM, ORANGE, width=5, upto=S_MOM + 1)
        self.play(Create(gd_path), run_time=2.6)
        c1 = chip(f"GD  {S_GD} steps", RED, w=3.4, size=28).move_to([4.15, 0.9, 0])
        self.play(FadeIn(c1, shift=UP * 0.12), run_time=0.5)
        self.play(Create(mom_path), run_time=2.2)
        c2 = chip(f"momentum  {S_MOM} steps", ORANGE, w=4.3, size=28)
        c2.move_to([4.15, -0.1, 0])
        sub = txt("same ravine, same start;\neach α tuned for this toy",
                  size=23, color=MUTED).move_to([4.15, -1.25, 0])
        self.play(FadeIn(c2, shift=UP * 0.12), FadeIn(sub), run_time=0.7)
        self.say("Ninety-six steps becomes twenty-three with momentum.")
        self.wait(1.6)
        self.finish(4)
        self.clear(head, lpan, cont, box, blab, gd_path, mom_path, c1, c2, sub)

    # -- 05 Adam idea ------------------------------------------------------------
    def adam_idea_scene(self):
        self.mark("05")
        head = header("ADAM = MOMENTUM + ADAPTIVE SCALING",
                      "Every parameter gets its own step size")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("m — MEAN GRADIENT", "running average of ∇f\n(the momentum part)\nfirst moment", ORANGE),
            ("v — MEAN SQUARED GRADIENT", "running average of (∇f)²\n(RMSprop part)\nsecond moment", PURPLE),
        ]
        for j, (title, note, col) in enumerate(specs):
            x = -3.25 + 6.5 * j
            card = panel(6.0, 2.5).move_to([x, 0.85, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            if g.width > 5.6:
                g.scale_to_fit_width(5.6)
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("Adam keeps a running average of gradients, like momentum.")
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("And of squared gradients: each parameter's typical size.")
        # gradient-size bars at the start point: gx=3, gy=50
        bars = VGroup()
        for j, (lab, val, col) in enumerate(
                [("|gₓ| = 3  at start", 3, BLUE), ("|g_y| = 50  at start", 50, RED)]):
            y = -1.15 - 0.75 * j
            w = 0.3 + val / 50 * 3.0
            bar = RoundedRectangle(corner_radius=0.08, width=w, height=0.42,
                                   stroke_color=col, stroke_width=2,
                                   fill_color=col, fill_opacity=0.55)
            bar.move_to([-5.6 + w / 2, y, 0])
            bars.add(bar, txt(lab, size=24, color=col, weight=BOLD, font=MONO)
                     .move_to([-5.6 + w + 1.35, y, 0]))
        note = txt("divide by √v: big-gradient directions shrink, small ones grow",
                   size=24, color=GREEN, weight=BOLD).move_to([0, -2.55, 0])
        self.play(FadeIn(bars, shift=RIGHT * 0.15), run_time=0.9)
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.7)
        self.say("Scale by typical size: steep shrinks, shallow grows.")
        self.wait(1.6)
        self.finish(5)
        self.clear(head, bars, note, *cards)

    # -- 06 Adam formulas + bias correction --------------------------------------
    def adam_formula_scene(self):
        self.mark("06")
        head = header("ADAM, FORMALLY", "Two moments, bias-corrected")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lines = VGroup(
            txt("m_t = β₁·m_(t−1) + (1−β₁)·g_t", size=36, color=ORANGE,
                weight=BOLD, font=MONO),
            txt("v_t = β₂·v_(t−1) + (1−β₂)·g_t²", size=36, color=PURPLE,
                weight=BOLD, font=MONO),
            txt("m̂_t = m_t / (1 − β₁ᵗ)      v̂_t = v_t / (1 − β₂ᵗ)",
                size=36, color=YELLOW, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.42).move_to([0, 0.95, 0])
        for ln in lines:
            if ln.width > 12.2:
                ln.scale_to_fit_width(12.2)
        self.play(Write(lines[0]), run_time=0.9)
        self.say("m tracks the mean gradient: the first moment.")
        self.play(Write(lines[1]), run_time=0.9)
        self.say("v tracks the mean squared gradient: the second.")
        self.play(Write(lines[2]), run_time=1.0)
        self.say("Both start at zero, so early averages are biased low.")
        cards = []
        specs = [
            ("at t = 1", "1−β₁ = 0.1\n1−β₂ = 0.001", YELLOW),
            ("without correction", "first step shrunk by\n√0.001 / 0.1 ≈ 0.32×", RED),
            ("with correction", "m̂₁ = g₁ ,  v̂₁ = g₁²\nfull-size first step ✓", GREEN),
        ]
        for j, (title, note, col) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 1.9).move_to([x, -1.55, 0])
            g = VGroup(txt(title, size=24, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED, font=MONO))
            g.arrange(DOWN, buff=0.25).move_to(card.get_center())
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.3, run_time=1.3))
        self.say("Dividing by one minus beta to the t fixes that bias.")
        self.wait(1.8)
        self.finish(6)
        self.clear(head, lines, *cards)

    # -- 07 Adam update + defaults ------------------------------------------------
    def adam_update_scene(self):
        self.mark("07")
        head = header("THE UPDATE", "Step = α · m̂ / (√v̂ + ε)")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("θ ← θ − α · m̂_t / (√v̂_t + ε)", size=44, color=GREEN,
                      weight=BOLD, font=MONO).move_to([0, 1.55, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("Step size times corrected m, over root corrected v.")
        defaults = VGroup(
            chip("β₁ = 0.9", ORANGE, w=2.9, size=28),
            chip("β₂ = 0.999", PURPLE, w=3.3, size=28),
            chip("ε = 1e−8", BLUE, w=2.9, size=28),
            chip("α ≈ 1e−3 typical", GREEN, w=4.0, size=28),
        ).arrange(RIGHT, buff=0.3).move_to([0, 0.45, 0])
        if defaults.width > 12.4:
            defaults.scale_to_fit_width(12.4)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in defaults],
                              lag_ratio=0.25, run_time=1.1))
        self.say("Defaults: beta one point nine, beta two point nine nine nine.")
        # first-step bars: grads 3 vs 50, steps both alpha=0.2 in our race
        rows = VGroup()
        for j, (lab, gw, sw, col) in enumerate([
                ("x: g=3 → step 0.20", 0.55, 2.6, BLUE),
                ("y: g=50 → step 0.20", 4.4, 2.6, RED)]):
            y = -0.85 - 0.85 * j
            gbar = RoundedRectangle(corner_radius=0.08, width=gw, height=0.4,
                                    stroke_color=GREY, stroke_width=2,
                                    fill_color=GREY, fill_opacity=0.5)
            gbar.move_to([-5.9 + gw / 2, y, 0])
            sbar = RoundedRectangle(corner_radius=0.08, width=sw, height=0.4,
                                    stroke_color=col, stroke_width=2,
                                    fill_color=col, fill_opacity=0.6)
            sbar.move_to([0.4 + sw / 2, y, 0])
            rows.add(gbar, sbar,
                     txt(lab, size=24, color=col, weight=BOLD, font=MONO)
                     .move_to([4.85, y, 0]))
        heads = VGroup(
            txt("gradient size", size=21, color=MUTED, font=MONO)
            .move_to([-4.6, -0.25, 0]),
            txt("Adam first step (α = 0.2 here)", size=21, color=MUTED,
                font=MONO).move_to([1.7, -0.25, 0]),
        )
        note = txt("first step ≈ α·sign(g): magnitude normalized away",
                   size=25, color=YELLOW, weight=BOLD).move_to([0, -2.6, 0])
        self.play(FadeIn(heads), FadeIn(rows, shift=RIGHT * 0.15), run_time=0.9)
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.say("Epsilon is ten to the minus eight, just for stability.")
        self.wait(1.8)
        self.finish(7)
        self.clear(head, formula, defaults, heads, rows, note)

    # -- 08 race all three ---------------------------------------------------------
    def race2_scene(self):
        self.mark("08")
        head = header("THE RACE, PART 2", "Adam: steep damped, shallow boosted")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.3, 4.7).move_to([-2.55, -0.1, 0])
        rv = Ravine(-2.85, -0.15, sx=0.95, sy=1.5)
        cont = rv.contours()
        box = rv.target_box()
        self.play(FadeIn(lpan), FadeIn(cont), FadeIn(box), run_time=0.7)
        gd_path = rv.path(GD, RED, width=3.5, upto=S_GD + 1)
        mom_path = rv.path(MOM, ORANGE, width=4, upto=S_MOM + 1)
        adam_path = rv.path(ADAM, GREEN, width=5.5, upto=S_ADAM + 1)
        gd_path.set_stroke(opacity=0.55); mom_path.set_stroke(opacity=0.7)
        self.play(Create(gd_path), Create(mom_path), run_time=1.6)
        self.say("Gradient descent and momentum, as before.")
        ball = Dot(rv.mp(START), radius=0.11, color=GREEN)
        self.play(FadeIn(ball, scale=0.6), run_time=0.4)
        self.play(Create(adam_path), MoveAlongPath(ball, adam_path),
                  run_time=2.8)
        chips = VGroup(
            chip(f"GD  {S_GD}", RED, w=2.6, size=28),
            chip(f"momentum  {S_MOM}", ORANGE, w=4.0, size=28),
            chip(f"Adam  {S_ADAM} steps ✓", GREEN, w=4.0, size=28),
        ).arrange(DOWN, buff=0.35).move_to([4.15, 0.75, 0])
        sub = txt("steps to |x|<0.1, |y|<0.05\neach α tuned; Adam α = 0.2",
                  size=23, color=MUTED).move_to([4.15, -1.35, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.3, run_time=1.1))
        self.play(FadeIn(sub), run_time=0.5)
        self.say("Adam: eighteen steps. Per-parameter scaling is the trick.")
        self.wait(1.8)
        self.finish(8)
        self.clear(head, lpan, cont, box, gd_path, mom_path, adam_path, ball,
                   chips, sub)

    # -- 09 traps -------------------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head = header("THE TRAPS", "Fast training ≠ best generalization")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("1 · GENERALIZATION", "Adam fits training loss\nfast, but tuned SGD +\nmomentum sometimes\nwins on test data", ORANGE),
            ("2 · WEIGHT DECAY", "L2 inside Adam is\nrescaled by √v̂ per\nparameter — decay\nbecomes uneven", PURPLE),
            ("3 · α STILL MATTERS", "defaults are a start,\nnot magic: tune α\n(and sometimes β₂)\nfor your problem", BLUE),
        ]
        for j, (title, note, col) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.0).move_to([x, 0.45, 0])
            g = VGroup(txt(title, size=24, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            g.arrange(DOWN, buff=0.32).move_to(card.get_center())
            if g.width > 3.55:
                g.scale_to_fit_width(3.55)
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("Faster training is not always better generalization.")
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("Weight decay inside Adam gets rescaled per parameter.")
        adamw = VGroup(
            txt("AdamW:  θ ← θ − α·λ·θ − α·m̂/(√v̂+ε)", size=30,
                color=GREEN, weight=BOLD, font=MONO),
            txt("decay decoupled from the gradient scaling", size=23,
                color=MUTED),
        ).arrange(DOWN, buff=0.18).move_to([0, -1.75, 0])
        if adamw.width > 12.2:
            adamw.scale_to_fit_width(12.2)
        self.play(FadeIn(adamw, shift=UP * 0.12), run_time=0.8)
        self.say("Adam W decouples decay from the adaptive scaling.")
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.8)
        self.wait(1.8)
        self.finish(9)
        self.clear(head, adamw, *cards)

    # -- 10 recap ---------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Average over time, normalize per parameter")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("MOMENTUM", "v ← βv + ∇f\nzigzags cancel,\nprogress builds", ORANGE),
            ("ADAM", "m and v moments,\nbias correction,\nα·m̂/(√v̂+ε)", GREEN),
            ("REMEMBER", "tune α; consider\nAdamW; SGD may\ngeneralize better", BLUE),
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
        self.say("Momentum averages; Adam also normalizes per parameter.")
        self.wait(2.0)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Most gradients are zero (sparse features) — why might Adam help?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: sparse features, mostly zero gradients. Why Adam?")
        end = txt("Momentum, Adam & Adaptive Optimizers — 31 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
