"""
ML Interview 50, #26: PCA & Dimensionality Reduction.

Draft:  manim -qm ml26_pca.py PCAVideo
Final:  manim -qh --frame_rate 30 ml26_pca.py PCAVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: all numbers are computed in this file with numpy from original toy
data. The 2-D cloud is 72 points (seed 26) from a rotated Gaussian with
major/minor sds 1.6/0.45 at 32 degrees, offset from the origin so centering
is visible. Covariance, eigenvalues/vectors, explained-variance ratios,
projections and mean squared reconstruction error are computed from those
points. The 8-feature scree example is 400 points (seed 26) with latent sds
3.0, 2.2, 1.5, 0.9, 0.6, 0.4, 0.3, 0.2 mixed by a random orthogonal matrix;
its eigenvalues/ratios/cumulative ratios are computed, not typed in. The
class-separation trap is two original Gaussian classes (35+35, seed 5)
separated along the low-variance axis; its PC1 ratio is computed too.
"""
import math
import os

import numpy as np
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Rectangle,
    RoundedRectangle, Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments.
SEG = [12.66, 10.89, 11.83, 12.58, 13.67, 12.43, 12.58, 12.88, 11.81, 11.96]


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


# ---- toy data + actual PCA (numpy) ----------------------------------------
_rng = np.random.default_rng(26)
_th = np.deg2rad(32)
_R = np.array([[np.cos(_th), -np.sin(_th)], [np.sin(_th), np.cos(_th)]])
X = (_rng.normal(size=(72, 2)) * np.array([1.6, 0.45])) @ _R.T \
    + np.array([0.55, -0.35])
MEAN = X.mean(axis=0)
XC = X - MEAN
COV = np.cov(XC, rowvar=False)               # 1/(n-1) X^T X on centered X
_evals, _evecs = np.linalg.eigh(COV)
_order = np.argsort(_evals)[::-1]
EVALS = _evals[_order]                       # lambda1 >= lambda2
EVECS = _evecs[:, _order]                    # columns are PC directions
if EVECS[0, 0] < 0:
    EVECS[:, 0] *= -1
if EVECS[1, 1] < 0:
    EVECS[:, 1] *= -1
RATIO = EVALS / EVALS.sum()
SCORES = XC @ EVECS
RECON1 = SCORES[:, :1] @ EVECS[:, :1].T      # keep PC1 only
RECON_MSE = float(np.mean(np.sum((XC - RECON1) ** 2, axis=1)))

# 8-feature scree example
_rng8 = np.random.default_rng(26)
_sds = np.array([3.0, 2.2, 1.5, 0.9, 0.6, 0.4, 0.3, 0.2])
_Q, _ = np.linalg.qr(_rng8.normal(size=(8, 8)))
X8 = (_rng8.normal(size=(400, 8)) * _sds) @ _Q.T
X8C = X8 - X8.mean(axis=0)
EVALS8 = np.linalg.eigvalsh(np.cov(X8C, rowvar=False))[::-1]
RATIO8 = EVALS8 / EVALS8.sum()
CUM8 = np.cumsum(RATIO8)

# class-separation trap: classes split along the low-variance axis
_rngt = np.random.default_rng(5)
CLS_A = np.column_stack([_rngt.normal(0, 1.8, 35), _rngt.normal(-0.75, 0.28, 35)])
CLS_B = np.column_stack([_rngt.normal(0, 1.8, 35), _rngt.normal(0.75, 0.28, 35)])
XT = np.vstack([CLS_A, CLS_B])
XTC = XT - XT.mean(axis=0)
_et, _vt = np.linalg.eigh(np.cov(XTC, rowvar=False))
_ot = np.argsort(_et)[::-1]
EVALS_T = _et[_ot]
EVEC_T = _vt[:, _ot]
if EVEC_T[0, 0] < 0:
    EVEC_T[:, 0] *= -1
RATIO_T = EVALS_T / EVALS_T.sum()
PROJ_T = XTC @ EVEC_T[:, 0]                  # 1-D scores on PC1


def mapper(cx, cy, scale):
    return lambda p: [cx + scale * float(p[0]), cy + scale * float(p[1]), 0]


def dots(pts, mp, radius=0.07, color=GREY):
    return VGroup(*[Dot(mp(p), radius=radius, color=color) for p in pts])


def axis_line(center, direction, half_len, color, width=5, dashed=False):
    d = np.array(direction, dtype=float)
    d = d / np.linalg.norm(d)
    a = [center[0] - half_len * d[0], center[1] - half_len * d[1], 0]
    b = [center[0] + half_len * d[0], center[1] + half_len * d[1], 0]
    if dashed:
        line = DashedLine(a, b, color=color, stroke_width=width, dash_length=0.12)
    else:
        line = Line(a, b, color=color, stroke_width=width)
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


class PCAVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.intuition_scene()   # 02 rotate axes
        self.center_scene()      # 03 center + standardize
        self.covariance_scene()  # 04 covariance matrix
        self.eigen_scene()       # 05 eigenvectors / eigenvalues
        self.project_scene()     # 06 projection + reconstruction error
        self.scree_scene()       # 07 explained variance, choose k
        self.trap_scene()        # 08 linear / interpretability / leakage
        self.class_scene()       # 09 variance != useful
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   UNSUPERVISED LEARNING", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("26.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("PCA & Dimensionality Reduction", size=48, weight=BOLD)
        if title.width > 10.6:
            title.scale_to_fit_width(10.6)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.35, 0])
        hook = txt("1,000 features — but how many real directions of variation?",
                   size=31, color=MUTED).move_to([0, 1.62, 0])
        mp = mapper(-3.1, -0.85, 0.62)
        grey = dots(XC, mp, radius=0.07)
        center = mp([0, 0])
        pc1 = axis_line(center, EVECS[:, 0], 2.35, BLUE, width=6)
        pc2 = axis_line(center, EVECS[:, 1], 1.05, ORANGE, width=5)
        lab1 = txt("PC1", size=26, color=BLUE, weight=BOLD, font=MONO)
        lab1.move_to([center[0] + 2.35 * EVECS[0, 0] - 0.55,
                      center[1] + 2.35 * EVECS[1, 0] + 0.42, 0])
        c1 = chip("1,000 features", BLUE, w=3.1, h=0.72, size=29).move_to([3.3, 0.45, 0])
        c2 = chip("→ a few axes", ORANGE, w=3.1, h=0.72, size=29).move_to([3.3, -0.55, 0])
        sub = txt(f"PC1 alone: {RATIO[0]*100:.1f}% of variance here",
                  size=25, color=GREEN, weight=BOLD, font=MONO)
        sub.move_to([3.3, -1.55, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(grey), run_time=0.8)
        self.wait(1.2)
        self.play(Create(pc1), Create(pc2), FadeIn(lab1), run_time=1.2)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(sub), run_time=0.7)
        self.say("Keep most of the signal, in far fewer numbers.")
        self.wait(2.0)
        self.finish(1)
        self.clear(badge, row, hook, grey, pc1, pc2, lab1, c1, c2, sub)

    # -- 02 intuition: rotate axes ------------------------------------------
    def intuition_scene(self):
        self.mark("02")
        head = header("THE INTUITION", "Rotate the axes to match the cloud")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        mp = mapper(-3.3, -0.15, 0.62)
        center = mp([0, 0])
        cloud = dots(XC, mp, radius=0.07)
        xax = axis_line(center, [1, 0], 2.6, MUTED, width=3, dashed=True)
        yax = axis_line(center, [0, 1], 2.0, MUTED, width=3, dashed=True)
        xlab = txt("feature 1", size=22, color=MUTED, font=MONO).move_to([-0.95, -0.55, 0])
        ylab = txt("feature 2", size=22, color=MUTED, font=MONO).move_to([-3.85, 1.95, 0])
        self.play(FadeIn(lpan), FadeIn(cloud), FadeIn(xax), FadeIn(yax),
                  FadeIn(xlab), FadeIn(ylab), run_time=0.8)
        self.say("A stretched cloud: wide one way, thin across it.")
        self.wait(1.4)
        pc1 = axis_line(center, EVECS[:, 0], 2.6, BLUE, width=6)
        pc2 = axis_line(center, EVECS[:, 1], 2.0, ORANGE, width=5)
        lab1 = txt("PC1 · wide", size=25, color=BLUE, weight=BOLD, font=MONO)
        lab1.move_to([center[0] + 2.45 * EVECS[0, 0] - 0.35,
                      center[1] + 2.45 * EVECS[1, 0] + 0.42, 0])
        lab2 = txt("PC2 · thin", size=25, color=ORANGE, weight=BOLD, font=MONO)
        lab2.move_to([center[0] - 1.95 * EVECS[0, 1] - 1.05,
                      center[1] - 1.95 * EVECS[1, 1] - 0.15, 0])
        # axes actually rotate into the PC directions
        self.play(Transform(xax, pc1), Transform(yax, pc2),
                  FadeOut(xlab), FadeOut(ylab), run_time=1.8)
        self.play(FadeIn(lab1), FadeIn(lab2), run_time=0.6)
        self.say("PCA rotates your axes to match that shape.")
        notes = VGroup(
            txt("new axes = principal", size=27, color=BLUE, weight=BOLD, font=MONO),
            txt("components (PCs)", size=27, color=BLUE, weight=BOLD, font=MONO),
            txt("each PC is a weighted mix\nof the original features", size=24, color=MUTED),
            txt("ordered: PC1 varies most,\nthen PC2, then PC3 …", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([3.55, -0.1, 0])
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.wait(2.0)
        self.finish(2)
        self.clear(head, lpan, cloud, xax, yax, lab1, lab2, notes)

    # -- 03 center + standardize ---------------------------------------------
    def center_scene(self):
        self.mark("03")
        head = header("STEP 1 · PREPARE", "Center first, then mind the units")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        mp = mapper(-3.3, -0.15, 0.62)
        origin = mp([0, 0])
        xax = axis_line(origin, [1, 0], 2.7, PANEL_EDGE, width=3)
        yax = axis_line(origin, [0, 1], 2.05, PANEL_EDGE, width=3)
        olab = txt("origin (0, 0)", size=22, color=MUTED, font=MONO)
        olab.move_to([origin[0] + 1.35, origin[1] - 0.85, 0])
        raw = dots(X, mp, radius=0.07, color=ORANGE)
        mean_pos = mp(MEAN)
        mean_mark = VGroup(
            Line([mean_pos[0] - 0.16, mean_pos[1], 0],
                 [mean_pos[0] + 0.16, mean_pos[1], 0], color=YELLOW, stroke_width=5),
            Line([mean_pos[0], mean_pos[1] - 0.16, 0],
                 [mean_pos[0], mean_pos[1] + 0.16, 0], color=YELLOW, stroke_width=5),
        )
        mean_lab = txt(f"mean = ({MEAN[0]:.2f}, {MEAN[1]:.2f})", size=23,
                       color=YELLOW, weight=BOLD, font=MONO)
        mean_lab.move_to([mean_pos[0] + 0.35, mean_pos[1] + 0.72, 0])
        self.play(FadeIn(lpan), FadeIn(xax), FadeIn(yax), FadeIn(olab),
                  FadeIn(raw), FadeIn(mean_mark), FadeIn(mean_lab), run_time=0.8)
        self.say("Subtract the mean: the cloud moves to the origin.")
        self.wait(1.2)
        centered = dots(XC, mp, radius=0.07, color=BLUE)
        arrow = Arrow(mean_pos, origin, color=YELLOW, stroke_width=5, buff=0.18,
                      max_tip_length_to_length_ratio=0.18)
        self.play(Create(arrow), run_time=0.7)
        self.play(Transform(raw, centered),
                  mean_mark.animate.move_to(origin),
                  FadeOut(mean_lab), run_time=1.5)
        formula = VGroup(
            txt("x_centered = x − mean", size=29, color=YELLOW, weight=BOLD, font=MONO),
            txt("z = (x − mean) / sd", size=29, color=GREEN, weight=BOLD, font=MONO),
            txt("standardize when units differ:", size=24, color=MUTED),
            txt("income in dollars would\ncrush age in years", size=24, color=RED),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.55, 0.35, 0])
        self.play(FadeIn(formula, shift=UP * 0.12), run_time=0.8)
        self.say("Different units? Standardize, or big numbers hijack PC1.")
        self.wait(2.0)
        self.finish(3)
        self.clear(head, lpan, xax, yax, olab, raw, mean_mark, arrow, formula)

    # -- 04 covariance ---------------------------------------------------------
    def covariance_scene(self):
        self.mark("04")
        head = header("STEP 2 · COVARIANCE", "One matrix holds the whole geometry")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("Σ  =  (1 / (n−1)) · XᵀX      (X already centered)",
                      size=36, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.62, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("Covariance: how each feature varies, and co-varies.")
        # 2x2 matrix with computed entries
        cells = VGroup()
        vals = [[COV[0, 0], COV[0, 1]], [COV[1, 0], COV[1, 1]]]
        for i in range(2):
            for j in range(2):
                diag = (i == j)
                col = BLUE if diag else ORANGE
                box = RoundedRectangle(
                    corner_radius=0.12, width=1.85, height=1.05,
                    stroke_color=col, stroke_width=3,
                    fill_color=col, fill_opacity=0.15)
                box.move_to([-4.55 + j * 2.05, 0.35 - i * 1.25, 0])
                lab = txt(f"{vals[i][j]:.2f}", size=34, weight=BOLD, font=MONO)
                lab.move_to(box.get_center())
                cells.add(VGroup(box, lab))
        sig = txt("Σ =", size=38, weight=BOLD, font=MONO).move_to([-6.05, -0.28, 0])
        notes = VGroup(
            txt("diagonal = variances", size=27, color=BLUE, weight=BOLD, font=MONO),
            txt(f"var(feature 1) = {COV[0,0]:.2f}\nvar(feature 2) = {COV[1,1]:.2f}",
                size=24, color=MUTED, font=MONO),
            txt("off-diagonal = move together", size=27, color=ORANGE,
                weight=BOLD, font=MONO),
            txt(f"cov = {COV[0,1]:.2f} > 0: both rise\ntogether — that tilt is PC1",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([2.9, -0.35, 0])
        self.play(FadeIn(sig), LaggedStart(*[FadeIn(c, scale=0.85) for c in cells],
                                           lag_ratio=0.2, run_time=1.2))
        self.play(FadeIn(notes, shift=UP * 0.12), run_time=0.8)
        self.say("Positive covariance is exactly the cloud's diagonal tilt.")
        self.wait(2.2)
        self.finish(4)
        self.clear(head, formula, sig, cells, notes)

    # -- 05 eigendecomposition --------------------------------------------------
    def eigen_scene(self):
        self.mark("05")
        head = header("STEP 3 · DIAGONALIZE", "Eigenvectors are the new axes")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        mp = mapper(-3.3, -0.15, 0.62)
        center = mp([0, 0])
        cloud = dots(XC, mp, radius=0.065)
        self.play(FadeIn(lpan), FadeIn(cloud), run_time=0.7)
        # arrow lengths proportional to sqrt(eigenvalue) = sd along PC
        a1 = Arrow(center,
                   [center[0] + 0.62 * math.sqrt(EVALS[0]) * EVECS[0, 0] * 2.1,
                    center[1] + 0.62 * math.sqrt(EVALS[0]) * EVECS[1, 0] * 2.1, 0],
                   color=BLUE, stroke_width=7, buff=0,
                   max_tip_length_to_length_ratio=0.14)
        a2 = Arrow(center,
                   [center[0] + 0.62 * math.sqrt(EVALS[1]) * EVECS[0, 1] * 2.1,
                    center[1] + 0.62 * math.sqrt(EVALS[1]) * EVECS[1, 1] * 2.1, 0],
                   color=ORANGE, stroke_width=7, buff=0,
                   max_tip_length_to_length_ratio=0.3)
        lab1 = txt("v₁ = PC1", size=26, color=BLUE, weight=BOLD, font=MONO)
        lab1.move_to([a1.get_end()[0] + 0.15, a1.get_end()[1] + 0.38, 0])
        lab2 = txt("v₂ = PC2", size=26, color=ORANGE, weight=BOLD, font=MONO)
        lab2.move_to([a2.get_end()[0] - 1.0, a2.get_end()[1] + 0.3, 0])
        self.play(Create(a1), FadeIn(lab1), run_time=1.0)
        self.say("PC1: the direction of maximum variance.")
        self.play(Create(a2), FadeIn(lab2), run_time=0.9)
        self.say("PC2 is orthogonal — perpendicular, by construction.")
        right = VGroup(
            txt("Σ v = λ v", size=38, color=YELLOW, weight=BOLD, font=MONO),
            txt("v = direction (eigenvector)", size=24, color=MUTED),
            txt("λ = variance along v (eigenvalue)", size=24, color=MUTED),
        ).arrange(DOWN, buff=0.3).move_to([3.55, 1.05, 0])
        chip1 = chip(f"λ₁ = {EVALS[0]:.2f}  ({RATIO[0]*100:.1f}%)", BLUE,
                     w=4.3, h=0.72, size=28).move_to([3.55, -0.55, 0])
        chip2 = chip(f"λ₂ = {EVALS[1]:.2f}  ({RATIO[1]*100:.1f}%)", ORANGE,
                     w=4.3, h=0.72, size=28).move_to([3.55, -1.5, 0])
        note = txt("in practice: SVD of X,\nsame directions, stabler",
                   size=23, color=MUTED).move_to([3.55, -2.25, 0])
        self.play(FadeIn(right, shift=UP * 0.12), FadeIn(chip1), FadeIn(chip2),
                  FadeIn(note), run_time=0.9)
        self.wait(2.0)
        self.finish(5)
        self.clear(head, lpan, cloud, a1, a2, lab1, lab2, right, chip1, chip2, note)

    # -- 06 projection ------------------------------------------------------------
    def project_scene(self):
        self.mark("06")
        head = header("STEP 4 · PROJECT", "Drop each point onto the PC1 line")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        mp = mapper(-3.3, -0.15, 0.62)
        center = mp([0, 0])
        cloud = dots(XC, mp, radius=0.07, color=BLUE)
        pc1 = axis_line(center, EVECS[:, 0], 2.65, BLUE, width=5)
        lab1 = txt("PC1 line", size=25, color=BLUE, weight=BOLD, font=MONO)
        lab1.move_to([center[0] + 2.5 * EVECS[0, 0] - 0.5,
                      center[1] + 2.5 * EVECS[1, 0] + 0.45, 0])
        self.play(FadeIn(lpan), FadeIn(cloud), Create(pc1), FadeIn(lab1), run_time=0.9)
        self.say("Score = dot product with the PC1 direction.")
        drops = VGroup()
        for p, r in zip(XC, RECON1):
            d = DashedLine(mp(p), mp(r), color=ORANGE, stroke_width=1.6,
                           dash_length=0.07)
            d.set_stroke(opacity=0.55)
            drops.add(d)
        self.play(LaggedStart(*[Create(d) for d in drops], lag_ratio=0.04,
                              run_time=1.3))
        projected = dots(RECON1, mp, radius=0.07, color=GREEN)
        self.play(Transform(cloud, projected), run_time=1.6)
        self.say("Dashed pieces: the variance we chose to discard.")
        right = VGroup(
            txt("score₁ = v₁ᵀ x_centered", size=30, color=YELLOW,
                weight=BOLD, font=MONO),
            txt("2 numbers per point\n→ 1 number per point", size=25, color=MUTED),
        ).arrange(DOWN, buff=0.34).move_to([3.55, 0.95, 0])
        err = chip(f"recon. MSE = {RECON_MSE:.2f}", GREEN, w=4.2, h=0.72, size=28)
        err.move_to([3.55, -0.55, 0])
        note = txt(f"≈ λ₂ = {EVALS[1]:.2f}: the discarded\nvariance, exactly as promised",
                   size=24, color=MUTED).move_to([3.55, -1.6, 0])
        self.play(FadeIn(right, shift=UP * 0.12), FadeIn(err), FadeIn(note),
                  run_time=0.8)
        self.wait(2.0)
        self.finish(6)
        self.clear(head, lpan, cloud, pc1, lab1, drops, right, err, note)

    # -- 07 explained variance / scree ----------------------------------------------
    def scree_scene(self):
        self.mark("07")
        head = header("HOW MANY COMPONENTS?", "Explained variance: bars, then cumulative")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("explained variance ratio  =  λᵢ / Σ λ",
                      size=34, color=YELLOW, weight=BOLD, font=MONO)
        formula.move_to([0, 1.68, 0])
        self.play(Write(formula), run_time=1.0)
        self.say("Each eigenvalue, divided by the total variance.")
        # bars for the 8-feature example
        ox, oy, bw, gap, maxh = -6.05, -2.15, 0.66, 0.27, 2.9
        scale_h = maxh / RATIO8[0]
        axes = VGroup(
            Line([ox - 0.35, oy, 0], [ox + 8 * (bw + gap), oy, 0],
                 color=PANEL_EDGE, stroke_width=3),
            txt("8 features → components", size=22, color=MUTED, font=MONO)
            .move_to([ox + 3.3, oy - 0.62, 0]),
        )
        bars, blabs = [], VGroup()
        for i in range(8):
            h = max(RATIO8[i] * scale_h, 0.06)
            col = GREEN if i < 4 else GREY
            bar = Rectangle(width=bw, height=h, stroke_color=col, stroke_width=2,
                            fill_color=col, fill_opacity=0.75)
            bar.move_to([ox + i * (bw + gap) + bw / 2, oy + h / 2, 0])
            bars.append(bar)
            blabs.add(txt(f"PC{i+1}", size=19, color=MUTED, font=MONO)
                      .move_to([ox + i * (bw + gap) + bw / 2, oy - 0.3, 0]))
            if i < 4:
                blabs.add(txt(f"{RATIO8[i]*100:.0f}%", size=21, color=col,
                              weight=BOLD, font=MONO)
                          .move_to([ox + i * (bw + gap) + bw / 2, oy + h + 0.26, 0]))
        self.play(FadeIn(axes), FadeIn(blabs), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.25) for b in bars],
                              lag_ratio=0.14, run_time=1.6))
        self.say("Bars shrink fast: later components add little.")
        # cumulative markers on a 0-100% scale mapped to bar area height
        cum_pts = [[ox + i * (bw + gap) + bw / 2, oy + CUM8[i] * maxh * 0.92, 0]
                   for i in range(8)]
        cum_line = VMobject()
        cum_line.set_points_as_corners(cum_pts)
        cum_line.set_stroke(color=YELLOW, width=4)
        cum_dots = VGroup(*[Dot(p, radius=0.075, color=YELLOW) for p in cum_pts])
        y95 = oy + 0.95 * maxh * 0.92
        line95 = DashedLine([ox - 0.35, y95, 0], [ox + 8 * (bw + gap), y95, 0],
                            color=RED, stroke_width=3, dash_length=0.12)
        lab95 = txt("95% target", size=22, color=RED, weight=BOLD, font=MONO)
        lab95.move_to([ox + 0.75, y95 + 0.32, 0])
        self.play(Create(cum_line), FadeIn(cum_dots), Create(line95),
                  FadeIn(lab95), run_time=1.2)
        verdict = VGroup(
            txt(f"3 PCs: {CUM8[2]*100:.1f}%", size=27, color=ORANGE,
                weight=BOLD, font=MONO),
            txt(f"4 PCs: {CUM8[3]*100:.1f}%  ✓", size=29, color=GREEN,
                weight=BOLD, font=MONO),
            txt("keep 4 of 8 — then verify\non the downstream task", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([4.45, 0.35, 0])
        self.play(FadeIn(verdict, shift=UP * 0.12), run_time=0.8)
        self.say("Four components pass ninety-five percent here.")
        self.wait(1.8)
        self.finish(7)
        self.clear(head, formula, axes, blabs, cum_line, cum_dots, line95,
                   lab95, verdict, *bars)

    # -- 08 traps ---------------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE TRAPS", "Linear, mixed, and leak-prone")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("1 · LINEAR ONLY", "curved structure gets\nflattened; a ring or\nmoon needs kernel PCA\nor an autoencoder", ORANGE),
            ("2 · MIXED MEANING", "each PC blends all\nfeatures, so 'PC1 went\nup' rarely explains\nanything by itself", BLUE),
            ("3 · FIT ON TRAIN ONLY", "fit PCA inside the\npipeline on training\ndata, or test data\nleaks into the axes", RED),
        ]
        for j, (title, note, col) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 3.3).move_to([x, 0.3, 0])
            g = VGroup(txt(title, size=25, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.35).move_to([x, 0.62 if j == 0 else 0.3, 0])
            cards.append(VGroup(card, g))
        # mini ring inside card 1, below its text
        ring_c = [-4.15, -1.02, 0]
        ring = VGroup(*[Dot([ring_c[0] + 0.55 * math.cos(a),
                             ring_c[1] + 0.4 * math.sin(a), 0],
                            radius=0.055, color=ORANGE)
                        for a in np.linspace(0, 2 * math.pi, 26, endpoint=False)])
        flat = axis_line(ring_c, [1, 0], 0.75, RED, width=4, dashed=True)
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.play(FadeIn(ring), Create(flat), run_time=0.8)
        self.say("Trap one: PCA is linear; curves get flattened.")
        self.wait(1.2)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Trap two: components mix features; meaning gets murky.")
        self.wait(1.2)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.say("Trap three: fit on training data only — no leakage.")
        self.wait(1.8)
        self.finish(8)
        self.clear(head, ring, flat, *cards)

    # -- 09 variance != useful -----------------------------------------------------------
    def class_scene(self):
        self.mark("09")
        head = header("VARIANCE ≠ USEFUL", "The separating direction can be discarded")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(6.1, 4.7).move_to([-3.3, -0.1, 0])
        mp = mapper(-3.3, 0.15, 0.62)
        da = dots(CLS_A - XT.mean(axis=0), mp, radius=0.07, color=BLUE)
        db = dots(CLS_B - XT.mean(axis=0), mp, radius=0.07, color=ORANGE)
        center = mp([0, 0])
        pc1 = axis_line(center, EVEC_T[:, 0], 2.65, YELLOW, width=5)
        lab = txt(f"PC1 ({RATIO_T[0]*100:.0f}% of variance)", size=24,
                  color=YELLOW, weight=BOLD, font=MONO)
        lab.move_to([-3.3, 1.95, 0])
        self.play(FadeIn(lpan), FadeIn(da), FadeIn(db), run_time=0.8)
        self.say("Two classes, cleanly separated — vertically.")
        self.wait(1.2)
        self.play(Create(pc1), FadeIn(lab), run_time=1.0)
        self.say("But PC1 runs horizontally, along the big spread.")
        # collapse onto a 1-D strip at the bottom of the panel
        strip_y = -1.78
        pa = VGroup(*[Dot([-3.3 + 0.62 * s, strip_y, 0], radius=0.07, color=BLUE)
                      for s in PROJ_T[:35]])
        pb = VGroup(*[Dot([-3.3 + 0.62 * s, strip_y, 0], radius=0.07, color=ORANGE)
                      for s in PROJ_T[35:]])
        strip = Line([-6.0, strip_y, 0], [-0.6, strip_y, 0],
                     color=PANEL_EDGE, stroke_width=3)
        strip_lab = txt("keep PC1 only → classes overlap", size=23, color=RED,
                        weight=BOLD, font=MONO).move_to([-3.3, strip_y - 0.42, 0])
        self.play(FadeIn(strip), Transform(da, pa), Transform(db, pb),
                  run_time=1.8)
        self.play(FadeIn(strip_lab), run_time=0.6)
        side = VGroup(
            txt("PCA never sees labels", size=27, color=RED, weight=BOLD, font=MONO),
            txt("it keeps variance,\nnot class separation", size=24, color=MUTED),
            txt("need separation?\ntry LDA, or supervise\nthe reduction", size=24, color=GREEN),
        ).arrange(DOWN, buff=0.36, aligned_edge=LEFT).move_to([3.55, -0.1, 0])
        self.play(FadeIn(side, shift=UP * 0.12), run_time=0.8)
        self.say("High variance is not the same as useful.")
        self.wait(1.8)
        self.finish(9)
        self.clear(head, lpan, da, db, pc1, lab, strip, strip_lab, side)

    # -- 10 recap ---------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Center, diagonalize, project")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("CENTER + SCALE", "subtract the mean;\nstandardize mixed units", BLUE),
            ("DIAGONALIZE Σ", "eigenvectors = axes,\neigenvalues = variance", ORANGE),
            ("PROJECT + CHECK", "keep top PCs;\nverify downstream", GREEN),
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
        self.say("Center, scale, diagonalize, project onto top eigenvectors.")
        self.wait(1.6)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt(f"First 3 PCs explain {CUM8[2]*100:.0f}%. How do you decide if that is enough?",
                size=28, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: ninety-one percent — is that enough? How decide?")
        end = txt("PCA & Dimensionality Reduction — 26 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
