"""
ML Interview 50, #43: Recommendation Systems: Collaborative vs Content-Based.

Draft:  manim -ql ml43_recommenders.py RecommendersVideo
Final:  manim -qh --frame_rate 30 ml43_recommenders.py RecommendersVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: original invented users/movies. The 6x8 rating matrix, its density,
user-user and item-item cosine similarities (over co-rated entries only),
the item-item prediction, content profile (mean of Fay's loved items'
feature vectors) and candidate cosines, and the hybrid blend are computed
in this file with numpy. Schematic/illustrative only (flagged on screen):
latent factor values and biases in the factorization scene (the dot product
and total are computed from them), hybrid weights and Glass Orchestra's
collaborative score, popularity-loop shares, and position-bias click rates.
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

# SEG[i] = Kokoro segment duration - 0.2s; the 0.5s clear between scenes
# gives a ~0.3s breath between spoken segments. (Filled after synthesis.)
SEG = [11.32, 12.54, 13.52, 11.90, 12.96, 13.73, 12.00, 12.24, 11.96, 12.22]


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


# ---- original toy data + computed quantities (numpy) -----------------------
USERS = ["Ana", "Ben", "Cara", "Dev", "Eli", "Fay"]
ITEMS = ["Star\nHarbor", "Velvet\nComet", "Clockwork\nGarden", "Silent\nReef",
         "Midnight\nBakery", "Iron\nMeadow", "Glass\nOrchestra", "Paper\nLanterns"]
NAN = np.nan
R = np.array([
    [5, 5, NAN, 1, NAN, NAN, NAN, NAN],      # Ana
    [5, 4, NAN, 2, NAN, NAN, NAN, NAN],      # Ben
    [1, NAN, 5, 5, NAN, 4, NAN, NAN],        # Cara
    [NAN, 1, 5, 4, NAN, 5, NAN, NAN],        # Dev
    [NAN, NAN, NAN, NAN, 5, NAN, 5, 4],      # Eli
    [NAN, 5, NAN, NAN, 4, NAN, NAN, 5],      # Fay
], dtype=float)
FILLED = int(np.sum(~np.isnan(R)))
DENSITY = FILLED / R.size


def cosine_corated(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    return float(a[m] @ b[m] / (np.linalg.norm(a[m]) * np.linalg.norm(b[m]))), int(m.sum())


SIM_ANA_BEN, N_AB = cosine_corated(R[0], R[1])
SIM_ANA_CARA, N_AC = cosine_corated(R[0], R[2])
SIM_STAR_VELVET, N_SV = cosine_corated(R[:, 0], R[:, 1])
PRED_FAY_STAR_ITEM = float(R[5, 1] * SIM_STAR_VELVET)   # Fay's Velvet rating x item sim

# Matrix factorization: schematic learned factors/biases, computed prediction
MU, B_FAY, B_STAR = 3.2, 0.4, 0.3
P_FAY = np.array([0.9, 0.2]); Q_STAR = np.array([0.7, 0.35])
MF_DOT = float(P_FAY @ Q_STAR)
MF_PRED = MU + B_FAY + B_STAR + MF_DOT
P_ALL = np.array([[1.1, -0.4], [1.0, -0.3], [-0.5, 0.9],
                  [-0.4, 1.0], [0.1, 0.8], P_FAY])
Q_ALL = np.array([Q_STAR, [0.75, 0.3], [-0.3, 0.8], [-0.5, 0.7],
                  [0.0, 0.9], [-0.2, 0.5], [0.2, 0.85], [0.3, 0.75]])

# Content-based: feature vectors [sci-fi, cozy, drama, fantasy]
FEAT_NAMES = ["sci-fi", "cozy", "drama", "fantasy"]
FEATS = {
    "Star Harbor": np.array([1.0, 0.1, 0.3, 0.0]),
    "Clockwork Garden": np.array([0.3, 0.2, 0.4, 1.0]),
    "Iron Meadow": np.array([0.2, 0.0, 0.5, 0.1]),
    "Glass Orchestra": np.array([0.0, 0.6, 0.7, 0.3]),
    "Velvet Comet": np.array([0.9, 0.2, 0.6, 0.1]),
    "Midnight Bakery": np.array([0.0, 1.0, 0.4, 0.0]),
    "Paper Lanterns": np.array([0.1, 0.5, 0.9, 0.2]),
}
PROFILE = np.mean([FEATS["Velvet Comet"], FEATS["Midnight Bakery"],
                   FEATS["Paper Lanterns"]], axis=0)   # Fay rated all three 4-5


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


CANDS = ["Glass Orchestra", "Iron Meadow", "Star Harbor", "Clockwork Garden"]
CONTENT_COS = {c: cosine(PROFILE, FEATS[c]) for c in CANDS}

# Hybrid (schematic weights; Glass collab score is a schematic MF prediction)
W_COLLAB, W_CONTENT = 0.6, 0.4
COLLAB_NORM = {"Star Harbor": PRED_FAY_STAR_ITEM / 5.0, "Glass Orchestra": 3.1 / 5.0}
HYBRID = {c: W_COLLAB * COLLAB_NORM[c] + W_CONTENT * CONTENT_COS[c]
          for c in ["Star Harbor", "Glass Orchestra"]}

# Popularity loop (schematic): hit share compounds each round
HIT_SHARE = [0.50]
for _ in range(4):
    HIT_SHARE.append(HIT_SHARE[-1] + 0.28 * (1 - HIT_SHARE[-1]))

# Position bias (schematic click-through by rank)
POS_CTR = [0.32, 0.21, 0.14, 0.10, 0.07]


def rating_color(v):
    return GREEN if v >= 4 else (YELLOW if v == 3 else RED)


def matrix_group(cx, cy, cw=0.82, ch=0.62, highlight=None, fontsize=26):
    """6x8 rating grid; highlight = (row, col) cell ringed in yellow."""
    cells, labels = VGroup(), VGroup()
    x0 = cx - 4 * cw + cw / 2
    y0 = cy + 2.5 * ch
    short = ["Star", "Velvet", "Clock", "Silent", "Bakery", "Iron",
             "Glass", "Paper"]
    for j, name in enumerate(short):
        lab = txt(name, size=14, color=MUTED, font=MONO)
        lab.move_to([x0 + j * cw, y0 + ch / 2 + 0.42, 0])
        labels.add(lab)
    for i, user in enumerate(USERS):
        lab = txt(user, size=22, color=BLUE, weight=BOLD, font=MONO)
        lab.move_to([x0 - cw / 2 - 0.55, y0 - i * ch, 0])
        labels.add(lab)
        for j in range(8):
            v = R[i, j]
            x, y = x0 + j * cw, y0 - i * ch
            if np.isnan(v):
                box = RoundedRectangle(corner_radius=0.08, width=cw - 0.1,
                                       height=ch - 0.1, stroke_color=PANEL_EDGE,
                                       stroke_width=1.5, fill_color=BG,
                                       fill_opacity=0.6)
                t = txt("?", size=fontsize - 4, color=GREY, font=MONO)
            else:
                col = rating_color(v)
                box = RoundedRectangle(corner_radius=0.08, width=cw - 0.1,
                                       height=ch - 0.1, stroke_color=col,
                                       stroke_width=2, fill_color=col,
                                       fill_opacity=0.22)
                t = txt(f"{v:.0f}", size=fontsize, weight=BOLD, font=MONO)
            box.move_to([x, y, 0]); t.move_to([x, y, 0])
            cells.add(VGroup(box, t))
            if highlight == (i, j):
                ring = RoundedRectangle(corner_radius=0.1, width=cw + 0.02,
                                        height=ch + 0.02, stroke_color=YELLOW,
                                        stroke_width=4, fill_opacity=0)
                ring.move_to([x, y, 0])
                cells.add(ring)
    return VGroup(labels, cells)


def hbar(x, y, w_max, frac, color, h=0.42):
    bg = RoundedRectangle(corner_radius=0.08, width=w_max, height=h,
                          stroke_color=PANEL_EDGE, stroke_width=1.5,
                          fill_color=BG, fill_opacity=0.7)
    bg.move_to([x + w_max / 2, y, 0])
    fg = Rectangle(width=max(w_max * frac, 0.05), height=h - 0.08,
                   stroke_width=0, fill_color=color, fill_opacity=0.85)
    fg.move_to([x + max(w_max * frac, 0.05) / 2, y, 0])
    return VGroup(bg, fg)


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

    def clear(self, *groups, run_time=0.5):
        anims = [FadeOut(g, shift=UP * 0.2) for g in groups if g is not None]
        if self.caption is not None:
            anims.append(FadeOut(self.caption))
            self.caption = None
        if anims:
            self.play(*anims, run_time=run_time)


class RecommendersVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.matrix_scene()      # 02 sparse matrix, explicit vs implicit
        self.collab_scene()      # 03 user-user / item-item cosine
        self.mf_scene()          # 04 matrix factorization dot product
        self.content_scene()     # 05 content profile cosine
        self.hybrid_scene()      # 06 hybrid blend + re-rank
        self.cold_scene()        # 07 cold start trap
        self.bias_scene()        # 08 popularity bias / filter bubble
        self.eval_scene()        # 09 offline vs online, position bias
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50  •  #43", size=23, color=YELLOW,
                    weight=BOLD).move_to([0, 3.15, 0])
        title = txt("Recommendation Systems", size=52, weight=BOLD)
        title.move_to([0, 2.45, 0])
        sub = txt("Collaborative vs Content-Based", size=34, color=BLUE,
                  weight=BOLD, font=MONO).move_to([0, 1.78, 0])
        hook = txt("A huge catalog, a handful of ratings — predict the holes.",
                   size=29, color=MUTED).move_to([0, 1.18, 0])
        mat = matrix_group(-2.55, -1.35, cw=0.78, ch=0.56, highlight=(5, 0),
                           fontsize=24)
        c1 = chip("predict missing ?", YELLOW, w=3.6, h=0.72, size=28)
        c1.move_to([4.15, 0.15, 0])
        c2 = chip("then rank top few", GREEN, w=3.6, h=0.72, size=28)
        c2.move_to([4.15, -0.85, 0])
        note = txt(f"density: {FILLED}/{R.size} = {DENSITY*100:.1f}%",
                   size=24, color=MUTED, font=MONO).move_to([4.15, -1.75, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title), FadeIn(sub), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(mat), run_time=0.9)
        self.say("Predict the missing entries, then rank the best few.")
        self.wait(1.4)
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12),
                  FadeIn(note), run_time=0.8)
        self.say("Ranking the top few matters more than every score.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, title, sub, hook, mat, c1, c2, note)

    # -- 02 sparse matrix -----------------------------------------------------
    def matrix_scene(self):
        self.mark("02")
        head = header("THE DATA", "A sparse user-item matrix")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        mat = matrix_group(-2.55, -0.55, cw=0.8, ch=0.6, fontsize=26)
        self.play(FadeIn(mat), run_time=0.9)
        self.say("Rows are users, columns are items, cells are ratings.")
        dens = chip(f"{FILLED}/{R.size} filled = {DENSITY*100:.1f}%",
                    ORANGE, w=4.0, h=0.78, size=30).move_to([4.0, 1.35, 0])
        real = txt("real catalogs: far sparser\n(mostly holes)", size=25,
                   color=RED, weight=BOLD).move_to([4.0, 0.45, 0])
        self.play(FadeIn(dens), FadeIn(real), run_time=0.8)
        self.say(f"Even this toy is only {DENSITY*100:.0f}% filled.")
        self.wait(1.2)
        cards = VGroup(
            txt("EXPLICIT", size=24, color=GREEN, weight=BOLD, font=MONO),
            txt("★ ratings, likes\nclear, but rare", size=23, color=MUTED),
            txt("IMPLICIT", size=24, color=ORANGE, weight=BOLD, font=MONO),
            txt("clicks, watch time, buys\nplentiful, but noisy", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([4.0, -1.45, 0])
        self.play(FadeIn(cards, shift=UP * 0.12), run_time=0.8)
        self.say("Explicit ratings are clear; implicit signals are noisy.")
        self.wait(1.6)
        self.finish(2)
        self.clear(head, mat, dens, real, cards)

    # -- 03 collaborative -------------------------------------------------------
    def collab_scene(self):
        self.mark("03")
        head = header("COLLABORATIVE FILTERING", "Borrow taste from similar people")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        rows = VGroup(
            txt("Ana   [5, 5, ·, 1, ·, ·, ·, ·]", size=27, color=BLUE,
                weight=BOLD, font=MONO),
            txt("Ben   [5, 4, ·, 2, ·, ·, ·, ·]", size=27, color=GREEN,
                weight=BOLD, font=MONO),
            txt("Cara  [1, ·, 5, 5, ·, 4, ·, ·]", size=27, color=ORANGE,
                weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([-3.1, 1.12, 0])
        formula = txt("cos(a, b) = a·b / (‖a‖ ‖b‖)   over co-rated items only",
                      size=27, color=YELLOW, weight=BOLD, font=MONO)
        formula.move_to([0, 2.15, 0])
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        self.play(Write(formula), FadeIn(rows), run_time=1.0)
        self.say("Cosine similarity, computed over co-rated items only.")
        bars = VGroup()
        for i, (lab, sim, n, col) in enumerate([
                ("Ana–Ben", SIM_ANA_BEN, N_AB, GREEN),
                ("Ana–Cara", SIM_ANA_CARA, N_AC, RED)]):
            y = -0.05 - i * 0.8
            bars.add(txt(lab, size=25, weight=BOLD, font=MONO)
                     .move_to([-5.35, y, 0]))
            bars.add(hbar(-4.35, y, 4.6, sim, col))
            bars.add(txt(f"{sim:.2f}  ({n} co-rated)", size=24, color=col,
                         weight=BOLD, font=MONO).move_to([1.75, y, 0]))
        self.play(FadeIn(bars), run_time=0.9)
        self.say(f"Ana and Ben: {SIM_ANA_BEN:.2f}. Ana and Cara: {SIM_ANA_CARA:.2f}.")
        self.wait(1.2)
        item = VGroup(
            txt("ITEM–ITEM", size=24, color=PURPLE, weight=BOLD, font=MONO),
            txt(f"cos(Star Harbor, Velvet Comet) = {SIM_STAR_VELVET:.2f}"
                f"  ({N_SV} co-ratings)", size=25, font=MONO),
            txt(f"Fay rated Velvet 5  →  predict Star ≈ 5 × {SIM_STAR_VELVET:.2f}"
                f" = {PRED_FAY_STAR_ITEM:.2f}", size=25, color=GREEN,
                weight=BOLD, font=MONO),
            txt("only 2 co-ratings: similar, but fragile evidence",
                 size=22, color=RED),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([-0.4, -2.08, 0])
        self.play(FadeIn(item, shift=UP * 0.12), run_time=0.8)
        self.say("Item-item works too — but two co-ratings is fragile.")
        self.wait(1.6)
        self.finish(3)
        self.clear(head, formula, rows, bars, item)

    # -- 04 matrix factorization --------------------------------------------------
    def mf_scene(self):
        self.mark("04")
        head = header("MATRIX FACTORIZATION", "Hidden factors, one dot product")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # schematic factor matrices P (users) and Q (items)
        def factor_panel(cx, title, mat, names, hl_row, col):
            g = VGroup(txt(title, size=23, color=col, weight=BOLD, font=MONO)
                       .move_to([cx, 1.95, 0]))
            for i, (nm, row) in enumerate(zip(names, mat)):
                y = 1.45 - i * 0.52
                hl = (i == hl_row)
                g.add(txt(nm, size=20, color=YELLOW if hl else MUTED,
                          weight=BOLD if hl else None, font=MONO)
                      .move_to([cx - 1.55, y, 0]))
                for k in range(2):
                    box = RoundedRectangle(
                        corner_radius=0.07, width=0.95, height=0.44,
                        stroke_color=YELLOW if hl else PANEL_EDGE,
                        stroke_width=3 if hl else 1.5,
                        fill_color=YELLOW if hl else PANEL,
                        fill_opacity=0.2 if hl else 0.9)
                    box.move_to([cx - 0.35 + k * 1.08, y, 0])
                    t = txt(f"{row[k]:+.2f}", size=21, font=MONO,
                            weight=BOLD if hl else None)
                    t.move_to(box.get_center())
                    g.add(VGroup(box, t))
            return g

        short_items = ["Star", "Velvet", "Clock.", "Silent", "Bakery",
                       "Iron", "Glass", "Paper"]
        ppan = factor_panel(-4.85, "P · user factors", P_ALL, USERS, 5, BLUE)
        qpan = factor_panel(-1.35, "Q · item factors", Q_ALL, short_items, 0, ORANGE)
        approx = txt("R  ≈  P Qᵀ", size=32, color=YELLOW, weight=BOLD,
                     font=MONO).move_to([-4.7, -2.05, 0])
        self.play(FadeIn(ppan), FadeIn(qpan), FadeIn(approx), run_time=1.0)
        self.say("Every user and item gets a short hidden-factor vector.")
        self.wait(1.0)
        eq = VGroup(
            txt("predict Fay → Star Harbor", size=24, color=YELLOW,
                weight=BOLD, font=MONO),
            txt(f"μ + b_Fay + b_Star + p·q", size=24, font=MONO),
            txt(f"= {MU:.1f} + {B_FAY:.1f} + {B_STAR:.1f} + "
                f"({P_FAY[0]:.2f}×{Q_STAR[0]:.2f} + {P_FAY[1]:.2f}×{Q_STAR[1]:.2f})",
                size=17, font=MONO),
            txt(f"= {MU:.1f} + {B_FAY:.1f} + {B_STAR:.1f} + {MF_DOT:.2f}"
                f"  =  {MF_PRED:.2f}  ★", size=24, color=GREEN,
                weight=BOLD, font=MONO),
            txt("factors/biases schematic;\ndot product computed", size=21,
                color=MUTED),
        ).arrange(DOWN, buff=0.26, aligned_edge=LEFT).move_to([4.0, 0.15, 0])
        self.play(FadeIn(eq, shift=UP * 0.12), run_time=0.9)
        self.say(f"Mean plus biases plus dot product: {MF_PRED:.1f} stars.")
        self.wait(1.2)
        note = txt("biases absorb 'generous rater'\nand 'universally loved item'",
                   size=22, color=MUTED).move_to([4.0, -2.3, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.4)
        self.finish(4)
        self.clear(head, ppan, qpan, approx, eq, note)

    # -- 05 content-based ------------------------------------------------------------
    def content_scene(self):
        self.mark("05")
        head = header("CONTENT-BASED", "Match the item's features to your profile")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        loved = VGroup(
            txt("Fay loved:", size=24, color=GREEN, weight=BOLD, font=MONO),
            txt("Velvet Comet ★5", size=20, font=MONO),
            txt("Midnight Bakery ★4", size=20, font=MONO),
            txt("Paper Lanterns ★5", size=20, font=MONO),
            txt("profile = mean of\ntheir feature vectors", size=21, color=MUTED),
        ).arrange(DOWN, buff=0.26, aligned_edge=LEFT).move_to([-5.1, 0.75, 0])
        self.play(FadeIn(loved, shift=UP * 0.12), run_time=0.8)
        self.say("Fay's profile averages the features of items she loved.")
        prof = VGroup(txt("FAY'S PROFILE", size=22, color=YELLOW, weight=BOLD,
                          font=MONO).move_to([-1.55, 1.95, 0]))
        for i, (nm, v) in enumerate(zip(FEAT_NAMES, PROFILE)):
            y = 1.4 - i * 0.72
            prof.add(txt(nm, size=23, font=MONO).move_to([-2.85, y, 0]))
            prof.add(hbar(-2.05, y, 2.5, float(v), BLUE, h=0.4))
            prof.add(txt(f"{v:.2f}", size=23, color=BLUE, weight=BOLD,
                         font=MONO).move_to([0.95, y, 0]))
        self.play(FadeIn(prof), run_time=0.9)
        self.say("Mostly drama and cozy, some sci-fi, little fantasy.")
        self.wait(0.8)
        cand = VGroup(txt("COSINE TO PROFILE", size=22, color=GREEN,
                          weight=BOLD, font=MONO).move_to([4.35, 1.95, 0]))
        for i, c in enumerate(CANDS):
            y = 1.4 - i * 0.72
            col = GREEN if i == 0 else (YELLOW if i < 2 else GREY)
            cand.add(txt(c, size=21, font=MONO).move_to([3.15, y, 0]))
            cand.add(hbar(4.55, y, 1.55, CONTENT_COS[c], col, h=0.4))
            cand.add(txt(f"{CONTENT_COS[c]:.2f}", size=23, color=col,
                         weight=BOLD, font=MONO).move_to([6.45, y, 0]))
        self.play(FadeIn(cand), run_time=0.9)
        self.say(f"Glass Orchestra wins on content: {CONTENT_COS['Glass Orchestra']:.2f}.")
        note = txt("no other users needed — and you can explain it:\n"
                   "'because you liked cozy dramas'", size=24, color=MUTED)
        note.move_to([0, -2.05, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.4)
        self.finish(5)
        self.clear(head, loved, prof, cand, note)

    # -- 06 hybrid ---------------------------------------------------------------------
    def hybrid_scene(self):
        self.mark("06")
        head = header("HYBRID", "Blend both signals, then re-rank")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt(f"score = {W_COLLAB:.1f}·collaborative + {W_CONTENT:.1f}·content"
                      "    (weights schematic)", size=23, color=YELLOW,
                      weight=BOLD, font=MONO).move_to([0, 2.05, 0])
        self.play(Write(formula), run_time=0.9)
        self.say("Blend collaborative and content scores into one ranking.")
        rows = VGroup()
        specs = [("Star Harbor", BLUE), ("Glass Orchestra", GREEN)]
        for i, (name, col) in enumerate(specs):
            y = 1.05 - i * 1.55
            rows.add(txt(name, size=27, color=col, weight=BOLD, font=MONO)
                     .move_to([-4.9, y + 0.42, 0]))
            rows.add(txt(f"collab {COLLAB_NORM[name]:.2f}", size=22,
                         color=MUTED, font=MONO).move_to([-4.9, y - 0.28, 0]))
            rows.add(txt(f"content {CONTENT_COS[name]:.2f}", size=22,
                         color=MUTED, font=MONO).move_to([-4.9, y - 0.68, 0]))
            rows.add(hbar(-3.1, y, 5.6, HYBRID[name], col, h=0.55))
            rows.add(txt(f"{HYBRID[name]:.2f}", size=30, color=col, weight=BOLD,
                         font=MONO).move_to([3.35, y, 0]))
        self.play(FadeIn(rows), run_time=1.0)
        self.say(f"Star Harbor {HYBRID['Star Harbor']:.2f}, "
                 f"Glass Orchestra {HYBRID['Glass Orchestra']:.2f}.")
        self.wait(1.0)
        chips = VGroup(
            chip("diversity", PURPLE, w=2.7, size=25),
            chip("freshness", ORANGE, w=2.7, size=25),
            chip("already seen ✕", RED, w=3.1, size=25),
            chip("explain why", GREEN, w=2.9, size=25),
        ).arrange(RIGHT, buff=0.35).move_to([0, -2.15, 0])
        rerank = txt("then re-rank:", size=24, color=MUTED, font=MONO)
        rerank.move_to([0, -1.55, 0])
        self.play(FadeIn(rerank), LaggedStart(
            *[FadeIn(c, shift=UP * 0.12) for c in chips], lag_ratio=0.2,
            run_time=1.0))
        self.say("Then re-rank for diversity, freshness, and rules.")
        self.wait(1.5)
        self.finish(6)
        self.clear(head, formula, rows, rerank, chips)

    # -- 07 cold start --------------------------------------------------------------------
    def cold_scene(self):
        self.mark("07")
        head = header("THE TRAP · COLD START", "No history, no ratings, no signal")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("NEW USER", "empty row: ? ? ? ? ?\nno taste to borrow,\nno profile to match", RED,
             "onboarding picks +\npopularity prior"),
            ("NEW ITEM", "empty column: nobody\nhas rated it, so\ncollaborative is blind", ORANGE,
             "content features +\ncareful exploration"),
        ]
        for j, (title, note, col, fix) in enumerate(specs):
            x = -3.25 + 6.5 * j
            card = panel(5.9, 3.5).move_to([x, 0.35, 0])
            g = VGroup(txt(title, size=29, color=col, weight=BOLD, font=MONO),
                       txt(note, size=25, color=MUTED),
                       txt("→ " + fix, size=24, color=GREEN, weight=BOLD))
            g.arrange(DOWN, buff=0.38).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("New user: an empty row, nothing to personalize from.")
        self.wait(1.4)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("New item: an empty column — content features rescue it.")
        self.wait(1.2)
        explore = chip("explore a little, exploit the rest", YELLOW, w=6.4,
                       h=0.74, size=27).move_to([0, -2.05, 0])
        self.play(FadeIn(explore, shift=UP * 0.12), run_time=0.7)
        self.say("Explore a little until real signals accumulate.")
        self.wait(1.6)
        self.finish(7)
        self.clear(head, explore, *cards)

    # -- 08 popularity bias / filter bubble --------------------------------------------------
    def bias_scene(self):
        self.mark("08")
        head = header("THE TRAP · FEEDBACK LOOPS", "Popularity bias and filter bubbles")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        loop = VGroup(
            txt("show hits", size=26, color=BLUE, weight=BOLD, font=MONO),
            txt("→  hits get clicks", size=26, color=ORANGE, weight=BOLD, font=MONO),
            txt("→  clicks train the model", size=26, color=PURPLE, weight=BOLD, font=MONO),
            txt("→  model shows more hits", size=26, color=RED, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([-4.15, 0.75, 0])
        self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.12) for t in loop],
                              lag_ratio=0.35, run_time=1.8))
        self.say("Shown hits collect clicks; clicks teach the model.")
        bars = VGroup(txt("HIT SHARE OF IMPRESSIONS (schematic)", size=20,
                          color=MUTED, font=MONO).move_to([3.35, 2.0, 0]))
        for i, share in enumerate(HIT_SHARE):
            y = 1.45 - i * 0.68
            bars.add(txt(f"round {i+1}", size=21, font=MONO)
                     .move_to([1.15, y, 0]))
            bars.add(hbar(2.05, y, 3.4, share, RED if i >= 3 else ORANGE, h=0.42))
            bars.add(txt(f"{share*100:.0f}%", size=23, weight=BOLD, font=MONO)
                     .move_to([6.0, y, 0]))
        self.play(FadeIn(bars), run_time=1.0)
        self.say("Each round, hits swallow more of the feed.")
        self.wait(0.8)
        niche = txt("niche tastes starve → filter bubble:\n"
                    "users only ever see more of the same",
                    size=25, color=RED, weight=BOLD).move_to([0, -2.15, 0])
        self.play(FadeIn(niche), run_time=0.7)
        self.say("Niche tastes starve; the bubble quietly narrows.")
        self.wait(1.5)
        self.finish(8)
        self.clear(head, loop, bars, niche)

    # -- 09 evaluation -------------------------------------------------------------------------
    def eval_scene(self):
        self.mark("09")
        head = header("EVALUATION", "Offline ranking, online truth")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            ("OFFLINE", "split by time, not random\nRecall@K · NDCG · MAP\nfast, but only a proxy", BLUE),
            ("ONLINE", "A/B test on real users\nclicks, retention, revenue\nslow, but it's the truth", GREEN),
        ]
        for j, (title, note, col) in enumerate(specs):
            x = -3.25 + 6.5 * j
            card = panel(5.9, 2.5).move_to([x, 1.0, 0])
            g = VGroup(txt(title, size=28, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.8)
        self.say("Offline: time-based splits, ranking metrics like Recall at K.")
        self.wait(1.2)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.8)
        self.say("Online: A/B tests measure what users actually do.")
        self.wait(0.8)
        pos = VGroup(txt("POSITION BIAS (schematic CTR by rank)", size=21,
                         color=RED, weight=BOLD, font=MONO)
                     .move_to([-3.6, -0.85, 0]))
        for i, ctr in enumerate(POS_CTR):
            x = -6.1 + i * 1.25
            h = ctr * 3.2
            bar = Rectangle(width=0.8, height=h, stroke_width=0,
                            fill_color=RED, fill_opacity=0.8)
            bar.move_to([x, -2.55 + h / 2, 0])
            pos.add(bar)
            pos.add(txt(f"#{i+1}", size=20, color=MUTED, font=MONO)
                    .move_to([x, -2.78, 0]))
        warn = txt("top slot gets clicked because\nit's on top — not because\nit's loved. Debias before\ntrusting offline wins.",
                   size=24, color=RED).move_to([3.6, -1.7, 0])
        self.play(FadeIn(pos), FadeIn(warn), run_time=0.9)
        self.say("Position bias: top items look loved just by placement.")
        self.wait(1.5)
        self.finish(9)
        self.clear(head, pos, warn, *cards)

    # -- 10 recap ---------------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Sparse matrix in, ranked list out")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("COLLABORATIVE", "similar users/items;\nlatent-factor dot products", BLUE),
            ("CONTENT-BASED", "feature profile;\ncosine to candidates", GREEN),
            ("HYBRID + GUARDS", "blend, re-rank;\ncold start + bias checks", ORANGE),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Collaborative, content, hybrid — with bias guards.")
        self.wait(1.6)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("A brand-new user arrives today. What do you show first, and why?",
                size=29, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: new user today — what do you show first?")
        end = txt("Recommendation Systems — 43 / 50", size=24, color=MUTED,
                  font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.5)
        self.wait(0.1)
