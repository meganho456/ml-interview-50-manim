"""
ML Interview 50, #40: Train/Serving Skew.

Draft:  manim -ql ml40_train_serving_skew.py TrainServingSkewVideo
Final:  manim -qh --frame_rate 30 ml40_train_serving_skew.py TrainServingSkewVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: numbers are computed in this file with numpy from original toy
data (seed 40, 4,000 synthetic users). Spend/clicks are standardized in
training; serving sends raw spend (mean 100, sd 20) and raw clicks
(mean 5, sd 2) into the same logistic weights, so mean predicted
probability and the flagged-positive rate are computed, not typed.
The 7- vs 30-day window means come from simulated daily Poisson counts;
the missing-feature mean drop from a simulated 35% null rate replaced by 0;
PSI and the KS statistic from a serving distribution shifted by +0.8 sd.
Schematic only: the opening 0.92 AUC story, the timezone/label-delay
timeline, the shadow/canary traffic split, and the PSI > 0.25 rule of
thumb (a common heuristic, not a universal threshold).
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
SEG = [13.69, 10.34, 12.60, 12.94, 11.55, 10.79, 11.70, 11.21, 12.24, 13.41]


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


# ---- toy data + computed skew quantities (numpy) ---------------------------
_rng = np.random.default_rng(40)
N = 4000
Z = _rng.normal(size=(N, 2))                       # standardized features
W = np.array([2.2, 1.8]); B = -0.3                  # logistic weights
P_OFF = 1 / (1 + np.exp(-(B + Z @ W)))              # training-style inputs
RAW = np.column_stack([100 + 20 * Z[:, 0], 5 + 2 * Z[:, 1]])
P_ON = 1 / (1 + np.exp(-(B + RAW @ W)))             # raw inputs, same model
MEAN_P_OFF, MEAN_P_ON = float(P_OFF.mean()), float(P_ON.mean())
FLAG_OFF = float((P_OFF > 0.5).mean()); FLAG_ON = float((P_ON > 0.5).mean())
SPEND_Z_MEAN, SPEND_Z_SD = float(Z[:, 0].mean()), float(Z[:, 0].std())
SPEND_RAW_MEAN, SPEND_RAW_SD = float(RAW[:, 0].mean()), float(RAW[:, 0].std())
EX = 3                                              # example user row
EX_Z, EX_RAW = float(Z[EX, 0]), float(RAW[EX, 0])

# 7-day vs 30-day window counts from daily Poisson events
_rate = _rng.gamma(2.0, 0.5, size=N)
_daily = _rng.poisson(_rate[:, None], size=(N, 30))
W7 = _daily[:, -7:].sum(axis=1); W30 = _daily.sum(axis=1)
W7_MEAN, W30_MEAN = float(W7.mean()), float(W30.mean())

# missing clicks at serving: null -> 0
_miss = _rng.random(N) < 0.35
_clicks_served = RAW[:, 1].copy(); _clicks_served[_miss] = 0.0
MISS_FRAC = float(_miss.mean())
CLICK_MEAN, CLICK_SERVED_MEAN = float(RAW[:, 1].mean()), float(_clicks_served.mean())

# detection: serving feature shifted +0.8 sd vs training
SHIFTED = Z[:, 0] + 0.8
def _psi(a, b):
    qs = np.quantile(a, np.linspace(0, 1, 11)); qs[0] = -np.inf; qs[-1] = np.inf
    pa = np.clip(np.histogram(a, bins=qs)[0] / len(a), 1e-4, None)
    pb = np.clip(np.histogram(b, bins=qs)[0] / len(b), 1e-4, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))
PSI = _psi(Z[:, 0], SHIFTED)
_grid = np.linspace(-4, 4.5, 400)
KS = float(np.max(np.abs([(Z[:, 0] <= g).mean() - (SHIFTED <= g).mean()
                          for g in _grid])))


def hist_bars(values, lo, hi, ox, oy, total_w, max_h, color, nbins=18):
    counts, _ = np.histogram(values, bins=nbins, range=(lo, hi))
    bw = total_w / nbins
    bars = []
    for i, c in enumerate(counts):
        h = max(max_h * c / counts.max(), 0.03)
        bar = Rectangle(width=bw * 0.82, height=h, stroke_color=color,
                        stroke_width=1.5, fill_color=color, fill_opacity=0.75)
        bar.move_to([ox + i * bw + bw / 2, oy + h / 2, 0])
        bars.append(bar)
    return bars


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


class TrainServingSkewVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01
        self.definition_scene()  # 02
        self.preprocess_scene()  # 03
        self.window_scene()      # 04
        self.missing_scene()     # 05
        self.timing_scene()      # 06
        self.detect_scene()      # 07
        self.shadow_scene()      # 08
        self.fix_scene()         # 09
        self.recap_scene()       # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50  •  #40  •  PRODUCTION ML", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("40.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Train/Serving Skew", size=52, weight=BOLD)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.3, 0])
        hook = txt("Offline it shines. Online it collapses. Same weights.",
                   size=31, color=MUTED).move_to([0, 1.55, 0])
        c1 = chip("offline AUC 0.92", GREEN, w=4.1, h=0.8, size=31).move_to([-3.4, 0.55, 0])
        arr = Arrow([-1.15, 0.55, 0], [0.55, 0.55, 0], color=YELLOW,
                    stroke_width=6, buff=0.1, max_tip_length_to_length_ratio=0.22)
        c2 = chip("online: collapse", RED, w=4.1, h=0.8, size=31).move_to([3.15, 0.55, 0])
        # schematic conversion bars dropping
        bars = []
        for i, h in enumerate([1.5, 1.45, 1.55, 0.55, 0.4, 0.35]):
            col = GREEN if i < 3 else RED
            bar = Rectangle(width=0.62, height=h, stroke_color=col, stroke_width=2,
                            fill_color=col, fill_opacity=0.75)
            bar.move_to([-2.1 + i * 0.85, -1.85 + h / 2, 0])
            bars.append(bar)
        blab = txt("conversions by day (schematic)", size=22, color=MUTED, font=MONO)
        blab.move_to([0, -2.25, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(c1), run_time=0.8)
        self.wait(2.6)
        self.play(Create(arr), FadeIn(c2), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bars],
                              lag_ratio=0.15, run_time=1.2), FadeIn(blab))
        self.say("Same model, same weights — suspect the inputs.")
        self.wait(4.2)
        self.finish(1)
        self.clear(badge, row, hook, c1, arr, c2, blab, *bars)

    # -- 02 definition --------------------------------------------------------
    def definition_scene(self):
        self.mark("02")
        head = header("THE DEFINITION", "Same model, different inputs")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        def pipe(x, title, col, lines):
            card = panel(3.9, 3.1).move_to([x, 0.15, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       *[txt(s, size=24, color=MUTED, font=MONO) for s in lines])
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            return VGroup(card, g)
        train = pipe(-4.35, "TRAINING", BLUE,
                     [f"spend z = {EX_Z:+.2f}", "window = 7 days", "fresh, complete"])
        serve = pipe(4.35, "SERVING", RED,
                     [f"spend raw = {EX_RAW:.0f}", "window = 30 days", "stale, nulls → 0"])
        model = chip("MODEL\n(same weights)", YELLOW, w=2.9, h=1.5, size=27)
        model.move_to([0, 0.15, 0])
        a1 = Arrow([-2.35, 0.15, 0], [-1.55, 0.15, 0], color=BLUE, stroke_width=5,
                   buff=0.05, max_tip_length_to_length_ratio=0.25)
        a2 = Arrow([2.35, 0.15, 0], [1.55, 0.15, 0], color=RED, stroke_width=5,
                   buff=0.05, max_tip_length_to_length_ratio=0.25)
        note = txt("values · timing · meaning can all drift apart",
                   size=26, color=ORANGE, weight=BOLD, font=MONO).move_to([0, -2.15, 0])
        self.play(FadeIn(train, shift=UP * 0.15), FadeIn(model), Create(a1), run_time=0.9)
        self.say("Training inputs: standardized, fresh, one definition.")
        self.wait(2.4)
        self.play(FadeIn(serve, shift=UP * 0.15), Create(a2), run_time=0.9)
        self.say("Serving inputs: raw, stale, quietly redefined.")
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.7)
        self.wait(3.0)
        self.finish(2)
        self.clear(head, train, serve, model, a1, a2, note)

    # -- 03 preprocessing mismatch ----------------------------------------------
    def preprocess_scene(self):
        self.mark("03")
        head = header("SOURCE 1 · PREPROCESSING", "Standardized in training, raw in serving")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(5.9, 3.6).move_to([-3.35, 0.05, 0])
        rpan = panel(5.9, 3.6).move_to([3.35, 0.05, 0])
        lt = txt("TRAIN: z = (spend − 100) / 20", size=24, color=BLUE,
                 weight=BOLD, font=MONO).move_to([-3.35, 1.45, 0])
        rt = txt("SERVE: raw spend", size=24, color=RED, weight=BOLD,
                 font=MONO).move_to([3.35, 1.45, 0])
        lbars = hist_bars(Z[:, 0], -3.2, 3.2, -5.95, -1.25, 5.2, 2.2, BLUE)
        rbars = hist_bars(RAW[:, 0], 36, 164, 0.75, -1.25, 5.2, 2.2, RED)
        lstat = txt(f"mean {SPEND_Z_MEAN:+.2f} · sd {SPEND_Z_SD:.2f}", size=23,
                    color=MUTED, font=MONO).move_to([-3.35, -1.55, 0])
        rstat = txt(f"mean {SPEND_RAW_MEAN:.0f} · sd {SPEND_RAW_SD:.0f}", size=23,
                    color=MUTED, font=MONO).move_to([3.35, -1.55, 0])
        self.play(FadeIn(lpan), FadeIn(lt), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in lbars],
                              lag_ratio=0.05, run_time=1.1), FadeIn(lstat))
        self.say("Training saw inputs centered near zero.")
        self.wait(2.2)
        self.play(FadeIn(rpan), FadeIn(rt), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in rbars],
                              lag_ratio=0.05, run_time=1.1), FadeIn(rstat))
        self.say("Serving sends values near one hundred instead.")
        verdict = chip(f"mean predicted p: {MEAN_P_OFF:.2f} → {MEAN_P_ON:.2f}   "
                       f"flagged: {FLAG_OFF*100:.0f}% → {FLAG_ON*100:.0f}%",
                       RED, w=10.6, h=0.72, size=27).move_to([0, -2.45, 0])
        self.play(FadeIn(verdict, shift=UP * 0.12), run_time=0.8)
        self.wait(3.6)
        self.finish(3)
        self.clear(head, lpan, rpan, lt, rt, lstat, rstat, verdict, *lbars, *rbars)

    # -- 04 definition drift: window ----------------------------------------------
    def window_scene(self):
        self.mark("04")
        head = header("SOURCE 2 · DEFINITION DRIFT", "Seven days became thirty")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # 30 day cells; last 7 highlighted first, then all 30
        cells = []
        for i in range(30):
            col = BLUE if i >= 23 else PANEL_EDGE
            cell = RoundedRectangle(corner_radius=0.06, width=0.34, height=0.62,
                                    stroke_color=col, stroke_width=2,
                                    fill_color=col, fill_opacity=0.55 if i >= 23 else 0.15)
            cell.move_to([-5.8 + i * 0.4, 1.25, 0])
            cells.append(cell)
        lab7 = txt("train: purchases, last 7 days", size=26, color=BLUE,
                   weight=BOLD, font=MONO).move_to([0, 1.95, 0])
        self.play(FadeIn(lab7), LaggedStart(*[FadeIn(c) for c in cells],
                                            lag_ratio=0.04, run_time=1.2))
        self.say("Training counted purchases over seven days.")
        self.wait(2.6)
        lab30 = txt("serve: purchases, last 30 days", size=26, color=RED,
                    weight=BOLD, font=MONO).move_to([0, 1.95, 0])
        full = []
        for i in range(30):
            cell = RoundedRectangle(corner_radius=0.06, width=0.34, height=0.62,
                                    stroke_color=RED, stroke_width=2,
                                    fill_color=RED, fill_opacity=0.55)
            cell.move_to([-5.8 + i * 0.4, 1.25, 0])
            full.append(cell)
        self.play(FadeTransform(lab7, lab30),
                  *[Transform(c, f) for c, f in zip(cells, full)], run_time=1.4)
        self.say("Serving quietly counts thirty. Same users, bigger numbers.")
        # mean bars, computed
        oy = -2.2; scale = 2.3 / W30_MEAN
        b1 = Rectangle(width=1.5, height=W7_MEAN * scale, stroke_color=BLUE,
                       stroke_width=2, fill_color=BLUE, fill_opacity=0.75)
        b1.move_to([-2.2, oy + W7_MEAN * scale / 2, 0])
        b2 = Rectangle(width=1.5, height=W30_MEAN * scale, stroke_color=RED,
                       stroke_width=2, fill_color=RED, fill_opacity=0.75)
        b2.move_to([0.6, oy + W30_MEAN * scale / 2, 0])
        t1 = txt(f"mean {W7_MEAN:.1f}", size=25, color=BLUE, weight=BOLD, font=MONO)
        t1.move_to([-2.2, oy + W7_MEAN * scale + 0.32, 0])
        t2 = txt(f"mean {W30_MEAN:.1f}  ({W30_MEAN/W7_MEAN:.1f}×)", size=25,
                 color=RED, weight=BOLD, font=MONO)
        t2.move_to([0.6, oy + W30_MEAN * scale + 0.32, 0])
        note = txt("behavior unchanged —\nthe definition moved", size=25, color=MUTED)
        note.move_to([4.1, -0.85, 0])
        self.play(FadeIn(b1, shift=UP * 0.2), FadeIn(b2, shift=UP * 0.2),
                  FadeIn(t1), FadeIn(t2), FadeIn(note), run_time=1.0)
        self.wait(4.2)
        self.finish(4)
        self.clear(head, lab30, b1, b2, t1, t2, note, *cells)

    # -- 05 stale / missing ----------------------------------------------------------
    def missing_scene(self):
        self.mark("05")
        head = header("SOURCE 3 · STALE & MISSING", "Null becomes zero, cache freezes")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [("FRESH (train)", "clicks = 8", "updated now", BLUE),
                 ("STALE (serve)", "clicks = 8", "frozen yesterday", ORANGE),
                 ("MISSING (serve)", "clicks = null → 0", "looks like 'no interest'", RED)]
        for j, (t, v, s, col) in enumerate(specs):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.6).move_to([x, 0.85, 0])
            g = VGroup(txt(t, size=24, color=col, weight=BOLD, font=MONO),
                       txt(v, size=30, weight=BOLD, font=MONO),
                       txt(s, size=23, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Training features are fresh and complete.")
        self.wait(1.6)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("A stale cache serves yesterday's value as today's.")
        self.wait(1.6)
        self.play(FadeIn(cards[2], shift=UP * 0.15), run_time=0.7)
        self.say("And a null filled with zero is a fake signal.")
        verdict = chip(f"toy: {MISS_FRAC*100:.0f}% null → 0 pulls mean clicks "
                       f"{CLICK_MEAN:.1f} → {CLICK_SERVED_MEAN:.1f}",
                       RED, w=11.2, h=0.72, size=27).move_to([0, -1.55, 0])
        self.play(FadeIn(verdict, shift=UP * 0.12), run_time=0.8)
        self.wait(2.3)
        self.finish(5)
        self.clear(head, verdict, *cards)

    # -- 06 timing ---------------------------------------------------------------------
    def timing_scene(self):
        self.mark("06")
        head = header("SOURCE 4 · TIMING", "Timezone bugs and delayed labels")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        axis = Line([-6.1, 0.9, 0], [6.1, 0.9, 0], color=PANEL_EDGE, stroke_width=3)
        ticks = VGroup()
        for i, lab in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
            x = -4.8 + i * 2.4
            ticks.add(Line([x, 0.72, 0], [x, 1.08, 0], color=MUTED, stroke_width=3))
            ticks.add(txt(lab, size=23, color=MUTED, font=MONO).move_to([x, 1.42, 0]))
        ev = Dot([-2.4, 0.9, 0], radius=0.14, color=GREEN)
        ev_lab = txt("event Tue 23:30 UTC", size=24, color=GREEN, weight=BOLD, font=MONO)
        ev_lab.move_to([-3.7, 0.28, 0])
        self.play(Create(axis), FadeIn(ticks), FadeIn(ev), FadeIn(ev_lab), run_time=1.0)
        self.say("An event late Tuesday, in UTC.")
        self.wait(1.1)
        ev2 = Dot([0.0, 0.9, 0], radius=0.14, color=RED)
        shift = Arrow([-2.15, 0.9, 0], [-0.3, 0.9, 0], color=RED, stroke_width=5,
                      buff=0.05, max_tip_length_to_length_ratio=0.25)
        ev2_lab = txt("bucketed as Wed\n(local-time bug)", size=24, color=RED,
                      weight=BOLD, font=MONO).move_to([1.5, 0.05, 0])
        self.play(Create(shift), FadeIn(ev2), FadeIn(ev2_lab), run_time=1.0)
        self.say("A timezone bug buckets it a day late.")
        self.wait(1.1)
        lab_card = panel(11.6, 1.5).move_to([0, -1.75, 0])
        lab_txt = VGroup(
            txt("LABEL DELAY", size=22, color=ORANGE, weight=BOLD, font=MONO),
            txt("predict today → outcome known in 30 days → training targets lag reality",
                size=27, weight=BOLD))
        if lab_txt.width > 11.1:
            lab_txt.scale_to_fit_width(11.1)
        lab_txt.arrange(DOWN, buff=0.14).move_to(lab_card.get_center())
        self.play(FadeIn(lab_card), FadeIn(lab_txt, shift=UP * 0.12), run_time=0.8)
        self.say("Delayed labels: training describes last month.")
        self.wait(2.3)
        self.finish(6)
        self.clear(head, axis, ticks, ev, ev_lab, ev2, shift, ev2_lab,
                   lab_card, lab_txt)

    # -- 07 detection --------------------------------------------------------------------
    def detect_scene(self):
        self.mark("07")
        head = header("DETECTION", "Log serving features, compare distributions")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        lpan = panel(7.6, 3.9).move_to([-2.45, 0.0, 0])
        tbars = hist_bars(Z[:, 0], -3.4, 4.4, -5.9, -1.55, 6.9, 2.9, BLUE)
        for b in tbars:
            b.set_fill(opacity=0.55)
        sbars = hist_bars(SHIFTED, -3.4, 4.4, -5.9, -1.55, 6.9, 2.9, RED)
        for b in sbars:
            b.set_fill(opacity=0.55)
        leg = VGroup(txt("■ train", size=24, color=BLUE, weight=BOLD, font=MONO),
                     txt("■ serving (+0.8 sd)", size=24, color=RED, weight=BOLD, font=MONO))
        leg.arrange(RIGHT, buff=0.5).move_to([-2.45, 1.62, 0])
        self.play(FadeIn(lpan), FadeIn(leg), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in tbars],
                              lag_ratio=0.04, run_time=1.0))
        self.say("Log the exact features serving actually used.")
        self.wait(2.0)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in sbars],
                              lag_ratio=0.04, run_time=1.0))
        self.say("Overlay them on training. The shift is obvious.")
        stats = VGroup(
            chip(f"PSI = {PSI:.2f}", RED, w=3.6, h=0.75, size=30),
            chip(f"KS = {KS:.2f}", ORANGE, w=3.6, h=0.75, size=30),
            txt("PSI > 0.25: common\n'large shift' heuristic", size=23, color=MUTED),
            txt("alert on it,\ndon't eyeball it", size=23, color=GREEN),
        ).arrange(DOWN, buff=0.34).move_to([4.35, 0.0, 0])
        self.play(FadeIn(stats, shift=UP * 0.12), run_time=0.9)
        self.wait(3.5)
        self.finish(7)
        self.clear(head, lpan, leg, stats, *tbars, *sbars)

    # -- 08 shadow / canary -----------------------------------------------------------------
    def shadow_scene(self):
        self.mark("08")
        head = header("SAFE ROLLOUT", "Shadow first, then canary")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        traffic = chip("live traffic", INK, w=3.0, h=0.8, size=28).move_to([-4.6, 0.9, 0])
        old = chip("current pipeline\nacts on 100%", BLUE, w=3.6, h=1.3, size=26)
        old.move_to([1.2, 1.25, 0])
        shadow = chip("new pipeline\nshadow: score only", PURPLE, w=3.9, h=1.3, size=26)
        shadow.move_to([1.2, -0.55, 0])
        a1 = Arrow([-3.0, 1.05, 0], [-0.75, 1.25, 0], color=BLUE, stroke_width=5,
                   buff=0.05, max_tip_length_to_length_ratio=0.2)
        a2 = DashedLine([-3.0, 0.7, 0], [-0.85, -0.45, 0], color=PURPLE,
                        stroke_width=4, dash_length=0.14)
        self.play(FadeIn(traffic), FadeIn(old), Create(a1), run_time=0.9)
        self.say("Shadow: score live traffic, act on nothing.")
        self.wait(2.7)
        self.play(FadeIn(shadow), Create(a2), run_time=0.9)
        self.say("Compare predictions and feature ranges side by side.")
        # canary bar: 5% slice grows in
        base = RoundedRectangle(corner_radius=0.12, width=9.6, height=0.62,
                                stroke_color=BLUE, stroke_width=2,
                                fill_color=BLUE, fill_opacity=0.35)
        base.move_to([0, -2.05, 0])
        slice5 = Rectangle(width=0.48, height=0.62, stroke_color=GREEN,
                           stroke_width=2, fill_color=GREEN, fill_opacity=0.85)
        slice5.move_to([-4.8 + 0.24, -2.05, 0])
        clab = txt("canary: 5% real traffic, then ramp", size=25, color=GREEN,
                   weight=BOLD, font=MONO).move_to([0.6, -2.05, 0])
        self.play(FadeIn(base), FadeIn(slice5), FadeIn(clab), run_time=0.9)
        self.wait(4.0)
        self.finish(8)
        self.clear(head, traffic, old, shadow, a1, a2, base, slice5, clab)

    # -- 09 fix --------------------------------------------------------------------------------
    def fix_scene(self):
        self.mark("09")
        head = header("THE FIX", "One code path, tested contracts")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        specs = [("SHARE THE CODE", "one feature library\nor a feature store;\nno copy-paste twins", BLUE),
                 ("POINT-IN-TIME", "features as of the\nprediction moment,\nnever future data", ORANGE),
                 ("TRAIN ON LOGGED", "fit on the exact\nserving features\nyou logged", GREEN),
                 ("CONTRACT TESTS", "ranges, null rates,\ndefinitions checked\nin CI + online", PURPLE)]
        cards = []
        for j, (t, s, col) in enumerate(specs):
            x = -4.72 + 3.15 * j
            card = panel(2.95, 3.2).move_to([x, 0.15, 0])
            g = VGroup(txt(t, size=24, color=col, weight=BOLD, font=MONO),
                       txt(s, size=23, color=MUTED))
            if g.width > 2.65:
                g.scale_to_fit_width(2.65)
            g.arrange(DOWN, buff=0.32).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), FadeIn(cards[1], shift=UP * 0.15),
                  run_time=0.8)
        self.say("Share one feature code path; respect point-in-time.")
        self.wait(3.3)
        self.play(FadeIn(cards[2], shift=UP * 0.15), FadeIn(cards[3], shift=UP * 0.15),
                  run_time=0.8)
        self.say("Train on logged serving features; test the contract.")
        self.wait(4.5)
        self.finish(9)
        self.clear(head, *cards)

    # -- 10 recap ---------------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Suspect inputs before weights")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [("MATCH", "preprocessing +\ndefinitions", BLUE),
                 ("CHECK FRESHNESS", "stale, nulls,\ntiming, labels", ORANGE),
                 ("COMPARE + TEST", "log, PSI/KS,\nshadow, canary", GREEN)]
        cards = []
        for j, (t, s, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.5).move_to([x, 0.95, 0])
            g = VGroup(txt(t, size=27, color=col, weight=BOLD, font=MONO),
                       txt(s, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Match preprocessing, definitions, freshness, and timing.")
        self.wait(4.6)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Offline AUC great, online recall halved — what 3 distributions first?",
                size=28, weight=BOLD))
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.arrange(DOWN, buff=0.14).move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: which three distributions do you compare first?")
        self.wait(2.5)
        end = txt("Train/Serving Skew — 40 / 50", size=24, color=MUTED, font=MONO)
        end.move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
