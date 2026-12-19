"""
ML Interview 50, #42: Label Noise & Weak Supervision.

Draft:  manim -ql ml42_label_noise.py LabelNoiseVideo
Final:  manim -qh --frame_rate 30 ml42_label_noise.py LabelNoiseVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: numbers are computed in this file with numpy from original toy
data (seed 42 blobs). Clean-test accuracy at 0/10/20% flipped training
labels is a computed 5-NN. Detection stats are computed 5-fold out-of-fold
logistic-regression predictions at 20% flips. Loss/validation curves are a
computed toy MLP (64 hidden units, 2 signal + 10 noise features, 20% flips,
Adam, 250 epochs) tracking loss on the unflipped vs flipped training subsets
and clean validation accuracy. Weak-supervision coverage/overlap/conflict,
per-rule coverage/accuracy, majority-vote accuracy and log-odds weights are
computed on a generated 200-example, 3-labeling-function toy matrix.
Schematic only: the shifted boundary in scene 02, gold-set example sizes,
and the spam-message examples.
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
SEG = [10.55, 11.96, 12.56, 12.39, 12.22, 11.17, 11.79, 11.90, 12.77, 11.51]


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


# ---- toy data + computed experiments (numpy) -------------------------------
def _make_blobs(n, rng, dnoise=0):
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 2 + dnoise)) * 0.9
    X[:, 0] += np.where(y == 1, 1.1, -1.1)
    return X, y


_rng = np.random.default_rng(42)
XTR, YTR = _make_blobs(600, _rng)
XTE, YTE = _make_blobs(2000, _rng)


def _flipped(rate, seed=7):
    flip = np.random.default_rng(seed).random(len(YTR)) < rate
    yn = YTR.copy()
    yn[flip] = 1 - yn[flip]
    return yn, flip


# 5-NN clean-test accuracy vs flip rate (computed)
_d2 = ((XTE[:, None, :] - XTR[None, :, :]) ** 2).sum(axis=2)
_NN = np.argsort(_d2, axis=1)[:, :5]
KNN_ACC = []
for _rate in (0.0, 0.1, 0.2):
    _yn, _ = _flipped(_rate)
    _pred = (_yn[_NN].mean(axis=1) > 0.5).astype(int)
    KNN_ACC.append(float((_pred == YTE).mean()))
Y_NOISY, FLIP20 = _flipped(0.2)

# systematic noise: annotator flips true class 1 in the top subgroup
SYS_MASK = (YTR == 1) & (XTR[:, 1] > 0.3)
Y_SYS = YTR.copy()
Y_SYS[SYS_MASK] = 0


# 5-fold out-of-fold logistic regression at 20% flips (computed)
def _train_logreg(X, y, epochs=500, lr=0.5):
    w = np.zeros(2); b = 0.0
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        g = (p - y) / len(y)
        w -= lr * (X.T @ g + 1e-4 * w)
        b -= lr * g.sum()
    return w, b


_idx = np.random.default_rng(0).permutation(len(YTR))
OOF = np.zeros(len(YTR))
for _fold in np.array_split(_idx, 5):
    _tr = np.setdiff1d(_idx, _fold)
    _w, _b = _train_logreg(XTR[_tr], Y_NOISY[_tr])
    OOF[_fold] = 1.0 / (1.0 + np.exp(-(XTR[_fold] @ _w + _b)))
OPP = np.where(Y_NOISY == 1, 1.0 - OOF, OOF)   # P(opposite of given label)
FLAG = OPP > 0.8
FLAG_N = int(FLAG.sum())
FLAG_PREC = float(FLIP20[FLAG].mean())
FLAG_REC = float((FLAG & FLIP20).sum() / FLIP20.sum())

# toy MLP memorization trace: 2 signal + 10 noise features, 20% flips
_rng_m = np.random.default_rng(42)
XM, YM = _make_blobs(800, _rng_m, dnoise=10)
XMV, YMV = _make_blobs(2000, _rng_m, dnoise=10)
FLIP_M = np.random.default_rng(3).random(len(YM)) < 0.2
YM_NOISY = YM.copy(); YM_NOISY[FLIP_M] = 1 - YM_NOISY[FLIP_M]
_r = np.random.default_rng(1)
_params = [_r.normal(scale=math.sqrt(2 / 12), size=(12, 64)), np.zeros(64),
           _r.normal(scale=math.sqrt(2 / 64), size=(64, 1)), np.zeros(1)]
_m = [np.zeros_like(p) for p in _params]
_v = [np.zeros_like(p) for p in _params]


def _mlp_p(X):
    h = np.maximum(0, X @ _params[0] + _params[1])
    return h, 1.0 / (1.0 + np.exp(-(h @ _params[2] + _params[3]).ravel()))


EPOCHS, LOSS_CLEAN, LOSS_FLIP, VAL_ACC = [], [], [], []
for _ep in range(1, 251):
    _h, _p = _mlp_p(XM)
    _dz = ((_p - YM_NOISY) / len(YM))[:, None]
    _dh = (_dz @ _params[2].T) * (_h > 0)
    _grads = [XM.T @ _dh, _dh.sum(axis=0), _h.T @ _dz, _dz.sum(axis=0)]
    for _i in range(4):
        _m[_i] = 0.9 * _m[_i] + 0.1 * _grads[_i]
        _v[_i] = 0.999 * _v[_i] + 0.001 * _grads[_i] ** 2
        _params[_i] -= 0.02 * (_m[_i] / (1 - 0.9 ** _ep)) / (
            np.sqrt(_v[_i] / (1 - 0.999 ** _ep)) + 1e-8)
    if _ep % 5 == 0 or _ep == 1:
        _, _p = _mlp_p(XM)
        _, _pv = _mlp_p(XMV)
        def _loss(mask):
            q = np.clip(_p[mask], 1e-9, 1 - 1e-9)
            return float(-(YM_NOISY[mask] * np.log(q)
                           + (1 - YM_NOISY[mask]) * np.log(1 - q)).mean())
        EPOCHS.append(_ep)
        LOSS_CLEAN.append(_loss(~FLIP_M))
        LOSS_FLIP.append(_loss(FLIP_M))
        VAL_ACC.append(float(((_pv > 0.5).astype(int) == YMV).mean()))
EPOCHS = np.array(EPOCHS, dtype=float)
LOSS_CLEAN = np.array(LOSS_CLEAN); LOSS_FLIP = np.array(LOSS_FLIP)
VAL_ACC = np.array(VAL_ACC)
BEST_EP = int(EPOCHS[int(np.argmax(VAL_ACC))])
BEST_ACC = float(VAL_ACC.max())

# weak supervision toy: 200 examples, 3 labeling functions (-1 = abstain)
_rng_w = np.random.default_rng(42)
N_WS = 200
Y_WS = _rng_w.integers(0, 2, N_WS)


def _lf(cover, acc):
    out = np.full(N_WS, -1)
    mask = _rng_w.random(N_WS) < cover
    correct = _rng_w.random(N_WS) < acc
    out[mask] = np.where(correct[mask], Y_WS[mask], 1 - Y_WS[mask])
    return out


LF = np.column_stack([_lf(0.65, 0.88), _lf(0.55, 0.82), _lf(0.45, 0.76)])
LF_COV = np.array([(LF[:, j] != -1).mean() for j in range(3)])
LF_ACC = np.array([(LF[LF[:, j] != -1, j] == Y_WS[LF[:, j] != -1]).mean()
                   for j in range(3)])
_NON = (LF != -1).sum(axis=1)
COVERAGE = float((_NON > 0).mean())
OVERLAP = float((_NON >= 2).mean())
_CONFLICT = np.array([len(set(row[row != -1])) > 1 for row in LF])
CONFLICT = float(_CONFLICT.mean())
CONFLICT_COV = float(_CONFLICT[_NON > 0].mean())
_maj = np.full(N_WS, -1)
for _i, _row in enumerate(LF):
    _vals = _row[_row != -1]
    if len(_vals):
        _maj[_i] = 1 if _vals.mean() > 0.5 else 0 if _vals.mean() < 0.5 else _vals[0]
MAJ_ACC = float((_maj[_maj != -1] == Y_WS[_maj != -1]).mean())
LF_W = np.log(LF_ACC / (1 - LF_ACC))          # log-odds weights
EX_SCORE = float(LF_W[0] - LF_W[1] + LF_W[2])  # votes +1, -1, +1
EX_P = 1.0 / (1.0 + math.exp(-EX_SCORE))


def mapper(cx, cy, scale):
    return lambda p: [cx + scale * float(p[0]), cy + scale * float(p[1]), 0]


def scatter(X, labels, mp, flip_mask=None, n=150, radius=0.062):
    g = VGroup()
    for i in range(min(n, len(X))):
        col = ORANGE if labels[i] == 1 else BLUE
        g.add(Dot(mp(X[i]), radius=radius, color=col))
        if flip_mask is not None and flip_mask[i]:
            g.add(Circle(radius=radius + 0.055, color=RED, stroke_width=2.5)
                  .move_to(mp(X[i])))
    return g


def curve(xs, ys, ox, oy, w, h, xmax, ymax, color, ymin=0.0):
    pts = [[ox + w * float(x) / xmax,
            oy + h * (min(max(float(y), ymin), ymax) - ymin) / (ymax - ymin), 0]
           for x, y in zip(xs, ys)]
    line = VMobject()
    line.set_points_as_corners(pts)
    line.set_stroke(color=color, width=4.5)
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


class LabelNoiseVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01 flip simulation
        self.kinds_scene()       # 02 random vs systematic
        self.detect_scene()      # 03 cross-val / confident learning
        self.loss_scene()        # 04 memorize late, early stopping
        self.fix_scene()         # 05 cleaning vs robust / smoothing
        self.gold_scene()        # 06 gold set
        self.lf_scene()          # 07 labeling functions
        self.coverage_scene()    # 08 coverage / overlap / conflict
        self.snorkel_scene()     # 09 generative label model
        self.trap_scene()        # 10 correlated rules + recap

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50  •  #42", size=23, color=YELLOW,
                    weight=BOLD).move_to([0, 3.12, 0])
        title = txt("Label Noise & Weak Supervision", size=47, weight=BOLD)
        if title.width > 12.2:
            title.scale_to_fit_width(12.2)
        title.move_to([0, 2.42, 0])
        hook = txt("What if the labels themselves are wrong?",
                   size=30, color=MUTED).move_to([0, 1.78, 0])
        lpan = panel(5.9, 3.9).move_to([-3.35, -0.55, 0])
        mp = mapper(-3.35, -0.55, 0.52)
        pts = scatter(XTR, Y_NOISY, mp, flip_mask=FLIP20, n=150)
        plab = txt("20% flipped (red rings)", size=22, color=RED,
                   weight=BOLD, font=MONO).move_to([-3.6, 1.12, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(hook), FadeIn(lpan), FadeIn(pts), FadeIn(plab),
                  run_time=0.8)
        self.say("Flip labels, and the model learns the mistakes.")
        # computed 5-NN clean-test accuracy bars
        bars, labs = [], VGroup()
        base_y = -2.25
        for i, (rate, acc) in enumerate(zip((0, 10, 20), KNN_ACC)):
            x = 1.55 + i * 1.85
            h = acc * 2.75
            col = GREEN if i == 0 else YELLOW if i == 1 else RED
            bar = Rectangle(width=1.15, height=h, stroke_color=col,
                            stroke_width=2, fill_color=col, fill_opacity=0.72)
            bar.move_to([x, base_y + h / 2, 0])
            bars.append(bar)
            labs.add(txt(f"{acc*100:.1f}%", size=26, color=col, weight=BOLD,
                         font=MONO).move_to([x, base_y + h + 0.3, 0]))
            labs.add(txt(f"{rate}% flips", size=21, color=MUTED, font=MONO)
                     .move_to([x, base_y - 0.32, 0]))
        blab = txt("5-NN clean-test accuracy (computed)", size=23, color=MUTED,
                   font=MONO).move_to([3.4, 1.12, 0])
        axis = Line([0.75, base_y, 0], [6.05, base_y, 0], color=PANEL_EDGE,
                    stroke_width=3)
        self.play(FadeIn(blab), FadeIn(axis),
                  LaggedStart(*[FadeIn(b, shift=UP * 0.25) for b in bars],
                              lag_ratio=0.2, run_time=1.2), FadeIn(labs))
        self.say(f"Twenty percent flips: {KNN_ACC[0]*100:.0f}% down to "
                 f"{KNN_ACC[2]*100:.0f}% on clean test data.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, title, hook, lpan, pts, plab, blab, axis, labs, *bars)

    # -- 02 random vs systematic ---------------------------------------------
    def kinds_scene(self):
        self.mark("02")
        head = header("TWO KINDS OF NOISE", "Random flips vs systematic bias")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        panels, groups = [], []
        specs = [
            (-3.3, "RANDOM", Y_NOISY, FLIP20, BLUE,
             f"{int(FLIP20.sum())} of 600 flipped, no pattern"),
            (3.3, "SYSTEMATIC", Y_SYS, SYS_MASK, PURPLE,
             f"{int(SYS_MASK.sum())} flipped, one subgroup (boundary: schematic)"),
        ]
        for cx, name, labels, mask, col, note in specs:
            pan = panel(6.0, 4.35).move_to([cx, -0.25, 0])
            mp = mapper(cx, -0.45, 0.5)
            pts = scatter(XTR, labels, mp, flip_mask=mask, n=150)
            lab = txt(name, size=27, color=col, weight=BOLD, font=MONO)
            lab.move_to([cx, 1.55, 0])
            nt = txt(note, size=22, color=MUTED, font=MONO)
            if nt.width > 5.7:
                nt.scale_to_fit_width(5.7)
            nt.move_to([cx, -2.12, 0])
            panels.append(pan)
            groups.append(VGroup(lab, pts, nt))
        self.play(FadeIn(panels[0]), FadeIn(groups[0]), run_time=0.8)
        self.say("Random noise: scattered flips, no pattern to learn.")
        self.wait(1.2)
        # schematic shifted boundary on the systematic panel
        bound = DashedLine([1.7, -1.9, 0], [4.6, 1.15, 0], color=RED,
                           stroke_width=4, dash_length=0.14)
        blab = txt("false boundary", size=21, color=RED,
                   weight=BOLD, font=MONO).move_to([4.8, 1.02, 0])
        self.play(FadeIn(panels[1]), FadeIn(groups[1]), run_time=0.8)
        self.play(Create(bound), FadeIn(blab), run_time=0.8)
        self.say("Systematic noise teaches a real-looking, false boundary.")
        self.wait(1.8)
        self.finish(2)
        self.clear(head, bound, blab, *panels, *groups)

    # -- 03 detection ---------------------------------------------------------
    def detect_scene(self):
        self.mark("03")
        head = header("DETECTION", "Cross-validation + confident disagreement")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        folds = VGroup()
        for i in range(5):
            box = RoundedRectangle(corner_radius=0.1, width=2.15, height=0.72,
                                   stroke_color=PANEL_EDGE, stroke_width=2,
                                   fill_color=PANEL, fill_opacity=0.95)
            box.move_to([-4.9 + i * 2.45, 1.62, 0])
            lab = txt(f"fold {i+1}", size=23, color=MUTED, font=MONO)
            lab.move_to(box.get_center())
            folds.add(VGroup(box, lab))
        hl = RoundedRectangle(corner_radius=0.1, width=2.15, height=0.72,
                              stroke_color=YELLOW, stroke_width=4,
                              fill_color=YELLOW, fill_opacity=0.14)
        hl.move_to([-4.9, 1.62, 0])
        hlab = txt("held out → predict", size=22, color=YELLOW, weight=BOLD,
                   font=MONO).move_to([-4.9, 2.18, 0])
        self.play(FadeIn(folds), FadeIn(hl), FadeIn(hlab), run_time=0.8)
        self.say("Predict each fold from a model that never saw it.")
        for i in (1, 2, 3, 4):
            self.play(hl.animate.move_to([-4.9 + i * 2.45, 1.62, 0]),
                      hlab.animate.move_to([-4.9 + i * 2.45, 2.18, 0]),
                      run_time=0.42)
        lpan = panel(5.9, 3.55).move_to([-3.35, -0.95, 0])
        mp = mapper(-3.35, -0.95, 0.47)
        pts = scatter(XTR, Y_NOISY, mp, n=220, radius=0.055)
        flags = VGroup(*[Circle(radius=0.13, color=RED, stroke_width=3)
                         .move_to(mp(XTR[i]))
                         for i in range(220) if FLAG[i]])
        flab = txt("flagged: P(opposite label) > 0.8", size=22, color=RED,
                   weight=BOLD, font=MONO).move_to([-3.35, 0.98, 0])
        self.play(FadeIn(lpan), FadeIn(pts), FadeIn(flab), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(f, scale=1.5) for f in flags],
                              lag_ratio=0.08, run_time=1.1))
        self.say("Confident disagreement flags likely label errors.")
        stats = VGroup(
            chip(f"{FLAG_N} flagged of 600", RED, w=4.5, h=0.7, size=27),
            chip(f"precision {FLAG_PREC*100:.0f}% truly flipped", GREEN,
                 w=4.5, h=0.7, size=25),
            chip(f"recall {FLAG_REC*100:.0f}% of all flips", YELLOW,
                 w=4.5, h=0.7, size=25),
            txt("confident learning: rank by\nP(opposite label), audit the top",
                size=23, color=MUTED),
        ).arrange(DOWN, buff=0.3).move_to([3.45, -0.85, 0])
        self.play(FadeIn(stats, shift=UP * 0.12), run_time=0.8)
        self.wait(1.8)
        self.finish(3)
        self.clear(head, folds, hl, hlab, lpan, pts, flags, flab, stats)

    # -- 04 loss curves --------------------------------------------------------
    def loss_scene(self):
        self.mark("04")
        head = header("MEMORIZATION", "Clean patterns first, noise memorized late")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        sub = txt("toy MLP · 20% flips · computed trace", size=22, color=MUTED,
                  font=MONO).move_to([0, 1.98, 0])
        self.play(FadeIn(sub), run_time=0.5)
        # left: loss curves; right: clean validation accuracy
        panels = [panel(6.0, 4.15).move_to([-3.3, -0.35, 0]),
                  panel(6.0, 4.15).move_to([3.3, -0.35, 0])]
        self.play(FadeIn(panels[0]), FadeIn(panels[1]), run_time=0.6)
        ox, oy, w, h = -5.95, -1.95, 5.1, 3.15
        axes_l = VGroup(
            Line([ox, oy, 0], [ox + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox, oy, 0], [ox, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("training loss", size=23, color=MUTED, font=MONO)
            .move_to([-3.3, 1.48, 0]),
            txt("epoch →", size=21, color=MUTED, font=MONO)
            .move_to([-3.3, oy - 0.34, 0]),
        )
        c_clean = curve(EPOCHS, LOSS_CLEAN, ox, oy, w, h, 250, 1.6, GREEN)
        c_flip = curve(EPOCHS, LOSS_FLIP, ox, oy, w, h, 250, 1.6, RED)
        leg = VGroup(
            txt("— unflipped examples", size=22, color=GREEN, weight=BOLD,
                font=MONO),
            txt("— flipped examples", size=22, color=RED, weight=BOLD, font=MONO),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([-2.85, -0.25, 0])
        self.play(FadeIn(axes_l), run_time=0.5)
        self.play(Create(c_clean), Create(c_flip), FadeIn(leg), run_time=1.8)
        self.say("Flipped examples resist — then their loss collapses.")
        ox2 = 0.65
        axes_r = VGroup(
            Line([ox2, oy, 0], [ox2 + w, oy, 0], color=PANEL_EDGE, stroke_width=3),
            Line([ox2, oy, 0], [ox2, oy + h, 0], color=PANEL_EDGE, stroke_width=3),
            txt("clean validation accuracy", size=23, color=MUTED, font=MONO)
            .move_to([3.3, 1.48, 0]),
            txt("epoch →", size=21, color=MUTED, font=MONO)
            .move_to([3.3, oy - 0.34, 0]),
        )
        c_acc = curve(EPOCHS, VAL_ACC, ox2, oy, w, h, 250, 0.92, BLUE, ymin=0.55)
        peak_x = ox2 + w * BEST_EP / 250
        peak_y = oy + h * (BEST_ACC - 0.55) / 0.37
        peak = Dot([peak_x, peak_y, 0], radius=0.1, color=YELLOW)
        plab = txt(f"peak {BEST_ACC*100:.0f}% @ epoch {BEST_EP}", size=22,
                   color=YELLOW, weight=BOLD, font=MONO)
        plab.move_to([min(peak_x + 1.55, 4.6), peak_y + 0.38, 0])
        stop_l = DashedLine([ox + w * BEST_EP / 250, oy, 0],
                            [ox + w * BEST_EP / 250, oy + h, 0], color=YELLOW,
                            stroke_width=3, dash_length=0.11)
        stop_r = DashedLine([peak_x, oy, 0], [peak_x, oy + h, 0], color=YELLOW,
                            stroke_width=3, dash_length=0.11)
        slab = txt("early stop", size=22, color=YELLOW, weight=BOLD, font=MONO)
        slab.move_to([ox + w * BEST_EP / 250 + 0.75, oy + h - 0.25, 0])
        end_lab = txt(f"→ {VAL_ACC[-1]*100:.0f}% after memorizing", size=22,
                      color=RED, weight=BOLD, font=MONO)
        end_lab.move_to([3.95, oy + 0.55, 0])
        self.play(FadeIn(axes_r), run_time=0.5)
        self.play(Create(c_acc), run_time=1.4)
        self.play(Create(stop_l), Create(stop_r), FadeIn(peak), FadeIn(plab),
                  FadeIn(slab), FadeIn(end_lab), run_time=0.8)
        self.say("Early stopping halts before memorization hurts.")
        self.wait(1.7)
        self.finish(4)
        self.clear(head, sub, axes_l, axes_r, c_clean, c_flip, leg, c_acc,
                   peak, plab, stop_l, stop_r, slab, end_lab, *panels)

    # -- 05 cleaning vs robust --------------------------------------------------
    def fix_scene(self):
        self.mark("05")
        head = header("TWO FIXES", "Clean the labels, or train robustly")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        specs = [
            (-3.3, "1 · CLEAN", GREEN,
             "relabel / remove only the\nmost confident suspects\n\naudit hard examples first —\nboundary cases are not\nnecessarily errors"),
            (3.3, "2 · ROBUST TRAINING", BLUE,
             "label smoothing, robust\nlosses (MAE, symmetric CE),\nearly stopping\n\ntolerate noise instead of\nchasing every label"),
        ]
        for cx, title, col, note in specs:
            card = panel(6.0, 3.15).move_to([cx, 0.55, 0])
            g = VGroup(txt(title, size=27, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.3).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.7)
        self.say("Clean only the confident suspects; audit the rest.")
        self.wait(1.1)
        self.play(FadeIn(cards[1], shift=UP * 0.15), run_time=0.7)
        self.say("Or train robustly, so wrong labels pull less hard.")
        formula = txt("label smoothing:  y_smooth = (1−ε)·y + ε/K"
                      "     ε=0.1, K=2  →  0.95 / 0.05",
                      size=29, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, -1.55, 0])
        hard = chip("hard target: 1.00 / 0.00", RED, w=4.6, h=0.66, size=25)
        hard.move_to([-2.6, -2.35, 0])
        soft = chip("smooth target: 0.95 / 0.05", GREEN, w=4.6, h=0.66, size=25)
        soft.move_to([2.6, -2.35, 0])
        self.play(Write(formula), run_time=1.0)
        self.play(FadeIn(hard), FadeIn(soft), run_time=0.7)
        self.wait(1.7)
        self.finish(5)
        self.clear(head, formula, hard, soft, *cards)

    # -- 06 gold set --------------------------------------------------------------
    def gold_scene(self):
        self.mark("06")
        head = header("THE COMPASS", "A small, clean gold set")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        boxes = []
        specs = [
            (-4.25, "TRAIN", ORANGE, "large, noisy\nlabels OK\n(example: 100k)"),
            (0.0, "VALIDATE · GOLD", GREEN,
             "adjudicated, clean\npick thresholds +\nearly stopping"),
            (4.25, "TEST · GOLD", YELLOW,
             "adjudicated, clean\nfinal measurement\nonly — LOCKED"),
        ]
        for cx, title, col, note in specs:
            card = panel(3.85, 3.0).move_to([cx, 0.45, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       txt(note, size=24, color=MUTED))
            g.arrange(DOWN, buff=0.32).move_to(card.get_center())
            boxes.append(VGroup(card, g))
        arrows = VGroup(
            Arrow([-2.25, 0.45, 0], [-2.0, 0.45, 0], color=MUTED,
                  stroke_width=5, buff=0),
            Arrow([2.0, 0.45, 0], [2.25, 0.45, 0], color=MUTED,
                  stroke_width=5, buff=0),
        )
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in boxes],
                              lag_ratio=0.25, run_time=1.3), FadeIn(arrows))
        self.say("Gold labels: two annotators, disagreements adjudicated.")
        note = VGroup(
            txt("never train on gold — and don't tune on test", size=28,
                color=RED, weight=BOLD, font=MONO),
            txt("use it to estimate your noise rate and to trust your metrics",
                size=24, color=MUTED),
        ).arrange(DOWN, buff=0.22).move_to([0, -1.85, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.8)
        self.say("Train on it, and the compass becomes the map.")
        self.wait(1.7)
        self.finish(6)
        self.clear(head, arrows, note, *boxes)

    # -- 07 labeling functions ------------------------------------------------------
    def lf_scene(self):
        self.mark("07")
        head = header("WEAK SUPERVISION", "Labeling functions: rules that vote or abstain")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        rules = []
        specs = [
            (-4.25, "LF1 · keywords", BLUE, '"free money"\n→ SPAM'),
            (0.0, "LF2 · known sender", GREEN, "in contacts\n→ NOT SPAM"),
            (4.25, "LF3 · link count", ORANGE, "3+ links\n→ SPAM"),
        ]
        for cx, title, col, note in specs:
            card = panel(3.85, 1.85).move_to([cx, 1.25, 0])
            g = VGroup(txt(title, size=25, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED, font=MONO))
            g.arrange(DOWN, buff=0.24).move_to(card.get_center())
            rules.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.15) for r in rules],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Each heuristic votes for a class — or abstains.")
        rows = VGroup()
        examples = [
            ('"FREE money!!! click link"', ["SPAM", "abstain ∅", "SPAM"]),
            ('"Meeting moved to 3pm, see doc"', ["abstain ∅", "NOT SPAM",
                                                 "abstain ∅"]),
        ]
        for r, (msg, votes) in enumerate(examples):
            y = -0.55 - r * 1.25
            rows.add(txt(msg, size=24, color=INK, font=MONO)
                     .move_to([-3.95, y, 0]))
            for j, v in enumerate(votes):
                col = RED if v == "SPAM" else GREEN if v == "NOT SPAM" else GREY
                rows.add(chip(v, col, w=2.15, h=0.62, size=23)
                         .move_to([0.35 + j * 2.45, y, 0]))
        self.play(FadeIn(rows, shift=UP * 0.12), run_time=0.9)
        self.say("No opinion? Abstain — silence beats a bad guess.")
        self.wait(1.7)
        self.finish(7)
        self.clear(head, rows, *rules)

    # -- 08 coverage / overlap / conflict ---------------------------------------------
    def coverage_scene(self):
        self.mark("08")
        head = header("MEASURE THE RULES", "Coverage, overlap, conflict")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        sub = txt("computed on a 200-example toy · 3 labeling functions",
                  size=22, color=MUTED, font=MONO).move_to([0, 1.98, 0])
        self.play(FadeIn(sub), run_time=0.5)
        bars, labs = [], VGroup()
        specs = [
            ("coverage", COVERAGE, GREEN, "any rule fires"),
            ("overlap", OVERLAP, BLUE, "2+ rules fire"),
            ("conflict", CONFLICT, RED, "firing rules disagree"),
        ]
        base_y = -2.15
        for i, (name, val, col, note) in enumerate(specs):
            x = -4.9 + i * 2.35
            h = max(val * 3.3, 0.08)
            bar = Rectangle(width=1.45, height=h, stroke_color=col,
                            stroke_width=2, fill_color=col, fill_opacity=0.72)
            bar.move_to([x, base_y + h / 2, 0])
            bars.append(bar)
            labs.add(txt(f"{val*100:.1f}%", size=27, color=col, weight=BOLD,
                         font=MONO).move_to([x, base_y + h + 0.32, 0]))
            labs.add(txt(name, size=24, color=INK, weight=BOLD, font=MONO)
                     .move_to([x, base_y - 0.34, 0]))
            labs.add(txt(note, size=20, color=MUTED)
                     .move_to([x, base_y - 0.72, 0]))
        axis = Line([-6.05, base_y, 0], [0.15, base_y, 0], color=PANEL_EDGE,
                    stroke_width=3)
        self.play(FadeIn(axis),
                  LaggedStart(*[FadeIn(b, shift=UP * 0.25) for b in bars],
                              lag_ratio=0.2, run_time=1.3), FadeIn(labs))
        self.say(f"Coverage {COVERAGE*100:.0f}%, overlap {OVERLAP*100:.0f}%, "
                 f"conflict {CONFLICT*100:.0f}% of examples.")
        table = VGroup(
            txt("per rule (toy truth)", size=24, color=YELLOW, weight=BOLD,
                font=MONO),
            *[txt(f"LF{j+1}: cov {LF_COV[j]*100:.0f}% · acc {LF_ACC[j]*100:.0f}%",
                  size=25, color=MUTED, font=MONO) for j in range(3)],
            txt(f"conflict among covered:\n{CONFLICT_COV*100:.1f}%", size=23,
                color=RED, font=MONO),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([3.85, 0.15, 0])
        self.play(FadeIn(table, shift=UP * 0.12), run_time=0.8)
        self.say("High coverage, low conflict: rules worth combining.")
        self.wait(1.7)
        self.finish(8)
        self.clear(head, sub, axis, labs, table, *bars)

    # -- 09 Snorkel-style label model ---------------------------------------------------
    def snorkel_scene(self):
        self.mark("09")
        head = header("COMBINE THE VOTES", "A generative label model (Snorkel-style)")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        flow = VGroup(
            chip("LF votes", BLUE, w=2.5, h=0.78, size=27),
            txt("→", size=34, color=MUTED),
            chip("label model", PURPLE, w=2.9, h=0.78, size=27),
            txt("→", size=34, color=MUTED),
            chip("P(y) labels", GREEN, w=2.9, h=0.78, size=27),
            txt("→", size=34, color=MUTED),
            chip("final model", ORANGE, w=2.9, h=0.78, size=27),
        ).arrange(RIGHT, buff=0.22).move_to([0, 1.55, 0])
        if flow.width > 12.6:
            flow.scale_to_fit_width(12.6)
        self.play(FadeIn(flow, shift=UP * 0.12), run_time=0.8)
        self.say("Estimate each rule's accuracy from agreement patterns.")
        formula = VGroup(
            txt("model P(votes | y), infer P(y | votes)", size=28,
                color=YELLOW, weight=BOLD, font=MONO),
            txt("weight w = log(acc / (1 − acc))  ·  no ground truth needed",
                size=25, color=MUTED, font=MONO),
        ).arrange(DOWN, buff=0.2).move_to([0, 0.62, 0])
        self.play(FadeIn(formula), run_time=0.7)
        weights = VGroup(*[
            chip(f"LF{j+1} acc {LF_ACC[j]*100:.0f}% → w={LF_W[j]:.2f}",
                 [BLUE, GREEN, ORANGE][j], w=3.85, h=0.7, size=24)
            for j in range(3)]).arrange(RIGHT, buff=0.35).move_to([0, -0.55, 0])
        self.play(LaggedStart(*[FadeIn(wgt, shift=UP * 0.12) for wgt in weights],
                              lag_ratio=0.25, run_time=1.0))
        self.say("Better rules get bigger weights in the vote.")
        ex = VGroup(
            txt(f"votes +1, −1, +1 → score {EX_SCORE:.2f} → P(y=1) = {EX_P:.2f}",
                size=28, color=GREEN, weight=BOLD, font=MONO),
            txt(f"majority vote here: {MAJ_ACC*100:.1f}% accurate on covered "
                "examples (toy)", size=23, color=MUTED, font=MONO),
            txt("weights shown from toy accuracies; in practice estimated "
                "from agreements", size=21, color=MUTED),
        ).arrange(DOWN, buff=0.24).move_to([0, -1.85, 0])
        if ex.width > 12.4:
            ex.scale_to_fit_width(12.4)
        self.play(FadeIn(ex, shift=UP * 0.12), run_time=0.8)
        self.wait(1.7)
        self.finish(9)
        self.clear(head, flow, formula, weights, ex)

    # -- 10 trap + recap -------------------------------------------------------------------
    def trap_scene(self):
        self.mark("10")
        head = header("THE TRAP + RECAP", "Correlated rules double-count evidence")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        left = panel(5.9, 3.15).move_to([-3.35, 0.45, 0])
        dup = VGroup(
            chip('LF1 "free money"', BLUE, w=3.6, h=0.66, size=24),
            chip('LF2 "FREE money" (copy)', BLUE, w=4.3, h=0.66, size=24),
            txt("same signal, counted twice →\nagreement looks like proof",
                size=24, color=RED),
        ).arrange(DOWN, buff=0.3).move_to(left.get_center())
        self.play(FadeIn(left), FadeIn(dup), run_time=0.8)
        self.say("Two copies of one rule are not two opinions.")
        right = VGroup(
            txt("fix: deduplicate rules,\nmodel their correlation,\nor down-weight clusters",
                size=25, color=GREEN),
            txt("agreement ≠ accuracy", size=28, color=YELLOW, weight=BOLD,
                font=MONO),
        ).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([3.45, 0.45, 0])
        self.play(FadeIn(right, shift=UP * 0.12), run_time=0.8)
        recap = VGroup(*[
            chip(t, c, w=3.95, h=0.72, size=24)
            for t, c in [("AUDIT LABELS", GREEN), ("PROTECT GOLD SET", YELLOW),
                         ("WEAK = NOISY EVIDENCE", PURPLE)]
        ]).arrange(RIGHT, buff=0.35).move_to([0, -1.75, 0])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in recap],
                              lag_ratio=0.25, run_time=1.0))
        self.say("Audit labels, protect gold, weight weak evidence.")
        end = txt("Label Noise & Weak Supervision — 42 / 50", size=24,
                  color=MUTED, font=MONO).move_to([0, -2.6, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, left, dup, right, recap, end, run_time=0.6)
        self.wait(0.2)
