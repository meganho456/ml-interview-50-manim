"""
ML Interview 50, #23: Naive Bayes.

Draft:  manim -qm ml23_naive_bayes.py NaiveBayesVideo
Final:  manim -qh --frame_rate 30 ml23_naive_bayes.py NaiveBayesVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: original toy spam example. Prior P(spam)=0.40. Word likelihoods
P(word|spam)/P(word|ham): FREE .25/.05, prize .18/.03, click .20/.04,
meeting .02/.15. Posteriors are computed in code from those numbers
(40.0 -> 76.9 -> 95.2 -> 99.0 -> 93.0 percent spam). Log scores are the
exact log prior + sum log likelihoods for the four words. Laplace example:
counts lottery 12 (spam) / 0 (ham), 200 tokens per class, vocabulary 100,
alpha=1, so smoothed P(lottery|ham)=1/300 and P(lottery|spam)=13/300.
Duplicate-FREE calibration steps reuse the FREE likelihoods exactly.
The "true vs estimated" dots in scene 7 are schematic and labelled as such.
"""
import math
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, RoundedRectangle,
    Scene, Text, Transform, VGroup, VMobject, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

SEG = [10.29, 11.16, 11.99, 11.57, 13.32, 13.32, 12.31, 13.27, 12.53, 13.24]

PRIOR = 0.40
WORDS = [("FREE", 0.25, 0.05), ("prize", 0.18, 0.03),
         ("click", 0.20, 0.04), ("meeting", 0.02, 0.15)]


def posteriors():
    s, h = PRIOR, 1 - PRIOR
    out = [s]
    for _, ps, ph in WORDS:
        s *= ps; h *= ph
        out.append(s / (s + h))
    return out


POST = posteriors()
LOG_SPAM = math.log(PRIOR) + sum(math.log(ps) for _, ps, _ in WORDS)
LOG_HAM = math.log(1 - PRIOR) + sum(math.log(ph) for _, _, ph in WORDS)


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


def chip(value, color, w=1.9, h=0.66, size=27):
    box = RoundedRectangle(corner_radius=0.12, width=w, height=h,
                           stroke_color=color, stroke_width=3,
                           fill_color=color, fill_opacity=0.16)
    lab = txt(str(value), size=size, weight=BOLD, font=MONO)
    if lab.width > w - 0.12:
        lab.scale_to_fit_width(w - 0.12)
    lab.move_to(box.get_center())
    return VGroup(box, lab)


def token(word, color):
    return chip(word, color, w=max(1.35, 0.34 * len(word) + 0.55), h=0.68, size=28)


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


class NaiveBayesVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()      # 01
        self.bayes_scene()      # 02
        self.naive_scene()      # 03
        self.posterior_scene()  # 04
        self.log_scene()        # 05
        self.laplace_scene()    # 06
        self.why_scene()        # 07
        self.calibration_scene()  # 08
        self.variants_scene()   # 09
        self.recap_scene()      # 10

    def posterior_bar(self, p, y=-0.55, w=10.6):
        """Spam (red, left) vs ham (green, right) bar with exact % labels."""
        x0 = -w / 2
        bg = RoundedRectangle(corner_radius=0.14, width=w, height=0.92,
                              stroke_color=PANEL_EDGE, stroke_width=2,
                              fill_color=GREEN, fill_opacity=0.85)
        bg.move_to([0, y, 0])
        sw = max(0.12, w * p)
        spam = RoundedRectangle(corner_radius=0.14, width=sw, height=0.92,
                                stroke_width=0, fill_color=RED, fill_opacity=0.95)
        spam.move_to([x0 + sw / 2, y, 0])
        lab_s = txt(f"SPAM  {p*100:.1f}%", size=28, weight=BOLD, font=MONO)
        lab_s.move_to([x0 + max(1.35, sw / 2), y, 0])
        lab_h = txt(f"HAM  {(1-p)*100:.1f}%", size=28, weight=BOLD, font=MONO)
        lab_h.move_to([x0 + w - max(1.35, (w - sw) / 2), y, 0])
        return VGroup(bg, spam, lab_s, lab_h)

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50   •   PROBABILISTIC MODELS", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        num = txt("23.", size=40, color=YELLOW, weight=BOLD, font=MONO)
        title = txt("Naive Bayes", size=52, weight=BOLD)
        row = VGroup(num, title).arrange(RIGHT, buff=0.35).move_to([0, 2.32, 0])
        hook = txt("A false assumption that still classifies beautifully — how?",
                   size=30, color=MUTED).move_to([0, 1.58, 0])
        card = panel(8.6, 1.55).move_to([0, 0.45, 0])
        toks = VGroup(token("FREE", RED), token("prize", RED),
                      token("click", ORANGE), token("now!", ORANGE))
        toks.arrange(RIGHT, buff=0.3).move_to([0, 0.68, 0])
        subj = txt("incoming email — spam or ham?", size=22, color=MUTED)
        subj.move_to([0, 0.02, 0])
        bar = self.posterior_bar(POST[3], y=-1.25)
        c1 = chip("assumption: false", ORANGE, w=3.1, size=25).move_to([-2.6, -2.25, 0])
        c2 = chip("baseline: brutal", GREEN, w=3.1, size=25).move_to([2.6, -2.25, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(row), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), FadeIn(card), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.25) for t in toks],
                              lag_ratio=0.22, run_time=1.1))
        self.play(FadeIn(subj), FadeIn(bar, shift=UP * 0.12), run_time=0.7)
        self.say("Three words in, and it is already 99.0% spam. How?")
        self.play(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12), run_time=0.6)
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, row, hook, card, toks, subj, bar, c1, c2)

    # -- 02 Bayes theorem ---------------------------------------------------
    def bayes_scene(self):
        self.mark("02")
        head = header("BAYES THEOREM", "Posterior ∝ prior × likelihood")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("P(spam | words)  ∝  P(spam)  ×  P(words | spam)",
                      size=40, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)
        formula.move_to([0, 1.45, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("Posterior is proportional to prior times likelihood.")
        cards = []
        for j, (name, val, note, col) in enumerate([
                ("PRIOR", "P(spam) = 0.40", "before reading:\n40% of mail is spam", BLUE),
                ("LIKELIHOOD", "P(words | spam)", "how well spam\nexplains these words", RED),
                ("EVIDENCE", "P(words)", "same for both classes\n→ drop it, compare scores", MUTED)]):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.55).move_to([x, -0.55, 0])
            g = VGroup(txt(name, size=25, color=col, weight=BOLD, font=MONO),
                       txt(val, size=27, weight=BOLD, font=MONO),
                       txt(note, size=22, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.28).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.3, run_time=1.3))
        self.say("Compute the same score for ham, then normalize the two.")
        note = txt("score(spam) vs score(ham)  →  normalize  →  probability",
                   size=25, color=GREEN, weight=BOLD, font=MONO).move_to([0, -2.45, 0])
        self.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)
        self.wait(1.8)
        self.finish(2)
        self.clear(head, formula, note, *cards)

    # -- 03 naive factorization ---------------------------------------------
    def naive_scene(self):
        self.mark("03")
        head = header("THE NAIVE PART", "Pretend words are independent given the class")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("P(words | spam)  ≈  P(FREE|spam)·P(prize|spam)·P(click|spam)·…",
                      size=32, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 11.8:
            formula.scale_to_fit_width(11.8)
        formula.move_to([0, 1.55, 0])
        self.play(Write(formula), run_time=1.2)
        self.say("Naive: words are independent once the class is known.")
        # likelihood table
        rows = [("word", "P(w|spam)", "P(w|ham)", "ratio", MUTED)]
        for w, ps, ph in WORDS:
            rows.append((w, f"{ps:.2f}", f"{ph:.2f}", f"×{ps/ph:.2f}".rstrip('0').rstrip('.'),
                         RED if ps > ph else GREEN))
        table = VGroup()
        colx = [-3.9, -1.35, 1.05, 3.55]
        for j, (a, b, c, d, col) in enumerate(rows):
            y = 0.72 - 0.62 * j
            for x, s in zip(colx, [a, b, c, d]):
                t = txt(s, size=26, color=col if j else MUTED,
                        weight=BOLD if j == 0 or x == colx[3] else None, font=MONO)
                t.move_to([x, y, 0])
                table.add(t)
            if j == 0:
                table.add(Line([-5.3, y - 0.32, 0], [5.3, y - 0.32, 0],
                               color=PANEL_EDGE, stroke_width=2))
        tpan = panel(11.4, 3.55).move_to([0, -0.62, 0])
        self.play(FadeIn(tpan), LaggedStart(*[FadeIn(m) for m in table],
                                            lag_ratio=0.04, run_time=1.4))
        self.say("Each word votes multiplicatively — ratio above 1 means spam.")
        self.wait(2.0)
        self.finish(3)
        self.clear(head, formula, tpan, table)

    # -- 04 posterior updating ----------------------------------------------
    def posterior_scene(self):
        self.mark("04")
        head = header("WORD BY WORD", "Watch the posterior move")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        bar = self.posterior_bar(POST[0], y=-0.35)
        lab = txt("prior — no words read yet", size=25, color=MUTED, font=MONO)
        lab.move_to([0, -1.28, 0])
        self.play(FadeIn(bar, shift=UP * 0.12), FadeIn(lab), run_time=0.7)
        self.say("Start at the prior: 40.0% spam, before any word.")
        self.wait(0.35)
        caps = ["FREE is 5× likelier in spam → 76.9%.",
                "prize is 6× likelier in spam → 95.2%.",
                "click is 5× likelier in spam → 99.0%.",
                "meeting leans ham (×0.13) → back to 93.0%."]
        seen = VGroup()
        for j, (w, ps, ph) in enumerate(WORDS):
            tok = token(w, RED if ps > ph else GREEN)
            tok.move_to([-4.35 + 2.9 * j, 1.55, 0])
            ratio = txt(f"×{ps/ph:.2f}".rstrip('0').rstrip('.'), size=23,
                        color=YELLOW, weight=BOLD, font=MONO)
            ratio.next_to(tok, DOWN, buff=0.14)
            grp = VGroup(tok, ratio)
            nb = self.posterior_bar(POST[j + 1], y=-0.35)
            nl = txt(f"after “{w}”", size=25, color=MUTED, font=MONO).move_to([0, -1.28, 0])
            self.play(FadeIn(grp, shift=DOWN * 0.3), FadeTransform(bar, nb),
                      FadeTransform(lab, nl), run_time=1.0)
            bar, lab = nb, nl
            seen.add(grp)
            self.say(caps[j])
            self.wait(0.3)
        note = txt("every token is evidence — multiply, then normalize",
                   size=24, color=MUTED).move_to([0, -2.0, 0])
        self.play(FadeIn(note, shift=UP * 0.1), run_time=0.5)
        self.wait(0.5)
        self.finish(4)
        self.clear(head, bar, lab, seen, note)

    # -- 05 log space ---------------------------------------------------------
    def log_scene(self):
        self.mark("05")
        head = header("LOG SPACE", "Products underflow — sums do not")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        prod = txt("0.40 × 0.25 × 0.18 × 0.20 × 0.02 × …  (500 words)",
                   size=31, color=ORANGE, weight=BOLD, font=MONO)
        if prod.width > 12.2:
            prod.scale_to_fit_width(12.2)
        prod.move_to([0, 1.55, 0])
        self.play(Write(prod), run_time=1.1)
        self.say("Hundreds of tiny factors multiply down to zero.")
        zero = chip("= 0.0000000000…  underflow!", RED, w=6.4, h=0.78, size=28)
        zero.move_to([0, 0.62, 0])
        self.play(FadeIn(zero, shift=UP * 0.12), run_time=0.6)
        self.wait(1.0)
        logf = txt("log score = log prior + Σ log P(word | class)",
                   size=34, color=YELLOW, weight=BOLD, font=MONO).move_to([0, -0.55, 0])
        self.play(FadeIn(logf, shift=UP * 0.12), run_time=0.7)
        self.say("Add log probabilities instead — same ranking, stable.")
        scores = VGroup(
            chip(f"spam  {LOG_SPAM:.2f}", RED, w=3.6, size=28),
            txt(">", size=34, color=YELLOW, weight=BOLD, font=MONO),
            chip(f"ham  {LOG_HAM:.2f}", GREEN, w=3.6, size=28),
        ).arrange(RIGHT, buff=0.45).move_to([0, -1.65, 0])
        self.play(FadeIn(scores, shift=UP * 0.12), run_time=0.7)
        note = txt("our 4-word email: higher log score wins → spam (93.0%)",
                   size=24, color=MUTED).move_to([0, -2.5, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.wait(1.6)
        self.finish(5)
        self.clear(head, prod, zero, logf, scores, note)

    # -- 06 Laplace smoothing -------------------------------------------------
    def laplace_scene(self):
        self.mark("06")
        head = header("TRAP 1 · ZERO PROBABILITY", "One unseen word kills the product")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        tok = token("lottery", ORANGE).move_to([-4.3, 1.35, 0])
        counts = txt("training counts:  spam 12   ·   ham 0\n(200 tokens per class, vocabulary 100)",
                     size=25, color=MUTED, font=MONO).move_to([1.55, 1.35, 0])
        self.play(FadeIn(tok, shift=DOWN * 0.25), FadeIn(counts), run_time=0.8)
        self.say("“Lottery” never appeared in legitimate training mail.")
        bad = txt("P(lottery | ham) = 0 / 200 = 0   →   whole ham score = 0",
                  size=31, color=RED, weight=BOLD, font=MONO)
        if bad.width > 12.2:
            bad.scale_to_fit_width(12.2)
        bad.move_to([0, 0.35, 0])
        self.play(Write(bad), run_time=1.0)
        self.wait(1.0)
        good = txt("Laplace (α=1):  P(w|class) = (count + 1) / (total + V)",
                   size=32, color=YELLOW, weight=BOLD, font=MONO)
        if good.width > 12.2:
            good.scale_to_fit_width(12.2)
        good.move_to([0, -0.75, 0])
        self.play(FadeIn(good, shift=UP * 0.12), run_time=0.7)
        self.say("Laplace smoothing adds one pseudo-count to every word.")
        chips = VGroup(
            chip("ham: 1/300 ≈ 0.0033", GREEN, w=4.7, size=26),
            chip("spam: 13/300 ≈ 0.0433", RED, w=4.9, size=26),
        ).arrange(RIGHT, buff=0.6).move_to([0, -1.8, 0])
        self.play(FadeIn(chips, shift=UP * 0.12), run_time=0.7)
        note = txt("small, not impossible — tune α on validation",
                   size=24, color=MUTED).move_to([0, -2.6, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.wait(1.5)
        self.finish(6)
        self.clear(head, tok, counts, bad, good, chips, note)

    # -- 07 why it works ------------------------------------------------------
    def why_scene(self):
        self.mark("07")
        head = header("WHY IT WORKS", "Wrong model, right side of the line")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # schematic probability axis
        x0, x1, y = -5.3, 5.3, 0.95
        axis = Line([x0, y, 0], [x1, y, 0], color=PANEL_EDGE, stroke_width=5)
        mid = DashedLine([0, y - 0.55, 0], [0, y + 0.75, 0], color=YELLOW,
                         stroke_width=3, dash_length=0.1)
        labs = VGroup(
            txt("ham", size=23, color=GREEN, weight=BOLD, font=MONO).move_to([x0 + 0.5, y + 0.45, 0]),
            txt("50% — decision line", size=22, color=YELLOW, font=MONO).move_to([0, y + 0.95, 0]),
            txt("spam", size=23, color=RED, weight=BOLD, font=MONO).move_to([x1 - 0.5, y + 0.45, 0]),
        )
        self.play(FadeIn(axis), Create(mid), FadeIn(labs), run_time=0.8)
        def dot_at(p, col, dy, label, dx=0.0):
            d = Dot([x0 + p * (x1 - x0), y + dy, 0], radius=0.14, color=col)
            t = txt(label, size=22, color=col, font=MONO)
            t.next_to(d, DOWN, buff=0.16).shift(RIGHT * dx)
            return VGroup(d, t)
        true_d = dot_at(0.80, BLUE, 0.0, "true ≈ 80%", dx=-0.55)
        nb_d = dot_at(0.99, RED, 0.0, "NB says 99%", dx=-0.35)
        sch = txt("(schematic)", size=20, color=MUTED).move_to([4.55, y - 0.95, 0])
        self.play(FadeIn(true_d, shift=UP * 0.15), run_time=0.6)
        self.say("Classification needs the right side of 50%, not the exact value.")
        self.play(FadeIn(nb_d, shift=UP * 0.15), FadeIn(sch), run_time=0.6)
        self.wait(1.0)
        cards = []
        for j, (title, note, col) in enumerate([
                ("ERRORS CANCEL", "independence error often\nhits both classes", BLUE),
                ("LOW VARIANCE", "few parameters —\nlearns from little data", GREEN),
                ("STRONG SIGNALS", "big likelihood ratios\nstill dominate", ORANGE)]):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 1.95).move_to([x, -1.85, 0])
            g = VGroup(txt(title, size=24, color=col, weight=BOLD, font=MONO),
                       txt(note, size=22, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.24).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.3, run_time=1.2))
        self.say("Low variance, strong signals: a brutally strong baseline.")
        self.wait(1.6)
        self.finish(7)
        self.clear(head, axis, mid, labs, true_d, nb_d, sch, *cards)

    # -- 08 calibration trap --------------------------------------------------
    def calibration_scene(self):
        self.mark("08")
        head = header("TRAP 2 · CALIBRATION", "Confident is not the same as correct")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # exact duplicate-FREE posteriors
        s, h, steps = PRIOR, 1 - PRIOR, []
        for _ in range(3):
            s *= 0.25; h *= 0.05
            steps.append(s / (s + h))
        bar = self.posterior_bar(steps[0], y=-0.45)
        toks = VGroup()
        t1 = token("FREE", RED).move_to([-2.9, 1.45, 0])
        toks.add(t1)
        self.play(FadeIn(t1, shift=DOWN * 0.25), FadeIn(bar, shift=UP * 0.12), run_time=0.8)
        self.say("One FREE: 76.9% spam. Reasonable.")
        self.wait(0.8)
        caps = ["The same signal again, counted as new evidence: 94.3%.",
                "A third copy: 98.8% — pure double-counting."]
        for j in (1, 2):
            t = token("FREE", RED).move_to([-2.9 + 2.9 * j, 1.45, 0])
            toks.add(t)
            nb = self.posterior_bar(steps[j], y=-0.45)
            self.play(FadeIn(t, shift=DOWN * 0.25), FadeTransform(bar, nb), run_time=1.0)
            bar = nb
            self.say(caps[j - 1])
            self.wait(0.8)
        warn = txt("correlated words → overconfident posteriors\nrank well, but calibrate (Platt / isotonic) before trusting 99%",
                   size=25, color=YELLOW, weight=BOLD)
        if warn.width > 12.0:
            warn.scale_to_fit_width(12.0)
        warn.move_to([0, -1.95, 0])
        self.play(FadeIn(warn, shift=UP * 0.12), run_time=0.7)
        self.wait(1.8)
        self.finish(8)
        self.clear(head, toks, bar, warn)

    # -- 09 variants ------------------------------------------------------------
    def variants_scene(self):
        self.mark("09")
        head = header("VARIANTS", "Match the likelihood to the data")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = []
        # multinomial: word-count bars
        def card_base(x, title, col):
            card = panel(3.95, 4.15).move_to([x, -0.35, 0])
            t = txt(title, size=25, color=col, weight=BOLD, font=MONO)
            t.move_to([x, 1.32, 0])
            return VGroup(card, t)
        # 1 multinomial
        g1 = card_base(-4.25, "MULTINOMIAL", RED)
        for j, (w, n) in enumerate([("free", 3), ("prize", 2), ("click", 1)]):
            y = 0.62 - 0.72 * j
            lab = txt(w, size=22, color=MUTED, font=MONO).move_to([-5.45, y, 0])
            bw = 0.62 * n
            b = RoundedRectangle(corner_radius=0.07, width=bw, height=0.42,
                                 stroke_width=0, fill_color=RED, fill_opacity=0.9)
            b.move_to([-4.75 + bw / 2, y, 0])
            cnt = txt(f"×{n}", size=22, weight=BOLD, font=MONO).move_to([-4.55 + bw, y, 0])
            g1.add(lab, b, cnt)
        g1.add(txt("word counts\n(text)", size=22, color=MUTED).move_to([-4.25, -1.85, 0]))
        # 2 gaussian: two bell curves
        g2 = card_base(0.0, "GAUSSIAN", BLUE)
        for mu, col in [(-0.85, GREEN), (0.85, RED)]:
            pts = []
            for i in range(61):
                x = -1.75 + 3.5 * i / 60
                pts.append([x, -0.95 + 1.75 * math.exp(-((x - mu) / 0.55) ** 2), 0])
            m = VMobject(); m.set_points_smoothly(pts)
            m.set_stroke(color=col, width=5)
            g2.add(m)
        g2.add(Line([-1.8, -0.95, 0], [1.8, -0.95, 0], color=PANEL_EDGE, stroke_width=2.5),
               txt("ham", size=20, color=GREEN, font=MONO).move_to([-0.85, -1.28, 0]),
               txt("spam", size=20, color=RED, font=MONO).move_to([0.85, -1.28, 0]),
               txt("bell curve per class\n(continuous features)", size=22,
                   color=MUTED).move_to([0, -1.95, 0]))
        # 3 bernoulli: presence bits
        g3 = card_base(4.25, "BERNOULLI", ORANGE)
        for j, (w, bit) in enumerate([("free", 1), ("prize", 1), ("meeting", 0)]):
            y = 0.62 - 0.72 * j
            lab = txt(w, size=22, color=MUTED, font=MONO).move_to([3.45, y, 0])
            c = chip(str(bit), GREEN if bit else MUTED, w=0.85, h=0.55, size=25)
            c.move_to([5.15, y, 0])
            g3.add(lab, c)
        g3.add(txt("present or absent\n(binary features)", size=22,
                   color=MUTED).move_to([4.25, -1.85, 0]))
        cards = [g1, g2, g3]
        self.play(FadeIn(g1, shift=UP * 0.15), run_time=0.8)
        self.say("Multinomial: word counts — the text workhorse.")
        self.wait(1.2)
        self.play(FadeIn(g2, shift=UP * 0.15), run_time=0.8)
        self.say("Gaussian: a bell curve per class for continuous features.")
        self.wait(1.2)
        self.play(FadeIn(g3, shift=UP * 0.15), run_time=0.8)
        self.say("Bernoulli: present or absent, ignoring counts.")
        self.wait(1.4)
        self.finish(9)
        self.clear(head, *cards)

    # -- 10 recap ---------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Prior × likelihoods, smoothed, in log space")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("FACTORIZE", "naive independence:\none factor per word", BLUE),
            ("SMOOTH + LOG", "Laplace α, add logs:\nno zeros, no underflow", GREEN),
            ("DON'T TRUST %", "ranks well,\ncalibrate the number", ORANGE),
        ]
        cards = []
        for j, (title, note, col) in enumerate(steps):
            x = -4.15 + 4.15 * j
            card = panel(3.85, 2.35).move_to([x, 0.85, 0])
            g = VGroup(txt(title, size=26, color=col, weight=BOLD, font=MONO),
                       txt(note, size=23, color=MUTED))
            if g.width > 3.5:
                g.scale_to_fit_width(3.5)
            g.arrange(DOWN, buff=0.28).move_to(card.get_center())
            cards.append(VGroup(card, g))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Fast, simple, strong baseline — but calibrate its confidence.")
        self.wait(2.2)
        qcard = panel(11.6, 1.55).move_to([0, -1.35, 0])
        q = VGroup(
            txt("FOLLOW-UP", size=21, color=YELLOW, weight=BOLD, font=MONO),
            txt("Your filter outputs 0.999 — would you auto-delete on that alone?",
                size=27, weight=BOLD),
        ).arrange(DOWN, buff=0.14)
        if q.width > 11.1:
            q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard), FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.say("Follow-up: 0.999 from Naive Bayes — auto-delete, or not?")
        end = txt("Naive Bayes — 23 / 50", size=24, color=MUTED,
                  font=MONO).move_to([0, -2.55, 0])
        self.play(FadeIn(end, shift=UP * 0.1), run_time=0.5)
        self.finish(10)
        self.clear(head, qcard, q, end, *cards, run_time=0.6)
        self.wait(0.2)
