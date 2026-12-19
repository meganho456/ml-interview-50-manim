"""
ML Interview 50, #50 FINALE: ML System Design: Feed Ranking + Interview Playbook.

Draft:  manim -ql ml50_feed_ranking.py FeedRankingVideo
Final:  manim -qh --frame_rate 30 ml50_feed_ranking.py FeedRankingVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: the multi-objective scores are computed in this file from original
toy predictions (weights click 1.0, like 2.0, dwell 0.5, hide -3.0;
clickbait post A = 0.15, quality post B = 0.63). Funnel stage sizes and the
position click-rates are illustrative and labelled as such on screen. The
series-arc ranges match CURRICULUM_50.md (Foundations 1-8, Evaluation 9-16,
Models 17-28, Training 29-36, Data 37-42, Applied/System 43-50).
"""
import os

from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Create, Dot, FadeIn, FadeOut,
    FadeTransform, LaggedStart, Line, Polygon, Rectangle, RoundedRectangle,
    Scene, Text, VGroup, Write,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments.
SEG = [12.43, 14.11, 12.60, 11.13, 13.33, 12.56, 12.83, 12.02, 14.43, 13.97]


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


# ---- toy data (computed) -----------------------------------------------------
WEIGHTS = {"click": 1.0, "like": 2.0, "dwell": 0.5, "hide": -3.0}
POST_A = {"click": 0.30, "like": 0.02, "dwell": 0.10, "hide": 0.08}   # clickbait
POST_B = {"click": 0.18, "like": 0.09, "dwell": 0.60, "hide": 0.01}   # quality
def score(post):
    return sum(WEIGHTS[k] * post[k] for k in WEIGHTS)
SCORE_A, SCORE_B = score(POST_A), score(POST_B)          # 0.15, 0.63
CTR_BY_POS = [0.42, 0.28, 0.19, 0.13, 0.09]             # illustrative only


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


class FeedRankingVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()       # 01 finale hook
        self.funnel_scene()      # 02 retrieval -> ranking -> re-rank funnel
        self.objective_scene()   # 03 multi-objective score, computed
        self.clickbait_scene()   # 04 trap: clicks only
        self.position_scene()    # 05 position bias / logged data
        self.explore_scene()     # 06 exploration slice
        self.ab_scene()          # 07 online A/B + guardrails
        self.playbook_scene()    # 08 interview playbook card
        self.arc_scene()         # 09 series recap arc
        self.closing_scene()     # 10 recap + follow-up

    # -- 01 title -------------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50  •  #50  •  FINALE", size=23,
                    color=YELLOW, weight=BOLD).move_to([0, 3.05, 0])
        title = txt("Feed Ranking + Interview Playbook", size=50, weight=BOLD)
        if title.width > 11.8:
            title.scale_to_fit_width(11.8)
        title.move_to([0, 2.36, 0])
        hook = txt("Millions of posts, one user, milliseconds to decide.",
                   size=30, color=MUTED).move_to([0, 1.66, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(hook, shift=UP * 0.15), run_time=0.7)
        self.say("Design a feed: millions of posts, ranked per user, fast.")
        stages = [("millions\nof posts", BLUE), ("retrieval\nhundreds", PURPLE),
                  ("ranking\ntens", ORANGE), ("your feed\ntop 10", GREEN)]
        row = VGroup()
        for i, (lab, col) in enumerate(stages):
            row.add(chip(lab, col, w=2.55, h=1.15, size=26))
            if i < 3:
                row.add(txt("→", size=34, color=YELLOW, weight=BOLD))
        row.arrange(RIGHT, buff=0.22).move_to([0, 0.35, 0])
        if row.width > 12.4:
            row.scale_to_fit_width(12.4)
        self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.15) for m in row],
                              lag_ratio=0.18, run_time=1.6))
        threads = txt("retrieval · ranking · metrics · experimentation · playbook",
                      size=25, color=MUTED, font=MONO).move_to([0, -0.85, 0])
        self.play(FadeIn(threads), run_time=0.7)
        self.say("The finale: every layer of the series, in one system.")
        self.wait(1.6)
        self.finish(1)
        self.clear(badge, title, hook, row, threads)

    # -- 02 funnel --------------------------------------------------------------
    def funnel_scene(self):
        self.mark("02")
        head = header("THE FUNNEL", "Narrow in stages: cheap first, heavy last")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # trapezoid funnel, left; stage notes right. Sizes illustrative.
        cx = -3.1
        stages = [
            ("candidates", "~10M", 5.4, BLUE, "everything eligible"),
            ("retrieval", "~500", 4.5, PURPLE, "cheap: embeddings, rules"),
            ("ranking", "~50", 3.9, ORANGE, "heavy model, rich features"),
            ("re-rank", "top 10", 3.4, GREEN, "diversity · policy · freshness"),
        ]
        bands, notes = [], VGroup()
        top_y, band_h, gap = 1.55, 0.82, 0.24
        for i, (name, count, w, col, note) in enumerate(stages):
            y = top_y - i * (band_h + gap)
            w_next = stages[i + 1][2] if i < 3 else w - 0.5
            trap = Polygon([cx - w / 2, y + band_h / 2, 0],
                           [cx + w / 2, y + band_h / 2, 0],
                           [cx + w_next / 2, y - band_h / 2, 0],
                           [cx - w_next / 2, y - band_h / 2, 0],
                           stroke_color=col, stroke_width=3,
                           fill_color=col, fill_opacity=0.20)
            lab = txt(f"{name}  {count}", size=24, color=col, weight=BOLD,
                      font=MONO).move_to([cx, y, 0])
            bands.append(VGroup(trap, lab))
            notes.add(txt(note, size=24, color=MUTED, font=MONO)
                      .move_to([3.6, y, 0]))
        self.say("No model scores everything — the funnel narrows in stages.")
        for band, note in zip(bands, notes):
            self.play(FadeIn(band, shift=DOWN * 0.18), FadeIn(note),
                      run_time=0.85)
        # dots raining into the funnel top, few surviving to the bottom
        rain = VGroup(*[Dot([cx - 2.4 + 0.53 * i, 2.15, 0], radius=0.07,
                           color=GREY) for i in range(10)])
        self.play(FadeIn(rain), run_time=0.5)
        self.play(rain.animate.shift(DOWN * 0.35).set_opacity(0.25),
                  run_time=0.8)
        flag = txt("stage sizes illustrative — orders of magnitude, not one company",
                   size=21, color=YELLOW, font=MONO).move_to([0, -2.72, 0])
        self.play(FadeIn(flag), run_time=0.5)
        self.say("Cheap retrieval first; the heavy ranker sees only survivors.")
        self.wait(1.4)
        self.finish(2)
        self.clear(head, notes, rain, flag, *bands)

    # -- 03 multi-objective -------------------------------------------------------
    def objective_scene(self):
        self.mark("03")
        head = header("THE SCORE", "Multi-objective: predict each, then combine")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        formula = txt("score = 1.0·p(click) + 2.0·p(like) + 0.5·dwell − 3.0·p(hide)",
                      size=31, color=YELLOW, weight=BOLD, font=MONO)
        if formula.width > 12.4:
            formula.scale_to_fit_width(12.4)
        formula.move_to([0, 1.68, 0])
        self.play(Write(formula), run_time=1.1)
        self.say("Separate predictions per objective; weights are your choice.")
        # prediction table for both posts
        cols = ["", "p(click)", "p(like)", "dwell", "p(hide)"]
        xs = [-4.6, -2.2, -0.1, 1.9, 3.9]
        table = VGroup()
        for x, c in zip(xs, cols):
            table.add(txt(c, size=24, color=MUTED, weight=BOLD, font=MONO)
                      .move_to([x, 0.95, 0]))
        for row_i, (name, post, col) in enumerate(
                [("A clickbait", POST_A, RED), ("B quality", POST_B, GREEN)]):
            y = 0.32 - row_i * 0.68
            table.add(txt(name, size=25, color=col, weight=BOLD, font=MONO)
                      .move_to([xs[0], y, 0]))
            for x, k in zip(xs[1:], ["click", "like", "dwell", "hide"]):
                table.add(txt(f"{post[k]:.2f}", size=26, font=MONO)
                          .move_to([x, y, 0]))
        rule = Line([-5.9, 0.68, 0], [4.9, 0.68, 0], color=PANEL_EDGE,
                    stroke_width=2)
        self.play(FadeIn(table, shift=UP * 0.12), FadeIn(rule), run_time=0.9)
        # worked arithmetic for post B (computed)
        terms = (f"1.0×{POST_B['click']:.2f} + 2.0×{POST_B['like']:.2f} "
                 f"+ 0.5×{POST_B['dwell']:.2f} − 3.0×{POST_B['hide']:.2f}")
        work = txt(f"B:  {terms}  =  {SCORE_B:.2f}", size=28, color=GREEN,
                   weight=BOLD, font=MONO)
        if work.width > 11.5:
            work.scale_to_fit_width(11.5)
        work.move_to([0, -1.15, 0])
        self.play(FadeIn(work, shift=UP * 0.12), run_time=0.8)
        self.say("Post B scores 0.63 — dwell and likes carry it, hides barely dent it.")
        note = txt("dwell normalized to 0–1 · weights tuned on experiments, not vibes",
                   size=22, color=MUTED, font=MONO).move_to([0, -1.95, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.6)
        self.finish(3)
        self.clear(head, formula, table, rule, work, note)

    # -- 04 clickbait trap ----------------------------------------------------------
    def clickbait_scene(self):
        self.mark("04")
        head = header("THE TRAP", "Optimize clicks only, and clickbait wins")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        card_a = panel(5.4, 1.5).move_to([-3.3, 1.15, 0])
        ta = VGroup(txt("A: “You won't BELIEVE #7…”", size=26, color=RED,
                        weight=BOLD),
                    txt("rage-bait · hides pile up", size=22, color=MUTED,
                        font=MONO)).arrange(DOWN, buff=0.16)
        ta.scale_to_fit_width(5.0) if ta.width > 5.0 else ta
        ta.move_to(card_a.get_center())
        card_b = panel(5.4, 1.5).move_to([3.3, 1.15, 0])
        tb = VGroup(txt("B: “How ranking actually works”", size=26, color=GREEN,
                        weight=BOLD),
                    txt("read to the end · shared", size=22, color=MUTED,
                        font=MONO)).arrange(DOWN, buff=0.16)
        tb.scale_to_fit_width(5.0) if tb.width > 5.0 else tb
        tb.move_to(card_b.get_center())
        self.play(FadeIn(card_a), FadeIn(ta), FadeIn(card_b), FadeIn(tb),
                  run_time=0.8)
        self.say("Same two posts. Watch what each objective picks.")
        # two comparisons: click-only vs multi-objective (computed values)
        def compare(y, label, va, vb, winner):
            lab = txt(label, size=24, color=MUTED, weight=BOLD, font=MONO)
            lab.move_to([-4.9, y, 0])
            ca = chip(f"A  {va:.2f}", RED if winner == "A" else GREY,
                      w=2.3, h=0.68, size=27).move_to([-1.7, y, 0])
            cb = chip(f"B  {vb:.2f}", GREEN if winner == "B" else GREY,
                      w=2.3, h=0.68, size=27).move_to([1.1, y, 0])
            win = txt(f"{winner} wins", size=25,
                      color=RED if winner == "A" else GREEN, weight=BOLD,
                      font=MONO).move_to([3.6, y, 0])
            return VGroup(lab, ca, cb, win)
        row1 = compare(-0.15, "clicks only", POST_A["click"], POST_B["click"], "A")
        self.play(FadeIn(row1, shift=UP * 0.12), run_time=0.8)
        self.say("Clicks only: 0.30 beats 0.18 — clickbait takes the top slot.")
        row2 = compare(-1.15, "multi-objective", SCORE_A, SCORE_B, "B")
        self.play(FadeIn(row2, shift=UP * 0.12), run_time=0.8)
        verdict = chip("the objective is a product decision", YELLOW,
                       w=6.4, h=0.72, size=27).move_to([0, -2.25, 0])
        self.play(FadeIn(verdict), run_time=0.6)
        self.say("Add likes, dwell, and hides — and quality wins instead.")
        self.wait(1.4)
        self.finish(4)
        self.clear(head, card_a, ta, card_b, tb, row1, row2, verdict)

    # -- 05 position bias -------------------------------------------------------------
    def position_scene(self):
        self.mark("05")
        head = header("LOGGED DATA TRAP", "Position bias: top slots get clicked")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # feed list with illustrative CTR bars
        rows = VGroup()
        for i, ctr in enumerate(CTR_BY_POS):
            y = 1.5 - i * 0.72
            rows.add(txt(f"#{i+1}", size=25, color=YELLOW, weight=BOLD,
                         font=MONO).move_to([-5.6, y, 0]))
            card = panel(3.4, 0.62).move_to([-3.55, y, 0])
            rows.add(card)
            bar = Rectangle(width=ctr * 7.0, height=0.42, stroke_color=BLUE,
                            stroke_width=2, fill_color=BLUE, fill_opacity=0.7)
            bar.move_to([-1.4 + ctr * 3.5, y, 0])
            rows.add(bar)
            rows.add(txt(f"{ctr:.2f}", size=23, color=BLUE, font=MONO)
                     .move_to([-1.4 + ctr * 7.0 + 0.55, y, 0]))
        axis_lab = txt("click rate by position (illustrative)", size=21,
                       color=MUTED, font=MONO).move_to([0.4, 1.95, 0])
        self.play(FadeIn(axis_lab), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(m) for m in rows], lag_ratio=0.06,
                              run_time=1.6))
        self.say("Users click the top because it is the top — not only quality.")
        trap = txt("train on raw logs → model learns “whatever we showed”",
                   size=25, color=RED, weight=BOLD)
        if trap.width > 11.5:
            trap.scale_to_fit_width(11.5)
        trap.move_to([0, -1.95, 0])
        self.play(FadeIn(trap), run_time=0.6)
        fixes = VGroup(
            chip("log position + propensity", GREEN, w=4.3, h=0.66, size=24),
            chip("debias: IPW / position feature", GREEN, w=4.6, h=0.66, size=24),
            chip("randomize a small slice", GREEN, w=4.3, h=0.66, size=24),
        ).arrange(RIGHT, buff=0.3).move_to([0, -2.65, 0])
        if fixes.width > 12.5:
            fixes.scale_to_fit_width(12.5)
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.12) for f in fixes],
                              lag_ratio=0.25, run_time=1.1))
        self.say("Log positions and propensities, debias, or randomize a slice.")
        self.wait(1.2)
        self.finish(5)
        self.clear(head, rows, axis_lab, trap, fixes)

    # -- 06 exploration -----------------------------------------------------------------
    def explore_scene(self):
        self.mark("06")
        head = header("EXPLORATION", "Reserve a slice to learn, not just earn")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        slots = VGroup()
        for i in range(10):
            col = YELLOW if i == 7 else GREEN
            box = RoundedRectangle(corner_radius=0.12, width=1.02, height=1.5,
                                   stroke_color=col, stroke_width=3,
                                   fill_color=col, fill_opacity=0.16)
            box.move_to([-5.15 + i * 1.15, 0.75, 0])
            lab = txt("new" if i == 7 else f"#{i+1}", size=22, color=col,
                      weight=BOLD, font=MONO).move_to(box.get_center())
            slots.add(VGroup(box, lab))
        self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.15) for s in slots],
                              lag_ratio=0.08, run_time=1.4))
        self.say("Nine slots exploit what you know; one explores what you don't.")
        arrow = Arrow([3.6, -0.15, 0], [3.6, 0.32, 0], color=YELLOW,
                      stroke_width=5, buff=0, max_tip_length_to_length_ratio=0.3)
        # slot 8 (index 7) sits at x = -5.15 + 7*1.15 = 2.9
        arrow.move_to([2.9, -0.35, 0])
        alab = txt("explore: new / uncertain item", size=24,
                   color=YELLOW, weight=BOLD, font=MONO).move_to([2.9, -0.85, 0])
        self.play(Create(arrow), FadeIn(alab), run_time=0.7)
        cards = VGroup(
            chip("exploit → today's engagement", GREEN, w=5.6, h=0.72, size=26),
            chip("explore → information for tomorrow", YELLOW, w=5.9, h=0.72,
                 size=26),
        ).arrange(RIGHT, buff=0.4).move_to([0, -1.95, 0])
        if cards.width > 12.4:
            cards.scale_to_fit_width(12.4)
        self.play(FadeIn(cards, shift=UP * 0.12), run_time=0.8)
        note = txt("slice size is a tradeoff you measure — illustrative split shown",
                   size=22, color=MUTED, font=MONO).move_to([0, -2.7, 0])
        self.play(FadeIn(note), run_time=0.5)
        self.say("Exploration is buying information; price it, don't skip it.")
        self.wait(1.4)
        self.finish(6)
        self.clear(head, slots, arrow, alab, cards, note)

    # -- 07 A/B + guardrails ---------------------------------------------------------------
    def ab_scene(self):
        self.mark("07")
        head = header("ONLINE TRUTH", "A/B tests decide; guardrails protect")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        def arm(x, title, sub, col):
            card = panel(4.6, 2.2).move_to([x, 0.85, 0])
            rows = VGroup(txt(title, size=28, color=col, weight=BOLD, font=MONO),
                          txt(sub, size=23, color=MUTED))
            rows.arrange(DOWN, buff=0.25).move_to(card.get_center())
            return VGroup(card, rows)
        ctrl = arm(-3.2, "CONTROL", "current ranker", GREY)
        treat = arm(3.2, "TREATMENT", "new objective weights", GREEN)
        split = txt("users split at random", size=23, color=YELLOW,
                    weight=BOLD, font=MONO).move_to([0, 2.25, 0])
        self.play(FadeIn(split), FadeIn(ctrl, shift=UP * 0.15),
                  FadeIn(treat, shift=UP * 0.15), run_time=0.9)
        self.say("Offline metrics nominate; the online experiment decides.")
        primary = chip("primary: dwell / retention ↑ ?", BLUE, w=4.8, h=0.7,
                       size=25).move_to([-3.4, -0.85, 0])
        guards = VGroup(
            txt("guardrails — must not regress:", size=24, color=RED,
                weight=BOLD, font=MONO),
            txt("latency · hides · retention · crashes", size=24, font=MONO),
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([3.45, -0.85, 0])
        self.play(FadeIn(primary), FadeIn(guards), run_time=0.8)
        rollback = chip("pre-commit rollback criteria — before results arrive",
                        YELLOW, w=8.6, h=0.72, size=26).move_to([0, -2.15, 0])
        self.play(FadeIn(rollback), run_time=0.6)
        self.say("Watch latency, hides, retention — and know your rollback line.")
        self.wait(1.4)
        self.finish(7)
        self.clear(head, split, ctrl, treat, primary, guards, rollback)

    # -- 08 playbook -------------------------------------------------------------------------
    def playbook_scene(self):
        self.mark("08")
        head = header("THE INTERVIEW PLAYBOOK", "One skeleton for every design prompt")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 CLARIFY", "goal? users? scale?", BLUE),
            ("2 METRICS", "offline + online", PURPLE),
            ("3 DATA", "labels, logs, bias", ORANGE),
            ("4 FEATURES", "user · item · context", GREEN),
            ("5 MODEL", "baseline first", BLUE),
            ("6 SERVING", "funnel, latency", PURPLE),
            ("7 MONITOR", "drift, A/B, iterate", ORANGE),
        ]
        cards = VGroup()
        for i, (name, sub, col) in enumerate(steps):
            # two rows: 4 + 3, centered
            if i < 4:
                x, y = -4.65 + i * 3.1, 0.95
            else:
                x, y = -3.1 + (i - 4) * 3.1, -0.75
            card = panel(2.9, 1.35).move_to([x, y, 0])
            rows = VGroup(txt(name, size=24, color=col, weight=BOLD, font=MONO),
                          txt(sub, size=20, color=MUTED, font=MONO))
            rows.arrange(DOWN, buff=0.16).move_to(card.get_center())
            if rows.width > 2.7:
                rows.scale_to_fit_width(2.7)
                rows.move_to(card.get_center())
            cards.add(VGroup(card, rows))
        self.say("Clarify, metrics, data, features, model, serving, monitor.")
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards],
                              lag_ratio=0.16, run_time=2.4))
        note = txt("feed ranking, fraud, search, ads — same skeleton, new details",
                   size=25, color=YELLOW, weight=BOLD, font=MONO)
        if note.width > 12.2:
            note.scale_to_fit_width(12.2)
        note.move_to([0, -2.15, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.say("Say the skeleton out loud first; then fill in the details.")
        self.wait(1.6)
        self.finish(8)
        self.clear(head, cards, note)

    # -- 09 series arc --------------------------------------------------------------------------
    def arc_scene(self):
        self.mark("09")
        head = header("THE SERIES ARC", "Fifty topics, foundations to systems")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        blocks = [
            ("FOUNDATIONS", "1–8", BLUE), ("EVALUATION", "9–16", PURPLE),
            ("MODELS", "17–28", ORANGE), ("TRAINING", "29–36", GREEN),
            ("DATA", "37–42", YELLOW), ("SYSTEMS", "43–50", RED),
        ]
        steps = VGroup()
        for i, (name, rng, col) in enumerate(blocks):
            x = -5.25 + i * 2.1
            h = 1.1 + i * 0.42
            bar = Rectangle(width=1.8, height=h, stroke_color=col,
                            stroke_width=3, fill_color=col, fill_opacity=0.20)
            bar.move_to([x, -1.9 + h / 2, 0])
            lab = txt(name, size=19, color=col, weight=BOLD, font=MONO)
            if lab.width > 1.95:
                lab.scale_to_fit_width(1.95)
            lab.move_to([x, -2.25, 0])
            rng_t = txt(rng, size=22, color=INK, weight=BOLD, font=MONO)
            rng_t.move_to([x, -1.9 + h + 0.32, 0])
            steps.add(VGroup(bar, lab, rng_t))
        self.say("Foundations, evaluation, models, training, data, systems.")
        self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.2) for s in steps],
                              lag_ratio=0.18, run_time=2.2))
        note = txt("each layer answers the next interviewer follow-up",
                   size=25, color=MUTED, font=MONO).move_to([0, -2.78, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.say("Bias-variance to feed ranking: one connected story.")
        self.wait(1.6)
        self.finish(9)
        self.clear(head, steps, note)

    # -- 10 closing --------------------------------------------------------------------------------
    def closing_scene(self):
        self.mark("10")
        head = header("RECAP", "Funnel, objective, debias, explore, experiment")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        chips = VGroup(
            chip("funnel first", BLUE, w=2.9, h=0.7, size=25),
            chip("multi-objective", PURPLE, w=3.4, h=0.7, size=25),
            chip("debias logs", ORANGE, w=2.9, h=0.7, size=25),
            chip("explore", GREEN, w=2.2, h=0.7, size=25),
            chip("guarded A/B", YELLOW, w=2.9, h=0.7, size=25),
        ).arrange(RIGHT, buff=0.28).move_to([0, 1.15, 0])
        if chips.width > 12.5:
            chips.scale_to_fit_width(12.5)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chips],
                              lag_ratio=0.15, run_time=1.4))
        self.say("Funnel first, multi-objective score, debiased logs, guarded tests.")
        q = txt("Follow-up: rank for a brand-new user with zero history?",
                size=30, weight=BOLD)
        if q.width > 12.2:
            q.scale_to_fit_width(12.2)
        q.move_to([0, 0.05, 0])
        hint = txt("cold start: popularity + context, then explore and learn fast",
                   size=24, color=MUTED, font=MONO).move_to([0, -0.7, 0])
        self.play(FadeIn(q, shift=UP * 0.12), run_time=0.7)
        self.play(FadeIn(hint), run_time=0.6)
        self.say("Practice that cold-start follow-up out loud — playbook first.")
        end = txt("Feed Ranking + Interview Playbook — 50 / 50  •  thanks for watching",
                  size=24, color=YELLOW, weight=BOLD, font=MONO)
        if end.width > 12.2:
            end.scale_to_fit_width(12.2)
        end.move_to([0, -1.85, 0])
        self.play(FadeIn(end), run_time=0.7)
        self.wait(1.2)
        self.finish(10)
        self.clear(head, chips, q, hint, end, run_time=0.6)
        self.wait(0.2)
