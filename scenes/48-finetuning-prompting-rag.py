"""
ML Interview 50, #48: Fine-Tuning vs Prompting vs RAG.

Draft:  manim -ql ml48_finetuning_rag.py FinetuningRagVideo
Final:  manim -qh --frame_rate 30 ml48_finetuning_rag.py FinetuningRagVideo

No LaTeX, no TTS in scene: narration is on-screen captions here; the voiced
final muxes Kokoro af_heart (speed 1.0) segments from the manifest. That
voice is generic synthetic, not Megan's voice and not a clone of it.

Accuracy: LoRA parameter counts are computed in this file (d=4096 weight
matrix, rank r=8: full d*d vs adapters 2*d*r). Cost/latency bars in scene 7
are illustrative units, labelled as such on screen, not benchmarks. The
decision-matrix ratings are qualitative guidance. The stale-price example
and forgetting bars are schematic illustrations, labelled on screen.
"""
import os

from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Rectangle,
    RoundedRectangle, Scene, Text, VGroup,
)

BG = "#0B1020"; PANEL = "#151D33"; PANEL_EDGE = "#2A3656"; INK = "#F4F7FF"
MUTED = "#9AA7C7"; BLUE = "#4DA3FF"; ORANGE = "#FF9F43"; GREEN = "#3DDC84"
YELLOW = "#FFD166"; RED = "#FF6B6B"; PURPLE = "#C792FF"; GREY = "#8B96B5"
SANS = "Noto Sans"; MONO = "DejaVu Sans Mono"

# SEG[i] = Kokoro segment duration - 0.2s; the 0.6s clear between scenes
# gives a ~0.4s breath between spoken segments. (Filled after synthesis.)
SEG = [11.43, 13.71, 14.31, 13.79, 12.56, 12.66, 13.01, 11.83, 12.43, 12.07]

# LoRA toy (computed): one d x d weight matrix, rank-r adapters A (r x d), B (d x r)
D, R = 4096, 8
FULL_PARAMS = D * D                    # 16,777,216
LORA_PARAMS = 2 * D * R                # 65,536
LORA_FRAC = LORA_PARAMS / FULL_PARAMS  # 0.00390625
LORA_RATIO = FULL_PARAMS // LORA_PARAMS  # 256

# Illustrative cost units (scene 7) -- NOT benchmarks, labelled on screen
SETUP = [("Prompt", 1, BLUE), ("RAG", 4, GREEN), ("Fine-tune", 9, ORANGE)]
PER_CALL = [("Prompt", 6, BLUE), ("RAG", 5, GREEN), ("Fine-tune", 3, ORANGE)]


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


def lever_card(x, y, name, verb, sub, color, w=3.9, h=2.2):
    card = panel(w, h).move_to([x, y, 0])
    edge = RoundedRectangle(corner_radius=0.18, width=w, height=h,
                            stroke_color=color, stroke_width=3,
                            fill_opacity=0).move_to([x, y, 0])
    rows = VGroup(
        txt(name, size=32, color=color, weight=BOLD, font=MONO),
        txt(verb, size=27, weight=BOLD),
        txt(sub, size=22, color=MUTED),
    ).arrange(DOWN, buff=0.22).move_to([x, y, 0])
    if rows.width > w - 0.3:
        rows.scale_to_fit_width(w - 0.3)
    return VGroup(card, edge, rows)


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


class FinetuningRagVideo(BaseVideo):
    def construct(self):
        self.camera.background_color = BG
        self.caption = None
        self.seg_start = 0.0
        self.title_scene()      # 01 hook: three pains, three levers
        self.prompt_scene()     # 02 prompting / few-shot, frozen weights
        self.rag_scene()        # 03 RAG: external, updatable, citations
        self.tune_scene()       # 04 fine-tuning: weights move
        self.lora_scene()       # 05 LoRA param count (computed)
        self.matrix_scene()     # 06 decision matrix
        self.cost_scene()       # 07 cost / latency (illustrative)
        self.trap_scene()       # 08 trap: facts, staleness, forgetting
        self.framework_scene()  # 09 prompt first, RAG knowledge, tune behavior
        self.recap_scene()      # 10 recap + follow-up

    # -- 01 title / hook -----------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge = txt("ML INTERVIEW 50  •  #48", size=23, color=YELLOW,
                    weight=BOLD).move_to([0, 3.15, 0])
        title = txt("Fine-Tuning vs Prompting vs RAG", size=48, weight=BOLD)
        if title.width > 12.2:
            title.scale_to_fit_width(12.2)
        title.move_to([0, 2.45, 0])
        hook = txt("Wrong tone, stale policy, broken format — which lever fixes it?",
                   size=29, color=MUTED).move_to([0, 1.78, 0])
        pains = VGroup(
            chip("wrong tone", RED, w=3.4, h=0.68, size=26),
            chip("misses last week's policy", RED, w=4.6, h=0.68, size=26),
            chip("ignores your format", RED, w=3.9, h=0.68, size=26),
        ).arrange(RIGHT, buff=0.4).move_to([0, 0.95, 0])
        if pains.width > 12.6:
            pains.scale_to_fit_width(12.6)
        cards = VGroup(
            lever_card(-4.35, -0.95, "PROMPT", "steer the input",
                       "examples in context", BLUE),
            lever_card(0.0, -0.95, "RAG", "fetch knowledge",
                       "documents at query time", GREEN),
            lever_card(4.35, -0.95, "FINE-TUNE", "move the weights",
                       "train on many examples", ORANGE),
        )
        note = txt("three levers · three failure modes · picking wrong is costly",
                   size=24, color=YELLOW, weight=BOLD, font=MONO)
        note.move_to([0, -2.55, 0])
        self.play(FadeIn(badge, shift=DOWN * 0.2), run_time=0.6)
        self.play(FadeIn(title, shift=UP * 0.15), FadeIn(hook), run_time=0.9)
        self.say("Wrong tone, stale policy, broken format — which lever?")
        self.play(LaggedStart(*[FadeIn(p, shift=DOWN * 0.12) for p in pains],
                              lag_ratio=0.2, run_time=1.0))
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.18) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Prompt it, retrieve for it, or fine-tune it?")
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.4)
        self.finish(1)
        self.clear(badge, title, hook, pains, cards, note)

    # -- 02 prompting ----------------------------------------------------------
    def prompt_scene(self):
        self.mark("02")
        head = header("LEVER 1 · PROMPTING", "Few-shot: examples in context, zero training")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # prompt panel (left)
        ppan = panel(5.6, 4.2).move_to([-3.6, -0.35, 0])
        plines = VGroup(
            txt("PROMPT", size=24, color=BLUE, weight=BOLD, font=MONO),
            txt("Reply in one terse line.", size=24),
            txt('"refund?"  →  "Done. 3 days."', size=23, color=GREEN, font=MONO),
            txt('"shipping?"  →  "Fri. Tracked."', size=23, color=GREEN, font=MONO),
            txt('"warranty?"  →  ?', size=23, color=YELLOW, font=MONO),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT)
        if plines.width > 5.15:
            plines.scale_to_fit_width(5.15)
        plines.move_to(ppan.get_center())
        self.play(FadeIn(ppan), FadeIn(plines), run_time=0.9)
        self.say("Instructions plus worked examples steer the model in context.")
        arrow = Arrow([-0.65, 0.35, 0], [0.55, 0.35, 0], color=YELLOW,
                      stroke_width=6, buff=0.05,
                      max_tip_length_to_length_ratio=0.22)
        model = lever_card(2.85, 0.35, "MODEL", "weights frozen",
                           "nothing trained", GREY, w=4.2, h=2.0)
        out = chip('"2 years. Covered."', GREEN, w=4.2, h=0.72, size=26)
        out.move_to([2.85, -1.35, 0])
        self.play(Create(arrow), FadeIn(model), run_time=0.9)
        self.play(FadeIn(out, shift=DOWN * 0.12), run_time=0.6)
        self.say("Zero training — instant to try, easy to change.")
        # token meter: paid every request
        meter = VGroup(txt("tokens paid again on EVERY request:", size=23,
                           color=ORANGE, weight=BOLD, font=MONO))
        toks = VGroup(*[chip("tok", ORANGE, w=1.05, h=0.55, size=21)
                        for _ in range(6)]).arrange(RIGHT, buff=0.16)
        meter.add(toks)
        meter.arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([2.85, -2.35, 0])
        self.play(FadeIn(meter), run_time=0.7)
        self.wait(1.4)
        self.finish(2)
        self.clear(head, ppan, plines, arrow, model, out, meter)

    # -- 03 RAG ------------------------------------------------------------------
    def rag_scene(self):
        self.mark("03")
        head = header("LEVER 2 · RAG", "External knowledge, fetched at query time")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # document store (left)
        docs = VGroup()
        for i, (name, col) in enumerate([("policy v12", GREEN),
                                         ("price list", GREY),
                                         ("manual", GREY)]):
            d = chip(name, col, w=2.9, h=0.66, size=24)
            d.move_to([-5.15, 0.95 - i * 0.95, 0])
            docs.add(d)
        store_lab = txt("your documents", size=23, color=MUTED, font=MONO)
        store_lab.move_to([-5.15, 1.75, 0])
        upd = txt("edit doc → live,\nno retraining", size=23, color=GREEN,
                  weight=BOLD, font=MONO).move_to([-5.15, -1.95, 0])
        self.play(FadeIn(store_lab), FadeIn(docs), run_time=0.8)
        self.say("Knowledge stays outside the model, in your documents.")
        # retrieve: chunk travels to context
        chunk = chip("chunk: 'refunds in 30 days'", GREEN, w=4.4, h=0.68, size=23)
        chunk.move_to([-5.15, 0.95, 0])
        ctx = panel(4.9, 2.5).move_to([-0.55, 0.15, 0])
        ctx_lines = VGroup(
            txt("CONTEXT", size=23, color=GREEN, weight=BOLD, font=MONO),
            txt("question + retrieved chunks", size=23, color=MUTED),
        ).arrange(DOWN, buff=0.25).move_to([-0.55, 0.85, 0])
        a1 = Arrow([-3.55, 0.35, 0], [-3.15, 0.35, 0], color=YELLOW,
                   stroke_width=5, buff=0, max_tip_length_to_length_ratio=0.35)
        search_lab = txt("retrieve\ntop-k", size=21, color=YELLOW, weight=BOLD,
                         font=MONO).move_to([-3.35, -0.8, 0])
        self.play(FadeIn(ctx), FadeIn(ctx_lines), Create(a1),
                  FadeIn(search_lab), run_time=0.8)
        chunk_target = chunk.copy().move_to([-0.55, -0.25, 0])
        self.play(FadeIn(chunk), run_time=0.4)
        self.play(FadeTransform(chunk, chunk_target), run_time=1.0)
        chunk = chunk_target
        self.say("Relevant chunks are pasted into context at query time.")
        # model + cited answer (right)
        a2 = Arrow([2.05, 0.15, 0], [2.75, 0.15, 0], color=YELLOW,
                   stroke_width=6, buff=0, max_tip_length_to_length_ratio=0.28)
        model = lever_card(4.75, 0.75, "MODEL", "frozen", "reads context",
                           GREY, w=3.6, h=1.85)
        ans = VGroup(
            chip('"Refunds take 30 days. [1]"', GREEN, w=4.3, h=0.7, size=24),
            txt("[1] = policy v12, §4 — citable", size=22, color=MUTED,
                font=MONO),
        ).arrange(DOWN, buff=0.22).move_to([4.3, -1.15, 0])
        self.play(Create(a2), FadeIn(model), run_time=0.8)
        self.play(FadeIn(ans, shift=DOWN * 0.12), FadeIn(upd), run_time=0.8)
        self.say("Updatable without retraining — and answers can cite sources.")
        self.wait(1.4)
        self.finish(3)
        self.clear(head, docs, store_lab, upd, chunk, ctx, ctx_lines, a1,
                   search_lab, a2, model, ans)

    # -- 04 fine-tuning ------------------------------------------------------------
    def tune_scene(self):
        self.mark("04")
        head = header("LEVER 3 · FINE-TUNING", "Weights move until behavior is the default")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # training examples (left)
        ex = VGroup(txt("10k example replies", size=24, color=ORANGE,
                        weight=BOLD, font=MONO))
        for s in ['"Done. 3 days."', '"Fri. Tracked."', '"2 years. Covered."',
                  '"Sent. Check inbox."']:
            ex.add(chip(s, ORANGE, w=3.7, h=0.62, size=23))
        ex.arrange(DOWN, buff=0.26).move_to([-4.55, -0.25, 0])
        self.play(FadeIn(ex, shift=UP * 0.12), run_time=0.9)
        self.say("Train on many examples of the behavior you want.")
        # weight grid that shifts (center)
        wpan = panel(3.9, 3.6).move_to([-0.35, -0.1, 0])
        wlab = txt("WEIGHTS", size=24, color=ORANGE, weight=BOLD, font=MONO)
        wlab.move_to([-0.35, 1.35, 0])
        dots_before, dots_after = VGroup(), VGroup()
        for r in range(4):
            for c in range(6):
                x, y = -1.75 + c * 0.56, 0.62 - r * 0.56
                dots_before.add(Dot([x, y, 0], radius=0.11, color=GREY))
                shift = 0.16 if (r + c) % 2 == 0 else -0.13
                dots_after.add(Dot([x + shift, y + 0.1, 0], radius=0.11,
                                   color=ORANGE))
        grad = txt("gradient steps →", size=22, color=YELLOW, weight=BOLD,
                   font=MONO).move_to([-0.35, -1.55, 0])
        a1 = Arrow([-2.6, -0.1, 0], [-2.45, -0.1, 0], color=YELLOW,
                   stroke_width=5, buff=0, max_tip_length_to_length_ratio=0.5)
        self.play(FadeIn(wpan), FadeIn(wlab), FadeIn(dots_before), run_time=0.8)
        self.play(FadeTransform(dots_before, dots_after), FadeIn(grad),
                  run_time=1.3)
        dots = dots_after
        self.say("Gradient steps move the weights themselves.")
        # default behavior out (right)
        a2 = Arrow([1.75, -0.1, 0], [2.3, -0.1, 0], color=YELLOW,
                   stroke_width=6, buff=0, max_tip_length_to_length_ratio=0.28)
        out = VGroup(
            txt("short prompt in:", size=23, color=MUTED, font=MONO),
            chip('"warranty?"', BLUE, w=3.4, h=0.66, size=25),
            txt("terse style out, by default:", size=23, color=MUTED,
                font=MONO),
            chip('"2 years. Covered."', GREEN, w=3.9, h=0.7, size=25),
        ).arrange(DOWN, buff=0.28)
        if out.width > 4.3:
            out.scale_to_fit_width(4.3)
        out.move_to([4.55, 0.05, 0])
        cost = txt("each update = retrain + eval + redeploy", size=23,
                   color=RED, weight=BOLD, font=MONO).move_to([0, -2.5, 0])
        self.play(Create(a2), FadeIn(out), run_time=0.9)
        self.play(FadeIn(cost), run_time=0.6)
        self.say("Style becomes default — but updates mean retraining.")
        self.wait(1.4)
        self.finish(4)
        self.clear(head, ex, wpan, wlab, dots, grad, a1, a2, out, cost)

    # -- 05 LoRA ---------------------------------------------------------------------
    def lora_scene(self):
        self.mark("05")
        head = header("CHEAPER TUNING · LoRA", "Freeze the base, train tiny adapters")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # big frozen matrix + thin adapters (left)
        big = Rectangle(width=2.5, height=2.5, stroke_color=GREY,
                        stroke_width=3, fill_color=GREY, fill_opacity=0.18)
        big.move_to([-4.7, 0.25, 0])
        big_lab = VGroup(txt("W", size=34, color=GREY, weight=BOLD, font=MONO),
                         txt("4096 × 4096\nfrozen", size=22, color=MUTED,
                             font=MONO)).arrange(DOWN, buff=0.18)
        big_lab.move_to(big.get_center())
        plus = txt("+", size=36, color=YELLOW, weight=BOLD).move_to([-3.15, 0.25, 0])
        mat_b = Rectangle(width=0.42, height=2.5, stroke_color=ORANGE,
                          stroke_width=3, fill_color=ORANGE, fill_opacity=0.45)
        mat_b.move_to([-2.55, 0.25, 0])
        mat_a = Rectangle(width=2.5, height=0.42, stroke_color=ORANGE,
                          stroke_width=3, fill_color=ORANGE, fill_opacity=0.45)
        mat_a.move_to([-1.0, 1.05, 0])
        b_lab = txt("B\n4096×8", size=20, color=ORANGE, weight=BOLD, font=MONO)
        b_lab.move_to([-2.55, -1.35, 0])
        a_lab = txt("A  8×4096", size=20, color=ORANGE, weight=BOLD, font=MONO)
        a_lab.move_to([-1.0, 1.55, 0])
        r_lab = txt("rank r = 8", size=24, color=YELLOW, weight=BOLD, font=MONO)
        r_lab.move_to([-3.4, -2.15, 0])
        self.play(FadeIn(big), FadeIn(big_lab), run_time=0.8)
        self.say("LoRA freezes the big weight matrix entirely.")
        self.play(FadeIn(plus), FadeIn(mat_b), FadeIn(mat_a), FadeIn(b_lab),
                  FadeIn(a_lab), FadeIn(r_lab), run_time=0.9)
        self.say("Only two thin adapter matrices per layer train.")
        # computed counts (right)
        counts = VGroup(
            txt(f"full matrix: 4096² = {FULL_PARAMS:,}", size=25, color=GREY,
                weight=BOLD, font=MONO),
            txt(f"adapters: 2·4096·8 = {LORA_PARAMS:,}", size=25, color=ORANGE,
                weight=BOLD, font=MONO),
            chip(f"{LORA_FRAC:.2%} of params · {LORA_RATIO}× fewer", GREEN,
                 w=5.2, h=0.72, size=26),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([3.6, 1.05, 0])
        if counts.width > 6.2:
            counts.scale_to_fit_width(6.2)
        self.play(FadeIn(counts, shift=UP * 0.12), run_time=0.9)
        # 16x16 = 256 dots, 1 orange: exact visual of 1/256
        grid = VGroup()
        for r in range(16):
            for c in range(16):
                col = ORANGE if (r, c) == (0, 0) else GREY
                grid.add(Dot([1.55 + c * 0.21, -0.15 - r * 0.135, 0],
                             radius=0.045, color=col))
        grid_lab = txt("1 orange in 256 = adapter share",
                       size=21, color=MUTED, font=MONO).move_to([3.1, -2.5, 0])
        swap = txt("adapters\nswap per\ntask", size=22, color=GREEN,
                   weight=BOLD, font=MONO).move_to([5.75, -1.1, 0])
        self.play(LaggedStart(*[FadeIn(d) for d in grid], lag_ratio=0.004,
                              run_time=1.2))
        self.play(FadeIn(grid_lab), FadeIn(swap), run_time=0.6)
        self.say("Under half a percent trainable — and adapters can swap.")
        self.wait(1.4)
        self.finish(5)
        self.clear(head, big, big_lab, plus, mat_b, mat_a, b_lab, a_lab,
                   r_lab, counts, grid, grid_lab, swap)

    # -- 06 decision matrix --------------------------------------------------------------
    def matrix_scene(self):
        self.mark("06")
        head = header("DECISION MATRIX", "Match the lever to the pain")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cols = [("PROMPT", BLUE, -1.55), ("RAG", GREEN, 1.55),
                ("FINE-TUNE", ORANGE, 4.65)]
        col_heads = VGroup(*[txt(name, size=25, color=col, weight=BOLD,
                                 font=MONO).move_to([x, 1.72, 0])
                             for name, col, x in cols])
        rows_data = [
            ("fresh / private knowledge", ["weak", "STRONG", "weak"]),
            ("style & format consistency", ["mixed", "weak", "STRONG"]),
            ("little data, fast to test", ["STRONG", "mixed", "weak"]),
            ("low serving overhead*", ["mixed", "weak", "STRONG"]),
        ]
        cell_col = {"STRONG": GREEN, "mixed": YELLOW, "weak": RED}
        row_groups = []
        for i, (label, cells) in enumerate(rows_data):
            y = 0.95 - i * 0.92
            g = VGroup()
            lab = txt(label, size=24, weight=BOLD)
            if lab.width > 3.3:
                lab.scale_to_fit_width(3.3)
            lab.move_to([-4.8, y, 0])
            g.add(lab)
            for (name, col, x), val in zip(cols, cells):
                g.add(chip(val, cell_col[val], w=2.35, h=0.62, size=23)
                      .move_to([x, y, 0]))
            row_groups.append(g)
        foot = txt("*qualitative guidance; tuned models can use shorter prompts",
                   size=21, color=MUTED, font=MONO).move_to([0, -2.62, 0])
        self.play(FadeIn(col_heads), run_time=0.6)
        captions = ["Fresh knowledge? Retrieval wins.",
                    "Consistent style? Tuning wins.",
                    "Little data, fast test? Prompting wins.",
                    "Serving overhead favors a tuned, short prompt."]
        for g, cap in zip(row_groups, captions):
            self.play(FadeIn(g, shift=RIGHT * 0.15), run_time=0.75)
            self.say(cap, run_time=0.4)
        self.play(FadeIn(foot), run_time=0.5)
        self.wait(1.2)
        self.finish(6)
        self.clear(head, col_heads, foot, *row_groups)

    # -- 07 cost / latency (illustrative) ---------------------------------------------------
    def cost_scene(self):
        self.mark("07")
        head = header("COST & LATENCY", "Pay upfront, or pay every call?")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        warn = chip("illustrative units — not benchmarks", YELLOW, w=6.2,
                    h=0.66, size=24).move_to([0, 1.88, 0])
        self.play(FadeIn(warn), run_time=0.6)

        def bar_group(title, data, cx, note):
            g = VGroup(txt(title, size=25, color=YELLOW, weight=BOLD,
                           font=MONO).move_to([cx, 1.28, 0]))
            bars = []
            for i, (name, val, col) in enumerate(data):
                x = cx - 1.55 + i * 1.55
                h = 0.26 * val
                bar = Rectangle(width=1.05, height=h, stroke_color=col,
                                stroke_width=2, fill_color=col,
                                fill_opacity=0.75)
                bar.move_to([x, -1.55 + h / 2, 0])
                bars.append(bar)
                g.add(txt(name, size=21, color=col, weight=BOLD, font=MONO)
                      .move_to([x, -1.88, 0]))
                g.add(txt(str(val), size=23, color=col, weight=BOLD, font=MONO)
                      .move_to([x, -1.55 + h + 0.28, 0]))
            g.add(txt(note, size=21, color=MUTED, font=MONO)
                  .move_to([cx, -2.38, 0]))
            return g, bars

        left, lbars = bar_group("SETUP COST", SETUP, -3.3,
                                "tuning pays upfront")
        right, rbars = bar_group("PER-CALL OVERHEAD", PER_CALL, 3.3,
                                 "prompt tokens / search step")
        axis_l = Line([-5.9, -1.55, 0], [-0.7, -1.55, 0], color=PANEL_EDGE,
                      stroke_width=3)
        axis_r = Line([0.7, -1.55, 0], [5.9, -1.55, 0], color=PANEL_EDGE,
                      stroke_width=3)
        self.play(FadeIn(left), FadeIn(axis_l), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in lbars],
                              lag_ratio=0.2, run_time=1.0))
        self.say("Setup: prompting is cheapest, tuning is the investment.")
        self.play(FadeIn(right), FadeIn(axis_r), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in rbars],
                              lag_ratio=0.2, run_time=1.0))
        self.say("Per call: long prompts and search steps add up.")
        self.wait(1.4)
        self.finish(7)
        self.clear(head, warn, left, right, axis_l, axis_r, *lbars, *rbars)

    # -- 08 trap --------------------------------------------------------------------------------
    def trap_scene(self):
        self.mark("08")
        head = header("THE CLASSIC TRAP", "Fine-tuning to teach facts")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        # left: stale fact
        lpan = panel(6.0, 4.3).move_to([-3.35, -0.35, 0])
        ltitle = txt("facts go stale", size=26, color=RED, weight=BOLD,
                     font=MONO).move_to([-3.35, 1.42, 0])
        fact_old = chip("trained Jan: 'price = $49'", GREY, w=4.9, h=0.68,
                        size=24).move_to([-3.35, 0.65, 0])
        fact_new = chip("June reality: price = $59", GREEN, w=4.9, h=0.68,
                        size=24).move_to([-3.35, -0.25, 0])
        ans = chip('model: "It is $49." (confident)', RED, w=5.3, h=0.7,
                   size=24).move_to([-3.35, -1.25, 0])
        schem = txt("schematic example", size=20, color=MUTED, font=MONO)
        schem.move_to([-3.35, -2.15, 0])
        self.play(FadeIn(lpan), FadeIn(ltitle), FadeIn(fact_old), run_time=0.8)
        self.say("Bake facts into weights and they freeze in time.")
        self.play(FadeIn(fact_new), FadeIn(ans), FadeIn(schem), run_time=0.8)
        self.say("The world moves; the model hallucinates, confidently.")
        # right: catastrophic forgetting (schematic bars)
        rpan = panel(6.0, 4.3).move_to([3.35, -0.35, 0])
        rtitle = txt("catastrophic forgetting", size=26, color=RED,
                     weight=BOLD, font=MONO).move_to([3.35, 1.42, 0])
        self.play(FadeIn(rpan), FadeIn(rtitle), run_time=0.7)
        skills = [("support tone", 0.55, 0.95, ORANGE),
                  ("math skill", 0.9, 0.45, BLUE),
                  ("general chat", 0.85, 0.55, PURPLE)]
        bars, labs = VGroup(), VGroup()
        for i, (name, before, after, col) in enumerate(skills):
            y = 0.62 - i * 0.95
            labs.add(txt(name, size=22, font=MONO).move_to([1.85, y, 0]))
            bg = Rectangle(width=2.6, height=0.34, stroke_color=PANEL_EDGE,
                           stroke_width=1.5, fill_color=PANEL_EDGE,
                           fill_opacity=0.35).move_to([4.35, y, 0])
            fg = Rectangle(width=2.6 * after, height=0.34, stroke_color=col,
                           stroke_width=1.5, fill_color=col, fill_opacity=0.85)
            fg.move_to([4.35 - 1.3 + 1.3 * after, y, 0])
            tick = Line([4.35 - 1.3 + 2.6 * before, y - 0.26, 0],
                        [4.35 - 1.3 + 2.6 * before, y + 0.26, 0],
                        color=YELLOW, stroke_width=4)
            bars.add(bg, fg, tick)
        legend = txt("bar = after heavy tuning · tick = before (schematic)",
                     size=20, color=MUTED, font=MONO).move_to([3.35, -2.15, 0])
        if legend.width > 5.7:
            legend.scale_to_fit_width(5.7)
        self.play(FadeIn(labs), FadeIn(bars), FadeIn(legend), run_time=0.9)
        self.say("Heavy tuning can erase skills you never meant to lose.")
        fix = chip("facts → RAG (update the doc, not the weights)", GREEN,
                   w=9.6, h=0.62, size=25).move_to([0, -2.74, 0])
        self.play(FadeIn(fix), run_time=0.6)
        self.wait(1.2)
        self.finish(8)
        self.clear(head, lpan, ltitle, fact_old, fact_new, ans, schem, rpan,
                   rtitle, labs, bars, legend, fix)

    # -- 09 framework -----------------------------------------------------------------------------
    def framework_scene(self):
        self.mark("09")
        head = header("THE FRAMEWORK", "Prompt first · RAG for knowledge · tune for behavior")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        steps = [
            ("1 · PROMPT FIRST", "cheapest to test — hours, not weeks", BLUE,
             -4.35, -1.3),
            ("2 · RAG FOR KNOWLEDGE", "fresh, private, citable facts", GREEN,
             0.0, -0.45),
            ("3 · TUNE FOR BEHAVIOR", "style/format prompting can't hold", ORANGE,
             4.35, 0.4),
        ]
        cards = []
        for name, sub, col, x, y in steps:
            card = panel(4.05, 2.5).move_to([x, y, 0])
            edge = RoundedRectangle(corner_radius=0.18, width=4.05, height=2.5,
                                    stroke_color=col, stroke_width=3,
                                    fill_opacity=0).move_to([x, y, 0])
            rows = VGroup(txt(name, size=26, color=col, weight=BOLD, font=MONO),
                          txt(sub, size=23, color=MUTED))
            rows.arrange(DOWN, buff=0.3).move_to([x, y, 0])
            if rows.width > 3.75:
                rows.scale_to_fit_width(3.75)
            cards.append(VGroup(card, edge, rows))
        arrows = VGroup(
            Arrow([-2.25, -0.85, 0], [-2.15, -0.45, 0], color=YELLOW,
                  stroke_width=5, buff=0, max_tip_length_to_length_ratio=0.4),
            Arrow([2.15, 0.0, 0], [2.25, 0.4, 0], color=YELLOW,
                  stroke_width=5, buff=0, max_tip_length_to_length_ratio=0.4),
        )
        gates = VGroup(
            txt("still failing\nevals?", size=21, color=YELLOW, weight=BOLD,
                font=MONO).move_to([-2.9, 0.55, 0]),
            txt("style still\nunstable?", size=21, color=YELLOW, weight=BOLD,
                font=MONO).move_to([1.45, 1.35, 0]),
        )
        caps = ["Prompt first: cheapest to test.",
                "Add retrieval when knowledge is the gap.",
                "Tune only when behavior must become default."]
        for card, cap in zip(cards, caps):
            self.play(FadeIn(card, shift=UP * 0.18), run_time=0.8)
            self.say(cap, run_time=0.4)
        self.play(FadeIn(arrows), FadeIn(gates), run_time=0.7)
        note = txt("each step must earn the next — measure before you escalate",
                   size=24, color=YELLOW, weight=BOLD, font=MONO)
        note.move_to([0, -2.82, 0])
        self.play(FadeIn(note), run_time=0.6)
        self.wait(1.2)
        self.finish(9)
        self.clear(head, arrows, gates, note, *cards)

    # -- 10 recap ------------------------------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head = header("RECAP", "Steer, inform, reshape")
        self.play(FadeIn(head, shift=DOWN * 0.15), run_time=0.6)
        cards = VGroup(
            lever_card(-4.35, 0.55, "PROMPT", "steers", "input only · frozen",
                       BLUE, h=2.0),
            lever_card(0.0, 0.55, "RAG", "informs", "external · citable",
                       GREEN, h=2.0),
            lever_card(4.35, 0.55, "FINE-TUNE", "reshapes", "weights · default",
                       ORANGE, h=2.0),
        )
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.18) for c in cards],
                              lag_ratio=0.25, run_time=1.2))
        self.say("Prompting steers, retrieval informs, tuning reshapes.")
        qpan = panel(11.8, 1.7).move_to([0, -1.55, 0])
        q = VGroup(
            txt("Follow-up: a support bot needs today's prices AND a strict tone.",
                size=27, weight=BOLD),
            txt("Which two levers — and in what order?", size=26, color=YELLOW,
                weight=BOLD),
        ).arrange(DOWN, buff=0.24).move_to(qpan.get_center())
        if q.width > 11.3:
            q.scale_to_fit_width(11.3)
        self.play(FadeIn(qpan), FadeIn(q), run_time=0.8)
        self.say("Match the lever to the failure. How would you answer?")
        end = txt("Fine-Tuning vs Prompting vs RAG — 48 / 50", size=23,
                  color=MUTED, font=MONO).move_to([0, -2.85, 0])
        self.play(FadeIn(end), run_time=0.5)
        self.finish(10)
        self.clear(head, cards, qpan, q, end, run_time=0.6)
        self.wait(0.2)
