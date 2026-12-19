"""
ML Interview 50, #44: Ranking Metrics: NDCG, MAP, MRR.
Draft: manim -ql ml44_ranking_metrics.py RankingMetricsVideo
Final: manim -qh --frame_rate 30 ml44_ranking_metrics.py RankingMetricsVideo
No LaTeX. Narration: Kokoro af_heart generic synthetic voice, not Megan's
voice and not a clone. All metric values computed with numpy below from the
stated graded relevance lists; click-bias bars in scene 10 are schematic
(flagged on screen), not measured data.
"""
import math, os
import numpy as np
from manim import (BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create,
                   DashedLine, Dot, FadeIn, FadeOut, FadeTransform,
                   LaggedStart, Line, Rectangle, RoundedRectangle, Scene,
                   Text, Transform, VGroup, VMobject, Write)

BG="#0B1020"; PANEL="#151D33"; PANEL_EDGE="#2A3656"; INK="#F4F7FF"
MUTED="#9AA7C7"; BLUE="#4DA3FF"; ORANGE="#FF9F43"; GREEN="#3DDC84"
YELLOW="#FFD166"; RED="#FF6B6B"; PURPLE="#C792FF"; GREY="#8B96B5"
SANS="Noto Sans"; MONO="DejaVu Sans Mono"
SEG=[9.98,12.39,12.83,11.32,13.82,11.55,11.79,11.04,10.64,11.81]  # Kokoro dur - 0.2

def txt(s,size=30,color=INK,weight=None,font=SANS):
    return Text(s,font=font,font_size=size,color=color,
                weight=weight if weight else "NORMAL")
def panel(w,h):
    return RoundedRectangle(corner_radius=0.18,width=w,height=h,
        stroke_color=PANEL_EDGE,stroke_width=2,fill_color=PANEL,fill_opacity=0.92)
def caption_bar(text):
    bar=RoundedRectangle(corner_radius=0.16,width=12.4,height=0.66,
        stroke_color=PANEL_EDGE,stroke_width=1.5,fill_color="#0E1528",fill_opacity=0.95)
    bar.move_to([0,-3.42,0]); t=txt(text,size=27)
    if t.width>11.9: t.scale_to_fit_width(11.9)
    t.move_to(bar.get_center()); return VGroup(bar,t)
def header(title):
    k=txt("ML INTERVIEW 50 • #44",size=22,color=YELLOW,weight=BOLD)
    k.to_edge(LEFT,buff=0.65).shift(UP*3.32)
    t=txt(title,size=40,weight=BOLD)
    if t.width>12.4: t.scale_to_fit_width(12.4)
    t.next_to(k,DOWN,buff=0.12,aligned_edge=LEFT)
    rule=Line(LEFT*6.45,RIGHT*6.45,color=PANEL_EDGE,stroke_width=2)
    rule.next_to(t,DOWN,buff=0.22); return VGroup(k,t,rule)
def chip(value,color,w=2.6,h=0.72,size=27):
    box=RoundedRectangle(corner_radius=0.12,width=w,height=h,stroke_color=color,
        stroke_width=3,fill_color=color,fill_opacity=0.16)
    lab=txt(str(value),size=size,weight=BOLD,font=MONO)
    if lab.width>w-0.12: lab.scale_to_fit_width(w-0.12)
    lab.move_to(box.get_center()); return VGroup(box,lab)

# ---- computed metrics (numpy) ----
REL=np.array([3,0,2,1,0,2,1,0],dtype=float)
def dcg_terms(r):
    r=np.asarray(r,dtype=float); i=np.arange(1,len(r)+1)
    return (2.0**r-1.0)/np.log2(i+1)
TERMS=dcg_terms(REL); DCG=float(TERMS.sum())
IDEAL=np.sort(REL)[::-1]; ITERMS=dcg_terms(IDEAL); IDCG=float(ITERMS.sum())
NDCG=DCG/IDCG
BIN=(REL>=1).astype(int); NREL=int(BIN.sum())
def prec_at(k): return float(BIN[:k].sum()/k)
def rec_at(k): return float(BIN[:k].sum()/NREL)
def ap_of(r):
    b=(np.asarray(r)>=1).astype(float)
    prec=np.cumsum(b)/np.arange(1,len(b)+1)
    return prec[b.astype(bool)], float(prec[b.astype(bool)].mean())
AP_PRECS,AP=ap_of(REL)
Q2=np.array([0,0,1,0,1,1]); Q3=np.array([0,1,1,0,1])
_,AP2=ap_of(Q2); _,AP3=ap_of(Q3)
MAP=float(np.mean([AP,AP2,AP3]))
def rr_of(r):
    idx=np.flatnonzero(np.asarray(r)>=1); return 1.0/(idx[0]+1)
RR1,RR2,RR3=rr_of(REL),rr_of(Q2),rr_of(Q3)
MRR=float(np.mean([RR1,RR2,RR3]))
SWAP=REL.copy(); SWAP[1],SWAP[5]=SWAP[5],SWAP[1]
NDCG_S=float(dcg_terms(SWAP).sum()/IDCG); _,AP_S=ap_of(SWAP); RR_S=rr_of(SWAP)
REL_COL={3:GREEN,2:BLUE,1:YELLOW,0:GREY}

def rel_cards(rel,y=0.6,w=1.32,h=1.6,gap=0.17,show_rank=True):
    n=len(rel); total=n*w+(n-1)*gap; x0=-total/2+w/2; cards=[]
    for i,r in enumerate(rel):
        r=int(r); col=REL_COL[r]
        box=RoundedRectangle(corner_radius=0.14,width=w,height=h,stroke_color=col,
            stroke_width=3,fill_color=col,fill_opacity=0.16 if r else 0.05)
        box.move_to([x0+i*(w+gap),y,0])
        big=txt(str(r),size=52,color=col,weight=BOLD,font=MONO).move_to(box.get_center()+UP*0.18)
        lab=txt("rel",size=19,color=MUTED,font=MONO).move_to(box.get_center()+DOWN*(h/2-0.24))
        parts=[box,big,lab]
        if show_rank:
            parts.append(txt(f"#{i+1}",size=22,color=MUTED,weight=BOLD,font=MONO)
                         .move_to([box.get_center()[0],y+h/2+0.3,0]))
        cards.append(VGroup(*parts))
    return cards

def binary_row(rel,y,x0=-2.2,cell=0.62,highlight_first=False):
    g=VGroup(); first_done=False
    for i,r in enumerate(rel):
        relv=int(r)>=1; col=GREEN if relv else GREY
        box=RoundedRectangle(corner_radius=0.09,width=cell,height=cell,stroke_color=col,
            stroke_width=2.5,fill_color=col,fill_opacity=0.22 if relv else 0.05)
        box.move_to([x0+i*(cell+0.13),y,0])
        mark=txt("✓" if relv else "·",size=30,color=col,weight=BOLD).move_to(box.get_center())
        g.add(VGroup(box,mark))
        if highlight_first and relv and not first_done:
            ring=Circle(radius=cell*0.72,color=YELLOW,stroke_width=4).move_to(box.get_center())
            g.add(ring); first_done=True
    return g

class BaseVideo(Scene):
    def mark(self,label):
        self.seg_start=self.time
        if os.environ.get("LC_MARK"): print(f"MARK {label} {self.time:.2f}",flush=True)
    def finish(self,idx):
        rem=self.seg_start+SEG[idx-1]-self.time
        if rem>0.05: self.wait(rem)
    def say(self,text,run_time=0.45):
        new=caption_bar(text)
        if self.caption is None: self.play(FadeIn(new,shift=UP*0.15),run_time=run_time)
        else: self.play(FadeTransform(self.caption,new),run_time=run_time)
        self.caption=new
    def clear(self,*groups,run_time=0.6):
        anims=[FadeOut(g,shift=UP*0.2) for g in groups if g is not None]
        if self.caption is not None:
            anims.append(FadeOut(self.caption)); self.caption=None
        if anims: self.play(*anims,run_time=run_time)

class RankingMetricsVideo(BaseVideo):
    def construct(self):
        self.camera.background_color=BG; self.caption=None; self.seg_start=0.0
        self.s01(); self.s02(); self.s03(); self.s04(); self.s05()
        self.s06(); self.s07(); self.s08(); self.s09(); self.s10()

    def s01(self):
        self.mark("01")
        badge=txt("ML INTERVIEW 50 • #44",size=23,color=YELLOW,weight=BOLD).move_to([0,3.15,0])
        title=txt("Ranking Metrics",size=56,weight=BOLD).move_to([0,2.45,0])
        sub=txt("NDCG  •  MAP  •  MRR",size=34,color=BLUE,weight=BOLD,font=MONO).move_to([0,1.72,0])
        cards=rel_cards(REL,y=-0.15)
        note=txt("graded relevance:  3 = perfect · 2 = good · 1 = ok · 0 = irrelevant",
                 size=26,color=MUTED).move_to([0,-1.55,0])
        hook=txt("Same hits, different order — how much better is one ranking?",
                 size=28,color=YELLOW,weight=BOLD).move_to([0,-2.35,0])
        self.play(FadeIn(badge,shift=DOWN*0.2),Write(title),run_time=0.9)
        self.play(FadeIn(sub,shift=UP*0.12),run_time=0.6)
        self.play(LaggedStart(*[FadeIn(c,shift=UP*0.25) for c in cards],lag_ratio=0.12,run_time=1.6))
        self.say("Hits are not equally good: grade them 3, 2, 1, 0.")
        self.play(FadeIn(note),FadeIn(hook,shift=UP*0.12),run_time=0.8)
        self.wait(2.0); self.finish(1)
        self.clear(badge,title,sub,note,hook,*cards)

    def s02(self):
        self.mark("02")
        head=header("Precision@k and Recall@k: the simple start")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        cards=rel_cards(REL,y=1.05,h=1.35)
        self.play(LaggedStart(*[FadeIn(c,shift=UP*0.2) for c in cards],lag_ratio=0.08,run_time=1.1))
        # bracket under top 3
        xs=[c[0].get_center()[0] for c in cards]
        br=VGroup(Line([xs[0]-0.66,-0.02,0],[xs[2]+0.66,-0.02,0],color=ORANGE,stroke_width=5),
                  txt("top 3 (k = 3)",size=23,color=ORANGE,weight=BOLD,font=MONO).move_to([(xs[0]+xs[2])/2,-0.38,0]))
        self.play(Create(br[0]),FadeIn(br[1]),run_time=0.7)
        self.say("Top 3 holds 2 relevant items, out of 5 relevant in total.")
        c1=chip(f"P@3 = 2/3 = {prec_at(3):.2f}",GREEN,w=3.6).move_to([-3.3,-1.25,0])
        c2=chip(f"R@3 = 2/5 = {rec_at(3):.2f}",BLUE,w=3.6).move_to([3.3,-1.25,0])
        d1=txt("fraction of top k\nthat is relevant",size=23,color=MUTED).move_to([-3.3,-2.15,0])
        d2=txt("fraction of all relevant\nthat you found",size=23,color=MUTED).move_to([3.3,-2.15,0])
        self.play(FadeIn(c1,shift=UP*0.12),FadeIn(d1),run_time=0.7)
        self.play(FadeIn(c2,shift=UP*0.12),FadeIn(d2),run_time=0.7)
        warn=txt("limits: order inside top k is invisible · rel 3 counts same as rel 1",
                 size=25,color=RED,weight=BOLD).move_to([0,-2.85,0])
        self.say("But swapping ranks 1 and 3 changes neither number.")
        self.play(FadeIn(warn,shift=UP*0.1),run_time=0.6)
        self.wait(1.6); self.finish(2)
        self.clear(head,br,c1,c2,d1,d2,warn,*cards)

    def s03(self):
        self.mark("03")
        head=header("DCG: graded gain, discounted by rank")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        formula=txt("DCG = Σ  (2^rel − 1) / log₂(rank + 1)",size=30,color=YELLOW,weight=BOLD,font=MONO)
        formula.move_to([-2.2,1.85,0])
        self.play(Write(formula),run_time=1.0)
        self.say("Gain grows with relevance; the log discount shrinks with rank.")
        oy=-2.0; maxh=2.35; bw=1.05; gap=0.42; ox=-5.55
        axis=Line([ox-0.5,oy,0],[ox+8*(bw+gap),oy,0],color=PANEL_EDGE,stroke_width=3)
        self.play(Create(axis),run_time=0.4)
        bars=[]; labs=VGroup()
        for i,(r,t) in enumerate(zip(REL,TERMS)):
            h=max(t/TERMS.max()*maxh,0.05); col=REL_COL[int(r)]
            bar=Rectangle(width=bw,height=h,stroke_color=col,stroke_width=2,
                          fill_color=col,fill_opacity=0.78)
            cx=ox+i*(bw+gap)+bw/2; bar.move_to([cx,oy+h/2,0]); bars.append(bar)
            labs.add(txt(f"{t:.2f}",size=23,color=col,weight=BOLD,font=MONO).move_to([cx,oy+h+0.28,0]))
            labs.add(txt(f"#{i+1}\nrel {int(r)}",size=18,color=MUTED,font=MONO).move_to([cx,oy-0.42,0]))
        self.play(LaggedStart(*[FadeIn(b,shift=UP*0.3) for b in bars],lag_ratio=0.16,run_time=2.2))
        self.play(FadeIn(labs),run_time=0.6)
        self.say("Term by term: 7.00, 0, 1.50, 0.43, 0, 1.07, 0.33, 0.")
        total=chip(f"DCG = {DCG:.2f}",GREEN,w=3.2,h=0.8,size=30).move_to([4.85,1.85,0])
        # formula may collide: shift formula left first
        self.play(FadeIn(total,shift=UP*0.12),run_time=0.8)
        note=txt("rank 1 rel 3 alone contributes 7.00 of the total",size=22,color=MUTED).move_to([0,-2.98,0])
        self.play(FadeIn(note),run_time=0.5)
        self.wait(1.6); self.finish(3)
        self.clear(head,formula,axis,labs,total,note,*bars)

    def s04(self):
        self.mark("04")
        head=header("NDCG: divide by the ideal ranking")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        lab_a=txt("actual",size=24,color=ORANGE,weight=BOLD,font=MONO).move_to([-5.9,1.55,0])
        cards_a=rel_cards(REL,y=1.55,w=1.08,h=1.15,gap=0.14,show_rank=False)
        # shift row right to leave room for label
        for c in cards_a: c.shift(RIGHT*0.55)
        self.play(FadeIn(lab_a),LaggedStart(*[FadeIn(c,shift=UP*0.15) for c in cards_a],lag_ratio=0.07,run_time=1.0))
        self.say("Sort the same relevance grades descending: the ideal list.")
        lab_i=txt("ideal",size=24,color=GREEN,weight=BOLD,font=MONO).move_to([-5.9,0.05,0])
        cards_i=rel_cards(IDEAL,y=0.05,w=1.08,h=1.15,gap=0.14,show_rank=False)
        for c in cards_i: c.shift(RIGHT*0.55)
        arrow=Arrow([0,0.85,0],[0,0.72,0],color=YELLOW,stroke_width=5,buff=0)
        self.play(FadeIn(lab_i),LaggedStart(*[FadeIn(c,shift=DOWN*0.15) for c in cards_i],lag_ratio=0.07,run_time=1.0))
        c1=chip(f"DCG = {DCG:.2f}",ORANGE,w=3.3).move_to([-4.1,-1.35,0])
        c2=chip(f"ideal DCG = {IDCG:.2f}",GREEN,w=3.9).move_to([0.1,-1.35,0])
        c3=chip(f"NDCG = {NDCG:.2f}",YELLOW,w=3.4,h=0.85,size=31).move_to([4.35,-1.35,0])
        self.play(FadeIn(c1),FadeIn(c2),run_time=0.7)
        self.say(f"NDCG = {DCG:.2f} / {IDCG:.2f} = {NDCG:.2f}: near-perfect, not perfect.")
        self.play(FadeIn(c3,scale=0.9),run_time=0.6)
        # 0..1 scale
        sx0,sx1,sy=-4.6,4.6,-2.45
        scale=VGroup(Line([sx0,sy,0],[sx1,sy,0],color=PANEL_EDGE,stroke_width=5),
                     Line([sx0,sy,0],[sx0+(sx1-sx0)*NDCG,sy,0],color=YELLOW,stroke_width=9),
                     txt("0",size=22,color=MUTED,font=MONO).move_to([sx0,sy-0.35,0]),
                     txt("1 = ideal order",size=22,color=GREEN,font=MONO).move_to([sx1-0.6,sy-0.35,0]),
                     Dot([sx0+(sx1-sx0)*NDCG,sy,0],radius=0.11,color=YELLOW))
        self.play(FadeIn(scale),run_time=0.8)
        self.wait(1.8); self.finish(4)
        self.clear(head,lab_a,lab_i,c1,c2,c3,scale,*cards_a,*cards_i)

    def s05(self):
        self.mark("05")
        head=header("Average Precision: precision at each hit")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        cards=rel_cards(REL,y=1.35,h=1.3)
        self.play(LaggedStart(*[FadeIn(c,shift=UP*0.18) for c in cards],lag_ratio=0.08,run_time=1.1))
        self.say("Binary now: rel 1 or more is a hit, rel 0 is a miss.")
        xs=[c[0].get_center()[0] for c in cards]
        hits=[i for i in range(8) if BIN[i]]
        prec_chips=[]
        for j,i in enumerate(hits):
            p=AP_PRECS[j]
            cy=-0.05 if j%2==0 else -0.88
            ch=chip(f"P@{i+1}={p:.2f}",GREEN,w=1.95,h=0.58,size=22).move_to([xs[i],cy,0])
            ar=Arrow([xs[i],0.62,0],[xs[i],cy+0.37,0],color=GREEN,stroke_width=4,buff=0.02,
                     max_tip_length_to_length_ratio=0.3)
            prec_chips.append(VGroup(ar,ch))
        self.play(LaggedStart(*[FadeIn(g,shift=DOWN*0.15) for g in prec_chips],lag_ratio=0.25,run_time=1.8))
        formula=txt("AP = (1.00 + 0.67 + 0.75 + 0.67 + 0.71) / 5",size=25,color=YELLOW,weight=BOLD,font=MONO)
        formula.move_to([-1.9,-1.95,0])
        self.say("Average the precision at every hit rank: that is AP.")
        self.play(Write(formula),run_time=1.0)
        apc=chip(f"AP = {AP:.2f}",GREEN,w=2.9,h=0.85,size=32).move_to([4.7,-1.95,0])
        self.play(FadeIn(apc,scale=0.9),run_time=0.6)
        note=txt("misses hurt only by delaying later hits — no graded credit",
                 size=24,color=MUTED).move_to([0,-2.8,0])
        self.play(FadeIn(note),run_time=0.5)
        self.wait(1.8); self.finish(5)
        self.clear(head,formula,apc,note,*cards,*prec_chips)

    def _query_rows(self,highlight_first=False):
        rows=[]; ys=[1.45,0.35,-0.75]
        data=[("Q1",REL,AP,RR1),("Q2",Q2,AP2,RR2),("Q3",Q3,AP3,RR3)]
        for (name,rel,ap,rr),y in zip(data,ys):
            lab=txt(name,size=27,color=YELLOW,weight=BOLD,font=MONO).move_to([-5.6,y,0])
            row=binary_row(rel,y,x0=-4.55,highlight_first=highlight_first)
            rows.append((lab,row,ap,rr,y))
        return rows

    def s06(self):
        self.mark("06")
        head=header("MAP: average AP over queries")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        rows=self._query_rows()
        chips=[]
        for lab,row,ap,rr,y in rows:
            self.play(FadeIn(lab),FadeIn(row,shift=RIGHT*0.15),run_time=0.65)
            ch=chip(f"AP = {ap:.2f}",BLUE,w=2.7).move_to([4.55,y,0]); chips.append(ch)
            self.play(FadeIn(ch,shift=UP*0.1),run_time=0.45)
        self.say("Three queries, three APs: 0.76, 0.41, and 0.59.")
        formula=txt(f"MAP = ({AP:.2f} + {AP2:.2f} + {AP3:.2f}) / 3",size=32,color=YELLOW,weight=BOLD,font=MONO)
        formula.move_to([-1.7,-2.0,0])
        self.play(Write(formula),run_time=0.9)
        mc=chip(f"MAP = {MAP:.2f}",GREEN,w=3.0,h=0.85,size=32).move_to([4.55,-2.0,0])
        self.play(FadeIn(mc,scale=0.9),run_time=0.6)
        note=txt("every query counts equally — check the worst queries too",
                 size=24,color=RED).move_to([0,-2.8,0])
        self.say("Equal weight per query can hide one huge failure.")
        self.play(FadeIn(note),run_time=0.5)
        self.wait(1.4); self.finish(6)
        self.clear(head,formula,mc,note,*chips,*[r[0] for r in rows],*[r[1] for r in rows])

    def s07(self):
        self.mark("07")
        head=header("MRR: only the first hit counts")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        rows=self._query_rows(highlight_first=True)
        chips=[]
        for lab,row,ap,rr,y in rows:
            rank=int(round(1/rr))
            self.play(FadeIn(lab),FadeIn(row,shift=RIGHT*0.15),run_time=0.65)
            ch=chip(f"first hit #{rank} → RR {rr:.2f}",ORANGE,w=4.1,size=25).move_to([4.15,y,0])
            chips.append(ch); self.play(FadeIn(ch,shift=UP*0.1),run_time=0.45)
        self.say("Circled: the first hit. Everything after it is ignored.")
        formula=txt(f"MRR = ({RR1:.2f} + {RR2:.2f} + {RR3:.2f}) / 3",size=32,color=YELLOW,weight=BOLD,font=MONO)
        formula.move_to([-1.7,-2.0,0])
        self.play(Write(formula),run_time=0.9)
        mc=chip(f"MRR = {MRR:.2f}",GREEN,w=3.0,h=0.85,size=32).move_to([4.55,-2.0,0])
        self.play(FadeIn(mc,scale=0.9),run_time=0.6)
        note=txt("rank 1 → 1.00 · rank 2 → 0.50 · rank 3 → 0.33 · rank 10 → 0.10",
                 size=24,color=MUTED,font=MONO).move_to([0,-2.8,0])
        self.play(FadeIn(note),run_time=0.5)
        self.wait(1.6); self.finish(7)
        self.clear(head,formula,mc,note,*chips,*[r[0] for r in rows],*[r[1] for r in rows])

    def s08(self):
        self.mark("08")
        head=header("Swap test: what does each metric notice?")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        cards=rel_cards(REL,y=1.25,h=1.4)
        self.play(LaggedStart(*[FadeIn(c,shift=UP*0.18) for c in cards],lag_ratio=0.08,run_time=1.1))
        before=VGroup(chip(f"NDCG {NDCG:.2f}",YELLOW,w=2.9).move_to([-4.2,-0.35,0]),
                      chip(f"AP {AP:.2f}",BLUE,w=2.9).move_to([0,-0.35,0]),
                      chip(f"RR {RR1:.2f}",ORANGE,w=2.9).move_to([4.2,-0.35,0]))
        self.play(FadeIn(before),run_time=0.6)
        self.say("Swap rank 2 (rel 0) with rank 6 (rel 2). Watch the metrics.")
        p2=cards[1][0].get_center(); p6=cards[5][0].get_center()
        # rank labels stay with slots: move only box+rel parts (indices 0,1,2)
        g2=VGroup(cards[1][0],cards[1][1],cards[1][2])
        g6=VGroup(cards[5][0],cards[5][1],cards[5][2])
        self.play(g2.animate(path_arc=0.9).move_to(p6),g6.animate(path_arc=0.9).move_to(p2),run_time=1.8)
        after=VGroup(chip(f"NDCG {NDCG_S:.3f} ↑",GREEN,w=3.3).move_to([-4.2,-1.55,0]),
                     chip(f"AP {AP_S:.2f} ↑",GREEN,w=3.3).move_to([0,-1.55,0]),
                     chip(f"RR {RR_S:.2f} —",GREY,w=3.3).move_to([4.2,-1.55,0]))
        self.play(LaggedStart(*[FadeIn(c,shift=UP*0.15) for c in after],lag_ratio=0.3,run_time=1.2))
        self.say("NDCG and AP jump; RR cannot move — rank 1 never changed.")
        note=txt("a metric only rewards what it can see",size=26,color=YELLOW,weight=BOLD).move_to([0,-2.55,0])
        self.play(FadeIn(note),run_time=0.5)
        self.wait(1.6); self.finish(8)
        self.clear(head,before,after,note,*cards)

    def s09(self):
        self.mark("09")
        head=header("Choose the metric that matches the task")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        specs=[("ONE RIGHT ANSWER","fact lookup, navigational\nsearch: how fast is\nthe first hit?","MRR",ORANGE),
               ("GRADED RELEVANCE","search results, feeds,\nrecommendations:\nhow good, how high?","NDCG",GREEN),
               ("MANY BINARY HITS","retrieval, detection lists:\nall hits, early\nones worth more","MAP",BLUE)]
        cards=[]
        for j,(t,note,metric,col) in enumerate(specs):
            x=-4.15+4.15*j
            card=panel(3.85,3.6).move_to([x,0.15,0])
            g=VGroup(txt(t,size=22,color=col,weight=BOLD,font=MONO),
                     txt(note,size=21,color=MUTED),
                     chip(metric,col,w=2.2,h=0.8,size=34))
            g.arrange(DOWN,buff=0.38)
            if g.width>3.45: g.scale_to_fit_width(3.45)
            g.move_to(card.get_center())
            cards.append(VGroup(card,g))
        caps=["One right answer → MRR.","Graded relevance → NDCG.","Many binary hits → MAP."]
        for c,cap in zip(cards,caps):
            self.play(FadeIn(c,shift=UP*0.15),run_time=0.7)
            self.say(cap); self.wait(1.1)
        warn=txt("trap: reporting MRR for a graded feed hides everything after hit one",
                 size=25,color=RED,weight=BOLD).move_to([0,-2.45,0])
        self.play(FadeIn(warn,shift=UP*0.1),run_time=0.6)
        self.wait(1.8); self.finish(9)
        self.clear(head,warn,*cards)

    def s10(self):
        self.mark("10")
        head=header("Caveat: clicks are position-biased")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        # schematic examination bars (flagged)
        exam=np.array([1.0,0.72,0.55,0.42,0.33,0.26])  # schematic only
        oy=-1.9; ox=-6.0; bw=0.62; gap=0.28
        bars=[]; labs=VGroup()
        for i,e in enumerate(exam):
            h=e*2.6; bar=Rectangle(width=bw,height=h,stroke_color=ORANGE,stroke_width=2,
                                   fill_color=ORANGE,fill_opacity=0.75)
            cx=ox+i*(bw+gap)+bw/2; bar.move_to([cx,oy+h/2,0]); bars.append(bar)
            labs.add(txt(f"#{i+1}",size=19,color=MUTED,font=MONO).move_to([cx,oy-0.3,0]))
        blab=txt("chance a result is even seen\n(schematic, not measured)",size=23,color=ORANGE,weight=BOLD)
        blab.move_to([-3.85,1.55,0])
        axis=Line([ox-0.3,oy,0],[ox+6*(bw+gap),oy,0],color=PANEL_EDGE,stroke_width=3)
        self.play(FadeIn(blab),Create(axis),run_time=0.6)
        self.play(LaggedStart(*[FadeIn(b,shift=UP*0.25) for b in bars],lag_ratio=0.14,run_time=1.4))
        self.play(FadeIn(labs),run_time=0.4)
        self.say("Top results get clicked partly because they are seen first.")
        side=VGroup(
            txt("raw clicks ≠ relevance",size=28,color=RED,weight=BOLD,font=MONO),
            txt("correct with position-bias\nmodels or randomized\nswaps before training\nor evaluating on clicks",size=24,color=MUTED),
        ).arrange(DOWN,buff=0.32,aligned_edge=LEFT).move_to([3.3,0.85,0])
        self.play(FadeIn(side,shift=UP*0.12),run_time=0.8)
        recap=VGroup(chip("graded → NDCG",GREEN,w=3.5,size=25).move_to([-4.15,-2.72,0]),
                     chip("binary → MAP",BLUE,w=3.5,size=25).move_to([0,-2.72,0]),
                     chip("first hit → MRR",ORANGE,w=3.5,size=25).move_to([4.15,-2.72,0]))
        self.say("Recap: graded, NDCG; binary, MAP; first hit, MRR.")
        self.play(LaggedStart(*[FadeIn(c,shift=UP*0.12) for c in recap],lag_ratio=0.25,run_time=1.0))
        end=txt("Ranking Metrics — 44 / 50",size=22,color=MUTED,font=MONO).move_to([3.3,-1.55,0])
        self.play(FadeIn(end),run_time=0.4)
        self.finish(10)
        self.clear(head,blab,axis,labs,side,recap,end,*bars,run_time=0.6)
        self.wait(0.2)
