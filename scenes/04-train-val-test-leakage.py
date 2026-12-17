"""
ML Interview 50 — #4 Train / Validation / Test Split & Data Leakage.

Draft:  manim -qm 04-train-val-test-leakage.py TrainValTestLeakageVideo
Final:  manim -qh --frame_rate 30 04-train-val-test-leakage.py TrainValTestLeakageVideo

Palette / caption_bar / header / title_card / BaseVideo adapted from the
LeetCode 75 pipeline (BG #0B1020). No LaTeX. Narration (Kokoro af_heart,
generic synthetic voice) is muxed on afterwards per the manifest.
"""
import os
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arc, Arrow, Circle, Create, DashedLine,
    Dot, FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Polygon,
    RoundedRectangle, Scene, SurroundingRectangle, Text, VGroup, Write,
)
BG="#0B1020"; PANEL="#151D33"; PANEL_EDGE="#2A3656"; INK="#F4F7FF"
MUTED="#9AA7C7"; BLUE="#4DA3FF"; ORANGE="#FF9F43"; GREEN="#3DDC84"
YELLOW="#FFD166"; RED="#FF6B6B"; PURPLE="#B388FF"; SANS="Noto Sans"; MONO="DejaVu Sans Mono"
def txt(s,size=30,color=INK,weight=None,font=SANS):
    return Text(s,font=font,font_size=size,color=color,weight=weight if weight else "NORMAL")
def panel(w,h,fill=PANEL):
    return RoundedRectangle(corner_radius=0.18,width=w,height=h,stroke_color=PANEL_EDGE,stroke_width=2,fill_color=fill,fill_opacity=0.92)
def caption_bar(text):
    bar=RoundedRectangle(corner_radius=0.16,width=12.4,height=0.66,stroke_color=PANEL_EDGE,stroke_width=1.5,fill_color="#0E1528",fill_opacity=0.95)
    bar.move_to([0,-3.42,0]); t=txt(text,size=27)
    if t.width>11.9: t.scale_to_fit_width(11.9)
    t.move_to(bar.get_center()); return VGroup(bar,t)
def header(kicker,title):
    k=txt(kicker,size=22,color=YELLOW,weight=BOLD); k.to_edge(LEFT,buff=0.65).shift(UP*3.32)
    t=txt(title,size=40,weight=BOLD); t.next_to(k,DOWN,buff=0.12,aligned_edge=LEFT)
    if t.width>12.4: t.scale_to_fit_width(12.4)
    rule=Line(LEFT*6.45,RIGHT*6.45,color=PANEL_EDGE,stroke_width=2); rule.next_to(t,DOWN,buff=0.22)
    return VGroup(k,t,rule)
def chip(value,color,w=1.5,h=0.58,size=25):
    box=RoundedRectangle(corner_radius=0.12,width=w,height=h,stroke_color=color,stroke_width=3,fill_color=color,fill_opacity=0.16)
    lab=txt(str(value),size=size,weight=BOLD,font=MONO)
    if lab.width>w-0.12: lab.scale_to_fit_width(w-0.12)
    lab.move_to(box.get_center()); return VGroup(box,lab)
def code_card(lines_spec,width=11.8,height=4.2,size=24):
    card=panel(width,height).move_to([0,-0.25,0]); lines=VGroup()
    top_y=card.get_center()[1]+height/2-0.48
    step=(height-0.95)/max(len(lines_spec)-1,1)
    for k,(s,color,indent) in enumerate(lines_spec):
        line=txt(s,size=size,color=color,font=MONO)
        if line.width>width-1.0: line.scale_to_fit_width(width-1.0)
        line.move_to([0,top_y-k*step,0])
        line.shift(RIGHT*(-(width/2-0.45)+indent*0.45+line.width/2)); lines.add(line)
    return card,lines
def seg_bar(y=0.55,total=11.6):
    """70/15/15 dataset bar. Returns group + list of (rect,label) per split."""
    specs=[("TRAIN  70%",0.70,BLUE),("VAL 15%",0.15,ORANGE),("TEST 15%",0.15,GREEN)]
    x=-total/2; parts=[]
    for name,frac,color in specs:
        w=total*frac
        r=RoundedRectangle(corner_radius=0.10,width=w-0.08,height=1.05,
                           stroke_color=color,stroke_width=3,fill_color=color,fill_opacity=0.30)
        r.move_to([x+w/2,y,0])
        lab=txt(name,size=27,color=INK,weight=BOLD,font=MONO)
        if lab.width>w-0.25: lab.scale_to_fit_width(w-0.25)
        lab.move_to([x+w/2,y,0])
        parts.append((r,lab)); x+=w
    return VGroup(*[p for pair in parts for p in pair]),parts
def lock_icon(x,y,scale=1.0,color=YELLOW):
    body=RoundedRectangle(corner_radius=0.10,width=0.72*scale,height=0.56*scale,
                          stroke_color=color,stroke_width=3,fill_color=color,fill_opacity=0.9)
    body.move_to([x,y,0])
    shackle=Arc(radius=0.26*scale,start_angle=0,angle=3.14159,color=color,stroke_width=5)
    shackle.move_to([x,y+0.28*scale,0])
    hole=Dot([x,y,0],radius=0.07*scale,color=BG)
    return VGroup(shackle,body,hole)
def role_card(x,title,lines,color):
    card=panel(3.85,3.15).move_to([x,-0.45,0])
    t=txt(title,size=32,color=color,weight=BOLD,font=MONO); t.move_to([x,0.72,0])
    n=txt(lines,size=26,color=MUTED)
    if n.width>3.5: n.scale_to_fit_width(3.5)
    n.move_to([x,-0.62,0])
    return VGroup(card,t,n)

class BaseVideo(Scene):
    def mark(self,label):
        if os.environ.get("LC_MARK"): print(f"MARK {label} {self.time:.2f}",flush=True)
    def say(self,text,run_time=0.45):
        new=caption_bar(text)
        if self.caption is None: self.play(FadeIn(new,shift=UP*0.15),run_time=run_time)
        else: self.play(FadeTransform(self.caption,new),run_time=run_time)
        self.caption=new
    def clear(self,*groups,run_time=0.6):
        anims=[FadeOut(g,shift=UP*0.2) for g in groups if g is not None]
        if self.caption is not None: anims.append(FadeOut(self.caption)); self.caption=None
        if anims: self.play(*anims,run_time=run_time)
    def title_card(self,badge_text,num_text,title_text,hook_text):
        badge=txt(badge_text,size=23,color=YELLOW,weight=BOLD); badge.move_to([0,2.95,0])
        num=txt(num_text,size=40,color=YELLOW,weight=BOLD,font=MONO)
        title=txt(title_text,size=48,weight=BOLD)
        if title.width>10.5: title.scale_to_fit_width(10.5)
        title_row=VGroup(num,title).arrange(RIGHT,buff=0.35); title_row.move_to([0,2.15,0])
        hook=txt(hook_text,size=30,color=MUTED)
        if hook.width>12.2: hook.scale_to_fit_width(12.2)
        hook.move_to([0,1.38,0])
        self.play(FadeIn(badge,shift=DOWN*0.2),run_time=0.6)
        self.play(Write(title_row),run_time=1.1)
        self.play(FadeIn(hook,shift=UP*0.15),run_time=0.6)
        return badge,title_row,hook

class TrainValTestLeakageVideo(BaseVideo):
    def construct(self):
        self.camera.background_color=BG; self.caption=None
        self.s01_hook(); self.s02_split(); self.s03_roles(); self.s04_scaler()
        self.s05_future(); self.s06_collapse(); self.s07_duplicates()
        self.s08_traps(); self.s09_code(); self.s10_recap()

    def s01_hook(self):
        self.mark("01")
        badge,title_row,hook=self.title_card(
            "ML INTERVIEW 50   •   4 / 50","4.","Train / Val / Test & Leakage",
            "Offline 98%, production disaster — why?")
        # two score cards: offline vs production
        off=panel(4.7,2.5).move_to([-3.15,-1.15,0])
        off_t=txt("OFFLINE",size=25,color=MUTED,weight=BOLD,font=MONO).move_to([-3.15,-0.35,0])
        off_v=txt("98%",size=64,color=GREEN,weight=BOLD,font=MONO).move_to([-3.15,-1.25,0])
        off_n=txt("accuracy",size=23,color=MUTED).move_to([-3.15,-1.95,0])
        prod=panel(4.7,2.5).move_to([3.15,-1.15,0])
        prod_t=txt("PRODUCTION",size=25,color=MUTED,weight=BOLD,font=MONO).move_to([3.15,-0.35,0])
        prod_v=txt("61%",size=64,color=RED,weight=BOLD,font=MONO).move_to([3.15,-1.25,0])
        prod_n=txt("real users, real data",size=23,color=MUTED).move_to([3.15,-1.95,0])
        arrow=Arrow([-0.55,-1.15,0],[0.55,-1.15,0],color=RED,stroke_width=6,buff=0.05)
        q=txt("?",size=44,color=RED,weight=BOLD).move_to([0,-0.45,0])
        self.play(FadeIn(VGroup(off,off_t,off_n),shift=UP*0.18),run_time=0.6)
        self.play(FadeIn(off_v,scale=1.25),run_time=0.6)
        self.say("Offline: 98% accuracy. In production: a disaster.")
        self.wait(1.6)
        self.play(FadeIn(VGroup(prod,prod_t,prod_n),shift=UP*0.18),Create(arrow),FadeIn(q),run_time=0.7)
        self.play(FadeIn(prod_v,shift=DOWN*0.3),run_time=0.6)
        self.say("Same model. Why? Usually: data leakage.")
        self.wait(3.4)
        self.clear(badge,title_row,hook,off,off_t,off_v,off_n,prod,prod_t,prod_v,prod_n,arrow,q)

    def s02_split(self):
        self.mark("02")
        head=header("THE SPLIT","Split first — before you fit anything")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        # one whole dataset bar
        whole_r=RoundedRectangle(corner_radius=0.10,width=11.52,height=1.05,
                                 stroke_color=MUTED,stroke_width=3,fill_color=MUTED,fill_opacity=0.22)
        whole_r.move_to([0,0.55,0])
        whole_l=txt("ALL YOUR DATA  ·  10,000 rows",size=29,weight=BOLD,font=MONO).move_to([0,0.55,0])
        whole=VGroup(whole_r,whole_l)
        self.play(FadeIn(whole,shift=UP*0.15),run_time=0.7)
        self.say("Start with one dataset — and split it before fitting anything.")
        self.wait(2.2)
        bar,parts=seg_bar(y=0.55)
        self.play(FadeOut(whole),run_time=0.4)
        self.play(LaggedStart(*[FadeIn(VGroup(r,l),shift=UP*0.12) for r,l in parts],
                              lag_ratio=0.25,run_time=1.0))
        counts=VGroup(
            txt("7,000 rows",size=25,color=BLUE,font=MONO).move_to([-2.03,-0.35,0]),
            txt("1,500",size=25,color=ORANGE,font=MONO).move_to([3.19,-0.35,0]),
            txt("1,500",size=25,color=GREEN,font=MONO).move_to([4.93,-0.35,0]),
        )
        self.play(LaggedStart(*[FadeIn(c,shift=UP*0.12) for c in counts],lag_ratio=0.2,run_time=0.8))
        self.say("Roughly 70% train, 15% validation, 15% test.")
        note=txt("exact ratios flex — the separation does not",size=27,color=YELLOW,weight=BOLD)
        note.move_to([0,-1.55,0])
        self.play(FadeIn(note,shift=UP*0.12),run_time=0.6)
        self.wait(3.6)
        self.clear(head,bar,counts,note)

    def s03_roles(self):
        self.mark("03")
        head=header("THREE JOBS","Each split has exactly one job")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        cards=[role_card(-4.15,"TRAIN","fit the model\nlearn the weights",BLUE),
               role_card(0,"VALIDATION","tune hyperparameters\npick the winner",ORANGE),
               role_card(4.15,"TEST","final exam\nreport once",GREEN)]
        caps=["Train fits the model.","Validation tunes choices and picks the winner.",
              "Test is the final exam — locked until the end."]
        for card,cap in zip(cards,caps):
            self.play(FadeIn(card,shift=UP*0.18),run_time=0.65)
            self.say(cap); self.wait(1.7)
        lock=lock_icon(4.15,1.42,scale=1.0)
        locked=chip("LOCKED",YELLOW,w=1.7,h=0.52,size=24).move_to([4.15,-2.35,0])
        self.play(FadeIn(lock,shift=DOWN*0.2),FadeIn(locked),run_time=0.6)
        self.wait(2.6)
        self.clear(head,*cards,lock,locked)

    def s04_scaler(self):
        self.mark("04")
        head=header("DATA LEAKAGE","The scaler that saw the test set")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        bar,parts=seg_bar(y=1.15)
        self.play(FadeIn(bar,shift=UP*0.12),run_time=0.7)
        self.say("Leakage: training secretly sees information it shouldn't.")
        self.wait(1.8)
        # scaler box below, arrows from every split (test arrow red)
        box=panel(4.6,1.25).move_to([0,-1.05,0])
        box_t=txt("StandardScaler.fit( ALL data )",size=26,color=RED,weight=BOLD,font=MONO)
        if box_t.width>4.3: box_t.scale_to_fit_width(4.3)
        box_t.move_to([0,-0.82,0])
        box_n=txt("mean & std from train + val + test",size=23,color=MUTED,font=MONO).move_to([0,-1.35,0])
        scaler=VGroup(box,box_t,box_n)
        self.play(FadeIn(scaler,shift=UP*0.15),run_time=0.6)
        a1=Arrow([-2.03,0.55,0],[-1.4,-0.35,0],color=BLUE,stroke_width=5,buff=0.05)
        a2=Arrow([3.19,0.55,0],[0.9,-0.35,0],color=ORANGE,stroke_width=5,buff=0.05)
        a3=Arrow([4.93,0.55,0],[1.9,-0.35,0],color=RED,stroke_width=7,buff=0.05)
        leak=txt("test statistics leak in!",size=27,color=RED,weight=BOLD).move_to([3.9,-1.05,0])
        self.play(Create(a1),Create(a2),run_time=0.6)
        self.play(Create(a3),FadeIn(leak,shift=LEFT*0.15),run_time=0.7)
        self.say("Fit the scaler on everything, and test statistics leak into training.")
        self.wait(3.8)
        self.clear(head,bar,scaler,a1,a2,a3,leak)

    def s05_future(self):
        self.mark("05")
        head=header("DATA LEAKAGE","A feature from the future")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        # timeline
        line=Line([-5.6,-1.7,0],[5.6,-1.7,0],color=PANEL_EDGE,stroke_width=3)
        t0=Dot([-4.2,-1.7,0],radius=0.11,color=BLUE)
        t1=Dot([3.6,-1.7,0],radius=0.11,color=RED)
        t0l=txt("predict today",size=24,color=BLUE,weight=BOLD).move_to([-4.2,-2.2,0])
        t1l=txt("+30 days",size=24,color=RED,weight=BOLD,font=MONO).move_to([3.6,-2.2,0])
        self.play(Create(line),FadeIn(VGroup(t0,t1,t0l,t1l)),run_time=0.7)
        # training row card (left) and future feature card (right)
        row=panel(4.9,2.2).move_to([-3.3,0.45,0])
        row_t=txt("training row",size=25,color=MUTED,weight=BOLD,font=MONO).move_to([-3.3,1.22,0])
        row_f=txt("age, clicks, plan …",size=27,color=BLUE,font=MONO).move_to([-3.3,0.55,0])
        row_y=txt("y = churned?",size=27,color=YELLOW,font=MONO).move_to([-3.3,-0.12,0])
        rowg=VGroup(row,row_t,row_f,row_y)
        fut=panel(4.9,2.2).move_to([3.3,0.45,0])
        fut_t=txt("future feature",size=25,color=RED,weight=BOLD,font=MONO).move_to([3.3,1.22,0])
        fut_f=txt("refunded_in_30d",size=29,color=RED,weight=BOLD,font=MONO).move_to([3.3,0.55,0])
        fut_n=txt("known only after the outcome",size=23,color=MUTED).move_to([3.3,-0.12,0])
        futg=VGroup(fut,fut_t,fut_f,fut_n)
        self.play(FadeIn(rowg,shift=UP*0.15),run_time=0.6)
        self.say("Or sneak in a feature from the future…")
        self.wait(1.4)
        self.play(FadeIn(futg,shift=UP*0.15),run_time=0.6)
        sneak=Arrow([0.75,0.55,0],[-0.75,0.55,0],color=RED,stroke_width=7,buff=0.05)
        self.play(Create(sneak),run_time=0.7)
        self.say("“Refunded within 30 days” doesn't exist yet at prediction time.")
        self.wait(3.8)
        self.clear(head,line,t0,t1,t0l,t1l,rowg,futg,sneak)

    def s06_collapse(self):
        self.mark("06")
        head=header("THE ILLUSION","Inflated offline, collapsed online")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        base_y=-2.0
        axis=Line([-5.4,base_y,0],[5.4,base_y,0],color=PANEL_EDGE,stroke_width=3)
        self.play(Create(axis),run_time=0.5)
        def score_bar(x,pct,color,label):
            h=pct/100*3.4
            r=RoundedRectangle(corner_radius=0.08,width=1.9,height=h,stroke_color=color,
                               stroke_width=3,fill_color=color,fill_opacity=0.35)
            r.move_to([x,base_y+h/2,0])
            v=txt(f"{pct}%",size=38,color=color,weight=BOLD,font=MONO).move_to([x,base_y+h+0.38,0])
            l=txt(label,size=24,color=MUTED).move_to([x,base_y-0.38,0])
            return VGroup(r,v,l),r,v
        off,off_r,off_v=score_bar(-2.9,98,GREEN,"offline (leaked)")
        self.play(FadeIn(off,shift=UP*0.2),run_time=0.8)
        self.say("With leakage, the offline score inflates to 98%.")
        self.wait(2.0)
        real,real_r,real_v=score_bar(2.9,61,RED,"truly unseen data")
        self.play(FadeIn(real,shift=UP*0.2),run_time=0.8)
        # dashed gap line between tops
        gap=DashedLine([-1.9,base_y+98/100*3.4,0],[1.9,base_y+61/100*3.4,0],color=RED,stroke_width=4)
        gap_l=txt("the leakage gap",size=26,color=RED,weight=BOLD).move_to([0,0.55,0])
        self.play(Create(gap),FadeIn(gap_l),run_time=0.7)
        self.say("On truly unseen data it collapses — it learned the answer key.")
        self.wait(3.8)
        self.clear(head,axis,off,real,gap,gap_l)

    def s07_duplicates(self):
        self.mark("07")
        head=header("DATA LEAKAGE","Duplicates across splits")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        def row_card(x,y,split,color,highlight=False,row="id=4471  age=34  clicks=12  y=1"):
            c=panel(5.2,0.95).move_to([x,y,0])
            if highlight:
                c.set_stroke(color=RED,width=4)
            t=txt(f"{split}   {row}",size=24,
                  color=RED if highlight else INK,font=MONO)
            if t.width>4.9: t.scale_to_fit_width(4.9)
            t.move_to([x,y,0]); return VGroup(c,t)
        r1=row_card(-3.0,1.15,"TRAIN",BLUE)
        r2=row_card(-3.0,0.0,"TRAIN",BLUE,row="id=9020  age=51  clicks=3   y=0")
        r3=row_card(3.0,1.15,"TEST ",GREEN,highlight=True)
        r1h=row_card(-3.0,1.15,"TRAIN",BLUE,highlight=True)
        self.play(LaggedStart(FadeIn(r1,shift=UP*0.12),FadeIn(r2,shift=UP*0.12),
                              FadeIn(r3,shift=UP*0.12),lag_ratio=0.25,run_time=1.0))
        self.say("Duplicates leak too: the same customer in train and test.")
        self.wait(1.8)
        self.play(FadeTransform(r1,r1h),run_time=0.5)
        same=txt("same person → memorized, not learned",size=28,color=RED,weight=BOLD)
        same.move_to([0,-1.15,0])
        self.play(FadeIn(same,shift=UP*0.12),run_time=0.6)
        fix=chip("fix: GroupShuffleSplit",GREEN,w=4.6,h=0.62,size=25).move_to([0,-2.05,0])
        self.play(FadeIn(fix,shift=UP*0.12),run_time=0.6)
        self.say("Split by group, so one customer lives in exactly one split.")
        self.wait(3.6)
        self.clear(head,r1h,r2,r3,same,fix)

    def s08_traps(self):
        self.mark("08")
        head=header("TWO TRAPS","Tuning on test · shuffling time")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        # left: tuning loop
        lcard=panel(5.7,3.5).move_to([-3.2,-0.35,0])
        lt=txt("“just one peek” at test",size=28,color=RED,weight=BOLD).move_to([-3.2,1.05,0])
        ln=txt("peek → tweak → peek → tweak\n= fitting the test set\nby hand",size=26,color=MUTED).move_to([-3.2,-0.15,0])
        lx=txt("✗ leakage",size=28,color=RED,weight=BOLD,font=MONO).move_to([-3.2,-1.6,0])
        left=VGroup(lcard,lt,ln,lx)
        self.play(FadeIn(left,shift=UP*0.15),run_time=0.7)
        self.say("Trap one: tuning on the test set is leakage, however small.")
        self.wait(2.2)
        # right: time split
        rcard=panel(5.7,3.5).move_to([3.2,-0.35,0])
        rt=txt("time series: split by time",size=28,color=GREEN,weight=BOLD).move_to([3.2,1.05,0])
        # mini timeline segments
        segs=VGroup()
        specs=[("Jan–Jun\ntrain",2.2,BLUE),("Jul\nval",1.15,ORANGE),("Aug\ntest",1.15,GREEN)]
        x=3.2-2.25
        for name,w,color in specs:
            r=RoundedRectangle(corner_radius=0.07,width=w-0.07,height=0.85,stroke_color=color,
                               stroke_width=3,fill_color=color,fill_opacity=0.3)
            r.move_to([x+w/2,-0.05,0])
            l=txt(name,size=21,weight=BOLD,font=MONO).move_to([x+w/2,-0.05,0])
            segs.add(VGroup(r,l)); x+=w
        rn=txt("never shuffle the future\ninto the past",size=26,color=MUTED).move_to([3.2,-1.35,0])
        right=VGroup(rcard,rt,segs,rn)
        self.play(FadeIn(right,shift=UP*0.15),run_time=0.7)
        self.say("Trap two: for time series, split by time — never shuffle.")
        self.wait(3.8)
        self.clear(head,left,right)

    def s09_code(self):
        self.mark("09")
        head=header("IN CODE","Split first, Pipeline second")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        card,lines=code_card([
            ("from sklearn.model_selection import train_test_split",MUTED,0),
            ("from sklearn.pipeline import Pipeline",MUTED,0),
            ("from sklearn.preprocessing import StandardScaler",MUTED,0),
            ("",INK,0),
            ("X_tr, X_te, y_tr, y_te = train_test_split(",INK,0),
            ("    X, y, test_size=0.15, random_state=0)",INK,0),
            ("pipe = Pipeline([(\"scale\", StandardScaler()),",YELLOW,0),
            ("                 (\"clf\", LogisticRegression())])",YELLOW,0),
            ("pipe.fit(X_tr, y_tr)      # scaler sees train only",GREEN,0),
            ("print(pipe.score(X_te, y_te))   # test: once",BLUE,0),
        ],height=4.5,size=23)
        self.play(FadeIn(card),run_time=0.5)
        self.say("In scikit-learn: split first, preprocessing inside a Pipeline.")
        self.play(LaggedStart(*[FadeIn(l,shift=RIGHT*0.15) for l in lines if l.text.strip()],
                              lag_ratio=0.16,run_time=2.4))
        self.wait(1.6)
        box=SurroundingRectangle(VGroup(lines[6],lines[7],lines[8]),color=YELLOW,buff=0.1,
                                 stroke_width=3.5,corner_radius=0.1)
        self.play(Create(box),run_time=0.55)
        self.say("The Pipeline refits the scaler on training folds only.")
        self.wait(3.6)
        self.clear(head,card,lines,box)

    def s10_recap(self):
        self.mark("10")
        head=header("RECAP","The interview answer, in one breath")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        items=[("1  Split first",BLUE),("2  Fit on train only",ORANGE),
               ("3  Tune on validation",PURPLE),("4  Touch test once",GREEN)]
        cards=VGroup()
        for j,(label,color) in enumerate(items):
            x=-4.65+3.1*j
            c=panel(2.9,1.7).move_to([x,0.75,0])
            t=txt(label,size=26,color=color,weight=BOLD)
            if t.width>2.65: t.scale_to_fit_width(2.65)
            t.move_to([x,0.75,0]); cards.add(VGroup(c,t))
        self.play(LaggedStart(*[FadeIn(c,shift=UP*0.15) for c in cards],lag_ratio=0.18,run_time=1.1))
        self.say("Split first, fit on train only, tune on validation, test once.")
        self.wait(2.2)
        follow=panel(11.6,1.55).move_to([0,-1.35,0])
        fl=txt("Interviewer follow-up:",size=24,color=YELLOW,weight=BOLD,font=MONO).move_to([0,-0.95,0])
        fq=txt("“How would you split grouped or time-based data?”",size=29,weight=BOLD).move_to([0,-1.62,0])
        self.play(FadeIn(VGroup(follow,fl,fq),shift=UP*0.15),run_time=0.7)
        self.say("Follow-up: how would you split grouped or time-based data?")
        self.wait(2.8)
        end=txt("ML Interview 50  •  4 / 50",size=26,color=MUTED,weight=BOLD,font=MONO).move_to([0,-2.62,0])
        self.play(FadeIn(end),run_time=0.5); self.wait(1.6)
        self.clear(head,cards,follow,fl,fq,end,run_time=0.9); self.wait(0.4)
