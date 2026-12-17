"""
ML Interview 50, #3: Gradient Descent & Learning Rate.

Draft:  manim -qm 03-gradient-descent.py GradientDescentVideo
Final:  manim -qh --frame_rate 30 03-gradient-descent.py GradientDescentVideo

No LaTeX. Narration (Kokoro af_heart, generic synthetic voice) is muxed
onto the render at the LC_MARK segment starts; captions carry each beat.
"""
import os, math
from manim import (
    BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, DashedLine, Dot,
    Ellipse, FadeIn, FadeOut, FadeTransform, LaggedStart, Line, Polygon,
    RoundedRectangle, Scene, SurroundingRectangle, Text, VGroup, VMobject,
    Write,
)
BG="#0B1020"; PANEL="#151D33"; PANEL_EDGE="#2A3656"; INK="#F4F7FF"
MUTED="#9AA7C7"; BLUE="#4DA3FF"; ORANGE="#FF9F43"; GREEN="#3DDC84"
YELLOW="#FFD166"; RED="#FF6B6B"; SANS="Noto Sans"; MONO="DejaVu Sans Mono"
def txt(s,size=30,color=INK,weight=None,font=SANS):
    return Text(s,font=font,font_size=size,color=color,weight=weight if weight else "NORMAL")
def panel(w,h):
    return RoundedRectangle(corner_radius=0.18,width=w,height=h,stroke_color=PANEL_EDGE,stroke_width=2,fill_color=PANEL,fill_opacity=0.92)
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
def code_card(lines_spec,width=11.6,height=3.4,size=27):
    card=panel(width,height).move_to([0,-1.05,0]); lines=VGroup()
    top_y=card.get_center()[1]+height/2-0.45
    step=(height-0.8)/max(len(lines_spec)-1,1)
    for k,(s,color,indent) in enumerate(lines_spec):
        line=txt(s,size=size,color=color,font=MONO)
        if line.width>width-1.0: line.scale_to_fit_width(width-1.0)
        line.move_to([0,top_y-k*step,0])
        line.shift(RIGHT*(-(width/2-0.45)+indent*0.45+line.width/2)); lines.add(line)
    return card,lines

# main valley geometry: data x -> screen
def vx(x): return x*1.15
def vy(x): return -1.95+0.32*x*x
def valley_curve(x0=-3.4,x1=3.4,color=BLUE,width=5):
    pts=[[vx(x0+(x1-x0)*i/60),vy(x0+(x1-x0)*i/60),0] for i in range(61)]
    c=VMobject(); c.set_points_smoothly(pts)
    c.set_stroke(color=color,width=width); return c
def ball_at(x,color=YELLOW,r=0.17):
    b=Circle(radius=r,stroke_color=INK,stroke_width=2.5,fill_color=color,fill_opacity=1)
    b.move_to([vx(x),vy(x)+r,0]); return b
def tangent(x,color=ORANGE,length=1.7):
    slope=0.64*x/1.15
    d=math.sqrt(1+slope*slope); ux,uy=1/d,slope/d
    cx,cy=vx(x),vy(x)
    return Line([cx-ux*length/2,cy-uy*length/2,0],[cx+ux*length/2,cy+uy*length/2,0],
                color=color,stroke_width=4)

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
        title=txt(title_text,size=50,weight=BOLD)
        if title.width>10.5: title.scale_to_fit_width(10.5)
        title_row=VGroup(num,title).arrange(RIGHT,buff=0.35); title_row.move_to([0,2.15,0])
        hook=txt(hook_text,size=30,color=MUTED)
        if hook.width>12.2: hook.scale_to_fit_width(12.2)
        hook.move_to([0,1.38,0])
        self.play(FadeIn(badge,shift=DOWN*0.2),run_time=0.6)
        self.play(Write(title_row),run_time=1.1)
        self.play(FadeIn(hook,shift=UP*0.15),run_time=0.6)
        return badge,title_row,hook

class GradientDescentVideo(BaseVideo):
    def construct(self):
        self.camera.background_color=BG; self.caption=None
        self.title_scene(); self.fog_scene(); self.main_scene()
        self.compare_scene(); self.trap_scene(); self.code_scene(); self.recap_scene()

    def title_scene(self):
        self.mark("01")
        badge,title_row,hook=self.title_card(
            "ML INTERVIEW 50   •   OPTIMIZATION   •   3 / 50","3.","Gradient Descent & Learning Rate",
            "Why did the loss explode after one change?")
        curve=valley_curve(-2.6,2.6); curve.shift(DOWN*0.55)
        # exploding loss dots bouncing out of the valley
        pts=[(1.9,0),( -2.2,0.55),(2.5,1.05)]
        dots=VGroup(); lines=VGroup(); prev=None
        for x,extra in pts:
            p=[vx(x),vy(x)-0.55+extra+0.17,0]
            d=Dot(p,radius=0.14,color=RED); dots.add(d)
            if prev is not None:
                lines.add(DashedLine(prev,p,color=RED,stroke_width=3,dash_length=0.12))
            prev=p
        boom=txt("loss ↑↑↑",size=34,color=RED,weight=BOLD,font=MONO)
        boom.move_to([4.95,0.1,0])
        self.play(Create(curve),run_time=0.9)
        self.play(LaggedStart(*[FadeIn(d,scale=0.5) for d in dots],lag_ratio=0.35,run_time=1.2),
                  Create(lines),FadeIn(boom,shift=UP*0.15))
        self.say("One small change — and the loss exploded. Why?")
        self.wait(4.4)
        self.clear(badge,title_row,hook,curve,dots,lines,boom)

    def fog_scene(self):
        self.mark("02")
        head=header("THE INTUITION","Downhill, in fog")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        curve=valley_curve(color=MUTED,width=4)
        ball=ball_at(2.3)
        fog=VGroup()
        for (x,y,w) in [(-3.6,0.9,4.6),(-0.6,1.25,5.2),(2.6,0.75,4.4),(-2.2,-0.15,4.8),(1.4,-0.35,5.0)]:
            e=Ellipse(width=w,height=0.85,stroke_width=0,fill_color="#8FA3CC",fill_opacity=0.30)
            e.move_to([x,y,0]); fog.add(e)
        feel=txt("you only feel the slope\nunder your feet",size=29,color=YELLOW,weight=BOLD)
        feel.move_to([-3.9,-1.15,0])
        self.play(Create(curve),run_time=0.8)
        self.play(FadeIn(ball,scale=0.6),FadeIn(fog),run_time=0.8)
        self.say("Walking downhill in fog: no view of the valley.")
        self.play(FadeIn(feel,shift=UP*0.15),run_time=0.6)
        tan=tangent(2.3)
        self.play(Create(tan),run_time=0.6)
        self.say("Only the slope under your feet tells you where to step.")
        self.wait(3.4)
        self.clear(head,curve,ball,fog,feel,tan)

    def main_scene(self):
        head=header("THE MAIN IDEA","Step opposite the slope")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        curve=valley_curve()
        axis=Line([-4.3,-1.95,0],[4.3,-1.95,0],color=PANEL_EDGE,stroke_width=2)
        xlab=txt("parameter w →",size=23,color=MUTED,font=MONO); xlab.move_to([4.9,-1.95,0])
        ylab=txt("loss L(w)",size=23,color=MUTED,font=MONO); ylab.move_to([-5.15,1.55,0])
        minlab=txt("minimum",size=24,color=GREEN,weight=BOLD); minlab.move_to([0,-2.42,0])
        ball=ball_at(2.9)
        self.play(Create(curve),FadeIn(axis),FadeIn(xlab),FadeIn(ylab),FadeIn(minlab),run_time=0.9)
        self.play(FadeIn(ball,scale=0.6),run_time=0.5)
        trail=VGroup()
        steps=[2.9,2.0,1.35,0.85]
        self.mark("03")
        for i in range(len(steps)-1):
            x,xn=steps[i],steps[i+1]
            tan=tangent(x)
            slope=0.64*x/1.15; d=math.sqrt(1+slope*slope)
            grad=Arrow([vx(x),vy(x)+0.35,0],[vx(x)+1.05/d,vy(x)+0.35+1.05*slope/d,0],
                       color=ORANGE,stroke_width=6,buff=0,max_tip_length_to_length_ratio=0.22)
            step=Arrow([vx(x)-0.25,vy(x)+0.75,0],[vx(xn)+0.1,vy(x)+0.75,0],
                       color=GREEN,stroke_width=6,buff=0,max_tip_length_to_length_ratio=0.2)
            glab=txt("gradient = uphill",size=24,color=ORANGE,weight=BOLD)
            glab.move_to([vx(x)+0.55,vy(x)+1.35,0])
            slab=txt("step opposite",size=24,color=GREEN,weight=BOLD)
            slab.move_to([(vx(x)+vx(xn))/2,vy(x)+1.12,0])
            self.play(Create(tan),FadeIn(grad),FadeIn(glab),run_time=0.65)
            if i==0:
                self.say("The gradient points uphill — so step the opposite way.")
            self.play(FadeIn(step),FadeIn(slab),run_time=0.5)
            dot=Dot([vx(x),vy(x)+0.17,0],radius=0.08,color=YELLOW); trail.add(dot)
            self.play(ball.animate.move_to([vx(xn),vy(xn)+0.17,0]),FadeIn(dot),
                      FadeOut(tan),FadeOut(grad),FadeOut(step),FadeOut(glab),FadeOut(slab),
                      run_time=0.85)
            self.wait(0.35)
        self.say("Each step rolls the ball further down the valley.")
        self.wait(1.6)
        # segment 04: steps shrink near minimum
        self.mark("04")
        small=[0.85,0.5,0.28,0.12,0.0]
        for i in range(len(small)-1):
            x,xn=small[i],small[i+1]
            tan=tangent(x,length=1.25)
            step=Arrow([vx(x)-0.15,vy(x)+0.62,0],[vx(xn)+0.05,vy(x)+0.62,0],
                       color=GREEN,stroke_width=5,buff=0,max_tip_length_to_length_ratio=0.3)
            self.play(Create(tan),FadeIn(step),run_time=0.45)
            if i==0:
                self.say("Near the bottom the slope flattens — steps shrink on their own.")
            dot=Dot([vx(x),vy(x)+0.17,0],radius=0.08,color=YELLOW); trail.add(dot)
            self.play(ball.animate.move_to([vx(xn),vy(xn)+0.17,0]),FadeIn(dot),
                      FadeOut(tan),FadeOut(step),run_time=0.7)
            self.wait(0.3)
        ring=Circle(radius=0.42,stroke_color=GREEN,stroke_width=4)
        ring.move_to([0,vy(0)+0.17,0])
        self.play(Create(ring),run_time=0.6)
        self.say("Gradient descent settles into the minimum.")
        self.wait(2.0)
        self.clear(head,curve,axis,xlab,ylab,minlab,ball,trail,ring)

    def mini_valley(self,cx):
        pts=[]
        for i in range(41):
            x=-2.6+5.2*i/40
            pts.append([cx+x*0.42,-1.55+0.32*x*x,0])
        c=VMobject(); c.set_points_smoothly(pts); c.set_stroke(color=BLUE,width=4)
        return c
    def mini_pt(self,cx,x,extra=0.0):
        return [cx+x*0.42,-1.55+0.32*x*x+0.13+extra,0]

    def compare_scene(self):
        head=header("LEARNING RATE","One knob, three fates")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        specs=[(-4.25,"lr too small","crawls",BLUE,[2.4,2.15,1.92,1.7,1.5,1.32]),
               (0,"lr just right","converges",GREEN,[2.4,1.4,0.7,0.3,0.05]),
               (4.25,"lr too big","diverges!",RED,None)]
        panels=[]; groups=[]
        for cx,title,note,color,path in specs:
            card=panel(3.9,3.9).move_to([cx,-0.25,0])
            t=txt(title,size=29,color=color,weight=BOLD,font=MONO); t.move_to([cx,1.32,0])
            n=txt(note,size=25,color=MUTED); n.move_to([cx,-1.95,0])
            curve=self.mini_valley(cx)
            g=VGroup(card,t,n,curve); panels.append(card); groups.append(g)
            self.play(FadeIn(g,shift=UP*0.15),run_time=0.55)
        # segment 05: too small
        self.mark("05")
        hl=SurroundingRectangle(panels[0],color=BLUE,buff=0.08,stroke_width=4,corner_radius=0.18)
        dots=VGroup(*[Dot(self.mini_pt(-4.25,x),radius=0.11,color=BLUE) for x in specs[0][4]])
        self.play(Create(hl),run_time=0.5)
        self.say("Too small: training crawls, still far from the minimum.")
        self.play(LaggedStart(*[FadeIn(d,scale=0.5) for d in dots],lag_ratio=0.3,run_time=2.2))
        self.wait(3.2)
        # segment 06: just right
        self.mark("06")
        hl2=SurroundingRectangle(panels[1],color=GREEN,buff=0.08,stroke_width=4,corner_radius=0.18)
        dots2=VGroup(*[Dot(self.mini_pt(0,x),radius=0.11,color=GREEN) for x in specs[1][4]])
        self.play(FadeTransform(hl,hl2),run_time=0.5); hl=hl2
        self.say("Just right: real progress every step, then a gentle landing.")
        self.play(LaggedStart(*[FadeIn(d,scale=0.5) for d in dots2],lag_ratio=0.35,run_time=2.0))
        self.wait(4.6)
        # segment 07: too big
        self.mark("07")
        hl3=SurroundingRectangle(panels[2],color=RED,buff=0.08,stroke_width=4,corner_radius=0.18)
        bounce=[(2.2,0),(-2.55,0.1),(2.75,0.1)]
        dots3=VGroup(); blines=VGroup(); prev=None
        for x,extra in bounce:
            p=self.mini_pt(4.25,x,extra)
            dots3.add(Dot(p,radius=0.13,color=RED))
            if prev is not None:
                blines.add(DashedLine(prev,p,color=RED,stroke_width=3,dash_length=0.1))
            prev=p
        boom=txt("loss explodes!",size=27,color=RED,weight=BOLD)
        boom.move_to([4.25,0.3,0])
        self.play(FadeTransform(hl,hl3),run_time=0.5); hl=hl3
        self.say("Too big: it overshoots and bounces higher every time.")
        self.play(LaggedStart(*[FadeIn(d,scale=0.5) for d in dots3],lag_ratio=0.4,run_time=1.8),
                  Create(blines))
        self.play(FadeIn(boom,scale=0.7),run_time=0.5)
        self.say("That is exactly the bug from the opening.")
        self.wait(3.6)
        self.clear(head,hl,dots,dots2,dots3,blines,boom,*groups)

    def trap_scene(self):
        self.mark("08")
        head=header("INTERVIEW TRAPS","Zero gradient is not always victory")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        # left: saddle / local min curve
        card1=panel(5.9,3.9).move_to([-3.15,-0.25,0])
        pts=[]
        for i in range(61):
            x=-2.6+5.2*i/60
            y=0.28*x*x-0.9*math.exp(-((x+1.5)**2)/0.35)-0.55*math.exp(-((x-0.4)**2)/0.3)
            pts.append([-3.15+x*0.95,-0.75+y*0.85,0])
        curve=VMobject(); curve.set_points_smoothly(pts); curve.set_stroke(color=BLUE,width=4)
        t1=txt("gradient = 0 can mean:",size=27,color=YELLOW,weight=BOLD); t1.move_to([-3.15,1.35,0])
        lab1=txt("local min",size=23,color=ORANGE,weight=BOLD); lab1.move_to([-4.55,-1.85,0])
        lab2=txt("saddle /\nflat spot",size=23,color=RED,weight=BOLD); lab2.move_to([-1.55,-1.8,0])
        g1=VGroup(card1,t1,curve,lab1,lab2)
        self.play(FadeIn(g1,shift=UP*0.15),run_time=0.7)
        self.say("Trap one: zero gradient can be a saddle or a local minimum.")
        self.wait(2.6)
        # right: feature scaling
        card2=panel(5.9,3.9).move_to([3.15,-0.25,0])
        t2=txt("unscaled features dominate",size=27,color=YELLOW,weight=BOLD); t2.move_to([3.15,1.35,0])
        bar1=RoundedRectangle(corner_radius=0.08,width=4.6,height=0.5,stroke_color=ORANGE,stroke_width=3,fill_color=ORANGE,fill_opacity=0.4)
        bar1.move_to([3.15,0.45,0])
        b1=txt("income  0 – 100,000",size=24,color=ORANGE,weight=BOLD,font=MONO); b1.move_to([3.15,0.45,0])
        bar2=RoundedRectangle(corner_radius=0.08,width=0.35,height=0.5,stroke_color=BLUE,stroke_width=3,fill_color=BLUE,fill_opacity=0.5)
        bar2.move_to([1.05,-0.45,0])
        b2=txt("age  0 – 100",size=24,color=BLUE,weight=BOLD,font=MONO); b2.move_to([2.6,-0.45,0])
        fix=txt("fix: standardize features first",size=26,color=GREEN,weight=BOLD); fix.move_to([3.15,-1.5,0])
        g2=VGroup(card2,t2,bar1,b1,bar2,b2,fix)
        self.play(FadeIn(g2,shift=UP*0.15),run_time=0.7)
        self.say("Trap two: unscaled features let one direction dominate — standardize first.")
        self.wait(4.6)
        self.clear(head,g1,g2)

    def code_scene(self):
        self.mark("09")
        head=header("THE UPDATE","One line does all the work")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        formula=txt("w  :=  w  −  lr  ×  dL/dw",size=52,color=YELLOW,weight=BOLD,font=MONO)
        if formula.width>11.5: formula.scale_to_fit_width(11.5)
        formula.move_to([0,1.35,0])
        sub=txt("new weight = old weight − learning rate × gradient",size=26,color=MUTED)
        sub.move_to([0,0.62,0])
        self.play(Write(formula),run_time=1.0)
        self.play(FadeIn(sub,shift=UP*0.12),run_time=0.5)
        self.say("w becomes w minus learning rate times the gradient.")
        card,lines=code_card([
            ("for step in range(steps):",YELLOW,0),
            ("grad = dL_dw(w)",BLUE,1),
            ("w = w - lr * grad",ORANGE,1),
            ("print(step, loss(w))   # watch it fall",GREEN,1),
        ],height=3.1,size=28)
        self.play(FadeIn(card),run_time=0.5)
        self.play(LaggedStart(*[FadeIn(l,shift=RIGHT*0.15) for l in lines],lag_ratio=0.25,run_time=1.6))
        box=SurroundingRectangle(lines[2],color=ORANGE,buff=0.1,stroke_width=3.5,corner_radius=0.1)
        self.play(Create(box),run_time=0.5)
        self.say("In code: one update line inside the training loop.")
        self.wait(3.8)
        self.clear(head,formula,sub,card,lines,box)

    def recap_scene(self):
        self.mark("10")
        head=header("RECAP","Say it in one breath")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        specs=[("1","step opposite\nthe gradient",BLUE),
               ("2","tune the\nlearning rate",ORANGE),
               ("3","watch the\nloss curve",GREEN)]
        groups=[]
        for j,(num,text,color) in enumerate(specs):
            x=-4.15+4.15*j
            card=panel(3.85,2.6).move_to([x,0.55,0])
            n=txt(num,size=40,color=color,weight=BOLD,font=MONO); n.move_to([x,1.25,0])
            t=txt(text,size=28,weight=BOLD); t.move_to([x,0.15,0])
            g=VGroup(card,n,t); groups.append(g)
            self.play(FadeIn(g,shift=UP*0.18),run_time=0.6)
            self.wait(0.7)
        self.say("Step opposite the gradient, tune the rate, watch the loss.")
        follow=txt("Follow-up: how would momentum or Adam change this picture?",
                   size=30,color=YELLOW,weight=BOLD)
        if follow.width>12.2: follow.scale_to_fit_width(12.2)
        follow.move_to([0,-1.55,0])
        self.play(FadeIn(follow,shift=UP*0.15),run_time=0.6)
        self.say("Follow-up: how would momentum or Adam change this picture?")
        end=txt("Gradient Descent & Learning Rate — 3 / 50",size=27,color=MUTED)
        end.move_to([0,-2.35,0])
        self.play(FadeIn(end,shift=UP*0.15),run_time=0.6)
        self.wait(3.6)
        self.clear(head,*groups,follow,end,run_time=0.9)
        self.wait(0.4)
