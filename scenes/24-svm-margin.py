"""
ML Interview 50, #24: Support Vector Machines & the Margin.
Draft: manim -qm ml24_svm_margin.py SvmMarginVideo
Final: manim -qh --frame_rate 30 ml24_svm_margin.py SvmMarginVideo
No LaTeX. Narration captions on screen; voiced final muxes Kokoro af_heart.
Voice is generic synthetic, not Megan's voice / not a clone.

Accuracy (original toy data, computed in-scene):
- Points built in (s,t) coords, s = signed distance along u=(0.8,0.6).
  Blue s>=0.9, orange s<=-0.9, three points at |s|=0.9. Convex-hull gap is
  exactly 1.80, so max-margin street width = 1.80 = 2/||w||, w=u/0.9.
- Soft-margin (w,b) for C in {0.05,0.3,10} were solved numerically offline
  (BFGS on 1/2||w||^2 + C*sum hinge, one orange outlier added at s=0.45);
  width / hinge sum / violations / errors shown are recomputed here.
- Hinge values max(0,1-m). Ring lift z=x^2+y^2: inner r=0.55 -> z=0.30,
  outer r=1.55 -> z=2.40, plane z=1.2 separates.
- RBF contours are zero level sets of sum_i y_i exp(-gamma||x-x_i||^2)
  (unit alphas, schematic SVM-like score), traced on a grid in-scene.
"""
import math, os
from manim import (BOLD, DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create,
                   DashedLine, Dot, FadeIn, FadeOut, FadeTransform,
                   LaggedStart, Line, Polygon, RoundedRectangle, Scene, Text,
                   Transform, VGroup, VMobject, Write)

BG="#0B1020"; PANEL="#151D33"; PANEL_EDGE="#2A3656"; INK="#F4F7FF"
MUTED="#9AA7C7"; BLUE="#4DA3FF"; ORANGE="#FF9F43"; GREEN="#3DDC84"
YELLOW="#FFD166"; RED="#FF6B6B"; SANS="Noto Sans"; MONO="DejaVu Sans Mono"
SEG=[11.25,10.16,12.12,10.67,12.48,12.21,10.20,10.44,11.57,11.50]  # narration dur + 0.9s gap

def txt(s,size=30,color=INK,weight=None,font=SANS):
    return Text(s,font=font,font_size=size,color=color,weight=weight if weight else "NORMAL")
def panel(w,h):
    return RoundedRectangle(corner_radius=0.18,width=w,height=h,stroke_color=PANEL_EDGE,
                            stroke_width=2,fill_color=PANEL,fill_opacity=0.92)
def caption_bar(text):
    bar=RoundedRectangle(corner_radius=0.16,width=12.4,height=0.66,stroke_color=PANEL_EDGE,
                         stroke_width=1.5,fill_color="#0E1528",fill_opacity=0.95)
    bar.move_to([0,-3.42,0]); t=txt(text,size=27)
    if t.width>11.9: t.scale_to_fit_width(11.9)
    t.move_to(bar.get_center()); return VGroup(bar,t)
def header(kicker,title):
    k=txt(kicker,size=22,color=YELLOW,weight=BOLD); k.to_edge(LEFT,buff=0.65).shift(UP*3.32)
    t=txt(title,size=40,weight=BOLD)
    if t.width>12.4: t.scale_to_fit_width(12.4)
    t.next_to(k,DOWN,buff=0.12,aligned_edge=LEFT)
    rule=Line(LEFT*6.45,RIGHT*6.45,color=PANEL_EDGE,stroke_width=2)
    rule.next_to(t,DOWN,buff=0.22); return VGroup(k,t,rule)
def chip(value,color,w=2.2,h=0.66,size=27):
    box=RoundedRectangle(corner_radius=0.12,width=w,height=h,stroke_color=color,stroke_width=3,
                         fill_color=color,fill_opacity=0.16)
    lab=txt(str(value),size=size,weight=BOLD,font=MONO)
    if lab.width>w-0.12: lab.scale_to_fit_width(w-0.12)
    lab.move_to(box.get_center()); return VGroup(box,lab)

# ---- toy data -------------------------------------------------------------
U=(0.8,0.6); V=(-0.6,0.8)
def st(s,t): return (s*U[0]+t*V[0], s*U[1]+t*V[1])
BLUE_ST=[(0.9,-1.1),(0.9,0.55),(1.5,-0.3),(1.8,0.9),(2.2,-1.2),(1.35,1.45)]
ORANGE_ST=[(-0.9,-0.25),(-1.45,-1.25),(-1.7,0.65),(-2.15,-0.45),(-1.3,1.5),(-2.0,1.25)]
BLUE_PTS=[st(s,t) for s,t in BLUE_ST]; ORANGE_PTS=[st(s,t) for s,t in ORANGE_ST]
SV_BLUE=[BLUE_PTS[0],BLUE_PTS[1]]; SV_ORANGE=[ORANGE_PTS[0]]
W_HARD=(U[0]/0.9,U[1]/0.9); B_HARD=0.0
MARGIN_W=2.0/math.hypot(*W_HARD)          # 1.80
OUTLIER=st(0.45,1.05)                    # orange point inside the street
SOFT_DATA=[(p,1) for p in BLUE_PTS]+[(p,-1) for p in ORANGE_PTS]+[(OUTLIER,-1)]
# numerically solved soft-margin solutions (see docstring)
SOFT={0.05:((0.460,0.333),-0.018),0.3:((0.894,0.457),-0.059),10:((0.919,0.439),-0.048)}
def soft_stats(w,b):
    ms=[y*(w[0]*p[0]+w[1]*p[1]+b) for p,y in SOFT_DATA]
    return (2.0/math.hypot(*w), sum(max(0.0,1-m) for m in ms),
            sum(1 for m in ms if m<1), sum(1 for m in ms if m<0))

# plot mapping (left panel)
CX,CY,SC=-3.55,0.02,0.88
BOX=(-2.95,2.95,-2.42,2.42)
def P(p): return [CX+p[0]*SC, CY+p[1]*SC, 0]
def clip_line(w,b,c):
    """Segment of w.p+b=c clipped to BOX, in data coords."""
    pts=[]; x0,x1,y0,y1=BOX
    for x in (x0,x1):
        if abs(w[1])>1e-9:
            y=(c-b-w[0]*x)/w[1]
            if y0<=y<=y1: pts.append((x,y))
    for y in (y0,y1):
        if abs(w[0])>1e-9:
            x=(c-b-w[1]*y)/w[0]
            if x0<=x<=x1: pts.append((x,y))
    uniq=[]
    for p in pts:
        if all(math.hypot(p[0]-q[0],p[1]-q[1])>1e-6 for q in uniq): uniq.append(p)
    return uniq[:2]
def street(w,b):
    """Polygon |w.p+b|<=1 clipped to BOX (Sutherland-Hodgman)."""
    x0,x1,y0,y1=BOX
    poly=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
    for sign in (1,-1):
        out=[]
        for i in range(len(poly)):
            cur,prv=poly[i],poly[i-1]
            dc=sign*(w[0]*cur[0]+w[1]*cur[1]+b)-1
            dp=sign*(w[0]*prv[0]+w[1]*prv[1]+b)-1
            if dc<=0:
                if dp>0:
                    f=dp/(dp-dc); out.append((prv[0]+f*(cur[0]-prv[0]),prv[1]+f*(cur[1]-prv[1])))
                out.append(cur)
            elif dp<=0:
                f=dp/(dp-dc); out.append((prv[0]+f*(cur[0]-prv[0]),prv[1]+f*(cur[1]-prv[1])))
        poly=out
    m=Polygon(*[P(p) for p in poly],stroke_width=0,fill_color=YELLOW,fill_opacity=0.14)
    return m
def boundary(w,b,color=INK,width=5,dashed=False):
    seg=clip_line(w,b,0)
    if dashed: return DashedLine(P(seg[0]),P(seg[1]),color=color,stroke_width=width,dash_length=0.14)
    return Line(P(seg[0]),P(seg[1]),color=color,stroke_width=width)
def edge(w,b,c,color):
    seg=clip_line(w,b,c)
    return DashedLine(P(seg[0]),P(seg[1]),color=color,stroke_width=3.5,dash_length=0.12)
def dots_group(extra_outlier=False):
    g=VGroup()
    for p in BLUE_PTS: g.add(Dot(P(p),radius=0.10,color=BLUE))
    for p in ORANGE_PTS: g.add(Dot(P(p),radius=0.10,color=ORANGE))
    if extra_outlier:
        g.add(Dot(P(OUTLIER),radius=0.11,color=ORANGE))
        ring=Circle(radius=0.20,color=RED,stroke_width=4).move_to(P(OUTLIER)); g.add(ring)
    return g
def stage_panels(ltitle):
    lpan=panel(6.1,4.85).move_to([CX,CY,0]); rpan=panel(5.55,4.85).move_to([3.62,CY,0])
    lt=txt(ltitle,size=23,color=YELLOW,weight=BOLD)
    if lt.width>5.7: lt.scale_to_fit_width(5.7)
    lt.move_to([CX,2.18,0])
    return lpan,rpan,lt

class BaseVideo(Scene):
    def mark(self,label):
        self.seg_start=self.time
        if os.environ.get("LC_MARK"): print(f"MARK {label} {self.time:.2f}",flush=True)
    def finish(self,idx):
        r=self.seg_start+SEG[idx-1]-self.time
        if r>0.05: self.wait(r)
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

class SvmMarginVideo(BaseVideo):
    def construct(self):
        self.camera.background_color=BG; self.caption=None; self.seg_start=0.0
        self.title_scene()      # 01
        self.street_scene()     # 02 widen, 03 support vectors
        self.hinge_scene()      # 04
        self.soft_scene()       # 05 small C, 06 raise C
        self.kernel_scene()     # 07 lift, 08 RBF
        self.trap_scene()       # 09
        self.recap_scene()      # 10

    # -- 01 title -----------------------------------------------------------
    def title_scene(self):
        self.mark("01")
        badge=txt("ML INTERVIEW 50   •   CLASSIFICATION",size=23,color=YELLOW,weight=BOLD).move_to([0,3.05,0])
        num=txt("24.",size=40,color=YELLOW,weight=BOLD,font=MONO)
        title=txt("Support Vector Machines & the Margin",size=46,weight=BOLD)
        if title.width>11.0: title.scale_to_fit_width(11.0)
        row=VGroup(num,title).arrange(RIGHT,buff=0.35).move_to([0,2.35,0])
        hook=txt("Many lines separate perfectly — which one survives new data?",
                 size=31,color=MUTED).move_to([0,1.62,0])
        dots=dots_group()
        cands=VGroup(
            boundary((1,0),0,color=MUTED,width=3.5,dashed=True),
            boundary(W_HARD,-0.55/0.9,color=MUTED,width=3.5,dashed=True),
            boundary(W_HARD,0.55/0.9,color=MUTED,width=3.5,dashed=True))
        # shift mini-plot group down-left is unnecessary: data coords already left;
        # add right-side chips
        c1=chip("all separate ✓",GREEN,w=2.9,h=0.72,size=29).move_to([3.5,0.45,0])
        c2=chip("widest street wins",YELLOW,w=3.5,h=0.72,size=29).move_to([3.5,-0.55,0])
        sub=txt("the margin is the\nsafety buffer",size=27,color=MUTED).move_to([3.5,-1.6,0])
        self.play(FadeIn(badge,shift=DOWN*0.2),run_time=0.6)
        self.play(Write(row),run_time=1.1)
        self.play(FadeIn(hook,shift=UP*0.15),run_time=0.6)
        self.play(LaggedStart(*[FadeIn(d,scale=0.5) for d in dots],lag_ratio=0.05,run_time=0.9))
        self.play(LaggedStart(*[Create(c) for c in cands],lag_ratio=0.35,run_time=1.5))
        self.play(FadeIn(c1,shift=UP*0.12),FadeIn(c2,shift=UP*0.12),FadeIn(sub),run_time=0.7)
        self.say("Perfect on training data is not enough — choose the widest street.")
        self.wait(1.6); self.finish(1)
        self.clear(badge,row,hook,dots,cands,c1,c2,sub)

    # -- 02 street widening, 03 support vectors -----------------------------
    def street_scene(self):
        self.mark("02")
        head=header("THE MARGIN","Widen the empty street")
        lpan,rpan,lt=stage_panels("two classes, one boundary")
        dots=dots_group()
        # narrow street hugging blue: boundary s=0.55, half-width 0.25
        wn=(U[0]/0.25,U[1]/0.25); bn=-0.55/0.25
        st_n=street(wn,bn); bd_n=boundary(wn,bn)
        ed_n=VGroup(edge(wn,bn,1,BLUE),edge(wn,bn,-1,ORANGE))
        read_n=VGroup(txt("NARROW",size=30,color=RED,weight=BOLD,font=MONO),
                      txt("street width  0.50",size=27,font=MONO),
                      txt("a little noise and\nnew points cross over",size=24,color=MUTED)
                      ).arrange(DOWN,buff=0.32).move_to([3.62,0.35,0])
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        self.play(FadeIn(lpan),FadeIn(rpan),FadeIn(lt),run_time=0.6)
        self.play(FadeIn(dots),FadeIn(st_n),Create(bd_n),FadeIn(ed_n),FadeIn(read_n),run_time=1.0)
        self.say("Hugging one class: correct, but no room for noise.")
        self.wait(1.5)
        st_w=street(W_HARD,B_HARD); bd_w=boundary(W_HARD,B_HARD)
        ed_w=VGroup(edge(W_HARD,B_HARD,1,BLUE),edge(W_HARD,B_HARD,-1,ORANGE))
        read_w=VGroup(txt("MAX MARGIN",size=30,color=GREEN,weight=BOLD,font=MONO),
                      txt(f"street width  {MARGIN_W:.2f}",size=27,font=MONO),
                      txt("same accuracy,\nfar more safety",size=24,color=MUTED)
                      ).arrange(DOWN,buff=0.32).move_to([3.62,0.35,0])
        self.play(Transform(st_n,st_w),Transform(bd_n,bd_w),Transform(ed_n,ed_w),
                  FadeTransform(read_n,read_w),run_time=2.4)
        self.say("Slide and rotate until the empty street is widest.")
        self.wait(1.4); self.finish(2)

        self.mark("03")
        head2=header("SUPPORT VECTORS","Only the closest points matter")
        rings=VGroup()
        for p in SV_BLUE+SV_ORANGE:
            rings.add(Circle(radius=0.21,color=YELLOW,stroke_width=5).move_to(P(p)))
        sv_lab=txt("support vectors",size=24,color=YELLOW,weight=BOLD).move_to([CX-1.7,-2.05,0])
        formula=VGroup(
            txt("margin width = 2 / ‖w‖",size=30,color=YELLOW,weight=BOLD,font=MONO),
            txt("minimize  ½‖w‖²",size=27,font=MONO),
            txt("subject to  y(w·x + b) ≥ 1",size=25,font=MONO),
            txt("far points: no influence",size=24,color=MUTED),
        ).arrange(DOWN,buff=0.34).move_to([3.62,0.3,0])
        if formula.width>5.1: formula.scale_to_fit_width(5.1)
        self.play(FadeTransform(head,head2),run_time=0.6); head=head2
        self.play(LaggedStart(*[Create(r) for r in rings],lag_ratio=0.3,run_time=1.1),
                  FadeIn(sv_lab),FadeTransform(read_w,formula),run_time=1.1)
        self.say("Three points touch the edges — they alone define the boundary.")
        # move a far blue point further out; boundary stays
        far=dots[4]  # BLUE_PTS[4], s=2.2
        self.play(far.animate.shift([0.55*SC,0.42*SC,0]),run_time=1.1)
        self.say("Move a far point: the boundary does not budge.")
        self.play(far.animate.shift([-0.55*SC,-0.42*SC,0]),run_time=0.8)
        self.wait(1.2); self.finish(3)
        self.clear(head,lpan,rpan,lt,dots,st_n,bd_n,ed_n,rings,sv_lab,formula)

    # -- 04 hinge loss --------------------------------------------------------
    def hinge_scene(self):
        self.mark("04")
        head=header("HINGE LOSS","Charge for intruding on the street")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        lpan,rpan,lt=stage_panels("loss vs signed margin  m = y·f(x)")
        # axes: m in [-1.6,2.2], loss in [0,2.6]
        ox,oy=-6.05,-1.55; sx,sy=1.32,1.18
        def hp(m,l): return [ox+(m+1.6)*sx, oy+l*sy, 0]
        axes=VGroup(Line(hp(-1.6,0),hp(2.2,0),color=PANEL_EDGE,stroke_width=3),
                    Line(hp(-1.6,0),hp(-1.6,2.6),color=PANEL_EDGE,stroke_width=3),
                    txt("m →",size=21,color=MUTED).move_to(hp(2.05,-0.38)),
                    txt("loss",size=21,color=MUTED).move_to(hp(-1.95,2.35)))
        for m in (-1,0,1):
            axes.add(Line(hp(m,0),hp(m,0.12),color=MUTED,stroke_width=2),
                     txt(str(m),size=21,color=MUTED,font=MONO).move_to(hp(m,-0.36)))
        curve=VMobject(); curve.set_points_as_corners(
            [hp(-1.6,2.6),hp(1,0),hp(2.2,0)]); curve.set_stroke(color=YELLOW,width=6)
        zone=VGroup(txt("wrong\nside",size=20,color=RED).move_to(hp(-0.85,0.55)),
                    txt("inside\nstreet",size=20,color=ORANGE).move_to(hp(0.5,0.55)),
                    txt("safe:\nloss 0",size=20,color=GREEN).move_to(hp(1.62,0.55)))
        formula=txt("hinge = max(0, 1 − m)",size=31,color=YELLOW,weight=BOLD,font=MONO)
        formula.move_to([3.62,1.75,0])
        if formula.width>5.1: formula.scale_to_fit_width(5.1)
        rows=VGroup()
        for j,m in enumerate([-1,0,0.5,1]):
            rows.add(txt(f"m = {m:+.1f}   loss = {max(0.0,1-m):.1f}",size=27,font=MONO,
                         color=RED if m<0 else (ORANGE if m<1 else GREEN)))
        rows.arrange(DOWN,buff=0.34,aligned_edge=LEFT).move_to([3.62,0.15,0])
        note=txt("correct but close\nstill pays",size=24,color=MUTED).move_to([3.62,-1.75,0])
        self.play(FadeIn(lpan),FadeIn(rpan),FadeIn(lt),FadeIn(axes),run_time=0.7)
        self.play(Create(curve),FadeIn(zone),FadeIn(formula),run_time=1.2)
        self.say("Zero beyond the margin — then loss grows linearly.")
        marker=Dot(hp(1.6,0),radius=0.12,color=INK)
        self.play(FadeIn(marker),FadeIn(rows),FadeIn(note),run_time=0.7)
        for m in (0.5,0.0,-1.0):
            self.play(marker.animate.move_to(hp(m,max(0.0,1-m))),run_time=0.85)
        self.say("Inside the street pays. Across the boundary pays more.")
        self.wait(1.4); self.finish(4)
        self.clear(head,lpan,rpan,lt,axes,curve,zone,formula,rows,note,marker)

    # -- 05/06 soft margin C --------------------------------------------------
    def c_slider(self,frac,label):
        x0,x1,y=1.55,5.7,-1.95
        g=VGroup(Line([x0,y,0],[x1,y,0],color=PANEL_EDGE,stroke_width=6),
                 Line([x0,y,0],[x0+frac*(x1-x0),y,0],color=YELLOW,stroke_width=6),
                 Dot([x0+frac*(x1-x0),y,0],radius=0.16,color=YELLOW),
                 txt(label,size=28,color=YELLOW,weight=BOLD,font=MONO).move_to([3.62,y+0.5,0]),
                 txt("small C",size=20,color=MUTED,font=MONO).move_to([x0,y-0.4,0]),
                 txt("large C",size=20,color=MUTED,font=MONO).move_to([x1,y-0.4,0]))
        return g
    def soft_readout(self,C):
        w,b=SOFT[C]; width,hinge,viol,err=soft_stats(w,b)
        g=VGroup(txt(f"street width   {width:.2f}",size=27,font=MONO),
                 txt(f"total hinge    {hinge:.2f}",size=27,font=MONO),
                 txt(f"violations     {viol} of {len(SOFT_DATA)}",size=27,font=MONO),
                 txt(f"errors         {err}",size=27,font=MONO,
                     color=RED if err else GREEN)
                 ).arrange(DOWN,buff=0.3,aligned_edge=LEFT).move_to([3.62,0.55,0])
        return g
    def soft_scene(self):
        self.mark("05")
        head=header("SOFT MARGIN","Violations allowed — at a price")
        lpan,rpan,lt=stage_panels("one orange outlier in the street")
        dots=dots_group(extra_outlier=True)
        formula=txt("min  ½‖w‖² + C·Σ hinge",size=29,color=YELLOW,weight=BOLD,font=MONO)
        formula.move_to([3.62,1.85,0])
        if formula.width>5.1: formula.scale_to_fit_width(5.1)
        w,b=SOFT[0.05]
        st=street(w,b); bd=boundary(w,b); ed=VGroup(edge(w,b,1,BLUE),edge(w,b,-1,ORANGE))
        read=self.soft_readout(0.05); sld=self.c_slider(0.08,"C = 0.05")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        self.play(FadeIn(lpan),FadeIn(rpan),FadeIn(lt),FadeIn(dots),run_time=0.7)
        self.play(FadeIn(st),Create(bd),FadeIn(ed),FadeIn(formula),run_time=1.0)
        self.play(FadeIn(read),FadeIn(sld),run_time=0.7)
        self.say("Small C: wide street, violations tolerated, outlier ignored.")
        self.wait(1.8); self.finish(5)

        self.mark("06")
        head2=header("THE C DIAL","Margin width versus errors")
        self.play(FadeTransform(head,head2),run_time=0.6); head=head2
        for C,frac,cap in [(0.3,0.45,"Raise C: street narrows, hinge total falls."),
                           (10,0.95,"Large C: it still pays hinge rather than obey the outlier.")]:
            w,b=SOFT[C]
            nst=street(w,b); nbd=boundary(w,b)
            ned=VGroup(edge(w,b,1,BLUE),edge(w,b,-1,ORANGE))
            nread=self.soft_readout(C); nsld=self.c_slider(frac,f"C = {C:g}")
            self.play(Transform(st,nst),Transform(bd,nbd),Transform(ed,ned),
                      FadeTransform(read,nread),FadeTransform(sld,nsld),run_time=1.9)
            read,sld=nread,nsld
            self.say(cap); self.wait(1.1)
        warn=txt("tune C by cross-validation",size=24,color=YELLOW,weight=BOLD)
        warn.move_to([CX,-2.05,0])
        self.play(FadeIn(warn,shift=UP*0.12),run_time=0.6)
        self.wait(1.2); self.finish(6)
        self.clear(head,lpan,rpan,lt,dots,st,bd,ed,formula,read,sld,warn)

    # -- 07 kernel lift, 08 RBF ----------------------------------------------
    def kernel_scene(self):
        self.mark("07")
        head=header("KERNEL TRICK","Lift it until a plane works")
        lpan,rpan,lt=stage_panels("ring around a cluster: no line works")
        rt=txt("add height  z = x² + y²",size=23,color=YELLOW,weight=BOLD).move_to([3.62,2.18,0])
        inner=[]; outer=[]
        for i in range(7):
            a=2*math.pi*i/7; inner.append((0.55*math.cos(a),0.55*math.sin(a)))
        for i in range(11):
            a=2*math.pi*i/11+0.2; outer.append((1.55*math.cos(a),1.55*math.sin(a)))
        ring_dots=VGroup(*[Dot(P(p),radius=0.10,color=BLUE) for p in inner],
                         *[Dot(P(p),radius=0.10,color=ORANGE) for p in outer])
        tried=boundary((1,0),0,color=RED,width=4,dashed=True)
        cross=txt("✗",size=40,color=RED,weight=BOLD).move_to(P((0,1.95)))
        # right: r (0..1.8) vs z=r^2 (0..3)
        ox,oy=1.75,-1.65; sx,sy=2.05,1.05
        def rp(r,z): return [ox+r*sx, oy+z*sy, 0]
        axes=VGroup(Line(rp(0,0),rp(1.85,0),color=PANEL_EDGE,stroke_width=3),
                    Line(rp(0,0),rp(0,3.0),color=PANEL_EDGE,stroke_width=3),
                    txt("radius r →",size=21,color=MUTED).move_to(rp(0.95,-0.42)),
                    txt("z",size=21,color=MUTED).move_to(rp(-0.22,2.85)))
        parab=VMobject(); parab.set_points_smoothly(
            [rp(1.8*i/60,(1.8*i/60)**2) for i in range(61)])
        parab.set_stroke(color=MUTED,width=3)
        lift_dots=VGroup(*[Dot(rp(0.55,0.55**2),radius=0.10,color=BLUE) for _ in range(1)],
                         *[Dot(rp(1.55,1.55**2),radius=0.10,color=ORANGE) for _ in range(1)])
        # spread lifted dots slightly in r for visibility (schematic jitter)
        lift_dots=VGroup()
        for i in range(7): lift_dots.add(Dot(rp(0.55+0.05*math.sin(i*2.1),0.30+0.05*math.cos(i*1.7)),radius=0.09,color=BLUE))
        for i in range(11): lift_dots.add(Dot(rp(1.55+0.06*math.sin(i*1.3),2.40+0.09*math.cos(i*2.3)),radius=0.09,color=ORANGE))
        plane=Line(rp(0,1.2),rp(1.85,1.2),color=GREEN,stroke_width=5)
        plane_lab=txt("plane  z = 1.2  ✓",size=24,color=GREEN,weight=BOLD,font=MONO).move_to(rp(0.92,1.55))
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        self.play(FadeIn(lpan),FadeIn(rpan),FadeIn(lt),FadeIn(rt),run_time=0.6)
        self.play(FadeIn(ring_dots),Create(tried),FadeIn(cross),run_time=1.0)
        self.say("A ring around a cluster: every straight line fails.")
        self.wait(1.2)
        self.play(FadeIn(axes),Create(parab),run_time=1.0)
        self.play(FadeIn(lift_dots,shift=UP*0.3),Create(plane),FadeIn(plane_lab),run_time=1.2)
        self.say("Lift by radius squared — now one flat plane separates them.")
        self.wait(1.4); self.finish(7)
        self.clear(head,lpan,rpan,lt,rt,ring_dots,tried,cross,axes,parab,lift_dots,plane,plane_lab)

        self.mark("08")
        head=header("RBF KERNEL","Similarity bends the boundary")
        lpan,rpan,lt=stage_panels("boundary = zero of the kernel score")
        # clusters
        cc=(-0.35,0.0)
        blue_c=[(cc[0]+0.62*math.cos(a),0.62*math.sin(a)) for a in (0.3,1.35,2.4,3.45,4.5,5.55)]
        orange_c=[(cc[0]+1.8*math.cos(a),1.8*math.sin(a)) for a in
                  [i*math.pi/4+0.2 for i in range(8)]]
        pts=[(p,1) for p in blue_c]+[(p,-1) for p in orange_c]
        dots=VGroup(*[Dot(P(p),radius=0.10,color=BLUE if y>0 else ORANGE) for p,y in pts])
        def contour(gamma):
            def f(x,y): return sum(yy*math.exp(-gamma*((x-p[0])**2+(y-p[1])**2)) for p,yy in pts)
            segs=VGroup(); n=46; lo,hi=-2.6,2.6; h=(hi-lo)/n
            vals=[[f(lo+i*h,lo+j*h) for i in range(n+1)] for j in range(n+1)]
            for j in range(n):
                for i in range(n):
                    corners=[(lo+i*h,lo+j*h,vals[j][i]),(lo+(i+1)*h,lo+j*h,vals[j][i+1]),
                             (lo+(i+1)*h,lo+(j+1)*h,vals[j+1][i+1]),(lo+i*h,lo+(j+1)*h,vals[j+1][i])]
                    cross_pts=[]
                    for k in range(4):
                        a,b2=corners[k],corners[(k+1)%4]
                        if (a[2]<0)!=(b2[2]<0):
                            t=a[2]/(a[2]-b2[2])
                            cross_pts.append((a[0]+t*(b2[0]-a[0]),a[1]+t*(b2[1]-a[1])))
                    if len(cross_pts)>=2:
                        segs.add(Line(P(cross_pts[0]),P(cross_pts[1]),color=YELLOW,stroke_width=4))
                    if len(cross_pts)==4:
                        segs.add(Line(P(cross_pts[2]),P(cross_pts[3]),color=YELLOW,stroke_width=4))
            return segs
        formula=VGroup(txt("K(x, z) =",size=28,color=YELLOW,weight=BOLD,font=MONO),
                       txt("exp(−γ‖x − z‖²)",size=28,color=YELLOW,weight=BOLD,font=MONO),
                       txt("no explicit lift:\nsimilarities only",size=24,color=MUTED),
                       ).arrange(DOWN,buff=0.32).move_to([3.62,1.05,0])
        g_lab=chip("γ = 0.45  smooth loop",GREEN,w=3.6,h=0.68,size=26).move_to([3.62,-1.15,0])
        cont=contour(0.45)
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        self.play(FadeIn(lpan),FadeIn(rpan),FadeIn(lt),FadeIn(dots),FadeIn(formula),run_time=0.8)
        self.play(Create(cont),FadeIn(g_lab),run_time=1.6)
        self.say("R B F similarity curves the boundary around the clusters.")
        self.wait(1.4)
        cont2=contour(4.0)
        g_lab2=chip("γ = 4.0  hugs points!",RED,w=3.6,h=0.68,size=26).move_to([3.62,-1.15,0])
        self.play(FadeTransform(cont,cont2),FadeTransform(g_lab,g_lab2),run_time=1.8)
        cont,g_lab=cont2,g_lab2
        self.say("Too much gamma: the loop shrinks onto points — overfitting.")
        self.wait(1.4); self.finish(8)
        self.clear(head,lpan,rpan,lt,dots,cont,formula,g_lab)

    # -- 09 traps -------------------------------------------------------------
    def trap_scene(self):
        self.mark("09")
        head=header("THE TRAPS","Scale first; scores are not probabilities")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        cards=[]
        specs=[("1 · SCALE FEATURES",ORANGE,
                "income  $0–50,000\nratio      0–1\n\ndistance hears only\nthe big-unit feature.\nStandardize first."),
               ("2 · NOT A PROBABILITY",BLUE,
                "score  +2.0  ≠  95% sure\nscore  +0.2  ≠  55% sure\n\ndistance ≠ probability.\nCalibrate (Platt / isotonic)\non held-out data.")]
        for j,(title,note,col) in enumerate([(s[0],s[2],s[1]) for s in specs]):
            x=-3.25+6.5*j
            card=panel(5.9,3.9).move_to([x,0.25,0])
            g=VGroup(txt(title,size=27,color=col,weight=BOLD,font=MONO),
                     txt(note,size=25,color=MUTED,font=MONO))
            if g.width>5.4: g.scale_to_fit_width(5.4)
            g.arrange(DOWN,buff=0.4).move_to(card.get_center())
            cards.append(VGroup(card,g))
        self.play(FadeIn(cards[0],shift=UP*0.15),run_time=0.8)
        self.say("Trap one: unscaled features distort every distance.")
        self.wait(2.0)
        self.play(FadeIn(cards[1],shift=UP*0.15),run_time=0.8)
        self.say("Trap two: boundary distance is not a probability — calibrate it.")
        self.wait(2.0); self.finish(9)
        self.clear(head,*cards)

    # -- 10 recap -------------------------------------------------------------
    def recap_scene(self):
        self.mark("10")
        head=header("RECAP","Widest street, priced violations")
        self.play(FadeIn(head,shift=DOWN*0.15),run_time=0.6)
        steps=[("MARGIN","widest street\nsupport vectors",GREEN),
               ("SOFT + C","hinge loss prices\nviolations",YELLOW),
               ("KERNEL","lift implicitly\ncurve the boundary",BLUE)]
        cards=[]
        for j,(title,note,col) in enumerate(steps):
            x=-4.15+4.15*j
            card=panel(3.85,2.5).move_to([x,0.95,0])
            g=VGroup(txt(title,size=27,color=col,weight=BOLD,font=MONO),
                     txt(note,size=24,color=MUTED)).arrange(DOWN,buff=0.3)
            g.move_to(card.get_center()); cards.append(VGroup(card,g))
        self.play(LaggedStart(*[FadeIn(c,shift=UP*0.15) for c in cards],lag_ratio=0.25,run_time=1.2))
        self.say("Widest street, support vectors, hinge loss, C, kernels.")
        self.wait(2.2)
        qcard=panel(11.6,1.55).move_to([0,-1.35,0])
        q=VGroup(txt("FOLLOW-UP",size=21,color=YELLOW,weight=BOLD,font=MONO),
                 txt("Overlapping classes, unscaled features — what do you fix first, and why?",
                     size=27,weight=BOLD)).arrange(DOWN,buff=0.14)
        if q.width>11.1: q.scale_to_fit_width(11.1)
        q.move_to(qcard.get_center())
        self.play(FadeIn(qcard),FadeIn(q,shift=UP*0.12),run_time=0.7)
        self.say("Follow-up: overlapping and unscaled — what do you fix first?")
        end=txt("Support Vector Machines & the Margin — 24 / 50",size=24,color=MUTED,font=MONO)
        end.move_to([0,-2.55,0])
        self.play(FadeIn(end,shift=UP*0.1),run_time=0.5)
        self.finish(10)
        self.clear(head,qcard,q,end,*cards,run_time=0.6)
        self.wait(0.2)
