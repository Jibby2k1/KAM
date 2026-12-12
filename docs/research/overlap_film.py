"""Original, deterministic, silent KAM lesson rendered with vector paths.

Run python overlap_film.py --preview to inspect an eight-frame proof.
Run python overlap_film.py to encode, verify and sample the finished movie.
Requires Python 3, Matplotlib (including its bundled DejaVu fonts), NumPy,
FFmpeg with libx264, and ffprobe. No footage, external typefaces or audio.
"""
from pathlib import Path
from functools import lru_cache
import json
import math
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".scratch" / "mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import matplotlib
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as VPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from matplotlib.colors import to_rgba

W,H,FPS=1920,1080,30
S=W/1600
SECONDS=39.6
FRAMES=round(SECONDS*FPS)
MOVIE=ROOT/"component-overlap.mp4"
FONTDIR=Path(matplotlib.get_data_path())/"fonts"/"ttf"
INK="#142B43"; GREY="#486077"; RULE="#D6E1E9"; PAPER="#FAFCFE"; WHITE="#FFFFFF"
TEAL="#00766C"; BLUE="#2A5DA3"; WARM="#B44818"; SKY="#E8F0F8"
MINT="#D5EDE9"; PALE="#F8E9DE"
# Each text cue is also recoverable as plain text from the output transcript.
CUES=[
 (0.0,  ("Both sources write half the words.", "You see A or B, never the source.")),
 (6.8,  ("A 10-point gap retains 1% of the gate information", "available from visible source labels.")),
 (12.8, ("The fraction is the gap squared.", "An 80-point gap retains 64%.")),
 (18.4, ("Start at 20%. Estimate who wrote each word,", "then average those guesses.")),
 (23.9, ("The wider gap lets the gate learn faster", "from the same 50–50 mix of words.")),
 (29.0, ("Near the target, one EM step leaves about", "99% or 36% of a small error.")),
 (34.6, ("These local rates assume fixed predictors.", "Training a network with Adam can behave differently.")),
]
SECTIONS=[0,6.8,18.4,29.0,SECONDS]
SAMPLES=[1.35,8.9,13.86,16.8,21.35,27.25,32.8,37.8]
def ease(x):
    x=max(0,min(1,x))
    return x*x*x*(x*(x*6-15)+10)
def ramp(t,l,r):
    return ease((t-l)/(r-l))
def fade(t,l,r):
    return min(ramp(t,l,l+.20) if l else 1., ramp(-t,-r,-r+.20) if r<SECONDS else 1.)
def pick(t,seq):
    return max(j for j,s in enumerate(seq) if t>=s)

@lru_cache(None)
def rgba(color,alpha=1.):
    return to_rgba(color,alpha)
@lru_cache(maxsize=480)
def word(s,bold):
    name="DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    obj=TextPath((0,0),s,size=1,prop=FontProperties(fname=str(FONTDIR/name)))
    # Glyph control point bounds conservatively enclose every curve.
    pts=obj.vertices[obj.codes!=VPath.CLOSEPOLY]
    return obj,pts.min(axis=0),pts.max(axis=0)

class Frame:
    def __init__(self,t):
        self.t=t
        self.r=RendererAgg(W,H,72)
        self.gc=self.r.new_gc()
        self.gc.set_capstyle("round")
        self.gc.set_joinstyle("round")
        self.screen=Affine2D().scale(S,-S).translate(0,H)
        self.boxes=[]
        self.opacity=1
        self.rect(0,0,1600,900,PAPER)
    def paint(self,path,fill=None,stroke=None,width=1,alpha=1,transform=None):
        alpha=round(alpha*self.opacity,4)
        if alpha<=0:return
        self.gc.set_linewidth(width*S if stroke else 0)
        if stroke:self.gc.set_foreground(rgba(stroke,alpha))
        self.r.draw_path(self.gc,path,transform or self.screen,rgba(fill,alpha) if fill else None)
    def rect(self,x,y,w,h,c,alpha=1):
        if w<=0 or h<=0:return
        self.paint(VPath.unit_rectangle(),c,alpha=alpha,transform=Affine2D().scale(w,h).translate(x,y)+self.screen)
    def dot(self,x,y,r,c,edge=None,stroke=2,alpha=1):
        self.paint(VPath.unit_circle(),c,edge,stroke,alpha,Affine2D().scale(r,r).translate(x,y)+self.screen)
    def line(self,x,y,x1,y1,c,width=2,alpha=1):
        self.paint(VPath([(x,y),(x1,y1)]),stroke=c,width=width,alpha=alpha)
    def path(self,pts,c,width,alpha=1):
        self.paint(VPath(pts),stroke=c,width=width,alpha=alpha)
    def label(self,s,x,y,size=32,color=INK,bold=False,align="left",alpha=1):
        # y is the optical center. Verify every glyph rectangle on every frame.
        if self.opacity*alpha<.001:return
        p,lo,hi=word(s,bold)
        w,h=(hi-lo)*size
        L=x-w*{"left":0,"center":.5,"right":1}[align]
        T=y-h/2
        assert L>=38 and T>=20 and L+w<=1562 and T+h<=878,(self.t,s,L,T,w,h)
        for r,t0,rr,bb,txt in self.boxes:
            assert min(L+w,rr)-max(L,r)<-2 or min(T+h,bb)-max(T,t0)<-2,(self.t,s,txt)
        self.boxes.append((L,T,L+w,T+h,s))
        tf=Affine2D().scale(size,-size).translate(L-lo[0]*size,T+hi[1]*size)
        self.paint(p,color,alpha=alpha,transform=tf+self.screen)
    def chrome(self,j):
        self.rect(0,0,1600,7,RULE)
        self.rect(0,0,1600*(self.t+1/FPS)/SECONDS,7,TEAL)
        # Small geometric mark for the two components feeding a shared event.
        self.line(80,46,117,57,BLUE,6);self.line(80,68,117,57,TEAL,6)
        self.dot(80,46,7,BLUE);self.dot(80,68,7,TEAL);self.dot(117,57,7,INK)
        self.label("KAM",142,57,28,INK,True)
        self.label("Geometry of retrieval",244,57,26,GREY)
        self.label(["01   /   Hidden sources","02   /   Fisher information","03   /   Learning the gate","04   /   Local rate"][j],1520,57,25,GREY,True,"right")
        self.line(76,97,1524,97,RULE)
        self.rect(0,748,1600,152,INK)
        k=pick(self.t,[x[0] for x in CUES])
        t0,lines=CUES[k]
        t1=CUES[k+1][0] if k+1<len(CUES) else SECONDS
        a=fade(self.t,t0,t1)
        for i,line in enumerate(lines):
            self.label(line,800,797+i*55,39,WHITE,False,"center",a)
    def title(self,s):
        self.label(s,77,162,56,INK,True)
    def finish(self):
        return memoryview(self.r.buffer_rgba()).cast("B")

def flow(f,x,y,u,v,h,c,t,offset,accent):
    # Ribbon boundaries use a cubic whose x-coordinate is affine.
    z=(u-x)/3
    pts=[(x,y),(x+z,y),(u-z,v),(u,v),(u,v+h),(u-z,v+h),(x+z,y+h),(x,y+h),(x,y)]
    f.paint(VPath(pts,[1,4,4,4,2,4,4,4,79]),c,alpha=.29)
    n=max(1,round(h/34))
    # Tracers keep a constant screen speed in x and follow the actual curves.
    for j in range(n):
        a=(t*.205+offset+.31*j)%1
        y0=y+(v-y)*(3*a*a-2*a**3)+(j+.5)*h/n
        opacity=min(ease(a/.08),ease((1-a)/.08))
        f.dot(x+(u-x)*a,y0,7.4,accent,WHITE,1.8,opacity)

def origin(f,t):
    f.title("Who wrote the word?")
    f.label("Hidden source",77,254,28,GREY,True)
    f.label("Observed word",1521,254,28,GREY,True,"right")
    p=.55
    h=154
    x,u=389,1222
    y,z=300,514
    # A 55/45 split, kept fixed for the first gap example.
    flow(f,x,y+p*h,u,z,(1-p)*h,BLUE,t,.0,BLUE)
    flow(f,x,z,u,y+p*h,(1-p)*h,TEAL,t,.5,TEAL)
    flow(f,x,y,u,y,p*h,BLUE,t,.26,BLUE)
    flow(f,x,z+(1-p)*h,u,z+(1-p)*h,p*h,TEAL,t,.79,TEAL)
    for row,name,c,letter in [(y,"Decoder",BLUE,"A"),(z,"Memory",TEAL,"B")]:
        f.rect(x-15,row,15,h,c)
        f.rect(u,row,15,h,INK)
        f.label(name,80,row+49,44,c,True)
        f.label("50%",80,row+111,42,INK)
        f.label(letter,1307,row+75,65,INK,True)
        f.label("50%",1520,row+75,41,GREY,True,"right")
    f.label("The gate sets the chance that memory writes the next word.",800,710,28,GREY,False,"center")

def clarity(f,t):
    f.title("How much can one word reveal?")
    d=.10+.70*ramp(t,12.8,15.05)
    changing=12.8<t<15.05
    display=round(d*50)/50 if changing else d
    pc=(1+d)*.5
    x0,x1=81,777
    span=x1-x0
    f.label("Chance of A",x0,258,34,INK,True)
    for y,txt,p,c in [(330,"Decoder",pc,BLUE),(468,"Memory",1-pc,TEAL)]:
        f.label(txt,x0,y,32,c,True)
        f.label(f"{p:.0%}",x1,y,37,c,True,"right")
        f.rect(x0,y+33,span,38,RULE)
        f.rect(x0,y+33,span*p,38,c)
        f.rect(x0+span*p-2,y+28,4,48,INK)
    left=x0+span*(1-pc)
    right=x0+span*pc
    for X,Y in [(left,545),(right,409)]:
        while Y<586:
            f.line(X,Y,X,min(Y+6,584),GREY,1.8,.65)
            Y+=13
    f.line(left,589,right,589,WARM,4)
    for X in [left,right]:f.line(X,577,X,601,WARM,4)
    f.label(f"{100*display:.0f} percentage points",429,653,37,WARM,True,"center")
    f.line(861,232,861,697,RULE)
    f.label("Fisher information retained",1198,258,33,INK,True,"center")
    X,Y,D=1034,311,328
    f.rect(X,Y,D,D,SKY)
    f.rect(X,Y+D*(1-d),D*d,D*d,BLUE)
    for k in range(11):
        r=D*k/10
        f.line(X+r,Y,X+r,Y+D,WHITE,2.1)
        f.line(X,Y+r,X+D,Y+r,WHITE,2.1)
    f.line(X,Y+D+7,X+D*d,Y+D+7,WARM,4)
    f.line(X-7,Y+D,X-7,Y+D-D*d,WARM,4)
    relation="≈" if changing else "="
    f.label(f"{display:.2f}²  {relation}  {display*display:.0%}",1198,695,43,BLUE,True,"center")

def learn(d,n=12):
    history=[.20]
    p=.5+.5*d
    for _ in range(n):
        a=history[-1]
        m=(1-a)*p+a*(1-p)
        rA=a*(1-p)/m
        rB=a*p/(1-m)
        next_a=(rA+rB)*.5
        exact=.5+(a-.5)*(1-d*d)/(1-d*d*(1-2*a)**2)
        assert abs(next_a-exact)<3e-15 and a<=next_a<=.5
        history.append(next_a)
    return history
TRACES={d:learn(d) for d in [.1,.8]}

def fitting(f,t):
    f.title("Estimating memory’s share")
    f.label("Expectation maximization (EM)",80,248,31,GREY,True)
    x,u=190,1114
    y0,y1=325,611
    for value in [20,30,40,50]:
        y=y1-(y1-y0)*(value-20)/30
        f.label(f"{value}%",155,y,29,GREY,False,"right")
        if value==50:
            for i in range(0,u-x,19):
                f.line(x+i,y,min(u,x+i+10),y,INK,2.8,.69)
        else:f.line(x,y,u,y,RULE,2)
    f.label("50% target",1115,278,29,INK,True,"right")
    for i in range(0,13,2):
        X=x+(u-x)*i/12
        f.line(X,y1+8,X,y1+16,GREY,2)
        f.label(str(i),X,660,29,GREY,False,"center")
    f.label("EM step",653,710,29,GREY,True,"center")
    # The markers are exact iterates. The moving tip only joins discrete samples.
    pos=min(12,max(0,(t-19.65)/.59))
    step=min(12,int(pos))
    progress=step+ease((pos-step-.35)/.65) if step<12 else 12
    f.label(f"Step {step}",1202,454,27,GREY,False)
    for d,ylabel,c in [(.8,332,TEAL),(.1,562,WARM)]:
        history=TRACES[d]
        points=[(x+(u-x)*k/12,y1-(y1-y0)*(a-.20)/.30) for k,a in enumerate(history)]
        pts=points[:step+1]
        if step<12:
            a,b=points[step:step+2]
            pts+=[tuple(aa+(bb-aa)*(progress-step) for aa,bb in zip(a,b))]
        if len(pts)>1:f.path(pts,c,6)
        for X,Y in pts[:step+1]:f.dot(X,Y,7.8,c,WHITE,2)
        f.dot(*pts[-1],10.8,c,WHITE,2.5)
        f.label(f"{d*100:.0f}-point gap",1202,ylabel-20,32,c,True)
        est=history[step]
        display="≈50.0%" if est>=.4995 else f"{est:.1%}"
        f.label(display,1202,ylabel+46,51,INK,True)
    f.dot(x,y1,8.5,INK,WHITE,2)

def rate(f,t):
    f.title("How much error survives one step?")
    f.label("Local EM slope at the 50% target",80,252,32,GREY,True)
    f.label("1 − gap²",1518,252,39,INK,True,"right")
    for idx,(gap,c) in enumerate([(.10,WARM),(.80,TEAL)]):
        y=348+idx*171
        keep=1-gap*gap
        x=420;D=815
        f.label(f"{gap*100:.0f}-point gap",79,y+40,35,INK,True)
        f.rect(x,y,D,80,RULE)
        a=ramp(t,29.62+idx*.25,31.34+idx*.25)
        f.rect(x,y,D*(1-a*(1-keep)),80,c)
        f.label(f"{keep:.0%}",1518,y+40,68,c,True,"right",a)
    f.label("Fraction of a small gate error remaining",800,690,31,GREY,True,"center")

def frame(n):
    t=n/FPS
    f=Frame(t)
    j=pick(t,SECTIONS)
    f.chrome(j)
    f.opacity=fade(t,SECTIONS[j],SECTIONS[j+1])
    (origin,clarity,fitting,rate)[j](f,t)
    return f.finish()

def encode(command,indices):
    with subprocess.Popen(command,stdin=subprocess.PIPE) as sink:
        for n in indices:
            sink.stdin.write(frame(n))
        sink.stdin.close()
        if sink.wait():
            raise RuntimeError("FFmpeg failed")

RAW=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-vcodec","rawvideo",
     "-pix_fmt","rgba","-s",f"{W}x{H}","-framerate",str(FPS),"-i","-"]
TILE="scale=624:351:flags=lanczos,tile=2x4:padding=8:margin=8:color=0xd6e1e9"
def check():
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(MOVIE)]))
    [stream]=probe["streams"]
    assert (stream["codec_name"],stream["pix_fmt"],stream["width"],stream["height"])==("h264","yuv420p",W,H)
    assert abs(float(stream["duration"])-SECONDS)<1/FPS and int(stream["nb_frames"])==FRAMES
    assert stream["avg_frame_rate"]==f"{FPS}/1"
    selector="+".join("eq(n\\,"+str(round(FPS*t))+")" for t in SAMPLES)
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-xerror","-y","-i",str(MOVIE),
                    "-vf","select="+selector+","+TILE,"-frames:v","1","-update","1",
                    str(ROOT/"contact-sheet.png")],check=True)
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-xerror","-i",str(MOVIE),"-f","null","-"],check=True)
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-ss","1.35","-i",str(MOVIE),
                    "-frames:v","1","-update","1",str(ROOT/"component-overlap-poster.png")],check=True)
    print(f"Verified {FRAMES} frames at {FPS} fps, {SECONDS}s, H.264 1080p, no audio, {MOVIE.stat().st_size} bytes.")

if __name__=="__main__":
    if "--preview" in sys.argv:
        encode(RAW+["-vf",TILE,"-frames:v","1","-update","1",str(ROOT/".scratch/preview.png")],
               [round(FPS*t) for t in SAMPLES])
    elif "--check" in sys.argv:
        check()
    else:
        print("Encoding",MOVIE.name,flush=True)
        encode(RAW+["-an","-map_metadata","-1","-c:v","libx264","-threads","4","-preset","veryfast",
                    "-crf","16","-vf","scale=out_color_matrix=bt709,format=yuv420p","-colorspace","bt709",
                    "-color_primaries","bt709","-color_trc","bt709","-movflags","+faststart",
                    "-metadata","title=When the sources overlap | KAM",str(MOVIE)],range(FRAMES))
        check()
