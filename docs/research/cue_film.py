"""Build a 32 s silent lesson, still and transcript from the exact two-word law.

Requires Python 3.10+, Pillow, Matplotlib (bundled DejaVu fonts) and FFmpeg
with libx264 in PATH. Run python cue_film.py in docs/research. Files go to
docs/demo/media by default. --out changes that path. --preview skips video.
No browser, network, input images, model weights or data files are used.
"""
import argparse
from functools import lru_cache
from importlib.util import find_spec
from math import log, log1p, isclose
from pathlib import Path
from subprocess import Popen, PIPE
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, LENGTH, AA = 1280, 720, 24, 32, 2
HERE = Path(__file__).resolve().parent
FONTS = Path(find_spec("matplotlib").origin).parent / "mpl-data/fonts/ttf"
BG = "#0c2032"
INK = "#f4f9ff"
MUTED = "#b3c9da"
FAINT = "#254156"
CYAN = "#6cddc3"
GOLD = "#ffca6c"
BLUE = "#85bdfd"
DIM = "#4c728c"
LO, HI = .18, .82

# Joint law, one row per sign and one column per word.
JOINT = ((.25, .25), (.25, .25))
INFO = sum(u * log(u / (sum(JOINT[i]) * sum(row[j] for row in JOINT)))
           for i, row in enumerate(JOINT) for j, u in enumerate(row))


def score(p):
    return .5 * (log(p) + log1p(-p))


def slope(q, r):
    return (.5-q)*(r-q)/(q*(1-q))


def ease(t, a, b):
    v = min(1., max(0., (t-a)/(b-a)))
    return v*v*(3-2*v)


def state(t):
    q = .3 + .2*ease(t, 20.5, 25)
    r = .3 + .2*ease(t, 11.5, 15)
    gain = score(r)-score(q)
    return q, r, gain


def verify():
    assert INFO == 0 and sum(map(sum, JOINT)) == 1.
    assert isclose(state(16)[2], .5 * log(25/21))
    assert isclose(slope(.3, HI), 52/105)
    assert state(27) == (.5, .5, 0)
    for i in range(FPS*LENGTH):
        q, r, g = state(i/FPS)
        direct = sum(a*log(r/q) + b*log((1-r)/(1-q)) for a,b in JOINT)
        assert isclose(g, direct, abs_tol=1e-14)
        assert LO <= q <= r <= HI
        delta = max(slope(q,LO), slope(q,HI))
        assert 0 <= g <= INFO + log1p(delta) + 1.e-14


def pt(x,y):
    return round(AA*x), round(AA*y)


def mix(a, b, v):
    return "#" + "".join(f"{round(int(a[i:i+2],16)*(1-v)+int(b[i:i+2],16)*v):02x}"
                         for i in (1,3,5))


@lru_cache(None)
def font(size, style):
    return ImageFont.truetype(str(FONTS/("DejaVuSans"+style+".ttf")), size*AA)


class Canvas:
    def __init__(self):
        self.im = Image.new("RGB",pt(W,H), BG)
        self.d = ImageDraw.Draw(self.im)

    def text(self, x,y,s,size=25,color=INK,weight="",anchor="lm",limit=W-110):
        f = font(size,weight)
        if self.d.textlength(s,font=f)>AA*limit:
            raise ValueError(f"Too wide: {s}")
        self.d.text(pt(x,y),s,fill=color,font=f,anchor=anchor)

    def line(self, points, color, width=2):
        self.d.line([pt(x,y) for x,y in points],fill=color,width=round(width*AA),joint="curve")

    def dot(self,x,y,r,color):
        self.d.ellipse((pt(x-r,y-r),pt(x+r,y+r)),fill=color)

    def mark(self,x,y,base,size=10):
        if base:
            self.d.rounded_rectangle((pt(x-size,y-size),pt(x+size,y+size)),radius=3*AA,
                                     fill=GOLD,outline=BG,width=AA)
        else:
            self.d.polygon([pt(x+dx,y+dy) for dx,dy in
                           [(0,-size),(size,0),(0,size),(-size,0)]],fill=CYAN,
                           outline=BG,width=AA)


CAPS = [
    (0,"A and B are equally likely. A fair coin picks a sign independently."),
    (4,"Either sign leaves the chance of A at 50%. The clue tells us nothing."),
    (8,"The gate can assign A any probability from 18% to 82%. Higher scores are better."),
    (12,"Give A a 50% chance for both signs. The reader can ignore the clue."),
    (16,"That one correction saves 0.08718 nats per word in expected log loss."),
    (20,"Now let the baseline make the same correction without seeing the sign."),
    (25,"At 50%, the tangent is flat. Neither direction improves the score."),
    (28,"A score gain alone cannot tell us how much information a clue carries."),
]


def caption(t):
    return max((a,s) for a,s in CAPS if a<=t)


def sign_scene(c,t):
    c.text(62,117,"Does the sign predict the next word?",48,INK,"-Bold")
    c.text(150,222,"Fair coin",23,MUTED,"-Bold","mm")
    c.text(584,222,"True word probabilities",23,MUTED,"-Bold","mm")
    for j,(sign,y) in enumerate([("−",313),("+",466)]):
        v = ease(t,.3+j*.38,1.5+j*.38)
        c.dot(149,y,39,FAINT)
        c.text(149,y-2,sign,45,INK,"-Bold","mm")
        c.line([(188,y),(188+118*v,y)],DIM,3)
        for k,(word,color) in enumerate([("A",BLUE),("B",CYAN)]):
            for i in range(5):
                a = ease(t,1+j*.35+.14*i,1.65+j*.35+.14*i)
                x=332+55*(i+k*5)
                if a>0:
                    c.dot(x,y,23*a,mix(BG,color,a))
                    c.text(x,y,word,22,BG,"-Bold","mm")
            a = ease(t,2.05,3.2)
            c.text(442+k*275,y+51,word+"   50%",24,mix(BG,color,a),"-Bold","mm")
    c.line([(930,216),(930,520)],FAINT,2)
    c.text(1072,267,"Information",24,MUTED,"-Bold","mm")
    a = ease(t,3.3,4.4)
    c.text(1072,359,"0",85,mix(BG,CYAN,a),"-Bold","mm")
    c.text(1072,433,"nats per word",23,mix(BG,MUTED,a),"","mm")


def loc(p):
    return 115+665*(p-LO)/(HI-LO)


def height(s):
    return 255+865*(score(.5)-s)


def plot(c,t):
    q,r,g = state(t)
    txt = ("The baseline assigns 30% to A" if t < 12 else
           "The reader improves without using the sign" if t < 20 else
           "Can the baseline catch up on its own?" if t < 25 else
           "At the best baseline, the gain disappears")
    c.text(62,117,txt,46,INK,"-Bold")
    c.text(62,193,"Expected log score",24,MUTED,"-Bold")
    c.text(780,193,"higher is better  ↑",21,MUTED,"","rm")
    for s in (-.7,-.8,-.9):
        y = height(s)
        c.line([(115,y),(780,y)], FAINT,1.5)
        c.text(98,y,"−"+f"{-s:.1f}",18,MUTED,"","rm")
    for value in [LO,.3,.5,HI]:
        x = loc(value)
        c.line([(x,251),(x,505)],FAINT,1.5)
        c.text(x,533,f"{100*value:.0f}%",20,MUTED,"","mm")
    c.text(448,578,"Forecast probability of A",23,MUTED,"","mm")
    points = [(loc(p),height(score(p))) for p in [LO+(HI-LO)*i/270 for i in range(271)]]
    c.line(points,BLUE,4)
    xq,yq,xr,yr = loc(q),height(score(q)),loc(r),height(score(r))
    # The exact tangent over the visible part of the segment.
    if t >= 18:
        alpha = ease(t,18,19)
        for i in range(44):
            p0=LO+i*(HI-LO)/44
            p1=p0+.55*(HI-LO)/44
            a,b = [height(score(q)+slope(q,p)) for p in (p0,p1)]
            if min(a,b)>=222:
                c.line([(loc(p0),a),(loc(p1),b)],mix(BG,GOLD,alpha),2.5)
    if r-q>.005:
        c.line([(loc(p),height(score(p))) for p in [q+(r-q)*i/100 for i in range(101)]], CYAN,5)
    for p,color in ((q,GOLD),(r,CYAN)):
        x = loc(p)
        c.line([(x,height(score(p))),(x,505)],mix(BG,color,.55),1.8)
    c.mark(xq,yq,True,14)
    c.mark(xr,yr,False,10 if abs(r-q)<.015 else 14)
    if 14.9<=t<20.5:
        v = min(ease(t,14.9,15.6),1-ease(t,19.9,20.5))
        for yy in (yr,yq):
            c.line([(xq+21 if yy==yq else xr+20,yy),(620,yy)],mix(BG,DIM,v),1.5)
            c.line([(613,yy),(629,yy)],mix(BG,CYAN,v),2.5)
        c.line([(621,yr),(621,yq)],mix(BG,CYAN,v),2.5)
        c.text(642,(yr+yq)/2,"gain",22,mix(BG,CYAN,v),"-Bold")
    if t>24.85:
        c.text(450,225,"flat tangent",20,mix(BG,GOLD,ease(t,24.85,25.4)),"-Bold","mm")
    c.line([(835,184),(835,579)],FAINT,2)
    c.text(884,195,"Forecast for A",24,MUTED,"-Bold")
    for i,(label,value) in enumerate((("Baseline",q),("After −",r),("After +",r))):
        y=251+51*i
        c.mark(894,y,i==0,10)
        c.text(923,y,label,24,INK)
        c.text(1212,y,f"{value*100:.0f}%",27,GOLD if i==0 else CYAN,"-Bold","rm")
    c.line([(882,399),(1215,399)],FAINT,2)
    c.text(884,440,"Nats per word",22,MUTED,"-Bold")
    c.text(884,497,"Information",23,INK)
    c.text(1213,497,f"{INFO:.5f}",26,BLUE,"Mono-Bold","rm")
    c.text(884,554,"Score gain",23,INK)
    c.text(1213,554,f"{g:.5f}",26,CYAN,"Mono-Bold","rm")


def frame(t):
    c = Canvas()
    if t < 8:
        sign_scene(c,t)
    else:
        plot(c,t)
    trans = 1-ease(abs(t-8),0,.35)
    if trans>0:
        c.im = Image.blend(c.im,Image.new("RGB",c.im.size,BG),trans)
        c.d = ImageDraw.Draw(c.im)
    c.text(63,44,"KAM    /    THE GEOMETRY OF RETRIEVAL",19,CYAN,"-Bold")
    chapter = "01    INDEPENDENCE" if t<8 else "02    LOG SCORE" if t<20 else "03    OPTIMAL BASELINE"
    c.text(1217,44,chapter,19,MUTED,"-Bold","rm")
    c.line([(62,619),(1218,619)],FAINT,2)
    c.line([(62,619),(62+1156*t/LENGTH,619)],CYAN,3)
    _, line = caption(t)
    c.text(640,665,line,26,INK,"","mm")
    return c.im.resize((W,H),Image.Resampling.LANCZOS)


def build(out,preview):
    verify()
    out.mkdir(parents=True,exist_ok=True)
    frame(16.8).save(out/"cue-bound-poster.png")
    lines = ["# What is a clue worth?", "",
             "Silent animation · 32 seconds · Exact two-word example", "",
             "Blue marks the score curve, a gold square tracks the baseline, and a green diamond tracks the reader.", ""]
    lines.extend(f"**00:{a:02d}**  {s}\n" for a,s in CAPS)
    lines += ["For a forecast q of A, the expected log score is ½ ln(q) + ½ ln(1 − q). "
              "The reader moves from 30% to 50% for either sign. The gain over the original baseline "
              "is ½ ln(25/21) ≈ 0.08718 nats per word. Once the baseline also predicts 50%, "
              "both forecasts coincide at the peak. Mutual information stays at zero throughout."]
    (out/"cue-bound-transcript.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if preview:
        times = [0,3,5,9,13,17,19,22,26,30]
        grid = Image.new("RGB",(W,H*len(times)//4))
        for i,t in enumerate(times):
            grid.paste(frame(t).resize((W//2,H//2)),(i%2*W//2,i//2*H//2))
        grid.save(out/"preview.png")
        return
    command = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
               "-s",f"{W}x{H}","-framerate",str(FPS),"-i","pipe:0","-an",
               "-c:v","libx264","-preset","fast","-crf","16","-pix_fmt","yuv420p",
               "-metadata","title=What is a clue worth? | Kernel Adaptive Memory",
               "-movflags","+faststart",str(out/"cue-bound.mp4")]
    with Popen(command,stdin=PIPE) as proc:
        for i in range(FPS*LENGTH):
            proc.stdin.write(frame(i/FPS).tobytes())
    if proc.returncode:
        raise SystemExit(f"FFmpeg exited with {proc.returncode}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE.parent/"demo/media" if HERE.name=="research" else HERE)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    build(args.out,args.preview)
