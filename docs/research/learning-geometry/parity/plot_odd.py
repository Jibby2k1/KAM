"""Render the three-sign task geometry and paired trajectories from ODD.json."""
import argparse,itertools,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

HERE=Path(__file__).resolve().parent
INK,GRAY,RULE,PALE="#122f43","#486375","#c7d9e4","#eef5f8"
TEAL,BLUE,RUST,VIOLET="#00776b","#315ca9","#a5451f","#78558b"
OPT=("sgd","adam")
STYLE={"candidate":(TEAL,"o","-","Four biases"),"zero":(BLUE,"^",(0,(2,1.5)),"Zero start"),
       "mlp":(VIOLET,"D",(0,(5,2)),"Plain MLP"),"unbiased8":(GRAY,"+",":","No biases"),
       "supplied":(RUST,"s",(0,(5,2,1,2)),"Supplied xyh")}

def text(fig,x,y,label,size=12,col=GRAY,strong=False,align="left"):
    fig.text(x,y,label,fontsize=size,color=col,weight="bold" if strong else "normal",ha=align,va="center")

def rect(fig,x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=col,ec="none",zorder=-1))

def cube(fig):
    ax=fig.add_axes([.034,.525,.251,.210])
    ax.set_aspect("equal")
    ax.axis("off")
    # Oblique view with the same orientation on both h faces.
    points={t:(1.2*t[0]+.42*t[2],.79*t[1]+.36*t[2]) for t in itertools.product((-1,1),repeat=3)}
    for t,(x,y) in points.items():
        for j in range(3):
            if t[j]<0:
                adj=list(t);adj[j]=1
                x2,y2=points[tuple(adj)]
                back=t[2]==1 and j!=2
                ax.plot([x,x2],[y,y2],color=("#8ca8b9" if back else "#587789"),
                        lw=1.65,ls="--" if back else "-",zorder=1)
    for t,(x,y) in points.items():
        positive=np.prod(t)>0
        ax.plot(x,y,marker="o" if positive else "s",ms=29,mec="white",mew=1.5,
                c=TEAL if positive else RUST,zorder=3)
        ax.text(x,y,"90" if positive else "10",va="center",ha="center",
                fontsize=12.5,weight="bold",color="white",zorder=4)
    ax.set_xlim(-2.05,2.05);ax.set_ylim(-1.52,1.52)
    for t,label,dx,dy in [((0,-1,-1),"x",0,-.24),((-1,0,-1),"y",-.23,0),((1,-1,0),"h",.29,-.03)]:
        x=1.2*t[0]+.42*t[2]
        y=.79*t[1]+.36*t[2]
        ax.text(x+dx,y+dy,label,ha="center",va="center",color=INK,fontsize=14,style="italic")

def legend(fig,x,name):
    y=.790
    c,m,ls,label=STYLE[name]
    fig.add_artist(Line2D([x,x+.032],[y,y],color=c,ls=ls,lw=2.6,transform=fig.transFigure))
    fig.add_artist(Line2D([x+.016],[y],color=c,marker=m,ms=8,mec="white" if m!="+" else c,mew=1,transform=fig.transFigure))
    text(fig,x+.037,y,label,11.9,c,True)

def curve(fig,d,index):
    x=(.368,.692)[index]
    ax=fig.add_axes([x,.544,.265,.171])
    s=d["cells"]["triple"][OPT[index]]
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both",length=0,labelsize=11.9,labelcolor=GRAY,pad=6)
    ax.set_xlim(-.18,5.17)
    ax.set_ylim(-.085,1.24)
    ax.set_xticks(np.arange(6),d["ages"])
    ax.set_yticks([0,.25,.5,.75,1],["0",".25",".50",".75","1"])
    ax.grid(axis="y",color=RULE,lw=.85)
    ax.set_axisbelow(True)
    ax.axhline(1,color=INK,ls=":",lw=1.5)
    for k,(c,m,ls,_) in reversed(list(STYLE.items())):
        v=np.array([s[t][k]["ratio"] for t in d["ages"]])
        assert np.max(v)<1.24 and np.min(v)>-.085
        ax.plot(v,ls=ls,c=c,lw=2.8 if k=="candidate" else 2.1,
                marker=m,ms=9.4 if k in ("mlp","zero","unbiased8") else 7.2,
                mec="white" if m!="+" else c,mew=1.1)
    t=s["512"]["candidate"]
    text(fig,x+.132,.484,f'{round(512*t["within"])} / 512 within 25% of target',12.4,TEAL if t["within"]>=.8 else RUST,True,"center")

def plot(d,path):
    fig=plt.figure(figsize=(15.7,11),facecolor="white")
    text(fig,.039,.963,"GEOMETRY OF RETRIEVAL    /    A BOUNDARY OF SINGLE-LAYER SiLU QUERIES",11.6,TEAL,True)
    text(fig,.039,.912,"Four biases make parity possible. Training still matters.",24.6,INK,True)
    text(fig,.039,.861,"Each vertex is a combination of three signs. Flipping any sign changes the correct probability of word one from 10% to 90% or back.",13.1)
    rect(fig,.039,.833,.921,.0015,RULE)
    text(fig,.040,.788,"The eight possible inputs",14.4,INK,True)
    cube(fig)
    text(fig,.162,.484,"Probability at each vertex, in percent",11.6,GRAY,False,"center")
    for k,x in zip(STYLE,(.320,.454,.580,.703,.828)):legend(fig,x,k)
    for j,key in enumerate(("SGD","Adam")):
        text(fig,(.356,.681)[j],.745,key+"     ·     interaction strength",13.7,INK,True)
        curve(fig,d,j)
    text(fig,.50,.437,"The vertical axes show the mean xyh coefficient in the logit divided by log(9). One is the exact target. Updates are spaced by checkpoint.",12.2,GRAY,False,"center")
    rect(fig,.034,.064,.932,.334,PALE)
    text(fig,.050,.369,"How much did learning improve prediction?",15.1,INK,True)
    text(fig,.050,.334,"Gain over even odds at update 512, in millinats per word. Higher is better. The best possible gain is 368.064.",12.4)
    for x,label,ha in [(.05,"Query or intervention","left"),(.435,"Parameters","right"),(.59,"SGD","right"),(.74,"Adam","right"),(.931,"Role","right")]:
        text(fig,x,.291,label,11.7,GRAY,True,ha)
    rect(fig,.05,.272,.881,.0013,RULE)
    rows=[("candidate","Four trainable biases","Candidate"),("removed","Set those biases to zero","Frozen intervention"),
          ("unbiased8","Eight units without bias","Matched size"),("zero","Four biases initialized at zero","Same model"),
          ("mlp","Conventional MLP","Matched size"),("frozen","Fixed nonlinear features","Train readout only"),
          ("supplied","Product supplied directly","Known solution")]
    for i,(k,name,role) in enumerate(rows):
        y=.252-.0277*i
        fg=TEAL if not i else INK
        text(fig,.05,y,name,12.1,fg,i==0)
        param=str(d["parameters"][k]) if k!="removed" else "—"
        text(fig,.435,y,param,12,fg,i==0,"right")
        for x,o in zip((.59,.74),OPT):
            records=d["cells"]["triple"][o]["512"]
            n=(1000*(np.log(2)-records["candidate"]["removed"]) if k=="removed" else records[k]["gain_mn"])
            text(fig,x,y,f"{n:+.3f}".replace("-","−"),12,fg,i==0,"right")
        text(fig,.931,y,role,11.7,GRAY,False,"right")
    text(fig,.039,.030,"All models use paired streams of sampled labels. The losses average over 512 training streams and the exact eight-state law.",11.6)
    fig.savefig(path,dpi=150,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,nargs="?",default=HERE/"ODD.json")
    p.add_argument("--output",type=Path,default=HERE/"odd.png")
    args=p.parse_args()
    plot(json.loads(args.input.read_text()),args.output)
