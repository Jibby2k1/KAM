"""Plot the predeclared finite-cube evidence, keeping optimizer outcomes separate."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np

HERE=Path(__file__).resolve().parent
INK,GRAY,RULE,PALE="#122f43","#496577","#c8dae4","#edf4f8"
TEAL,BLUE,RUST,MAUVE="#00776b","#315ca9","#a5451f","#78558b"
OPTS=("sgd","adam")
STYLE={"kam":(TEAL,"o","-","KAM query"),"mlp":(MAUVE,"D",(0,(5,2)),"Plain MLP"),
       "frozen":(BLUE,"^",(0,(2,2)),"Frozen features"),"product":(RUST,"s",(0,(5,2,1,2)),"Supplied xy"),
       "identity":(GRAY,"+",(0,(1,2)),"Affine branch")}
COL=(.104,.420,.738)
W=.227

def text(fig,x,y,s,sz=12,c=GRAY,strong=False,align="left"):
    fig.text(x,y,s,fontsize=sz,color=c,weight="bold" if strong else "normal",ha=align,va="center")

def rect(fig,x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=col,ec="none",zorder=-1))

def key(fig,x,k):
    c,m,ls,name=STYLE[k];y=.816
    fig.add_artist(Line2D([x,x+.038],[y,y],transform=fig.transFigure,color=c,lw=2.6,ls=ls))
    fig.add_artist(Line2D([x+.019],[y],transform=fig.transFigure,color=c,marker=m,ms=8,mew=1,mec=("white" if m!="+" else c)))
    text(fig,x+.045,y,name,12.2,c,True)

def chart(fig,r,i,j):
    x=COL[j]
    y=(.537,.306)[i]
    ax=fig.add_axes([x,y,W,.170])
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",lw=.9,color=RULE)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both",labelcolor=GRAY,length=0,pad=6,labelsize=11.5)
    ax.set_xlim(-.13,5.13)
    ax.set_xticks(range(6),r["ages"])
    d=r["cells"]["binding"][OPTS[i]]["ages"]
    typ=("ratio","excess_mn","power")[j]
    if j==0:
        ax.set_ylim(-.08,1.35)
        ax.set_yticks([0,.5,1],["0","0.5","1"])
        ax.axhline(1,ls=":",lw=1.4,color=INK)
        q=np.array([d[s]["kam"]["quartiles"] for s in r["ages"]])
        ax.fill_between(range(6),q[:,0],q[:,2],fc=TEAL,alpha=.14,lw=0)
    elif j==1:
        ax.set_yscale("log");ax.set_ylim(.3,300)
        ax.set_yticks([.5,2,10,50,200],["0.5","2","10","50","200"])
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_ylim(-.007,.125)
        ax.set_yticks([0,.04,.08,.12],["0","0.04","0.08","0.12"])
    for k in reversed(list(STYLE)):
        if j==2 and k not in ("kam","frozen","mlp"):continue
        c,m,ls,_=STYLE[k]
        v=np.array([d[s][k][typ] for s in r["ages"]])
        if j==1:assert min(v)>.3 and max(v)<300
        ax.plot(v,c=c,lw=2.55 if k=="kam" else 1.9,ls=ls,marker=m,ms=7.7 if k=="kam" else (9 if k=="mlp" else 6.5),
                mew=1 if m!="+" else 1.7,mec="white" if m!="+" else c)
    return ax

def plot(r,target):
    fig=plt.figure(figsize=(16,10.8),facecolor="white")
    text(fig,.038,.962,"LEARNING THE GEOMETRY OF RETRIEVAL    /    CONTROLLED TWO-KEY READ",11.5,TEAL,True)
    text(fig,.038,.913,"Does the query learn to multiply two signs?",25,INK,True)
    text(fig,.038,.862,"The correct address logit is log(3) × (xy + h). All models start at even odds. Only the supplied-product control gets xy as input.",13.2)
    for x,k in zip((.040,.221,.387,.600,.782),STYLE):key(fig,x,k)
    rect(fig,.038,.789,.925,.0015,RULE)
    for j,(title,desc) in enumerate(zip(("A    Interaction in the address","B    Prediction error","C    Interaction in hidden units"),
                 ("Mean xy logit coefficient ÷ log(3)","Millinats above Bayes loss, log scale","Mean squared xy coefficient per unit"))):
        text(fig,COL[j]-.026,.764,title,14.6,INK,True)
        text(fig,COL[j]-.026,.732,desc,12.0)
    for i,name in enumerate(("SGD","Adam")):
        text(fig,.018,(.621,.390)[i],name,13,INK,True)
        for j in range(3):chart(fig,r,i,j)
    text(fig,.50,.241,"Updates are shown at six checkpoints. Shading in A spans the middle 80% of KAM streams. Feature magnitudes in C depend on the choice of scale.",11.9,GRAY,False,"center")
    rect(fig,.032,.043,.936,.167,PALE)
    text(fig,.046,.185,"Frozen tests at update 512",13.0,INK,True)
    text(fig,.310,.185,"Interaction removed*",12,GRAY,True)
    text(fig,.555,.185,"Initial inner weights restored",12,GRAY,True)
    text(fig,.804,.185,"Frozen features, refit",12,GRAY,True)
    for i,opt in enumerate(OPTS):
        y=.150-.032*i
        text(fig,.046,y,("SGD","Adam")[i],12.1,INK,True)
        for x,k in zip((.310,.555,.804),("deletion","restored","frozen")):
            t=r["tests"][opt][k]
            text(fig,x,y,f"{t['mean']:+.2f}   [{t['interval'][0]:+.2f}, {t['interval'][1]:+.2f}]",11.8,TEAL,True)
    text(fig,.046,.084,"Positive costs favor the trained KAM query, in millinats per token. *The xy deletion cost subtracts the average cost of deleting xh or yh.",11.3)
    text(fig,.046,.058,"Each optimizer uses the same 512 streams. Intervals use 12,000 paired resamples with Bonferroni adjustment over all 16 final contrasts.",11.3)
    fig.savefig(target,dpi=150,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",nargs="?",type=Path,default=HERE/"EMERGENCE.json")
    p.add_argument("--output",type=Path,default=HERE/"emergence.png")
    args=p.parse_args()
    plot(json.loads(args.input.read_text()),args.output)
