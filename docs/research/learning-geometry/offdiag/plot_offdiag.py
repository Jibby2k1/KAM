"""Plot a geometric change of coordinates and paired empirical losses."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
INK,GRAY,RULE,PALE="#102e42","#486375","#c8dae4","#eef5f8"
TEAL,BLUE,RUST="#00776b","#315ca9","#a5451f"
OPTS=("sgd","adam")

def text(fig,x,y,s,size=12,col=GRAY,strong=False,align="left"):
    fig.text(x,y,s,fontsize=size,color=col,weight="bold" if strong else "normal",
             ha=align,va="center")
def rect(fig,x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=c,ec="none",zorder=-1))
def surface(fig,i):
    left=(.062,.324)[i]
    ax=fig.add_axes([left,.536,.194,.269])
    ax.set_aspect("equal")
    z=np.linspace(-1.55,1.55,241)
    x,y=np.meshgrid(z,z)
    a=x*y if not i else .5*(x*x-y*y)
    cmap=LinearSegmentedColormap.from_list("binding",["#9d421d","#edb786","#fffaf1","#7ccdb3","#006356"])
    ax.pcolormesh(z,z,a,cmap=cmap,vmin=-1.1,vmax=1.1,shading="nearest")
    ax.contour(z,z,a,levels=[-.8,-.4,0,.4,.8],colors="#12384a",linewidths=[.7,.7,1.5,.7,.7],alpha=.65)
    pos=[(-1,-1),(1,1)] if i==0 else [(-1.23,0),(1.23,0)]
    neg=[(1,-1),(-1,1)] if i==0 else [(0,1.23),(0,-1.23)]
    for sign,places in [("+",pos),("−",neg)]:
        for u,v in places:
            ax.text(u,v,sign,weight="bold",color=INK,fontsize=13,va="center",ha="center",
                    bbox=dict(fc="white",ec="none",boxstyle="circle,pad=.2",alpha=.9))
    ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1])
    ax.tick_params(length=0,pad=5,labelcolor=GRAY,labelsize=11.6)
    ax.spines[:].set_visible(False)
    ax.set_ylabel(("y","v")[i],labelpad=6,rotation=0,fontsize=13,color=INK)
    text(fig,left+.097,.473,("Original axes     x","Rotated axes     u")[i],12.4,INK,True,"center")
    text(fig,left+.097,.829,("Signal = xy","Signal = (u² − v²) / 2")[i],14.2,INK,True,"center")
def losses(fig,d):
    ax=fig.add_axes([.60,.55,.353,.246])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis="y",lw=.9,color=RULE)
    ax.tick_params(length=0,pad=6,labelcolor=GRAY,labelsize=11.5)
    ax.set_xlim(-.12,4.12)
    ax.set_xticks(range(5),d["ages"])
    text(fig,.775,.829,"Rescaled binding loss through training",14,INK,True,"center")
    for op,style in zip(OPTS,("-","--")):
        for key,color,label,m in (("quad",RUST,"All terms","s"),("off",TEAL,"No squares","o")):
            v=[d["metrics"]["bind"][op][str(a)][key]["stretch"]["loss"] for a in d["ages"]]
            ax.plot(v,ls=style,color=color,marker=m,ms=8,mec="white",mew=.8,lw=2.4)
    ax.set_ylim(bottom=0)
    text(fig,.600,.478,"All terms",11.8,RUST,True)
    text(fig,.683,.478,"No squares",11.8,TEAL,True)
    text(fig,.792,.478,"SGD solid  ·  Adam dashed",11.4)
def forest(fig,d):
    rect(fig,.037,.07,.926,.322,PALE)
    text(fig,.051,.365,"Gain from removing squares",14.4,INK,True)
    text(fig,.948,.365,"Positive values favor the restricted model",12,GRAY,False,"right")
    labels=("Refit vs all terms","Refit vs removing xh and yh","Direct fit vs all terms","Genuine square signal","Binding after 45° rotation")
    data=[]
    for opt in OPTS:
        refs=d["tests"][opt]["stretch"]
        neg=d["control_costs"][opt]
        metrics=[refs[k] for k in ("off_over_quad","off_over_sham","direct_off_over_direct")]
        for k in ("square","rotation"):
            avg,lo,hi=neg[k]["off"]
            metrics.append([-avg,-hi,-lo])
        data.append(np.array(metrics))
    ticks=[.278,.235,.192,.149,.106]
    for y,label in zip(ticks,labels):
        text(fig,.051,y,label,12,INK,False)
    for x,k,c in ((.744,"SGD",TEAL),(.893,"Adam",BLUE)):
        text(fig,x,.321,k+"   [interval]",11.7,c,True,"center")
    text(fig,.051,.321,"Comparison",11.6,GRAY,True)
    for i,(a,col) in enumerate(zip(data,(TEAL,BLUE))):
        for (value,lo,hi),y in zip(a,ticks):
            s=f"{value:+.1f}  [{lo:+.1f}, {hi:+.1f}]".replace("-","−")
            text(fig,(.744,.893)[i],y,s,10.6,col,True,"center")
    ax=fig.add_axes([.318,.0845,.319,.215],facecolor="none")
    ax.spines[:].set_visible(False)
    ax.axvline(0,color=INK,lw=1.2,zorder=1)
    ax.set_yticks([]);ax.set_ylim(-.5,4.5)
    ax.tick_params(axis="x",labelsize=10.2,length=0,labelcolor=GRAY,pad=4,labeltop=True,labelbottom=False)
    for i,(a,col,m) in enumerate(zip(data,(TEAL,BLUE),("o","D"))):
        ax.errorbar(a[:,0],np.arange(4,-1,-1)+(.10 if i==0 else -.10),
                    xerr=[a[:,0]-a[:,1],a[:,2]-a[:,0]],fmt=m,color=col,capsize=3,lw=2,
                    ms=7,mec="white",mew=.9,zorder=3)
    ax.axhline(1.5,color=RULE,lw=.9)
def plot(d,path):
    fig=plt.figure(figsize=(16.4,11.1),facecolor="white")
    text(fig,.039,.965,"GEOMETRY OF RETRIEVAL    /    THE COST OF A COORDINATE CHOICE",11.5,TEAL,True)
    text(fig,.039,.915,"When a rotation turns an interaction into two squares",24.2,INK,True)
    text(fig,.039,.866,"Both maps show the same signal with the history contribution omitted. Green is positive. Orange is negative. Rotation preserves the labels.",12.7)
    surface(fig,0);surface(fig,1);losses(fig,d)
    text(fig,.50,.428,"Loss is measured in millinats above the best possible prediction. The horizontal axis on the right shows updates at five checkpoints.",11.9,GRAY,False,"center")
    forest(fig,d)
    text(fig,.040,.043,"The first three comparisons use rescaled inputs. The last two use the training range. Intervals use 512 paired streams and 56 Bonferroni contrasts.",11.3)
    fig.savefig(path,dpi=155)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,nargs="?",default=HERE/"OFFDIAG.json")
    p.add_argument("--output",type=Path,default=HERE/"offdiag.png")
    args=p.parse_args()
    plot(json.loads(args.input.read_text()),args.output)
