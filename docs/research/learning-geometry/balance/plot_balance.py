"""Redraw pointwise error maps and held-panel summaries without training."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm,LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import matplotlib.patheffects as pe
import numpy as np

HERE=Path(__file__).resolve().parent
INK,GRAY,GRID,PALE="#102e42","#476375","#c8d9e3","#eef5f8"
TEAL,BLUE,RUST="#00776b","#315ca9","#a5451f"
LABELS=("Raw SiLU","Balanced SiLU","Raw quadratic","Balanced quadratic")
TITLES=("Original query","Known symmetry","Learned products","Both changes")
BOXES=((.5,.5,1.5,1.5,"N"),(1.6,1.6,2.4,2.4,"L"),(2,.125,6,.375,"R"))
MODELS=("query","orbit","quad","orbit_quad")
def text(fig,x,y,s,size=12,col=GRAY,strong=False,align="left"):
    fig.text(x,y,s,ha=align,va="center",fontsize=size,color=col,weight="bold" if strong else "normal")
def band(fig,x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,fc=col,ec="none",transform=fig.transFigure,zorder=-1))
def plot(root,output):
    data=json.loads((root/"BALANCE.json").read_text())
    with np.load(root/"LANDSCAPE.npz",allow_pickle=False) as f:
        x,y,maps=f["x"],f["y"],f["maps"]
        assert list(f["models"])==list(MODELS)
    fig=plt.figure(figsize=(16,10.9),facecolor="white")
    text(fig,.040,.964,"LEARNING THE GEOMETRY OF RETRIEVAL    /    CONTINUOUS MAGNITUDES",11.7,TEAL,True)
    text(fig,.040,.913,"Two changes of scale reveal two different failures",24.5,INK,True)
    text(fig,.040,.863,"The correct log odds are xy + 0.6h. Increasing both magnitudes changes the answer. Multiplying x by four and dividing y by four preserves it.",12.8)
    band(fig,.04,.838,.92,.0015,GRID)
    text(fig,.040,.807,"N   Training range       L   Larger magnitudes       R   Reciprocal rescaling",12.8,INK,True)
    text(fig,.960,.807,"Lighter means less prediction error",12.7,TEAL,True,"right")
    cmap=LinearSegmentedColormap.from_list("scale",["#fff3ca","#93dbbf","#2c9b9a","#27638f","#302655","#17162a"])
    for j,k in enumerate(MODELS):
        left=.066+.231*j
        text(fig,left+.099,.763,LABELS[j],14.4,INK,True,"center")
        text(fig,left+.099,.737,TITLES[j],11.8,GRAY,False,"center")
        ax=fig.add_axes([left,.455,.197,.256])
        ax.set_xscale("log");ax.set_yscale("log")
        image=ax.pcolormesh(x,y,maps[j],norm=LogNorm(vmin=1,vmax=1024),cmap=cmap,shading="nearest",rasterized=True)
        ax.set(xlim=(x.min(),x.max()),ylim=(y.min(),y.max()))
        ax.set_xticks([.5,1,2,4,6],[".5","1","2","4","6"])
        ax.set_yticks([.125,.25,.5,1,2],[".125",".25",".5","1","2"] if j==0 else [])
        ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
        ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5,labelsize=11.3,labelcolor=GRAY)
        if not j:ax.set_ylabel("|y|",color=INK,fontsize=13,rotation=0,labelpad=9)
        for u,v,p,q,letter in BOXES:
            patch=Rectangle((u,v),p-u,q-v,fc="none",ec=INK,lw=1.4)
            patch.set_path_effects([pe.Stroke(linewidth=3.8,foreground="white"),pe.Normal()])
            ax.add_patch(patch)
            ax.text(np.sqrt(u*p),np.sqrt(v*q),letter,color=INK,ha="center",va="center",
                    weight="bold",fontsize=11.2,path_effects=[pe.withStroke(linewidth=3.5,foreground="white")])
    text(fig,.508,.396,"Input magnitude |x|     ·     Both axes use logarithmic spacing",11.8)
    cb=fig.colorbar(image,cax=fig.add_axes([.069,.390,.371,.015]),orientation="horizontal")
    ticks=[1,4,16,64,256,1024]
    cb.set_ticks(ticks,labels=[str(t) for t in ticks]);cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.outline.set_visible(False);cb.ax.tick_params(length=0,pad=5,labelsize=10.8,labelcolor=GRAY)
    text(fig,.508,.366,"Color shows millinats above the best possible log loss.",11.8)
    band(fig,.034,.063,.932,.275,PALE)
    text(fig,.050,.310,"Mean excess loss after 512 updates",14.2,INK,True)
    text(fig,.947,.310,"Each cell reports SGD  /  Adam. Lower is better.",12.2,GRAY,False,"right")
    heads=[(.051,"Model"),(.414,"N   Training range"),(.655,"L   Larger"),(.905,"R   Rescaled")]
    for j,(cx,head) in enumerate(heads):text(fig,cx,.273,head,12,GRAY,True,"left" if not j else "center")
    band(fig,.050,.257,.90,.001,GRID)
    for i,(k,label) in enumerate(zip((*MODELS,"sufficient"),(*LABELS,"Given xy and h"))):
        cy=.233-.0365*i
        text(fig,.051,cy,label,12.4,INK,k=="orbit_quad")
        for (cx,_),name in zip(heads[1:],("native","outer","stretch")):
            vals=[data["trajectories"]["bind"][o]["512"][k]["panels"][name]["loss"] for o in ("sgd","adam")]
            style=TEAL if k=="orbit_quad" else RUST if max(vals)>100 else INK
            text(fig,cx,cy,"  /  ".join(f"{v:.2f}" for v in vals),12.5,style,k=="orbit_quad","center")
    text(fig,.042,.032,"Maps average over all signs, 512 paired training streams and both optimizers. The table integrates each panel separately. All inputs are synthetic.",11.2)
    fig.savefig(output,dpi=155)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",nargs="?",type=Path,default=HERE)
    p.add_argument("--output",type=Path,default=HERE/"balance.png")
    args=p.parse_args()
    plot(args.root,args.output)
