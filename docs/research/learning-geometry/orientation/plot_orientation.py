"""Visualize input geometry, exact signal distortion and training trajectories."""
import json,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from angle_cost import inputs,risks

HERE=Path(__file__).resolve().parent
INK,GRAY,RULE,PALE="#102e42","#486375","#c8dae4","#eef5f8"
TEAL,BLUE,RUST="#00776b","#315ca9","#a5451f"
OPTS=("sgd","adam")

def text(fig,x,y,s,size=12,col=GRAY,strong=False,align="left"):
    fig.text(x,y,s,fontsize=size,color=col,weight="bold" if strong else "normal",
             ha=align,va="center")

def rect(fig,x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,fc=c,ec="none",zorder=-1))

def panel(fig,x,y,w,h):
    ax=fig.add_axes([x,y,w,h],facecolor="none")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis="y",lw=.9,color=RULE)
    ax.tick_params(length=0,pad=5,labelcolor=GRAY,labelsize=10.5)
    return ax

def cloud(fig):
    points,theta,error=inputs()
    ax=panel(fig,.047,.536,.232,.281)
    ax.grid(False);ax.set_aspect('equal')
    ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1]);ax.set_ylim(-2.07,2.07);ax.set_xlim(-2.07,2.07)
    ax.axvline(0,color=RULE);ax.axhline(0,color=RULE)
    ax.scatter(points.real,-points.imag,s=1.4,c=BLUE,lw=0,alpha=.33)
    for angle in (-theta,np.pi/2-theta):
        unit=1.95*np.exp(1j*angle)
        ax.plot([-unit.real,unit.real],[-unit.imag,unit.imag],lw=2,color=TEAL,ls="--")
    text(fig,.160,.84,"1   Recover a hidden frame",13.8,INK,True,"center")
    text(fig,.160,.475,"First training stream  ·  16,384 points",11.25,INK,True,"center")
    text(fig,.160,.448,"Dashed axes use inputs alone",11.5,TEAL,False,"center")

def cost(fig):
    ax=panel(fig,.370,.536,.242,.270)
    angle=np.linspace(0,5,201)
    for k,col in ((1,BLUE),(4,RUST)):
        v=risks(angle,k)
        ax.plot(angle,v,color=col,lw=2.8)
        ax.scatter([1,3,5],v[[40,120,200]],color=col,s=49,zorder=3)
    ax.set_xlim(0,5.2);ax.set_xticks(range(6),[str(i)+"°" for i in range(6)])
    ax.set_ylim(-5,250);ax.set_yticks([0,50,100,150,200,250])
    ax.text(3.8,190,"4×",color=RUST,ha="right",size=13,weight="bold")
    ax.text(4.95,17,"Native",color=BLUE,ha="right",size=11.7,weight="bold")
    ax.annotate("9.91",xy=(1,9.91),xytext=(.5,62),color=RUST,fontsize=11.5,weight="bold",
                arrowprops=dict(arrowstyle="-",color=RUST,lw=1.1))
    text(fig,.484,.84,"2   Miss by a small angle",13.8,INK,True,"center")
    text(fig,.484,.475,"Excess loss at unit amplitude",11.25,INK,True,"center")
    text(fig,.484,.448,"At 1° the native cost is only 0.020",11.3,BLUE,False,"center")

def trajectories(fig,d):
    ax=panel(fig,.700,.536,.256,.270)
    for model,col in (("compact",RUST),("aligned",TEAL)):
        for opt,style,marker in (("sgd","-","o"),("adam","--","s")):
            y=[d["metrics"]["bind"][opt][str(a)][model]["stretch"]["loss"] for a in d["ages"]]
            ax.plot(y,marker=marker,ls=style,ms=7.8,mec="white",mew=.8,color=col,lw=2.3)
    ax.set_ylim(bottom=0);ax.set_xticks(range(5),d["ages"])
    text(fig,.823,.84,"3   Train under hidden rotation",13.8,INK,True,"center")
    text(fig,.823,.475,"4× loss by update  ·  compact model",11.25,INK,True,"center")
    text(fig,.742,.448,"Fit both terms",11.4,RUST,True,"center")
    text(fig,.880,.448,"Align first",11.4,TEAL,True,"center")
    text(fig,.823,.420,"SGD solid  ·  Adam dashed",10.8,GRAY,False,"center")

def table(fig,d):
    rect(fig,.035,.071,.93,.318,PALE)
    text(fig,.051,.365,"Does fixing the length of the coefficient vector help?",14,INK,True)
    text(fig,.948,.365,"Mean loss after 512 updates   ·   lower is better",11.5,GRAY,False,"right")
    text(fig,.051,.320,"Model",11.8,GRAY,True)
    rows=[("compact","Fit both terms"),("unit_small","Fix their length to one"),("project","Project onto estimated line"),
          ("aligned","Align before fitting"),("known","Use true axes")]
    for x,label in ((.349,"Median angle error"),(.542,"Native loss"),(.702,"4× loss"),(.880,"4× loss")):
        text(fig,x,.320,label,11.5,GRAY,True,"center")
    for x,label in ((.349,"SGD / Adam"),(.542,"SGD / Adam"),(.702,"SGD"),(.880,"Adam")):
        text(fig,x,.295,label,10.6,GRAY,False,"center")
    for i,(model,label) in enumerate(rows):
        y=.261-i*.041
        col=TEAL if model=='aligned' else INK
        text(fig,.051,y,label,11.5,col,model=='aligned')
        arms=[d["metrics"]["bind"][op]["512"][model] for op in OPTS]
        text(fig,.349,y," / ".join(f'{v["median_degrees"]:.2f}°' for v in arms),11.6,col,model=='aligned',"center")
        text(fig,.542,y," / ".join(f'{v["native"]["loss"]:.2f}' for v in arms),11.6,col,model=='aligned',"center")
        for x,k in zip((.702,.880),arms):
            width=.081*k["stretch"]["loss"]/max(1.,max(d["metrics"]["bind"][op]["512"][m]["stretch"]["loss"] for m,_ in rows for op in OPTS))
            rect(fig,x-.060,y-.010,width,.020,TEAL if model=="aligned" else RUST if model in ("compact","unit_small") else BLUE)
            text(fig,x+.078,y,f'{k["stretch"]["loss"]:.2f}',11.7,col,True,"right")

def plot(d,path):
    fig=plt.figure(figsize=(16.4,11.1),facecolor="white")
    text(fig,.039,.965,"GEOMETRY OF RETRIEVAL    /    LEARNING THE AXES",11.5,TEAL,True)
    text(fig,.039,.915,"Why a one-degree error can matter",25.1,INK,True)
    text(fig,.039,.873,"One latent input grows by four and the other shrinks by four. Their product stays fixed. A small orientation error lets squared inputs leak through.",12.3)
    cloud(fig);cost(fig);trajectories(fig,d);table(fig,d)
    text(fig,.04,.043,"Loss is in millinats above Bayes. The middle curve uses exact coefficients except for orientation. Training results average 512 paired streams.",11.1)
    fig.savefig(path,dpi=155);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,nargs="?",default=HERE/"ORIENTATION.json")
    p.add_argument("--output",type=Path,default=HERE/"orientation.png")
    args=p.parse_args()
    plot(json.loads(args.input.read_text()),args.output)
