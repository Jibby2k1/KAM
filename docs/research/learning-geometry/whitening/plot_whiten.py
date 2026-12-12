"""Plot the query experiment from WHITEN.json, without training or PyTorch."""
from pathlib import Path
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator,ScalarFormatter
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
INK,GRAY,TEAL,BLUE,COPPER,LINE,PALE="#102e45","#496476","#007567","#5152a4","#b94913","#cddce5","#edf4f8"
ARMS={"adam":("Adam",BLUE,(0,(5,2))),"gradient":("Gradient",COPPER,(0,(3,1.4,1,1.4))),"fisher":("Fisher",TEAL,"solid")}
COLS={"raw":"Original inputs","diagonal":"Scale each axis","full":"Whiten all axes"}
ROWS={"mixed":"Mixed · 16 to 1","aligned":"Aligned · 16 to 1","equal":"Equal scales"}


def validate(s):
    assert s["steps"]==64 and s["seeds"]==list(range(4941,4957)) and s["rng"]==493202
    assert s["checks"]["budget"]<=1e-9 and s["checks"]["identity"]<=1e-10
    for g in ROWS:
        x=s["geometries"][g]
        for pre in COLS:
            c=x["cells"][pre]
            for key in ARMS:
                z=c["arms"][key]
                curve=z["curve"]
                assert np.all(np.greater_equal(curve["hi"],curve["lo"])) and min(curve["lo"])>0
                np.testing.assert_allclose(curve["mean"][-1],z["excess"]["final"]["mean"],atol=1e-9,rtol=0.)
                np.testing.assert_allclose(np.mean(curve["mean"]),z["excess"]["mean"]["mean"],atol=1e-9,rtol=0.)
                if key!="fisher":
                    for metric in ("final","mean"):
                        delta=z["excess"][metric]["mean"]-c["arms"]["fisher"]["excess"][metric]["mean"]
                        np.testing.assert_allclose(delta,c["gaps"][key][metric]["mean"],atol=1e-9,rtol=0.)
        np.testing.assert_allclose(x["cells"]["full"]["condition"]["mean"],1.,atol=1e-9)


def label(fig,x,y,s,size=11.6,col=GRAY,bold=False,ha="left"):
    fig.text(x,y,s,va="center",ha=ha,color=col,fontsize=size,weight="bold" if bold else "normal")


def signed(v,places=3):
    return f"{v:+.{places}f}".replace("-","−")


def make_figure(s):
    validate(s)
    fig=plt.figure(figsize=(16,10.2),facecolor="white")
    label(fig,.036,.952,"How much of Fisher’s advantage comes from input geometry?",22.1,INK,True)
    label(fig,.037,.896,"Each method sees the same examples and matches the original Adam step’s change in training predictions. The teacher never changes.",12.7)
    label(fig,.037,.837,"A   Held excess loss on mixed, unequal inputs",14.1,INK,True)
    label(fig,.430,.837,"Millinats per prediction · log scale · lower is better",11.6)
    pri=s["geometries"]["mixed"]["cells"]
    for x,(key,(name,col,style)) in zip((.712,.792,.902),ARMS.items()):
        fig.add_artist(plt.Line2D([x,x+.019],[.837,.837],color=col,lw=2.6,ls=style,transform=fig.transFigure))
        label(fig,x+.024,.837,name,11.2,col,True)
    for j,(pre,title) in enumerate(COLS.items()):
        c=pri[pre]
        start=.057+.317*j
        ax=fig.add_axes([start,.511,.265,.222])
        label(fig,start,.772,title,12.5,INK,True)
        label(fig,start+.265,.772,f"κ = {c['condition']['mean']:.1f}",11.5,GRAY,False,"right")
        ax.set_yscale("log")
        ax.set(ylim=(.55,570),xlim=(-.5,64.5),xticks=[0,16,32,48,64],yticks=[1,3,10,30,100,300])
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=4,colors=GRAY,labelsize=10.5)
        ax.grid(axis="y",color=LINE,lw=.78)
        for key in ("adam","fisher","gradient"):
            _,col,style=ARMS[key]
            curve=c["arms"][key]["curve"]
            mean,lo,hi=([s["initial"][z]]+curve[z] for z in ("mean","lo","hi"))
            assert ax.get_ylim()[0]<min(lo) and max(hi)<ax.get_ylim()[1]
            ax.fill_between(np.arange(65),lo,hi,color=col,alpha=.11,lw=0)
            ax.plot(mean,color=col,lw=2.25,ls=style)
        label(fig,start+.1325,.457,"Training updates",10.8,GRAY,False,"center")
    label(fig,.036,.388,"B   Plain gradient after 64 updates",13.7,INK,True)
    label(fig,.036,.352,"Excess loss in millinats for three input geometries",11.4)
    label(fig,.528,.388,"C   Fisher savings after full whitening",13.7,INK,True)
    label(fig,.528,.352,"Mixed axes · positive values favor Fisher · paired 95% intervals",11.4)
    for x,w in ((.032,.454),(.523,.444)):
        fig.add_artist(Rectangle((x,.279),w,.044,fc=PALE,ec="none",transform=fig.transFigure))
    for x,title in zip((.038,.208,.314,.418),("Geometry","Original","Diagonal","Full")):
        label(fig,x,.301,title,11.4,INK,True)
    for j,(g,title) in enumerate(ROWS.items()):
        y=.248-j*.045
        label(fig,.038,y,title,11.4,INK,j==0)
        for x,key in zip((.208,.314,.418),COLS):
            v=s["geometries"][g]["cells"][key]["arms"]["gradient"]["excess"]["final"]["mean"]
            label(fig,x,y,f"{v:.3f}",11.9,TEAL if key=="full" else INK,key=="full")
    label(fig,.528,.301,"Comparator",11.3,INK,True)
    label(fig,.645,.301,"Final update",11.3,INK,True)
    label(fig,.814,.301,"Mean over 64",11.3,INK,True)
    for j,key in enumerate(("gradient","adam")):
        y=.242-j*.070
        title,col,_=ARMS[key]
        label(fig,.528,y,title,11.8,col,True)
        for x,metric in ((.645,"final"),(.814,"mean")):
            z=pri["full"]["gaps"][key][metric]
            label(fig,x,y,signed(z["mean"]),11.7,INK,True)
            label(fig,x,y-.027,f"[{signed(z['lo'])}, {signed(z['hi'])}]",10.7)
    label(fig,.036,.091,"κ is the mean condition number of the transformed first-batch input moment. The diagonal correction ignores correlations between coordinates.",11.3)
    label(fig,.036,.046,"Synthetic law   ·   16 paired seeds   ·   24,000 seed resamples   ·   Pointwise 95% intervals   ·   Matched training KL within each geometry",11.1,GRAY,True)
    return fig


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input",nargs="?",type=Path,default=HERE/"WHITEN.json")
    cli.add_argument("--outdir",type=Path,default=HERE)
    args=cli.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"text.usetex":False})
    fig=make_figure(json.loads(args.input.read_bytes()))
    args.outdir.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.outdir/"whiten.png",dpi=180)
    fig.savefig(args.outdir/"whiten.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
