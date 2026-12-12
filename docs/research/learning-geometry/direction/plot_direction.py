"""Render the single-direction diagnostic from DIRECTION.json."""
from pathlib import Path
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
INK,GRAY,TEAL,WARM,PLUM="#112d42","#475f72","#00776b","#c45320","#665a9e"
LINE,PALE="#cbdde5","#eff6fa"
SOURCES={"diagnostic":"Web","apnic":"APNIC","datacite":"DataCite"}
CONTROLS={"ordinary":"Ordinary gate","intercept":"Intercept","slope":"Slope",
          "shuffled_fit":"Shuffled Fisher","permuted":"Shuffled residual"}


def validate(d):
    assert d["exploratory"] and d["draws"]==24000 and d["rng"]==731963
    assert d["seeds"]==[1101,1102,1103] and d["fit_count"]==109449 and d["cal_count"]==57173
    np.testing.assert_allclose(d["grid"],np.linspace(-1,1,21))
    for p in d["panels"].values():
        assert len(p["curve_mn"])==21 and p["curve_mn"][10]["mean"]==0.
        for name,k in (("reverse",0),("positive",20)):
            ref=p["contrasts"][name+"-ordinary"]["gain_mn"]
            np.testing.assert_allclose(p["curve_mn"][k]["seeds"],ref["seeds"],rtol=0,atol=1e-7)
        for k in CONTROLS:
            z=p["contrasts"]["residual-"+k]
            baseline=p["arms"][k]["nll"]["mean"]
            alt=p["arms"]["residual"]["nll"]["mean"]
            np.testing.assert_allclose(z["gain_mn"]["mean"],1000*(baseline-alt),rtol=0,atol=1e-7)
            np.testing.assert_allclose(z["gain_mn"]["seeds"],np.add(z["hit_mn"]["seeds"],z["miss_mn"]["seeds"]),
                                       rtol=0,atol=1e-7)
            assert z["gain_mn"]["interval"][0]<=z["gain_mn"]["interval"][1]


def text(fig,x,y,s,size=11.5,color=GRAY,bold=False,ha="left"):
    fig.text(x,y,s,va="center",ha=ha,fontsize=size,color=color,weight="bold" if bold else "normal")


def limits(values):
    lo=min(0,float(np.min(values)))
    hi=max(0,float(np.max(values)))
    pad=max(1.e-4,hi-lo)*.10
    return lo-pad,hi+pad


def signed(x,digits=2):
    return f"{x:+.{digits}f}".replace("-","−") if x else "0"


def make_figure(d):
    validate(d)
    fig=plt.figure(figsize=(16,10),facecolor="white")
    gammas=[s["choices"]["residual"]["selected"] for s in d["selection"]]
    text(fig,.036,.951,"Reversing the residual hurts on all three panels",22.7,INK,True)
    text(fig,.037,.896,"We removed the intercept and slope from the Fisher logit change. The residual steps preserve average memory use on training examples.",12.6)
    text(fig,.037,.835,"A   Change in word log score as the residual moves",14,INK,True)
    text(fig,.542,.835,"Dots mark the calibration choice for each of three seeds.",11.7,WARM,True)
    curve_values=[q for p in d["panels"].values() for x in p["curve_mn"] for q in x["interval"]]
    curve_values+=[v for p in d["panels"].values() for v in p["contrasts"]["residual-ordinary"]["gain_mn"]["seeds"]]
    ylim=limits(curve_values)
    bound=limits([q for p in d["panels"].values() for k in CONTROLS
                 for q in p["contrasts"]["residual-"+k]["gain_mn"]["interval"]])
    xstarts=[.163,.439,.715]
    grid=np.array(d["grid"])
    a_top,a_h=.745,.205
    b_top,b_h=.357,.198
    text(fig,.037,.735,"Gain over",12.2,INK,True)
    text(fig,.037,.704,"ordinary",12.2,INK,True)
    text(fig,.037,.663,"Millinats",11.4)
    text(fig,.037,.635,"per target",11.4)
    text(fig,.037,.581,"Higher is better",10.8,TEAL,True)
    text(fig,.037,.435,"B   Selected step against five alternatives",14,INK,True)
    text(fig,.435,.435,"Positive values favor the selected step. Units are millinats per target.",11.7)
    for j,(role,name) in enumerate(SOURCES.items()):
        p=d["panels"][role]
        x=xstarts[j]
        text(fig,x,.782,name,13.3,INK,True)
        text(fig,x+.232,.782,f"{p['targets']:,} targets",11.5,ha="right")
        ax=fig.add_axes([x,a_top-a_h,.232,a_h])
        y=[z["mean"] for z in p["curve_mn"]]
        a,b=np.array([z["interval"] for z in p["curve_mn"]]).T
        ax.set(ylim=ylim,xlim=(-1.064,1.064),xticks=[-1,0,1],xticklabels=["−1   reverse","0   ordinary","+1   follow"])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.7,color=LINE)
        ax.axvline(0,color=GRAY,lw=1,ls=(0,(3,3)))
        ax.axhline(0,color=INK,lw=1.1)
        ax.fill_between(grid,a,b,color=TEAL,alpha=.16,linewidth=0)
        ax.plot(grid,y,color=TEAL,lw=2.55)
        yy=p["contrasts"]["residual-ordinary"]["gain_mn"]["seeds"]
        ax.scatter(gammas,yy,s=39,facecolor=WARM,edgecolor="white",lw=1.15,zorder=5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=GRAY,labelsize=10.7,pad=4)
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[2].set_ha("right")
        f=fig.add_axes([x,b_top-b_h,.176,b_h])
        f.set(xlim=bound,ylim=(4.5,-.5),yticks=[])
        f.xaxis.set_major_locator(MaxNLocator(5))
        f.tick_params(length=0,colors=GRAY,labelsize=10.8,pad=3)
        f.set_axisbelow(True)
        f.grid(axis="x",lw=.8,color=LINE)
        f.axvline(0,color=INK,lw=1.2)
        f.spines[:].set_visible(False)
        text(fig,x,.386,name,12.2,INK,True)
        for i,(k,title) in enumerate(CONTROLS.items()):
            pos=b_top-(i+.5)*b_h/len(CONTROLS)
            z=p["contrasts"]["residual-"+k]["gain_mn"]
            col=TEAL if not i else PLUM
            if j==0:
                text(fig,.037,pos,title,11.5,INK,not i)
            low,high=z["interval"]
            f.hlines(i,low,high,color=col,lw=2.35)
            f.vlines([low,high],i-.12,i+.12,color=col,lw=1.45)
            f.plot(z["mean"],i,marker="o" if i==0 else "D",ms=9 if not i else 7.7,
                   color=col,mec="white",mew=1.2,zorder=4)
            text(fig,x+.232,pos,signed(z["mean"],3),11.5,col,True,ha="right")
    fig.add_artist(Rectangle((.031,.048),.937,.059,transform=fig.transFigure,fc=PALE,ec="none",zorder=-3))
    text(fig,.040,.078,"Selected coefficients",11.7,INK,True)
    text(fig,.197,.078,"   /   ".join(signed(v,3) for v in gammas),11.7,WARM,True)
    text(fig,.46,.078,"The curve averages the same step across seeds. Each dot uses one seed.",11.4)
    text(fig,.037,.024,"Exploratory   ·   Previously examined sources   ·   Pointwise 95% intervals from 24,000 paired host or date resamples   ·   The full Fisher gate differs from +1",10.8,GRAY)
    return fig


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,nargs="?",default=HERE/"DIRECTION.json")
    parser.add_argument("--outdir",type=Path,default=HERE)
    args=parser.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"text.usetex":False})
    fig=make_figure(json.loads(args.input.read_bytes()))
    args.outdir.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.outdir/"direction.png",dpi=180)
    fig.savefig(args.outdir/"direction.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
