"""Replot the aggregate intervention study. Only NumPy and Matplotlib are required."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
INK,STEEL,TEAL,ACCENT,FIG,PALE,RULE=("#112e44","#4b6576","#00776c","#ac4316","#6155a3","#edf5f8","#c9dce6")
PANELS=(("8","diagnostic","Web · 8"),("32","diagnostic","Web · 32"),
        ("32","apnic","APNIC · 32"),("32","datacite","DataCite · 32"))


def validate(d):
    """Check the 7-operation paths, crossed forecasts, intervention identities and decisions."""
    assert __debug__ and d["seeds"]==[1101,1102,1103]
    assert d["bootstrap_seed"]==731959 and d["draws"]==24000
    assert d["modules"]==["Input","Block 1","Block 2","Block 3","Block 4","Norm","Output"]
    def close(a,b):
        np.testing.assert_allclose(a,b,atol=2e-8,rtol=0)
    def vec(z):
        y=np.asarray(z["seeds"])
        assert y.shape==(3,) and np.isfinite(y).all() and z["interval"][0]<=z["interval"][1]
        close(y.mean(),z["mean"])
        return y
    def spectrum(x):
        a=np.asarray(x["relative"])
        assert len(a)==192 and np.min(a)>=0 and np.max(np.diff(a))<=0
        close(a.sum(),1)
        close(a[:4].sum(),x["top4"])
        close(a[3]-a[4],x["gap"])
        close(1/np.dot(a,a),x["dimension"])
    for age,role,_ in PANELS:
        z=d["ages"][age]
        for row in z["fit"]:
            assert row["n"]==109449
            spectrum(row)
        p=z["panels"][role]
        for row in p["geometry"]:
            spectrum(row)
            assert 0<=row["held_fraction"]<=row["top4"]+1.e-10 and 0<=row["alignment"]<=1+1.e-10
        for c in p["costs"].values():
            values={k:vec(v) for k,v in c.items() if isinstance(v,dict)}
            t=values["total"]
            seq={k:np.array([vec(u) for u in c[k]]) for k in ("prefix","suffix","two_orders")}
            for x in seq.values():
                assert x.shape==(7,3)
                close(x.sum(0),t)
            close((seq["prefix"]+seq["suffix"])*.5,seq["two_orders"])
            close(seq["two_orders"][-1],values["table"])
            close(seq["two_orders"][:-1].sum(0),values["hidden"])
            close(values["hidden_alone"]+.5*values["interaction"],values["hidden"])
            close(values["output_alone"]+.5*values["interaction"],values["table"])
            close(values["hidden"]-.75*t,values["h_margin"])
            close(values["table"]-.75*t,values["o_margin"])
            for k in ("keep","remove","keep_sham","remove_sham"):
                close(values[k]-.5*values["hidden_alone"],values[k+"_half"])
        f=p["costs"]
        for k in f["loss"]:
            def scores(field):
                row=f[field][k]
                return np.array([vec(q) for q in row]) if isinstance(row,list) else vec(row)
            close(scores("event")+scores("conditional"),scores("loss"))
            close(scores("hit_loss")+scores("miss_loss"),scores("loss"))
        c=f["conditional"]
        assert min(c["hidden_alone"]["seeds"])>0
        for key in ("keep_sham_half","remove_sham_half","h_margin"):
            assert c[key]["interval"][0]>0
    main=d["ages"]["32"]["panels"]
    p=main["diagnostic"]
    c=p["costs"]["conditional"]
    assert min(c["total"]["seeds"])>0
    assert min(row["held_fraction"] for row in p["geometry"])>=.5
    assert c["o_margin"]["interval"][0]<=0
    keys=("keep_sham","remove_sham","keep_half","remove_half")
    assert all(c[k]["interval"][0]>0 for k in keys)
    assert all(main[r]["costs"]["conditional"][k]["mean"]>0 for k in keys for r in ("apnic","datacite"))
    assert d["decisions"]==dict(upstream=True,output=False,energy=True,dominant4=True,
        upstream_portable=True,output_portable=False,dominant4_portable=True)


def text(fig,x,y,label,size=11.7,color=STEEL,bold=False,ha="left"):
    fig.text(x,y,label,ha=ha,va="center",fontsize=size,fontweight="bold" if bold else "normal",color=color)


def signed(v,digits=3):
    return f"{v:+.{digits}f}".replace("-","−")


def panel(fig,x,w,rows,limits,ticks):
    ax=fig.add_axes([x,.506,w,.266])
    ax.spines[:].set_visible(False)
    ax.set(xlim=limits,ylim=(rows-.5,-.5),xticks=ticks,yticks=[])
    ax.tick_params(length=0,pad=4,labelsize=10.8,colors=STEEL)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=RULE,lw=.9)
    ax.axvline(0,lw=1.05,color=INK)
    return ax


def point(ax,y,v,color,marker="o"):
    lo,hi=v["interval"]
    assert ax.get_xlim()[0]<=lo<=hi<=ax.get_xlim()[1]
    ax.hlines(y,lo,hi,color=color,lw=2.1)
    ax.vlines([lo,hi],y-.083,y+.083,color=color,lw=1.25)
    ax.plot(v["mean"],y,marker=marker,ms=8.6 if marker=="o" else 7.4,mec="white",mew=.97,color=color,zorder=5)


def make_figure(d):
    validate(d)
    fig=plt.figure(figsize=(16.45,10.4),facecolor="white")
    text(fig,.035,.952,"Four hidden directions carry both a gain and a cost",22.6,INK,True)
    p=d["ages"]["32"]["panels"]["diagnostic"]
    c=p["costs"]["conditional"]
    repair=c["remove"]["mean"]
    sacrifice=-p["costs"]["event"]["remove"]["mean"]
    text(fig,.036,.900,f"On Web, removing them repaired {repair:.3f} millinats of word-choice cost and gave up {sacrifice:.3f} millinats of improvement in predicting memory membership.",12.4)
    text(fig,.036,.836,"A   Where does the word-choice cost enter?",14.2,INK,True)
    text(fig,.036,.803,"Web after 32 updates   ·   Switch layers from input first or output first",11.4)
    a=panel(fig,.126,.280,7,(-.135,3.2),[0,1,2,3])
    for i,name in enumerate(d["modules"]):
        y=.772-.266*(i+.5)/7
        text(fig,.036,y,name,11.7,INK,i==4)
        point(a,i-.152,c["prefix"][i],TEAL)
        point(a,i+.152,c["suffix"][i],FIG,"D")
        text(fig,.468,y,f'{c["two_orders"][i]["mean"]:.3f}',11.7,INK,i==4,"right")
    text(fig,.036,.444,"●  Input first",10.8,TEAL,True)
    text(fig,.154,.444,"◆  Output first",10.8,FIG,True)
    text(fig,.468,.444,"Right column averages both orders",10.4,STEEL,False,"right")

    text(fig,.524,.836,"B   Which changes carry that cost?",14.2,INK,True)
    text(fig,.524,.803,"Web after 32 updates   ·   Fixed vocabulary map from the self-taught decoder",11.4)
    b=panel(fig,.664,.236,5,(-.25,5.15),[0,1,2,3,4,5])
    for i,(name,k,sham) in enumerate((("Full change","hidden_alone",False),("Add four","keep",False),
            ("Add control","keep",True),("Remove four","remove",False),("Remove control","remove",True))):
        y=.772-.266*(i+.5)/5
        col=STEEL if sham else (INK if i==0 else TEAL)
        text(fig,.524,y,name,11.6,col,not sham)
        v=c[k]["mean"]
        if sham:
            v-=c[k+"_sham"]["mean"]
            b.plot(v,i,marker="s",ms=7.7,mfc="white",mec=STEEL,mew=1.6,zorder=5)
        else:
            point(b,i,c[k],col)
        text(fig,.963,y,signed(v),11.7,col,not sham,"right")
    b.axhline(.5,color=RULE,lw=.85)
    b.axhline(2.5,color=RULE,lw=.85)
    text(fig,.524,.444,"□  Equal-length control, averaged over both signs. Only the mean is shown.",10.7)
    text(fig,.036,.381,"C   The same pattern appears on two other sources",14.1,INK,True)
    text(fig,.540,.381,"Fractions use four directions selected on separate training hosts.",11.1)
    fig.add_artist(Rectangle((.030,.307),.940,.046,transform=fig.transFigure,fc=PALE,ec="none",zorder=-3))
    for x,s in ((.036,"Source · updates"),(.192,"Membership"),(.304,"Word choice"),(.414,"Total cost [95% interval]"),(.636,"Squared change"),(.814,"Word cost carried")):
        text(fig,x,.33,s,11.1,INK,True)
    for j,(age,name,title) in enumerate(PANELS):
        y=.279-.044*j
        p=d["ages"][age]["panels"][name]
        cost=p["costs"]
        f=cost["conditional"]
        text(fig,.036,y,title,11.6,INK,True)
        text(fig,.192,y,signed(cost["event"]["total"]["mean"]),11.6,TEAL,True)
        text(fig,.304,y,signed(f["total"]["mean"]),11.6,ACCENT,True)
        tot=cost["loss"]["total"]
        lo,hi=tot["interval"]
        text(fig,.414,y,signed(tot["mean"]),11.5,INK,True)
        text(fig,.476,y,f"[{signed(lo)}, {signed(hi)}]",10.8)
        energy=np.mean([u["held_fraction"] for u in p["geometry"]])
        carried=f["keep"]["mean"]/f["hidden_alone"]["mean"]
        for x,v,col in ((.636,energy,FIG),(.814,carried,TEAL)):
            assert 0<=v<=1
            for width,color in ((.092,PALE),(.092*v,col)):
                fig.add_artist(Rectangle((x,y-.0073),width,.0146,transform=fig.transFigure,fc=color,ec="none"))
            text(fig,x+.101,y,f"{v:.1%}",11.3,col,True)
    text(fig,.036,.092,"Costs are millinats per target. Positive values mean worse predictions, except that removal measures how much cost is repaired.",11.3,INK,True)
    text(fig,.036,.058,"Word cost carried compares adding four directions with adding the full hidden change, both using the same output map. Bars show point estimates.",10.8)
    text(fig,.036,.027,"Exploratory replay   ·   Three fixed seeds   ·   Previously examined sources   ·   Paired 95% intervals from 24,000 host or date resamples",10.9)
    return fig


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir",type=Path,default=HERE)
    args=ap.parse_args()
    d=json.loads((HERE/"CUTS.json").read_text())
    assert d["protocol"]==sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest()
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"text.usetex":False})
    fig=make_figure(d)
    args.outdir.mkdir(exist_ok=True,parents=True)
    fig.savefig(args.outdir/"layers.png",dpi=180)
    fig.savefig(args.outdir/"layers.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    print("Seven-step paths, aggregate contrasts and decision checks passed.")
