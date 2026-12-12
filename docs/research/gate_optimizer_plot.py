"""Rebuild two optimizer figures from aggregate JSON, with numerical consistency checks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
INK, GRAY, GREEN, RED, BLUE = "#122f43", "#4f687b", "#00776b", "#a5451f", "#315ca9"
RULE, PALE, GOLD = "#d1e0e9", "#eef5f8", "#93620b"
CONTROLS = ("batch", "empirical", "event", "complete")
NAMES = ("Batch Adam", "Empirical", "Membership", "Component")
AGES = ("0", "8", "32", "128")
X = np.arange(1, 129)


def close(a, b, tol=1.e-9):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0.)


def check(a, s):
    assert a["counts"] == s["counts"] and a["counts"]["all"] == 53999
    assert a["selected"] == s["selected"] == ["adam100"]*3
    m = s["movement"]
    assert m["matched_steps"] == a["movement"]["matched_updates"] == 1920
    assert max(m["worst"], a["movement"]["max_relative_error"]) < 1.e-5
    assert a["advances"] is False and s["advances"] is False and s["exploratory"]
    paths = a["movement"]["arms"]
    close(m["target_mean"], paths["adam100"]["path"]["kl"])
    close(m["ratio_of_sums"], sum(m["target_mean"])/sum(paths["token"]["path"]["kl"]))
    close(m["share_through_8"], sum(m["target_mean"][:8])/sum(m["target_mean"]))
    close(m["fixed_sum"], paths["token"]["sum_step_kl_per_seed"])
    close(m["scheduled_sum"], paths["adam100"]["sum_step_kl_per_seed"])
    for age in AGES:
        close(s["levels"][age]["batch"]["token"], a["levels"][age]["tuned"]["token"])
        for arm in (*CONTROLS, "token"):
            close(s["levels"][age][arm]["fixed_nll"], a["levels"][age][arm]["token"])
    for name in CONTROLS:
        angle = m["angle_to_token"][name]
        close(a["movement"]["angle_to_token_degrees"][name]["path"], angle["fixed"]["degrees"])
        for key in ("fixed", "scheduled"):
            values = np.asarray(angle[key]["degrees"])
            assert values.shape == (128,) and ((values >= 0) & (values < 27)).all()
            close(angle[key]["mean"], values.mean())
        for d in (a,s):
            result = d["contrasts"][name]
            levels = d["levels"]["128"]
            close(result["gain"], 1000*(levels[name]["token"]-levels["token"]["token"]))
            close(result["gain"], np.mean(result["seeds"]))
            close(result["gain"], result["parts"]["hit"]+result["parts"]["miss"])
            close(result["gain"], result["parts"]["event"]+result["parts"]["conditional"])
            assert result["passes"] == (min(result["seeds"]) >= .5 and result["interval"][0] > 0)
        lo,hi = s["contrasts"][name]["interval"]
        assert lo < 0 < hi
    close(s["old_deficit"]["gain"], -a["contrasts"]["tuned"]["gain"])
    close(s["schedule_gains"]["token"]["gain"]-s["contrasts"]["batch"]["gain"],
          s["old_deficit"]["gain"])
    v = paths["token"]
    assert 0 < v["event"] <= v["token"] <= v["complete"]
    close(v["retention"], v["token"]/v["complete"])
    close(v["within_fraction"], 1-v["event"]/v["token"])


def text(fig, x, y, line, size=11.5, color=GRAY, **kwargs):
    fig.text(x, y, line, fontsize=size, color=color, **kwargs)


def axes(fig, rect, title, grid="y"):
    ax = fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=11, colors=GRAY, pad=7)
    ax.tick_params(which="minor", length=0)
    ax.grid(axis=grid, color=RULE, lw=.85)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=14, weight="bold", pad=14)
    return ax


def intervals(ax, d, color, bounds, ticks):
    ax.axvline(0, color=GRAY, lw=1.15)
    ax.set(xlim=bounds, xticks=ticks, ylim=(-.55, 3.56),
           yticks=range(3,-1,-1), yticklabels=NAMES)
    for y, name in zip(range(3,-1,-1), CONTROLS):
        result = d["contrasts"][name]
        v, (lo,hi) = result["gain"], result["interval"]
        assert bounds[0] < lo < hi < bounds[1]
        ax.hlines(y, lo, hi, color=color, lw=2.6)
        ax.plot(v, y, "o", color=color, ms=9.5, mec="white", mew=1.1)
        label = f"{v:+.3f}".replace("-","−")
        ax.text(1.01, y, label, transform=ax.get_yaxis_transform(), ha="left",
                va="center", color=color, fontsize=11.5, weight="bold")
    ax.set_xlabel("Token Fisher gain  ·  millinats per target", color=GRAY, fontsize=11, labelpad=9)


def main_figure(a, s, dest):
    fig = plt.figure(figsize=(15.4,10.2), facecolor="white")
    m = s["movement"]
    old, new = s["old_deficit"]["gain"], abs(s["contrasts"]["batch"]["gain"])
    text(fig,.048,.933,f"With Adam’s KL schedule, a {old:.0f}-millinat gap fell to {new:.2f}",22,INK,weight="bold")
    text(fig,.048,.885,"14-parameter memory gate    /    53,999 web targets    /    Three paired seeds    /    128 updates",13)
    left = axes(fig, [.093,.572,.365,.235], f"A    Adam used {m['ratio_of_sums']:.0f}× the summed KL")
    right = axes(fig, [.576,.572,.370,.235], "B    The replay cut loss early")
    left.axvspan(.5,8.5,color=PALE,zorder=0)
    left.plot(X, m["target_mean"], color=BLUE, lw=1.9, label="Adam, rate 0.10")
    left.plot(X, a["movement"]["arms"]["token"]["path"]["kl"], color=RED, ls="--", lw=2.2,
              label="Fixed movement")
    left.set_yscale("log")
    left.set(xlim=(0,129),ylim=(6.e-7,3.e-2),xticks=[1, 16, 32, 64, 96, 128],
             yticks=[1.e-6,1.e-5,1.e-4,1.e-3,1.e-2])
    left.set_ylabel("Forward KL per target (nats)", color=GRAY, fontsize=11, labelpad=10)
    left.set_xlabel("Update", color=GRAY, fontsize=11, labelpad=7)
    left.legend(loc="upper right",frameon=False,fontsize=10.8,labelcolor=INK)
    left.annotate(f"{m['share_through_8']:.0%} of Adam’s KL\nin the first 8 steps",
        xy=(5, .004),xytext=(21,.003),color=INK,fontsize=11,va="center",
        arrowprops=dict(arrowstyle="-|>", color=GRAY, shrinkA=4, shrinkB=3, lw=1.1))
    for d, arm, label, color, marker, style, size in (
            (a,"token","Token Fisher, fixed",RED,"s","--",6.7),
            (s,"batch","Selected Adam",BLUE,"o","-",10.8),
            (s,"token","Token Fisher, replay",GREEN,"D","-",6.4)):
        values = [d["levels"][age][arm]["token"] for age in AGES]
        right.plot(range(4),values, color=color, ls=style, label=label, marker=marker,
                   ms=size,mec="white",mew=.9, lw=2.2)
    right.set(xlim=(-.12,3.15),xticks=range(4),xticklabels=AGES,ylim=(3.232,3.309),
              yticks=[3.24,3.26,3.28,3.30])
    right.set_ylabel("Token loss (nats, lower is better)",color=GRAY,fontsize=11,labelpad=9)
    right.set_xlabel("Checkpoint (updates)",color=GRAY,fontsize=11,labelpad=7)
    right.legend(loc="upper right",bbox_to_anchor=(1.025,1.042), frameon=True,
                 facecolor="white",edgecolor="none",framealpha=.93,fontsize=10.5,labelcolor=INK)
    fig.add_artist(Line2D([.048,.953],[.479,.479],color=RULE,lw=1))
    c = axes(fig,[.14,.207,.282,.201],"C    Fixed steps at update 128","x")
    d = axes(fig,[.624,.207,.282,.201],"D    Adam replay at update 128  ·  zoom","x")
    intervals(c,a,RED,(-1.02,1.91),[-1,-.5,0,.5,1,1.5])
    intervals(d,s,GREEN,(-.185,.185),[-.15,-.10,-.05,0,.05,.10,.15])
    text(fig,.048,.092,"Positive gains favor token Fisher. Bars show paired 95% intervals across web hosts. Every replay interval includes zero.",11.6,INK)
    text(fig,.048,.047,"The replay repeated Adam’s forward KL at each update. It was designed after the first test on these same hosts.",11.4)
    fig.savefig(dest/"gate-optimizer.png",dpi=140)
    plt.close(fig)


def angles_figure(a,s,dest):
    fig = plt.figure(figsize=(15.4,9.2),facecolor="white")
    text(fig,.048,.925,"How far did the update turn?",22,INK,weight="bold")
    text(fig,.048,.875,"Angle to the token-Fisher direction    /    Shared weights and gradients within each panel    /    Mean across three seeds",12.7)
    paths = s["movement"]["angle_to_token"]
    colors = (BLUE,RED,GREEN,GOLD)
    for j,(kind, title) in enumerate((("fixed","A    Fixed movement"),("scheduled","B    Adam’s movement schedule"))):
        ax = axes(fig,[.088+.47*j,.49,.379,.297],title)
        for key,col,label in zip(CONTROLS,colors,NAMES):
            ax.plot(X,paths[key][kind]["degrees"],color=col,lw=1.9,label=label)
        ax.set(xlim=(.3,129),ylim=(-.6,27),yticks=[0,5,10,15,20,25],xticks=[1,16,32,64,96,128])
        ax.set_xlabel("Update",fontsize=11,color=GRAY,labelpad=7)
        ax.set_ylabel("Angle (degrees)",fontsize=11,color=GRAY,labelpad=9)
        for i,(key,col,label) in enumerate(zip(CONTROLS,colors,NAMES)):
            x = .077+.47*j+.106*i
            y = .381
            text(fig,x,y,label,10.6,col,weight="bold")
            text(fig,x,y-.035,f"{paths[key][kind]['mean']:.2f}° mean",11.6,INK)
    fig.add_artist(Line2D([.048,.953],[.31,.31],color=RULE,lw=1))
    text(fig,.048,.25,"C    What the word reveals about the gate",14,INK,weight="bold")
    v = a["movement"]["arms"]["token"]
    frac = np.array([v["event"],v["token"]-v["event"],v["complete"]-v["token"]])/v["complete"]
    bar = fig.add_axes([.048,.177,.891,.034])
    bar.set(xlim=(0,1),ylim=(-.5,.5))
    bar.axis("off")
    start = 0.
    for w,col in zip(frac,(GREEN,BLUE,"#c9dce6")):
        bar.barh(0,w,height=.97,left=start,color=col,edgecolor="white",linewidth=.9)
        bar.text(start+w/2,0,f"{w:.1%}",ha="center",va="center",
                 weight="bold",color="white" if col != "#c9dce6" else INK,fontsize=11)
        start += w
    for x, col, lab in ((.049,GREEN,"Memory membership"),(.248,BLUE,"Word within memory"),
                        (.58,INK,"Component uncertainty left after the word")):
        text(fig,x,.139,lab,10.8,col,weight="bold")
    text(fig,.048,.085,"Panel C splits complete gate Fisher information on the fixed token-Fisher path. Fractions use sums over eligible training targets.",11.3)
    text(fig,.048,.04,"Angles compare coefficient updates before rescaling. Zero degrees means aligned directions, even when the step lengths differ.",11.3)
    fig.savefig(dest/"gate-angles.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--adam",type=Path,default=HERE/"GATE_ADAM_RESULTS.json")
    cmd.add_argument("--schedule",type=Path,default=HERE/"GATE_SCHEDULE_RESULTS.json")
    cmd.add_argument("--output",type=Path,default=HERE.parent/"demo" if HERE.name=="research" else HERE)
    args = cmd.parse_args()
    first = json.loads(args.adam.read_bytes())
    second = json.loads(args.schedule.read_bytes())
    check(first,second)
    args.output.mkdir(parents=True,exist_ok=True)
    main_figure(first,second,args.output)
    angles_figure(first,second,args.output)
