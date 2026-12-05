"""Plot the sharp first-order protection frontier for six frozen NQ basis conditions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


RECEIPT = "45be2b5c222f86ad1ff7cc33bbc547a5c9fc8c3832d9f9d34d8fcf843dcbc5a3"
SEEDS = (731201, 731211, 731221)
ROUTES = ("odd", "silu")
COLORS = ("#0e6f64","#455b91","#a05236")
INK, SUBTLE, GRID, PALE = "#1e2a3a","#526478","#e2ebf1","#dceee9"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_basis(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == RECEIPT, "figure needs the exact published basis receipt")
    value = json.loads(raw)
    require(value["study"] == "kam-nq-evidence-specific-protected-geometry-safe-v1"
            and value["all_six_passed"] is True and value["independent_holdout_opened"] is False,
            "figure needs the complete pre-outcome basis scope")
    geometry = value["geometry_by_condition"]
    require(set(geometry) == {f"{seed}-top4-{route}" for seed in SEEDS for route in ROUTES},
            "figure requires all six fixed paired conditions")
    retained = {}
    for seed in SEEDS:
        for route in ROUTES:
            item = geometry[f"{seed}-top4-{route}"]["geometry"]
            b = item["norm_retained_after_projection"]
            require(type(b) is float and 0 < b < 1 and item["nuisance_rank"] == 16
                    and item["resolved_removed_rows_by_width"] == {"2k-4k":8,"4k-8k":8}
                    and math.isclose(b,item["present_relative_ideal_decrease"]["protected"],abs_tol=1e-10),
                    "receipt lost fixed source counts or its protected-slope check")
            retained[seed,route] = b
    return retained


def frontier(cap, b):
    """Maximum normalized linearized gain at unit norm and projected-norm cap."""
    a = math.sqrt((1.-b)*(1.+b))
    eligible = np.minimum(np.asarray(cap,dtype=np.float64),a)
    active = a*eligible+b*np.sqrt(np.maximum(0.,1.-eligible*eligible))
    return np.where(np.asarray(cap) >= a,1.,active)


def check_geometry(retained, cap):
    for b in retained.values():
        a = math.sqrt((1.-b)*(1.+b))
        actual = frontier(cap,b)
        # An independent angular parameterization uses the unit disk in the
        # two-component plane rather than the piecewise expression above.
        angular = np.cos(np.maximum(0.,math.acos(b)-np.arcsin(cap)))
        require(actual[0]==b and actual[-1]==1. and frontier(a,b)==1.
                and np.all(np.diff(actual)>=-1e-14)
                and np.allclose(actual,angular,atol=2e-14,rtol=0.),
                "frontier failed endpoint, angular or monotonicity parity")


def style(axis, title):
    axis.set_title(title,color=INK,fontsize=13.7,fontweight="bold",loc="left",pad=13)
    axis.tick_params(length=0,labelcolor=INK,pad=6)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(retained, target):
    caps = np.linspace(0.,1.,601)
    check_geometry(retained,caps)
    plt.rcParams.update({
        "font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,"axes.labelcolor":SUBTLE,
        "mathtext.fontset":"dejavusans","path.simplify":False,
    })
    figure,(left,right)=plt.subplots(1,2,figsize=(13.4,5.25),facecolor="white",
                                     gridspec_kw={"width_ratios":[.86,1.35],"wspace":.27})
    figure.subplots_adjust(left=.088,right=.961,bottom=.215,top=.72)
    figure.text(.046,.934,"How much initial gain can a protected write retain?",
                fontsize=21,color=INK,fontweight="bold")
    figure.text(.047,.865,"Natural Questions · 16 basis articles · six fixed seed–route conditions",
                fontsize=11,color=SUBTLE)
    styles={"odd":("-","o","Top-four odd"),"silu":((0,(5,2.5)),"D","Top-four SiLU")}

    style(left,"A  Gain with no nuisance motion")
    left.grid(axis="x",color=GRID)
    left.set_ylim(-.57,2.57)
    left.set_xlim(.278,.333)
    left.set_yticks(np.arange(3),[str(seed) for seed in SEEDS])
    left.invert_yaxis()
    left.set_xticks([.28,.29,.30,.31,.32,.33])
    left.xaxis.set_major_formatter(PercentFormatter(1.,decimals=0))
    left.set_xlabel("Available fraction of full-gradient gain",labelpad=9)
    for i,seed in enumerate(SEEDS):
        odd,silu=(retained[seed,route] for route in ROUTES)
        left.plot([odd,silu],[i-.115,i+.115],color=COLORS[i],alpha=.45,linewidth=1.2,zorder=2)
        for route,y in (("odd",i-.115),("silu",i+.115)):
            b = retained[seed,route]
            _,mark,_ = styles[route]
            left.scatter([b],[y],marker=mark,s=56,
                         facecolor=COLORS[i] if route=="odd" else "white",edgecolor=COLORS[i],
                         linewidth=1.55,zorder=3)
            left.annotate(f"{b:.2%}",(b,y),xytext=(7,0),textcoords="offset points",
                          ha="left",va="center",fontsize=9,color=INK)

    style(right,"B  Gain as the nuisance cap opens")
    right.grid(axis="both",color=GRID)
    right.set_xlim(0.,1.025)
    right.set_ylim(.2,1.035)
    right.set_xticks(np.linspace(0.,1.,6))
    right.set_yticks(np.linspace(.2,1.,5))
    right.xaxis.set_major_formatter(PercentFormatter(1.,decimals=0))
    right.yaxis.set_major_formatter(PercentFormatter(1.,decimals=0))
    right.set_xlabel(r"Allowed fraction of the unit step in the nuisance span, $\tau$",labelpad=9)
    right.set_ylabel("Best gain relative to full-gradient step",labelpad=8)
    curves=np.array([frontier(caps,retained[seed,route]) for seed in SEEDS for route in ROUTES])
    right.fill_between(caps,curves.min(axis=0),curves.max(axis=0),color=PALE,zorder=2)
    thresholds=[]
    for i,seed in enumerate(SEEDS):
        for route in ROUTES:
            linestyle,mark,_=styles[route]
            b=retained[seed,route]
            a=math.sqrt((1.-b)*(1.+b))
            thresholds.append(a)
            right.plot(caps,frontier(caps,b),linestyle=linestyle,color=COLORS[i],alpha=.95,
                       linewidth=1.65,zorder=3)
            right.scatter([0.,a],[b,1.],marker=mark,
                          facecolor=COLORS[i] if route=="odd" else "white",edgecolor=COLORS[i],
                          linewidth=.95,s=28,zorder=4,clip_on=False)
    amin,amax=min(thresholds),max(thresholds)
    right.axvspan(amin,amax,color=PALE,alpha=.65,linewidth=0,zorder=0)
    right.annotate(f"Full-gain caps\n{amin:.2%}–{amax:.2%}",((amin+amax)/2.,1.),xytext=(.77,.715),
                   ha="center",va="top",color=SUBTLE,fontsize=9,
                   arrowprops={"arrowstyle":"-","color":SUBTLE,"linewidth":.9,"shrinkB":5},
                   annotation_clip=False)
    legend=[Line2D([0],[0],label=styles[route][2],color=INK,linestyle=styles[route][0],marker=styles[route][1],
                   markerfacecolor=INK if route=="odd" else "white",markersize=5.5) for route in ROUTES]
    figure.legend(handles=legend,loc="upper left",bbox_to_anchor=(.09,.837),frameon=False,
                  borderaxespad=0,ncols=2,labelcolor=INK,fontsize=9.4)
    figure.text(.047,.073,
                "Sharp capacity of the linearized objective on basis gradients at unit Frobenius dose. "
                "Held response and finite BF16 effects require separate measurements.",
                color=SUBTLE,fontsize=9.2)
    figure.savefig(target.with_suffix(".png"),dpi=185,metadata={"Software":"KAM figure replay"})
    figure.savefig(target.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None,
                                                         "Title":"Natural Questions protection frontier"})
    plt.close(figure)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("basis_receipt",type=Path)
    parser.add_argument("output_stem",type=Path)
    args=parser.parse_args()
    retained=load_basis(args.basis_receipt)
    plot(retained,args.output_stem)


if __name__=="__main__":
    main()
