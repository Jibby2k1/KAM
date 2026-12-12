"""Illustrate exact analytic formulas with a two-outcome example."""
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".scratch" / "matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ink, grey, line = "#142B43", "#536A7C", "#D6E1E9"
teal, orange, blue = "#00766C", "#B44818", "#2A5DA3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
                     "text.color": ink, "axes.labelcolor": ink, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.color": grey, "ytick.color": grey,
                     "axes.edgecolor": line, "axes.linewidth": 1.2})
fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.15))
fig.subplots_adjust(top=.70, left=.081, right=.97, wspace=.32, bottom=.22)
fig.text(.03, .907, "How well can a gate distinguish two predictors?", fontsize=23,
         weight="bold")
fig.text(.03, .84, "Exact examples for a sigmoid gate with both predictors held fixed",
         fontsize=15, color=grey)
for ax in (left, right):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=line, linewidth=1)
    ax.tick_params(length=0, pad=8)
left.set_title("One token can give negative curvature", fontsize=14, loc="left", pad=16, weight="bold")
t = np.linspace(-4.5,6,1001)
a = 1/(1+np.exp(-t))
r = 1/(1+4*np.exp(-t))
k = a*(1-a)-r*(1-r)
left.fill_between(t,0,np.maximum(k,0),color=teal,alpha=.14)
left.fill_between(t,0,np.minimum(k,0),color=orange,alpha=.14)
left.plot(t, np.where(k>=0,k,np.nan),color=teal,linewidth=3)
left.plot(t, np.where(k<=0,k,np.nan),color=orange,linewidth=3)
left.axhline(0,color=ink,lw=1.1)
left.set(xlim=(-4.5,6),ylim=(-.15,.15),xticks=[-4,-2,0,2,4,6],yticks=[-.1,0,.1])
left.set_xlabel("Gate logit", labelpad=7)
left.text(-4.35,.125, "Loss curvature", fontsize=12, color=grey)
left.text(-1.35,.046,"positive",color=teal,ha="center",weight="bold")
left.scatter([np.log(4)],[-.09],s=54,c=orange,zorder=5,edgecolors="white")
left.annotate("−0.09",xy=(np.log(4),-.09),xytext=(-1.4,-.079),
              arrowprops={"arrowstyle":"-","lw":1.1,"color":orange},color=orange,weight="bold")
right.set_title("Greater overlap slows the local update", fontsize=14, loc="left", pad=16, weight="bold")
d = np.linspace(0,1,1000,endpoint=False)
right.plot(d, 1-d*d, linewidth=3.2, color=orange)
right.plot(d, d*d, linewidth=3.2, color=blue)
right.set(xlim=(0,1),ylim=(0,1.035),xticks=[0,.2,.4,.6,.8,1],yticks=[0,.25,.5,.75,1])
right.yaxis.set_major_formatter(PercentFormatter(1,0))
right.set_xlabel("Gap in probability for outcome 1",labelpad=7)
right.text(.04,.695,"Local EM slope",color=orange,weight="bold")
right.text(.04,.245,"Information\nretained",color=blue,weight="bold")
right.scatter([.1,.8],[.99,.36],c=orange,edgecolors="white",s=65,zorder=4)
right.text(.11,.88,"99%",color=orange)
right.text(.858,.34,"36%",color=orange)
fig.text(.03,.05,"Left   Copy likelihood is one quarter of native.      Right   Two mirrored binary predictors with a 50% gate.",color=grey, fontsize=12.6)
fig.savefig(HERE / "mixture-curvature.png", dpi=168, facecolor="white",
            metadata={"Software":"Matplotlib"})
