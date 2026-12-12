"""Run with NumPy and Matplotlib in the folder containing the aggregate CSVs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
def rows(name):
    with (ROOT / (name + ".csv")).open() as f:
        yield from csv.DictReader(f)

def key(r, field="scale"):
    return int(r["updates"]), r["optimizer"], round(float(r[field]), 9)

hits = {key(r, "factor"): int(r["joint_hits"]) for r in rows("counts")
        if r["arm"] == "mixed" and r["model"] == "query"}
loss = {(*key(r), r["arm"]): float(r["excess_mn"]) for r in rows("scores")
        if r["model"] == "query" and r["law"] == "bind"}
delta = {key(r): np.array([float(r[k]) for k in ("gain", "lower", "upper")])
         for r in rows("gains") if r["reference"] == "single_loss"}
for k, (gain, lo, hi) in delta.items():
    np.testing.assert_allclose(gain, loss[k+("single",)]-loss[k+("mixed",)], atol=1e-7)
    assert lo <= gain <= hi

# The previously opened 4× comparison and the native anchor are outside the five pairs.
factors = [1.5, 2, 2.5, 3.5, 7]
labels = ["1.5×\nheld", "2×\ntrained", "2.5×\nheld", "3.5×\nheld", "7×\nheld"]
ink, grey, blue, orange = "#142d42", "#435a69", "#006a94", "#bc5116"
green, grid = "#217050", "#dce5e9"
mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":ink,
                     "xtick.color":ink, "ytick.color":grey, "axes.labelcolor":ink,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":grid, "axes.axisbelow":True})
fig, ax = plt.subplots(2, 2, figsize=(13, 9.25))
fig.subplots_adjust(left=.093, right=.974, top=.788, bottom=.178, hspace=.44, wspace=.18)
fig.text(.047,.945,"Training at three scales lowers loss but misses the stability target",
         fontsize=20, weight="bold")
fig.text(.047,.902,"Only the unseen 1.5× pair clears the local stability threshold. Transfer also requires the trained 2× pair to pass.",
         fontsize=12.4)
fig.legend(handles=[Patch(color=blue,label="SGD"),Patch(color=orange,label="Adam"),
                    Line2D([],[],color=ink, marker="o",lw=0,label="x multiplied by factor, y divided"),
                    Line2D([],[],color=ink, marker="s",mfc="white",lw=0,label="x divided by factor, y multiplied")],
           loc="upper center", bbox_to_anchor=(.51,.887),ncol=4,frameon=False,
           handlelength=1.25,handletextpad=.55,columnspacing=2)
for j, (step, title) in enumerate([(512,"Primary test  ·  512 updates"),(1536,"Extension  ·  1,536 updates")]):
    top, bot = ax[:,j]
    top.set_title(title,fontsize=14, weight="bold",pad=14)
    for a in (top,bot):
        a.set_xlim(-.5,4.5)
        a.set_xticks(range(5),labels)
        a.tick_params(which="both",length=0,pad=7)
        a.get_xticklabels()[1].set_weight("bold")
        a.axvspan(.5,1.5,color="#f1f4f6",zorder=-3)
        a.grid(axis="y",color=grid,linewidth=.8)
    top.set_ylim(0,568)
    top.set_yticks([0,128,256,410,512])
    top.get_yticklabels()[3].set_color(green)
    top.get_yticklabels()[3].set_weight("bold")
    top.axhline(410,color=green,ls=(0,(4,3)),lw=1.5,zorder=4)
    top.text(4.42,426,"410 required",color=green,ha="right",fontsize=10.5,weight="bold")
    bot.set_yscale("log")
    bot.set_ylim(.55,610)
    bot.set_yticks([1,3,10,30,100,300],["1","3","10","30","100","300"])
    bot.axhline(1,color=grey,ls=(0,(4,3)),lw=1)
    bot.text(4.42,1.20,"1 millinat",color=grey,ha="right",fontsize=10.5)
    for i,(opt,c) in enumerate([("sgd",blue),("adam",orange)]):
        x = np.arange(5)+(.16 if i else -.16)
        n = [hits[step,opt,f] for f in factors]
        top.bar(x, n, width=.28, color=c)
        for p,count in zip(x,n):
            top.text(p,count+8,str(count),color=c,ha="center",va="bottom",weight="bold",fontsize=10.5)
        for inverse in [False,True]:
            mean,lo,hi=np.transpose([delta[step,opt,round(1/f if inverse else f,9)] for f in factors])
            assert min(lo)>0
            bot.errorbar(x+(.062 if inverse else -.062),mean,yerr=[mean-lo,hi-mean],
                         color=c,marker="s" if inverse else "o",mfc="white" if inverse else c,
                         markeredgewidth=1.45,markersize=6,lw=1.45,ls="none",capsize=2.5)
ax[0,0].set_ylabel("Mixed training\nStable streams out of 512",labelpad=10)
ax[1,0].set_ylabel("Single minus mixed log loss\nMillinats per example, log scale",labelpad=10)
fig.text(.047,.093,"A stable stream has an interaction ratio of 0.75–1.25 and RMS probability drift ≤ 5 percentage points in both directions.",
         fontsize=11.4)
fig.text(.047,.059,"Whiskers show paired means ± 4 standard errors. Positive values favor mixed training. Each direction uses the same 512 streams.",
         color=grey,fontsize=10.7)
fig.text(.047,.029,"A material improvement requires all four lower bounds above 1 millinat per pair, plus separate drift and native loss criteria.",
         color=grey,fontsize=10.7)
fig.savefig(ROOT/"multiscale.png",dpi=140,facecolor="white")
