"""Plot the two exact links at a shared interior anchor."""
from pathlib import Path
import os

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".scratch" / "matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ink, grey, line = "#142B43", "#536A7C", "#D6E1E9"
teal, orange, blue = "#00766C", "#B44818", "#2A5DA3"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":13,
    "text.color":ink,"axes.labelcolor":ink,"axes.spines.top":False,
    "axes.spines.right":False,"xtick.color":grey,"ytick.color":grey,
    "axes.edgecolor":line,"axes.linewidth":1.2})
b, a = .6, .375
s = b + (1-b)*a
w = a/s
d = np.linspace(-3,3,601)
phi = np.logaddexp(np.log1p(-w), np.log(w)+d)
tilt = w * np.exp(d-phi)
shift = lambda z: 1/(1+(1-s)/s*np.exp(-z))
low = shift(phi)
direct = b + (1-b)/(1+(1-a)/a*np.exp(-d))
np.testing.assert_allclose(low,direct,rtol=2e-15,atol=1e-16)
np.testing.assert_allclose(tilt, (low-b)/((1-b)*low),atol=1e-15)
np.testing.assert_allclose(low[300],.75)
np.testing.assert_allclose(tilt[300]**2,.25)
fig, (left,right) = plt.subplots(1,2,figsize=(13,6.05))
fig.subplots_adjust(top=.7,left=.077,right=.97,wspace=.29,bottom=.22)
fig.text(.028,.905,"What changes when the gate controls copying?",fontsize=23,weight="bold")
fig.text(.028,.84,"Both gates begin at 75% event probability. The decoder alone gives the event 60%.",fontsize=15,color=grey)
for ax in [left,right]:
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=line,linewidth=1)
    ax.tick_params(length=0,pad=8)
    ax.set(xlim=(-3,3),ylim=(0,1.02),xticks=np.arange(-3,4),yticks=[0,.25,.5,.75,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.axvline(0,color=line,linewidth=1.5)
left.set_title("Same residual, different predictions",loc="left",weight="bold",fontsize=14)
left.set_xlabel("Residual added to each logit",labelpad=7)
left.axhline(b,color=grey,ls="--",lw=1.55)
left.plot(d,shift(d),color=blue,linewidth=3.3)
left.plot(d,low,color=teal,linewidth=3.3)
left.text(-2.78,.687,"Lower",color=teal,weight="bold")
left.text(-2.75,.345,"Free",color=blue,weight="bold")
left.text(.7,.52,"Native floor",color=grey)
left.scatter([0],[s],s=86,edgecolors="white",zorder=4,color=ink)
left.text(.54,.112,"Event probability",color=grey,fontsize=12)
right.set_title("Same prediction, different sensitivity",loc="left",weight="bold",fontsize=14)
right.set_xlabel("Residual on the lower gate",labelpad=7)
right.plot(d,tilt**2,color=orange,linewidth=3.3)
right.fill_between(d,0,tilt**2,color=orange,alpha=.10)
right.scatter([0],[w**2],s=86,edgecolors="white",zorder=4,color=ink)
right.text(-2.75,.843,"Fisher ratio",color=orange,weight="bold")
right.text(-2.75,.756,"Lower divided by free",color=grey,fontsize=12)
right.annotate("25% at the start",xy=(0,.25),xytext=(-2.55,.387),color=ink,weight="bold",
    arrowprops={"arrowstyle":"-","lw":1.3,"color":ink})
fig.text(.03,.047,"Free adjusts event odds directly. The lower gate changes copy odds. The ratio uses a new free residual at each point.",color=grey,fontsize=12)
fig.savefig(HERE/"mixture-warp.png",dpi=150,facecolor="white",metadata={"Software":"Matplotlib"})
