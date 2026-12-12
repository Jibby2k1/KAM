"""Draw the held contrasts and segment bounds from the published aggregates.
Run in any directory with Python 3, Matplotlib and NumPy.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
ink, text, grid = "#102f44", "#455f74", "#d6e3eb"
green, blue, rust = "#007769", "#235aa8", "#ac471f"
data = json.loads((HERE / "CUE_HELD_RESULTS.json").read_text())
p = data["results"]
items = ["peak","vote","base","stock","blank"]
labels = ["Peak + concentration", "Vote entropy + TV", "Before tilt", "Stock mix", "Drop both"]
g = [p["gains"]["raw."+k] for k in items]
colors = [green, blue, rust, rust, rust]
assert p["counts"]["all"] == 120597 and data["dates"] == 84
assert [x["rule"]["advantage"] for x in g] == [True, False, False, False, False]
assert [x["rule"]["learned_advantage"] for x in g] == [False, False, True, True, True]
for x in g:
    assert np.isclose(np.mean(x["seeds"]), x["gain"])
    assert np.isclose(sum(x["parts"][v] for v in ("hit", "miss")), x["gain"])

def signed(x, decimals=2):
    return f"{x:+.{decimals}f}".replace("-","−")

fig = plt.figure(figsize=(14.6,8.5),facecolor="white")
def line(x,y,s,size=11,color=ink,bold=False,**kw):
    fig.text(x,y,s,va="center",color=color,fontsize=size,weight="bold" if bold else "normal",**kw)
def band(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=c,zorder=-2))
def clear(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(labelcolor=text,labelsize=10,length=0,pad=6)
    ax.set_axisbelow(True)
    return ax

line(.04,.943,"Two simple measures of the votes improve a memory gate",23,ink,True)
line(.04,.89,"The Appendix    /    84 articles    /    120,597 predictions per seed    /    3 paired seeds    /    Same decoder and copy votes",12,text)
line(.04,.806,"A    Which inputs help after refitting?",15,ink,True)
line(.04,.758,"Gain against learned cues, millinats per token. Higher is better.",10.8,text)
line(.575,.806,"B    What happens halfway?",15,ink,True)
line(.575,.758,"Measured gain as we blend the two copy probabilities.",10.8,text)
band(.539,.203,.001,.626,grid)
a=clear(fig.add_axes([.205,.385,.244,.333]))
a.set_xlim(-8,4)
a.set_ylim(-.5,3.5)
a.set_xticks(np.arange(-8,5,2))
a.axvspan(-1,1,color="#eaf1f6")
a.axvline(0,color=text,lw=1.2)
a.set_yticks([])
a.grid(axis="x",color=grid,lw=.8)
b=clear(fig.add_axes([.205,.225,.244,.065]))
b.set_xlim(-48,-34)
b.set_ylim(-.5,.5)
b.set_xticks([-46,-42,-38,-34])
b.set_yticks([])
b.grid(axis="x",color=grid,lw=.8)
for i,(v,l,c) in enumerate(zip(g,labels,colors)):
    ax,y=(a,3-i) if i<4 else (b,0)
    pos=ax.get_position()
    yy=pos.y0+(y+.5)*pos.height/(4 if i<4 else 1)
    line(.04,yy,l,11.1,ink,True)
    lo,hi=v["adjusted"]
    ax.plot([lo,hi],[y,y],lw=2.6,color=c,solid_capstyle="round")
    ax.scatter(v["gain"],y,s=82,color=c,edgecolor="white",linewidth=1.3,zorder=3)
    line(.515,yy,signed(v["gain"]),12,c,True,ha="right")
line(.04,.304,"Different scale",9.3,text)
line(.04,.145,"Lines show paired intervals adjusted for five comparisons.",10.3,text)
line(.04,.114,"The gray band spans ±1. TV means total variation distance.",10.3,text)
r=p["geometry"]["raw.peak"]
s,e,m,f=[r[k]["mean"] for k in ("start","end","half","gain")]
assert s>0>e and m>f>0 and np.isclose(f,g[0]["gain"])
# Concavity bounds at fixed data. Chords extended beyond their segment are
# upper bounds there. The two tangents are global upper bounds.
x=np.linspace(0.,1.,1201)
bottom=np.interp(x,[0,.5,1],[0,m,f])
top=np.minimum.reduce([s*x,f+e*(x-1),np.maximum(2*m*x,m+2*(f-m)*(x-.5))])
# Tighten the bounds using the midpoint derivative and second moment.
# Gains, slopes and second moments are scaled by 1000 in this calculation.
j, u = m - f/2, (s - e)/8
L, B = 4*j-2*u, -1000*np.expm1(-2*j/1000)
center, err = 1.5*f-(s+e)/4, 2*(u-j)
lo, hi = center-err, center+err
assert 0 < lo <= hi < 2*L and 0 < L <= B
left, right = lo/(2*B+lo), hi/(2*L-hi)
extra = hi*right/2 - L*(right-np.log1p(right))
print("Optimal weight bounds", (1+left)/2, (1+right)/2)
print("Extra millinats at most", extra, "fraction captured at least", m/(m+extra))
z = 2*x-1
w = abs(z)
top = np.minimum(top, m + np.maximum(lo*z,hi*z)/2 - L*(w-np.log1p(w)))
with np.errstate(divide="ignore"):
    bottom = np.maximum(bottom, m + np.minimum(lo*z,hi*z)/2 + B*(w+np.log1p(-w)))
assert np.all(top>=bottom-1e-12)
assert np.max(top)<=m+extra+1e-12
ax=clear(fig.add_axes([.603,.307,.343,.395]))
ax.set_xlim(-.04,1.04)
ax.set_ylim(-.28,5.65)
ax.set_xticks([0,.5,1],["Learned cues","Halfway","Peak + concentration"])
ax.set_yticks([0,1,2,3,4,5])
ax.grid(axis="y",color=grid)
ax.axvspan((1+left)/2,(1+right)/2,color="#fbe3c9",alpha=.85)
ax.fill_between(x,bottom,top,color="#9adacb",alpha=.90)
ax.plot(x,bottom,color=green,lw=1.5)
ax.plot(x,top,color=green,lw=1.3)
ax.plot([0,1],[0,f],"--",color=text,lw=1.2)
ax.plot([.5,.5],[f/2,m],ls=":",color=blue,lw=2)
ax.scatter([0,.5,1],[0,m,f],color=ink,s=98,edgecolors="white",linewidth=1.3,zorder=5)
ax.text(-.018,.62,"0",color=ink,weight="bold",fontsize=11,ha="center")
ax.text(.495,m+.42,signed(m,3),color=ink,weight="bold",fontsize=12,ha="right")
ax.text(.637,4.97,"Optimum lies here",color=rust,weight="bold",fontsize=10)
ax.text(.637,4.60,f"{(1+left)*50:.2f}% to {(1+right)*50:.2f}%",color=rust,fontsize=10)
ax.text(1.025,f-.95,signed(f,3),color=ink,weight="bold",fontsize=12,ha="right")
ax.text(.536,2.20,"Extra gain\n"+signed(m-f/2,3),color=blue,fontsize=10.5,weight="bold")
line(.575,.208,"The three dots are measured. The dashed line averages scores.",10.3,text)
line(.575,.174,"Blending predictions earns more than averaging their scores.",10.3,text)
line(.575,.138,"Green bounds the possible scores. Orange bounds the peak.",10.3,text)
line(.575,.105,"These bounds describe this sample. The blend is secondary.",10.3,text)
band(.035,.013,.93,.057,"#edf5f7")
line(.05,.042,"Where the gain comes from",11,ink,True)
parts=g[0]["parts"]
line(.34,.042,"In memory   "+signed(parts["hit"],3),11.5,green,True)
line(.58,.042,"Absent   "+signed(parts["miss"],3),11.5,rust,True)
line(.824,.042,"Net   "+signed(f,3),11.5,ink,True)
fig.savefig(HERE.parent/"demo/gate-cue-transfer.png",dpi=160)
plt.close(fig)
