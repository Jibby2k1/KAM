"""Render measured native-decoder continuation trajectories and probe geometry."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path, nargs="?", default=base/"NATIVE_CREDIT_RESULTS.json")
parser.add_argument("--out", type=Path, default=base/"native-credit.png")
args = parser.parse_args()
data = json.loads(args.results.read_text())
ages = ("0", "8", "32", "128")
x = np.arange(len(ages))
seeds = data["paired_seeds"]
panels = ("web", "apnic", "datacite")
assert seeds == [1101,1102,1103]
assert not data["promote"] and not data["beats_reweighting"]
assert data["gates"] == dict(native=False, shuffled=False, combined=True, miss=True, apnic=True, datacite=False)
assert all(data["controls"].values())

def gains(arm="shared", age="128", source="web"):
    return data["results"][source][age]["all"]["arms"][arm]["gain"]

for source,n in zip(panels,[53999,68510,36896]):
    for age,row in data["results"][source].items():
        assert row["all"]["tokens"] == n
        for arm,arm_data in row["all"]["arms"].items():
            g = gains(arm,age,source)
            for f in ("mean", "seeds"):
                np.testing.assert_allclose(np.asarray(g["binary"][f])+g["conditional"][f],
                                           g["native"][f],rtol=0,atol=1e-12)
            if arm in ("native","stopped"):
                assert g["native"]["mean"] == 0

def marks(key,component="mean"):
    return 1000*np.array([gains(age=a)[key][component] for a in ages])

def endpoint(key):
    return 1000*np.array([gains(source=s)[key]["seeds"] for s in panels])

def cosine(key):
    return np.array([[r[key] for r in data["diagnostics"]["shared"]["ages"][age]] for age in ages])

binary, token = endpoint("binary"), endpoint("conditional")
assert np.all(binary*token<0)
assert np.all(binary[:,:2]>0) and np.all(binary[:,2]<0)
assert np.all(cosine("cos")<0) and np.all(cosine("adam_cos")<0)

ink,muted,grid="#132e44","#526983","#dce6ed"
teal,blue,red,purple="#00796f","#2959a5","#b33d2a","#754399"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.6,
                     "text.color":ink,"xtick.color":muted,"ytick.color":muted,"axes.labelcolor":muted})
fig = plt.figure(figsize=(14.4,9.65),facecolor="white")

def txt(x,y,t,size=11,c=ink,bold=False,**kw):
    fig.text(x,y,t,fontsize=size,color=c,weight="bold" if bold else "normal",va="center",**kw)

def panel(left,bottom,width,height,baseline=True):
    ax=fig.add_axes([left,bottom,width,height])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y",lw=.85,color=grid)
    if baseline: ax.axhline(0,color="#798c9f",lw=1)
    return ax

def signed(n,places=3):
    return f"{n:+.{places}f}".replace("-","−")

def mark(x,y,c,label,symbol="●"):
    txt(x,y,symbol,10,c)
    txt(x+.015,y,label,10.4,c,True)

txt(.043,.949,"Does learning when to copy help predict the next token?",21,ink,True)
txt(.044,.895,"The decoder improved its average hit-or-miss forecast. With the reader and training head removed, the overall gain was uncertain.",13,muted)
txt(.044,.826,"A    The two parts of prediction move apart",14.3,ink,True)
txt(.044,.787,"FineWeb-Edu   /   gain over ordinary training in millinats per token",10.9,muted)
ax=panel(.083,.542,.390,.206)
ax.set(xlim=(-.10,4.13),ylim=(-.895,.548),xticks=x,xticklabels=ages,yticks=[-.8,-.6,-.4,-.2,0,.2,.4])
for key,label,color,marker,offset in [
        ("binary","Hit or miss",teal,"o",.11),
        ("conditional","Which token",blue,"s",-.135),
        ("native","Total",ink,"D",-.058)]:
    y=marks(key)
    lo,hi=marks(key,"ci").T
    ax.errorbar(x,y,yerr=[y-lo,hi-y],lw=2.0,capsize=3.5,color=color,elinewidth=1.25,
                marker=marker,mec="white",ms=7,clip_on=False)
    ax.plot([3.02,3.15],[y[-1],y[-1]+offset],color=color,lw=.9)
    ax.text(3.18,y[-1]+offset,f"{label}\n{signed(y[-1])}",ha="left",va="center",
            color=color,weight="bold",fontsize=9.8,linespacing=1.13,bbox=dict(facecolor="white",edgecolor="none",pad=.9))
ax.set_xlabel("Updates since the shared checkpoint",labelpad=6)

txt(.531,.826,"B    The trade-off reverses with the seed",14.3,ink,True)
txt(.531,.787,"At 128 updates, all nine points have one gain and one loss.",10.9,muted)
ax=panel(.579,.542,.367,.206)
ax.grid(False)
ax.set(xlim=(-.215,.615),ylim=(-.796,.656),xticks=[-.2,0,.2,.4,.6],yticks=[-.6,-.3,0,.3,.6])
ax.axvline(0,color="#798c9f",lw=1)
z=np.linspace(-.215,.615,80)
ax.fill_between(z,-z,.656,color="#e9f6f3",zorder=-4)
ax.fill_between(z,-z,-.796,color="#fcf1ed",zorder=-4)
ax.plot(z,-z,ls=(0,(3,3)),color=muted,lw=1.2,zorder=-2)
ax.text(.282,.42,"Total improves",color=teal,weight="bold")
ax.text(-.193,-.62,"Total worsens",color=red,weight="bold")
ax.set_xlabel("Hit-or-miss gain",labelpad=6)
ax.set_ylabel("Within-class gain",labelpad=8)
colors=[purple,blue,ink]
for j,seed in enumerate(seeds):
    for i,m in enumerate(("o","s","D")):
        ax.scatter(binary[i,j],token[i,j],marker=m,s=70,color=colors[j],edgecolor="white",lw=1,zorder=5)
for j,(a,b) in enumerate([(.41,-.319),(.072,-.365),(.016,.442)]):
    ax.text(a,b,str(seeds[j]),weight="bold",color=colors[j],fontsize=10.5)
handles=[Line2D([],[],color=muted,ls="",marker=m,markersize=6,label=l)
         for m,l in zip(("o","s","D"),("Web","APNIC","DataCite"))]
ax.legend(handles=handles,loc="lower right",bbox_to_anchor=(1.035,-.358),
          ncol=3,frameon=False,columnspacing=.9,handletextpad=.25,fontsize=9.7,borderpad=0)
ax.xaxis.set_label_coords(.136,-.174)

txt(.044,.417,"C    Doubling either term hurts overall",14.3,ink,True)
txt(.044,.378,"FineWeb-Edu   /   separate weighting controls at 128 updates",10.9,muted)
mark(.074,.344,teal,"Hit or miss")
mark(.223,.344,blue,"Which token")
ax=panel(.074,.151,.404,.175,baseline=False)
ax.grid(False)
ax.set(xlim=(-27,23),ylim=(-.53,1.55),xticks=[-20,-10,0,10,20],yticks=[])
ax.axvline(0,color="#798c9f",lw=.9)
ax.set_xlabel("Gain in millinats per token",labelpad=6)
for y,arm,name in [(1,"event","Double hit-or-miss weight"),(0,"conditional","Double within-class weight")]:
    g=gains(arm)
    ax.text(-26.6,y+.34,name,weight="bold",fontsize=10.9,va="center")
    for key,col in [("binary",teal),("conditional",blue)]:
        val=1000*g[key]["mean"]
        ax.barh(y,val,height=.32,color=col)
        ax.text(val-np.sign(val)*.7,y,signed(val,3),ha="right" if val>0 else "left",
                va="center",fontsize=10,weight="bold",color="white")
    ax.text(22,y+.34,f"Total   {signed(1000*g['native']['mean'],3)}",color=red,
            ha="right",va="center",weight="bold",fontsize=10.9)

txt(.531,.417,"D    The gradients point partly against each other",14.3,ink,True)
txt(.531,.378,"Shared training   /   one fixed batch   /   cosine of the two loss gradients",10.9,muted)
ax=panel(.579,.151,.367,.175)
ax.set(xlim=(-.24,3.28),ylim=(-.52,.02),xticks=x,xticklabels=ages,yticks=[-.5,-.4,-.3,-.2,-.1,0])
for key,col,offset,marker in [("cos",ink,-.064,"o"),("adam_cos",purple,.064,"D")]:
    v=cosine(key)
    ax.scatter(np.repeat(x+offset,len(seeds)),v.ravel(),s=32,marker=marker,color=col,alpha=.42,edgecolor="none")
    ax.plot(x+offset,v.mean(1),color=col,lw=2,marker=marker,ms=7,mec="white")
ax.set_xlabel("Updates since the shared checkpoint",labelpad=6)
mark(.578,.344,ink,"Parameter cosine")
mark(.743,.344,purple,"Adam-weighted cosine","◆")
txt(.044,.044,"A and C show seed means. Bars in A are paired 95% host intervals. B uses the same units. In D, dots are seeds and lines join means.",10.6,muted)
fig.savefig(args.out,dpi=156)
