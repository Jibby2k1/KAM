"""Render the exact finite examples in NESTED_FIXTURE.json."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
base = Path(__file__).parent
data = json.loads((base/'NESTED_FIXTURE.json').read_text())
def score(name, term='gain'):
    return float(data[name]['nats'][term]) * 1000
ink,muted,teal,red,blue,grid = '#132e44','#526983','#00796f','#b33d2a','#2959a5','#dfe8ed'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':muted,
                     'text.color':ink,'xtick.color':muted,'ytick.color':muted})
fig = plt.figure(figsize=(13.6,6.7),facecolor='white')
def txt(x,y,s,size=11,c=ink,bold=False,**kw):
    fig.text(x,y,s,fontsize=size,color=c,fontweight='bold' if bold else 'normal',va='center',**kw)
txt(.043,.932,'Does a better prediction mean the reader saw new information?',21,ink,True)
txt(.043,.866,'Population log-loss gain   =   information in the new feature   +   old prediction error   −   new prediction error',13,muted)
txt(.044,.757,'Same feature, opposite outcomes',15,ink,True)
txt(.044,.694,'Two equally frequent groups have true hit rates of 20% and 80%.',11,muted)
txt(.044,.649,'The original forecast gives both groups 50%.',11,muted)
ax = fig.add_axes([.098,.205,.421,.37])
for spine in ax.spines.values():spine.set_visible(False)
r=np.linspace(.20,.96,760)
gain=lambda x: 1000*(np.log(2)+.8*np.log(x)+.2*np.log(1-x))
for name,x in [('useful_features',.75),('reversed_features',.25)]:
    assert abs(gain(x)-score(name)) < 1e-9
cap=score('useful_features','information')
assert abs(gain(.8)-cap) < 1e-9
ax.set(xlim=(.2,.97),ylim=(-660,320),xticks=[.25,.5,.75,.95],yticks=[-600,-400,-200,0,200])
ax.tick_params(length=0,pad=7)
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.axhline(0,color=ink,lw=1)
ax.axhline(cap,color=blue,lw=1.5,ls=(0,(4,3)))
ax.fill_between(r,gain(r),0,where=gain(r)>0,color='#e4f5f1')
ax.fill_between(r,gain(r),0,where=gain(r)<0,color='#fbede9')
ax.plot(r,gain(r),color=ink,lw=2.3)
ax.text(.205,cap+24,'Available information   192.7',color=blue,fontsize=10.5,va='bottom')
ax.set_xlabel('Forecast for the 80% group',labelpad=9)
ax.set_ylabel('Gain in millinats per event',labelpad=8)
for x,dx,dy,label,c in [(.25,.03,-30,'Reversed   −473.4',red),(.75,-.112,-133,'Aligned   +185.7',teal),(.5,-.025,-136,'No change',muted)]:
    y=gain(x)
    ax.scatter([x],[y],s=85,color=c,edgecolor='white',lw=1.3,zorder=4)
    ax.text(x+dx,y+dy,label,color=c,fontsize=10.5,fontweight='bold')
txt(.575,.757,'What delivered the gain?',15,ink,True)
txt(.575,.694,'Each row gives the exact population comparison,',11,muted)
txt(.575,.649,'rounded to the nearest 0.1 millinat.',11,muted)
for x,s in zip([.66,.752,.868,.95],['Forecast','Information','Old − new error','Gain']):
    txt(x,.556,s,9.3,muted,True,ha='right')
for y,name,s in zip([.481,.398,.315],['useful_features','reversed_features','calibration_only'],['Aligned','Reversed','Recalibrated']):
    v=score(name)
    txt(.66,y,s,10.5,ink,True,ha='right')
    txt(.752,y,f"{score(name,'information'):.1f}",11,blue,ha='right')
    txt(.868,y,f"{v-score(name,'information'):+.1f}".replace('-','−'),11,muted,ha='right')
    txt(.95,y,f"{v:+.1f}".replace('-','−'),11,teal if v>0 else red,True,ha='right')
txt(.575,.218,'In the last row, both groups have a 50% hit rate.',11,muted)
txt(.575,.172,'Changing both forecasts from 25% to 50% helps,',11,muted)
txt(.575,.126,'even though the new feature carries zero information.',11,muted)
txt(.043,.046,'Constructed binary examples. The curve gives the other group the complementary forecast. Error is excess log loss above the relevant oracle.',9.5,muted)
fig.savefig(base/'nested-regret.png',dpi=152)
