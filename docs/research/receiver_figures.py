"""Rebuild the course figures from public aggregate files."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

BASE=Path(__file__).resolve().parent
def read(name): return json.loads((BASE/(name+"_RESULTS.json")).read_text())
OUT=BASE.parent/"demo"
ink="#152e44"; mute="#536679"; teal="#007b73"; blue="#325a9f"; rust="#bc4a28"; gray="#96a7b3"; plum="#8f5395"; gold="#ac7203"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.8,"text.color":ink,
    "axes.labelcolor":mute,"xtick.color":mute,"ytick.color":ink,"axes.edgecolor":"#cedae1",
    "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.titleweight":"bold","axes.titlecolor":ink,
    "axes.axisbelow":True,"xtick.major.size":0,"ytick.major.size":0,"figure.dpi":150,"savefig.dpi":150})

def head(fig,title,sub):
    fig.text(.045,.932,title,size=19,weight="bold")
    fig.text(.045,.864,sub,size=11.8,color=mute)
def note(fig,txt):fig.text(.045,.036,txt,color=mute,size=10.2)
def ci(a,x,b,color,scale=1):
    y=scale*b["mean"];err=np.abs(scale*np.array(b["interval"])-y)
    a.errorbar(x,y,yerr=err[:,None],fmt='o',color=color,capsize=3,lw=1.7,ms=6)
def content():
    d=read("NUMERICAL_DIRECTION")["results"]
    f,(a,b)=plt.subplots(1,2,figsize=(12,5.4),gridspec_kw={"width_ratios":[1,1.2]})
    f.subplots_adjust(left=.075,right=.98,top=.675,bottom=.22,wspace=.24)
    head(f,"One shared direction misses most of the number switch",
         "24 held games   /   Effects in log odds, averaged over three endpoints   /   Larger means closer to the swapped answer")
    a.set_title("How the effect grows with depth",loc='left',pad=12,fontsize=12)
    keys=["full","pair","other","wrong"]
    colors=[ink,teal,rust,plum]
    for k,c in zip(keys,colors):
        points=np.array([[v[str(l)]["effects"][k]["mean"] for l in [8,16,24,32]] for m in d.values() for v in m.values()])
        a.fill_between(range(4),points.min(0),points.max(0),color=c,alpha=.14)
        a.plot(range(4),points.mean(0),color=c,marker='o',lw=2,ms=5)
    a.set_xticks(range(4),['8','16','24','32']);a.set_xlabel("Decoder block",labelpad=8);a.set_ylim(-.45,11.2)
    a.axvline(2,c=gray,lw=1,ls='--');a.grid(axis="y",alpha=.25)
    a.text(.08,9.3,"Lines average four conditions.\nShading spans their means.",size=9.6,color=mute)
    b.set_title("Block 24   /   component-paired 95% intervals",loc='left',fontsize=12,pad=12)
    for j,v in enumerate(v for m in d.values() for v in m.values()):
        for i,(k,c) in enumerate(zip(keys,colors)): ci(b,j+(.14*i-.21),v['24']['effects'][k],c)
    b.set_xticks(range(4),["Protected\nCurrent first","Protected\nPrevious first","Flash\nCurrent first","Flash\nPrevious first"],fontsize=9.5)
    b.set_ylim(-.4,8.1);b.grid(axis="y",alpha=.25)
    f.legend([Line2D([0],[0],color=c,marker="o",lw=2) for c in colors],
       ["Full swap state","Actual number pair","Shared axis","Unrelated pair, equal dose"],
       ncol=4,loc="center",frameon=False,bbox_to_anchor=(.5,.788),fontsize=10.5)
    note(f,"The number-pair axis carries 38–44% at block 24. At block 32 the output formula already favors that axis.")
    f.savefig(OUT/"number-direction.png");plt.close(f)

def optimizer():
    d=read("ONLINE_FISHER")
    f,(a,b)=plt.subplots(1,2,figsize=(12.4,5.9),gridspec_kw={"width_ratios":[1,1.2]})
    f.subplots_adjust(left=.082,right=.965,top=.692,bottom=.22,wspace=.5)
    head(f,"A small gain over Adam depends on the control",
         "64 opened web hosts   /   53,999 targets per seed   /   Three paired training runs")
    a.set_title("How prediction changes",loc='left',pad=14,fontsize=12)
    arms=['full','diagonal','adam03','metadata_affine']
    colors=[teal,plum,rust,blue]
    labels=['Full Fisher','Diagonal Fisher','Adam 0.03','Static affine']
    for k,c,lab,mark in zip(arms,colors,labels,['o','x','^','s']):
        y=[d['trajectory'][str(l)]['all'][k]['perplexity'] for l in (0,8,32,128)]
        a.plot(range(4),y,marker=mark,lw=2,color=c,ms=6,label=lab,linestyle='--' if k in ('diagonal','metadata_affine') else '-')
    a.set_xticks(range(4),['0','8','32','128']);a.set_xlabel("Training step  /  four snapshots",labelpad=8)
    a.set_ylabel("Perplexity   ·   lower is better");a.grid(axis="y",alpha=.26)
    f.legend(ncol=4,loc="center",frameon=False,bbox_to_anchor=(.5,.79))
    b.set_title("Full Fisher gain at step 128",loc='left',pad=14,fontsize=12)
    b.axvline(0,c=gray,lw=1.5)
    ks=['permuted','adam03','adam10','diagonal','metadata_affine']
    for i,(k,c) in enumerate(zip(ks,[mute,rust,gold,plum,blue])):
        t=d['full_gain_over_at_128'][k];x=t["mean"]*1e3
        b.errorbar(x,i,xerr=np.abs(np.array(t["interval"])*1e3-x)[:,None],color=c,fmt='o',ms=7,capsize=4,lw=2)
        b.text(2.99,i,f'{x:+.3f}',va="center",fontsize=10,color=c,weight='bold')
    b.set_xlim(-1.,3.87);b.set_ylim(4.55,-.55);b.set_yticks(range(5),['Permuted Fisher','Adam 0.03','Adam 0.10','Diagonal Fisher','Static affine'])
    b.set_xticks([-1,0,1,2,3]);b.grid(axis="x",alpha=.18)
    b.set_xlabel('Millinats per token   ·   positive favors full Fisher',labelpad=8)
    note(f,"Intervals resample whole hosts. Only Fisher variants match Adam 0.03 in per-step predictive KL. The decoder path is shared.")
    f.savefig(OUT/"online-fisher.png");plt.close(f)


def rotation():
    rot=read("FISHER_ROTATION")
    acc=read("ONLINE_ACCOUNTING")
    f,(a,b)=plt.subplots(1,2,figsize=(12.6,5.7),gridspec_kw={"width_ratios":[1,1.12]})
    f.subplots_adjust(left=.074,right=.972,top=.67,bottom=.21,wspace=.27)
    head(f,"The same information can lead to different updates",
         "Only the feature coordinates change on the left. On the right, the final score separates into three measured terms.")
    a.set_title("Full Fisher gain over diagonal",loc='left',pad=13,fontsize=12)
    ages=['0','8','32','128']
    x=np.arange(len(ages))
    for i in range(1,9):
        y=[1000*rot["ages"][j]["full_gain_over"][f"diag_r{i}"]["mean"] for j in ages]
        a.plot(x,y,c="#abbac6",lw=1.25)
    for k,c in [('rotation_mean',rust),('diagonal',teal)]:
        y=[1000*rot["ages"][j]["full_gain_over"][k]["mean"] for j in ages]
        a.plot(x,y,c=c,lw=2.1)
        for i,j in enumerate(ages):
            ci(a,i,rot["ages"][j]["full_gain_over"][k],c,1000)
    a.axhline(0,color=mute,lw=.8)
    a.set_xticks(x,ages);a.grid(axis='y',alpha=.22);a.set_ylabel("Millinats per token")
    a.set_xlabel("Training step  /  four snapshots",labelpad=8)
    b.set_title("Full Fisher vs. Adam 0.03 at step 128",loc='left',fontsize=12,pad=13)
    d=acc["ages"]["128"]["full_minus"]["adam03"]
    parts=np.array([d["linear"]["mean"],-d["predictive_kl"]["mean"],-d["correction"]["mean"],d["gain"]["mean"]])*1000
    assert abs(parts[:3].sum()-parts[3])<1e-10
    starts=[0,parts[0],parts[:2].sum(),0]
    for i,(v,y,c) in enumerate(zip(parts,starts,[blue,rust,rust,teal])):
        b.bar(i,v,bottom=y,color=c,width=.68,zorder=2)
        if i<3:b.plot([i+.34,i+.66],[y+v,y+v],c=mute,lw=1.1,ls='--')
        b.text(i,y+v/2,f"{v:+.3f}".replace('-','−'),ha='center',va='center',color='white',fontsize=10.1,fontweight='bold')
    b.set_xticks(range(4),['Target\nalignment','Predictive\nKL cost','Support\ncorrection','Net\ngain'],fontsize=10)
    b.set_ylabel("Millinats per token");b.set_ylim(0,14.8);b.grid(axis='y',alpha=.2)
    f.legend([Line2D([0],[0],color=c,lw=2) for c in [gray,rust,teal]],
        ["Eight individual rotations","Rotation mean","Original coordinates"],loc="center",bbox_to_anchor=(.5,.785),ncol=3,frameon=False)
    note(f,"Paired 95% intervals resample 64 web hosts. Training steps match predictive KL on each update batch. Endpoints can diverge.")
    f.savefig(OUT/"fisher-basis.png");plt.close(f)



def transfer():
    d=read('FISHER_TRANSFER')
    ref=read('ONLINE_FISHER')
    sources=['FineWeb-Edu','APNIC','DataCite']
    rows=[ref['full_gain_over_at_128']]+[d['sources'][k]['full_gain_over'] for k in ('apnic','datacite')]
    f,axes=plt.subplots(1,3,figsize=(12.3,5.45),sharey=True)
    f.subplots_adjust(left=.135,right=.978,top=.696,bottom=.222,wspace=.21)
    head(f,"Rescoring helps on both publishers. The optimizer matters less.",
         "Full Fisher gain in millinats per token   /   64 web hosts, 44 APNIC dates and 31 DataCite dates   /   Three paired seeds")
    for a,key,title,limits in zip(axes,['stock','adam03','diagonal'],['Over stock copy','Over Adam 0.03','Over diagonal Fisher'],
                                   [(-2,27),(-.38,4.2),(-.2,.62)]):
        a.set_title(title,loc='left',pad=12,fontsize=12)
        a.axvline(0,c=ink,lw=1.15,alpha=.8,ls='--')
        a.grid(axis='x',alpha=.2)
        a.set_xlim(*limits);a.set_ylim(2.5,-.7)
        a.set_yticks(range(3),sources)
        for i,row in enumerate(rows):
            c=(mute,blue,teal)[i]
            v=row[key]
            for s,score in enumerate(v['by_seed'].values()):
                a.scatter(score*1000,i+.19,c=c,marker='|',s=58,lw=1.6)
            x=v['mean']*1000
            a.errorbar(x,i,xerr=np.abs(np.array(v['interval'])*1e3-x)[:,None],color=c,fmt='o',ms=6,capsize=4,lw=2)
            a.text(x,i-.19,f'{x:.3f}',va='bottom',ha='center',color=c,weight='bold',size=10)
        a.set_xlabel("Positive favors full Fisher",labelpad=7,fontsize=10)
    note(f,"Intervals resample whole hosts or dates. Ticks below each interval are the three seed means. Each panel uses its own scale.")
    f.savefig(OUT/'fisher-transfer.png');plt.close(f)

if __name__=='__main__':
    content()
    optimizer()
    rotation()
    transfer()
