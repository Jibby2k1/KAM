"""Build the student-transfer figure with Matplotlib and the neighboring JSON."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from backoff_analysis import verify

ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/'BACKOFF.safe.json').read_text())
verify(d)
roles=['diagnostic','apnic','datacite']
titles=['Web','APNIC','DataCite']
W,H=1200,1010
matplotlib.rcParams.update({'font.family':'DejaVu Sans','text.color':'#172e40','axes.unicode_minus':True})
fig=plt.figure(figsize=(W/100,H/100),dpi=160,facecolor='#f5f7f8')
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
ax.set_axis_off()
ink='#152e43';muted='#455e6c';line='#d4dfe2';selfc='#38539e';mem='#007967';neg='#af452f';paper='#ffffff'
def label(x,y,s,size=14.2,color=ink,bold=False,align='left'):
    return ax.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',color=color,ha=align,va='center')
def rule(x,y,x1,y1,c=line,width=1.1,z=1):
    ax.plot([x,x1],[y,y1],lw=width,color=c,solid_capstyle='round',zorder=z)
def rect(x,y,w,h,c,edge='none',radius=13):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={radius}',facecolor=c,edgecolor=edge,linewidth=.7,zorder=0))
def marker(x,y,c,shape='o',sz=9):
    ax.plot([x],[y],marker=shape,mfc=c,mec='white',mew=1.1,ms=sz,zorder=4,ls='none')
def fmt(n):return f'{n:+.2f}'.replace('-','−')

def data(r):return d['panels'][r]
def z(r,k):return data(r)['contrasts'][k]
def signed(x,digits=2):return f"{x:+.{digits}f}".replace('-','−')
from matplotlib.colors import LinearSegmentedColormap
label(44,38,'KAM    /    THE COST OF SPECIFICITY',13,mem,True)
label(1156,38,'Copy probability held fixed on every example',13,muted,False,'right')
label(42,89,'A longer key can erase the right answer',28.1,ink,True)
label(44,138,'We counted how often the longer rule increased the correct vote, reduced it, or removed it completely.',14.1,muted)
rect(36,171,1128,341,paper,line)
label(60,208,'1    Gains from narrowing the vote',17.2,ink,True)
label(60,247,'Each bar contributes to the change in mean log loss across all targets. Units are millinats.',13.4,muted)
label(59,293,'Panel',13.3,muted,True)
label(382,293,'Vote eliminated',13.3,neg,True,'center')
label(754,293,'Vote raised',13.3,mem,True,'center')
label(983,293,'Reduced',13.3,muted,True,'center')
label(1103,293,'Net',13.3,ink,True,'center')
zero=610; scale=5.32
rule(zero,317,zero,458,ink,1.1,2)
for j,r in enumerate(roles):
    y=337+51*j
    label(59,y,titles[j],13.8,ink,True)
    for key,col in [('lost',neg),('boosted',mem)]:
        v=data(r)['categories'][key]['long']['gain']
        ax.barh(y,abs(v)*scale,height=31,left=zero+min(v,0)*scale,color=col)
        label(zero+v*scale+(-13 if v>0 else 13),y,signed(v),13.4,paper,True,'right' if v>0 else 'left')
    label(983,y,signed(data(r)['categories']['diluted']['long']['gain']),13.1,muted,True,'center')
    label(1104,y,signed(z(r,'long_vs_copy')['gain']),14.1,ink,True,'center')
label(60,486,'On web the correct vote rose 1,838 times and disappeared 2,353 times. Remaining changes were small.',13.2,muted)
rect(36,531,1128,388,paper,line)
label(60,570,'2    How much of the memory vote did the fitted rule give the longer key?',16.9,ink,True)
label(60,609,'Weights average three decoder fits. Higher disagreement means total variation above one half.',13.4,muted)
label(61,655,'Visible suffix',13.1,muted,True)
label(287,655,'Matching slots',13.1,muted,True,'center')
label(577,655,'Low disagreement',13.1,muted,True,'center')
label(952,655,'High disagreement',13.1,muted,True,'center')
cm=LinearSegmentedColormap.from_list('weights',['#e6f5f3','#b3e2d8','#65b8ac','#158676','#005444'])
for j in range(4):
    y=698+54*j
    label(60,y,('2 tokens' if j<2 else '3–4 tokens'),13.3,ink,True)
    label(287,y,('1' if j%2==0 else '2+'),13.6,ink,True,'center')
    for i,x in enumerate([577,952]):
        vals=[fit['tables']['adaptive']['weight'][2*j+i] for fit in d['fitted'].values()]
        v=np.mean(vals)
        rect(x-176,y-24,352,48,cm(v),'none',7)
        label(x,y,f'{100*v:.1f}%',16.3,paper if v>.68 else ink,True,'center')
label(44,949,'Upper chart uses previously examined evaluation text. Lower chart uses 128 web fit hosts only.',13.1,muted)
label(44,978,'Slot counts describe exact matches in the earlier bank. The table applies where the two votes differ.',12.7,muted)
fig.savefig(ROOT/'suffix-disagreement.png',dpi=180,facecolor=fig.get_facecolor())
plt.close(fig)
