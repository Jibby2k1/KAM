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
W,H=1200,1040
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
def forest(x,y,w,h,values,palette,digits=2):
    lo=min([0.]+[v['interval'][0] for v in values])
    hi=max([0.]+[v['interval'][1] for v in values])
    step=10**np.floor(np.log10(max(hi-lo,.01)/3))
    lower=float(np.floor(lo/step)*step);upper=float(np.ceil(hi/step)*step)
    if upper==lower:upper=lower+1
    def px(t):return x+w*(t-lower)/(upper-lower)
    y0=y-20;y1=y+h*(len(values)-1)+20
    rule(px(0),y0,px(0),y1,'#829699',1.1)
    for i,v in enumerate(values):
        c=palette[i];yy=y+i*h
        l,r=map(px,v['interval'])
        rule(l,yy,r,yy,c,2.1,2)
        for t in (l,r):rule(t,yy-4,t,yy+4,c,1.4,2)
        marker(px(v['gain']),yy,c,'o',10)
        label(x+w+92,yy,signed(v['gain'],digits),13.0,ink,True,'right')
    rule(x,y1,x+w,y1,line)
    for t in (lower,upper):
        label(px(t),y1+19,('%g'%t).replace('-','−'),11.8,muted,False,'center')
    if lower<0<upper and min(px(0)-px(lower),px(upper)-px(0))>38:
        label(px(0),y1+19,'0',11.8,muted,False,'center')

label(44,38,'KAM    /    COPYING FROM MEMORY',13.1,mem,True)
label(1156,38,'3 frozen decoders    ·    109,449 fit targets',13,muted,False,'right')
label(42,90,'When should a longer match get the vote?',28.3,ink,True)
label(44,139,'A longer key can locate the right word more precisely. It can also discard the only example that mattered.',14.1,muted)
rect(36,170,540,368,paper,line)
rect(594,170,570,368,paper,line)
label(60,208,'1    Earlier phrases',17.5,ink,True)
label(60,249,'in the morning   ·   the garden   ·   the garden',13.0,ink,True)
label(60,297,'Visible suffix',13.7,muted)
label(308,297,'“in the …”',15.2,ink,True)
label(60,351,'Key',13.2,muted,True)
label(304,351,'morning',13.2,selfc,True,'center')
label(461,351,'garden',13.2,mem,True,'center')
for y0,name,n in [(395,'“the”',1),(452,'“in the”',3)]:
    label(60,y0,name,14.4,ink,True)
    for i,(x,c) in enumerate([(304,selfc),(461,mem)]):
        n0=n if i==0 else 3-n
        for j in range(3):rect(x-55+38*j,y0-13,34,26,c if j<n0 else '#e2eaed','none',5)
label(60,506,'Each filled block is one third of the lookup vote.',12.9,muted)
label(617,208,'2    What did the longer lookup cost?',16.4,ink,True)
label(617,247,'Same bank weight as one-token copy on every row.',13.2,muted)
for i,r in enumerate(roles):label(617,307+67*i,titles[i],13.6,ink,True)
forest(753,307,280,67,[z(r,'long_vs_copy') for r in roles],[selfc]*3)
label(617,507,'Positive favors the longer key.',13,muted)
rect(36,558,1128,367,paper,line)
label(58,594,'3    Can a blend keep the useful matches?',17.6,ink,True)
label(58,634,'A constant blend uses one fitted fraction. An adaptive blend uses length, support and disagreement.',14.0,muted)
for x in (407,785):rule(x,662,x,901,line)
for j,(name,k,color) in enumerate([
 ('Constant vs copy','constant_vs_copy',selfc),
 ('Adaptive vs copy','adaptive_vs_copy',mem),
 ('Adaptive vs constant','adaptive_vs_constant','#864f83')]):
    x0=54+376*j
    label(x0,693,name,14.9,color,True)
    for i,r in enumerate(roles):label(x0,744+49*i,titles[i],12.5,ink,True)
    forest(x0+95,744,150,49,[z(r,k) for r in roles],[color]*3)
label(44,957,'Gains in millinats per target. Each plot has its own scale. Positive favors the first method.',13.4,muted)
label(44,988,'Paired 95% intervals resample 64 web hosts, 44 APNIC dates or 31 DataCite dates, with the three fits held fixed.',12.4,muted)
label(44,1017,'The phrases at the top are a teaching example. The estimates come from the three previously examined panels.',12.1,muted)
fig.savefig(ROOT/'suffix-backoff.png',dpi=180,facecolor=fig.get_facecolor())
plt.close(fig)
