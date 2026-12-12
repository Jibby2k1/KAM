"""Build the student-transfer figure with Matplotlib and the neighboring JSON."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from access_analysis import verify

ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/'ACCESS.safe.json').read_text())
verify(d)
roles=['diagnostic','apnic','datacite']
titles=['Web','APNIC','DataCite']
W,H=1200,1080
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

from matplotlib.colors import LinearSegmentedColormap
from matplotlib import colors
label(44,38,'KAM    /    THE OLDER PREFIX',13.1,mem,True)
label(1156,38,'3 seeds    ·    32 updates    ·    31,081 training targets',13,muted,False,'right')
label(42,91,'Does reading the earlier text help?',29,ink,True)
label(44,140,'After training with the memory teacher, we changed only what the student could read at prediction time.',14.1,muted)
rect(36,176,550,364,paper,line)
rect(602,176,562,364,paper,line)
label(59,209,'1    Change the older input',16.5,ink,True)
label(59,247,'The ordinary short context stays fixed.',13.6,muted)
label(627,209,'2    How much does each head read?',16.3,ink,True)
label(627,247,'Attention to the older bank in the final layer',13.4,muted)

def pill(x,y,t,c):
    rect(x,y,39,37,c,'none',6)
    if t:label(x+19.5,y+19,t,12.5,paper,True,'center')
palette=['#416e8c','#238477','#9a5f2e','#565aa2']
for j,(name,items) in enumerate([('Original',[0,1,2,3]),('Shuffled',[2,3,1,0]),('Removed',[])]):
    y0=292+j*60
    label(58,y0+18,name,13.4,ink,True)
    for i in range(4):
        x=188+i*43
        if items:pill(x,y0,'ABCD'[items[i]],palette[items[i]])
        else:
            pill(x,y0,'','#e8eef1')
            rule(x+8,y0+28,x+30,y0+9,'#90a3ac',1.7)
    label(375,y0+18,'+',14,muted,True,'center')
    rect(396,y0,167,37,'#eaf0f4','none',7)
    label(480,y0+18,'Short context',12.8,ink,True,'center')
label(58,485,'Letters stand for tokens of the same byte width.',12.7,muted)
label(58,514,'Removal blocks the read with the input intact.',12.7,muted)
stats=[(titles[j],d['panels'][r]['32']['arms']['half_real_real']['heads']) for j,r in enumerate(roles)]
stats.insert(0,('Web start',d['panels']['diagnostic']['0']['arms']['half_real_real']['heads']))
top=max(max(x) for _,x in stats)
cm=LinearSegmentedColormap.from_list('attention',['#f3f6f6','#dbeae9','#8fc7bd','#187d73','#12574d'])
for i in range(6):label(777+64.1*i,287,f'H{i+1}',12.2,muted,True,'center')
for j,(name,heads) in enumerate(stats):
    yy=318+j*44
    label(623,yy,name,12.8,ink,True)
    for i,v in enumerate(heads):
        xx=777+64.1*i
        rect(xx-30,yy-20,60,39,cm(v/top),'none',5)
        label(xx,yy,f'{v*100:.1f}',12.6,ink if v/top<.68 else paper,True,'center')
label(623,506,'Mean percent of attention per head, on original text.',12.5,muted)

rect(36,558,1128,416,paper,line)
label(58,597,'3    Which comparison changes the prediction?',17.2,ink,True)
label(58,636,'Log-loss gain in millinats per target. Positive favors the first condition. Each column has its own scale.',13.7,muted)
for x in (409,783):rule(x,676,x,950,line)
for j,(k,c,headline,sub) in enumerate([
  ('half_order',mem,'Original vs shuffled','Value of order'),
  ('half_access',selfc,'Original vs removed','Value of access'),
  ('T_real_real','#95492c','Blend vs self','Teacher choice with access')]):
    x0=55+374*j
    label(x0,693,headline,14.9,c,True)
    label(x0,725,sub,13,muted)
    values=[d['panels'][r]['32']['contrasts'][k]['loss'] for r in roles]
    lo=min([0.]+[v['interval'][0] for v in values])
    hi=max([0.]+[v['interval'][1] for v in values])
    step=10**np.floor(np.log10(max(hi-lo,.01)/3))
    lower=float(np.floor(lo/step)*step);upper=float(np.ceil(hi/step)*step)
    def px(t):return x0+102+(142 if j==0 else 161)*(t-lower)/(upper-lower)
    rule(px(0),754,px(0),906,'#758994',1.2)
    for i,v in enumerate(values):
        y=777+i*51
        label(x0,y,titles[i],12.8,ink,True)
        a,b=map(px,v['interval'])
        rule(a,y,b,y,c,2,2)
        for t in (a,b):rule(t,y-4,t,y+4,c,1.6,2)
        marker(px(v['gain']),y,c,'o',10)
        value=f"{v['gain']:+.4f}".replace('-','−') if j==0 else fmt(v['gain'])
        label(x0+340,y,value,13.1,ink,True,'right')
    rule(px(lower),907,px(upper),907,line)
    for t in (lower,upper):
        label(px(t),930,('%g'%t).replace('-','−'),11.9,muted,False,'center')
    if lower<0<upper and min(px(0)-px(lower),px(upper)-px(0))>45:label(px(0),930,'0',11.9,muted,False,'center')
label(44,1008,'The first two comparisons use the same trained weights. The third changes the training target.',13.5,muted)
label(44,1041,'Paired 95% intervals resample 64 web hosts, 44 APNIC dates or 31 DataCite dates. These panels were seen before.',12.4,muted)
fig.savefig(ROOT/'real-access.png',dpi=180,facecolor=fig.get_facecolor())
plt.close(fig)
