"""Build the student-transfer figure with Matplotlib and the neighboring JSON."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from decoder_teacher_analysis import recheck

ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/'DECODER_TEACHER_RESULTS.json').read_text())
recheck(d)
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
def name(k):return 'Self-distillation' if k=='self' else 'Memory mixture'
def v(r,key):return d['panels'][r]['128']['contrasts'][key+'_vs_native']
label(44,39,'KAM    /    LEARNING FROM MEMORY',13.1,mem,True)
label(1156,39,'3 seeds    ·    128 updates    ·    121,491 training targets',13,muted,False,'right')
label(42,91,'The stronger predictor taught less',29.4,ink,True)
label(44,140,'The memory teacher predicted the training text better. Its students trailed self-distillation on all three panels.',14.1,muted)
rect(36,180,388,321,paper,line)
rect(440,180,724,321,paper,line)
label(58,215,'1    Teacher predictions',16.2,ink,True)
label(58,252,'Training perplexity, lower is better',12.9,muted)
for j,(k,c) in enumerate([('self',selfc),('half',mem)]):
    v0=d['teachers'][k]['ppl']; y=309+95*j
    label(60,y,name(k),14,c,True)
    label(397,y,f'{v0:.2f}',16.5,c,True,'right')
    rule(62,y+29,394,y+29,'#e7edef',12)
    rule(62,y+29,62+332*v0/45,y+29,c,12)
label(58,473,'Same text, frozen teachers',13,muted)
label(462,215,'2    Student gains over ordinary training',16.2,ink,True)
label(462,252,'No memory at evaluation. Further right means lower log loss.',13,muted)
def xx(z):return 590+43*z
for z in (0,2,4,6,8,10):
    rule(xx(z),277,xx(z),448,line)
    label(xx(z),468,str(z),11.8,muted,False,'center')
marker(1044,285,selfc,'o',10)
label(1060,285,'Self',12.1,selfc,True)
marker(1044,313,mem,'D',9)
label(1060,313,'Memory',11.6,mem,True)
for j,r in enumerate(roles):
    y=305+57*j
    label(462,y,titles[j],13.4,ink,True)
    for k,c,dy,shape in [('self',selfc,-9,'o'),('half',mem,9,'D')]:
        t=v(r,k)
        l,h=map(xx,t['interval'])
        rule(l,y+dy,h,y+dy,c,2.4,2)
        for end in (l,h):rule(end,y+dy-3.5,end,y+dy+3.5,c,1.3)
        marker(xx(t['gain']),y+dy,c,shape,9)
label(1143,468,'millinats',10.7,muted,False,'right')
rect(36,519,1128,400,paper,line)
label(58,557,'3    Where the memory student lost ground',17.4,ink,True)
label(58,596,'Switching from self-distillation to the memory mixture changed two parts of the same prediction.',13.8,muted)
marker(64,647,neg,'s',11)
label(83,647,'Choosing the token within its group',13.4,neg,True)
marker(545,647,mem,'s',11)
label(563,647,'Predicting the group',13.4,mem,True)
label(986,647,'Total gain  [95% interval]',13.1,ink,True,'center')
zero=539;scale=112
rule(zero,676,zero,851,ink,1.4,2)
rule(806,672,806,850,line)
for j,r in enumerate(roles):
    y=708+58*j
    components=d['paired_decomposition'][r]['half_vs_self']
    u=components['conditional']['gain'];v0=components['event']['gain']
    t=components['loss']
    label(58,y,titles[j],13.5,ink,True)
    ax.barh(y,-u*scale,height=28,left=zero+u*scale,color=neg)
    ax.barh(y,v0*scale,height=28,left=zero,color=mem)
    label(zero+u*scale+12,y,fmt(u),13.5,paper,True)
    label(zero+v0*scale+11,y,fmt(v0),13.5,mem,True)
    label(925,y,fmt(t['gain']),15.6,ink,True,'right')
    l,h=t['interval']
    label(946,y,f'[{fmt(l)}, {fmt(h)}]',13.5,muted)
label(58,881,'The two groups are tokens visible in distant memory and all other tokens. Values are rounded.',13.3,muted)
label(44,950,'Gains in millinats per target. Positive favors the named student. Rows include both memory hits and misses.',13,muted)
label(44,981,'Exploratory 95% intervals resample 64 web hosts, 44 APNIC dates or 31 DataCite dates across the same three seeds.',12.1,muted)
fig.savefig(ROOT/'decoder-teacher.png',dpi=180,facecolor=fig.get_facecolor())
plt.close(fig)
