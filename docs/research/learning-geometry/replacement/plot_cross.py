"""Build the student-transfer figure with Matplotlib and the neighboring JSON."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from cross_analysis import verify

ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/'CROSS.safe.json').read_text())
verify(d)
roles=['diagnostic','apnic','datacite']
titles=['Web','APNIC','DataCite']
W,H=1200,1000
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

violet='#735094';dark='#18334a';soft='#ecf1f4';pale='#e4f4ef';purple='#eee8f4'
label(44,38,'KAM    /    INSIDE THE FINAL READ',13.1,mem,True)
label(1156,38,'3 seeds    ·    12 fixed decoders    ·    2 donors per prefix',13,muted,False,'right')
label(42,91,'What changes when the earlier page changes?',27.4,ink,True)
label(44,141,'Each head can change how much attention it gives the page and what information it takes from that page.',14.0,muted)
rect(36,171,731,465,paper,line)
rect(783,171,381,465,paper,line)
label(60,204,'1    Restore the original page in two steps',17.7,ink,True)
label(60,241,'Web gains relative to using an unrelated page for both parts',13.6,muted)
label(807,204,'2    Average the two orders',15.2,ink,True)
label(807,241,'Each path restores both parts.',13.1,muted)
def effects(r='diagnostic'):return d['panels'][r]['arms']['half_real']['contrasts']
def delta(k,r='diagnostic'):return effects(r)[k]['loss']['gain']
def amount(k,r='diagnostic'):return ('%+.4f'%delta(k,r)).replace('-','−')
def box(x,y,f,s,val,bg):
    rect(x,y,205,108,bg,line,10)
    label(x+102.5,y+22,f,12.8,dark,True,'center')
    label(x+102.5,y+48,s,12.7,muted,False,'center')
    label(x+102.5,y+82,val,17.7,dark,True,'center')
box(72,281,'Donor share','Donor readout','0',soft)
box(515,281,'Original share','Donor readout',amount('allocation_first'),pale)
box(72,498,'Donor share','Original readout',amount('readout_first'),purple)
box(515,498,'Original share','Original readout',amount('total'),'#dde9f5')
def arrow(a,b,c):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=2.1,color=c,shrinkB=0,mutation_scale=14),zorder=3)
for y,key in [(336,'allocation_first'),(552,'allocation_last')]:
    arrow((292,y),(501,y),mem)
    label(396,y-22,'Restore share',12.7,mem,True,'center')
    label(396,y+24,amount(key),14.1,mem,True,'center')
for x0,k in [(85,'readout_first'),(528,'readout_last')]:
    arrow((x0,400),(x0,486),violet)
    label(x0+16,428,'Restore readout',12.5,violet,True)
    label(x0+16,459,amount(k),14.1,violet,True)
for k,col,name,y in [('allocation',mem,'Attention share',302),('readout',violet,'Bank readout',416),('total',ink,'Total',531)]:
    label(807,y,name,14.3,col,True)
    label(1139,y,amount(k),16.9,col,True,'right')
    if k=='total':
        label(807,y+43,'Gain over replacing both parts',13,muted)
    else:
        label(807,y+43,'Mean of the two '+('green' if k=='allocation' else 'purple')+' arrows',12.9,muted)
    if k!='total':rule(807,y+79,1140,y+79,line)
label(807,607,'Units are millinats per target.',12.5,muted)
rect(36,651,1128,273,paper,line)
label(60,687,'3    Which part changed predictions?',17.1,ink,True)
label(1140,687,'A positive change favors the original page.',13.6,muted,False,'right')
for x in (407,787):rule(x,722,x,904,line)
for j,(name,key,c) in enumerate([('Attention share','allocation',mem),('Bank readout','readout',violet),('Total','total',ink)]):
    x0=54+378*j
    label(x0,739,name,14.7,c,True)
    arr=[effects(r)[key]['loss'] for r in roles]
    lower=min([0]+[v['interval'][0] for v in arr]);upper=max([0]+[v['interval'][1] for v in arr])
    spread=max(upper-lower,.001)
    tick=10**np.floor(np.log10(spread/3))
    lower=np.floor(lower/tick)*tick;upper=np.ceil(upper/tick)*tick
    def xp(z):return x0+97+140*(z-lower)/(upper-lower)
    rule(xp(0),760,xp(0),876,'#899ba3',1.25)
    for i,v in enumerate(arr):
        yy=782+39*i
        label(x0,yy,titles[i],12.8,ink,True)
        a,b=map(xp,v['interval'])
        rule(a,yy,b,yy,c,2.3,2)
        for t in (a,b):rule(t,yy-4,t,yy+4,c,1.7,2)
        marker(xp(v['gain']),yy,c,'o',9.5)
        label(x0+337,yy,amount(key,roles[i]),12.7,ink,True,'right')
    rule(xp(lower),877,xp(upper),877,line)
    for t in (lower,upper):
        label(xp(t),897,('%g'%t).replace('-','−'),11.6,muted,False,'center')
    if lower<0<upper and min(xp(0)-xp(lower),xp(upper)-xp(0))>42:label(xp(0),897,'0',11.6,muted,False,'center')
label(44,948,'The main student trained with the memory teacher and original text. Columns use separate scales.',13.2,muted)
label(44,978,'Paired 95% intervals resample 64 web hosts, 44 APNIC dates or 31 DataCite dates. Fits and donors stay fixed.',12.4,muted)
fig.savefig(ROOT/'bank-cross.png',dpi=180,facecolor=fig.get_facecolor())
plt.close(fig)
