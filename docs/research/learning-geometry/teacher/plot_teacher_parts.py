"""Build the student-transfer figure with Matplotlib and the neighboring JSON."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from teacher_parts_analysis import recheck

ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/'PARTS.safe.json').read_text())
recheck(d)
roles=['diagnostic','apnic','datacite']
titles=['Web','APNIC','DataCite']
W,H=1200,974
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

col={'membership':'#007967','within':'#3453a1','half':'#9a4b1d'}
shape={'membership':'o','within':'D','half':'s'}
title={'membership':'Group only','within':'Token only','half':'Both'}
def gains(k,r='diagnostic'):
    return d['panels'][r]['32']['contrasts'][k+'_vs_self']
label(44,38,'KAM    /    LEARNING FROM MEMORY',13.1,mem,True)
label(1156,38,'3 seeds    ·    32 updates    ·    31,081 training targets',13,muted,False,'right')
label(42,91,'Better group predictions, higher token loss',28.5,ink,True)
label(44,143,'We changed what the teacher told the student about memory. Each student then predicted on its own.',14.6,muted)
rect(36,176,556,605,paper,line)
rect(608,176,556,605,paper,line)
label(58,212,'1    Two parts of web log loss',16.6,ink,True)
label(58,248,'Above the diagonal, the two gains sum to a win.',13.0,muted)
label(632,212,'2    Total gain over self-distillation',16.6,ink,True)
label(632,248,'Dots show the mean. Lines show 95% intervals.',13.0,muted)

# Give both component axes the same geometric scale.
x0=119; y0=305; unit=45; xlo=-4.4; xhi=5; ylo=-5.35; yhi=3.95
def x(v): return x0+unit*(v-xlo)
def y(v): return y0+unit*(yhi-v)
ax.fill([x(xlo),x(xhi),x(xhi),x(xlo)],[y(ylo),y(ylo),y(yhi),y(yhi)],color='#fff7ee',lw=0,zorder=.1)
ax.fill([x(-yhi),x(xhi),x(xhi)],[y(yhi),y(-xhi),y(yhi)],color='#e9f6f4',lw=0,zorder=.2)
for z in (-4,-2,0,2,4):
    rule(x(z),y(ylo),x(z),y(yhi),'#aabac2' if z==0 else line,1.15 if z==0 else .85)
    label(x(z),y(ylo)+18,str(z).replace('-','−'),12,muted,False,'center')
for z in (-4,-2,0,2):
    rule(x(xlo),y(z),x(xhi),y(z),'#aabac2' if z==0 else line,1.15 if z==0 else .85)
    label(x(xlo)-13,y(z),str(z).replace('-','−'),12,muted,False,'right')
rule(x(-yhi),y(yhi),x(xhi),y(-xhi),'#627f86',1.55,1)
label((x(xhi)+x(xlo))/2,766,'Group gain  →',13.7,ink,True,'center')
label(59,511,'Within-group gain  →',13.7,ink,True,'center').set_rotation(90)
label(x(4.6),y(3.34),'Better overall',12.4,'#276358',True,'right')
label(x(-4.1),y(-4.75),'Worse overall',12.4,'#97481b',True)
label(x(.27),y(.65),'Self',12.5,ink,True)
for k,(tx,ty,align) in {'membership':(2.18,-4.48,'right'),'within':(-4.20,.65,'left'),'half':(-.36,-2.23,'right')}.items():
    p=gains(k)
    a,b=p['event']['gain'],p['conditional']['gain']
    ax.annotate('',xy=(x(a),y(b)),xytext=(x(0),y(0)),arrowprops=dict(arrowstyle='-|>',lw=2.3,color=col[k],shrinkB=6,mutation_scale=14),zorder=3)
    marker(x(a),y(b),col[k],shape[k],11.8)
    label(x(tx),y(ty),title[k],13.6,col[k],True,align)
marker(x(0),y(0),ink,'o',9)

def axis(t):return 994+56*t
for z in (-3,-2,-1,0,1):
    rule(axis(z),280,axis(z),700,'#718690' if z==0 else line,1.4 if z==0 else .85)
    label(axis(z),720,str(z).replace('-','−'),12,muted,False,'center')
for j,r in enumerate(roles):
    yf=290+145*j
    label(632,yf,titles[j],14,ink,True)
    for i,k in enumerate(('membership','within','half')):
        v=gains(k,r)['loss']
        pt=yf+34+i*36
        label(632,pt,title[k],13.2,col[k],True)
        l,h=map(axis,v['interval'])
        rule(l,pt,h,pt,col[k],2.2,2)
        for z in (l,h):rule(z,pt-4,z,pt+4,col[k],1.5)
        marker(axis(v['gain']),pt,col[k],shape[k],10.6)
        label(1140,pt,fmt(v['gain']),14.2,ink,True,'right')
label(894,758,'Gains in millinats per target  →',13.2,ink,True,'center')

rect(36,798,1128,93,'#e9eff3')
v=gains('membership')
label(58,825,'Web, group only',14.1,ink,True)
label(58,864,'Does the next token appear in distant memory?',13,muted)
for x1,key,title1 in [(633,'event','Group'),(859,'conditional','Within group'),(1057,'loss','Total')]:
    label(x1,824,title1,12.8,muted,False,'center')
    label(x1,862,f"{v[key]['gain']:+.4f}".replace('-','−'),16.7,ink,True,'center')
label(741,862,'+',17,muted,True,'center')
label(959,862,'=',17,muted,True,'center')
label(44,918,'Group only changes the probability of a memory hit. Token only changes probabilities within each group.',13.4,muted)
label(44,949,'Exploratory paired intervals resample 64 web hosts, 44 APNIC dates or 31 DataCite dates, conditional on three fits.',12.5,muted)
fig.savefig(ROOT/'teacher-parts.png',dpi=180,facecolor=fig.get_facecolor())
plt.close(fig)
