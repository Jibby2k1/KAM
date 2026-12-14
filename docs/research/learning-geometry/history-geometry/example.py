"""Synthetic two-coordinate counterexample. No experimental inputs."""
from pathlib import Path
from fractions import Fraction as F
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
lam=F(1,200)
Q=(9+lam)/(10+2*lam)
G=F(1,2)
def cost(x,a,b):return a*x*x+b*(1-x)**2
def c(x):return cost(x,1,9)
def h(x):return cost(x,9,1)
def A(x):return c(x)+lam*cost(x,1,1)
assert A(G)-A(Q)==(10+2*lam)*(G-Q)**2
assert c(G)-c(Q)==(10+4*lam)*(G-Q)**2
assert c(Q)<c(G) and h(G)<h(Q)
with (root/'example.csv').open('w') as f:
 out=csv.writer(f)
 out.writerow('vector first second fitted ridge shifted'.split())
 for name,v in [('G',G),('Q',Q)]:
  out.writerow([name,*map(float,[v,1-v,c(v),A(v),h(v)])])
Q,G=float(Q),float(G)
ink='#112c40';green='#087568';red='#b45132';blue='#4463a2';pale='#e4e9ea'
plt.rcParams.update({'font.size':11,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.edgecolor':pale})
fig,(a,b)=plt.subplots(1,2,figsize=(11.2,5.7),gridspec_kw={'width_ratios':[1,1.16]})
fig.subplots_adjust(left=.085,right=.97,wspace=.29,top=.73,bottom=.19)
fig.text(.064,.91,'Same log-odds slope, different cost',fontsize=21,weight='bold')
fig.text(.064,.835,'Every point on the dashed line changes mean log odds at unit rate. Only the cost of moving changes on the right.',fontsize=11.3)
for ax in (a,b):
 ax.spines[['top','right']].set_visible(False)
 ax.tick_params(length=0,pad=6)
 ax.grid(True,color=pale,lw=.65)
 ax.set_axisbelow(True)
a.set_title('1    Fit the direction',loc='left',fontsize=13,weight='bold',pad=12)
a.set(xlim=(-.05,1.08),ylim=(-.08,.87),xlabel='First coordinate',ylabel='Second coordinate')
a.set_aspect('equal',adjustable='box')
t=np.linspace(-.2,1.8,480)
for k in [float(A(Q)),1.7,2.5,4.2,6]:
 a.plot(np.sqrt(k/(1+float(lam)))*np.cos(t),np.sqrt(k/(9+float(lam)))*np.sin(t),color=green,alpha=1 if k<1 else .27,lw=2.4 if k<1 else 1.2)
a.plot([0,1.1],[1,-.1],color=ink,lw=1.5,ls='--')
for x,color in [(G,blue),(Q,green)]:
 a.annotate('',(x,1-x),(0,0),arrowprops={'arrowstyle':'->','color':color,'lw':2})
 a.scatter(x,1-x,color=color,s=74,zorder=4,edgecolor='white')
a.text(.54,.55,'G   Shortest step',color=blue,weight='bold')
a.text(.45,-.045,'Q   Lowest cost',color=green,weight='bold')
a.text(.62,.815,'Equal-cost curves',color=green,fontsize=10)
b.set_title('2    Change the data geometry',loc='left',fontsize=13,weight='bold',pad=12)
x=np.linspace(0,1,250)
b.set(xlim=(0,1),ylim=(0,9.6),xlabel='First coordinate along the dashed line',ylabel='Within-group energy')
b.plot(x,c(x),color=green,lw=2.6);b.plot(x,h(x),color=red,lw=2.6)
b.plot([Q,Q],[c(Q),h(Q)],ls=':',lw=1.7,color=ink)
for v,y,col in [(G,c(G),blue),(Q,c(Q),green),(Q,h(Q),red)]:
 b.scatter(v,y,s=78,color=col,zorder=5,edgecolor='white')
b.text(.415,.82,'G   2.50',color=blue,weight='bold')
b.text(.55,7.65,f'Q   {h(Q):.2f} shifted',color=red,weight='bold')
b.text(.61,.26,f'Q   {c(Q):.2f} fit',color=green,weight='bold')
fig.text(.063,.042,'Illustration only. Fitting costs are 1 and 9. Swapping those costs reverses the ranking while the response stays fixed.',fontsize=10,color='#496376')
for name,dpi in [('example.png',180),('preview.png',82)]:fig.savefig(root/name,dpi=dpi)
