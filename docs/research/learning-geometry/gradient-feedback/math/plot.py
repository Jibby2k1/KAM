"""One-dimensional AdamW example. Run from this directory with matplotlib."""
from math import sqrt, isclose
import matplotlib.pyplot as plt

b,c,wd,eps,lr=.9,.95,.01,1e-8,.2
q=1-wd*lr
origin=128
def nxt(state,t,override=None):
    w,m,v=state
    g=min(1,max(-1,w))
    m=b*m+(1-b)*g
    v=c*v+(1-c)*g*g
    a=lr/((1-b**t)*(sqrt(v/(1-c**t))+eps)) if override is None else override
    return (q*w-a*m,m,v),g,a

def check(x,y):
    assert isclose(x,y,abs_tol=5e-13,rel_tol=5e-13), (x,y)
p=(.5,0,.1)
x=z=(.5,.3,.1)
H=.3
F=T=G=D=0.
series=[(0,)*5]
impulses=[]
for i in range(1,13):
    p,u,a=nxt(p,origin+i)
    x,g,A=nxt(x,origin+i)
    z,_,_=nxt(z,origin+i,a)
    H=b*H
    F=b*F+(1-b)*(g-u)
    T=q*T-a*H
    G=q*G-a*F
    D=q*D-(A-a)*x[1]
    check(H+F,x[1]-p[1])
    check(T+G+D,x[0]-p[0])
    impulses.append((-a*H,-a*F,-(A-a)*x[1]))
    for col,y in enumerate((T,G,D)):
        check(sum(v[col]*q**j for j,v in enumerate(reversed(impulses))),y)
    if i==1:
        check(z[0],x[0]);check(p[0]+T,x[0])
    series.append((T,G,D,x[0]-p[0],z[0]-p[0]))
    print(i,*(round(v,5) for v in series[-1]))
navy,sea,amber,purple,muted='#1E3149','#007768','#B74420','#7251B0','#52667D'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':navy,
                     'xtick.color':muted,'ytick.color':muted,'font.size':11})
fig=plt.figure(figsize=(12,5.7),facecolor='#FBFAF7')
fig.text(.055,.91,'Same starting weight, different optimizer memory',fontsize=20,weight='bold')
fig.text(.055,.842,'One-dimensional quadratic loss    /    matched starting position 0.5    /    initial gradient-average gap 0.3',fontsize=12,color=muted)
a,bx=fig.add_axes([.08,.235,.385,.46]),fig.add_axes([.565,.235,.385,.46])
for ax,title in ((a,'A   Accounting along the observed path'),(bx,'B   Interventions that change the path')):
    ax.set_title(title,loc='left',fontweight='bold',pad=13,fontsize=12)
    ax.set_facecolor('#FBFAF7')
    ax.set_xlabel('Updates after matching the weights')
    ax.set_xticks([0,2,4,6,8,10,12])
    ax.set_ylabel('Weight gap vs control')
    ax.set_xlim(0,12)
    ax.axhline(0,color=muted,alpha=.5,lw=.8)
    for side in ax.spines.values():side.set_visible(False)
    ax.grid(axis='y',color='#DEE5E8',linewidth=.6)
cols=list(zip(*series))
for ax,items in [(a,[(0,sea,'T  Inherited'),(1,amber,'G  Gradient'),(2,purple,'D  Scale'),(3,navy,'Sum')]),
                 (bx,[(0,sea,'Passive replay'),(4,purple,'Live clamp'),(3,navy,'Unrestricted')])]:
    for j,color,label in items:
        ax.plot(cols[j],color=color,label=label,lw=2.3,ls='--' if j==4 else '-',marker='o' if j==3 else None,ms=4)
    ax.legend(ncol=len(items),fontsize=9.5,frameon=False,bbox_to_anchor=(.5,-.25),loc='upper center',
              handlelength=1.6,columnspacing=1.25,handletextpad=.4)
fig.savefig('transport.png',dpi=170)
