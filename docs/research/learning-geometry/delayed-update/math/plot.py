"""Exact scalar examples for the optimizer state comparison in Delay.lean."""
import matplotlib.pyplot as plt
from fractions import Fraction as F

navy, sea, amber, muted = '#1E3149', '#007768', '#B74420', '#52667D'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':navy,
                     'xtick.color':muted,'ytick.color':muted,'font.size':11})
fig=plt.figure(figsize=(12,5.7),facecolor='#FBFAF7')
fig.text(.06,.905,'Equal weights today can take different paths tomorrow',fontsize=20,weight='bold')
fig.text(.06,.84,'Scalar example   /   gradient average decay β = 0.9   /   effective step = 1   /   initial moment difference = 1',fontsize=12,color=muted)
left=fig.add_axes([.085,.23,.363,.48])
right=fig.add_axes([.57,.23,.39,.48])
b=F(9,10)
def path(q,steps):
    w=F(0)
    m=b
    yield w
    for n in range(steps):
        m=b*m
        w=q*w-m
        exact=-b*b*(q**(n+1)-b**(n+1))/(q-b)
        assert w==exact
        yield w
for ax in [left,right]:
    ax.set_facecolor('none')
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#9EACBA')
    ax.grid(axis='y',c='#D6DEE4',lw=.75)
    ax.tick_params(axis='y',length=0)
    ax.set_xlabel('Updates after the match')
left.set_title('The same starting weight',fontsize=14,loc='left',weight='bold',pad=14)
left.set_ylabel('Weight')
left.plot(range(5),list(path(1,4)),color=sea,lw=2.5,marker='o',zorder=4)
left.plot(range(5),[0]*5,color=amber,lw=2,marker='o',zorder=3)
left.scatter([0],[0],s=105,color='white',edgecolors=navy,lw=2,zorder=5)
left.annotate('Position edit only',xy=(1.85,0.18),color=amber,weight='bold')
left.annotate('Moment edit',xy=(2.53,-3.13),color=sea,weight='bold')
left.annotate('',xy=(1,0),xytext=(1,-.81),arrowprops=dict(arrowstyle='<->',lw=1.2,color=navy))
left.text(1.1,-.55,'gap 0.81')
left.set(xticks=range(5),xlim=(-.17,4.2),ylim=(-3.28,.56),yticks=[-3,-2,-1,0])
right.set_title('What remains of the gap?',fontsize=14,loc='left',weight='bold',pad=14)
right.set_ylabel('Absolute weight difference')
for q,col in [(F(94,100),sea),(1,amber)]:
    right.plot(range(111),[-float(w) for w in path(q,110)],color=col,lw=2.6)
right.axhline(8.1,color=amber,lw=.9,ls='--',alpha=.7)
right.text(49,6.93,'No decay  →  8.1',color=amber,weight='bold')
right.text(42,2.08,'6% decay per step  →  0',color=sea,weight='bold')
right.set(xlim=(0,110),ylim=(-.15,8.7),xticks=[0,25,50,75,100],yticks=[0,2,4,6,8])
fig.text(.06,.058,'Exact example with zero future gradients. The decay rate is exaggerated for visibility. These curves are analytic.',color=muted)
fig.savefig('delay.png',dpi=170)
