"""The exact gradient counterexample in Transfer.reversal."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

navy = '#20314B'
blue = '#305FAA'
teal = '#007F78'
rust = '#B95032'
muted = '#5E6D82'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':navy,
                     'xtick.color':muted,'ytick.color':navy,'font.size':11})
fig = plt.figure(figsize=(11,5.6),facecolor='#FAFAF8')
fig.text(.042,.925,'A smaller group error can still reduce the total gain',fontsize=18,weight='bold')
fig.text(.043,.865,'Exact two-coordinate example   /   First-order loss changes only',fontsize=12,color=muted)
ax=fig.add_axes([.035,.15,.4,.58])
ax.set_xlim(-1.35,1.64)
ax.set_ylim(-1.37,1.49)
ax.set_aspect('equal')
ax.axis('off')
ax.axhline(0,color='#D2D9E2',lw=.9)
ax.axvline(0,color=teal,lw=1.5,ls='--')
ax.plot([-1.35,1.37],[1.35,-1.37],color=rust,lw=1.5,ls='--')
ax.plot([0,1],[1,1],color=muted,lw=1,ls=':')
for (x,y),c in [((1,1),blue),((0,1),teal)]:
    ax.add_patch(FancyArrowPatch((0,0),(x,y),color=c,arrowstyle='-|>',mutation_scale=15,lw=2.5))
ax.text(1.03,.96,'Full',weight='bold',color=blue)
ax.text(1.03,.76,'(1, 1)',color=blue)
ax.text(-.1,.9,'Projected',ha='right',color=teal,weight='bold')
ax.text(-.1,.7,'(0, 1)',ha='right',color=teal)
ax.scatter([0],[0],s=25,color=navy,zorder=3)
ax.text(-.12,-.17,'Start',ha='right')
ax.text(-.09,-1.27,'Training',color=teal,ha='right')
ax.text(1.23,-.98,'Held',color=rust)
ax.text(-1.32,1.48,'A    Two different level lines',fontsize=12,weight='bold',va='bottom')
fig.text(.045,.072,'Dashed lines keep each batch’s group loss',fontsize=10,color=muted)
fig.text(.045,.035,'unchanged to first order.',fontsize=10,color=muted)
bx=fig.add_axes([.588,.233,.365,.47],facecolor='none')
fig.text(.475,.746,'B    Held loss saved',weight='bold',fontsize=12)
bx.axvline(0,color=navy,lw=.9)
for dy,vals,c,name in [(.16,[-2,4,2],blue,'Full'),(-.16,[-1,2,1],teal,'Projected')]:
    for j,v in enumerate(vals):
        by=2-j+dy
        bx.barh(by,v,height=.255,color=c,label=name if j==0 else None)
        bx.text(v+.08*(1 if v>0 else -1),by,f'{v:+}',ha='left' if v>0 else 'right',va='center',color=c,weight='bold')
bx.set_xlim(-2.7,4.7)
bx.set_yticks([2,1,0],['New or seen','Which piece','Overall'])
bx.set_xticks([])
bx.tick_params(length=0)
for v in bx.spines.values():v.set_visible(False)
bx.legend(ncols=2,frameon=False,bbox_to_anchor=(.5,-.03),loc='upper center')
fig.text(.475,.072,'Projection saves one unit on the group decision',fontsize=10,color=muted)
fig.text(.475,.035,'and gives up two on the identity of the piece.',fontsize=10,color=muted)
fig.savefig('projection.png',dpi=160)
