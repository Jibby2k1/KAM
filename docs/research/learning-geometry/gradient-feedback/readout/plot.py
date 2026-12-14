"""Simple two-token readouts and a deterministic lag-five AdamW check."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
rng=np.random.default_rng(96431)
for _ in range(500):
    n=int(rng.integers(1,256))
    m4,h,g,w=rng.normal(size=(4,n))
    v=np.exp(rng.normal(size=n))
    t=int(rng.choice([133,261,389]))
    b,c,lr=.9,.95,.001
    v5=c*v+(1-c)*g**2
    a=lr/((1-b**t)*(np.sqrt(v5/(1-c**t))+1e-8))
    m5=b*m4+(1-b)*g
    f5=b*(m4-b**4*h)+(1-b)*g
    u=-a*m5
    f=-a*f5
    k=np.linalg.norm(f)/np.linalg.norm(u)
    l=-a*(k*m5)
    s=-lr*.01*w
    close=np.testing.assert_allclose
    close(f-u,a*b**5*h,atol=1e-14,rtol=1e-12)
    close(np.linalg.norm(l),np.linalg.norm(f),atol=1e-14,rtol=1e-12)
    close(np.linalg.norm(f+s)**2-np.linalg.norm(l+s)**2,2*s@(f-l),atol=1e-14,rtol=1e-12)
print('500 lag-five equal-length and weight decay checks passed')
T,G=np.array([21.,0]),np.array([-16.,12])
C=T+G
L=C*np.linalg.norm(G)/np.linalg.norm(C)
print('cosine', T@G/np.linalg.norm(T)/np.linalg.norm(G))
navy,sea,orange,gray='#20374E','#007869','#B7471F','#6A7D91'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':navy,'xtick.color':gray,'ytick.color':gray,'font.size':11})
fig=plt.figure(figsize=(11.5,5.8),facecolor='#FCFAF6')
fig.text(.05,.91,'The same angle can favor either prediction',weight='bold',fontsize=21)
fig.text(.05,.846,'Two coordinates   /   cosine of T and G = −0.8   /   both candidate steps have length 20',fontsize=12,color=gray)
ax=fig.add_axes([.06,.16,.42,.57])
ax.set_aspect('equal')
ax.set_xlim(-23,25)
ax.set_ylim(-6,26)
ax.axis('off')
ax.add_patch(Circle((0,0),20,fill=False,edgecolor='#BBC5CF',lw=1.3,linestyle='--'))
def arrow(p,q,color,lw=2.5):
    ax.annotate('',xy=q,xytext=p,arrowprops=dict(arrowstyle='-|>',lw=lw,color=color,shrinkA=0,shrinkB=0))
arrow((0,0),T,gray,1.6)
arrow((0,0),G,orange)
arrow((0,0),L,sea)
arrow((0,0),C,navy,1.6)
ax.plot(*C,'o',ms=6,color=navy)
ax.text(*[15,-2.7],'T  carry',ha='center',color=gray)
ax.text(-15.2,14.2,'G  expired',ha='center',color=orange,weight='bold',backgroundcolor='#FCFAF6')
ax.text(8.3,21.6,'L  matched',ha='center',color=sea,weight='bold')
ax.text(6.7,11,'C = T + G',ha='left',color=navy)
ax.text(0,-2.6,'Origin',ha='center',color=gray)
bx=fig.add_axes([.565,.22,.395,.49],facecolor='#FCFAF6')
for i,(v,col,label) in enumerate([(G,orange,'Expired'),(L,sea,'Matched')]):
    vals=np.logaddexp(0,np.array([-1,1])*v[0]/16)
    print(label,vals)
    bars=bx.bar(np.arange(2)+.18*(2*i-1),vals,width=.32,color=col,label=label)
    bx.bar_label(bars,fmt='%.3f',padding=3,color=navy)
bx.set(ylim=(0,1.54),xticks=[0,1],xticklabels=['Target score  x / 16','Target score  −x / 16'],ylabel='Negative log likelihood (nats)')
bx.spines[['left','right','top']].set_visible(False)
bx.spines['bottom'].set_color(gray)
bx.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2,frameon=False)
fig.text(.05,.065,'Illustration with two tokens. The other score is zero. Lower loss is better.',color=gray)
fig.savefig('readouts.png',dpi=175)
