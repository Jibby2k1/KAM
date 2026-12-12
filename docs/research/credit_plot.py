"""Exact two-axis distortion illustrated on a three-token constructed example."""
from fractions import Fraction
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
import numpy as np

base=Path(__file__).parent
f=json.loads((base/'CREDIT_FIXTURE.json').read_text())
def vec(k):
    return np.array([float(Fraction(x)) for x in f["example"][k]])
p,e,c=map(vec,['probabilities','event','conditional'])
A=np.vstack([e,c])/np.sqrt(vec('fisher_energy'))[:,None]
D=np.diag(1/p)
np.testing.assert_allclose(A @ D @ A.T,np.eye(2),atol=1e-12)
B=np.array([[2.,2.],[1.,-1.]])/np.sqrt(5.)
M=B@A@D
np.testing.assert_allclose(M@A.T,B,atol=1e-12)
coef=float(Fraction(f["sharp_case"]["cos"]))
np.testing.assert_allclose(B.T@B,[[1.,coef],[coef,1.]])
bound=lambda x:(1+x)/(1-x)
L,U=np.linalg.eigvalsh(B.T@B)
assert abs(U/L-bound(coef))<1e-12

ink,muted,teal,blue,amber,grid='#132e44','#526983','#00796f','#2959a5','#b33d2a','#dfe8ed'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':muted,
                     'text.color':ink,'xtick.color':muted,'ytick.color':muted})
fig=plt.figure(figsize=(14,6),facecolor='white')
def txt(x,y,t,size=11,color=ink,bold=False,**kw):
    fig.text(x,y,t,fontsize=size,color=color,weight='bold' if bold else 'normal',va='center',**kw)
txt(.04,.925,'When can two orthogonal gradients become aligned?',21,ink,True)
txt(.04,.846,'A three-token example   /   One loss predicts membership. The other selects a token inside the observed class.',13,muted)
for x,s in zip([.04,.341,.65],['1    Output geometry','2    Shared parameter map','3    Minimum distortion']):
    txt(x,.738,s,14,ink,True)
txt(.04,.676,'Both directions have unit Fisher length.',11,muted)
txt(.341,.676,'The same map turns a circle into an ellipse.',11,muted)
txt(.65,.676,'Absolute cosine sets a lower bound.',11,muted)
t=np.linspace(0,2*np.pi,601)
circle=np.vstack([np.cos(t),np.sin(t)])
for x,Q in [(.04,np.eye(2)),(.341,B)]:
    ax=fig.add_axes([x,.124,.265,.50])
    ax.set(xlim=(-1.55,1.55),ylim=(-1.27,1.27),aspect='equal')
    ax.axis('off')
    img=Q@circle
    ax.fill(*img,color='#eff5f8')
    ax.plot(*img,color='#a6becd',lw=1.7)
    ax.axvline(0,color='#b8c8d4',lw=1)
    ax.axhline(0,color='#b8c8d4',lw=1)
    for z,color in zip(Q.T,[teal,blue]):
        ax.annotate('',xy=z,xytext=(0,0),arrowprops=dict(arrowstyle='-|>',color=color,lw=3,shrinkA=0,shrinkB=0,mutation_scale=15))
    ang=np.degrees(np.arctan2(Q[1],Q[0]))
    ax.add_patch(Arc((0,0),.64,.64,theta1=min(ang),theta2=max(ang),color=ink,lw=1.6))
    if x<.1:
        ax.text(.33,.33,'90°',ha='center',color=ink,weight='bold')
        ax.text(.63,.13,"Event",ha='center',color=teal,weight='bold')
        ax.text(-.10,.65,"Token",ha='right',color=blue,weight='bold')
    else:
        ax.text(.49,.016,f'{np.degrees(np.arccos(coef)):.1f}°',va='center',color=ink,weight='bold',bbox=dict(facecolor='#eff5f8',edgecolor='none',pad=1))
        ax.text(.68,.68,'Event',ha='center',color=teal,weight='bold')
        ax.text(.68,-.75,'Token',ha='center',color=blue,weight='bold')
    ax.scatter(0,0,c=ink,s=22,zorder=6)
ax=fig.add_axes([.690,.23,.261,.362])
for spine in ax.spines.values(): spine.set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis='y',color=grid,linewidth=1)
ax.set(xlim=(0,.82),ylim=(.6,9.5),xticks=[0,.2,.4,.6,.8],yticks=[1,2,4,6,8,9])
ax.tick_params(length=0,pad=6)
ax.set_xlabel('Absolute cosine',labelpad=7)
ax.set_ylabel('Squared stretch ratio',labelpad=9)
r=np.linspace(0,.8,360)
ax.plot(r,bound(r),color=ink,lw=2.6)
ax.plot([0,coef,coef],[bound(coef),bound(coef),.6],color=amber,ls=(0,(3,3)),lw=1.6)
ax.scatter(coef,bound(coef),s=95,color=amber,edgecolor='white',zorder=4)
ax.text(.03,5.05,'0.60  →  at least 4×',color=amber,weight='bold')
txt(.04,.064,'This example attains the bound. A 4× ratio of squared stretches means a 2× ratio of lengths.',12,muted)
fig.savefig(base/'credit-geometry.png',dpi=150)
