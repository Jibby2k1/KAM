from pathlib import Path
import json,math,numpy as np
import matplotlib.pyplot as plt
s=json.loads(Path('scores.json').read_text())
base=np.log(2)
H=-(.25*np.log(.25)+.75*np.log(.75))
L=np.logaddexp(0,-.125)
def margin(t):
 z=t[:,None]*np.array([-1.,1.,3.])
 return np.log(3)*np.array([-2.,2/3,2/3])*(1+z/(2*(1+abs(z))))
v=np.logspace(-3,6,500)
risk=np.logaddexp(0,-margin(v))@np.array([.25,.5,.25])
assert (risk>=H-1e-12).all() and (risk<=H+np.log(3)/(1+v)+1e-12).all()
P=np.logaddexp(0,-v/(8*(1+v)))
assert (P>=L).all()
h=np.array([r['loss'] for r in s['history'].values()])
assert h[:,1].min()>=L and h[:,2].min()>=H
p,t=h[-1,1:3,2,1]
assert np.allclose(p-t,(L-H)+(p-L)-(t-H))
print('floors',L,H,'floor difference',L-H)
print('observed',p.mean(),t.mean(),'observed gap',np.mean(p-t))
print('excess',np.mean(p-L),np.mean(t-H),'gap change',np.mean(p-t)-(L-H))
print('streams with lower temperature loss',sum(t<p))
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.6))
fig.subplots_adjust(left=.085,right=.98,bottom=.22,top=.76,wspace=.35)
ink='#203650';teal='#00766e';rust='#b04b18'
fig.suptitle('The loss gap starts with the model family',x=.03,ha='left',weight='bold',fontsize=18,color=ink)
for y,f,col,label in [(P,L,teal,'Product'),(risk,H,rust,'Temperature')]:
 a.semilogx(v,y,color=col,lw=2.5,label=label)
 a.axhline(f,color=col,ls='--',alpha=.7)
a.set(xlim=(.01,1e4),xlabel='Scale of the constructed example',ylabel='Log loss (nats)')
a.legend(loc='upper right',frameon=False)
a.set_title('Two paths toward the limits',weight='bold',loc='left')
for i,(y,f,col) in enumerate([(p,L,teal),(t,H,rust)]):
 b.hlines(i,f,y.mean(),color=col,lw=2)
 b.scatter(f,i,color=col,s=85,marker='D')
 b.scatter(y,i+np.linspace(-.16,.16,len(y)),s=7,c=ink,alpha=.35)
 b.text(f,i+.25,f'Limit  {f:.4f}',ha='center',color=col)
 b.text(y.mean(),i-.32,f'Fitted  {y.mean():.4f}',ha='center',color=ink)
b.set(yticks=[0,1],yticklabels=['Product','Temperature'],ylim=(1.54,-.54),xlim=(.547,.656),xlabel='Log loss (nats)')
b.set_title('Limits and actual training',weight='bold',loc='left')
for ax in (a,b):ax.spines[['top','right']].set_visible(False)
fig.text(.085,.04,'Left, analytic constructions. Right, 64 paired fits per model with random batches. Three inputs, no held data.',fontsize=10,color=ink)
fig.savefig('entropy.png',dpi=180)
