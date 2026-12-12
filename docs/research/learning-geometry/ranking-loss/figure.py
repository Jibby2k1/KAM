import numpy as np
import json,matplotlib.pyplot as plt
from pathlib import Path
root=Path(__file__).parent
d=json.loads((root/'scores.json').read_text())
x=np.arange(-1,2);z=11+30*x
temp=.7*np.log(3)*(2*x-1)*(1+z/(2*(1+abs(z))))*(2*x*x-1)
q=np.ones(3)/16
teal='#00766e';rust='#b04b18';ink='#213653'
fig,(a,b)=plt.subplots(1,2,figsize=(11.5,4.7))
fig.subplots_adjust(left=.08,right=.975,top=.74,bottom=.23,wspace=.34)
fig.suptitle('Three correct rankings can cost more than two',fontsize=19,weight='bold',color=ink,x=.025,ha='left')
for j,(m,label,c) in enumerate([(q,'Product',teal),(temp,'Temperature',rust)]):
 p=1/(1+np.exp(-m))
 v=x+.34*(j-.5)
 a.bar(v,100*p,.30,color=c)
 for xx,yy in zip(v,p):a.text(xx,100*yy+2.5,f'{yy:.0%}',ha='center',fontsize=10,color=c)
a.axhline(50,ls='--',color=ink,lw=1)
a.set(xticks=x,xticklabels=['Left · 25%','Middle · 50%','Right · 25%'],ylim=(0,94),ylabel='Probability of the correct key (%)')
a.set_title('Two explicit examples',loc='left',weight='bold')
for j,(i,c) in enumerate([(1,teal),(2,rust)]):
 loss=np.array([np.mean(v['loss'][i][2][1]) for v in d['history'].values()])
 b.plot(range(len(loss)),loss,'o-',color=c,lw=2.6,ms=5)
 b.text(7.15,loss[-1],f'{loss[-1]:.3f}',va='center',color=c)
floor=np.logaddexp(0,-1/8)
b.axhline(floor,color=ink,lw=1,ls='--')
b.text(.1,floor-.009,'Product lower bound  0.633',color=ink,fontsize=10)
b.set(xticks=range(8),xticklabels=d['history'],xlim=(-.2,8.5),ylim=(.58,.707),ylabel='Mean log loss (nats)',xlabel='Updates at sampled checkpoints')
b.set_title('Training with random batches',loc='left',weight='bold')
for ax in [a,b]:
 ax.spines[['top','right']].set_visible(False)
 ax.tick_params(length=2)
 ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True)
fig.text(.08,.065,'■  Bounded product',color=teal,weight='bold')
fig.text(.27,.065,'■  Temperature',color=rust,weight='bold')
fig.text(.56,.065,'64 paired runs on the same three examples',color=ink)
fig.savefig(root/'access.png',dpi=175)
