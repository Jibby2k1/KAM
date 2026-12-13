"""Descriptive paired summaries after all registered checks."""
import csv
import numpy as np
from replay import gate,read,path,steps
import matplotlib.pyplot as plt
gate()
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
records=[];shifts=[]
for i in range(96):
 for local in (True,False):
  common=dict(context='local' if local else 'full',width=(192,384)[i//48],arch=('dot','radial')[i%48//24],seed=50111+i%6,order=i%24//6)
  for rule in ('ss','cc'):
   with read(path(i,rule,local)) as z:
    for j,t in enumerate(steps):
     for layer in (0,1):
      summary=z[f'geometry{t}'][layer].mean(0)
      records.append(dict(**common,training=rule,step=t,layer=layer+1,negative=summary[0],negative_mass=summary[1],distance=summary[2],self_share=summary[4],coefficient=np.tanh(z['scales'][j].reshape(2,3)[layer]).mean(),cal_native=z[f'score{t}'][:,1].mean()))
    if rule=='ss':
     a=z['sensitivity']
     assert (a[:,3]+a[:,6]<=a[:,7]/4+1e-9).all()
     assert (a[:,3]<=a[:,7]/8+1e-9).all()
     span,absolute,change,kl,flip,orig,reverse,square=a.mean(0)
     shifts.append(dict(**common,flip=flip,mean_absolute=absolute,loss_saving=-change,centered_from_identity=kl-change,forward_KL=kl,reverse_KL=reverse,mean_quadratic_ceiling=square/8))
save('geometry',records);save('edits',shifts)
tests=list(csv.DictReader(open('tests.csv')))
fig,axes=plt.subplots(1,3,figsize=(13.6,5.0))
ink='#15374c'
fig.subplots_adjust(left=.113,right=.976,bottom=.23,top=.71,wspace=.26)
fig.text(.035,.89,'Does subtraction help when every earlier token is available?',color=ink,weight='bold',size=19)
fig.text(.035,.81,'Training effect at fixed nonnegative inference   /   Millinats saved per target   /   Adjusted intervals',color=ink,size=11)
for col,(ax,label,title) in enumerate(zip(axes,['clamp','plain','interaction'],['Over clamped training','Over plain full attention','Change from short window'])):
 ax.axvline(0,color=ink,lw=1,ls='--')
 for h,(w,arch) in enumerate([(384,'radial'),(384,'dot'),(192,'radial'),(192,'dot')]):
  row=next(r for r in tests if r['metric']=='cal' and r['contrast']==f'{w}-{arch}-{label}')
  x,l,u=[1000*float(row[k]) for k in ['estimate','lo','hi']]
  c='#166da1' if arch=='dot' else '#ba4c13'
  ax.hlines(h,l,u,color=c,lw=2);ax.plot(x,h,'o' if arch=='dot' else 'D',color=c)
  ax.text(x,h+.21,f'{x:+.2f}',ha='center',color=c,weight='bold')
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6);ax.margins(x=.14)
 ax.set_ylim(-.4,3.63);ax.set_yticks(range(4),['Radial · 384','Dot · 384','Radial · 192','Dot · 192'] if col==0 else [])
 ax.set_title(title,color=ink,weight='bold',pad=13)
fig.text(.035,.055,'Right panel subtracts the original three-position saving from the first panel. Negative means less benefit with the full prefix. Axes differ.',color=ink,size=10)
fig.savefig('prefix.png',dpi=175)
for mask in ('local','full'):
 for w in (192,384):
  for arch in ('dot','radial'):
   def use(r):return r['width']==w and r['arch']==arch and r['context']==mask
   print(mask,w,arch,'negative self fraction by layer',*[round(np.mean([v['negative'] for v in records if use(v) and v['training']=='ss' and v['step']==2048 and v['layer']==k]),4) for k in [1,2]],'fixed-temperature saving',round(np.mean([s['loss_saving'] for s in shifts if use(s)]),6))
