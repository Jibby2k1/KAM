import csv
from replay import *
def save(k,d):
 with open(k+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(d[0]))
  w.writeheader();w.writerows(d)
curve=[];geo=[];timing=[];info=[]
for i in range(24):
 for j,name in enumerate(names(i)):
  with read(Path('receipts')/name) as z:
   key=dict(width=(192,384)[j//6],arch=('dot','radial')[j%2],fit=('local','SS','CC')[j%6//2],seed=50111+i%6,order=i//6)
   timing.append(dict(**key,parameters=int(z['count']),fit_seconds=float(z['fit_seconds']),all_seconds=float(z['all_seconds'])))
   for k,t in enumerate(steps):
    q=z[f'score{t}']
    curve.append(dict(**key,step=t,train=float(z['rows'][max(0,t-32):max(1,t),0].mean()),dev=z[f'dev{t}'][2],cal=q[:,1].mean(),logrank=q[:,3].mean()))
    if j%6<2:continue
    for l in range(2):
     a=z[f'geometry{t}'][l].mean(0)
     g=z['grads'][steps[k-1]:t,3*l:3*l+3].astype(float)
     geo.append(dict(**key,step=t,layer=l+1,coefficient=np.tanh(z['scales'][k].reshape(2,3)[l]).mean(),negative_before_clamp=a[0],mass=a[1],distance=a[2],self_share=a[4],coherence=float(np.mean(abs(g.sum(0))/np.maximum(1e-20,abs(g).sum(0)))) if k else '',cka_initial=(z['gram0'][l]*z[f'gram{t}'][l]).sum()))
   if j%6 in (2,3):
    span,absolute,change,kl,flip,orig,reverse,square=z['sensitivity'].mean(0)
    info.append(dict(**key,span=span,absolute=absolute,change=change,kl=kl,flip=flip,recalibrated=z['alt'][:,1].mean()-orig,reverse=reverse,mean_square_range=square))
for name,rows in [('curve',curve),('geometry',geo),('timing',timing),('information',info)]:save(name,rows)
for w in (192,384):
 print('Width',w,'seconds',round(sum(v['all_seconds'] for v in timing if v['width']==w),2))
 for arch in ['dot','radial']:
  def keep(r):return r['width']==w and r['arch']==arch and r['fit']=='SS'
  print(arch, 'span absolute change kl flip recal reverse square',*[round(float(np.mean([v[k] for v in info if keep(v)])),6) for k in list(info[0])[5:]])
  print('negative shares',*[round(float(np.mean([v['negative_before_clamp'] for v in geo if keep(v) and v['step']==2048 and v['layer']==l])),5) for l in (1,2)])
