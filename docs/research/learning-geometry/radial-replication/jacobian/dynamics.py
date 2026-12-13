from replay import *
import csv
def write(n,rows):
 with open(n+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
geometry=[];curve=[]
for i in range(24):
 for j,f in enumerate(names(i)):
  with read(Path('receipts')/f) as z,read(Path('receipts')/names(i)[j%2]) as ref:
   key=dict(seed=49811+i%6,order=i//6,arch=('dot','radial')[j%2],rule=f[:2].upper())
   for k,t in enumerate(steps):
    a=z['score'+str(t)]
    curve.append(dict(**key,step=t,cal=a[:,1].mean(),raw=a[:,0].mean(),logrank=a[:,3].mean(),dev=z[f'dev{t}'][2]))
    for l in range(2):
     m=z['geometry'+str(t)][l].mean(0)
     coef=z['scales'][k].reshape(2,3)[l].astype(float)
     g=z['grads'][steps[k-1]:t,l*3:l*3+3].astype(float)
     gram=z['gram'+str(t)][l]
     geometry.append(dict(**key,step=t,layer=l+1,coef=np.tanh(coef).mean(),would_cross=m[0],mass_before_clamp=m[1],displacement=m[2],coherence=np.mean(np.abs(g.sum(0))/np.maximum(1e-30,np.abs(g).sum(0))) if k else '',cka_initial=(gram*z['gram0'][l]).sum(),cka_ss=(gram*ref['gram'+str(t)][l]).sum()))
write('geometry',geometry);write('curve',curve)
for rule in ('SS','SC','CS','CC'):
 for l in (1,2):
  rows=[r for r in geometry if r['rule']==rule and r['step']==2048 and r['layer']==l]
  print(rule,l,'coef would_cross mass displacement coherence cka_initial cka_ss',*[round(float(np.mean([r[k] for r in rows])),5) for k in list(rows[0])[6:]])
