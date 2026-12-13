from replay import load,path,read,steps
import numpy as np
import csv
x=load()
rows=[]
for i in range(96):
 for variant,rule in enumerate(('l','ss','cc')):
  with read(path(i,rule)) as z:
   for j,t in enumerate(steps):
    native=z[f'score{t}']
    dev=z[f'dev{t}']
    block=z['rows'][steps[j-1]:t,0] if j else None
    row=dict(mask=('local','full')[i//48],arch=('dot','radial')[i%48//24],rule=rule,seed=50411+i%6,order=i%24//6,step=t,previous_train=block.mean() if j else '',dev_raw=dev[1],dev_cal=dev[2],beta=dev[0],native_raw=native[:,0].mean(),native_cal=native[:,1].mean())
    for l in range(2):
     row[f'cka_initial_{l+1}']=np.vdot(z[f'gram{t}'][l],z['gram0'][l])
     if rule!='l':
      a=z[f'geometry{t}'][l].mean(0)
      row[f'negative_{l+1}']=a[0]
      row[f'shift_{l+1}']=a[2]
    if t in (2048,4096):
     m=x[i%6,i%24//6,i//48,i%48//24,t//2048-1,variant]
     row['evaluated_raw']=m[:,0].mean()
     row['evaluated_cal']=m[:,1].mean()
    rows.append(row)
with open('curves.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
 w.writeheader();w.writerows(rows)
for mask in ('local','full'):
 for arch in ('dot','radial'):
  for rule in ('l','ss','cc'):
   r=[a for a in rows if (a['mask'],a['arch'],a['rule'])==(mask,arch,rule)]
   def avg(k,t):return np.mean([v[k] for v in r if v['step']==t])
   print(mask,arch,rule,'4 minus 2',*[round(avg(k,4096)-avg(k,2048),5) for k in ('previous_train','dev_raw','evaluated_raw','evaluated_cal','beta')])
