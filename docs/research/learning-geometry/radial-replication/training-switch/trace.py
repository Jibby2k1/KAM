import csv,numpy as np
from replay import steps,OO,DD,path,root,archive,read
expected={(r['arch'],r['variant']):float(r['cal']) for r in csv.DictReader(open('scores.csv'))}
pins={d:archive(d) for d in (OO,DD)}
rows=[]
for j,a in enumerate(('dot','radial')):
 for arm in ('OO','DO','OD','DD'):
  records=[]
  for i in range(j*24,(j+1)*24):
   direct=path(i,'direct')
   d,p={'OO':(OO,root/direct.name.replace('-direct','-cc')),'DD':(DD,direct),'DO':(None,direct),'OD':(None,path(i,'rolled'))}[arm]
   with read(d/p,pins[d][str(p)]) if d else read(p) as z:
    records.append([z['score'+str(t)][:,[0,1,3]].mean(0) for t in steps])
  mean=np.mean(records,axis=0)
  np.testing.assert_allclose(mean[-1,1],expected[a,arm],rtol=0,atol=1e-11)
  for step,(raw,nll,rank) in zip(steps,mean):
   rows.append(dict(arch=a,arm=arm,step=step,raw=raw,nll=nll,logrank=rank))
with open('trace.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
