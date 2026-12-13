import csv,json
from pathlib import Path
import numpy as np
from replay import load,path,read
from infer import contrasts
keys,changes=contrasts(load())
doc=changes.mean((1,2))
roster=json.loads(Path('intake/roster.private').read_text())
assert len(roster)==1024==doc.shape[1]
with open('stability.csv','w') as f:
 w=csv.writer(f);w.writerow(['contrast','metric','remove','group_count','min','max'])
 for field in ('month','wg'):
  labels=np.array([r[field] for r in roster])
  assert len(set(labels))>=100
  keep=np.array([doc[:,labels!=g].mean(1) for g in np.unique(labels)])
  for i,key in enumerate(keys):
   w.writerow([*key,field,len(keep),keep[:,i].min(),keep[:,i].max()])
with open('shift.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['context','arch','passes','span','absolute','loss_change','forward','flips','original','reverse','span2','centered','envelope','positive_centered','improved','certified','offset_by_KL','either_certificate'])
 for c,name in enumerate(('local','full')):
  for a,arch in enumerate(('dot','radial')):
   for passes in (2,4):
    rows=[]
    for i in range(24):
     with read(path(c*48+a*24+i,'ss')) as z:
      rows.append(z[f'sensitivity{1024*passes}'])
    x=np.stack(rows)
    assert x.shape==(24,1024,15)
    assert np.all(x[:,:,12]<=x[:,:,14]+1e-10)
    w.writerow([name,arch,passes,*x.mean((0,1))])
