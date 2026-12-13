"""Descriptive timing of signed versus clamped training. No checkpoint selection."""
import csv
a=list(csv.DictReader(open('curve.csv')))
out=[]
for arch in ['dot','radial']:
 for step in sorted(set(int(x['step']) for x in a)):
  def mean(model,k):
   r=[float(x[k]) for x in a if x['arch']==model+arch and int(x['step'])==step]
   assert len(r)==24
   return sum(r)/len(r)
  out.append(dict(arch=arch,step=step,**{k:mean('c',k)-mean('s',k) for k in ('dev','cal','logrank')}))
with open('gap.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
