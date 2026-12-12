import csv,math
from pathlib import Path
def read(name):
 with Path(name+'.csv').open() as f:return list(csv.DictReader(f))
def close(x,y):assert abs(float(x)-float(y))<1e-10,(x,y)
scores=read('scores');comps=read('comparisons')
assert len(scores)==10 and len(comps)==6
for row in scores:
 close(float(row['windows'])*142,row['targets'])
 close(math.exp(float(row['nll'])),row['ppl'])
for r in comps:
 s={row['model']:float(row['nll']) for row in scores if row['panel']==r['panel']}
 close(s[r['control']]-s['Q'],r['gain'])
 assert float(r['lo'])<float(r['gain'])<float(r['hi'])
 assert (float(r['lo'])>0)==((r['panel'],r['control'])!=('BillSum','H'))
for row in read('moments'):
 d,m,t,gain=map(float,[row[k] for k in ['d','M','step','observed']])
 close(t,min(.5,-d/(4*m)));close(row['guarantee'],-t*d/2)
 assert -t*d/2<=gain<=-t*d
print('10 loss rows, six contrasts and panelwise step formulas checked')
