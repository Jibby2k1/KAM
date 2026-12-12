from pathlib import Path
import csv, math
def read(name):
 with Path(name+'.csv').open() as f:return list(csv.DictReader(f))
scores=read('scores')
assert len(scores)==16
for r in scores:
 for name in ['C','D']:
  assert math.isclose(math.exp(float(r[name+'_NLL'])),float(r[name+'_PPL']))
 assert math.isclose(float(r['gap']),float(r['preference_C'])-float(r['preference_D']))
checks=read('intervals')
assert len(checks)==8
for v in checks:
 vals={r['arm']:float(r['gap']) for r in scores if r['panel']==v['panel'] and r['model']==v['model']}
 diff=vals[v['contrast'][0]]-(vals['M0']+vals['M1'])/2
 assert math.isclose(float(v['mean']),diff)
 assert 0<float(v['lo'])<diff<float(v['hi']) and int(v['favorable'])==9
print('16 scores, eight intervals and all signs verified from aggregates')
