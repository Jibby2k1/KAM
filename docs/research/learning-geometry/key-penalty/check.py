from pathlib import Path
import json,math,statistics
s=json.loads(Path(__file__).with_name('combined.json').read_text())
def eq(a,b): assert math.isclose(a,b,abs_tol=1e-8)
def mean(v):return statistics.mean(v)
assert len(set(s['seeds']))==9
assert s['max_error']<1e-4
assert s['passed'] is False and not any(s['dominance'].values())
for n,o in s['sources'].items():
 c=o['cost']
 for a,d in c.items():
  eq(d['bpb'],mean(d['seeds']))
  eq(d['nll'],d['bpb']*math.log(2)*o['bytes']/o['tokens'])
  eq(d['ppl'],math.exp(d['nll']))
 for a,d in o['gains'].items():
  x=[1000*(u-v) for u,v in zip(c[a]['seeds'],c['penalty']['seeds'])]
  eq(mean(x),d['mean'])
  assert d['wins']==sum(v>0 for v in x)
  assert d['passed']==(d['lo']>1 and d['wins']>=8)
 assert not o['gains']['radial']['passed']
 for key,d in o['crossed'].items():
  eq(d['mean'],mean(d['seeds']))
  assert d['wins']==sum(v>0 for v in d['seeds'])
 for i in range(9):
  v={k:d['seeds'][i] for k,d in o['crossed'].items()}
  eq(v['initial']+v['coordinate'],1000*(c['mid']['seeds'][i]-c['radial']['seeds'][i]))
  eq(v['lead'],v['initial']-v['coordinate'])
  eq(v['initial'],(v['initMid']+v['initRad'])/2)
  eq(v['coordinate'],(v['coordMid']+v['coordRad'])/2)
  eq(v['interaction'],v['initMid']-v['initRad'])
  eq(v['interaction'],v['coordMid']-v['coordRad'])
 assert o['crossed']['lead']['wins']>=2
print('All paired decompositions and summary metrics agree.')
