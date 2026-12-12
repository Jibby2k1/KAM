"""Audit the published aggregate contrasts without private text."""
from pathlib import Path
import json,math
def read(f):return json.loads(Path(__file__).with_name(f+'.json').read_text())
e=read('effects')
names=['fineweb','c4','arxiv','pubmed']
def eq(x,y):assert math.isclose(x,y,abs_tol=1e-8),(x,y)
for row in e.values():
 for contrast in row.values():
  assert list(contrast)==names
  for r in contrast.values():
   assert len(r['seeds'])==3 and r['ci'][1]>=r['ci'][0]
   eq(sum(r['seeds'])/3,r['mean'])
for n in names:
 for i in range(3):
  def val(k,t):return e[k][t][n]['seeds'][i]
  for k in 'WSF':
   eq(val(k+'0','interaction'),0)
   for j in ['0','128','512']:
    a=k+j
    eq(val(a,'first')+val(a,'second'),val(a,'interaction'))
    eq(val(a,'first')-val(a,'second'),val(a,'dominance'))
    if j=='512':
     for q in ['dot','radial']:
      for b in range(2):
       assert math.isfinite(val(a,q+'block'+str(b)))
       for h in range(3):assert math.isfinite(val(a,q+str(3*b+h)))
  for x,y in ['SF','WS']:
   for t in ['interaction','net','first','second']:
    eq(val(x+y,t),val(x+'512',t)-val(y+'512',t))
print('Layer sums, paired contrasts and initialization checks passed.')
s=e['SF']
assert sum(x>0 for v in s['net'].values() for x in v['seeds'])==10
assert all(min(v['seeds'])>0 and v['ci'][0]>0 for v in s['interaction'].values())
for k in ['W512','S512']:
    assert all(min(v['seeds'])>0 and v['ci'][0]>0 for v in e[k]['dominance'].values())
ratio=sum(v['mean'] for v in s['first'].values())/sum(v['mean'] for v in s['interaction'].values())
assert .9435<ratio<.9445
for key,r in read('cross').items():
    assert math.isclose(r['interaction']['mean']*1000,e[key[0]+'512']['interaction'][key[1:]]['mean'], abs_tol=1e-5)
    assert math.isclose(r['radialradial']['mean']*1000,e[key[0]+'512']['net'][key[1:]]['mean'], abs_tol=1e-5)
