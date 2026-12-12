import json,numpy as np
from pathlib import Path
s=json.load(open('summary.json'))
for i,n in enumerate(s):
 for k in ['dot','radial']:
  a=s[n][k]
  ref=a['arithmetic']
  print(n,k,'arithmetic',round(ref['loss'],4),round(ref['accuracy']*100,2),'positive bands vs both',sum(x<min(y,z) for x,y,z in zip(ref['bands'],a['S']['bands'],a['M']['bands'])))
  for name in ['S','M','geoByte','geoTokenToByte','specialistS','specialistM','specialistArithmetic']:
   x=a[name]
   assert abs(x['loss']-ref['loss']-x['mean']/1000)<1e-10
   assert x['wins']==sum(z>0 for z in x['seeds'])
  assert a['advance']==all(a[m]['low']>1 and a[m]['wins']>=8 for m in ['S','M','geoByte','geoTokenToByte','specialistS','specialistM'])
 print('dot minus radial',s[n]['dotMinusRadial'])
for n,row in s.items():
 for a in ['dot','radial']:
  q=row[a]
  assert q['advance']
  assert all(x<min(y,z) for x,y,z in zip(q['arithmetic']['bands'],q['S']['bands'],q['M']['bands']))
  assert abs(q['specialistArithmetic']['mean'])<2 and q['specialistArithmetic']['low']<0<q['specialistArithmetic']['high']
  u=json.load(open('seam.json'))[n][a]
  assert not u['advance'] and u['S']['loss']<u['arithmetic']['loss']<u['geoByte']['loss']
  b=json.load(open('fixed.json'))[n][a]
  assert b['byte']['low']>0 and b['token']['high']<0
  z=json.load(open('positions.json'))[n][a]
  assert all(z['savings'][h]['wins']==9 for h in ['S','M','arithmetic'])
  assert not z['savings']['geoTokenToByte']['passed']
  for v in z['samples'].values():
   m=v['means']
   assert abs((m['S']+m['M'])/2-m['geoByte']-m['byteDistance'])<1e-10
   assert abs(m['nativeToken']-m['geoToken']-m['tokenDistance']+m['alignment'])<1e-10
print('Four studies checked')
