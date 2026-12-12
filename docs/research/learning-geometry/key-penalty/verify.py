from pathlib import Path
import statistics,json,math
root=Path(__file__).parent
d=json.loads((root/'results.json').read_text())
parent=json.loads((root/'combined.json').read_text())
assert d['seeds']==parent['seeds'] and len(d['seeds'])==9
for n,o in d['sources'].items():
 v=o['drift']
 raw=v['uncorrected']
 assert len(raw)==9 and all(math.isclose(x,-y,abs_tol=1e-9) for x,y in zip(raw,parent['sources'][n]['crossed']['coordMid']['seeds']))
 assert all(len(a)==9 for a in v.values())
 gap={k:statistics.mean(map(abs,a)) for k,a in v.items()}
 wins=sum(abs(u)<abs(w) for u,w in zip(v['mapped'],raw))
 assert wins==o['wins']==9 and o['passed']
 assert gap['identity']<.1*gap['uncorrected']
 assert gap['mapped']<1e-5*gap['uncorrected']
 print(n,gap)
assert all(len(a)==512 for a in d['mean_abs_training_drift'].values())
assert all(20<=x<=24 for v in d['clips'] for x in v)
