"""Public aggregate checks with no access to individual texts."""
from pathlib import Path
import json,math
rows=json.loads(Path(__file__).with_name('results.json').read_text())
assert set(rows)=={'c4','arxiv','pubmed'}
def eq(a,b):assert math.isclose(a,b,abs_tol=1e-8),(a,b)
assert sum(r['counts'][0][0] for r in rows.values())==235692
for n,r in rows.items():
    assert len(r['counts'])==9 and r['worst'][0]<=.01
    for full,admit,matched,fisher in r['counts']:
        assert 0<matched<=admit<=full and 0<fisher<=full
    eq(min(c[2]/c[0] for c in r['counts']),r['minCoverage'])
    for m in ['endpoint','matched','fisher','kl','scale']:
        for k in ['dot','radial','difference']:
            d=r[m][k]
            for lab,v in d.items():
                assert len(v['fits'])==9 and v['ci'][0]<=v['ci'][1]
                eq(sum(v['fits'])/9,v['mean'])
                for i in range(3):
                    eq(sum(v['fits'][3*i:3*i+3])/3,v['assignment'][i])
                    eq(sum(v['fits'][i::3])/3,v['seed'][i])
                if k=='difference':
                    for i,z in enumerate(v['fits']):
                        eq(z,r[m]['radial'][lab]['fits'][i]-r[m]['dot'][lab]['fits'][i])
            for i in range(9):
                def f(x):return d[x]['fits'][i]
                eq(f('specific'),f('swap')-f('random'))
                eq(f('specific'),(f('S')+f('M'))/2)
                if m=='fisher':eq(f('opposite'),-f('swap'))
    c=r['matched']['difference']['specific']
    verdict=r['minCoverage']>=.9 and min(c['ci'][0],*c['seed'],*c['assignment'],r['matched']['radial']['specific']['ci'][0],r['fisher']['difference']['specific']['mean'])>0
    assert verdict==r['passes']
print('Matched KL, Fisher contrasts and decision criteria checked.')
secondary=json.loads(Path(__file__).with_name('secondary.json').read_text())
for n,r in rows.items():
    s=secondary[n]
    assert len(s['finite'])==9
    for a,b in zip(r['matched']['difference']['specific']['fits'],s['finite']):eq(a,b)
    assert len(s['controls'])==4 and min(s['controls'])>0
    eq(sum(s['controls'])/4,r['matched']['difference']['specific']['mean'])
    assert not r['passes']
