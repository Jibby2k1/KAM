"""Replay aggregate identities and empirical decisions. Run without -O."""
import json,math
from pathlib import Path
def read(s):return json.loads(Path(__file__).with_name(s+'.json').read_text())
orig,par=read('oracle'),read('parity')
cells={**read('neural'),**read('count')}
assert set(orig)==set(par)==set(cells) and len(cells)==12
for key,rec in cells.items():
    n=1 if key.startswith('count') else 3
    assert len(rec['fits'])==len(orig[key])==len(par[key])==n
    assert rec['bytes']==(412434 if key.endswith('fineweb') else 423342)
    for c in rec['contrasts'].values():
        assert math.isclose(sum(c['bands']),c['mean'],abs_tol=1e-12)
        assert math.isclose(sum(c['seeds'])/n,c['mean'],abs_tol=1e-12)
    for i,(a,b) in enumerate(zip(orig[key],par[key])):
        assert math.isclose(a['actual'],rec['contrasts']['all96']['seeds'][i],abs_tol=1e-12)
        assert a['actual']<=a['best']+1e-12
        for r in (a,b):
            assert 0<=r['a']<=1 and abs(r['upper']-r['best'])<1e-10
        assert len(b['grid'])==51 and max(b['grid'])<=b['upper']+1e-12
        if n==3:
            assert rec['contrasts']['train94']['mean']>0 and rec['contrasts']['all96']['ci'][1]<0
            assert not rec['pass'] and a['upper']<0
            assert (b['upper']>0)==key.endswith('Ffineweb')
            assert b['upper']<0.000016
print('All 12 blend comparisons and 28 paired ceilings reconcile.')
