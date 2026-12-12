import numpy as np,json,sys
from pathlib import Path
root=Path(sys.argv[1])
data=json.loads((root/'aggregate.json').read_text())
for panel,seed in [('held',83019),('joss',83020)]:
    rec=data[panel]
    z=np.load(root/(panel+'.npz'))
    n=z['n']
    assert n.sum()==rec['tokens'] and len(n)==rec['groups']
    w=z['sums']
    assert list(z['columns'])==['B','C','M','S','dC','dM','dS']
    B,C,M,S=w[:,:4].T
    mat=np.column_stack((B-M,B-C,B-S,C-M,S-M,w[:,4:]))
    rng=np.random.default_rng(seed)
    idx=rng.integers(len(n),size=(48000,len(n)))
    weights=np.stack([np.bincount(row,minlength=len(n)) for row in idx])
    draws=(weights@mat)/(weights@n)[:,None]
    ci=np.quantile(draws,[1/640,639/640],axis=0)
    for i,row in enumerate([*rec['savings'].values(),*rec['slopes'].values()]):
        np.testing.assert_allclose([row['mean'],*row['adjusted']],[mat[:,i].sum()/n.sum(),*ci[:,i]],rtol=1e-11,atol=1e-12)
        assert row['decision']=='positive'
    for k,parts in rec['parts'].items():
        for terms in [['hit','miss','inactive'],['common','rest']]:
            assert sum(parts[h]['tokens'] for h in terms)==n.sum()
            for field,ref in [('contribution',rec['savings']['B'+k]),('slope_contribution',rec['slopes'][k])]:
                np.testing.assert_allclose(sum(parts[h][field] for h in terms),ref['mean'],rtol=1e-11)
    print(panel,'verified paired cluster multiplicities, adjusted intervals and partitions')
