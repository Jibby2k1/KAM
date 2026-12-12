"""Reconcile aggregate scoring identities. No individual forecasts needed."""
import json, math
from pathlib import Path
def read(name):
    return json.loads(Path(__file__).with_name(name+'.json').read_text())
rule, bands, whole, scores, stability = map(read, ['rule','spectrum','whole','reliability','stability'])
def equal(a,b):
    assert math.isclose(a,b,abs_tol=1e-11)
assert set(rule)=={k+q for k in 'WF' for q in ('dot','radial','count')}
for k,r in rule.items():
    assert r['n']==(20408 if k.startswith('W') else 11867)
    gain=r['full']['overplain']['mean']
    equal(gain,r['full']['rule']['mean']-r['plain']['direct']['mean'])
    equal(gain,sum(b['log']['mean'] for b in bands[k].values()))
    equal(scores[k]['feasible']['brier_saved'],sum(b['brier'] for b in bands[k].values()))
    assert scores[k]['feasible']['brier_saved']>0
    assert r['full']['overfull']['interval'][0]>0
    assert all(x*gain>0 for x in stability[k]['omit'])
    assert (gain>0)==k.endswith('count')
    w=whole[k]['plain']
    equal(w['overall']['mean'],w['shared']['mean']+w['exclusive']['mean'])
    if not k.endswith('count'):
        assert w['overall']['interval'][0]>0
print('Copy-optimum aggregate comparisons and band sums verified.')
