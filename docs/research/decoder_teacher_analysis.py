"""Check published estimates and reproduce the decision logic. Only paired() needs NumPy.

The public archive omits per-group statistical inputs. To recompute a contrast from
authorized grouped totals, pass differences of grouped NLL sums to paired().
"""
import json,math
from pathlib import Path

def paired(difference,counts):
    """Rows are training seeds. Columns are aligned clusters. Losses are per-cluster sums."""
    import numpy as np
    x=np.asarray(difference,dtype=float)
    n=np.asarray(counts,dtype=np.int64)
    if x.shape!=(3,len(n)) or not np.isfinite(x).all() or min(n)<=0:raise ValueError('Invalid group vectors')
    generator=np.random.Generator(np.random.PCG64(731952))
    idx=generator.integers(len(n),size=(24000,len(n)))
    xbar=x.mean(axis=0)
    values=1000*xbar[idx].sum(axis=1)/n[idx].sum(axis=1)
    return dict(gain=float(1000*xbar.sum()/n.sum()),interval=np.quantile(values,[.025,.975]).tolist(),
                seeds=(1000*x.sum(axis=1)/n.sum()).tolist())

def near(a,b):
    if not math.isclose(a,b,rel_tol=1.e-8,abs_tol=1.e-8):
        raise ValueError(f'Inconsistent summaries {a} and {b}')

def recheck(d):
    """Verify log scores, additive identities, seed estimates and diagnostic decisions."""
    for role,ages in d['panels'].items():
        base=ages['0']['arms']['native']['nll']
        for age,panel in ages.items():
            n=panel['targets']
            frac=panel['hits']/n
            for key,m in panel['arms'].items():
                near(m['nll'],math.log(m['ppl']))
                near(m['nll'],m['event']+m['conditional'])
                near(m['nll'],frac*m['hit']+(1-frac)*m['miss'])
                near(1000*(base-m['nll']),m['changes_from_start']['gain'])
            for key,c in panel['contrasts'].items():
                a,b=[panel['arms'][k] for k in key.split('_vs_')]
                near(1000*(b['nll']-a['nll']),c['gain'])
                near(sum(c['seeds'])/3,c['gain'])
                near(frac*c['per_hit']['gain']+(1-frac)*c['per_miss']['gain'],c['gain'])
                part=c['per_target_parts']
                near(c['gain'],part['event']+part['conditional'])
                near(c['gain'],part['hit_loss']+part['miss_loss'])
        for k,c in d['paired_decomposition'][role].items():
            near(c['loss']['gain'],ages['128']['contrasts'][k]['gain'])
            for v in c.values():near(sum(v['seeds'])/3,v['gain'])
            for j in range(3):near(c['loss']['seeds'][j],c['event']['seeds'][j]+c['conditional']['seeds'][j])
    def effect(a,b,role='diagnostic'):
        return d['panels'][role]['128']['contrasts'][a+'_vs_'+b]
    def clear(a,b,margin):
        v=effect(a,b)
        return min(v['seeds'])>=margin and v['interval'][0]>0
    def both(a,b):return all(effect(a,b,r)['gain']>0 for r in ('apnic','datacite'))
    def basic(a):
        return (all(clear(a,b,.5) for b in ('native','self','stock','sham_'+a))
            and effect(a,'native')['per_miss']['gain']>=-1 and both(a,'native'))
    primary=basic('half')
    decisions={'advance':primary,
               'distinct_mixture':primary and all(clear('half',k,.1) and both('half',k) for k in ('learned','peak')),
               'learned_descriptors':basic('learned') and clear('learned','peak',.1) and both('learned','peak')}
    if not all(d['decisions'][k]==v for k,v in decisions.items()):raise ValueError('Decision mismatch')
    return decisions

if __name__=='__main__':
    d=json.loads(Path(__file__).with_name('DECODER_TEACHER_RESULTS.json').read_text())
    print('Aggregate arithmetic verified')
    print(json.dumps(recheck(d),indent=2))
    for panel,group in d['paired_decomposition'].items():
        print(panel,'equal mixture relative to self-distillation in millinats per target')
        for key in ('event','conditional','loss'):
            v=group['half_vs_self'][key]
            print(f"  {key:<12} {v['gain']:+.3f}  [{v['interval'][0]:+.3f}, {v['interval'][1]:+.3f}]")
