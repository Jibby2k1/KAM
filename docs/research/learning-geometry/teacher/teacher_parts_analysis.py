"""Validate the published aggregate with Python. Rebuilding intervals requires private group records."""
from pathlib import Path
import json,math
def check(x,y):
    if not math.isclose(x,y,abs_tol=1e-8,rel_tol=1e-8):
        raise ValueError(f'Discrepancy {x} vs {y}')
def recheck(d):
    for seed,trial in d['training'].items():
        t=trial['arms']
        check(t['membership']['teacher_nll']+t['within']['teacher_nll'],t['self']['teacher_nll']+t['half']['teacher_nll'])
    for role,ages in d['panels'].items():
        for age,p in ages.items():
            f=p['hits']/p['targets']
            for k,x in p['arms'].items():
                check(x['nll'],math.log(x['ppl']))
                check(x['nll'],x['event']+x['conditional'])
                check(x['nll'],f*x['hit']+(1-f)*x['miss'])
            for key,v in p['contrasts'].items():
                for component,x in v.items():
                    check(x['gain'],sum(x['seeds'])/3)
                for j in range(3):
                    def z(k):return v[k]['seeds'][j]
                    check(z('loss'),z('event')+z('conditional'))
                    check(z('loss'),f*z('per_hit')+(1-f)*z('per_miss'))
                for score,field in [('loss','nll'),('event','event'),('conditional','conditional')]:
                    if key=='interaction':
                        weights={'self':-1,'membership':1,'within':1,'half':-1}
                    elif key=='retained_minus_half':
                        weights={'self':.5,'membership':-1,'half':.5}
                    else:
                        a,b=key.split('_vs_')
                        weights={a:-1,b:1}
                    check(v[score]['gain'],1000*sum(w*p['arms'][k][field] for k,w in weights.items()))
    def effect(k,m='loss',r='diagnostic'):return d['panels'][r]['32']['contrasts'][k][m]
    def positive(v):return v['interval'][0]>0
    def pub(k,m='loss'):return all(effect(k,m,r)['gain']>0 for r in ('apnic','datacite'))
    key='membership_vs_self'
    s=effect(key)
    b=effect('half_vs_self','event')
    m=effect(key,'event')
    u=effect('membership_vs_half')
    solo=positive(s) and min(s['seeds'])>=.1 and pub(key) and effect(key,'per_miss')['gain']>=-1
    ret='unresolved' if not (positive(b) and b['gain']>0) else ('pass' if (
        positive(m) and min(m['seeds'])>0 and positive(effect('retained_minus_half','event')) and pub(key,'event')) else 'fail')
    spec=positive(u) and min(u['seeds'])>0 and pub('membership_vs_half')
    decisions=dict(standalone=solo,retention=ret,specificity=spec,advance=solo and spec and ret=='pass')
    if any(d['decisions'][k]!=v for k,v in decisions.items()):raise ValueError('Decision mismatch')
    return decisions
if __name__=='__main__':
    d=json.loads(Path(__file__).with_name('PARTS.safe.json').read_text())
    print(recheck(d))
