"""Check aggregate scores. Only arithmetic, signs, and decision logic require the aggregate."""
import json,math
from pathlib import Path

def check(x,y):
    if not math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-8):raise ValueError((x,y))

def verify(d):
    for r,x in d['panels'].items():
        check(math.log(x['ppl']),x['nll'])
        f=x['hits']/x['targets']
        for k,a in x['arms'].items():
            check(math.log(a['ppl']),a['nll'])
            check(1000*(x['nll']-a['nll']),a['gain']['gain'])
            check(a['gain']['gain'],f*a['per_hit']['gain']+(1-f)*a['per_miss']['gain'])
            ref='old_long' if k in ('old_long','old_copy') else 'copy'
            for v in ('mass',):check(a[v],x['arms'][ref][v])
            check(a['per_miss']['gain'],x['arms'][ref]['per_miss']['gain'])
        c=x['contrasts']
        for name,v in c.items():
            w=d['coefficients'][name]
            check(sum(w.values()),0)
            check(v['gain'],sum(v['seeds'])/3)
            check(v['gain'],sum(a*x['arms'][k]['gain']['gain'] for k,a in w.items()))
            check(v['gain'],f*v['per_hit']['gain']+(1-f)*v['per_miss']['gain'])
        check(c['old_long_vs_copy']['gain'],c['mass_component']['gain']+c['lookup_component']['gain'])
        for name,field in [('categories','targets'),('cells','active')]:
            q=x[name]
            check(sum(y['targets'] for y in q.values()),x[field])
            for method in ('long','constant','adaptive'):
                check(sum(y[method]['gain'] for y in q.values()),c[method+'_vs_copy']['gain'])
        check(sum(y['original']['gain'] for y in x['categories'].values()),c['old_long_vs_copy']['gain'])
    def passes(a,b):
        def effect(role):return d['panels'][role]['contrasts'][a+'_vs_'+b]
        z=effect('diagnostic')
        margin=min(z['seeds'])
        return (margin>0 if a=='constant' else margin>=.1) and z['interval'][0]>0 and all(effect(r)['gain']>0 for r in ('apnic','datacite'))
    const=all(passes('constant',b) for b in ('copy','long'))
    full=all(passes('adaptive',b) for b in ('copy','long','old_long','constant','slot','random')) and all(
        p['arms']['adaptive']['gain']['gain']>0 for p in d['panels'].values())
    outcome=dict(constant=const,adaptive=full,disagreement_pass=full and passes('adaptive','support'))
    if any(d['decisions'][k]!=v for k,v in outcome.items()):raise ValueError('Decision mismatch')
    return outcome

if __name__=='__main__':
    d=json.loads(Path(__file__).with_name('BACKOFF.safe.json').read_text())
    print(verify(d))
    for role,p in d['panels'].items():
        for name in ('old_long_vs_copy','mass_component','lookup_component','long_vs_copy','adaptive_vs_copy','adaptive_vs_constant'):
            v=p['contrasts'][name]
            print(role,name,f"{v['gain']:+.3f} [{v['interval'][0]:+.3f}, {v['interval'][1]:+.3f}]")
