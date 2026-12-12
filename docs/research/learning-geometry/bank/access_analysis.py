"""Recheck published aggregate log losses, paired contrasts and all decisions with Python 3."""
import json,math
from pathlib import Path

def near(x,y):
    if not math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-8):
        raise ValueError(f'{x} != {y}')

def verify(d):
    for role,ages in d['panels'].items():
        for age,p in ages.items():
            for arm,q in p['arms'].items():
                near(math.log(q['ppl']),q['nll'])
                near(q['event']+q['conditional'],q['nll'])
                f=p['hits']/p['targets']
                near(f*q['hit']+(1-f)*q['miss'],q['nll'])
                if 'mass' in q:
                    g=p['bank_hits']/p['targets']
                    near(g*q['bank_hit']+(1-g)*q['bank_miss'],q['nll'])
                    near(sum(q['heads'])/6,q['mass'])
            for name,c in p['contrasts'].items():
                weights=d['contrast_loss_coefficients'][name]
                near(sum(weights.values()),0)
                for k,score in (('loss','nll'),('event','event'),('conditional','conditional')):
                    near(1000*sum(w*p['arms'][key][score] for key,w in weights.items()),c[k]['gain'])
                for item in c.values():near(sum(item['seeds'])/3,item['gain'])
                near(c['event']['gain']+c['conditional']['gain'],c['loss']['gain'])
                near(f*c['per_hit']['gain']+(1-f)*c['per_miss']['gain'],c['loss']['gain'])
                if 'per_bank_hit' in c:near(g*c['per_bank_hit']['gain']+(1-g)*c['per_bank_miss']['gain'],c['loss']['gain'])
                near(c['loss']['gain']-ages['0']['contrasts'][name]['loss']['gain'],c['change']['gain'])
            def gain(name):return p['contrasts'][name]['loss']['gain']
            near(gain('half_access')-gain('half_order'),gain('half_shuffle_vs_remove'))
            near(gain('self_access')-gain('self_order'),gain('self_shuffle_vs_remove'))
            for x,y in [('order','real_shuffle'),('exposure','shuffle_shuffle'),('prior','prior'),('access','real_remove')]:
                near(gain('T_real_real')-gain('T_'+y),gain('interaction_'+x))
                near(gain('half_'+x)-gain('self_'+x),gain('interaction_'+x))
    def c(k,role='diagnostic'):return d['panels'][role]['32']['contrasts'][k]
    def passed(k,strict=False):
        x=c(k)['loss']
        seed=min(x['seeds'])
        return (seed>0 if strict else seed>=.1) and x['interval'][0]>0 and all(c(k,r)['loss']['gain']>0 for r in ('apnic','datacite'))
    ordered=all(passed('half_'+q) for q in ('order','access','exposure','prior'))
    teaching=passed('T_real_real') and c('T_real_real')['per_bank_miss']['gain']>=-1.
    specific=all(passed('interaction_'+q,True) for q in ('order','exposure','prior'))
    result=dict(ordered=ordered,teaching=teaching,specific=specific,advance=ordered and teaching and specific)
    if any(d['decisions'][k]!=v for k,v in result.items()):raise ValueError('Decision mismatch')
    return result
if __name__=='__main__':
    d=json.loads(Path(__file__).with_name('ACCESS.safe.json').read_text())
    print(verify(d))
    for role,p in d['panels'].items():
        for key in ('half_order','half_access','half_shuffle_vs_remove','half_prior','T_real_real','interaction_order'):
            s=p['32']['contrasts'][key]['loss']
            print(f"{role} {key} {s['gain']:+.4f} [{s['interval'][0]:+.4f}, {s['interval'][1]:+.4f}]")
