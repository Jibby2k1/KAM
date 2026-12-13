"""Joint shape-transfer decision from the ten registered intervals."""
import csv
import math
import sys

if not __debug__:
    raise RuntimeError('Assertions required')

MAPS = ('aligned','conjugate')
RULES = {}
for name in MAPS:
    RULES[name,'reader_reduction'] = ('above',.90)
    RULES[name,'project_reduction'] = ('above',.90)
    RULES[name,'abs_even_error'] = ('below',.05)
    RULES[name,'full_minus_slope'] = ('diagnostic',0.)
RULES['difference','C_full'] = ('above',0.)
RULES['difference','C_s'] = ('below',0.)


def decide(rows):
    results = {}
    for row in rows:
        key = row['map'],row['metric']
        assert key in RULES and key not in results
        mode,cut = RULES[key]
        n = int(row['undefined_draws'])
        assert int(row['draws'])==50000 and 0<=n<=50000
        if n or row['estimate'] in (None,''):
            assert row['lo'] in (None,'') and row['hi'] in (None,'')
            results[key]='undefined'
            continue
        x,lo,hi = [float(row[k]) for k in ('estimate','lo','hi')]
        assert all(math.isfinite(v) for v in (x,lo,hi)) and lo<=hi
        if mode=='diagnostic':
            results[key]='positive' if lo>cut else 'negative' if hi<cut else 'unresolved'
        else:
            ok,bad = (lo>cut,hi<cut) if mode=='above' else (hi<cut,lo>cut)
            results[key]='pass' if ok else 'shortfall' if bad else 'unresolved'
    assert set(results)==set(RULES)
    claims = {}
    for name in MAPS:
        both = all(results[name,k]=='pass' for k in ('reader_reduction','project_reduction'))
        claims[name]=dict(half_prediction=both,full_cancellation=results[name,'abs_even_error']=='pass')
    flip = all(results['difference',k]=='pass' for k in ('C_s','C_full'))
    claims['joint']=dict(direction_reversal=flip,
                         shape_transfer=flip and all(all(claims[m].values()) for m in MAPS))
    return results,claims


def self_test():
    rows = []
    for (m,k),(mode,cut) in RULES.items():
        x = cut+dict(above=.02,below=-.02,diagnostic=0.)[mode]
        rows.append(dict(map=m,metric=k,draws=50000,estimate=x,lo=x-.01,hi=x+.01,undefined_draws=0))
    assert decide(rows)[1]['joint']['shape_transfer']
    for j,r in enumerate(rows):
        mode,cut = RULES[r['map'],r['metric']]
        if mode=='diagnostic':
            continue
        trial = rows.copy()
        trial[j] = dict(r,**{'lo' if mode=='above' else 'hi':cut})
        out,claims = decide(trial)
        assert out[r['map'],r['metric']]=='unresolved' and not claims['joint']['shape_transfer']
        trial[j] = dict(r,undefined_draws=1,lo=None,hi=None)
        assert not decide(trial)[1]['joint']['shape_transfer']
    print('Strict 90% and 0.05 bounds, both orientation signs, undefined draws and joint decision passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test or no arguments')
    else:
        with open('tests.csv') as f:
            results,claims=decide(csv.DictReader(f))
        for key,v in results.items():
            print(*key,v)
        for k,v in claims.items():
            print(k,v)
