"""Apply the two-scorer layer-two rule from STATS.md."""
import csv
import math
import sys
from itertools import product

if not __debug__:
    raise RuntimeError('Enable assertions')
ARCH=('dot','radial')
KEYS=list(product(ARCH,(1,2),('remote','cal','logrank'),('gap','alignment')))


def decide(rows,starts):
    def key(r):return r['arch'],int(r['layer']),r['metric']
    cells={(key(r),int(r['start'])):r for r in starts}
    assert len(cells)==len(starts)==144
    flags={}
    for r in rows:
        k=(*key(r),r['test'])
        assert k in KEYS and k not in flags
        v=[float(cells[k[:3],s][k[3]]) for s in range(12)]
        for s in range(12):
            c=cells[k[:3],s]
            assert abs(float(c['early'])-float(c['late'])-float(c['gap']))<=1e-12
        est,lo,hi=[float(r[i]) for i in ('estimate','lo','hi')]
        assert all(map(math.isfinite,[est,lo,hi,*v])) and lo<=hi
        assert abs(math.fsum(v)/12-est)<=1e-12
        assert int(r['positive'])==sum(y>0 for y in v)
        assert int(r['negative'])==sum(y<0 for y in v)
        flags[k]=1 if lo>0 and est>0 else -1 if hi<0 and est<0 else 0
    assert set(flags)==set(KEYS)
    claims={}
    for a in ARCH:
        claims[a]={t:all(flags[a,2,m,t]==1 for m in ('remote','cal')) for t in ('gap','alignment')}
    claims['both']={t:all(claims[a][t] for a in ARCH) for t in ('gap','alignment')}
    return flags,claims


def self_test():
    tests,starts=[],[]
    for a,l,m,t in KEYS:
        desc=dict(arch=a,layer=l,metric=m)
        v=.002 if l==2 and m!='logrank' else -.002
        if t=='gap':
            starts.extend(dict(**desc,start=i,early=.01+v,late=.01,gap=v,alignment=v) for i in range(12))
        tests.append(dict(**desc,test=t,estimate=v,lo=v,hi=v,positive=12*(v>0),negative=12*(v<0)))
    flags,claims=decide(tests,starts)
    assert claims['both']==dict(gap=True,alignment=True)
    assert flags['dot',2,'logrank','gap']==-1
    tests[KEYS.index(('radial',2,'cal','gap'))]['lo']=0
    _,claims=decide(tests,starts)
    assert claims['dot']['gap'] and not claims['both']['gap'] and claims['both']['alignment']
    print('Both scorers, primary and secondary separation, strict zero boundary and sign checks passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test or no arguments.')
    else:
        with open('tests.csv') as tests,open('starts.csv') as starts:
            flags,claims=decide(list(csv.DictReader(tests)),list(csv.DictReader(starts)))
        for k in KEYS:print(*k,flags[k])
        for key,v in claims.items():print(key,v)
        print('Primary early order sensitivity',claims['both']['gap'])
        print('Secondary step-128 alignment',claims['both']['alignment'])
