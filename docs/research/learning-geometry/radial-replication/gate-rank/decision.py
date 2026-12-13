"""Read aggregate tests only. Event partition is descriptive."""
import csv
from itertools import product
from math import isfinite
import sys

if not __debug__:raise RuntimeError('Enable assertions')
PANELS=('rfc','cordis')
ARCHS=('dot','radial')
CONTROLS=('scalar','sham')
METRICS=('nll','logrank','concentration','tail','flip_rate','flip_nll','worse_nll','tie_nll','improved_nll')


def decide(rows):
    index={(r['panel'],r['arch'],r['contrast'],r['metric']):r for r in rows}
    assert len(rows)==len(index)==72
    bounds={}
    for p,a,c in product(PANELS,ARCHS,CONTROLS):
        values={}
        for m in METRICS:
            key=(p,a,c,m)
            row=index[key]
            est,lo,hi=[float(row[f]) for f in ('estimate','lo','hi')]
            assert all(map(isfinite,(est,lo,hi))) and lo<=hi
            values[m]=est
            bounds[key]=(lo,hi)
        for group in (METRICS[1:4],METRICS[5:]):
            assert abs(values['nll']-sum(values[k] for k in group))<=1e-10
        assert 0<=values['flip_rate']<=1 and values['flip_nll']>=0 and values['improved_nll']<=0
    result={}
    for c in CONTROLS:
        def common(m,direction):
            return all((bounds[p,a,c,m][0]>0 if direction==1 else bounds[p,a,c,m][1]<0)
                       for p,a in product(PANELS,ARCHS))
        result[c]=dict(concentration=common('concentration',1),tail=common('tail',1),
                       loss_up_rank_improved=common('nll',1) and common('logrank',-1))
    return result


def self_test():
    rows=[]
    for p,a,c in product(PANELS,ARCHS,CONTROLS):
        for m,v in zip(METRICS,(.003,-.001,.002,.002,.1,.005,.001,0.,-.003)):
            rows.append(dict(panel=p,arch=a,contrast=c,metric=m,estimate=v,lo=v,hi=v))
    assert all(all(v.values()) for v in decide(rows).values())
    for row in rows:
        if row['panel']=='cordis' and row['arch']=='radial':
            if row['contrast']=='scalar' and row['metric']=='concentration':row['lo']=0.
            if row['contrast']=='sham' and row['metric']=='tail':row['lo']=-.001
            if row['contrast']=='sham' and row['metric']=='logrank':row['hi']=0.
    assert decide(rows)==dict(scalar=dict(concentration=False,tail=True,loss_up_rank_improved=True),
                              sham=dict(concentration=True,tail=False,loss_up_rank_improved=False))
    print('Verified strict bounds, both panels and scorers, and separate concentration, tail and aggregate signs.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test or no arguments.')
    else:
        with open('tests.csv') as f:result=decide(list(csv.DictReader(f)))
        for k,v in result.items():print(k,v)
