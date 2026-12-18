"""Check public aggregate identities. This does not require access to the corpus."""
from pathlib import Path
from statistics import mean
from math import isclose
import csv

ROOT = Path(__file__).resolve().parent
def data(name, n):
    with (ROOT / (name + '.csv')).open() as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == n
    return rows

def select(rows, **values):
    row, = [r for r in rows if all(r[k] == v for k, v in values.items())]
    return row

def check(x,y):
    assert isclose(float(x),float(y),rel_tol=0,abs_tol=1e-9), (x,y)

def check_decision(r, expected, cutoff, counts=False):
    s = [float(r[f's{i}']) for i in range(7311,7317)]
    val = mean(s)
    check(val, expected)
    check(val, r['gain' if counts else 'saved'])
    assert sum(x>0 for x in s)==int(r['positive'])
    if counts and r['metric']!='bits':
        assert r['decision']=='secondary'
        return
    lo, hi, dmin, dmax = [float(r[k]) for k in (('lower','upper','min_delete','max_delete') if counts else ('low','high','omit_low','omit_high'))]
    verdict = 'unresolved'
    if val>=cutoff and lo>0 and dmin>0 and sum(x>0 for x in s)>=5:
        verdict = 'counts' if counts else 'pass'
    if val<=-cutoff and hi<0 and dmax<0 and sum(x<0 for x in s)>=5:
        verdict = 'M' if counts else 'reverse'
    assert verdict==r['decision']

def main():
    tok = data('tokenizers',18)
    read = data('forecast',90)
    sub = data('boundaries',36)
    tests = data('readout-contrasts',54)
    change = data('tokenizer-contrasts',39)
    counts = data('count-scores',9)
    direct = data('count-contrasts',18)
    for row in tok:
        key = {k:row[k] for k in ('domain','arm','kind')}
        m = select(read,reader='M',**key)
        n = select(read,reader='N',**key)
        check(n['bits'],row['native'])
        check(n['acc'],row['native_acc'])
        pair = [select(sub,subset=z,**key) for z in ('stable','unstable')]
        check(sum(int(r['n']) for r in pair),row['probes'])
        check(sum(float(r['contribution']) for r in pair),m['saved'])
        for r in pair:
            check(float(r['native'])-float(r['mix']),r['saved'])
            check(float(r['saved'])*int(r['n'])/int(row['probes']),r['contribution'])
        for b in 'NFC':
            r = select(tests,control=b,**key)
            check_decision(r,float(select(read,reader=b,**key)['bits'])-float(m['bits']),.02 if b=='N' else .002)
    for r in change:
        def score(a,k,label):
            return float(select(tok,domain=r['domain'],arm=a,kind=k)[label])
        parts=r['contrast'].split('_')
        if len(parts)==2:
            k,test=parts
            field={'code':'bpb','stream':'native','memory':'fitted_gain'}[test]
            val=score('split',k,field)-score('join',k,field)
            if test=='memory':val=-val
        else:
            val=score(parts[0],parts[-1],'bpb')-score(parts[0],'P','bpb')
        check_decision(r,val,float(r['threshold']))
    for r in direct:
        k = r['metric']
        m = select(counts,panel=r['panel'],family='M')
        check(m[k],select(read,domain=r['panel'],arm='join',kind='D',reader='M')[k])
        val=float(m[k])-float(select(counts,panel=r['panel'],family=r['family'])[k])
        check_decision(r,-val if k=='acc' else val,.02,True)
    assert sum(r['decision']=='pass' for r in tests)==54
    assert sum(r['decision']=='pass' for r in change)==12
    print('Verified 39 tokenizer, 54 readout and 18 count comparisons from aggregate data.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O so checks stay enabled')
    main()
