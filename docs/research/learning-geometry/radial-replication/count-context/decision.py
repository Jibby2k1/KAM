"""Shared findings require both scorers and panels."""
import csv
import math
import sys
from itertools import product

if not __debug__:raise RuntimeError('Enable assertions.')
CONTROLS=('unigram','shuffled')


def decide(tests,margins):
    rows={(r['panel'],r['contrast'],r['metric']):r for r in tests}
    index={(r['panel'],r['contrast'],r['metric'],r['axis'],int(r['index'])):float(r['estimate']) for r in margins}
    assert len(tests)==len(rows)==120 and len(margins)==len(index)==1200
    results={}
    flags={}
    for panel,arch,dep in product(('rfc','cordis'),('dot','radial'),('blend','neural')):
        prefix=arch+'-'+dep+'-'
        def status(effect):
            label=prefix+effect
            def gate(metrics):
                for sign,endpoint in [(1,'lo'),(-1,'hi')]:
                    def common(axis,i):
                        return all(sign*index[panel,label,m,axis,i]>0 for m in metrics)
                    if 'cal' in metrics and sign*float(rows[panel,label,'cal']['estimate'])<.001:continue
                    if any(sign*float(rows[panel,label,m][endpoint])<=0 for m in metrics):continue
                    if sum(common('start',s) for s in range(6))>=5 and all(common('order',o) for o in range(4)):return sign
                return 0
            for m in ('cal','logrank','accuracy'):
                row=rows[panel,label,m]
                assert float(row['lo'])<=float(row['hi']) and all(math.isfinite(float(row[k])) for k in ('estimate','lo','hi'))
                for axis,n in [('start',6),('order',4)]:
                    assert abs(math.fsum(index[panel,label,m,axis,j] for j in range(n))/n-float(row['estimate']))<1e-12
            r=gate(['cal','logrank']),gate(['accuracy'])
            results[panel+'-'+label]=r
            return r[0]
        base=status('ordinary-full')==1
        d=dict(full_beats_ordinary=base)
        for control in CONTROLS:
            beats=status(control+'-full')==1
            gains=status('ordinary-'+control)==1
            close=all(float(rows[panel,prefix+control+'-full',m]['hi'])<.001 for m in ('cal','logrank'))
            d['full_beats_'+control]=beats
            d[control+'_recovers']=gains and close
        d['context_supported']=base and all(d['full_beats_'+c] for c in CONTROLS)
        flags[panel+'-'+arch+'-'+dep]=d
    for dep in ('blend','neural'):
        block=[v for k,v in flags.items() if k.endswith('-'+dep)]
        assert len(block)==4
        flags['all-'+dep]={k:all(d[k] for d in block) for k in block[0]}
    return results,flags


def fixture():
    from infer import fixture as synthetic
    t=synthetic()
    r,d=decide(t['tests'],t['margins'])
    assert d['all-blend']['context_supported'] and not d['all-blend']['unigram_recovers']
    for rows in [t['tests'],t['margins']]:
        for row in rows:
            if row['contrast'].endswith('-unigram-full'):
                for k in ['estimate','lo','hi']:
                    if k in row:row[k]=.0007
            if row['contrast'].endswith('-ordinary-unigram'):
                for k in ['estimate','lo','hi']:
                    if k in row:row[k]=.002
    r,d=decide(t['tests'],t['margins'])
    assert d['all-blend']['unigram_recovers'] and not d['all-blend']['context_supported']
    next(r for r in t['tests'] if r['contrast']=='radial-blend-unigram-full' and r['metric']=='logrank')['hi']=.001
    assert not decide(t['tests'],t['margins'])[1]['all-blend']['unigram_recovers']
    print('Checked superiority, recovery and strict margin handling independently of accuracy.')

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:fixture()
    elif not sys.argv[1:]:
        with open('tests.csv') as f,open('margins.csv') as g:
            for table in decide(list(csv.DictReader(f)),list(csv.DictReader(g))):
                for k,v in table.items():print(k,v)
    else:raise SystemExit('Use --self-test or no arguments')
