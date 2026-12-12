"""Verify the released aggregates without access to any text or GPU."""
import json, hashlib
from pathlib import Path
from math import exp, isclose
P=Path(__file__).parent
def read(path):return json.loads((P/path).read_bytes())
def check(a,b):assert isclose(a,b,rel_tol=1e-10,abs_tol=2e-10),(a,b)
def audit():
    r=read("responsibility/AGG.json")
    t=read("responsibility/TRAJECTORY.json")
    b=read("binding/AGG.json")
    m=read("binding/competition.json")
    n=read("binding/natural.json")
    sizes=read("packed/sizes.json")
    packed=read("packed/aggregate.json")
    count=read("responsibility/SUMMARY.json")
    for path,obj in [('responsibility',r),('binding',b)]:
        for f,k in [('PROTOCOL.md','protocol'),('reduce.py','reducer_sha256' if path=='responsibility' else 'reducer')]:
            assert hashlib.sha256((P/path/f).read_bytes()).hexdigest()==obj[k]
    assert len(read("revisionhistory/evidence.json")["estimates"])==39
    for f,key in [('COMPETITION.md',m),('NATURAL.md',n)]:
        assert hashlib.sha256((P/'binding'/f).read_bytes()).hexdigest()==key['plan']
    for row in sizes.values():
        assert 20+5*sum(row['pairs'])+4*sum(row['escapes'])==row['bytes']<=631038*4
    assert sizes['two1']['bytes']==2214231 and sizes['two1']['arrays']==8673136
    for panel,N,G,R,U in [('held',98304,384,811,362),('joss',164288,227,1626,227)]:
        assert r[panel]['targets']==t[panel]['counts']['all']==packed[panel]['tokens']==N
        assert r[panel]['groups']==packed[panel]['groups']==G
        assert len(r[panel]['tests'])==18 and not any(r[panel]['decision' if panel=='held' else 'sensitivity_pattern']['joint'].values())
        for q,by_arm in r[panel]['scores'].items():
            for x,times in by_arm.items():
                for age,scores in times.items():
                    for s in scores.values():
                        check(s['ppl'],exp(s['nll']))
                        check(sum(s['seed_nll'])/8,s['nll'])
            g=t[panel]['savings'][q]['JM_vs_NM']
            for i,age in enumerate(r['ages']):
                gain=(by_arm['N'][str(age)]['M']['nll']-by_arm['J'][str(age)]['M']['nll'])*1000
                check(gain,sum(g[k]['per_total'][i] for k in ('hit','miss_active','miss_no_slot')))
                check(gain,g['hit']['per_total'][i]+g['miss']['per_total'][i])
            assert g['hit']['negative_seeds'][-1]==g['miss']['positive_seeds'][-1]==8
        for model in ('NB','JM'):
            s=packed[panel]['scores'][model]
            check(s['nll'],r[panel]['scores']['dot'][model[0]]['512'][model[1]]['nll'])
            assert s['gate']=='pass' and s['positive']==8 and s['adjusted'][0]>.001
        check(packed[panel]['scores']['two1']['nll'],count['panels'][panel]['nll'][2])
        local=read('countread/aggregate.json')[panel]
        assert local['tokens']==N and local['groups']==G and local['bare_max_error']==0
        check(local['scores']['B']['nll'],packed[panel]['scores']['two1']['nll'])
        for key,x in local['savings'].items():
            check(x['mean'],local['scores'][key[0]]['nll']-local['scores'][key[1]]['nll'])
            assert x['decision']=='positive' and x['adjusted'][0]>.001
        for name,parts in local['parts'].items():
            check(parts['hit']['contribution']+parts['miss']['contribution'],local['savings']['B'+name]['mean'])
            assert parts['hit']['tokens']==t[panel]['counts']['hit']
            assert parts['miss']['tokens']==t[panel]['counts']['miss_active']
            check(exp(local['scores'][name]['nll']),local['scores'][name]['ppl'])
        assert packed[panel]['max_error']==0
        sample=b[panel]
        assert len(sample['tests'])==16
        assert not any(x['response'] or x['practical'] for x in sample['gates'].values())
        assert sample['coverage']['all']==dict(rows=R,groups=U)
        assert min(sample['minimum_external_increment'].values())>0
        for reader,subs in sample['summary'].items():
            for fit,stats in subs['all'].items():
                for d,h,e in zip(stats['D'],stats['H'],stats['E']):check(d-h,e)
                if reader!='M':assert max(stats['complete'])==0
                else:
                    assert stats['complete'][0]==1
                    report=m[panel][fit]
                    assert report['trials']==R*8
                    check(stats['complete'][-1],1-report['failed']/(8*R))
                    assert report['failed']==n[panel]['measures'][fit]['failed_quartet']['total']
                    for sub in ('space','nonspace'):
                        check(subs[sub][fit]['complete'][-1],report['threshold'][sub]['complete'])
                    for entry in report['controls'].values():
                        assert entry['removed']+entry['kept']==report['failed']
                        check(1-entry['accuracy'],(entry['kept']+entry['introduced'])/(8*R))
        assert n[panel]['n']==sum(n[panel]['labels'][k] for k in ('V','W','other'))==R
        for fit,results in n[panel]['measures'].items():
            for k in ('original','tie'):
                z=results[k]
                check(z['V']+z['W'],z['mean'])
                check(sum(z['seeds'])/8,z['mean'])
    import csv
    def rows(file):
        with open(P/'supervision'/file,newline='') as stream:
            return list(csv.DictReader(stream))
    estimates=rows('estimates.csv')
    by_key={(x['panel'],x['query'],x['arm'],x['slice'],x['metric']):x for x in estimates}
    for key,x in by_key.items():
        if x['mean'] and x['seed1'] and x['seed2']:
            check(float(x['mean']),(float(x['seed1'])+float(x['seed2']))/2)
    for x in rows('decomposition.csv'):
        check(float(x['pair_saving']),float(x['size_term'])+float(x['interaction_term']))
    for q in ('dot','silu'):
        for panel,s,n in [('fit','exposed',8192),('held','all',811),('joss','all',1626)]:
            x=by_key[panel,q,'T',s,'complete']
            assert int(x['n'])==n and float(x['seed1'])==float(x['seed2'])==0
    for x in rows('paired.csv'):
        if x['metric']=='lm' and x['contrast']=='T-N':
            def value(arm):return float(by_key[x['panel'],x['query'],arm,'all','lm']['mean'])
            check(float(x['mean']),value('T')-value('N'))
            assert float(x['low'])>0
    print('Reader effects, threshold controls, count sizes and real-label comparisons verified.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    audit()
