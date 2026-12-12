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
    hist=read('historical/aggregate.json')
    eras=read('historical/eras.json')
    assert hist['pass'] and hist['families']==27 and hist['tokens']==hist['windows']*64==40640
    assert eras['positive_groups']==[20,23,27] and min(eras['deletions']['5']['low'])>0
    for i,key in enumerate(('BM','CM','SM')):
        s=hist['savings'][key]
        check(s['mean'],hist['scores'][key[0]]['nll']-hist['scores']['M']['nll'])
        check(1000*s['mean'],eras['mean'][i])
        assert s['adjusted'][0]>.001 and s['decision']=='pass'
        for k in (3,5):assert eras['blocks'][str(k)]['adjusted'][i][0]>0
    for v in hist['scores'].values():check(exp(v['nll']),v['ppl'])
    geometry=read('preference/geometry.json')
    assert geometry['plan']==hashlib.sha256((P/'preference/PLAN.md').read_bytes()).hexdigest()
    for key,n in [('exposed',8192),('held',811),('nonspace',154),('joss',1626)]:
        for query in ('dot','silu'):
            for seed in (8411,8412):
                record=geometry[str(seed)][key][query+'T']
                assert record['rows']==n and record['actual']==0
                assert max(record['centered'],record['actual'])<=record['oracle'][0]
                assert sorted(record['oracle'],reverse=True)==record['oracle']
                if key in ('nonspace','held'):assert record['oracle'][1]==0
    for q,num in [('dot',1),('silu',0)]:
        assert sum(geometry[s]['held'][q+'T']['oracle'][0] for s in ('8411','8412'))==num
    with open(P/'factors/scores.csv',newline='') as f:
        fixed=[x for x in csv.DictReader(f) if x['split']=='test' and x['arm']=='B' and int(x['step']) in (64,256)]
    assert len(fixed)==4 and all(float(x['seed8411'])==1 and float(x['seed8412'])==(int(x['step'])==256) for x in fixed)
    with open(P/'exposure/scores.csv',newline='') as f:
        fixed={(r['query'],r['arm']):r for r in csv.DictReader(f) if r['panel']=='test' and r['step']=='256'}
    for arm in ('11','18','81','88'):
        gap=[]
        for q in ('dot','silu'):
            x=fixed[q,arm]
            check(float(x['mean']),sum(float(x[str(s)]) for s in range(8511,8517))/6)
        for s in range(8511,8517):
            gap.append(float(fixed['silu',arm][str(s)])-float(fixed['dot',arm][str(s)]))
        if arm[0]=='8':
            assert sum(m>0 for m in gap)==5 and gap.count(0)==1
        assert round(100*sum(gap)/6,2)=={'11':2.34,'18':0.,'81':14.13,'88':4.92}[arm]
    with open(P/'exposure/effects.csv',newline='') as f:
        for x in csv.DictReader(f):
            if x['contrast']=='interaction':
                def rate(arm):return float(fixed[x['query'],arm]['mean'])
                check(float(x['estimate']),(rate('88')-rate('18'))-(rate('81')-rate('11')))
                assert float(x['low'])>0 and x['flag']=='True'
    result=read('randomization/aggregate.json')
    assert result['source']==hashlib.sha256((P/'randomization/measure.py').read_bytes()).hexdigest()
    web=read('freshhosts/aggregate.json')['held']
    for key,panel in [('web',web),('historical',hist)]:
        item=result[key]
        m=item['metrics']
        assert item['tokens']==sum(r['tokens'] for r in item['parts'].values())==panel['tokens']
        assert item['max_error']<1e-9
        for field,k in [('target','C'),('half_vs_true','S')]:
            assert abs((panel['scores'][k]['nll']-panel['scores']['M']['nll'])*1000-m[field]['mean'])<2e-6
        for k,row in m.items():check(sum(r['contribution'][k] for r in item['parts'].values()),row['mean'])
        for kind in ('cyclic','subset'):
            gap=m[kind+'_total']['mean']
            noise=m[kind+'_noise']['mean']
            assert noise>=0
            check(noise+m['target']['mean'],gap)
            check(noise/gap,item['noise_fraction'][kind])
            check(gap+m[kind+'_half_excess']['mean'],m['half_vs_true']['mean'])
    print('Reader effects, threshold controls, count sizes and real-label comparisons verified.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    audit()
