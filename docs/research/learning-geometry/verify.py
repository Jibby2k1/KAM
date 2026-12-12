"""Offline consistency checks. Run with Python 3.10+ and NumPy, without -O."""
import hashlib,json,re
from pathlib import Path
import numpy as np
from math import exp
if not __debug__: raise RuntimeError('Assertions must be enabled')
P=Path(__file__).parent.resolve()
def read(f): return json.loads((P/f).read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def proofs():
    count=0
    for f in sorted(P.glob('*/*.lean')):
        text=f.read_text()
        assert not re.search(r'\b(axiom|admit|sorry|sorryAx)\b',text),f
        names=re.findall(r'^theorem (\w+)',text,re.M)
        requested=re.findall(r'^#print axioms (\S+)',text,re.M)
        rec=f.with_suffix('.audit').read_text()
        assert len(names)>0 and len(set(names))==len(names)
        assert '4.23.0' in rec and 'warningAsError=true' in rec
        assert sha(f) in rec and not re.search('sorryAx|error:|warning:',rec)
        got=re.findall(r"^'([^']+)' depends on axioms: \[(.*?)\]$",rec,re.M)
        assert [n.split('.')[-1] for n,x in got]==[n.split('.')[-1] for n in requested] and [n.split('.')[-1] for n in requested]==names,(f,names,got)
        for n,axioms in got:
            assert set(axioms.split(', ')) <= {'propext','Classical.choice','Quot.sound'},(f,n)
        count+=len(names)
    print(count,'statements have matching source hashes and standard axiom reports.')
def tables():
    for file in [*P.glob("*/SHA256SUMS"),*P.glob("*/INPUT.sha256"),P/'RELEASE.sha256']:
        if file.name=='RELEASE.sha256' and not file.exists():continue
        for line in file.read_text().splitlines():
            h,f=line.split(None,1)
            assert sha(file.parent/f)==h,(file,f)
    for f in P.glob('*/*.np*'):
        a=np.load(f,allow_pickle=False)
        for x in ([a] if isinstance(a,np.ndarray) else a.values()):
            if x.dtype.kind=='U':
                assert x.tolist()==['query','orbit','quad','orbit_quad']
            else:
                assert x.dtype.kind in 'iuf' and np.isfinite(x).all(),f
    data=read('rectangle/DECOMPOSITION.json')
    assert data['supported']=={'coefficient':False,'remaining':True}
    for o,d in data['results'].items():
        for a,age in d['panels'].items():
            for k,row in age.items():
                v={name:s['mean'] for name,s in row.items()}
                assert abs(v['coefficient']+v['remaining']-v['regret'])<1.e-8
                assert -1.e-8<v['floor']<=v['coefficient']+1.e-8
        assert d['margins']['remaining']['bounds'][0]>0
        for key in d['change']:
            end=d['panels']['512']
            assert abs(end['4'][key]['mean']-end['1'][key]['mean']-d['change'][key]['mean'])<1e-8
    s=read('rectangle/surfaces.json')
    for k in ['sgd','adam']:
        a=np.asarray(s[k]['surface'])/10000
        z=np.asarray(s[k]['path'])
        assert a.shape==(5,97,81) and z.shape==(5,2,129,4)
        assert np.isfinite(z).all() and np.all((z[:,1]>=0)&(z[:,1]<=1))
        for i in (64,96,128):
            u=2**((i-64)//32)
            for j in range(4):
                x=48+8*u*(1 if j<2 else -1)
                y=40+16//u*(1 if j%2==0 else -1)
                np.testing.assert_allclose(a[:,x,y],z[:,0,i,j],rtol=0,atol=.000051)
    assert [round(s['adam']['path'][-1][1][i][1]*100,2) for i in [64,128]]==[39.38,56.62]
    for name,ppl in [('Web',29.953),('APNIC',31.812),('DataCite',31.917)]:
        p=read('lookup/scores.json')['panels'][name]['115']
        assert abs(exp(p['loss']['copy']['mean'])-ppl)<.00051
    j=read('publisher/scores.json')
    r=j['scopes']['date']
    assert r['groups']==227 and r['targets']==306649 and len(r['contrasts'])==9
    assert r['hits']+r['misses']==r['targets'] and all(j['decision'].values())
    for k,t in r['contrasts'].items():
        left,right=k.split('_vs_')
        a,b=(r['arms'][m]['nll']['mean'] for m in (left,right))
        assert abs(1000*(b-a)-t['mean'])<1e-9 and t['adjusted'][0]>0
        assert min(t['seeds'])>=(0.1 if left=='adaptive' else 0) and min(t['seeds'])>0
    assert max(map(abs,r['contrasts']['adaptive_vs_copy']['per_miss']['seeds']))<1e-8
    hosts=read('host/scores.json')
    assert all(hosts['decision'].values())
    assert sum(p['targets'] for p in hosts['panels'].values())==229299
    assert sum(p['groups'] for p in hosts['panels'].values())==960
    assert sum(p['overall'] for p in read('host/hosts.json').values())==920
    print('Score identities, measured map, direct evaluations and perplexities verified.')
if __name__=='__main__':
    import runpy
    runpy.run_path(str(P / 'matched-distance' / 'check.py'), run_name='__main__')
    runpy.run_path(str(P / 'policy-exchange' / 'check.py'), run_name='__main__')
    runpy.run_path(str(P / 'space-attachment' / 'check.py'), run_name='__main__')
    runpy.run_path(str(P / 'block-reliance' / 'check.py'), run_name='__main__')
    runpy.run_path(str(P / 'blend-bound' / 'check.py'), run_name='__main__')
    runpy.run_path(str(P / 'copy-optimum' / 'check.py'), run_name='__main__')
    runpy.run_path(str(P / 'brown-copy' / 'check.py'), run_name='__main__')
    runpy.run_path(str(P / 'byte-pointer' / 'check.py'), run_name='__main__')
    runpy.run_path(str(P / 'byte-readers' / 'check.py'), run_name='__main__')
    from check_readers import audit
    proofs()
    tables()
    audit()
