"""Read-only audit. Requires archived traces and the two local study directories."""
import ast
import csv
import hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'xpiececostvector-v1'
SEEDS = range(46101,46110)
METRICS = ('turn','energy','projected','dominance','loss')


def check(p,d):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==d,p


def manifest(p):
    items=[line.split(maxsplit=1) for line in p.read_text().splitlines()]
    result={str(Path(name)):digest for digest,name in items}
    assert len(items)==len(result)
    return result


def close(a,b,tol=1e-11):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def inputs():
    check(HERE/'RUN.sha256','3c4e8948415c3efcfa048e570260f21855c9a69b7ec792cb2cca0772e34d4105')
    check(OLD/'SNAPSHOT.sha256','26c00c5adea20279a5a0df11c139685746d35a3f74e4c5718935d385616a4592')
    old=manifest(OLD/'SNAPSHOT.sha256')
    for k in ['RUN.sha256','angle_bound.csv']:
        check(OLD/k,old[k])
    prior=manifest(OLD/'RUN.sha256')
    current=manifest(HERE/'RUN.sha256')
    shared=manifest(HERE/'shared.sha256')
    assert set(current)==set(prior)|{'tap.py'}
    for k,d in current.items():
        if k not in ('run.py','train.py','PLAN.md','tap.py','cut.sbatch','admit.py'):
            assert prior[k]==d
        if k in shared:
            assert shared[k]==d
        else:
            check(HERE/k,d)
    return old


def accounting():
    r=HERE/'receipts'
    assert (r/'RUN.sha256').read_bytes()==(HERE/'RUN.sha256').read_bytes()
    jobs=(r/'base.jobs').read_text().splitlines()
    assert jobs==(HERE/'submitted.log').read_text().splitlines()[2:]
    rows=[x.split('|') for x in (r/'base.accounting').read_text().splitlines()]
    accounts={row[0]:row for row in rows}
    assert len(accounts)==len(rows)==len(jobs)<=8
    assert sum(row[3]=='uf-sps' for row in rows)<=2
    ids=[]
    for entry in jobs:
        job,account,parts=entry.split(' ',2)
        _,status,exitcode,charged,seconds,alloc=accounts.pop(job)
        assert status=='COMPLETED' and exitcode=='0:0' and int(seconds)>0
        assert charged in ['uf-dsi','uf-sps','joel.harley']
        if account!=charged:
            assert f'{job} PENDING {charged} ' in (HERE/'reassignment.log').read_text()
        assert {'gres/gpu=1','gres/gpu:l4=1'}.issubset(alloc.split(','))
        tasks=ast.literal_eval(parts)
        ids.extend(tasks)
        expected=[f"radial-{46101+i%9}-{'IR'[i//9]}.npz complete" for i in tasks]
        assert (r/f'slurm-{job}.out').read_text().splitlines()==expected
    assert sorted(ids)==list(range(18)) and len(list(r.glob('*.npz')))==18
    print('Verified',len(rows),'jobs and',sum(int(row[4]) for row in rows),'L4 seconds')


def load(root,name,old):
    p=root/'receipts'/name
    side=p.with_suffix('.npz.sha256')
    if root==OLD:
        check(side,old[str(side.relative_to(OLD))])
    check(p,manifest(side)[name])
    return np.load(p,allow_pickle=False)


def taps(v,g):
    assert v.shape==(2048,3,21) and v.dtype==np.float64 and np.isfinite(v).all()
    n,c,a,o,b,s,r,e,ea,zx,zy,fx,fy,m,mf,mz,ma,zm,xx,xy,yy=v.transpose(2,0,1)
    for w in (n,a,o,b,zx,zy,fx,fy,zm):
        assert np.all((w>=0)&(w<=n)&(w==np.floor(w)))
    assert (n==4800).all() and (o<=a).all() and (a<=n-np.maximum(zx,zy)).all()
    assert np.all((fx>=zx)&(fy>=zy))
    for cnt,k in [(fx,5),(fy,6)]:
        close(cnt.sum(1),g[:,k]*14400,.002)
    close(c+s+r,n,1e-8)
    assert (s>=0).all() and (s<=2*b+1e-9).all() and (r>=-1e-9).all()
    assert (ea>=0).all() and (ea<=e+1e-30).all()
    close(m,n,.005)
    assert np.all((mz>=0)&(mz<=mf+1e-10)&(mf<=m+1e-10)&(ma>=0)&(ma<=m+1e-10))
    assert np.all((xx>=0)&(yy>=0)&(np.abs(xy)<=np.sqrt(xx*yy)*(1+1e-10)))
    # Necessary cosine ranges given exact zero and strict tail counts.
    q=np.sqrt(.5)
    assert np.all(c>=q*(n-a-zx-zy)-o-1e-8)
    assert np.all(c<=n-np.maximum(zx,zy)-a+q*(a-o)+1e-8)


def tables():
    rows={}
    for fn in ('by_start.csv','by_head.csv'):
        with (HERE/fn).open() as f:
            for row in csv.DictReader(f):
                key=(row['arm'],int(row['seed']),int(row['start']),int(row['end']),int(row.get('head',-1)))
                assert key not in rows
                rows[key]=row
    assert len(rows)==432
    return rows


def verify_table(v,seed,arm,rows):
    times=[0,32,128,512,1024,1536,2048]
    names=METRICS+('sign','residual','opposite','obtuse','mass_turn','zero','zero32','zero_mass','zero32_mass','zero_incoming','n')
    for start,end in zip(times,times[1:]):
        for head in (-1,0,1,2):
            row=rows.pop((arm,seed,start,end,head))
            raw=v[start:end] if head<0 else v[start:end,head]
            n,c,a,o,b,s,r,e,ea,_,zy,_,fy,m,mf,mz,ma,zm,xx,xy,yy=raw.reshape(-1,21).sum(0)
            numbers=[a/n,ea/e,1-xy/np.sqrt(xx*yy),(2*s+c)/n-1,(s+r)/n,s/n,r/n,b/n,o/n,ma/m,zy,fy,mz/m,mf/m,zm,n]
            close([float(row[k]) for k in names],numbers)


def measure(seed,arm,old,bounds,rows):
    name=f'radial-{seed}-{arm}.npz'
    with load(OLD,name,old) as ref,load(HERE,name,old) as cur:
        assert set(cur.files)==set(ref.files)|{'tap'}
        for k in ref.files:
            x,y=ref[k],cur[k]
            assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(name,k)
        v=cur['tap']
        g=ref['geometry'].astype(float)
        taps(v,g)
        verify_table(v,seed,arm,rows)
    w=g[-512:]
    oldcos=w[:,2].mean()
    z=w[:,5:7].sum(1).mean()
    threshold=.70710
    lower=max(0,(threshold-oldcos-1e-5-threshold*z)/(1+threshold))
    close([oldcos,z,lower],[float(bounds[(seed,arm)][k]) for k in ('cos','zero_union_upper','lower')])
    n,c,a,_,_,s,r,e,ea,_,_,fx,fy,_,_,_,_,_,xx,xy,yy=v[-512:].sum(0).sum(0)
    assert n==512*14400 and min(e,xx,yy)>0
    assert a/n>=lower
    # Recheck using the current reduction directly and a conservative zero-union bound.
    assert a/n+1e-12>=(threshold*n-c-threshold*(fx+fy))/(n*(1+threshold))
    return np.array([a/n,ea/e,1-xy/np.sqrt(xx*yy),(2*s+c)/n-1,(s+r)/n]),c/n-oldcos


def intervals(d):
    draws=200000
    ix=np.random.Generator(np.random.PCG64(49201)).integers(0,9,(draws,9))
    counts=np.stack([(ix==i).sum(1) for i in range(9)],axis=1)
    means=counts@d/9
    close(means[::5000],d[ix[::5000]].mean(1))
    means.sort(axis=0)
    def interpolate(p):
        h=(draws-1)*p
        j=int(h)
        return means[j]+(h-j)*(means[j+1]-means[j])
    return interpolate(.005),interpolate(.995)


def main():
    if not __debug__:
        raise RuntimeError('Use Python without optimization for this audit')
    old=inputs()
    accounting()
    with (OLD/'angle_bound.csv').open() as f:
        bounds={(int(r['seed']),r['arm']):r for r in csv.DictReader(f)}
    values={};errors=[];rows=tables()
    for s in SEEDS:
        for a in 'IR':
            values[s,a],gap=measure(s,a,old,bounds,rows)
            errors.append(gap)
    assert not rows
    print('Verified 108 by-start and 324 by-head summaries.')
    print('All 18 exact replays and empirical angle lower bounds passed.')
    print('Largest absolute final mean cosine difference from stored float diagnostics',max(map(abs,errors)))
    d=np.stack([values[s,'R']-values[s,'I'] for s in SEEDS])
    lo,hi=intervals(d)
    with (HERE/'tests.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==5 and {r['metric'] for r in rows}==set(METRICS)
    passed={}
    for j,key in enumerate(METRICS):
        row,=[r for r in rows if r['metric']==key]
        close([float(row[k]) for k in ('estimate','lo','hi')],[d[:,j].mean(),lo[j],hi[j]])
        wins=int(np.count_nonzero(d[:,j]>0))
        assert wins==int(row['wins']),key
        decision='win' if lo[j]>0 and wins>=8 else 'loss' if hi[j]<0 and np.sum(d[:,j]<0)>=8 else 'unresolved'
        assert decision==row['decision'],(key,decision)
        passed[key]=decision=='win'
    print('Verified five paired decisions with 200000 bootstrap draws.')
    print('Propagation passed',all(passed[k] for k in METRICS[:3]))
    print('Sign dominance passed',passed['dominance'] and passed['loss'])


if __name__=='__main__':
    main()
