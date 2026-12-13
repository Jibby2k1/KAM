"""Read-only audit. Requires archived traces and the two local study directories."""
import ast
import csv
import hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'xpieceturn-v1'
SEEDS = range(46101,46110)
METRICS = ('I_CW','R_CW','I_VM','R_VM','RI_W','attenuation')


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
    check(HERE/'RUN.sha256','4736f1a5311975abf2237e364dc89797c29aab1512c1481acec1ceafa71636ea')
    check(OLD/'RUN.sha256','3c4e8948415c3efcfa048e570260f21855c9a69b7ec792cb2cca0772e34d4105')
    files=sorted((OLD/'receipts').glob('radial-*.npz.sha256'))
    assert len(files)==18
    assert hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()=='84cd8d8807cb334e883c9d51305ab43c98952f8a48cd1d17bda277e44f4debce'
    old={str(p.relative_to(OLD)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    prior=manifest(OLD/'RUN.sha256')
    current=manifest(HERE/'RUN.sha256')
    shared=manifest(HERE/'shared.sha256')
    assert set(current)==set(prior)|{'step.py'}
    for k,d in current.items():
        if k not in ('run.py','train.py','PLAN.md','step.py','cut.sbatch'):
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


def stage_fixture():
    # Compare the live implementation to a separate NumPy calculation.
    import torch
    from step import pretend
    torch.set_num_threads(1)
    rng=np.random.default_rng(51)
    for j in (0,1,127,1023,2047):
        weight=rng.normal(size=(192,192))
        grad=rng.normal(size=(2,192,192))
        live=rng.normal(size=(192,192))*.01
        m=rng.normal(size=(576,192)) if j else np.zeros((576,192))
        v=rng.uniform(.0001,.2,size=m.shape) if j else np.zeros_like(m)
        lr=.00017
        scale=.003
        state={'exp_avg':torch.tensor(m),'exp_avg_sq':torch.tensor(v)}
        w,s=pretend(torch.tensor(weight),state,torch.tensor(grad),j,lr,scale,torch.tensor(live))
        def norm(q):
            return np.sqrt((.95*v[192:384]+.05*q**2)/(1-.95**(j+1)))+1e-8
        alpha=lr/(1-.9**(j+1))
        def moment(q):
            return alpha*(.9*m[192:384]+.1*q)/norm(q)
        c=grad*scale
        update=moment(c)+weight*.01*lr
        expected=weight*(1-.01*lr)-moment(live)
        close(w.numpy(),expected)
        for row,z in zip(s.numpy(),[grad,c,.1*alpha*c/norm(c),.1*alpha*c/norm(live),moment(c),update,weight-(weight-update)]):
            x,y=z
            ref=[np.sum(x*x),np.sum(y*y),np.sum(x*y),np.sum((x-y)**2)]
            np.testing.assert_allclose(row,ref,atol=1e-12,rtol=1e-11)


def diagnostics(stages,errors,tap):
    assert stages.dtype==np.float64 and stages.shape==(2048,7,4)
    assert errors.shape==(2048,3)
    assert np.isfinite(stages).all() and np.isfinite(errors).all()
    assert np.all(errors>=0) and np.all(errors[:,:2]<=[1e-5,2e-7])
    assert np.all((errors[:,2]>0)&(errors[:,2]<=1))
    x,y,d,dist=stages.transpose(2,0,1)
    assert np.all((x>0)&(y>0)&(dist>=0))
    assert np.all(np.abs(d)<=np.sqrt(x*y)*(1+1e-10))
    assert np.all(np.abs(x+y-2*d-dist)<=1e-10*(x+y))
    # Weight-level G totals equal the previously recorded sum over heads.
    raw=tap[:,:,18:21].sum(1)
    scale=raw[:,0]+raw[:,2]
    assert np.all(np.abs(stages[:,0,:3]-raw[:,[0,2,1]])<=1e-9*scale[:,None])
    # Global clipping uses a shared multiplier. Check it before pooling.
    scaled=stages[:,0]*errors[:,2,None].astype(float)**2
    assert np.all(np.abs(stages[:,1]-scaled)<=1e-6*scaled[:,:2].sum(1)[:,None])
    # Decay is shared, so pairwise displacement is invariant up to rounding.
    assert np.all(np.abs(dist[:,4]-dist[:,5])<=1e-6*(x[:,4]+y[:,4]))
    # No inherited momentum before the first update.
    assert np.all(np.abs(stages[0,2]-stages[0,4])<=1e-6*(x[0,2]+y[0,2]))


def verify_tables(seed,arm,v,err,rows,checks):
    checkrow=checks.pop((seed,arm))
    close([float(checkrow[k]) for k in ('projection','weight','clipped')],
          [err[:,0].max(),err[:,1].max(),(err[:,2]<1).sum()])
    endpoints=[0,32,128,512,1024,1536,2048]
    for lo,hi in zip(endpoints,endpoints[1:]):
        for j,label in enumerate('GCVHMWF'):
            x,y,xy,diff=v[lo:hi,j].mean(axis=0)
            rms=np.sqrt(x+y-2*xy)
            expected=[1-(x+y-diff)/(2*np.sqrt(x*y)),rms/np.sqrt(.5*(x+y)),rms,np.sqrt(x),np.sqrt(y)]
            row=rows.pop((seed,arm,lo,hi,label))
            close([float(row[k]) for k in ('loss','relative','rms_change','norm_x','norm_y')],expected)


def measure(seed,arm,old,rows,checks):
    name=f'radial-{seed}-{arm}.npz'
    with load(OLD,name,old) as ref,load(HERE,name,old) as cur:
        assert set(cur.files)==set(ref.files)|{'stages','errors'}
        for k in ref.files:
            x,y=ref[k],cur[k]
            assert x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),(name,k)
        v=cur['stages']
        err=cur['errors']
        diagnostics(v,err,ref['tap'])
    verify_tables(seed,arm,v,err,rows,checks)
    x,y,d,diff=v[-512:].sum(0).T
    angular=1-(x+y-diff)/(2*np.sqrt(x*y))
    relative=np.sqrt(2*(x+y-2*d)/(x+y))
    close(angular,1-d/np.sqrt(x*y))
    close(relative,np.sqrt(2*diff/(x+y)))
    return dict(zip('GCVHMWF',angular)),err[:,:2].max(axis=0)


def intervals(d):
    draws=200000
    ix=np.random.Generator(np.random.PCG64(49202)).integers(0,9,(draws,9))
    counts=np.stack([(ix==i).sum(1) for i in range(9)],axis=1)
    means=counts@d/9
    close(means[::5000],d[ix[::5000]].mean(1))
    means.sort(axis=0)
    def interpolate(p):
        h=(draws-1)*p
        j=int(h)
        return means[j]+(h-j)*(means[j+1]-means[j])
    return interpolate(.025/6),interpolate(1-.025/6)


def main():
    if not __debug__:
        raise RuntimeError('Use Python without optimization for this audit')
    old=inputs()
    accounting()
    stage_fixture()
    with (HERE/'stages.csv').open() as f:
        lines=list(csv.DictReader(f))
        rows={(int(r['seed']),r['arm'],int(r['start']),int(r['end']),r['stage']):r for r in lines}
        assert len(lines)==len(rows)==756
    with (HERE/'checks.csv').open() as f:
        lines=list(csv.DictReader(f))
        checks={(int(r['seed']),r['arm']):r for r in lines}
        assert len(lines)==len(checks)==18
    errors=[];pairs=[]
    for seed in SEEDS:
        i,e=measure(seed,'I',old,rows,checks)
        r,f=measure(seed,'R',old,rows,checks)
        errors.extend([e,f])
        diff=r['W']-i['W']
        pairs.append([i['C']-i['W'],r['C']-r['W'],i['V']-i['M'],r['V']-r['M'],diff,r['C']-i['C']-diff])
    assert not rows and not checks
    print('Verified 756 stage rows and 18 check rows.')
    print('Verified all 18 original archives and 36864 updates. Maximum gradient and weight errors',np.max(errors,axis=0))
    d=np.asarray(pairs)
    lo,hi=intervals(d)
    with (HERE/'tests.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==6 and {r['metric'] for r in rows}==set(METRICS)
    passed={}
    for j,key in enumerate(METRICS):
        row,=[r for r in rows if r['metric']==key]
        close([float(row[k]) for k in ('estimate','lo','hi')],[d[:,j].mean(),lo[j],hi[j]])
        wins=int(np.count_nonzero(d[:,j]>0))
        assert wins==int(row['wins']),key
        decision='win' if lo[j]>0 and wins>=8 else 'loss' if hi[j]<0 and np.sum(d[:,j]<0)>=8 else 'unresolved'
        assert decision==row['decision'],(key,decision)
        passed[key]=decision=='win'
    print('Verified six paired decisions with 200000 bootstrap draws.')
    print('Damping passed',all(passed[k] for k in METRICS[:2]))
    print('Damping and momentum passed',all(passed[k] for k in METRICS[:4]))


if __name__=='__main__':
    main()
