"""Read-only replay of the 2x2 order crossing.

Run python -B replay.py --self-test for the 96-task in-memory fixture. It
checks pair coverage, schedule crossing, same-prefix identity, nonfinite
values, endpoint collisions, metric order and common clean subtraction.
Run without flags after collection to check sealed inputs, ledger and data.

load() returns (remote, cost). Leading axes are start, scorer, prefix, suffix.
Remote adds time, layer, head. Cost adds layer, head, report, metric and is the
final suppressed minus clean difference in calibrated NLL and natural log rank.
"""
import ast
import hashlib
import io
from pathlib import Path
import re
import sys
import numpy as np

if not __debug__:raise RuntimeError('Enable assertions for replay.')
root=Path('receipts')
old=Path('../xpieceheadtime-v1')
steps=(0,32,128,512,1024,1536,2048)
accounts=('uf-sps','uf-dsi','joel.harley')
fields=('score','dev','suppressed','gram')
keys={'epochs','init','head','count','rows','recent_mass','trace','fit_seconds','all_seconds',
      *(f'{k}{s}' for k in fields for s in steps)}

def coordinates(i):
    assert type(i) is int and 0<=i<96
    return i%12,i//48,i%48//24,i%24//12

def path(i):
    seed,a,p,s=coordinates(i)
    scorer=('dot','radial')[a]
    return root/f'recent-l{scorer}-{53901+seed}-{2*p+s}-L.npz'

def digest(b):
    return hashlib.sha256(b).hexdigest()

def manifest(p):
    rows=[line.split('  ',1) for line in p.read_text().splitlines()]
    values={str(Path(name)):h for h,name in rows}
    assert len(values)==len(rows) and values and all(re.fullmatch('[0-9a-f]{64}',h) for h in values.values())
    return values

def check_seals():
    run=manifest(Path('RUN.sha256'))
    items=manifest(Path('ANALYSIS.sha256'))
    assert {'RUN.sha256','replay.py'}<=items.keys()
    assert {'schedule.py','run.py','fresh.npy','shared.sha256'}<=run.keys()
    assert Path('RUN.sha256').read_bytes()==(root/'RUN.sha256').read_bytes()
    for name,h in items.items():assert digest(Path(name).read_bytes())==h,name
    shared=manifest(Path('shared.sha256'))
    for name,h in run.items():
        if name in shared:assert shared[name]==h,name
        else:assert digest(Path(name).read_bytes())==h,name
    assert digest((old/'RUN.sha256').read_bytes())=='7ef036ff3312930fd62fb1886961eca626081d7567f5e2c274e1bf74236decad'
    for name,h in manifest(old/'RUN.sha256').items():
        if name not in ('run.py','cut.sbatch','admit_capacity.py','PLAN.md'):assert run[name]==h,name

def read(p):
    blob=p.read_bytes()
    assert manifest(Path(str(p)+'.sha256'))=={p.name:digest(blob)},p
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        assert len(z.files)==len(keys) and set(z.files)==keys
        return {k:z[k] for k in z.files}

def ledger(jobs,records,lines):
    by_job={r[0]:r[1:] for r in records}
    assert len(by_job)==len(records)==len(jobs)==48
    tasks=[];seconds=0
    for line in jobs:
        job,account,ix=line.split(' ',2)
        assert job.isdigit() and account in accounts and job in by_job
        state,code,name,elapsed,resources=by_job.pop(job)
        assert state=='COMPLETED' and code=='0:0' and name==account and int(elapsed)>0
        tres=dict(item.split('=',1) for item in resources.split(','))
        assert tres['gres/gpu']==tres['gres/gpu:l4']=='1'
        seconds+=int(elapsed)
        pair=ast.literal_eval(ix)
        assert isinstance(pair,list) and len(pair)==2 and all(type(i) is int for i in pair)
        assert sorted(pair)==[min(pair),min(pair)+48] and min(pair)<48
        assert lines(job)==[path(i).name+' complete' for i in pair],job
        tasks.extend(pair)
    assert not by_job and sorted(tasks)==list(range(96))
    return seconds

def accounting():
    jobs=(root/'base.jobs').read_text().splitlines()
    records=[line.split('|') for line in (root/'base.accounting').read_text().splitlines()]
    seconds=ledger(jobs,records,lambda j:(root/f'slurm-{j}.out').read_text().splitlines())
    assert set(root.glob('*.npz'))=={path(i) for i in range(96)}
    return seconds

def plans():
    from schedule import epochs
    result={}
    for s in range(12):
        blocks={}
        for p,t in np.ndindex(2,2):
            pair=epochs(53901+s,p*2+t)
            assert len(pair)==2
            for a in pair:
                assert a.shape==(32768,) and a.dtype.kind in 'iu'
                np.testing.assert_array_equal(np.sort(a),np.arange(32768))
            blocks[p,t]=np.concatenate(pair)
            result[s,p,t]=np.array([digest(a.astype('<i8').tobytes()) for a in pair])
        for region in (slice(0,4096),slice(4096,32768)):
            grouped=[sorted(map(tuple,b[region].reshape(-1,32))) for b in blocks.values()]
            assert all(pool==grouped[0] for pool in grouped)
        for i in (0,1):
            np.testing.assert_array_equal(blocks[i,0][:4096],blocks[i,1][:4096])
            np.testing.assert_array_equal(blocks[0,i][4096:],blocks[1,i][4096:])
        np.testing.assert_array_equal(np.sort(blocks[0,0][:4096]),np.sort(blocks[1,0][:4096]))
        np.testing.assert_array_equal(blocks[0,0][32768:],blocks[0,1][32768:])
        assert not np.array_equal(blocks[0,0][:4096],blocks[1,0][:4096])
        assert not np.array_equal(blocks[0,0][4096:],blocks[0,1][4096:])
    return result

def validate(z,expected):
    assert set(z)==keys and int(z['count'])==1711998
    assert z['trace'].shape==(7,) and z['rows'].shape==(2048,7)
    assert 0<float(z['fit_seconds'])<=float(z['all_seconds'])
    for v in [z['init'],z['head'],*z['trace']]:assert re.fullmatch('[a-f0-9]{64}',str(v))
    np.testing.assert_array_equal(z['epochs'],expected)
    for k,v in z.items():
        if np.asarray(v).dtype.kind=='f':assert np.isfinite(v).all(),k
    masses=z['recent_mass']
    assert masses.shape==(7,2,3,2) and masses.dtype==np.float64
    np.testing.assert_array_equal(masses[...,0],masses[...,1])
    assert masses.min()>=0 and masses.max()<=1+1e-6
    for j in steps:
        diag=z[f'dev{j}']
        assert diag.shape==(6,) and .5<=diag[0]<=2 and diag[2]<=diag[1]+2e-6
        assert z[f'gram{j}'].shape==(2,32,32)
        panel=z[f'score{j}']
        assert panel.shape==(1024,16) and panel.dtype==np.float64
        clean=panel[:,[1,3]]
        edits=z[f'suppressed{j}']
        assert edits.shape==(2,3,1024,2) and edits.dtype==np.float64
        for v in (clean,edits):
            assert v.min()>=0 and (v[...,1]<=v[...,0]+1e-10).all()
            assert (v[...,1]<=np.log(2046)+1e-10).all()
    return 1.-masses[...,0],edits-clean

def same_prefix(a,b,n):
    assert n in (0,128)
    t=steps.index(n)+1
    for k in ('init','head','count'):np.testing.assert_array_equal(a[k],b[k],err_msg=k)
    for k,size in [('rows',n),('trace',t),('recent_mass',t)]:
        np.testing.assert_array_equal(a[k][:size],b[k][:size],err_msg=k)
    for j in steps[:t]:
        for field in fields:
            name=f'{field}{j}'
            np.testing.assert_array_equal(a[name],b[name],err_msg=name)

def assemble(fetch,order_hashes):
    remote=np.empty((12,2,2,2,7,2,3))
    costs=np.empty((12,2,2,2,2,3,1024,2))
    finals=set();starts=set()
    for s in range(12):
        for a in range(2):
            for p,t in np.ndindex(2,2):
                i=48*a+12*(2*p+t)+s
                z=fetch(i)
                index=coordinates(i)
                assert index==(s,a,p,t)
                remote[index],costs[index]=validate(z,order_hashes[s,p,t])
                initialization=(str(z['init']),str(z['head']),str(z['trace'][0]))
                if a==p==t==0:
                    assert initialization not in starts
                    starts.add(initialization)
                    common=initialization
                assert initialization==common
                if p==t==0:first=z
                else:same_prefix(first,z,0)
                if t==0:prefix=z
                else:same_prefix(prefix,z,128)
                final=str(z['trace'][-1])
                assert final not in finals
                finals.add(final)
    assert len(finals)==96 and len(starts)==12
    assert np.isfinite(remote).all() and np.isfinite(costs).all()
    return remote,costs

def load():
    check_seals()
    seconds=accounting()
    result=assemble(lambda i:read(path(i)),plans())
    print('Verified 48 paired jobs, 96 distinct finals, 672 checkpoints and 48 exact prefix pairs through update 128.',seconds,'L4 seconds.')
    return result

def self_test():
    orders=plans()
    def reject(fn):
        try:fn()
        except AssertionError:return
        raise AssertionError('Corrupted fixture accepted')
    rows=[];jobs=[];logs={}
    for i in range(48):
        j=str(i+101);pair=[i,i+48]
        jobs.append(f'{j} uf-sps {pair}')
        rows.append([j,'COMPLETED','0:0','uf-sps','101','gres/gpu=1,gres/gpu:l4=1'])
        logs[j]=[path(k).name+' complete' for k in pair]
    assert ledger(jobs,rows,logs.__getitem__)==48*101
    reject(lambda:ledger([*jobs[:-1],jobs[0]],rows,logs.__getitem__))
    reject(lambda:ledger(jobs,rows,lambda j:logs[j][:1]))
    assert len({path(i) for i in range(96)})==96
    assert path(95).name=='recent-lradial-53912-3-L.npz'
    def fixture(i):
        s,a,p,t=coordinates(i)
        h=lambda *k:digest(str(k).encode())
        z=dict(init=h('init',s),head=h('head',s),count=np.array(1711998),
               rows=np.zeros((2048,7),dtype=np.float32),trace=[],recent_mass=np.ones((7,2,3,2)),
               epochs=orders[s,p,t],fit_seconds=np.array(1.),all_seconds=np.array(2.))
        z['rows'][:128]=s+a+p
        z['rows'][128:]=i
        for k,j in enumerate(steps):
            stage=s if j==0 else (i-12*t if j<=128 else i)
            z['trace'].append(h(j,stage))
            z['recent_mass'][k]*=.5+stage/256
            z[f'dev{j}']=np.array([1.,4.,3.,0.,1.,2.])
            z[f'gram{j}']=np.zeros((2,32,32))
            score=z[f'score{j}']=np.zeros((1024,16))
            score[:,1]=4.;score[:,3]=2.
            z[f'suppressed{j}']=np.broadcast_to([4.+(stage+1)/256,1.5],(2,3,1024,2)).copy()
        z['trace']=np.array(z['trace'])
        return z
    m,c=assemble(fixture,orders)
    assert m.shape==(12,2,2,2,7,2,3) and c.shape==(12,2,2,2,2,3,1024,2)
    for i in range(96):
        ix=coordinates(i)
        np.testing.assert_array_equal(m[ix][-1],.5-i/256)
        np.testing.assert_array_equal(c[ix][...,0],(i+1)/256)
        np.testing.assert_array_equal(c[ix][...,1],-.5)
    for field,idx,val in [('score128',(3,1),4.2),('suppressed32',(1,2,999,0),5.),
                          ('rows',(127,6),.5),('trace',2,digest(b'error')),
                          ('recent_mass',(5,0,2,0),np.nan),('trace',6,fixture(0)['trace'][-1])]:
        def changed(i):
            z=fixture(i)
            if i==12:z[field][idx]=val
            return z
        reject(lambda:assemble(changed,orders))
    reject(lambda:validate(fixture(0),orders[0,0,1]))
    print('Passed all 48 paired jobs, 96 synthetic paths, 672 checkpoints, axis and metric checks. Rejected duplicate or truncated jobs, wrong epochs, changed prefix rows, hashes, scores and suppressions, nonfinite mass and identical finals.')

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:self_test()
    elif not sys.argv[1:]:load()
    else:raise SystemExit('Use --self-test or no arguments.')
