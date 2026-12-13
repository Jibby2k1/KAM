"""Verify archived training and development geometry, then new CORDIS endpoints."""
import ast
import hashlib
import io
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Run replay verification with assertions enabled.')

archive=Path('../xpiecealign-v1')
root = Path('receipts')
steps = (0, 32, 128, 512, 1024, 1536, 2048)
rules = ('cc', 'cs')
accounts = ('uf-dsi', 'joel.harley', 'uf-sps')


def path(i, rule, historical=False):
    rule = rule.lower()
    assert 0 <= i < 96 and rule in rules
    folder = archive / 'receipts' if historical else root
    width = (192, 384)[i // 48]
    arch = ('dot', 'radial')[i % 48 // 24]
    return folder / f'{width}-{rule}{arch}-{50111+i%6}-{i%24//6}-L.npz'


def names(i):
    return [path(i, rule).name for rule in rules] + [f'reciprocal-{i}.npz']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(file):
    rows = [line.split('  ', 1) for line in file.read_text().splitlines()]
    entries = {str(Path(name)): value for value, name in rows}
    assert len(entries) == len(rows) and entries
    return entries


def read(p, expected=None):
    p = Path(p)
    data = p.read_bytes()
    if expected is not None:
        assert digest(data) == expected, p.name
    assert manifest(Path(str(p)+'.sha256')) == {p.name: digest(data)}, p.name
    return np.load(io.BytesIO(data), allow_pickle=False)


def check_seals():
    run = manifest(Path('RUN.sha256'))
    shared = manifest(Path('shared.sha256'))
    assert Path('RUN.sha256').read_bytes() == (root/'RUN.sha256').read_bytes()
    seals = manifest(Path('ANALYSIS.sha256'))
    assert 'RUN.sha256' in seals
    for name, value in seals.items():
        assert digest(Path(name).read_bytes()) == value, name
    for name, value in run.items():
        if name in shared:
            assert value == shared[name], name
        else:
            assert digest(Path(name).read_bytes()) == value, name

    intake=Path('../xpieceheadtransfer-v1/intake')
    seal=intake/'SEAL.sha256'
    assert digest(seal.read_bytes())=='2cf09b0c6f0317aee102ef2dc129e0f673d8bb2abb7da4d954f5cbd99d85f73f'
    frozen=manifest(seal)
    for name in ('fresh.npy','fresh-group.npy','fresh-shared.npy'):
        assert digest((intake/name).read_bytes())==frozen[name],name
    assert run['fresh.npy']==frozen['fresh.npy']
    assert run['patch.py']=='9a2bd036a281a45fea5714eb629a4b6c819486a56859d027ce631a45abe1d3d1'
    snap=archive/'SNAPSHOT.sha256'
    assert digest(snap.read_bytes())=='2f624dd36663aa44c7b58d808df499c817264d6c6289b50eb0f8e8c3164906a2'
    hashes=manifest(snap)
    for name in ('RUN.sha256','cells.csv','receipts/RUN.sha256'):
        assert digest((archive/name).read_bytes())==hashes[name]
    for name,value in manifest(archive/'RUN.sha256').items():
        if name not in ('patch.py','cut.sbatch','PLAN.md','fresh.npy','admit_capacity.py'):
            assert run[name]==value,name
    return hashes


def accounting():
    jobs = (root/'base.jobs').read_text().splitlines()
    records = [line.split('|') for line in (root/'base.accounting').read_text().splitlines()]
    by_job = {row[0]: row[1:] for row in records}
    assert 1 <= len(records) == len(by_job) == len(jobs) <= 96
    seconds, ids = 0, []
    for line in jobs:
        job, account, ix = line.split(' ', 2)
        assert job.isdigit() and account in accounts
        state, code, name, elapsed, resources = by_job.pop(job)
        assert state == 'COMPLETED' and code == '0:0' and name == account
        tres = dict(item.split('=', 1) for item in resources.split(','))
        assert tres['gres/gpu'] == tres['gres/gpu:l4'] == '1'
        assert int(elapsed) > 0
        seconds += int(elapsed)
        runs = ast.literal_eval(ix)
        assert isinstance(runs, list) and runs and all(type(i) is int for i in runs)
        ids.extend(runs)
        assert (root/f'slurm-{job}.out').read_text().splitlines() == [
            f+' complete' for i in runs for f in names(i)], job
    assert not by_job and sorted(ids) == list(range(96))
    assert {p.name for p in root.glob('*.npz')} == {f for i in ids for f in names(i)}
    return len(jobs), seconds


def schedule(order):
    return np.array([digest(np.random.default_rng(50121+order*2+j).permutation(32768)
                            .astype('<i8').tobytes()) for j in range(2)])


def target_fractions():
    # Independently reconstruct score column 9. This check catches wrong corpus
    # or many row-order errors. It cannot distinguish rows of equal rarity.
    shared=manifest(Path('shared.sha256'))
    freq=np.zeros(2046,dtype=np.int64)
    for name in ('newsfit.npy','medfit.npy'):
        p=Path('../xradial-scale-v1')/name
        assert digest(p.read_bytes())==shared[name]
        w=np.load(p,allow_pickle=False)
        assert w.shape==(16384,151)
        freq+=np.bincount(w[:,1:].ravel(),minlength=2046)
    assert freq.sum()==32768*150
    w=np.load('fresh.npy',allow_pickle=False)
    assert w.shape==(1024,151) and w.dtype==np.dtype('<i4')
    assert w.min()>=0 and w.max()<2046
    return (freq[w[:,1:]]<10).mean(1)


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0,equal_nan=False)


def panel_metrics(v,rare):
    assert v.shape==(1024,16) and v.dtype==np.float64 and np.isfinite(v).all()
    assert (v[:,[0,1,3]]>=0).all() and (v[:,3]<=np.log(2046)+1e-10).all()
    assert (v[:,[7,10,11,12,13,14,15]]>=-1e-10).all()
    assert (v[:,2]<=v[:,4]+1e-10).all()
    prob=v[:,[2,4,5,6,9]]
    assert (prob>=0).all() and (prob<=1).all()
    fractions=v[:,[2,5,6,9]]*150
    close(fractions,np.rint(fractions))
    close(v[:,9],rare)
    close(v[:,0]-v[:,1],v[:,8])
    close(v[:,1]-v[:,3],v[:,7])
    close(v[:,10:12]+v[:,12:14],v[:,[1,3]])
    close(v[:,14]+v[:,15],v[:,7])


def verify_fit(i,rule,hashes,rare):
    filename=path(i,rule)
    old=archive/filename
    with read(filename) as z,read(old,hashes[str(filename)]) as prev:
        np.testing.assert_array_equal(z['epochs'],schedule(i%24//6))
        assert z['trace'].shape==(7,) and z['rows'].shape==(2048,7)
        for name in ('trace','epochs','init','head','shared','count','altdev','rows',
                     'grads','scales',*[f'dev{j}' for j in steps],*[f'gram{j}' for j in steps]):
            np.testing.assert_array_equal(z[name],prev[name])
        key='score2048' if rule=='cc' else 'alt'
        for name in ('alt',*[f'score{j}' for j in steps]):
            panel_metrics(z[name],rare)
        return z['trace'],z['dev2048' if rule=='cc' else 'altdev'][0],z[key][:,[1,3]]


def controls(z,q):
    d=len(q)
    rng=np.random.Generator(np.random.PCG64(51071))
    perm=rng.permutation(d)
    signs=2*rng.integers(2,size=d,dtype=np.int64)-1
    np.testing.assert_array_equal(perm,z['permutation'])
    np.testing.assert_array_equal(signs,z['sign'])
    np.testing.assert_allclose(q,z['rotation'],atol=1e-11,rtol=0,equal_nan=False)
    np.testing.assert_array_equal(z['rotation'][np.ix_(perm,perm)]*np.outer(signs,signs),z['control'])
    for mat in (z['rotation'],z['control']):
        np.testing.assert_allclose(mat@mat.T,np.eye(d),rtol=0,atol=1e-11)
    np.testing.assert_array_equal(z['steps'],np.array([0.,1.,.5,-1.]))
    assert z['restored'].shape==(2,) and z['restored'].dtype==np.bool_ and z['restored'].all()
    err=z['reverse_error']
    assert err.shape==(2,2) and err.min()>=0 and err.max()<1e-6


def verified():
    hashes=check_seals()
    jobs,seconds=accounting()
    rare=target_fractions()
    checks=[[verify_fit(i,r,hashes,rare) for r in rules] for i in range(96)]
    loss=np.empty((6,4,2,2,2,2,4,1024))
    derivative=np.empty((6,4,2,2,2,2,1024))
    displacement=np.empty_like(derivative)
    for i in range(96):
        a=i%6,i%24//6,i//48,i%48//24
        previous=root/f'align-{i}.npz'
        with read(root/f'reciprocal-{i}.npz') as z,read(archive/previous,hashes[str(previous)]) as prev:
            assert z['task']==i
            d=(192,384)[i//48]
            assert z['rotation'].shape==z['control'].shape==(d,d)
            controls(z,prev['rotation'][0])
            for name in ('trace','beta','task','restored'):
                np.testing.assert_array_equal(z[name],prev[name])
            score=z['score']
            assert score.shape==(2,3,1024,2) and score.dtype==np.float64
            assert np.isfinite(score).all() and (score>=0).all()
            assert (score[...,1]<=score[...,0]+1e-10).all()
            assert (score[...,1]<=np.log(2046)+1e-10).all()
            for r,(trace,beta,own) in enumerate(checks[i]):
                close(score[r,0],own)
                np.testing.assert_array_equal(z['trace'][r],trace)
                assert z['beta'][r]==beta and .5<=beta<=2
            for name,target in [('loss',loss),('derivative',derivative),('displacement',displacement)]:
                v=z[name]
                assert v.shape==target[a].shape and v.dtype==np.float64 and np.isfinite(v).all()
                target[a]=v
            assert (loss[a]>=0).all() and (displacement[a]>=0).all()
            np.testing.assert_array_equal(loss[a][:,0,0],loss[a][:,1,0])
            close(loss[a][:,0,:2],score[:,1:3,:,0])
    print('Verified 96 pairs, controls, directional checks and CORDIS own, donor and aligned endpoints.',
          jobs,'jobs',seconds,'L4 seconds')
    return loss,derivative,displacement


def load():return verified()[0]


if __name__=='__main__':verified()
