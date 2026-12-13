"""Replay recent plain decoders before evaluating matched edits."""
import ast
import hashlib
import io
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Run replay verification with assertions enabled.')

old=Path('../xpiecedistant-v1')
root = Path('receipts')
steps = (0, 32, 128, 512, 1024, 1536, 2048)
rules = ('l', 'ss', 'cc')
accounts = ('uf-dsi', 'joel.harley', 'uf-sps', 'bala1s')


def path(i):
    arch=('dot','radial')[i//24]
    return root/f'recent-l{arch}-{50111+i%6}-{i%24//6}-L.npz'


def names(i):
    return [path(i).name,f'headmatch-{i}.npz']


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


def accounting():
    jobs = (root/'base.jobs').read_text().splitlines()
    records = [line.split('|') for line in (root/'base.accounting').read_text().splitlines()]
    by_job = {row[0]: row[1:] for row in records}
    assert 1 <= len(records) == len(by_job) == len(jobs) <= 48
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
    assert not by_job and sorted(ids) == list(range(48))
    assert {p.name for p in root.glob('*.npz')} == {f for i in ids for f in names(i)}
    return len(jobs), seconds


def schedule(order):
    return np.array([digest(np.random.default_rng(50121+order*2+j).permutation(32768)
                            .astype('<i8').tobytes()) for j in range(2)])


def verified():
    snapshot=old/'SNAPSHOT.sha256'
    assert digest(snapshot.read_bytes())=='aa4ab059b24c91f8a8530c409ad227bc3fca851faa48e80e9fc3ad5734390488'
    frozen=manifest(snapshot)
    assert digest((old/'RUN.sha256').read_bytes())==frozen['RUN.sha256']
    assert digest((old/'cells.csv').read_bytes())==frozen['cells.csv']
    for name,h in manifest(Path('ANALYSIS.sha256')).items():
        assert digest(Path(name).read_bytes())==h
    assert Path('RUN.sha256').read_bytes()==(root/'RUN.sha256').read_bytes()
    run=manifest(Path('RUN.sha256'))
    for name,h in manifest(old/'RUN.sha256').items():
        if name not in ('run.py','PLAN.md','cut.sbatch','admit.py','admit_capacity.py'):
            assert run[name]==h,name
    jobs,seconds=accounting()
    scores=np.empty((6,4,2,2,10,1024,2))
    dev=np.empty((6,4,2,2,3))
    sizes=np.empty((6,4,2,2,7,1024))
    rng=np.random.Generator(np.random.PCG64(51171))
    perm=np.arange(192)
    sign=-np.ones(192,dtype=np.int64)
    worst=0.
    baseline={}; traces={};temps={}
    for i in range(48):
        a=i%6,i%24//6,i//24
        p=path(i)
        with read(p) as z,read(old/p,frozen[str(p)]) as ref:
            assert z['count']==1711998 and z['rows'].shape==(2048,7)
            np.testing.assert_array_equal(z['epochs'],schedule(a[1]))
            for k in ('init','head','trace','count','epochs','rows','recent_mass',*[f'dev{j}' for j in steps]):
                np.testing.assert_array_equal(z[k],ref[k])
                if z[k].dtype.kind=='f':assert np.isfinite(z[k]).all()
            assert z['trace'].shape==(7,) and z['recent_mass'].shape==(7,2,3,2)
            traces[i]=z['trace']
            temps[i]=z['dev2048'][0]
            dev[a]=z['recent_mass'][-1,:,:,0]
            baseline[i]=ref['score2048'][:,[1,3]]
            np.testing.assert_allclose(z['score2048'][:,[1,3]],baseline[i],rtol=0,atol=1e-10,equal_nan=False)
    for i in range(48):
        a=i%6,i%24//6,i//24
        prior=root/f'distant-{i}.npz'
        with read(root/f'headmatch-{i}.npz') as z, read(old/prior,frozen[str(prior)]) as orig:
            for key in ('task','trace','heads','partner','dev_mass','beta'):
                np.testing.assert_array_equal(z[key],orig[key])
            np.testing.assert_array_equal(z['permutation'],perm)
            np.testing.assert_array_equal(z['sign'],sign)
            checks=z['cast_check']
            assert checks.shape==(3,) and np.isfinite(checks).all() and (checks[:2]>=0).all() and checks[2]<=0
            worst=max(worst,checks[0])
            assert z['task']==i and z['beta']==temps[i] and .5<=temps[i]<=2
            np.testing.assert_array_equal(z['trace'],traces[i])
            np.testing.assert_array_equal(z['partner'],np.arange(1024)^1)
            np.testing.assert_array_equal(z['dev_mass'],dev[a])
            np.testing.assert_array_equal(z['heads'],np.argsort(dev[a],axis=-1,kind='stable')[:,[0,2]])
            for k,n in [('sham',3),('restoration',9)]:
                assert z[k].dtype==np.bool_ and z[k].shape==(2,n) and z[k].all()
            values=z['score']
            assert values.shape==(2,10,1024,2) and values.dtype==np.float64
            assert np.isfinite(values).all() and (values>=0).all()
            assert (values[...,0]+1e-10>=values[...,1]).all() and (values[...,1]<=np.log(2046)+1e-10).all()
            np.testing.assert_array_equal(values[0,0],values[1,0])
            np.testing.assert_allclose(values[0,0],baseline[i],rtol=0,atol=1e-10)
            np.testing.assert_allclose(values[:,[0,1,2,9]],orig['score'][:,[0,1,2,5]],atol=1e-10,rtol=0)
            with read(Path('../xpieceheadmatch-v1')/root/f'headmatch-{i}.npz') as prev:
                idx=[0,1,2,3,4,7,8,9]
                np.testing.assert_allclose(values[:,idx],prev['score'][:,idx],rtol=0,atol=1e-10)
                np.testing.assert_array_equal(z['sizes'],prev['sizes'])
            g=z['sizes']
            assert g.shape==(2,7,1024) and g.dtype==np.float64 and np.isfinite(g).all()
            assert (g[:,:6]>=0).all() and (g[:,3:6]<=1+1e-12).all()
            assert (g[:,2]<=g[:,:2].min(axis=1)+1e-12).all() and (abs(g[:,6])<=g[:,5]+1e-10).all()
            scores[a]=values
            sizes[a]=g
    assert np.isfinite(dev).all() and dev.min()>=0 and dev.max()<=1+1e-6
    print('Verified 48 archived training traces, raw swaps, suppression, matched controls and restoration.',jobs,'jobs',seconds,'L4 seconds. Maximum norm discrepancy',worst)
    return scores,sizes


def load():return verified()[0]


if __name__=='__main__':verified()
