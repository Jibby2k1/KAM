"""Check frozen ordinary controls before opening the gradient pilot."""
import ast
import hashlib
import io
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Run replay verification with assertions enabled.')

N=len(np.load('fresh.npy'))
assert N==1024
root = Path('receipts')
steps = (0, 32, 128, 512, 1024, 1536, 2048, 3072, 4096)
rules = ('proper','hybrid')
accounts = ('uf-dsi', 'joel.harley', 'uf-sps', 'bala1s')


def path(i, rule):
    rule = rule.lower()
    assert 0 <= i < 48 and rule in rules
    folder = root
    width = ('local','full')[i // 48]
    arch = ('dot', 'radial')[i % 48 // 24]
    return folder / f'{width}-{rule}{arch}-{50411+i%6}-{i%24//6}-L.npz'


def names(i):
    return [path(i, rule).name for rule in rules]+[f'mix-{i}.npz']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(file):
    rows = [line.split('  ', 1) for line in file.read_text().splitlines()]
    entries = {str(Path(name)): value for value, name in rows}
    assert len(entries) == len(rows) and entries
    return entries


def read(p,expected=None):
    p = Path(p)
    data = p.read_bytes()
    if expected is not None:assert digest(data)==expected,p.name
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
    return np.array([digest(np.random.default_rng(50421+order*4+j).permutation(32768)
                            .astype('<i8').tobytes()) for j in range(4)])


def initial(z, label, hashes, count, rule):
    assert z['count'] == count, label
    np.testing.assert_array_equal(z['epochs'], hashes)
    assert z['trace'].shape == (9,) and z['rows'].shape == (4096, 7)
    assert 0 < z['fit_seconds'] <= z['all_seconds']
    for key in z.files:
        a = z[key]
        if a.dtype.kind == 'f':
            assert np.isfinite(a).all(), (label, key)
    for step in steps:
        assert z[f'score{step}'].shape == (N, 16)
        assert z[f'gram{step}'].shape == (2, 32, 32)
    for key in [f'dev{j}' for j in steps] + ([] if rule == 'l' else ['altdev2048','altdev4096']):
        diag = z[key]
        assert diag.shape == (6,) and .5 <= diag[0] <= 2 and diag[2] <= diag[1]+2e-6
    shared = z['init'] if rule == 'l' else z['shared']
    if rule != 'l':
        assert z['alt2048'].shape == z['alt4096'].shape == (N, 16)
        assert z['grads'].shape == (4096, 6) and z['scales'].shape == (9, 6)
        assert (z['scales'][0] == 0).all()
        for step in steps:
            assert z[f'geometry{step}'].shape == (2, 3, 5)
        if rule == 'ss':
            for j in (2048,4096):
                a = z[f'sensitivity{j}']
                assert a.shape == (N, 15)
                assert (a[:,3]+a[:,6]<=a[:,9]+1e-9).all()
                np.testing.assert_allclose(a[:,8]-a[:,3],-a[:,2],atol=1e-9,rtol=0)
                assert (a[:, 0]+1e-9 >= a[:, 1]).all() and (a[:, 0]+1e-9 >= a[:, 3]).all()
                np.testing.assert_allclose(a[:, 5], z[f'score{j}'][:, 1], atol=1e-10, rtol=0)
    # The common parameters are comparable even when the attention masks differ.
    weights = [shared, z['head'], z['epochs'], z['count'], z['init'], z['trace'][0]]
    # These quantities depend on the mask, so only compare them within one study.
    activations = [z[k] for k in ('dev0', 'score0', 'gram0')]
    return weights, activations


def equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def check_inputs():
    import json
    old=Path('../xpiececountmix-v1')
    snapshot=old/'SNAPSHOT.sha256'
    assert digest(snapshot.read_bytes())=='1be4d3e55722ef8f0498a3592267df70808ea18b83e1a30614708e4f24b97ebe'
    frozen=manifest(snapshot)
    for name in ('fresh.npy','shared.sha256','reference.py'):
        assert digest(Path(name).read_bytes())==frozen[name]
    for name in ('RUN.sha256','cells.csv'):
        assert digest((old/name).read_bytes())==frozen[name]
    run=manifest(Path('RUN.sha256'))
    for name,h in manifest(old/'RUN.sha256').items():
        if name not in ('run.py','PLAN.md','cut.sbatch','mix.py'):
            assert run[name]==h,name
    for name,h in manifest(Path('LOCAL.sha256')).items():
        assert digest(Path(name).read_bytes())==h,name
    assert Path('RUN.sha256').read_bytes()==(root/'RUN.sha256').read_bytes()
    obj=json.loads(Path('crossfit.json').read_text())
    assert obj['targets']==4915200
    assert digest(Path('crossfit.npy').read_bytes())==obj['log_sha256']=='f3443e7afa0280bedbbc4fe0677bb54465ce7f5f3ab57443faabb3f187b469fd'
    assert [r['fold'] for r in obj['checks']]==list(range(4))
    assert all((r['fit'],r['held'])==(24576,8192) and r['max_error']<1e-12 for r in obj['checks'])
    for file,h in obj['inputs'].items():
        assert digest(Path(file).read_bytes())==h
    return old,frozen,digest(np.load('crossfit.npy').astype('<f8').tobytes())


def verified():
    old,frozen,oof=check_inputs()
    jobs,seconds=accounting()
    x=np.empty((6,4,2,7,N,4))
    weights=np.empty((6,4,2,2,9,2))
    temp=np.empty((48,3))
    for i in range(48):
        a=i%6,i%24//6,i//24
        hist=root/path(i,'proper').name.replace('-proper','-cc')
        blend=root/f'mix-{i}.npz'
        with read(old/hist,frozen[str(hist)]) as orig,read(old/blend,frozen[str(blend)]) as fixed:
            wt,act=initial(orig,hist,schedule(a[1]),1712004,'cc')
            assert fixed['task']==i and fixed['beta'][2]==orig['dev4096'][0]
            temp[i,0]=fixed['beta'][0]
            x[a][[0,1,4]]=fixed['score'][[0,2,4]]
            np.testing.assert_allclose(x[a][1],orig['score4096'][:,[1,3,2,4]],rtol=0,atol=1e-10)
            for j,r in enumerate(rules):
                p=path(i,r)
                with read(p) as z:
                    init,base=initial(z,p,schedule(a[1]),1712004,'cc')
                    equal(init+base,wt+act)
                    assert z['oof_sha']==oof
                    assert z['weights'].dtype==np.float64 and z['weights'].shape==(9,2)
                    weights[a][j]=z['weights']
                    temp[i,j+1]=z['dev4096'][0]
                    x[a][j+2]=z['score4096'][:,[1,3,2,4]]
    np.testing.assert_allclose(weights[:,:,:,0,0],weights[:,:,:,1,0],rtol=0,atol=1e-12)
    assert weights.min()>=0 and weights[...,0].max()<=1 and weights[...,1].max()<=.5+1e-12
    for i in range(48):
        a=i%6,i%24//6,i//24
        with read(root/f'mix-{i}.npz') as f:
            assert f['task']==i
            np.testing.assert_array_equal(f['beta'],temp[i])
            scores=f['score']
            assert scores.dtype==np.float64 and scores.shape==(5,N,4)
            np.testing.assert_array_equal(scores[0],x[a][0])
            np.testing.assert_array_equal(scores[0],x[0,0,0,0])
            np.testing.assert_allclose(scores[1:3],x[a][2:4],atol=1e-10,rtol=0)
            x[a][5:7]=scores[3:5]
    assert np.isfinite(x).all()
    assert (x[:,:,:,4:,:,0]<=(x[:,:,:,0:1,:,0]+x[:,:,:,1:4,:,0])/2+1e-10).all()
    assert (x[...,:2]>=0).all() and (x[...,1]<=x[...,0]+1e-10).all()
    assert (x[...,2:]>=0).all() and (x[...,2:]<=1).all()
    assert (x[...,2]<=x[...,3]+1e-10).all()
    print('Verified 96 gradient fits, 48 archived baselines and paired mixtures.',jobs,'jobs',seconds,'L4 seconds')
    return x,weights


def load():return verified()[0]


if __name__=='__main__':verified()
