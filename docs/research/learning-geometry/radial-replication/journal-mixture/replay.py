"""Authenticate journal transfer on the paired local four-pass trajectories."""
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
rules = ('ss', 'cc')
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
    if expected is not None: assert digest(data)==expected, p.name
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


def check_intake():
    intake=Path('intake')
    seal=intake/'SEAL.sha256'
    assert digest(seal.read_bytes())=='7c967360c2306bcf651b34446fda869790ba3d368492f9fc5b620f852ce2e4e2'
    for name,h in manifest(seal).items():
        assert digest((intake/name).read_bytes())==h
    assert Path('fresh.npy').read_bytes()==(intake/'fresh.npy').read_bytes()
    assert np.load('fresh.npy').shape==(1024,151)


def count_reference(beta):
    from reference import data, fit, prepare, solve
    model=fit(np.vstack([data('newsfit'),data('medfit')]))
    assert beta==solve(prepare(data('dev'),model)[0])
    cost,ranker=prepare(np.load('fresh.npy').astype(np.int64),model)
    nll,_=cost(beta)
    ranks=ranker()
    assert ranks.size==1024*150
    means=np.array([nll.mean(),np.log(ranks).mean(),(ranks==1).mean(),(1/ranks).mean()])
    return -nll, means


def validate_logs(logs,scores):
    assert logs.dtype==np.float64 and logs.shape==(3,N,150)
    assert np.isfinite(logs).all() and logs.max()<=0
    for k in range(5):
        if k<3:
            logprob=logs[k]
        else:
            # Recompute log mean with a shifted exponential, independent of GPU logaddexp.
            a,b=logs[0],logs[k-2]
            logprob=np.maximum(a,b)+np.log1p(np.exp(-np.abs(a-b)))-np.log(2.)
        np.testing.assert_allclose(-logprob.mean(1),scores[k,:,0],rtol=0,atol=1e-10)


def verified():
    """Validate all controls, then return paired scores in preregistered order."""
    import json
    old=Path('../xpiecefreshbudget-v1')
    for name,h in manifest(Path('LOCAL.sha256')).items():
        assert digest(Path(name).read_bytes())==h, name
    assert Path('RUN.sha256').read_bytes()==(root/'RUN.sha256').read_bytes()
    check_intake()
    snapshot=old/'SNAPSHOT.sha256'
    assert digest(snapshot.read_bytes())=='e29ee72e6555487e2fec2f7100d0e6ef3e8a5109c65aad1ad7a6a54d0eeb06af'
    frozen=manifest(snapshot)
    assert digest((old/'counts/scores.json').read_bytes())==frozen['counts/scores.json']
    assert digest(Path('reference.py').read_bytes())==frozen['counts/reference.py']
    assert digest((old/'RUN.sha256').read_bytes())==frozen['RUN.sha256']
    run=manifest(Path('RUN.sha256'))
    for name,h in manifest(old/'RUN.sha256').items():
        if name not in ('run.py','PLAN.md','cut.sbatch','admit.py','fresh.npy'):assert run[name]==h,name
    jobs,seconds=accounting()
    count=json.loads((old/'counts/scores.json').read_text())
    logs=np.empty((6,4,2,3,N,150))
    assert count['targets']==1024*150
    x=np.empty((6,4,2,5,N,4))
    scales=np.empty((48,3))
    scales[:,0]=count['beta']
    # Authenticate both independent fits before opening any mixture file.
    for i in range(48):
        a=i%6,i%24//6,i//24
        for b,r in enumerate(rules):
            file=path(i,r)
            previous=old/'receipts'/file.name
            with read(file) as z,read(previous,frozen[str(file)]) as orig:
                wt,act=initial(z,file,schedule(a[1]),1712004,r)
                if not b:ref=wt+act
                else:equal(ref,wt+act)
                for key in ('trace','epochs','rows','grads','scales','init','head','shared','count',
                            'altdev2048','altdev4096',*[f'dev{j}' for j in steps]):
                    np.testing.assert_array_equal(z[key],orig[key],err_msg=f'{file} {key}')
                key='alt4096' if r=='ss' else 'score4096'
                scales[i,b+1]=orig['altdev4096' if r=='ss' else 'dev4096'][0]
                x[a+(b+1,)]=z[key][:,[1,3,2,4]]
    logcount,expected=count_reference(count['beta'])
    for i in range(48):
        a=i%6,i%24//6,i//24
        with read(root/f'mix-{i}.npz') as f:
            assert f['task']==i
            np.testing.assert_array_equal(f['beta'],scales[i])
            scores=f['score']
            assert scores.dtype==np.float64 and scores.shape==(5,N,4)
            assert np.isfinite(scores).all()
            np.testing.assert_allclose(scores[1:3],x[a][1:3],atol=1e-10,rtol=0)
            np.testing.assert_allclose(scores[0].mean(0),expected,atol=1e-10,rtol=0)
            assert set(f.files)=={'task','score','beta','target_logs'}
            target=f['target_logs']
            validate_logs(target,scores)
            np.testing.assert_allclose(target[0],logcount,rtol=0,atol=1e-10)
            if i:
                np.testing.assert_array_equal(scores[0],x[0,0,0,0])
                np.testing.assert_array_equal(target[0],logs[0,0,0,0])
            logs[a]=target
            assert (scores[3:,:,0]<=(scores[0,:,0]+scores[1:3,:,0])/2+1e-10).all()
            assert (scores[:,:,:2]>=0).all() and (scores[:,:,1]<=scores[:,:,0]+1e-10).all()
            assert (scores[:,:,2:]>=0).all() and (scores[:,:,2:]<=1).all()
            assert (scores[:,:,2]<=scores[:,:,3]+1e-10).all()
            x[a]=scores
    print('Verified 96 neural trajectories and 48 paired mixtures.',jobs,'jobs',seconds,'L4 seconds')
    return x,logs


def load():
    return verified()[0]


if __name__=='__main__':load()
