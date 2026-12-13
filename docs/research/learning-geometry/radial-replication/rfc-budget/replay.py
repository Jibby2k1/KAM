"""Authenticate two- and four-pass endpoints for both masks."""
import ast
import hashlib
import io
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Run replay verification with assertions enabled.')

N=len(np.load('fresh.npy'))
assert 512<=N<=1024
root = Path('receipts')
steps = (0, 32, 128, 512, 1024, 1536, 2048, 3072, 4096)
rules = ('l', 'ss', 'cc')
accounts = ('uf-dsi', 'joel.harley', 'uf-sps', 'bala1s')


def path(i, rule):
    rule = rule.lower()
    assert 0 <= i < 96 and rule in rules
    folder = root
    width = ('local','full')[i // 48]
    arch = ('dot', 'radial')[i % 48 // 24]
    return folder / f'{width}-{rule}{arch}-{50411+i%6}-{i%24//6}-L.npz'


def names(i):
    return [path(i, rule).name for rule in rules]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(file):
    rows = [line.split('  ', 1) for line in file.read_text().splitlines()]
    entries = {str(Path(name)): value for value, name in rows}
    assert len(entries) == len(rows) and entries
    return entries


def read(p):
    p = Path(p)
    data = p.read_bytes()
    assert manifest(Path(str(p)+'.sha256')) == {p.name: digest(data)}, p.name
    return np.load(io.BytesIO(data), allow_pickle=False)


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


def load():
    assert Path('RUN.sha256').read_bytes()==(root/'RUN.sha256').read_bytes()
    for name,h in manifest(Path('ANALYSIS.sha256')).items():
        assert digest(Path(name).read_bytes())==h
    jobs,seconds=accounting()
    x=np.empty((6,4,2,2,2,3,N,5))
    starts={}
    for i in range(96):
        a=i%6,i%24//6,i//48,i%48//24
        for b,r in enumerate(rules):
            with read(path(i,r)) as z:
                wt,act=initial(z,path(i,r),schedule(a[1]),1711998+6*(b>0),r)
                if b==0:ref=wt[:3]+act
                else:equal(ref,wt[:3]+act)
                if i<48:starts[i,r]=wt
                else:equal(starts[i-48,r],wt)
                for j,k in enumerate((2048,4096)):
                    x[a+(j,b)]=z[('alt' if r=='ss' else 'score')+str(k)][:,:5]
    assert np.isfinite(x).all()
    print('Verified 288 four-pass fits at both budgets.',jobs,'jobs',seconds,'L4 seconds')
    return x
if __name__=='__main__':load()
