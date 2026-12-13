"""Verify the 32-update switch. File labels direct and rolled denote DO and OD."""
import ast
import hashlib
import io
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('Run replay verification with assertions enabled.')

N=1024
root = Path('receipts')
steps = (0, 32, 128, 512, 1024, 1536, 2048, 3072, 4096)
rules = ('direct','rolled')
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
    # The common parameters are comparable even when the attention masks differ.
    weights = [shared, z['head'], z['epochs'], z['count'], z['init'], z['trace'][0]]
    # These quantities depend on the mask, so only compare them within one study.
    activations = [z[k] for k in ('dev0', 'score0', 'gram0')]
    return weights, activations


def equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


OO=Path('../xpiececountmix-v1')
DD=Path('../xpieceresponsibility-v1')
PINS={OO:'1be4d3e55722ef8f0498a3592267df70808ea18b83e1a30614708e4f24b97ebe',
      DD:'ef75463a78fe02b82faf0548e692c83b6acc480ea40b54514ac8aed3581bfdbf'}
variants=('count','OO','DO','OD','DD','mixOO','mixDO','mixOD','mixDD')


def archive(directory):
    snapshot=directory/'SNAPSHOT.sha256'
    assert digest(snapshot.read_bytes())==PINS[directory]
    frozen=manifest(snapshot)
    for name in ('RUN.sha256','cells.csv','fresh.npy','reference.py','shared.sha256'):
        assert digest((directory/name).read_bytes())==frozen[name],(directory,name)
    return frozen


def check_inputs():
    import json
    frozen={d:archive(d) for d in PINS}
    for name,h in manifest(Path('LOCAL.sha256')).items():
        assert digest(Path(name).read_bytes())==h,name
    assert Path('RUN.sha256').read_bytes()==(root/'RUN.sha256').read_bytes()
    run=manifest(Path('RUN.sha256'))
    for d in PINS:
        for name,h in manifest(d/'RUN.sha256').items():
            if name in ('run.py','PLAN.md','cut.sbatch'):continue
            if name=='mix.py' and d==OO:continue
            assert run[name]==h,(d,name)
    for name in ('fresh.npy','shared.sha256','reference.py','mix.py','objective.py','crossfit.npy','crossfit.json'):
        assert digest(Path(name).read_bytes())==frozen[DD][name],name
    assert np.load('fresh.npy',allow_pickle=False).shape==(N,151)
    obj=json.loads(Path('crossfit.json').read_text())
    assert obj['targets']==4915200
    assert frozen[DD]['crossfit.npy']==obj['log_sha256']=='f3443e7afa0280bedbbc4fe0677bb54465ce7f5f3ab57443faabb3f187b469fd'
    assert [r['fold'] for r in obj['checks']]==list(range(4))
    assert all((r['fit'],r['held'])==(24576,8192) and r['max_error']<1e-12 for r in obj['checks'])
    for file,h in obj['inputs'].items():
        assert digest(Path(file).read_bytes())==h
    return frozen,digest(np.load('crossfit.npy').astype('<f8').tobytes())


def prefix(z,ref,is_direct):
    # Update 32 is complete before row index 32, which is the first changed step.
    for key,n in [('trace',2),('rows',32),('grads',32),('scales',2)]:
        np.testing.assert_array_equal(z[key][:n],ref[key][:n],err_msg=key)
    for step in (0,32):
        for key in ('score','dev','gram','geometry'):
            k=f'{key}{step}'
            np.testing.assert_array_equal(z[k],ref[k],err_msg=k)
    if is_direct:np.testing.assert_array_equal(z['weights'][:2],ref['weights'][:2])
    assert not np.array_equal(z['grads'][32],ref['grads'][32]),'no gradient switch'
    assert np.all(z['trace'][2:]!=ref['trace'][2:]),'unchanged suffix'


def trajectory(z,oof):
    assert z['oof_sha']==oof
    w=z['weights']
    assert w.dtype==np.float64 and w.shape==(9,2) and np.isfinite(w).all()
    m,s=w.T
    assert (w>=0).all() and (m<=1).all() and (s*s<=m*(1-m)+1e-12).all()
    return w


def check_blends(x):
    # Scores retain per-report means only. Exact targetwise reconstruction
    # is unavailable. Use both arithmetic-mixture bounds and rank identities.
    assert np.isfinite(x).all() and x.shape[-3:]==(9,N,4)
    c=x[...,0:1,:,0]
    neural=x[...,1:5,:,0]
    mixed=x[...,5:9,:,0]
    assert (mixed<=(neural+c)/2+1e-10).all()
    assert (mixed<=np.minimum(neural,c)+np.log(2)+1e-10).all()
    assert (x[...,:2]>=0).all() and (x[...,1]<=x[...,0]+1e-10).all()
    assert (x[...,1]<=np.log(2046)+1e-10).all()
    assert (x[...,2:]>=0).all() and (x[...,2:]<=1).all()
    assert (x[...,2]<=x[...,3]+1e-10).all()
    np.testing.assert_allclose(x[...,2]*150,np.rint(x[...,2]*150),atol=1e-10,rtol=0)


def entry(i,frozen,oof):
    a=i%6,i%24//6,i//24
    histories={DD:path(i,'direct'),OO:root/path(i,'direct').name.replace('-direct','-cc')}
    panel=root/f'mix-{i}.npz'
    hashes=schedule(a[1])
    x=np.full((9,N,4),np.nan)
    coefficients=np.empty((2,9,2))
    beta=np.empty(3)
    baseline=None
    trace=[]
    for j,(d,rule) in enumerate(zip((DD,OO),rules)):
        h=histories[d]
        p=path(i,rule)
        with read(d/h,frozen[d][str(h)]) as ref,read(d/panel,frozen[d][str(panel)]) as prior,read(p) as z:
            init,acts=initial(ref,h,hashes,1712004,'cc')
            if baseline is None:baseline=init+acts
            else:equal(init+acts,baseline)
            new,base=initial(z,p,hashes,1712004,'cc')
            equal(new+base,baseline)
            prefix(z,ref,d==DD)
            coefficients[j]=trajectory(z,oof)
            if d==DD:trajectory(ref,oof)
            beta[j+1]=z['dev4096'][0]
            x[2+j]=z['score4096'][:,[1,3,2,4]]
            trace.extend((ref['trace'],z['trace']))
            prior_scores=prior['score']
            assert prior['task']==i and prior_scores.shape==(5,N,4) and prior_scores.dtype==np.float64
            assert prior['beta'].shape==(3,) and .5<=prior['beta'][0]<=2
            col,slot=(1,4) if d==DD else (2,1)
            assert prior['beta'][col]==ref['dev4096'][0]
            if d==DD:
                beta[0]=prior['beta'][0]
                x[0]=prior_scores[0]
            else:
                assert beta[0]==prior['beta'][0]
                np.testing.assert_array_equal(x[0],prior_scores[0])
            np.testing.assert_allclose(prior_scores[col],ref['score4096'][:,[1,3,2,4]],atol=1e-10,rtol=0)
            x[slot]=prior_scores[col]
            x[slot+4]=prior_scores[col+2]
    assert trace[0][1]!=trace[2][1]
    assert all(len(set(v))==4 for v in np.array(trace).T[2:])
    np.testing.assert_array_equal(coefficients[0,0],coefficients[1,0])
    with read(panel) as z:
        assert z['task']==i
        np.testing.assert_array_equal(z['beta'],beta)
        scores=z['score']
        assert scores.shape==(5,N,4) and scores.dtype==np.float64
        np.testing.assert_array_equal(scores[0],x[0])
        np.testing.assert_allclose(scores[1:3],x[2:4],atol=1e-10,rtol=0)
        x[6:8]=scores[3:5]
    check_blends(x)
    return a,x,coefficients,beta[0]


def verified():
    frozen,oof=check_inputs()
    jobs,seconds=accounting()
    x=np.full((6,4,2,9,N,4),np.nan)
    weights=np.full((6,4,2,2,9,2),np.nan)
    for i in range(48):
        a,scores,coefficients,beta=entry(i,frozen,oof)
        if i==0:count_beta=beta
        assert beta==count_beta
        x[a]=scores
        weights[a]=coefficients
        np.testing.assert_array_equal(x[a][0],x[0,0,0,0])
    assert np.isfinite(x).all() and np.isfinite(weights).all()
    print('Verified 96 switched fits through step 32 against pinned DD and OO controls,',
          'distinct suffixes and per-report mixture checks.',jobs,'jobs',seconds,'L4 seconds')
    return x,weights


def load():return verified()[0]


if __name__=='__main__':verified()
