"""Verify matched gradient trajectories, count calibration and transfer on CORDIS."""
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
rules = ('direct','rolled','ordinary')
accounts = ('uf-dsi', 'joel.harley', 'uf-sps')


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


anchor=Path('../xpieceanchor-v1')
ordinary=Path('../xpiececountmix-v1')
intake=Path('../xpieceheadtransfer-v1/intake')
variants=('count','ordinary','direct','rolled','mixOrdinary','mixDirect','mixRolled')


def archive_hashes():
    # Pin the entire ordered per-file manifest, not a mutable set of sidecars.
    run='53b5b07960260c40ba50af936f0753f89e21d547dad2b2668cda3d52dedad445'
    assert digest((anchor/'RUN.sha256').read_bytes())==run
    assert digest((anchor/root/'RUN.sha256').read_bytes())==run
    files=sorted((anchor/root).glob('*.npz'))
    assert len(files)==144
    frozen={str(p.relative_to(anchor)):digest(p.read_bytes()) for p in files}
    payload=''.join(h+'  '+name+'\n' for name,h in frozen.items())
    assert digest(payload.encode())=='c0dcefbc955f49ad0289b39bf376108ae42b8347964fe8f5e37f9e1059f1a4de'
    snapshot=ordinary/'SNAPSHOT.sha256'
    assert digest(snapshot.read_bytes())=='1be4d3e55722ef8f0498a3592267df70808ea18b83e1a30614708e4f24b97ebe'
    old=manifest(snapshot)
    assert digest((ordinary/'RUN.sha256').read_bytes())==old['RUN.sha256']
    return {anchor:frozen,ordinary:old}


def inputs():
    import json
    seal=intake/'SEAL.sha256'
    assert digest(seal.read_bytes())=='2cf09b0c6f0317aee102ef2dc129e0f673d8bb2abb7da4d954f5cbd99d85f73f'
    items=manifest(seal)
    for name in ('fresh.npy','fresh-group.npy','fresh-shared.npy'):
        assert digest((intake/name).read_bytes())==items[name]
    assert digest(Path('fresh.npy').read_bytes())==items['fresh.npy']
    assert digest(Path('crossfit.json').read_bytes())=='4aa3280e0e70347d756cd658a9286411632524cd8efc0c8cccae77983ddaae02'
    obj=json.loads(Path('crossfit.json').read_bytes())
    assert obj['targets']==4915200
    assert digest(Path('crossfit.npy').read_bytes())==obj['log_sha256']=='f3443e7afa0280bedbbc4fe0677bb54465ce7f5f3ab57443faabb3f187b469fd'
    assert [r['fold'] for r in obj['checks']]==list(range(4))
    assert all((r['fit'],r['held'])==(24576,8192) and r['max_error']<1e-12 for r in obj['checks'])
    for p,h in obj['inputs'].items():assert digest(Path(p).read_bytes())==h
    return digest(np.load('crossfit.npy').astype('<f8').tobytes())


def check_inputs():
    frozen=archive_hashes()
    oof=inputs()
    local=manifest(Path('LOCAL.sha256'))
    assert {'RUN.sha256','replay.py','infer.py','decision.py','crossfit.json'}<=set(local)
    for name,h in local.items():assert digest(Path(name).read_bytes())==h,name
    assert Path('RUN.sha256').read_bytes()==(root/'RUN.sha256').read_bytes()
    run=manifest(Path('RUN.sha256'))
    for d in (anchor,ordinary):
        for name,h in manifest(d/'RUN.sha256').items():
            if name not in ('PLAN.md','run.py','mix.py','admit_capacity.py','cut.sbatch','fresh.npy'):
                assert run[name]==h,name
    for name,h in run.items():
        if name not in local:assert manifest(Path('shared.sha256'))[name]==h,name
        else:assert local[name]==h,name
    return frozen,oof


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10,equal_nan=False)


def panel():
    from reference import data
    train=np.vstack([data('newsfit'),data('medfit')])
    w=np.load('fresh.npy').astype(np.int64)
    assert train.shape==(32768,151) and w.shape==(1024,151) and 0<=w.min()<=w.max()<2046
    freq=np.bincount(train[:,1:].ravel(),minlength=2046)
    return train,w,(freq[w[:,1:]]<10).mean(1)


def count_scores(model,w,beta):
    from reference import prepare,V
    cost,ranker=prepare(w,model)
    loss=cost(beta)[0]
    # reference.prepare emits ranks by 512-context block, stable within block.
    # Restore the original target order before taking per-work means.
    c=w[:,:-1].copy()
    c[:,1:]+=V*w[:,:-2]
    c[:,0]+=V*V
    ids=np.unique(c.ravel(),return_inverse=True)[1].ravel()
    rank=np.empty(len(ids),dtype=np.int64)
    rank[np.argsort(ids//512,kind='stable')]=ranker()
    rank=rank.reshape(loss.shape)
    assert (rank>=1).all() and (rank<=V).all()
    return np.stack([loss,np.log(rank),rank==1,1/rank],-1).mean(1)


def count_reference(train,w,beta):
    from reference import data,fit,prepare,solve
    from independent import context_reference
    model=fit(train)
    assert beta==solve(prepare(data('dev'),model)[0])
    close(prepare(w,model)[0](1.)[0],context_reference(train,w)[1])
    return count_scores(model,w,beta)


def prior(i,rule):
    if rule=='ordinary':
        return ordinary,root/path(i,rule).name.replace('-ordinary','-cc')
    return anchor,path(i,rule)


def fit_checks(i,frozen,oof,rare):
    panel=root/f'mix-{i}.npz'
    fits=[];coeffs=[];betas=[]
    for j,rule in enumerate(rules):
        old,p=prior(i,rule)
        name=path(i,rule)
        with read(name) as z,read(old/p,frozen[old][str(p)]) as ref:
            wt,acts=initial(z,name,schedule(i%24//6),1712004,'cc')
            if j==0:base=wt+acts
            else:equal(wt+acts,base)
            for key in ('trace','rows','epochs','init','head','shared','count','grads','scales',
                        'altdev2048','altdev4096',*[f'dev{k}' for k in steps],*[f'gram{k}' for k in steps]):
                np.testing.assert_array_equal(z[key],ref[key],err_msg=f'{name} {key}')
            if j<2:
                assert z['oof_sha']==ref['oof_sha']==oof
                w=z['weights']
                assert w.dtype==np.float64 and w.shape==(9,2)
                np.testing.assert_array_equal(w,ref['weights'])
                m,s=w.T
                assert (m>=.5).all() and (m<=1).all() and (s>=0).all()
                assert (s*s<=(m-.5)*(1-m)+1e-12).all()
                coeffs.append(w)
            elif 'oof_sha' in z.files:assert z['oof_sha']==oof
            for k in ('alt2048','alt4096',*[f'score{step}' for step in steps]):
                score=z[k]
                close(score[:,9],rare)
                close(score[:,1]-score[:,3],score[:,7])
                close(score[:,10:12]+score[:,12:14],score[:,[1,3]])
                close(score[:,14]+score[:,15],score[:,7])
            fits.append(z['score4096'][:,[1,3,2,4]])
            betas.append(z['dev4096'][0])
    close(coeffs[0][0],coeffs[1][0])
    with read(anchor/panel,frozen[anchor][str(panel)]) as dd,read(ordinary/panel,frozen[ordinary][str(panel)]) as oo:
        assert dd['task']==oo['task']==i
        assert dd['beta'][0]==oo['beta'][0]
        np.testing.assert_array_equal(dd['beta'][1:],betas[:2])
        assert oo['beta'][2]==betas[2]
        return np.array([dd['beta'][0],*betas]),np.stack(fits),np.stack(coeffs)


def mixture(scores,fits,count):
    assert scores.dtype==np.float64 and scores.shape==(7,N,4) and np.isfinite(scores).all()
    close(scores[0],count)
    close(scores[1:4],fits)
    c=scores[0,:,0]
    neural=scores[1:4,:,0]
    mixed=scores[4:,:,0]
    assert (mixed<=(neural+c)/2+1e-10).all()
    assert (mixed<=np.minimum(neural,c)+np.log(2)+1e-10).all()
    cal,lr,acc,mrr=np.moveaxis(scores,-1,0)
    assert (lr>=0).all() and (lr<=cal+1e-10).all() and (lr<=np.log(2046)+1e-10).all()
    assert (acc>=0).all() and (acc<=mrr+1e-10).all() and (mrr<=1).all()
    close(acc*150,np.rint(acc*150))
    # Convert storage order to the analysis order, including all paired blends.
    return scores[[0,3,1,2,6,4,5]]


def verified():
    frozen,oof=check_inputs()
    jobs,seconds=accounting()
    train,w,rare=panel()
    checks=[fit_checks(i,frozen,oof,rare) for i in range(48)]
    count=count_reference(train,w,checks[0][0][0])
    x=np.full((6,4,2,7,N,4),np.nan)
    weights=np.full((6,4,2,2,9,2),np.nan)
    for i,(beta,fits,coeffs) in enumerate(checks):
        a=i%6,i%24//6,i//24
        assert beta[0]==checks[0][0][0]
        with read(root/f'mix-{i}.npz') as z:
            assert z['task']==i
            np.testing.assert_array_equal(z['beta'],beta)
            x[a]=mixture(z['score'],fits,count)
            weights[a]=coeffs
            np.testing.assert_array_equal(x[a][0],x[0,0,0,0])
    assert np.isfinite(x).all() and np.isfinite(weights).all()
    print('Verified 144 matched trajectories, temperatures, per-work counts and all blend checks.',
          jobs,'jobs',seconds,'L4 seconds')
    return x,weights


def load():return verified()[0]


if __name__=='__main__':verified()

def certificate(row):
    x,lo,hi,a,b,la,lb,da,db=row
    assert np.isfinite(row).all() and 0<=a<=x<=b<=1
    assert b-a<=2**-44 and 0<=hi-lo<1e-10 and hi==min(la,lb)
    assert x==(a if la<=lb else b)
    assert (a==b==0 and da>=0) or (a==b==1 and db<=0) or da<=0<=db
    assert abs(lo-(hi-(b-a)*max(abs(da),abs(db))))<1e-13

def panels():
    main,_=verified()
    frozen=archive_hashes()
    assert Path('rfc.npy').read_bytes()==(anchor/'fresh.npy').read_bytes()
    out={name:np.zeros_like(main) for name in ('cordis','rfc')}
    certs=[]
    for i in range(48):
        key=i%6,i%24//6,i//24
        path=root/f'mix-{i}.npz'
        with read(path) as z,read(anchor/path,frozen[anchor][str(path)]) as dd,read(ordinary/path,frozen[ordinary][str(path)]) as oo:
            assert z['choice'].shape==(3,9)
            for r in z['choice']:certificate(r)
            for name in out:
                fixed=z[name+'_half'][[2,0,1]]
                scores=z[name][[2,0,1]]
                ref=main[key][4:] if name=='cordis' else np.stack([oo['score'][4],*dd['score'][3:5]])
                close(fixed,ref)
                out[name][key][1:4]=fixed
                out[name][key][4:]=scores
                oracle=z[name+'_oracle'][[2,0,1]]
                for j,row in enumerate(oracle):
                    certificate(row)
                    assert row[2]<=min(fixed[j,:,0].mean(),scores[j,:,0].mean())+1e-10
                    choice=z['choice'][[2,0,1][j]]
                    certs.append(dict(panel=name,arch=('dot','radial')[key[2]],seed=50411+key[0],order=key[1],rule=('ordinary','direct','rolled')[j],dev_weight=choice[0],oracle_weight=row[0],oracle_lo=row[1],oracle_hi=row[2],fixed=fixed[j,:,0].mean(),dev=scores[j,:,0].mean(),vs_fixed=oracle[0,1]-fixed[j,:,0].mean(),vs_dev=oracle[0,1]-scores[j,:,0].mean()))
        with read(path) as z,read(Path('../xpieceblendbound-v1')/path) as orig:
            for field in ('choice','score','cordis','rfc','rfc_half','cordis_half'):
                close(z[field],orig[field])
            assert z['params'].shape==(3,2,10) and np.isfinite(z['params']).all()
            for name in out:
                g=z[name+'_gates']
                w=z[name+'_weights']
                assert g.shape==(3,2,1024,4) and w.shape==(3,2,1024)
                assert (w>=0).all() and (w<=1).all()
                out[name][key]=np.stack([z[name][2],g[2,0],g[2,1],g[0,0],g[1,0],z[name+'_half'][0],g[0,1]])
    return out,certs
