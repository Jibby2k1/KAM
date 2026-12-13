"""Independent CPU audit. Run with -B in this directory after extraction."""
from pathlib import Path
import ast, csv, hashlib, sys
import numpy as np
if not __debug__: raise RuntimeError('requires assertions')
sys.dont_write_bytecode=True
D=Path('../xpieceprefixgate-v1')
P=Path('../xpieceblendbound-v1')
R=D/'receipts'
H=Path('../xpieceheadtransfer-v1/intake/fresh-group.npy')
architectures=['dot','radial']
# Explicit semantic mapping, independent of production replay, infer and decision.
pairs=[('scalar','ordinary'),('ordinarySham','ordinary'),('ordinary','direct'),
       ('rolled','direct'),('ordinary','fixedDirect'),('directSham','direct')]
metrics=['cal','logrank','accuracy']
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def manifest(path):
    return {Path(p):h for h,p in (s.split('  ',1) for s in path.read_text().splitlines())}
def verify():
    assert sha(D/'LOCAL.sha256')=='a764f68a584d2a6f69c64aa493c2bd08a024d3741743587bedf5c0138f40717f'
    assert sha(P/'SNAPSHOT.sha256')=='1254a926aaf5d8b60cfcc9290f4821590ab8c0af7cd6bbc0acad96a3f2b395cc'
    assert sha(H)=='b467a6cefa6ae752823f261acbf7e99d97a9ee0393dcef7e4746273c366338fe'
    for p,h in manifest(D/'LOCAL.sha256').items(): assert sha(D/p)==h,p
def filenames(task):
    a=architectures[task//24]
    return [f'local-{r}{a}-{50411+task%6}-{task//6%4}-L.npz' for r in ('direct','rolled','ordinary')]+[f'mix-{task}.npz']
def jobs():
    assert sha(D/'RUN.sha256')==sha(R/'RUN.sha256')
    records=[row.split('|') for row in (R/'base.accounting').read_text().splitlines()]
    byid={row[0]:row[1:] for row in records}
    assert len(records)==len(byid)
    tasks=[]
    for line in (R/'base.jobs').read_text().splitlines():
        job,account,batch=line.split(' ',2)
        state,code,acct,duration,tres=byid.pop(job)
        assert state=='COMPLETED' and code=='0:0' and account==acct and int(duration)>0
        assert account in ('uf-sps','uf-dsi','joel.harley')
        assert {'gres/gpu=1','gres/gpu:l4=1'}<=set(tres.split(','))
        batch=ast.literal_eval(batch)
        assert batch and all(type(i)==int for i in batch)
        tasks.extend(batch)
        assert (R/f'slurm-{job}.out').read_text().splitlines()==[f+' complete' for i in batch for f in filenames(i)]
    assert not byid and sorted(tasks)==list(range(48))
    assert set(R.glob('*.npz'))=={R/f for i in tasks for f in filenames(i)}
    print(len(records),'completed single-L4 jobs, 48 complete and unique tasks.')
def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0,equal_nan=False)
def extract():
    verify()
    jobs()
    prior=manifest(P/'SNAPSHOT.sha256')
    records={panel:{} for panel in ['rfc','cordis']}
    for a,arch in enumerate(architectures):
        for order in range(4):
            for start in range(6):
                task=24*a+6*order+start
                for name in filenames(task):
                    path=R/name
                    assert manifest(R/(name+'.sha256'))=={Path(name):sha(path)}
                    old=P/'receipts'/name
                    assert sha(old)==prior[Path('receipts')/name]
                    with np.load(path) as z,np.load(old) as prev:
                        if name.startswith('local'):
                            for field in ('init','trace','rows','epochs','dev4096','score4096','scales','grads'):
                                np.testing.assert_array_equal(z[field],prev[field])
                            continue
                        assert z['task']==prev['task']==task
                        for key in ('score','beta','choice','rfc','cordis','rfc_half','cordis_half'):
                            close(z[key],prev[key])
                        p=z['params']
                        assert p.shape==(3,2,10) and np.isfinite(p).all()
                        assert np.all(p[:,:,3:6]>=1e-6)
                        close(p[:,0,:6],p[:,1,:6])
                        for panel,values in records.items():
                            g=z[panel+'_gates']
                            w=z[panel+'_weights']
                            assert g.shape==(3,2,1024,4) and np.isfinite(g).all()
                            assert w.shape==(3,2,1024) and np.all((w>=0)&(w<=1))
                            close(g[...,2]*150,np.rint(g[...,2]*150))
                            for label,m in dict(ordinary=g[2,0],ordinarySham=g[2,1],
                                direct=g[0,0],directSham=g[0,1],rolled=g[1,0],
                                scalar=prev[panel][2],fixedDirect=prev[panel+'_half'][0]).items():
                                values.setdefault((arch,label),np.empty((6,4,1024,4)))[start,order]=m
    print('Verified all 192 receipts, 144 parent trajectory matches, calibration, scalar and fixed controls and matched development standardization.')
    return records

def intervals(delta,group,n=50000):
    # cells = (test, start, order, document). Resample starts and orders
    # independently. Expand call multiplicities onto documents, with unequal
    # cluster sizes retained. Batch size deliberately differs from production.
    k=int(group.max())+1
    rng=np.random.default_rng(52177)
    def sample(n,m):
        ix=rng.integers(0,m,(n,m))
        counts=np.zeros((n,m),dtype=float)
        np.add.at(counts,(np.arange(n)[:,None],ix),1)
        return counts
    starts=sample(n,6)
    orders=sample(n,4)
    flat=np.ascontiguousarray(delta.reshape(-1,len(group)))
    draws=[]
    for i in range(0,n,400):
        w=sample(min(n-i,400),k)[:,group]
        w/=w.sum(1,keepdims=True)
        v=(w@flat.T).reshape(len(w),-1,6,4)
        draws.append(np.einsum('btso,bs,bo->bt',v,starts[i:i+400],orders[i:i+400])/24)
    draws=np.sort(np.vstack(draws),axis=0)
    def kth(q):
        f,j=np.modf(q*(n-1))
        return (1-f)*draws[int(j)] + f*draws[int(j)+1]
    return np.stack([kth(.025/72),kth(1-.025/72)],axis=-1)
def direction(cell,ci,primary=True):
    for sign in (1,-1):
        if primary and cell[0].mean()*sign<.001:continue
        if (ci*sign>0).all() and (cell.mean(1)*sign>0).all() and np.all(cell.mean(2)*sign>0,axis=0).sum()>=5:
            return sign
    return 0
def rows(panel,kind,fields,n):
    with (D/(panel+'_'+kind+'.csv')).open() as f:
        vals=list(csv.DictReader(f))
    table={tuple(row[k] for k in fields.split()):row for row in vals}
    assert len(table)==len(vals)==n
    return table
def audit(panel,data):
    tests=rows(panel,'tests','contrast metric',36)
    effects=rows(panel,'contrasts','contrast metric start order',864)
    margins=rows(panel,'margins','contrast metric axis index',360)
    cells=rows(panel,'cells','arch variant start order',336)
    totals=rows(panel,'scores','arch variant',14)
    def compare(row,x):
        close([float(row[k]) for k in [*metrics,'mrr','ppl']],np.r_[x,np.exp(x[0])])
    for key,x in data.items():
        compare(totals[key],x.mean((0,1,2)))
        for s,o in np.ndindex(6,4):
            row=cells[(*key,str(s),str(o))]
            assert int(row['seed'])==50411+s
            compare(row,x[s,o].mean(0))
    names=[];delta=[]
    for arch in architectures:
        for a,b in pairs:
            names.append(f'{arch}-{a}-{b}')
            raw=data[arch,a]-data[arch,b]
            delta.extend([raw[...,0],raw[...,1],-np.rint(raw[...,2]*150)/150])
    group=np.load(H) if panel=='cordis' else np.arange(1024)
    assert np.unique(group).size==(166 if panel=='cordis' else 1024)
    delta=np.stack(delta)
    ci=intervals(delta,group).reshape(12,3,2)
    means=delta.mean(-1).reshape(12,3,6,4)
    outcome={}
    for i,label in enumerate(names):
        for j,metric in enumerate(metrics):
            key=label,metric
            m=means[i,j]
            row=tests[key]
            close([float(row[k]) for k in ('estimate','lo','hi')],np.r_[m.mean(),ci[i,j]])
            for s,o in np.ndindex(6,4):
                r=effects[(*key,str(s),str(o))]
                assert int(r['seed'])==50411+s
                close(float(r['estimate']),m[s,o])
            for axis,arr in [('start',m.mean(1)),('order',m.mean(0))]:
                for k,y in enumerate(arr):
                    close(float(margins[(*key,axis,str(k))]['estimate']),y)
        result=(direction(means[i,:2],ci[i,:2]),direction(means[i,2:],ci[i,2:],False))
        outcome[label]=result
        print(panel,label,means[i,0].mean(),ci[i,0],result)
    passed=np.array([outcome[k][0]==1 for k in names]).reshape(2,6).all(axis=0)
    joint=dict(prefix=bool(passed[:2].all()),training=bool(passed[2:4].all()),fixed=bool(passed[4]),sham=bool(passed[5]))
    # Compare only after obtaining independent decisions.
    sys.path.insert(0,str(D))
    import decision
    assert decision.decide(list(tests.values()),list(margins.values()))==(outcome,joint)
    return joint
def selftest():
    verify()
    rng=np.random.default_rng(99)
    values=rng.normal(size=(3,6,4,17))
    grp=np.arange(17)%7
    rng=np.random.default_rng(52177)
    n=811
    s,o,g=[rng.integers(w,size=(n,w)) for w in (6,4,7)]
    direct=[]
    for i in range(n):
        indices=np.concatenate([np.flatnonzero(grp==k) for k in g[i]])
        direct.append(values[:,s[i]][:,:,o[i]][:,:,:,indices].mean((1,2,3)))
    close(intervals(values,grp,n),np.quantile(direct,[.025/72,1-.025/72],axis=0).T)
    x=np.full((2,6,4),.002)
    ci=np.full((2,2),.001)
    assert direction(x,ci)==1 and direction(-x,-ci)==-1 and direction(x/4,ci)==0
    x[0,0]=-1e-5;x[1,1]=-1e-5
    assert direction(x,ci)==0
    print('Synthetic nested-index bootstrap and joint start gates passed. Local hashes match.')
if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:selftest()
    elif not sys.argv[1:]:
        outcomes=[audit(panel,data) for panel,data in extract().items()]
        print('Joint', {k:all(d[k] for d in outcomes) for k in outcomes[0]})
    else: raise ValueError('unknown arguments')
