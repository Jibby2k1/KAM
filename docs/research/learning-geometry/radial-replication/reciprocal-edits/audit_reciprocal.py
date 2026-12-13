"""Independent reciprocal reconstruction using weighted fit multiplicities.

Requires only numpy and synthetic data for --self-test. For the actual audit,
run without arguments after decision.log has been written. Never modifies CSVs.
"""
import ast
import csv
from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

T = ('slope','1','0.5','-1')
MAPS = ('aligned','conjugate')
EPS = 1e-10
N = 50000


def opposite(a,b):
    return (np.sign(a)!=np.sign(b)) & (np.minimum(abs(a),abs(b))>EPS)


def changes(loss,d):
    # Fold reader and map axes after explicitly forming changes for each step.
    return np.stack([-d,*[loss[...,0,:]-loss[...,k,:] for k in range(1,4)]],axis=-2)


def measure(data,w):
    """Batch, fit, recipient, map, step. Weights are crossed fit counts."""
    assert data.shape==(len(w),w.shape[1],2,2,4)
    avg = lambda x: np.einsum('bf,bf->b',w,x)/w.sum(axis=1)
    def ratio(v,den):
        return np.divide(v,den,out=np.full_like(den,np.nan),where=den>EPS)
    out = {}
    for j,t in enumerate(T):
        for i,name in enumerate(MAPS):
            left,right = np.moveaxis(data[:,:,:,i,j],2,0)
            denom = avg(abs(left)+abs(right))
            out[name,t,'opposition'] = avg(opposite(left,right).astype(float))
            # Exact cancellation numerator is twice the smaller magnitude
            # when signs differ, including changes below the opposition cutoff.
            canceled = np.where(np.sign(left)!=np.sign(right),
                                2*np.minimum(abs(left),abs(right)),0.)
            out[name,t,'cancellation'] = ratio(avg(canceled),denom)
            if j:
                residual = data[:,:,:,i,j]-float(t)*data[:,:,:,i,0]
                err = avg(abs(residual).sum(axis=2))
                out[name,t,'fidelity'] = ratio(denom-err,denom)
    for name,t,k in list(out):
        if name=='aligned':
            out['difference',t,k] = out[name,t,k]-out['conjugate',t,k]
    assert len(out)==33
    return out


def point(data):
    flat = data.reshape(1,-1,2,2,4)
    return {k:v.item() for k,v in measure(flat,np.ones(flat.shape[:2])).items()}


def bootstrap(d,n=N,block=200):
    g = np.random.Generator(np.random.PCG64(51277))
    size = d.shape[-1]
    def counts(rows,k):
        ids = g.integers(k,size=(rows,k),dtype=np.int64)
        return np.stack([np.bincount(row,minlength=k) for row in ids]).astype(float)
    starts,orders = counts(n,6),counts(n,4)
    weights = np.repeat((starts[:,:,None]*orders[:,None,:]).reshape(n,-1),4,axis=1)
    assert (weights.sum(1)==96).all()
    flat = d.reshape(-1,size)
    pieces = []
    for i in range(0,n,block):
        w = weights[i:i+block]
        docs = counts(len(w),size)
        avg = (flat@docs.T).T.reshape(len(w),96,2,2,4)/size
        pieces.append(measure(avg,w))
    return {k:np.concatenate([x[k] for x in pieces]) for k in pieces[0]}


def endpoints(samples):
    ordered = np.sort(samples)
    def interp(p):
        z = p*(len(samples)-1)
        i = int(z)
        return ordered[i]+(z-i)*(ordered[i+1]-ordered[i])
    return interp(.05/66),interp(1-.05/66)


def rows(name,fields,count):
    with open(name+'.csv',newline='') as f:
        values = list(csv.DictReader(f))
    out = {tuple(r[k] for k in fields.split()):r for r in values}
    assert len(out)==len(values)==count
    return out


def check(text,value):
    if np.isnan(value):
        assert text==''
    else:
        assert np.isfinite(value) and abs(float(text)-value)<=1e-11,(text,value)


def verify_descriptive(loss,d,msd,means):
    settings = rows('settings','width arch map step metric',132)
    cells = rows('cells','width arch map step seed order',576)
    summaries = rows('summary','width arch map step',24)
    for wi,ai in np.ndindex(2,2):
        group = ('192','384')[wi],('dot','radial')[ai]
        for key,value in point(means[:,:,wi,ai]).items():
            check(settings[group+key]['estimate'],value)
        for mi,m in enumerate(MAPS):
            for j,t in enumerate([1.,.5,-1.],1):
                base = group+(m,str(t))
                slot = (slice(None),slice(None),wi,ai,slice(None),mi)
                original = loss[slot][...,0,:].mean(-1)
                actual = loss[slot][...,j,:].mean(-1)
                dv = d[slot].mean(-1)
                gain = means[slot][...,j]
                linear = -t*dv
                fields = {}
                for name,value in [('base',original),('loss',actual),('derivative',dv),
                                   ('gain',gain),('linear',linear),('msd',msd[slot].mean(-1)),
                                   ('abs_error',abs(linear-gain))]:
                    for r,reader in enumerate(['cc','cs']):
                        fields[reader+'_'+name] = value[:,:,r]
                fields.update(joint=gain.sum(-1),linear_joint=linear.sum(-1),
                              abs_joint=abs(gain.sum(-1)),abs_linear_joint=abs(linear.sum(-1)),
                              opposite=opposite(gain[...,0],gain[...,1]),
                              slope_opposite=opposite(dv[...,0],dv[...,1]))
                for k,v in fields.items():
                    check(summaries[base][k],v.mean())
                for i,o in np.ndindex(6,4):
                    row = cells[base+(str(50111+i),str(o))]
                    assert int(row['start'])==i
                    for k,v in fields.items():
                        check(row[k],v[i,o])


def audit(loss,derivative,displacement):
    d = changes(loss,derivative)
    means = d.mean(-1)
    verify_descriptive(loss,derivative,displacement,means)
    print('Reproduced 576 cells, 24 summaries and 132 setting estimates.')
    scores = point(means)
    draws = bootstrap(d)
    tests = rows('tests','map step metric',33)
    outcomes = Path('decision.log').read_text().splitlines()
    success = set()
    error = []
    for key,x in scores.items():
        name,t,metric = key
        r = tests[key]
        check(r['estimate'],x)
        missing = np.isnan(draws[key]).sum()
        assert int(r['draws'])==N and int(r['undefined_draws'])==missing
        if missing or np.isnan(x):
            assert r['lo']==r['hi']==''
            decision = 'undefined'
        else:
            lo,hi = endpoints(draws[key])
            check(r['lo'],lo)
            check(r['hi'],hi)
            error.extend([abs(lo-float(r['lo'])),abs(hi-float(r['hi']))])
            if name=='difference':
                decision = 'higher' if lo>0 else 'lower' if hi<0 else 'unresolved'
            else:
                target = .75 if metric=='fidelity' else .5
                decision = 'pass' if lo>target else 'shortfall' if hi<target else 'unresolved'
            if decision in ('higher','pass'):
                success.add(key)
        assert ' '.join((*key,decision)) in outcomes,(key,decision)
    joint = {}
    for name in MAPS:
        passed = [(t,k) for m,t,k in success if m==name]
        joint[name] = dict(first_order=sum(t=='slope' for t,k in passed)==2,
                           linear_fidelity=sum(k=='fidelity' for t,k in passed)==3,
                           realized=sum(t!='slope' and k!='fidelity' for t,k in passed)==6,
                           joint=len(passed)==11)
    joint['comparison'] = dict(
        stronger_aligned_cancellation=joint['aligned']['joint'] and
        sum(m=='difference' and k=='cancellation' for m,t,k in success)==4,
        both_maps=joint['aligned']['joint'] and joint['conjugate']['joint'])
    for name,expected in joint.items():
        line, = [s for s in outcomes if s.startswith(name+' {')]
        assert ast.literal_eval(line.split(' ',1)[1])==expected
    print('Verified 33 estimates,',len(error),'defined endpoints and all mechanism decisions.')
    print('Maximum endpoint discrepancy',max(error))


def fixture():
    rng = np.random.default_rng(19)
    shape = (6,4,2,2,2,2,9)
    slope = rng.normal(size=shape)
    loss = rng.uniform(4,5,size=(*shape[:-1],4,9))
    d = changes(loss,slope)
    n = 125
    samples = bootstrap(d,n,37)
    g = np.random.default_rng(51277)
    starts,orders,docs = [g.integers(k,size=(n,k)) for k in (6,4,9)]
    for i,(s,o,p) in enumerate(zip(starts,orders,docs)):
        direct = np.take(np.take(np.take(d,s,0),o,1),p,-1).mean(-1)
        for k,v in point(direct).items():
            np.testing.assert_allclose(samples[k][i],v,atol=1e-13,rtol=0)
    for values in samples.values():
        np.testing.assert_allclose(endpoints(values),np.quantile(values,[.025/33,1-.025/33]))
    x = np.zeros((1,1,2,2,4))
    x[0,0,0,0] = [2.,1.,1.,-2.]
    x[0,0,1,0] = [-1.,-1.,-.5,1.]
    z = point(x)
    assert z['aligned','slope','cancellation']==2/3
    assert z['aligned','1','fidelity']==.5
    assert z['aligned','-1','opposition']==1
    assert np.isnan(z['conjugate','1','cancellation']) and np.isnan(z['difference','1','fidelity'])
    assert not opposite(1e-10,-1.)
    print('Synthetic Cartesian draws, weighted cancellation, ties, undefined ratios and endpoints passed.')


if __name__=='__main__':
    fixture()
    if not sys.argv[1:]:
        assert Path('decision.log').is_file()
        from replay import verified
        audit(*verified())
    elif sys.argv[1:]!=['--self-test']:
        raise SystemExit('Use --self-test or no arguments.')
