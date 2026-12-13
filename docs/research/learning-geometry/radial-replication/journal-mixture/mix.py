"""Fixed equal-weight probability mixtures. No fitting on the evaluation panel."""
import numpy as np
import torch as t
from calibration import forward
from reference import V, fit, solve, prepare


def sparse_context(x, model):
    """Return updates to one-key probabilities for the two-key contexts in x."""
    q, token, count, ptr = model
    context = x[:,:-1].copy()
    context[:,1:] += V*x[:,:-2]
    context[:,0] += V*V
    flat = context.ravel()
    begin = ptr[np.minimum(flat,V*V)]
    n = ptr[np.minimum(flat+1,V*V)]-begin
    i = np.repeat(np.arange(len(flat)),n)
    k = begin[i]+np.arange(len(i))-(np.cumsum(n)-n)[i]
    j = token[k]
    smooth = np.maximum(1,2*n)
    lam = smooth/(smooth + np.bincount(i,weights=count[k],minlength=len(flat)))
    update = q[flat[i]%V,j]+count[k]/smooth[i]
    return i, j, update, lam


def distribution(x, model, q):
    i,j,update,lam = sparse_context(x,model)
    def tensor(a):
        return t.as_tensor(a,device=q.device)
    p = q[tensor(x[:,:-1].ravel())]
    p[tensor(i),tensor(j)] = tensor(update)
    p *= tensor(lam)[:,None]
    return p.view(len(x),x.shape[1]-1,V)


def metrics(logprob, ranker, y):
    truth = ranker.gather(-1,y[...,None])
    ids = t.arange(V,device=y.device)
    rank = (1+((ranker>truth)|((ranker==truth)&(ids<y[...,None]))).sum(-1)).double()
    loss = -logprob.gather(-1,y[...,None]).squeeze(-1)
    return t.stack((loss,rank.log(),(rank==1).double(),1/rank),-1).mean(1)


@t.no_grad()
def score(train, dev, panel, pair):
    x, mask = panel
    model = fit(np.asarray(train,dtype=np.int64))
    beta = solve(prepare(np.asarray(dev,dtype=np.int64),model)[0])
    q = t.as_tensor(model[0],device=x.device)
    ref = prepare(x.cpu().numpy(),model)[0](beta)[0].mean(1)
    batches = []
    targets = []
    assert len(pair)==2
    for i,(m,probe,scale,expected) in enumerate(pair):
        assert .5 <= scale <= 2.
        for b in m.body[:2]:
            assert b.patch is None and bool(b.clamp_choice)==(i==1)
            b.patch='clamp'
    try:
        for u,a in zip(x.split(32),mask.split(32)):
            y=u[:,1:]
            raw=distribution(u.cpu().numpy(),model,q)
            assert (raw>0).all() and (raw.sum(-1)-1).abs().max()<1e-12
            logcount=(raw.log()*beta).log_softmax(-1)
            base=metrics(logcount,raw,y)
            def label(logs):
                return logs.gather(-1,y[...,None]).squeeze(-1)
            logs=[label(logcount)]
            neural=[]; mixed=[]
            for m,probe,scale,_ in pair:
                z=forward(m,probe,u,a)[1].double()
                logneural=(z*scale).log_softmax(-1)
                logmix=t.logaddexp(logcount,logneural)-np.log(2.)
                logs.append(label(logneural))
                t.testing.assert_close(label(logmix),t.logaddexp(logs[0],logs[-1])-np.log(2.),atol=1e-12,rtol=0)
                assert logmix.logsumexp(-1).abs().max()<1e-12
                neural.append(metrics(logneural,z,y))
                mixed.append(metrics(logmix,logmix,y))
            targets.append(t.stack(logs).cpu().numpy())
            batches.append(t.stack([base,*neural,*mixed]).cpu().numpy())
    finally:
        for m,*_ in pair:
            for b in m.body[:2]:b.patch=None
    values=np.concatenate(batches,axis=1)
    assert values.shape==(5,len(x),4) and np.isfinite(values).all()
    np.testing.assert_allclose(values[0,:,0],ref,rtol=0,atol=1e-10)
    for i,p in enumerate(pair):
        np.testing.assert_allclose(values[1+i],p[3],rtol=0,atol=1e-10)
    target_logs=np.concatenate(targets,axis=1)
    verify_target_logs(target_logs,values)
    return dict(target_logs=target_logs,score=values,beta=np.array([beta,pair[0][2],pair[1][2]]))


def verify_target_logs(target_logs,values):
    assert target_logs.shape==(3,values.shape[1],150)
    assert target_logs.dtype==np.float64 and np.isfinite(target_logs).all() and target_logs.max()<=0
    mixed=np.logaddexp(target_logs[:1],target_logs[1:])-np.log(2.)
    loss=-np.concatenate((target_logs,mixed)).mean(-1)
    np.testing.assert_allclose(loss,values[:,:,0],rtol=0,atol=1e-10)


def save(task, train, dev, panel, pair):
    output=score(train,dev,panel,pair)
    name=f'mix-{task}.npz'
    with open(name,'xb') as f:
        np.savez_compressed(f,task=task,**output)
    print(name,'complete',flush=True)
