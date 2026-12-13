"""Development-only scalar weights and a separate panel hindsight diagnostic."""
from scalar import optimize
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
def score(train, dev, panel, pair,extra=None):
    x, mask = panel
    model = fit(np.asarray(train,dtype=np.int64))
    beta = solve(prepare(np.asarray(dev,dtype=np.int64),model)[0])
    q = t.as_tensor(model[0],device=x.device)
    ref = prepare(x.cpu().numpy(),model)[0](beta)[0].mean(1)
    batches = []
    assert len(pair)==3
    for i,(m,probe,scale,expected) in enumerate(pair):
        assert .5 <= scale <= 2.
        for b in m.body[:2]:
            assert b.patch is None and bool(b.clamp_choice)
            b.patch='clamp'
    try:
        for u,a in zip(x.split(32),mask.split(32)):
            y=u[:,1:]
            raw=distribution(u.cpu().numpy(),model,q)
            assert (raw>0).all() and (raw.sum(-1)-1).abs().max()<1e-12
            logcount=(raw.log()*beta).log_softmax(-1)
            base=metrics(logcount,raw,y)
            neural=[]; mixed=[]
            for m,probe,scale,_ in pair:
                z=forward(m,probe,u,a)[1].double()
                logneural=(z*scale).log_softmax(-1)
                logmix=t.logaddexp(logcount,logneural)-np.log(2.)
                assert logmix.logsumexp(-1).abs().max()<1e-12
                neural.append(metrics(logneural,z,y))
                mixed.append(metrics(logmix,logmix,y))
            batches.append(t.stack([base,*neural,*mixed]).cpu().numpy())
    finally:
        for m,*_ in pair:
            for b in m.body[:2]:b.patch=None
    values=np.concatenate(batches,axis=1)
    assert values.shape==(7,len(x),4) and np.isfinite(values).all()
    np.testing.assert_allclose(values[0,:,0],ref,rtol=0,atol=1e-10)
    for i,p in enumerate(pair):
        np.testing.assert_allclose(values[1+i],p[3],rtol=0,atol=1e-10)
    result=dict(score=values,beta=np.array([beta,pair[0][2],pair[1][2],pair[2][2]]))



    for m,probe,scale,_ in pair:
        for block in m.body[:2]:block.patch='clamp'
    try:
        devmask=extra[0] if extra is not None else mask
        def evaluate(panel,choice):
            outcomes=[];metrics_list=[];fixed=[]
            for u,a in zip(panel[0].split(32),panel[1].split(32)):
                y=u[:,1:]
                raw=distribution(u.cpu().numpy(),model,q)
                lc=(raw.log()*beta).log_softmax(-1)
                lps=[lc]+[(forward(m,probe,u,a)[1].double()*scale).log_softmax(-1) for m,probe,scale,_ in pair]
                outcomes.append(t.stack([v.gather(-1,y[...,None]).squeeze(-1) for v in lps]).cpu().numpy())
                if choice is not None:
                    mix=[(lc.exp()*(1-float(a[0]))+l.exp()*float(a[0])).log() if 0<a[0]<1 else (lc if a[0]==0 else l) for l,a in zip(lps[1:],choice)]
                    half=[t.logaddexp(lc,l)-np.log(2.) for l in lps[1:]]
                    for v in mix:
                        assert t.isfinite(v).all() and v.logsumexp(-1).abs().max()<1e-12
                    metrics_list.append(t.stack([metrics(v,v,y) for v in mix]).cpu().numpy())
                    fixed.append(t.stack([metrics(v,v,y) for v in half]).cpu().numpy())
            truth=np.concatenate(outcomes,axis=1)
            cert=np.stack([optimize(lp,truth[0]) for lp in truth[1:]])
            if choice is None:return cert
            scores=np.concatenate(metrics_list,axis=1)
            halves=np.concatenate(fixed,axis=1)
            for i,a in enumerate(choice[:,0]):
                check=-np.log((1-a)*np.exp(truth[0])+a*np.exp(truth[i+1])).mean(1)
                np.testing.assert_allclose(scores[i,:,0],check,atol=1e-10,rtol=0)
            return scores,halves,cert
        result['choice']=evaluate((t.as_tensor(dev,device=x.device),devmask),None)
        for name,view in [('cordis',panel),('rfc',extra[1] if extra is not None else panel)]:
            result[name],result[name+'_half'],result[name+'_oracle']=evaluate(view,result['choice'])
        np.testing.assert_allclose(result['cordis_half'],values[4:],atol=1e-10,rtol=0)
        import gate
        def prefix(view,name=None,models=None):
            xx=[];tt=[];gg=[];ww=[]
            for u,a in zip(view[0].split(32),view[1].split(32)):
                y=u[:,1:]
                lc=(distribution(u.cpu().numpy(),model,q).log()*beta).log_softmax(-1)
                feat=[];target=[];scores=[];weights=[]
                for j,(m,probe,scale,_) in enumerate(pair):
                    ln=(forward(m,probe,u,a)[1].double()*scale).log_softmax(-1)
                    f=gate.features(ln,lc)
                    if models is None:
                        feat.append(f)
                        target.append(t.stack([v.gather(-1,y[...,None]).squeeze(-1) for v in (ln,lc)],-1))
                    else:
                        for par in models[j]:
                            lm=gate.logmix(ln,lc,f,par)
                            assert t.isfinite(lm).all() and lm.logsumexp(-1).abs().max()<1e-10
                            scores.append(metrics(lm,lm,y))
                            weights.append(gate.weight(f,par).mean(1))
                if models is None:
                    xx.append(t.stack(feat).cpu().numpy());tt.append(t.stack(target).cpu().numpy())
                else:
                    gg.append(t.stack(scores).cpu().numpy());ww.append(t.stack(weights).cpu().numpy())
            if models is None:
                pars=[]
                for f,y in zip(np.concatenate(xx,axis=1),np.concatenate(tt,axis=1)):
                    pars.append([gate.fit(v,y[...,0],y[...,1]) for v in (f,gate.shift(f))])
                return np.array(pars)
            result[name+'_gates']=np.concatenate(gg,axis=1).reshape(3,2,-1,4)
            result[name+'_weights']=np.concatenate(ww,axis=1).reshape(3,2,-1)
        result['params']=prefix((t.as_tensor(dev,device=x.device),devmask))
        for name,view in [('cordis',panel),('rfc',extra[1])]:
            prefix(view,name,result['params'])
    finally:
        for m,probe,scale,_ in pair:
            for block in m.body[:2]:block.patch=None
    return result

def save(task, train, dev, panel, pair,extra=None):
    output=score(train,dev,panel,pair,extra)
    name=f'mix-{task}.npz'
    with open(name,'xb') as f:np.savez_compressed(f,task=task,**output)
    print(name,'complete',flush=True)
