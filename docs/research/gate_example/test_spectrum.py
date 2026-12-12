"""Local response of an exact penalized EM map on fixed, binary-component mixtures."""
import numpy as np
from scipy.special import expit
from scipy.linalg import eigh
import matched_gate as fit

def study(rows,params):
    f,_,info = fit._role(rows)
    assert info == params['fit'] and params['ridge'] == fit.RIDGE
    x=fit._design(f,params['stats'])
    n,p=x.shape
    assert p==14
    ridge=np.eye(p)*fit.RIDGE
    def gram(w):
        g=(x.T*w)@x/n
        return .5*(g+g.T)
    def one(arm):
        beta=np.array(params['heads'][arm]['beta'])
        offset,lo,hi=fit._lines(f,arm)
        offset2,ll,lh=fit._log_lines(f,arm)
        np.testing.assert_array_equal(offset,offset2)
        t=offset+x@beta
        g=expit(t)
        r=expit(t+(lh-ll))
        C=gram(g*(1-g))+ridge
        M=gram(r*(1-r))
        grad,h=fit._derivatives(x,t,ll,lh,beta)
        np.testing.assert_allclose(h,C-M,rtol=0,atol=2e-13)
        assert np.max(abs(grad))<=1e-10 and np.linalg.eigvalsh(h)[0]>0
        vals,V=eigh(M,C)
        assert vals.min()>=-1e-11 and vals.max()<1
        np.testing.assert_allclose(V.T@C@V,np.eye(p),atol=2e-10)
        np.testing.assert_allclose(V.T@h@V,np.diag(1-vals),atol=2e-10)
        T=np.eye(p)*np.geomspace(.5,2.,p)+np.diag(np.full(p-1,.3),1)
        reparam=eigh(T.T@M@T,T.T@C@T,eigvals_only=True)
        np.testing.assert_allclose(vals,reparam,atol=2e-10)
        if arm=='free':assert not np.any(vals)
        def step(a):
            t=offset+x@a
            z=expit(t)*hi
            resp=z/(z+expit(-t)*lo)
            b=a.copy()
            for _ in range(12):
                q=expit(offset+x@b)
                grad=x.T@(q-resp)/n+ridge@b
                if np.max(abs(grad))<=2.e-14:
                    return b
                b=b-np.linalg.solve(gram(q*(1-q))+ridge,grad)
            raise RuntimeError('inexact M step')
        def check(eps,iters,indices):
            response=[]
            for i in indices:
                a,b=beta+eps*V[:,i],beta-eps*V[:,i]
                for _ in range(iters):
                    a,b=step(a),step(b)
                response.append(V.T@C@((a-b)/(2*eps)))
            response=np.stack(response,axis=1)
            target=np.diag(vals**iters)[:,indices]
            error=np.linalg.norm(response-target,axis=0)
            assert max(error)<(1.e-4 if iters==1 else 1.e-3),error
            return response[indices,np.arange(len(indices))].tolist(),error.tolist()
        obs,err=check(1.e-5,1,list(range(p)))
        alt,ealt=check(2.e-5,1,list(range(p)))
        obs10,err10=check(1.e-5,10,[p-1])
        return dict(eigenvalues=vals.tolist(),observed=obs,errors=err,observed2=alt,errors2=ealt,
                    slow10=float(vals[-1]**10),measured10=obs10[0],error10=err10[0],
                    grad_inf=float(abs(grad).max()),min_h=float(np.linalg.eigvalsh(h)[0]),
                    reparam_error=float(max(abs(vals-reparam))),
                    C=C.tolist(),M=M.tolist())
    return {arm:one(arm) for arm in fit.FITTED}

def measure(rows,params):
    f,_,info=fit._role(rows)
    assert info==params['fit'] and params['ridge']==fit.RIDGE
    x=fit._design(f,params['stats'])
    s=np.linalg.svd(x,compute_uv=False)
    assert x.shape[1]==14
    def compress(a):
        return np.concatenate([a[...,:1],(a[...,1:2]+a[...,2:3])/np.sqrt(2),a[...,3:]],axis=-1)
    xp=compress(x)
    ss=np.linalg.svd(xp,compute_uv=False)
    change=np.zeros(x.shape[1])
    change[1:3]=1,-1
    gates={}
    for name in fit.FITTED:
        w=np.array(params['heads'][name]['beta'])
        wp=compress(w)
        gates[name]=dict(coefficient_gap=float(abs(w[1]-w[2])),
                         unit_change=float(abs(x@(w+change)-x@w).max()),
                         collapsed_change=float(abs(xp@wp-x@w).max()),
                         sqnorm_change=float(abs(w@w-wp@wp)))
    return dict(eligible=len(x),hosts=info['hosts'],knots=fit.KNOTS[:6],
                below=[int((f['z']<t).sum()) for t in fit.KNOTS[:6]],min_z=float(f['z'].min()),
                max_gap=float(abs(x[:,1]-x[:,2]).max()),relative_singular=(s/s[0]).tolist(),
                rank=int((s>s[0]*1e-10).sum()),collapsed_relative_singular=(ss/ss[0]).tolist(),gates=gates)


if __name__=='__main__':
    from test_fit import make
    train, cal = make(3600,0), make(1800,50)
    params = fit.train(train,cal)
    for arm, metrics in study(train,params).items():
        print(arm, 'one-step error', max(metrics['errors']+metrics['errors2']),
              'ten-step error', metrics['error10'])
    # Synthetic case where the first hinge is active on every row.
    # Verify the exact reduction for equal coefficients at a repeated column.
    import copy
    trial=copy.deepcopy(params)
    for head in trial['heads'].values():
        head['beta'][2]=head['beta'][1]
    tied=copy.deepcopy(train)
    # Choose rows where the hinge is linear. Center and scale in this subset.
    sel=tied['z']>=-3
    tied={k:v[sel] for k,v in tied.items()}
    x,_,trial['fit']=fit._role(tied)
    raw=fit._raw(x)
    trial['stats']=dict(mean=raw.mean(0),scale=raw.std(0).clip(min=1e-6))
    report=measure(tied,trial)
    assert report['max_gap'] < 1e-12
    for row in report['gates'].values():
        assert max(row.values())<1e-11
    print('Tied-coordinate checks passed.')
