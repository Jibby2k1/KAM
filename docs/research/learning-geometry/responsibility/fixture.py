from run import *
from lookup import fields

def checks(dev):
    cfg()
    rng=np.random.default_rng(3302)
    x=rng.integers(0,9,size=(5,129),dtype=np.int16)
    z=fields(x)
    xx=x.copy()
    xx[:,92:]=(xx[:,92:]+1)%9
    np.testing.assert_array_equal(z[:,:91],fields(xx)[:,:91])
    aa=t.tensor(z,device=dev,dtype=t.float64)
    a,m=laws(aa)
    assert (m[...,0]!=m[...,1]).any() and (m[...,1]!=2*m[...,3]-m[...,0]).any()
    old,add=tables(aa)
    for arm in TRAINS:
        u=t.linspace(-5.,6.,640,dtype=t.float64,device=dev).view(5,128).requires_grad_()
        p=u.sigmoid()
        loss=-p.log()
        score=criterion(loss,(old,add),arm)
        g,=t.autograd.grad(score,u)
        if arm=='N':
            target=loss.mean()
            ref=t.ones_like(u)
        else:
            pred=(1-a)*p+a*m[...,dict(C=0,J=2,R=3,F=2)[arm]]
            ref=(1-a)*p/pred
            target=-pred.log().mean()
            if arm=='F':
                ref=ref.clamp_min(.5)
                target=(ref*loss).mean()
        t.testing.assert_close(score,target,rtol=1e-11,atol=1e-13)
        t.testing.assert_close(g,ref*(p-1)/u.numel(),rtol=1e-11,atol=1e-13)
    b=t.tensor(x.astype(np.int64),device=dev)
    c=t.tensor(xx.astype(np.int64),device=dev)
    f=t.tensor(z,device=dev)
    qz=t.tensor([[0.,0.],[-3.,4.],[2.,3.]],device=dev)
    t.testing.assert_close(turn(qz).norm(dim=-1),qz.norm(dim=-1))
    initial=[]
    for q in QUERIES:
        baseline=build(4,q,dev)
        initial.append(digest(baseline.parameters()))
        with t.no_grad():
            logits=baseline(b[:,:-1])[0]
            t.testing.assert_close(logits[:,:92],baseline(c[:,:-1])[0][:,:92],rtol=0,atol=0)
            sv,d=eval_panel(baseline,(b,f,np.array([0,0,1,2,3])))
            assert sv.shape==(6,4) and d.shape==(6,8) and d[:2,0].sum()==320
            p=logits.double().softmax(-1).gather(-1,b[:,1:,None]).squeeze(-1)
            full=t.cat([p[...,None],(1-a[...,None])*p[...,None]+a[...,None]*m],2)
            np.testing.assert_allclose(sv.sum(1),(-full[:,64:].log()).sum((0,1)).cpu().numpy(),rtol=3e-7)
        hx=[]
        for rep in range(2):
            net=build(4,q,dev);opt=t.optim.AdamW(net.parameters(),lr=.002,betas=(.9,.95),foreach=False)
            for arm in TRAINS:
                opt.zero_grad(set_to_none=True)
                l=criterion(nll(net,b),tables(f),arm)
                l.backward()
                assert all(g.grad is not None and t.isfinite(g.grad).all() for g in net.parameters())
                t.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            hx.append(state_hash(net,opt))
        assert hx[0]==hx[1] and hx[0][0]!=initial[-1]
    assert initial[0]==initial[1]
    print(dev,'fixture passed, analytic gradient, causal lookup, grouped scores, exact one-step sequences',flush=True)
if __name__=='__main__':checks(sys.argv[1] if len(sys.argv)>1 else 'cpu')
