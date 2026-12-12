"""Generated four-token laws. No scored tapes required."""
import numpy as np
from scipy.special import expit,logit
from cross import evaluate,grouped,contrasts,fit,close

def test():
    rng=np.random.default_rng(73825)
    n=320
    b=rng.uniform(.05,.95,n)
    a0=rng.uniform(.002,.2,n)
    s=b+(1-b)*a0
    p=rng.dirichlet([2,3,1,2],n)
    p[:,:2]*=(b/p[:,:2].sum(1))[:,None]
    p[:,2:]*=((1-b)/p[:,2:].sum(1))[:,None]
    h,c=(np.pad(rng.dirichlet([1,2],n),((0,0),(0,2))) for _ in range(2))
    k=np.zeros_like(h)
    k[:,2:]=p[:,2:]/(1-b)[:,None]
    idx=np.arange(n)
    y=idx%4
    obs=lambda x:x[idx,y]
    x=rng.normal(size=(n,6)); x[:,0]=logit(b)
    tape=dict(x=x,b=b,z=logit(s),s=s,a0=a0,p=obs(p),h=obs(h),k=obs(k),
              copy=obs(c),valid=np.ones(n,bool),hit=y<2,host=idx%7,
              stock=obs((1-a0[:,None])*p+a0[:,None]*c))
    params=dict(version=fit.VERSION,features=fit.FEATURES,knots=fit.KNOTS,grid=fit.GRID,clip=fit.CAP,
                stats=dict(mean=np.zeros(19),scale=np.ones(19)),heads={
                arm:dict(beta=rng.normal(size=14)*.12,strength=.75) for arm in fit.FITTED})
    params['heads']['convex']['beta'][1]=4.
    losses,stats=evaluate(tape,params)
    full=grouped(tape,losses,stats,np.ones(n,bool))
    assert sum(full['counts']['all'])==n
    subset=grouped(tape,losses,stats,idx<28)
    assert sum(subset['counts']['all'])==28
    t={}
    for g,arm in [('A','convex'),('B','raw')]:
        head=params['heads'][arm]
        z=tape['z']
        design=np.column_stack((np.ones(n),z,np.maximum(z[:,None]-np.array(fit.KNOTS[:6]),0),x))
        t[g]=logit(a0)+.75*np.clip(design@head['beta'],-8,8)
    t.update(O=logit(a0),M=.5*(t['A']+t['B']))
    for name,d in losses.items():
        alpha=expit(t[name[0]])[:,None]
        q=p*(1-alpha)+alpha*dict(c=c,h=h,m=.5*(h+c))[name[1]]
        close(q.sum(1),1.)
        close(-np.log(obs(q)),d['token'])
        close(-np.log(np.where(y<2,q[:,:2].sum(1),q[:,2:].sum(1))),d['event'])
    gains=contrasts(losses)
    # The paired interaction is the log of a cross ratio. Its sign follows
    # from the gate difference and the change in the observed word's weight.
    A, B = expit(t["A"]), expit(t["B"])
    Bh = (1-B)*obs(p) + B*obs(h)
    Ac = (1-A)*obs(p) + A*obs(c)
    determinant = (B-A)*(obs(c)-obs(h))*obs(p)
    interaction = gains["interaction"]["token"]
    close(interaction, np.log1p(determinant / (Bh*Ac)))
    away = np.abs(interaction) > 1e-11
    assert np.array_equal(np.sign(interaction[away]), np.sign(determinant[away]))
    assert (interaction > 1e-6).any() and (interaction < -1e-6).any()
    close(interaction[~tape["hit"]], 0.)
    close(gains['component']['event'],0.)
    close(gains['component']['miss'],0.)
    close(gains['gate']['event'],gains['total']['event'])
    close(gains['total']['token'],gains['component_first']['token']+gains['gate_second']['token'])
    same=dict(tape,copy=tape['h'],stock=(1-a0)*obs(p)+a0*obs(h))
    same_scores,_=evaluate(same,params)
    close(contrasts(same_scores)['component']['token'],0.)
    for flag in (False,True):
        edge=dict(tape,hit=np.full(n,flag),b=np.full(n,float(flag)),s=np.full(n,float(flag)),
                  valid=np.zeros(n,bool),z=np.zeros(n),a0=np.zeros(n),stock=obs(p),
                  h=float(flag)*obs(p),k=float(not flag)*obs(p))
        vals,_=evaluate(edge,params)
        for d in vals.values():close(d['token'],-np.log(obs(p)))
    print('Passed four-token fixture with 320 eligible and 640 boundary rows, 10 laws, 7 groups')
if __name__=='__main__':test()
