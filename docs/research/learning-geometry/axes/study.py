import numpy as np, torch as t, sys
from math import pi
R=[-.9,-.5,-.2,-.05,0,.05,.2,.5,.9]
T=[8,32,128,256]
def run(j,n,dev):
    rng=np.random.default_rng([7319041,j])
    def tensor(a): return t.as_tensor(a,device=dev,dtype=t.float64)
    theta=tensor(2*pi*rng.random(n))
    sham=tensor(pi*rng.random(n))
    shape=(256,n,32)
    base=2*pi*rng.random(shape)
    sel=rng.random(shape)
    end=np.empty(base.size)
    todo=np.arange(end.size)
    while len(todo):
        a=2*pi*rng.random(len(todo))
        take=2*rng.random(len(todo))<1-np.cos(4*a)
        end[todo[take]]=a[take]
        todo=todo[~take]
    end=end.reshape(shape)
    h=tensor(np.where(rng.random(shape)<.5,-1.,1.))
    coin=tensor(rng.random(shape))
    records=[]
    for r in R:
        phi=tensor(np.where(sel<abs(r),end+(pi/4 if r<0 else 0),base))
        z=2*(phi-theta[:,None])
        A,B=z.sin(),z.cos()
        Y=(coin<(t.sin(2*phi)+.6*h).sigmoid()).double()
        w=tensor(np.zeros((4,n)))
        rows=[]
        for i in range(256):
            g=(w[0,:,None]+w[1,:,None]*h[i]+w[2,:,None]*A[i]+w[3,:,None]*B[i]).sigmoid()-Y[i]
            w-=.4*t.stack([g,g*h[i],g*A[i],g*B[i]]).mean(2)
            if i+1 not in T: continue
            q=z[:i+1]*2
            m=t.atan2(q.sin().mean((0,2)),-q.cos().mean((0,2)))/2
            sup=t.atan2(w[3],w[2])
            choose=(t.cos(sup-m).abs()<t.sin(sup-m).abs())
            line=t.stack([sup,m,m+pi/2,m+sham,2*theta,m+choose.double()*pi/2])
            a,b=line.cos(),line.sin()
            amp=w[2]*a+w[3]*b
            d=line-2*theta
            L=amp*d.cos()
            D=amp*d.sin()
            out=[line,a*amp,b*amp,w[0].expand_as(line),w[1].expand_as(line),
                 d.cos().abs().clamp(max=1).acos()*90/pi,d.sin().square()]
            f=tensor(np.arange(256)*2*pi/256)
            for k in (1,4):
                X,Y0=2**.5*f.cos(),2**.5*f.sin()
                cost=0
                for sign in (-1,1):
                    true=X*Y0+.6*sign
                    pred=(w[0]+sign*w[1])[None,:,None]+L[:,:,None]*(X*Y0)+D[:,:,None]*((k*X)**2-(Y0/k)**2)/2
                    soft=lambda x:t.logaddexp(x,t.zeros_like(x))
                    cost=cost+500*((soft(pred)-soft(true)-true.sigmoid()*(pred-true))*(1-r*t.cos(4*f))).mean(-1)
                out.append(cost)
            rows.append(t.stack(out))
        records.append(t.stack(rows))
    return t.stack(records).cpu().numpy(),theta.cpu().numpy(),sham.cpu().numpy()

if __name__=='__main__':
    if len(sys.argv)==1:
        x,_,_=run(99,8,'cpu')
        assert np.isfinite(x).all() and x[:,:,7:].min()>-1e-9
        assert np.max(abs(x[:,:,6,1]+x[:,:,6,2]-1))<1e-12
        assert np.max(abs(x[:,:,5,4]))<1e-10
        assert np.max(abs(x[:,:,1:3,1]+x[:,:,1:3,2]-x[:,:,1:3,0]))<1e-12
        print('fixture OK',x.shape)
    else:
        j=int(sys.argv[1])
        print(t.__version__,np.__version__,t.cuda.get_device_name())
        x,theta,sham=run(j,256,'cuda')
        np.savez('shard%d.npz'%j,x=x,theta=theta,sham=sham)
