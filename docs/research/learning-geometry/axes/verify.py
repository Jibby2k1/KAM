import numpy as np, sys, csv
from pathlib import Path
from analyze import R,T,arms,load
from math import pi,fsum,sqrt
path=Path(sys.argv[1])
x=load(path)
maxima=np.zeros(5)
for j in range(4):
    rng=np.random.default_rng([7319041,j])
    theta=rng.uniform(0,2*pi,256)
    offset=rng.uniform(0,pi,256)
    f=np.load(path/f'shard{j}.npz')
    assert np.allclose(theta,f['theta']) and np.allclose(offset,f['sham'])
    sl=slice(None,None,16)
    size=(256,256,32)
    base=rng.uniform(0,2*pi,size)[:,sl]
    sel=rng.random(size)[:,sl]
    pool=np.full(size,np.nan).ravel()
    while np.isnan(pool).any():
        idx=np.flatnonzero(np.isnan(pool))
        a=rng.uniform(0,2*pi,len(idx))
        ok=rng.random(len(idx))<np.sin(2*a)**2
        pool[idx[ok]]=a[ok]
    endpoint=pool.reshape(size)[:,sl]
    h=np.sign(rng.random(size)[:,sl]-.5)
    coins=rng.random(size)[:,sl]
    for i,r in enumerate(R):
        phi=np.where(sel>=abs(r),base,endpoint+pi/4*(r<0))
        z=np.sqrt(2)*np.exp(1j*(phi-theta[sl,None]))
        features=np.stack([np.ones_like(h),h,z.real*z.imag,(z.real**2-z.imag**2)/2],-1)
        y=np.log(coins/(1-coins))<np.sin(2*phi)+.6*h
        w=np.zeros((16,4))
        for step,F in enumerate(features,1):
            p=1/(1+np.exp(-(F*w[:,None]).sum(-1)))
            w+=.4*((y[step-1]-p)[...,None]*F).mean(1)
            if step not in T: continue
            saved=f['x'][i,T.index(step)]
            m=np.angle(-(z[:step].conj()**4).sum((0,2)))/2
            u=w[:,2]+1j*w[:,3]
            choose=(u*np.exp(-1j*m))
            directions=np.stack([np.angle(u),m,m+pi/2,m+offset[sl],2*theta[sl],
                                 m+np.where(abs(choose.real)>=abs(choose.imag),0,pi/2)])
            projected=(u+u.conj()*np.exp(2j*directions))/2
            diff=[np.max(abs(np.sin(directions-saved[0,:,sl]))),
                  np.max(abs(projected-saved[1,:,sl]-1j*saved[2,:,sl])),
                  np.max(abs(w[:,:2].T-saved[3:5,0,sl]))]
            maxima[0]=max(maxima[0],*diff)
            err=abs((saved[0]-2*theta+pi/2)%pi-pi/2)
            maxima[1]=max(maxima[1],abs(err*90/pi-saved[5]).max(),abs(np.sin(err)**2-saved[6]).max())
            for nodes,subset in [(256,slice(None)),(512,sl)]:
                a=np.arange(nodes)*2*pi/nodes
                X,Y=np.sqrt(2)*np.exp(1j*a).real,np.sqrt(2)*np.sin(a)
                for k,idx in [(1,7),(4,8)]:
                    obs=(X*k+1j*Y/k)*np.exp(-1j*theta[subset,None])
                    c,b,o,H=saved[1:5,:,subset,None]
                    est=o+c*obs.real*obs.imag+b*(obs.real**2-obs.imag**2)/2
                    loss=0
                    for s in [-1,1]:
                        truth=X*Y+.6*s
                        p=1/(1+np.exp(-truth))
                        l=est+s*H
                        ce=p*np.logaddexp(0,-l)+(1-p)*np.logaddexp(0,l)
                        loss+=500*np.mean((ce+p*np.log(p)+(1-p)*np.log1p(-p))*(1-r*np.cos(4*a)),axis=-1)
                    ix=2+(nodes==512)
                    maxima[ix]=max(maxima[ix],np.max(abs(loss-saved[idx,:,subset])))
for row in csv.DictReader(open('primary.csv')):
    a=x[R.index(float(row['rho'])),-1,8]
    y=a[arms.index(row['first'])]-a[arms.index(row['minus'])]
    m=fsum(y)/1024
    d=3.1*sqrt(fsum((v-m)**2 for v in y)/(1023*1024))
    maxima[4]=max(maxima[4],*(abs(t-float(row[k])) for k,t in zip(['mean','lo','hi'],[m,m-d,m+d])))
print('max absolute errors: replay, angle/leakage, loss, double nodes, primary',maxima)
assert np.all(maxima<[1e-9,1e-6,1e-8,1e-5,1e-9])
