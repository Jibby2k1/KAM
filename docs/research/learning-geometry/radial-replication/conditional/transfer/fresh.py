import numpy as np, itertools as it, string, json, hashlib, sys
from pathlib import Path
abc=string.ascii_letters[12:28]
rng=np.random.default_rng(775431)
def words(n,k):
    return rng.permutation([''.join(x) for x in it.product(abc,repeat=n)])[:k]
roots=words(2,192)[96:]
tails=words(3,3072)[1536:].reshape(96,4,4)
sets=[ [ [a+t for t in s] for s in f] for a,f in zip(roots,tails)]
manifest=json.dumps(dict(train=sets[:64],held=sets[64:]),indent=1)+'\n'
def cases(fs,rev=False):
    rows=[]
    for f in fs:
        for names in f:
            for i,j,k,n,t,q in it.product(range(2),repeat=6):
                fields=[(names[i],t^i),(names[1-i],1^t^i),(names[2+j],n^j),(names[3-j],1^n^j)]
                fields=fields[2*k:]+fields[:2*k]
                if rev:
                    prompt='ask '+names[q]+' | '+', '.join(f'{v} for {a}' for a,v in fields[::-1])
                    ask,body=prompt.split(' | ')
                    query=ask.split()[1]
                    rec=[p.split(' for ')[::-1] for p in body.split(', ')]
                else:
                    prompt=';'.join(f'{a}={v}' for a,v in fields)+'?'+names[q]
                    body,query=prompt.split('?')
                    rec=[p.split('=') for p in body.split(';')]
                keys,vals=zip(*rec)
                assert len(set(keys))==4 and int(dict(rec)[query])==t^q
                rows.append(([ [abc.index(c)+16*p for p,c in enumerate(a)] for a in (*keys,query)],list(map(int,vals)),t^q))
    x,v,y=map(np.array,zip(*rows))
    assert (y.reshape(-1,4)==[0,1,1,0]).all() and (v.sum(1)==2).all()
    return x,2.*v-1,2.*y-1
D=24
def init(seed):
    g=np.random.default_rng(seed)
    return [g.normal(size=(80,D))/np.sqrt(5),g.normal(size=(80,D))/np.sqrt(5),g.normal(size=D)*.2,g.normal(size=D)*.2]
def net(P,X,V,Y,split,grad=False):
    U,W,b,r=P
    Q=U[X[:,4]].sum(1)
    K=W[X[:,:4]].sum(2)
    H=V[:,:,None]*b
    if not split: H=K=K+H
    S=(K*Q[:,None]).sum(2)/np.sqrt(D)
    A=np.exp(S-S.max(1,keepdims=True)); A/=A.sum(1,keepdims=True)
    L=H@r
    z=(A*L).sum(1)
    if not grad:return z,S
    dz=-Y/(1+np.exp(Y*z))/len(Y)
    dl=A*dz[:,None]
    ds=dl*(L-z[:,None])/np.sqrt(D)
    dq=(K*ds[:,:,None]).sum(1)
    dk=ds[:,:,None]*Q[:,None]
    dh=dl[:,:,None]*r
    du,dw=np.zeros_like(U),np.zeros_like(W)
    np.add.at(du,X[:,4],dq[:,None])
    np.add.at(dw,X[:,:4],(dk if split else dk+dh)[:,:,None])
    return [du,dw,((dh if split else dk+dh)*V[:,:,None]).sum((0,1)),(dl[:,:,None]*H).sum((0,1))]
def fit(seed,split):
    P=init(seed); m=[0]*4; h=[0]*4
    g=np.random.default_rng(1000+seed)
    for t in range(1,321):
        ix=(4*g.integers(len(train[2])//4,size=(16,1))+np.arange(4)).ravel()
        for i,d in enumerate(net(P,*(a[ix] for a in train),split,True)):
            m[i]=.9*m[i]+.1*d; h[i]=.999*h[i]+.001*d*d
            P[i]-=.01*m[i]/(1-.9**t)/(np.sqrt(h[i]/(1-.999**t))+1e-8)
    return P
def linear(x,v,y):
    return np.c_[np.eye(60)[x].sum(2).reshape(len(y),-1),v,np.ones(len(y))]
train=cases(sets[:64])
