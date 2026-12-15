"""One prefix at a time. No feedback model, projection, labels or future tokens."""
import torch as t
import math
from collections import deque

class Reader:
    def __init__(self, coefficients, beta):
        c=coefficients.detach().double().clone()
        if c.shape!=(2,43) or not t.isfinite(c).all() or not (c[:,14:28]>0).all():
            raise ValueError("invalid reader")
        if not 0 < beta <= 4: raise ValueError("invalid inverse temperature")
        self.c=c
        self.beta=float(beta)
        self.counts=t.zeros(2046,dtype=t.long,device=c.device)
        self.previous=None
        self.history=deque(maxlen=32)
        self.n=self.types=0

    @t.no_grad()
    def step(self,token,logits):
        if self.n>=150 or not 0<=token<2046: raise ValueError("outside training format")
        if logits.shape!=(2046,) or not t.isfinite(logits).all() or logits.device!=self.c.device:
            raise ValueError("invalid baseline scores")
        self.counts[token]+=1
        n=int(self.counts[token])
        self.types+=int(n==1)
        self.n+=1
        self.history.append(n==1)
        recent=list(self.history)
        x=logits.double()*self.beta
        facts=t.tensor([self.types/150,self.types/self.n,0,n==1,token==self.previous,
                        *[sum(recent[-k:])/min(k,self.n) for k in (4,16,32)]],
                       device=x.device,dtype=t.float32)
        facts[2]=self.counts[token].float().log()/math.log(150)
        self.previous=token
        s=self.counts>0
        out=t.empty_like(x)
        scales=[]
        for mask,c in zip([s,~s],self.c):
            v=x[mask]
            lp=v.log_softmax(0)
            p=lp.exp()
            features=t.cat([facts.double(),t.stack([x.new_tensor(self.n/150),
                x.new_tensor(math.log(len(v))),-(p*lp).sum(),p.max(),
                (p*(v-p@v)**2).sum(),v.logsumexp(0)-x.logsumexp(0)])])
            b=(c[42]+((features-c[:14])/c[14:28])@c[28:42]).clamp(.25,2.)
            scales.append(b)
            out[mask]=(b*v).log_softmax(0)+logits[mask].double().logsumexp(0)
        return out.log_softmax(0),t.stack(scales)
