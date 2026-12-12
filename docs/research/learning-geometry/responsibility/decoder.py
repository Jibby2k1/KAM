import math,hashlib
import torch as t
import torch.nn as nn
import torch.nn.functional as f

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
        self.register_buffer("future",t.ones(128,128,dtype=t.bool).triu(1))
    def forward(self,x):
        B,L,d=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(B,L,3,3,d//3).permute(2,0,3,1,4).unbind(0)
        z=(q@k.transpose(-1,-2))/math.sqrt(d//3)
        a=z.masked_fill(self.future[:L,:L],-t.inf).softmax(-1)
        h=x+self.out((a@v).transpose(1,2).reshape(B,L,d))
        return h+self.ff(h)

class Decoder(nn.Module):
    def __init__(self,d=96,V=2046):
        super().__init__()
        self.embed=nn.Embedding(V,d)
        self.pos=nn.Parameter(t.randn(128,d)*.2)
        self.body=nn.Sequential(Block(d),Block(d),nn.LayerNorm(d))
        self.vocab=nn.Linear(d,V)
    def forward(self,x):
        h=self.body(self.embed(x)+self.pos[:x.size(1)])
        return self.vocab(h),h

def digest(xs):
    h=hashlib.sha256()
    for x in xs:h.update(x.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()

def warm(model,windows,steps=512,batch=32):
    optimizer=t.optim.AdamW(model.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
    losses=[]
    for j in range(1,steps+1):
        lr=.002*j/32 if j<=32 else .0011+.0009*math.cos(math.pi*(j-32)/(steps-32))
        optimizer.param_groups[0]['lr']=lr
        r=windows[(j-1)*batch:j*batch]
        z,_=model(r[:,:-1])
        loss=f.cross_entropy(z.flatten(0,1),r[:,1:].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        losses.append(loss.detach())
    model.eval().requires_grad_(False)
    costs=t.stack(losses)
    assert t.isfinite(costs).all()
    return costs.tolist()
