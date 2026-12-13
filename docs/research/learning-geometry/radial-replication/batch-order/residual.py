"""Full-prefix current-token alternatives and frozen interventions."""
from route import Route
import numpy as np
import torch as t
from context import mass
from train import score
from calibration import forward

def rotate(x):
    u,v=x.chunk(2,dim=-1)
    return t.cat((-v,u),-1)

def update(self,x):
    b,l,d=x.shape
    q,k,v=self.qkv(self.norm(x)).reshape(b,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
    z=(score(q,k,self.arm)+self.range_bias[:l,:l]).masked_fill(self.future[:l,:l],-t.inf)
    a=z.softmax(-1)
    near=a@v
    w=a.diagonal(dim1=-2,dim2=-1)
    c=self.scale.tanh()[None,:,None]
    raw=w+c*(1-w)
    signed=near+c[...,None]*(v-near)
    past=z.masked_fill(self.drop_self[:l,:l],-t.inf).softmax(-1)
    earlier=past@v
    if self.measure_recent:
        assert self.patch is None and not self.cross
        pre=mass(self,a)
        effective=pre+c.double()*(1-pre)
        effective=t.where(self.clamp_choice & (raw<0),mass(self,past),effective)
        self.recent_measure=t.stack((pre,effective),-1).mean((0,2))
    bounded=t.where((raw<0)[...,None],earlier,signed)
    biased=(z+self.scale[None,:,None,None]*self.eye[:l,:l]).softmax(-1)@v
    out=t.where(self.clamp_choice,bounded,signed)
    out=t.where(self.bias_choice,biased,out)
    if self.cross:out=Route.apply((signed if self.cross[0]=='s' else bounded).detach(),out)
    if self.patch=='open':out=signed
    if self.patch=='clamp':out=bounded
    if self.patch=='sham':out=signed+rotate(bounded-signed)
    if self.capture:
        diff=bounded-signed
        self.summary=t.stack([(raw<0).float(),(-raw).clamp_min(0),diff.norm(dim=-1),
                              (v-near).norm(dim=-1),w],-1).double().sum((0,2))
    h=x+self.out(out.transpose(1,2).reshape(b,l,d))
    return h+self.ff(h)

def install(m,source):
    assert source in ('ss','cs','sc','cc')
    for block in m.body[:2]:
        a=block.future
        assert t.equal(a,t.ones_like(a).triu(1))
        eye=t.eye(len(a),device=a.device,dtype=t.bool)
        block.register_buffer('eye',eye)
        block.register_buffer('drop_self',eye.clone())
        block.drop_self[0,0]=False
        block.register_buffer('bias_choice',a.new_tensor(source=='b'))
        block.register_buffer('clamp_choice',a.new_tensor(source[1]=='c'))
        block.scale=t.nn.Parameter(block.qkv.weight.new_zeros(3))
        block.cross=source if source[0]!=source[1] else None
        block.patch=None
        block.capture=False
        block.forward=update.__get__(block,type(block))

@t.no_grad()
def interventions(m,probe,panels,beta,reference):
    patches=[]
    for block in m.body[:2]:
        for mode in ('clamp','sham',None):
            block.patch=mode
            values=[]
            for u,a in panels:
                for x,mask in zip(u.split(32),a.split(32)):
                    z=forward(m,probe,x,mask)[1].double()*beta
                    y=x[:,1:,None]
                    values.append((z.logsumexp(-1)-z.gather(-1,y).squeeze(-1)).mean(1))
            v=t.cat(values).cpu().numpy()
            if mode is None:assert abs(v-reference).max()<1e-10
            else:patches.append(v)
    return np.stack(patches).reshape(2,2,-1)
