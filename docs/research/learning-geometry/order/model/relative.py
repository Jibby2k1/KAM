"""Static relative logits for one head in the first block. No optimizable state."""
import torch as t,math
ARMS=('DN','D1','D0','D2','PN','P1')
def forward(self,x):
    n,l,d=x.shape
    q,k,v=self.qkv(self.norm(x)).reshape(n,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
    s=q@k.transpose(-1,-2)/4.
    mask=self.future[:l,:l]
    if self._kind=='P':s=self._adjust(s,mask,self.rule,self.amplitude)
    s=s+self.relative[:, :l, :l]
    a=s.masked_fill(mask,-t.inf).softmax(-1)
    h=x+self.out((a@v).transpose(1,2).reshape(n,l,d))
    return h+self.ff(h)
def attach(shape,net,arm):
    assert arm in ARMS
    layer=net.body[0]
    assert not hasattr(layer,'relative')
    W=t.zeros((3,128,128),dtype=net.pos.dtype,device=net.pos.device)
    if arm[1]!='N':
        idx=t.arange(2,128,device=net.pos.device)
        W[0,idx,idx-int(arm[1])]=math.log(32.)
    layer.register_buffer('relative',W,persistent=False)
    layer._kind=arm[0]
    layer._adjust=shape.adjust
    layer.forward=forward.__get__(layer,type(layer))
    return net
