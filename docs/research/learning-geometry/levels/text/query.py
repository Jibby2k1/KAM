import torch as t
ARMS=['L','S','H']
def bend(q,b,mode):
 if mode=='L':z=q
 elif mode=='S':z=q.abs()
 elif mode=='H':z=q*t.tanh(q)
 else:raise ValueError(mode)
 return q+t.tanh(b)[None,:,None,:]*z
def forward(self,x):
 n,l,d=x.shape
 q,k,v=self.qkv(self.norm(x)).reshape(n,l,3,3,d//3).permute(2,0,3,1,4).unbind(0)
 s=bend(q,self.bend,self.mode)@k.transpose(-1,-2)/4.
 weights=s.masked_fill(self.future[:l,:l],-t.inf).softmax(-1)
 h=x+self.out((weights@v).transpose(1,2).reshape(n,l,d))
 return h+self.ff(h)
def attach(net,mode):
 assert mode in ARMS
 for block in net.body[:2]:
  block.bend=t.nn.Parameter(net.pos.new_zeros(3,16))
  block.mode=mode
  block.forward=forward.__get__(block,type(block))
 return net
