from run import *
sys.path.insert(0,'../xpiecelearn-v1')
from pieces import lengths,table
t.set_num_threads(1)
flags=table()
@t.no_grad()
def check(arch,seed):
 m=make(192,arch,seed,'cpu')
 m.flag=t.nn.Parameter(t.randn(192))
 pr=t.nn.Linear(192,1)
 def forward(w,a):
  x=w[:,:-1]
  bit=t.from_numpy(lengths(x.numpy(),flags)>1)
  h=first(m,x,t.zeros_like(bit) if a in 'UM' else bit,None)
  out=last(m,gate(m,h,pr(h).squeeze(-1),bit,None,a))
  if a=='U':t.testing.assert_close(out,m(x)[0],atol=0,rtol=0)
  if a in 'BL':
   em=m.embed(x)
   e=t.where(bit.unsqueeze(-1),(em+em.roll(1,1).roll(38,2))/math.sqrt(2),em)
   v=m.body[0](e+m.pos[:150])
   if a=='L':v=v+bit.unsqueeze(-1)*m.flag
   t.testing.assert_close(last(m,v),out,atol=0,rtol=0)
  return out
 x=t.randint(0,2046,(12,151))
 stops=t.tensor([0,1,2,3,5,9,13,31,64,95,128,149])
 prefix=t.arange(151)[None,:]<=stops[:,None]
 w=t.where(prefix,x,(x+1)%2046)
 for a in 'UMBLT':
  p=forward(x,a);q=forward(w,a)
  t.testing.assert_close(p[prefix[:,:-1]],q[prefix[:,:-1]],rtol=0,atol=0)
  assert not t.equal(p[~prefix[:,:-1]],q[~prefix[:,:-1]])
 for a in 'UM':
  m.zero_grad()
  with t.enable_grad():
   z=x[:,:-1]
   if a=='U':
    loss=F.cross_entropy(m(z)[0].flatten(0,1),x[:,1:].flatten())
    loss.backward()
    ref=[p.grad.clone() for p in m.parameters() if p is not m.flag]
    m.zero_grad()
    bit=t.from_numpy(lengths(z.numpy(),flags)>1)
    backward(m,pr,(x,bit,None,None),'U',1024)
    grads=[p.grad for p in m.parameters() if p is not m.flag]
    for l,r in zip(ref,grads):t.testing.assert_close(l,r,atol=0,rtol=0)
 print(arch,seed,'prefix interventions, direct formula and native gradient passed')
for arch in ('dot','radial'):
 for seed in (46101,46109):check(arch,seed)
