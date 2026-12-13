from run import *
with t.no_grad():
 for arch in ['dot','radial']:
  m=make(192,arch,1,'cpu');m.flag=t.nn.Parameter(t.zeros(192))
  u=t.randint(0,2046,(6,151));a=t.zeros(6,150,dtype=t.bool)
  target=forward(m,u,a)
  for h in m.body[:2]:h.keys=[];h.mode='fit';h.forward=attn.__get__(h,Block)
  forward(m,u,a)
  for h in m.body[:2]:h.coef,s=fit(h.keys);h.check=True
  for mode in ['native','edit','rot','native']:
   for h in m.body[:2]:h.mode=mode
   z=forward(m,u,a)
   assert t.equal(z,target)==(mode=='native')
   alt=u.clone();alt[:,75:]=0
   if mode=='rot':
    for h in m.body[:2]:h.mode='edit'
    forward(m,alt,a)
    for h in m.body[:2]:h.mode='rot'
   assert t.equal(z[:,:75],forward(m,alt,a)[:,:75])
   if mode=='edit':forward(m,u,a)
   print(arch,mode,(z-target).abs().mean().item())
