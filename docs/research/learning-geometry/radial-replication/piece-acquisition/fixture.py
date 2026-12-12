from run import *
t.set_num_threads(1)
for arm in ['dot','radial']:
 m=make(192,arm,31501,'cpu')
 for a in ['F','A','M0','M1']:
  frozen=slices(m,a)
  init=deepcopy(m.state_dict())
  opt=t.optim.AdamW(m.parameters(),lr=.002)
  xx=t.randint(2046,(4,11));ll=t.randint(0,3,(4,10));ll[:,0]=0
  opt.zero_grad();pooled(m,xx[:,:-1],ll,5).square().mean().backward();opt.step()
  assert all(not t.equal(v,y) for v,y in frozen)
  restore(frozen)
  assert all(t.equal(v,y) for v,y in frozen)
  for j,b in enumerate(m.body[:2]):
   if a.startswith('M'):
    k=1-int(a[-1])
    assert not t.equal(b.ff[1].weight[k::2],init[f'body.{j}.ff.1.weight'][k::2])
    assert not t.equal(b.ff[3].weight[:,k::2],init[f'body.{j}.ff.3.weight'][:,k::2])
   assert (a=='A')==t.equal(b.out.weight,init[f'body.{j}.out.weight'])
  vals,_=score_patch(m,xx,ll)
  print(arm,a,sum(y.numel() for v,y in frozen),vals.shape)
