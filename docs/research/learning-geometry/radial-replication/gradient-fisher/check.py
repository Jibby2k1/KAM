from step import *
t.manual_seed(1)
t.set_num_threads(1)
p=t.nn.Parameter(t.randn(576,192))
o=t.optim.AdamW([p],betas=(.9,.95),lr=.002,weight_decay=.01,foreach=False)
for i in range(25):
 p.grad=t.randn_like(p)
 g=p.grad[192:384]
 r=t.stack([g.clone(),-g.clone()])
 n=t.nn.utils.clip_grad_norm_([p],1.)
 pred,v=pretend(p.detach()[192:384],o.state.get(p,{}),r,i,.002,(1./(n+1e-6)).clamp_max(1.),g)
 o.step()
 t.testing.assert_close(pred,p.detach()[192:384],atol=2e-7,rtol=0)
 assert v.shape==(7,4)
print('25 real AdamW steps verified')
