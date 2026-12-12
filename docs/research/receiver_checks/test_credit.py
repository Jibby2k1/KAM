import torch, json
from credit_core import terms, probe_step, shuffle_targets
torch.manual_seed(782)
torch.set_num_threads(1)
model=torch.nn.Linear(8,5)
params=list(model.parameters())
opt=torch.optim.AdamW(params,lr=.005)
x=torch.randn(128,8)
labels=torch.randint(0,5,(128,))
support=torch.rand(128,5)>.5
support[0]=False
support[1]=True
head=torch.randn(6,requires_grad=True)
def obj(arm,rows=slice(None)):
    h=model(x[rows])
    p=h.double().softmax(-1)
    return terms(p,labels[rows],support[rows],h,head,arm)
for i in range(5):
    opt.zero_grad()
    obj('native')['total'].backward()
    opt.step()
def grad(arm):return torch.cat([g.flatten() for g in torch.autograd.grad(obj(arm)['total'],params)])
n,s,a,b,c=map(grad,('native','stopped','shared','event','conditional'))
assert torch.equal(n,s) and (n-a).norm()>.01
torch.testing.assert_close(b+c,3*n,atol=2e-7,rtol=1e-5)
orig=[p.clone() for p in params]
snap=[opt.state[p]['exp_avg'].clone() for p in params]
r=probe_step(params,opt,lambda:obj('shared',slice(64)),lambda:obj('native',slice(64,None))['native'])
assert all(torch.equal(p,x) and torch.equal(opt.state[p]['exp_avg'],v) for p,x,v in zip(params,orig,snap))
assert obj('shuffled')['changed']>0
trial=obj('shared')
assert abs(float((trial['event']+trial['conditional']-trial['native']).detach()))<1e-12
print(json.dumps(dict(gradient_error=float((b+c-3*n).abs().max()),stopped_exact=True,
                      total=len(labels),shuffled=int(obj('shuffled')['changed']),virtual_step=r),indent=2))
