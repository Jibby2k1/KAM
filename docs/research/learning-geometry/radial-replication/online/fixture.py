from scale import *
t.set_num_threads(1)
x=t.arange(90).reshape(3,30)
params=set();initial={}
for a in arms:
 m=make(192,a,20401,'cpu')
 params.add(digest(p for n,p in m.named_parameters() if not n.endswith('.tau')))
 assert sum(p.numel() for p in m.parameters())==1711806+6*a.endswith('T')
 z=m(x)[0];initial[a]=z
 other=x.clone();other[:,16:]+=1
 assert t.equal(m(other)[0][:,:16],z[:,:16])
 z.square().mean().backward()
 if a.endswith('T'):assert all((b.tau.grad.abs()>0).all() for b in m.body[:2])
assert len(params)==1
for a in ['dot','radial']:assert t.equal(initial[a],initial[a+'T'])
q,k=t.randn(2,3,4,64),t.randn(2,3,4,64)
t.testing.assert_close(score(q,k,'cosT'),8*F.cosine_similarity(q.unsqueeze(-2),k.unsqueeze(-3),dim=-1))
print('Paired weights, counts, initial logits, scale gradients, cosine and causal checks passed')
v=evaluate(make(192,'dot',20401,'cpu'),t.randint(0,2046,(32,151)))
assert v.shape==(32,7)
print('Full support and mixture check passed',v[:,4].max())
