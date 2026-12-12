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
from case_eval import terms
g=t.tensor([True,False,True,False,False])
news=t.tensor([.1,.2,.2,.2,.3],dtype=t.double)
z=t.randn(2,5,5,dtype=t.double)
y=t.arange(5).repeat(2,1)
v=terms(z,y,g,news)
p=z.softmax(-1)
for j in range(5):
 mask=g==g[j]
 base=-p[:,:,j].log()[:,j]
 adj=base+p[:,j,mask].sum(-1).log()-news[mask].sum().log()
 t.testing.assert_close(v[:,j,0],base)
 t.testing.assert_close(v[:,j,3],adj)
 t.testing.assert_close(v[:,j,4],-news[j].log().expand(2) if g[j] else adj)
print('Class mass and conditional replacements verified')
