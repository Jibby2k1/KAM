"""Minimal construction on a 2046-token vocabulary. No training data."""
from reader import Reader
import torch as t
t.set_num_threads(1)
# First two tokens seen, total baseline mass .6, two equally likely choices.
# One new token dominates mass .4. A flatter new-token group reverses the winner.
c=t.zeros(2,43,dtype=t.double)
c[:,14:28]=1;c[:,42]=t.tensor([1.,.25])
q=t.full((2046,),.04/2043,dtype=t.double)
q[:3]=t.tensor([.31,.29,.36],dtype=t.double)
assert abs(q.sum()-1)<1e-12
r=Reader(c,1)
r.step(0,q.log())
out,b=r.step(1,q.log())
p=out.exp()
assert p.argmax()==0 and q.argmax()==2
for group in (slice(0,2),slice(2,None)):
 assert abs(q[group].sum()-p[group].sum())<1e-12
 assert q[group].argmax()==p[group].argmax()
print('before',q[:3].tolist(),'after',p[:3].tolist(),'seen',float(p[:2].sum()))
