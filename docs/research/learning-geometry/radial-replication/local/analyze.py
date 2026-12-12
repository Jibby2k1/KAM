import numpy as np
from pathlib import Path
a=np.load('aggregate.npz')
n=a['counts']
v=a['sums']
assert np.all(np.ptp(n.sum(1),axis=1)==0)
names=['Raw','Fragment','Fixed 2','Fixed 3','Gated 2','Unordered history','Length cue']
panels=['News','PubMed','XSum','arXiv']
arms=['Dot','Radial']
pairs=[(2,0),(3,0),(4,2),(1,4),(1,5),(1,6),(1,2),(1,3)]
x=v.sum(-3)/n.sum(1)[...,None]
stats=x.mean((1,4))
rng=np.random.default_rng(121218)
s=rng.multinomial(9,np.ones(9)/9,size=20000)/9
w=rng.multinomial(64,np.ones(64)/64,size=20000)/64
def report():
 with open('scores.md','w') as f,open('effects.md','w') as e:
  print('| Decoder | Input | '+' | '.join(panels)+' |\n|---|---|---:|---:|---:|---:|',file=f)
  print('| Decoder | Candidate over reference | '+' | '.join(panels)+' |\n|---|---|---:|---:|---:|---:|',file=e)
  for h,arm in enumerate(arms):
   for c,label in enumerate(names):
    print('|',arm,'|',label,'|',' | '.join(f'{l:.4f} / {np.exp(l):.2f} / {100*p:.2f}%' for l,p in stats[h,c]),'|',file=f)
   for c,b in pairs:
    d=x[h,:,b,:,:,0]-x[h,:,c,:,:,0]
    draws=np.einsum('bs,bf,spf->bp',s,w,d,optimize=True)
    means=d.mean((0,2))
    assert np.max(abs(draws.mean(0)-means))<.003
    lo,hi=np.quantile(draws,[.025/64,1-.025/64],axis=0)
    wins=(d.mean(2)>0).sum(0)
    print(arm,names[c],names[b],wins,'PASS' if np.all((lo>0)&(wins>=8)) else 'NO')
    print('|',arm,'|',names[c],'over',names[b],'|',' | '.join(f'{z:+.4f} [{l:+.4f}, {u:+.4f}]' for z,l,u in zip(means,lo,hi)),'|',file=e)
if __name__=='__main__':report()
