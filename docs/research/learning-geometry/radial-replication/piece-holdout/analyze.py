from decompose import contributions
import numpy as np
a=np.load('aggregate.npz')
v,n=a['sums'],a['counts']
assert (n.sum(1)==4800).all()
# decoder, seed, panel, condition, block, metric
x=v.sum(-3)/4800
loss=x[...,0]
cells=loss[:,:,:,2:].swapaxes(-1,-2).reshape(2,9,2,64,2,2,2)
phi=contributions(cells)
total=loss[:,:,:,9]-loss[:,:,:,2]
delta=np.stack([total,loss[:,:,:,0]-loss[:,:,:,2],loss[:,:,:,1]-loss[:,:,:,2],2*phi[...,2]-total,phi[...,0],phi[...,1]],axis=-1)
panels=['XSum','arXiv']
arms=['Dot','Radial']
names=['Raw','Fixed two','CCC','CCD','CDC','CDD','DCC','DCD','DDC','DDD']
labels=['Delay','Raw','Fixed two','Present majority','Training','History']
def main():
 rng=np.random.default_rng(31510)
 s=rng.multinomial(9,np.ones(9)/9,size=40000)
 w=rng.multinomial(64,np.ones(64)/64,size=40000)
 with open('effects.md','w') as f,open('scores.md','w') as g,open('attribution.md','w') as t:
  print('| Decoder | Source | Contrast | Mean | Adjusted interval | Positive starts | Pass |\n|---|---|---|---:|---:|---:|---|',file=f)
  print('| Decoder | Source | Rule | NLL | PPL | Accuracy |\n|---|---|---|---:|---:|---:|',file=g)
  print('| Decoder | Source | Training | History | Present | Present share | CCC to CCD cost | DDD to DDC saving |\n|---|---|---:|---:|---:|---:|---:|---:|',file=t)
  for h,arm in enumerate(arms):
   for k,p in enumerate(panels):
    d=delta[h,:,k]
    draws=np.einsum('bi,bj,ijc->bc',s,w,d,optimize=True)/(9*64)
    lo,hi=np.quantile(draws,[.025/24,1-.025/24],axis=0)
    means=d.mean((0,1))
    wins=(d.mean(1)>0).sum(0)
    assert np.max(abs(draws.mean(0)-means))<.005
    for i,l in enumerate(labels):
     ok=lo[i]>0 and (i>=4 or wins[i]>=8) and (i!=0 or means[i]>=.1)
     print(f'| {arm} | {p} | {l} | {means[i]:+.5f} | [{lo[i]:+.5f}, {hi[i]:+.5f}] | {wins[i]}/9 | {"yes" if ok else "no"} |',file=f)
    m=x[h,:,k].mean((0,2))
    for label,(z,acc) in zip(names,m):
     print(f'| {arm} | {p} | {label} | {z:.5f} | {np.exp(z):.2f} | {100*acc:.2f}% |',file=g)
    b=phi[h,:,k].mean((0,1)); z=m[:,0]
    print(f'| {arm} | {p} | {b[0]:+.5f} | {b[1]:+.5f} | {b[2]:+.5f} | {100*b[2]/means[0]:.1f}% | {z[3]-z[2]:+.5f} | {z[9]-z[8]:+.5f} |',file=t)
if __name__=='__main__':main()
