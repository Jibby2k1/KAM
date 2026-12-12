import numpy as np,json
from pathlib import Path
v=json.load(open('../xbyte-neural-v1/stream.json'))['model']['vocab']
words=[bytes(ord(c)-256 for c in w) for w,i in sorted(v.items(),key=lambda kv:kv[1]) if i>=2]
first=np.array([w[0] for w in words])
V=len(words)
a,b=[np.load(p+'fit.npz')['x'].astype(np.int64) for p in ['../xbyte-neural-v1/S','../xbyte-shift-v1/M']]
ix=np.random.default_rng(71429).permutation(16384)[:8192]
a[ix]=b[ix]
k=np.random.default_rng(91287).integers(64,129,len(a))
hi=np.array([len(w) for w in words])[a[:,:128]].cumsum(1)
end=(hi<=k[:,None]).sum(1)
assert end.min()>0 and end.max()<128
hist=np.bincount([words[row[j]][c-cum[j-1]] for row,j,c,cum in zip(a,end,k,hi)],minlength=256)/len(a)
anchor=a[np.arange(len(a)),end-1]
perm=np.random.default_rng(8711).permutation(len(a))
x=a[perm]
active=x[:,1:]>=0
length=active.reshape(512,-1).sum(1)
assert length.sum()==2462995
scale=length.mean()/length
w=np.broadcast_to(np.repeat(scale,32)[:,None],active.shape)
ids=x[:,1:][active];prev=x[:,:-1][active]
u=np.bincount(ids,minlength=V)+.5
q=np.bincount(prev*V+ids,weights=w[active],minlength=V*V).reshape(V,V)+10*u/u.sum()
total=q.sum(1)
q/=total[:,None]
mass=np.stack([np.bincount(first,weights=row,minlength=256) for row in q])
add=.025*length.mean()/32*np.bincount(anchor,minlength=V)
alpha=add/(total+add)
fixed=.025/1.025
adj=(1-alpha[:,None])*mass+alpha[:,None]*hist
control=(1-fixed)*mass+fixed*hist
for law in [adj,control]:
 assert np.allclose((q*law[:,first]/mass[:,first]).sum(1),1)
 print('fit divergence',np.mean(np.sum(mass*np.log(mass/law),1)))
lookup=np.stack([-np.log(q),np.log(adj[:,first]/mass[:,first]),np.log(control[:,first]/mass[:,first])])
allg=[];sizes=[]
for n in ['fineweb','c4','arxiv','pubmed']:
 d=np.load('../xbyte-spacing-v1/'+n+'-edit.npz')
 out=[]
 for y,t in zip(d['x'],d['start']):
  m=np.arange(1,178)>=t[:,None]
  valid=m[None]&(y[:,:,1:]>=0)
  g=np.where(valid[None],lookup[:,y[:,:,:-1],y[:,:,1:]],0.).sum(-1).mean(1)
  out.append(g.reshape(3,576,4).sum(2))
 allg.append(out);sizes.append(d['actual'].reshape(12,576,4).sum(2)*np.log(2))
allg=np.array(allg);sizes=np.array(sizes)
rates=1000*allg.sum(-1)/sizes.sum(-1)[...,None]
print('base, learned weight savings, constant savings',rates[:,:3].round(4))
prior=json.load(open('../xbyte-spacing-v1/results.json'))
network=np.mean([v['gains'] for v in prior.values()],axis=(0,1))[...,0]*1000
rng=np.random.default_rng(8391)
rows=[]
for s in [0,2]:
 z=np.concatenate([allg[s:s+2,1:3,1],sizes[s:s+2,1:3]],axis=1).transpose(0,2,1)
 boot=[]
 for _ in range(100):
  w=np.zeros((2,200,576))
  np.add.at(w,(np.arange(2)[:,None,None],np.arange(200)[None,:,None],rng.integers(576,size=(2,200,576))),1)
  b=w@z
  boot.extend(((b[:,:,1]/b[:,:,3]-b[:,:,0]/b[:,:,2])*1000).mean(0))
 def delta(a,i=1):return np.mean(a[s:s+2,i+1]-a[s:s+2,i])
 row=[delta(rates[:,:,1]),*np.quantile(boot,[.0125,.9875]),delta(rates[:,:,2]),delta(network),delta(rates[:,:,1],3)]
 print('effect bounds constant neural history',row)
 rows.append(row)
Path('summary.json').write_text(json.dumps(dict(rates=rates.tolist(),rows=rows),indent=1))
