from experiment import *
def save(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
  w.writeheader();w.writerows(rows)
rng=np.random.default_rng(49066)
def draw(n):return rng.multinomial(n,[1/n]*n,180000)/n
sw=draw(9)
bs=[draw(n) for n in [32,32,48,48,48]]
tests=[];stats=[];slopes=[]
for m in models:
 ds=[]
 for seed in range(46101,46110):
  with np.load(f'fits/{m}-{seed}-C.npz') as f:ds.append(dict(f))
 for i,s in enumerate(sources):
  read=lambda k:np.stack([d[str(i)+k] for d in ds])
  u=read('scores');den=read('den')[0]*np.log(2)/1000
  ident=dict(model=m,source=s)
  delta=read('delta');rest=read('remaining')
  valid=delta.std(1)>1e-10
  c=np.corrcoef(delta[valid]) if valid.sum()>1 else None
  corr=np.mean(c[np.triu_indices(len(c),1)]) if c is not None else ''
  row=dict(**ident,**dict(zip(arms,u.sum(-1).mean(0)/den.sum())),removed_rms=np.sqrt((delta**2).mean()),random_rms=np.sqrt(read('random_ms').mean()),remaining_rms=np.sqrt((rest**2).mean()),nonconstant=valid.sum(),correlation=corr)
  stats.append(row)
  print(m,s,*(round(row[k],3) if row[k]!='' else '-' for k in [*arms,'removed_rms','random_rms','correlation']))
  for j,key in enumerate(k for k in sources if k!=s):
   vals=read('slopes')[:,j]
   slopes.append(dict(**ident,validation=key,average_optimal_prior=expit(vals[:,0]).mean(),centroids=vals[:,1].mean(),remainder=vals[:,2].mean()))
  for key in ['DH','DR','DE','TH','TE','TB','OH']:
   a,b=map(arms.index,key)
   diff=(u[:,a]-u[:,b]).reshape(9,-1,32).sum(2)
   draws=np.einsum('ij,ij->i',sw,bs[i]@diff.T)/(bs[i]@den.reshape(-1,32).sum(1))
   lo,hi=np.quantile(draws,[.025/70,1-.025/70])
   raw=diff.sum(1)/den.sum()
   tests.append(dict(**ident,contrast=key,estimate=raw.mean(),lo=lo,hi=hi,wins=int(sum(raw>0)),losses=int(sum(raw<0))))
save('scores',stats);save('tests',tests);save('slopes',slopes)
for m in models:
 for key in ['DH','DR','DE','TH','TE','TB','OH']:
  r=[t for t in tests if t['model']==m and t['contrast']==key]
  print(m,key,''.join('+' if t['lo']>0 and t['wins']>=8 else '-' if t['hi']<0 and t['losses']>=8 else '?' for t in r))
