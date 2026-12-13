from maputil import *
arms=['F','U','T','B','C','noT','noB','noC','R','P']
metrics=['euclidean','fisher']
def load(m,j):
 rows=[]
 for seed in range(46101,46110):
  with np.load(f'receipts/{m}-{seed}-C.npz') as d:rows.append((d[f'data{j}'],d[f'stats{j}']))
 return [np.stack(z) for z in zip(*rows)]
def average(v,same):
 return np.stack([v[:,j,[k for k in range(5) if (j==k)==same]].mean(1) for j in range(5)],1)
def contrasts(x):
 a={k:x[:,:,i,:,0] for i,k in enumerate(arms)}
 a['0']=0.
 out={k:a[k[0]]-a[k[1]] for k in 'UF UT UB UC UP U0 RF RT RB RC R0'.split()}
 out['Rctx']=x[:,:,8,:,5]
 return out
if __name__=='__main__':
 rng=np.random.default_rng(49121)
 draw=lambda n:rng.multinomial(n,[1/n]*n,180000)/n
 sw=draw(9);bw=[draw(8) for _ in sources]
 rows=[];stats=[];cache={};tests=[]
 def test(m,j,t,k,d):
  boots=sum(np.einsum('ij,ij->i',sw,bw[i]@d[:,i].T) for i in range(5))/5
  lo,hi=np.quantile(boots,[.025/104,1-.025/104])
  s=d.mean((1,2))
  tests.append(dict(model=m,slice=j,metric=t,contrast=k,estimate=d.mean(),lo=lo,hi=hi,wins=sum(s>0),losses=sum(s<0)))
 for m in models:
  for j in range(2):
   vals,logs=load(m,j)
   assert vals.shape==(9,5,5,2,10,8,6)
   assert np.isfinite(vals).all() and np.isfinite(logs).all()
   np.testing.assert_allclose(vals[...,0],vals[...,3]+vals[...,4],atol=1e-10)
   for idx,t in enumerate(metrics):
    ids=dict(model=m,slice=j,metric=t)
    raw=vals[:,:,:,idx]*1000
    for k in range(10):
     info=logs[:,:,idx,k].mean((0,1))
     stats.append(dict(**ids,arm=arms[k],**dict(zip(['scale','length','fisher_estimate','calibration_kl','energy_ratio'],info))))
    for same in [False,True]:
     v=average(raw,same)
     for k,name in enumerate(arms):
      results=v[:,:,k].mean((0,1,2))
      rows.append(dict(**ids,arm=name,scope='same' if same else 'cross',**dict(zip(['gain','reverse','kl','group','within','context'],results))))
     if not same:
      cache[m,j,t]=contrasts(v)
      for key,d in cache[m,j,t].items():test(m,j,t,key,d)
 for j in range(2):
  for t in metrics:
   for key in ['UF','RF']:test('interaction',j,t,key,cache['radial',j,t][key]-cache['dot',j,t][key])
 save('tests',tests);save('scores',rows);save('geometry',stats)
 for m in models+['interaction']:
  for j in range(2):
   for t in metrics:
    r=[v for v in tests if v['model']==m and v['slice']==j and v['metric']==t]
    print(m,j,t,' '.join(v['contrast']+('+' if v['lo']>0 and v['wins']>=8 else '-' if v['hi']<0 and v['losses']>=8 else '?') for v in r))
    print(' '.join(v['arm']+' %.4f'%v['gain'] for v in rows if v['model']==m and v['slice']==j and v['metric']==t and v['scope']=='cross'))
