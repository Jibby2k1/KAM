from learn import *
import json
def write(name,rows):
 with open(name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def score(d,bag):
 x,g=get(d)
 x=((x-bag['mean'])/bag['scale']).clip(-6,6)
 a=d[:,197]+d[:,198]
 y=d[:,319:]
 v=d[:,200:319]
 prior={'U':np.zeros_like(g),'B':d[:,1]}
 for k in 'KNEHS':
  w=bag[k]
  prior[k]=w[0]+x[:,:len(w)-1]@w[1:]
 out={'A':(0*v,0*g),'C':(v,0*g+1),'F':(gain(0,v),0*g+.5),'oracle':(v*(g>0)[:,None],(g>0).astype(float))}
 history=v.cumsum(1)-v
 for k,z in prior.items():
  r=gain(z[:,None]+history,v)
  np.testing.assert_allclose(r.sum(1),gain(z,g),atol=1e-9)
  np.testing.assert_allclose(r,np.logaddexp(-np.logaddexp(0,z[:,None]+history),v-np.logaddexp(0,-z[:,None]-history)),atol=1e-9)
  out[k]=(r,expit(z))
 result={}
 for k,(r,w) in out.items():
  diff=r.sum(1)
  first=(y.cumsum(1)==1)&(y==1)
  result[k]=np.stack([a-diff,diff,(r*y).sum(1),(r*(1-y)).sum(1),w,(r*first).sum(1),d[:,198]-diff,d[:,197]],1)
 return result
def draw(n):
 return rng.multinomial(n,[1/n]*n,180000)/n
rng=np.random.default_rng(48953)
sw=draw(9)
bs=[draw(n) for n in (32,16)]
pages=np.array([v['page'] for v in json.load(open('../xpieceprior-source2-v1/roster.private'))])
groups=np.unique(pages)
pb=draw(len(groups))
def compare(delta,denom,bw):
 raw=delta.sum(1)/denom.sum()
 values=np.einsum('ij,ij->i',sw,bw@delta.T)/(bw@denom)
 lo,hi=np.quantile(values,[.025/20,1-.025/20])
 return dict(estimate=raw.mean(),lo=lo,hi=hi,wins=int((raw>0).sum()),losses=int((raw<0).sum()))
summary=[];tests=[];sensitivity=[]
for model in ('dot','radial'):
 for i,source in enumerate(['ACL','Wikipedia']):
  inputs=[];res=[]
  for seed in range(46101,46110):
   name=f'{model}-{seed}-C.npz'
   with np.load('selected/'+name) as bag,np.load('held/held-'+name) as held:
    d=held[f'prefix{i}'];inputs.append(d);res.append(score(d,bag))
  assert len(d)==[1024,512][i]
  cols={k:np.stack([a[k] for a in res]) for k in res[0]}
  denom=d[:,196]*np.log(2)/1000
  def rate(x,mask):return x[:,mask].sum(1).mean()/denom[mask].sum()
  ids=dict(model=model,source=source)
  for k,u in cols.items():
   for tag,mask in [('all',d[:,0]>=0),('none',d[:,0]==0),('seen',d[:,0]>0)]:
    if not mask.any():continue
    n=mask.sum()*119
    means=u[:,mask].sum(1).mean(0)/n
    np.testing.assert_allclose(means[0],means[6]+means[7],atol=1e-9)
    summary.append(dict(**ids,arm=k,prefix=tag,windows=mask.sum(),targets=n,rare=int(d[mask,199].sum()),bytes=int(d[mask,196].sum()),ppl=np.exp(means[0]),bpb=rate(u[:,:,0],mask)/1000,event_nll=means[6],conditional=means[7],saving=rate(u[:,:,1],mask),rare_gain=rate(u[:,:,2],mask),common_gain=rate(u[:,:,3],mask),weight=u[:,mask,4].mean(),first_gain=rate(u[:,:,5],mask)))
  for k in 'KNESB':
   delta=cols[k][:,:,0]-cols['H'][:,:,0]
   tests.append(dict(**ids,control=k,**compare(delta.reshape(9,-1,32).sum(2),denom.reshape(-1,32).sum(1),bs[i])))
   if i==1:
    M=(pages[:,None]==groups).astype(float)
    sensitivity.append(dict(**ids,control=k,**compare(delta@M,denom@M,pb)))
write('scores',summary);write('tests',tests);write('acquisition',sensitivity)
for m in ('dot','radial'):
 r=[t for t in tests if t['model']==m]
 print(m,'wins',sum(t['lo']>0 and t['wins']>=8 for t in r),'losses',sum(t['hi']<0 and t['losses']>=8 for t in r),'of',len(r))
