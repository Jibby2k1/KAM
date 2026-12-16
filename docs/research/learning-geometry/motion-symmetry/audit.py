from neural import *
import csv
t.set_num_threads(4)
x,ids=data('test');tr=data('train')[0];people=np.unique(ids)
def group(a):return np.array([a[ids==i].mean() for i in people])
def projection(H):
 n=len(H);p=H.trace()/n
 perm=np.full_like(H,(1-p)/(n-1));np.fill_diagonal(perm,p)
 return dict(table=H,cyclic=sum(np.roll(H,(i,i),(0,1)) for i in range(n))/n,mirror=(H+H[::-1,::-1])/2,perm=perm)
h=np.load('motionfit.npz')['H']
table={}
for k,a in projection(h).items():
 table[k]=group(-np.log(a[x[:,:64].numpy(),x[:,1:].numpy()]))
 print('table',k,table[k].mean(),np.exp(table[k].mean()))
result=[];scores={k:[] for k in arms}
@t.inference_mode()
def assess(seed):
 base=model(seed).state_dict()
 for arm in arms:
  snap=t.load(f'{seed}-{arm}.pt',map_location='cpu',weights_only=True)
  assert all(t.equal(snap[0][k],v) for k,v in base.items())
  m=Decoder(48,16).eval()
  def lp(y):return t.cat([m(b[:,:64])[0].double().log_softmax(-1) for b in y.split(128)])
  for j in [0,32,128]:
   m.load_state_dict(snap[j]);z=lp(x)
   nll=group(-z.gather(2,x[:,1:,None]).numpy())
   tv=lambda u:group((u.exp()-z.exp()).abs().sum(-1).numpy()*.5).mean()
   result.append([seed,arm,j,nll.mean(),np.exp(nll.mean()),tv(lp((x+5)%16).roll(-5,-1)),tv(lp(15-x).flip(-1))])
  scores[arm].append(nll)
  err=float((m(tr[:16,:64])[0]-snap['ref']).abs().max())
  assert err<.0001
  q=x[:32].clone();q[:,28:]=(q[:,28:]+2)%16
  assert float((lp(q)[:,:28]-z[:32,:28]).abs().max())<.00001
  print(seed,arm,err,*result[-1][3:])
for seed in seeds:assess(seed)
with open('geometry.csv','w') as file:
 w=csv.writer(file);w.writerow('seed arm step nll ppl cycleTV mirrorTV'.split());w.writerows(result)
scores['table']=table['table']
idx=np.random.default_rng(414).integers(len(people),size=(40000,len(people)))
for a,b in [('plain','table'),('plain','cyclic'),('mirror','cyclic')]:
 delta=np.array(scores[b])-np.array(scores[a]);g=delta.mean(0)
 lo,hi=np.quantile(g[idx].mean(1),[.025/3,1-.025/3])
 print(a,b,g.mean(),lo,hi,delta.mean(1),'pass',g.mean()>.01 and lo>0 and delta.mean(1).min()>0)
