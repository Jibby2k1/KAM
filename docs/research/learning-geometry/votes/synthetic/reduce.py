from score import *
def reduce(V):
 B=len(V)
 assert V.shape==(B,2,5,4,16,len(metrics))
 groups=[[i] for i in range(5)]+[list(range(5,8)),list(range(8,11))]+[[i] for i in range(11,16)]
 assert len(groups)==len(labels)
 M=np.stack([V[...,i,:].mean(-2) for i in groups],-2)
 assert M.shape==(B,2,5,4,len(labels),len(metrics))
 draws=np.random.default_rng(809999).multinomial(B,np.ones(B)/B,size=80000)/B
 endpoints=[];summary=[]
 for i,j,k,l in np.ndindex(M.shape[1:-1]):
  a=M[:,i,j,k,l].mean(0)
  summary.append(dict(shift=shifts[i],step=steps[j],world=worlds[k],arm=labels[l],**{v:(t if np.isfinite(t) else '') for v,t in zip(metrics,a)}))
 def test(kind,world,ref,shift='reversed',step=96,metric='nll'):
  a=M[:,shifts.index(shift),steps.index(step),worlds.index(world),:,metrics.index(metric)]
  gain=a[:,labels.index(ref)]-a[:,0]
  assert np.isfinite(gain).all()
  lo,hi=np.quantile(draws@gain,[.025/24,1-.025/24])
  passed=lo>-.005 if kind=='safety' else (lo>0 and gain.mean()>=.005)
  endpoints.append(dict(kind=kind,world=world,ref=ref,shift=shift,step=step,metric=metric,gain=gain.mean(),low=lo,high=hi,positive=(gain>0).sum(),passed=bool(passed)))
 for task in ['pair','mixed']:
  for arm in ['R','U','J','N','F','ALL']:test('primary',task,arm)
 for task in ['pair','mixed']:test('safety',task,'R','familiar')
 for task in ['direct','mixed','null']:
  for shift in shifts:test('safety',task,'R',shift,metric='nll' if task=='null' else 'rare')
 for task in ['pair','mixed']:
  for arm in ['R','U']:test('early',task,arm,step=8)
 assert len(endpoints)==24
 return summary,endpoints
if __name__=='__main__':
 for n in ['LOCK','TRAINED','FROZEN','SCORED']:verify(n+'.sha')
 data=[]
 for b in blocks:
  with np.load(f'held/{b}.npz') as f:data.append(f['metrics'])
 summary,decisions=reduce(np.stack(data))
 write('summary.csv',summary)
 write('decisions.csv',decisions)
 for kind in ['primary','safety','early']:
  subset=[e['passed'] for e in decisions if e['kind']==kind]
  print(kind,sum(subset),len(subset))
 print('advance',all(e['passed'] for e in decisions))
 seal('REDUCED.sha',['summary.csv','decisions.csv','SCORED.sha'])
