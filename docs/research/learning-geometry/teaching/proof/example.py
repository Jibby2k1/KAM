"""Enumerate every allowed shuffle for small tables. Natural logarithms, equal mass."""
import itertools,math,random
from statistics import fmean
def calc(ids,y,q,h,t=1,show=False):
 assert len(ids)==len(y)==len(q)==len(h)
 groups=[[j for j,key in enumerate(ids) if key==k] for k in dict.fromkeys(ids)]
 def project(x):
  return [fmean(x[i] for i in g) for j in range(len(ids)) for g in groups if j in g]
 def dot(x,z):return fmean(a*b for a,b in zip(x,z))
 def sub(x,z):return [a-b for a,b in zip(x,z)]
 def saved(u):
  # Direct probability ratios for the true outcome.
  ratios=[]
  for yi,qi,v in zip(y,q,u):
   before=qi if yi else 1-qi
   mass=qi*math.exp(t*v)
   new=mass/(1-qi+mass)
   after=new if yi else 1-new
   ratios.append(math.log(after/before))
  return fmean(ratios)
 e=sub(y,q);eb=project(e);hb=project(h);ec=sub(e,eb);hc=sub(h,hb)
 w=dot(ec,hc);b=dot(eb,hb)
 def close(x,z):assert abs(x-z)<2e-11,(x,z)
 close(dot(e,h),w+b);close(dot(e,hc),w);close(dot(h,h),dot(hb,hb)+dot(hc,hc))
 scores=[];moments=[];centered=[]
 for perm in itertools.product(*(itertools.permutations(group) for group in groups)):
  u=[None]*len(q);v=u.copy()
  for group,src in zip(groups,perm):
   for i,j in zip(group,src):
    u[i]=h[j];v[i]=hc[j]
  scores.append(saved(u));moments.append(dot(e,u));centered.append(saved(v))
 close(fmean(moments),b)
 assert fmean(centered)<2e-11
 delta=saved(h)-fmean(scores)
 assert abs(delta-t*w)<=t*t*dot(h,h)/8+2e-11
 if q==project(q):close(delta,t*w)
 if show:print('ways %d between %+.6f within %+.6f gain %+.6f mean shuffled %+.6f excess %+.6f'%(len(scores),b,w,saved(h),fmean(scores),delta))
 return b,w,saved(h),fmean(scores)
if __name__=='__main__':
 assert __debug__
 ids='AAAABBBB';hits=[1,1,1,0,0,0,0,1];q=[.5]*8
 calc(ids,hits,q,[1]*4+[-1]*4,show=True)
 calc(ids,hits,q,[.5,.5,.5,-1.5,-.5,-.5,-.5,1.5],show=True)
 calc('AAA',[1,1,1],[.75,.5,.25],[1,-2,1],show=True)
 rng=random.Random(980706)
 for j in range(1024):
  ys=[rng.randrange(2) for _ in range(6)]
  ps=[rng.uniform(.1,.9) for _ in range(6)]
  if j%2:ps=[ps[0]]*3+[ps[1]]*2+[ps[2]]
  edits=[rng.uniform(-2,2) for _ in range(6)]
  calc('ABCABA',ys,ps,edits,rng.uniform(-2,2))
 print('1024 finite tables checked, including singletons and varying forecast probabilities.')
