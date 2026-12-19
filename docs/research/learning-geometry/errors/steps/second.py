"""Post-decision mechanism diagnostic. Analyze frozen states without changing fits."""
import csv
from pathlib import Path
import numpy as np
from study import panel, verify, names, index, config, times, save
verify()
def coefficients(w,L,M):
 b=np.tanh(w[80:])
 return w[72:80]+M*b,L*b
def transform(w,L,M):
 v=w.copy()
 v[:72]/=L
 v[72:80]=L*w[72:80]-M*np.tanh(w[80:])
 return v
def logits(w,x,L,M):
 A,B=coefficients(w,L,M)
 z=x@w[:72].reshape(9,8)
 return (z@A+abs(z)@B)/np.sqrt(8.)
def compare(a,b):
 return [np.linalg.norm(a)/np.linalg.norm(b),a@b/(np.linalg.norm(a)*np.linalg.norm(b)),np.mean(np.sign(a)!=np.sign(b))]
def bend_gradient(w,x,y,weights):
 z=x@w[:72].reshape(9,8)
 d=logits(w,x,1.,0.).reshape(-1,2)@np.array([1.,-1.])
 p=.5+.5*np.tanh(d*.5)
 good=.2+.6*p
 err=weights*(good-y)/(good*(1-good))*.6*p*(1-p)
 signed=np.column_stack([err,-err]).ravel()/np.sqrt(8)
 return signed@z,signed@abs(z)
max_step_error=chart_error=crest=0.
out=[]
for j in range(24):
 x,y,weights,cube=panel(j)
 x,y,weights,test=[z.numpy() for z in [x,y,weights,cube[0]]]
 W=np.load('states/'+str(j)+'.npz')['theta']
 for i in range(6):
  def get(name,step):return W[times.index(step),i*len(names)+index[name]]
  ref=get('Sx',1);end=get('Sx',2)
  gA,gB=bend_gradient(ref,x,y,weights)
  b=np.tanh(end[80:])-np.tanh(ref[80:])
  for a in ['Sx','Hx','Rx','Mx']:
   L,M=config[a[0]]
   q=get(a,1);last=get(a,2)
   grad=(1-np.tanh(q[80:])**2)*(L*gB+M*gA)
   predicted=q[80:]-.03*grad/(abs(grad)+1e-8)
   max_step_error=max(max_step_error,np.max(abs(predicted-last[80:])))
   crest=max(crest,np.max(abs((end[:80]-ref[:80])-(last[:80]-q[:80]))))
   c=L*(np.tanh(last[80:])-np.tanh(q[80:]))
   vals=compare(c,b)
   delta=lambda w,z,l,m:(logits(z,test,l,m)-logits(w,test,l,m)).reshape(-1,2)@np.array([1.,-1.])
   full=compare(delta(q,last,L,M),delta(ref,end,1.,0.))
   v=get('Sx',32)
   out.append(dict(block=j,seed=740300+j*6+i,arm=a,bend_ratio=vals[0],bend_cosine=vals[1],bend_sign_change=vals[2],
                   cube_ratio=full[0],cube_cosine=full[1],fixed_W_outside_at_32=np.mean(abs(np.tanh(v[80:]))>=L)))
   for e in times:
    w=get('Sx',e)
    for xx in [x,test]:
     chart_error=max(chart_error,np.max(np.abs(logits(transform(w,L,M),xx,L,M)-logits(w,xx,1.,0.))))
print('Second update of b from common function gradient. Maximum deviation',max_step_error)
print('Largest difference in increments of raw W and a after reset',crest)
print('Across checkpoints, maximum score error converting Sx with rescaled W',chart_error)
assert max_step_error<1e-9 and crest<1e-9 and chart_error<1e-10
rows=[]
for arm in ['Sx','Hx','Rx','Mx']:
 group=[z for z in out if z['arm']==arm]
 assert len(group)==144
 rows.append(dict(arm=arm,**{k:np.mean([z[k] for z in group]) for k in list(group[0])[3:]}))
save('second',rows)
