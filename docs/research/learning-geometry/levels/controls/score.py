from calibrate import *
import itertools,time
conditions={'high':.875,'neutral':.5,'reversed':.125}
refs=['coord2','coord3','oracle','uniform']
def rows(path):return list(csv.DictReader(open(path)))
pairs=[('SO',k) for k in ('DO','RO','BO','DG','coord2','coord3')]
def numpy(z):return z.detach().cpu().numpy()
def score(route,abl,flip,U,T,y):
 # Probability of the nominal outcome, before independent corruption.
 good=.5+.3*U*(2*route-1)
 nll=-.8*good.log()-.2*t.log1p(-good)
 wrong=-.2*good.log()-.8*t.log1p(-good)
 actual=.5+T*U*(y[:,0]-y[:,1])*.25
 nll_obs=-actual*good.log()-(1-actual)*t.log1p(-good)
 h=.5+.5*t.sign(good-.5)
 key=lambda r:.5+.5*t.sign(U*(r-.5))
 assert (key(route)==h).all() or ((route-.5).abs()[key(route)!=h]<1e-14).all()
 h=key(route)
 ae=key(abl);fe=1-key(flip)
 align=.3*(good.log()-t.log1p(-good))
 cost=-.5*(good.log()+t.log1p(-good))-math.log(2)
 assert abs(align-cost+nll-math.log(2)).max()<1e-12
 # A simultaneous value and label flip leaves the probability of the true sign invariant.
 positive=.5+.3*T*(2*route-1)
 assert (t.where(T*U>0,positive,1-positive)-good).abs().max()<1e-12
 assert (t.where(-T*U>0,1-positive,positive)-good).abs().max()<1e-12
 grid=dict(nll=nll,sampled_nll=nll_obs,key=h,correct_mass=.5+U*(route-.5),top1=.2+.6*h,observed_top1=h*actual+(1-h)*(1-actual),prob_mse=(good-.8).square(),bayes_gap=nll+.8*math.log(.8)+.2*math.log(.2),wrong=wrong,uniform_saving=align-cost,joint_swap=nll,removed=t.full_like(nll,math.log(2.)),alignment=align,kl=cost,noA_key=ae,flipA_key=fe,flip_follow=(h*fe),response=(route-flip).abs())
 return {k:numpy(v.reshape(len(route),192,16).mean(-1)) for k,v in grid.items()}
def walsh(X,theta,version):
 d=margin(theta,transform(X,version))
 chars=[X[:,0,i] for i in range(8)]
 raw=t.stack([chars[0]*chars[1],chars[1],chars[2],*chars[3:]],1)
 assert t.equal(raw.T@raw,t.eye(8,dtype=raw.dtype)*256)
 coef=d@raw/256
 energy=d.square().mean(1)
 rem=energy-(coef.square()).sum(1)
 assert rem.min()>=-1e-10
 return numpy(t.stack([coef[:,0],coef[:,1],coef[:,2],coef[:,3:].square().sum(1),rem.clamp_min(0),energy,(coef[:,0].square()/energy.clamp_min(1.e-30)),theta[:,80:].norm(dim=1),theta[:,:72].norm(dim=1)],1))
def read_refs(x,v):
 _,B,S=transform(x,v)[:,0,:3].T
 return t.stack((B.sign(),S.sign(),x[:,0,0]*x[:,0,1],t.zeros_like(B)))*.5+.5
@t.no_grad()
def run():
 check('CALIBRATED.sha');check('CODE.sha');check('LOCK.sha');check('TRAINED.sha')
 t.set_num_threads(3);t.set_num_interop_threads(1)
 scales={(v['version'],v['regime'],int(v['seed']),v['arm']):float(v['scale']) for v in rows('scales.csv')}
 assert len(scales)==384
 seedrows=[];paths=[];basis=[];stats={};counts=[]
 eta=t.tensor(list(itertools.product((-1.,1.),repeat=8)),dtype=t.float64)
 xg=t.cat((eta,t.ones_like(eta[:,:1])),1)
 grid=t.stack([xg,xg*t.tensor([1,-1,-1,-1,-1,-1,-1,-1,1])],1)
 for name,r in conditions.items():
  x,U,T,y,J=base_data(69013,192,r)
  xa=x.clone();xa[:,:,0]=0
  xf=x.clone();xf[:,:,0]*=-1
  counts.append(dict(shift=name,alignment=(U*x[:,0,2]>0).double().mean().item(),positive_orientations=int((T.reshape(-1,16)[:,0]>0).sum()),obs_match=(y[:,0]*T*U-y[:,1]*T*U).mean().item()/4+.5))
  for v in versions:
   base=score(read_refs(x,v),read_refs(xa,v),read_refs(xf,v),U,T,y)
   xt,at,ft=[transform(q,v) for q in (x,xa,xf)]
   for regime in regimes:
    bucket=[]
    for seed in seeds:
     scale=t.tensor([scales[v,regime,seed,arm] for arm in arms],dtype=t.float64)[:,None]
     for step in steps:
      theta=get(v,seed,regime,step)
      M=margin(theta,xt)
      p=t.sigmoid(M)
      c=.5+U*(p-.5);g=.2+.6*c
      nll=-.8*g.log()-.2*t.log1p(-g)
      h=.5+.5*t.sign(U*M)
      if name=='neutral':W=walsh(grid,theta,v)
      for i,arm in enumerate(arms):
       common=dict(version=v,seed=seed,regime=regime,arm=arm,step=step)
       paths.append(dict(**common,shift=name,nll=nll[i].mean().item(),key=h[i].mean().item(),correct_mass=c[i].mean().item()))
       if name=='neutral':basis.append(dict(**common,**dict(zip(('AB','B','S','nuisance_power','other_power','power','AB_fraction','nonlinear_parameter_norm','W_norm'),W[i]))))
     result=score(t.sigmoid(scale*M),t.sigmoid(scale*margin(theta,at)),t.sigmoid(scale*margin(theta,ft)),U,T,y)
     z={k:np.concatenate((v,base[k]),axis=0) for k,v in result.items()}
     for i,arm in enumerate([*arms,*refs]):
      seedrows.append(dict(version=v,seed=seed,regime=regime,shift=name,arm=arm,**{k:item[i].mean() for k,item in z.items()}))
     bucket.append(z)
    for k in base:stats[f'{v}_{regime}_{name}_{k}']=np.stack([item[k] for item in bucket],axis=0)
    print(name,v,regime,'verified',flush=True)
 table('seeds.csv',seedrows);table('paths.csv',paths);table('geometry.csv',basis);table('census.csv',counts)
 with open('units/values.npz','xb') as f:np.savez_compressed(f,**stats)
 seal('SCORED.sha',['CODE.sha','CALIBRATED.sha','units/values.npz','census.csv','geometry.csv','paths.csv','seeds.csv'])
if __name__=='__main__':run()
