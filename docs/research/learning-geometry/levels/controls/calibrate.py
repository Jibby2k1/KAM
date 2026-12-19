from core import *
def get(version,seed,regime,step=128):
 with np.load(f'fits/{version}-{seed}-{regime}.npz') as r:
  assert tuple(r['steps'])==steps
  return t.from_numpy(r['theta'][steps.index(step)])
def calibrate():
 check('TRAINED.sha');check('CODE.sha')
 t.set_num_threads(3);t.set_num_interop_threads(1)
 result=[]
 for regime,r in regimes.items():
  x,U,T,y,J=base_data(69012,48,r)
  for version in versions:
   for seed in seeds:
    d=margin(get(version,seed,regime),transform(x,version))
    scores=[]
    for scale in (.25,.5,1.,2.,4.):
     P=.5+.3*T*(2*t.sigmoid(scale*d)-1.)
     probs=t.stack([P,1-P],-1)
     scores.append((-t.where(y==1,probs,1-probs).log()).mean((-1,-2)).numpy())
    scores=np.stack(scores)
    assert np.isfinite(scores).all()
    for i,arm in enumerate(arms):
     k=scores[:,i].argmin()
     result.append(dict(version=version,seed=seed,regime=regime,arm=arm,scale=(.25,.5,1.,2.,4.)[k],**{'nll'+str(a):v[i] for a,v in enumerate(scores)}))
 table('scales.csv',result)
 seal('CALIBRATED.sha',['CODE.sha','TRAINED.sha','scales.csv'])
 print('selected',len(result),'temperatures from separate development sources')
if __name__=='__main__':calibrate()
