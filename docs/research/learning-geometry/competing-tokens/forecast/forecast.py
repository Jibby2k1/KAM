import numpy as np
def compute(g):
 # arm, start, time, history, mask, direction, radius, sign, measurement
 a=g.mean(-2)
 x=np.stack([a[...,3]**2,a[...,5],a[...,6]],-1)*1000
 y=a[...,0]*1000
 t=x[:,:,:16,:,0]; u=y[:,:,:16,:,0][...,None]
 axes=(2,3,4,5)
 beta=np.maximum(0,(t*u).sum(axes)/(t*t).sum(axes))
 z=x[:,:,16:]
 pred=np.concatenate([z*beta[:,:,None,None,None,None,None,:],z[...,1:]],-1)
 obs=y[:,:,16:]
 dy=obs[...,1,:]-obs[...,0,:]
 dp=pred[...,1,:,:]-pred[...,0,:,:]
 correct=.5+.5*np.sign(dp)*np.sign(dy[...,None])
 mae=abs(pred-obs[...,None]).mean((3,5,6))
 accuracy=correct.mean((3,5))
 signed=abs(pred-g[:,:,16:,...,0,0,None]*1000).mean((3,5,6))
 point=np.stack([mae[...,0,0]-mae[...,0,2],accuracy[...,0,2]-.5],-1)
 blocks=point.mean(1).reshape(2,8,4,2).mean(2)
 ix=np.random.default_rng(52174).integers(8,size=(20000,8))
 lower=np.quantile(blocks[:,ix].mean(2),.0125,axis=1)
 passed=(point.mean(2)[:,:,0].min(1)>0)&(lower>0).all(1)&(point.mean((1,2))[:,1]>0)
 return dict(beta=beta,mae=mae,accuracy=accuracy,signed=signed,point=point,lower=lower,passed=passed)
if __name__=='__main__':
 out=compute(np.load('inputs.npz')['g'])
 np.set_printoptions(precision=8,suppress=True)
 print('distance current previous raw-current raw-previous')
 for k in ['mae','accuracy','signed']:print(k,out[k].mean((1,2)))
 print('starts',out['point'].mean(2))
 print('bounds',out['lower'],'pass',out['passed'])
 np.savez_compressed('forecasts.npz',**out)
