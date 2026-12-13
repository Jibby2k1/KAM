import glob,numpy as np
def records():
 files=sorted(glob.glob('*.pt.npy'))
 assert len(files)==6
 for f in files:
  m,seed,a=f.split('.')[0].split('-')
  for s,z in zip(['XSum','arXiv'],np.load(f)):
   assert z.shape==(64,10)
   lo,goal,hi,kl=z.T[:4]
   exact=(lo<=goal)&(goal<=hi)
   ratio=z[:,[5,7]]/kl[:,None]
   assert np.min(kl)>0 and np.isfinite(ratio).all()
   ratios=np.c_[ratio,ratio.mean(1)]
   ok=(ratios>=.8)&(ratios<=1.25)&exact[:,None]
   yield m,a,s,z,exact,ratios,ok
if __name__=='__main__':
 for m,a,s,z,exact,ratios,ok in records():
  print(m,a,s,exact.sum(),ok.sum(0),'changed',sum(ok[:,0]!=ok[:,1]))
