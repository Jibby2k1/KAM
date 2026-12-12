import numpy as np
s='../xradial-scale-v1/'
c=sum(np.bincount(np.load(s+p+'.npy')[:16384,1:].ravel(),minlength=2046) for p in ['newsheld','medfit'])+.5
v=c.copy();v[34]+=5835;v[39]-=5835
delta=np.log(v/c)
print('double and single logit shifts',delta[[34,39]])
for p in ['code','numpy','xsum','bills','arxiv','c4','news','med']:
 if p in ['news','med']:x=np.load(s+p+'held.npy')[16384:]
 else:x=np.load(('' if p in ['code','numpy'] else '../xradial-online-v1/')+p+'.npy')
 y=x[:,1:]
 print(p,y.size,(y==34).sum(),(y==39).sum(),(delta[y]*1000).mean())
