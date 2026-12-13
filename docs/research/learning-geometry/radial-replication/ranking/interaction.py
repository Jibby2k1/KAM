from audit import *
a=np.array([[get(i,s)[0] for s in range(46101,46110)] for i in range(4)])
rng=np.random.default_rng(49132);N=180000
sw=rng.multinomial(9,[1/9]*9,N)
bw=np.stack([rng.multinomial(8,[1/8]*8,N) for _ in sources],1)
rows=[]
for j in [4,6]:
 for col in [1,3]:
  v=(a[3]-a[2]-a[1]+a[0])[:,j,:,:,col]
  vals=np.einsum('ns,stb,ntb->n',sw,v,bw,optimize=True)/360
  lo,hi=np.quantile(vals,[.025/4,1-.025/4])
  rows.append(dict(step=steps[j],metric=metrics[col],interaction=v.mean(),lo=lo,hi=hi,wins=sum(v.mean((1,2))<0)))
save('interaction',rows)
