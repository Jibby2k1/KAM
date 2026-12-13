from analysis import *
data=np.stack([load(s) for s in range(46101,46110)],1)
g=np.load(books/'openstax-book.npy')
for name,parts in [('text',np.split(data[:,:,:,:1280],5,3)),('speech',np.split(data[:,:,:,1280:1896],[365,477],3)),('books',[data[:,:,:,1896:][:,:,:,g==j] for j in range(7)])]:
 c,n,a,b,d=np.mean([v.mean(3) for v in parts],0)*1000
 u=(c+n-a-b)[:,-1]
 print(name,'interaction',u.mean(0)[[1,3]],'negative',(u<0).sum(0)[[1,3]],'C-N rare common acc',(c-n).mean(0)[-1,[10,12,2]],'C-N trajectory',(c-n).mean(0)[:,1])
