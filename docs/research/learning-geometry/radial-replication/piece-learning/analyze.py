import numpy as np
a=np.load('aggregate.npz')
# decoder, seed, checkpoint, source, embedding, reader, history, current, block, event
x=a['sums'].sum(-1)/1200
p=(x[...,1,:]-x[...,0,:]).mean(-2)
cc,cd,dc,dd=(p[:,:,:,:,i,j] for i,j in [(0,0),(0,1),(1,0),(1,1)])
embedding=(cc-dc+cd-dd)/2
reader=(cc-cd+dc-dd)/2
interaction=cc-cd-dc+dd
np.testing.assert_allclose(embedding+reader,cc-dd,atol=1e-12)
np.testing.assert_allclose(embedding-reader,cd-dc,atol=1e-12)
avg=x.mean((6,7))
damage=(avg[:,:,:,:,0,1]+avg[:,:,:,:,1,0]-avg[:,:,:,:,0,0]-avg[:,:,:,:,1,1])/2
steps=[0,32,128,256,512,768,1024]
arms=['Dot','Radial']
panels=['XSum','arXiv']
if __name__=='__main__':
 rng=np.random.default_rng(31511)
 s=rng.multinomial(9,np.ones(9)/9,size=40000)
 w=rng.multinomial(64,np.ones(64)/64,size=40000)
 for h,arm in enumerate(arms):
  for k,panel in enumerate(panels):
   print(arm,panel,'step CC CD DC DD table reader interaction damage')
   rows=np.stack([z[h,:,:,k].mean((0,2)) for z in [cc,cd,dc,dd,embedding,reader,interaction,damage]],-1)
   for step,row in zip(steps,rows):print(step,*row.round(6))
   d=(cd-dc)[h,:,-1,k]
   b=np.einsum('si,sj,ij->s',s,w,d,optimize=True)/576
   print('Table minus reader',d.mean(),np.quantile(b,[.025/4,1-.025/4]),'positive starts',sum(d.mean(1)>0))
  print(arm,'geometry columns C ordinary, C shifted, D ordinary, D shifted, between ordinary, between shifted')
  print(a['geometry'][h].mean(0).reshape(7,6).round(6))
