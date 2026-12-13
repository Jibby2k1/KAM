from analysis import *
gate()
months=np.concatenate([np.load(c+'-month.npy') for c in ('seattlecitycouncil','longbeachcc')])
v=[]
for arm in [0,4]:
 batch=[]
 for i in range(9):
  with read(Path('receipts')/name(arm*9+i)) as d:
   batch.append(d['score2048'])
 v.append(np.stack(batch))
d=v[1]-v[0]
def summarize(z,mask):
 return (z[:, :257][:,mask[:257]].mean((0,1))+z[:,257:][:,mask[257:]].mean((0,1)))/2
rows=[]
for tag,items in [('month',[summarize(d,months!=i) for i in np.unique(months)]),('start',[summarize(np.delete(d,i,axis=0),months>0) for i in range(9)]),('combined',[summarize(np.delete(d,j,axis=0),months!=i) for j in range(9) for i in np.unique(months)])]:
 for h in [0,1,3,7]:
  vals=np.array(items)[:,h]
  rows.append(dict(removed=tag,n=len(items),metric=labels[h],minimum=min(vals),maximum=max(vals),positive=sum(vals>0)))
  print(tag,labels[h],min(vals),max(vals),sum(vals>0))
for city,x in zip(cities,np.split(d,[257],axis=1)):
 print(city,'meeting signs cal, rank',sum(x.mean(0)[:,1]>0),sum(x.mean(0)[:,3]>0))
print('share of loss saving from rank floor',summarize(d,months>0)[3]/summarize(d,months>0)[1])
save('deletions',rows)
