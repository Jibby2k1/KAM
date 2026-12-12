from analyze import *
# Exploratory. Pair both training rules under the same history and present switches.
d=cells[...,1]-cells[...,0]
gap=d[...,0,:]-d[...,1,:]
print('| Decoder | Source | History | Current-trained | Delay-trained | Difference | Starts with reversal |')
print('|---|---|---|---:|---:|---:|---:|')
for h,arm in enumerate(arms):
 for k,p in enumerate(panels):
  for i,label in enumerate(('C','D')):
   u=d[h,:,k,:,:,i].mean(1)
   z=u.mean(0)
   print(f'| {arm} | {p} | {label} | {z[0]:+.5f} | {z[1]:+.5f} | {z[0]-z[1]:+.5f} | {((u[:,0]>0)&(u[:,1]<0)).sum()}/9 |')
